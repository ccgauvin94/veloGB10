// gpu_muse_glimmer/30_attn_kv.cuh — Muse-Glimmer-1.5 Hybrid Attention (HD=128, 32Q / 2KV GQA):
//   - Weightless QK-RMSNorm (`eps=1e-5`) + Query Scale (`qk_scale_factor = 3.87`) +
//     Conditional HF Half-Split NeoX RoPE (`skip_rope` on 13 full-attention NoPE layers) + KV Cache Write
//   - 4 KV cache formats (`kv_mode`: 0 = BF16, 1 = Lossless 12-bit BF12, 2 = Per-head FP8 E4M3, 3 = Block-16 NVFP4)
//   - Cooperative 8-head SMEM Split-KV Decode/Verify (`M <= 32`) + Combine + Exact / TC FlashAttention Prefill
//   - Inline fused output gate multiply (`attn_out * sigmoid(gate_logits)` right inside attention store!)
#pragma once

__device__ __forceinline__ int mg_warp_max_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint8_t mg_bf16_sm(uint16_t b) {
    return (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
}

__device__ __forceinline__ uint32_t mg_bf16_code(uint16_t b, int base) {
    const int e = (int)((b >> 7) & 0xFFu);
    if (e < base) return 0u;
    const int c = e - base + 1;
    return (uint32_t)(c > 15 ? 15 : c);
}

__device__ __forceinline__ float mg_kv_bf12_dec(uint32_t sm, uint32_t code, uint32_t base_m1) {
    const uint32_t nz = -(uint32_t)(code != 0u);
    const uint32_t bits = ((((sm & 0x80u) << 24) | ((sm & 0x7Fu) << 16) | ((base_m1 + code) << 23)) & nz);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mg_kv_e2m1_f(uint32_t c) {
    uint32_t h2;
    const uint16_t packed = (uint16_t)(c & 0xFu);
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2) : "h"(packed));
    return __half2float(*reinterpret_cast<const __half*>(&h2));
}

__device__ __forceinline__ uint8_t mg_kv_cvt_e2m1x2_canon(float lo, float hi) {
    uint32_t b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b) : "f"(lo), "f"(hi));
    b &= 0x77u | (((b & 0x77u) + 0x77u) & 0x88u);
    return (uint8_t)b;
}

__device__ __forceinline__ void mg_kv_store_head128(
        const float (&reg)[4],
        __nv_bfloat16* __restrict__ kv_bf16,
        uint8_t* __restrict__ kv_u8,
        uint8_t* __restrict__ kv_meta,
        float* __restrict__ kv_f32,
        size_t head_idx,
        int kv_mode, int lane) {
    if (kv_mode == 0) {
        __nv_bfloat16* dst = kv_bf16 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = __float2bfloat16_rn(reg[i]);
    } else if (kv_mode == 1) {
        uint16_t b[4];
        int max_e = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16 v = __float2bfloat16_rn(reg[i]);
            b[i] = *reinterpret_cast<const uint16_t*>(&v);
            max_e = max(max_e, (int)((b[i] >> 7) & 0xFFu));
        }
        max_e = mg_warp_max_i32(max_e);
        const int base = max(1, max_e - 14);
        uint8_t* dst = kv_u8 + head_idx * 192;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = mg_bf16_sm(b[i]);
        dst[128 + lane]      = (uint8_t)(mg_bf16_code(b[0], base) | (mg_bf16_code(b[1], base) << 4));
        dst[128 + 32 + lane] = (uint8_t)(mg_bf16_code(b[2], base) | (mg_bf16_code(b[3], base) << 4));
        if (lane == 0) kv_meta[head_idx] = (uint8_t)base;
    } else if (kv_mode == 2) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(reg[i]));
        amax = mg_warp_max(amax);
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        uint8_t* dst = kv_u8 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = mg_f32_to_e4m3(reg[i] * inv);
        if (lane == 0) kv_f32[head_idx] = sc;
    } else {
        uint8_t* dst = kv_u8 + head_idx * 72;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float amax = fabsf(reg[i]);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            const uint8_t sc = (amax > 0.f) ? mg_f32_to_e4m3(amax * (1.0f / 6.0f)) : (uint8_t)0;
            const float s = mg_e4m3_to_f32(sc);
            const float inv = (s > 0.f) ? (1.0f / s) : 0.f;
            const float scaled = reg[i] * inv;
            const float peer_scaled = __shfl_xor_sync(0xFFFFFFFFu, scaled, 1);
            if ((lane & 1) == 0) dst[i * 16 + (lane >> 1)] = mg_kv_cvt_e2m1x2_canon(scaled, peer_scaled);
            if ((lane & 15) == 0) dst[64 + i * 2 + (lane >> 4)] = sc;
        }
    }
}

__device__ __forceinline__ void mg_kv_load_head128(
        float (&out)[4],
        const __nv_bfloat16* __restrict__ kv_bf16,
        const uint8_t* __restrict__ kv_u8,
        const uint8_t* __restrict__ kv_meta,
        const float* __restrict__ kv_f32,
        size_t head_idx,
        int kv_mode, int lane) {
    if (kv_mode == 0) {
        const __nv_bfloat16* src = kv_bf16 + head_idx * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = __bfloat162float(src[i * 32 + lane]);
    } else if (kv_mode == 1) {
        const uint8_t* src = kv_u8 + head_idx * 192;
        const uint32_t base_m1 = (uint32_t)__ldg(kv_meta + head_idx) - 1u;
        const uint32_t nib0 = __ldg(src + 128 + lane);
        const uint32_t nib1 = __ldg(src + 160 + lane);
        out[0] = mg_kv_bf12_dec(__ldg(src + lane),      nib0 & 0xFu, base_m1);
        out[1] = mg_kv_bf12_dec(__ldg(src + 32 + lane), nib0 >> 4,   base_m1);
        out[2] = mg_kv_bf12_dec(__ldg(src + 64 + lane), nib1 & 0xFu, base_m1);
        out[3] = mg_kv_bf12_dec(__ldg(src + 96 + lane), nib1 >> 4,   base_m1);
    } else if (kv_mode == 2) {
        const uint8_t* src = kv_u8 + head_idx * 128;
        const float sc = __ldg(kv_f32 + head_idx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = mg_e4m3_to_f32(__ldg(src + i * 32 + lane)) * sc;
    } else {
        const uint8_t* src = kv_u8 + head_idx * 72;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float sc = mg_e4m3_to_f32(__ldg(src + 64 + i * 2 + (lane >> 4)));
            const uint32_t b = __ldg(src + i * 16 + (lane >> 1));
            const uint32_t nib = (lane & 1) ? (b >> 4) : (b & 0xFu);
            out[i] = mg_kv_e2m1_f(nib) * sc;
        }
    }
}

// =============================================================================
// 1. Fused Weightless QK-RMSNorm + qk_scale + NeoX RoPE + KV Write (HD = 128)
//    Reads `qkvg` (`[rows, src_total_h, 128]`), where `0..nq` = Q, `nq..nq+nkv` = K,
//    `nq+nkv..nq+2*nkv` = V (leaving trailing `nq` G-gate heads intact in `qkvg`!).
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void mg_qknorm_scale_neox_rope_kv_write(
        const __nv_bfloat16* __restrict__ qkvg,
        const float* __restrict__ inv_freq,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ k_bf16,
        __nv_bfloat16* __restrict__ v_bf16,
        uint8_t* __restrict__ k_u8,
        uint8_t* __restrict__ v_u8,
        uint8_t* __restrict__ k_meta,
        uint8_t* __restrict__ v_meta,
        float* __restrict__ k_f32,
        float* __restrict__ v_f32,
        int rows, int nq, int nkv, int src_total_h, int kv_cap, int sliding_window,
        int skip_rope, int kv_mode, float eps, float qk_scale) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int qkv_h = nq + 2 * nkv;
    if (h >= qkv_h || row >= rows) return;

    const int pos = row_pos[row];
    const int l_id = row_lane[row];
    const int slot = (sliding_window > 0) ? (pos % kv_cap) : pos;
    const __nv_bfloat16* src = qkvg + ((size_t)row * src_total_h + h) * 128;

    float reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) reg[i] = __bfloat162float(src[i * 32 + lane]);

    if (h < nq + nkv) {
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ss = fmaf(reg[i], reg[i], ss);
        const float inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + eps);
        const float q_mult = (h < nq) ? qk_scale : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            reg[i] = __bfloat162float(__float2bfloat16_rn(reg[i] * inv)) * q_mult;
        }
        if (!skip_rope) {
            #define MG_ROPE_HALF(HI, IDX0, IDX1) do { \
                const int j = (HI) * 32 + lane; \
                const double prod = (double)pos * (double)inv_freq[j]; \
                const double turns = nearbyint(prod * 0.15915494309189533577); \
                const float ang = (float)(prod - turns * 6.28318530717958647692); \
                float s, c; \
                __sincosf(ang, &s, &c); \
                const float x0 = reg[IDX0], x1 = reg[IDX1]; \
                reg[IDX0] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s)); \
                reg[IDX1] = __bfloat162float(__float2bfloat16_rn(x1 * c + x0 * s)); \
            } while (0)
            MG_ROPE_HALF(0, 0, 2);
            MG_ROPE_HALF(1, 1, 3);
            #undef MG_ROPE_HALF
        }
        if (h < nq) {
            __nv_bfloat16* dst = q_out + ((size_t)row * nq + h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = __float2bfloat16_rn(reg[i]);
        } else {
            const int kvh = h - nq;
            const size_t h_idx = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv + (size_t)kvh;
            mg_kv_store_head128(reg, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
        }
    } else {
        const int kvh = h - nq - nkv;
        const size_t h_idx = ((size_t)l_id * kv_cap + (size_t)slot) * (size_t)nkv + (size_t)kvh;
        mg_kv_store_head128(reg, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
    }
}

__device__ __forceinline__ void mg_store_gated_attn_vec4(
        __nv_bfloat16* __restrict__ out_bf16,
        const __nv_bfloat16* __restrict__ gate,
        int gate_stride, int row, int h, int nq, int lane,
        float v0, float v1, float v2, float v3) {
    if (gate) {
        const size_t goff = (size_t)row * gate_stride + (size_t)h * 128 + (size_t)lane * 4;
        const uint2 gv = *reinterpret_cast<const uint2*>(&gate[goff]);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        v0 *= (1.0f / (1.0f + __expf(-g0.x)));
        v1 *= (1.0f / (1.0f + __expf(-g0.y)));
        v2 *= (1.0f / (1.0f + __expf(-g1.x)));
        v3 *= (1.0f / (1.0f + __expf(-g1.y)));
    }
    const size_t dst_off = ((size_t)row * nq + h) * 128 + (size_t)lane * 4;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(&out_bf16[dst_off]) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

// =============================================================================
// 2. Cooperative GQA Split-KV Decode/Verify Attention (`M <= 256`) + Sigmoid Gate
// =============================================================================
template <bool BF16_KV>
__device__ __forceinline__ void mg_attn_dec_splitkv_coop(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ gate,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int nq, int nkv, int gate_stride, int kv_cap, int sliding_window,
        int n_splits, int kv_mode, float scale_l2,
        int row, int sp, int warp, int lane, int h, bool active_h,
        int kvh0, int p_lo, int p_hi, size_t lane_base) {
    __shared__ uint2  sm_k_b16[BF16_KV ? 8 : 1][32];
    __shared__ uint2  sm_v_b16[BF16_KV ? 8 : 1][32];
    __shared__ float4 sm_k_f32[BF16_KV ? 1 : 8][32];
    __shared__ float4 sm_v_f32[BF16_KV ? 1 : 8][32];

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    float qr[4] = {0.f, 0.f, 0.f, 0.f};
    if (active_h && p_lo < p_hi) {
        if constexpr (BF16_KV) {
            const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)row * nq + h) * 128) + lane);
            const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
            const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
            qr[0] = __fmul_rn(q0.x, scale_l2);
            qr[1] = __fmul_rn(q0.y, scale_l2);
            qr[2] = __fmul_rn(q1.x, scale_l2);
            qr[3] = __fmul_rn(q1.y, scale_l2);
        } else {
            const __nv_bfloat16* qv = q + ((size_t)row * nq + h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) qr[i] = __fmul_rn(__bfloat162float(qv[i * 32 + lane]), scale_l2);
        }
    }

    for (int p_base = p_lo; p_base < p_hi; p_base += 8) {
        const int nt = min(8, p_hi - p_base);
        if (warp < nt) {
            const int p = p_base + warp;
            const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
            const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh0;
            if constexpr (BF16_KV) {
                sm_k_b16[warp][lane] = __ldg(reinterpret_cast<const uint2*>(k_bf16 + h_idx * 128) + lane);
                sm_v_b16[warp][lane] = __ldg(reinterpret_cast<const uint2*>(v_bf16 + h_idx * 128) + lane);
            } else {
                float kk[4], vv[4];
                mg_kv_load_head128(kk, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
                mg_kv_load_head128(vv, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
                sm_k_f32[warp][lane] = make_float4(kk[0], kk[1], kk[2], kk[3]);
                sm_v_f32[warp][lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
            }
        }
        __syncthreads();

        if (active_h) {
            float sc[8];
            float tile_max = m_max;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < nt) {
                    float dot;
                    if constexpr (BF16_KV) {
                        const uint2 kv = sm_k_b16[t][lane];
                        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                        dot = __fmaf_rn(qr[0], k0.x, __fmul_rn(qr[1], k0.y));
                        dot = __fmaf_rn(qr[2], k1.x, __fmaf_rn(qr[3], k1.y, dot));
                    } else {
                        const float4 kv = sm_k_f32[t][lane];
                        dot = __fmaf_rn(qr[0], kv.x, __fmul_rn(qr[1], kv.y));
                        dot = __fmaf_rn(qr[2], kv.z, __fmaf_rn(qr[3], kv.w, dot));
                    }
                    sc[t] = mg_warp_sum(dot);
                    tile_max = fmaxf(tile_max, sc[t]);
                }
            }
            const float alpha = (m_max > -1e37f) ? exp2f(__fsub_rn(m_max, tile_max)) : 0.f;
            l_sum = __fmul_rn(l_sum, alpha);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fmul_rn(acc[i], alpha);
            m_max = tile_max;

            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < nt) {
                    const float w = exp2f(__fsub_rn(sc[t], m_max));
                    l_sum = __fadd_rn(l_sum, w);
                    if constexpr (BF16_KV) {
                        const uint2 vv = sm_v_b16[t][lane];
                        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                        acc[0] = __fmaf_rn(w, v0.x, acc[0]);
                        acc[1] = __fmaf_rn(w, v0.y, acc[1]);
                        acc[2] = __fmaf_rn(w, v1.x, acc[2]);
                        acc[3] = __fmaf_rn(w, v1.y, acc[3]);
                    } else {
                        const float4 vv = sm_v_f32[t][lane];
                        acc[0] = __fmaf_rn(w, vv.x, acc[0]);
                        acc[1] = __fmaf_rn(w, vv.y, acc[1]);
                        acc[2] = __fmaf_rn(w, vv.z, acc[2]);
                        acc[3] = __fmaf_rn(w, vv.w, acc[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_h) return;
    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;
    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        if constexpr (BF16_KV) {
            mg_store_gated_attn_vec4(
                out_bf16, gate, gate_stride, row, h, nq, lane,
                __fmul_rn(acc[0], inv_l), __fmul_rn(acc[1], inv_l),
                __fmul_rn(acc[2], inv_l), __fmul_rn(acc[3], inv_l));
        } else {
            const size_t dst_off = ((size_t)row * nq + h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = __fmul_rn(acc[i], inv_l);
                if (gate) {
                    const float g = __bfloat162float(gate[(size_t)row * gate_stride + (size_t)h * 128 + i * 32 + lane]);
                    v *= (1.0f / (1.0f + __expf(-g)));
                }
                out_bf16[dst_off + i * 32 + lane] = __float2bfloat16_rn(v);
            }
        }
    } else {
        if constexpr (BF16_KV) {
            *reinterpret_cast<float4*>(&part_o[o_base + (size_t)lane * 4]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) part_o[o_base + i * 32 + lane] = acc[i];
        }
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_attn_dec_splitkv(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ gate,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        const int* __restrict__ q_to_kvh,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int nq, int nkv, int gate_stride, int kv_cap, int sliding_window,
        int n_splits, int kv_mode, float scale) {
    MG_PDL_ENTRY();
    const int grp = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int sp  = (int)blockIdx.z;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int h0 = grp * 8;
    const int h = h0 + warp;
    if (h0 >= nq || row >= rows || sp >= n_splits) return;
    const int h_last = min(nq - 1, h0 + 7);
    const bool active_h = (h < nq);

    const int q_pos = row_pos[row];
    const int l_id = row_lane[row];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int total = q_pos - min_pos + 1;
    const int row_splits = min(n_splits, (total < 64) ? 1 : (total < 256) ? 4 : (total < 1024) ? 8 : 16);
    if (sp >= row_splits) {
        if (n_splits > 1 && active_h && lane == 0) {
            const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
            part_lse[lse_idx + 0] = -3.402823466e+38f;
            part_lse[lse_idx + 1] = 0.0f;
        }
        return;
    }
    const int chunk = (total + row_splits - 1) / row_splits;
    const int p_lo = min_pos + sp * chunk;
    const int p_hi = min(q_pos + 1, p_lo + chunk);
    const size_t lane_base = (size_t)l_id * (size_t)kv_cap;
    const float scale_l2 = scale * MG_LOG2E;

    const int kvh0 = q_to_kvh[h0];
    if (kvh0 == q_to_kvh[h_last]) {
        if (kv_mode == 0) {
            mg_attn_dec_splitkv_coop<true>(
                q, k_bf16, v_bf16, k_u8, v_u8, k_meta, v_meta, k_f32, v_f32, gate,
                part_o, part_lse, out_bf16, rows, nq, nkv, gate_stride, kv_cap, sliding_window,
                n_splits, kv_mode, scale_l2, row, sp, warp, lane, h, active_h, kvh0, p_lo, p_hi, lane_base);
        } else {
            mg_attn_dec_splitkv_coop<false>(
                q, k_bf16, v_bf16, k_u8, v_u8, k_meta, v_meta, k_f32, v_f32, gate,
                part_o, part_lse, out_bf16, rows, nq, nkv, gate_stride, kv_cap, sliding_window,
                n_splits, kv_mode, scale_l2, row, sp, warp, lane, h, active_h, kvh0, p_lo, p_hi, lane_base);
        }
        return;
    }

    if (!active_h) return;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int kvh = q_to_kvh[h];
    if (p_lo < p_hi) {
        const __nv_bfloat16* qv = q + ((size_t)row * nq + h) * 128;
        float qr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) qr[i] = __bfloat162float(qv[i * 32 + lane]) * scale_l2;
        for (int p = p_lo; p < p_hi; ++p) {
            const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
            const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
            float kv_k[4], kv_v[4];
            mg_kv_load_head128(kv_k, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
            mg_kv_load_head128(kv_v, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = __fmaf_rn(qr[i], kv_k[i], dot);
            const float score = mg_warp_sum(dot);
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max > -1e37f) ? exp2f(__fsub_rn(m_max, m_new)) : 0.f;
            const float beta  = exp2f(__fsub_rn(score, m_new));
            l_sum = __fmaf_rn(l_sum, alpha, beta);
            m_max = m_new;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, kv_v[i]));
        }
    }
    const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
    const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;
    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        const size_t dst_off = ((size_t)row * nq + h) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __fmul_rn(acc[i], inv_l);
            if (gate) {
                const float g = __bfloat162float(gate[(size_t)row * gate_stride + (size_t)h * 128 + i * 32 + lane]);
                v *= (1.0f / (1.0f + __expf(-g)));
            }
            out_bf16[dst_off + i * 32 + lane] = __float2bfloat16_rn(v);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) part_o[o_base + i * 32 + lane] = acc[i];
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_attn_dec_combine(
        const float* __restrict__ part_o,
        const float* __restrict__ part_lse,
        const __nv_bfloat16* __restrict__ gate,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int nq, int gate_stride, int n_splits) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    float m_all = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        if (part_lse[idx + 1] > 0.f) m_all = fmaxf(m_all, part_lse[idx + 0]);
    }
    float l_all = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (((size_t)s * rows + row) * nq + h) * 2;
        const float ls = part_lse[idx + 1];
        if (ls <= 0.f) continue;
        const float w = exp2f(__fsub_rn(part_lse[idx + 0], m_all));
        l_all = __fmaf_rn(ls, w, l_all);
        const size_t ob = (((size_t)s * rows + row) * nq + h) * 128 + (size_t)lane * 4;
        const float4 p = *reinterpret_cast<const float4*>(&part_o[ob]);
        acc.x = __fmaf_rn(p.x, w, acc.x);
        acc.y = __fmaf_rn(p.y, w, acc.y);
        acc.z = __fmaf_rn(p.z, w, acc.z);
        acc.w = __fmaf_rn(p.w, w, acc.w);
    }
    const float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
    mg_store_gated_attn_vec4(
        out_bf16, gate, gate_stride, row, h, nq, lane,
        __fmul_rn(acc.x, inv_l), __fmul_rn(acc.y, inv_l),
        __fmul_rn(acc.z, inv_l), __fmul_rn(acc.w, inv_l));
}

// =============================================================================
// 2b. Packed Tensor-Core (r_per_lane * GQA) Split-KV Attention (`2 <= M <= 32`)
//     Grid: (nkv, b_lanes * n_qtiles, n_splits), Block: 128 (4 warps x 16 queries).
//     Shares each KV tile across up to 64 (row, q_head) vectors via `mma.m16n8k16`!
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void mg_attn_dec_tc_gqa(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ gate,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int r_per_lane, int nq, int nkv, int gate_stride, int kv_cap, int sliding_window,
        int n_splits, int kv_mode, float scale) {
    MG_PDL_ENTRY();
    const int kvh = (int)blockIdx.x;
    const int gqa = nq / nkv;
    const int q_per_lane_kvh = r_per_lane * gqa;
    const int n_qtiles = (q_per_lane_kvh + 63) >> 6;
    const int lane_blk = (int)blockIdx.y / n_qtiles;
    const int qt = (int)blockIdx.y - lane_blk * n_qtiles;
    const int sp = (int)blockIdx.z;
    const int row0_lane = lane_blk * r_per_lane;
    if (kvh >= nkv || row0_lane >= rows || sp >= n_splits) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int l_id = row_lane[row0_lane];

    const int first_r = min(r_per_lane - 1, (qt * 64) / gqa);
    const int last_r  = min(r_per_lane - 1, min(q_per_lane_kvh - 1, qt * 64 + 63) / gqa);
    const int p_min_q = row_pos[row0_lane + first_r];
    const int p_max_q = row_pos[row0_lane + last_r];
    const int min_pos_all = (sliding_window > 0 && p_min_q + 1 > sliding_window)
        ? (p_min_q + 1 - sliding_window) : 0;
    const int total = max(0, p_max_q - min_pos_all + 1);
    const int row_splits = min(n_splits, (total < 64) ? 1 : (total < 256) ? 4 : (total < 1024) ? 8 : 16);

    const int qa_qi = qt * 64 + warp * 16 + gid;
    const int qb_qi = qa_qi + 8;
    const bool va = (qa_qi < q_per_lane_kvh);
    const bool vb = (qb_qi < q_per_lane_kvh);
    const int qa_glob = row0_lane + qa_qi / gqa;
    const int qb_glob = row0_lane + qb_qi / gqa;
    const int qa_h = kvh * gqa + (qa_qi % gqa);
    const int qb_h = kvh * gqa + (qb_qi % gqa);

    if (sp >= row_splits) {
        if (n_splits > 1 && tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * rows + qa_glob) * nq + qa_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * rows + qb_glob) * nq + qb_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ __nv_bfloat16 Qs[64][136];
    __shared__ __nv_bfloat16 Ks[16][136];
    __shared__ __nv_bfloat16 Vs[16][136];

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int ql = idx >> 4;
        const int qc = (idx & 15) * 8;
        const int qi = qt * 64 + ql;
        if (qi < q_per_lane_kvh) {
            const int gr = row0_lane + qi / gqa;
            const int gh = kvh * gqa + (qi % gqa);
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * nq + gh) * 128 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int chunk = (total + row_splits - 1) / row_splits;
    const int p_lo = min_pos_all + sp * chunk;
    const int p_hi = min(p_max_q + 1, p_lo + chunk);
    const size_t lane_base = (size_t)l_id * (size_t)kv_cap;
    const float scale_l2 = scale * MG_LOG2E;

    const int qpos_a = va ? row_pos[qa_glob] : -1;
    const int qpos_b = vb ? row_pos[qb_glob] : -1;
    const int min_a = (sliding_window > 0 && qpos_a + 1 > sliding_window) ? (qpos_a + 1 - sliding_window) : 0;
    const int min_b = (sliding_window > 0 && qpos_b + 1 > sliding_window) ? (qpos_b + 1 - sliding_window) : 0;

    float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
    float l_a = 0.0f, l_b = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    const int lm = lane >> 3, lr = lane & 7;
    for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
        const int nt = min(16, p_hi - p0);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ki = warp * 4 + s;
            float kk[4] = {0.f, 0.f, 0.f, 0.f};
            float vv[4] = {0.f, 0.f, 0.f, 0.f};
            if (ki < nt) {
                const int kp = p0 + ki;
                const int slot = (sliding_window > 0) ? (kp % kv_cap) : kp;
                const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
                mg_kv_load_head128(kk, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
                mg_kv_load_head128(vv, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = i * 32 + lane;
                Ks[ki][dim] = __float2bfloat16_rn(kk[i]);
                Vs[ki][dim] = __float2bfloat16_rn(vv[i]);
            }
        }
        __syncthreads();

        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            mg_ldm_x4(a0, a1, a2, a3, &Qs[warp * 16 + (lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
            mg_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
            mg_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
            mg_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
        }

        const int c00 = p0 + 2 * tig, c01 = c00 + 1;
        const int c10 = p0 + 8 + 2 * tig, c11 = c10 + 1;
        s0[0] = (va && c00 < p_hi && c00 >= min_a && c00 <= qpos_a) ? (s0[0] * scale_l2) : -3.402823466e+38f;
        s0[1] = (va && c01 < p_hi && c01 >= min_a && c01 <= qpos_a) ? (s0[1] * scale_l2) : -3.402823466e+38f;
        s1[0] = (va && c10 < p_hi && c10 >= min_a && c10 <= qpos_a) ? (s1[0] * scale_l2) : -3.402823466e+38f;
        s1[1] = (va && c11 < p_hi && c11 >= min_a && c11 <= qpos_a) ? (s1[1] * scale_l2) : -3.402823466e+38f;

        s0[2] = (vb && c00 < p_hi && c00 >= min_b && c00 <= qpos_b) ? (s0[2] * scale_l2) : -3.402823466e+38f;
        s0[3] = (vb && c01 < p_hi && c01 >= min_b && c01 <= qpos_b) ? (s0[3] * scale_l2) : -3.402823466e+38f;
        s1[2] = (vb && c10 < p_hi && c10 >= min_b && c10 <= qpos_b) ? (s1[2] * scale_l2) : -3.402823466e+38f;
        s1[3] = (vb && c11 < p_hi && c11 >= min_b && c11 <= qpos_b) ? (s1[3] * scale_l2) : -3.402823466e+38f;

        float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
            rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
        }
        const float m_new_a = fmaxf(m_a, rmax_a);
        const float m_new_b = fmaxf(m_b, rmax_b);
        const float alpha_a = (m_a > -1e37f) ? exp2f(__fsub_rn(m_a, m_new_a)) : 0.f;
        const float alpha_b = (m_b > -1e37f) ? exp2f(__fsub_rn(m_b, m_new_b)) : 0.f;

        const float p00_a = (s0[0] > -1e37f) ? exp2f(__fsub_rn(s0[0], m_new_a)) : 0.f;
        const float p01_a = (s0[1] > -1e37f) ? exp2f(__fsub_rn(s0[1], m_new_a)) : 0.f;
        const float p10_a = (s1[0] > -1e37f) ? exp2f(__fsub_rn(s1[0], m_new_a)) : 0.f;
        const float p11_a = (s1[1] > -1e37f) ? exp2f(__fsub_rn(s1[1], m_new_a)) : 0.f;

        const float p00_b = (s0[2] > -1e37f) ? exp2f(__fsub_rn(s0[2], m_new_b)) : 0.f;
        const float p01_b = (s0[3] > -1e37f) ? exp2f(__fsub_rn(s0[3], m_new_b)) : 0.f;
        const float p10_b = (s1[2] > -1e37f) ? exp2f(__fsub_rn(s1[2], m_new_b)) : 0.f;
        const float p11_b = (s1[3] > -1e37f) ? exp2f(__fsub_rn(s1[3], m_new_b)) : 0.f;

        float rsum_a = p00_a + p01_a + p10_a + p11_a;
        float rsum_b = p00_b + p01_b + p10_b + p11_b;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
            rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
        }
        l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
        l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
        m_a = m_new_a;
        m_b = m_new_b;

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
            acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
        }

        const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00_a, p01_a);
        const __nv_bfloat162 bf_b0 = __floats2bfloat162_rn(p00_b, p01_b);
        const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10_a, p11_a);
        const __nv_bfloat162 bf_b1 = __floats2bfloat162_rn(p10_b, p11_b);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bf_b0);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bf_a1);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bf_b1);

        #pragma unroll
        for (int dp2 = 0; dp2 < 8; ++dp2) {
            uint32_t vb0a, vb1a, vb0b, vb1b;
            mg_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
            mg_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
            mg_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) {
                float v0 = acc_o[d][0] * inv_la, v1 = acc_o[d][1] * inv_la;
                if (gate) {
                    const uint32_t gu = *reinterpret_cast<const uint32_t*>(&gate[(size_t)qa_glob * gate_stride + (size_t)qa_h * 128 + col]);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                    v0 *= (1.0f / (1.0f + __expf(-gf.x)));
                    v1 *= (1.0f / (1.0f + __expf(-gf.y)));
                }
                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nq + qa_h) * 128 + col]) = __floats2bfloat162_rn(v0, v1);
            }
            if (vb) {
                float v2 = acc_o[d][2] * inv_lb, v3 = acc_o[d][3] * inv_lb;
                if (gate) {
                    const uint32_t gu = *reinterpret_cast<const uint32_t*>(&gate[(size_t)qb_glob * gate_stride + (size_t)qb_h * 128 + col]);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                    v2 *= (1.0f / (1.0f + __expf(-gf.x)));
                    v3 *= (1.0f / (1.0f + __expf(-gf.y)));
                }
                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nq + qb_h) * 128 + col]) = __floats2bfloat162_rn(v2, v3);
            }
        }
    } else {
        const size_t oa_base = (((size_t)sp * rows + qa_glob) * nq + qa_h) * 128;
        const size_t ob_base = (((size_t)sp * rows + qb_glob) * nq + qb_h) * 128;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&part_o[oa_base + col]) = make_float2(acc_o[d][0], acc_o[d][1]);
            if (vb) *reinterpret_cast<float2*>(&part_o[ob_base + col]) = make_float2(acc_o[d][2], acc_o[d][3]);
        }
        if (tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * rows + qa_glob) * nq + qa_h) * 2;
                part_lse[idx + 0] = m_a;
                part_lse[idx + 1] = l_a;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * rows + qb_glob) * nq + qb_h) * 2;
                part_lse[idx + 0] = m_b;
                part_lse[idx + 1] = l_b;
            }
        }
    }
}

// 3. Exact FP32 Prefill Attention + Sigmoid Gate
extern "C" __global__ __launch_bounds__(32) void mg_attn_prefill_exact(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ gate,
        const int* __restrict__ row_pos,
        const int* __restrict__ row_lane,
        const int* __restrict__ q_to_kvh,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int nq, int nkv, int gate_stride, int kv_cap, int sliding_window,
        int kv_mode, float scale) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (h >= nq || row >= rows) return;

    const int q_pos = row_pos[row];
    const int l_id  = row_lane[row];
    const int kvh   = q_to_kvh[h];
    const int min_pos = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;

    const float scale_l2 = scale * MG_LOG2E;
    const __nv_bfloat16* qv = q + ((size_t)row * nq + h) * 128;
    float qr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = __bfloat162float(qv[i * 32 + lane]) * scale_l2;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    const size_t lane_base = (size_t)l_id * kv_cap;
    for (int p = min_pos; p <= q_pos; ++p) {
        const int slot = (sliding_window > 0) ? (p % kv_cap) : p;
        const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
        float kv_k[4], kv_v[4];
        mg_kv_load_head128(kv_k, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
        mg_kv_load_head128(kv_v, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);

        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = __fmaf_rn(qr[i], kv_k[i], dot);
        const float score = mg_warp_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? exp2f(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = exp2f(__fsub_rn(score, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(acc[i], alpha, __fmul_rn(beta, kv_v[i]));
    }

    const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
    const size_t dst_off = ((size_t)row * nq + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = __fmul_rn(acc[i], inv_l);
        if (gate) {
            const float g = __bfloat162float(gate[(size_t)row * gate_stride + (size_t)h * 128 + i * 32 + lane]);
            v *= (1.0f / (1.0f + __expf(-g)));
        }
        out_bf16[dst_off + i * 32 + lane] = __float2bfloat16_rn(v);
    }
}

// 4. GQA-Grouped SMEM FlashAttention-2 Prefill (`m16n8k16` + `ldmatrix.x4` + `exp2f` + Sigmoid Gate)
//    Shares one KV tile in SMEM across `GH = min(8, gqa)` Q-heads (up to 8x KV DRAM & dequant reduction!).
//    Supports `GH=8, MT=1` (`BM=16`) when `gqa>=8`, and `GH=4, MT=2` (`BM=32`) when `gqa==4` (TP=8),
//    plus per-head fallback for uneven GQA ratios (`TP=3/6`).
extern "C" __global__ __launch_bounds__(256) void mg_attn_prefill_tc(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_bf16,
        const __nv_bfloat16* __restrict__ v_bf16,
        const uint8_t* __restrict__ k_u8,
        const uint8_t* __restrict__ v_u8,
        const uint8_t* __restrict__ k_meta,
        const uint8_t* __restrict__ v_meta,
        const float* __restrict__ k_f32,
        const float* __restrict__ v_f32,
        const __nv_bfloat16* __restrict__ gate,
        const int* __restrict__ row_pos,
        int l_id,
        const int* __restrict__ q_to_kvh,
        __nv_bfloat16* __restrict__ out_bf16,
        int rows, int nq, int nkv, int gate_stride, int kv_cap, int sliding_window,
        int kv_mode, float scale) {
    MG_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int lm = lane >> 3, lr = lane & 7;
    const float scale_l2 = scale * MG_LOG2E;
    const size_t lane_base = (size_t)l_id * kv_cap;

    const bool can_grp8 = ((nq % nkv) == 0) && ((nq / nkv) >= 8);
    const bool can_grp4 = ((nq % nkv) == 0) && ((nq / nkv) == 4);

    __shared__ __nv_bfloat16 Qs[8][16][136];
    __shared__ __nv_bfloat16 Ks[16][136];
    __shared__ __nv_bfloat16 Vs[16][136];

    if (can_grp8 || can_grp4) {
        const int gqa = nq / nkv;
        const int mt = can_grp8 ? 1 : 2;
        const int gh = can_grp8 ? 8 : 4;
        const int r_cta = (int)blockIdx.y * (mt * 16);
        const int h_grp = (int)blockIdx.x;
        const int h0 = h_grp * gh;
        if (h0 >= nq || r_cta >= rows) return;

        const int kvh = h0 / gqa;
        const int hw = can_grp8 ? warp : (warp >> 1);
        const int mw = can_grp8 ? 0 : (warp & 1);
        const int h = h0 + hw;
        const int r_warp = r_cta + mw * 16;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int qr = s * 2 + (lane >> 4);
            const int qc = (lane & 15) * 8;
            const int gr = r_warp + qr;
            if (gr < rows && h < nq) {
                *reinterpret_cast<uint4*>(&Qs[warp][qr][qc]) = __ldg(
                    reinterpret_cast<const uint4*>(q + ((size_t)gr * nq + h) * 128 + qc));
            } else {
                *reinterpret_cast<uint4*>(&Qs[warp][qr][qc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int first_q_pos = row_pos[r_cta];
        const int last_valid_r = min(rows - 1, r_cta + mt * 16 - 1);
        const int max_q_pos = row_pos[last_valid_r];
        const int p_start = (sliding_window > 0 && first_q_pos + 1 > sliding_window)
            ? ((first_q_pos + 1 - sliding_window) & ~15)
            : 0;
        const int p_end = max_q_pos + 1;

        const int qa_local = gid, qb_local = gid + 8;
        const int qa_glob = r_warp + qa_local, qb_glob = r_warp + qb_local;
        const int qpos_a = (qa_glob < rows) ? row_pos[qa_glob] : -1;
        const int qpos_b = (qb_glob < rows) ? row_pos[qb_glob] : -1;
        const int min_a = (sliding_window > 0 && qpos_a + 1 > sliding_window) ? (qpos_a + 1 - sliding_window) : 0;
        const int min_b = (sliding_window > 0 && qpos_b + 1 > sliding_window) ? (qpos_b + 1 - sliding_window) : 0;

        float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
        float l_a = 0.0f, l_b = 0.0f;
        float acc_o[16][4];
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
        }

        for (int p0 = p_start; p0 < p_end; p0 += 16) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int ki = warp * 2 + s;
                const int kp = p0 + ki;
                float kk[4] = {0.f, 0.f, 0.f, 0.f};
                float vv[4] = {0.f, 0.f, 0.f, 0.f};
                if (kp < p_end) {
                    const int slot = (sliding_window > 0) ? (kp % kv_cap) : kp;
                    const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
                    mg_kv_load_head128(kk, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
                    mg_kv_load_head128(vv, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int dim = i * 32 + lane;
                    Ks[ki][dim] = __float2bfloat16_rn(kk[i]);
                    Vs[ki][dim] = __float2bfloat16_rn(vv[i]);
                }
            }
            __syncthreads();

            if (r_warp < rows && h < nq) {
                float s0[4] = {0.f, 0.f, 0.f, 0.f};
                float s1[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                    mg_ldm_x4(a0, a1, a2, a3, &Qs[warp][(lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
                    mg_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
                    mg_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
                    mg_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
                }

                const int c00 = p0 + 2 * tig, c01 = c00 + 1;
                const int c10 = p0 + 8 + 2 * tig, c11 = c10 + 1;
                s0[0] = (qa_glob < rows && c00 >= min_a && c00 <= qpos_a) ? (s0[0] * scale_l2) : -3.402823466e+38f;
                s0[1] = (qa_glob < rows && c01 >= min_a && c01 <= qpos_a) ? (s0[1] * scale_l2) : -3.402823466e+38f;
                s1[0] = (qa_glob < rows && c10 >= min_a && c10 <= qpos_a) ? (s1[0] * scale_l2) : -3.402823466e+38f;
                s1[1] = (qa_glob < rows && c11 >= min_a && c11 <= qpos_a) ? (s1[1] * scale_l2) : -3.402823466e+38f;

                s0[2] = (qb_glob < rows && c00 >= min_b && c00 <= qpos_b) ? (s0[2] * scale_l2) : -3.402823466e+38f;
                s0[3] = (qb_glob < rows && c01 >= min_b && c01 <= qpos_b) ? (s0[3] * scale_l2) : -3.402823466e+38f;
                s1[2] = (qb_glob < rows && c10 >= min_b && c10 <= qpos_b) ? (s1[2] * scale_l2) : -3.402823466e+38f;
                s1[3] = (qb_glob < rows && c11 >= min_b && c11 <= qpos_b) ? (s1[3] * scale_l2) : -3.402823466e+38f;

                float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
                    rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
                }
                const float m_new_a = fmaxf(m_a, rmax_a);
                const float m_new_b = fmaxf(m_b, rmax_b);
                const float alpha_a = (m_a > -1e37f) ? exp2f(__fsub_rn(m_a, m_new_a)) : 0.f;
                const float alpha_b = (m_b > -1e37f) ? exp2f(__fsub_rn(m_b, m_new_b)) : 0.f;

                const float p00_a = (s0[0] > -1e37f) ? exp2f(__fsub_rn(s0[0], m_new_a)) : 0.f;
                const float p01_a = (s0[1] > -1e37f) ? exp2f(__fsub_rn(s0[1], m_new_a)) : 0.f;
                const float p10_a = (s1[0] > -1e37f) ? exp2f(__fsub_rn(s1[0], m_new_a)) : 0.f;
                const float p11_a = (s1[1] > -1e37f) ? exp2f(__fsub_rn(s1[1], m_new_a)) : 0.f;

                const float p00_b = (s0[2] > -1e37f) ? exp2f(__fsub_rn(s0[2], m_new_b)) : 0.f;
                const float p01_b = (s0[3] > -1e37f) ? exp2f(__fsub_rn(s0[3], m_new_b)) : 0.f;
                const float p10_b = (s1[2] > -1e37f) ? exp2f(__fsub_rn(s1[2], m_new_b)) : 0.f;
                const float p11_b = (s1[3] > -1e37f) ? exp2f(__fsub_rn(s1[3], m_new_b)) : 0.f;

                float rsum_a = p00_a + p01_a + p10_a + p11_a;
                float rsum_b = p00_b + p01_b + p10_b + p11_b;
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
                    rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
                }
                l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
                l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
                m_a = m_new_a;
                m_b = m_new_b;

                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
                    acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
                }

                const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00_a, p01_a);
                const __nv_bfloat162 bf_b0 = __floats2bfloat162_rn(p00_b, p01_b);
                const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10_a, p11_a);
                const __nv_bfloat162 bf_b1 = __floats2bfloat162_rn(p10_b, p11_b);
                const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bf_b0);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bf_a1);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bf_b1);

                #pragma unroll
                for (int dp2 = 0; dp2 < 8; ++dp2) {
                    uint32_t vb0a, vb1a, vb0b, vb1b;
                    mg_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
                    mg_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
                    mg_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
                }
            }
            __syncthreads();
        }

        if (r_warp < rows && h < nq) {
            const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
            const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int col = d * 8 + 2 * tig;
                if (qa_glob < rows) {
                    float v0 = acc_o[d][0] * inv_la, v1 = acc_o[d][1] * inv_la;
                    if (gate) {
                        const uint32_t gu = *reinterpret_cast<const uint32_t*>(
                            &gate[(size_t)qa_glob * gate_stride + (size_t)h * 128 + col]);
                        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                        v0 *= (1.0f / (1.0f + __expf(-gf.x)));
                        v1 *= (1.0f / (1.0f + __expf(-gf.y)));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nq + h) * 128 + col]) = __floats2bfloat162_rn(v0, v1);
                }
                if (qb_glob < rows) {
                    float v2 = acc_o[d][2] * inv_lb, v3 = acc_o[d][3] * inv_lb;
                    if (gate) {
                        const uint32_t gu = *reinterpret_cast<const uint32_t*>(
                            &gate[(size_t)qb_glob * gate_stride + (size_t)h * 128 + col]);
                        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                        v2 *= (1.0f / (1.0f + __expf(-gf.x)));
                        v3 *= (1.0f / (1.0f + __expf(-gf.y)));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nq + h) * 128 + col]) = __floats2bfloat162_rn(v2, v3);
                }
            }
        }
        return;
    }

    // Uneven GQA fallback (e.g. TP=3/6): grid = (nq, ceil(rows / 64), 1), 4 warps x 16 rows
    const int h = (int)blockIdx.x;
    const int r_cta = (int)blockIdx.y * 64;
    if (h >= nq || r_cta >= rows || warp >= 4) return;
    const int r_warp = r_cta + warp * 16;
    const int kvh = q_to_kvh[h];

    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int qr = idx >> 4;
        const int qc = (idx & 15) * 8;
        const int gr = r_cta + qr;
        if (gr < rows) {
            *reinterpret_cast<uint4*>(&Qs[qr >> 4][qr & 15][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * nq + h) * 128 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[qr >> 4][qr & 15][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int first_q_pos = row_pos[r_cta];
    const int last_valid_r = min(rows - 1, r_cta + 63);
    const int max_q_pos = row_pos[last_valid_r];
    const int p_start = (sliding_window > 0 && first_q_pos + 1 > sliding_window)
        ? ((first_q_pos + 1 - sliding_window) & ~15)
        : 0;
    const int p_end = max_q_pos + 1;

    const int qa_glob = r_warp + gid, qb_glob = r_warp + 8 + gid;
    const int qpos_a = (qa_glob < rows) ? row_pos[qa_glob] : -1;
    const int qpos_b = (qb_glob < rows) ? row_pos[qb_glob] : -1;
    const int min_a = (sliding_window > 0 && qpos_a + 1 > sliding_window) ? (qpos_a + 1 - sliding_window) : 0;
    const int min_b = (sliding_window > 0 && qpos_b + 1 > sliding_window) ? (qpos_b + 1 - sliding_window) : 0;

    float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
    float l_a = 0.0f, l_b = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    for (int p0 = p_start; p0 < p_end; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ki = warp * 4 + s;
            const int kp = p0 + ki;
            float kk[4] = {0.f, 0.f, 0.f, 0.f};
            float vv[4] = {0.f, 0.f, 0.f, 0.f};
            if (kp < p_end) {
                const int slot = (sliding_window > 0) ? (kp % kv_cap) : kp;
                const size_t h_idx = (lane_base + (size_t)slot) * (size_t)nkv + (size_t)kvh;
                mg_kv_load_head128(kk, k_bf16, k_u8, k_meta, k_f32, h_idx, kv_mode, lane);
                mg_kv_load_head128(vv, v_bf16, v_u8, v_meta, v_f32, h_idx, kv_mode, lane);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = i * 32 + lane;
                Ks[ki][dim] = __float2bfloat16_rn(kk[i]);
                Vs[ki][dim] = __float2bfloat16_rn(vv[i]);
            }
        }
        __syncthreads();

        if (r_warp < rows) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                mg_ldm_x4(a0, a1, a2, a3, &Qs[warp][(lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
                mg_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
                mg_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
                mg_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
            }

            const int c00 = p0 + 2 * tig, c01 = c00 + 1;
            const int c10 = p0 + 8 + 2 * tig, c11 = c10 + 1;
            s0[0] = (qa_glob < rows && c00 >= min_a && c00 <= qpos_a) ? (s0[0] * scale_l2) : -3.402823466e+38f;
            s0[1] = (qa_glob < rows && c01 >= min_a && c01 <= qpos_a) ? (s0[1] * scale_l2) : -3.402823466e+38f;
            s1[0] = (qa_glob < rows && c10 >= min_a && c10 <= qpos_a) ? (s1[0] * scale_l2) : -3.402823466e+38f;
            s1[1] = (qa_glob < rows && c11 >= min_a && c11 <= qpos_a) ? (s1[1] * scale_l2) : -3.402823466e+38f;

            s0[2] = (qb_glob < rows && c00 >= min_b && c00 <= qpos_b) ? (s0[2] * scale_l2) : -3.402823466e+38f;
            s0[3] = (qb_glob < rows && c01 >= min_b && c01 <= qpos_b) ? (s0[3] * scale_l2) : -3.402823466e+38f;
            s1[2] = (qb_glob < rows && c10 >= min_b && c10 <= qpos_b) ? (s1[2] * scale_l2) : -3.402823466e+38f;
            s1[3] = (qb_glob < rows && c11 >= min_b && c11 <= qpos_b) ? (s1[3] * scale_l2) : -3.402823466e+38f;

            float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
                rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
            }
            const float m_new_a = fmaxf(m_a, rmax_a);
            const float m_new_b = fmaxf(m_b, rmax_b);
            const float alpha_a = (m_a > -1e37f) ? exp2f(__fsub_rn(m_a, m_new_a)) : 0.f;
            const float alpha_b = (m_b > -1e37f) ? exp2f(__fsub_rn(m_b, m_new_b)) : 0.f;

            const float p00_a = (s0[0] > -1e37f) ? exp2f(__fsub_rn(s0[0], m_new_a)) : 0.f;
            const float p01_a = (s0[1] > -1e37f) ? exp2f(__fsub_rn(s0[1], m_new_a)) : 0.f;
            const float p10_a = (s1[0] > -1e37f) ? exp2f(__fsub_rn(s1[0], m_new_a)) : 0.f;
            const float p11_a = (s1[1] > -1e37f) ? exp2f(__fsub_rn(s1[1], m_new_a)) : 0.f;

            const float p00_b = (s0[2] > -1e37f) ? exp2f(__fsub_rn(s0[2], m_new_b)) : 0.f;
            const float p01_b = (s0[3] > -1e37f) ? exp2f(__fsub_rn(s0[3], m_new_b)) : 0.f;
            const float p10_b = (s1[2] > -1e37f) ? exp2f(__fsub_rn(s1[2], m_new_b)) : 0.f;
            const float p11_b = (s1[3] > -1e37f) ? exp2f(__fsub_rn(s1[3], m_new_b)) : 0.f;

            float rsum_a = p00_a + p01_a + p10_a + p11_a;
            float rsum_b = p00_b + p01_b + p10_b + p11_b;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
                rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
            }
            l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
            l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
            m_a = m_new_a;
            m_b = m_new_b;

            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
                acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
            }

            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00_a, p01_a);
            const __nv_bfloat162 bf_b0 = __floats2bfloat162_rn(p00_b, p01_b);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10_a, p11_a);
            const __nv_bfloat162 bf_b1 = __floats2bfloat162_rn(p10_b, p11_b);
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bf_b0);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bf_a1);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bf_b1);

            #pragma unroll
            for (int dp2 = 0; dp2 < 8; ++dp2) {
                uint32_t vb0a, vb1a, vb0b, vb1b;
                mg_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
                mg_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
                mg_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
            }
        }
        __syncthreads();
    }

    if (r_warp < rows) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (qa_glob < rows) {
                float v0 = acc_o[d][0] * inv_la, v1 = acc_o[d][1] * inv_la;
                if (gate) {
                    const uint32_t gu = *reinterpret_cast<const uint32_t*>(
                        &gate[(size_t)qa_glob * gate_stride + (size_t)h * 128 + col]);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                    v0 *= (1.0f / (1.0f + __expf(-gf.x)));
                    v1 *= (1.0f / (1.0f + __expf(-gf.y)));
                }
                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nq + h) * 128 + col]) = __floats2bfloat162_rn(v0, v1);
            }
            if (qb_glob < rows) {
                float v2 = acc_o[d][2] * inv_lb, v3 = acc_o[d][3] * inv_lb;
                if (gate) {
                    const uint32_t gu = *reinterpret_cast<const uint32_t*>(
                        &gate[(size_t)qb_glob * gate_stride + (size_t)h * 128 + col]);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
                    v2 *= (1.0f / (1.0f + __expf(-gf.x)));
                    v3 *= (1.0f / (1.0f + __expf(-gf.y)));
                }
                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nq + h) * 128 + col]) = __floats2bfloat162_rn(v2, v3);
            }
        }
    }
}
