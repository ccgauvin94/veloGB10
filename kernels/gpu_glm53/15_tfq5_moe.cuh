#pragma once
// gpu_glm53/15_tfq5_moe.cuh — Variable-Rate Per-Expert Asymmetric `TFQ5` (`PWV5-2048` + `TFP5` v5)
// Blackwell SM121a Grouped Tensor-Core MoE Kernels for `GLM-5.3-Flash-VeloQ1` (and GLM-5.3 VeloQ1):
//   - Heterogeneous per-expert & per-projection `rate_x2 in {3, 4, 5, 6, 7, 8}` (`1.5..4.0 bpw`),
//     with ALL 6 rates (including `7` for T2 down_proj!) fully unrolled!
//   - Exact GLM-5.3 clamped SwiGLU (`swiglu_limit = 10.0` on Flash; unclamped when `<= 0.0`)
//   - TP-sharded experts (`i_local = moe_intermediate_size / W`, strict 1.000x load balance across TP1/2/4/8!)
//   - Decode / Verify (`M = 1..16`, FP16 TC `m16n8k16`, double-buffered SMEM 3 CTAs/SM, double-prefetched):
//       1. `glm53_tfq5_moe_plan_dec`        : parallel warp-scan 16-row tile planner (~0.5 us)
//       2. `glm53_tfq5_moe_prep_w13`        : fused w1/w3 `su * x -> FWHT-128 -> amax -> FP16`
//       3. `glm53_tfq5_moe_w13_grouped`     : variable-rate w1+w3 (`blockIdx.z in {0,1}`), persistent tiles
//       4. `glm53_tfq5_moe_swiglu_prep_w2`  : fused `FWHT-128*sv -> clamped SwiGLU -> *w2_su -> FWHT-128 -> FP16`
//       5. `glm53_tfq5_moe_w2_grouped`      : variable-rate w2, persistent tiles
//       6. `glm53_tfq5_moe_post_reduce_bf16`: deterministic `FWHT-128*w2_sv*topk_w` + optional `shared_out` -> BF16
//   - Wide Prefill (`M > 16`, dual K9 narrow BM=16 3-CTA/SM + wide BM=64 2-CTA/SM FP8 E4M3 TC `m16n8k32`):
//       7. `glm53_tfq5_moe_plan_w64`        : parallel warp-scan 64-slot planner
//       8. `glm53_tfq5_moe_prep_w13_fp8`    : pre-swizzled E4M3 `su * x -> FWHT-128`
//       9. `glm53_tfq5_moe_w13_narrow_fp8`  : len <= 16 sparse-tile FP8 TC w1+w3 (3 CTAs/SM)
//      10. `glm53_tfq5_moe_w13_wide_fp8`    : len >= min_len BM=64 FP8 TC w1+w3 (2 CTAs/SM)
//      11. `glm53_tfq5_moe_swiglu_prep_w2_fp8`: fused clamped SwiGLU -> pre-swizzled E4M3 mid_fp8
//      12. `glm53_tfq5_moe_w2_narrow_fp8`   : len <= 16 sparse-tile FP8 TC w2 (3 CTAs/SM)
//      13. `glm53_tfq5_moe_w2_wide_fp8`     : len >= min_len BM=64 FP8 TC w2 (2 CTAs/SM)
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`GLM53_PDL_ENTRY()`).

#include <cuda_fp8.h>

// ---- 1. Strided Warp FWHT-128 (`lane + {0, 32, 64, 96}`) --------------------
__device__ __forceinline__ void glm53_tfq5_fwht128_warp(float4& v) {
    {
        const float a0 = __fadd_rn(v.x, v.y), a1 = __fsub_rn(v.x, v.y);
        const float a2 = __fadd_rn(v.z, v.w), a3 = __fsub_rn(v.z, v.w);
        v.x = __fadd_rn(a0, a2);
        v.y = __fadd_rn(a1, a3);
        v.z = __fsub_rn(a0, a2);
        v.w = __fsub_rn(a1, a3);
    }
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool neg = (lane & (unsigned)d) != 0u;
        v.x = neg ? __fsub_rn(ox, v.x) : __fadd_rn(v.x, ox);
        v.y = neg ? __fsub_rn(oy, v.y) : __fadd_rn(v.y, oy);
        v.z = neg ? __fsub_rn(oz, v.z) : __fadd_rn(v.z, oz);
        v.w = neg ? __fsub_rn(ow, v.w) : __fadd_rn(v.w, ow);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v.x = __fmul_rn(v.x, INV_SQRT128);
    v.y = __fmul_rn(v.y, INV_SQRT128);
    v.z = __fmul_rn(v.z, INV_SQRT128);
    v.w = __fmul_rn(v.w, INV_SQRT128);
}

// ---- 2. Coalesced 1-Load Cache-Streaming + Warp-Shuffle 32-Bit PWV5 Decoders ----
__device__ __forceinline__ uint32_t glm53_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t glm53_tfq5_load_w_cs(
        const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? glm53_tfq5_ld_cs_u32(&w[lane]) : 0u;
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t glm53_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
    if constexpr (SH == 48u) {
        return hi32 >> 16;
    } else if constexpr (SH == 40u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH == 32u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH > 32u) {
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else if constexpr (SH == 16u) {
        return lo32 >> 16;
    } else if constexpr (SH == 8u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH == 0u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH < 16u) {
        return (lo32 >> SH) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t glm53_tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

template <int RATE_X2>
struct Glm53Tfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;

    uint32_t src0, src1, src2;
    uint32_t off;
    bool widx_eq0, widx_le_nw, widx1_le_nw, widx2_le_nw;

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        src0 = (widx > 0u) ? (widx - 1u) : 0u;
        src1 = (widx < NW) ? widx : 0u;
        src2 = (widx + 1u < NW) ? (widx + 1u) : 0u;
        widx_eq0    = (widx == 0u);
        widx_le_nw  = (widx <= NW);
        widx1_le_nw = ((widx + 1u) <= NW);
        widx2_le_nw = ((widx + 2u) <= NW);
    }
};

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_extract_states_shfl(
        uint32_t w_reg, const Glm53Tfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = Glm53Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (Glm53Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = glm53_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = glm53_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = glm53_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = glm53_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = glm53_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = glm53_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = glm53_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = glm53_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_unpack_lane_fp16(
        uint32_t w_reg,
        const uint16_t* __restrict__ sm_lut, const Glm53Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = glm53_tfq5_pack_u16(h0, h1);
    b1_lo = glm53_tfq5_pack_u16(h2, h3);
    b0_hi = glm53_tfq5_pack_u16(h4, h5);
    b1_hi = glm53_tfq5_pack_u16(h6, h7);
}

__device__ __forceinline__ uint32_t glm53_tfq5_pack4_u8(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_decode_b_e4m3_pair(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut8, const Glm53Tfq5LaneMeta<RATE_X2>& lm, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    const uint32_t w_reg0 = glm53_tfq5_load_w_cs<RATE_X2>(w0, lane);
    const uint32_t w_reg1 = glm53_tfq5_load_w_cs<RATE_X2>(w1, lane);
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = glm53_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = glm53_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = glm53_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = glm53_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

__device__ __forceinline__ void glm53_tfq5_mma_f16_16x16x16(
        float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane, const Glm53Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& pf0, uint32_t& pf1,
        const uint32_t* __restrict__ W_next_blk) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    // Unroll ALL rates 3..=8 (including 7, used heavily on GLM-5.3 T2 down_proj!)
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t pf2 = 0u;
        if (tc8 + 2u < 8u) {
            pf2 = glm53_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
        } else if (W_next_blk != nullptr) {
            pf2 = glm53_tfq5_load_w_cs<RATE_X2>(W_next_blk + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        glm53_tfq5_unpack_lane_fp16<RATE_X2>(pf0, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        glm53_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        pf0 = pf1;
        pf1 = pf2;
    }
}

// Fast-path switch prioritizing GLM-5.3-Flash VeloQ1-2.25 hot rates (`4`, `5`, `6`) while covering all `3..=8`.
#define GLM53_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        const uint32_t _rx2 = (uint32_t)(RATE_EXPR); \
        if (_rx2 == 4u) { constexpr int R__ = 4; __VA_ARGS__; } \
        else if (_rx2 == 5u) { constexpr int R__ = 5; __VA_ARGS__; } \
        else if (_rx2 == 6u) { constexpr int R__ = 6; __VA_ARGS__; } \
        else { \
            switch (_rx2) { \
                case 3u: { constexpr int R__ = 3; __VA_ARGS__; break; } \
                case 7u: { constexpr int R__ = 7; __VA_ARGS__; break; } \
                default: { constexpr int R__ = 8; __VA_ARGS__; break; } \
            } \
        } \
    } while (0)

// =============================================================================
// 3. Decode / Verify Path (`M = 1..16`, FP16 TC `m16n8k16`)
// =============================================================================

// 3.0 Parallel warp-scan tile planner for up to 512 experts (covers 256 & 288 cleanly!).
//     grid: (1, 1, 1), block: 256
template <int TILE_M>
__device__ __forceinline__ void glm53_tfq5_moe_plan_impl(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    const int n_loc = e1 - e0;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_loc; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    const int n_chunks = (n_loc + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_loc) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + TILE_M - 1) / TILE_M;
        int inc_c = cnt;
        int inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_loc) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_loc; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += TILE_M) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < TILE_M) ? (cnt - st) : TILE_M;
                    tile_loc[tbase] = loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_plan_dec(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    GLM53_PDL_ENTRY();
    glm53_tfq5_moe_plan_impl<16>(topk_ids, sorted_pairs, tile_loc, tile_start, tile_len, out_ntiles, total_pairs, e0, e1, max_tiles);
}

extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_plan_w64(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    GLM53_PDL_ENTRY();
    glm53_tfq5_moe_plan_impl<64>(topk_ids, sorted_pairs, tile_loc, tile_start, tile_len, out_ntiles, total_pairs, e0, e1, max_tiles);
}

// 3a. Pre-rotate `x * su -> FWHT-128 -> amax scale -> FP16 x_rot` ONCE per active (tile, bc, is_w3).
//     grid: (H / 128, grid_tiles, 2), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_prep_w13(
        const __nv_bfloat16* __restrict__ x_in,      // [M, H]
        const uint16_t* __restrict__ w1_su,          // [n_local * H] FP16
        const uint16_t* __restrict__ w3_su,          // [n_local * H] FP16
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ out1_rot,               // [M * topk, H] FP16
        __half* __restrict__ out3_rot,               // [M * topk, H] FP16
        float* __restrict__ out1_sc,                 // [M * topk, H / 128] F32
        float* __restrict__ out3_sc,                 // [M * topk, H / 128] F32
        int topk, int H) {
    GLM53_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    const int bc = (int)blockIdx.x;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ __half sm_su[128];
    __half* dst_base = is_w3 ? out3_rot : out1_rot;
    float* sc_base = is_w3 ? out3_sc : out1_sc;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * H + bc * 128;
        if (tid < 128u) {
            const uint16_t raw = __ldg(&su_src[tid]);
            sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        __syncthreads();

        const float su0 = __half2float(sm_su[lane +  0u]);
        const float su1 = __half2float(sm_su[lane + 32u]);
        const float su2 = __half2float(sm_su[lane + 64u]);
        const float su3 = __half2float(sm_su[lane + 96u]);

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const int row = pair / topk;
            const __nv_bfloat16* xr = x_in + (size_t)row * H + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            glm53_tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = glm53_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
            __half* dst = dst_base + (size_t)pair * H + bc * 128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

__device__ __forceinline__ uint4 glm53_tfq5_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ST-MOE-056: 128-bit LDG.E.CS.128 coalesced half-block register staging + direct SMEM unpack.
template <int RATE_X2>
struct Glm53Tfq5HalfReg { uint4 r0; };
template <> struct Glm53Tfq5HalfReg<9>  { uint4 r0, r1; };
template <> struct Glm53Tfq5HalfReg<10> { uint4 r0, r1; };

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_load_half_reg(
        const uint32_t* __restrict__ g_src, uint32_t tid, Glm53Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    if ((reinterpret_cast<uintptr_t>(g_src) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(g_src);
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = glm53_tfq5_ld_cs_u4(&s4[tid]);
        } else {
            reg.r0 = glm53_tfq5_ld_cs_u4(&s4[tid]);
            if (tid + 256u < HALF_U4) reg.r1 = glm53_tfq5_ld_cs_u4(&s4[tid + 256u]);
        }
    } else {
        auto ld4 = [&](uint32_t idx) -> uint4 {
            const uint32_t* p = g_src + (idx << 2);
            return make_uint4(glm53_tfq5_ld_cs_u32(p + 0u), glm53_tfq5_ld_cs_u32(p + 1u),
                              glm53_tfq5_ld_cs_u32(p + 2u), glm53_tfq5_ld_cs_u32(p + 3u));
        };
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = ld4(tid);
        } else {
            reg.r0 = ld4(tid);
            if (tid + 256u < HALF_U4) reg.r1 = ld4(tid + 256u);
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_store_half_smem(
        uint32_t* __restrict__ sm_dst, uint32_t tid, const Glm53Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    uint4* d4 = reinterpret_cast<uint4*>(sm_dst);
    if constexpr (HALF_U4 <= 256u) {
        if (tid < HALF_U4) d4[tid] = reg.r0;
    } else {
        d4[tid] = reg.r0;
        if (tid + 256u < HALF_U4) d4[tid + 256u] = reg.r1;
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_unpack_fp16_smem(
        const uint32_t* __restrict__ wp, const uint16_t* __restrict__ sm_lut,
        const Glm53Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = Glm53Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? wp[lm.src0] : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? wp[lm.src1] : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (Glm53Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t t2 = lm.widx2_le_nw ? wp[lm.src2] : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    const uint32_t s0 = glm53_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    const uint32_t s1 = glm53_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    const uint32_t s2 = glm53_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    const uint32_t s3 = glm53_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    const uint32_t s4 = glm53_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    const uint32_t s5 = glm53_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    const uint32_t s6 = glm53_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    const uint32_t s7 = glm53_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
    b0_lo = glm53_tfq5_pack_u16(sm_lut[(s0 * 0x61C88647u) >> 21], sm_lut[(s1 * 0x61C88647u) >> 21]);
    b1_lo = glm53_tfq5_pack_u16(sm_lut[(s2 * 0x61C88647u) >> 21], sm_lut[(s3 * 0x61C88647u) >> 21]);
    b0_hi = glm53_tfq5_pack_u16(sm_lut[(s4 * 0x61C88647u) >> 21], sm_lut[(s5 * 0x61C88647u) >> 21]);
    b1_hi = glm53_tfq5_pack_u16(sm_lut[(s6 * 0x61C88647u) >> 21], sm_lut[(s7 * 0x61C88647u) >> 21]);
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_mma_half_fp16_smem(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_sm,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t kc_base, uint32_t warp, uint32_t lane, const Glm53Tfq5LaneMeta<RATE_X2>& lm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t* wp = W_sm + (8u * t + warp) * TW;
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        glm53_tfq5_unpack_fp16_smem<RATE_X2>(wp, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        glm53_tfq5_mma_f16_16x16x16(blk_acc, sm_a, kc_base + t * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

struct alignas(16) Glm53Tfq5DecSm {
    uint16_t    lut[2048];
    float       a_scale[2][16];
    int         pairs[16];
    __half      a[2][16 * 136];
    alignas(16) uint32_t w[2][32 * 40];
};

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_grouped_proj_persistent(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ x_rot,
        const float* __restrict__ x_sc,
        int len, int br, int N, int K,
        float* __restrict__ C_raw,
        Glm53Tfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    Glm53Tfq5HalfReg<RATE_X2> hreg;
    if (nbc > 0) {
        glm53_tfq5_load_half_reg<RATE_X2>(W_rb, tid, hreg);
    }

    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.a[stg];
        float* sm_sc = sm.a_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = x_sc[(size_t)pair * nbc + bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(x_rot + (size_t)pair * K + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
        }
        glm53_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        glm53_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        glm53_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        glm53_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            glm53_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        glm53_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }

    const int off128 = br * 128;
    if ((int)r_lo < len) {
        const int p0 = sm.pairs[r_lo];
        float* dst = C_raw + (size_t)p0 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if ((int)r_hi < len) {
        const int p1 = sm.pairs[r_hi];
        float* dst = C_raw + (size_t)p1 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

// 3b. Grouped Variable-Rate TFQ5 w1+w3 (`blockIdx.z == 0 -> w1`, `1 -> w3`, persistent tile stride).
//     grid: (I / 128, grid_tiles, 2), block: 256
extern "C" __global__ __launch_bounds__(256, 3) void glm53_tfq5_moe_w13_grouped(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_rot,    const float* __restrict__ A1_sc,
        const __half* __restrict__ A3_rot,    const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int H) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int is_w3 = (int)blockIdx.z;
    const int nbr = I >> 7, nbc = H >> 7;
    const __half* x_rot = is_w3 ? A3_rot : A1_rot;
    const float* x_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
        const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
        GLM53_TFQ5_SWITCH_RATE(rx2,
            glm53_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, x_rot, x_sc, len, br, I, H, C_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3c. Fused `FWHT-128(g)*w1_sv`, `FWHT-128(u)*w3_sv` -> clamped SwiGLU -> BF16 -> `*w2_su` -> `FWHT-128` -> FP16 + scale.
//     grid: (I / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_swiglu_prep_w2(
        const float* __restrict__ g_raw,      // [M * topk, I]
        const float* __restrict__ u_raw,      // [M * topk, I]
        const uint16_t* __restrict__ w1_sv,   // [n_local * I] FP16
        const uint16_t* __restrict__ w3_sv,   // [n_local * I] FP16
        const uint16_t* __restrict__ w2_su,   // [n_local * I] FP16
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ mid_rot,         // [M * topk, I] FP16
        float* __restrict__ mid_sc,           // [M * topk, I / 128] F32
        int I, float swiglu_limit) {
    GLM53_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int off128 = br * 128;
    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        if (tid < 128u) {
            const size_t idx = (size_t)loc * I + off128 + (int)tid;
            const uint16_t r1 = __ldg(&w1_sv[idx]);
            const uint16_t r3 = __ldg(&w3_sv[idx]);
            const uint16_t r2 = __ldg(&w2_su[idx]);
            sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
            sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
            sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
        }
        __syncthreads();

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const float* gp = g_raw + (size_t)pair * I + off128;
            const float* up = u_raw + (size_t)pair * I + off128;
            float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
            float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
            glm53_tfq5_fwht128_warp(vg);
            glm53_tfq5_fwht128_warp(vu);

            float4 vm;
            vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.x, __half2float(sm_v1[lane +  0u])), __fmul_rn(vu.x, __half2float(sm_v3[lane +  0u])), swiglu_limit))), __half2float(sm_u2[lane +  0u]));
            vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.y, __half2float(sm_v1[lane + 32u])), __fmul_rn(vu.y, __half2float(sm_v3[lane + 32u])), swiglu_limit))), __half2float(sm_u2[lane + 32u]));
            vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.z, __half2float(sm_v1[lane + 64u])), __fmul_rn(vu.z, __half2float(sm_v3[lane + 64u])), swiglu_limit))), __half2float(sm_u2[lane + 64u]));
            vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.w, __half2float(sm_v1[lane + 96u])), __fmul_rn(vu.w, __half2float(sm_v3[lane + 96u])), swiglu_limit))), __half2float(sm_u2[lane + 96u]));
            glm53_tfq5_fwht128_warp(vm);

            float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
            am = glm53_warp_max(am);
            const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) mid_sc[(size_t)pair * nbr + br] = sc_o;
            __half* dst = mid_rot + (size_t)pair * I + off128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(vm.x, inv_o));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(vm.y, inv_o));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(vm.z, inv_o));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(vm.w, inv_o));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3d. Grouped Variable-Rate TFQ5 w2 (`H = 4096, I_local = 2048/W`).
//     grid: (H / 128, grid_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 3) void glm53_tfq5_moe_w2_grouped(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ mid_rot,   const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int nbr = H >> 7, nbc = I >> 7;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = w2_slab + w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        const uint32_t rx2 = (uint32_t)w2_rx2[loc];
        GLM53_TFQ5_SWITCH_RATE(rx2,
            glm53_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, mid_rot, mid_sc, len, br, H, I, w2_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 3e. Deterministic zero-atomic final reduce directly to BF16 with fused optional `shared_out` add!
//     `out_bf16[row, 0..H] = bf16(shared_out[row] + sum_{s=0..topk-1, local} topk_w * (w2_sv * FWHT-128(w2_raw)))`.
//     Shared by BOTH the M <= 16 FP16 path AND the M > 16 FP8 wide prefill path!
//     grid: (H / 128, M, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_tfq5_moe_post_reduce_bf16(
        const float* __restrict__ w2_raw,         // [M * topk, H]
        const int* __restrict__ topk_ids,         // [M * topk]
        const float* __restrict__ topk_w,         // [M * topk]
        const uint16_t* __restrict__ w2_sv,       // [n_local * H] FP16
        const __nv_bfloat16* __restrict__ shared, // optional [M, H] BF16 (nullptr to omit)
        __nv_bfloat16* __restrict__ out_bf16,     // [M, H]
        int M, int topk, int H, int e0, int e1) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= M || br * 128 >= H) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const int loc = eid - e0;
        const float rw = topk_w[pair];
        const float* wp = w2_raw + (size_t)pair * H + off128;
        float4 v = make_float4(wp[lane], wp[lane + 32u], wp[lane + 64u], wp[lane + 96u]);
        glm53_tfq5_fwht128_warp(v);
        const uint16_t* sv = w2_sv + (size_t)loc * H + off128;
        const float s0 = __half2float(*reinterpret_cast<const __half*>(&sv[lane +  0u]));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 32u]));
        const float s2 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 64u]));
        const float s3 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 96u]));
        acc.x = __fmaf_rn(__fmul_rn(v.x, s0), rw, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(v.y, s1), rw, acc.y);
        acc.z = __fmaf_rn(__fmul_rn(v.z, s2), rw, acc.z);
        acc.w = __fmaf_rn(__fmul_rn(v.w, s3), rw, acc.w);
    }
    if (shared != nullptr) {
        const __nv_bfloat16* sp = shared + (size_t)row * H + off128;
        acc.x = __fadd_rn(acc.x, __bfloat162float(sp[lane +  0u]));
        acc.y = __fadd_rn(acc.y, __bfloat162float(sp[lane + 32u]));
        acc.z = __fadd_rn(acc.z, __bfloat162float(sp[lane + 64u]));
        acc.w = __fadd_rn(acc.w, __bfloat162float(sp[lane + 96u]));
    }
    __nv_bfloat16* dst = out_bf16 + (size_t)row * H + off128;
    dst[lane +  0u] = __float2bfloat16_rn(acc.x);
    dst[lane + 32u] = __float2bfloat16_rn(acc.y);
    dst[lane + 64u] = __float2bfloat16_rn(acc.z);
    dst[lane + 96u] = __float2bfloat16_rn(acc.w);
}

// Decoupled PDL (`arXiv:2612.16928` §3.3): identical 0-ULP warp post-reduce + per-256B slice release flag
extern "C" __global__ __launch_bounds__(32) void glm53_tfq5_moe_post_reduce_bf16_dpdl(
        const float* __restrict__ w2_raw,
        const int* __restrict__ topk_ids,
        const float* __restrict__ topk_w,
        const uint16_t* __restrict__ w2_sv,
        const __nv_bfloat16* __restrict__ shared,
        __nv_bfloat16* __restrict__ out_bf16,
        unsigned* __restrict__ dpdl_rdy,
        int M, int topk, int H, int e0, int e1) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int nbr = H >> 7;
    if (row >= M || br >= nbr) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const int loc = eid - e0;
        const float rw = topk_w[pair];
        const float* wp = w2_raw + (size_t)pair * H + off128;
        float4 v = make_float4(wp[lane], wp[lane + 32u], wp[lane + 64u], wp[lane + 96u]);
        glm53_tfq5_fwht128_warp(v);
        const uint16_t* sv = w2_sv + (size_t)loc * H + off128;
        const float s0 = __half2float(*reinterpret_cast<const __half*>(&sv[lane +  0u]));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 32u]));
        const float s2 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 64u]));
        const float s3 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 96u]));
        acc.x = __fmaf_rn(__fmul_rn(v.x, s0), rw, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(v.y, s1), rw, acc.y);
        acc.z = __fmaf_rn(__fmul_rn(v.z, s2), rw, acc.z);
        acc.w = __fmaf_rn(__fmul_rn(v.w, s3), rw, acc.w);
    }
    if (shared != nullptr) {
        const __nv_bfloat16* sp = shared + (size_t)row * H + off128;
        acc.x = __fadd_rn(acc.x, __bfloat162float(sp[lane +  0u]));
        acc.y = __fadd_rn(acc.y, __bfloat162float(sp[lane + 32u]));
        acc.z = __fadd_rn(acc.z, __bfloat162float(sp[lane + 64u]));
        acc.w = __fadd_rn(acc.w, __bfloat162float(sp[lane + 96u]));
    }
    __nv_bfloat16* dst = out_bf16 + (size_t)row * H + off128;
    dst[lane +  0u] = __float2bfloat16_rn(acc.x);
    dst[lane + 32u] = __float2bfloat16_rn(acc.y);
    dst[lane + 64u] = __float2bfloat16_rn(acc.z);
    dst[lane + 96u] = __float2bfloat16_rn(acc.w);
    __syncwarp();
    if (lane == 0u) {
        unsigned* p = dpdl_rdy + (size_t)row * nbr + br;
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
    }
}

// =============================================================================
// 4. Wide Prefill Path (`M > 16`, K9 Dual Narrow BM=16 + Wide BM=64 FP8 E4M3 TC!)
// =============================================================================

extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_prep_w13_fp8(
        const __nv_bfloat16* __restrict__ x_in,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ out1_fp8,             // [M * topk, H / 4]
        uint32_t* __restrict__ out3_fp8,             // [M * topk, H / 4]
        float* __restrict__ out1_sc,                 // [M * topk, H / 128]
        float* __restrict__ out3_sc,                 // [M * topk, H / 128]
        int topk, int H) {
    GLM53_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.x;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ __half sm_su[128];
    __shared__ float sm_row[8 * 128];
    const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * H + bc * 128;
    if (tid < 128u) {
        const uint16_t raw = __ldg(&su_src[tid]);
        sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
    }
    __syncthreads();

    const float su0 = __half2float(sm_su[lane +  0u]);
    const float su1 = __half2float(sm_su[lane + 32u]);
    const float su2 = __half2float(sm_su[lane + 64u]);
    const float su3 = __half2float(sm_su[lane + 96u]);

    uint32_t* dst_base = is_w3 ? out3_fp8 : out1_fp8;
    float* sc_base = is_w3 ? out3_sc : out1_sc;
    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = H >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const int row = pair / topk;
        const __nv_bfloat16* xr = x_in + (size_t)row * H + bc * 128;
        float4 v;
        v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
        v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
        v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
        v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
        glm53_tfq5_fwht128_warp(v);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = glm53_warp_max(am);
        const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_a = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
        wrow[lane +  0u] = __fmul_rn(v.x, inv_a);
        wrow[lane + 32u] = __fmul_rn(v.y, inv_a);
        wrow[lane + 64u] = __fmul_rn(v.z, inv_a);
        wrow[lane + 96u] = __fmul_rn(v.w, inv_a);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        dst_base[(size_t)pair * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

struct alignas(16) Glm53Tfq5WideFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[64];
    int      pairs[64];
    uint32_t a[64 * 36];
};

struct alignas(16) Glm53Tfq5NarrowFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[2][16];
    int      pairs[16];
    uint32_t a[2][16 * 36];
};

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_narrow_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        Glm53Tfq5NarrowFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= len) {
            if (lane == 0u) { sm.x_scale[0][m] = 0.0f; sm.x_scale[1][m] = 0.0f; }
            sm.a[0][m * 36 + lane] = 0u;
            sm.a[1][m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        uint32_t* sm_a = sm.a[stg];
        float* sm_sc = sm.x_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = act_sc[(size_t)pair * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        const uint32_t ra0 = g, ra1 = g + 8u;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u, tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t a0 = sm_a[ra0 * 36u + tc0 * 4u + t];
            const uint32_t a1 = sm_a[ra1 * 36u + tc0 * 4u + t];
            const uint32_t a2 = sm_a[ra0 * 36u + tc1 * 4u + t];
            const uint32_t a3 = sm_a[ra1 * 36u + tc1 * 4u + t];
            const uint32_t unit_sf = 0x7F7F7F7Fu;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
                : "+f"(b0[0]), "+f"(b0[1]), "+f"(b0[2]), "+f"(b0[3]),
                  "+f"(b0[4]), "+f"(b0[5]), "+f"(b0[6]), "+f"(b0[7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float sl = __fmul_rn(fsc, sm_sc[g]);
        const float sh = __fmul_rn(fsc, sm_sc[g + 8u]);
        acc[0] = __fmaf_rn(b0[0], sl, acc[0]);
        acc[1] = __fmaf_rn(b0[1], sl, acc[1]);
        acc[2] = __fmaf_rn(b0[2], sh, acc[2]);
        acc[3] = __fmaf_rn(b0[3], sh, acc[3]);
        acc[4] = __fmaf_rn(b0[4], sl, acc[4]);
        acc[5] = __fmaf_rn(b0[5], sl, acc[5]);
        acc[6] = __fmaf_rn(b0[6], sh, acc[6]);
        acc[7] = __fmaf_rn(b0[7], sh, acc[7]);
    }

    const int off128 = br * 128;
    const int r0 = (int)g, r1 = r0 + 8;
    if (r0 < len) {
        const int p0 = sm.pairs[r0];
        float* dst = C_raw + (size_t)p0 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if (r1 < len) {
        const int p1 = sm.pairs[r1];
        float* dst = C_raw + (size_t)p1 * N + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_wide_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N, int K,
        float* __restrict__ C_raw,
        Glm53Tfq5WideFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 64u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= len) {
            if (lane == 0u) sm.x_scale[m] = 0.0f;
            sm.a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm.x_scale[m] = act_sc[(size_t)pair * nbc + bc];
            sm.a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u, tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < len) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.a[ra1 * 36u + tc1 * 4u + t];
                    const uint32_t unit_sf = 0x7F7F7F7Fu;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
                }
            }
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < len) {
                const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }

    const int off128 = br * 128;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int r0 = ms * 16 + (int)g;
        const int r1 = r0 + 8;
        if (r0 < len) {
            const int p0 = sm.pairs[r0];
            float* dst = C_raw + (size_t)p0 * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][0], acc[ms][1]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][4], acc[ms][5]);
        }
        if (r1 < len) {
            const int p1 = sm.pairs[r1];
            float* dst = C_raw + (size_t)p1 * N + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][2], acc[ms][3]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][6], acc[ms][7]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_tfq5_moe_w13_narrow_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int H) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = I >> 7, nbc = H >> 7;
    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    GLM53_TFQ5_SWITCH_RATE(rx2,
        glm53_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I, H, C_raw, sm));
}

extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_w13_wide_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I, int H, int min_len) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= I) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = I >> 7, nbc = H >> 7;
    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    GLM53_TFQ5_SWITCH_RATE(rx2,
        glm53_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I, H, C_raw, sm));
}

extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_swiglu_prep_w2_fp8(
        const float* __restrict__ g_raw,
        const float* __restrict__ u_raw,
        const uint16_t* __restrict__ w1_sv,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,       // [M * topk, I / 4]
        float* __restrict__ mid_sc,           // [M * topk, I / 128]
        int I, float swiglu_limit) {
    GLM53_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;

    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];
    __shared__ float sm_row[8 * 128];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * I + off128 + (int)tid;
        const uint16_t r1 = __ldg(&w1_sv[idx]);
        const uint16_t r3 = __ldg(&w3_sv[idx]);
        const uint16_t r2 = __ldg(&w2_su[idx]);
        sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
        sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
        sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
    }
    __syncthreads();

    const float v1_0 = __half2float(sm_v1[lane +  0u]), v1_1 = __half2float(sm_v1[lane + 32u]);
    const float v1_2 = __half2float(sm_v1[lane + 64u]), v1_3 = __half2float(sm_v1[lane + 96u]);
    const float v3_0 = __half2float(sm_v3[lane +  0u]), v3_1 = __half2float(sm_v3[lane + 32u]);
    const float v3_2 = __half2float(sm_v3[lane + 64u]), v3_3 = __half2float(sm_v3[lane + 96u]);
    const float u2_0 = __half2float(sm_u2[lane +  0u]), u2_1 = __half2float(sm_u2[lane + 32u]);
    const float u2_2 = __half2float(sm_u2[lane + 64u]), u2_3 = __half2float(sm_u2[lane + 96u]);

    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = I >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const float* gp = g_raw + (size_t)pair * I + off128;
        const float* up = u_raw + (size_t)pair * I + off128;
        float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
        float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
        glm53_tfq5_fwht128_warp(vg);
        glm53_tfq5_fwht128_warp(vu);

        float4 vm;
        vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.x, v1_0), __fmul_rn(vu.x, v3_0), swiglu_limit))), u2_0);
        vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.y, v1_1), __fmul_rn(vu.y, v3_1), swiglu_limit))), u2_1);
        vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.z, v1_2), __fmul_rn(vu.z, v3_2), swiglu_limit))), u2_2);
        vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(__fmul_rn(vg.w, v1_3), __fmul_rn(vu.w, v3_3), swiglu_limit))), u2_3);
        glm53_tfq5_fwht128_warp(vm);

        float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
        am = glm53_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) mid_sc[(size_t)pair * nbr + br] = sc_o;
        wrow[lane +  0u] = __fmul_rn(vm.x, inv_o);
        wrow[lane + 32u] = __fmul_rn(vm.y, inv_o);
        wrow[lane + 64u] = __fmul_rn(vm.z, inv_o);
        wrow[lane + 96u] = __fmul_rn(vm.w, inv_o);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        mid_fp8[(size_t)pair * stride_u32 + br * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_tfq5_moe_w2_narrow_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = H >> 7, nbc = I >> 7;
    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    GLM53_TFQ5_SWITCH_RATE(rx2,
        glm53_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, H, I, w2_raw, sm));
}

extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_w2_wide_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I, int min_len) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int nbr = H >> 7, nbc = I >> 7;
    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    GLM53_TFQ5_SWITCH_RATE(rx2,
        glm53_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, H, I, w2_raw, sm));
}

// =============================================================================
// 5. Wave 5A (`ST-MOE-050` + `ST-MOE-031`): SM121a 2x-Rate `kind::mxf8f6f4`
//    Double-Buffered cp.async Fused Wide Prefill (`BM=64`, Zero `g_raw/u_raw/w2_raw`!)
// =============================================================================

__device__ __forceinline__ void glm53_cp16(void* smem_dst, const void* glob_src) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_src) : "memory");
}
__device__ __forceinline__ void glm53_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void glm53_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t glm53_tfq5_load_w_l2(
        const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? __ldg(&w[lane]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_decode_b_e4m3_regs(
        uint32_t w_reg0, uint32_t w_reg1,
        const uint8_t* __restrict__ sm_lut8, const Glm53Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = glm53_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = glm53_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = glm53_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = glm53_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

// Full 2x-rate SM121a FP8 Tensor-Core MMA pair (16x16x32) via `kind::mxf8f6f4` with unit UE8M0 scales (0x7F = 1.0).
__device__ __forceinline__ void glm53_tfq5_mma_mx8_16x16x32(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi) {
    const uint32_t unit_sf = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
}

__device__ __forceinline__ float glm53_swiglu_pair_fast(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.0f, __expf(-gate))), up);
}

// 5a. Contiguous-tile 64-row planner outputting `sorted_tok[dst]` & `sorted_wt[dst]` directly.
//     grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_plan_w64_wt(
        const int* __restrict__ topk_ids,
        const float* __restrict__ topk_w,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int topk, int e0, int e1, int max_tiles) {
    GLM53_PDL_ENTRY();
    const int n_loc = e1 - e0;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_loc; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    const int n_chunks = (n_loc + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_loc) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + 63) >> 6;
        int inc_c = cnt, inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_loc) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_loc; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += 64) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < 64) ? (cnt - st) : 64;
                    tile_loc[tbase] = loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_tok[dst] = p / topk;
            sorted_wt[dst] = topk_w[p];
        }
    }
}

// 5b. Fused 1-pass L2-hot `w1 + w3` FP8 prep writing contiguous tile-ordered `gt_fp8` & `up_fp8`.
//     grid: (max_tiles, H / 128, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_prep_w13_fp8_wt(
        const __nv_bfloat16* __restrict__ x_in,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ gt_fp8,
        uint32_t* __restrict__ up_fp8,
        float* __restrict__ gt_sc_out,
        float* __restrict__ up_sc_out,
        int H) {
    GLM53_PDL_ENTRY();
    const int ti = (int)blockIdx.x;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.y;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int loc = tile_loc[ti];
    const int p0 = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ uint16_t sm_gsu[128], sm_usu[128];
    __shared__ int sm_tok[64];
    __shared__ float sm_row[8 * 132];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * H + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&w1_su[idx]);
        sm_usu[tid] = __ldg(&w3_su[idx]);
    }
    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
    __syncthreads();

    const float g0 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane +  0u]));
    const float g1 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 32u]));
    const float g2 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 64u]));
    const float g3 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 96u]));
    const float u0 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane +  0u]));
    const float u1 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 32u]));
    const float u2 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 64u]));
    const float u3 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 96u]));

    float* wrow = sm_row + warp * 132u;
    const int stride_u32 = H >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok = sm_tok[m];
        const __nv_bfloat16* xr = x_in + (size_t)tok * H + bc * 128;
        const float x0 = __bfloat162float(__ldg(&xr[lane +  0u]));
        const float x1 = __bfloat162float(__ldg(&xr[lane + 32u]));
        const float x2 = __bfloat162float(__ldg(&xr[lane + 64u]));
        const float x3 = __bfloat162float(__ldg(&xr[lane + 96u]));

        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            glm53_tfq5_fwht128_warp(v);
            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&gt_sc_out[(size_t)pair * nbc + bc], sc);
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            __stcs(&gt_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            glm53_tfq5_fwht128_warp(v);
            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&up_sc_out[(size_t)pair * nbc + bc], sc);
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            __stcs(&up_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
    }
}

union Glm53Tfq5FastWideBuf {
    uint32_t a[2][64 * 36]; // 18,432 B double-buffered cp.async
    float    out[16 * 128]; //  8,192 B 4-pass epilogue
};

struct alignas(16) Glm53Tfq5GuFusedWideSm {
    uint8_t               lut8[2048];
    float                 x_scale[2][64];
    uint16_t              sv[128];
    uint16_t              dsu[128];
    __nv_bfloat16         g_bf16[64 * 128]; // 16,384 B (total = 37.0 KiB -> 2 CTAs/SM!)
    Glm53Tfq5FastWideBuf  buf;
};

struct alignas(16) Glm53Tfq5DnFusedWideSm {
    uint8_t               lut8[2048];
    float                 x_scale[2][64];
    Glm53Tfq5FastWideBuf  buf;              // 21.0 KiB -> 3 CTAs/SM!
};

template <int RATE_X2, int NMS>
__device__ __forceinline__ void glm53_tfq5_wide_mx8_gemm_body_nms(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_a)[64 * 36],
        float (&acc)[4][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    constexpr int MAX_ROWS = NMS * 16;
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < MAX_ROWS; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f; }
            sm_a[0][m * 36 + lane] = 0u;
            sm_a[1][m * 36 + lane] = 0u;
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if ((int)tid < cnt) {
            sm_xsc[st][tid] = act_sc[(size_t)(p0 + (int)tid) * nbc + bc];
        }
        const int u4_i = (int)(lane & 7u);
        const int r_in_w = (int)(lane >> 3);
        #pragma unroll
        for (int it = 0; it < ((NMS + 1) >> 1); ++it) {
            const int m = (int)warp * 4 + it * 32 + r_in_w;
            if (m < cnt) {
                glm53_cp16(&sm_a[st][m * 36 + u4_i * 4],
                           &act_u32[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            }
        }
        glm53_cp_commit();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    uint32_t pf0 = 0u, pf1 = 0u;
    if (nbc > 0) {
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) {
            issue_bc(cur ^ 1, bc + 1);
            glm53_cp_wait<1>();
        } else {
            glm53_cp_wait<0>();
        }
        __syncthreads();
        const uint32_t* sm_ac = sm_a[cur];

        float b0[NMS][8];
        #pragma unroll
        for (int ms = 0; ms < NMS; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t cur0 = pf0, cur1 = pf1;
            if (tc_pair + 1u < 4u) {
                const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
            } else if (W_nxt != nullptr) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < NMS; ++ms) {
                const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                const uint32_t ra1 = ra0 + 8u;
                const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                glm53_tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < NMS; ++ms) {
            const float sl = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_wide_mx8_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_a)[64 * 36],
        float (&acc)[4][8],
        int p0, int cnt, int K, int br) {
    if (cnt <= 32) {
        glm53_tfq5_wide_mx8_gemm_body_nms<RATE_X2, 2>(W_e, sc_e, act_u32, act_sc, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, K, br);
    } else {
        glm53_tfq5_wide_mx8_gemm_body_nms<RATE_X2, 4>(W_e, sc_e, act_u32, act_sc, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, K, br);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_wide_mx8_gemm_cached(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ sm_lut8,
        const float* __restrict__ sm_xsc_all,
        const uint32_t* __restrict__ sm_a_all,
        float (&acc)[4][8],
        int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    uint32_t pf0 = 0u, pf1 = 0u;
    if (nbc > 0) {
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const uint32_t* sm_ac = sm_a_all + (size_t)bc * (64 * 36);
        const float* sm_xsc = sm_xsc_all + (size_t)bc * 64;

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t cur0 = pf0, cur1 = pf1;
            if (tc_pair + 1u < 4u) {
                const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
            } else if (W_nxt != nullptr) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                    glm53_tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
    }
}

// 5c. Fused BM=64 2x-rate FP8 TC `w1 + w3 + FWHT128 + clamped SwiGLU + w2_su + FWHT128 -> E4M3 mid_fp8`!
//     Eliminates `moe_g_raw`, `moe_u_raw`, narrow/wide duplicate launch, and `swiglu_prep_w2_fp8`!
//     grid: (I / 128, max_tiles, 1), block: 256 (2 CTAs/SM, 0 spills!)
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_gu_swiglu_wide_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint16_t* __restrict__ w1_sv,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ gt_fp8,  const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ up_fp8,  const float* __restrict__ up_sc_in,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,
        float* __restrict__ mid_sc,
        int I, int H, float swiglu_limit) {
    GLM53_PDL_ENTRY();
    const int nbr = I >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    __shared__ Glm53Tfq5GuFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = H >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w1_slab + (size_t)w1_offs[loc];
        const uint16_t* sc_e = w1_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w1_rx2[loc]), glm53_tfq5_wide_mx8_gemm_body<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, H, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&w1_sv[(size_t)loc * I + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm.g_bf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w3_slab + (size_t)w3_offs[loc];
        const uint16_t* sc_e = w3_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w3_rx2[loc]), glm53_tfq5_wide_mx8_gemm_body<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, H, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)loc * I + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&w3_sv[idx]);
        sm.dsu[tid] = __ldg(&w2_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 96u]));

    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int stride_u32 = I >> 2;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            float* ys = sm.buf.out + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm.g_bf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g0, __fmul_rn(u.x, usv0), swiglu_limit))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g1, __fmul_rn(u.y, usv1), swiglu_limit))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g2, __fmul_rn(u.z, usv2), swiglu_limit))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g3, __fmul_rn(u.w, usv3), swiglu_limit))), dsu3);
            glm53_tfq5_fwht128_warp(z);

            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
            const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            const size_t pair_idx = (size_t)(p0 + base_m + m);
            if (lane == 0u) mid_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
            ys[lane +  0u] = __fmul_rn(z.x, inv_o);
            ys[lane + 32u] = __fmul_rn(z.y, inv_o);
            ys[lane + 64u] = __fmul_rn(z.z, inv_o);
            ys[lane + 96u] = __fmul_rn(z.w, inv_o);
            __syncwarp();
            const float* vp = ys + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            mid_fp8[pair_idx * (size_t)stride_u32 + (size_t)br * 32u + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
        __syncthreads();
    }
}

// 5d. Fused BM=64 2x-rate FP8 TC `w2 + FWHT128 + sv * wt + direct bf16x2 L2 atomic add`!
//     Eliminates `moe_w2_raw`, `w2_narrow`, and `post_reduce_bf16` on wide prefill (`m > 16`).
//     grid: (H / 128, max_tiles, 1), block: 256 (2 CTAs/SM, 0 spills!)
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_down_wide_fp8_bf16(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        const int* __restrict__ sorted_tok,   const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        __nv_bfloat16* __restrict__ out_bf16,
        int H, int I) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int nbr = H >> 7;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    __shared__ Glm53Tfq5DnFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = I >> 7;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w2_slab + (size_t)w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w2_rx2[loc]), glm53_tfq5_wide_mx8_gemm_body_nms<R__, 4>(
            W_e, sc_e, mid_fp8, mid_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, I, br));
    }

    const uint16_t* sv_e = w2_sv + (size_t)loc * H + br * 128;

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)H + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// 5e. Multi-`br` SMEM-cached `mid_fp8` Down for `nbc <= 4` (`TP=4/8`, `I_local <= 512`):
//     Caches ALL `nbc` blocks ONCE in dynamic SMEM (`10752 + nbc * 9472 <= 48640 B`) -> 4-8x less
//     `mid_fp8`/`lut8` traffic & ZERO per-`bc` syncs!
//     grid: (ceil(nbr / br_step), max_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_down_wide_fp8_bf16_m(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        const int* __restrict__ sorted_tok,   const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        __nv_bfloat16* __restrict__ out_bf16,
        int H, int I, int br_step) {
    GLM53_PDL_ENTRY();
    const int nbr = H >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = I >> 7;
    const int stride_u32 = I >> 2;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut8    = smem_raw;
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut8 + 2048);
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);
    float*    sm_xsc_all = sm_out + 16 * 128;
    uint32_t* sm_a_all   = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64);

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 7u);
    const int r_in_w = (int)(lane >> 3);
    for (int bc = 0; bc < nbc; ++bc) {
        float* sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_a = sm_a_all + (size_t)bc * (64 * 36);
        if (tid < 64u) {
            sm_xsc[tid] = ((int)tid < cnt) ? mid_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                glm53_cp16(&sm_a[m * 36 + u4_i * 4],
                           &mid_fp8[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[m * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    glm53_cp_commit();
    glm53_cp_wait<0>();
    __syncthreads();

    const uint32_t* W_e  = w2_slab + (size_t)w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&w2_rx2[loc]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GLM53_TFQ5_SWITCH_RATE(rx2, glm53_tfq5_wide_mx8_gemm_cached<R__>(
            W_e, sc_e, sm_lut8, sm_xsc_all, sm_a_all, acc, cnt, I, br));

        const uint16_t* sv_e = w2_sv + (size_t)loc * H + br * 128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                glm53_tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
                const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
                const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
                const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

                const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
                const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

                const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
                const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
                const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
                const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)H + off128);
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// Wave 6A: BM=128 Wide Prefill TFQ5 MoE (`NMS in {1,2,4,8}` Zipf-Specialized)
//   - At M=4096 (288 experts, top-8 => avg 113.8 tok/expert), BM=128 fits ~85%
//     of experts into 1 tile instead of 2, cutting trellis weight DRAM streaming
//     and LUT decode ALU nearly in half!
//   - Compile-time NMS in {1,2,4,8} eliminates per-MMA `ms*16 < cnt` branches
//     and dead register work on sparse Zipf tails.
//   - 0 spills, 0 B stack frame, 100% PDL (`GLM53_PDL_ENTRY()`).
// =============================================================================

// 6a. Single-CTA BM=128 tile planner (`grid: (1,1,1), block: 256`).
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_plan_w128_wt(
        const int* __restrict__ topk_ids,
        const float* __restrict__ topk_w,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int topk, int e0, int e1, int max_tiles) {
    GLM53_PDL_ENTRY();
    const int n_loc = e1 - e0;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_loc; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    const int n_chunks = (n_loc + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_loc) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + 127) >> 7;
        int inc_c = cnt, inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_loc) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_loc; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += 128) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < 128) ? (cnt - st) : 128;
                    tile_loc[tbase] = loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_tok[dst] = p / topk;
            sorted_wt[dst] = topk_w[p];
        }
    }
}

// 6b. Fused 1-pass BM=128 `w1 + w3` FP8 prep (`grid: (max_tiles, H/128, 1), block: 256`).
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_prep_w13_fp8_wt128(
        const __nv_bfloat16* __restrict__ x_in,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ gt_fp8,
        uint32_t* __restrict__ up_fp8,
        float* __restrict__ gt_sc_out,
        float* __restrict__ up_sc_out,
        int H) {
    GLM53_PDL_ENTRY();
    const int ti = (int)blockIdx.x;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.y;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int loc = tile_loc[ti];
    const int p0 = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ uint16_t sm_gsu[128], sm_usu[128];
    __shared__ int sm_tok[128];
    __shared__ float sm_row[8 * 132];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * H + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&w1_su[idx]);
        sm_usu[tid] = __ldg(&w3_su[idx]);
    }
    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
    __syncthreads();

    const float g0 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane +  0u]));
    const float g1 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 32u]));
    const float g2 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 64u]));
    const float g3 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 96u]));
    const float u0 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane +  0u]));
    const float u1 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 32u]));
    const float u2 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 64u]));
    const float u3 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 96u]));

    float* wrow = sm_row + warp * 132u;
    const int stride_u32 = H >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok = sm_tok[m];
        const __nv_bfloat16* xr = x_in + (size_t)tok * H + bc * 128;
        const float x0 = __bfloat162float(__ldg(&xr[lane +  0u]));
        const float x1 = __bfloat162float(__ldg(&xr[lane + 32u]));
        const float x2 = __bfloat162float(__ldg(&xr[lane + 64u]));
        const float x3 = __bfloat162float(__ldg(&xr[lane + 96u]));
        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            glm53_tfq5_fwht128_warp(v);
            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&gt_sc_out[(size_t)pair * nbc + bc], sc);
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            __stcs(&gt_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            glm53_tfq5_fwht128_warp(v);
            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            if (lane == 0u) __stcs(&up_sc_out[(size_t)pair * nbc + bc], sc);
            wrow[lane +  0u] = __fmul_rn(v.x, inv);
            wrow[lane + 32u] = __fmul_rn(v.y, inv);
            wrow[lane + 64u] = __fmul_rn(v.z, inv);
            wrow[lane + 96u] = __fmul_rn(v.w, inv);
            __syncwarp();
            const float* vp = wrow + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            __stcs(&up_fp8[(size_t)pair * stride_u32 + bc * 32 + (int)lane], (uint32_t)lo | ((uint32_t)hi << 16));
            __syncwarp();
        }
    }
}

struct alignas(16) Glm53Tfq5Coop128Gemm {
    uint32_t a[2][128 * 36]; // 36,864 B double-buffered cp.async
    uint4    b[8][4][32];    // 16,384 B cooperative decoded E4M3 weights (8 nw x 4 tc_pair x 32 lanes)
};

union Glm53Tfq5FastWide128Buf {
    Glm53Tfq5Coop128Gemm gemm;      // 53,248 B
    float                out[32 * 128]; // 16,384 B (2 M-halves x 16 rows x 128 cols parallel epilogue!)
};

struct alignas(16) Glm53Tfq5GuFusedWide128Sm {
    uint8_t                  lut8[2048];
    float                    x_scale[2][128];
    uint16_t                 sv[128];
    uint16_t                 dsu[128];
    __nv_bfloat16            g_bf16[128 * 128]; // 32,768 B (total = 89,600 B dynamic SMEM <= 99 KiB!)
    Glm53Tfq5FastWide128Buf  buf;
};
static_assert(sizeof(Glm53Tfq5GuFusedWide128Sm) <= 98304u, "Glm53Tfq5GuFusedWide128Sm must fit 99 KB SMEM");

struct alignas(16) Glm53Tfq5DnFusedWide128Sm {
    uint8_t                  lut8[2048];
    float                    x_scale[2][128];
    Glm53Tfq5FastWide128Buf  buf;              // 56,320 B dynamic SMEM <= 99 KiB!
};
static_assert(sizeof(Glm53Tfq5DnFusedWide128Sm) <= 65536u, "Glm53Tfq5DnFusedWide128Sm must fit 64 KiB dynamic SMEM");

// Wave 6C: 512-thread (16-warp, <= 128 regs = full 512 threads/SM, 0 spills!) Cooperative-Decode BM=128 Body!
//   - Warps 0..7  (mw=0) own rows 0..63  and decode tc_pair {0, 1} into sm_b
//   - Warps 8..15 (mw=1) own rows 64..127 and decode tc_pair {2, 3} into sm_b
//   -> 2x fewer weight DRAM reads AND 2x fewer trellis LUT decodes at full 512-thread/SM occupancy!
template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_w128_coop_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float (* __restrict__ sm_xsc)[128],
        Glm53Tfq5Coop128Gemm& sm_g,
        float (&acc)[4][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3;  // 0..1 (rows 0..63 vs 64..127)
    const uint32_t nw = w16 & 7u;  // 0..7 (16 output cols each)
    const uint32_t g  = lane >> 2, t = lane & 3u;
    const uint32_t tc0 = mw * 4u;

    for (int m = (int)w16; m < 128; m += 16) {
        if (m >= cnt) {
            if (lane == 0u) { sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f; }
            sm_g.a[0][m * 36 + lane] = 0u;
            sm_g.a[1][m * 36 + lane] = 0u;
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if (tid < 128u) {
            sm_xsc[st][tid] = ((int)tid < cnt) ? act_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        const int u4_i = (int)(lane & 7u);
        const int r_in_w = (int)(lane >> 3);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)w16 * 4 + it * 64 + r_in_w;
            if (m < cnt) {
                glm53_cp16(&sm_g.a[st][m * 36 + u4_i * 4],
                           &act_u32[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            }
        }
        glm53_cp_commit();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    uint32_t pf0 = 0u, pf1 = 0u;
    if (nbc > 0) {
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u * tc0 + nw) * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u * (tc0 + 1u) + nw) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) issue_bc(cur ^ 1, bc + 1);

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t cur0 = pf0, cur1 = pf1;
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc0 + 2u) + nw) * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc0 + 3u) + nw) * TW, lane);
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        glm53_tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        sm_g.b[nw][mw * 2u][lane] = make_uint4(b0_lo, b1_lo, b0_hi, b1_hi);

        const uint32_t cur2 = pf0, cur3 = pf1;
        if (bc + 1 < nbc) {
            const uint32_t* W_nxt = W_blk + (64ull * TW);
            pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u * tc0 + nw) * TW, lane);
            pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u * (tc0 + 1u) + nw) * TW, lane);
        }
        glm53_tfq5_decode_b_e4m3_regs<RATE_X2>(cur2, cur3, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        sm_g.b[nw][mw * 2u + 1u][lane] = make_uint4(b0_lo, b1_lo, b0_hi, b1_hi);

        if (bc + 1 < nbc) {
            glm53_cp_wait<1>();
        } else {
            glm53_cp_wait<0>();
        }
        __syncthreads();

        const int m_half = (int)(mw * 64u);
        if (m_half < cnt) {
            const uint32_t* sm_ac = sm_g.a[cur] + m_half * 36;
            float b0[4][8];
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

            #pragma unroll
            for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
                const uint32_t tca = tc_pair * 2u;
                const uint32_t tcb = tca + 1u;
                const uint4 wb = sm_g.b[nw][tc_pair][lane];
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tca * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tca * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tcb * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tcb * 4u + t];
                    glm53_tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, wb.x, wb.y, wb.z, wb.w);
                }
            }
            const uint16_t sc_raw = __ldg(&sc_row[bc]);
            const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                const float sl = __fmul_rn(fsc, sm_xsc[cur][m_half + ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[cur][m_half + ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

// 6c. Fused BM=128 512-thread Cooperative-Decode FP8 TC `w1 + w3 + FWHT128 + SwiGLU + w2_su + FWHT128 -> E4M3 mid_fp8`!
//     grid: (I / 128, max_tiles, 1), block: 512, dynamic_smem: sizeof(Glm53Tfq5GuFusedWide128Sm) = 89,600 B
extern "C" __global__ __launch_bounds__(512, 1) void glm53_tfq5_moe_gu_swiglu_wide128_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint16_t* __restrict__ w1_sv,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ gt_fp8,  const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ up_fp8,  const float* __restrict__ up_sc_in,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,
        float* __restrict__ mid_sc,
        int I, int H, float swiglu_limit) {
    GLM53_PDL_ENTRY();
    const int nbr = I >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    extern __shared__ __align__(128) unsigned char smem_w128_raw[];
    Glm53Tfq5GuFusedWide128Sm& sm = *reinterpret_cast<Glm53Tfq5GuFusedWide128Sm*>(smem_w128_raw);
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3, nw = w16 & 7u;
    for (uint32_t i = tid; i < 2048u; i += 512u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = H >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w1_slab + (size_t)w1_offs[loc];
        const uint16_t* sc_e = w1_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w1_rx2[loc]), glm53_tfq5_w128_coop_gemm_body<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm.lut8, sm.x_scale, sm.buf.gemm, acc, p0, cnt, H, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&w1_sv[(size_t)loc * I + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = nw * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    float* out_half = sm.buf.out + mw * (16u * 128u);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            const float* ys = out_half + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm.g_bf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w3_slab + (size_t)w3_offs[loc];
        const uint16_t* sc_e = w3_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w3_rx2[loc]), glm53_tfq5_w128_coop_gemm_body<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm.lut8, sm.x_scale, sm.buf.gemm, acc, p0, cnt, H, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)loc * I + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&w3_sv[idx]);
        sm.dsu[tid] = __ldg(&w2_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 96u]));

    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int stride_u32 = I >> 2;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            float* ys = out_half + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm.g_bf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g0, __fmul_rn(u.x, usv0), swiglu_limit))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g1, __fmul_rn(u.y, usv1), swiglu_limit))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g2, __fmul_rn(u.z, usv2), swiglu_limit))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g3, __fmul_rn(u.w, usv3), swiglu_limit))), dsu3);
            glm53_tfq5_fwht128_warp(z);

            float am = glm53_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
            const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            const size_t pair_idx = (size_t)(p0 + base_m + m);
            if (lane == 0u) mid_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
            ys[lane +  0u] = __fmul_rn(z.x, inv_o);
            ys[lane + 32u] = __fmul_rn(z.y, inv_o);
            ys[lane + 64u] = __fmul_rn(z.z, inv_o);
            ys[lane + 96u] = __fmul_rn(z.w, inv_o);
            __syncwarp();
            const float* vp = ys + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            mid_fp8[pair_idx * (size_t)stride_u32 + (size_t)br * 32u + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
        __syncthreads();
    }
}

// 6d. Fused BM=128 512-thread Cooperative-Decode FP8 TC `w2 + FWHT128 + sv * wt + direct bf16x2 L2 atomic add`!
//     grid: (H / 128, max_tiles, 1), block: 512, dynamic_smem: sizeof(Glm53Tfq5DnFusedWide128Sm) = 56,320 B
extern "C" __global__ __launch_bounds__(512, 1) void glm53_tfq5_moe_down_wide128_fp8_bf16(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        const int* __restrict__ sorted_tok,   const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        __nv_bfloat16* __restrict__ out_bf16,
        int H, int I) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int nbr = H >> 7;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    extern __shared__ __align__(128) unsigned char smem_dn128_raw[];
    Glm53Tfq5DnFusedWide128Sm& sm = *reinterpret_cast<Glm53Tfq5DnFusedWide128Sm*>(smem_dn128_raw);
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3, nw = w16 & 7u;
    for (uint32_t i = tid; i < 2048u; i += 512u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = I >> 7;

    const uint32_t* W_e  = w2_slab + (size_t)w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint16_t* sv_e = w2_sv + (size_t)loc * H + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w2_rx2[loc]), glm53_tfq5_w128_coop_gemm_body<R__>(
        W_e, sc_e, mid_fp8, mid_sc, sm.lut8, sm.x_scale, sm.buf.gemm, acc, p0, cnt, I, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = nw * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);
    float* out_half = sm.buf.out + mw * (16u * 128u);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            const float* ys = out_half + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)H + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// =============================================================================
// 7. TFQ6-E2M1 Native Blackwell SM121a `mxf4nvf4` (`m16n8k64`) Wide MoE Prefill
//    (arXiv 2612.11878 App. A.6 — gain-matched `lut_e2m1` + per-32 UE4M3 A scales):
//    - 2x TC math rate vs FP8, 45.5% lower activation DRAM traffic, 0 `.local` spills
//    - Opt-in via `--tfq5-prefill fp4`
// =============================================================================
__device__ __forceinline__ uint32_t glm53_tfq5_cvt_e2m1x2(float lo, float hi) {
    uint32_t tmp;
    asm volatile(
        "{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(tmp) : "f"(lo), "f"(hi));
    return tmp & 0xFFu;
}

__device__ __forceinline__ uint8_t glm53_tfq5_e4m3_ceil(float x) {
    if (!(x > 0.0f)) return 0x00u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const int sm = (int)ceilf(x * 512.0f);
        return (uint8_t)(sm > 7 ? 7 : sm);
    }
    const uint32_t ur = (__float_as_uint(x) + 0x000FFFFFu) & 0xFFF00000u;
    const uint32_t e4 = ((ur >> 23) & 0xFFu) - 120u;
    const uint32_t m3 = (ur >> 20) & 7u;
    const uint32_t code = (e4 << 3) | m3;
    return (uint8_t)(code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ float glm53_tfq5_ue4m3_f(uint8_t s) {
    const uint32_t e = (s >> 3) & 0xFu, m = s & 7u;
    if (e == 0u) return (float)m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint32_t glm53_tfq5_pack2_nibs(uint32_t lo, uint32_t hi) {
    return lo + (hi << 4);
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_decode_b_e2m1_half(
        uint32_t w_reg0, uint32_t w_reg1,
        const uint8_t* __restrict__ sm_lut4, const Glm53Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b_lo, uint32_t& b_hi) {
    uint32_t st[8];
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    const uint32_t l0 = glm53_tfq5_pack2_nibs(sm_lut4[(st[0] * 0x61C88647u) >> 21], sm_lut4[(st[1] * 0x61C88647u) >> 21]);
    const uint32_t l1 = glm53_tfq5_pack2_nibs(sm_lut4[(st[2] * 0x61C88647u) >> 21], sm_lut4[(st[3] * 0x61C88647u) >> 21]);
    const uint32_t h0 = glm53_tfq5_pack2_nibs(sm_lut4[(st[4] * 0x61C88647u) >> 21], sm_lut4[(st[5] * 0x61C88647u) >> 21]);
    const uint32_t h1 = glm53_tfq5_pack2_nibs(sm_lut4[(st[6] * 0x61C88647u) >> 21], sm_lut4[(st[7] * 0x61C88647u) >> 21]);
    glm53_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    const uint32_t l2 = glm53_tfq5_pack2_nibs(sm_lut4[(st[0] * 0x61C88647u) >> 21], sm_lut4[(st[1] * 0x61C88647u) >> 21]);
    const uint32_t l3 = glm53_tfq5_pack2_nibs(sm_lut4[(st[2] * 0x61C88647u) >> 21], sm_lut4[(st[3] * 0x61C88647u) >> 21]);
    const uint32_t h2 = glm53_tfq5_pack2_nibs(sm_lut4[(st[4] * 0x61C88647u) >> 21], sm_lut4[(st[5] * 0x61C88647u) >> 21]);
    const uint32_t h3 = glm53_tfq5_pack2_nibs(sm_lut4[(st[6] * 0x61C88647u) >> 21], sm_lut4[(st[7] * 0x61C88647u) >> 21]);
    b_lo = glm53_tfq5_pack4_u8(l0, l1, l2, l3);
    b_hi = glm53_tfq5_pack4_u8(h0, h1, h2, h3);
}

__device__ __forceinline__ void glm53_tfq5_mma_mx4_16x16x64(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi,
        uint32_t sfa) {
    const uint32_t unit_sfb = 0x38383838u;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %17, {0,0};\n"
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %17, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi),
          "r"(sfa), "r"(unit_sfb));
}

__device__ __forceinline__ void glm53_tfq5_quant_pack_fp4_128(
        const float4& v, float* __restrict__ wrow,
        uint32_t* __restrict__ dst_fp4_row_bc,
        float* __restrict__ dst_sc,
        uint32_t* __restrict__ dst_sf4,
        uint32_t lane, bool streaming_store) {
    const float am0 = glm53_warp_max(fabsf(v.x));
    const float am1 = glm53_warp_max(fabsf(v.y));
    const float am2 = glm53_warp_max(fabsf(v.z));
    const float am3 = glm53_warp_max(fabsf(v.w));
    const float am128 = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
    const float blk_sc  = (am128 > 1e-30f) ? __fmul_rn(am128, 1.0f / (6.0f * 440.0f)) : 1.0f;
    const float inv_blk = (am128 > 1e-30f) ? __fdiv_rn(6.0f * 440.0f, am128) : 0.0f;
    const float inv_blk_div6 = __fmul_rn(inv_blk, 1.0f / 6.0f);
    const uint8_t s0 = glm53_tfq5_e4m3_ceil(__fmul_rn(am0, inv_blk_div6));
    const uint8_t s1 = glm53_tfq5_e4m3_ceil(__fmul_rn(am1, inv_blk_div6));
    const uint8_t s2 = glm53_tfq5_e4m3_ceil(__fmul_rn(am2, inv_blk_div6));
    const uint8_t s3 = glm53_tfq5_e4m3_ceil(__fmul_rn(am3, inv_blk_div6));
    if (lane == 0u) {
        const uint32_t sf4 = (uint32_t)s0 | ((uint32_t)s1 << 8)
                           | ((uint32_t)s2 << 16) | ((uint32_t)s3 << 24);
        if (streaming_store) {
            __stcs(dst_sc, blk_sc);
            __stcs(dst_sf4, sf4);
        } else {
            *dst_sc  = blk_sc;
            *dst_sf4 = sf4;
        }
    }
    const float inv0 = (s0 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(glm53_tfq5_ue4m3_f(s0)));
    const float inv1 = (s1 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(glm53_tfq5_ue4m3_f(s1)));
    const float inv2 = (s2 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(glm53_tfq5_ue4m3_f(s2)));
    const float inv3 = (s3 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(glm53_tfq5_ue4m3_f(s3)));
    wrow[lane +  0u] = __fmul_rn(v.x, inv0);
    wrow[lane + 32u] = __fmul_rn(v.y, inv1);
    wrow[lane + 64u] = __fmul_rn(v.z, inv2);
    wrow[lane + 96u] = __fmul_rn(v.w, inv3);
    __syncwarp();
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const float* vp = wrow + tc8_l * 16u;
    const uint32_t b0 = glm53_tfq5_cvt_e2m1x2(vp[2u * tt_l], vp[2u * tt_l + 1u]);
    const uint32_t b1 = glm53_tfq5_cvt_e2m1x2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]);
    const uint32_t u16_lo = b0 | (b1 << 8);
    const uint32_t u16_hi = __shfl_xor_sync(0xFFFFFFFFu, u16_lo, 4);
    if ((tc8_l & 1u) == 0u) {
        const uint32_t q = tc8_l >> 1;
        const uint32_t word = u16_lo | (u16_hi << 16);
        if (streaming_store) {
            __stcs(&dst_fp4_row_bc[q * 4u + tt_l], word);
        } else {
            dst_fp4_row_bc[q * 4u + tt_l] = word;
        }
    }
    __syncwarp();
}

// 7a. Fused 1-pass L2-hot `w1 + w3` FP4 prep writing contiguous tile-ordered `gt_fp4` & `up_fp4`.
//     grid: (max_tiles, H / 128, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_tfq5_moe_prep_w13_fp4_wt(
        const __nv_bfloat16* __restrict__ x_in,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ gt_fp4,
        uint32_t* __restrict__ up_fp4,
        float* __restrict__ gt_sc_out,
        float* __restrict__ up_sc_out,
        uint32_t* __restrict__ gt_sf4_out,
        uint32_t* __restrict__ up_sf4_out,
        int H) {
    GLM53_PDL_ENTRY();
    const int ti = (int)blockIdx.x;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.y;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int loc = tile_loc[ti];
    const int p0 = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ uint16_t sm_gsu[128], sm_usu[128];
    __shared__ int sm_tok[64];
    __shared__ float sm_row[8 * 132];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * H + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&w1_su[idx]);
        sm_usu[tid] = __ldg(&w3_su[idx]);
    }
    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
    __syncthreads();

    const float g0 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane +  0u]));
    const float g1 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 32u]));
    const float g2 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 64u]));
    const float g3 = __half2float(*reinterpret_cast<const __half*>(&sm_gsu[lane + 96u]));
    const float u0 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane +  0u]));
    const float u1 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 32u]));
    const float u2 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 64u]));
    const float u3 = __half2float(*reinterpret_cast<const __half*>(&sm_usu[lane + 96u]));

    float* wrow = sm_row + warp * 132u;
    const int stride_u32 = H >> 3;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok = sm_tok[m];
        const __nv_bfloat16* xr = x_in + (size_t)tok * H + bc * 128;
        const float x0 = __bfloat162float(__ldg(&xr[lane +  0u]));
        const float x1 = __bfloat162float(__ldg(&xr[lane + 32u]));
        const float x2 = __bfloat162float(__ldg(&xr[lane + 64u]));
        const float x3 = __bfloat162float(__ldg(&xr[lane + 96u]));
        const size_t sc_idx = (size_t)pair * nbc + bc;
        const size_t a_off  = (size_t)pair * stride_u32 + bc * 16;

        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            glm53_tfq5_fwht128_warp(v);
            glm53_tfq5_quant_pack_fp4_128(v, wrow, gt_fp4 + a_off, gt_sc_out + sc_idx, gt_sf4_out + sc_idx, lane, true);
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            glm53_tfq5_fwht128_warp(v);
            glm53_tfq5_quant_pack_fp4_128(v, wrow, up_fp4 + a_off, up_sc_out + sc_idx, up_sf4_out + sc_idx, lane, true);
        }
    }
}

union Glm53Tfq5FastWideFp4Buf {
    uint32_t a[2][64 * 20]; // 10,240 B double-buffered cp.async
    float    out[16 * 128]; //  8,192 B 4-pass epilogue
};

struct alignas(16) Glm53Tfq5GuFusedWideFp4Sm {
    uint8_t                  lut4[2048];
    float                    x_scale[2][64];
    uint32_t                 x_sf4[2][64];
    uint16_t                 sv[128];
    uint16_t                 dsu[128];
    __nv_bfloat16            g_bf16[64 * 128];
    Glm53Tfq5FastWideFp4Buf  buf;
};

struct alignas(16) Glm53Tfq5DnFusedWideFp4Sm {
    uint8_t                  lut4[2048];
    float                    x_scale[2][64];
    uint32_t                 x_sf4[2][64];
    Glm53Tfq5FastWideFp4Buf  buf;
};

template <int RATE_X2, int NMS>
__device__ __forceinline__ void glm53_tfq5_wide_mx4_gemm_body_nms(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const uint8_t* __restrict__ sm_lut4,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_xsf)[64],
        uint32_t (* __restrict__ sm_a)[64 * 20],
        float (&acc)[4][8],
        float lut_inv_gain,
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    constexpr int MAX_ROWS = NMS * 16;
    const int nbc = K >> 7;
    const int stride_u32 = K >> 3;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t sf_row_off = g + ((t & 1u) << 3);

    for (int m = (int)warp; m < MAX_ROWS; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) {
                sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f;
                sm_xsf[0][m] = 0u;   sm_xsf[1][m] = 0u;
            }
            if (lane < 16u) {
                sm_a[0][m * 20 + lane] = 0u;
                sm_a[1][m * 20 + lane] = 0u;
            }
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if ((int)tid < cnt) {
            const size_t sc_idx = (size_t)(p0 + (int)tid) * nbc + bc;
            sm_xsc[st][tid] = act_sc[sc_idx];
            sm_xsf[st][tid] = act_sf4[sc_idx];
        }
        const int u4_i = (int)(lane & 3u);
        const int r_in_w = (int)(lane >> 2);
        const int m = (int)warp * 8 + r_in_w;
        if (m < cnt && m < MAX_ROWS) {
            glm53_cp16(&sm_a[st][m * 20 + u4_i * 4],
                       &act_fp4[(size_t)(p0 + m) * stride_u32 + bc * 16 + u4_i * 4]);
        }
        glm53_cp_commit();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    uint32_t pf0 = 0u, pf1 = 0u;
    if (nbc > 0) {
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) {
            issue_bc(cur ^ 1, bc + 1);
            glm53_cp_wait<1>();
        } else {
            glm53_cp_wait<0>();
        }
        __syncthreads();
        const uint32_t* sm_ac = sm_a[cur];
        const uint32_t* sm_sf = sm_xsf[cur];

        float b0[NMS][8];
        #pragma unroll
        for (int ms = 0; ms < NMS; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_quad = 0u; tc_quad < 2u; ++tc_quad) {
            const uint32_t tc_base = tc_quad * 4u;
            const uint32_t q_base  = tc_quad * 8u;
            const uint32_t sf_perm = (tc_quad == 0u) ? 0x1100u : 0x3322u;
            const uint32_t c0 = pf0, c1 = pf1;
            pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW, lane);
            pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW, lane);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e2m1_half<RATE_X2>(c0, c1, sm_lut4, lm, b0_lo, b0_hi);

            const uint32_t c2 = pf0, c3 = pf1;
            if (tc_quad == 0u) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 4u + warp) * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 5u + warp) * TW, lane);
            } else if (W_nxt != nullptr) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
            }
            glm53_tfq5_decode_b_e2m1_half<RATE_X2>(c2, c3, sm_lut4, lm, b1_lo, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < NMS; ++ms) {
                const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                const uint32_t ra1 = ra0 + 8u;
                const uint32_t a0  = sm_ac[ra0 * 20u + q_base + t];
                const uint32_t a1  = sm_ac[ra1 * 20u + q_base + t];
                const uint32_t a2  = sm_ac[ra0 * 20u + q_base + 4u + t];
                const uint32_t a3  = sm_ac[ra1 * 20u + q_base + 4u + t];
                const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, sf_perm);
                glm53_tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi, sfa);
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&sc_raw)), lut_inv_gain);
        #pragma unroll
        for (int ms = 0; ms < NMS; ++ms) {
            const float sl = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_wide_mx4_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const uint8_t* __restrict__ sm_lut4,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_xsf)[64],
        uint32_t (* __restrict__ sm_a)[64 * 20],
        float (&acc)[4][8],
        float lut_inv_gain,
        int p0, int cnt, int K, int br) {
    if (cnt <= 32) {
        glm53_tfq5_wide_mx4_gemm_body_nms<RATE_X2, 2>(W_e, sc_e, act_fp4, act_sc, act_sf4, sm_lut4, sm_xsc, sm_xsf, sm_a, acc, lut_inv_gain, p0, cnt, K, br);
    } else {
        glm53_tfq5_wide_mx4_gemm_body_nms<RATE_X2, 4>(W_e, sc_e, act_fp4, act_sc, act_sf4, sm_lut4, sm_xsc, sm_xsf, sm_a, acc, lut_inv_gain, p0, cnt, K, br);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void glm53_tfq5_wide_mx4_gemm_cached(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ sm_lut4,
        const float* __restrict__ sm_xsc_all,
        const uint32_t* __restrict__ sm_xsf_all,
        const uint32_t* __restrict__ sm_a_all,
        float (&acc)[4][8],
        float lut_inv_gain,
        int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t sf_row_off = g + ((t & 1u) << 3);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    Glm53Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    uint32_t pf0 = 0u, pf1 = 0u;
    if (nbc > 0) {
        pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const uint32_t* sm_ac = sm_a_all   + (size_t)bc * (64 * 20);
        const float*    sm_xsc = sm_xsc_all + (size_t)bc * 64;
        const uint32_t* sm_sf = sm_xsf_all + (size_t)bc * 64;

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_quad = 0u; tc_quad < 2u; ++tc_quad) {
            const uint32_t tc_base = tc_quad * 4u;
            const uint32_t q_base  = tc_quad * 8u;
            const uint32_t sf_perm = (tc_quad == 0u) ? 0x1100u : 0x3322u;
            const uint32_t c0 = pf0, c1 = pf1;
            pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW, lane);
            pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW, lane);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            glm53_tfq5_decode_b_e2m1_half<RATE_X2>(c0, c1, sm_lut4, lm, b0_lo, b0_hi);

            const uint32_t c2 = pf0, c3 = pf1;
            if (tc_quad == 0u) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 4u + warp) * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 5u + warp) * TW, lane);
            } else if (W_nxt != nullptr) {
                pf0 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                pf1 = glm53_tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
            }
            glm53_tfq5_decode_b_e2m1_half<RATE_X2>(c2, c3, sm_lut4, lm, b1_lo, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 20u + q_base + t];
                    const uint32_t a1  = sm_ac[ra1 * 20u + q_base + t];
                    const uint32_t a2  = sm_ac[ra0 * 20u + q_base + 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 20u + q_base + 4u + t];
                    const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, sf_perm);
                    glm53_tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi, sfa);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&sc_raw)), lut_inv_gain);
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
    }
}

// 7b. Fused BM=64 4x-rate NVFP4 TC `w1 + w3 + FWHT128 + clamped SwiGLU + w2_su + FWHT128 -> E2M1 mid_fp4`!
//     grid: (I / 128, max_tiles, 1), block: 256 (2 CTAs/SM, 0 spills!)
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_gu_swiglu_wide_fp4(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint16_t* __restrict__ w1_sv,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ gt_fp4,  const float* __restrict__ gt_sc_in, const uint32_t* __restrict__ gt_sf4_in,
        const uint32_t* __restrict__ up_fp4,  const float* __restrict__ up_sc_in, const uint32_t* __restrict__ up_sf4_in,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp4,
        float* __restrict__ mid_sc,
        uint32_t* __restrict__ mid_sf4,
        int I, int H, float swiglu_limit, float lut_inv_gain) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int nbr = I >> 7;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    __shared__ Glm53Tfq5GuFusedWideFp4Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = H >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w1_slab + (size_t)w1_offs[loc];
        const uint16_t* sc_e = w1_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w1_rx2[loc]), glm53_tfq5_wide_mx4_gemm_body<R__>(
            W_e, sc_e, gt_fp4, gt_sc_in, gt_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, H, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&w1_sv[(size_t)loc * I + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm.g_bf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w3_slab + (size_t)w3_offs[loc];
        const uint16_t* sc_e = w3_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w3_rx2[loc]), glm53_tfq5_wide_mx4_gemm_body<R__>(
            W_e, sc_e, up_fp4, up_sc_in, up_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, H, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)loc * I + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&w3_sv[idx]);
        sm.dsu[tid] = __ldg(&w2_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm.sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm.dsu[lane + 96u]));

    const int stride_u32 = I >> 3;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            float* ys = sm.buf.out + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm.g_bf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g0, __fmul_rn(u.x, usv0), swiglu_limit))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g1, __fmul_rn(u.y, usv1), swiglu_limit))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g2, __fmul_rn(u.z, usv2), swiglu_limit))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair_fast(g3, __fmul_rn(u.w, usv3), swiglu_limit))), dsu3);
            glm53_tfq5_fwht128_warp(z);

            const size_t pair_idx = (size_t)(p0 + base_m + m);
            const size_t sc_idx   = pair_idx * (size_t)nbr + (size_t)br;
            glm53_tfq5_quant_pack_fp4_128(
                z, ys,
                mid_fp4 + pair_idx * (size_t)stride_u32 + (size_t)br * 16u,
                mid_sc + sc_idx, mid_sf4 + sc_idx, lane, false);
        }
        __syncthreads();
    }
}

// 7c. Fused BM=64 4x-rate NVFP4 TC `w2 + FWHT128 + sv * wt + direct bf16x2 L2 atomic add`!
//     grid: (H / 128, max_tiles, 1), block: 256 (2 CTAs/SM, 0 spills!)
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_down_wide_fp4_bf16(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ mid_fp4, const float* __restrict__ mid_sc, const uint32_t* __restrict__ mid_sf4,
        const int* __restrict__ sorted_tok,   const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        __nv_bfloat16* __restrict__ out_bf16,
        int H, int I, float lut_inv_gain) {
    GLM53_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int nbr = H >> 7;
    if (br >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    __shared__ Glm53Tfq5DnFusedWideFp4Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = I >> 7;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = w2_slab + (size_t)w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
        GLM53_TFQ5_SWITCH_RATE((uint32_t)__ldg(&w2_rx2[loc]), glm53_tfq5_wide_mx4_gemm_body_nms<R__, 4>(
            W_e, sc_e, mid_fp4, mid_sc, mid_sf4, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, I, br));
    }

    const uint16_t* sv_e = w2_sv + (size_t)loc * H + br * 128;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            glm53_tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)H + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// 7d. Multi-`br` SMEM-cached `mid_fp4` Down for `nbc <= 6` (`I_local <= 768`):
//     Caches ALL `nbc` blocks ONCE in dynamic SMEM (`10752 + nbc * 5632 <= 44544 B`) -> 0 per-`bc` syncs!
//     grid: (ceil(nbr / br_step), max_tiles, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 2) void glm53_tfq5_moe_down_wide_fp4_bf16_m(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const uint16_t* __restrict__ w2_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ mid_fp4, const float* __restrict__ mid_sc, const uint32_t* __restrict__ mid_sf4,
        const int* __restrict__ sorted_tok,   const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_loc,     const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,     const int* __restrict__ ntiles_ptr,
        __nv_bfloat16* __restrict__ out_bf16,
        int H, int I, int br_step, float lut_inv_gain) {
    GLM53_PDL_ENTRY();
    const int nbr = H >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;

    const int loc = tile_loc[ti];
    const int p0  = tile_start[ti];
    const int cnt = tile_len[ti];
    if (cnt <= 0) return;
    const int nbc = I >> 7;
    const int stride_u32 = I >> 3;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut4    = smem_raw;
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut4 + 2048);
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);
    float*    sm_xsc_all = sm_out + 16 * 128;
    uint32_t* sm_xsf_all = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64);
    uint32_t* sm_a_all   = sm_xsf_all + nbc * 64;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut4[i] = __ldg(&lut_e2m1[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 3u);
    const int r_in_w = (int)(lane >> 2);
    const int m = (int)warp * 8 + r_in_w;
    for (int bc = 0; bc < nbc; ++bc) {
        float*    sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_xsf = sm_xsf_all + (size_t)bc * 64;
        uint32_t* sm_a   = sm_a_all   + (size_t)bc * (64 * 20);
        if (tid < 64u) {
            const size_t sc_idx = (size_t)(p0 + (int)tid) * nbc + bc;
            sm_xsc[tid] = ((int)tid < cnt) ? mid_sc[sc_idx]  : 0.0f;
            sm_xsf[tid] = ((int)tid < cnt) ? mid_sf4[sc_idx] : 0u;
        }
        if (m < cnt) {
            glm53_cp16(&sm_a[m * 20 + u4_i * 4],
                       &mid_fp4[(size_t)(p0 + m) * stride_u32 + bc * 16 + u4_i * 4]);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[m * 20 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    glm53_cp_commit();
    glm53_cp_wait<0>();
    __syncthreads();

    const uint32_t* W_e  = w2_slab + (size_t)w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&w2_rx2[loc]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GLM53_TFQ5_SWITCH_RATE(rx2, glm53_tfq5_wide_mx4_gemm_cached<R__>(
            W_e, sc_e, sm_lut4, sm_xsc_all, sm_xsf_all, sm_a_all, acc, lut_inv_gain, cnt, I, br));

        const uint16_t* sv_e = w2_sv + (size_t)loc * H + br * 128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                glm53_tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
                const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
                const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
                const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

                const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
                const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

                const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
                const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
                const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
                const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)H + off128);
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
            }
            __syncthreads();
        }
    }
}

// ---- Tiered MoE Expert Streaming Doorbell & Lookahead Prefetch (0-ULP, CUDA-Graph safe) ----
#define GLM53_TIER_MAX_EXPERTS 1024

struct alignas(64) Glm53TierDoorbell {
    unsigned long long req_seq;
    unsigned long long gpu_seq;
    unsigned int       layer_id;
    unsigned int       n_req;
    unsigned int       _pad0[10];

    unsigned long long ack_seq;
    unsigned int       n_patches;
    unsigned int       abort_flag;
    unsigned int       _pad1[12];

    unsigned long long prefetch_seq;
    unsigned long long gpu_pf_seq;
    unsigned int       prefetch_layer_id;
    unsigned int       n_prefetch;
    unsigned int       _pad2[10];

    unsigned int       req_experts[GLM53_TIER_MAX_EXPERTS];
    unsigned int       patch_eid[GLM53_TIER_MAX_EXPERTS];
    unsigned long long patch_gt[GLM53_TIER_MAX_EXPERTS];
    unsigned long long patch_up[GLM53_TIER_MAX_EXPERTS];
    unsigned long long patch_dn[GLM53_TIER_MAX_EXPERTS];
    unsigned int       prefetch_experts[GLM53_TIER_MAX_EXPERTS];
};

__device__ __forceinline__ unsigned int glm53_ld_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned long long glm53_ld_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void glm53_st_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-block (256-thread) mapped GPU doorbell for Hy4 / GLM-5.3 TFQ5 decode & verify.
extern "C" __global__ __launch_bounds__(256, 1) void glm53_tfq5_tier_doorbell(
        Glm53TierDoorbell* __restrict__ db,
        const int* __restrict__ tile_loc,
        const int* __restrict__ d_ntiles,
        unsigned long long* __restrict__ w1_word_offs,
        unsigned long long* __restrict__ w3_word_offs,
        unsigned long long* __restrict__ w2_word_offs,
        unsigned int layer_id,
        unsigned int e_local) {
    GLM53_PDL_ENTRY();
    __shared__ unsigned int s_np;
    const unsigned int tid = threadIdx.x;

    if (tid == 0u) {
        s_np = 0u;
        const int nt = *d_ntiles;
        if (nt > 0) {
            unsigned int u = 0u;
            int prev = -1;
            for (int i = 0; i < nt && u < GLM53_TIER_MAX_EXPERTS; ++i) {
                const int e = tile_loc[i];
                if (e >= 0 && (unsigned int)e < e_local && e != prev) {
                    glm53_st_sys_u32(&db->req_experts[u], (unsigned int)e);
                    u += 1u;
                    prev = e;
                }
            }
            if (u > 0u) {
                glm53_st_sys_u32(&db->layer_id, layer_id);
                glm53_st_sys_u32(&db->n_req, u);
                const unsigned long long next_seq = db->gpu_seq + 1ull;
                db->gpu_seq = next_seq;
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(&db->req_seq), "l"(next_seq) : "memory");

                for (;;) {
                    unsigned long long ack = 0ull;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                 : "=l"(ack) : "l"(&db->ack_seq) : "memory");
                    if (ack >= next_seq) break;
                    unsigned int ab = 0u;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(ab) : "l"(&db->abort_flag) : "memory");
                    if (ab != 0u) break;
                    __nanosleep(64);
                }

                unsigned int np = glm53_ld_sys_u32(&db->n_patches);
                if (np > GLM53_TIER_MAX_EXPERTS) np = GLM53_TIER_MAX_EXPERTS;
                s_np = np;
            }
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    if (np == 0u) return;

    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = glm53_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            w1_word_offs[e] = glm53_ld_sys_u64(&db->patch_gt[i]);
            w3_word_offs[e] = glm53_ld_sys_u64(&db->patch_up[i]);
            w2_word_offs[e] = glm53_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

// 1-block (256-thread) fire-and-forget pre-attention lookahead prefetch doorbell for Hy4 / GLM-5.3.
extern "C" __global__ __launch_bounds__(256, 1) void glm53_tfq5_tier_prefetch(
        Glm53TierDoorbell* __restrict__ db,
        const int* __restrict__ ids,
        int total_pairs,
        unsigned int layer_id,
        int e_base,
        unsigned int e_local) {
    GLM53_PDL_ENTRY();
    __shared__ unsigned int s_seen[GLM53_TIER_MAX_EXPERTS / 32u];
    const unsigned int tid = threadIdx.x;
    if (tid < (GLM53_TIER_MAX_EXPERTS / 32u)) {
        s_seen[tid] = 0u;
    }
    __syncthreads();

    const unsigned int cap = (e_local <= GLM53_TIER_MAX_EXPERTS) ? e_local : GLM53_TIER_MAX_EXPERTS;
    for (int i = (int)tid; i < total_pairs; i += 256) {
        const int loc = ids[i] - e_base;
        if (loc >= 0 && (unsigned int)loc < cap) {
            atomicOr(&s_seen[(unsigned int)loc >> 5], 1u << ((unsigned int)loc & 31u));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int u = 0u;
        const unsigned int nwords = (cap + 31u) >> 5;
        for (unsigned int w = 0u; w < nwords && u < GLM53_TIER_MAX_EXPERTS; ++w) {
            unsigned int mask = s_seen[w];
            while (mask != 0u && u < GLM53_TIER_MAX_EXPERTS) {
                const unsigned int b = (unsigned int)(__ffs(mask) - 1);
                mask &= (mask - 1u);
                glm53_st_sys_u32(&db->prefetch_experts[u], (w << 5) | b);
                u += 1u;
            }
        }
        if (u > 0u) {
            glm53_st_sys_u32(&db->prefetch_layer_id, layer_id);
            glm53_st_sys_u32(&db->n_prefetch, u);
            const unsigned long long next_pf = db->gpu_pf_seq + 1ull;
            db->gpu_pf_seq = next_pf;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&db->prefetch_seq), "l"(next_pf) : "memory");
        }
    }
}
