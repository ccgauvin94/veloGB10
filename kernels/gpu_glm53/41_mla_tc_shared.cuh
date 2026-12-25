#pragma once
// gpu_glm53/41_mla_tc_shared.cuh — Shared SM121a Tensor-Core MMA (`m16n8k16`) MLA helpers
// shared by `gpu_glm53` and `gpu_hy4`.

__device__ __forceinline__ uint32_t glm53_mla_unpack_e4m3x2_scaled_bf162(uint16_t raw2, float sc) {
    const __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
    const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
    return *reinterpret_cast<const uint32_t*>(&bp);
}

// Exact integer power-of-2 rescaling + fast base-2 exp for online softmax.
__device__ __forceinline__ float glm53_pow2_nonpos(float d) {
    if (d <= -126.0f) return 0.0f;
    const int k = __float2int_rn(d);
    return __uint_as_float((unsigned)(127 + k) << 23);
}
__device__ __forceinline__ float glm53_exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Tensor-Core Q_nope absorb: q_abs[M, H_local, 0..512] = q_full[..., 0..d_nope] @ w_uk[H_local, d_nope, 512]
// + copy q_pe [192..256] -> [512..576] (d_nope == 192) or zero [512..576] (d_nope == 256).
// grid: (H_local * 8, (M + 15) / 16, 1), block: 128 (64 output cols/CTA)
extern "C" __global__ __launch_bounds__(128) void glm53_mla_absorb_q_tc(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 256]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, d_nope, 512]
        float* __restrict__ q_abs,                  // [M, H_local, 576] F32
        int M, int H_local, int d_nope) {
    GLM53_PDL_ENTRY();
    const int h      = (int)(blockIdx.x >> 3);
    const int c_tile = (int)(blockIdx.x & 7u);
    const int m0     = (int)blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int r    = lane & 3;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;
    const int c0   = c_tile * 64;

    __shared__ uint32_t s_q[16][17];   // [16 rows, 32 k bf16] = 1,088 B
    __shared__ uint32_t s_wT[64][17];  // [64 cols, 32 k bf16] = 4,352 B

    if (c_tile == 0) {
        const int rope_dim = 256 - d_nope; // 64 for RoPE MLA, 0 for NoPE MLA
        const int col = tid & 63;
        const int r_half = tid >> 6;
        for (int row = r_half; row < mrem; row += 2) {
            float* dst = q_abs + ((size_t)(m0 + row) * H_local + h) * 576;
            if (rope_dim == 64) {
                const __nv_bfloat16* qh = q_full + ((size_t)(m0 + row) * H_local + h) * 256;
                dst[512 + col] = __bfloat162float(qh[192 + col]);
            } else {
                dst[512 + col] = 0.0f;
            }
        }
    }

    float d0[2] = {0.0f, 0.0f};
    float d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f};
    float d3[2] = {0.0f, 0.0f};

    const __nv_bfloat16* w_base = w_uk + (size_t)h * (size_t)d_nope * 512 + c0;
    const int n_kb = d_nope >> 5; // 8 for 256, 6 for 192
    for (int kb = 0; kb < n_kb; ++kb) {
        const int k0 = kb * 32;
        if (tid < 64) {
            const int row = tid >> 2;
            const int c4  = tid & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < mrem) {
                const __nv_bfloat16* qh = q_full + ((size_t)(m0 + row) * H_local + h) * 256 + k0;
                v = reinterpret_cast<const uint4*>(qh)[c4];
            }
            uint32_t* dst = &s_q[row][c4 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p   = tid + i * 128; // 0..1023 -> 64 cols x 16 k-pairs
            const int col = p & 63;
            const int kp  = p >> 6;
            const uint16_t lo = *reinterpret_cast<const uint16_t*>(w_base + (size_t)(k0 + 2 * kp) * 512 + col);
            const uint16_t hi = *reinterpret_cast<const uint16_t*>(w_base + (size_t)(k0 + 2 * kp + 1) * 512 + col);
            s_wT[col][kp] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_u32 = ks * 8 + r;
            const uint32_t a0 = s_q[g][k_u32];
            const uint32_t a1 = s_q[g + 8][k_u32];
            const uint32_t a2 = s_q[g][k_u32 + 4];
            const uint32_t a3 = s_q[g + 8][k_u32 + 4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = s_wT[col_n][k_u32];
                const uint32_t b1 = s_wT[col_n][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int row0 = g;
    const int row1 = g + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = c0 + warp * 16 + nt * 8 + r * 2;
        if (row0 < mrem) {
            float* dst0 = q_abs + ((size_t)(m0 + row0) * H_local + h) * 576;
            dst0[col]     = d0[nt];
            dst0[col + 1] = d1[nt];
        }
        if (row1 < mrem) {
            float* dst1 = q_abs + ((size_t)(m0 + row1) * H_local + h) * 576;
            dst1[col]     = d2[nt];
            dst1[col + 1] = d3[nt];
        }
    }
}

// Tensor-Core W_uv projection:
//   out[M, H_local, 256] = o_lat[M, H_local, 512] @ w_uv[H_local, 256, 512]^T
//   optionally multiplied by sigmoid(gate_act[M, H_local, 256]) when `gate_act != nullptr`.
__device__ __forceinline__ void glm53_mla_project_v_tc_body(
        const float* __restrict__ o_lat,            // [M, H_local, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,     // [H_local, 256, 512] BF16
        const __nv_bfloat16* __restrict__ gate_act, // optional [M, H_local, 256] BF16
        __nv_bfloat16* __restrict__ out,            // [M, H_local, 256] BF16
        int M, int H_local) {
    const int h      = (int)(blockIdx.x >> 2);
    const int d_tile = (int)(blockIdx.x & 3u);
    const int m0     = (int)blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int r    = lane & 3;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;
    const int d0_base = d_tile * 64;

    __shared__ uint32_t s_o[16][17];   // [16, 32 bf16] = 1,088 B
    __shared__ uint32_t s_w[64][17];   // [64, 32 bf16] = 4,352 B

    float d0[2] = {0.0f, 0.0f};
    float d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f};
    float d3[2] = {0.0f, 0.0f};

    const __nv_bfloat16* w_base = w_uv + ((size_t)h * 256 + d0_base) * 512;
    const int o_row = tid >> 3;
    const int o_kp  = tid & 7;

    for (int kb = 0; kb < 16; ++kb) {
        const int k0 = kb * 32;
        if (o_row < mrem) {
            const float4 fv = *reinterpret_cast<const float4*>(
                o_lat + ((size_t)(m0 + o_row) * H_local + h) * 512 + k0 + o_kp * 4);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(fv.x, fv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(fv.z, fv.w);
            s_o[o_row][o_kp * 2 + 0] = *reinterpret_cast<const uint32_t*>(&p0);
            s_o[o_row][o_kp * 2 + 1] = *reinterpret_cast<const uint32_t*>(&p1);
        } else {
            s_o[o_row][o_kp * 2 + 0] = 0u;
            s_o[o_row][o_kp * 2 + 1] = 0u;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int wr  = idx >> 2;
            const int wc4 = idx & 3;
            const uint4 wv = reinterpret_cast<const uint4*>(w_base + (size_t)wr * 512 + k0)[wc4];
            uint32_t* dst = &s_w[wr][wc4 * 4];
            dst[0] = wv.x; dst[1] = wv.y; dst[2] = wv.z; dst[3] = wv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_u32 = ks * 8 + r;
            const uint32_t a0 = s_o[g][k_u32];
            const uint32_t a1 = s_o[g + 8][k_u32];
            const uint32_t a2 = s_o[g][k_u32 + 4];
            const uint32_t a3 = s_o[g + 8][k_u32 + 4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = s_w[col_n][k_u32];
                const uint32_t b1 = s_w[col_n][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int row0 = g;
    const int row1 = g + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int d_col = d0_base + warp * 16 + nt * 8 + r * 2;
        if (row0 < mrem) {
            const size_t idx0 = ((size_t)(m0 + row0) * H_local + h) * 256 + d_col;
            if (gate_act != nullptr) {
                const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate_act + idx0);
                const float2 gf = __bfloat1622float2(g2);
                const float s0 = 1.0f / (1.0f + expf(-gf.x));
                const float s1 = 1.0f / (1.0f + expf(-gf.y));
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(d0[nt] * s0, d1[nt] * s1);
                *reinterpret_cast<uint32_t*>(out + idx0) = *reinterpret_cast<const uint32_t*>(&o2);
            } else {
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(d0[nt], d1[nt]);
                *reinterpret_cast<uint32_t*>(out + idx0) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
        if (row1 < mrem) {
            const size_t idx1 = ((size_t)(m0 + row1) * H_local + h) * 256 + d_col;
            if (gate_act != nullptr) {
                const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate_act + idx1);
                const float2 gf = __bfloat1622float2(g2);
                const float s0 = 1.0f / (1.0f + expf(-gf.x));
                const float s1 = 1.0f / (1.0f + expf(-gf.y));
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(d2[nt] * s0, d3[nt] * s1);
                *reinterpret_cast<uint32_t*>(out + idx1) = *reinterpret_cast<const uint32_t*>(&o2);
            } else {
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(d2[nt], d3[nt]);
                *reinterpret_cast<uint32_t*>(out + idx1) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
    }
}
