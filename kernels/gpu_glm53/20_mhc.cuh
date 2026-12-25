#pragma once
// gpu_glm53/20_mhc.cuh — GLM-5.3-Flash manifold-constrained Hyper-Connections (mHC).
//
// Exact match to modeling_glm5_next.py::Glm5NextTextHyperConnection + Glm5NextTextHyperHead:
//   - hc_mult = 4, D = 4096 (flattened = 16384), hc_sinkhorn_iters = 20, hc_eps = 1e-6
//   - Wave 5C:
//       * Native BF16 `fn_w [24, 4*D]` (matches disk 0-ULP, -67.5 MiB VRAM/step!)
//       * `glm53_mhc_pre_lin_bf16` (M <= 16): reads `fn_w` ONCE across all M tokens (16x less DRAM traffic on M=8 verify!)
//       * Prefill (M > 16): cuBLAS BF16 TC GEMM `streams @ fn_w^T -> lin_f32` (~8-10x faster, reads `fn_w` ONCE!)
//       * `glm53_mhc_pre_sinkhorn_from_lin`: 128-bit `uint4` RMSNorm + Sinkhorn + collapse + fused block RMSNorm
//       * Vectorized `uint4` `glm53_mhc_post_mix` (8 BF16/thread when `D % 8 == 0`)

// 1. Expand token embeddings [M, D] BF16 -> 4 identical streams [M, 4, D] BF16.
// grid: ((M * D + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_expand_bf16(
        const __nv_bfloat16* __restrict__ embed,   // [M, D]
        __nv_bfloat16* __restrict__ streams,       // [M, 4, D]
        int M, int D) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * D;
    if (idx >= tot) return;
    const int m = idx / D;
    const int d = idx - m * D;
    const __nv_bfloat16 v = embed[idx];
    __nv_bfloat16* dst = streams + (size_t)m * (size_t)(4 * D) + d;
    dst[0]         = v;
    dst[D]         = v;
    dst[2 * D]     = v;
    dst[3 * D]     = v;
}

__device__ __forceinline__ float glm53_mhc_bf2_dot(uint32_t a, uint32_t b) {
    const float a0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(a & 0xFFFFu)));
    const float a1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(a >> 16)));
    const float b0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(b & 0xFFFFu)));
    const float b1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(b >> 16)));
    return fmaf(a0, b0, a1 * b1);
}

__device__ __forceinline__ float glm53_mhc_u4_dot_bf16(uint4 a, uint4 b) {
    return (glm53_mhc_bf2_dot(a.x, b.x) + glm53_mhc_bf2_dot(a.y, b.y))
         + (glm53_mhc_bf2_dot(a.z, b.z) + glm53_mhc_bf2_dot(a.w, b.w));
}

__device__ __forceinline__ float glm53_mhc_u4_sq_bf16(uint4 a) {
    return (glm53_mhc_bf2_dot(a.x, a.x) + glm53_mhc_bf2_dot(a.y, a.y))
         + (glm53_mhc_bf2_dot(a.z, a.z) + glm53_mhc_bf2_dot(a.w, a.w));
}

// 2a. Wave 5C Shared-Weight BF16 Linear Projection for mHC Decode/Verify (`M <= 16`)!
//     Reads `fn_w [24, 4*D]` BF16 ONCE across ALL `M` tokens (16x less DRAM traffic on DFlash2 M=8 verify!).
//     grid: (24, ceil(M / 16), 1), block: 256 (0 spills, 100% deterministic!)
template <int M_CAP>
__device__ __forceinline__ void glm53_mhc_pre_lin_body(
        const __nv_bfloat16* __restrict__ streams, // [M, 4*D] BF16
        const __nv_bfloat16* __restrict__ fn_w,    // [24, 4*D] BF16
        float* __restrict__ lin_out,               // [M, 24] F32
        int M, int flat_D, int row_off) {
    const int r = (int)blockIdx.x;
    if (r >= 24) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = flat_D >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(fn_w + (size_t)r * (size_t)flat_D);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(streams + (size_t)row_off * (size_t)flat_D);

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int i = tid; i < n_u4; i += 256) {
        const uint4 wv = __ldg(w_u4 + i);
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(x_u4 + (size_t)m * (size_t)n_u4 + i);
                acc[m] += glm53_mhc_u4_dot_bf16(xv, wv);
            }
        }
    }

    __shared__ float s_w[8];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
            const float ws = glm53_warp_sum(acc[m]);
            if (lane == 0) s_w[warp] = ws;
            __syncthreads();
            float tot = (tid < 8) ? s_w[tid] : 0.0f;
            tot = glm53_warp_sum(tot);
            if (tid == 0) lin_out[(size_t)(row_off + m) * 24 + r] = tot;
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glm53_mhc_pre_lin_bf16(
        const __nv_bfloat16* __restrict__ streams,
        const __nv_bfloat16* __restrict__ fn_w,
        float* __restrict__ lin_out,
        int M, int flat_D) {
    GLM53_PDL_ENTRY();
    const int row_off = (int)blockIdx.y * 16;
    const int m_rem = M - row_off;
    if (m_rem <= 0) return;
    if (m_rem <= 1)      glm53_mhc_pre_lin_body<1>(streams, fn_w, lin_out, m_rem, flat_D, row_off);
    else if (m_rem <= 8) glm53_mhc_pre_lin_body<8>(streams, fn_w, lin_out, m_rem, flat_D, row_off);
    else                 glm53_mhc_pre_lin_body<16>(streams, fn_w, lin_out, m_rem, flat_D, row_off);
}

__device__ __forceinline__ uint32_t glm53_mhc_mix2_bf16(
        uint32_t a, uint32_t b, uint32_t c, uint32_t d,
        float p0, float p1, float p2, float p3) {
    const float a0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(a & 0xFFFFu)));
    const float a1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(a >> 16)));
    const float b0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(b & 0xFFFFu)));
    const float b1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(b >> 16)));
    const float c0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(c & 0xFFFFu)));
    const float c1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(c >> 16)));
    const float d0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(d & 0xFFFFu)));
    const float d1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(d >> 16)));
    const uint32_t lo = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fmaf(p0, a0, fmaf(p1, b0, fmaf(p2, c0, p3 * d0)))));
    const uint32_t hi = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(fmaf(p0, a1, fmaf(p1, b1, fmaf(p2, c1, p3 * d1)))));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t glm53_mhc_norm2_bf16(uint32_t c2, uint32_t w2, float inv_c) {
    const float cx = __bfloat162float(__ushort_as_bfloat16((unsigned short)(c2 & 0xFFFFu)));
    const float cy = __bfloat162float(__ushort_as_bfloat16((unsigned short)(c2 >> 16)));
    const float wx = __bfloat162float(__ushort_as_bfloat16((unsigned short)(w2 & 0xFFFFu)));
    const float wy = __bfloat162float(__ushort_as_bfloat16((unsigned short)(w2 >> 16)));
    const float nx = __bfloat162float(__float2bfloat16_rn(cx * inv_c));
    const float ny = __bfloat162float(__float2bfloat16_rn(cy * inv_c));
    const uint32_t lo = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(nx * wx));
    const uint32_t hi = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(ny * wy));
    return lo | (hi << 16);
}

// 2b. Wave 5C Fused mHC Sinkhorn + Collapse + Block RMSNorm from precomputed `lin_in [M, 24] = streams @ fn_w^T`!
//     Used by BOTH prefill (after cuBLAS BF16 TC GEMM -> ~8x faster!) AND decode/verify (after `pre_lin_bf16`!).
//     grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_pre_sinkhorn_from_lin(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4, D] BF16
        const float* __restrict__ lin_in,              // [M, 24] F32 (= streams @ fn_w^T)
        const float* __restrict__ base_b,              // [24] F32
        const float* __restrict__ scale_s,             // [3] F32
        const __nv_bfloat16* __restrict__ norm_weight, // optional [D] BF16
        float* __restrict__ post_out,                  // [M, 4] F32
        float* __restrict__ comb_out,                  // [M, 16] F32
        __nv_bfloat16* __restrict__ collapsed_out,     // [M, D] BF16
        __nv_bfloat16* __restrict__ normed_out,        // optional [M, D] BF16
        int M, int D, int sinkhorn_iters, float rms_eps, float hc_eps) {
    GLM53_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int flat_D = 4 * D;
    const __nv_bfloat16* x_row = streams + (size_t)m * (size_t)flat_D;

    float sq = 0.0f;
    if ((flat_D & 7) == 0) {
        const int n_u4 = flat_D >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
        for (int i = tid; i < n_u4; i += 256) {
            sq += glm53_mhc_u4_sq_bf16(__ldg(x_u4 + i));
        }
    } else {
        for (int i = tid; i < flat_D; i += 256) {
            const float v = __bfloat162float(x_row[i]);
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float s_w[8];
    __shared__ float s_inv;
    __shared__ float s_pre[4];
    __shared__ float s_comb[4][4];

    const float ws = glm53_warp_sum(sq);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) {
        const float inv_flat = rsqrtf(tot / (float)flat_D + rms_eps);
        const float* lin = lin_in + (size_t)m * 24;
        const float sc0 = scale_s[0];
        const float sc1 = scale_s[1];
        const float sc2 = scale_s[2];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float pw = (lin[s] * inv_flat) * sc0 + base_b[s];
            const float qw = (lin[4 + s] * inv_flat) * sc1 + base_b[4 + s];
            s_pre[s] = (1.0f / (1.0f + expf(-pw))) + hc_eps;
            post_out[(size_t)m * 4 + s] = 2.0f / (1.0f + expf(-qw));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float lg[4];
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = 8 + i * 4 + j;
                lg[j] = (lin[k] * inv_flat) * sc2 + base_b[k];
                mx = fmaxf(mx, lg[j]);
            }
            float sm = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lg[j] = expf(lg[j] - mx);
                sm += lg[j];
            }
            const float inv_sm = 1.0f / sm;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_comb[i][j] = lg[j] * inv_sm + hc_eps;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float csum = (s_comb[0][j] + s_comb[1][j]) + (s_comb[2][j] + s_comb[3][j]) + hc_eps;
            const float inv_c = 1.0f / csum;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_comb[i][j] *= inv_c;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float rsum = (s_comb[i][0] + s_comb[i][1]) + (s_comb[i][2] + s_comb[i][3]) + hc_eps;
                const float inv_r = 1.0f / rsum;
                #pragma unroll
                for (int j = 0; j < 4; ++j) s_comb[i][j] *= inv_r;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float csum = (s_comb[0][j] + s_comb[1][j]) + (s_comb[2][j] + s_comb[3][j]) + hc_eps;
                const float inv_c = 1.0f / csum;
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_comb[i][j] *= inv_c;
            }
        }
        float* c_dst = comb_out + (size_t)m * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) c_dst[i * 4 + j] = s_comb[i][j];
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    __nv_bfloat16* c_out = collapsed_out + (size_t)m * D;
    float c_sq = 0.0f;
    if ((D & 7) == 0) {
        const int d_u4 = D >> 3;
        const uint4* s0p = reinterpret_cast<const uint4*>(x_row);
        const uint4* s1p = reinterpret_cast<const uint4*>(x_row + D);
        const uint4* s2p = reinterpret_cast<const uint4*>(x_row + 2 * D);
        const uint4* s3p = reinterpret_cast<const uint4*>(x_row + 3 * D);
        uint4* cop = reinterpret_cast<uint4*>(c_out);
        for (int i = tid; i < d_u4; i += 256) {
            const uint4 v0 = __ldg(s0p + i), v1 = __ldg(s1p + i), v2 = __ldg(s2p + i), v3 = __ldg(s3p + i);
            uint4 co;
            co.x = glm53_mhc_mix2_bf16(v0.x, v1.x, v2.x, v3.x, p0, p1, p2, p3);
            co.y = glm53_mhc_mix2_bf16(v0.y, v1.y, v2.y, v3.y, p0, p1, p2, p3);
            co.z = glm53_mhc_mix2_bf16(v0.z, v1.z, v2.z, v3.z, p0, p1, p2, p3);
            co.w = glm53_mhc_mix2_bf16(v0.w, v1.w, v2.w, v3.w, p0, p1, p2, p3);
            cop[i] = co;
            if (norm_weight != nullptr && normed_out != nullptr) {
                c_sq += glm53_mhc_u4_sq_bf16(co);
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float s0 = __bfloat162float(x_row[d]);
            const float s1 = __bfloat162float(x_row[D + d]);
            const float s2 = __bfloat162float(x_row[2 * D + d]);
            const float s3 = __bfloat162float(x_row[3 * D + d]);
            const __nv_bfloat16 col_bf = __float2bfloat16_rn(fmaf(p0, s0, fmaf(p1, s1, fmaf(p2, s2, p3 * s3))));
            c_out[d] = col_bf;
            if (norm_weight != nullptr && normed_out != nullptr) {
                const float cb = __bfloat162float(col_bf);
                c_sq = fmaf(cb, cb, c_sq);
            }
        }
    }

    if (norm_weight != nullptr && normed_out != nullptr) {
        const float nws = glm53_warp_sum(c_sq);
        if (lane == 0) s_w[warp] = nws;
        __syncthreads();
        float ntot = (tid < 8) ? s_w[tid] : 0.0f;
        ntot = glm53_warp_sum(ntot);
        if (tid == 0) s_inv = rsqrtf(ntot / (float)D + rms_eps);
        __syncthreads();
        const float inv_c = s_inv;
        __nv_bfloat16* n_out = normed_out + (size_t)m * D;
        if ((D & 7) == 0) {
            const int d_u4 = D >> 3;
            const uint4* cip = reinterpret_cast<const uint4*>(c_out);
            const uint4* nwp = reinterpret_cast<const uint4*>(norm_weight);
            uint4* nop = reinterpret_cast<uint4*>(n_out);
            for (int i = tid; i < d_u4; i += 256) {
                const uint4 cv = cip[i];
                const uint4 wv = __ldg(nwp + i);
                uint4 no;
                no.x = glm53_mhc_norm2_bf16(cv.x, wv.x, inv_c);
                no.y = glm53_mhc_norm2_bf16(cv.y, wv.y, inv_c);
                no.z = glm53_mhc_norm2_bf16(cv.z, wv.z, inv_c);
                no.w = glm53_mhc_norm2_bf16(cv.w, wv.w, inv_c);
                nop[i] = no;
            }
        } else {
            for (int d = tid; d < D; d += 256) {
                const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(c_out[d]) * inv_c));
                n_out[d] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_weight[d]));
            }
        }
    }
}

// 2c. Single-launch reference mHC Pre-Projection + Sinkhorn + Collapse (BF16 `fn_w`).
//     grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_pre_sinkhorn(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4, D] BF16
        const __nv_bfloat16* __restrict__ fn_w,        // [24, 4 * D] BF16
        const float* __restrict__ base_b,              // [24] F32
        const float* __restrict__ scale_s,             // [3] F32
        const __nv_bfloat16* __restrict__ norm_weight, // optional [D] BF16
        float* __restrict__ post_out,                  // [M, 4] F32
        float* __restrict__ comb_out,                  // [M, 16] F32
        __nv_bfloat16* __restrict__ collapsed_out,     // [M, D] BF16
        __nv_bfloat16* __restrict__ normed_out,        // optional [M, D] BF16
        int M, int D, int sinkhorn_iters, float rms_eps, float hc_eps) {
    GLM53_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int flat_D = 4 * D;
    const __nv_bfloat16* x_row = streams + (size_t)m * (size_t)flat_D;

    float sq = 0.0f;
    for (int i = tid; i < flat_D; i += 256) {
        const float v = __bfloat162float(x_row[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    __shared__ float s_inv;
    __shared__ float s_lin[24];
    __shared__ float s_pre[4];
    __shared__ float s_comb[4][4];

    const float ws = glm53_warp_sum(sq);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_inv = rsqrtf(tot / (float)flat_D + rms_eps);
    __syncthreads();
    const float inv_flat = s_inv;

    #pragma unroll
    for (int grp = 0; grp < 3; ++grp) {
        const int r = warp + grp * 8;
        const __nv_bfloat16* wr = fn_w + (size_t)r * (size_t)flat_D;
        float acc = 0.0f;
        for (int i = lane; i < flat_D; i += 32) {
            const float xv = __bfloat162float(x_row[i]) * inv_flat;
            acc = fmaf(xv, __bfloat162float(wr[i]), acc);
        }
        acc = glm53_warp_sum(acc);
        if (lane == 0) s_lin[r] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float sc0 = scale_s[0];
        const float sc1 = scale_s[1];
        const float sc2 = scale_s[2];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float pw = s_lin[s] * sc0 + base_b[s];
            const float qw = s_lin[4 + s] * sc1 + base_b[4 + s];
            s_pre[s] = (1.0f / (1.0f + expf(-pw))) + hc_eps;
            post_out[(size_t)m * 4 + s] = 2.0f / (1.0f + expf(-qw));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float lg[4];
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = 8 + i * 4 + j;
                lg[j] = s_lin[k] * sc2 + base_b[k];
                mx = fmaxf(mx, lg[j]);
            }
            float sm = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lg[j] = expf(lg[j] - mx);
                sm += lg[j];
            }
            const float inv_sm = 1.0f / sm;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_comb[i][j] = lg[j] * inv_sm + hc_eps;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float csum = (s_comb[0][j] + s_comb[1][j]) + (s_comb[2][j] + s_comb[3][j]) + hc_eps;
            const float inv_c = 1.0f / csum;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_comb[i][j] *= inv_c;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float rsum = (s_comb[i][0] + s_comb[i][1]) + (s_comb[i][2] + s_comb[i][3]) + hc_eps;
                const float inv_r = 1.0f / rsum;
                #pragma unroll
                for (int j = 0; j < 4; ++j) s_comb[i][j] *= inv_r;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float csum = (s_comb[0][j] + s_comb[1][j]) + (s_comb[2][j] + s_comb[3][j]) + hc_eps;
                const float inv_c = 1.0f / csum;
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_comb[i][j] *= inv_c;
            }
        }
        float* c_dst = comb_out + (size_t)m * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c_dst[i * 4 + j] = s_comb[i][j];
            }
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    __nv_bfloat16* c_out = collapsed_out + (size_t)m * D;
    float c_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float s0 = __bfloat162float(x_row[d]);
        const float s1 = __bfloat162float(x_row[D + d]);
        const float s2 = __bfloat162float(x_row[2 * D + d]);
        const float s3 = __bfloat162float(x_row[3 * D + d]);
        const float col_f = fmaf(p0, s0, fmaf(p1, s1, fmaf(p2, s2, p3 * s3)));
        const __nv_bfloat16 col_bf = __float2bfloat16_rn(col_f);
        c_out[d] = col_bf;
        if (norm_weight != nullptr && normed_out != nullptr) {
            const float cb = __bfloat162float(col_bf);
            c_sq = fmaf(cb, cb, c_sq);
        }
    }

    if (norm_weight != nullptr && normed_out != nullptr) {
        const float nws = glm53_warp_sum(c_sq);
        if (lane == 0) s_w[warp] = nws;
        __syncthreads();
        float ntot = (tid < 8) ? s_w[tid] : 0.0f;
        ntot = glm53_warp_sum(ntot);
        if (tid == 0) s_inv = rsqrtf(ntot / (float)D + rms_eps);
        __syncthreads();
        const float inv_c = s_inv;
        __nv_bfloat16* n_out = normed_out + (size_t)m * D;
        for (int d = tid; d < D; d += 256) {
            const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(c_out[d]) * inv_c));
            n_out[d] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_weight[d]));
        }
    }
}

// 3. Vectorized uint4 mHC Post-Mix: updates streams [M, 4, D] in-place from block_out [M, D], post [M, 4], comb [M, 16].
//    Processes 8 BF16 elements per thread when `D % 8 == 0` -> 8x fewer blocks & 128-bit coalesced bandwidth!
//    grid: (ceil(M * (D/8) / 256), 1) when D%8==0 (also accepts legacy ceil(M*D/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_post_mix(
        __nv_bfloat16* __restrict__ streams,           // [M, 4, D] BF16 (in-place)
        const __nv_bfloat16* __restrict__ block_out,   // [M, D] BF16
        const float* __restrict__ post_in,             // [M, 4] F32
        const float* __restrict__ comb_in,             // [M, 16] F32
        int M, int D) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if ((D & 7) == 0) {
        const int d_u4 = D >> 3;
        const int tot = M * d_u4;
        if (idx >= tot) return;
        const int m = idx / d_u4;
        const int di = idx - m * d_u4;
        uint4* s0p = reinterpret_cast<uint4*>(streams + (size_t)m * (size_t)(4 * D)) + di;
        uint4* s1p = s0p + d_u4;
        uint4* s2p = s0p + 2 * d_u4;
        uint4* s3p = s0p + 3 * d_u4;
        const uint4 r0 = *s0p, r1 = *s1p, r2 = *s2p, r3 = *s3p;
        const uint4 bo = __ldg(reinterpret_cast<const uint4*>(block_out) + idx);
        const float* pst = post_in + (size_t)m * 4;
        const float* cmb = comb_in + (size_t)m * 16;

        float2 f0[4] = {
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.z)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.w))
        };
        float2 f1[4] = {
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.z)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.w))
        };
        float2 f2[4] = {
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.x)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.y)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.z)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.w))
        };
        float2 f3[4] = {
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.x)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.y)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.z)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.w))
        };
        float2 fb[4] = {
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bo.x)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bo.y)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bo.z)),
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bo.w))
        };

        auto emit_j = [&](int j) -> uint4 {
            const float pj = pst[j];
            const float c0 = cmb[0 * 4 + j], c1 = cmb[1 * 4 + j], c2 = cmb[2 * 4 + j], c3 = cmb[3 * 4 + j];
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float mx = fmaf(f0[k].x, c0, fmaf(f1[k].x, c1, fmaf(f2[k].x, c2, f3[k].x * c3)));
                const float my = fmaf(f0[k].y, c0, fmaf(f1[k].y, c1, fmaf(f2[k].y, c2, f3[k].y * c3)));
                __nv_bfloat162 p = __floats2bfloat162_rn(fmaf(pj, fb[k].x, mx), fmaf(pj, fb[k].y, my));
                w[k] = *reinterpret_cast<const uint32_t*>(&p);
            }
            return make_uint4(w[0], w[1], w[2], w[3]);
        };
        *s0p = emit_j(0);
        *s1p = emit_j(1);
        *s2p = emit_j(2);
        *s3p = emit_j(3);
        return;
    }

    const int tot = M * D;
    if (idx >= tot) return;
    const int m = idx / D;
    const int d = idx - m * D;

    __nv_bfloat16* sr = streams + (size_t)m * (size_t)(4 * D) + d;
    const float r0 = __bfloat162float(sr[0]);
    const float r1 = __bfloat162float(sr[D]);
    const float r2 = __bfloat162float(sr[2 * D]);
    const float r3 = __bfloat162float(sr[3 * D]);
    const float bo = __bfloat162float(block_out[idx]);

    const float* pst = post_in + (size_t)m * 4;
    const float* cmb = comb_in + (size_t)m * 16;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float mix = fmaf(r0, cmb[0 * 4 + j],
                          fmaf(r1, cmb[1 * 4 + j],
                          fmaf(r2, cmb[2 * 4 + j], r3 * cmb[3 * 4 + j])));
        sr[j * D] = __float2bfloat16_rn(fmaf(pst[j], bo, mix));
    }
}

// 4. Final hc_head unweighted mean collapse (and DSpark / DFlash2 aux tap extraction on Flash!):
//    out[m, d] = bf16(0.25f * (s0 + s1 + s2 + s3))
//    When `tap_idx >= 0`, writes into `tap_slab[m, tap_idx * D + d]` instead of `out[m, d]`.
// grid: ((M * D + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_collapse_mean_bf16(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4, D]
        __nv_bfloat16* __restrict__ out,               // [M, D] (or tap_slab [M, n_taps * D])
        int M, int D, int tap_idx, int n_taps) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * D;
    if (idx >= tot) return;
    const int m = idx / D;
    const int d = idx - m * D;
    const __nv_bfloat16* sr = streams + (size_t)m * (size_t)(4 * D) + d;
    const float mean = 0.25f * ((__bfloat162float(sr[0]) + __bfloat162float(sr[D]))
                              + (__bfloat162float(sr[2 * D]) + __bfloat162float(sr[3 * D])));
    const size_t dst_off = (tap_idx >= 0 && n_taps > 0)
        ? ((size_t)m * (size_t)(n_taps * D) + (size_t)(tap_idx * D) + (size_t)d)
        : (size_t)idx;
    out[dst_off] = __float2bfloat16_rn(mean);
}

// =============================================================================
// Wave 6B: Fused L2-Hot Strip mHC Prefill Kernels (cuts mHC DRAM traffic 2.5x!)
//   5. `glm53_mhc_expand_sq_bf16`         : expand [M, D] -> [M, 4, D] + row_sq[M]
//   6. `glm53_mhc_post_mix_sq`            : 1-CTA/row uint4 post_mix (+ optional shared_out add
//                                           + optional tap_mean write) + row_sq[M] straight into L2!
//   7. `glm53_mhc_pre_sinkhorn_from_lin_sq`: takes precomputed row_sq[M] (0 Pass-1 read of streams!),
//                                           reads streams ONCE from L2, collapses in 8 KiB SMEM
//                                           (0 mhc_collapsed DRAM!), emits RMSNormed h_norm[M, D]!
// =============================================================================

// 5. Fused expand + row_sq (1 CTA/row, uint4 coalesced).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_expand_sq_bf16(
        const __nv_bfloat16* __restrict__ embed,   // [M, D]
        __nv_bfloat16* __restrict__ streams,       // [M, 4, D]
        float* __restrict__ row_sq_out,            // [M] F32 (= sum_{4*D} streams^2)
        int M, int D) {
    GLM53_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u4 = D >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(embed + (size_t)m * (size_t)D);
    uint4* s0 = reinterpret_cast<uint4*>(streams + (size_t)m * (size_t)(4 * D));
    uint4* s1 = s0 + d_u4;
    uint4* s2 = s0 + 2 * d_u4;
    uint4* s3 = s0 + 3 * d_u4;
    float sq = 0.0f;
    for (int i = tid; i < d_u4; i += 256) {
        const uint4 v = __ldg(src + i);
        s0[i] = v;
        s1[i] = v;
        s2[i] = v;
        s3[i] = v;
        sq += glm53_mhc_u4_sq_bf16(v);
    }
    __shared__ float s_w[8];
    const float ws = glm53_warp_sum(sq);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) row_sq_out[m] = 4.0f * tot;
}

// 6. Fused 1-CTA/row uint4 mHC Post-Mix + optional `add_out` (e.g. shared_out) + row_sq + optional tap_mean!
//    Designed to run in 256-row L2-hot strips (`8 MiB` streams << 24 MiB GB10 L2) followed immediately by
//    cuBLAS `streams @ fn_w_next^T` (100% L2 hit!) and `glm53_mhc_pre_sinkhorn_from_lin_sq` (100% L2 hit!).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_post_mix_sq(
        __nv_bfloat16* __restrict__ streams,           // [M, 4, D] BF16 (in-place, D%8==0)
        const __nv_bfloat16* __restrict__ block_out,   // [M, D] BF16
        const __nv_bfloat16* __restrict__ add_out,     // optional [M, D] BF16 (e.g. shared_out on TP=1)
        const float* __restrict__ post_in,             // [M, 4] F32
        const float* __restrict__ comb_in,             // [M, 16] F32
        float* __restrict__ row_sq_out,                // optional [M] F32 (= sum_{4*D} new_streams^2)
        __nv_bfloat16* __restrict__ tap_out,           // optional [M, n_taps, D] BF16 (0.25 * sum streams)
        int M, int D, int tap_idx, int n_taps) {
    GLM53_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u4 = D >> 3;

    uint4* s0p = reinterpret_cast<uint4*>(streams + (size_t)m * (size_t)(4 * D));
    uint4* s1p = s0p + d_u4;
    uint4* s2p = s0p + 2 * d_u4;
    uint4* s3p = s0p + 3 * d_u4;
    const uint4* bop = reinterpret_cast<const uint4*>(block_out + (size_t)m * (size_t)D);
    const uint4* aop = (add_out != nullptr) ? reinterpret_cast<const uint4*>(add_out + (size_t)m * (size_t)D) : nullptr;
    uint4* tapp = (tap_out != nullptr && tap_idx >= 0 && n_taps > 0)
        ? reinterpret_cast<uint4*>(tap_out + ((size_t)m * (size_t)n_taps + (size_t)tap_idx) * (size_t)D)
        : nullptr;

    const float* pst = post_in + (size_t)m * 4;
    const float* cmb = comb_in + (size_t)m * 16;
    const float p0 = pst[0], p1 = pst[1], p2 = pst[2], p3 = pst[3];
    const float c00 = cmb[0],  c01 = cmb[1],  c02 = cmb[2],  c03 = cmb[3];
    const float c10 = cmb[4],  c11 = cmb[5],  c12 = cmb[6],  c13 = cmb[7];
    const float c20 = cmb[8],  c21 = cmb[9],  c22 = cmb[10], c23 = cmb[11];
    const float c30 = cmb[12], c31 = cmb[13], c32 = cmb[14], c33 = cmb[15];

    float sq = 0.0f;
    for (int di = tid; di < d_u4; di += 256) {
        const uint4 r0 = s0p[di], r1 = s1p[di], r2 = s2p[di], r3 = s3p[di];
        const uint4 bo = __ldg(bop + di);
        const uint4 ao = (aop != nullptr) ? __ldg(aop + di) : make_uint4(0u, 0u, 0u, 0u);

        uint32_t r0w[4] = {r0.x, r0.y, r0.z, r0.w};
        uint32_t r1w[4] = {r1.x, r1.y, r1.z, r1.w};
        uint32_t r2w[4] = {r2.x, r2.y, r2.z, r2.w};
        uint32_t r3w[4] = {r3.x, r3.y, r3.z, r3.w};
        uint32_t bow[4] = {bo.x, bo.y, bo.z, bo.w};
        uint32_t aow[4] = {ao.x, ao.y, ao.z, ao.w};

        uint32_t o0[4], o1[4], o2[4], o3[4], ot[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[k]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[k]));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2w[k]));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3w[k]));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bow[k]));
            if (aop != nullptr) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aow[k]));
                // Match bf16_add_inplace rounding (`bf16(bo + ao)`)
                const __nv_bfloat162 sum_b = __floats2bfloat162_rn(fb.x + fa.x, fb.y + fa.y);
                fb = __bfloat1622float2(sum_b);
            }
            auto pack = [&](float c0, float c1, float c2, float c3, float pj, float& qx, float& qy) -> uint32_t {
                const float vx = fmaf(pj, fb.x, fmaf(f0.x, c0, fmaf(f1.x, c1, fmaf(f2.x, c2, f3.x * c3))));
                const float vy = fmaf(pj, fb.y, fmaf(f0.y, c0, fmaf(f1.y, c1, fmaf(f2.y, c2, f3.y * c3))));
                const __nv_bfloat162 bp = __floats2bfloat162_rn(vx, vy);
                const float2 fq = __bfloat1622float2(bp);
                qx = fq.x; qy = fq.y;
                sq = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, sq));
                return *reinterpret_cast<const uint32_t*>(&bp);
            };
            float q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y;
            o0[k] = pack(c00, c10, c20, c30, p0, q0x, q0y);
            o1[k] = pack(c01, c11, c21, c31, p1, q1x, q1y);
            o2[k] = pack(c02, c12, c22, c32, p2, q2x, q2y);
            o3[k] = pack(c03, c13, c23, c33, p3, q3x, q3y);
            if (tapp != nullptr) {
                const __nv_bfloat162 tp = __floats2bfloat162_rn(
                    0.25f * ((q0x + q1x) + (q2x + q3x)),
                    0.25f * ((q0y + q1y) + (q2y + q3y)));
                ot[k] = *reinterpret_cast<const uint32_t*>(&tp);
            }
        }
        s0p[di] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        s1p[di] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        s2p[di] = make_uint4(o2[0], o2[1], o2[2], o2[3]);
        s3p[di] = make_uint4(o3[0], o3[1], o3[2], o3[3]);
        if (tapp != nullptr) {
            tapp[di] = make_uint4(ot[0], ot[1], ot[2], ot[3]);
        }
    }

    if (row_sq_out != nullptr) {
        __shared__ float s_w[8];
        const float ws = glm53_warp_sum(sq);
        if (lane == 0) s_w[warp] = ws;
        __syncthreads();
        float tot = (tid < 8) ? s_w[tid] : 0.0f;
        tot = glm53_warp_sum(tot);
        if (tid == 0) row_sq_out[m] = tot;
    }
}

// 7. Zero-reread mHC Sinkhorn + Collapse-in-SMEM + RMSNorm (`row_sq_in` eliminates Pass-1 `streams` read;
//    8 KiB static SMEM `s_col[4096]` eliminates writing & re-reading `mhc_collapsed` in DRAM!).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mhc_pre_sinkhorn_from_lin_sq(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4, D] BF16 (D <= 4096, D%8==0)
        const float* __restrict__ lin_in,              // [M, 24] F32 (= streams @ fn_w^T)
        const float* __restrict__ row_sq_in,           // [M] F32 (= sum_{4*D} streams^2)
        const float* __restrict__ base_b,              // [24] F32
        const float* __restrict__ scale_s,             // [3] F32
        const __nv_bfloat16* __restrict__ norm_weight, // [D] BF16
        float* __restrict__ post_out,                  // [M, 4] F32
        float* __restrict__ comb_out,                  // [M, 16] F32
        __nv_bfloat16* __restrict__ normed_out,        // [M, D] BF16
        int M, int D, int sinkhorn_iters, float rms_eps, float hc_eps) {
    GLM53_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int flat_D = 4 * D;
    const __nv_bfloat16* x_row = streams + (size_t)m * (size_t)flat_D;

    __shared__ float s_w[8];
    __shared__ float s_inv;
    __shared__ float s_pre[4];
    __shared__ uint4 s_col_u4[512]; // 8,192 B = 4,096 BF16 elements (fits D <= 4096 with 0 DRAM spill!)

    if (tid == 0) {
        const float inv_flat = rsqrtf(row_sq_in[m] / (float)flat_D + rms_eps);
        const float* lin = lin_in + (size_t)m * 24;
        const float sc0 = scale_s[0];
        const float sc1 = scale_s[1];
        const float sc2 = scale_s[2];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float pw = (lin[s] * inv_flat) * sc0 + base_b[s];
            const float qw = (lin[4 + s] * inv_flat) * sc1 + base_b[4 + s];
            s_pre[s] = (1.0f / (1.0f + expf(-pw))) + hc_eps;
            post_out[(size_t)m * 4 + s] = 2.0f / (1.0f + expf(-qw));
        }
        float comb[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float lg[4];
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = 8 + i * 4 + j;
                lg[j] = (lin[k] * inv_flat) * sc2 + base_b[k];
                mx = fmaxf(mx, lg[j]);
            }
            float sm = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lg[j] = expf(lg[j] - mx);
                sm += lg[j];
            }
            const float inv_sm = 1.0f / sm;
            #pragma unroll
            for (int j = 0; j < 4; ++j) comb[i][j] = lg[j] * inv_sm + hc_eps;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float csum = (comb[0][j] + comb[1][j]) + (comb[2][j] + comb[3][j]) + hc_eps;
            const float inv_c = 1.0f / csum;
            #pragma unroll
            for (int i = 0; i < 4; ++i) comb[i][j] *= inv_c;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float rsum = (comb[i][0] + comb[i][1]) + (comb[i][2] + comb[i][3]) + hc_eps;
                const float inv_r = 1.0f / rsum;
                #pragma unroll
                for (int j = 0; j < 4; ++j) comb[i][j] *= inv_r;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float csum = (comb[0][j] + comb[1][j]) + (comb[2][j] + comb[3][j]) + hc_eps;
                const float inv_c = 1.0f / csum;
                #pragma unroll
                for (int i = 0; i < 4; ++i) comb[i][j] *= inv_c;
            }
        }
        float* c_dst = comb_out + (size_t)m * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) c_dst[i * 4 + j] = comb[i][j];
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int d_u4 = D >> 3;
    const uint4* s0p = reinterpret_cast<const uint4*>(x_row);
    const uint4* s1p = s0p + d_u4;
    const uint4* s2p = s0p + 2 * d_u4;
    const uint4* s3p = s0p + 3 * d_u4;

    float c_sq = 0.0f;
    for (int i = tid; i < d_u4; i += 256) {
        const uint4 v0 = __ldg(s0p + i), v1 = __ldg(s1p + i), v2 = __ldg(s2p + i), v3 = __ldg(s3p + i);
        uint4 co;
        co.x = glm53_mhc_mix2_bf16(v0.x, v1.x, v2.x, v3.x, p0, p1, p2, p3);
        co.y = glm53_mhc_mix2_bf16(v0.y, v1.y, v2.y, v3.y, p0, p1, p2, p3);
        co.z = glm53_mhc_mix2_bf16(v0.z, v1.z, v2.z, v3.z, p0, p1, p2, p3);
        co.w = glm53_mhc_mix2_bf16(v0.w, v1.w, v2.w, v3.w, p0, p1, p2, p3);
        s_col_u4[i] = co;
        c_sq += glm53_mhc_u4_sq_bf16(co);
    }

    const float nws = glm53_warp_sum(c_sq);
    if (lane == 0) s_w[warp] = nws;
    __syncthreads();
    float ntot = (tid < 8) ? s_w[tid] : 0.0f;
    ntot = glm53_warp_sum(ntot);
    if (tid == 0) s_inv = rsqrtf(ntot / (float)D + rms_eps);
    __syncthreads();
    const float inv_c = s_inv;

    const uint4* nwp = reinterpret_cast<const uint4*>(norm_weight);
    uint4* nop = reinterpret_cast<uint4*>(normed_out + (size_t)m * (size_t)D);
    for (int i = tid; i < d_u4; i += 256) {
        const uint4 cv = s_col_u4[i];
        const uint4 wv = __ldg(nwp + i);
        uint4 no;
        no.x = glm53_mhc_norm2_bf16(cv.x, wv.x, inv_c);
        no.y = glm53_mhc_norm2_bf16(cv.y, wv.y, inv_c);
        no.z = glm53_mhc_norm2_bf16(cv.z, wv.z, inv_c);
        no.w = glm53_mhc_norm2_bf16(cv.w, wv.w, inv_c);
        nop[i] = no;
    }
}
