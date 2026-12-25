// gpu_muse_glimmer/60_vision_mxfp8.cuh — Perception Encoder (50L, 1536d, 16H HD=96) Kernels:
//   - OCP MXFP8 (`F8_E4M3` + `ue8m0` block-32) F64 MMA GEMM (`mg_vit_mx8_gemm`) + BF16 bias
//   - LayerNorm F32 (`mg_vit_layernorm_f32`), AddPos+LayerNorm, Residual+Bias, Exact GELU
//   - 2D Interleaved Axial RoPE (`HD=96`: pairs `0..24` W, pairs `24..48` H)
//   - Window/Full Bidirectional Attention (`HD=96`, scale = 1/sqrt(96))
//   - Image & Video (`2x2` spatial pool + `.permute(0, 2, 1)` channel-interleaved pixel shuffle) + Scatter
#pragma once

__device__ __forceinline__ void mg_vit_mx8_block(
        float (&acc)[2][4], const uint4 w0, const uint4 w1, const uint2 sc,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    #pragma unroll
    for (int gs = 0; gs < 2; ++gs) {
        const uint4 ax = gs ? xa1 : xa0, bx = gs ? xb1 : xb0;
        const uint32_t c0lo = gs ? w0.z : w0.x, c0hi = gs ? w0.w : w0.y;
        const uint32_t c1lo = gs ? w1.z : w1.x, c1hi = gs ? w1.w : w1.y;
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
        mg_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(c0lo), mg_e4m3x2(c0lo >> 16));
        mg_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(c0hi), mg_e4m3x2(c0hi >> 16));
        mg_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(c1lo), mg_e4m3x2(c1lo >> 16));
        mg_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(c1hi), mg_e4m3x2(c1hi >> 16));
        const float f00 = mg_ue8m0_to_f32((sc.x >> (8 * gs)) & 0xFFu);
        const float f01 = mg_ue8m0_to_f32((sc.x >> (8 * (2 + gs))) & 0xFFu);
        const float f10 = mg_ue8m0_to_f32((sc.y >> (8 * gs)) & 0xFFu);
        const float f11 = mg_ue8m0_to_f32((sc.y >> (8 * (2 + gs))) & 0xFFu);
        acc[0][0] = fmaf(p0[0], f00, acc[0][0]); acc[0][1] = fmaf(p0[1], f01, acc[0][1]);
        acc[0][2] = fmaf(p0[2], f00, acc[0][2]); acc[0][3] = fmaf(p0[3], f01, acc[0][3]);
        acc[1][0] = fmaf(p1[0], f10, acc[1][0]); acc[1][1] = fmaf(p1[1], f11, acc[1][1]);
        acc[1][2] = fmaf(p1[2], f10, acc[1][2]); acc[1][3] = fmaf(p1[3], f11, acc[1][3]);
    }
}

// MXFP8 F64 MMA with F16 activations `X[M, K]` + optional `bias[N]` BF16 -> `out_bf16[M, N]`.
extern "C" __global__ __launch_bounds__(128) void mg_vit_mx8_gemm(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out_bf16,
        int M, int K, int N, int apply_gelu) {
    MG_PDL_ENTRY();
    const int KB = K >> 6;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_32 * 512;
    const size_t ts_stride = (size_t)KB * 32 + (size_t)has_32 * 16;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = blockIdx.y * 16;
    if (m0 >= M) return;

    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;

    const uint8_t* wbase = W + (size_t)tile * tw_stride;
    const uint8_t* sbase = S + (size_t)tile * ts_stride;
    const uint8_t* wt = wbase + lane * 16;
    const uint8_t* st = sbase + tig * 8;
    const __half* xa = X + (size_t)ta * K + 8 * tig;
    const __half* xb = X + (size_t)tb * K + 8 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = mg_ldw4(wt + (size_t)b * 1024);
        const uint4 w1 = mg_ldw4(wt + (size_t)b * 1024 + 512);
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(st + (size_t)b * 32));
        const int k = b * 64;
        const uint4 xa0 = mg_lda4_f16(xa + k), xa1 = mg_lda4_f16(xa + k + 32);
        const uint4 xb0 = m_le8 ? xa0 : mg_lda4_f16(xb + k);
        const uint4 xb1 = m_le8 ? xa1 : mg_lda4_f16(xb + k + 32);
        mg_vit_mx8_block(acc, w0, w1, sc, xa0, xa1, xb0, xb1);
    }
    if (has_32) {
        const int k = KB * 64;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + 256 + lane * 8));
        const uint32_t sch = __ldg(reinterpret_cast<const uint32_t*>(sbase + (size_t)KB * 32 + tig * 4));
        const uint4 ax = mg_lda4_f16(xa + k), bx = m_le8 ? ax : mg_lda4_f16(xb + k);
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
        mg_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(w0h.x), mg_e4m3x2(w0h.x >> 16));
        mg_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(w0h.y), mg_e4m3x2(w0h.y >> 16));
        mg_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(w1h.x), mg_e4m3x2(w1h.x >> 16));
        mg_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(w1h.y), mg_e4m3x2(w1h.y >> 16));
        const float f00 = mg_ue8m0_to_f32(sch & 0xFFu);
        const float f01 = mg_ue8m0_to_f32((sch >> 8) & 0xFFu);
        const float f10 = mg_ue8m0_to_f32((sch >> 16) & 0xFFu);
        const float f11 = mg_ue8m0_to_f32(sch >> 24);
        acc[0][0] = fmaf(p0[0], f00, acc[0][0]); acc[0][1] = fmaf(p0[1], f01, acc[0][1]);
        acc[0][2] = fmaf(p0[2], f00, acc[0][2]); acc[0][3] = fmaf(p0[3], f01, acc[0][3]);
        acc[1][0] = fmaf(p1[0], f10, acc[1][0]); acc[1][1] = fmaf(p1[1], f11, acc[1][1]);
        acc[1][2] = fmaf(p1[2], f10, acc[1][2]); acc[1][3] = fmaf(p1[3], f11, acc[1][3]);
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        float b0 = 0.f, b1 = 0.f;
        if (bias) {
            b0 = __bfloat162float(bias[n]);
            b1 = __bfloat162float(bias[n + 1]);
        }
        float r0 = acc[h][0] + b0, r1 = acc[h][1] + b1;
        float r2 = acc[h][2] + b0, r3 = acc[h][3] + b1;
        if (apply_gelu) {
            const float inv_s2 = 0.7071067811865475f;
            r0 = 0.5f * r0 * (1.0f + erff(r0 * inv_s2));
            r1 = 0.5f * r1 * (1.0f + erff(r1 * inv_s2));
            r2 = 0.5f * r2 * (1.0f + erff(r2 * inv_s2));
            r3 = 0.5f * r3 * (1.0f + erff(r3 * inv_s2));
        }
        if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(r0, r1);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(r2, r3);
    }
}

// Wide MXFP8 F64 MMA Prefill (`BM=64, BN=64, 4 warps`, 2-stage `cp.async` SMEM `X`) -> 4x weight HBM reuse!
extern "C" __global__ __launch_bounds__(128, 3) void mg_vit_mx8_gemm_pf(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        const __half* __restrict__ X,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out_bf16,
        int M, int K, int N, int apply_gelu) {
    MG_PDL_ENTRY();
    const int KB = K >> 6;
    const int has_32 = (K & 32) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_32 * 512;
    const size_t ts_stride = (size_t)KB * 32 + (size_t)has_32 * 16;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x * 4 + warp;
    const int m0 = (int)blockIdx.y * 64;
    if (m0 >= M || (int)blockIdx.x * 4 * 16 >= N) return;
    const bool live_t = (tile * 16 < N);

    __shared__ __half Xs[2][64][72];
    auto load_x_stage = [&](int s, int k_off) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 3, kc = (idx & 7) * 8;
            const int gr = m0 + qr;
            void* dst = &Xs[s][qr][kc];
            if (gr < M) mg_cp16(dst, X + (size_t)gr * K + k_off + kc);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        mg_cp_commit();
    };

    const int clamp_t = min(tile, max(0, ((N + 15) >> 4) - 1));
    const uint8_t* wbase = W + (size_t)clamp_t * tw_stride;
    const uint8_t* sbase = S + (size_t)clamp_t * ts_stride;
    const uint8_t* wt = wbase + lane * 16;
    const uint8_t* st = sbase + tig * 8;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    if (KB > 0) load_x_stage(0, 0);
    for (int b = 0; b < KB; ++b) {
        const int cur = b & 1, nxt = cur ^ 1;
        if (b + 1 < KB) {
            load_x_stage(nxt, (b + 1) * 64);
            mg_cp_wait<1>();
        } else {
            mg_cp_wait<0>();
        }
        __syncthreads();
        if (live_t) {
            const uint4 w0 = mg_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = mg_ldw4(wt + (size_t)b * 1024 + 512);
            const uint2 sc = __ldg(reinterpret_cast<const uint2*>(st + (size_t)b * 32));
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint4 xa0 = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][8 * tig]);
                const uint4 xb0 = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][8 * tig]);
                const uint4 xa1 = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][32 + 8 * tig]);
                const uint4 xb1 = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][32 + 8 * tig]);
                mg_vit_mx8_block(acc[mi], w0, w1, sc, xa0, xa1, xb0, xb1);
            }
        }
        __syncthreads();
    }

    if (!live_t) return;
    if (has_32) {
        const int k = KB * 64;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(wbase + (size_t)KB * 1024 + 256 + lane * 8));
        const uint32_t sch = __ldg(reinterpret_cast<const uint32_t*>(sbase + (size_t)KB * 32 + tig * 4));
        const float f00 = mg_ue8m0_to_f32(sch & 0xFFu);
        const float f01 = mg_ue8m0_to_f32((sch >> 8) & 0xFFu);
        const float f10 = mg_ue8m0_to_f32((sch >> 16) & 0xFFu);
        const float f11 = mg_ue8m0_to_f32(sch >> 24);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ta = min(m0 + mi * 16 + gid, M - 1);
            const int tb = min(m0 + mi * 16 + gid + 8, M - 1);
            const uint4 ax = mg_lda4_f16(X + (size_t)ta * K + k + 8 * tig);
            const uint4 bx = mg_lda4_f16(X + (size_t)tb * K + k + 8 * tig);
            float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
            mg_mma_f16(p0, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(w0h.x), mg_e4m3x2(w0h.x >> 16));
            mg_mma_f16(p0, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(w0h.y), mg_e4m3x2(w0h.y >> 16));
            mg_mma_f16(p1, ax.x, bx.x, ax.y, bx.y, mg_e4m3x2(w1h.x), mg_e4m3x2(w1h.x >> 16));
            mg_mma_f16(p1, ax.z, bx.z, ax.w, bx.w, mg_e4m3x2(w1h.y), mg_e4m3x2(w1h.y >> 16));
            acc[mi][0][0] = fmaf(p0[0], f00, acc[mi][0][0]); acc[mi][0][1] = fmaf(p0[1], f01, acc[mi][0][1]);
            acc[mi][0][2] = fmaf(p0[2], f00, acc[mi][0][2]); acc[mi][0][3] = fmaf(p0[3], f01, acc[mi][0][3]);
            acc[mi][1][0] = fmaf(p1[0], f10, acc[mi][1][0]); acc[mi][1][1] = fmaf(p1[1], f11, acc[mi][1][1]);
            acc[mi][1][2] = fmaf(p1[2], f10, acc[mi][1][2]); acc[mi][1][3] = fmaf(p1[3], f11, acc[mi][1][3]);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        float b0 = 0.f, b1 = 0.f;
        if (bias) { b0 = __bfloat162float(bias[n]); b1 = __bfloat162float(bias[n + 1]); }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ra = m0 + mi * 16 + gid, rb = ra + 8;
            float r0 = acc[mi][h][0] + b0, r1 = acc[mi][h][1] + b1;
            float r2 = acc[mi][h][2] + b0, r3 = acc[mi][h][3] + b1;
            if (apply_gelu) {
                const float inv_s2 = 0.7071067811865475f;
                r0 = 0.5f * r0 * (1.0f + erff(r0 * inv_s2));
                r1 = 0.5f * r1 * (1.0f + erff(r1 * inv_s2));
                r2 = 0.5f * r2 * (1.0f + erff(r2 * inv_s2));
                r3 = 0.5f * r3 * (1.0f + erff(r3 * inv_s2));
            }
            if (ra < M) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n]) = __floats2bfloat162_rn(r0, r1);
            if (rb < M) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n]) = __floats2bfloat162_rn(r2, r3);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_vit_bias_gelu(
        __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ bias,
        int M, int N, int apply_gelu) {
    MG_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= M) return;
    float v = __bfloat162float(x[(size_t)r * N + c]);
    if (bias) v += __bfloat162float(bias[c]);
    if (apply_gelu) {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    x[(size_t)r * N + c] = __float2bfloat16_rn(v);
}

extern "C" __global__ __launch_bounds__(256) void mg_vit_add_bf16(
        __nv_bfloat16* __restrict__ a,
        const __nv_bfloat16* __restrict__ b,
        int n) {
    MG_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

extern "C" __global__ __launch_bounds__(256) void mg_vit_layernorm(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        const __nv_bfloat16* __restrict__ b,
        __nv_bfloat16* __restrict__ out_bf16,
        __half* __restrict__ out_f16,
        int M, int D, float eps) {
    MG_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)r * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += __bfloat162float(xr[i]);
    sum = mg_warp_sum(sum);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sw[k];
        sw[0] = tot / (float)D;
    }
    __syncthreads();
    const float mean = sw[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float diff = __bfloat162float(xr[i]) - mean;
        var = fmaf(diff, diff, var);
    }
    var = mg_warp_sum(var);
    if ((tid & 31) == 0) sw[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sw[k];
        sw[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    for (int i = tid; i < D; i += 256) {
        const float y = (__bfloat162float(xr[i]) - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        if (out_bf16) out_bf16[(size_t)r * D + i] = __float2bfloat16_rn(y);
        if (out_f16)  out_f16[(size_t)r * D + i]  = __float2half_rn(y);
    }
}

// 2D Interleaved Axial RoPE (`HD = 96`, `half_dim = 48`): rotates `(2k, 2k+1)` pairs on Q and K.
// Grid: `(2 * n_heads, P, 1)`, Block: `64` (lanes `0..47` handle pair `lane`).
extern "C" __global__ __launch_bounds__(64) void mg_vit_rope2d_interleaved(
        __nv_bfloat16* __restrict__ q,
        __nv_bfloat16* __restrict__ k,
        const float* __restrict__ cos_2d,
        const float* __restrict__ sin_2d,
        int P, int n_heads) {
    MG_PDL_ENTRY();
    const int idx_h = blockIdx.x, p = blockIdx.y, pair = threadIdx.x;
    if (p >= P || pair >= 48) return;
    const bool is_k = (idx_h >= n_heads);
    const int h = is_k ? (idx_h - n_heads) : idx_h;
    if (h >= n_heads) return;

    __nv_bfloat16* ptr = (is_k ? k : q) + ((size_t)p * n_heads + h) * 96 + pair * 2;
    const float c = cos_2d[(size_t)p * 48 + pair];
    const float s = sin_2d[(size_t)p * 48 + pair];
    const float x0 = __bfloat162float(ptr[0]);
    const float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16_rn(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16_rn(x1 * c + x0 * s);
}

// Bidirectional `HD = 96` Attention (`P` tokens, `16` heads, window `[win_start[p], win_end[p])` or full `[0, P)`).
// Grid: `(n_heads, P, 1)`, Block: `64` (`lanes 0..47` hold 2 dims each `[2*lane, 2*lane+1]` -> zero `.local` spills).
extern "C" __global__ __launch_bounds__(64) void mg_vit_attn_hd96(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const int* __restrict__ win_start,
        const int* __restrict__ win_end,
        __nv_bfloat16* __restrict__ out,
        __half* __restrict__ out_f16,
        int P, int n_heads, float scale) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, p = blockIdx.y, tid = threadIdx.x;
    if (h >= n_heads || p >= P) return;

    const int kp0 = win_start ? win_start[p] : 0;
    const int kp1 = win_end   ? win_end[p]   : P;
    const bool active = (tid < 48);

    const __nv_bfloat16* qv = q + ((size_t)p * n_heads + h) * 96;
    const float scale_l2 = scale * MG_LOG2E;
    const float q0 = active ? (__bfloat162float(qv[tid * 2 + 0]) * scale_l2) : 0.f;
    const float q1 = active ? (__bfloat162float(qv[tid * 2 + 1]) * scale_l2) : 0.f;

    __shared__ float sw_sum[2];
    const int warp = tid >> 5, lane = tid & 31;

    float m_max = -3.402823466e+38f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;

    for (int kp = kp0; kp < kp1; ++kp) {
        const __nv_bfloat16* kv = k + ((size_t)kp * n_heads + h) * 96;
        const __nv_bfloat16* vv = v + ((size_t)kp * n_heads + h) * 96;
        float dot = 0.0f;
        if (active) {
            dot = fmaf(q0, __bfloat162float(kv[tid * 2 + 0]), q1 * __bfloat162float(kv[tid * 2 + 1]));
        }
        dot = mg_warp_sum(dot);
        if (lane == 0) sw_sum[warp] = dot;
        __syncthreads();
        const float score = sw_sum[0] + sw_sum[1];
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max > -1e37f) ? exp2f(m_max - m_new) : 0.0f;
        const float beta  = exp2f(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
        if (active) {
            a0 = a0 * alpha + beta * __bfloat162float(vv[tid * 2 + 0]);
            a1 = a1 * alpha + beta * __bfloat162float(vv[tid * 2 + 1]);
        }
    }

    if (active) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float y0 = a0 * inv_l, y1 = a1 * inv_l;
        const size_t dst = ((size_t)p * n_heads + h) * 96 + tid * 2;
        if (out) {
            out[dst + 0] = __float2bfloat16_rn(y0);
            out[dst + 1] = __float2bfloat16_rn(y1);
        }
        if (out_f16) {
            out_f16[dst + 0] = __float2half_rn(y0);
            out_f16[dst + 1] = __float2half_rn(y1);
        }
    }
}

// Tiled Tensor-Core `HD = 96` Bidirectional Window/Full Attention (`BM = 64, BN = 16, 4 warps, exp2f`).
// Grid: `(n_heads, ceil(P / 64), 1)`, Block: `128`.
extern "C" __global__ __launch_bounds__(128) void mg_vit_attn_hd96_tc(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const int* __restrict__ win_start,
        const int* __restrict__ win_end,
        __nv_bfloat16* __restrict__ out,
        __half* __restrict__ out_f16,
        int P, int n_heads, float scale) {
    MG_PDL_ENTRY();
    const int h = (int)blockIdx.x, p_cta = (int)blockIdx.y * 64;
    if (h >= n_heads || p_cta >= P) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int lm = lane >> 3, lr = lane & 7;
    const int p_warp = p_cta + warp * 16;
    const float scale_l2 = scale * MG_LOG2E;

    __shared__ __nv_bfloat16 Qs[64][104];
    __shared__ __nv_bfloat16 Ks[16][104];
    __shared__ __nv_bfloat16 Vs[16][104];

    for (int idx = tid; idx < 64 * 12; idx += 128) {
        const int qr = idx / 12, qc = (idx % 12) * 8;
        const int gr = p_cta + qr;
        if (gr < P) {
            *reinterpret_cast<uint4*>(&Qs[qr][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * n_heads + h) * 96 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[qr][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int pa = p_warp + gid, pb = pa + 8;
    const int wsa = (win_start && pa < P) ? win_start[pa] : 0;
    const int wea = (win_end   && pa < P) ? win_end[pa]   : P;
    const int wsb = (win_start && pb < P) ? win_start[pb] : 0;
    const int web = (win_end   && pb < P) ? win_end[pb]   : P;

    __shared__ int s_lo[2], s_hi[2];
    int k_lo = 0, k_hi = P;
    if (win_start && win_end) {
        int lo = P, hi = 0;
        if (tid < 64 && p_cta + tid < P) {
            lo = win_start[p_cta + tid];
            hi = win_end[p_cta + tid];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
            hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
        }
        if (warp < 2 && lane == 0) { s_lo[warp] = lo; s_hi[warp] = hi; }
        __syncthreads();
        k_lo = max(0, min(s_lo[0], s_lo[1]));
        k_hi = min(P, max(s_hi[0], s_hi[1]));
    }

    float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
    float l_a = 0.0f, l_b = 0.0f;
    float acc_o[12][4];
    #pragma unroll
    for (int d = 0; d < 12; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    for (int k0 = k_lo; k0 < k_hi; k0 += 16) {
        for (int idx = tid; idx < 16 * 12; idx += 128) {
            const int ki = idx / 12, kc = (idx % 12) * 8;
            const int kp = k0 + ki;
            if (kp < k_hi) {
                const size_t off = ((size_t)kp * n_heads + h) * 96 + kc;
                *reinterpret_cast<uint4*>(&Ks[ki][kc]) = __ldg(reinterpret_cast<const uint4*>(k + off));
                *reinterpret_cast<uint4*>(&Vs[ki][kc]) = __ldg(reinterpret_cast<const uint4*>(v + off));
            } else {
                *reinterpret_cast<uint4*>(&Ks[ki][kc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&Vs[ki][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (p_warp < P) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 96; kk += 16) {
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                mg_ldm_x4(a0, a1, a2, a3, &Qs[warp * 16 + (lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
                mg_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
                mg_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
                mg_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
            }
            const int c00 = k0 + 2 * tig, c01 = c00 + 1;
            const int c10 = k0 + 8 + 2 * tig, c11 = c10 + 1;
            s0[0] = (pa < P && c00 >= wsa && c00 < wea) ? (s0[0] * scale_l2) : -3.402823466e+38f;
            s0[1] = (pa < P && c01 >= wsa && c01 < wea) ? (s0[1] * scale_l2) : -3.402823466e+38f;
            s1[0] = (pa < P && c10 >= wsa && c10 < wea) ? (s1[0] * scale_l2) : -3.402823466e+38f;
            s1[1] = (pa < P && c11 >= wsa && c11 < wea) ? (s1[1] * scale_l2) : -3.402823466e+38f;

            s0[2] = (pb < P && c00 >= wsb && c00 < web) ? (s0[2] * scale_l2) : -3.402823466e+38f;
            s0[3] = (pb < P && c01 >= wsb && c01 < web) ? (s0[3] * scale_l2) : -3.402823466e+38f;
            s1[2] = (pb < P && c10 >= wsb && c10 < web) ? (s1[2] * scale_l2) : -3.402823466e+38f;
            s1[3] = (pb < P && c11 >= wsb && c11 < web) ? (s1[3] * scale_l2) : -3.402823466e+38f;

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
            m_a = m_new_a; m_b = m_new_b;

            #pragma unroll
            for (int d = 0; d < 12; ++d) {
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
            for (int dp2 = 0; dp2 < 6; ++dp2) {
                uint32_t vb0a, vb1a, vb0b, vb1b;
                mg_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
                mg_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
                mg_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
            }
        }
        __syncthreads();
    }

    if (p_warp < P) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 12; ++d) {
            const int col = d * 8 + 2 * tig;
            if (pa < P) {
                const float v0 = acc_o[d][0] * inv_la, v1 = acc_o[d][1] * inv_la;
                const size_t off_a = ((size_t)pa * n_heads + h) * 96 + col;
                if (out) *reinterpret_cast<__nv_bfloat162*>(&out[off_a]) = __floats2bfloat162_rn(v0, v1);
                if (out_f16) *reinterpret_cast<__half2*>(&out_f16[off_a]) = __floats2half2_rn(v0, v1);
            }
            if (pb < P) {
                const float v2 = acc_o[d][2] * inv_lb, v3 = acc_o[d][3] * inv_lb;
                const size_t off_b = ((size_t)pb * n_heads + h) * 96 + col;
                if (out) *reinterpret_cast<__nv_bfloat162*>(&out[off_b]) = __floats2bfloat162_rn(v2, v3);
                if (out_f16) *reinterpret_cast<__half2*>(&out_f16[off_b]) = __floats2half2_rn(v2, v3);
            }
        }
    }
}

// Scatter encoded vision/video embeddings (`[n_vis, D]` BF16) into decoder embedding sequence (`[M, D]`).
extern "C" __global__ __launch_bounds__(256) void mg_scatter_vision_embeds(
        const __nv_bfloat16* __restrict__ vis_embs,
        const int* __restrict__ dst_rows,
        __nv_bfloat16* __restrict__ seq_embs,
        int n_vis, int D) {
    MG_PDL_ENTRY();
    const int i = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vis || c >= D) return;
    const int row = dst_rows[i];
    if (row >= 0) {
        seq_embs[(size_t)row * D + c] = vis_embs[(size_t)i * D + c];
    }
}

// Temporal-pool (video `samples == 4`, image `samples == 1`) + 2x2 channel-first pixel shuffle:
//   x_flat[t, pos, c] = mean_{s=0..samples-1} x[pixel_perm[(t * ff + pos) * samples + s], c]
//   out[t, c * ff + pos] = x_flat[t, pos, c]   (matches `.view(-1, ff, D).permute(0, 2, 1)`!)
// Grid: `(ceil(D / 256), n_out, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void mg_vit_pool_pixel_shuffle(
        const __nv_bfloat16* __restrict__ x,
        const int* __restrict__ pixel_perm,
        __nv_bfloat16* __restrict__ out,
        int n_out, int D, int ff, int samples) {
    MG_PDL_ENTRY();
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_out || c >= D) return;
    const float inv_s = (samples > 1) ? (1.0f / (float)samples) : 1.0f;
    const int out_stride = D * ff;
    for (int pos = 0; pos < ff; ++pos) {
        float acc = 0.0f;
        const int base = (t * ff + pos) * samples;
        for (int s = 0; s < samples; ++s) {
            const int src_p = pixel_perm[base + s];
            acc += __bfloat162float(x[(size_t)src_p * D + c]);
        }
        out[(size_t)t * out_stride + (size_t)c * ff + pos] = __float2bfloat16_rn(acc * inv_s);
    }
}

// Arbitrary-K BF16 Linear + optional bias + optional exact GELU (`patch_embedder` K=588, etc.).
// Grid: `(ceil(N / 4), M, 1)`, Block: `128` (4 warps, 1 output element per warp).
extern "C" __global__ __launch_bounds__(128) void mg_vit_bf16_linear(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out,
        int M, int K, int N, int apply_gelu) {
    MG_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    float dot = 0.0f;
    for (int k = lane * 2; k + 1 < K; k += 64) {
        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(xr + k);
        const __nv_bfloat162 wv = *reinterpret_cast<const __nv_bfloat162*>(wr + k);
        dot = fmaf(__bfloat162float(xv.x), __bfloat162float(wv.x), dot);
        dot = fmaf(__bfloat162float(xv.y), __bfloat162float(wv.y), dot);
    }
    if ((K & 1) && lane == 0) {
        dot = fmaf(__bfloat162float(xr[K - 1]), __bfloat162float(wr[K - 1]), dot);
    }
    dot = mg_warp_sum(dot);
    if (lane == 0) {
        if (bias) dot += __bfloat162float(bias[n]);
        if (apply_gelu) dot = 0.5f * dot * (1.0f + erff(dot * 0.7071067811865475f));
        out[(size_t)m * N + n] = __float2bfloat16_rn(dot);
    }
}

// Gather/scatter patch order (`sparse_perm` / `inv_perm`): `dst[p, c] = src[perm[p], c]`.
extern "C" __global__ __launch_bounds__(256) void mg_vit_permute_gather(
        const __nv_bfloat16* __restrict__ src,
        const int* __restrict__ perm,
        __nv_bfloat16* __restrict__ dst,
        int P, int D) {
    MG_PDL_ENTRY();
    const int p = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (p >= P || c >= D) return;
    const int src_p = perm[p];
    dst[(size_t)p * D + c] = src[(size_t)src_p * D + c];
}
