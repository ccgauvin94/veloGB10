#pragma once
// kernels/gpu_hy4/10_ihc4_engram.cuh — Hy4-flash iHC-4 HyperConnections, HyperHead+Norm fusion,
// and External Engram gating kernels (`HY4_PDL_ENTRY()`, 0 .local spills).

// 1. iHC-4 Pre-Collapse + RMSNorm:
//    Mixes 4 BF16 residual streams -> `[pre (4), post (4)]` in FP32, collapses `sum(pre * stream)`,
//    BF16-rounds, then RMSNorms with `norm_weight`.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_ihc_pre_collapse_norm_bf16(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4 * D] BF16
        const float* __restrict__ hc_fn,               // [8, 4 * D] F32
        const float* __restrict__ hc_base,             // [8] F32
        const float* __restrict__ hc_scale,            // [2] F32
        const __nv_bfloat16* __restrict__ norm_weight, // [D] BF16
        float* __restrict__ post_out,                  // [M, 4] F32
        __nv_bfloat16* __restrict__ normed_out,        // [M, D] BF16
        int M, int D, float rms_eps, float hc_eps, float hc_mag) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int W = 4 * D;
    const __nv_bfloat16* x_row = streams + (size_t)m * (size_t)W;

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (int i = tid; i < W; i += 256) {
        const float v = __bfloat162float(x_row[i]);
        sq = fmaf(v, v, sq);
        d0 = fmaf(v, __ldg(&hc_fn[0u * (size_t)W + (size_t)i]), d0);
        d1 = fmaf(v, __ldg(&hc_fn[1u * (size_t)W + (size_t)i]), d1);
        d2 = fmaf(v, __ldg(&hc_fn[2u * (size_t)W + (size_t)i]), d2);
        d3 = fmaf(v, __ldg(&hc_fn[3u * (size_t)W + (size_t)i]), d3);
        d4 = fmaf(v, __ldg(&hc_fn[4u * (size_t)W + (size_t)i]), d4);
        d5 = fmaf(v, __ldg(&hc_fn[5u * (size_t)W + (size_t)i]), d5);
        d6 = fmaf(v, __ldg(&hc_fn[6u * (size_t)W + (size_t)i]), d6);
        d7 = fmaf(v, __ldg(&hc_fn[7u * (size_t)W + (size_t)i]), d7);
    }

    __shared__ float sw[9][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Avoid runtime-indexed local array by passing explicit args through helper lambda
    auto reduce_slot = [&](int k, float v) {
        const float ws = hy4_warp_sum(v);
        if (lane == 0) sw[k][warp] = ws;
    };
    reduce_slot(0, sq);
    reduce_slot(1, d0); reduce_slot(2, d1); reduce_slot(3, d2); reduce_slot(4, d3);
    reduce_slot(5, d4); reduce_slot(6, d5); reduce_slot(7, d6); reduce_slot(8, d7);
    __syncthreads();

    __shared__ float s_pre[4];
    if (tid == 0) {
        float acc_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc_sq += sw[0][w];
        const float rstd = rsqrtf(acc_sq / (float)W + rms_eps);
        const float sc_pre = hc_scale[0];
        const float sc_post = hc_scale[1];
        float* pdst = post_out + (size_t)m * 4u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float dot_pre = 0.0f, dot_post = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                dot_pre += sw[1 + c][w];
                dot_post += sw[5 + c][w];
            }
            const float lp = (dot_pre * rstd) * sc_pre + hc_base[c];
            s_pre[c] = (1.0f / (1.0f + expf(-lp))) + hc_eps;
            const float lq = (dot_post * rstd) * sc_post + hc_base[4 + c];
            pdst[c] = hc_mag * (1.0f / (1.0f + expf(-lq))) + hc_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    __nv_bfloat16* dst = normed_out + (size_t)m * (size_t)D;
    float c_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float s = fmaf(p0, __bfloat162float(x_row[d]),
                        fmaf(p1, __bfloat162float(x_row[D + d]),
                        fmaf(p2, __bfloat162float(x_row[2 * D + d]),
                             p3 * __bfloat162float(x_row[3 * D + d]))));
        const __nv_bfloat16 bf = __float2bfloat16_rn(s);
        dst[d] = bf;
        const float cb = __bfloat162float(bf);
        c_sq = fmaf(cb, cb, c_sq);
    }

    const float wc = hy4_warp_sum(c_sq);
    if (lane == 0) sw[0][warp] = wc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[0][w];
        sw[0][0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    const float inv = sw[0][0];
    for (int d = tid; d < D; d += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(dst[d]) * inv));
        dst[d] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_weight[d]));
    }
}

// 2. iHC-4 Post-Add: streams[m, c, d] = bf16(post[m, c] * sublayer[m, d] + streams[m, c, d]).
// grid: ((M * D + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_ihc_post_add_bf16(
        __nv_bfloat16* __restrict__ streams,
        const __nv_bfloat16* __restrict__ sublayer,
        const float* __restrict__ post_in,
        int M, int D) {
    HY4_PDL_ENTRY();
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t tot = (size_t)M * (size_t)D;
    if (idx >= tot) return;
    const size_t m = idx / (size_t)D;
    const size_t d = idx - m * (size_t)D;
    const float y = __bfloat162float(sublayer[idx]);
    const float* pst = post_in + m * 4u;
    __nv_bfloat16* sr = streams + m * (size_t)(4 * D) + d;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        sr[(size_t)c * (size_t)D] = __float2bfloat16_rn(fmaf(pst[c], y, __bfloat162float(sr[(size_t)c * (size_t)D])));
    }
}

// 3. Fused HYV4FlashHyperHead + Final model.norm (RMSNorm) in ONE pass!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_hc_head_collapse_norm_bf16(
        const __nv_bfloat16* __restrict__ streams,     // [M, 4 * D] BF16
        const float* __restrict__ hc_head_fn,          // [4, 4 * D] F32
        const float* __restrict__ hc_head_base,        // [4] F32
        const float* __restrict__ hc_head_scale,       // [1] F32
        const __nv_bfloat16* __restrict__ norm_weight, // [D] BF16
        __nv_bfloat16* __restrict__ out,               // [M, D] BF16
        int M, int D, float rms_eps, float hc_eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int W = 4 * D;
    const __nv_bfloat16* x_row = streams + (size_t)m * (size_t)W;

    float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = tid; i < W; i += 256) {
        const float v = __bfloat162float(x_row[i]);
        sq = fmaf(v, v, sq);
        d0 = fmaf(v, __ldg(&hc_head_fn[0u * (size_t)W + (size_t)i]), d0);
        d1 = fmaf(v, __ldg(&hc_head_fn[1u * (size_t)W + (size_t)i]), d1);
        d2 = fmaf(v, __ldg(&hc_head_fn[2u * (size_t)W + (size_t)i]), d2);
        d3 = fmaf(v, __ldg(&hc_head_fn[3u * (size_t)W + (size_t)i]), d3);
    }

    __shared__ float sw[5][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto red = [&](int k, float v) {
        const float ws = hy4_warp_sum(v);
        if (lane == 0) sw[k][warp] = ws;
    };
    red(0, sq); red(1, d0); red(2, d1); red(3, d2); red(4, d3);
    __syncthreads();

    __shared__ float s_w[4];
    if (tid == 0) {
        float acc_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc_sq += sw[0][w];
        const float rstd = rsqrtf(acc_sq / (float)W + rms_eps);
        const float sc = hc_head_scale[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float d = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) d += sw[1 + c][w];
            s_w[c] = (1.0f / (1.0f + expf(-((d * rstd) * sc + hc_head_base[c])))) + hc_eps;
        }
    }
    __syncthreads();

    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
    __nv_bfloat16* dst = out + (size_t)m * (size_t)D;
    float c_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float s = fmaf(w0, __bfloat162float(x_row[d]),
                        fmaf(w1, __bfloat162float(x_row[D + d]),
                        fmaf(w2, __bfloat162float(x_row[2 * D + d]),
                             w3 * __bfloat162float(x_row[3 * D + d]))));
        const __nv_bfloat16 bf = __float2bfloat16_rn(s);
        dst[d] = bf;
        const float cb = __bfloat162float(bf);
        c_sq = fmaf(cb, cb, c_sq);
    }

    const float wc = hy4_warp_sum(c_sq);
    if (lane == 0) sw[0][warp] = wc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[0][w];
        sw[0][0] = rsqrtf(tot / (float)D + rms_eps);
    }
    __syncthreads();
    const float inv = sw[0][0];
    for (int d = tid; d < D; d += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(dst[d]) * inv));
        dst[d] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_weight[d]));
    }
}

// 4. Engram dynamic per-head E4M3FN round-trip + per-head RMSNorm (`D_eng <= 128`).
// grid: (M, H_eng), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_engram_fp8_norm_bf16(
        const __nv_bfloat16* __restrict__ raw_emb,    // [M, H_eng, D_eng] BF16
        const __nv_bfloat16* __restrict__ head_norms, // [H_eng, D_eng] BF16
        __nv_bfloat16* __restrict__ out_emb,          // [M, H_eng * D_eng] BF16
        int M, int H_eng, int D_eng, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= H_eng) return;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)m * (size_t)H_eng + (size_t)h) * (size_t)D_eng;

    const float v = (tid < D_eng) ? __bfloat162float(raw_emb[base + (size_t)tid]) : 0.0f;
    float av = hy4_warp_max(fabsf(v));
    __shared__ float sw[4];
    if ((tid & 31) == 0) sw[tid >> 5] = av;
    __syncthreads();
    if (tid == 0) {
        const float mx = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
        sw[0] = fmaxf(mx, 1e-12f) / 448.0f;
    }
    __syncthreads();
    const float scale = sw[0];

    float x_rt = 0.0f;
    if (tid < D_eng) {
        const float q = hy4_fp8_e4m3fn_rt(v / scale);
        x_rt = __bfloat162float(__float2bfloat16_rn(q * scale));
    }
    const float sq = (tid < D_eng) ? (x_rt * x_rt) : 0.0f;
    const float ws = hy4_warp_sum(sq);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        const float tot = sw[0] + sw[1] + sw[2] + sw[3];
        sw[0] = rsqrtf(tot / (float)D_eng + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    if (tid < D_eng) {
        const float w = __bfloat162float(head_norms[(size_t)h * (size_t)D_eng + (size_t)tid]);
        out_emb[base + (size_t)tid] = __float2bfloat16_rn((x_rt * inv) * w);
    }
}

// 5. Engram per-HC gating + value RMSNorm + branch scale residual add (`streams [M, 4*D]` updated in place!).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_engram_gate_add_bf16(
        __nv_bfloat16* __restrict__ streams,          // [M, 4 * D]
        const __nv_bfloat16* __restrict__ keys_4,     // [4, M, D]
        const __nv_bfloat16* __restrict__ val,        // [M, D]
        const __nv_bfloat16* __restrict__ norm_key,   // [4, D]
        const __nv_bfloat16* __restrict__ norm_query, // [4, D]
        const __nv_bfloat16* __restrict__ pre_gamma,  // [D]
        const __nv_bfloat16* __restrict__ branch_sc,  // [4, D]
        const unsigned char* __restrict__ ple_mask,   // optional [M] (0 -> masked out)
        int M, int D, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    if (ple_mask != nullptr && ple_mask[m] == 0u) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sw[8];
    __shared__ float s_inv_v;
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_gate;

    const __nv_bfloat16* vr = val + (size_t)m * (size_t)D;
    float vsq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __bfloat162float(vr[d]);
        vsq = fmaf(v, v, vsq);
    }
    const float wv = hy4_warp_sum(vsq);
    if (lane == 0) sw[warp] = wv;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        s_inv_v = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv_v = s_inv_v;

    const float inv_sqrt_d = rsqrtf((float)D);
    __nv_bfloat16* st_base = streams + (size_t)m * (size_t)(4 * D);

    for (int c = 0; c < 4; ++c) {
        const __nv_bfloat16* kr = keys_4 + ((size_t)c * (size_t)M + (size_t)m) * (size_t)D;
        const __nv_bfloat16* nkw = norm_key + (size_t)c * (size_t)D;
        const __nv_bfloat16* nqw = norm_query + (size_t)c * (size_t)D;
        __nv_bfloat16* qr = st_base + (size_t)c * (size_t)D;

        float ksq = 0.0f, qsq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float kv = __bfloat162float(kr[d]);
            const float qv = __bfloat162float(qr[d]);
            ksq = fmaf(kv, kv, ksq);
            qsq = fmaf(qv, qv, qsq);
        }
        const float wk = hy4_warp_sum(ksq);
        if (lane == 0) sw[warp] = wk;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            s_inv_k = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv_k = s_inv_k;

        const float wq = hy4_warp_sum(qsq);
        if (lane == 0) sw[warp] = wq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            s_inv_q = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv_q = s_inv_q;

        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float kn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(kr[d]) * inv_k * __bfloat162float(nkw[d])));
            const float qn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(qr[d]) * inv_q * __bfloat162float(nqw[d])));
            dot = fmaf(kn, qn, dot);
        }
        const float wd = hy4_warp_sum(dot);
        if (lane == 0) sw[warp] = wd;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            const float g_raw = tot * inv_sqrt_d;
            const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
            const float g_sqrt = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sgn;
            s_gate = 1.0f / (1.0f + expf(-g_sqrt));
        }
        __syncthreads();
        const float gate_c = s_gate;

        const __nv_bfloat16* bsc = branch_sc + (size_t)c * (size_t)D;
        for (int d = tid; d < D; d += 256) {
            const float v_norm = __bfloat162float(__float2bfloat16_rn(__bfloat162float(vr[d]) * inv_v));
            const float main_d = __bfloat162float(__float2bfloat16_rn(__bfloat162float(pre_gamma[d]) * v_norm));
            const float add_d = fmaf(gate_c, main_d, __bfloat162float(bsc[d]) * main_d);
            qr[d] = __float2bfloat16_rn(__bfloat162float(qr[d]) + add_d);
        }
    }
}
