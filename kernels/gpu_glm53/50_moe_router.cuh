#pragma once
// gpu_glm53/50_moe_router.cuh — GLM-5.3 (E=256) & GLM-5.3-Flash (E=288) sigmoid + e_score_correction_bias top-8 router.
//
// Exact match to GlmMoeDsaTopkRouter & Glm5NextTextTopkRouter:
//   - E = 256 (MoeDsa) or 288 (Flash), topk = 8, n_group = 1, topk_group = 1
//   - scores = sigmoid(logits_f32)
//   - scores_for_choice = scores + e_score_correction_bias[e]
//   - topk_idx = topk(scores_for_choice, k=8)
//   - weights = scores[topk_idx]
//   - weights = (weights / (sum(weights) + 1e-20)) * routed_scaling_factor (2.5)
//
// Parallel 256-thread top-K router (E <= 512 -> 2 register slots/thread, zero .local spills!).
// Wave 7B-1c: Optional `row_live_mask[M]` (when non-null and `row_live_mask[row] == 0`, emits `-1` expert IDs
// and `0.0` weights so `plan_dec` / `plan_w64_wt` skips dead/padded rows completely!).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_moe_router_topk(
        const __nv_bfloat16* __restrict__ logits,  // [M, E]
        const float* __restrict__ bias,            // [E] F32 (e_score_correction_bias)
        const int* __restrict__ row_live_mask,     // optional [M] (nullptr -> all rows live)
        int* __restrict__ out_ids,                 // [M, topk]
        float* __restrict__ out_w,                 // [M, topk]
        int M, int E, int topk, float scaling_factor) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    if (row_live_mask != nullptr && row_live_mask[row] == 0) {
        if (tid < topk) {
            out_ids[(size_t)row * topk + tid] = -1;
            out_w[(size_t)row * topk + tid] = 0.0f;
        }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_sc0 = -1e30f, my_sc1 = -1e30f;
    float my_pr0 = 0.0f,   my_pr1 = 0.0f;
    int   my_id0 = E,      my_id1 = E;

    const __nv_bfloat16* lr = logits + (size_t)row * E;
    if (tid < E) {
        const float v = __bfloat162float(lr[tid]);
        const float p = 1.0f / (1.0f + expf(-v));
        my_pr0 = p;
        my_sc0 = p + bias[tid];
        my_id0 = tid;
    }
    const int e1 = tid + 256;
    if (e1 < E) {
        const float v = __bfloat162float(lr[e1]);
        const float p = 1.0f / (1.0f + expf(-v));
        my_pr1 = p;
        my_sc1 = p + bias[e1];
        my_id1 = e1;
    }

    __shared__ float s_val[8];
    __shared__ float s_pr[8];
    __shared__ int s_idx[8];
    __shared__ int s_win_e;
    __shared__ float s_win_w[16];
    __shared__ float s_inv;

    int* ids = out_ids + (size_t)row * topk;
    float* ws = out_w + (size_t)row * topk;

    for (int k = 0; k < topk; ++k) {
        float bs = my_sc0;
        float bp = my_pr0;
        int be = my_id0;
        if (my_sc1 > bs || (my_sc1 == bs && my_id1 < be)) {
            bs = my_sc1;
            bp = my_pr1;
            be = my_id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            if (os > bs || (os == bs && oe < be)) {
                bs = os;
                bp = op;
                be = oe;
            }
        }
        if (lane == 0) {
            s_val[warp] = bs;
            s_pr[warp] = bp;
            s_idx[warp] = be;
        }
        __syncthreads();
        if (tid == 0) {
            float gs = s_val[0];
            float gp = s_pr[0];
            int ge = s_idx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > gs || (s_val[w] == gs && s_idx[w] < ge)) {
                    gs = s_val[w];
                    gp = s_pr[w];
                    ge = s_idx[w];
                }
            }
            ids[k] = ge;
            s_win_w[k] = gp;
            s_win_e = ge;
        }
        __syncthreads();
        const int win_e = s_win_e;
        if (my_id0 == win_e) my_sc0 = -1e30f;
        if (my_id1 == win_e) my_sc1 = -1e30f;
    }

    if (tid == 0) {
        float sum_w = 1e-20f;
        for (int k = 0; k < topk; ++k) sum_w += s_win_w[k];
        s_inv = scaling_factor / sum_w;
    }
    __syncthreads();
    if (tid < topk) {
        ws[tid] = s_win_w[tid] * s_inv;
    }
}
