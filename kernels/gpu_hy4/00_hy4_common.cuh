#pragma once
// kernels/gpu_hy4/00_hy4_common.cuh — Common SM121a PDL primitives for Hy4-flash.

#include <cuda_fp8.h>

__device__ __forceinline__ float hy4_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float hy4_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float hy4_fp8_e4m3fn_rt(float v) {
    const __nv_fp8x2_storage_t q = __nv_cvt_float2_to_fp8x2(make_float2(v, 0.0f), __NV_SATFINITE, __NV_E4M3);
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3);
    const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return fv.x;
}

__device__ __forceinline__ float hy4_erff(float x) {
    return erff(x);
}

// Gather embeddings & splice vision features when pos_map[t] >= 0, then replicate across `hc_mult=4` streams.
// `pos_map`: optional `[M]` (`nullptr` => text only).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_embed_vision_tile4_bf16(
        const __nv_bfloat16* __restrict__ table,   // [V_local, H]
        const int* __restrict__ ids,               // [M]
        const __nv_bfloat16* __restrict__ vis,     // optional [N_vis, H]
        const int* __restrict__ pos_map,           // optional [M] (>= 0 -> take from vis)
        __nv_bfloat16* __restrict__ streams,       // [M, 4 * H]
        int M, int H, int v0, int v1) {
    HY4_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int vp = (pos_map != nullptr) ? pos_map[t] : -1;
    const __nv_bfloat16* src = nullptr;
    if (vp >= 0 && vis != nullptr) {
        src = vis + (size_t)vp * (size_t)H;
    } else {
        const int id = ids[t];
        if (id >= v0 && id < v1) {
            src = table + (size_t)(id - v0) * (size_t)H;
        }
    }
    __nv_bfloat16* dst = streams + (size_t)t * (size_t)(4 * H);
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int d = tid; d < H; d += 256) {
        const __nv_bfloat16 val = (src != nullptr) ? src[d] : z;
        dst[d + 0 * H] = val;
        dst[d + 1 * H] = val;
        dst[d + 2 * H] = val;
        dst[d + 3 * H] = val;
    }
}

// Elementwise BF16 bias add in-place: y[row, col] = bf16(y[row, col] + bias[col]).
// grid: ((M * N + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_add_bias_bf16_inplace(
        __nv_bfloat16* __restrict__ y,
        const __nv_bfloat16* __restrict__ bias,
        int M, int N) {
    HY4_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * N;
    if (idx >= tot) return;
    const int col = idx % N;
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

// Decoupled PDL (`ST-TP-032`) per-slice BF16 in-place add: `a[i] = bf16(a[i] + b[i])` over
// 128-element contiguous slices, publishing `dpdl_rdy[slice] = 1` via release store so Velo-Fabric
// can begin firing Rail-0 NIC doorbells as soon as the first half finishes!
// grid: (n_slices, 1), block: 32 (1 warp per 128-element slice)
extern "C" __global__ __launch_bounds__(32) void hy4_bf16_add_inplace_dpdl(
        __nv_bfloat16* __restrict__ a,
        const __nv_bfloat16* __restrict__ b,
        unsigned* __restrict__ dpdl_rdy,
        int n_slices) {
    HY4_PDL_ENTRY();
    const int s = (int)blockIdx.x;
    if (s >= n_slices) return;
    const int lane = (int)(threadIdx.x & 31u);
    const size_t base = (size_t)s * 128u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const size_t idx = base + (size_t)(k * 32 + lane);
        a[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
    __syncwarp();
    if (lane == 0) {
        unsigned* p = dpdl_rdy + s;
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
    }
}

// Out-of-place weighted residual add + optional RMSNorm (`combine_output_norm`):
//   tmp[i] = bf16(scale_a * a[i] + scale_b * b[i]) -> RMSNorm(tmp, norm_w) when `norm_w != nullptr`!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_add2_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ a,
        const __nv_bfloat16* __restrict__ b,
        const __nv_bfloat16* __restrict__ norm_w,  // optional
        __nv_bfloat16* __restrict__ out,
        int M, int D, float scale_a, float scale_b, float eps) {
    HY4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* ar = a + (size_t)row * D;
    const __nv_bfloat16* br = b + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;

    if (norm_w == nullptr) {
        for (int i = tid; i < D; i += 256) {
            const float v = scale_a * __bfloat162float(ar[i]) + scale_b * __bfloat162float(br[i]);
            yr[i] = __float2bfloat16_rn(v);
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float sum_f = __bfloat162float(__float2bfloat16_rn(
            scale_a * __bfloat162float(ar[i]) + scale_b * __bfloat162float(br[i])));
        yr[i] = __float2bfloat16_rn(sum_f);
        sq = fmaf(sum_f, sum_f, sq);
    }
    __shared__ float sw[8];
    const float ws = hy4_warp_sum(sq);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = hy4_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];

    for (int i = tid; i < D; i += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(yr[i]) * inv));
        yr[i] = __float2bfloat16_rn(n_bf * __bfloat162float(norm_w[i]));
    }
}

// Clamp-SwiGLU in-place or out-of-place on BF16: out[i] = bf16(silu(min(g, lim)) * clamp(u, -lim, lim))
// Also computes `f = gate_up` packed `[M, 2*N]` when needed, or separate `gate`, `up`.
// grid: (M, 1), block: 256  (used when fused `[gate, up]` residual or MoE shared output)
extern "C" __global__ __launch_bounds__(256) void hy4_bf16_add_inplace_scale(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        int N, float scale) {
    HY4_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + scale * __bfloat162float(src[idx]));
}

// Copy TP-replicated or partial logits slice + apply OpenAI penalties (`rep_pen`, `freq_pen`, `pres_pen`)
// directly on `[M, V_local]` BF16 logits in-place before sampling (`TP=1..8` safe!).
// `hist_tokens [M, hist_stride]` + `hist_len [M]`.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_apply_penalties_bf16(
        __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ hist_tokens,  // [M, hist_stride]
        const int* __restrict__ hist_len,     // [M]
        int hist_stride,
        int M, int V_local, int v_offset,
        float rep_pen, float freq_pen, float pres_pen) {
    HY4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int hlen = hist_len[row];
    if (hlen <= 0 || (rep_pen == 1.0f && freq_pen == 0.0f && pres_pen == 0.0f)) return;
    const int tid = threadIdx.x;
    const int* hrow = hist_tokens + (size_t)row * (size_t)hist_stride;
    __nv_bfloat16* lrow = logits + (size_t)row * (size_t)V_local;

    for (int i = tid; i < hlen; i += 256) {
        const int tok = hrow[i];
        if (tok < v_offset || tok >= v_offset + V_local) continue;
        // Count occurrences up to i? Only first occurrence applies rep/pres, total applies freq.
        // Instead let lane count matching tokens using first-seen dedup: skip if seen earlier in hrow[0..i)!
        bool first = true;
        int cnt = 1;
        for (int k = 0; k < hlen; ++k) {
            if (hrow[k] == tok) {
                if (k < i) { first = false; break; }
                if (k > i) cnt += 1;
            }
        }
        if (!first) continue;
        const int loc = tok - v_offset;
        float v = __bfloat162float(lrow[loc]);
        if (rep_pen != 1.0f) {
            v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        }
        v -= freq_pen * (float)cnt + pres_pen;
        lrow[loc] = __float2bfloat16_rn(v);
    }
}

// Fast GPU single-rank (`TP=1`) full-vocab exact sampling & Leviathan verification (`T == 0` OR `T > 0`):
// Avoids 1.5 MB `[draft_steps+1, V]` DtoH copy completely!
// Inputs:
//   - `logits [M, V]` BF16
//   - `draft_tokens [n_verify]` (when verifying 1 sequence of length `M = n_verify + 1`, else `nullptr` for standard `M`-lane decode!)
//   - `draft_probs [n_verify]` (`q_s`)
//   - `out_tokens [M]` I32 (when decoding `M` lanes -> sampled token IDs; when verifying -> accepted/bonus token IDs per step + `[M] = n_acc` written to `out_meta[0]`)
//   - `seeds [M]` U64 (Philox/SplitMix seed per row)
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_sample_full_vocab_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const float* __restrict__ draft_probs,   // optional [M] (used when > 0 to compute p/q)
        const int* __restrict__ target_tokens,   // optional [M] (probe token p[id] returned in out_probe_p[row])
        float* __restrict__ out_probe_p,         // optional [M] F32
        int* __restrict__ out_sampled,           // [M] I32 sampled / residual-sampled token
        const unsigned long long* __restrict__ seeds,
        int M, int V, float temp, float min_p) {
    HY4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V;

    // 1. Always find exact argmax / max logit across vocab
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = __bfloat162float(lr[i]);
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        sv[0] = bv;
        si[0] = bi;
    }
    __syncthreads();
    const float max_l = sv[0];
    const int argmax_i = si[0];

    if (temp <= 0.0f) {
        if (tid == 0) {
            out_sampled[row] = argmax_i;
            if (out_probe_p != nullptr && target_tokens != nullptr) {
                const int tidx = target_tokens[row];
                out_probe_p[row] = (tidx == argmax_i) ? 1.0f : 0.0f;
            }
        }
        return;
    }

    // 2. Compute Z = sum exp((l[i] - max_l) / T) (optional min_p cutoff vs argmax!)
    const float inv_t = 1.0f / temp;
    const float min_logit_thr = (min_p > 0.0f) ? (max_l + logf(min_p) / inv_t) : -1e28f;
    const int reject_id = (target_tokens != nullptr && draft_probs != nullptr) ? target_tokens[row] : -1;
    const float q_draft = (draft_probs != nullptr) ? draft_probs[row] : 0.0f;

    float z = 0.0f;
    for (int i = tid; i < V; i += 256) {
        const float v = __bfloat162float(lr[i]);
        if (isfinite(v) && v >= min_logit_thr) {
            z += expf((v - max_l) * inv_t);
        }
    }
    const float wz = hy4_warp_sum(z);
    if ((tid & 31) == 0) sv[tid >> 5] = wz;
    __syncthreads();
    float tot_z = (tid < 8) ? sv[tid] : 0.0f;
    tot_z = hy4_warp_sum(tot_z);
    if (tid == 0) sv[0] = fmaxf(tot_z, 1e-30f);
    __syncthreads();
    const float z_norm = sv[0];

    // Probe target prob for Leviathan accept check
    float p_probe = 0.0f;
    if (reject_id >= 0 && reject_id < V) {
        const float v = __bfloat162float(lr[reject_id]);
        if (isfinite(v) && v >= min_logit_thr) {
            p_probe = expf((v - max_l) * inv_t) / z_norm;
        }
    }
    if (tid == 0 && out_probe_p != nullptr) {
        out_probe_p[row] = p_probe;
    }

    // 3. Draw deterministic uniform u in [0, 1) and find CDF crossing over normalized/residual distribution
    __shared__ float s_res_sum;
    __shared__ int s_picked;
    if (q_draft > 0.0f && reject_id >= 0) {
        // Compute residual sum = sum_{i} max(0, p[i] - (i == reject_id ? q_draft : 0))
        float rsum = 0.0f;
        for (int i = tid; i < V; i += 256) {
            const float v = __bfloat162float(lr[i]);
            float pi = (isfinite(v) && v >= min_logit_thr) ? (expf((v - max_l) * inv_t) / z_norm) : 0.0f;
            if (i == reject_id) pi = fmaxf(0.0f, pi - q_draft);
            rsum += pi;
        }
        const float wr = hy4_warp_sum(rsum);
        if ((tid & 31) == 0) sv[tid >> 5] = wr;
        __syncthreads();
        float tr = (tid < 8) ? sv[tid] : 0.0f;
        tr = hy4_warp_sum(tr);
        if (tid == 0) s_res_sum = fmaxf(tr, 1e-30f);
        __syncthreads();
    } else {
        if (tid == 0) s_res_sum = 1.0f;
        __syncthreads();
    }

    if (tid == 0) {
        unsigned long long s = seeds[row] + 0x9e3779b97f4a7c15ULL;
        s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
        s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
        s = s ^ (s >> 31);
        const float u = (float)((s >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        sv[0] = u * s_res_sum;
        s_picked = argmax_i;
    }
    __syncthreads();
    const float u_target = sv[0];

    // Parallel block prefix-sum across 256-wide chunks to locate CDF crossing without atomics or arrays
    float running = 0.0f;
    for (int base = 0; base < V; base += 256) {
        const int idx = base + tid;
        float w = 0.0f;
        if (idx < V) {
            const float v = __bfloat162float(lr[idx]);
            if (isfinite(v) && v >= min_logit_thr) {
                w = expf((v - max_l) * inv_t) / z_norm;
                if (q_draft > 0.0f && idx == reject_id) {
                    w = fmaxf(0.0f, w - q_draft);
                }
            }
        }
        // Warp inclusive scan
        float x = w;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float tmp = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += tmp;
        }
        if (lane == 31) sv[warp] = x;
        __syncthreads();
        if (warp == 0) {
            float wt = (lane < 8) ? sv[lane] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const float tmp = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += tmp;
            }
            if (lane < 8) sv[lane] = wt;
        }
        __syncthreads();
        const float warp_base = (warp > 0) ? sv[warp - 1] : 0.0f;
        const float prefix_incl = running + warp_base + x;
        const float prefix_excl = prefix_incl - w;
        const float block_total = running + sv[7];
        if (idx < V && prefix_excl <= u_target && u_target < prefix_incl) {
            s_picked = idx;
        }
        __syncthreads();
        if (block_total > u_target) {
            break;
        }
        running = block_total;
    }
    if (tid == 0) {
        out_sampled[row] = s_picked;
        if (out_probe_p != nullptr && draft_probs == nullptr) {
            const float pv = (s_picked >= 0 && s_picked < V) ? __bfloat162float(lr[s_picked]) : -1e30f;
            out_probe_p[row] = (isfinite(pv) && pv >= min_logit_thr) ? (expf((pv - max_l) * inv_t) / z_norm) : 0.0f;
        }
    }
}

// Fast zero-spill GPU Top-64 / Top-K / Top-P / Min-P + optional Leviathan residual sampler.
// - When `temp <= 0.0f`: 1-pass exact argmax (no histogram pass), writes `out_sampled[row]` and `1.0f`/`(tgt==argmax)`.
// - When `temp > 0.0f`: 2-pass exact BF16 radix top-K (`K = top_k in 1..64 else 64`) in SMEM,
//   then `min_p`, `top_p`, optional target probe (`out_probe_p[row]`), and optional Leviathan residual
//   `(p - q_draft)_+ / sum` sampling when `draft_probs != nullptr && target_tokens != nullptr`.
// grid: (M, 1), block: 256
// Thread-0 sampling over SMEM descending top-K (`K <= 64`) candidates shared by
// `hy4_topk64_sample_bf16` and `hy4_shortlist512_sample_f32` (supports `T > 0`, `min_p`, `top_p`,
// and optional Leviathan residual resampling when `target_tokens` + `draft_probs` are provided).
__device__ __forceinline__ void hy4_sample_from_smem_topk64(
        float* sm_val,
        const int* sm_idx,
        int row,
        int K,
        float temp,
        float top_p,
        float min_p,
        const float* __restrict__ draft_probs,
        const int* __restrict__ target_tokens,
        float* __restrict__ out_probe_p,
        int* __restrict__ out_sampled,
        const unsigned long long* __restrict__ seeds,
        int* __restrict__ out_q_ids,
        float* __restrict__ out_q_probs) {
    int n_valid = 0;
    for (int i = 0; i < K; ++i) {
        if (sm_idx[i] < 0 || !isfinite(sm_val[i])) break;
        n_valid = i + 1;
    }
    if (n_valid == 0) {
        out_sampled[row] = 0;
        if (out_probe_p != nullptr) out_probe_p[row] = 0.0f;
        if (out_q_ids != nullptr && out_q_probs != nullptr) {
            int* qid = out_q_ids + (size_t)row * 64u;
            float* qpr = out_q_probs + (size_t)row * 64u;
            for (int i = 0; i < 64; ++i) { qid[i] = -1; qpr[i] = 0.0f; }
        }
        return;
    }
    const float inv_t = 1.0f / temp;
    const float max_l = sm_val[0];
    const float min_thr = (min_p > 0.0f) ? (max_l + logf(min_p) / inv_t) : -1e30f;
    int n_keep = 0;
    float sum = 0.0f;
    for (int i = 0; i < n_valid; ++i) {
        if (i > 0 && sm_val[i] < min_thr) break;
        const float e = expf((sm_val[i] - max_l) * inv_t);
        sm_val[i] = e;
        sum += e;
        n_keep = i + 1;
    }
    const float inv_sum = 1.0f / fmaxf(sum, 1e-30f);
    float cum = 0.0f;
    int keep_p = n_keep;
    for (int i = 0; i < n_keep; ++i) {
        const float p = sm_val[i] * inv_sum;
        sm_val[i] = p;
        cum += p;
        if (top_p < 1.0f && cum >= top_p) {
            keep_p = i + 1;
            break;
        }
    }
    if (top_p < 1.0f && cum > 0.0f) {
        const float inv_s2 = 1.0f / cum;
        for (int i = 0; i < keep_p; ++i) sm_val[i] *= inv_s2;
    }

    if (out_q_ids != nullptr && out_q_probs != nullptr) {
        int* qid = out_q_ids + (size_t)row * 64u;
        float* qpr = out_q_probs + (size_t)row * 64u;
        for (int i = 0; i < keep_p; ++i) {
            qid[i] = sm_idx[i];
            qpr[i] = sm_val[i];
        }
        for (int i = keep_p; i < 64; ++i) {
            qid[i] = -1;
            qpr[i] = 0.0f;
        }
    }

    const int tgt_id = (target_tokens != nullptr) ? target_tokens[row] : -1;
    const float q_draft = (draft_probs != nullptr && tgt_id >= 0) ? draft_probs[row] : 0.0f;
    float p_probe = 0.0f;
    int tgt_pos = -1;
    if (tgt_id >= 0) {
        for (int i = 0; i < keep_p; ++i) {
            if (sm_idx[i] == tgt_id) {
                p_probe = sm_val[i];
                tgt_pos = i;
                break;
            }
        }
        if (out_probe_p != nullptr) out_probe_p[row] = p_probe;
    }

    float res_sum = 1.0f;
    if (q_draft > 0.0f && tgt_id >= 0) {
        if (tgt_pos >= 0) sm_val[tgt_pos] = fmaxf(0.0f, sm_val[tgt_pos] - q_draft);
        float r = 0.0f;
        for (int i = 0; i < keep_p; ++i) r += sm_val[i];
        res_sum = fmaxf(r, 1e-30f);
    }

    int chosen = 0;
    if (out_q_ids != nullptr && out_q_probs != nullptr && tgt_id < 0) {
        // Coupled Gumbel-Max drafter sampling keyed by `(seed_row, tok_id)` so DWarp Pivot-Tree
        // verification shares the EXACT same Gumbel realization (`100%` coupling when `p == q` +
        // lossless target marginal `p` for every `(p, q)`!).
        const unsigned long long seed_row = (seeds != nullptr) ? seeds[row] : (unsigned long long)(row + 1);
        float best_g = -1e30f;
        for (int i = 0; i < keep_p; ++i) {
            unsigned long long z = seed_row ^ ((unsigned long long)(unsigned int)sm_idx[i] * 0xBF58476D1CE4E5B9ULL);
            z += 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            const float u = ((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
            const float sc = logf(fmaxf(sm_val[i], 1e-30f)) - logf(-logf(u));
            if (i == 0 || sc > best_g) {
                best_g = sc;
                chosen = i;
            }
        }
    } else {
        unsigned long long s = ((seeds != nullptr) ? seeds[row] : (unsigned long long)(row + 1)) + 0x9e3779b97f4a7c15ULL;
        s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
        s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
        s = s ^ (s >> 31);
        const float u = (float)((s >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f) * res_sum;

        float acc = 0.0f;
        for (int i = 0; i < keep_p; ++i) {
            acc += sm_val[i];
            if (u < acc) {
                chosen = i;
                break;
            }
        }
    }
    out_sampled[row] = sm_idx[chosen];
    if (out_probe_p != nullptr && tgt_id < 0) {
        out_probe_p[row] = sm_val[chosen];
    }
}

extern "C" __global__ __launch_bounds__(256) void hy4_topk64_sample_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const float* __restrict__ draft_probs,   // optional [M]
        const int* __restrict__ target_tokens,   // optional [M]
        float* __restrict__ out_probe_p,         // optional [M] F32
        int* __restrict__ out_sampled,           // [M] I32
        const unsigned long long* __restrict__ seeds,
        int* __restrict__ out_q_ids,             // optional [M, 64]
        float* __restrict__ out_q_probs,         // optional [M, 64]
        int M, int V_local, int v_offset, int top_k, float temp, float top_p, float min_p) {
    HY4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V_local;

    if (temp <= 0.0f) {
        float bv = -1e30f;
        int bi = 0;
        bool any = false;
        for (int i = tid; i < V_local; i += 256) {
            const float v = __bfloat162float(lr[i]);
            if (isfinite(v) && (!any || v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
                any = true;
            }
        }
        if (!any) { bv = -1e30f; bi = -1; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        __shared__ float gsv[8];
        __shared__ int gsi[8];
        __shared__ float s_gmax;
        if ((tid & 31) == 0) { gsv[tid >> 5] = bv; gsi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (gsi[w] >= 0 && (gi < 0 || gsv[w] > gv || (gsv[w] == gv && gsi[w] < gi))) {
                    gv = gsv[w];
                    gi = gsi[w];
                }
            }
            const int gid = (gi >= 0) ? (v_offset + gi) : 0;
            s_gmax = gv;
            out_sampled[row] = gid;
            if (out_probe_p != nullptr && target_tokens != nullptr) {
                const int tgt = target_tokens[row];
                out_probe_p[row] = (tgt >= 0) ? ((tgt == gid) ? 1.0f : 0.0f) : 1.0f;
            }
            if (out_q_ids != nullptr && out_q_probs != nullptr) {
                int* qid = out_q_ids + (size_t)row * 64u;
                float* qpr = out_q_probs + (size_t)row * 64u;
                qid[0] = gid; qpr[0] = 1.0f;
                for (int i = 1; i < 64; ++i) { qid[i] = -1; qpr[i] = 0.0f; }
            }
        }
        if (out_probe_p != nullptr && target_tokens == nullptr) {
            __syncthreads();
            const float mx = s_gmax;
            float lsum = 0.0f;
            for (int i = tid; i < V_local; i += 256) {
                const float v = __bfloat162float(lr[i]);
                if (isfinite(v)) {
                    const float d = v - mx;
                    if (d > -40.0f) lsum += expf(d);
                }
            }
            lsum = hy4_warp_sum(lsum);
            if ((tid & 31) == 0) gsv[tid >> 5] = lsum;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += gsv[w];
                out_probe_p[row] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
            }
        }
        return;
    }

    const int K = (top_k > 0 && top_k < 64) ? top_k : 64;
    __shared__ float sm_val[64];
    __shared__ int sm_idx[64];
    glm53_topk64_bf16_body(lr, sm_val, sm_idx, V_local, v_offset, K, false, nullptr);

    if (tid == 0) {
        hy4_sample_from_smem_topk64(
            sm_val, sm_idx, row, K, temp, top_p, min_p,
            draft_probs, target_tokens, out_probe_p, out_sampled, seeds,
            out_q_ids, out_q_probs);
    }
}

__device__ __forceinline__ void hy4_unpack8_bf16_f32(uint4 w8, float (&out)[8]) {
    const uint32_t words[4] = {w8.x, w8.y, w8.z, w8.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
        out[j * 2 + 0] = f.x;
        out[j * 2 + 1] = f.y;
    }
}

// Pack a BF12 linear weight `[N, K]` directly on GPU into 2-bit TC Lloyd-Max layout
// `(w2[ntiles, K/32, 32], s2[N])` with 0 local spills (~5 ms on 131K vocab).
// grid: (ntiles, 1, 1), block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void hy4_pack_2bit_from_bf12(
        const uint8_t* __restrict__ W12,
        const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv,
        uint32_t eb,
        uint32_t* __restrict__ w2,   // [ntiles * (K/32) * 32]
        float* __restrict__ s2,       // [N]
        int K,
        int N) {
    HY4_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int tile = (int)blockIdx.x;
    if (tile >= ntiles) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * (size_t)G * 768;

    __shared__ float sm_buf0[4][16];
    __shared__ float sm_buf1[4][16];
    __shared__ float sm_scale[16];

    float sq_a = 0.0f, sq_b = 0.0f;
    for (int g = warp; g < G; g += 4) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);

        const uint4 wa = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        float fw[8];
        hy4_unpack8_bf16_f32(wa, fw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq_a = fmaf(fw[j], fw[j], sq_a);

        const uint4 wb = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        hy4_unpack8_bf16_f32(wb, fw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq_b = fmaf(fw[j], fw[j], sq_b);
    }
    sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, 1);
    sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, 2);
    sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, 1);
    sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, 2);
    if (tig == 0) {
        sm_buf0[warp][gid] = sq_a;
        sm_buf0[warp][gid + 8] = sq_b;
    }
    __syncthreads();
    if (tid < 16) {
        const float tot = sm_buf0[0][tid] + sm_buf0[1][tid] + sm_buf0[2][tid] + sm_buf0[3][tid];
        const float rms = sqrtf(tot / (float)K);
        sm_scale[tid] = ((tile * 16 + tid) < N && rms >= 1e-12f && isfinite(rms)) ? (rms * 0.99568f) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const float sc_a = sm_scale[gid];
        const float sc_b = sm_scale[gid + 8];
        const float inv_a = (sc_a > 0.0f) ? (1.0f / fmaxf(sc_a, 1e-7f)) : 0.0f;
        const float inv_b = (sc_b > 0.0f) ? (1.0f / fmaxf(sc_b, 1e-7f)) : 0.0f;
        float na = 0.0f, da = 0.0f, nb = 0.0f, db = 0.0f;
        for (int g = warp; g < G; g += 4) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
            const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            float fw[8];
            if (sc_a > 0.0f) {
                const uint4 wa = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                hy4_unpack8_bf16_f32(wa, fw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float q = roundf(fminf(3.0f, fmaxf(0.0f, fw[j] * inv_a + 1.5f)));
                    const float c = q - 1.5f;
                    na = fmaf(fw[j], c, na);
                    da = fmaf(c, c, da);
                }
            }
            if (sc_b > 0.0f) {
                const uint4 wb = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                hy4_unpack8_bf16_f32(wb, fw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float q = roundf(fminf(3.0f, fmaxf(0.0f, fw[j] * inv_b + 1.5f)));
                    const float c = q - 1.5f;
                    nb = fmaf(fw[j], c, nb);
                    db = fmaf(c, c, db);
                }
            }
        }
        na += __shfl_xor_sync(0xFFFFFFFFu, na, 1); na += __shfl_xor_sync(0xFFFFFFFFu, na, 2);
        da += __shfl_xor_sync(0xFFFFFFFFu, da, 1); da += __shfl_xor_sync(0xFFFFFFFFu, da, 2);
        nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 1); nb += __shfl_xor_sync(0xFFFFFFFFu, nb, 2);
        db += __shfl_xor_sync(0xFFFFFFFFu, db, 1); db += __shfl_xor_sync(0xFFFFFFFFu, db, 2);
        if (tig == 0) {
            sm_buf0[warp][gid] = na; sm_buf0[warp][gid + 8] = nb;
            sm_buf1[warp][gid] = da; sm_buf1[warp][gid + 8] = db;
        }
        __syncthreads();
        if (tid < 16 && sm_scale[tid] > 0.0f) {
            const float tot_n = sm_buf0[0][tid] + sm_buf0[1][tid] + sm_buf0[2][tid] + sm_buf0[3][tid];
            const float tot_d = sm_buf1[0][tid] + sm_buf1[1][tid] + sm_buf1[2][tid] + sm_buf1[3][tid];
            if (tot_d > 0.0f) {
                sm_scale[tid] = fmaxf(fabsf(tot_n / tot_d), 1e-7f);
            }
        }
        __syncthreads();
    }

    if (tid < 16 && (tile * 16 + tid) < N) {
        s2[tile * 16 + tid] = sm_scale[tid];
    }
    const float sc_a = sm_scale[gid];
    const float sc_b = sm_scale[gid + 8];
    const float inv_a = (sc_a > 0.0f) ? (1.0f / fmaxf(sc_a, 1e-7f)) : 0.0f;
    const float inv_b = (sc_b > 0.0f) ? (1.0f / fmaxf(sc_b, 1e-7f)) : 0.0f;
    uint32_t* wd = w2 + (size_t)tile * (size_t)G * 32;
    for (int g = warp; g < G; g += 4) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        float fw[8];
        uint32_t word = 0u;
        if (sc_a > 0.0f) {
            const uint4 wa = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            hy4_unpack8_bf16_f32(wa, fw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = (uint32_t)roundf(fminf(3.0f, fmaxf(0.0f, fw[j] * inv_a + 1.5f)));
                word |= (q & 3u) << (j * 2);
            }
        } else {
            word |= 0x5555u;
        }
        if (sc_b > 0.0f) {
            const uint4 wb = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            hy4_unpack8_bf16_f32(wb, fw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = (uint32_t)roundf(fminf(3.0f, fmaxf(0.0f, fw[j] * inv_b + 1.5f)));
                word |= (q & 3u) << (16 + j * 2);
            }
        } else {
            word |= 0x55550000u;
        }
        wd[(size_t)g * 32 + lane] = word;
    }
}

// Fast T >= 0 sampling over 512 exact rescored shortlist candidates (`0` local spills).
// grid: (M, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void hy4_shortlist512_sample_f32(
        const int* __restrict__ shortlist_ids,    // [M, 512] local ids
        const float* __restrict__ shortlist_vals, // [M, 512] F32 rescored logits
        const float* __restrict__ draft_probs,    // optional [M]
        const int* __restrict__ target_tokens,    // optional [M]
        float* __restrict__ out_probe_p,          // optional [M] F32
        int* __restrict__ out_sampled,            // [M] I32
        const unsigned long long* __restrict__ seeds,
        int* __restrict__ out_q_ids,              // optional [M, 64]
        float* __restrict__ out_q_probs,          // optional [M, 64]
        int M, int V_local, int v_offset, int top_k, float temp, float top_p, float min_p) {
    HY4_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    const int raw_id0 = shortlist_ids[(size_t)row * 512 + c0];
    const float raw_v0 = (raw_id0 >= 0 && raw_id0 < V_local)
        ? shortlist_vals[(size_t)row * 512 + c0]
        : -1e30f;
    int id0 = (raw_id0 >= 0 && raw_id0 < V_local && isfinite(raw_v0)) ? raw_id0 : -1;
    float v0 = (id0 >= 0) ? raw_v0 : -1e30f;

    const int raw_id1 = shortlist_ids[(size_t)row * 512 + c1];
    const float raw_v1 = (raw_id1 >= 0 && raw_id1 < V_local)
        ? shortlist_vals[(size_t)row * 512 + c1]
        : -1e30f;
    int id1 = (raw_id1 >= 0 && raw_id1 < V_local && isfinite(raw_v1)) ? raw_id1 : -1;
    float v1 = (id1 >= 0) ? raw_v1 : -1e30f;

    __shared__ float gsv[8];
    __shared__ int gsi[8];

    if (temp <= 0.0f) {
        float bv = v0;
        int bi = id0;
        if (id1 >= 0 && (bi < 0 || glm53_cand_better(v1, id1, bv, bi))) {
            bv = v1;
            bi = id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || glm53_cand_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) { gsv[warp] = bv; gsi[warp] = bi; }
        __syncthreads();
        __shared__ float s_gmax;
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (gsi[w] >= 0 && (gi < 0 || glm53_cand_better(gsv[w], gsi[w], gv, gi))) {
                    gv = gsv[w];
                    gi = gsi[w];
                }
            }
            const int gid = (gi >= 0) ? (v_offset + gi) : 0;
            s_gmax = gv;
            out_sampled[row] = gid;
            if (out_probe_p != nullptr && target_tokens != nullptr) {
                const int tgt = target_tokens[row];
                out_probe_p[row] = (tgt >= 0) ? ((tgt == gid) ? 1.0f : 0.0f) : 1.0f;
            }
            if (out_q_ids != nullptr && out_q_probs != nullptr) {
                int* qid = out_q_ids + (size_t)row * 64u;
                float* qpr = out_q_probs + (size_t)row * 64u;
                qid[0] = gid; qpr[0] = 1.0f;
                for (int i = 1; i < 64; ++i) { qid[i] = -1; qpr[i] = 0.0f; }
            }
        }
        if (out_probe_p != nullptr && target_tokens == nullptr) {
            __syncthreads();
            const float mx = s_gmax;
            float s = 0.0f;
            if (id0 >= 0 && (v0 - mx) > -40.0f) s += expf(v0 - mx);
            if (id1 >= 0 && (v1 - mx) > -40.0f) s += expf(v1 - mx);
            s = hy4_warp_sum(s);
            if (lane == 0) gsv[warp] = s;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += gsv[w];
                out_probe_p[row] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
            }
        }
        return;
    }

    const int K = (top_k > 0 && top_k < 64) ? top_k : 64;
    __shared__ float sm_val[64];
    __shared__ int sm_idx[64];
    __shared__ int s_win_id;

    for (int k = 0; k < K; ++k) {
        float bv = v0;
        int bi = id0;
        if (id1 >= 0 && (bi < 0 || glm53_cand_better(v1, id1, bv, bi))) {
            bv = v1;
            bi = id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || glm53_cand_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            gsv[warp] = bv;
            gsi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (gsi[w] >= 0 && (gi < 0 || glm53_cand_better(gsv[w], gsi[w], gv, gi))) {
                    gv = gsv[w];
                    gi = gsi[w];
                }
            }
            s_win_id = gi;
            sm_val[k] = gv;
            sm_idx[k] = (gi >= 0) ? (v_offset + gi) : -1;
        }
        __syncthreads();
        const int wl = s_win_id;
        if (wl >= 0) {
            if (id0 == wl) { v0 = -1e30f; id0 = -1; }
            if (id1 == wl) { v1 = -1e30f; id1 = -1; }
        }
    }

    if (tid == 0) {
        hy4_sample_from_smem_topk64(
            sm_val, sm_idx, row, K, temp, top_p, min_p,
            draft_probs, target_tokens, out_probe_p, out_sampled, seeds,
            out_q_ids, out_q_probs);
    }
}

// Deterministic 1-CTA TP-gathered top-64 merge & sampler (`world * k_top <= 512`, `0` local spills).
// Runs identically on every TP rank inside a single CUDA graph replay so `DFly2` needs ZERO per-draft syncs!
// grid: (1, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void hy4_tp_gather_sample_row_f32(
        const float* __restrict__ tp_gather,      // [n_tot * 2] packed (val, id_bits) from all ranks
        float* __restrict__ out_probe_p,          // [1] F32
        int* __restrict__ out_sampled,            // [1] I32
        const unsigned long long* __restrict__ seed_ptr, // [1]
        int* __restrict__ out_q_ids,              // optional [64]
        float* __restrict__ out_q_probs,          // optional [64]
        int n_tot, int top_k, float temp, float top_p, float min_p) {
    HY4_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    int id0 = -1;
    float v0 = -1e30f;
    if (c0 < n_tot) {
        const float rv = tp_gather[c0 * 2 + 0];
        const int rid = __float_as_int(tp_gather[c0 * 2 + 1]);
        if (rid >= 0 && isfinite(rv) && rv > -1e29f) {
            id0 = rid;
            v0 = rv;
        }
    }
    int id1 = -1;
    float v1 = -1e30f;
    if (c1 < n_tot) {
        const float rv = tp_gather[c1 * 2 + 0];
        const int rid = __float_as_int(tp_gather[c1 * 2 + 1]);
        if (rid >= 0 && isfinite(rv) && rv > -1e29f) {
            id1 = rid;
            v1 = rv;
        }
    }

    __shared__ float gsv[8];
    __shared__ int gsi[8];

    if (temp <= 0.0f) {
        float bv = v0;
        int bi = id0;
        if (id1 >= 0 && (bi < 0 || glm53_cand_better(v1, id1, bv, bi))) {
            bv = v1;
            bi = id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || glm53_cand_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) { gsv[warp] = bv; gsi[warp] = bi; }
        __syncthreads();
        __shared__ float s_gmax;
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (gsi[w] >= 0 && (gi < 0 || glm53_cand_better(gsv[w], gsi[w], gv, gi))) {
                    gv = gsv[w];
                    gi = gsi[w];
                }
            }
            const int gid = (gi >= 0) ? gi : 0;
            s_gmax = gv;
            out_sampled[0] = gid;
            if (out_q_ids != nullptr && out_q_probs != nullptr) {
                out_q_ids[0] = gid;
                out_q_probs[0] = 1.0f;
                for (int i = 1; i < 64; ++i) { out_q_ids[i] = -1; out_q_probs[i] = 0.0f; }
            }
        }
        if (out_probe_p != nullptr) {
            __syncthreads();
            const float mx = s_gmax;
            float s = 0.0f;
            if (id0 >= 0 && (v0 - mx) > -40.0f) s += expf(v0 - mx);
            if (id1 >= 0 && (v1 - mx) > -40.0f) s += expf(v1 - mx);
            s = hy4_warp_sum(s);
            if (lane == 0) gsv[warp] = s;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += gsv[w];
                out_probe_p[0] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
            }
        }
        return;
    }

    const int K = (top_k > 0 && top_k < 64) ? top_k : 64;
    __shared__ float sm_val[64];
    __shared__ int sm_idx[64];
    __shared__ int s_win_id;

    for (int k = 0; k < K; ++k) {
        float bv = v0;
        int bi = id0;
        if (id1 >= 0 && (bi < 0 || glm53_cand_better(v1, id1, bv, bi))) {
            bv = v1;
            bi = id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || glm53_cand_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            gsv[warp] = bv;
            gsi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (gsi[w] >= 0 && (gi < 0 || glm53_cand_better(gsv[w], gsi[w], gv, gi))) {
                    gv = gsv[w];
                    gi = gsi[w];
                }
            }
            s_win_id = gi;
            sm_val[k] = gv;
            sm_idx[k] = gi;
        }
        __syncthreads();
        const int wl = s_win_id;
        if (wl >= 0) {
            if (id0 == wl) { v0 = -1e30f; id0 = -1; }
            if (id1 == wl) { v1 = -1e30f; id1 = -1; }
        }
    }

    if (tid == 0) {
        hy4_sample_from_smem_topk64(
            sm_val, sm_idx, 0, K, temp, top_p, min_p,
            nullptr, nullptr, out_probe_p, out_sampled, seed_ptr,
            out_q_ids, out_q_probs);
    }
}
