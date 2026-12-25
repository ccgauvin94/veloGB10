// gpu_muse_glimmer/40_sample_mask.cuh — Muse-Glimmer-1.5 Logit Scale + Softcap,
// Sparse Penalties, JSON Schema FSM Bitmask, Exact GPU Top-64 + Full-Vocab Logprobs.
#pragma once

// Vectorized `l = softcap * tanhf((l * mult) / softcap)` across `[M, vn]` (`out_logits` after LM head).
extern "C" __global__ __launch_bounds__(256) void mg_logit_scale_softcap(
        float* __restrict__ logits,
        int total_elems, float mult, float softcap) {
    MG_PDL_ENTRY();
    const int idx4 = blockIdx.x * 256 + threadIdx.x;
    const int base = idx4 << 2;
    if (base + 3 < total_elems) {
        float4 v = *reinterpret_cast<float4*>(logits + base);
        if (softcap > 0.0f) {
            const float inv = mult / softcap;
            v.x = softcap * tanhf(v.x * inv);
            v.y = softcap * tanhf(v.y * inv);
            v.z = softcap * tanhf(v.z * inv);
            v.w = softcap * tanhf(v.w * inv);
        } else if (mult != 1.0f) {
            v.x *= mult; v.y *= mult; v.z *= mult; v.w *= mult;
        }
        *reinterpret_cast<float4*>(logits + base) = v;
        return;
    }
    for (int i = base; i < total_elems; ++i) {
        float x = logits[i];
        if (softcap > 0.0f) x = softcap * tanhf(x * (mult / softcap));
        else if (mult != 1.0f) x *= mult;
        logits[i] = x;
    }
}

extern "C" __global__ void mg_apply_penalties_sparse(
        float* __restrict__ logits,
        const int* __restrict__ p_rows,
        const uint32_t* __restrict__ p_toks,
        const int* __restrict__ p_cnts,
        const float* __restrict__ rep_p,
        const float* __restrict__ freq_p,
        const float* __restrict__ pres_p,
        int nnz, int v0, int vn) {
    MG_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nnz) return;
    const int tok = (int)p_toks[i] - v0;
    if (tok < 0 || tok >= vn) return;
    const int r = p_rows[i];
    const int cnt = p_cnts[i];
    if (cnt <= 0) return;
    float l = logits[(size_t)r * vn + tok];
    const float rp = rep_p[r];
    if (rp != 1.0f && rp > 0.0f) {
        l = (l > 0.0f) ? (l / rp) : (l * rp);
    }
    l -= freq_p[r] * (float)cnt + pres_p[r];
    logits[(size_t)r * vn + tok] = l;
}

extern "C" __global__ void mg_apply_schema_mask(
        float* __restrict__ logits,
        const uint32_t* __restrict__ words,
        const int* __restrict__ active_flags,
        int rows, int v0, int vn, int nw) {
    MG_PDL_ENTRY();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= vn || r >= rows) return;
    if (active_flags[r] == 0) return;
    const int g = v0 + c;
    const int w_idx = g >> 5;
    const uint32_t bit = 1u << (g & 31);
    const bool allowed = (w_idx < nw) && ((words[(size_t)r * nw + w_idx] & bit) != 0u);
    if (!allowed) logits[(size_t)r * vn + c] = -3.402823466e+38f;
}

extern "C" __global__ __launch_bounds__(256) void mg_ban_tokens_rows(
        float* __restrict__ logits,
        const int* __restrict__ rows_idx,
        const uint32_t* __restrict__ tok_ids,
        int n_bans, int v0, int vn) {
    MG_PDL_ENTRY();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n_bans) return;
    const int tok = (int)tok_ids[i] - v0;
    if (tok < 0 || tok >= vn) return;
    const int r = rows_idx[i];
    if (r >= 0) logits[(size_t)r * vn + tok] = -3.402823466e+38f;
}

__device__ __forceinline__ uint64_t mg_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float mg_u01(uint64_t seed, int pos, uint64_t channel) {
    const uint64_t h = mg_splitmix64(seed ^ ((uint64_t)(unsigned int)pos * 0xD1B54A32D192ED03ULL) ^ channel);
    return (float)(h >> 40) * (1.0f / 16777216.0f);
}

// Vectorized coupled Gumbel-Max across local vocab shard `[v0, v0 + vn)`.
// Grid: `(M, 1, 1)`, Block: `256`. Outputs per-row best `(score, tok_id)`.
extern "C" __global__ __launch_bounds__(256) void mg_gumbel_sample_rows(
        const float* __restrict__ logits,
        uint64_t seed, int pos0, float inv_temp,
        float* __restrict__ out_scores,
        int* __restrict__ out_ids,
        int M, int v0, int vn) {
    MG_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= M || vn <= 0) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* rptr = logits + (size_t)r * vn;
    const int pos = pos0 + r;

    float bv = -3.402823466e+38f;
    int bi = 0x7fffffff;
    auto push_cand = [&](float lv, int gi) {
        if (lv <= -1e37f) return;
        const float u = fmaxf(mg_u01(seed, pos, (uint64_t)gi), 5.9604645e-8f);
        const float g = -logf(-logf(u));
        const float sc = __fmaf_rn(lv, inv_temp, g);
        if (sc > bv || (sc == bv && gi < bi)) { bv = sc; bi = gi; }
    };

    const int vn4 = vn >> 2;
    if (((uintptr_t)rptr & 15) == 0) {
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            const int b = v0 + (c4 << 2);
            push_cand(v.x, b + 0);
            push_cand(v.y, b + 1);
            push_cand(v.z, b + 2);
            push_cand(v.w, b + 3);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push_cand(rptr[c], v0 + c);
    } else {
        for (int c = tid; c < vn; c += 256) push_cand(rptr[c], v0 + c);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sw_v[8];
    __shared__ int   sw_i[8];
    if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
        int   fi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            out_scores[r] = fv;
            out_ids[r]    = (fi >= v0 && fi < v0 + vn) ? fi : v0;
        }
    }
}

// Exact GPU Top-K (1..=64) + Draft-Token Logit Extractor (float4 vectorized, 0 `.local` spills!)
extern "C" __global__ __launch_bounds__(256) void mg_extract_row_top64(
        const float* __restrict__ logits,
        const uint32_t* __restrict__ draft_ids,
        float* __restrict__ out_vals,
        int* __restrict__ out_ids,
        float* __restrict__ out_draft_logits,
        int M, int v0, int vn, int k_need) {
    MG_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* rptr = logits + (size_t)r * vn;
    const int K = min(64, max(1, k_need));

    if (tid == 0 && out_draft_logits != nullptr) {
        if (draft_ids != nullptr) {
            const int d_loc = (int)draft_ids[r] - v0;
            out_draft_logits[r] = (d_loc >= 0 && d_loc < vn) ? rptr[d_loc] : -3.402823466e+38f;
        } else {
            out_draft_logits[r] = -3.402823466e+38f;
        }
    }

    if (K == 1) {
        float bv = -3.402823466e+38f;
        int bi = 0x7fffffff;
        if (((uintptr_t)rptr & 15) == 0) {
            const int vn4 = vn >> 2;
            const float4* r4 = reinterpret_cast<const float4*>(rptr);
            for (int c4 = tid; c4 < vn4; c4 += 256) {
                const float4 v = r4[c4];
                const int b = v0 + (c4 << 2);
                if (v.x > bv || (v.x == bv && b + 0 < bi)) { bv = v.x; bi = b + 0; }
                if (v.y > bv || (v.y == bv && b + 1 < bi)) { bv = v.y; bi = b + 1; }
                if (v.z > bv || (v.z == bv && b + 2 < bi)) { bv = v.z; bi = b + 2; }
                if (v.w > bv || (v.w == bv && b + 3 < bi)) { bv = v.w; bi = b + 3; }
            }
            for (int c = (vn4 << 2) + tid; c < vn; c += 256) {
                const float x = rptr[c];
                const int gi = v0 + c;
                if (x > bv || (x == bv && gi < bi)) { bv = x; bi = gi; }
            }
        } else {
            for (int c = tid; c < vn; c += 256) {
                const float x = rptr[c];
                const int gi = v0 + c;
                if (x > bv || (x == bv && gi < bi)) { bv = x; bi = gi; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float sw_v1[8];
        __shared__ int   sw_i1[8];
        if (lane == 0) { sw_v1[warp] = bv; sw_i1[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float fv = (lane < 8) ? sw_v1[lane] : -3.402823466e+38f;
            int   fi = (lane < 8) ? sw_i1[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                out_vals[(size_t)r * 64] = fv;
                out_ids[(size_t)r * 64]  = (fi >= v0 && fi < v0 + vn) ? fi : v0;
            }
        }
        return;
    }

    float tv0 = -3.402823466e+38f, tv1 = -3.402823466e+38f, tv2 = -3.402823466e+38f, tv3 = -3.402823466e+38f;
    float tv4 = -3.402823466e+38f, tv5 = -3.402823466e+38f, tv6 = -3.402823466e+38f, tv7 = -3.402823466e+38f;
    int   ti0 = 0x7fffffff, ti1 = 0x7fffffff, ti2 = 0x7fffffff, ti3 = 0x7fffffff;
    int   ti4 = 0x7fffffff, ti5 = 0x7fffffff, ti6 = 0x7fffffff, ti7 = 0x7fffffff;
    float ninth_val = -3.402823466e+38f;

    auto push8 = [&](float xv, int xi) {
        if (xv > tv7 || (xv == tv7 && xi < ti7)) {
            ninth_val = fmaxf(ninth_val, tv7);
            tv7 = xv; ti7 = xi;
            #define MG_SWAP_UP(VA, IA, VB, IB) \
                if ((VB) > (VA) || ((VB) == (VA) && (IB) < (IA))) { \
                    float _tv = (VA); (VA) = (VB); (VB) = _tv; \
                    int   _ti = (IA); (IA) = (IB); (IB) = _ti; \
                }
            MG_SWAP_UP(tv6, ti6, tv7, ti7)
            MG_SWAP_UP(tv5, ti5, tv6, ti6)
            MG_SWAP_UP(tv4, ti4, tv5, ti5)
            MG_SWAP_UP(tv3, ti3, tv4, ti4)
            MG_SWAP_UP(tv2, ti2, tv3, ti3)
            MG_SWAP_UP(tv1, ti1, tv2, ti2)
            MG_SWAP_UP(tv0, ti0, tv1, ti1)
            #undef MG_SWAP_UP
        } else if (xv > ninth_val) {
            ninth_val = xv;
        }
    };

    if (((uintptr_t)rptr & 15) == 0) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            const int b = v0 + (c4 << 2);
            push8(v.x, b + 0);
            push8(v.y, b + 1);
            push8(v.z, b + 2);
            push8(v.w, b + 3);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push8(rptr[c], v0 + c);
    } else {
        for (int c = tid; c < vn; c += 256) push8(rptr[c], v0 + c);
    }

    __shared__ float cand_v[2048];
    __shared__ int   cand_i[2048];
    __shared__ float sw_v[8];
    __shared__ int   sw_i[8];
    __shared__ int   sw_pos[8];
    __shared__ float s_max_ninth;

    cand_v[tid * 8 + 0] = tv0; cand_i[tid * 8 + 0] = ti0;
    cand_v[tid * 8 + 1] = tv1; cand_i[tid * 8 + 1] = ti1;
    cand_v[tid * 8 + 2] = tv2; cand_i[tid * 8 + 2] = ti2;
    cand_v[tid * 8 + 3] = tv3; cand_i[tid * 8 + 3] = ti3;
    cand_v[tid * 8 + 4] = tv4; cand_i[tid * 8 + 4] = ti4;
    cand_v[tid * 8 + 5] = tv5; cand_i[tid * 8 + 5] = ti5;
    cand_v[tid * 8 + 6] = tv6; cand_i[tid * 8 + 6] = ti6;
    cand_v[tid * 8 + 7] = tv7; cand_i[tid * 8 + 7] = ti7;

    float m9 = mg_warp_max(ninth_val);
    if (lane == 0) sw_v[warp] = m9;
    __syncthreads();
    if (warp == 0) {
        float x9 = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
        x9 = mg_warp_max(x9);
        if (lane == 0) s_max_ninth = x9;
    }
    __syncthreads();

    for (int pick = 0; pick < K; ++pick) {
        float bv = -3.402823466e+38f;
        int   bi = 0x7fffffff, bp = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = tid * 8 + j;
            const float v = cand_v[p];
            const int   gi = cand_i[p];
            if (v > bv || (v == bv && gi < bi)) { bv = v; bi = gi; bp = p; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int   op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; sw_pos[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float fv = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
            int   fi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
            int   fp = (lane < 8) ? sw_pos[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                const int   op = __shfl_xor_sync(0xFFFFFFFFu, fp, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; fp = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)r * 64 + pick] = fv;
                out_ids[(size_t)r * 64 + pick]  = (fi >= v0 && fi < v0 + vn) ? fi : (v0 + min(pick, max(0, vn - 1)));
                if (fp >= 0) cand_v[fp] = -3.402823466e+38f;
            }
        }
        __syncthreads();
    }

    if (K > 8 && out_vals[(size_t)r * 64 + (K - 1)] <= s_max_ninth) {
        __shared__ float prev_v;
        __shared__ int   prev_i;
        if (tid == 0) { prev_v = 3.402823466e+38f; prev_i = -1; }
        __syncthreads();
        for (int pick = 0; pick < K; ++pick) {
            const float lim_v = prev_v;
            const int   lim_i = prev_i;
            float bv = -3.402823466e+38f;
            int   bi = 0x7fffffff;
            for (int c = tid; c < vn; c += 256) {
                const float x = rptr[c];
                const int   gi = v0 + c;
                const bool strictly_after = (x < lim_v) || (x == lim_v && gi > lim_i);
                if (strictly_after && (x > bv || (x == bv && gi < bi))) { bv = x; bi = gi; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float fv = (lane < 8) ? sw_v[lane] : -3.402823466e+38f;
                int   fi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                    const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                if (lane == 0) {
                    const int safe_i = (fi >= v0 && fi < v0 + vn) ? fi : (v0 + min(pick, max(0, vn - 1)));
                    out_vals[(size_t)r * 64 + pick] = fv;
                    out_ids[(size_t)r * 64 + pick]  = safe_i;
                    prev_v = fv; prev_i = safe_i;
                }
            }
            __syncthreads();
        }
    }
}

// Row stats `[max_val, sum_exp]` across local `[v0, v0 + vn)` with `inv_temp` scaling (`1.0f` for logprobs).
extern "C" __global__ __launch_bounds__(256) void mg_log_softmax_stats(
        const float* __restrict__ logits,
        const uint32_t* __restrict__ chosen_ids,
        float* __restrict__ out_max,
        float* __restrict__ out_sumexp,
        float* __restrict__ out_chosen_logit,
        int M, int v0, int vn, float inv_temp) {
    MG_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* rptr = logits + (size_t)r * vn;
    float tmax = -3.402823466e+38f;
    const bool aligned4 = (((uintptr_t)rptr & 15) == 0);
    const int vn4 = vn >> 2;
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            tmax = fmaxf(fmaxf(tmax, v.x), fmaxf(v.y, fmaxf(v.z, v.w)));
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) tmax = fmaxf(tmax, rptr[c]);
    } else {
        for (int c = tid; c < vn; c += 256) tmax = fmaxf(tmax, rptr[c]);
    }
    tmax = mg_warp_max(tmax);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sw[lane] : -3.402823466e+38f;
        m = mg_warp_max(m);
        if (lane == 0) sw[0] = m;
    }
    __syncthreads();
    const float rmax = sw[0];
    const float scaled_max = rmax * inv_temp;
    float se = 0.0f;
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            if (v.x > -1e37f) se += expf(__fsub_rn(v.x * inv_temp, scaled_max));
            if (v.y > -1e37f) se += expf(__fsub_rn(v.y * inv_temp, scaled_max));
            if (v.z > -1e37f) se += expf(__fsub_rn(v.z * inv_temp, scaled_max));
            if (v.w > -1e37f) se += expf(__fsub_rn(v.w * inv_temp, scaled_max));
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) {
            const float d = rptr[c];
            if (d > -1e37f) se += expf(__fsub_rn(d * inv_temp, scaled_max));
        }
    } else {
        for (int c = tid; c < vn; c += 256) {
            const float d = rptr[c];
            if (d > -1e37f) se += expf(__fsub_rn(d * inv_temp, scaled_max));
        }
    }
    se = mg_warp_sum(se);
    if (lane == 0) sw[warp] = se;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sw[w];
        out_max[r] = rmax;
        out_sumexp[r] = tot;
        if (out_chosen_logit && chosen_ids) {
            const int cloc = (int)chosen_ids[r] - v0;
            out_chosen_logit[r] = (cloc >= 0 && cloc < vn) ? rptr[cloc] : -3.402823466e+38f;
        }
    }
}

// On-GPU exact Top-K<=64 Speculative Verification (`T==0` argmax + `T>0` token & Sun Alg.2 block verify).
// Writes compact `[36] u32`: [accepted, bonus, emitted_len, hit_stop, emitted[0..emitted_len]] (`144 B` D2H!).
// Grid: `(1, 1, 1)`, Block: `256` (8 warps parallelize per-row nucleus build in SMEM).
extern "C" __global__ __launch_bounds__(256) void mg_verify_top64_gpu(
        const float* __restrict__ top_vals,
        const int* __restrict__ top_ids,
        const uint32_t* __restrict__ draft_ids,
        uint32_t* __restrict__ out_u32,
        int M, float temperature, float top_p, float min_p, int top_k,
        uint64_t seed, int pos0, int rem_new, int block_mode,
        uint32_t eos0, uint32_t eos1, uint32_t eos2, uint32_t eos3, int n_eos) {
    MG_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int k_drafts = M - 1;
    const int K = (temperature <= 1e-5f || top_k <= 1) ? 1 : min(64, top_k);

    __shared__ float    s_p[32][64];
    __shared__ uint32_t s_id[32][64];
    __shared__ int      s_cnt[32];
    __shared__ float    s_pd[32];

    for (int r = warp; r < M; r += 8) {
        const float l0 = top_vals[(size_t)r * 64 + lane];
        const float l1 = top_vals[(size_t)r * 64 + lane + 32];
        const int   i0 = top_ids[(size_t)r * 64 + lane];
        const int   i1 = top_ids[(size_t)r * 64 + lane + 32];
        s_id[r][lane]      = (uint32_t)i0;
        s_id[r][lane + 32] = (uint32_t)i1;

        if (K == 1) {
            if (lane == 0) {
                s_p[r][0] = 1.0f;
                s_cnt[r] = 1;
                s_pd[r] = (r < k_drafts && (uint32_t)i0 == draft_ids[r]) ? 1.0f : 0.0f;
            }
            continue;
        }

        const float m0 = __shfl_sync(0xFFFFFFFFu, l0, 0);
        const float inv_t = 1.0f / temperature;
        float w0 = (lane < K && l0 > -1e37f) ? expf((l0 - m0) * inv_t) : 0.0f;
        float w1 = ((lane + 32) < K && l1 > -1e37f) ? expf((l1 - m0) * inv_t) : 0.0f;
        if (min_p > 0.0f) {
            if (lane > 0 && w0 < min_p) w0 = 0.0f;
            if (w1 < min_p) w1 = 0.0f;
        }
        const float sw = mg_warp_sum(w0 + w1);
        float p0 = (sw > 0.0f) ? (w0 / sw) : ((lane == 0) ? 1.0f : 0.0f);
        float p1 = (sw > 0.0f) ? (w1 / sw) : 0.0f;

        int cutoff = K - 1;
        if (top_p > 0.0f && top_p < 1.0f && sw > 0.0f) {
            // 64-element inclusive prefix scan across `(p0[0..31], p1[32..63])`
            float c0 = p0;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float v = __shfl_up_sync(0xFFFFFFFFu, c0, off);
                if (lane >= off) c0 += v;
            }
            const float tot_lo = __shfl_sync(0xFFFFFFFFu, c0, 31);
            float c1 = p1;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float v = __shfl_up_sync(0xFFFFFFFFu, c1, off);
                if (lane >= off) c1 += v;
            }
            c1 += tot_lo;

            const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, c0 >= top_p && p0 > 0.0f);
            const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, c1 >= top_p && p1 > 0.0f);
            if (m_lo != 0u) cutoff = __ffs(m_lo) - 1;
            else if (m_hi != 0u) cutoff = 32 + (__ffs(m_hi) - 1);

            if (lane > cutoff) p0 = 0.0f;
            if (lane + 32 > cutoff) p1 = 0.0f;
            const float nsum = mg_warp_sum(p0 + p1);
            if (nsum > 0.0f) { p0 /= nsum; p1 /= nsum; }
        } else {
            const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, p0 > 0.0f);
            const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, p1 > 0.0f);
            const int hi_cnt = m_hi ? (32 + 32 - __clz(m_hi)) : (m_lo ? (32 - __clz(m_lo)) : 1);
            cutoff = max(0, hi_cnt - 1);
        }

        s_p[r][lane]      = p0;
        s_p[r][lane + 32] = p1;
        const uint32_t d_tok = (r < k_drafts) ? draft_ids[r] : 0u;
        float pd_part = 0.0f;
        if (r < k_drafts) {
            if (lane <= cutoff && (uint32_t)i0 == d_tok) pd_part = p0;
            if (lane + 32 <= cutoff && (uint32_t)i1 == d_tok) pd_part = p1;
        }
        const float pd_row = mg_warp_sum(pd_part);
        if (lane == 0) {
            s_cnt[r] = cutoff + 1;
            s_pd[r]  = pd_row;
        }
    }
    __syncthreads();
    if (tid != 0) return;

    auto is_eos = [&](uint32_t t) -> bool {
        if (n_eos > 0 && t == eos0) return true;
        if (n_eos > 1 && t == eos1) return true;
        if (n_eos > 2 && t == eos2) return true;
        if (n_eos > 3 && t == eos3) return true;
        return false;
    };
    auto draw_cat = [&](int r, float u) -> uint32_t {
        const int cnt = s_cnt[r];
        float acc = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            acc += s_p[r][j];
            if (u < acc) return s_id[r][j];
        }
        return s_id[r][max(0, cnt - 1)];
    };

    int accepted = 0;
    int emitted_len = 0;
    uint32_t bonus = draft_ids[0];
    int hit_stop = 0;

    if (block_mode && K > 1 && k_drafts >= 2) {
        // Sun et al. (2024) Algorithm 2 with q_s = delta_{d_s} (`p^{(i)} = prod_{s<i} p_s(d_s)`).
        int tau = 0;
        float p_tau = 1.0f;
        float p_prod = 1.0f;
        for (int i = 1; i <= k_drafts; ++i) {
            const int col = i - 1;
            const float pd = s_pd[col];
            p_prod = fminf(p_prod * pd, 1.0f);
            if (p_prod <= 0.0f) break;
            float threshold = p_prod;
            if (i < k_drafts) {
                const float ex = fmaxf(p_prod * (1.0f - s_pd[i]), 0.0f);
                const float denom = ex + (1.0f - p_prod);
                threshold = (ex > 0.0f && denom > 0.0f) ? fminf(ex / denom, 1.0f) : 0.0f;
            }
            const float eta = mg_u01(seed, pos0 + col, 2);
            if (threshold > 0.0f && eta < threshold) {
                tau = i;
                p_tau = p_prod;
            }
        }
        for (int r = 0; r < tau; ++r) {
            const uint32_t d_tok = draft_ids[r];
            out_u32[4 + emitted_len++] = d_tok;
            bonus = d_tok;
            accepted += 1;
            if (is_eos(d_tok) || emitted_len >= rem_new) {
                hit_stop = 1;
                break;
            }
        }
        if (!hit_stop) {
            uint32_t chosen;
            if (tau == k_drafts) {
                chosen = draw_cat(k_drafts, mg_u01(seed, pos0 + k_drafts, 0));
            } else {
                const uint32_t xd = draft_ids[tau];
                const int cnt = s_cnt[tau];
                float r_sum = 0.0f;
                for (int j = 0; j < cnt; ++j) {
                    const float diff = fmaxf(p_tau * s_p[tau][j] - ((s_id[tau][j] == xd) ? 1.0f : 0.0f), 0.0f);
                    r_sum += diff;
                }
                if (r_sum > 1e-12f && isfinite(r_sum)) {
                    const float target = mg_u01(seed, pos0 + tau, 3) * r_sum;
                    float acc = 0.0f;
                    uint32_t fb = s_id[tau][0];
                    bool picked = false;
                    for (int j = 0; j < cnt; ++j) {
                        const float diff = fmaxf(p_tau * s_p[tau][j] - ((s_id[tau][j] == xd) ? 1.0f : 0.0f), 0.0f);
                        if (diff > 0.0f) {
                            fb = s_id[tau][j];
                            acc += diff;
                            if (target < acc) { chosen = fb; picked = true; break; }
                        }
                    }
                    if (!picked) chosen = fb;
                } else {
                    chosen = draw_cat(tau, mg_u01(seed, pos0 + tau, 3));
                }
            }
            out_u32[4 + emitted_len++] = chosen;
            bonus = chosen;
            if (is_eos(chosen) || emitted_len >= rem_new) hit_stop = 1;
        }
    } else {
        // Exact greedy (K==1) or sequential Leviathan (token mode)
        for (int r = 0; r < M; ++r) {
            if (r < k_drafts) {
                const uint32_t d_tok = draft_ids[r];
                bool ok;
                uint32_t chosen;
                if (K == 1 || s_cnt[r] <= 1) {
                    chosen = s_id[r][0];
                    ok = (chosen == d_tok);
                } else {
                    const float pd = s_pd[r];
                    const float ua = mg_u01(seed, pos0 + r, 0);
                    if (ua < pd) {
                        ok = true;
                        chosen = d_tok;
                    } else {
                        const float rem = 1.0f - pd;
                        if (rem <= 1e-12f) {
                            ok = true;
                            chosen = d_tok;
                        } else {
                            ok = false;
                            const float target = mg_u01(seed, pos0 + r, 1) * rem;
                            float acc = 0.0f;
                            uint32_t fb = d_tok;
                            const int cnt = s_cnt[r];
                            bool found = false;
                            for (int j = 0; j < cnt; ++j) {
                                const uint32_t cid = s_id[r][j];
                                if (cid == d_tok) continue;
                                fb = cid;
                                acc += s_p[r][j];
                                if (target < acc) { chosen = cid; found = true; break; }
                            }
                            if (!found) chosen = fb;
                        }
                    }
                }
                if (ok) {
                    accepted += 1;
                    out_u32[4 + emitted_len++] = d_tok;
                    bonus = d_tok;
                    if (is_eos(d_tok) || emitted_len >= rem_new) { hit_stop = 1; break; }
                } else {
                    bonus = chosen;
                    out_u32[4 + emitted_len++] = chosen;
                    if (is_eos(chosen) || emitted_len >= rem_new) hit_stop = 1;
                    break;
                }
            } else {
                const uint32_t chosen = (K == 1 || s_cnt[r] <= 1) ? s_id[r][0] : draw_cat(r, mg_u01(seed, pos0 + r, 0));
                bonus = chosen;
                out_u32[4 + emitted_len++] = chosen;
                if (is_eos(chosen) || emitted_len >= rem_new) hit_stop = 1;
            }
        }
    }

    out_u32[0] = (uint32_t)accepted;
    out_u32[1] = bonus;
    out_u32[2] = (uint32_t)emitted_len;
    out_u32[3] = (uint32_t)hit_stop;
}

// Fast GPU exact top-p/min-p nucleus filter (eliminates 13 MB D2H + 202K CPU sort on top_k=0).
// Builds 256 exponential log-bins (`u = (gmax - l_v) * inv_t`, step `0.0625`), accumulating
// `bin == 255` long-tail in registers (zero shared atomic contention). Grid: `(n_miss, 1, 1)`.
extern "C" __global__ __launch_bounds__(256) void mg_nucleus_bins(
        const float* __restrict__ logits,
        const int*   __restrict__ row_indices,
        const float* __restrict__ row_gmax,
        const float* __restrict__ row_inv_temp,
        float*       __restrict__ out_bins,
        int n_miss, int vn) {
    MG_PDL_ENTRY();
    const int bi = blockIdx.x;
    if (bi >= n_miss) return;
    const int r = row_indices[bi];
    const float gmax = row_gmax[bi];
    const float inv_t = row_inv_temp[bi];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* rptr = logits + (size_t)r * vn;

    __shared__ float s_bin[256];
    __shared__ float s_tail[8];
    s_bin[tid] = 0.0f;
    if (tid < 8) s_tail[tid] = 0.0f;
    __syncthreads();

    float tail_acc = 0.0f;
    auto push_val = [&](float x) {
        if (x <= -1e37f) return;
        const float u = fmaxf(0.0f, (gmax - x) * inv_t);
        const float w = __expf(-u);
        const int b = (int)(u * 16.0f);
        if (b >= 255) {
            tail_acc += w;
        } else {
            atomicAdd(&s_bin[b], w);
        }
    };

    if (((uintptr_t)rptr & 15u) == 0u) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            push_val(v.x); push_val(v.y); push_val(v.z); push_val(v.w);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push_val(rptr[c]);
    } else {
        for (int c = tid; c < vn; c += 256) push_val(rptr[c]);
    }

    tail_acc = mg_warp_sum(tail_acc);
    if (lane == 0) s_tail[warp] = tail_acc;
    __syncthreads();
    if (tid == 0) {
        float tot_tail = 0.0f;
        for (int w = 0; w < 8; ++w) tot_tail += s_tail[w];
        s_bin[255] = tot_tail;
    }
    __syncthreads();
    out_bins[(size_t)bi * 256 + tid] = s_bin[tid];
}

// Collect all `(logit, token_id)` pairs with `x >= row_thresh[bi]` into compact `(out_vals, out_ids)`.
// Grid: `(n_miss, 1, 1)`, Block: `256`. If total matches `<= cap`, 100% lossless candidate set is ready.
extern "C" __global__ __launch_bounds__(256) void mg_collect_above_thresh(
        const float* __restrict__ logits,
        const int*   __restrict__ row_indices,
        const float* __restrict__ row_thresh,
        float*       __restrict__ out_vals,
        int*         __restrict__ out_ids,
        int*         __restrict__ out_cnt,
        int cap, int n_miss, int v0, int vn) {
    MG_PDL_ENTRY();
    const int bi = blockIdx.x;
    if (bi >= n_miss) return;
    const int r = row_indices[bi];
    const float thresh = row_thresh[bi];
    const int tid = threadIdx.x;
    const float* rptr = logits + (size_t)r * vn;
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    float* dv = out_vals + (size_t)bi * cap;
    int*   di = out_ids  + (size_t)bi * cap;
    auto push = [&](float x, int gi) {
        if (x >= thresh && x > -1e37f) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < cap) {
                dv[p] = x;
                di[p] = gi;
            }
        }
    };

    if (((uintptr_t)rptr & 15u) == 0u) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            const int b = v0 + (c4 << 2);
            push(v.x, b + 0); push(v.y, b + 1); push(v.z, b + 2); push(v.w, b + 3);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push(rptr[c], v0 + c);
    } else {
        for (int c = tid; c < vn; c += 256) push(rptr[c], v0 + c);
    }
    __syncthreads();
    if (tid == 0) out_cnt[bi] = s_cnt;
}
