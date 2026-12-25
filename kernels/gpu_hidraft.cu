// =============================================================================
// kernels/gpu_hidraft.cu — Universal UMA-Native Hierarchical Drafter KV Module
// (`gpu_hidraft.ptx`, sm_121a, 0 `.local` spills, 100% PDL `griddepcontrol.wait`).
//
// Shared across all serving families with sliding-window drafters:
//   - gemma4 (DFlash/DFlash2 W=2048, BF16 ring, HD=128/256, target global HD=512 rot=128)
//   - flint  (DFlash2 W=2048, BF16 ring, HD=128, target full NoPE HD=128)
//   - minicpm5 (DWarp W=4096, BF16 ring, HD=128, target full RoPE HD=128)
//   - inkling2 (DFlash2/DWarp W=2048, BF16 or FP8+F32 ring, HD=128)
//   - naive  (DSpark W=1024, F16 ring, HD=128, target DSA per-token scores)
//   - ergo   (DSpark W=32768 -> 4096 active working set at >32K, BF16 ring, target NoPE HD=128)
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <math.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

#define HIDRAFT_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

extern "C" __global__ void hd_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = KERNEL_BUILD_ID;
}

__device__ __forceinline__ float hd_load_elem(const void* ptr, size_t idx, int dtype) {
    if (dtype == 0) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    } else if (dtype == 1) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
}

__device__ __forceinline__ float hd_load_norm_w(const void* ptr, int idx, int norm_dtype) {
    if (norm_dtype == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    } else if (norm_dtype == 2) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (norm_dtype == 3) {
        return 1.0f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    return 1.0f;
}

__device__ __forceinline__ float hd_rope_freq(const float* inv_freq, int j, int rot_dim, float theta) {
    if (inv_freq != nullptr) {
        return __ldg(&inv_freq[j]);
    }
    return powf(theta, -2.0f * (float)j / (float)rot_dim);
}

__device__ __forceinline__ void hd_sincos_pos(int pos, float freq, float& s, float& c) {
    const double prod = (double)pos * (double)freq;
    const double turns = nearbyint(prod * 0.15915494309189533577);
    const float ang = (float)(prod - turns * 6.28318530717958647692);
    __sincosf(ang, &s, &c);
}

__device__ __forceinline__ float hd_block_sum(float v, float* s_warp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int n_warps = (int)(blockDim.x >> 5);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    tot = __shfl_sync(0xffffffffu, tot, 0);
    __syncthreads(); // prevent WAR hazard when caller immediately reuses s_warp
    return tot;
}

__device__ __forceinline__ float hd_block_max(float v, float* s_warp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int n_warps = (int)(blockDim.x >> 5);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float mx = (lane < n_warps) ? s_warp[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    mx = __shfl_sync(0xffffffffu, mx, 0);
    __syncthreads(); // prevent WAR hazard when caller immediately reuses s_warp
    return mx;
}

// Helper: optionally RMSNorm + NeoX/interleaved RoPE a single K head (`hd <= 512`) held in
// `(v0, v1)` for `(d0 = tid, d1 = tid + 256)` using `s_k[512]` and `s_w[8]`.
__device__ __forceinline__ void hd_norm_rope_k512(
    float& v0, float& v1, int d0, int d1, int hd,
    const void* k_norm_w, const float* inv_freq,
    int pos, int rot_dim, int norm_dtype, int rope_mode,
    float eps, float rope_theta, float* s_k, float* s_w)
{
    if (norm_dtype != 0) {
        const float ss = hd_block_sum(v0 * v0 + v1 * v1, s_w);
        const float inv = rsqrtf(ss / (float)hd + eps);
        if (d0 < hd) v0 = v0 * inv * hd_load_norm_w(k_norm_w, d0, norm_dtype);
        if (d1 < hd) v1 = v1 * inv * hd_load_norm_w(k_norm_w, d1, norm_dtype);
    }
    if (rot_dim > 0) {
        if (d0 < rot_dim) s_k[d0] = v0;
        if (d1 < rot_dim) s_k[d1] = v1;
        __syncthreads();
        const int half = rot_dim >> 1;
        if (rope_mode == 0) {
            // NeoX half-split: pair (j, j + half)
            if (d0 < rot_dim) {
                const int j = (d0 < half) ? d0 : (d0 - half);
                float s, c;
                hd_sincos_pos(pos, hd_rope_freq(inv_freq, j, rot_dim, rope_theta), s, c);
                const float x1 = s_k[j];
                const float x2 = s_k[j + half];
                v0 = (d0 < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
            if (d1 < rot_dim) {
                const int j = (d1 < half) ? d1 : (d1 - half);
                float s, c;
                hd_sincos_pos(pos, hd_rope_freq(inv_freq, j, rot_dim, rope_theta), s, c);
                const float x1 = s_k[j];
                const float x2 = s_k[j + half];
                v1 = (d1 < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
        } else {
            // Interleaved: pair (2*j, 2*j + 1)
            if (d0 < rot_dim) {
                const int j = d0 >> 1;
                float s, c;
                hd_sincos_pos(pos, hd_rope_freq(inv_freq, j, rot_dim, rope_theta), s, c);
                const float x1 = s_k[2 * j];
                const float x2 = s_k[2 * j + 1];
                v0 = ((d0 & 1) == 0) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
            if (d1 < rot_dim) {
                const int j = d1 >> 1;
                float s, c;
                hd_sincos_pos(pos, hd_rope_freq(inv_freq, j, rot_dim, rope_theta), s, c);
                const float x1 = s_k[2 * j];
                const float x2 = s_k[2 * j + 1];
                v1 = ((d1 & 1) == 0) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 1. Unified prefill 64-token page-mean K builder (`hd <= 512`, BF16/F32/F16,
//    optional k_norm + optional full/partial/NoPE RoPE).
// grid: (n_pages_touched * nkv, 1, 1), block: 256
// flags: bits[1:0] = k_dtype (0=BF16, 1=F32, 2=F16),
//        bits[3:2] = norm_dtype (0=none, 1=BF16, 2=F32, 3=BF16+1),
//        bit[4]    = rope_mode (0=NeoX, 1=interleaved)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_k_page_mean_prefill_u(
    const void* __restrict__ k_in,
    const void* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_page_mean,
    int slot_id, int pos_start, int n, int nkv, int hd, int page_stride,
    int k_pitch, int rot_dim, int flags, float eps, float rope_theta)
{
    HIDRAFT_PDL_ENTRY();
    const int p0 = pos_start >> 6;
    const int p1 = (pos_start + n - 1) >> 6;
    const int n_pg = p1 - p0 + 1;
    const int idx = (int)blockIdx.x;
    if (idx >= n_pg * nkv) return;
    const int pg = p0 + (idx / nkv);
    const int h = idx % nkv;
    if (pg < 0 || pg >= page_stride) return;

    const int pg_lo = pg << 6;
    const int pg_hi = pg_lo + 64;
    const int lo = (pos_start > pg_lo) ? pos_start : pg_lo;
    const int hi = ((pos_start + n) < pg_hi) ? (pos_start + n) : pg_hi;
    const int cnt = hi - lo;
    if (cnt <= 0) return;

    const int d0 = (int)threadIdx.x;
    const int d1 = d0 + 256;
    const int k_dtype = flags & 3;
    const int norm_dtype = (flags >> 2) & 3;
    const int rope_mode = (flags >> 4) & 1;

    __shared__ float s_k[512];
    __shared__ float s_w[8];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int pos = lo; pos < hi; ++pos) {
        const int col = pos - pos_start;
        const size_t base = (size_t)col * (size_t)k_pitch + (size_t)h * (size_t)hd;
        float v0 = (d0 < hd) ? hd_load_elem(k_in, base + (size_t)d0, k_dtype) : 0.0f;
        float v1 = (d1 < hd) ? hd_load_elem(k_in, base + (size_t)d1, k_dtype) : 0.0f;
        hd_norm_rope_k512(v0, v1, d0, d1, hd, k_norm_w, inv_freq, pos, rot_dim,
                          norm_dtype, rope_mode, eps, rope_theta, s_k, s_w);
        acc0 += v0;
        acc1 += v1;
    }

    const size_t dst_base = (((size_t)slot_id * (size_t)nkv + (size_t)h) * (size_t)page_stride + (size_t)pg) * (size_t)hd;
    const int prev_cnt = lo - pg_lo;
    const float inv_tot = 1.0f / (float)(prev_cnt + cnt);
    if (d0 < hd) {
        const float mean0 = (prev_cnt > 0)
            ? (__bfloat162float(k_page_mean[dst_base + (size_t)d0]) * (float)prev_cnt + acc0) * inv_tot
            : (acc0 * inv_tot);
        k_page_mean[dst_base + (size_t)d0] = __float2bfloat16_rn(mean0);
    }
    if (d1 < hd) {
        const float mean1 = (prev_cnt > 0)
            ? (__bfloat162float(k_page_mean[dst_base + (size_t)d1]) * (float)prev_cnt + acc1) * inv_tot
            : (acc1 * inv_tot);
        k_page_mean[dst_base + (size_t)d1] = __float2bfloat16_rn(mean1);
    }
}

// -----------------------------------------------------------------------------
// 2. Unified incremental decode/verify 64-token page-mean K updater (race-free
//    sequential across `col = 0..n` per KV head; `n <= 64`, `hd <= 512`).
// grid: (nkv, 1, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_k_page_mean_update_u(
    const void* __restrict__ k_in,
    const void* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_page_mean,
    const int* __restrict__ pos_dev,
    const int* __restrict__ slot_ids,
    int n, int nkv, int hd, int page_stride,
    int k_pitch, int rot_dim, int flags, float eps, float rope_theta)
{
    HIDRAFT_PDL_ENTRY();
    const int h = (int)blockIdx.x;
    if (h >= nkv) return;
    const int d0 = (int)threadIdx.x;
    const int d1 = d0 + 256;
    const int k_dtype = flags & 3;
    const int norm_dtype = (flags >> 2) & 3;
    const int rope_mode = (flags >> 4) & 1;

    __shared__ float s_k[512];
    __shared__ float s_w[8];

    for (int col = 0; col < n; ++col) {
        const int pos = pos_dev[col];
        const int pg = pos >> 6;
        if (pg < 0 || pg >= page_stride) continue;
        const int slot = slot_ids ? slot_ids[col] : 0;
        const int r = pos & 63;
        const size_t base = (size_t)col * (size_t)k_pitch + (size_t)h * (size_t)hd;
        float v0 = (d0 < hd) ? hd_load_elem(k_in, base + (size_t)d0, k_dtype) : 0.0f;
        float v1 = (d1 < hd) ? hd_load_elem(k_in, base + (size_t)d1, k_dtype) : 0.0f;
        hd_norm_rope_k512(v0, v1, d0, d1, hd, k_norm_w, inv_freq, pos, rot_dim,
                          norm_dtype, rope_mode, eps, rope_theta, s_k, s_w);
        const size_t dst_base = (((size_t)slot * (size_t)nkv + (size_t)h) * (size_t)page_stride + (size_t)pg) * (size_t)hd;
        if (r == 0) {
            if (d0 < hd) k_page_mean[dst_base + (size_t)d0] = __float2bfloat16_rn(v0);
            if (d1 < hd) k_page_mean[dst_base + (size_t)d1] = __float2bfloat16_rn(v1);
        } else {
            const float alpha = 1.0f / (float)(r + 1);
            if (d0 < hd) {
                const float old0 = __bfloat162float(k_page_mean[dst_base + (size_t)d0]);
                k_page_mean[dst_base + (size_t)d0] = __float2bfloat16_rn(old0 + (v0 - old0) * alpha);
            }
            if (d1 < hd) {
                const float old1 = __bfloat162float(k_page_mean[dst_base + (size_t)d1]);
                k_page_mean[dst_base + (size_t)d1] = __float2bfloat16_rn(old1 + (v1 - old1) * alpha);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Unified dense-GQA middle-layer page scorer (`sum_h max(0, q_h . k_mean * scale)`).
//    Additive across rank-local Q heads -> exact global score via 1 FP32 TP all-reduce!
//    Optional `q_to_kvh[nh]` supports arbitrary uneven TP=3/6 GQA shardings.
//    `page_stride_packed`: low 16 bits = `k_page_mean` stride (`<= 4096`),
//    high 16 bits = bounded `stage_scores` output stride (`0` => equals `page_stride`),
//    so `TP >= 2` only scores & all-reduces active pages `[0..stage_stride)`!
// grid: (batch, (stage_stride + 7) / 8, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_score_pages_from_mean_u(
    const void* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_page_mean,
    const int* __restrict__ pos_dev,
    const int* __restrict__ slot_ids,
    const int* __restrict__ q_to_kvh,
    float* __restrict__ stage_scores,
    int batch, int nh_nkv_packed, int hd, int page_stride_packed, int q_pitch, int q_dtype, float scale)
{
    HIDRAFT_PDL_ENTRY();
    const int page_stride = page_stride_packed & 0xFFFF;
    const int hi_stride = (page_stride_packed >> 16) & 0xFFFF;
    const int stage_stride = (hi_stride > 0 && hi_stride < page_stride) ? hi_stride : page_stride;
    const int col = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int pg = (int)blockIdx.y * 8 + warp;
    if (col >= batch || pg >= stage_stride || pg >= page_stride) return;

    const int nh = nh_nkv_packed >> 16;
    const int nkv = nh_nkv_packed & 0xFFFF;
    const int gqa = (nkv > 0) ? (nh / nkv) : 1;
    const int pos = pos_dev ? pos_dev[col] : 0;
    const int max_pg = (pos + 1) >> 6;
    if (pg >= max_pg) {
        if (lane == 0) stage_scores[(size_t)col * (size_t)stage_stride + (size_t)pg] = 0.0f;
        return;
    }

    const int slot = slot_ids ? slot_ids[col] : 0;
    const size_t q_row_base = (size_t)col * (size_t)q_pitch;
    float total_score = 0.0f;

    for (int qh = 0; qh < nh; ++qh) {
        const int kvh = q_to_kvh ? __ldg(&q_to_kvh[qh]) : (qh / gqa);
        const __nv_bfloat16* km = k_page_mean
            + ((((size_t)slot * (size_t)nkv + (size_t)kvh) * (size_t)page_stride + (size_t)pg) * (size_t)hd);
        const size_t qh_base = q_row_base + (size_t)qh * (size_t)hd;
        float dot = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            const float qv = hd_load_elem(q_in, qh_base + (size_t)d, q_dtype);
            dot = fmaf(qv, __bfloat162float(__ldg(&km[d])), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float s = dot * scale;
        if (s > 0.0f) total_score += s;
    }
    if (lane == 0) {
        stage_scores[(size_t)col * (size_t)stage_stride + (size_t)pg] = total_score;
    }
}

// -----------------------------------------------------------------------------
// 4. DSA per-token score -> P=64 page reducer (`naive` DSA middle layer: 0 extra K reads!).
// grid: (batch, (page_stride + 7) / 8, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_reduce_tok_scores_u(
    const float* __restrict__ tok_scores,
    const int* __restrict__ pos_dev,
    float* __restrict__ stage_scores,
    int batch, int score_stride, int page_stride)
{
    HIDRAFT_PDL_ENTRY();
    const int col = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int pg = (int)blockIdx.y * 8 + warp;
    if (col >= batch || pg >= page_stride) return;

    const int kv_len = pos_dev ? (pos_dev[col] + 1) : score_stride;
    const int base = pg << 6;
    float sum = 0.0f;
    if (base < kv_len && base < score_stride) {
        const float* row = tok_scores + (size_t)col * (size_t)score_stride;
        for (int i = lane; i < 64; i += 32) {
            const int idx = base + i;
            if (idx < kv_len && idx < score_stride) {
                const float v = __ldg(&row[idx]);
                if (isfinite(v) && v > 0.0f) sum += v;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) {
        stage_scores[(size_t)col * (size_t)page_stride + (size_t)pg] = sum;
    }
}

// -----------------------------------------------------------------------------
// 5. Commit accepted rows from `stage_scores[batch, stage_stride]` into multi-lane
//    rolling Q=8 `score_ring[max_lanes, 8, page_stride]` (strictly F_{t-1}-measurable!).
// grid: (n_acc, (n_pages + 255) / 256, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_commit_page_scores_u(
    const float* __restrict__ stage_scores,
    const int* __restrict__ acc_cols,
    const int* __restrict__ acc_lanes,
    const int* __restrict__ acc_ring_rows,
    float* __restrict__ score_ring,
    int n_acc, int n_pages, int stage_stride, int page_stride)
{
    HIDRAFT_PDL_ENTRY();
    const int k = (int)blockIdx.x;
    const int p = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (k >= n_acc || p >= n_pages) return;
    const int col = acc_cols[k];
    const int lane = acc_lanes ? acc_lanes[k] : 0;
    const int ring_row = acc_ring_rows[k] & 7;
    const size_t dst = ((size_t)lane * 8u + (size_t)ring_row) * (size_t)page_stride + (size_t)p;
    score_ring[dst] = stage_scores[(size_t)col * (size_t)stage_stride + (size_t)p];
}

// -----------------------------------------------------------------------------
// 6. Archive pre-RoPE K (with optional fused per-head RMSNorm!) and V into
//    cudaMalloc OCP FP8 E4M3 `[max_lanes, arch_cap, nkv, hd]` + FP16 per-head scale.
//    Supports `hd <= 256`, `kv_dtype in {BF16, F32, F16}`, `norm_dtype in {none, BF16, F32, BF16+1}`,
//    separate or packed `[K|V]` inputs via `(k_stride, v_stride)`.
// grid: (m * nkv, 1, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_archive_kv_u(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ k_norm_w,
    uint8_t* __restrict__ arch_k_fp8,
    __half* __restrict__ arch_k_sc,
    uint8_t* __restrict__ arch_v_fp8,
    __half* __restrict__ arch_v_sc,
    const int* __restrict__ pos_dev,
    const int* __restrict__ lane_dev,
    int m, int nkv, int hd, int arch_cap,
    int k_stride, int v_stride, int pos0, int fixed_lane, int flags, float eps)
{
    HIDRAFT_PDL_ENTRY();
    const int rh = (int)blockIdx.x;
    if (rh >= m * nkv) return;
    const int r = rh / nkv;
    const int h = rh - r * nkv;
    const int pos = pos_dev ? pos_dev[r] : (pos0 + r);
    if (pos < 0 || pos >= arch_cap) return;
    const int lid = lane_dev ? lane_dev[r] : fixed_lane;
    const int arch_lanes = (flags >> 8) & 0xFFFF;
    if (lid < 0 || (arch_lanes > 0 && lid >= arch_lanes)) return;

    const int d = (int)threadIdx.x;
    const int kv_dtype = flags & 3;
    const int norm_dtype = (flags >> 2) & 3;

    const size_t k_off = (size_t)r * (size_t)k_stride + (size_t)h * (size_t)hd + (size_t)d;
    const size_t v_off = (size_t)r * (size_t)v_stride + (size_t)h * (size_t)hd + (size_t)d;
    float kf = (d < hd) ? hd_load_elem(k_in, k_off, kv_dtype) : 0.0f;
    const float vf = (d < hd) ? hd_load_elem(v_in, v_off, kv_dtype) : 0.0f;

    __shared__ float s_w[8];
    if (norm_dtype != 0) {
        const float ss = hd_block_sum(kf * kf, s_w);
        const float inv = rsqrtf(ss / (float)hd + eps);
        if (d < hd) kf = kf * inv * hd_load_norm_w(k_norm_w, d, norm_dtype);
    }

    const float kamax = hd_block_max(fabsf(kf), s_w);
    const float vamax = hd_block_max(fabsf(vf), s_w);
    if (d >= hd) return;

    const float ksc  = (kamax > 1e-30f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
    const float kinv = (kamax > 1e-30f) ? (448.0f / kamax) : 0.0f;
    const float vsc  = (vamax > 1e-30f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
    const float vinv = (vamax > 1e-30f) ? (448.0f / vamax) : 0.0f;

    const size_t ah = ((size_t)lid * (size_t)arch_cap + (size_t)pos) * (size_t)nkv + (size_t)h;
    if (d == 0) {
        arch_k_sc[ah] = __float2half_rn(ksc);
        arch_v_sc[ah] = __float2half_rn(vsc);
    }
    const size_t aoff = ah * (size_t)hd + (size_t)d;
    arch_k_fp8[aoff] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kf * kinv, __NV_SATFINITE, __NV_E4M3));
    arch_v_fp8[aoff] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vf * vinv, __NV_SATFINITE, __NV_E4M3));
}

// -----------------------------------------------------------------------------
// 7. Generalized deterministic chronological Top-`k_pages` (`<= 64`, P=64) +
//    `r_win` recent local-window selector -> `out_pos[0..k_pages*64 + r_win)`.
// grid: (1, 1, 1), block: 256
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 1) void hidraft_select_pages_u(
    const float* __restrict__ score_ring,
    int* __restrict__ out_pos,
    int ctx_len, int q_cnt, int page_stride, int k_pages, int r_win)
{
    HIDRAFT_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    const int kp = (k_pages > 64) ? 64 : ((k_pages < 1) ? 1 : k_pages);

    __shared__ float s_top_val[64];
    __shared__ int   s_top_pg[64];
    __shared__ float s_cand_val[256];
    __shared__ int   s_cand_pg[256];
    __shared__ float s_min_val;
    __shared__ int   s_min_idx;
    __shared__ int   s_any_hit;

    if (tid < kp) {
        s_top_val[tid] = -1e30f;
        s_top_pg[tid] = -1;
    }
    if (tid == 0) {
        s_min_val = -1e30f;
        s_min_idx = 0;
    }
    __syncthreads();

    const int far_end = (ctx_len > r_win) ? (ctx_len - r_win) : 0;
    int n_far_pages = far_end >> 6;
    if (n_far_pages > page_stride) n_far_pages = page_stride;
    const int qc = (q_cnt < 8) ? q_cnt : 8;

    for (int p0 = 0; p0 < n_far_pages; p0 += 256) {
        if (tid == 0) s_any_hit = 0;
        __syncthreads();

        const int pg = p0 + tid;
        if (pg < n_far_pages) {
            float sc = 0.0f;
            for (int r = 0; r < qc; ++r) {
                const float v = __ldg(&score_ring[(size_t)r * (size_t)page_stride + (size_t)pg]);
                if (isfinite(v)) sc += v;
            }
            s_cand_val[tid] = sc;
            s_cand_pg[tid] = pg;
            const float mv = s_min_val;
            const int mp = s_top_pg[s_min_idx];
            if (sc > mv || (sc == mv && (mp < 0 || pg < mp))) {
                atomicExch(&s_any_hit, 1);
            }
        } else {
            s_cand_val[tid] = -1e30f;
            s_cand_pg[tid] = -1;
        }
        __syncthreads();

        if (s_any_hit != 0 && tid == 0) {
            int mi = s_min_idx;
            float mv = s_min_val;
            for (int t = 0; t < 256; ++t) {
                const int cp = s_cand_pg[t];
                if (cp < 0) continue;
                const float cv = s_cand_val[t];
                const int mp = s_top_pg[mi];
                if (cv > mv || (cv == mv && (mp < 0 || cp < mp))) {
                    s_top_val[mi] = cv;
                    s_top_pg[mi] = cp;
                    int wi = 0;
                    float wv = s_top_val[0];
                    int wp = s_top_pg[0];
                    for (int j = 1; j < kp; ++j) {
                        const float jv = s_top_val[j];
                        const int jp = s_top_pg[j];
                        bool worse = false;
                        if (jp < 0 && wp >= 0) worse = true;
                        else if (jp >= 0 && wp >= 0) worse = (jv < wv) || (jv == wv && jp > wp);
                        if (worse) { wi = j; wv = jv; wp = jp; }
                    }
                    mi = wi;
                    mv = wv;
                }
            }
            s_min_idx = mi;
            s_min_val = mv;
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int i = 1; i < kp; ++i) {
            const int key = s_top_pg[i];
            int j = i - 1;
            while (j >= 0 && s_top_pg[j] > key) {
                s_top_pg[j + 1] = s_top_pg[j];
                --j;
            }
            s_top_pg[j + 1] = key;
        }
    }
    __syncthreads();

    const int far_slots = kp << 6;
    const int eff_len = far_slots + r_win;
    for (int i = tid; i < eff_len; i += 256) {
        int pos;
        if (i < far_slots) {
            const int pg = s_top_pg[i >> 6];
            pos = ((pg >= 0) ? pg : 0) * 64 + (i & 63);
        } else {
            pos = (ctx_len - r_win) + (i - far_slots);
        }
        out_pos[i] = pos;
    }
}

// -----------------------------------------------------------------------------
// 8. Generalized FP8 archive -> drafter ring packer with contiguous NeoX RoPE
//    `[0..eff_len-1]` (or native modulo restore when `eff_len < 0`).
//    Supports `hd <= 256`, `inv_freq` or `rope_theta`, `out_dtype in {BF16, F16, FP8+F32_sc}`,
//    and `layout in {slot-major [ring_cap, nkv, hd], head-major [nkv, ring_cap, hd]}`.
// grid: (len * nkv, 1, 1), block: 256
// flags: bits[1:0] = out_dtype (0=BF16, 1=F16, 2=FP8_E4M3 with k_ring_sc/v_ring_sc F32),
//        bit[2]    = layout (0=slot-major, 1=head-major)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hidraft_pack_ring_u(
    const uint8_t* __restrict__ k_arch_fp8,
    const __half* __restrict__ k_arch_sc,
    const uint8_t* __restrict__ v_arch_fp8,
    const __half* __restrict__ v_arch_sc,
    const int* __restrict__ hd_pos,
    const float* __restrict__ inv_freq,
    void* __restrict__ k_ring,
    void* __restrict__ v_ring,
    float* __restrict__ k_ring_sc,
    float* __restrict__ v_ring_sc,
    int eff_len, int nkv_hd_packed, int ring_cap, int restore_ctx_len, int flags, float rope_theta)
{
    HIDRAFT_PDL_ENTRY();
    const bool native_restore = (eff_len < 0);
    const int len = native_restore ? -eff_len : eff_len;
    const int nkv = nkv_hd_packed >> 16;
    const int hd  = nkv_hd_packed & 0xFFFF;
    const int sh  = (int)blockIdx.x;
    if (sh >= len * nkv) return;

    const int d = (int)threadIdx.x;
    const int slot = sh / nkv;
    const int h = sh - slot * nkv;
    const int src_pos = (native_restore && hd_pos == nullptr)
        ? (restore_ctx_len - len + slot)
        : hd_pos[slot];
    const size_t ah = (size_t)src_pos * (size_t)nkv + (size_t)h;
    const size_t aoff = ah * (size_t)hd + (size_t)d;

    __shared__ float s_k[256];
    __shared__ float s_w[8];

    float kf = 0.0f;
    float vf = 0.0f;
    if (d < hd) {
        uint32_t kh01, vh01;
        const uint16_t kq16 = (uint16_t)k_arch_fp8[aoff];
        const uint16_t vq16 = (uint16_t)v_arch_fp8[aoff];
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh01) : "h"(kq16));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh01) : "h"(vq16));
        kf = __half22float2(*reinterpret_cast<const __half2*>(&kh01)).x * __half2float(k_arch_sc[ah]);
        vf = __half22float2(*reinterpret_cast<const __half2*>(&vh01)).x * __half2float(v_arch_sc[ah]);
        s_k[d] = kf;
    }
    __syncthreads();

    float rot = 0.0f;
    if (d < hd) {
        const int half = hd >> 1;
        const int j = (d < half) ? d : (d - half);
        const int rope_pos = native_restore ? src_pos : slot;
        const float freq = hd_rope_freq(inv_freq, j, hd, rope_theta);
        float s, c;
        if (!native_restore) {
            // Contiguous slot RoPE (0..4095) is exact in FP32 and avoids 1/64-rate GB10 FP64 units.
            __sincosf(__fmul_rn((float)rope_pos, freq), &s, &c);
        } else {
            hd_sincos_pos(rope_pos, freq, s, c);
        }
        const float x1 = s_k[j];
        const float x2 = s_k[j + half];
        rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }

    const int out_dtype = flags & 3;
    const int head_major = (flags >> 2) & 1;
    const int dst_row = native_restore ? (src_pos % ring_cap) : slot;
    const size_t cell = head_major
        ? ((size_t)h * (size_t)ring_cap + (size_t)dst_row)
        : ((size_t)dst_row * (size_t)nkv + (size_t)h);
    const size_t roff = cell * (size_t)hd + (size_t)d;

    if (out_dtype == 0) {
        if (d < hd) {
            reinterpret_cast<__nv_bfloat16*>(k_ring)[roff] = __float2bfloat16_rn(rot);
            reinterpret_cast<__nv_bfloat16*>(v_ring)[roff] = __float2bfloat16_rn(vf);
        }
    } else if (out_dtype == 1) {
        if (d < hd) {
            reinterpret_cast<__half*>(k_ring)[roff] = __float2half_rn(rot);
            reinterpret_cast<__half*>(v_ring)[roff] = __float2half_rn(vf);
        }
    } else {
        // FP8 E4M3 ring with per-head F32 scale (`inkling2` FP8 DFlash2)
        const float kamax = hd_block_max((d < hd) ? fabsf(rot) : 0.0f, s_w);
        const float vamax = hd_block_max((d < hd) ? fabsf(vf)  : 0.0f, s_w);
        if (d < hd) {
            const float ksc = fmaxf(kamax * (1.0f / 448.0f), 1e-12f);
            const float vsc = fmaxf(vamax * (1.0f / 448.0f), 1e-12f);
            const float kinv = 1.0f / ksc;
            const float vinv = 1.0f / vsc;
            reinterpret_cast<uint8_t*>(k_ring)[roff] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(rot * kinv, __NV_SATFINITE, __NV_E4M3));
            reinterpret_cast<uint8_t*>(v_ring)[roff] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(vf * vinv, __NV_SATFINITE, __NV_E4M3));
            if (d == 0) {
                if (k_ring_sc) k_ring_sc[cell] = ksc;
                if (v_ring_sc) v_ring_sc[cell] = vsc;
            }
        }
    }
}
