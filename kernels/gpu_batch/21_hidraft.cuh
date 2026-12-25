#pragma once
// gpu_batch/21_hidraft.cuh — UMA-Native Hierarchical Drafter KV (2612.14420) for Trunk + Df2Round:
//   - QSA middle-layer page-score recorder (`hidraft_record_qsa_pages_b`: 0 extra K reads!)
//   - Universal dense-GQA 64-tok page-mean key summary + scorer (`hidraft_k_page_mean_*_b`,
//     `hidraft_score_pages_from_mean_b`: 64x smaller than K cache, works across ALL KV quant modes!)
//   - Rolling Q=8 committed-query ring update (`hidraft_commit_page_scores_b`, strictly F_{t-1}-measurable!)
//   - Pre-RoPE cudaMalloc OCP FP8 E4M3 drafter archive (`df2_archive_kv_fp8_b`: 233 GB/s, never cudaHostRegister)
//   - Chronological top-24 (P=64) + R=512 local selector + contiguous slot RoPE packer
//     (`df2_hidraft_select_pages_b`, `df2_hidraft_pack_ring_b`: preserves ALL existing SWA-2048 CUDA graphs!)

// 1. QSA models (Qwen4-35B-A3B): reduce already-computed middle-layer `qsa_scores[batch, nblk_stride]`
//    into P=64 page scores `stage_scores[batch, page_stride]` (0 extra target K reads, CUDA-graph safe!).
// grid: (batch, (page_stride + 7) / 8, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hidraft_record_qsa_pages_b(
    const float* __restrict__ qsa_scores,
    const int* __restrict__ pos_dev,
    float* __restrict__ stage_scores,
    int batch, int nblk_stride, int page_stride, int ratio)
{
    const int q = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int p = (int)blockIdx.y * 8 + warp;
    if (q >= batch || p >= page_stride) return;

    const int kv_len = pos_dev ? (pos_dev[q] + 1) : (nblk_stride * ratio);
    const int n_blks = kv_len / ratio;
    const int bpp = (ratio > 0 && ratio <= 64) ? (64 / ratio) : 1;
    const int base = p * bpp;
    float sum = 0.0f;
    if (base < n_blks && base < nblk_stride) {
        const float* row = qsa_scores + (size_t)q * (size_t)nblk_stride;
        for (int i = lane; i < bpp; i += 32) {
            const int idx = base + i;
            if (idx < n_blks && idx < nblk_stride) {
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
        stage_scores[(size_t)q * (size_t)page_stride + (size_t)p] = sum;
    }
}

// 2. Dense-GQA models (Qwen3.8-27B / Flash-Next): compute 64-token page-mean keys during prefill
//    at the single middle full-attention layer (`k_page_mean`: [slots, nkv, page_stride, hd] BF16).
//    `k_in`: [n, k_pitch] BF16 where k head `h` starts at `col * k_pitch + h * hd`.
// grid: (n_pages_touched * nkv, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hidraft_k_page_mean_prefill_b(
    const __nv_bfloat16* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_page_mean,
    int slot_id, int pos_start, int n, int nkv, int hd, int page_stride, int k_pitch)
{
    const int p0 = pos_start >> 6;
    const int p1 = (pos_start + n - 1) >> 6;
    const int n_pg = p1 - p0 + 1;
    const int idx = (int)blockIdx.x;
    if (idx >= n_pg * nkv) return;
    const int pg = p0 + (idx / nkv);
    const int h = idx % nkv;
    if (pg < 0 || pg >= page_stride) return;

    const int d = (int)threadIdx.x;
    if (d >= hd) return;

    const int pg_lo = pg << 6;
    const int pg_hi = pg_lo + 64;
    const int lo = (pos_start > pg_lo) ? pos_start : pg_lo;
    const int hi = ((pos_start + n) < pg_hi) ? (pos_start + n) : pg_hi;
    const int cnt = hi - lo;
    if (cnt <= 0) return;

    float acc = 0.0f;
    for (int pos = lo; pos < hi; ++pos) {
        const int col = pos - pos_start;
        acc += b2f(k_in[(size_t)col * (size_t)k_pitch + (size_t)h * (size_t)hd + (size_t)d]);
    }
    const size_t dst_off = (((size_t)slot_id * (size_t)nkv + (size_t)h) * (size_t)page_stride + (size_t)pg) * (size_t)hd + (size_t)d;
    const int prev_cnt = lo - pg_lo;
    float mean;
    if (prev_cnt > 0) {
        const float old_m = b2f(k_page_mean[dst_off]);
        mean = (old_m * (float)prev_cnt + acc) / (float)(prev_cnt + cnt);
    } else {
        mean = acc / (float)cnt;
    }
    k_page_mean[dst_off] = f2b(mean);
}

// 3. Incremental decode/verify update of `k_page_mean` at the middle full-attention layer.
//    1 CTA per KV head looping over `col = 0..n` sequentially (100% race-free across same-page
//    and multi-slot verify batches; `n <= 32` takes < 1.5 us!).
// grid: (nkv, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hidraft_k_page_mean_update_b(
    const __nv_bfloat16* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_page_mean,
    const int* __restrict__ pos_dev,
    const int* __restrict__ slot_ids,
    int n, int nkv, int hd, int page_stride, int k_pitch)
{
    const int h = (int)blockIdx.x;
    if (h >= nkv) return;
    const int d = (int)threadIdx.x;
    if (d >= hd) return;

    for (int col = 0; col < n; ++col) {
        const int pos = pos_dev[col];
        const int pg = pos >> 6;
        if (pg < 0 || pg >= page_stride) continue;
        const int slot = slot_ids ? slot_ids[col] : 0;
        const int r = pos & 63;
        const float kv = b2f(k_in[(size_t)col * (size_t)k_pitch + (size_t)h * (size_t)hd + (size_t)d]);
        const size_t dst_off = (((size_t)slot * (size_t)nkv + (size_t)h) * (size_t)page_stride + (size_t)pg) * (size_t)hd + (size_t)d;
        if (r == 0) {
            k_page_mean[dst_off] = f2b(kv);
        } else {
            const float old_m = b2f(k_page_mean[dst_off]);
            k_page_mean[dst_off] = f2b(old_m + (kv - old_m) * (1.0f / (float)(r + 1)));
        }
    }
}

// 4. Dense-GQA middle-layer page scoring against `k_page_mean` (`64x` less DRAM than K cache!).
//    Computes per-page attention score sum across all Q heads: sum_h max(0, q_h . k_mean_p * scale).
//    `nh_nkv_packed = (nh << 16) | nkv`, `hd_unused = hd`.
// grid: (batch, (page_stride + 7) / 8, 1), block: 256 (8 warps = 8 pages/CTA)
extern "C" __global__ __launch_bounds__(256) void hidraft_score_pages_from_mean_b(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_page_mean,
    const int* __restrict__ pos_dev,
    const int* __restrict__ slot_ids,
    float* __restrict__ stage_scores,
    int batch, int nh_nkv_packed, int hd, int page_stride, int q_pitch, float scale)
{
    const int col = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int pg = (int)blockIdx.y * 8 + warp;
    if (col >= batch || pg >= page_stride) return;

    const int nh = nh_nkv_packed >> 16;
    const int nkv = nh_nkv_packed & 0xFFFF;
    const int gqa = (nkv > 0) ? (nh / nkv) : 1;
    const int pos = pos_dev ? pos_dev[col] : 0;
    const int max_pg = (pos + 1) >> 6;
    if (pg >= max_pg) {
        if (lane == 0) stage_scores[(size_t)col * (size_t)page_stride + (size_t)pg] = 0.0f;
        return;
    }

    const int slot = slot_ids ? slot_ids[col] : 0;
    const __nv_bfloat16* q_col = q_in + (size_t)col * (size_t)q_pitch;
    float total_score = 0.0f;

    for (int kvh = 0; kvh < nkv; ++kvh) {
        const __nv_bfloat16* km = k_page_mean
            + ((((size_t)slot * (size_t)nkv + (size_t)kvh) * (size_t)page_stride + (size_t)pg) * (size_t)hd);
        const int q0 = kvh * gqa;
        for (int g = 0; g < gqa; ++g) {
            const __nv_bfloat16* qh = q_col + (size_t)(q0 + g) * (size_t)hd;
            float dot = 0.0f;
            for (int d = lane; d < hd; d += 32) {
                dot = fmaf(b2f(__ldg(&qh[d])), b2f(__ldg(&km[d])), dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float s = dot * scale;
            if (s > 0.0f) total_score += s;
        }
    }
    if (lane == 0) {
        stage_scores[(size_t)col * (size_t)page_stride + (size_t)pg] = total_score;
    }
}

// 5. Commit `n_acc` accepted columns `acc_cols[0..n_acc)` from stage -> rolling Q=8 score ring.
// grid: (n_acc, (n_pages + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hidraft_commit_page_scores_b(
    const float* __restrict__ stage_scores,
    const int* __restrict__ acc_cols,
    float* __restrict__ score_ring,
    int n_acc, int q_head, int n_pages, int stage_stride, int page_stride)
{
    const int k = (int)blockIdx.x;
    const int p = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (k >= n_acc || p >= n_pages) return;
    const int col = acc_cols[k];
    const int ring_row = (q_head + k) & 7;
    score_ring[(size_t)ring_row * (size_t)page_stride + (size_t)p] =
        stage_scores[(size_t)col * (size_t)stage_stride + (size_t)p];
}

// 6. Archive pre-RoPE normed `kc` [m, nkv, hd] AND `vc` [m, nkv, hd] into cudaMalloc OCP FP8 E4M3.
//    Called right between `rmsnorm_perhead(&kc)` and `rope(&kc)` in Df2Round inject/prime!
// grid: (m * nkv, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void df2_archive_kv_fp8_b(
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    uint8_t* __restrict__ arch_k_fp8,
    __half* __restrict__ arch_k_sc,
    uint8_t* __restrict__ arch_v_fp8,
    __half* __restrict__ arch_v_sc,
    const int* __restrict__ pos_dev,
    int m, int nkv, int hd, int arch_cap)
{
    const int rh = (int)blockIdx.x;
    if (rh >= m * nkv) return;
    const int r = rh / nkv;
    const int h = rh - r * nkv;
    const int pos = pos_dev[r];
    if (pos < 0 || pos >= arch_cap) return;

    const int d = (int)threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const size_t in_off = (size_t)rh * (size_t)hd + (size_t)d;
    const float kf = (d < hd) ? b2f(kc[in_off]) : 0.0f;
    const float vf = (d < hd) ? b2f(vc[in_off]) : 0.0f;

    float kam = fabsf(kf);
    float vam = fabsf(vf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, off));
        vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, off));
    }
    __shared__ float s_kam[4];
    __shared__ float s_vam[4];
    if (lane == 0) {
        s_kam[warp] = kam;
        s_vam[warp] = vam;
    }
    __syncthreads();
    if (d >= hd) return;

    const float kamax = fmaxf(fmaxf(s_kam[0], s_kam[1]), fmaxf(s_kam[2], s_kam[3]));
    const float vamax = fmaxf(fmaxf(s_vam[0], s_vam[1]), fmaxf(s_vam[2], s_vam[3]));
    const float ksc = (kamax > 1e-30f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
    const float kinv = (kamax > 1e-30f) ? (448.0f / kamax) : 0.0f;
    const float vsc = (vamax > 1e-30f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
    const float vinv = (vamax > 1e-30f) ? (448.0f / vamax) : 0.0f;

    const size_t ah = (size_t)pos * (size_t)nkv + (size_t)h;
    if (d == 0) {
        arch_k_sc[ah] = __float2half_rn(ksc);
        arch_v_sc[ah] = __float2half_rn(vsc);
    }
    const size_t aoff = ah * (size_t)hd + (size_t)d;
    arch_k_fp8[aoff] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kf * kinv, __NV_SATFINITE, __NV_E4M3));
    arch_v_fp8[aoff] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vf * vinv, __NV_SATFINITE, __NV_E4M3));
}

// 7. Deterministic P=64 / R=512 / Q=8 / K_PAGES=24 chronological page selector -> out_pos[0..2048).
// grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 1) void df2_hidraft_select_pages_b(
    const float* __restrict__ score_ring,
    int* __restrict__ out_pos,
    int ctx_len, int q_cnt, int page_stride)
{
    const int tid = (int)threadIdx.x;
    constexpr int K_PAGES = 24;
    constexpr int P_SIZE = 64;
    constexpr int R_WIN = 512;

    __shared__ float s_top_val[K_PAGES];
    __shared__ int   s_top_pg[K_PAGES];
    __shared__ float s_cand_val[256];
    __shared__ int   s_cand_pg[256];
    __shared__ float s_min_val;
    __shared__ int   s_min_idx;
    __shared__ int   s_any_hit;

    if (tid < K_PAGES) {
        s_top_val[tid] = -1e30f;
        s_top_pg[tid] = -1;
    }
    if (tid == 0) {
        s_min_val = -1e30f;
        s_min_idx = 0;
    }
    __syncthreads();

    const int far_end = (ctx_len > R_WIN) ? (ctx_len - R_WIN) : 0;
    int n_far_pages = far_end / P_SIZE;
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
                    for (int j = 1; j < K_PAGES; ++j) {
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
        for (int i = 1; i < K_PAGES; ++i) {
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

    constexpr int FAR_SLOTS = K_PAGES * P_SIZE; // 1536
    constexpr int EFF_LEN = FAR_SLOTS + R_WIN;  // 2048
    for (int i = tid; i < EFF_LEN; i += 256) {
        int pos;
        if (i < FAR_SLOTS) {
            const int pg = s_top_pg[i >> 6];
            pos = ((pg >= 0) ? pg : 0) * P_SIZE + (i & 63);
        } else {
            pos = (ctx_len - R_WIN) + (i - FAR_SLOTS);
        }
        out_pos[i] = pos;
    }
}

// 8. Gather pre-RoPE FP8 E4M3 (K_normed, V) at `hd_pos[0..eff_len)`, apply NeoX RoPE using
//    `cos_table`/`sin_table` at CONTIGUOUS slot positions `0..eff_len-1`, and write into
//    HEAD-MAJOR Df2Round ring `[nkv, ring_stride, hd]`!
//    `nkv_hd_packed = (nkv << 16) | hd`.
// grid: (eff_len * nkv, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void df2_hidraft_pack_ring_b(
    const uint8_t* __restrict__ k_arch_fp8,
    const __half* __restrict__ k_arch_sc,
    const uint8_t* __restrict__ v_arch_fp8,
    const __half* __restrict__ v_arch_sc,
    const int* __restrict__ hd_pos,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int eff_len, int nkv_hd_packed, int ring_stride)
{
    const bool native_restore = (eff_len < 0);
    const int len = native_restore ? -eff_len : eff_len;
    const int nkv = nkv_hd_packed >> 16;
    const int hd  = nkv_hd_packed & 0xFFFF;
    const int sh = (int)blockIdx.x;
    if (sh >= len * nkv) return;
    const int d = (int)threadIdx.x;
    if (d >= hd) return;

    const int slot = sh / nkv;
    const int h = sh - slot * nkv;
    const int src_pos = hd_pos[slot];
    const size_t ah = (size_t)src_pos * (size_t)nkv + (size_t)h;
    const size_t aoff = ah * (size_t)hd + (size_t)d;

    uint32_t kh01;
    const uint16_t kq16 = (uint16_t)k_arch_fp8[aoff];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh01) : "h"(kq16));
    const float kf = __half22float2(*reinterpret_cast<const __half2*>(&kh01)).x * __half2float(k_arch_sc[ah]);
    __shared__ float s_k[128];
    s_k[d] = kf;
    __syncthreads();

    const int half = hd >> 1;
    const int j = (d < half) ? d : (d - half);
    const int rope_pos = native_restore ? src_pos : slot;
    const float c = __ldg(&cos_table[(size_t)rope_pos * (size_t)hd + (size_t)j]);
    const float s = __ldg(&sin_table[(size_t)rope_pos * (size_t)hd + (size_t)j]);
    const float x1 = s_k[j];
    const float x2 = s_k[j + half];
    const float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    // Df2Round ring layout is HEAD-MAJOR: [nkv, ring_stride, hd]
    const int dst_row = native_restore ? (src_pos & (len - 1)) : slot;
    const size_t roff = ((size_t)h * (size_t)ring_stride + (size_t)dst_row) * (size_t)hd + (size_t)d;
    k_ring[roff] = f2b(rot);

    uint32_t vh01;
    const uint16_t vq16 = (uint16_t)v_arch_fp8[aoff];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh01) : "h"(vq16));
    const float vf = __half22float2(*reinterpret_cast<const __half2*>(&vh01)).x * __half2float(v_arch_sc[ah]);
    v_ring[roff] = f2b(vf);
}
