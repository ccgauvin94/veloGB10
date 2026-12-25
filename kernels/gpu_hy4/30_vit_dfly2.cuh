#pragma once
// kernels/gpu_hy4/30_vit_dfly2.cuh — Hy4-flash 27L ViT (`bilinear pos_emb`, bidirectional MHA,
// GELU, `perceive` + `image_newline`) and 5L `DFly2` (`mtp_fusion`, dual-source FlashMLA w/ sinks,
// `hidden_correction` norm-concat, causal/bidirectional block mask).

// 1. ViT Patch Embedding + Bilinear 2D Position Interpolation (`(size + 0.1)/edge` / corner-aligned):
//    Reads NCHW float patches `[np, 3*ph*ph]` (normalized), computes patch conv + bias + bilinear interp from `pos_embed [1 + pe*pe, hv]`.
// grid: (np, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_vit_patch_pos_bf16(
        const float* __restrict__ patches,         // [np, pdim] F32
        const __nv_bfloat16* __restrict__ patch_w, // [hv, pdim] BF16
        const __nv_bfloat16* __restrict__ patch_b, // [hv] BF16
        const __nv_bfloat16* __restrict__ pos_emb, // [1 + pe*pe, hv] BF16 (slot 0 = CLS, [1..] = grid)
        __nv_bfloat16* __restrict__ out_tokens,    // [np, hv] BF16
        int gh, int gw, int pe, int pdim, int hv) {
    HY4_PDL_ENTRY();
    const int p = blockIdx.x;
    const int np = gh * gw;
    if (p >= np) return;
    const int r = p / gw;
    const int c = p - r * gw;
    const int tid = threadIdx.x;

    const float yr = fminf(fmaxf(((float)r + 0.5f) * ((float)pe / ((float)gh + 0.1f)) - 0.5f, 0.0f), (float)(pe - 1));
    const float xc = fminf(fmaxf(((float)c + 0.5f) * ((float)pe / ((float)gw + 0.1f)) - 0.5f, 0.0f), (float)(pe - 1));
    const int y0 = (int)floorf(yr);
    const int x0 = (int)floorf(xc);
    const int y1 = (y0 + 1 < pe) ? (y0 + 1) : (pe - 1);
    const int x1 = (x0 + 1 < pe) ? (x0 + 1) : (pe - 1);
    const float wy = yr - (float)y0;
    const float wx = xc - (float)x0;

    const float* px = patches + (size_t)p * (size_t)pdim;
    __nv_bfloat16* dst = out_tokens + (size_t)p * (size_t)hv;

    for (int d = tid; d < hv; d += 256) {
        float acc = __bfloat162float(patch_b[d]);
        const __nv_bfloat16* wr = patch_w + (size_t)d * (size_t)pdim;
        for (int k = 0; k < pdim; ++k) {
            acc = fmaf(px[k], __bfloat162float(__ldg(&wr[k])), acc);
        }
        const float p00 = __bfloat162float(pos_emb[((size_t)(1 + y0 * pe + x0)) * (size_t)hv + (size_t)d]);
        const float p01 = __bfloat162float(pos_emb[((size_t)(1 + y0 * pe + x1)) * (size_t)hv + (size_t)d]);
        const float p10 = __bfloat162float(pos_emb[((size_t)(1 + y1 * pe + x0)) * (size_t)hv + (size_t)d]);
        const float p11 = __bfloat162float(pos_emb[((size_t)(1 + y1 * pe + x1)) * (size_t)hv + (size_t)d]);
        const float pv = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01)
                       + wy * ((1.0f - wx) * p10 + wx * p11);
        dst[d] = __float2bfloat16_rn(acc + pv);
    }
}

// 2. ViT Bidirectional Multi-Head Attention (`nh=16`, `hd=72`, online softmax, zero `.local` spills).
//    1 warp per `(token q_idx, head h)`. For `hd <= 128`, each thread holds `d` for `lane` + `lane + 32` + `lane + 64`.
// grid: (nh, (np + 7) / 8), block: 256 (8 warps -> 8 query tokens)
extern "C" __global__ __launch_bounds__(256) void hy4_vit_attn_bf16(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        __nv_bfloat16* __restrict__ out,
        int np, int nh, int hd, float scale) {
    HY4_PDL_ENTRY();
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_idx = blockIdx.y * 8 + warp;
    if (h >= nh || q_idx >= np) return;

    const __nv_bfloat16* qr = q + ((size_t)q_idx * (size_t)nh + (size_t)h) * (size_t)hd;
    const float q0 = (lane < hd) ? __bfloat162float(qr[lane]) : 0.0f;
    const float q1 = (lane + 32 < hd) ? __bfloat162float(qr[lane + 32]) : 0.0f;
    const float q2 = (lane + 64 < hd) ? __bfloat162float(qr[lane + 64]) : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int s = 0; s < np; ++s) {
        const size_t base = ((size_t)s * (size_t)nh + (size_t)h) * (size_t)hd;
        const float k0 = (lane < hd) ? __bfloat162float(__ldg(&k[base + lane])) : 0.0f;
        const float k1 = (lane + 32 < hd) ? __bfloat162float(__ldg(&k[base + lane + 32])) : 0.0f;
        const float k2 = (lane + 64 < hd) ? __bfloat162float(__ldg(&k[base + lane + 64])) : 0.0f;
        const float sc = hy4_warp_sum(fmaf(q0, k0, fmaf(q1, k1, q2 * k2))) * scale;

        const float m_new = fmaxf(m_run, sc);
        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float pw = expf(sc - m_new);
        const float v0 = (lane < hd) ? __bfloat162float(__ldg(&v[base + lane])) : 0.0f;
        const float v1 = (lane + 32 < hd) ? __bfloat162float(__ldg(&v[base + lane + 32])) : 0.0f;
        const float v2 = (lane + 64 < hd) ? __bfloat162float(__ldg(&v[base + lane + 64])) : 0.0f;
        o0 = fmaf(o0, alpha, pw * v0);
        o1 = fmaf(o1, alpha, pw * v1);
        o2 = fmaf(o2, alpha, pw * v2);
        l_run = l_run * alpha + pw;
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __nv_bfloat16* orow = out + ((size_t)q_idx * (size_t)nh + (size_t)h) * (size_t)hd;
    if (lane < hd) orow[lane] = __float2bfloat16_rn(o0 * inv_l);
    if (lane + 32 < hd) orow[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    if (lane + 64 < hd) orow[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
}

// 2b. ViT Tensor-Core Attention helpers (`ST-VIS-004`):
//     Pack `[np, nh, hd]` -> `[nh, np, hd]`, row-softmax `[rows, np]` F32 -> BF16, unpack `[nh, np, hd]` -> `[np, nh, hd]`.
// grid: (nh, (np + 7) / 8), block: 256 (1 warp per (h, p))
extern "C" __global__ __launch_bounds__(256) void hy4_vit_pack_heads_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int np, int nh, int hd) {
    HY4_PDL_ENTRY();
    const int h = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int p = (int)blockIdx.y * 8 + warp;
    if (h >= nh || p >= np) return;
    const __nv_bfloat16* s = src + ((size_t)p * (size_t)nh + (size_t)h) * (size_t)hd;
    __nv_bfloat16* d = dst + ((size_t)h * (size_t)np + (size_t)p) * (size_t)hd;
    for (int i = lane; i < hd; i += 32) {
        d[i] = s[i];
    }
}

// grid: (nh, (np + 7) / 8), block: 256 (1 warp per (h, p))
extern "C" __global__ __launch_bounds__(256) void hy4_vit_unpack_heads_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int np, int nh, int hd) {
    HY4_PDL_ENTRY();
    const int h = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int p = (int)blockIdx.y * 8 + warp;
    if (h >= nh || p >= np) return;
    const __nv_bfloat16* s = src + ((size_t)h * (size_t)np + (size_t)p) * (size_t)hd;
    __nv_bfloat16* d = dst + ((size_t)p * (size_t)nh + (size_t)h) * (size_t)hd;
    for (int i = lane; i < hd; i += 32) {
        d[i] = s[i];
    }
}

// grid: (rows, 1), block: 256 — 2-pass exact row softmax over `[rows, cols]` F32 -> BF16 using SFU exp2f
extern "C" __global__ __launch_bounds__(256) void hy4_vit_softmax_f32_to_bf16(
        const float* __restrict__ scores,
        __nv_bfloat16* __restrict__ probs,
        int rows, int cols) {
    HY4_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* sr = scores + (size_t)r * (size_t)cols;
    __nv_bfloat16* pr = probs + (size_t)r * (size_t)cols;

    __shared__ float sw[8];
    float mx = -1e30f;
    for (int c = tid; c < cols; c += 256) {
        mx = fmaxf(mx, sr[c]);
    }
    mx = glm53_warp_max(mx);
    if (lane == 0) sw[warp] = mx;
    __syncthreads();
    float gmx = (tid < 8) ? sw[tid] : -1e30f;
    gmx = glm53_warp_max(gmx);
    if (tid == 0) sw[0] = gmx;
    __syncthreads();
    const float row_max = sw[0];

    constexpr float kLog2e = 1.4426950408889634f;
    float sm = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        sm += glm53_exp2_fast((sr[c] - row_max) * kLog2e);
    }
    sm = hy4_warp_sum(sm);
    if (lane == 0) sw[warp] = sm;
    __syncthreads();
    float gsm = (tid < 8) ? sw[tid] : 0.0f;
    gsm = hy4_warp_sum(gsm);
    if (tid == 0) sw[0] = (gsm > 0.0f) ? (1.0f / gsm) : 0.0f;
    __syncthreads();
    const float inv = sw[0];

    for (int c = tid; c < cols; c += 256) {
        const float p = glm53_exp2_fast((sr[c] - row_max) * kLog2e) * inv;
        pr[c] = __float2bfloat16_rn(p);
    }
}

// 3. ViT exact erf GELU in-place (`0.5 * x * (1 + erf(x / sqrt(2)))`).
// grid: ((N + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_vit_gelu_bf16_inplace(
        __nv_bfloat16* __restrict__ x, int N) {
    HY4_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + hy4_erff(v * 0.7071067811865475f)));
}

// 4. ViT Perceive Merger (`RMSNorm` + `2x2` spatial concat into `[Hm * Wm, 4 * hv]` BF16 for conv GEMM)
//    Note: PyTorch `Conv2d(hv, 4*hv, k=2, s=2)` with weights `[4608, hv, 2, 2]` equals a flat matmul
//    on `reordered [hm * wm, hv * 4]` where for channel `ci`, offsets `(p00, p01, p10, p11)` sit adjacent `[ci*4 + 0..3]`!
// grid: (Hm * Wm, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_vit_perceive_gather_norm_bf16(
        const __nv_bfloat16* __restrict__ tokens, // [gh * gw, hv] BF16
        const __nv_bfloat16* __restrict__ norm_w, // [hv] BF16
        __nv_bfloat16* __restrict__ out_4hv,      // [Hm * Wm, 4 * hv] BF16
        int gh, int gw, int hv, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    const int wm = gw >> 1;
    const int hm = gh >> 1;
    if (m >= hm * wm) return;
    const int rr = m / wm;
    const int cc = m - rr * wm;
    const int tid = threadIdx.x;
    const int p0 = (rr * 2) * gw + (cc * 2);

    const int pts[4] = { p0, p0 + 1, p0 + gw, p0 + gw + 1 };
    __shared__ float s_inv[4];
    __shared__ float sw[8];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const __nv_bfloat16* xr = tokens + (size_t)pts[s] * (size_t)hv;
        float sq = 0.0f;
        for (int d = tid; d < hv; d += 256) {
            const float v = __bfloat162float(xr[d]);
            sq = fmaf(v, v, sq);
        }
        const float ws = hy4_warp_sum(sq);
        if ((tid & 31) == 0) sw[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            s_inv[s] = rsqrtf(tot / (float)hv + eps);
        }
        __syncthreads();
    }

    __nv_bfloat16* dst = out_4hv + (size_t)m * (size_t)(4 * hv);
    for (int ci = tid; ci < hv; ci += 256) {
        const float nw = __bfloat162float(norm_w[ci]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float v = __bfloat162float(tokens[(size_t)pts[s] * (size_t)hv + (size_t)ci]);
            const float nb = __bfloat162float(__float2bfloat16_rn(v * s_inv[s]));
            dst[ci * 4 + s] = __float2bfloat16_rn(nb * nw);
        }
    }
}

// 5. ViT splice `image_newline` at end of every merged row -> `[Hm * (Wm + 1), out_h]` BF16.
// grid: (Hm * (Wm + 1), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_vit_append_newline_bf16(
        const __nv_bfloat16* __restrict__ merged,   // [Hm * Wm, out_h] BF16
        const __nv_bfloat16* __restrict__ newline,  // [out_h] BF16
        __nv_bfloat16* __restrict__ out,            // [Hm * (Wm + 1), out_h] BF16
        int hm, int wm, int out_h) {
    HY4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= hm * (wm + 1)) return;
    const int r = row / (wm + 1);
    const int c = row - r * (wm + 1);
    const int tid = threadIdx.x;
    const __nv_bfloat16* src = (c == wm)
        ? newline
        : (merged + (size_t)(r * wm + c) * (size_t)out_h);
    __nv_bfloat16* dst = out + (size_t)row * (size_t)out_h;
    for (int d = tid; d < out_h; d += 256) dst[d] = src[d];
}

// 6. DFly2 MTP Fusion slot-0 residual add (`slot0[d] += gate[d] * f[d]`, guarded by `anchor_pos_ptr[0] > 0`).
// grid: ((D + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_dfly_mtp_slot0_add_bf16(
        __nv_bfloat16* __restrict__ block_h,  // [block_size, D]
        const __nv_bfloat16* __restrict__ f,  // [D]
        const __nv_bfloat16* __restrict__ gate, // [D]
        const int* __restrict__ anchor_pos_ptr,
        int D) {
    HY4_PDL_ENTRY();
    if (anchor_pos_ptr != nullptr && anchor_pos_ptr[0] <= 0) return;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= D) return;
    const float v = __bfloat162float(block_h[idx])
                  + __bfloat162float(gate[idx]) * __bfloat162float(f[idx]);
    block_h[idx] = __float2bfloat16_rn(v);
}

// 7. DFly2 HiddenCorrection norm + `[hidden_norm(h), embed_norm(e)]` concat (`glm53_mtp_concat_norm_bf16` already
//    does `[arg0, arg1]`, so calling `glm53_mtp_concat_norm_bf16(draft_h, prev_emb, hidden_norm, embed_norm, cat, ...)`
//    writes exact `[h_norm, e_norm]` cleanly! Nothing redundant needed!).

// 8. DFly2 Dual-Source Absorbed MLA Attention with `learnable_sink_param`:
//    Attends each draft slot `j in 0..B` across:
//      1) Shared Target sparse KV (`target_indices [0..target_len)` OR `[0..ctx_len)` when `target_indices == nullptr`),
//      2) Local Draft block KV (`0..=j` if `is_causal`, else `0..B`),
//      initialized with `(m_run = sinks[h], l_run = 1.0f)`.
// grid: (B * nh, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_dfly_mla_attn_sink(
        const float* __restrict__ q_abs,                  // [B, nh, 576] F32
        const uint8_t* __restrict__ tgt_flat_base,
        const unsigned long long* __restrict__ tgt_page_ptrs, // optional target paged KV
        const int* __restrict__ tgt_physical_slots,       // optional [max_kv_logical]
        const int* __restrict__ tgt_sel_indices,          // optional [topk] for anchor-1
        const int* __restrict__ tgt_sel_len_ptr,          // optional [1]
        const int* __restrict__ anchor_pos_ptr,           // optional [1] (number of target context tokens before anchor)
        int anchor_pos_fallback,
        const __nv_bfloat16* __restrict__ blk_kv_bf16,    // [B, 576] BF16 (always BF16 for tiny B<=8 block)
        const float* __restrict__ sinks,                  // [nh] F32
        float* __restrict__ o_lat,                        // [B, nh, 512] F32
        int B, int nh, int page_shift, int tgt_kv_fmt, int is_causal, float scale) {
    HY4_PDL_ENTRY();
    const int jh = blockIdx.x;
    if (jh >= B * nh) return;
    const int j = jh / nh;
    const int h = jh - j * nh;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* qh = q_abs + (size_t)jh * 576u;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float qr = (tid < 64) ? qh[512 + tid] : 0.0f;

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;
    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = (sinks != nullptr) ? (sinks[h] * kLog2e) : -1e30f;
    float l_run = (sinks != nullptr) ? 1.0f : 0.0f;
    __shared__ float sw[8];
    __shared__ float s_dot;

    const int n_ctx = (anchor_pos_ptr != nullptr) ? anchor_pos_ptr[0] : anchor_pos_fallback;
    const int sel_len_val = (tgt_sel_indices != nullptr && tgt_sel_len_ptr != nullptr) ? tgt_sel_len_ptr[0] : 0;
    const bool use_sel = (tgt_sel_indices != nullptr && sel_len_val > 0);
    const int tgt_len = use_sel ? sel_len_val : n_ctx;
    const size_t rbytes = hy4_kv_row_bytes(tgt_kv_fmt);

    for (int k = 0; k < tgt_len; ++k) {
        const int logical_pos = use_sel ? tgt_sel_indices[k] : k;
        if (logical_pos < 0 || logical_pos >= n_ctx) continue;
        const int phys = (tgt_physical_slots != nullptr) ? tgt_physical_slots[logical_pos] : logical_pos;
        const uint8_t* kr = hy4_kv_row_ptr_c(tgt_flat_base, tgt_page_ptrs, page_shift, phys, rbytes);
        const float k0 = hy4_kv_load_dim(kr, tgt_kv_fmt, tid);
        const float k1 = hy4_kv_load_dim(kr, tgt_kv_fmt, tid + 256);
        const float kr_v = (tid < 64) ? hy4_kv_load_dim(kr, tgt_kv_fmt, 512 + tid) : 0.0f;

        const float wp = hy4_warp_sum(fmaf(q0, k0, fmaf(q1, k1, qr * kr_v)));
        if (lane == 0) sw[warp] = wp;
        __syncthreads();
        float dot = (tid < 8) ? sw[tid] : 0.0f;
        dot = hy4_warp_sum(dot);
        if (tid == 0) s_dot = dot * scale_log2;
        __syncthreads();

        const float score = s_dot;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? glm53_exp2_fast(m_run - m_new) : 0.0f;
        const float pw = glm53_exp2_fast(score - m_new);
        acc0 = fmaf(acc0, alpha, pw * k0);
        acc1 = fmaf(acc1, alpha, pw * k1);
        l_run = l_run * alpha + pw;
        m_run = m_new;
    }

    const int b_end = is_causal ? (j + 1) : B;
    for (int s = 0; s < b_end; ++s) {
        const __nv_bfloat16* bk = blk_kv_bf16 + (size_t)s * 576u;
        const float k0 = __bfloat162float(bk[tid]);
        const float k1 = __bfloat162float(bk[tid + 256]);
        const float kr_v = (tid < 64) ? __bfloat162float(bk[512 + tid]) : 0.0f;

        const float wp = hy4_warp_sum(fmaf(q0, k0, fmaf(q1, k1, qr * kr_v)));
        if (lane == 0) sw[warp] = wp;
        __syncthreads();
        float dot = (tid < 8) ? sw[tid] : 0.0f;
        dot = hy4_warp_sum(dot);
        if (tid == 0) s_dot = dot * scale_log2;
        __syncthreads();

        const float score = s_dot;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? glm53_exp2_fast(m_run - m_new) : 0.0f;
        const float pw = glm53_exp2_fast(score - m_new);
        acc0 = fmaf(acc0, alpha, pw * k0);
        acc1 = fmaf(acc1, alpha, pw * k1);
        l_run = l_run * alpha + pw;
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* dst = o_lat + (size_t)jh * 512u;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 8b. Split-K DFly2 Dual-Source Absorbed MLA Attention (base-2 SFU exp2f, feeds `hy4_mla_decode_reduce_sink`):
//     Splits shared target KV `[0..tgt_len)` across `n_splits` CTAs to saturate all 48 SMs on GB10;
//     split `sp == 0` also folds the tiny local draft block `[0..b_end)` (`<= 8` tokens).
// grid: (n_splits, B * nh, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_dfly_mla_attn_splitk(
        const float* __restrict__ q_abs,                  // [B, nh, 576] F32
        const uint8_t* __restrict__ tgt_flat_base,
        const unsigned long long* __restrict__ tgt_page_ptrs,
        const int* __restrict__ tgt_physical_slots,
        const int* __restrict__ tgt_sel_indices,
        const int* __restrict__ tgt_sel_len_ptr,
        const int* __restrict__ anchor_pos_ptr,
        int anchor_pos_fallback,
        const __nv_bfloat16* __restrict__ blk_kv_bf16,    // [B, 576] BF16
        float* __restrict__ part_o,                       // [n_splits, B, nh, 512] F32
        float* __restrict__ part_ml,                      // [n_splits, B, nh, 2] F32 (base-2 m, l)
        int B, int nh, int n_splits, int page_shift, int tgt_kv_fmt, int is_causal, float scale) {
    HY4_PDL_ENTRY();
    const int sp = (int)blockIdx.x;
    const int jh = (int)blockIdx.y;
    if (sp >= n_splits || jh >= B * nh) return;
    const int j = jh / nh;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* qh = q_abs + (size_t)jh * 576u;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float qr = (tid < 64) ? qh[512 + tid] : 0.0f;

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;
    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    __shared__ float sw[8];
    __shared__ float s_dot;

    const int n_ctx = (anchor_pos_ptr != nullptr) ? anchor_pos_ptr[0] : anchor_pos_fallback;
    const int sel_len_val = (tgt_sel_indices != nullptr && tgt_sel_len_ptr != nullptr) ? tgt_sel_len_ptr[0] : 0;
    const bool use_sel = (tgt_sel_indices != nullptr && sel_len_val > 0);
    const int tgt_len = use_sel ? sel_len_val : n_ctx;
    const size_t rbytes = hy4_kv_row_bytes(tgt_kv_fmt);

    const int chunk = (tgt_len + n_splits - 1) / n_splits;
    const int c0 = sp * chunk;
    const int c1 = (c0 + chunk < tgt_len) ? (c0 + chunk) : tgt_len;

    for (int k = c0; k < c1; ++k) {
        const int logical_pos = use_sel ? tgt_sel_indices[k] : k;
        if (logical_pos < 0 || logical_pos >= n_ctx) continue;
        const int phys = (tgt_physical_slots != nullptr) ? tgt_physical_slots[logical_pos] : logical_pos;
        const uint8_t* kr = hy4_kv_row_ptr_c(tgt_flat_base, tgt_page_ptrs, page_shift, phys, rbytes);
        const float k0 = hy4_kv_load_dim(kr, tgt_kv_fmt, tid);
        const float k1 = hy4_kv_load_dim(kr, tgt_kv_fmt, tid + 256);
        const float kr_v = (tid < 64) ? hy4_kv_load_dim(kr, tgt_kv_fmt, 512 + tid) : 0.0f;

        const float wp = hy4_warp_sum(fmaf(q0, k0, fmaf(q1, k1, qr * kr_v)));
        if (lane == 0) sw[warp] = wp;
        __syncthreads();
        float dot = (tid < 8) ? sw[tid] : 0.0f;
        dot = hy4_warp_sum(dot);
        if (tid == 0) s_dot = dot * scale_log2;
        __syncthreads();

        const float score = s_dot;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (l_run > 0.0f) ? glm53_exp2_fast(m_run - m_new) : 0.0f;
        const float pw = glm53_exp2_fast(score - m_new);
        acc0 = fmaf(acc0, alpha, pw * k0);
        acc1 = fmaf(acc1, alpha, pw * k1);
        l_run = l_run * alpha + pw;
        m_run = m_new;
    }

    if (sp == 0) {
        const int b_end = is_causal ? (j + 1) : B;
        for (int s = 0; s < b_end; ++s) {
            const __nv_bfloat16* bk = blk_kv_bf16 + (size_t)s * 576u;
            const float k0 = __bfloat162float(bk[tid]);
            const float k1 = __bfloat162float(bk[tid + 256]);
            const float kr_v = (tid < 64) ? __bfloat162float(bk[512 + tid]) : 0.0f;

            const float wp = hy4_warp_sum(fmaf(q0, k0, fmaf(q1, k1, qr * kr_v)));
            if (lane == 0) sw[warp] = wp;
            __syncthreads();
            float dot = (tid < 8) ? sw[tid] : 0.0f;
            dot = hy4_warp_sum(dot);
            if (tid == 0) s_dot = dot * scale_log2;
            __syncthreads();

            const float score = s_dot;
            const float m_new = fmaxf(m_run, score);
            const float alpha = (l_run > 0.0f) ? glm53_exp2_fast(m_run - m_new) : 0.0f;
            const float pw = glm53_exp2_fast(score - m_new);
            acc0 = fmaf(acc0, alpha, pw * k0);
            acc1 = fmaf(acc1, alpha, pw * k1);
            l_run = l_run * alpha + pw;
            m_run = m_new;
        }
    }

    const size_t base_o = ((size_t)sp * (size_t)B * (size_t)nh + (size_t)jh) * 512u;
    part_o[base_o + (size_t)tid] = acc0;
    part_o[base_o + (size_t)(tid + 256)] = acc1;
    if (tid == 0) {
        const size_t base_ml = ((size_t)sp * (size_t)B * (size_t)nh + (size_t)jh) * 2u;
        part_ml[base_ml + 0u] = m_run;
        part_ml[base_ml + 1u] = l_run;
    }
}
