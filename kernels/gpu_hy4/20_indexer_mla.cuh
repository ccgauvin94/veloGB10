#pragma once
// kernels/gpu_hy4/20_indexer_mla.cuh — Hy4-flash Interleaved 3D mRoPE [12, 10, 10],
// KeyCompressor (FP32) + CompressedIndexer (2048 top-k w/ 0-spill SMEM radix select),
// Paged/Ring Gated MLA KV Prep (BF12 / FP8-E4M3 / NVFP4), Split-K Decode, Tiled Prefill
// w/ `learnable_sink_param`, and Absorbed Q + Gate * O projection.

// -----------------------------------------------------------------------------
// Interleaved 3D mRoPE (`section = [12, 10, 10]`, 32 rotary pairs = 64 rope dims)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void hy4_mrope_cs_j(
        int j, int pt, int ph, int pw,
        int sec_h, int sec_w, float theta,
        float& c_out, float& s_out) {
    // Recomposition pattern: 0,3,6... -> pt; 1,4,7... (< 3*sec_h) -> ph; 2,5,8... (< 3*sec_w) -> pw
    const int d3 = j / 3;
    const int ax = j - d3 * 3;
    int pos = pt;
    if (ax == 1 && j < sec_h * 3) pos = ph;
    else if (ax == 2 && j < sec_w * 3) pos = pw;
    const float inv_freq = powf(theta, -2.0f * (float)j * (1.0f / 64.0f));
    __sincosf((float)pos * inv_freq, &s_out, &c_out);
}

// Lookup physical KV row pointer from EITHER flat ring (`page_ptrs == nullptr`) OR paged VMM `PlanePool`.
__device__ __forceinline__ const uint8_t* hy4_kv_row_ptr_c(
        const uint8_t* flat_base,
        const unsigned long long* page_ptrs,
        int page_shift,
        int slot,
        size_t row_bytes) {
    if (page_ptrs == nullptr) {
        return flat_base + (size_t)slot * row_bytes;
    }
    const int pg = slot >> page_shift;
    const int off = slot & ((1 << page_shift) - 1);
    return reinterpret_cast<const uint8_t*>(page_ptrs[pg]) + (size_t)off * row_bytes;
}

__device__ __forceinline__ uint8_t* hy4_kv_row_ptr_m(
        uint8_t* flat_base,
        unsigned long long* const* page_ptrs,
        int page_shift,
        int slot,
        size_t row_bytes) {
    if (page_ptrs == nullptr) {
        return flat_base + (size_t)slot * row_bytes;
    }
    const int pg = slot >> page_shift;
    const int off = slot & ((1 << page_shift) - 1);
    return reinterpret_cast<uint8_t*>(page_ptrs[pg]) + (size_t)off * row_bytes;
}

// Unpack one pair `(2*j, 2*j+1)` or single dim `d` from `kv_fmt`:
//   0: BF12 (`864 B` = 576 hi8 + 288 nib4)
//   1: FP8-E4M3 (`656 B` = 512 e4m3 [0..512) + 128B bf16 rope [512..640) + f32 scale at 640)
//   2: NVFP4 (`432 B` = 256 e2m1 [0..256) + 32 e4m3 scale [256..288) + f32 gs at 288 + 128B bf16 rope [304..432))
//   3: BF16 (`1152 B` = 576 bf16)
__device__ __forceinline__ float hy4_kv_load_dim(const uint8_t* row, int kv_fmt, int d) {
    if (kv_fmt == 0) {
        const uint8_t hi = row[d];
        const uint8_t pb = row[576 + (d >> 1)];
        const uint8_t nib = (d & 1) ? (pb >> 4) : (pb & 0x0Fu);
        const unsigned short bits = (unsigned short)(((unsigned int)hi << 8) | ((unsigned int)nib << 4));
        return __bfloat162float(__ushort_as_bfloat16(bits));
    } else if (kv_fmt == 1) {
        if (d < 512) {
            const float sc = *reinterpret_cast<const float*>(row + 640);
            const uint8_t raw = row[d];
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw, __NV_E4M3);
            const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            return fv.x * sc;
        } else {
            return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row + 512)[d - 512]);
        }
    } else if (kv_fmt == 2) {
        if (d < 512) {
            const float gs = *reinterpret_cast<const float*>(row + 288);
            const uint8_t sb = row[256 + (d >> 4)];
            const __half2_raw sh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sb, __NV_E4M3);
            const float sf = __half22float2(*reinterpret_cast<const __half2*>(&sh2)).x * gs;
            const uint8_t qb = row[d >> 1];
            const uint8_t code = (d & 1) ? (qb >> 4) : (qb & 0x0Fu);
            const int mag = code & 7;
            float e2 = (mag == 0) ? 0.0f : (mag == 1) ? 0.5f : (mag == 2) ? 1.0f : (mag == 3) ? 1.5f
                     : (mag == 4) ? 2.0f : (mag == 5) ? 3.0f : (mag == 6) ? 4.0f : 6.0f;
            if (code & 8) e2 = -e2;
            return e2 * sf;
        } else {
            return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row + 304)[d - 512]);
        }
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row)[d]);
    }
}

__device__ __forceinline__ size_t hy4_kv_row_bytes(int kv_fmt) {
    return (kv_fmt == 0) ? 864u : (kv_fmt == 1) ? 656u : (kv_fmt == 2) ? 432u : 1152u;
}

// 1. Interleaved tail-64 mRoPE on Q (`q_full [M, nh, 256]`, rotating `[192..256)`).
//    Supports either `pos3_ptr` `[M, 3]` (prefill/vision) OR CUDA-graph scalar `pos_start_ptr[0] + t`.
// grid: (M * nh, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void hy4_mla_rope_q_interleave_bf16(
        __nv_bfloat16* __restrict__ q_full,
        const int* __restrict__ pos3_ptr,       // optional [M, 3]
        const int* __restrict__ pos_start_ptr,  // optional [1]
        int pos_base_fallback,
        int M, int nh, int qk_nope, int sec_h, int sec_w, float theta) {
    HY4_PDL_ENTRY();
    const int mh = blockIdx.x;
    if (mh >= M * nh) return;
    const int j = threadIdx.x; // 0..31
    const int m = mh / nh;
    int pt, ph, pw;
    if (pos3_ptr != nullptr) {
        pt = pos3_ptr[m * 3 + 0];
        ph = pos3_ptr[m * 3 + 1];
        pw = pos3_ptr[m * 3 + 2];
    } else {
        const int p0 = (pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback;
        pt = ph = pw = p0 + m;
    }
    float c, s;
    hy4_mrope_cs_j(j, pt, ph, pw, sec_h, sec_w, theta, c, s);
    __nv_bfloat16* qr = q_full + (size_t)mh * (size_t)(qk_nope + 64) + (size_t)qk_nope;
    const float a = __bfloat162float(qr[2 * j + 0]);
    const float b = __bfloat162float(qr[2 * j + 1]);
    qr[2 * j + 0] = __float2bfloat16_rn(a * c - b * s);
    qr[2 * j + 1] = __float2bfloat16_rn(b * c + a * s);
}

// 2. Absorbed Q prep: q_full [M, nh, 256] BF16 -> q_abs [M, nh, 576] F32 (`[q_nope @ w_uk, q_rope]`).
//    Vectorized `uint4` (16B) loads over `w_uk` cached across 4-row M tiles (`0` local spills).
// grid: (nh * 2, (M + 3) / 4), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_mla_absorb_q_bf16(
        const __nv_bfloat16* __restrict__ q_full, // [M, nh, 256]
        const __nv_bfloat16* __restrict__ w_uk,   // [nh, 192, 512]
        float* __restrict__ q_abs,                // [M, nh, 576] F32
        int M, int nh) {
    HY4_PDL_ENTRY();
    const int h = (int)blockIdx.x >> 1;
    const int tile = (int)blockIdx.x & 1;
    const int m0 = (int)blockIdx.y * 4;
    if (h >= nh || m0 >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mrem = (M - m0 < 4) ? (M - m0) : 4;

    __shared__ float q_sh[4][192];
    __shared__ float s_red[4][256];

    for (int i = tid; i < mrem * 192; i += 128) {
        const int tm = i / 192;
        const int d = i - tm * 192;
        q_sh[tm][d] = __bfloat162float(
            q_full[((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * 256u + (size_t)d]);
    }
    if (tile == 0 && tid < 64) {
        for (int tm = 0; tm < mrem; ++tm) {
            const float rv = __bfloat162float(
                q_full[((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * 256u + (size_t)(192 + tid)]);
            q_abs[((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * 576u + (size_t)(512 + tid)] = rv;
        }
    }
    __syncthreads();

    float acc[4][8];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[tm][j] = 0.0f;
    }

    const __nv_bfloat16* w_base = w_uk + (size_t)h * 192u * 512u + (size_t)(tile * 256 + lane * 8);
    for (int d = warp; d < 192; d += 4) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_base + (size_t)d * 512u));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float fw[8];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[u]));
            fw[u * 2 + 0] = f.x;
            fw[u * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            if (tm < mrem) {
                const float qv = q_sh[tm][d];
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[tm][j] = fmaf(qv, fw[j], acc[tm][j]);
            }
        }
    }

    for (int tm = 0; tm < mrem; ++tm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp][lane * 8 + j] = acc[tm][j];
        }
        __syncthreads();
        const int col0 = tid;
        const int col1 = tid + 128;
        const float s0 = s_red[0][col0] + s_red[1][col0] + s_red[2][col0] + s_red[3][col0];
        const float s1 = s_red[0][col1] + s_red[1][col1] + s_red[2][col1] + s_red[3][col1];
        float* dst = q_abs + ((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * 576u + (size_t)(tile * 256);
        dst[col0] = s0;
        dst[col1] = s1;
        __syncthreads();
    }
}

// 3. Fused KV Prep + Interleaved mRoPE + Quantized Paged/Ring Store (`BF12 | FP8 | NVFP4 | BF16`):
//    `slot` resolution:
//      - When `slots_ptr != nullptr`: `slot = slots_ptr[m]` (e.g., Sparse `PlanePool` slot indices)
//      - Else when `ring_cap > 0`: `slot = (pos_start + m) % ring_cap` (SWA rolling ring!)
//      - Else: `slot = pos_start + m` (dense flat target/draft KV!)
// grid: (M, 1), block: 512
__device__ __forceinline__ void hy4_mla_prep_kv_store_row(
        const __nv_bfloat16* __restrict__ row,
        const __nv_bfloat16* __restrict__ kv_a_norm,
        uint8_t* __restrict__ dst,
        int pt, int ph, int pw,
        int kv_fmt, int sec_h, int sec_w, float theta, float eps) {
    const int tid = threadIdx.x; // 0..511
    const float cv = __bfloat162float(row[tid]);
    __shared__ float s_w[16];
    __shared__ float s_lat[512];
    __shared__ __nv_bfloat16 s_rope[64];

    const float ws = hy4_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = hy4_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / 512.0f + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv));
    s_lat[tid] = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid])));

    if (tid < 32) {
        float c, s;
        hy4_mrope_cs_j(tid, pt, ph, pw, sec_h, sec_w, theta, c, s);
        const float k1 = __bfloat162float(row[512 + 2 * tid + 0]);
        const float k2 = __bfloat162float(row[512 + 2 * tid + 1]);
        s_rope[2 * tid + 0] = __float2bfloat16_rn(k1 * c - k2 * s);
        s_rope[2 * tid + 1] = __float2bfloat16_rn(k2 * c + k1 * s);
    }
    __syncthreads();

    if (kv_fmt == 0) {
        unsigned short bits = (tid < 512)
            ? __bfloat16_as_ushort(__float2bfloat16_rn(s_lat[tid]))
            : 0;
        dst[tid] = (uint8_t)(bits >> 8);
        if (tid < 64) {
            const unsigned short rb = __bfloat16_as_ushort(s_rope[tid]);
            dst[512 + tid] = (uint8_t)(rb >> 8);
        }
        __syncthreads();
        if (tid < 288) {
            const unsigned short b0 = (2 * tid < 512)
                ? __bfloat16_as_ushort(__float2bfloat16_rn(s_lat[2 * tid]))
                : __bfloat16_as_ushort(s_rope[2 * tid - 512]);
            const unsigned short b1 = (2 * tid + 1 < 512)
                ? __bfloat16_as_ushort(__float2bfloat16_rn(s_lat[2 * tid + 1]))
                : __bfloat16_as_ushort(s_rope[2 * tid + 1 - 512]);
            dst[576 + tid] = (uint8_t)(((b0 >> 4) & 0x0Fu) | ((b1) & 0xF0u));
        }
    } else if (kv_fmt == 1) {
        float am = hy4_warp_max(fabsf(s_lat[tid]));
        if ((tid & 31) == 0) s_w[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) m_all = fmaxf(m_all, s_w[w]);
            const float sc = fmaxf(m_all, 1e-12f) / 448.0f;
            s_w[0] = sc;
            s_w[1] = 1.0f / sc;
            *reinterpret_cast<float*>(dst + 640) = sc;
        }
        __syncthreads();
        const __nv_fp8x2_storage_t q = __nv_cvt_float2_to_fp8x2(
            make_float2(s_lat[tid] * s_w[1], 0.0f), __NV_SATFINITE, __NV_E4M3);
        dst[tid] = (uint8_t)q;
        if (tid < 64) {
            reinterpret_cast<__nv_bfloat16*>(dst + 512)[tid] = s_rope[tid];
        }
    } else if (kv_fmt == 2) {
        float am = hy4_warp_max(fabsf(s_lat[tid]));
        if ((tid & 31) == 0) s_w[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) m_all = fmaxf(m_all, s_w[w]);
            const float gs = fmaxf(m_all, 1e-12f) / (6.0f * 448.0f);
            s_w[0] = gs;
            s_w[1] = 1.0f / gs;
            *reinterpret_cast<float*>(dst + 288) = gs;
        }
        __syncthreads();
        const float v = s_lat[tid];
        float bmax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
        }
        const float sf_target = fmaxf(bmax * s_w[1] / 6.0f, 1e-12f);
        const __nv_fp8x2_storage_t s_e4 = __nv_cvt_float2_to_fp8x2(
            make_float2(sf_target, 0.0f), __NV_SATFINITE, __NV_E4M3);
        const __half2_raw sh2 = __nv_cvt_fp8x2_to_halfraw2(s_e4, __NV_E4M3);
        const float sf_q = __half22float2(*reinterpret_cast<const __half2*>(&sh2)).x * s_w[0];
        const float scaled = (sf_q > 1e-30f) ? (v / sf_q) : 0.0f;
        const float peer = __shfl_xor_sync(0xFFFFFFFFu, scaled, 1);
        if ((tid & 15) == 0) dst[256 + (tid >> 4)] = (uint8_t)s_e4;
        if ((tid & 1) == 0) {
            uint32_t q32 = 0u;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                : "=r"(q32) : "f"(scaled), "f"(peer));
            dst[tid >> 1] = (uint8_t)(q32 & 0xFFu);
        }
        if (tid < 64) {
            reinterpret_cast<__nv_bfloat16*>(dst + 304)[tid] = s_rope[tid];
        }
    } else {
        __nv_bfloat16* bd = reinterpret_cast<__nv_bfloat16*>(dst);
        bd[tid] = __float2bfloat16_rn(s_lat[tid]);
        if (tid < 64) bd[512 + tid] = s_rope[tid];
    }
}

extern "C" __global__ __launch_bounds__(512) void hy4_mla_prep_kv_interleave(
        const __nv_bfloat16* __restrict__ kv_raw,    // [M, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm, // [512]
        uint8_t* __restrict__ flat_base,             // optional if page_ptrs == nullptr
        unsigned long long* const* __restrict__ page_ptrs, // optional VMM slab pointer table
        const int* __restrict__ slots_ptr,           // optional [M] target slot
        const int* __restrict__ pos3_ptr,            // optional [M, 3]
        const int* __restrict__ pos_start_ptr,       // optional [1] CUDA-graph start pos
        int pos_base_fallback,
        int M, int page_shift, int ring_cap, int kv_fmt,
        int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    const int p0 = (pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback;
    int pt, ph, pw;
    if (pos3_ptr != nullptr) {
        pt = pos3_ptr[m * 3 + 0];
        ph = pos3_ptr[m * 3 + 1];
        pw = pos3_ptr[m * 3 + 2];
    } else {
        pt = ph = pw = p0 + m;
    }
    const int slot = (slots_ptr != nullptr)
        ? slots_ptr[m]
        : ((ring_cap > 0) ? ((p0 + m) % ring_cap) : (p0 + m));
    uint8_t* dst = hy4_kv_row_ptr_m(flat_base, page_ptrs, page_shift, slot, hy4_kv_row_bytes(kv_fmt));
    hy4_mla_prep_kv_store_row(kv_raw + (size_t)m * 576u, kv_a_norm, dst, pt, ph, pw, kv_fmt, sec_h, sec_w, theta, eps);
}

// 3b. Multi-slot batched KV Prep (`B` independent decode slots, 100% CUDA-Graph safe via indirect `row_kv_ptrs`).
// grid: (B, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void hy4_mla_prep_kv_interleave_batch(
        const __nv_bfloat16* __restrict__ kv_raw,          // [B, 576]
        const __nv_bfloat16* __restrict__ kv_a_norm,       // [512]
        const unsigned long long* __restrict__ row_kv_ptrs,// [B] per-slot layer KV VA
        const int* __restrict__ row_pos_ptr,               // [B] per-slot logical pos
        int B, int ring_cap, int kv_fmt,
        int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= B) return;
    const int p = row_pos_ptr[m];
    const int slot = (ring_cap > 0) ? (p % ring_cap) : p;
    uint8_t* base = reinterpret_cast<uint8_t*>(row_kv_ptrs[m]);
    uint8_t* dst = base + (size_t)slot * hy4_kv_row_bytes(kv_fmt);
    hy4_mla_prep_kv_store_row(kv_raw + (size_t)m * 576u, kv_a_norm, dst, p, p, p, kv_fmt, sec_h, sec_w, theta, eps);
}

// -----------------------------------------------------------------------------
// Compressed Indexer (`HYV4FlashKeyCompressor` FP32 + `HYV4FlashCompressedIndexer`)
// -----------------------------------------------------------------------------

// 4a. Prep Indexer Q & Token Key:
//     - RMSNorm `tok_k_raw [M, 128]` with `tok_k_norm [128]` -> store BF16 in `tok_k_buf [pos_start + m, 128]`
//       (plus save `pos3` into `tok_pos3 [pos_start + m, 3]`!)
//     - Interleaved mRoPE on trailing `[64..128)` of `q_idx [M, H_idx, 128]`.
// grid: (M, H_idx + 1), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_idx_prep_q_tok_bf16(
        __nv_bfloat16* __restrict__ q_idx,         // [M, H_idx, 128] BF16 (rotated in place!)
        const __nv_bfloat16* __restrict__ tk_raw,  // [M, 128] BF16
        const __nv_bfloat16* __restrict__ tk_norm, // [128] BF16
        float* __restrict__ tok_k_buf,             // [max_seq, 128] F32 (staging for kpool=4!)
        int* __restrict__ tok_pos3,                // [max_seq, 3] I32
        const int* __restrict__ pos3_ptr,          // optional [M, 3]
        const int* __restrict__ pos_start_ptr,     // optional [1]
        int pos_base_fallback,
        int M, int H_idx, int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    const int slot_b = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int p0 = (pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback;
    int pt, ph, pw;
    if (pos3_ptr != nullptr) {
        pt = pos3_ptr[m * 3 + 0];
        ph = pos3_ptr[m * 3 + 1];
        pw = pos3_ptr[m * 3 + 2];
    } else {
        pt = ph = pw = p0 + m;
    }

    if (slot_b == H_idx) {
        const float v = __bfloat162float(tk_raw[(size_t)m * 128u + (size_t)tid]);
        __shared__ float sw[4];
        const float ws = hy4_warp_sum(v * v);
        if ((tid & 31) == 0) sw[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / 128.0f + eps);
            tok_pos3[(size_t)(p0 + m) * 3u + 0u] = pt;
            tok_pos3[(size_t)(p0 + m) * 3u + 1u] = ph;
            tok_pos3[(size_t)(p0 + m) * 3u + 2u] = pw;
        }
        __syncthreads();
        const float n_bf = __bfloat162float(__float2bfloat16_rn(v * sw[0]));
        const float y = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(tk_norm[tid])));
        tok_k_buf[(size_t)(p0 + m) * 128u + (size_t)tid] = y;
    } else {
        // Rotate trailing `[64..128)` of `q_idx[m, slot_b]`
        if (tid < 32) {
            float c, s;
            hy4_mrope_cs_j(tid, pt, ph, pw, sec_h, sec_w, theta, c, s);
            __nv_bfloat16* qr = q_idx + ((size_t)m * (size_t)H_idx + (size_t)slot_b) * 128u + 64u;
            const float a = __bfloat162float(qr[2 * tid + 0]);
            const float b = __bfloat162float(qr[2 * tid + 1]);
            qr[2 * tid + 0] = __float2bfloat16_rn(a * c - b * s);
            qr[2 * tid + 1] = __float2bfloat16_rn(b * c + a * s);
        }
    }
}

// 4a-batch. Multi-slot batched Indexer Q & Token Key prep (`B` independent decode slots).
// grid: (B, H_idx + 1), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_idx_prep_q_tok_batch_bf16(
        __nv_bfloat16* __restrict__ q_idx,                  // [B, H_idx, 128]
        const __nv_bfloat16* __restrict__ tk_raw,           // [B, 128]
        const __nv_bfloat16* __restrict__ tk_norm,          // [128]
        const unsigned long long* __restrict__ row_tok_k,   // [B] float* per slot
        const unsigned long long* __restrict__ row_tok_pos3,// [B] int* per slot
        const int* __restrict__ row_pos_ptr,                // [B]
        int B, int H_idx, int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    const int slot_b = blockIdx.y;
    if (m >= B) return;
    const int tid = threadIdx.x;
    const int p = row_pos_ptr[m];
    if (slot_b == H_idx) {
        const float v = __bfloat162float(tk_raw[(size_t)m * 128u + (size_t)tid]);
        __shared__ float sw[4];
        const float ws = hy4_warp_sum(v * v);
        if ((tid & 31) == 0) sw[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / 128.0f + eps);
            int* tok_pos3 = reinterpret_cast<int*>(row_tok_pos3[m]);
            tok_pos3[(size_t)p * 3u + 0u] = p;
            tok_pos3[(size_t)p * 3u + 1u] = p;
            tok_pos3[(size_t)p * 3u + 2u] = p;
        }
        __syncthreads();
        const float n_bf = __bfloat162float(__float2bfloat16_rn(v * sw[0]));
        const float y = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(tk_norm[tid])));
        float* tok_k_buf = reinterpret_cast<float*>(row_tok_k[m]);
        tok_k_buf[(size_t)p * 128u + (size_t)tid] = y;
    } else {
        if (tid < 32) {
            float c, s;
            hy4_mrope_cs_j(tid, p, p, p, sec_h, sec_w, theta, c, s);
            __nv_bfloat16* qr = q_idx + ((size_t)m * (size_t)H_idx + (size_t)slot_b) * 128u + 64u;
            const float a = __bfloat162float(qr[2 * tid + 0]);
            const float b = __bfloat162float(qr[2 * tid + 1]);
            qr[2 * tid + 0] = __float2bfloat16_rn(a * c - b * s);
            qr[2 * tid + 1] = __float2bfloat16_rn(b * c + a * s);
        }
    }
}

__device__ __forceinline__ void hy4_idx_compress_one_group_f32(
        const float* __restrict__ tok_k_buf,
        const int* __restrict__ tok_pos3,
        const float* __restrict__ val_proj_w,
        const float* __restrict__ gate_proj_w,
        const float* __restrict__ ape_bias,
        const float* __restrict__ key_norm_w,
        __nv_bfloat16* __restrict__ out_group_k,
        int g, int sec_h, int sec_w, float theta, float eps) {
    const int tid = threadIdx.x;
    __shared__ float s_x[4][128];
    __shared__ float s_out[128];
    __shared__ float sw[4];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        s_x[s][tid] = tok_k_buf[(size_t)(g * 4 + s) * 128u + (size_t)tid];
    }
    __syncthreads();

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0f = ape_bias[0 * 128 + tid];
    float g1f = ape_bias[1 * 128 + tid];
    float g2f = ape_bias[2 * 128 + tid];
    float g3f = ape_bias[3 * 128 + tid];
    const float* vr = val_proj_w + (size_t)tid * 128u;
    const float* gr = gate_proj_w + (size_t)tid * 128u;
    for (int k = 0; k < 128; ++k) {
        const float wv = __ldg(&vr[k]);
        const float wg = __ldg(&gr[k]);
        v0 = fmaf(s_x[0][k], wv, v0); g0f = fmaf(s_x[0][k], wg, g0f);
        v1 = fmaf(s_x[1][k], wv, v1); g1f = fmaf(s_x[1][k], wg, g1f);
        v2 = fmaf(s_x[2][k], wv, v2); g2f = fmaf(s_x[2][k], wg, g2f);
        v3 = fmaf(s_x[3][k], wv, v3); g3f = fmaf(s_x[3][k], wg, g3f);
    }
    const float mx = fmaxf(fmaxf(g0f, g1f), fmaxf(g2f, g3f));
    const float e0 = expf(g0f - mx), e1 = expf(g1f - mx), e2 = expf(g2f - mx), e3 = expf(g3f - mx);
    const float inv_d = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_d;

    const float ws = hy4_warp_sum(pooled * pooled);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / 128.0f + eps);
    __syncthreads();

    const float normed_bf = __bfloat162float(__float2bfloat16_rn(pooled * sw[0] * __ldg(&key_norm_w[tid])));
    s_out[tid] = normed_bf;
    __syncthreads();

    if (tid < 32) {
        const int pt = tok_pos3[(size_t)(g * 4) * 3u + 0u];
        const int ph = tok_pos3[(size_t)(g * 4) * 3u + 1u];
        const int pw = tok_pos3[(size_t)(g * 4) * 3u + 2u];
        float c, s;
        hy4_mrope_cs_j(tid, pt, ph, pw, sec_h, sec_w, theta, c, s);
        const float a = s_out[64 + 2 * tid + 0];
        const float b = s_out[64 + 2 * tid + 1];
        out_group_k[(size_t)g * 128u + (size_t)(64 + 2 * tid + 0)] = __float2bfloat16_rn(a * c - b * s);
        out_group_k[(size_t)g * 128u + (size_t)(64 + 2 * tid + 1)] = __float2bfloat16_rn(b * c + a * s);
    }
    if (tid < 64) {
        out_group_k[(size_t)g * 128u + (size_t)tid] = __float2bfloat16_rn(s_out[tid]);
    }
}

// 4b. FP32 KeyCompressor for complete `kpool = 4` groups `g in [g0, g1)`. Zero `.local` spills!
// grid: (n_groups, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_idx_compress_kpool_f32(
        const float* __restrict__ tok_k_buf,      // [max_seq, 128] F32
        const int* __restrict__ tok_pos3,         // [max_seq, 3] I32
        const float* __restrict__ val_proj_w,     // [128, 128] F32
        const float* __restrict__ gate_proj_w,    // [128, 128] F32
        const float* __restrict__ ape_bias,       // [4, 128] F32
        const float* __restrict__ key_norm_w,     // [128] F32
        __nv_bfloat16* __restrict__ out_group_k,  // [max_groups, 128] BF16
        const int* __restrict__ pos_start_ptr,    // optional [1] CUDA-graph start pos
        int m_step,                               // step width (>0 when pos_start_ptr != nullptr)
        int kpool,
        int g0, int n_groups, int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int gi = blockIdx.x;
    int g;
    if (pos_start_ptr != nullptr && m_step > 0) {
        const int p0 = pos_start_ptr[0];
        g = (p0 / kpool) + gi;
        if ((g + 1) * kpool > p0 + m_step) return;
    } else {
        if (gi >= n_groups) return;
        g = g0 + gi;
    }
    hy4_idx_compress_one_group_f32(
        tok_k_buf, tok_pos3, val_proj_w, gate_proj_w, ape_bias, key_norm_w,
        out_group_k, g, sec_h, sec_w, theta, eps);
}

// 4b-batch. Multi-slot batched KeyCompressor (compresses group `p/kpool` whenever `(p+1)%kpool == 0`).
// grid: (B, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_idx_compress_kpool_batch_f32(
        const unsigned long long* __restrict__ row_tok_k,
        const unsigned long long* __restrict__ row_tok_pos3,
        const float* __restrict__ val_proj_w,
        const float* __restrict__ gate_proj_w,
        const float* __restrict__ ape_bias,
        const float* __restrict__ key_norm_w,
        const unsigned long long* __restrict__ row_group_k,
        const int* __restrict__ row_pos_ptr,
        int B, int kpool, int sec_h, int sec_w, float theta, float eps) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= B) return;
    const int p = row_pos_ptr[m];
    if (((p + 1) % kpool) != 0) return;
    const int g = p / kpool;
    hy4_idx_compress_one_group_f32(
        reinterpret_cast<const float*>(row_tok_k[m]),
        reinterpret_cast<const int*>(row_tok_pos3[m]),
        val_proj_w, gate_proj_w, ape_bias, key_norm_w,
        reinterpret_cast<__nv_bfloat16*>(row_group_k[m]),
        g, sec_h, sec_w, theta, eps);
}

// 4c. Score compressed groups in parallel:
//     `scores[m, g] = sum_{h=0..H_idx-1} hw[m, h] * scale * max(0, dot(q_idx[m, h], group_k[g]))`
//     for `g < own_group(m)`, else `-1e30f`.
// grid: ((max_groups + 31) / 32, M), block: 128 (4 warps x 8 groups/warp or 1 group/thread with SMEM Q)
extern "C" __global__ __launch_bounds__(128) void hy4_idx_score_groups_bf16(
        const __nv_bfloat16* __restrict__ q_idx,     // [M, H_idx, 128]
        const __nv_bfloat16* __restrict__ head_w,    // [M, H_idx]
        const __nv_bfloat16* __restrict__ group_k,   // [G_tot, 128]
        float* __restrict__ out_scores,              // [M, G_stride] F32
        const int* __restrict__ q_pos_ptr,           // optional [M] (exact token pos; nullptr -> pos0 + m)
        const int* __restrict__ pos_start_ptr,       // optional [1]
        int pos_base_fallback,
        int M, int H_idx, int G_tot, int G_stride, float head_scale) {
    HY4_PDL_ENTRY();
    const int m = (int)blockIdx.y;
    const int g_base = (int)blockIdx.x * 32;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos = (q_pos_ptr != nullptr)
        ? q_pos_ptr[m]
        : (((pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback) + m);
    const int own_g = q_pos >> 2; // kpool=4

    __shared__ __nv_bfloat16 s_q[16][128]; // max H_idx=16 -> 4 KiB
    __shared__ float s_hw[16];
    for (int i = tid; i < H_idx * 128; i += 128) {
        s_q[0][i] = q_idx[(size_t)m * (size_t)(H_idx * 128) + (size_t)i];
    }
    if (tid < H_idx) {
        s_hw[tid] = __bfloat162float(head_w[(size_t)m * (size_t)H_idx + (size_t)tid]) * head_scale;
    }
    __syncthreads();

    // 4 warps handle 32 groups (`g_base + 0..31`) in 8 passes of 4 groups/pass!
    for (int pass = 0; pass < 8; ++pass) {
        const int g = g_base + pass * 4 + warp;
        if (g >= G_tot || g >= own_g) {
            if (g < G_stride && lane == 0) {
                out_scores[(size_t)m * (size_t)G_stride + (size_t)g] = -1e30f;
            }
            continue;
        }
        // Warp loads group_k[g] coalesced into SMEM (Wait: wait per warp!)
        // Wait — 1 warp has 32 threads, dim=128 -> 4 dims/thread in registers directly! NO SMEM needed!
        const __nv_bfloat16* kr = group_k + (size_t)g * 128u;
        const float k0 = __bfloat162float(__ldg(&kr[lane + 0]));
        const float k1 = __bfloat162float(__ldg(&kr[lane + 32]));
        const float k2 = __bfloat162float(__ldg(&kr[lane + 64]));
        const float k3 = __bfloat162float(__ldg(&kr[lane + 96]));
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const float d0 = __bfloat162float(s_q[h][lane + 0]) * k0;
            const float d1 = __bfloat162float(s_q[h][lane + 32]) * k1;
            const float d2 = __bfloat162float(s_q[h][lane + 64]) * k2;
            const float d3 = __bfloat162float(s_q[h][lane + 96]) * k3;
            const float dot = hy4_warp_sum((d0 + d1) + (d2 + d3));
            if (dot > 0.0f) {
                total = fmaf(s_hw[h], dot, total);
            }
        }
        if (lane == 0) {
            out_scores[(size_t)m * (size_t)G_stride + (size_t)g] = total;
        }
    }
}

// 4c-batch. Multi-slot batched group scoring (`row_group_k[m]` per slot, `row_pos_ptr[m]` per slot).
// grid: (g_blocks, B), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_idx_score_groups_batch_bf16(
        const __nv_bfloat16* __restrict__ q_idx,
        const __nv_bfloat16* __restrict__ head_w,
        const unsigned long long* __restrict__ row_group_k,
        float* __restrict__ out_scores,
        const int* __restrict__ row_pos_ptr,
        int B, int H_idx, int G_tot, int G_stride, float head_scale) {
    HY4_PDL_ENTRY();
    const int m = (int)blockIdx.y;
    const int g_base = (int)blockIdx.x * 32;
    if (m >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos = row_pos_ptr[m];
    const int own_g = q_pos >> 2;
    const __nv_bfloat16* group_k = reinterpret_cast<const __nv_bfloat16*>(row_group_k[m]);

    __shared__ __nv_bfloat16 s_q[16][128];
    __shared__ float s_hw[16];
    for (int i = tid; i < H_idx * 128; i += 128) {
        s_q[0][i] = q_idx[(size_t)m * (size_t)(H_idx * 128) + (size_t)i];
    }
    if (tid < H_idx) {
        s_hw[tid] = __bfloat162float(head_w[(size_t)m * (size_t)H_idx + (size_t)tid]) * head_scale;
    }
    __syncthreads();

    for (int pass = 0; pass < 8; ++pass) {
        const int g = g_base + pass * 4 + warp;
        if (g >= G_tot || g >= own_g) {
            if (g < G_stride && lane == 0) {
                out_scores[(size_t)m * (size_t)G_stride + (size_t)g] = -1e30f;
            }
            continue;
        }
        const __nv_bfloat16* kr = group_k + (size_t)g * 128u;
        const float k0 = __bfloat162float(__ldg(&kr[lane + 0]));
        const float k1 = __bfloat162float(__ldg(&kr[lane + 32]));
        const float k2 = __bfloat162float(__ldg(&kr[lane + 64]));
        const float k3 = __bfloat162float(__ldg(&kr[lane + 96]));
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const float d0 = __bfloat162float(s_q[h][lane + 0]) * k0;
            const float d1 = __bfloat162float(s_q[h][lane + 32]) * k1;
            const float d2 = __bfloat162float(s_q[h][lane + 64]) * k2;
            const float d3 = __bfloat162float(s_q[h][lane + 96]) * k3;
            const float dot = hy4_warp_sum((d0 + d1) + (d2 + d3));
            if (dot > 0.0f) {
                total = fmaf(s_hw[h], dot, total);
            }
        }
        if (lane == 0) {
            out_scores[(size_t)m * (size_t)G_stride + (size_t)g] = total;
        }
    }
}

__device__ __forceinline__ uint32_t hy4_float_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 4d. Zero-Spill SMEM Radix Top-511 Group Selector + Causal Token Expander:
//     For row `m`: selects top `prior_budget_g = (topk - 4) / 4 = 511` groups from `[0, own_g)`
//     (in exact time O(own_g)), expands `{4g, 4g+1, 4g+2, 4g+3}` + appends `[4*own_g ..= q_pos]`,
//     writing `out_idx [M, topk]` and `out_len [M]`. Zero `.local` spills!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_idx_select_topk_groups(
        const float* __restrict__ scores,         // [M, G_stride]
        int* __restrict__ out_idx,                // [M, topk]
        int* __restrict__ out_len,                // [M]
        const int* __restrict__ q_pos_ptr,
        const int* __restrict__ pos_start_ptr,
        int pos_base_fallback,
        int M, int G_stride, int topk) {
    HY4_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = (q_pos_ptr != nullptr)
        ? q_pos_ptr[m]
        : (((pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback) + m);
    const int own_g = q_pos >> 2;
    const int prior_budget_g = (topk - 4) >> 2; // 511
    int* dst = out_idx + (size_t)m * (size_t)topk;

    // Fast path when ctx fits entirely inside `topk`: emit all [0..=q_pos] sequentially!
    if (own_g <= prior_budget_g) {
        const int len = q_pos + 1;
        for (int i = tid; i < len; i += 256) dst[i] = i;
        for (int i = len + tid; i < topk; i += 256) dst[i] = -1;
        if (tid == 0) out_len[m] = len;
        return;
    }

    const float* sc = scores + (size_t)m * (size_t)G_stride;
    // Two-pass 11-bit MSB histogram on order-preserving uint32 float bits -> finds exact threshold in SMEM!
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_thr_ord;
    __shared__ int s_out_cnt;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < own_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        atomicAdd(&s_hist[ord >> 21], 1u);
    }
    __syncthreads();

    __shared__ int s_b1;
    __shared__ int s_rem1;
    if (tid == 0) {
        int acc = 0;
        int b1 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (acc + c >= prior_budget_g) {
                b1 = b;
                break;
            }
            acc += c;
        }
        s_b1 = b1;
        s_rem1 = prior_budget_g - acc;
    }
    __syncthreads();

    // Pass 2 over bits [10..21) inside bucket `s_b1`
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t b1_hi = (uint32_t)s_b1;
    for (int g = tid; g < own_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        if ((ord >> 21) == b1_hi) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int b2 = 0;
        const int need = s_rem1;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (acc + c >= need) { b2 = b; break; }
            acc += c;
        }
        s_thr_ord = (b1_hi << 21) | ((uint32_t)b2 << 10);
        s_out_cnt = 0;
    }
    __syncthreads();

    const uint32_t thr_strict = (b1_hi << 21) | (((s_thr_ord >> 10) & 0x7FFu) << 10) | 0x3FFu;
    // Collect strictly > thr_strict first, then tie-break equal bucket up to `prior_budget_g`
    for (int g = tid; g < own_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        if (ord > thr_strict) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < prior_budget_g) {
                const int b4 = slot * 4;
                dst[b4 + 0] = g * 4 + 0;
                dst[b4 + 1] = g * 4 + 1;
                dst[b4 + 2] = g * 4 + 2;
                dst[b4 + 3] = g * 4 + 3;
            }
        }
    }
    __syncthreads();

    if (s_out_cnt < prior_budget_g) {
        const uint32_t hi22 = s_thr_ord >> 10;
        for (int g = tid; g < own_g; g += 256) {
            const uint32_t ord = hy4_float_to_ord(sc[g]);
            if ((ord >> 10) == hi22) {
                const int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < prior_budget_g) {
                    const int b4 = slot * 4;
                    dst[b4 + 0] = g * 4 + 0;
                    dst[b4 + 1] = g * 4 + 1;
                    dst[b4 + 2] = g * 4 + 2;
                    dst[b4 + 3] = g * 4 + 3;
                }
            }
        }
        __syncthreads();
    }

    const int n_prior = (s_out_cnt < prior_budget_g ? s_out_cnt : prior_budget_g) * 4;
    const int own_cnt = q_pos - own_g * 4 + 1;
    if (tid < own_cnt) {
        dst[n_prior + tid] = own_g * 4 + tid;
    }
    const int tot = n_prior + own_cnt;
    for (int i = tot + tid; i < topk; i += 256) {
        dst[i] = -1;
    }
    if (tid == 0) out_len[m] = tot;
}

// 4e. Zero-Spill Tree-Verify Top-K Group Selector (`M <= 8`, DWarp Pivot-Tree):
//     Selects top `(topk - 12) / 4 = 509` committed groups from `[0, base_pos / 4)` + committed tail
//     `[4 * base_g .. base_pos)` (`<= 3` tokens) + ONLY ancestor tree slots `base_pos + s` where
//     `(tree_anc_masks[m] >> s) & 1u != 0` (`<= M` tokens). Guarantees exact causal tree visibility up to 1M ctx!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_idx_select_topk_tree(
        const float* __restrict__ scores,         // [M, G_stride]
        int* __restrict__ out_idx,                // [M, topk]
        int* __restrict__ out_len,                // [M]
        const unsigned* __restrict__ tree_anc_masks, // [M]
        const int* __restrict__ pos_start_ptr,    // [1] base_pos
        int pos_base_fallback,
        int M, int G_stride, int topk) {
    HY4_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int base_pos = (pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback;
    const int base_g = base_pos >> 2;
    const unsigned anc = tree_anc_masks[m];
    const int tail_cnt = base_pos - (base_g << 2);
    const int anc_cnt = __popc(anc & ((1u << M) - 1u));
    const int recent_cnt = tail_cnt + anc_cnt;
    const int prior_budget_g = (topk > recent_cnt) ? ((topk - recent_cnt) >> 2) : 0;
    int* dst = out_idx + (size_t)m * (size_t)topk;

    if (base_g <= prior_budget_g) {
        for (int i = tid; i < base_pos; i += 256) dst[i] = i;
        __shared__ int s_tot;
        if (tid == 0) {
            int n = base_pos;
            for (int s = 0; s < M && n < topk; ++s) {
                if ((anc >> s) & 1u) {
                    dst[n++] = base_pos + s;
                }
            }
            s_tot = n;
        }
        __syncthreads();
        const int tot = s_tot;
        for (int i = tot + tid; i < topk; i += 256) dst[i] = -1;
        if (tid == 0) out_len[m] = tot;
        return;
    }

    const float* sc = scores + (size_t)m * (size_t)G_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_thr_ord;
    __shared__ int s_out_cnt;
    __shared__ int s_b1;
    __shared__ int s_rem1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < base_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        atomicAdd(&s_hist[ord >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, b1 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (acc + c >= prior_budget_g) { b1 = b; break; }
            acc += c;
        }
        s_b1 = b1;
        s_rem1 = prior_budget_g - acc;
    }
    __syncthreads();

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t b1_hi = (uint32_t)s_b1;
    for (int g = tid; g < base_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        if ((ord >> 21) == b1_hi) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, b2 = 0;
        const int need = s_rem1;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (acc + c >= need) { b2 = b; break; }
            acc += c;
        }
        s_thr_ord = (b1_hi << 21) | ((uint32_t)b2 << 10);
        s_out_cnt = 0;
    }
    __syncthreads();

    const uint32_t thr_strict = (b1_hi << 21) | (((s_thr_ord >> 10) & 0x7FFu) << 10) | 0x3FFu;
    for (int g = tid; g < base_g; g += 256) {
        const uint32_t ord = hy4_float_to_ord(sc[g]);
        if (ord > thr_strict) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < prior_budget_g) {
                const int b4 = slot * 4;
                dst[b4 + 0] = g * 4 + 0;
                dst[b4 + 1] = g * 4 + 1;
                dst[b4 + 2] = g * 4 + 2;
                dst[b4 + 3] = g * 4 + 3;
            }
        }
    }
    __syncthreads();

    if (s_out_cnt < prior_budget_g) {
        const uint32_t hi22 = s_thr_ord >> 10;
        for (int g = tid; g < base_g; g += 256) {
            const uint32_t ord = hy4_float_to_ord(sc[g]);
            if ((ord >> 10) == hi22) {
                const int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < prior_budget_g) {
                    const int b4 = slot * 4;
                    dst[b4 + 0] = g * 4 + 0;
                    dst[b4 + 1] = g * 4 + 1;
                    dst[b4 + 2] = g * 4 + 2;
                    dst[b4 + 3] = g * 4 + 3;
                }
            }
        }
        __syncthreads();
    }

    __shared__ int s_tot;
    if (tid == 0) {
        int n = (s_out_cnt < prior_budget_g ? s_out_cnt : prior_budget_g) * 4;
        for (int p = base_g * 4; p < base_pos && n < topk; ++p) {
            dst[n++] = p;
        }
        for (int s = 0; s < M && n < topk; ++s) {
            if ((anc >> s) & 1u) {
                dst[n++] = base_pos + s;
            }
        }
        s_tot = n;
    }
    __syncthreads();
    const int tot = s_tot;
    for (int i = tot + tid; i < topk; i += 256) dst[i] = -1;
    if (tid == 0) out_len[m] = tot;
}

// -----------------------------------------------------------------------------
// 5. Gated Absorbed MLA Attention w/ Learnable Sink + SWA/Sparse + Paged/Ring KV
// -----------------------------------------------------------------------------

// 5a. Split-K FlashMLA Decode/Verify kernel (`M <= 32`, supporting Sparse indexed OR SWA rolling ring):
//     Writes partial `(o_lat [512], m, l)` in FP32 per split `sp in [0..n_splits)`.
// grid: (n_splits, M * nh), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_mla_decode_splitk(
        const float* __restrict__ q_abs,             // [M, nh, 576] F32
        const uint8_t* __restrict__ flat_base,
        const unsigned long long* __restrict__ page_ptrs, // optional paged KV
        const int* __restrict__ physical_slots,      // optional [max_kv_logical] logical->slot map (`nullptr` -> slot = pos)
        const int* __restrict__ sel_indices,         // optional [M, idx_stride] (`nullptr` -> full causal/SWA window)
        const int* __restrict__ sel_lens,            // optional [M]
        const int* __restrict__ pos_ptr,             // optional [M] OR [1] base pos (`q_pos`)
        int pos_base_fallback,
        int is_pos_per_row,
        float* __restrict__ part_o,                  // [n_splits, M, nh, 512] F32
        float* __restrict__ part_ml,                 // [n_splits, M, nh, 2] F32 (m, l)
        int M, int nh, int n_splits, int idx_stride,
        int page_shift, int swa_window, int swa_ring_cap, int kv_fmt, float scale) {
    HY4_PDL_ENTRY();
    const int sp = blockIdx.x;
    const int mh = blockIdx.y;
    if (sp >= n_splits || mh >= M * nh) return;
    const int m = mh / nh;
    const int h = mh - m * nh;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* qh = q_abs + (size_t)mh * 576u;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float qr = (tid < 64) ? qh[512 + tid] : 0.0f;

    const int q_pos = (pos_ptr != nullptr) ? (is_pos_per_row ? pos_ptr[m] : (pos_ptr[0] + m)) : (pos_base_fallback + m);
    int j_start = 0;
    int j_len = q_pos + 1;
    if (sel_indices != nullptr && sel_lens != nullptr) {
        j_len = sel_lens[m];
    } else if (swa_window > 0 && q_pos >= swa_window) {
        j_start = q_pos - swa_window + 1;
        j_len = swa_window;
    }

    const int chunk = (j_len + n_splits - 1) / n_splits;
    const int c0 = sp * chunk;
    const int c1 = (c0 + chunk < j_len) ? (c0 + chunk) : j_len;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    __shared__ float sw[8];
    __shared__ float s_dot;

    const size_t rbytes = hy4_kv_row_bytes(kv_fmt);
    const int* row_sel = (sel_indices != nullptr) ? (sel_indices + (size_t)m * (size_t)idx_stride) : nullptr;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;

    for (int k = c0; k < c1; ++k) {
        const int logical_pos = (row_sel != nullptr) ? row_sel[k] : (j_start + k);
        if (logical_pos < 0 || logical_pos > q_pos) continue;
        int phys = logical_pos;
        if (physical_slots != nullptr) {
            phys = physical_slots[logical_pos];
        } else if (swa_ring_cap > 0) {
            phys = logical_pos % swa_ring_cap;
        }
        const uint8_t* kr = hy4_kv_row_ptr_c(flat_base, page_ptrs, page_shift, phys, rbytes);
        const float k0 = hy4_kv_load_dim(kr, kv_fmt, tid);
        const float k1 = hy4_kv_load_dim(kr, kv_fmt, tid + 256);
        const float kr_v = (tid < 64) ? hy4_kv_load_dim(kr, kv_fmt, 512 + tid) : 0.0f;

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

    const size_t base_o = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 512u;
    part_o[base_o + (size_t)tid] = acc0;
    part_o[base_o + (size_t)(tid + 256)] = acc1;
    if (tid == 0) {
        const size_t base_ml = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 2u;
        part_ml[base_ml + 0u] = m_run;
        part_ml[base_ml + 1u] = l_run;
    }
    (void)h;
}

// 5a-batch. Multi-slot Split-K FlashMLA Decode (`B` independent slots via `row_kv_ptrs[m]` & `row_pos_ptr[m]`).
//           Feeds directly into `hy4_mla_decode_reduce_sink`! 100% CUDA-Graph capturable.
// grid: (n_splits, B * nh), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_mla_decode_splitk_batch(
        const float* __restrict__ q_abs,                  // [B, nh, 576] F32
        const unsigned long long* __restrict__ row_kv_ptrs,// [B] per-slot layer KV VA
        const int* __restrict__ sel_indices,              // optional [B, idx_stride]
        const int* __restrict__ sel_lens,                 // optional [B]
        const int* __restrict__ row_pos_ptr,              // [B]
        float* __restrict__ part_o,                       // [n_splits, B, nh, 512] F32
        float* __restrict__ part_ml,                      // [n_splits, B, nh, 2] F32 (base-2 m, l)
        int B, int nh, int n_splits, int idx_stride,
        int swa_window, int swa_ring_cap, int kv_fmt, float scale) {
    HY4_PDL_ENTRY();
    const int sp = blockIdx.x;
    const int mh = blockIdx.y;
    if (sp >= n_splits || mh >= B * nh) return;
    const int m = mh / nh;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* qh = q_abs + (size_t)mh * 576u;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float qr = (tid < 64) ? qh[512 + tid] : 0.0f;

    const int q_pos = row_pos_ptr[m];
    const uint8_t* flat_base = reinterpret_cast<const uint8_t*>(row_kv_ptrs[m]);
    int j_start = 0;
    int j_len = q_pos + 1;
    if (sel_indices != nullptr && sel_lens != nullptr) {
        j_len = sel_lens[m];
    } else if (swa_window > 0 && q_pos >= swa_window) {
        j_start = q_pos - swa_window + 1;
        j_len = swa_window;
    }

    const int chunk = (j_len + n_splits - 1) / n_splits;
    const int c0 = sp * chunk;
    const int c1 = (c0 + chunk < j_len) ? (c0 + chunk) : j_len;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    __shared__ float sw[8];
    __shared__ float s_dot;

    const size_t rbytes = hy4_kv_row_bytes(kv_fmt);
    const int* row_sel = (sel_indices != nullptr) ? (sel_indices + (size_t)m * (size_t)idx_stride) : nullptr;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;

    for (int k = c0; k < c1; ++k) {
        const int logical_pos = (row_sel != nullptr) ? row_sel[k] : (j_start + k);
        if (logical_pos < 0 || logical_pos > q_pos) continue;
        const int phys = (swa_ring_cap > 0) ? (logical_pos % swa_ring_cap) : logical_pos;
        const uint8_t* kr = flat_base + (size_t)phys * rbytes;
        const float k0 = hy4_kv_load_dim(kr, kv_fmt, tid);
        const float k1 = hy4_kv_load_dim(kr, kv_fmt, tid + 256);
        const float kr_v = (tid < 64) ? hy4_kv_load_dim(kr, kv_fmt, 512 + tid) : 0.0f;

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

    const size_t base_o = ((size_t)sp * (size_t)B * (size_t)nh + (size_t)mh) * 512u;
    part_o[base_o + (size_t)tid] = acc0;
    part_o[base_o + (size_t)(tid + 256)] = acc1;
    if (tid == 0) {
        const size_t base_ml = ((size_t)sp * (size_t)B * (size_t)nh + (size_t)mh) * 2u;
        part_ml[base_ml + 0u] = m_run;
        part_ml[base_ml + 1u] = l_run;
    }
}

// 5a-tree. Split-K FlashMLA Tree-Verify kernel (`M <= 8`, DWarp Pivot-Tree, 100% CUDA-Graph safe):
//          Attends committed prefix `[j_start .. base_pos)` (respecting SWA-512 at `base_pos + depth[m]`)
//          OR sparse `sel_indices[m]` (already tree-masked by `hy4_idx_select_topk_tree`) PLUS ancestor tree
//          slots `base_pos + s` where `(tree_anc_masks[m] >> s) & 1u != 0`. Feeds `hy4_mla_decode_reduce_sink`!
// grid: (n_splits, M * nh), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_mla_decode_splitk_tree(
        const float* __restrict__ q_abs,             // [M, nh, 576] F32
        const uint8_t* __restrict__ flat_base,
        const int* __restrict__ sel_indices,         // optional [M, idx_stride] (tree-masked!)
        const int* __restrict__ sel_lens,            // optional [M]
        const int* __restrict__ pos_start_ptr,       // [1] base_pos
        const int* __restrict__ tree_depths,         // [M]
        const unsigned* __restrict__ tree_anc_masks, // [M]
        int pos_base_fallback,
        float* __restrict__ part_o,                  // [n_splits, M, nh, 512] F32
        float* __restrict__ part_ml,                 // [n_splits, M, nh, 2] F32
        int M, int nh, int n_splits, int idx_stride,
        int swa_window, int swa_ring_cap, int kv_fmt, float scale) {
    HY4_PDL_ENTRY();
    const int sp = (int)blockIdx.x;
    const int mh = (int)blockIdx.y;
    if (sp >= n_splits || mh >= M * nh) return;
    const int m = mh / nh;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* qh = q_abs + (size_t)mh * 576u;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float qr = (tid < 64) ? qh[512 + tid] : 0.0f;

    const int base_pos = (pos_start_ptr != nullptr) ? pos_start_ptr[0] : pos_base_fallback;
    const int depth_m = tree_depths[m];
    const unsigned anc_mask = tree_anc_masks[m];
    const int eff_q_pos = base_pos + depth_m;

    int j_start = 0;
    int j_len = base_pos + M;
    const bool use_sel = (sel_indices != nullptr && sel_lens != nullptr);
    if (use_sel) {
        j_len = sel_lens[m];
    } else if (swa_window > 0 && eff_q_pos >= swa_window) {
        j_start = eff_q_pos - swa_window + 1;
        if (j_start > base_pos) j_start = base_pos;
        j_len = (base_pos + M) - j_start;
    }

    const int chunk = (j_len + n_splits - 1) / n_splits;
    const int c0 = sp * chunk;
    const int c1 = (c0 + chunk < j_len) ? (c0 + chunk) : j_len;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    __shared__ float sw[8];
    __shared__ float s_dot;

    const size_t rbytes = hy4_kv_row_bytes(kv_fmt);
    const int* row_sel = use_sel ? (sel_indices + (size_t)m * (size_t)idx_stride) : nullptr;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;

    for (int k = c0; k < c1; ++k) {
        const int logical_pos = use_sel ? row_sel[k] : (j_start + k);
        if (logical_pos < 0) continue;
        if (logical_pos >= base_pos) {
            const int s = logical_pos - base_pos;
            if (s >= M || (((anc_mask >> s) & 1u) == 0u)) continue;
        }
        const int phys = (swa_ring_cap > 0) ? (logical_pos % swa_ring_cap) : logical_pos;
        const uint8_t* kr = flat_base + (size_t)phys * rbytes;
        const float k0 = hy4_kv_load_dim(kr, kv_fmt, tid);
        const float k1 = hy4_kv_load_dim(kr, kv_fmt, tid + 256);
        const float kr_v = (tid < 64) ? hy4_kv_load_dim(kr, kv_fmt, 512 + tid) : 0.0f;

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

    const size_t base_o = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 512u;
    part_o[base_o + (size_t)tid] = acc0;
    part_o[base_o + (size_t)(tid + 256)] = acc1;
    if (tid == 0) {
        const size_t base_ml = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 2u;
        part_ml[base_ml + 0u] = m_run;
        part_ml[base_ml + 1u] = l_run;
    }
}

// 5a-compact. Overwrite-safe 1-launch Tree KV + Indexer compaction across all `n_layers` (`path[k] >= k`
//             for every topological path!). Copies `base_pos + path[k] -> base_pos + k` in ascending `k`.
// grid: (n_layers, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_tree_compact_kv_idx(
        const unsigned long long* __restrict__ layer_kv_ptrs,       // [n_layers]
        const unsigned long long* __restrict__ layer_tok_k_ptrs,    // [n_layers] (0 for SWA)
        const unsigned long long* __restrict__ layer_tok_pos3_ptrs, // [n_layers] (0 for SWA)
        const int* __restrict__ layer_ring_caps,                    // [n_layers] (0 for Sparse)
        const int* __restrict__ path_slots,                         // [path_len] topological indices
        int n_layers, int base_pos, int path_len, int kv_fmt) {
    HY4_PDL_ENTRY();
    const int li = (int)blockIdx.x;
    if (li >= n_layers) return;
    const int tid = (int)threadIdx.x;
    uint8_t* kv_base = reinterpret_cast<uint8_t*>(layer_kv_ptrs[li]);
    float* tok_k = reinterpret_cast<float*>(layer_tok_k_ptrs[li]);
    int* tok_pos3 = reinterpret_cast<int*>(layer_tok_pos3_ptrs[li]);
    const int rcap = layer_ring_caps[li];
    const size_t rbytes = hy4_kv_row_bytes(kv_fmt);

    for (int k = 0; k < path_len; ++k) {
        const int s = path_slots[k];
        if (s != k) {
            const int src_p = base_pos + s;
            const int dst_p = base_pos + k;
            const int src_slot = (rcap > 0) ? (src_p % rcap) : src_p;
            const int dst_slot = (rcap > 0) ? (dst_p % rcap) : dst_p;
            const uint8_t* sp = kv_base + (size_t)src_slot * rbytes;
            uint8_t* dp = kv_base + (size_t)dst_slot * rbytes;
            for (size_t b = (size_t)tid; b < rbytes; b += 256u) {
                dp[b] = sp[b];
            }
            if (tok_k != nullptr && tid < 128) {
                tok_k[(size_t)dst_p * 128u + (size_t)tid] = tok_k[(size_t)src_p * 128u + (size_t)tid];
            }
            if (tok_pos3 != nullptr && tid < 3) {
                tok_pos3[(size_t)dst_p * 3u + (size_t)tid] = tok_pos3[(size_t)src_p * 3u + (size_t)tid];
            }
        }
        __syncthreads();
    }
}

// 5b. Reduce Split-K partials AND incorporate `learnable_sink_param[h]`:
//     `m_run = sink[h], l_run = 1.0f` before merging splits! Guarantees identical sink softmax to HF.
// grid: (M * nh, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_mla_decode_reduce_sink(
        const float* __restrict__ part_o,   // [n_splits, M, nh, 512]
        const float* __restrict__ part_ml,  // [n_splits, M, nh, 2]
        const float* __restrict__ sinks,    // optional [nh] F32
        float* __restrict__ o_lat,          // [M, nh, 512] F32
        int M, int nh, int n_splits) {
    HY4_PDL_ENTRY();
    const int mh = blockIdx.x;
    if (mh >= M * nh) return;
    const int h = mh - (mh / nh) * nh;
    const int tid = threadIdx.x; // 0..255

    constexpr float kLog2e = 1.4426950408889634f;
    float m_run = (sinks != nullptr) ? (sinks[h] * kLog2e) : -1e30f;
    float l_run = (sinks != nullptr) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t base_ml = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 2u;
        const float ms = part_ml[base_ml + 0u];
        const float ls = part_ml[base_ml + 1u];
        if (ls <= 0.0f) continue;
        const size_t base_o = ((size_t)sp * (size_t)M * (size_t)nh + (size_t)mh) * 512u;
        const float o0 = part_o[base_o + (size_t)tid];
        const float o1 = part_o[base_o + (size_t)(tid + 256)];
        const float m_new = fmaxf(m_run, ms);
        const float a_run = (l_run > 0.0f) ? glm53_exp2_fast(m_run - m_new) : 0.0f;
        const float a_sp = glm53_exp2_fast(ms - m_new);
        acc0 = fmaf(acc0, a_run, a_sp * o0);
        acc1 = fmaf(acc1, a_run, a_sp * o1);
        l_run = l_run * a_run + ls * a_sp;
        m_run = m_new;
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* dst = o_lat + (size_t)mh * 512u;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 5c. Fused `o_lat [M, nh, 512] F32 @ w_uv^T [nh, v_hd, 512] * sigmoid(linear_gate [M, nh, v_hd])` -> `o_pre [M, nh*v_hd] BF16`.
//     Caches up to 8 `o_lat` rows in SMEM and streams `w_uv` via vectorized `uint4` loads ONCE per 8-token batch!
// grid: ((v_hd + 7) / 8, ((M + 7) / 8) * nh), block: 256 (8 warps -> 8 dims/CTA)
extern "C" __global__ __launch_bounds__(256) void hy4_mla_project_o_gate_bf16(
        const float* __restrict__ o_lat,            // [M, nh, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,     // [nh, v_hd, 512] BF16
        const __nv_bfloat16* __restrict__ gate_act, // [M, nh * v_hd] BF16
        __nv_bfloat16* __restrict__ o_pre,          // [M, nh * v_hd] BF16
        int M, int nh, int v_hd) {
    HY4_PDL_ENTRY();
    const int d0 = (int)blockIdx.x * 8;
    const int mb = (int)blockIdx.y / nh;
    const int h = (int)blockIdx.y - mb * nh;
    const int m0 = mb * 8;
    if (m0 >= M || d0 >= v_hd) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int mrem = (M - m0 < 8) ? (M - m0) : 8;

    __shared__ float s_ol[8][512];
    for (int tm = 0; tm < mrem; ++tm) {
        const float* src = o_lat + ((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * 512u;
        s_ol[tm][tid] = src[tid];
        s_ol[tm][tid + 256] = src[tid + 256];
    }
    __syncthreads();

    const int d = d0 + warp;
    if (d >= v_hd) return;

    const __nv_bfloat16* wr = w_uv + ((size_t)h * (size_t)v_hd + (size_t)d) * 512u;
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(wr + lane * 8));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(wr + 256 + lane * 8));
    const uint32_t words0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    const uint32_t words1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
    float fw0[8], fw1[8];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words0[u]));
        fw0[u * 2 + 0] = f0.x; fw0[u * 2 + 1] = f0.y;
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words1[u]));
        fw1[u * 2 + 0] = f1.x; fw1[u * 2 + 1] = f1.y;
    }

    for (int tm = 0; tm < mrem; ++tm) {
        float acc = 0.0f;
        const float* ol0 = &s_ol[tm][lane * 8];
        const float* ol1 = &s_ol[tm][256 + lane * 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(ol0[j], fw0[j], acc);
            acc = fmaf(ol1[j], fw1[j], acc);
        }
        const float sum = hy4_warp_sum(acc);
        if (lane == 0) {
            const size_t idx = ((size_t)(m0 + tm) * (size_t)nh + (size_t)h) * (size_t)v_hd + (size_t)d;
            const float g = 1.0f / (1.0f + expf(-__bfloat162float(gate_act[idx])));
            o_pre[idx] = __float2bfloat16_rn(sum * g);
        }
    }
}

// 5d. Tensor-Core (`mma.m16n8k16.f32.bf16`) FlashMLA Prefill (`M > MAX_VERIFY_HY4`, up to 16 heads/CTA!):
//     Supports Sparse `sel_indices`, full Causal (`j_start=0`), SWA rolling ring (`swa_window/swa_ring_cap`),
//     `physical_slots`, VMM paged KV, `sinks[nh]`, and all 4 KV formats (`0=BF12, 1=FP8, 2=NVFP4, 3=BF16`).
//     Writes `o_lat [M, nh, 512]` F32 directly (no split-K intermediate or reduce kernel needed!).
// grid: ((nh + 15) / 16, M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void hy4_mla_prefill_tc(
        const float* __restrict__ q_abs,             // [M, nh, 576] F32
        const uint8_t* __restrict__ flat_base,
        const unsigned long long* __restrict__ page_ptrs,
        const int* __restrict__ physical_slots,      // optional [max_kv_logical]
        const int* __restrict__ sel_indices,         // optional [M, idx_stride]
        const int* __restrict__ sel_lens,            // optional [M]
        const float* __restrict__ sinks,             // optional [nh] F32
        const int* __restrict__ pos_ptr,             // optional [M] OR [1]
        int pos_base_fallback,
        int is_pos_per_row,
        float* __restrict__ o_lat,                   // [M, nh, 512] F32
        int M, int nh, int idx_stride,
        int page_shift, int swa_window, int swa_ring_cap, int kv_fmt, float scale) {
    HY4_PDL_ENTRY();
    const int hg = (int)blockIdx.x;
    const int t  = (int)blockIdx.y;
    const int h0 = hg * 16;
    if (h0 >= nh || t >= M) return;
    const int n_h = (nh - h0 < 16) ? (nh - h0) : 16;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int r    = lane & 3;

    const int q_pos = (pos_ptr != nullptr)
        ? (is_pos_per_row ? pos_ptr[t] : (pos_ptr[0] + t))
        : (pos_base_fallback + t);
    int j_start = 0;
    int j_len = q_pos + 1;
    if (sel_indices != nullptr && sel_lens != nullptr) {
        j_len = sel_lens[t];
    } else if (swa_window > 0 && q_pos >= swa_window) {
        j_start = q_pos - swa_window + 1;
        j_len = swa_window;
    }

    __shared__ uint32_t s_q[16][292];      // 18,688 B
    __shared__ uint32_t s_k[16][292];      // 18,688 B
    __shared__ float s_sc[4][16][16];      //  4,096 B
    __shared__ uint32_t s_p[16][8];        //    512 B
    __shared__ float s_m[16];              //     64 B
    __shared__ float s_l[16];              //     64 B
    __shared__ float s_rescale[16];        //     64 B
    __shared__ uint8_t s_valid[16];        //     16 B

    constexpr float kLog2e = 1.4426950408889634074f;
    {
        const int row   = tid >> 4;
        const int col16 = tid & 15;
        if (row < n_h) {
            const float* qh = q_abs + ((size_t)t * nh + (h0 + row)) * 576u;
            for (int j = 0; j < 18; ++j) {
                const int u_idx = j * 16 + col16;
                const float2 fv = *reinterpret_cast<const float2*>(&qh[u_idx * 2]);
                const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x, fv.y);
                s_q[row][u_idx] = *reinterpret_cast<const uint32_t*>(&bp);
            }
        } else {
            for (int j = 0; j < 18; ++j) {
                s_q[row][j * 16 + col16] = 0u;
            }
        }
        if (tid < 16) {
            const int hh = h0 + tid;
            if (sinks != nullptr && hh < nh) {
                // Certunda (`ST-ATTN-070`): quantize running base-2 max to integer ceiling so
                // every subsequent rescale `2^(m_old - m_new)` is an exact integer bit-shift!
                const float s_log2 = sinks[hh] * kLog2e;
                const float m_init = ceilf(s_log2);
                s_m[tid] = m_init;
                s_l[tid] = glm53_exp2_fast(s_log2 - m_init);
            } else {
                s_m[tid] = -1e30f;
                s_l[tid] = 0.0f;
            }
            s_rescale[tid] = 1.0f;
        }
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const size_t rbytes = hy4_kv_row_bytes(kv_fmt);
    const int* row_sel = (sel_indices != nullptr) ? (sel_indices + (size_t)t * (size_t)idx_stride) : nullptr;
    uint16_t* sk16 = reinterpret_cast<uint16_t*>(&s_k[0][0]);
    const int slot_i = tid >> 4;
    const int sub_t  = tid & 15;
    const int ks     = warp >> 1;
    const int nt_s   = warp & 1;

    for (int sb = 0; sb < j_len; sb += 16) {
        const int n_cur = (j_len - sb < 16) ? (j_len - sb) : 16;
        const int logical_pos = (slot_i < n_cur)
            ? ((row_sel != nullptr) ? row_sel[sb + slot_i] : (j_start + sb + slot_i))
            : -1;
        const bool valid = (logical_pos >= 0 && logical_pos <= q_pos);
        if (sub_t == 0) s_valid[slot_i] = valid ? 1 : 0;

        if (valid) {
            int phys = logical_pos;
            if (physical_slots != nullptr) {
                phys = physical_slots[logical_pos];
            } else if (swa_ring_cap > 0) {
                phys = logical_pos % swa_ring_cap;
            }
            const uint8_t* kr = hy4_kv_row_ptr_c(flat_base, page_ptrs, page_shift, phys, rbytes);
            if (kv_fmt == 0) {
                const uint16_t* row_hi2 = reinterpret_cast<const uint16_t*>(kr);
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const int u_idx = j * 16 + sub_t;
                    const uint32_t nib = (uint32_t)__ldg(&kr[576 + u_idx]);
                    const uint32_t h2  = (uint32_t)__ldg(&row_hi2[u_idx]);
                    const uint32_t b0  = ((h2 & 0xFFu) << 8) | ((nib & 0xFu) << 4);
                    const uint32_t b1  = (h2 & 0xFF00u) | (nib & 0xF0u);
                    s_k[slot_i][u_idx] = b0 | (b1 << 16);
                }
            } else if (kv_fmt == 1) {
                const uint32_t* src8 = reinterpret_cast<const uint32_t*>(kr);
                const float ksc = __ldg(reinterpret_cast<const float*>(kr + 640));
                #pragma unroll 4
                for (int j = 0; j < 8; ++j) {
                    const int u4 = j * 16 + sub_t;
                    const uint32_t w4 = __ldg(&src8[u4]);
                    s_k[slot_i][2 * u4 + 0] = glm53_mla_unpack_e4m3x2_scaled_bf162((uint16_t)(w4 & 0xFFFFu), ksc);
                    s_k[slot_i][2 * u4 + 1] = glm53_mla_unpack_e4m3x2_scaled_bf162((uint16_t)(w4 >> 16), ksc);
                }
                const uint32_t* r32 = reinterpret_cast<const uint32_t*>(kr + 512);
                s_k[slot_i][256 + sub_t]      = __ldg(&r32[sub_t]);
                s_k[slot_i][256 + 16 + sub_t] = __ldg(&r32[16 + sub_t]);
            } else if (kv_fmt == 2) {
                const uint2* nib2 = reinterpret_cast<const uint2*>(kr);
                const float gs = __ldg(reinterpret_cast<const float*>(kr + 288));
                #pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const int b = k * 16 + sub_t;
                    const uint2 w = __ldg(&nib2[b]);
                    const uint32_t sc_h2 = glm53_e4m3_bcast((uint32_t)__ldg(&kr[256 + b]));
                    const __half2 sc_h = *reinterpret_cast<const __half2*>(&sc_h2);
                    uint32_t h[4];
                    glm53_e2m1x8(w.x, h);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fv = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc_h));
                        const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x * gs, fv.y * gs);
                        s_k[slot_i][b * 8 + i] = *reinterpret_cast<const uint32_t*>(&bp);
                    }
                    glm53_e2m1x8(w.y, h);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fv = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc_h));
                        const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x * gs, fv.y * gs);
                        s_k[slot_i][b * 8 + 4 + i] = *reinterpret_cast<const uint32_t*>(&bp);
                    }
                }
                const uint32_t* r32 = reinterpret_cast<const uint32_t*>(kr + 304);
                s_k[slot_i][256 + sub_t]      = __ldg(&r32[sub_t]);
                s_k[slot_i][256 + 16 + sub_t] = __ldg(&r32[16 + sub_t]);
            } else {
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(kr);
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const int u_idx = j * 16 + sub_t;
                    s_k[slot_i][u_idx] = __ldg(&src32[u_idx]);
                }
            }
        } else {
            for (int j = 0; j < 18; ++j) {
                s_k[slot_i][j * 16 + sub_t] = 0u;
            }
        }
        __syncthreads();

        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kb0 = ks * 9;
            for (int kk = 0; kk < 9; ++kk) {
                const int k_u32 = (kb0 + kk) * 8 + r;
                const uint32_t a0 = s_q[g][k_u32];
                const uint32_t a1 = s_q[g + 8][k_u32];
                const uint32_t a2 = s_q[g][k_u32 + 4];
                const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = s_k[nt_s * 8 + g][k_u32];
                const uint32_t b1 = s_k[nt_s * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int c0 = nt_s * 8 + r * 2;
            s_sc[ks][g][c0]         = d0;
            s_sc[ks][g][c0 + 1]     = d1;
            s_sc[ks][g + 8][c0]     = d2;
            s_sc[ks][g + 8][c0 + 1] = d3;
        }
        __syncthreads();

        {
            const float scale_log2 = scale * kLog2e;
            const int hh  = tid >> 4;
            const int col = tid & 15;
            const bool active_h = (hh < n_h);
            const bool ok = active_h && (col < n_cur) && (s_valid[col] != 0);
            const float raw_s = ok
                ? (((s_sc[0][hh][col] + s_sc[1][hh][col])
                  + (s_sc[2][hh][col] + s_sc[3][hh][col])) * scale_log2)
                : -1e30f;
            float rmax = raw_s;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            const float m_old = active_h ? s_m[hh] : -1e30f;
            const bool any = active_h && (rmax > -1e29f);
            const float m_new = any ? fmaxf(m_old, ceilf(rmax)) : m_old;
            float rescale = 1.0f;
            if (any) {
                if (m_old > -1e29f) {
                    const float d = m_old - m_new;
                    rescale = (d > -126.0f) ? glm53_pow2_nonpos(d) : 0.0f;
                } else {
                    rescale = 0.0f;
                }
            }
            const float d_p = raw_s - m_new;
            const float p_raw = (ok && m_new > -1e29f && d_p > -126.0f) ? glm53_exp2_fast(d_p) : 0.0f;
            const float p = __bfloat162float(__float2bfloat16_rn(p_raw));
            const float p_other = __shfl_xor_sync(0xFFFFFFFFu, p, 1);
            if ((col & 1) == 0) {
                if (active_h) {
                    const __nv_bfloat162 bp = __floats2bfloat162_rn(p, p_other);
                    s_p[hh][col >> 1] = *reinterpret_cast<const uint32_t*>(&bp);
                } else {
                    s_p[hh][col >> 1] = 0u;
                }
            }
            float psum = p;
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (col == 0) {
                if (active_h) {
                    s_m[hh] = m_new;
                    s_l[hh] = fmaf(s_l[hh], rescale, psum);
                    s_rescale[hh] = rescale;
                } else {
                    s_rescale[hh] = 1.0f;
                }
            }
        }
        __syncthreads();

        {
            const float rs_lo = s_rescale[g];
            const float rs_hi = s_rescale[g + 8];
            const uint32_t a0 = s_p[g][r];
            const uint32_t a1 = s_p[g + 8][r];
            const uint32_t a2 = s_p[g][r + 4];
            const uint32_t a3 = s_p[g + 8][r + 4];
            const int k_e0 = 2 * r;
            const int k_e1 = 8 + 2 * r;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= rs_lo;
                acc[nt][1] *= rs_lo;
                acc[nt][2] *= rs_hi;
                acc[nt][3] *= rs_hi;
                const int col_n = warp * 64 + nt * 8 + g;
                const uint32_t b0 = (uint32_t)sk16[k_e0 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e0 + 1) * 584 + col_n] << 16);
                const uint32_t b1 = (uint32_t)sk16[k_e1 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e1 + 1) * 584 + col_n] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const float inv_lo = (g < n_h && s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const float inv_hi = (g + 8 < n_h && s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
    float* dst_lo = o_lat + ((size_t)t * nh + (h0 + g)) * 512u;
    float* dst_hi = (g + 8 < n_h) ? (o_lat + ((size_t)t * nh + (h0 + g + 8)) * 512u) : nullptr;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = warp * 64 + nt * 8 + r * 2;
        if (g < n_h) {
            dst_lo[c]     = acc[nt][0] * inv_lo;
            dst_lo[c + 1] = acc[nt][1] * inv_lo;
        }
        if (dst_hi != nullptr) {
            dst_hi[c]     = acc[nt][2] * inv_hi;
            dst_hi[c + 1] = acc[nt][3] * inv_hi;
        }
    }
}

// 5e. Tensor-Core `o_lat [M, nh, 512] F32 @ w_uv^T [nh, 256, 512] * sigmoid(gate_act)` -> `o_pre [M, nh * 256] BF16`.
// grid: (nh * 4, (M + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void hy4_mla_project_o_gate_tc(
        const float* __restrict__ o_lat,            // [M, nh, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,     // [nh, 256, 512] BF16
        const __nv_bfloat16* __restrict__ gate_act, // [M, nh * 256] BF16
        __nv_bfloat16* __restrict__ o_pre,          // [M, nh * 256] BF16
        int M, int nh) {
    HY4_PDL_ENTRY();
    glm53_mla_project_v_tc_body(o_lat, w_uv, gate_act, o_pre, M, nh);
}
