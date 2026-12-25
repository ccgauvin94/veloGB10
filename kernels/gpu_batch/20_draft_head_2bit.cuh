// =============================================================================
// gpu_batch/20_draft_head_2bit.cuh — ST-SPEC-047: Full-Vocab 2-Bit Symmetric
// Lloyd-Max Draft LM-Head Screen + Exact Top-512 Target Rescore
//
// Replaces lossy BPE-ID vocabulary truncation (66K MTP / 131K DFlash2) with a
// 2.0 bpw full-vocabulary Tensor-Core screen (`~128 MB` for 248,320 x 2048,
// `~0.50 ms` for M=1..16 and `~0.58 ms` for M=17..32) + exact Top-512 rescore
// against the live target `lm_head` (`NVFP4`, `BF12`, `FP8`, or `BF16`).
//   - 100% full-vocabulary coverage (0 multilingual/accented blindspot)
//   - Built directly on GPU at boot in ~3 ms (0 host copies, 0 CPU memory)
//   - 100% CUDA-graph capturable, 0 `.local` spills, deterministic tie-breaking.
// =============================================================================
#pragma once

__device__ __forceinline__ uint32_t d2b_f32_to_okey(float v) {
    if (isnan(v)) return 0u;
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float d2b_okey_to_f32(uint32_t ok) {
    const uint32_t u = (ok & 0x80000000u) ? (ok & 0x7FFFFFFFu) : ~ok;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned long long d2b_pack_f32_id(float v, uint32_t id) {
    return ((unsigned long long)d2b_f32_to_okey(v) << 32) | (unsigned long long)(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float d2b_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t d2b_2bit_to_bf16x2(uint32_t q4) {
    const uint32_t q0 = q4 & 3u;
    const uint32_t q1 = (q4 >> 2) & 3u;
    const uint32_t b0 = 0x3F00u | (((~q0) & 2u) << 14) | (((~(q0 ^ (q0 >> 1))) & 1u) * 0xC0u);
    const uint32_t b1 = 0x3F00u | (((~q1) & 2u) << 14) | (((~(q1 ^ (q1 >> 1))) & 1u) * 0xC0u);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ uint4 d2b_unpack8_bf16(uint32_t packed16) {
    uint4 o;
    o.x = d2b_2bit_to_bf16x2(packed16);
    o.y = d2b_2bit_to_bf16x2(packed16 >> 4);
    o.z = d2b_2bit_to_bf16x2(packed16 >> 8);
    o.w = d2b_2bit_to_bf16x2(packed16 >> 12);
    return o;
}

__device__ __forceinline__ uint32_t d2b_ldw_u32(const uint32_t* p) {
    uint32_t v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ float d2b_e2m1_e4m3_elem(uint32_t byte_pair, uint32_t scale_byte, int nib) {
    uint32_t h2, sc2;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(h2) : "r"(byte_pair));
    const uint16_t sp = (uint16_t)((scale_byte & 0xFFu) | ((scale_byte & 0xFFu) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sc2) : "h"(sp));
    const __half2 m = __hmul2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&sc2));
    const float2 f = __half22float2(m);
    return nib ? f.y : f.x;
}

__device__ __forceinline__ float d2b_nvfp4_val(
    const uint32_t* __restrict__ Wt32, const uint8_t* __restrict__ Sct,
    float gs_mt, int mt, int nblk, int sub, int g, int lane
) {
    const int half   = sub >> 3;
    const int r_g    = sub & 7;
    const int kb     = (g << 1) + (lane >> 4);
    const int in_16  = lane & 15;
    const int t      = (in_16 & 7) >> 1;
    const int is_hi8 = (in_16 >> 3) & 1;
    const int tlane  = r_g * 4 + t;
    const long long tile = (long long)mt * nblk + kb;
    const uint32_t wq = __ldg(Wt32 + tile * 32 + tlane);
    const uint32_t sb = __ldg(Sct + tile * 16 + sub);
    const int sh = (is_hi8 * 2 + half) * 8;
    return d2b_e2m1_e4m3_elem((wq >> sh) & 0xFFu, sb, in_16 & 1) * gs_mt;
}

__device__ __forceinline__ float d2b_bf12_val(
    const uint8_t* __restrict__ W12, const uint64_t* __restrict__ esc_kv,
    int e0, int e1, uint32_t eb, int mt, int G, int sub, int g, int lane
) {
    const int half  = sub >> 3;
    const int r_g   = sub & 7;
    const int tig   = lane >> 3;
    const int j     = lane & 7;
    const int tlane = r_g * 4 + tig;
    const uint8_t* bg = W12 + ((size_t)mt * (size_t)G + (size_t)g) * 768;
    const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + tlane * 16));
    const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + tlane * 8));
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)tlane << 3);
    const uint4 w8 = half
        ? bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u)
        : bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
    const uint32_t pair = (j < 2) ? w8.x : ((j < 4) ? w8.y : ((j < 6) ? w8.z : w8.w));
    const uint16_t raw = (uint16_t)((j & 1) ? (pair >> 16) : (pair & 0xFFFFu));
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

__device__ __forceinline__ float d2b_fp8_val(
    const uint2* __restrict__ Wt64, float rs, int mt, int nblk, int sub, int g, int lane
) {
    const int half   = sub >> 3;
    const int r_g    = sub & 7;
    const int kb     = (g << 1) + (lane >> 4);
    const int in_16  = lane & 15;
    const int t      = (in_16 & 7) >> 1;
    const int is_hi8 = (in_16 >> 3) & 1;
    const int tlane  = r_g * 4 + t;
    const uint2 w = __ldg(Wt64 + ((long long)mt * nblk + kb) * 32 + tlane);
    const uint32_t word = is_hi8 ? w.y : w.x;
    const uint16_t p16 = (uint16_t)(half ? (word >> 16) : (word & 0xFFFFu));
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p16));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return ((in_16 & 1) ? f.y : f.x) * rs;
}

__device__ __forceinline__ float d2b_bf16_val(
    const uint16_t* __restrict__ W, int row, int K, int g, int lane
) {
    const uint16_t raw = __ldg(W + (size_t)row * (size_t)K + g * 32 + lane);
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

template <typename FetchFn>
__device__ __forceinline__ void d2b_pack_tile_body(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    int mt, int N, int K, FetchFn fetch
) {
    __shared__ uint8_t qsm[16][32];
    const int sub  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = mt * 16 + sub;
    const int G    = K >> 5;
    const bool valid = (row < N);

    float sc = 0.0f;
    if (valid) {
        float sq = 0.0f;
        for (int g = 0; g < G; ++g) {
            const float v = fetch(sub, g, lane);
            sq += v * v;
        }
        const float rms = sqrtf(d2b_warp_sum(sq) / (float)K);
        if (rms >= 1e-12f && isfinite(rms)) {
            sc = rms * 0.99568f;
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const float inv = 1.0f / fmaxf(sc, 1e-7f);
                float num = 0.0f, den = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const float v = fetch(sub, g, lane);
                    const float q = fminf(fmaxf(rintf(v * inv + 1.5f), 0.0f), 3.0f);
                    const float c = q - 1.5f;
                    num += v * c;
                    den += c * c;
                }
                const float gnum = d2b_warp_sum(num);
                const float gden = d2b_warp_sum(den);
                if (gden > 0.0f) sc = fmaxf(fabsf(gnum / gden), 1e-7f);
            }
        }
        if (lane == 0) s2[row] = sc;
    }

    const float inv_final = (sc > 0.0f) ? (1.0f / fmaxf(sc, 1e-7f)) : 0.0f;
    uint32_t* w_tile = w2 + (size_t)mt * (size_t)G * 32;
    for (int g = 0; g < G; ++g) {
        uint8_t qv = 1u;
        if (valid && sc > 0.0f) {
            const float v = fetch(sub, g, lane);
            qv = (uint8_t)fminf(fmaxf(rintf(v * inv_final + 1.5f), 0.0f), 3.0f);
        }
        qsm[sub][lane] = qv;
        __syncthreads();
        if (sub == 0) {
            const int gid = lane >> 2;
            const int tig = lane & 3;
            const int c0  = 8 * tig;
            uint32_t word = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                word |= ((uint32_t)(qsm[gid][c0 + j] & 3u)) << (j * 2);
                word |= ((uint32_t)(qsm[gid + 8][c0 + j] & 3u)) << (16 + j * 2);
            }
            w_tile[(size_t)g * 32 + lane] = word;
        }
        __syncthreads();
    }
}

struct D2bFetchNvfp4 {
    const uint32_t* Wt32; const uint8_t* Sct; float gs_mt; int mt; int nblk;
    __device__ __forceinline__ float operator()(int sub, int g, int lane) const {
        return d2b_nvfp4_val(Wt32, Sct, gs_mt, mt, nblk, sub, g, lane);
    }
};
struct D2bFetchBf12 {
    const uint8_t* W12; const uint64_t* esc_kv; int e0; int e1; uint32_t eb; int mt; int G;
    __device__ __forceinline__ float operator()(int sub, int g, int lane) const {
        return d2b_bf12_val(W12, esc_kv, e0, e1, eb, mt, G, sub, g, lane);
    }
};
struct D2bFetchFp8 {
    const uint2* Wt64; float rs; int mt; int nblk;
    __device__ __forceinline__ float operator()(int sub, int g, int lane) const {
        return d2b_fp8_val(Wt64, rs, mt, nblk, sub, g, lane);
    }
};
struct D2bFetchBf16 {
    const uint16_t* W; int mt; int K;
    __device__ __forceinline__ float operator()(int sub, int g, int lane) const {
        return d2b_bf16_val(W, mt * 16 + sub, K, g, lane);
    }
};
struct D2bFetchMx8 {
    const uint8_t* We; const uint8_t* Sc; int mt; int nk32;
    __device__ __forceinline__ float operator()(int sub, int g, int lane) const {
        const long long pan = (long long)mt * nk32 + g;
        const int row_g = sub & 7, hi_row = sub >> 3;
        const int hi_col = lane >> 4, t = (lane & 15) >> 2, b = lane & 3;
        const int panel_lane = row_g * 4 + t;
        const int word_idx = (hi_col << 1) | hi_row;
        const uint8_t raw = __ldg(We + pan * 512 + panel_lane * 16 + word_idx * 4 + b);
        const uint8_t scb = __ldg(Sc + pan * 16 + sub);
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)raw));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        return f.x * ue8m0_to_f32(scb);
    }
};

// 1a. GPU 2-bit Lloyd-Max packer from MMA-repacked NVFP4 (`~3 ms` for 248320 x 2048!)
extern "C" __global__ __launch_bounds__(512) void pack_2bit_from_nvfp4_b(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, int N, int K
) {
    const int mt = (int)blockIdx.x;
    if (mt * 16 >= N) return;
    const D2bFetchNvfp4 f{ reinterpret_cast<const uint32_t*>(Wt), Sct, __ldg(gs + mt), mt, K >> 4 };
    d2b_pack_tile_body(w2, s2, mt, N, K, f);
}

// 1b. GPU 2-bit Lloyd-Max packer from lossless BF12
extern "C" __global__ __launch_bounds__(512) void pack_2bit_from_bf12_b(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv, uint32_t eb, int N, int K
) {
    const int mt = (int)blockIdx.x;
    if (mt * 16 >= N) return;
    const D2bFetchBf12 f{ W12, esc_kv, __ldg(esc_off + mt), __ldg(esc_off + mt + 1), eb, mt, K >> 5 };
    d2b_pack_tile_body(w2, s2, mt, N, K, f);
}

// 1c. GPU 2-bit Lloyd-Max packer from MMA-repacked FP8
extern "C" __global__ __launch_bounds__(512) void pack_2bit_from_fp8_b(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale, int N, int K
) {
    const int mt = (int)blockIdx.x;
    if (mt * 16 >= N) return;
    const int sub = (int)threadIdx.x >> 5;
    const int row = mt * 16 + sub;
    const float rs = (row < N) ? __ldg(RowScale + row) : 0.0f;
    const D2bFetchFp8 f{ reinterpret_cast<const uint2*>(Wt), rs, mt, K >> 4 };
    d2b_pack_tile_body(w2, s2, mt, N, K, f);
}

// 1d. GPU 2-bit Lloyd-Max packer from raw row-major BF16
extern "C" __global__ __launch_bounds__(512) void pack_2bit_from_bf16_b(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    const uint16_t* __restrict__ W, int N, int K
) {
    const int mt = (int)blockIdx.x;
    if (mt * 16 >= N) return;
    const D2bFetchBf16 f{ W, mt, K };
    d2b_pack_tile_body(w2, s2, mt, N, K, f);
}

// 1e. GPU 2-bit Lloyd-Max packer from native OCP MXFP8 (`W::Mx8` unified k32 panels + UE8M0 scales)
extern "C" __global__ __launch_bounds__(512) void pack_2bit_from_mx8_b(
    uint32_t* __restrict__ w2, float* __restrict__ s2,
    const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc, int N, int K
) {
    const int mt = (int)blockIdx.x;
    if (mt * 16 >= N) return;
    const D2bFetchMx8 f{ We, Sc, mt, K >> 5 };
    d2b_pack_tile_body(w2, s2, mt, N, K, f);
}

// 2a. Tensor-Core 2-bit Full-Vocab Screen GEMM (`1 <= M <= 16` per y-tile; handles arbitrary M via gridDim.y)
//     Grid: ((ntiles + 3) / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void draft_lm_head_2bit_screen_b(
    const uint32_t* __restrict__ w2,
    const float* __restrict__ s2,
    const uint16_t* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int N
) {
    const int ntiles = (N + 15) >> 4;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tile = (int)blockIdx.x * 4 + warp;
    if (tile >= ntiles) return;

    const int m_base = (int)blockIdx.y * 16;
    const int m_rem  = min(16, M - m_base);
    if (m_rem <= 0) return;

    const int G  = K >> 5;
    const int ta = m_base + min(gid, m_rem - 1);
    const int tb = m_base + min(gid + 8, m_rem - 1);
    const uint16_t* xa_base = X + (size_t)ta * (size_t)K + 8 * tig;
    const uint16_t* xb_base = X + (size_t)tb * (size_t)K + 8 * tig;
    const uint32_t* wt = w2 + (size_t)tile * (size_t)G * 32;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    uint32_t qw_cur = d2b_ldw_u32(wt + lane);
    uint4 xa_cur = bf12_lda4(xa_base);
    uint4 xb_cur = (m_rem > 8) ? bf12_lda4(xb_base) : xa_cur;

    for (int g = 0; g < G; ++g) {
        uint32_t qw_nxt = 0u;
        uint4 xa_nxt = xa_cur, xb_nxt = xb_cur;
        if (g + 1 < G) {
            qw_nxt = d2b_ldw_u32(wt + (size_t)(g + 1) * 32 + lane);
            xa_nxt = bf12_lda4(xa_base + (g + 1) * 32);
            if (m_rem > 8) xb_nxt = bf12_lda4(xb_base + (g + 1) * 32);
        }
        const uint4 w0 = d2b_unpack8_bf16(qw_cur & 0xFFFFu);
        const uint4 w1 = d2b_unpack8_bf16(qw_cur >> 16);
        bf12_mma_group(acc0, xa_cur, xb_cur, w0);
        bf12_mma_group(acc1, xa_cur, xb_cur, w1);
        qw_cur = qw_nxt;
        xa_cur = xa_nxt;
        xb_cur = xb_nxt;
    }

    const int r_a = m_base + gid;
    const int r_b = m_base + gid + 8;
    const int n0  = tile * 16 + 2 * tig;
    const int n1  = n0 + 1;
    const int n2  = tile * 16 + 8 + 2 * tig;
    const int n3  = n2 + 1;
    const float sc0 = (n0 < N) ? __ldg(s2 + n0) : 0.f;
    const float sc1 = (n1 < N) ? __ldg(s2 + n1) : 0.f;
    const float sc2 = (n2 < N) ? __ldg(s2 + n2) : 0.f;
    const float sc3 = (n3 < N) ? __ldg(s2 + n3) : 0.f;

    if (r_a < M) {
        if (n0 < N) Y[(size_t)r_a * (size_t)N + n0] = __float2bfloat16_rn(acc0[0] * sc0);
        if (n1 < N) Y[(size_t)r_a * (size_t)N + n1] = __float2bfloat16_rn(acc0[1] * sc1);
        if (n2 < N) Y[(size_t)r_a * (size_t)N + n2] = __float2bfloat16_rn(acc1[0] * sc2);
        if (n3 < N) Y[(size_t)r_a * (size_t)N + n3] = __float2bfloat16_rn(acc1[1] * sc3);
    }
    if (r_b < M) {
        if (n0 < N) Y[(size_t)r_b * (size_t)N + n0] = __float2bfloat16_rn(acc0[2] * sc0);
        if (n1 < N) Y[(size_t)r_b * (size_t)N + n1] = __float2bfloat16_rn(acc0[3] * sc1);
        if (n2 < N) Y[(size_t)r_b * (size_t)N + n2] = __float2bfloat16_rn(acc1[2] * sc2);
        if (n3 < N) Y[(size_t)r_b * (size_t)N + n3] = __float2bfloat16_rn(acc1[3] * sc3);
    }
}

// 2b. Single-Pass N32 Tensor-Core 2-bit Full-Vocab Screen GEMM (32 rows per grid.y slice, reads `w2` ONCE!)
//     Grid: ((ntiles + 3) / 4, (M + 31) / 32, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void draft_lm_head_2bit_screen_n32_b(
    const uint32_t* __restrict__ w2,
    const float* __restrict__ s2,
    const uint16_t* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int N
) {
    const int ntiles = (N + 15) >> 4;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tile = (int)blockIdx.x * 4 + warp;
    const int row0 = (int)blockIdx.y * 32;
    const int rem  = M - row0;
    if (tile >= ntiles || rem <= 0) return;

    const int G   = K >> 5;
    const int ta0 = row0 + min(gid,      rem - 1);
    const int tb0 = row0 + min(gid + 8,  rem - 1);
    const int ta1 = row0 + min(gid + 16, rem - 1);
    const int tb1 = row0 + min(gid + 24, rem - 1);
    const uint16_t* xa0_b = X + (size_t)ta0 * (size_t)K + 8 * tig;
    const uint16_t* xb0_b = X + (size_t)tb0 * (size_t)K + 8 * tig;
    const uint16_t* xa1_b = X + (size_t)ta1 * (size_t)K + 8 * tig;
    const uint16_t* xb1_b = X + (size_t)tb1 * (size_t)K + 8 * tig;
    const uint32_t* wt = w2 + (size_t)tile * (size_t)G * 32;

    float a00[4] = {0.f, 0.f, 0.f, 0.f}, a01[4] = {0.f, 0.f, 0.f, 0.f};
    float a10[4] = {0.f, 0.f, 0.f, 0.f}, a11[4] = {0.f, 0.f, 0.f, 0.f};

    uint32_t qw_cur = d2b_ldw_u32(wt + lane);
    for (int g = 0; g < G; ++g) {
        uint32_t qw_nxt = (g + 1 < G) ? d2b_ldw_u32(wt + (size_t)(g + 1) * 32 + lane) : 0u;
        const uint4 w0 = d2b_unpack8_bf16(qw_cur & 0xFFFFu);
        const uint4 w1 = d2b_unpack8_bf16(qw_cur >> 16);
        const int off = g * 32;
        const uint4 xa0 = bf12_lda4(xa0_b + off);
        const uint4 xb0 = (rem > 8) ? bf12_lda4(xb0_b + off) : xa0;
        bf12_mma_group(a00, xa0, xb0, w0);
        bf12_mma_group(a01, xa0, xb0, w1);
        if (rem > 16) {
            const uint4 xa1 = bf12_lda4(xa1_b + off);
            const uint4 xb1 = (rem > 24) ? bf12_lda4(xb1_b + off) : xa1;
            bf12_mma_group(a10, xa1, xb1, w0);
            bf12_mma_group(a11, xa1, xb1, w1);
        }
        qw_cur = qw_nxt;
    }

    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 1;
    const int n2 = tile * 16 + 8 + 2 * tig;
    const int n3 = n2 + 1;
    const float sc0 = (n0 < N) ? __ldg(s2 + n0) : 0.f;
    const float sc1 = (n1 < N) ? __ldg(s2 + n1) : 0.f;
    const float sc2 = (n2 < N) ? __ldg(s2 + n2) : 0.f;
    const float sc3 = (n3 < N) ? __ldg(s2 + n3) : 0.f;

    auto emit = [&](int r, float v0, float v1, float v2, float v3) {
        if (r < M) {
            if (n0 < N) Y[(size_t)r * (size_t)N + n0] = __float2bfloat16_rn(v0 * sc0);
            if (n1 < N) Y[(size_t)r * (size_t)N + n1] = __float2bfloat16_rn(v1 * sc1);
            if (n2 < N) Y[(size_t)r * (size_t)N + n2] = __float2bfloat16_rn(v2 * sc2);
            if (n3 < N) Y[(size_t)r * (size_t)N + n3] = __float2bfloat16_rn(v3 * sc3);
        }
    };
    emit(row0 + gid,      a00[0], a00[1], a01[0], a01[1]);
    emit(row0 + gid + 8,  a00[2], a00[3], a01[2], a01[3]);
    emit(row0 + gid + 16, a10[0], a10[1], a11[0], a11[1]);
    emit(row0 + gid + 24, a10[2], a10[3], a11[2], a11[3]);
}

// 2c. Single-Pass N64 Tensor-Core 2-bit Full-Vocab Screen GEMM (64 rows per grid.y slice, reads `w2` ONCE!)
//     Grid: ((ntiles + 3) / 4, (M + 63) / 64, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void draft_lm_head_2bit_screen_n64_b(
    const uint32_t* __restrict__ w2,
    const float* __restrict__ s2,
    const uint16_t* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int N
) {
    const int ntiles = (N + 15) >> 4;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tile = (int)blockIdx.x * 4 + warp;
    const int row0 = (int)blockIdx.y * 64;
    const int rem  = M - row0;
    if (tile >= ntiles || rem <= 0) return;

    const int G = K >> 5;
    const uint32_t* wt = w2 + (size_t)tile * (size_t)G * 32;

    float a[4][2][4];
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[cg][h][r] = 0.f;

    uint32_t qw_cur = d2b_ldw_u32(wt + lane);
    for (int g = 0; g < G; ++g) {
        uint32_t qw_nxt = (g + 1 < G) ? d2b_ldw_u32(wt + (size_t)(g + 1) * 32 + lane) : 0u;
        const uint4 w0 = d2b_unpack8_bf16(qw_cur & 0xFFFFu);
        const uint4 w1 = d2b_unpack8_bf16(qw_cur >> 16);
        const size_t k_off = (size_t)g * 32 + 8 * tig;
        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
            const int b_base = cg * 16;
            const int b_rem  = rem - b_base;
            if (b_rem <= 0) break;
            const int ta = row0 + b_base + min(gid, min(16, b_rem) - 1);
            const int tb = row0 + b_base + ((b_rem > 8) ? min(gid + 8, min(16, b_rem) - 1) : 0);
            const uint4 xa = bf12_lda4(X + (size_t)ta * (size_t)K + k_off);
            const uint4 xb = (b_rem > 8) ? bf12_lda4(X + (size_t)tb * (size_t)K + k_off) : xa;
            bf12_mma_group(a[cg][0], xa, xb, w0);
            bf12_mma_group(a[cg][1], xa, xb, w1);
        }
        qw_cur = qw_nxt;
    }

    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 1;
    const int n2 = tile * 16 + 8 + 2 * tig;
    const int n3 = n2 + 1;
    const float sc0 = (n0 < N) ? __ldg(s2 + n0) : 0.f;
    const float sc1 = (n1 < N) ? __ldg(s2 + n1) : 0.f;
    const float sc2 = (n2 < N) ? __ldg(s2 + n2) : 0.f;
    const float sc3 = (n3 < N) ? __ldg(s2 + n3) : 0.f;

    auto emit = [&](int r, float v0, float v1, float v2, float v3) {
        if (r < M) {
            if (n0 < N) Y[(size_t)r * (size_t)N + n0] = __float2bfloat16_rn(v0 * sc0);
            if (n1 < N) Y[(size_t)r * (size_t)N + n1] = __float2bfloat16_rn(v1 * sc1);
            if (n2 < N) Y[(size_t)r * (size_t)N + n2] = __float2bfloat16_rn(v2 * sc2);
            if (n3 < N) Y[(size_t)r * (size_t)N + n3] = __float2bfloat16_rn(v3 * sc3);
        }
    };
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        const int r_base = row0 + cg * 16;
        emit(r_base + gid,     a[cg][0][0], a[cg][0][1], a[cg][1][0], a[cg][1][1]);
        emit(r_base + gid + 8, a[cg][0][2], a[cg][0][3], a[cg][1][2], a[cg][1][3]);
    }
}

// 3. Single-Pass Vectorized Strided Top-512 Shortlist Extractor (`256 threads x top-2 = 512 cands/row`)
//    Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_shortlist_512_b(
    const __nv_bfloat16* __restrict__ logits_2bit,
    int* __restrict__ shortlist_ids,
    int M, int N
) {
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16* row = logits_2bit + (size_t)r * (size_t)N;

    float v0 = -1e30f, v1 = -1e30f;
    int i0 = -1, i1 = -1;

    auto push = [&](float v, int idx) {
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (v > v1) {
            v1 = v;  i1 = idx;
        }
    };

    if ((((uintptr_t)row) & 15u) == 0u) {
        const int n_vec = N >> 3;
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        for (int vi = tid; vi < n_vec; vi += 256) {
            const uint4 q = __ldg(r4 + vi);
            const int base = vi << 3;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
            push(f0.x, base + 0); push(f0.y, base + 1);
            push(f1.x, base + 2); push(f1.y, base + 3);
            push(f2.x, base + 4); push(f2.y, base + 5);
            push(f3.x, base + 6); push(f3.y, base + 7);
        }
        for (int idx = (n_vec << 3) + tid; idx < N; idx += 256) {
            push(__bfloat162float(__ldg(row + idx)), idx);
        }
    } else {
        for (int idx = tid; idx < N; idx += 256) {
            push(__bfloat162float(__ldg(row + idx)), idx);
        }
    }
    shortlist_ids[(size_t)r * 512 + tid * 2 + 0] = i0;
    shortlist_ids[(size_t)r * 512 + tid * 2 + 1] = i1;
}

__device__ __forceinline__ float d2b_dot2_fp4_bf16(uint32_t byte_pair, uint32_t sc_h2, const uint16_t* x2) {
    uint32_t h2;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(h2) : "r"(byte_pair));
    const __half2 m = __hmul2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&sc_h2));
    const float2 wf = __half22float2(m);
    const uint32_t xp = __ldg(reinterpret_cast<const uint32_t*>(x2));
    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp));
    return fmaf(wf.x, xf.x, wf.y * xf.y);
}

__device__ __forceinline__ float d2b_dot8_bf16_u4(uint4 w, const uint16_t* x8) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x8));
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    float a = fmaf(w0.x, x0.x, w0.y * x0.y);
    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
    return fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
}

// 4a. Exact MMA-NVFP4 Rescore of 512 Shortlist Candidates per Draft Row (~20 us!)
//     Grid: (M, 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_rescore_nvfp4_b(
    const uint8_t* __restrict__ Wt,
    const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs,
    const uint16_t* __restrict__ X,
    const int* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals,
    int M, int K, int N
) {
    const int r    = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c    = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int mt    = cid >> 4;
    const int sub   = cid & 15;
    const int half  = sub >> 3;
    const int r_g   = sub & 7;
    const int kb_g  = lane >> 2;
    const int t     = lane & 3;
    const int tlane = r_g * 4 + t;
    const int nblk  = K >> 4;

    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const uint16_t* xr   = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int kb = kb_g; kb < nblk; kb += 8) {
        const long long tile = (long long)mt * nblk + kb;
        const uint32_t wq = __ldg(Wt32 + tile * 32 + tlane);
        const uint32_t sb = __ldg(Sct + tile * 16 + sub);
        uint32_t sc_h2;
        const uint16_t sp = (uint16_t)((sb & 0xFFu) | ((sb & 0xFFu) << 8));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sc_h2) : "h"(sp));
        const uint32_t b_lo = half ? ((wq >> 8) & 0xFFu)  : (wq & 0xFFu);
        const uint32_t b_hi = half ? ((wq >> 24) & 0xFFu) : ((wq >> 16) & 0xFFu);
        const int col0 = (kb << 4) + (t << 1);
        sum += d2b_dot2_fp4_bf16(b_lo, sc_h2, xr + col0);
        sum += d2b_dot2_fp4_bf16(b_hi, sc_h2, xr + col0 + 8);
    }
    sum = d2b_warp_sum(sum) * __ldg(gs + mt);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// 4b. Exact Lossless BF12 Rescore of 512 Shortlist Candidates per Draft Row (~25 us!)
//     Grid: (M, 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_rescore_bf12_b(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const uint16_t* __restrict__ X,
    const int* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals,
    int M, int K, int N
) {
    const int r    = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c    = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int G     = K >> 5;
    const int mt    = cid >> 4;
    const int sub   = cid & 15;
    const int half  = sub >> 3;
    const int r_g   = sub & 7;
    const int g_grp = lane >> 2;
    const int tig   = lane & 3;
    const int tlane = r_g * 4 + tig;

    const int e0 = __ldg(esc_off + mt);
    const int e1 = __ldg(esc_off + mt + 1);
    const uint8_t* wt  = W12 + (size_t)mt * (size_t)G * 768;
    const uint16_t* xr = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int g = g_grp; g < G; g += 8) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + tlane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + tlane * 8));
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)tlane << 3);
        const uint4 w8 = half
            ? bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u)
            : bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
        sum += d2b_dot8_bf16_u4(w8, xr + g * 32 + 8 * tig);
    }
    sum = d2b_warp_sum(sum);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// 4c. Exact MMA-FP8 Rescore of 512 Shortlist Candidates per Draft Row
//     Grid: (M, 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_rescore_fp8_b(
    const uint8_t* __restrict__ Wt,
    const float* __restrict__ RowScale,
    const uint16_t* __restrict__ X,
    const int* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals,
    int M, int K, int N
) {
    const int r    = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c    = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int mt    = cid >> 4;
    const int sub   = cid & 15;
    const int half  = sub >> 3;
    const int r_g   = sub & 7;
    const int kb_g  = lane >> 2;
    const int t     = lane & 3;
    const int tlane = r_g * 4 + t;
    const int nblk  = K >> 4;

    const uint2* Wt64  = reinterpret_cast<const uint2*>(Wt);
    const uint16_t* xr = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int kb = kb_g; kb < nblk; kb += 8) {
        const uint2 w = __ldg(Wt64 + ((long long)mt * nblk + kb) * 32 + tlane);
        const uint16_t p0 = (uint16_t)(half ? (w.x >> 16) : (w.x & 0xFFFFu));
        const uint16_t p1 = (uint16_t)(half ? (w.y >> 16) : (w.y & 0xFFFFu));
        uint32_t h0, h1;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(p0));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(p1));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const int col0 = (kb << 4) + (t << 1);
        const uint32_t x0p = __ldg(reinterpret_cast<const uint32_t*>(xr + col0));
        const uint32_t x1p = __ldg(reinterpret_cast<const uint32_t*>(xr + col0 + 8));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0p));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1p));
        sum = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, sum));
        sum = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, sum));
    }
    sum = d2b_warp_sum(sum) * __ldg(RowScale + cid);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// 4e. Exact OCP MXFP8 (`W::Mx8`) Rescore of 512 Shortlist Candidates per Draft Row
//     Grid: (M, 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_rescore_mx8_b(
    const uint8_t* __restrict__ We,
    const uint8_t* __restrict__ Sc,
    const uint16_t* __restrict__ X,
    const int* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals,
    int M, int K, int N
) {
    const int r    = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c    = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int mt     = cid >> 4;
    const int sub    = cid & 15;
    const int row_g  = sub & 7;
    const int hi_row = sub >> 3;
    const int kb_g   = lane >> 2;
    const int t      = lane & 3;
    const int pl     = row_g * 4 + t;
    const int nk32   = K >> 5;

    const uint32_t* We32 = reinterpret_cast<const uint32_t*>(We);
    const uint16_t* xr   = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int kb = kb_g; kb < nk32; kb += 8) {
        const long long pan = (long long)mt * nk32 + kb;
        const uint32_t w0 = __ldg(We32 + pan * 128 + pl * 4 + hi_row);
        const uint32_t w1 = __ldg(We32 + pan * 128 + pl * 4 + 2 + hi_row);
        const float sc = ue8m0_to_f32(__ldg(Sc + pan * 16 + sub));

        uint32_t h0, h1, h2, h3;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t)(w0 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t)(w0 >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)(w1 & 0xFFFFu)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((uint16_t)(w1 >> 16)));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));

        const int c0 = (kb << 5) + (t << 2);
        const uint2 x0u = __ldg(reinterpret_cast<const uint2*>(xr + c0));
        const uint2 x1u = __ldg(reinterpret_cast<const uint2*>(xr + c0 + 16));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0u.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0u.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1u.x));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1u.y));

        float loc = fmaf(f0.x, x0.x, f0.y * x0.y);
        loc = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, loc));
        loc = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, loc));
        loc = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, loc));
        sum = fmaf(loc, sc, sum);
    }
    sum = d2b_warp_sum(sum);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// 4d. Exact BF16 Rescore of 512 Shortlist Candidates per Draft Row
//     Grid: (M, 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_rescore_bf16_b(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    const int* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals,
    int M, int K, int N
) {
    const int r    = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c    = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const uint16_t* wr = W + (size_t)cid * (size_t)K;
    const uint16_t* xr = X + (size_t)r * (size_t)K;
    float sum = 0.0f;
    for (int col = lane * 8; col < K; col += 256) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + col));
        sum += d2b_dot8_bf16_u4(wv, xr + col);
    }
    sum = d2b_warp_sum(sum);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// 5a. Exact Deterministic Argmax over 512 Rescored Shortlist Candidates (MTP draft head, ~1.5 us!)
//     Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_shortlist_argmax_b(
    int* __restrict__ out_tok,
    const int* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_vals,
    int M
) {
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int id0 = shortlist_ids[(size_t)r * 512 + tid * 2 + 0];
    const int id1 = shortlist_ids[(size_t)r * 512 + tid * 2 + 1];
    const float v0 = (id0 >= 0) ? shortlist_vals[(size_t)r * 512 + tid * 2 + 0] : -1e30f;
    const float v1 = (id1 >= 0) ? shortlist_vals[(size_t)r * 512 + tid * 2 + 1] : -1e30f;
    const unsigned long long k0 = (id0 >= 0) ? d2b_pack_f32_id(v0, (uint32_t)id0) : 0ULL;
    const unsigned long long k1 = (id1 >= 0) ? d2b_pack_f32_id(v1, (uint32_t)id1) : 0ULL;
    unsigned long long best = (k0 >= k1) ? k0 : k1;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (o > best) best = o;
    }
    __shared__ unsigned long long sh[8];
    if (lane == 0) sh[warp] = best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gbest = sh[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sh[w] > gbest) gbest = sh[w];
        out_tok[r] = (gbest != 0ULL) ? (int)(0xFFFFFFFFu - (uint32_t)(gbest & 0xFFFFFFFFull)) : 0;
    }
}

// 5b. Exact Descending Top-K (`K <= 64`) over 512 Rescored Shortlist Candidates (DFlash2 head, ~3 us!)
//     Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_shortlist_topk_b(
    float* __restrict__ out_vals,
    unsigned int* __restrict__ out_ids,
    const int* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_vals,
    int M, int k_cands
) {
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;

    __shared__ unsigned long long sk[512];
    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    const int id0 = shortlist_ids[(size_t)r * 512 + c0];
    const int id1 = shortlist_ids[(size_t)r * 512 + c1];
    sk[c0] = (id0 >= 0) ? d2b_pack_f32_id(shortlist_vals[(size_t)r * 512 + c0], (uint32_t)id0) : 0ULL;
    sk[c1] = (id1 >= 0) ? d2b_pack_f32_id(shortlist_vals[(size_t)r * 512 + c1], (uint32_t)id1) : 0ULL;
    __syncthreads();

    bitonic_sort_desc_u64<512>(sk);

    if (tid < k_cands) {
        const unsigned long long pk = sk[tid];
        if (pk != 0ULL) {
            out_vals[(size_t)r * (size_t)k_cands + tid] = d2b_okey_to_f32((uint32_t)(pk >> 32));
            out_ids[(size_t)r * (size_t)k_cands + tid]  = 0xFFFFFFFFu - (uint32_t)(pk & 0xFFFFFFFFull);
        } else {
            out_vals[(size_t)r * (size_t)k_cands + tid] = -1e30f;
            out_ids[(size_t)r * (size_t)k_cands + tid]  = 0u;
        }
    }
}
