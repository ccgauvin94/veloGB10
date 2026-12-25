// =============================================================================
// Lossless `bf12` (`16b -> 12b`, exact -25.0% VRAM/DRAM, 0-ULP bit-identical to BF16)
// SM121a kernels for `GpuModel` dense projections, `lm_head`, stacked MoE, and PLE:
//   - gemm_bf12_b / gemm_bf12_f32_b : B32-native dense/lm_head GEMM (B=1..16, binv exact)
//   - dequant_bf12_tiled_b          : Exact 0-ULP unpack to BF16 scratch for cuBLAS prefill
//   - moe_bf12_gu_silu_b            : Tile-grouped fused Gate+Up+SiLU*Up MoE (B=1..256)
//   - moe_bf12_down_b               : Tile-grouped Down MoE -> FP32 pair_out (zero atomics)
//   - ple_gather_bf12_b             : Exact 0-ULP 192B/row PLE gather (40.96 GB -> 30.76 GB)
//
// Zero `.local` PTX spills; 100% CUDA-graph safe; 0.0000000 batch invariant.
// =============================================================================
#pragma once

__device__ __forceinline__ unsigned long long bf12_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 bf12_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 bf12_ldw2(const void* p) {
    uint2 v;
    const unsigned long long pol = bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 bf12_lda4(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ bool bf12_has_esc(uint32_t e) {
    const uint32_t x = e & (e >> 1);
    return ((x & (x >> 2)) & 0x11111111u) != 0u;
}
__device__ __forceinline__ uint32_t bf12_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t bf12_lop3_sel80(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ uint32_t bf12_dec2(uint32_t sm2, uint32_t nib2, uint32_t eb) {
    const uint32_t c0 = nib2 & 0xFu, c1 = (nib2 >> 4) & 0xFu;
    const uint32_t e0 = c0 ? (eb + c0 - 1u) : 0u;
    const uint32_t e1 = c1 ? (eb + c1 - 1u) : 0u;
    const uint32_t s0 = sm2 & 0xFFu, s1 = (sm2 >> 8) & 0xFFu;
    const uint32_t b0 = ((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu);
    const uint32_t b1 = ((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu);
    return b0 | (b1 << 16);
}
// Branchless 4-lane SWAR + PRMT/LOP3(0xE4) exact 0-ULP BF12 unpacker (ST-PTX-023).
// Invariant: eb in 1..=241 => eb_m1 in 0..=240 => eb_m1 + c <= 255 (zero byte carry).
// Bit-for-bit identical to 4x bf12_dec2 for all 65,536 BF16 patterns incl. -0.0 and subnormals.
__device__ __forceinline__ uint4 bf12_dec8_swar(uint2 sm, uint32_t e_nib, uint32_t eb) {
    const uint32_t eb_m1   = eb - 1u;
    const uint32_t lo_nibs = e_nib & 0x0F0F0F0Fu;
    const uint32_t hi_nibs = (e_nib >> 4) & 0x0F0F0F0Fu;
    const uint32_t nz_lo   = ((lo_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t nz_hi   = ((hi_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t exp_lo  = nz_lo * eb_m1 + lo_nibs;
    const uint32_t exp_hi  = nz_hi * eb_m1 + hi_nibs;

    const uint32_t sm_even = bf12_prmt(sm.x, sm.y, 0x6420u);
    const uint32_t sm_odd  = bf12_prmt(sm.x, sm.y, 0x7531u);

    const uint32_t ev_hi = bf12_lop3_sel80(sm_even, exp_lo >> 1);
    const uint32_t ev_lo = bf12_lop3_sel80(exp_lo << 7, sm_even);
    const uint32_t od_hi = bf12_lop3_sel80(sm_odd,  exp_hi >> 1);
    const uint32_t od_lo = bf12_lop3_sel80(exp_hi << 7, sm_odd);

    const uint32_t b_ev02 = bf12_prmt(ev_lo, ev_hi, 0x5140u);
    const uint32_t b_ev46 = bf12_prmt(ev_lo, ev_hi, 0x7362u);
    const uint32_t b_od13 = bf12_prmt(od_lo, od_hi, 0x5140u);
    const uint32_t b_od57 = bf12_prmt(od_lo, od_hi, 0x7362u);

    uint4 o;
    o.x = bf12_prmt(b_ev02, b_od13, 0x5410u);
    o.y = bf12_prmt(b_ev02, b_od13, 0x7632u);
    o.z = bf12_prmt(b_ev46, b_od57, 0x5410u);
    o.w = bf12_prmt(b_ev46, b_od57, 0x7632u);
    return o;
}
__device__ __forceinline__ uint16_t bf12_esc_find_u32(
    const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk < key) lo = mid + 1;
        else if (mk > key) hi = mid;
        else return (uint16_t)(kv & 0xFFFFu);
    }
    return 0;
}
__device__ __forceinline__ uint16_t bf12_esc_find_u64(
    const uint64_t* __restrict__ esc, int lo, int hi, uint64_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint64_t mk = kv >> 16;
        if (mk < key) lo = mid + 1;
        else if (mk > key) hi = mid;
        else return (uint16_t)(kv & 0xFFFFu);
    }
    return 0;
}
__device__ __forceinline__ uint4 bf12_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o = bf12_dec8_swar(sm, e_nib, eb);
    if (__builtin_expect(bf12_has_esc(e_nib), 0)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)bf12_esc_find_u32(esc, e0, e1, key_base + (uint32_t)j);
                if (j == 0)      o.x = (o.x & 0xFFFF0000u) | raw;
                else if (j == 1) o.x = (o.x & 0x0000FFFFu) | (raw << 16);
                else if (j == 2) o.y = (o.y & 0xFFFF0000u) | raw;
                else if (j == 3) o.y = (o.y & 0x0000FFFFu) | (raw << 16);
                else if (j == 4) o.z = (o.z & 0xFFFF0000u) | raw;
                else if (j == 5) o.z = (o.z & 0x0000FFFFu) | (raw << 16);
                else if (j == 6) o.w = (o.w & 0xFFFF0000u) | raw;
                else             o.w = (o.w & 0x0000FFFFu) | (raw << 16);
            }
        }
    }
    return o;
}
__device__ __forceinline__ void bf12_mma_step(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bf12_mma_group(
    float acc[4], const uint4 xa, const uint4 xb, const uint4 w
) {
    bf12_mma_step(acc, xa.x, xb.x, xa.y, xb.y, w.x, w.y);
    bf12_mma_step(acc, xa.z, xb.z, xa.w, xb.w, w.z, w.w);
}

// =============================================================================
// 1. Dense / lm_head B32-native `bf12` GEMM (`gemm_bf12_b` / `gemm_bf12_f32_b`)
//    C[b, m] = sum_k X[b, k] * W[m, k] for b in [0, N), m in [0, M).
//    Grid: (ceil(ntiles / 2), ceil(N / 16), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
//    Requires K % 32 == 0. 0-ULP weights, 0.0000000 batch invariant across N=1..16.
// =============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void gemm_bf12_body(
    void* __restrict__ C_raw,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X_bf,
    int M, int K, int N, int ntiles
) {
    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const bool live = tile < ntiles;

    const int b_base = blockIdx.y * 16;
    const int b_rem  = min(16, N - b_base);
    if (b_rem <= 0) return;

    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int G  = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = b_base + min(gid, b_rem - 1);
        const int tb = b_base + ((b_rem > 8) ? min(gid + 8, b_rem - 1) : 0);
        const uint16_t* X  = reinterpret_cast<const uint16_t*>(X_bf);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const int e0 = __ldg(esc_off + tile);
        const int e1 = __ldg(esc_off + tile + 1);
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        int g = g0;
        for (; g + 2 <= g1; g += 2) {
            uint4 sm[2];
            uint2 en[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint8_t* bg = wt + (size_t)(g + u) * 768;
                sm[u] = bf12_ldw4(bg + lane * 16);
                en[u] = bf12_ldw2(bg + 512 + lane * 8);
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 a = bf12_lda4(xa + (g + u) * 32);
                const uint4 b = (b_rem > 8) ? bf12_lda4(xb + (g + u) * 32) : a;
                const uint32_t kb = ((uint32_t)(g + u) << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb, esc_kv, e0, e1, kb);
                const uint4 b1 = bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb, esc_kv, e0, e1, kb | 256u);
                bf12_mma_group(acc[0], a, b, b0);
                bf12_mma_group(acc[1], a, b, b1);
            }
        }
        for (; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (b_rem > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = tile * 16 + 8 * h + 2 * tig;
        float s0 = red[warp][lane][h * 4 + 0];
        float s1 = red[warp][lane][h * 4 + 1];
        float s2 = red[warp][lane][h * 4 + 2];
        float s3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 += red[warp + j][lane][h * 4 + 0];
            s1 += red[warp + j][lane][h * 4 + 1];
            s2 += red[warp + j][lane][h * 4 + 2];
            s3 += red[warp + j][lane][h * 4 + 3];
        }
        if (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_raw);
            if (gid < b_rem) {
                const size_t base = (size_t)(b_base + gid) * M + col0;
                if (col0 < M)     C[base]     = s0;
                if (col0 + 1 < M) C[base + 1] = s1;
            }
            if (gid + 8 < b_rem) {
                const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                if (col0 < M)     C[base]     = s2;
                if (col0 + 1 < M) C[base + 1] = s3;
            }
        } else {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
            if (gid < b_rem) {
                const size_t base = (size_t)(b_base + gid) * M + col0;
                if (col0 < M)     C[base]     = f2b(s0);
                if (col0 + 1 < M) C[base + 1] = f2b(s1);
            }
            if (gid + 8 < b_rem) {
                const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                if (col0 < M)     C[base]     = f2b(s2);
                if (col0 + 1 < M) C[base + 1] = f2b(s3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_bf12_b(
    __nv_bfloat16* __restrict__ C,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X,
    int M, int K, int N, int ntiles
) {
    gemm_bf12_body<false>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_bf12_f32_b(
    float* __restrict__ C,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X,
    int M, int K, int N, int ntiles
) {
    gemm_bf12_body<true>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

// =============================================================================
// 1b. Split-K `bf12` GEMM for narrow-M shapes (e.g. Qwen4 hc_down outn=256/inn=8192,
//     outn=512..4096) where plain `gemm_bf12_b` launches only 8..128 blocks and leaves
//     most SMs idle on both 48-SM GB10 and 84..188-SM discrete Blackwell GPUs.
//     Pass 1 (`gemm_bf12_splitk_b`): Grid (ntiles, nsplit, 1), Block (128, 1, 1) -> 1 tile, KS=4.
//     Pass 2 (`gemm_bf12_splitk_reduce[_f32]_b`): Grid (ntiles, 1, 1), Block (256, 1, 1),
//     fixed-order sp=0..nsplit-1 FP32 sum (0.0000000 batch invariant across N=1..16, 0 spills).
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 6) void gemm_bf12_splitk_b(
    float* __restrict__ P,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X_bf,
    int K, int N, int ntiles, int nsplit
) {
    constexpr int KS = 4;
    __shared__ float red[KS][8][32];

    const int tile = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    if (tile >= ntiles || sp >= nsplit || N <= 0) return;

    const int ks   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    const int G   = K >> 5;
    const int gs0 = (sp * G) / nsplit;
    const int gs1 = ((sp + 1) * G) / nsplit;
    const int ng  = gs1 - gs0;
    const int g0  = gs0 + (ks * ng) / KS;
    const int g1  = gs0 + ((ks + 1) * ng) / KS;

    const int ta = min(gid, N - 1);
    const int tb = (N > 8) ? min(gid + 8, N - 1) : 0;
    const uint16_t* X  = reinterpret_cast<const uint16_t*>(X_bf);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    int g = g0;
    for (; g + 2 <= g1; g += 2) {
        uint4 sm[2];
        uint2 en[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint8_t* bg = wt + (size_t)(g + u) * 768;
            sm[u] = bf12_ldw4(bg + lane * 16);
            en[u] = bf12_ldw2(bg + 512 + lane * 8);
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 a = bf12_lda4(xa + (g + u) * 32);
            const uint4 b = (N > 8) ? bf12_lda4(xb + (g + u) * 32) : a;
            const uint32_t kb = ((uint32_t)(g + u) << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }
    for (; g < g1; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = bf12_ldw4(bg + lane * 16);
        const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
        const uint4 a  = bf12_lda4(xa + g * 32);
        const uint4 b  = (N > 8) ? bf12_lda4(xb + g * 32) : a;
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
        const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
        bf12_mma_group(acc[0], a, b, b0);
        bf12_mma_group(acc[1], a, b, b1);
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[ks][h * 4 + r][lane] = acc[h][r];
    __syncthreads();

    float* dst = P + ((size_t)tile * (size_t)nsplit + (size_t)sp) * 256ull;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int out_idx = threadIdx.x + pass * 128;
        const int l = out_idx & 31;
        const int v = out_idx >> 5;
        const float s = ((red[0][v][l] + red[1][v][l]) + red[2][v][l]) + red[3][v][l];
        dst[out_idx] = s;
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void gemm_bf12_splitk_reduce_body(
    void* __restrict__ C_raw,
    const float* __restrict__ P,
    int M, int N, int nsplit
) {
    const int tile = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const float* src = P + (size_t)tile * (size_t)nsplit * 256ull + tid;
    float sum = 0.0f;
    for (int sp = 0; sp < nsplit; ++sp) sum += src[(size_t)sp * 256ull];

    const int l   = tid & 31;
    const int v   = tid >> 5;
    const int h   = v >> 2;
    const int r   = v & 3;
    const int gid = l >> 2;
    const int tig = l & 3;
    const int row = gid + ((r >= 2) ? 8 : 0);
    const int col = tile * 16 + 8 * h + 2 * tig + (r & 1);
    if (row < N && col < M) {
        if (OUT_F32) {
            reinterpret_cast<float*>(C_raw)[(size_t)row * M + col] = sum;
        } else {
            reinterpret_cast<__nv_bfloat16*>(C_raw)[(size_t)row * M + col] = f2b(sum);
        }
    }
}

extern "C" __global__ void gemm_bf12_splitk_reduce_b(
    __nv_bfloat16* __restrict__ C,
    const float* __restrict__ P,
    int M, int N, int nsplit
) {
    gemm_bf12_splitk_reduce_body<false>(C, P, M, N, nsplit);
}

extern "C" __global__ void gemm_bf12_splitk_reduce_f32_b(
    float* __restrict__ C,
    const float* __restrict__ P,
    int M, int N, int nsplit
) {
    gemm_bf12_splitk_reduce_body<true>(C, P, M, N, nsplit);
}

// Single-weight-read split-K `bf12` GEMM for concurrent batches `N = 17..=32` (3A):
// Decodes `W12` + escape table ONCE across both 16-column halves (`cg = 0, 1`), eliminating 2x
// redundant DRAM weight reads while keeping the exact same fixed-order K split & warp reduce.
// Grid: (ntiles, nsplit, 1), Block: (128, 1, 1) -> 1 tile, KS=4.
extern "C" __global__ __launch_bounds__(128, 4) void gemm_bf12_splitk_n32_b(
    float* __restrict__ P,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X_bf,
    int K, int N, int ntiles, int nsplit
) {
    constexpr int KS = 4;
    __shared__ float red[KS][8][32];

    const int tile = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    if (tile >= ntiles || sp >= nsplit || N <= 0) return;

    const int ks   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    float acc[2][2][4];
    #pragma unroll
    for (int cg = 0; cg < 2; ++cg)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[cg][h][r] = 0.f;

    const int G   = K >> 5;
    const int gs0 = (sp * G) / nsplit;
    const int gs1 = ((sp + 1) * G) / nsplit;
    const int ng  = gs1 - gs0;
    const int g0  = gs0 + (ks * ng) / KS;
    const int g1  = gs0 + ((ks + 1) * ng) / KS;

    const uint16_t* X = reinterpret_cast<const uint16_t*>(X_bf);
    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    const int b_rem0 = min(16, N);
    const int b_rem1 = max(0, min(16, N - 16));
    const int ta0 = min(gid, b_rem0 - 1);
    const int tb0 = (b_rem0 > 8) ? min(gid + 8, b_rem0 - 1) : 0;
    const int ta1 = 16 + min(gid, max(1, b_rem1) - 1);
    const int tb1 = 16 + ((b_rem1 > 8) ? min(gid + 8, b_rem1 - 1) : 0);

    for (int g = g0; g < g1; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = bf12_ldw4(bg + lane * 16);
        const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
        const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
        const size_t k_off = (size_t)g * 32 + 8 * tig;
        {
            const uint4 a = bf12_lda4(X + (size_t)ta0 * K + k_off);
            const uint4 b = (b_rem0 > 8) ? bf12_lda4(X + (size_t)tb0 * K + k_off) : a;
            bf12_mma_group(acc[0][0], a, b, b0);
            bf12_mma_group(acc[0][1], a, b, b1);
        }
        if (b_rem1 > 0) {
            const uint4 a = bf12_lda4(X + (size_t)ta1 * K + k_off);
            const uint4 b = (b_rem1 > 8) ? bf12_lda4(X + (size_t)tb1 * K + k_off) : a;
            bf12_mma_group(acc[1][0], a, b, b0);
            bf12_mma_group(acc[1][1], a, b, b1);
        }
    }

    #pragma unroll
    for (int cg = 0; cg < 2; ++cg) {
        if (cg > 0) __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) red[ks][h * 4 + r][lane] = acc[cg][h][r];
        __syncthreads();
        float* dst = P + (((size_t)tile * (size_t)nsplit + (size_t)sp) * 2ull + (size_t)cg) * 256ull;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int out_idx = threadIdx.x + pass * 128;
            const int l = out_idx & 31;
            const int v = out_idx >> 5;
            dst[out_idx] = ((red[0][v][l] + red[1][v][l]) + red[2][v][l]) + red[3][v][l];
        }
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void gemm_bf12_splitk_reduce_n32_body(
    void* __restrict__ C_raw,
    const float* __restrict__ P,
    int M, int N, int nsplit
) {
    const int tile = (int)blockIdx.x;
    const int cg   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int b_base = cg * 16;
    const int b_rem  = min(16, N - b_base);
    if (b_rem <= 0) return;
    const float* src = P + ((size_t)tile * (size_t)nsplit * 2ull + (size_t)cg) * 256ull + tid;
    float sum = 0.0f;
    for (int sp = 0; sp < nsplit; ++sp) sum += src[(size_t)sp * 512ull];

    const int l   = tid & 31;
    const int v   = tid >> 5;
    const int h   = v >> 2;
    const int r   = v & 3;
    const int gid = l >> 2;
    const int tig = l & 3;
    const int row = gid + ((r >= 2) ? 8 : 0);
    const int col = tile * 16 + 8 * h + 2 * tig + (r & 1);
    if (row < b_rem && col < M) {
        if (OUT_F32) {
            reinterpret_cast<float*>(C_raw)[(size_t)(b_base + row) * M + col] = sum;
        } else {
            reinterpret_cast<__nv_bfloat16*>(C_raw)[(size_t)(b_base + row) * M + col] = f2b(sum);
        }
    }
}

extern "C" __global__ void gemm_bf12_splitk_reduce_n32_b(
    __nv_bfloat16* __restrict__ C, const float* __restrict__ P, int M, int N, int nsplit
) {
    gemm_bf12_splitk_reduce_n32_body<false>(C, P, M, N, nsplit);
}

extern "C" __global__ void gemm_bf12_splitk_reduce_f32_n32_b(
    float* __restrict__ C, const float* __restrict__ P, int M, int N, int nsplit
) {
    gemm_bf12_splitk_reduce_n32_body<true>(C, P, M, N, nsplit);
}

// =============================================================================
// 1c. Fused `bf12` Hyper-Connection Down-Reduce + SiLU/hc + 4-Stream Parallel Up + Mix (2A)
//     Replaces 4 sequential launches per HC site (`gemm_bf12_splitk_reduce_b(down)` + `silu_div_b`
//     + `gemm_bf12_b(up)` + `hc_mix_b`, 320 -> 80 launches/tok) and eliminates all `dd`/`uu` DRAM
//     traffic. Fixed K-split (2 warps/stream x 4 streams in parallel) + fixed stream-sum order
//     -> 0.0000000 batch-invariant across N=1..=16, 0 .local spills.
//     Grid: (h / 16, 1, 1), Block: (256, 1, 1), Dyn SMEM: N * lr * 2 bytes (<= 8 KiB for lr=256).
//     Requires hc == 4, h % 16 == 0, lr % 32 == 0, 1 <= N <= 16.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void hc_up_mix_bf12_b(
    __nv_bfloat16* __restrict__ x_out,
    const uint8_t* __restrict__ W12_up,
    const int* __restrict__ esc_off_up,
    const uint64_t* __restrict__ esc_kv_up,
    uint32_t eb_up,
    const __nv_bfloat16* __restrict__ hn,
    const float* __restrict__ P_down,
    int h, int lr, int N, int nsplit_down
) {
    extern __shared__ uint16_t dd_sh[];
    __shared__ float red[4][2][8][32];

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mt_h = (int)blockIdx.x;
    const int h_tiles = h >> 4;
    const int lr_tiles = lr >> 4;
    const size_t rw = (size_t)h * 4ull;

    // 1) Fixed-order split-K reduce of `P_down[lr_tiles, nsplit_down, 256]` + bf16 boundary + silu(v / 4) -> dd_sh[N, lr].
    // All 256 threads cooperate across `N * lr` elements (16x less serial latency at N=1 than looping `lr_tiles` per thread).
    for (int idx = tid; idx < N * lr; idx += 256) {
        const int row_n = idx / lr;
        const int col_k = idx % lr;
        const int t = col_k >> 4;
        const int col_in_tile = col_k & 15;
        const int hs = col_in_tile >> 3;
        const int tig = (col_in_tile >> 1) & 3;
        const int r = ((row_n >> 3) << 1) | (col_in_tile & 1);
        const int gid = row_n & 7;
        const int tid_p = (((hs << 2) | r) << 5) | ((gid << 2) | tig);
        const float* src = P_down + (size_t)t * (size_t)nsplit_down * 256ull + tid_p;
        float sum = 0.0f;
        for (int sp = 0; sp < nsplit_down; ++sp) sum += src[(size_t)sp * 256ull];
        const float v_bf = b2f(f2b(sum));
        const __nv_bfloat16 dv = f2b(silu_f(v_bf * 0.25f));
        dd_sh[idx] = *reinterpret_cast<const uint16_t*>(&dv);
    }
    __syncthreads();

    // 2) All 4 streams `s = 0..3` run in parallel across the 8 warps (2 warps/stream splitting G = lr/32).
    const int s    = warp >> 1;
    const int ks   = warp & 1;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tile = s * h_tiles + mt_h;
    const int G    = lr >> 5;
    const int g0   = (ks * G) >> 1;
    const int g1   = ((ks + 1) * G) >> 1;

    float acc[2][4];
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[hs][r] = 0.f;

    const int ta = min(gid, N - 1);
    const int tb = (N > 8) ? min(gid + 8, N - 1) : 0;
    const uint16_t* xa = dd_sh + ta * lr + 8 * tig;
    const uint16_t* xb = dd_sh + tb * lr + 8 * tig;
    const int e0 = __ldg(esc_off_up + tile);
    const int e1 = __ldg(esc_off_up + tile + 1);
    const uint8_t* wt = W12_up + (size_t)tile * (size_t)G * 768ull;

    for (int g = g0; g < g1; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768ull;
        const uint4 sm = bf12_ldw4(bg + lane * 16);
        const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
        const uint4 a  = *reinterpret_cast<const uint4*>(xa + g * 32);
        const uint4 b  = (N > 8) ? *reinterpret_cast<const uint4*>(xb + g * 32) : a;
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_up, esc_kv_up, e0, e1, kb);
        const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_up, esc_kv_up, e0, e1, kb | 256u);
        bf12_mma_group(acc[0], a, b, b0);
        bf12_mma_group(acc[1], a, b, b1);
    }

    #pragma unroll
    for (int hs = 0; hs < 2; ++hs)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[s][ks][hs * 4 + r][lane] = acc[hs][r];
    __syncthreads();

    // 3) All 256 threads compute one (row_n, col_i) of the 16x16 output tile: fixed s=0..3 sigmoid-mix.
    const int l   = tid & 31;
    const int v   = tid >> 5;
    const int hs  = v >> 2;
    const int r   = v & 3;
    const int row_n = (l >> 2) + ((r >= 2) ? 8 : 0);
    const int col_i = mt_h * 16 + 8 * hs + 2 * (l & 3) + (r & 1);
    if (row_n < N && col_i < h) {
        float mix_acc = 0.0f;
        const __nv_bfloat16* hn_row = hn + (size_t)row_n * rw + col_i;
        #pragma unroll
        for (int ss = 0; ss < 4; ++ss) {
            const float u_bf = b2f(f2b(red[ss][0][v][l] + red[ss][1][v][l]));
            const float gate = 1.0f / (1.0f + __expf(-u_bf));
            mix_acc += gate * b2f(hn_row[(size_t)ss * (size_t)h]);
        }
        x_out[(size_t)row_n * (size_t)h + col_i] = f2b(mix_acc * 0.25f);
    }
}

// Single-weight-read wide-N `bf12` GEMM (`N = 17..=64` forest verify):
// Decodes `W12` + escape table ONCE per 32-K group across `NB16` 16-column groups (`NB16=2` -> 32 cols,
// `NB16=4` -> 64 cols), eliminating 2x-4x redundant DRAM weight reads on Gold BF12 lm_head/dense.
// 0-ULP bit-identical to `gemm_bf12_b` at N=1.
template <bool OUT_F32, int NB16>
__device__ __forceinline__ void gemm_bf12_wide_body(
    void* __restrict__ C_raw,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ X_bf,
    int M, int K, int N, int ntiles
) {
    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const bool live = tile < ntiles;

    float acc[NB16][2][4];
    #pragma unroll
    for (int cg = 0; cg < NB16; ++cg)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[cg][h][r] = 0.f;

    if (live) {
        const int G  = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const uint16_t* X = reinterpret_cast<const uint16_t*>(X_bf);
        const int e0 = __ldg(esc_off + tile);
        const int e1 = __ldg(esc_off + tile + 1);
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            const size_t k_off = (size_t)g * 32 + 8 * tig;

            #pragma unroll
            for (int cg = 0; cg < NB16; ++cg) {
                const int b_base = cg * 16;
                const int b_rem  = N - b_base;
                if (b_rem <= 0) continue;
                const int ta = b_base + min(gid, min(16, b_rem) - 1);
                const int tb = b_base + ((b_rem > 8) ? min(gid + 8, min(16, b_rem) - 1) : 0);
                const uint4 a = bf12_lda4(X + (size_t)ta * K + k_off);
                const uint4 b = (b_rem > 8) ? bf12_lda4(X + (size_t)tb * K + k_off) : a;
                bf12_mma_group(acc[cg][0], a, b, b0);
                bf12_mma_group(acc[cg][1], a, b, b1);
            }
        }
    }

    #pragma unroll
    for (int cg = 0; cg < NB16; ++cg) {
        if (cg > 0) __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[cg][h][r];
        __syncthreads();

        const int b_base = cg * 16;
        const int b_rem  = min(16, N - b_base);
        if (ks == 0 && live && b_rem > 0) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col0 = tile * 16 + 8 * h + 2 * tig;
                float s0 = red[warp][lane][h * 4 + 0];
                float s1 = red[warp][lane][h * 4 + 1];
                float s2 = red[warp][lane][h * 4 + 2];
                float s3 = red[warp][lane][h * 4 + 3];
                #pragma unroll
                for (int j = 1; j < KS; ++j) {
                    s0 += red[warp + j][lane][h * 4 + 0];
                    s1 += red[warp + j][lane][h * 4 + 1];
                    s2 += red[warp + j][lane][h * 4 + 2];
                    s3 += red[warp + j][lane][h * 4 + 3];
                }
                if (OUT_F32) {
                    float* C = reinterpret_cast<float*>(C_raw);
                    if (gid < b_rem) {
                        const size_t base = (size_t)(b_base + gid) * M + col0;
                        if (col0 < M)     C[base]     = s0;
                        if (col0 + 1 < M) C[base + 1] = s1;
                    }
                    if (gid + 8 < b_rem) {
                        const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                        if (col0 < M)     C[base]     = s2;
                        if (col0 + 1 < M) C[base + 1] = s3;
                    }
                } else {
                    __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
                    if (gid < b_rem) {
                        const size_t base = (size_t)(b_base + gid) * M + col0;
                        if (col0 < M)     C[base]     = f2b(s0);
                        if (col0 + 1 < M) C[base + 1] = f2b(s1);
                    }
                    if (gid + 8 < b_rem) {
                        const size_t base = (size_t)(b_base + gid + 8) * M + col0;
                        if (col0 < M)     C[base]     = f2b(s2);
                        if (col0 + 1 < M) C[base + 1] = f2b(s3);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_bf12_n32_b(
    __nv_bfloat16* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<false, 2>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_bf12_n64_b(
    __nv_bfloat16* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<false, 4>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_bf12_n128_b(
    __nv_bfloat16* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<false, 8>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_bf12_f32_n32_b(
    float* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<true, 2>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_bf12_f32_n64_b(
    float* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<true, 4>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_bf12_f32_n128_b(
    float* __restrict__ C, const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
    uint32_t eb, const __nv_bfloat16* __restrict__ X, int M, int K, int N, int ntiles
) {
    gemm_bf12_wide_body<true, 8>(C, W12, esc_off, esc_kv, eb, X, M, K, N, ntiles);
}

// =============================================================================
// 2. Exact 0-ULP Unpack to Row-Major BF16 Scratch for cuBLAS Prefill (`dequant_bf12_tiled_b`)
//    Grid: (ntiles, ceil((K/32) / 8), 1), Block: (256, 1, 1) -> 1 warp per (tile, g)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void dequant_bf12_tiled_b(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    int M, int K
) {
    const int tile = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int G    = K >> 5;
    const int g    = blockIdx.y * 8 + warp;
    if (g >= G) return;

    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int e0  = __ldg(esc_off + tile);
    const int e1  = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * G + (size_t)g) * 768;
    const uint4 sm = bf12_ldw4(bg + lane * 16);
    const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
    const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
    const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);

    const int row0 = tile * 16 + gid;
    const int row1 = row0 + 8;
    const int col  = g * 32 + tig * 8;
    if (row0 < M) *reinterpret_cast<uint4*>(out + (size_t)row0 * K + col) = b0;
    if (row1 < M) *reinterpret_cast<uint4*>(out + (size_t)row1 * K + col) = b1;
}

// =============================================================================
// 3. Tile-Grouped `bf12` MoE Fused Gate+Up+SiLU*Up (`moe_bf12_gu_silu_b`)
//    gate_up packed as ONE Bf12B32 of [e_span * 2*I, H] (each expert = 2*(I/16) tiles:
//    first I/16 tiles = gate, next I/16 tiles = up).
//    Grid: (max_tiles, ceil((I / 16) / 2), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void moe_bf12_gu_silu_b(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ act_buf,
    uint32_t hi_packed
) {
    const int H = (int)(hi_packed >> 16);
    const int I = (int)(hi_packed & 0xFFFFu);
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ int   s_tok[16];
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];
    if (threadIdx.x < 16) {
        s_tok[threadIdx.x] = sorted_tok[off + (threadIdx.x < cnt ? threadIdx.x : 0)];
    }
    __syncthreads();

    const int i_tiles = I >> 4;
    const int rt      = blockIdx.y * TPB + tl;
    const bool live   = rt < i_tiles;
    const int G       = H >> 5;
    const int g0      = (ks * G) / KS;
    const int g1      = ((ks + 1) * G) / KS;

    const uint16_t* X  = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* xa = X + (size_t)s_tok[gid]     * H + 8 * tig;
    const uint16_t* xb = X + (size_t)s_tok[gid + 8] * H + 8 * tig;

    const int exp_t0 = eloc * (2 * i_tiles);

    // ---- Pass 1: Gate ----
    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int tg = exp_t0 + rt;
        const int e0 = __ldg(esc_off + tg);
        const int e1 = __ldg(esc_off + tg + 1);
        const uint8_t* wt = W12 + (size_t)tg * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    float gv[2][4];
    if (ks == 0 && live) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = red[warp][lane][h * 4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) s += red[warp + j][lane][h * 4 + r];
                gv[h][r] = s;
            }
    }
    __syncthreads();

    // ---- Pass 2: Up ----
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int tu = exp_t0 + i_tiles + rt;
        const int e0 = __ldg(esc_off + tu);
        const int e1 = __ldg(esc_off + tu + 1);
        const uint8_t* wt = W12 + (size_t)tu * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = rt * 16 + 8 * h + 2 * tig;
        float u0 = red[warp][lane][h * 4 + 0];
        float u1 = red[warp][lane][h * 4 + 1];
        float u2 = red[warp][lane][h * 4 + 2];
        float u3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            u0 += red[warp + j][lane][h * 4 + 0];
            u1 += red[warp + j][lane][h * 4 + 1];
            u2 += red[warp + j][lane][h * 4 + 2];
            u3 += red[warp + j][lane][h * 4 + 3];
        }
        if (gid < cnt) {
            const size_t base = (size_t)(off + gid) * I + col0;
            act_buf[base]     = f2b(silu_f(gv[h][0]) * u0);
            act_buf[base + 1] = f2b(silu_f(gv[h][1]) * u1);
        }
        if (gid + 8 < cnt) {
            const size_t base = (size_t)(off + gid + 8) * I + col0;
            act_buf[base]     = f2b(silu_f(gv[h][2]) * u2);
            act_buf[base + 1] = f2b(silu_f(gv[h][3]) * u3);
        }
    }
}

// =============================================================================
// 4. Tile-Grouped `bf12` MoE Down Projection (`moe_bf12_down_b`)
//    down packed as ONE Bf12B32 of [e_span * H, I].
//    Writes FP32 directly to pair_out[pair_pos[off + n] * H + r] (zero atomics!).
//    Grid: (max_tiles, ceil((H / 16) / 2), 1), Block: (256, 1, 1) -> TPB=2, KS=4.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void moe_bf12_down_b(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    const __nv_bfloat16* __restrict__ act_buf,
    const int* __restrict__ pair_pos,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_off,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ total_tiles,
    float* __restrict__ pair_out,
    uint32_t hi_packed
) {
    const int H = (int)(hi_packed >> 16);
    const int I = (int)(hi_packed & 0xFFFFu);
    const int tidx = blockIdx.x;
    if (tidx >= *total_tiles) return;

    constexpr int KS = 4;
    constexpr int TPB = 2;
    __shared__ float red[8][32][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;

    const int eloc = tile_e[tidx];
    const int off  = tile_off[tidx];
    const int cnt  = tile_cnt[tidx];

    const int h_tiles = H >> 4;
    const int rt      = blockIdx.y * TPB + tl;
    const bool live   = rt < h_tiles;
    const int G       = I >> 5;
    const int g0      = (ks * G) / KS;
    const int g1      = ((ks + 1) * G) / KS;

    const uint16_t* A  = reinterpret_cast<const uint16_t*>(act_buf);
    const uint16_t* xa = A + (size_t)(off + (gid     < cnt ? gid     : 0)) * I + 8 * tig;
    const uint16_t* xb = A + (size_t)(off + (gid + 8 < cnt ? gid + 8 : 0)) * I + 8 * tig;

    float acc[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[h][r] = 0.f;

    if (live) {
        const int td = eloc * h_tiles + rt;
        const int e0 = __ldg(esc_off + td);
        const int e1 = __ldg(esc_off + td + 1);
        const uint8_t* wt = W12 + (size_t)td * G * 768;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = bf12_ldw4(bg + lane * 16);
            const uint2 en = bf12_ldw2(bg + 512 + lane * 8);
            const uint4 a  = bf12_lda4(xa + g * 32);
            const uint4 b  = (cnt > 8) ? bf12_lda4(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb, esc_kv, e0, e1, kb);
            const uint4 b1 = bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb, esc_kv, e0, e1, kb | 256u);
            bf12_mma_group(acc[0], a, b, b0);
            bf12_mma_group(acc[1], a, b, b1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) red[warp][lane][h * 4 + r] = acc[h][r];
    __syncthreads();

    if (ks != 0 || !live) return;
    const int pp0 = (gid     < cnt) ? pair_pos[off + gid]     : 0;
    const int pp1 = (gid + 8 < cnt) ? pair_pos[off + gid + 8] : 0;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col0 = rt * 16 + 8 * h + 2 * tig;
        float s0 = red[warp][lane][h * 4 + 0];
        float s1 = red[warp][lane][h * 4 + 1];
        float s2 = red[warp][lane][h * 4 + 2];
        float s3 = red[warp][lane][h * 4 + 3];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 += red[warp + j][lane][h * 4 + 0];
            s1 += red[warp + j][lane][h * 4 + 1];
            s2 += red[warp + j][lane][h * 4 + 2];
            s3 += red[warp + j][lane][h * 4 + 3];
        }
        if (gid < cnt) {
            const size_t base = (size_t)pp0 * H + col0;
            pair_out[base]     = s0;
            pair_out[base + 1] = s1;
        }
        if (gid + 8 < cnt) {
            const size_t base = (size_t)pp1 * H + col0;
            pair_out[base]     = s2;
            pair_out[base + 1] = s3;
        }
    }
}

// =============================================================================
// 5. Exact 0-ULP `bf12` PLE Row Gather (`ple_gather_bf12_b`)
//    Each row r in `buf` is `row_bytes = dim + dim/2` (= 192 B for dim=128):
//      [0 .. dim)             : sm[dim]  (1 byte/elem)
//      [dim .. dim + dim/2)   : exp[dim/2] (low nib = 2*j, high nib = 2*j+1)
//    Escapes stored sorted in `esc_kv`: ((row << 26) | (col << 16) | raw_bf16),
//    bucketed per `bucket_rows` rows in `esc_off[n_buckets + 1]`. (Supports dim <= 1024.)
//    Grid: grid(nrec * (dim / 2)), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void ple_gather_bf12_b(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ buf,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    const long long* __restrict__ ids,
    uint32_t eb,
    int nrec, int dim, int bucket_rows
) {
    const int half_d = dim >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrec * half_d) return;

    const int rec = idx / half_d;
    const int j   = idx - rec * half_d;
    const long long row = ids[rec];
    const size_t row_bytes = (size_t)dim + (size_t)half_d;
    const uint8_t* rp = buf + (size_t)row * row_bytes;

    const uint32_t sm2  = (uint32_t)rp[2 * j] | ((uint32_t)rp[2 * j + 1] << 8);
    const uint32_t nib2 = (uint32_t)rp[dim + j];
    uint32_t out2 = bf12_dec2(sm2, nib2, eb);

    if (__builtin_expect(((nib2 & 0xFu) == 0xFu) || ((nib2 >> 4) == 0xFu), 0)) {
        const int bkt = (int)(row / (long long)bucket_rows);
        const int e0  = __ldg(esc_off + bkt);
        const int e1  = __ldg(esc_off + bkt + 1);
        if ((nib2 & 0xFu) == 0xFu) {
            const uint64_t key = ((uint64_t)row << 10) | (uint64_t)(2 * j);
            const uint32_t raw = (uint32_t)bf12_esc_find_u64(esc_kv, e0, e1, key);
            out2 = (out2 & 0xFFFF0000u) | raw;
        }
        if ((nib2 >> 4) == 0xFu) {
            const uint64_t key = ((uint64_t)row << 10) | (uint64_t)(2 * j + 1);
            const uint32_t raw = (uint32_t)bf12_esc_find_u64(esc_kv, e0, e1, key);
            out2 = (out2 & 0x0000FFFFu) | (raw << 16);
        }
    }
    reinterpret_cast<uint32_t*>(out)[idx] = out2;
}
