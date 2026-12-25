// =============================================================================
// 80_bf12.cuh — Lossless 0-ULP `Bf12B32` (`16b -> 12b`, exact -25.0% VRAM/DRAM)
// Blackwell SM121a Tensor-Core GEMMs for Gemma-4 `PlainBf16` weights (`lm_head`,
// `--skip-attn-nvfp4` Gold-BF16 attention layers, and QDA-protected Gold linears):
//   - Exact 0-ULP inverse of `crate::bf12::b32_pack_bf12`
//   - Branchless 4-lane SWAR `prmt.b32 + lop3.b32(0xE4)` unpacker (0 SEL, 0 BRA)
//   - `TPB=1, KS=8` Split-K decode/verify (`rows <= 32`, 100% SM-saturating at TP=1..8,
//     0.0000000 batch-invariant across 1..=32 rows, accepts BF16 or F32 X -> F32 Out)
//   - `g4_bf12_dequant_rows`: 100%-coalesced strip unpack for wide cuBLAS TC prefill
//   - Zero `.local` spills, 100% `G4_PDL_ENTRY()`, 100% CUDA-Graph capturable.
// =============================================================================
#pragma once

__device__ __forceinline__ unsigned long long g4_bf12_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 g4_bf12_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = g4_bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 g4_bf12_ldw2(const void* p) {
    uint2 v;
    const unsigned long long pol = g4_bf12_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t g4_bf12_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t g4_bf12_lop3_sel80(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Branchless 4-lane SWAR + PRMT/LOP3(0xE4) exact 0-ULP BF12 weight unpacker.
// Invariant: eb in 1..=241 => eb_m1 in 0..=240 => eb_m1 + c <= 255 (zero byte carry).
__device__ __forceinline__ uint4 g4_bf12_w_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    const uint32_t lo_nibs = e_nib & 0x0F0F0F0Fu;
    const uint32_t hi_nibs = (e_nib >> 4) & 0x0F0F0F0Fu;
    const uint32_t nz_lo   = ((lo_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t nz_hi   = ((hi_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t exp_lo  = nz_lo * eb_m1 + lo_nibs;
    const uint32_t exp_hi  = nz_hi * eb_m1 + hi_nibs;

    const uint32_t sm_even = g4_bf12_prmt(sm.x, sm.y, 0x6420u);
    const uint32_t sm_odd  = g4_bf12_prmt(sm.x, sm.y, 0x7531u);

    const uint32_t ev_hi = g4_bf12_lop3_sel80(sm_even, exp_lo >> 1);
    const uint32_t ev_lo = g4_bf12_lop3_sel80(exp_lo << 7, sm_even);
    const uint32_t od_hi = g4_bf12_lop3_sel80(sm_odd,  exp_hi >> 1);
    const uint32_t od_lo = g4_bf12_lop3_sel80(exp_hi << 7, sm_odd);

    const uint32_t b_ev02 = g4_bf12_prmt(ev_lo, ev_hi, 0x5140u);
    const uint32_t b_ev46 = g4_bf12_prmt(ev_lo, ev_hi, 0x7362u);
    const uint32_t b_od13 = g4_bf12_prmt(od_lo, od_hi, 0x5140u);
    const uint32_t b_od57 = g4_bf12_prmt(od_lo, od_hi, 0x7362u);

    uint4 o;
    o.x = g4_bf12_prmt(b_ev02, b_od13, 0x5410u);
    o.y = g4_bf12_prmt(b_ev02, b_od13, 0x7632u);
    o.z = g4_bf12_prmt(b_ev46, b_od57, 0x5410u);
    o.w = g4_bf12_prmt(b_ev46, b_od57, 0x7632u);
    return o;
}

__device__ __forceinline__ bool g4_bf12_w_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t g4_bf12_w_esc_find(
    const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk == key) return (uint16_t)(kv & 0xFFFFu);
        if (mk < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

__device__ __forceinline__ uint4 g4_bf12_w_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb_m1,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o = g4_bf12_w_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(g4_bf12_w_has_esc(e_nib), 0)) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)g4_bf12_w_esc_find(esc, e0, e1, key_base + (uint32_t)j);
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

__device__ __forceinline__ uint4 g4_bf12_load_x8(
    const void* __restrict__ X, size_t row_off, int k_off, int x_is_f32
) {
    if (!x_is_f32) {
        const uint16_t* xb = reinterpret_cast<const uint16_t*>(X) + row_off + k_off;
        return __ldg(reinterpret_cast<const uint4*>(xb));
    }
    const float* xf = reinterpret_cast<const float*>(X) + row_off + k_off;
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(xf));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(xf + 4));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v0.z, v0.w);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v1.z, v1.w);
    uint4 o;
    o.x = *reinterpret_cast<const uint32_t*>(&b0);
    o.y = *reinterpret_cast<const uint32_t*>(&b1);
    o.z = *reinterpret_cast<const uint32_t*>(&b2);
    o.w = *reinterpret_cast<const uint32_t*>(&b3);
    return o;
}

__device__ __forceinline__ void g4_bf12_mma_step(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void g4_bf12_mma_pair(
    float (&acc0)[4], float (&acc1)[4],
    const uint4 xa, const uint4 xb, const uint4 w0, const uint4 w1
) {
    g4_bf12_mma_step(acc0, xa.x, xb.x, xa.y, xb.y, w0.x, w0.y);
    g4_bf12_mma_step(acc1, xa.x, xb.x, xa.y, xb.y, w1.x, w1.y);
    g4_bf12_mma_step(acc0, xa.z, xb.z, xa.w, xb.w, w0.z, w0.w);
    g4_bf12_mma_step(acc1, xa.z, xb.z, xa.w, xb.w, w1.z, w1.w);
}

// =============================================================================
// 1. Decode/Verify B32-native `bf12` GEMM (`TPB=1, KS=8`, 256 threads/CTA)
//    Out[r, n] = sum_k X[r, k] * W[n, k], r in [0, rows), n in [0, N), K % 32 == 0.
//    Template:
//      NG16 = 1, HAS_HI = false -> rows <= 8  (`g4_bf12_gemm_dec_g1`)
//      NG16 = 1, HAS_HI = true  -> rows <= 16 (`g4_bf12_gemm_dec_g2`)
//      NG16 = 2, HAS_HI = true  -> rows <= 32 (`g4_bf12_gemm_dec_g4`)
//    0.0000000 batch-invariant across all rows in 1..=32 (fixed warp Split-K reduction).
// =============================================================================
template <int NG16, bool HAS_HI>
__device__ __forceinline__ void g4_bf12_gemm_dec_body(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    constexpr int KS = 8;
    const int tile = blockIdx.x;
    const int n_base = tile * 16;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const uint32_t eb_m1 = eb - 1u;

    float acc[NG16][2][4];
    #pragma unroll
    for (int q = 0; q < NG16; ++q)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[q][h][r] = 0.f;

    const int G  = K >> 5;
    const int g0 = (warp * G) / KS;
    const int g1 = ((warp + 1) * G) / KS;
    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint8_t* wt = W12 + (size_t)tile * (size_t)G * 768u;
    const int k_tig = 8 * tig;

    // Precompute clamped row byte/elem offsets for each 16-row activation group
    size_t ra_off[NG16];
    size_t rb_off[NG16];
    #pragma unroll
    for (int q = 0; q < NG16; ++q) {
        const int r0 = min(q * 16 + gid, rows - 1);
        const int r1 = HAS_HI ? min(q * 16 + gid + 8, rows - 1) : r0;
        ra_off[q] = (size_t)r0 * (size_t)K;
        rb_off[q] = (size_t)r1 * (size_t)K;
    }

    int g = g0;
    for (; g + 2 <= g1; g += 2) {
        uint4 sm[2];
        uint2 en[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint8_t* bg = wt + (size_t)(g + u) * 768u;
            sm[u] = g4_bf12_ldw4(bg + lane * 16);
            en[u] = g4_bf12_ldw2(bg + 512 + lane * 8);
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int kg = (g + u) * 32 + k_tig;
            const uint32_t kb = ((uint32_t)(g + u) << 9) | ((uint32_t)lane << 3);
            const uint4 w0 = g4_bf12_w_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 w1 = g4_bf12_w_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb_m1, esc_kv, e0, e1, kb | 256u);
            #pragma unroll
            for (int q = 0; q < NG16; ++q) {
                const uint4 xa = g4_bf12_load_x8(X, ra_off[q], kg, x_is_f32);
                const uint4 xb = HAS_HI ? g4_bf12_load_x8(X, rb_off[q], kg, x_is_f32) : xa;
                g4_bf12_mma_pair(acc[q][0], acc[q][1], xa, xb, w0, w1);
            }
        }
    }
    for (; g < g1; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768u;
        const uint4 sm = g4_bf12_ldw4(bg + lane * 16);
        const uint2 en = g4_bf12_ldw2(bg + 512 + lane * 8);
        const int kg = g * 32 + k_tig;
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 w0 = g4_bf12_w_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        const uint4 w1 = g4_bf12_w_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        #pragma unroll
        for (int q = 0; q < NG16; ++q) {
            const uint4 xa = g4_bf12_load_x8(X, ra_off[q], kg, x_is_f32);
            const uint4 xb = HAS_HI ? g4_bf12_load_x8(X, rb_off[q], kg, x_is_f32) : xa;
            g4_bf12_mma_pair(acc[q][0], acc[q][1], xa, xb, w0, w1);
        }
    }

    // Fixed ascending cross-warp Split-K reduction in shared memory (zero atomics, 100% deterministic!)
    __shared__ float red[KS][32][8];
    const int n0 = n_base + 2 * tig;
    const int n1 = n0 + 8;

    #pragma unroll
    for (int q = 0; q < NG16; ++q) {
        if (q > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            red[warp][lane][i]     = acc[q][0][i];
            red[warp][lane][i + 4] = acc[q][1][i];
        }
        __syncthreads();
        if (warp == 0) {
            float s0[4], s1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0[i] = red[0][lane][i];
                s1[i] = red[0][lane][i + 4];
            }
            #pragma unroll
            for (int k = 1; k < KS; ++k) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s0[i] = __fadd_rn(s0[i], red[k][lane][i]);
                    s1[i] = __fadd_rn(s1[i], red[k][lane][i + 4]);
                }
            }
            const int ra = q * 16 + gid;
            if (ra < rows) {
                float* dr = Out + (size_t)ra * (size_t)N;
                if (n0     < N) dr[n0    ] = s0[0];
                if (n0 + 1 < N) dr[n0 + 1] = s0[1];
                if (n1     < N) dr[n1    ] = s1[0];
                if (n1 + 1 < N) dr[n1 + 1] = s1[1];
            }
            if constexpr (HAS_HI) {
                const int rb = q * 16 + gid + 8;
                if (rb < rows) {
                    float* dr = Out + (size_t)rb * (size_t)N;
                    if (n0     < N) dr[n0    ] = s0[2];
                    if (n0 + 1 < N) dr[n0 + 1] = s0[3];
                    if (n1     < N) dr[n1    ] = s1[2];
                    if (n1 + 1 < N) dr[n1 + 1] = s1[3];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) g4_bf12_gemm_dec_g1(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf12_gemm_dec_body<1, false>(X, W12, esc_off, esc_kv, eb, Out, rows, N, K, x_is_f32);
}

extern "C" __global__ void __launch_bounds__(256, 4) g4_bf12_gemm_dec_g2(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf12_gemm_dec_body<1, true>(X, W12, esc_off, esc_kv, eb, Out, rows, N, K, x_is_f32);
}

extern "C" __global__ void __launch_bounds__(256, 3) g4_bf12_gemm_dec_g4(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    float* __restrict__ Out,
    int rows, int N, int K, int x_is_f32
) {
    G4_PDL_ENTRY();
    g4_bf12_gemm_dec_body<2, true>(X, W12, esc_off, esc_kv, eb, Out, rows, N, K, x_is_f32);
}

// =============================================================================
// 2. Strip-mined 0-ULP `bf12` -> BF16 unpacker for wide cuBLAS TC prefill (`rows > 32`)
//    Grid: (n_tiles_sub, K / 32, 1), Block: (32, 1, 1).
//    Writes row-major BF16 strip `[n_rows_strip, K]` starting at global tile `tile0`.
// =============================================================================
extern "C" __global__ void __launch_bounds__(32) g4_bf12_dequant_rows(
    const uint8_t* __restrict__ W12,
    const int* __restrict__ esc_off,
    const uint64_t* __restrict__ esc_kv,
    uint32_t eb,
    __nv_bfloat16* __restrict__ out_bf16,
    int tile0, int n_tiles_sub, int N_total, int K
) {
    G4_PDL_ENTRY();
    const int lt = blockIdx.x;
    const int g  = blockIdx.y;
    const int G  = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;

    const int tile = tile0 + lt;
    const int lane = threadIdx.x;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const uint32_t eb_m1 = eb - 1u;

    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * (size_t)G + (size_t)g) * 768u;
    const uint4 sm = g4_bf12_ldw4(bg + lane * 16);
    const uint2 en = g4_bf12_ldw2(bg + 512 + lane * 8);
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
    const uint4 w0 = g4_bf12_w_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
    const uint4 w1 = g4_bf12_w_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);

    const int col = 32 * g + 8 * tig;
    const int gr0 = tile * 16 + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N_total) {
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + gid) * (size_t)K + col) = w0;
    }
    if (gr1 < N_total) {
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + 8 + gid) * (size_t)K + col) = w1;
    }
}
