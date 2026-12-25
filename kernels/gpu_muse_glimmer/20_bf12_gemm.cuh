// gpu_muse_glimmer/20_bf12_gemm.cuh — Lossless 0-ULP `Bf12B32` & raw `Bf16B32` SM121a GEMMs
// for Stock `meta-models/Muse-Glimmer-1.5-30B` (-25% DRAM/BW exact 0.0 ULP) and DFlash-2 BF16/Vision BF16!
#pragma once

template <bool SOFTCAP = false>
__device__ __forceinline__ void mg_bf12_store(
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int M, int N, int out_mode, int m0, int tile, int gid, int tig,
        const float (&a0)[4], const float (&a1)[4],
        float inv_cap = 0.0f, float softcap = 0.0f) {
    const int ra = m0 + gid, rb = m0 + gid + 8;
    const bool va = (ra < M), vb = (rb < M);
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    if (out_mode == 0) {
        if (va) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n0]) = __floats2bfloat162_rn(a0[0], a0[1]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)ra * N + n1]) = __floats2bfloat162_rn(a1[0], a1[1]);
        }
        if (vb) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n0]) = __floats2bfloat162_rn(a0[2], a0[3]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)rb * N + n1]) = __floats2bfloat162_rn(a1[2], a1[3]);
        }
    } else if (out_mode == 1) {
        auto sc = [&](float v) { return SOFTCAP ? (softcap * tanhf(v * inv_cap)) : v; };
        if (va) {
            if (n0 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]) = make_float2(sc(a0[0]), sc(a0[1]));
            if (n1 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]) = make_float2(sc(a1[0]), sc(a1[1]));
        }
        if (vb) {
            if (n0 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]) = make_float2(sc(a0[2]), sc(a0[3]));
            if (n1 + 1 < N) *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]) = make_float2(sc(a1[2]), sc(a1[3]));
        }
    } else {
        if (va) {
            if (n0 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n0]) = make_float2(p.x + a0[0], p.y + a0[1]);
            }
            if (n1 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)ra * N + n1]) = make_float2(p.x + a1[0], p.y + a1[1]);
            }
        }
        if (vb) {
            if (n0 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n0]) = make_float2(p.x + a0[2], p.y + a0[3]);
            }
            if (n1 + 1 < N) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)rb * N + n1]) = make_float2(p.x + a1[2], p.y + a1[3]);
            }
        }
    }
}

template <int KS, int MH = 1, bool SOFTCAP = false>
__device__ __forceinline__ void mg_bf12_gemm_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode,
        float inv_cap = 0.0f, float softcap = 0.0f) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float acc0[MH][4];
    float acc1[MH][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] =
        acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.f;

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1), tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 8 * tig;
            x_b[mi] = X + (size_t)tb * K + 8 * tig;
        }
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        auto run_g = [&](const uint4 b0, const uint4 b1, int g) {
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 a = mg_lda4_u16(x_a[mi] + g * 32);
                    const uint4 b = m_le8[mi] ? a : mg_lda4_u16(x_b[mi] + g * 32);
                    mg_bf_group(acc0[mi], a, b, b0);
                    mg_bf_group(acc1[mi], a, b, b1);
                }
            }
        };

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mg_ldw4(bg + lane * 16);
                const uint2 en = mg_ldw2(bg + 512 + lane * 8);
                run_g(mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1),
                      mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1), g);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mg_ldw4(bg + lane * 16);
                const uint2 en = mg_ldw2(bg + 512 + lane * 8);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                run_g(mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb),
                      mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb + 256), g);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        if constexpr (KS > 1) {
            if (mi > 0) __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                red[warp][lane][r]     = acc0[mi][r];
                red[warp][lane][4 + r] = acc1[mi][r];
            }
            __syncthreads();
            if (ks == 0 && live && (m_blk + mi * 16 < M)) {
                float f0[4], f1[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
                    #pragma unroll
                    for (int j = 1; j < KS; ++j) {
                        s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                        s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                    }
                    f0[r] = s0; f1[r] = s1;
                }
                mg_bf12_store<SOFTCAP>(out_bf16, out_f32, M, N, out_mode, m_blk + mi * 16, tile, gid, tig, f0, f1, inv_cap, softcap);
            }
        } else if (live && (m_blk + mi * 16 < M)) {
            mg_bf12_store<SOFTCAP>(out_bf16, out_f32, M, N, out_mode, m_blk + mi * 16, tile, gid, tig, acc0[mi], acc1[mi], inv_cap, softcap);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gemm_ks1(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<1, 1>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gemm_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<4, 1>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gemm_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<8, 1>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gemm_ks1_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<1, 2>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gemm_ks4_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<4, 2>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gemm_ks8_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<8, 2>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gemm_ks1_softcap(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<1, 1, true>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode, inv_cap, softcap);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gemm_ks1_m32_softcap(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    MG_PDL_ENTRY();
    mg_bf12_gemm_body<1, 2, true>(W12, esc_off, esc_kv, eb, X, out_bf16, out_f32, M, K, N, out_mode, inv_cap, softcap);
}

// Wide BM=64 BF12 prefill
extern "C" __global__ __launch_bounds__(128) void mg_bf12_gemm_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float a0[4][4], a1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        a0[mi][0] = 0.f; a0[mi][1] = 0.f; a0[mi][2] = 0.f; a0[mi][3] = 0.f;
        a1[mi][0] = 0.f; a1[mi][1] = 0.f; a1[mi][2] = 0.f; a1[mi][3] = 0.f;
    }

    if (__builtin_expect(e0 == e1, 1)) {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
            const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
            const uint4 b0 = mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            const uint4 b1 = mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int sub = m0 + mi * 16;
                if (sub < M) {
                    const int ta = min(sub + gid, M - 1);
                    const int tb = min(sub + gid + 8, M - 1);
                    const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                    const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
            const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb + 256);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int sub = m0 + mi * 16;
                if (sub < M) {
                    const int ta = min(sub + gid, M - 1);
                    const int tb = min(sub + gid + 8, M - 1);
                    const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                    const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        mg_bf12_store(out_bf16, out_f32, M, N, out_mode, m0 + mi * 16, tile, gid, tig, a0[mi], a1[mi]);
    }
}

// BF12 Gate|Up SwiGLU
template <int KS, int MH = 1>
__device__ __forceinline__ void mg_bf12_gu_swiglu_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float a0[MH][4];
    float a1[MH][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        a0[mi][0] = a0[mi][1] = a0[mi][2] = a0[mi][3] =
        a1[mi][0] = a1[mi][1] = a1[mi][2] = a1[mi][3] = 0.f;

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1), tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 8 * tig;
            x_b[mi] = X + (size_t)tb * K + 8 * tig;
        }
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        auto run_g = [&](const uint4 b0, const uint4 b1, int g) {
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 a = mg_lda4_u16(x_a[mi] + g * 32);
                    const uint4 b = m_le8[mi] ? a : mg_lda4_u16(x_b[mi] + g * 32);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        };

        if (__builtin_expect(e0 == e1, 1)) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mg_ldw4(bg + lane * 16);
                const uint2 en = mg_ldw2(bg + 512 + lane * 8);
                run_g(mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1),
                      mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1), g);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = mg_ldw4(bg + lane * 16);
                const uint2 en = mg_ldw2(bg + 512 + lane * 8);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                run_g(mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb),
                      mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb + 256), g);
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        if constexpr (KS > 1) {
            if (mi > 0) __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                red[warp][lane][r]     = a0[mi][r];
                red[warp][lane][4 + r] = a1[mi][r];
            }
            __syncthreads();
            if (ks == 0 && live && (m_blk + mi * 16 < M)) {
                float f0[4], f1[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
                    #pragma unroll
                    for (int j = 1; j < KS; ++j) {
                        s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                        s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                    }
                    f0[r] = s0; f1[r] = s1;
                }
                const int m0 = m_blk + mi * 16;
                if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
                    mg_silu_mul(f0[0], f1[0]), mg_silu_mul(f0[1], f1[1]));
                if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
                    mg_silu_mul(f0[2], f1[2]), mg_silu_mul(f0[3], f1[3]));
            }
        } else if (live && (m_blk + mi * 16 < M)) {
            const int m0 = m_blk + mi * 16;
            if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(a0[mi][0], a1[mi][0]), mg_silu_mul(a0[mi][1], a1[mi][1]));
            if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(a0[mi][2], a1[mi][2]), mg_silu_mul(a0[mi][3], a1[mi][3]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gu_swiglu(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<1, 1>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gu_swiglu_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<4, 1>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf12_gu_swiglu_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<8, 1>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gu_swiglu_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<1, 2>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gu_swiglu_ks4_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<4, 2>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf12_gu_swiglu_ks8_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf12_gu_swiglu_body<8, 2>(W12, esc_off, esc_kv, eb, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(128) void mg_bf12_gu_swiglu_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float a0[4][4], a1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        a0[mi][0] = 0.f; a0[mi][1] = 0.f; a0[mi][2] = 0.f; a0[mi][3] = 0.f;
        a1[mi][0] = 0.f; a1[mi][1] = 0.f; a1[mi][2] = 0.f; a1[mi][3] = 0.f;
    }

    if (__builtin_expect(e0 == e1, 1)) {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
            const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
            const uint4 b0 = mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
            const uint4 b1 = mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int sub = m0 + mi * 16;
                if (sub < M) {
                    const int ta = min(sub + gid, M - 1);
                    const int tb = min(sub + gid + 8, M - 1);
                    const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                    const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        }
    } else {
        for (int g = 0; g < G; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
            const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb + 256);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int sub = m0 + mi * 16;
                if (sub < M) {
                    const int ta = min(sub + gid, M - 1);
                    const int tb = min(sub + gid + 8, M - 1);
                    const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                    const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        if (ra < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)ra * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(a0[mi][0], a1[mi][0]), mg_silu_mul(a0[mi][1], a1[mi][1]));
        if (rb < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)rb * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(a0[mi][2], a1[mi][2]), mg_silu_mul(a0[mi][3], a1[mi][3]));
    }
}

// Raw B32 BF16 GEMM (0-ULP reference / Vision / DFlash2 BF16)
template <int KS, int MH = 1, bool SOFTCAP = false>
__device__ __forceinline__ void mg_bf16_b32_gemm_body(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode,
        float inv_cap = 0.0f, float softcap = 0.0f) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float acc0[MH][4];
    float acc1[MH][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] =
        acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.f;

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1), tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 8 * tig;
            x_b[mi] = X + (size_t)tb * K + 8 * tig;
        }
        const uint8_t* wt = W16 + (size_t)tile * G * 1024;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 1024;
            const uint4 b0 = mg_ldw4(bg + lane * 16);
            const uint4 b1 = mg_ldw4(bg + 512 + lane * 16);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 a = mg_lda4_u16(x_a[mi] + g * 32);
                    const uint4 b = m_le8[mi] ? a : mg_lda4_u16(x_b[mi] + g * 32);
                    mg_bf_group(acc0[mi], a, b, b0);
                    mg_bf_group(acc1[mi], a, b, b1);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        if constexpr (KS > 1) {
            if (mi > 0) __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                red[warp][lane][r]     = acc0[mi][r];
                red[warp][lane][4 + r] = acc1[mi][r];
            }
            __syncthreads();
            if (ks == 0 && live && (m_blk + mi * 16 < M)) {
                float f0[4], f1[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
                    #pragma unroll
                    for (int j = 1; j < KS; ++j) {
                        s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                        s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                    }
                    f0[r] = s0; f1[r] = s1;
                }
                mg_bf12_store<SOFTCAP>(out_bf16, out_f32, M, N, out_mode, m_blk + mi * 16, tile, gid, tig, f0, f1, inv_cap, softcap);
            }
        } else if (live && (m_blk + mi * 16 < M)) {
            mg_bf12_store<SOFTCAP>(out_bf16, out_f32, M, N, out_mode, m_blk + mi * 16, tile, gid, tig, acc0[mi], acc1[mi], inv_cap, softcap);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gemm(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<1, 1>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf16_b32_gemm_ks4(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<4, 1>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gemm_m32(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<1, 2>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gemm_ks4_m32(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<4, 2>(W16, X, out_bf16, out_f32, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gemm_softcap(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<1, 1, true>(W16, X, out_bf16, out_f32, M, K, N, out_mode, inv_cap, softcap);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gemm_m32_softcap(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gemm_body<1, 2, true>(W16, X, out_bf16, out_f32, M, K, N, out_mode, inv_cap, softcap);
}

template <int KS, int MH = 1>
__device__ __forceinline__ void mg_bf16_b32_gu_swiglu_body(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float a0[MH][4];
    float a1[MH][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        a0[mi][0] = a0[mi][1] = a0[mi][2] = a0[mi][3] =
        a1[mi][0] = a1[mi][1] = a1[mi][2] = a1[mi][3] = 0.f;

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1), tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 8 * tig;
            x_b[mi] = X + (size_t)tb * K + 8 * tig;
        }
        const uint8_t* bw = W16 + (size_t)tile * G * 1024;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = bw + (size_t)g * 1024;
            const uint4 b0 = mg_ldw4(bg + lane * 16);
            const uint4 b1 = mg_ldw4(bg + 512 + lane * 16);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 a = mg_lda4_u16(x_a[mi] + g * 32);
                    const uint4 b = m_le8[mi] ? a : mg_lda4_u16(x_b[mi] + g * 32);
                    mg_bf_group(a0[mi], a, b, b0);
                    mg_bf_group(a1[mi], a, b, b1);
                }
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        if constexpr (KS > 1) {
            if (mi > 0) __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                red[warp][lane][r]     = a0[mi][r];
                red[warp][lane][4 + r] = a1[mi][r];
            }
            __syncthreads();
            if (ks == 0 && live && (m_blk + mi * 16 < M)) {
                float f0[4], f1[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float s0 = red[warp][lane][r], s1 = red[warp][lane][4 + r];
                    #pragma unroll
                    for (int j = 1; j < KS; ++j) {
                        s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                        s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                    }
                    f0[r] = s0; f1[r] = s1;
                }
                const int m0 = m_blk + mi * 16;
                if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
                    mg_silu_mul(f0[0], f1[0]), mg_silu_mul(f0[1], f1[1]));
                if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
                    mg_silu_mul(f0[2], f1[2]), mg_silu_mul(f0[3], f1[3]));
            }
        } else if (live && (m_blk + mi * 16 < M)) {
            const int m0 = m_blk + mi * 16;
            if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(a0[mi][0], a1[mi][0]), mg_silu_mul(a0[mi][1], a1[mi][1]));
            if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(a0[mi][2], a1[mi][2]), mg_silu_mul(a0[mi][3], a1[mi][3]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf16_b32_gu_swiglu(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gu_swiglu_body<1, 1>(W16, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_bf16_b32_gu_swiglu_ks4(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gu_swiglu_body<4, 1>(W16, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gu_swiglu_m32(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gu_swiglu_body<1, 2>(W16, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_bf16_b32_gu_swiglu_ks4_m32(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_bf16_b32_gu_swiglu_body<4, 2>(W16, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(128) void mg_bf16_b32_gemm_pf(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const uint8_t* wt = W16 + (size_t)tile * G * 1024;
    float a0[4][4], a1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        a0[mi][0] = 0.f; a0[mi][1] = 0.f; a0[mi][2] = 0.f; a0[mi][3] = 0.f;
        a1[mi][0] = 0.f; a1[mi][1] = 0.f; a1[mi][2] = 0.f; a1[mi][3] = 0.f;
    }
    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 1024;
        const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(bg + 512 + lane * 16));
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                mg_bf_group(a0[mi], a, b, b0);
                mg_bf_group(a1[mi], a, b, b1);
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        mg_bf12_store(out_bf16, out_f32, M, N, out_mode, m0 + mi * 16, tile, gid, tig, a0[mi], a1[mi]);
    }
}

extern "C" __global__ __launch_bounds__(128) void mg_bf16_b32_gu_swiglu_pf(
        const uint8_t* __restrict__ W16, const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Din, int M, int K, int NI) {
    MG_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const uint8_t* wt = W16 + (size_t)tile * G * 1024;
    float a0[4][4], a1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        a0[mi][0] = 0.f; a0[mi][1] = 0.f; a0[mi][2] = 0.f; a0[mi][3] = 0.f;
        a1[mi][0] = 0.f; a1[mi][1] = 0.f; a1[mi][2] = 0.f; a1[mi][3] = 0.f;
    }
    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 1024;
        const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(bg + 512 + lane * 16));
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint4 a = mg_lda4_u16(X + (size_t)ta * K + g * 32 + 8 * tig);
                const uint4 b = mg_lda4_u16(X + (size_t)tb * K + g * 32 + 8 * tig);
                mg_bf_group(a0[mi], a, b, b0);
                mg_bf_group(a1[mi], a, b, b1);
            }
        }
    }
    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int sub = m0 + mi * 16;
        if (sub + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(sub + gid) * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(a0[mi][0], a1[mi][0]), mg_silu_mul(a0[mi][1], a1[mi][1]));
        if (sub + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(sub + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(a0[mi][2], a1[mi][2]), mg_silu_mul(a0[mi][3], a1[mi][3]));
    }
}

// Coalesced strip unpack kernels for wide cuBLAS BF16 Tensor-Core prefill (`M >= 64`)
extern "C" __global__ __launch_bounds__(32) void mg_bf12_unpack_to_bf16(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int N_total, int K) {
    MG_PDL_ENTRY();
    const int lt = blockIdx.x, g = blockIdx.y, G = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    const uint32_t eb_m1 = eb - 1u;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * G + g) * 768u;
    const uint4 sm = mg_ldw4(bg + lane * 16);
    const uint2 en = mg_ldw2(bg + 512 + lane * 8);
    uint4 w0, w1;
    if (__builtin_expect(e0 == e1, 1)) {
        w0 = mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
        w1 = mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
    } else {
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        w0 = mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        w1 = mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
    }
    const int col = 32 * g + 8 * tig;
    const int gr0 = tile * 16 + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N_total) *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + gid) * K + col) = w0;
    if (gr1 < N_total) *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + 8 + gid) * K + col) = w1;
}

extern "C" __global__ __launch_bounds__(32) void mg_bf12_unpack_gu_to_bf16(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int sub_n, int NI, int K) {
    MG_PDL_ENTRY();
    const int lt = blockIdx.x, g = blockIdx.y, G = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    const uint32_t eb_m1 = eb - 1u;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * G + g) * 768u;
    const uint4 sm = mg_ldw4(bg + lane * 16);
    const uint2 en = mg_ldw2(bg + 512 + lane * 8);
    uint4 w0, w1;
    if (__builtin_expect(e0 == e1, 1)) {
        w0 = mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
        w1 = mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
    } else {
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        w0 = mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        w1 = mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
    }
    const int col = 32 * g + 8 * tig;
    const int gr = tile * 8 + gid;
    if (gr < NI) {
        const int lr = lt * 8 + gid;
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)lr * K + col) = w0;
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(sub_n + lr) * K + col) = w1;
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_bf16_b32_unpack_to_bf16(
        const uint8_t* __restrict__ W16, __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int N_total, int K) {
    MG_PDL_ENTRY();
    const int lt = blockIdx.x, g = blockIdx.y, G = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    const uint8_t* bg = W16 + ((size_t)tile * G + g) * 1024u;
    const uint4 w0 = mg_ldw4(bg + lane * 16);
    const uint4 w1 = mg_ldw4(bg + 512 + lane * 16);
    const int col = 32 * g + 8 * tig;
    const int gr0 = tile * 16 + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N_total) *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + gid) * K + col) = w0;
    if (gr1 < N_total) *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + 8 + gid) * K + col) = w1;
}

extern "C" __global__ __launch_bounds__(32) void mg_bf16_b32_unpack_gu_to_bf16(
        const uint8_t* __restrict__ W16, __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int sub_n, int NI, int K) {
    MG_PDL_ENTRY();
    const int lt = blockIdx.x, g = blockIdx.y, G = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    const uint8_t* bg = W16 + ((size_t)tile * G + g) * 1024u;
    const uint4 w0 = mg_ldw4(bg + lane * 16);
    const uint4 w1 = mg_ldw4(bg + 512 + lane * 16);
    const int col = 32 * g + 8 * tig;
    const int gr = tile * 8 + gid;
    if (gr < NI) {
        const int lr = lt * 8 + gid;
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)lr * K + col) = w0;
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(sub_n + lr) * K + col) = w1;
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_bf16_swiglu_split(
        const float* __restrict__ c_f32, __nv_bfloat16* __restrict__ Din,
        int M, int sub_n, int col0, int NI) {
    MG_PDL_ENTRY();
    const int row = blockIdx.y;
    const int c = (int)blockIdx.x * 512 + (int)threadIdx.x * 2;
    if (row >= M || c >= sub_n) return;
    const size_t src = (size_t)row * (2 * sub_n) + c;
    const size_t dst = (size_t)row * NI + col0 + c;
    if (c + 1 < sub_n) {
        const float2 g2 = *reinterpret_cast<const float2*>(c_f32 + src);
        const float2 u2 = *reinterpret_cast<const float2*>(c_f32 + src + sub_n);
        *reinterpret_cast<__nv_bfloat162*>(Din + dst) = __floats2bfloat162_rn(
            mg_silu_mul(g2.x, u2.x), mg_silu_mul(g2.y, u2.y));
    } else {
        Din[dst] = __float2bfloat16_rn(mg_silu_mul(c_f32[src], c_f32[src + sub_n]));
    }
}
