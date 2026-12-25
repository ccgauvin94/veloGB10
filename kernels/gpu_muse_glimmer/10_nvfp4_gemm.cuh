// gpu_muse_glimmer/10_nvfp4_gemm.cuh — SM121a NVFP4 GEMM/GEMV suite (`W4A16` F128 MMA with full
// `has_64` support + fused `gs_tiles` for Q|K|V|G + fused Gate|Up SwiGLU + `W4A4` 128x128 `OMMA.SF.16864` prefill).
#pragma once

__device__ __forceinline__ void mg_nv4_word_mma(
        float (&acc)[4], uint32_t w, uint32_t f_bf2,
        const uint4 xa, const uint4 xb) {
    uint32_t b[4];
    mg_nv4_unpack8_bf16x2(w, f_bf2, b);
    mg_mma_bf16(acc, xa.x, xb.x, xa.y, xb.y, b[0], b[1]);
    mg_mma_bf16(acc, xa.z, xb.z, xa.w, xb.w, b[2], b[3]);
}

__device__ __forceinline__ void mg_nv4_k32_pair(
        float (&acc)[2][4],
        uint32_t w0, uint32_t w1,
        uint32_t f0, uint32_t f1,
        const uint4 xa, const uint4 xb) {
    mg_nv4_word_mma(acc[0], w0, f0, xa, xb);
    mg_nv4_word_mma(acc[1], w1, f1, xa, xb);
}

__device__ __forceinline__ void mg_nv4_step(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t sb0, uint32_t sb1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    const uint32_t f0 = mg_e4m3_bcast_bf16(sb0), f1 = mg_e4m3_bcast_bf16(sb1);
    mg_nv4_k32_pair(acc, n0x, n1x, f0, f1, xa0, xb0);
    mg_nv4_k32_pair(acc, n0y, n1y, f0, f1, xa1, xb1);
}

template <bool SOFTCAP = false>
__device__ __forceinline__ void mg_store_tile_out(
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        __half* __restrict__ out_f16,
        int M, int N, int out_mode,
        int m0, int gid, int tig, int tile,
        float gs, const float (&acc)[2][4],
        float inv_cap = 0.0f, float softcap = 0.0f) {
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        const float r0 = acc[h][0] * gs, r1 = acc[h][1] * gs;
        const float r2 = acc[h][2] * gs, r3 = acc[h][3] * gs;
        if (out_mode == 0) {
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid) * N + n]) = __floats2bfloat162_rn(r0, r1);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[(size_t)(m0 + gid + 8) * N + n]) = __floats2bfloat162_rn(r2, r3);
        } else if (out_mode == 1) {
            float y0 = r0, y1 = r1, y2 = r2, y3 = r3;
            if constexpr (SOFTCAP) {
                y0 = softcap * tanhf(y0 * inv_cap);
                y1 = softcap * tanhf(y1 * inv_cap);
                y2 = softcap * tanhf(y2 * inv_cap);
                y3 = softcap * tanhf(y3 * inv_cap);
            }
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(y0, y1);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(y2, y3);
        } else if (out_mode == 2) {
            if (va) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid) * N + n]) = __floats2half2_rn(r0, r1);
            if (vb) *reinterpret_cast<__half2*>(&out_f16[(size_t)(m0 + gid + 8) * N + n]) = __floats2half2_rn(r2, r3);
        } else {
            if (va) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n]) = make_float2(p.x + r0, p.y + r1);
            }
            if (vb) {
                float2 p = *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]);
                *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(p.x + r2, p.y + r3);
            }
        }
    }
}

template <int WARPS, int MH = 1, bool SOFTCAP = false>
__device__ __forceinline__ void mg_nv4_gemm_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles,
        float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode,
        float inv_cap = 0.0f, float softcap = 0.0f) {
    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const int nt_live = max(0, min(WARPS, (N + 15) / 16 - (int)blockIdx.x * WARPS));
    MG_PDL_ENTRY_PREFETCH(
        W + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));

    constexpr int U = (MH > 1) ? 2 : 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= N) return;
    const int m_blk = blockIdx.y * (16 * MH);
    if (m_blk >= M) return;

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const uint16_t* x_a[MH];
    const uint16_t* x_b[MH];
    bool m_le8[MH];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        const int sm_r = m_blk + mi * 16;
        const int sa = min(sm_r + gid, M - 1);
        const int sb = min(sm_r + gid + 8, M - 1);
        m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
        x_a[mi] = X + (size_t)sa * K + 16 * tig;
        x_b[mi] = X + (size_t)sb * K + 16 * tig;
    }

    float acc[MH][2][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            acc[mi][h][0] = acc[mi][h][1] = acc[mi][h][2] = acc[mi][h][3] = 0.f;

    auto step_pair = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1,
                         uint32_t f0, uint32_t f1, int k_off) {
        uint32_t b0[4], b1[4];
        mg_nv4_unpack8_bf16x2(wx0, f0, b0);
        mg_nv4_unpack8_bf16x2(wx1, f1, b1);
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            if (m_blk + mi * 16 < M) {
                const uint4 xa = mg_lda4_u16(x_a[mi] + k_off);
                const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off);
                mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, b0[0], b0[1]);
                mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, b0[2], b0[3]);
                mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, b1[0], b1[1]);
                mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, b1[2], b1[3]);
            }
        }
        mg_nv4_unpack8_bf16x2(wy0, f0, b0);
        mg_nv4_unpack8_bf16x2(wy1, f1, b1);
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            if (m_blk + mi * 16 < M) {
                const uint4 xa = mg_lda4_u16(x_a[mi] + k_off + 8);
                const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off + 8);
                mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, b0[0], b0[1]);
                mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, b0[2], b0[3]);
                mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, b1[0], b1[1]);
                mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, b1[2], b1[3]);
            }
        }
    };

    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = mg_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = mg_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint32_t f0a = mg_e4m3_bcast_bf16(sc[u] & 0xFFu), f1a = mg_e4m3_bcast_bf16((sc[u] >> 16) & 0xFFu);
                step_pair(w0[u].x, w1[u].x, w0[u].y, w1[u].y, f0a, f1a, k);
                const uint32_t f0b = mg_e4m3_bcast_bf16((sc[u] >> 8) & 0xFFu), f1b = mg_e4m3_bcast_bf16(sc[u] >> 24);
                step_pair(w0[u].z, w1[u].z, w0[u].w, w1[u].w, f0b, f1b, k + 64);
            }
        }
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        step_pair(w0h.x, w1h.x, w0h.y, w1h.y, mg_e4m3_bcast_bf16(sch & 0xFFu), mg_e4m3_bcast_bf16(sch >> 8), k);
    }

    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        if (m_blk + mi * 16 < M) {
            mg_store_tile_out<SOFTCAP>(out_bf16, out_f32, out_f16, M, N, out_mode, m_blk + mi * 16, gid, tig, tile, gs, acc[mi], inv_cap, softcap);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gemm(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    mg_nv4_gemm_body<4, 1>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gemm_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    mg_nv4_gemm_body<4, 2>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(32) void mg_nv4_gemm_w1(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    mg_nv4_gemm_body<1, 1>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gemm_softcap(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    mg_nv4_gemm_body<4, 1, true>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode, inv_cap, softcap);
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gemm_m32_softcap(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode, float inv_cap, float softcap) {
    mg_nv4_gemm_body<4, 2, true>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode, inv_cap, softcap);
}

// Intra-CTA Split-K (KS=4/8) WITH 2-stage cp.async weight+scale pipeline, 4 CTAs/SM, and `has_64` tail.
template <int KS, int MH = 1>
__device__ __forceinline__ void mg_nv4_gemm_ks_body(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    constexpr int TPB = 8 / KS;
    __shared__ union {
        struct {
            uint4    w0[2][8][32];
            uint4    w1[2][8][32];
            uint32_t sc[2][8][32];
        } pipe;
        float red[8][32][8];
    } sm;

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float acc[MH][2][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            acc[mi][h][0] = acc[mi][h][1] = acc[mi][h][2] = acc[mi][h][3] = 0.f;

    if (live) {
        const int KB = K >> 7;
        const int has_64 = (K & 64) ? 1 : 0;
        const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
        const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const int len = b1 - b0;
        const uint8_t* we = W + (size_t)tile * tw_stride + lane * 16;
        const uint8_t* se = S + (size_t)tile * ts_stride + lane * 4;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1);
            const int tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 16 * tig;
            x_b[mi] = X + (size_t)tb * K + 16 * tig;
        }

        auto step_pair = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1,
                             uint32_t f0, uint32_t f1, int k_off) {
            uint32_t d0[4], d1[4];
            mg_nv4_unpack8_bf16x2(wx0, f0, d0);
            mg_nv4_unpack8_bf16x2(wx1, f1, d1);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 xa = mg_lda4_u16(x_a[mi] + k_off);
                    const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off);
                    mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, d0[0], d0[1]);
                    mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, d0[2], d0[3]);
                    mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, d1[0], d1[1]);
                    mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, d1[2], d1[3]);
                }
            }
            mg_nv4_unpack8_bf16x2(wy0, f0, d0);
            mg_nv4_unpack8_bf16x2(wy1, f1, d1);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 xa = mg_lda4_u16(x_a[mi] + k_off + 8);
                    const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off + 8);
                    mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, d0[0], d0[1]);
                    mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, d0[2], d0[3]);
                    mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, d1[0], d1[1]);
                    mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, d1[2], d1[3]);
                }
            }
        };

        if (len > 0) {
            mg_cp16(&sm.pipe.w0[0][warp][lane], we + (size_t)b0 * 1024);
            mg_cp16(&sm.pipe.w1[0][warp][lane], we + (size_t)b0 * 1024 + 512);
            mg_cp4(&sm.pipe.sc[0][warp][lane], se + (size_t)b0 * 128);
            mg_cp_commit();
        }
        for (int idx = 0; idx < len; ++idx) {
            const int cur = idx & 1;
            const int nxt = cur ^ 1;
            if (idx + 1 < len) {
                const size_t nb = (size_t)(b0 + idx + 1);
                mg_cp16(&sm.pipe.w0[nxt][warp][lane], we + nb * 1024);
                mg_cp16(&sm.pipe.w1[nxt][warp][lane], we + nb * 1024 + 512);
                mg_cp4(&sm.pipe.sc[nxt][warp][lane], se + nb * 128);
                mg_cp_commit();
                mg_cp_wait<1>();
            } else {
                mg_cp_wait<0>();
            }
            __syncwarp();
            const uint2* p_w0 = reinterpret_cast<const uint2*>(&sm.pipe.w0[cur][warp][lane]);
            const uint2* p_w1 = reinterpret_cast<const uint2*>(&sm.pipe.w1[cur][warp][lane]);
            const uint32_t sc = sm.pipe.sc[cur][warp][lane];
            const int k = (b0 + idx) * 128;
            const uint2 w0a = p_w0[0], w1a = p_w1[0];
            step_pair(w0a.x, w1a.x, w0a.y, w1a.y,
                      mg_e4m3_bcast_bf16(sc & 0xFFu), mg_e4m3_bcast_bf16((sc >> 16) & 0xFFu), k);
            const uint2 w0b = p_w0[1], w1b = p_w1[1];
            step_pair(w0b.x, w1b.x, w0b.y, w1b.y,
                      mg_e4m3_bcast_bf16((sc >> 8) & 0xFFu), mg_e4m3_bcast_bf16(sc >> 24), k + 64);
        }
        if (has_64 && ks == KS - 1) {
            const uint8_t* weh = W + (size_t)tile * tw_stride + (size_t)KB * 1024;
            const uint8_t* seh = S + (size_t)tile * ts_stride + (size_t)KB * 128;
            const int k = KB * 128;
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(weh + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(weh + 256 + lane * 8));
            const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(seh + lane * 2));
            step_pair(w0h.x, w1h.x, w0h.y, w1h.y,
                      mg_e4m3_bcast_bf16(sch & 0xFFu), mg_e4m3_bcast_bf16(sch >> 8), k);
        }
    }

    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm.red[warp][lane][r]     = acc[mi][0][r];
            sm.red[warp][lane][4 + r] = acc[mi][1][r];
        }
        __syncthreads();
        if (ks == 0 && live && (m_blk + mi * 16 < M)) {
            float fin[2][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s0 = sm.red[warp][lane][r], s1 = sm.red[warp][lane][4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) {
                    s0 = __fadd_rn(s0, sm.red[warp + j][lane][r]);
                    s1 = __fadd_rn(s1, sm.red[warp + j][lane][4 + r]);
                }
                fin[0][r] = s0;
                fin[1][r] = s1;
            }
            mg_store_tile_out(out_bf16, out_f32, out_f16, M, N, out_mode, m_blk + mi * 16, gid, tig, tile, gs, fin);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_nv4_gemm_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_nv4_gemm_ks_body<4, 1>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_nv4_gemm_ks8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_nv4_gemm_ks_body<8, 1>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gemm_ks4_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_nv4_gemm_ks_body<4, 2>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gemm_ks8_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    mg_nv4_gemm_ks_body<8, 2>(W, S, gs_tiles, gs_scalar, X, out_bf16, out_f32, out_f16, M, K, N, out_mode);
}

// Wide prefill NVFP4 GEMM (`BM=64`, `BN=128`, 8 warps, 2-stage cp.async SMEM X + 2D L2 swizzle)
extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gemm_pf(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, __half* __restrict__ out_f16,
        int M, int K, int N, int out_mode) {
    MG_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int n_blk_m = (M + 63) >> 6;
    const int n_blk_n = (ntiles + 7) >> 3;
    const int gw = 8;
    const int grp = (int)blockIdx.x / (n_blk_m * gw);
    const int rem = (int)blockIdx.x - grp * (n_blk_m * gw);
    const int live_w = min(gw, n_blk_n - grp * gw);
    if (live_w <= 0) return;
    const int bn_blk = grp * gw + (rem % live_w);
    const int bm_blk = rem / live_w;
    if (bm_blk >= n_blk_m) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = bn_blk * 8 + warp;
    const bool live_t = (tile < ntiles);
    const int m0 = bm_blk * 64;

    __shared__ uint16_t Xs[2][64][136];

    auto load_x_stage = [&](int s, int k_off) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int qr = idx >> 4, kc = (idx & 15) * 8;
            const int gr = m0 + qr;
            void* dst = &Xs[s][qr][kc];
            if (gr < M) mg_cp16(dst, X + (size_t)gr * K + k_off + kc);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        mg_cp_commit();
    };

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)min(tile, max(0, ntiles - 1)) * tw_stride;
    const uint8_t* se = S + (size_t)min(tile, max(0, ntiles - 1)) * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    if (KB > 0) load_x_stage(0, 0);
    for (int b = 0; b < KB; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < KB) {
            load_x_stage(nxt, (b + 1) * 128);
            mg_cp_wait<1>();
        } else {
            mg_cp_wait<0>();
        }
        __syncthreads();
        if (live_t) {
            const uint4 w0 = mg_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = mg_ldw4(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t f0a = mg_e4m3_bcast_bf16(sc & 0xFFu),       f1a = mg_e4m3_bcast_bf16((sc >> 16) & 0xFFu);
            const uint32_t f0b = mg_e4m3_bcast_bf16((sc >> 8) & 0xFFu), f1b = mg_e4m3_bcast_bf16(sc >> 24);
            auto mma_slice = [&](uint32_t ww0, uint32_t ww1, uint32_t ff, int ko, int out_h) {
                uint32_t bf[4];
                mg_nv4_unpack8_bf16x2(ww0, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][ko + 16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][ko + 16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
                mg_nv4_unpack8_bf16x2(ww1, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][ko + 8 + 16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][ko + 8 + 16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
            };
            mma_slice(w0.x, w0.y, f0a, 0,  0);
            mma_slice(w1.x, w1.y, f1a, 0,  1);
            mma_slice(w0.z, w0.w, f0b, 64, 0);
            mma_slice(w1.z, w1.w, f1b, 64, 1);
        }
        __syncthreads();
    }
    if (has_64) {
        const int k_off = KB * 128;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int qr = idx >> 3, kc = (idx & 7) * 8;
            const int gr = m0 + qr;
            void* dst = &Xs[0][qr][kc];
            if (gr < M) mg_cp16(dst, X + (size_t)gr * K + k_off + kc);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        mg_cp_commit();
        mg_cp_wait<0>();
        __syncthreads();
        if (live_t) {
            const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + (size_t)KB * 1024 + lane * 8));
            const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + (size_t)KB * 1024 + 256 + lane * 8));
            const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + (size_t)KB * 128 + lane * 2));
            const uint32_t f0h = mg_e4m3_bcast_bf16(sch & 0xFFu), f1h = mg_e4m3_bcast_bf16(sch >> 8);
            auto mma_h = [&](uint32_t ww0, uint32_t ww1, uint32_t ff, int out_h) {
                uint32_t bf[4];
                mg_nv4_unpack8_bf16x2(ww0, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[0][mi * 16 + gid][16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[0][mi * 16 + gid + 8][16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
                mg_nv4_unpack8_bf16x2(ww1, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[0][mi * 16 + gid][8 + 16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[0][mi * 16 + gid + 8][8 + 16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
            };
            mma_h(w0h.x, w0h.y, f0h, 0);
            mma_h(w1h.x, w1h.y, f1h, 1);
        }
    }
    if (!live_t) return;
    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        mg_store_tile_out(out_bf16, out_f32, out_f16, M, N, out_mode, m0 + mi * 16, gid, tig, tile, gs, acc[mi]);
    }
}

// =============================================================================
// 2. Fused Gate|Up SwiGLU NVFP4 (`tile`: rows 0..7 gate, rows 8..15 up)
// =============================================================================
template <int WARPS, int MH = 1>
__device__ __forceinline__ void mg_nv4_gu_swiglu_body(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    const int KB = K >> 7;
    const size_t tw_stride = (size_t)KB * 1024;
    const size_t ts_stride = (size_t)KB * 128;
    const int nt_live = max(0, min(WARPS, (NI + 7) / 8 - (int)blockIdx.x * WARPS));
    MG_PDL_ENTRY_PREFETCH(
        W13 + (size_t)blockIdx.x * WARPS * tw_stride,
        min(32768u, (unsigned)(nt_live * tw_stride)));

    constexpr int U = (MH > 1) ? 2 : 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 8 >= NI) return;
    const int m_blk = blockIdx.y * (16 * MH);
    if (m_blk >= M) return;

    const uint8_t* wt = W13 + (size_t)tile * tw_stride + lane * 16;
    const uint8_t* st = S13 + (size_t)tile * ts_stride + lane * 4;
    const uint16_t* x_a[MH];
    const uint16_t* x_b[MH];
    bool m_le8[MH];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        const int sm_r = m_blk + mi * 16;
        const int ta = min(sm_r + gid, M - 1);
        const int tb = min(sm_r + gid + 8, M - 1);
        m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
        x_a[mi] = X + (size_t)ta * K + 16 * tig;
        x_b[mi] = X + (size_t)tb * K + 16 * tig;
    }

    float acc[MH][2][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            acc[mi][h][0] = acc[mi][h][1] = acc[mi][h][2] = acc[mi][h][3] = 0.f;

    auto step_pair = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1,
                         uint32_t f0, uint32_t f1, int k_off) {
        uint32_t b0[4], b1[4];
        mg_nv4_unpack8_bf16x2(wx0, f0, b0);
        mg_nv4_unpack8_bf16x2(wx1, f1, b1);
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            if (m_blk + mi * 16 < M) {
                const uint4 xa = mg_lda4_u16(x_a[mi] + k_off);
                const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off);
                mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, b0[0], b0[1]);
                mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, b0[2], b0[3]);
                mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, b1[0], b1[1]);
                mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, b1[2], b1[3]);
            }
        }
        mg_nv4_unpack8_bf16x2(wy0, f0, b0);
        mg_nv4_unpack8_bf16x2(wy1, f1, b1);
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            if (m_blk + mi * 16 < M) {
                const uint4 xa = mg_lda4_u16(x_a[mi] + k_off + 8);
                const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off + 8);
                mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, b0[0], b0[1]);
                mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, b0[2], b0[3]);
                mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, b1[0], b1[1]);
                mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, b1[2], b1[3]);
            }
        }
    };

    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = mg_ldw4(wt + (size_t)(b + u) * 1024);
                w1[u] = mg_ldw4(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                step_pair(w0[u].x, w1[u].x, w0[u].y, w1[u].y,
                          mg_e4m3_bcast_bf16(sc[u] & 0xFFu), mg_e4m3_bcast_bf16((sc[u] >> 16) & 0xFFu), k);
                step_pair(w0[u].z, w1[u].z, w0[u].w, w1[u].w,
                          mg_e4m3_bcast_bf16((sc[u] >> 8) & 0xFFu), mg_e4m3_bcast_bf16(sc[u] >> 24), k + 64);
            }
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        const int m0 = m_blk + mi * 16;
        if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(acc[mi][0][0] * gs_gate, acc[mi][1][0] * gs_up),
            mg_silu_mul(acc[mi][0][1] * gs_gate, acc[mi][1][1] * gs_up));
        if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(acc[mi][0][2] * gs_gate, acc[mi][1][2] * gs_up),
            mg_silu_mul(acc[mi][0][3] * gs_gate, acc[mi][1][3] * gs_up));
    }
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gu_swiglu(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    mg_nv4_gu_swiglu_body<4, 1>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(128) void mg_nv4_gu_swiglu_m32(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    mg_nv4_gu_swiglu_body<4, 2>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(32) void mg_nv4_gu_swiglu_w1(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    mg_nv4_gu_swiglu_body<1, 1>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

template <int KS, int MH = 1>
__device__ __forceinline__ void mg_nv4_gu_swiglu_ks_body(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    constexpr int TPB = 8 / KS;
    __shared__ union {
        struct {
            uint4    w0[2][8][32];
            uint4    w1[2][8][32];
            uint32_t sc[2][8][32];
        } pipe;
        float red[8][32][8];
    } sm;

    const int ntiles = (NI + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = blockIdx.x * TPB + tl;
    const int m_blk = blockIdx.y * (16 * MH);
    const bool live = (tile < ntiles) && (m_blk < M);

    float acc[MH][2][4];
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            acc[mi][h][0] = acc[mi][h][1] = acc[mi][h][2] = acc[mi][h][3] = 0.f;

    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const int len = b1 - b0;
        const uint8_t* wt = W13 + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S13 + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* x_a[MH];
        const uint16_t* x_b[MH];
        bool m_le8[MH];
        #pragma unroll
        for (int mi = 0; mi < MH; ++mi) {
            const int sm_r = m_blk + mi * 16;
            const int ta = min(sm_r + gid, M - 1);
            const int tb = min(sm_r + gid + 8, M - 1);
            m_le8[mi] = (sm_r >= M) || (sm_r + 8 >= M);
            x_a[mi] = X + (size_t)ta * K + 16 * tig;
            x_b[mi] = X + (size_t)tb * K + 16 * tig;
        }

        auto step_pair = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1,
                             uint32_t f0, uint32_t f1, int k_off) {
            uint32_t d0[4], d1[4];
            mg_nv4_unpack8_bf16x2(wx0, f0, d0);
            mg_nv4_unpack8_bf16x2(wx1, f1, d1);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 xa = mg_lda4_u16(x_a[mi] + k_off);
                    const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off);
                    mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, d0[0], d0[1]);
                    mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, d0[2], d0[3]);
                    mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, d1[0], d1[1]);
                    mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, d1[2], d1[3]);
                }
            }
            mg_nv4_unpack8_bf16x2(wy0, f0, d0);
            mg_nv4_unpack8_bf16x2(wy1, f1, d1);
            #pragma unroll
            for (int mi = 0; mi < MH; ++mi) {
                if (m_blk + mi * 16 < M) {
                    const uint4 xa = mg_lda4_u16(x_a[mi] + k_off + 8);
                    const uint4 xb = m_le8[mi] ? xa : mg_lda4_u16(x_b[mi] + k_off + 8);
                    mg_mma_bf16(acc[mi][0], xa.x, xb.x, xa.y, xb.y, d0[0], d0[1]);
                    mg_mma_bf16(acc[mi][0], xa.z, xb.z, xa.w, xb.w, d0[2], d0[3]);
                    mg_mma_bf16(acc[mi][1], xa.x, xb.x, xa.y, xb.y, d1[0], d1[1]);
                    mg_mma_bf16(acc[mi][1], xa.z, xb.z, xa.w, xb.w, d1[2], d1[3]);
                }
            }
        };

        if (len > 0) {
            mg_cp16(&sm.pipe.w0[0][warp][lane], wt + (size_t)b0 * 1024);
            mg_cp16(&sm.pipe.w1[0][warp][lane], wt + (size_t)b0 * 1024 + 512);
            mg_cp4(&sm.pipe.sc[0][warp][lane], st + (size_t)b0 * 128);
            mg_cp_commit();
        }
        for (int idx = 0; idx < len; ++idx) {
            const int cur = idx & 1;
            const int nxt = cur ^ 1;
            if (idx + 1 < len) {
                const size_t nb = (size_t)(b0 + idx + 1);
                mg_cp16(&sm.pipe.w0[nxt][warp][lane], wt + nb * 1024);
                mg_cp16(&sm.pipe.w1[nxt][warp][lane], wt + nb * 1024 + 512);
                mg_cp4(&sm.pipe.sc[nxt][warp][lane], st + nb * 128);
                mg_cp_commit();
                mg_cp_wait<1>();
            } else {
                mg_cp_wait<0>();
            }
            __syncwarp();
            const uint2* p_w0 = reinterpret_cast<const uint2*>(&sm.pipe.w0[cur][warp][lane]);
            const uint2* p_w1 = reinterpret_cast<const uint2*>(&sm.pipe.w1[cur][warp][lane]);
            const uint32_t sc = sm.pipe.sc[cur][warp][lane];
            const int k = (b0 + idx) * 128;
            const uint2 w0a = p_w0[0], w1a = p_w1[0];
            step_pair(w0a.x, w1a.x, w0a.y, w1a.y,
                      mg_e4m3_bcast_bf16(sc & 0xFFu), mg_e4m3_bcast_bf16((sc >> 16) & 0xFFu), k);
            const uint2 w0b = p_w0[1], w1b = p_w1[1];
            step_pair(w0b.x, w1b.x, w0b.y, w1b.y,
                      mg_e4m3_bcast_bf16((sc >> 8) & 0xFFu), mg_e4m3_bcast_bf16(sc >> 24), k + 64);
        }
    }

    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < MH; ++mi) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm.red[warp][lane][r]     = acc[mi][0][r];
            sm.red[warp][lane][4 + r] = acc[mi][1][r];
        }
        __syncthreads();
        if (ks == 0 && live && (m_blk + mi * 16 < M)) {
            float fin[2][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s0 = sm.red[warp][lane][r], s1 = sm.red[warp][lane][4 + r];
                #pragma unroll
                for (int j = 1; j < KS; ++j) {
                    s0 = __fadd_rn(s0, sm.red[warp + j][lane][r]);
                    s1 = __fadd_rn(s1, sm.red[warp + j][lane][4 + r]);
                }
                fin[0][r] = s0;
                fin[1][r] = s1;
            }
            const int m0 = m_blk + mi * 16;
            if (m0 + gid < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(fin[0][0] * gs_gate, fin[1][0] * gs_up),
                mg_silu_mul(fin[0][1] * gs_gate, fin[1][1] * gs_up));
            if (m0 + gid + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)(m0 + gid + 8) * NI + i]) = __floats2bfloat162_rn(
                mg_silu_mul(fin[0][2] * gs_gate, fin[1][2] * gs_up),
                mg_silu_mul(fin[0][3] * gs_gate, fin[1][3] * gs_up));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_nv4_gu_swiglu_ks4(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_nv4_gu_swiglu_ks_body<4, 1>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 3) void mg_nv4_gu_swiglu_ks8(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_nv4_gu_swiglu_ks_body<8, 1>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gu_swiglu_ks4_m32(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_nv4_gu_swiglu_ks_body<4, 2>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gu_swiglu_ks8_m32(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    mg_nv4_gu_swiglu_ks_body<8, 2>(W13, S13, gs_gate, gs_up, X, Din, M, K, NI);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nv4_gu_swiglu_pf(
        const uint8_t* __restrict__ W13, const uint8_t* __restrict__ S13,
        float gs_gate, float gs_up,
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Din,
        int M, int K, int NI) {
    MG_PDL_ENTRY();
    const int ntiles = (NI + 7) >> 3;
    const int n_blk_m = (M + 63) >> 6;
    const int n_blk_n = (ntiles + 7) >> 3;
    const int gw = 8;
    const int grp = (int)blockIdx.x / (n_blk_m * gw);
    const int rem = (int)blockIdx.x - grp * (n_blk_m * gw);
    const int live_w = min(gw, n_blk_n - grp * gw);
    if (live_w <= 0) return;
    const int bn_blk = grp * gw + (rem % live_w);
    const int bm_blk = rem / live_w;
    if (bm_blk >= n_blk_m) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = bn_blk * 8 + warp;
    const bool live_t = (tile < ntiles);
    const int m0 = bm_blk * 64;

    __shared__ uint16_t Xs[2][64][136];
    auto load_x_stage = [&](int s, int k_off) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int qr = idx >> 4, kc = (idx & 15) * 8;
            const int gr = m0 + qr;
            void* dst = &Xs[s][qr][kc];
            if (gr < M) mg_cp16(dst, X + (size_t)gr * K + k_off + kc);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        mg_cp_commit();
    };

    const int KB = K >> 7;
    const int clamp_t = min(tile, max(0, ntiles - 1));
    const uint8_t* wt = W13 + (size_t)clamp_t * KB * 1024 + lane * 16;
    const uint8_t* st = S13 + (size_t)clamp_t * KB * 128 + lane * 4;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    if (KB > 0) load_x_stage(0, 0);
    for (int b = 0; b < KB; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < KB) {
            load_x_stage(nxt, (b + 1) * 128);
            mg_cp_wait<1>();
        } else {
            mg_cp_wait<0>();
        }
        __syncthreads();
        if (live_t) {
            const uint4 w0 = mg_ldw4(wt + (size_t)b * 1024);
            const uint4 w1 = mg_ldw4(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t f0a = mg_e4m3_bcast_bf16(sc & 0xFFu),       f1a = mg_e4m3_bcast_bf16((sc >> 16) & 0xFFu);
            const uint32_t f0b = mg_e4m3_bcast_bf16((sc >> 8) & 0xFFu), f1b = mg_e4m3_bcast_bf16(sc >> 24);
            auto mma_slice = [&](uint32_t ww0, uint32_t ww1, uint32_t ff, int ko, int out_h) {
                uint32_t bf[4];
                mg_nv4_unpack8_bf16x2(ww0, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][ko + 16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][ko + 16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
                mg_nv4_unpack8_bf16x2(ww1, ff, bf);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid][ko + 8 + 16 * tig]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&Xs[cur][mi * 16 + gid + 8][ko + 8 + 16 * tig]);
                    mg_mma_bf16(acc[mi][out_h], xa.x, xb.x, xa.y, xb.y, bf[0], bf[1]);
                    mg_mma_bf16(acc[mi][out_h], xa.z, xb.z, xa.w, xb.w, bf[2], bf[3]);
                }
            };
            mma_slice(w0.x, w0.y, f0a, 0,  0);
            mma_slice(w1.x, w1.y, f1a, 0,  1);
            mma_slice(w0.z, w0.w, f0b, 64, 0);
            mma_slice(w1.z, w1.w, f1b, 64, 1);
        }
        __syncthreads();
    }
    if (!live_t) return;
    const int i = tile * 8 + 2 * tig;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ra = m0 + mi * 16 + gid;
        const int rb = ra + 8;
        if (ra < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)ra * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(acc[mi][0][0] * gs_gate, acc[mi][1][0] * gs_up),
            mg_silu_mul(acc[mi][0][1] * gs_gate, acc[mi][1][1] * gs_up));
        if (rb < M) *reinterpret_cast<__nv_bfloat162*>(&Din[(size_t)rb * NI + i]) = __floats2bfloat162_rn(
            mg_silu_mul(acc[mi][0][2] * gs_gate, acc[mi][1][2] * gs_up),
            mg_silu_mul(acc[mi][0][3] * gs_gate, acc[mi][1][3] * gs_up));
    }
}

// =============================================================================
// SM121a Native Blackwell W4A4 (`OMMA.SF.16864`) Prefill Path (`M >= 33`)
//   - `mg_w4a4_quant_pack_b`: online BF16/F32 -> E2M1 + UE4M3 OMMA B-pack
//   - `mg_w4a4_silu_quant_pack_b`: fused `silu(gate) * up` -> E2M1 + UE4M3 B-pack
//   - `mg_w4a4_gemm_prefill` / `mg_w4a4_gemm_prefill_bf16`: 4-stage `cp.async`
//     128x128 CTA tile (2 CTAs/SM, 43 KiB smem max)
// =============================================================================

__device__ __forceinline__ unsigned char mg_cvt_e2m1x2(float lo, float hi) {
    unsigned tmp;
    asm volatile(
        "{\n.reg .b8 byte0, byte1, byte2, byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n}"
        : "=r"(tmp) : "f"(lo), "f"(hi));
    return (unsigned char)(tmp & 0xff);
}

__device__ __forceinline__ unsigned char mg_e4m3_ceil(float x) {
    if (!(x > 0.f)) return 0x00;
    if (x >= 448.0f) return 0x7E;
    const unsigned u = __float_as_uint(x);
    if (u < 0x3C800000u) {
        const int sm = (int)ceilf(x * 512.0f);
        return (unsigned char)(sm > 8 ? 8 : sm);
    }
    const unsigned code = ((u - 0x3C000000u) + 0x000FFFFFu) >> 20;
    return (unsigned char)(code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ float mg_ue4m3_f(unsigned char s) {
    if (s < 8) return (float)s * 0.001953125f;
    return __uint_as_float(((unsigned)s << 20) + 0x3C000000u);
}

__device__ __forceinline__ void mg_mxf4_mma(
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1, unsigned sfa, unsigned sfb,
        float& d0, float& d1, float& d2, float& d3) {
    const unsigned short z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

extern "C" __global__ void __launch_bounds__(256) mg_w4a4_quant_pack_b(
        const void* __restrict__ X,
        int K, int M, int x_is_f32,
        uint32_t* __restrict__ Bp,
        uint32_t* __restrict__ SFB,
        float x_gs) {
    MG_PDL_ENTRY();
    const int ks = blockIdx.x, q = blockIdx.y, nks = gridDim.x;
    const int n = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = q * 8 + n;

    __shared__ float sh[8][64];
    if (row < M) {
        if (x_is_f32) {
            const float* xr = reinterpret_cast<const float*>(X) + (size_t)row * K + (size_t)ks * 64;
            #pragma unroll
            for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = xr[lane * 2 + i] * x_gs;
        } else {
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)row * K + (size_t)ks * 64;
            #pragma unroll
            for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = __bfloat162float(xr[lane * 2 + i]) * x_gs;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) sh[n][lane * 2 + i] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = mg_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1], s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / mg_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / mg_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)mg_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0, sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)mg_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1, sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 1] = b1;
    if (t == 0) {
        SFB[((size_t)q * nks + ks) * 8 + g] =
            (uint32_t)sc[g][0] | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16) | ((uint32_t)sc[g][3] << 24);
    }
}

extern "C" __global__ void __launch_bounds__(256) mg_w4a4_silu_quant_pack_b(
        const void* __restrict__ Gate,
        const void* __restrict__ Up,
        int K, int M, int in_is_f32,
        uint32_t* __restrict__ Bp,
        uint32_t* __restrict__ SFB,
        float x_gs) {
    MG_PDL_ENTRY();
    const int ks = blockIdx.x, q = blockIdx.y, nks = gridDim.x;
    const int n = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = q * 8 + n;

    __shared__ float sh[8][64];
    if (row < M) {
        const size_t base = (size_t)row * K + (size_t)ks * 64 + lane * 2;
        float g0, g1, u0, u1;
        if (in_is_f32) {
            const float2 gv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(Gate) + base);
            const float2 uv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(Up) + base);
            g0 = gv.x; g1 = gv.y; u0 = uv.x; u1 = uv.y;
        } else {
            const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(Gate) + base);
            const __nv_bfloat162 uv = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(Up) + base);
            g0 = __bfloat162float(gv.x); g1 = __bfloat162float(gv.y);
            u0 = __bfloat162float(uv.x); u1 = __bfloat162float(uv.y);
        }
        sh[n][lane * 2 + 0] = __fmul_rn(g0 / (1.0f + __expf(-g0)), u0) * x_gs;
        sh[n][lane * 2 + 1] = __fmul_rn(g1 / (1.0f + __expf(-g1)), u1) * x_gs;
    } else {
        sh[n][lane * 2 + 0] = 0.0f;
        sh[n][lane * 2 + 1] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = mg_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1], s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / mg_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / mg_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)mg_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0, sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)mg_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1, sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)q * nks + ks) * 64 + lane * 2 + 1] = b1;
    if (t == 0) {
        SFB[((size_t)q * nks + ks) * 8 + g] =
            (uint32_t)sc[g][0] | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16) | ((uint32_t)sc[g][3] << 24);
    }
}

#define MG_PF_BM 128
#define MG_PF_BN 128
#define MG_PF_STAGE_A 4096
#define MG_PF_STAGE_B 4096
#define MG_PF_STAGE_SFA 512
#define MG_PF_STAGE_SFB 512
#define MG_PF_STAGE_BYTES (MG_PF_STAGE_A + MG_PF_STAGE_B + MG_PF_STAGE_SFA + MG_PF_STAGE_SFB)
#define MG_PF_NSTAGES 4

template <bool OUT_BF16>
__device__ __forceinline__ void mg_w4a4_gemm_prefill_body(
        const uint8_t* __restrict__ Wt8,
        const uint8_t* __restrict__ SFAw8,
        const uint32_t* __restrict__ Bp,
        const uint32_t* __restrict__ SFBw,
        void* __restrict__ OutVoid,
        int Mf, int Nt, int K,
        float out_scale) {
    const int tm = (Mf + MG_PF_BM - 1) / MG_PF_BM;
    const int gw = 8;
    const int per_ng = tm * gw;
    const int ng = blockIdx.x / per_ng, rem = blockIdx.x % per_ng;
    const int bm = (rem / gw) * MG_PF_BM;
    const int bn = (ng * gw + rem % gw) * MG_PF_BN;
    if (bn >= Nt) return;

    const uint32_t* Wt = reinterpret_cast<const uint32_t*>(Wt8);
    const uint32_t* SFAw = reinterpret_cast<const uint32_t*>(SFAw8);
    const int nks = K >> 6;
    const int tid = threadIdx.x;
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    extern __shared__ uint8_t mg_w4a4_smem[];
    uint8_t* smem = mg_w4a4_smem;
    auto load_stage = [&](int s, int ks) {
        uint8_t* base = smem + s * MG_PF_STAGE_BYTES;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            if (idx >= 576) break;
            if (idx < 256) {
                const int sl = idx >> 5, ch = idx & 31;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + sl * 512 + ch * 16;
                if (mt * 16 < Mf) mg_cp16(dst, Wt + ((size_t)mt * nks + ks) * 128 + ch * 4);
                else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 512) {
                const int j = idx - 256, q = j >> 4, ch = j & 15;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + MG_PF_STAGE_A + q * 256 + ch * 16;
                if (qg * 8 < Nt) mg_cp16(dst, Bp + ((size_t)qg * nks + ks) * 64 + ch * 4);
                else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 544) {
                const int j = idx - 512, sl = j >> 2, ch = j & 3;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + MG_PF_STAGE_A + MG_PF_STAGE_B + sl * 64 + ch * 16;
                if (mt * 16 < Mf) mg_cp16(dst, SFAw + ((size_t)mt * nks + ks) * 16 + ch * 4);
                else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const int j = idx - 544, q = j >> 1, ch = j & 1;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + MG_PF_STAGE_A + MG_PF_STAGE_B + MG_PF_STAGE_SFA + q * 32 + ch * 16;
                if (qg * 8 < Nt) mg_cp16(dst, SFBw + ((size_t)qg * nks + ks) * 8 + ch * 4);
                else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mg_cp_commit();
    };

    load_stage(0, 0);
    if (nks > 1) load_stage(1, 1);
    if (nks > 2) load_stage(2, 2);

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    for (int kt = 0; kt < nks; ++kt) {
        const int s = kt % MG_PF_NSTAGES;
        const int committed = (kt + 3 < nks) ? (kt + 3) : nks;
        const int need = committed - kt - 1;
        if (need <= 0) mg_cp_wait<0>();
        else if (need == 1) mg_cp_wait<1>();
        else mg_cp_wait<2>();
        __syncthreads();
        if (kt + 3 < nks) load_stage((kt + 3) % MG_PF_NSTAGES, kt + 3);

        const uint8_t* st = smem + s * MG_PF_STAGE_BYTES;
        const uint32_t* sfa_s = reinterpret_cast<const uint32_t*>(st + MG_PF_STAGE_A + MG_PF_STAGE_B);
        const uint32_t* sfb_s = reinterpret_cast<const uint32_t*>(st + MG_PF_STAGE_A + MG_PF_STAGE_B + MG_PF_STAGE_SFA);

        uint32_t a[2][4], b[8][2], sfa[2], sfb[8];
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const uint4* p = reinterpret_cast<const uint4*>(st + ((wm * 2 + ma) * 128 + lane * 4) * 4);
            a[ma][0] = p->x; a[ma][1] = p->y; a[ma][2] = p->z; a[ma][3] = p->w;
        }
        #pragma unroll
        for (int na = 0; na < 8; ++na) {
            const uint2* p = reinterpret_cast<const uint2*>(st + MG_PF_STAGE_A + ((wn * 8 + na) * 32 + lane) * 8);
            b[na][0] = p->x; b[na][1] = p->y;
        }
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            sfa[ma] = (t <= 1) ? sfa_s[(wm * 2 + ma) * 16 + g * 2 + t] : 0u;
        #pragma unroll
        for (int na = 0; na < 8; ++na)
            sfb[na] = (t == 0) ? sfb_s[(wn * 8 + na) * 8 + g] : 0u;
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            #pragma unroll
            for (int na = 0; na < 8; ++na)
                mg_mxf4_mma(a[ma][0], a[ma][1], a[ma][2], a[ma][3],
                            b[na][0], b[na][1], sfa[ma], sfb[na],
                            acc[ma][na][0], acc[ma][na][1], acc[ma][na][2], acc[ma][na][3]);
    }

    if constexpr (OUT_BF16) {
        __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(OutVoid);
        __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int TSTRIDE = 136;
        __syncthreads();
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            #pragma unroll
            for (int na = 0; na < 8; ++na)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                    const int tl = wn * 64 + na * 8 + 2 * t + (c & 1);
                    tile[tl * TSTRIDE + fl] = __float2bfloat16_rn(acc[ma][na][c] * out_scale);
                }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 256;
            const int tl = idx >> 4, f8 = (idx & 15) * 8;
            const int tok = bn + tl, feat = bm + f8;
            if (tok >= Nt) continue;
            if (feat + 7 < Mf) {
                *reinterpret_cast<uint4*>(Out + (size_t)tok * Mf + feat) =
                    *reinterpret_cast<const uint4*>(tile + tl * TSTRIDE + f8);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (feat + e < Mf) Out[(size_t)tok * Mf + feat + e] = tile[tl * TSTRIDE + f8 + e];
            }
        }
    } else {
        float* Out = reinterpret_cast<float*>(OutVoid);
        float* tile = reinterpret_cast<float*>(smem);
        constexpr int TSTRIDE = 136;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (wn == half) {
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma)
                    #pragma unroll
                    for (int na = 0; na < 8; ++na)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                            const int tl = na * 8 + 2 * t + (c & 1);
                            tile[tl * TSTRIDE + fl] = acc[ma][na][c] * out_scale;
                        }
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 256;
                const int tl = idx >> 5, f4 = (idx & 31) * 4;
                const int tok = bn + half * 64 + tl, feat = bm + f4;
                if (tok >= Nt) continue;
                if (feat + 3 < Mf) {
                    *reinterpret_cast<float4*>(Out + (size_t)tok * Mf + feat) =
                        *reinterpret_cast<const float4*>(tile + tl * TSTRIDE + f4);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        if (feat + e < Mf) Out[(size_t)tok * Mf + feat + e] = tile[tl * TSTRIDE + f4 + e];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_w4a4_gemm_prefill(
        const uint8_t* __restrict__ Wt8,
        const uint8_t* __restrict__ SFAw8,
        const uint32_t* __restrict__ Bp,
        const uint32_t* __restrict__ SFBw,
        float* __restrict__ Out,
        int Mf, int Nt, int K,
        float out_scale) {
    MG_PDL_ENTRY();
    mg_w4a4_gemm_prefill_body<false>(Wt8, SFAw8, Bp, SFBw, Out, Mf, Nt, K, out_scale);
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_w4a4_gemm_prefill_bf16(
        const uint8_t* __restrict__ Wt8,
        const uint8_t* __restrict__ SFAw8,
        const uint32_t* __restrict__ Bp,
        const uint32_t* __restrict__ SFBw,
        __nv_bfloat16* __restrict__ Out,
        int Mf, int Nt, int K,
        float out_scale) {
    MG_PDL_ENTRY();
    mg_w4a4_gemm_prefill_body<true>(Wt8, SFAw8, Bp, SFBw, Out, Mf, Nt, K, out_scale);
}
