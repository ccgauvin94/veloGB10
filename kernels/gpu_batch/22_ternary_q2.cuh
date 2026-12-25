// gpu_batch/22_ternary_q2.cuh: Sylvester-Walsh-Hadamard FWHT1024 activation transform + paired
// m16n8k16 2-bit ternary MMA GEMM (group-256 bf16 scales), prefill dequant, and embed gather.
// Zero LUTs, fixed N-independent K-visit order (0-ULP batch invariant), 0 .local spills.

// Compute normalized 1024-point Sylvester-Walsh-Hadamard transform H1024 / 32 per row block:
//   dst[blk, 0..1024) = (H_1024 / sqrt(1024)) * src[blk, 0..1024)
// Grid: (nrows_k1024, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void fwht1024_b(__nv_bfloat16* dst, const __nv_bfloat16* src, int nrows_k1024) {
    const int blk = blockIdx.x;
    if (blk >= nrows_k1024) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const long long base = (long long)blk * 1024 + (long long)tid * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(src + base);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

    float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
    // Stage 0 (stride 1) and stage 1 (stride 2) in registers.
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    // Stages 2..6 (strides 4..64) across lanes inside each warp.
    #pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        const int mask = 1 << bit;
        const bool hi = ((lane >> bit) & 1) != 0;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    // Stages 7..9 (strides 128..512) across the 8 warps via bank-conflict-free SMEM.
    __shared__ float sh[8][4][33];
    sh[warp][0][lane] = v0;
    sh[warp][1][lane] = v1;
    sh[warp][2][lane] = v2;
    sh[warp][3][lane] = v3;
    __syncthreads();

    float out[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float w0 = sh[0][j][lane], w1 = sh[1][j][lane];
        const float w2 = sh[2][j][lane], w3 = sh[3][j][lane];
        const float w4 = sh[4][j][lane], w5 = sh[5][j][lane];
        const float w6 = sh[6][j][lane], w7 = sh[7][j][lane];
        const float t0 = (warp & 1) ? (w0 - w1) : (w0 + w1);
        const float t1 = (warp & 1) ? (w2 - w3) : (w2 + w3);
        const float t2 = (warp & 1) ? (w4 - w5) : (w4 + w5);
        const float t3 = (warp & 1) ? (w6 - w7) : (w6 + w7);
        const float u0 = (warp & 2) ? (t0 - t1) : (t0 + t1);
        const float u1 = (warp & 2) ? (t2 - t3) : (t2 + t3);
        const float r  = (warp & 4) ? (u0 - u1) : (u0 + u1);
        out[j] = r * 0.03125f;
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(out[0], out[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(out[2], out[3]);
    uint2 st;
    st.x = *reinterpret_cast<const uint32_t*>(&o0);
    st.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(dst + base) = st;
}

#define Q2_KS 4
#define Q2_SMEM (Q2_KS * 32 * 8)

__device__ __forceinline__ uint4 q2_ldw4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t q2_lut_init(int lane) {
    const int nib = lane & 15;
    const int c0 = nib & 3, c1 = (nib >> 2) & 3;
    const uint32_t h0 = (c0 == 0) ? 0xBF80u : ((c0 == 2) ? 0x3F80u : 0x0000u);
    const uint32_t h1 = (c1 == 0) ? 0xBF80u : ((c1 == 2) ? 0x3F80u : 0x0000u);
    return h0 | (h1 << 16);
}

__device__ __forceinline__ void q2_bcast_scales(
    uint32_t sw, int g_row, uint32_t prmt_sel, uint32_t& slo2, uint32_t& shi2)
{
    const uint32_t lo = __shfl_sync(0xffffffffu, sw, g_row >> 1);
    const uint32_t hi = __shfl_sync(0xffffffffu, sw, 4 + (g_row >> 1));
    slo2 = __byte_perm(lo, 0u, prmt_sel);
    shi2 = __byte_perm(hi, 0u, prmt_sel);
}

__device__ __forceinline__ void q2_tile_bf16_fast(
    uint32_t ra[4], uint32_t bits16, uint32_t slo2, uint32_t shi2, uint32_t lut_t2)
{
    const uint32_t t0 = __shfl_sync(0xffffffffu, lut_t2,  bits16        & 15u, 16);
    const uint32_t t1 = __shfl_sync(0xffffffffu, lut_t2, (bits16 >>  4) & 15u, 16);
    const uint32_t t2 = __shfl_sync(0xffffffffu, lut_t2, (bits16 >>  8) & 15u, 16);
    const uint32_t t3 = __shfl_sync(0xffffffffu, lut_t2, (bits16 >> 12) & 15u, 16);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(ra[0]) : "r"(t0), "r"(slo2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(ra[1]) : "r"(t1), "r"(shi2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(ra[2]) : "r"(t2), "r"(slo2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(ra[3]) : "r"(t3), "r"(shi2));
}

template <bool N_GT8>
__device__ __forceinline__ void mma_q2_pair_step(
    float acc[2][4], uint32_t wq, uint32_t slo2, uint32_t shi2, uint32_t lut_t2,
    const uint32_t* Xl, const uint32_t* Xh, int t)
{
    uint32_t ra[4];
    q2_tile_bf16_fast(ra, wq & 0xFFFFu, slo2, shi2, lut_t2);
    const uint32_t rb0[2] = { __ldg(&Xl[t]), __ldg(&Xl[t + 4]) };
    mma_m16n8k16(acc[0], ra, rb0);
    if (N_GT8) {
        const uint32_t rb1[2] = { __ldg(&Xh[t]), __ldg(&Xh[t + 4]) };
        mma_m16n8k16(acc[1], ra, rb1);
    }
    q2_tile_bf16_fast(ra, wq >> 16, slo2, shi2, lut_t2);
    const uint32_t rb2[2] = { __ldg(&Xl[t + 8]), __ldg(&Xl[t + 12]) };
    mma_m16n8k16(acc[0], ra, rb2);
    if (N_GT8) {
        const uint32_t rb3[2] = { __ldg(&Xh[t + 8]), __ldg(&Xh[t + 12]) };
        mma_m16n8k16(acc[1], ra, rb3);
    }
}

template <bool N_GT8>
__device__ __forceinline__ void mma_q2_group256(
    float acc[2][4], uint4 w0, uint4 w1, uint32_t sw,
    int g_grp, int g_row, int t, uint32_t prmt_sel, uint32_t lut_t2,
    const __nv_bfloat16* X, long long xr0, long long xr1)
{
    uint32_t slo2, shi2;
    q2_bcast_scales(sw, g_row, prmt_sel, slo2, shi2);
    const int kb = g_grp << 8;
    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + kb);
    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + kb);
    mma_q2_pair_step<N_GT8>(acc, w0.x, slo2, shi2, lut_t2, Xl +   0, Xh +   0, t);
    mma_q2_pair_step<N_GT8>(acc, w0.y, slo2, shi2, lut_t2, Xl +  16, Xh +  16, t);
    mma_q2_pair_step<N_GT8>(acc, w0.z, slo2, shi2, lut_t2, Xl +  32, Xh +  32, t);
    mma_q2_pair_step<N_GT8>(acc, w0.w, slo2, shi2, lut_t2, Xl +  48, Xh +  48, t);
    mma_q2_pair_step<N_GT8>(acc, w1.x, slo2, shi2, lut_t2, Xl +  64, Xh +  64, t);
    mma_q2_pair_step<N_GT8>(acc, w1.y, slo2, shi2, lut_t2, Xl +  80, Xh +  80, t);
    mma_q2_pair_step<N_GT8>(acc, w1.z, slo2, shi2, lut_t2, Xl +  96, Xh +  96, t);
    mma_q2_pair_step<N_GT8>(acc, w1.w, slo2, shi2, lut_t2, Xl + 112, Xh + 112, t);
}

template <bool N_GT8>
__device__ __forceinline__ void mma_q2_groups_ks4(
    float acc[2][4], int g_lo, int g_hi,
    const uint4* Wt4, const uint32_t* Sct32, const __nv_bfloat16* X,
    long long xr0, long long xr1, int mt, int nq4, int ngroups,
    int g_row, int t, uint32_t prmt_sel, uint32_t lut_t2)
{
    const int lane = threadIdx.x & 31;
    int g = g_lo;
    for (; g + Q2_KS < g_hi; g += 2 * Q2_KS) {
        const long long p4a = (long long)mt * nq4 + (long long)g * 2;
        const long long p4b = p4a + (long long)(2 * Q2_KS);
        const uint4 w0a = q2_ldw4(Wt4 +  p4a      * 32 + lane);
        const uint4 w1a = q2_ldw4(Wt4 + (p4a + 1) * 32 + lane);
        const uint4 w0b = q2_ldw4(Wt4 +  p4b      * 32 + lane);
        const uint4 w1b = q2_ldw4(Wt4 + (p4b + 1) * 32 + lane);
        const uint32_t swa = __ldg(Sct32 + ((long long)mt * ngroups + g        ) * 8 + (lane & 7));
        const uint32_t swb = __ldg(Sct32 + ((long long)mt * ngroups + g + Q2_KS) * 8 + (lane & 7));
        mma_q2_group256<N_GT8>(acc, w0a, w1a, swa, g,         g_row, t, prmt_sel, lut_t2, X, xr0, xr1);
        mma_q2_group256<N_GT8>(acc, w0b, w1b, swb, g + Q2_KS, g_row, t, prmt_sel, lut_t2, X, xr0, xr1);
    }
    for (; g < g_hi; g += Q2_KS) {
        const long long p4 = (long long)mt * nq4 + (long long)g * 2;
        const uint4 w0 = q2_ldw4(Wt4 +  p4      * 32 + lane);
        const uint4 w1 = q2_ldw4(Wt4 + (p4 + 1) * 32 + lane);
        const uint32_t sw = __ldg(Sct32 + ((long long)mt * ngroups + g) * 8 + (lane & 7));
        mma_q2_group256<N_GT8>(acc, w0, w1, sw, g, g_row, t, prmt_sel, lut_t2, X, xr0, xr1);
    }
}

template <bool N_GT8>
__device__ __forceinline__ void q2_epilogue_ks4(
    float sh[Q2_KS][8][32], const float acc[2][4],
    __nv_bfloat16* C, int mt, int M, int N, float* Cf, int col0)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh[warp][i][lane] = acc[0][i];
    if (N_GT8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh[warp][4 + i][lane] = acc[1][i];
    }
    __syncthreads();

    const int i = threadIdx.x >> 5, rlane = threadIdx.x & 31;
    const int g = rlane >> 2, t = rlane & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const float v0 = sh[0][i][rlane] + sh[1][i][rlane] + sh[2][i][rlane] + sh[3][i][rlane];
    const int n0 = col0 + 2 * t + (i & 1);
    if (n0 < N && m < M) {
        if (Cf) Cf[(long long)n0 * M + m] = v0;
        else    C[(long long)n0 * M + m] = f2b(v0);
    }
    if (N_GT8) {
        const float v1 = sh[0][4 + i][rlane] + sh[1][4 + i][rlane] + sh[2][4 + i][rlane] + sh[3][4 + i][rlane];
        const int n1 = col0 + 8 + 2 * t + (i & 1);
        if (n1 < N && m < M) {
            if (Cf) Cf[(long long)n1 * M + m] = v1;
            else    C[(long long)n1 * M + m] = f2b(v1);
        }
    }
}

template <bool N_GT8>
__device__ __forceinline__ void gemm_mma_q2_ks4_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, ntm = M >> 4;
    if (mt >= ntm) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = lane >> 2, t = lane & 3;
    const int nq4 = K >> 7, ngroups = K >> 8;
    const int col0 = blockIdx.y * 16;
    const int n_lo = col0 + g_row, n_hi = col0 + g_row + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = N_GT8 ? (long long)(n_hi < N ? n_hi : N - 1) * K : 0;

    const uint4* Wt4 = reinterpret_cast<const uint4*>(Wt);
    const uint32_t* Sct32 = reinterpret_cast<const uint32_t*>(Sct);
    const uint32_t prmt_sel = (g_row & 1) ? 0x3232u : 0x1010u;
    const uint32_t lut_t2 = q2_lut_init(lane);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    mma_q2_groups_ks4<N_GT8>(acc, warp, ngroups, Wt4, Sct32, X, xr0, xr1,
                             mt, nq4, ngroups, g_row, t, prmt_sel, lut_t2);

    __shared__ float sh[Q2_KS][8][32];
    q2_epilogue_ks4<N_GT8>(sh, acc, C, mt, M, N, Cf, col0);
}

extern "C" __global__ __launch_bounds__(128, 8) void gemm_mma_q2_n8_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf, int /*pdl*/)
{
    gemm_mma_q2_ks4_impl<false>(C, Wt, Sct, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(128, 6) void gemm_mma_q2_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf, int /*pdl*/)
{
    gemm_mma_q2_ks4_impl<true>(C, Wt, Sct, X, M, K, N, Cf);
}

template <int NC>
__device__ __forceinline__ void mma_q2_pair_wide(
    float acc[NC][4], uint32_t wq, uint32_t slo2, uint32_t shi2, uint32_t lut_t2,
    const __nv_bfloat16* X, int K, int N, int k0, int g_row, int t)
{
    uint32_t ra[4];
    q2_tile_bf16_fast(ra, wq & 0xFFFFu, slo2, shi2, lut_t2);
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int cn = c * 8 + g_row;
        const long long xr = (long long)(cn < N ? cn : N - 1) * K;
        const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
        uint32_t rb[2] = { __ldg(&Xc[t]), __ldg(&Xc[t + 4]) };
        mma_m16n8k16(acc[c], ra, rb);
    }
    q2_tile_bf16_fast(ra, wq >> 16, slo2, shi2, lut_t2);
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int cn = c * 8 + g_row;
        const long long xr = (long long)(cn < N ? cn : N - 1) * K;
        const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
        uint32_t rb[2] = { __ldg(&Xc[t + 8]), __ldg(&Xc[t + 12]) };
        mma_m16n8k16(acc[c], ra, rb);
    }
}

template <int NC>
__device__ __forceinline__ void mma_q2_groups_wide(
    float acc[NC][4], int g_lo, int g_hi,
    const uint4* Wt4, const uint32_t* Sct32, const __nv_bfloat16* X,
    int K, int N, int mt, int nq4, int ngroups, int g_row, int t, uint32_t prmt_sel, uint32_t lut_t2)
{
    const int lane = threadIdx.x & 31;
    for (int g = g_lo; g < g_hi; g += Q2_KS) {
        const long long p4 = (long long)mt * nq4 + (long long)g * 2;
        const uint4 w0 = q2_ldw4(Wt4 +  p4      * 32 + lane);
        const uint4 w1 = q2_ldw4(Wt4 + (p4 + 1) * 32 + lane);
        const uint32_t sw = __ldg(Sct32 + ((long long)mt * ngroups + g) * 8 + (lane & 7));
        uint32_t slo2, shi2;
        q2_bcast_scales(sw, g_row, prmt_sel, slo2, shi2);
        const int kb = g << 8;
        mma_q2_pair_wide<NC>(acc, w0.x, slo2, shi2, lut_t2, X, K, N, kb +   0, g_row, t);
        mma_q2_pair_wide<NC>(acc, w0.y, slo2, shi2, lut_t2, X, K, N, kb +  32, g_row, t);
        mma_q2_pair_wide<NC>(acc, w0.z, slo2, shi2, lut_t2, X, K, N, kb +  64, g_row, t);
        mma_q2_pair_wide<NC>(acc, w0.w, slo2, shi2, lut_t2, X, K, N, kb +  96, g_row, t);
        mma_q2_pair_wide<NC>(acc, w1.x, slo2, shi2, lut_t2, X, K, N, kb + 128, g_row, t);
        mma_q2_pair_wide<NC>(acc, w1.y, slo2, shi2, lut_t2, X, K, N, kb + 160, g_row, t);
        mma_q2_pair_wide<NC>(acc, w1.z, slo2, shi2, lut_t2, X, K, N, kb + 192, g_row, t);
        mma_q2_pair_wide<NC>(acc, w1.w, slo2, shi2, lut_t2, X, K, N, kb + 224, g_row, t);
    }
}

template <int NC>
__device__ __forceinline__ void gemm_mma_q2_wide_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, ntm = M >> 4;
    if (mt >= ntm) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = lane >> 2, t = lane & 3;
    const int nq4 = K >> 7, ngroups = K >> 8;
    const uint4* Wt4 = reinterpret_cast<const uint4*>(Wt);
    const uint32_t* Sct32 = reinterpret_cast<const uint32_t*>(Sct);
    const uint32_t prmt_sel = (g_row & 1) ? 0x3232u : 0x1010u;
    const uint32_t lut_t2 = q2_lut_init(lane);

    float acc[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    mma_q2_groups_wide<NC>(acc, warp, ngroups, Wt4, Sct32, X, K, N, mt, nq4, ngroups, g_row, t, prmt_sel, lut_t2);

    __shared__ float sh[Q2_KS][8][32];
    #pragma unroll
    for (int c = 0; c < NC; c += 2) {
        if (c > 0) __syncthreads();
        float sub_acc[2][4] = {
            { acc[c][0],     acc[c][1],     acc[c][2],     acc[c][3]     },
            { acc[c + 1][0], acc[c + 1][1], acc[c + 1][2], acc[c + 1][3] },
        };
        q2_epilogue_ks4<true>(sh, sub_acc, C, mt, M, N, Cf, c * 8);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void gemm_mma_q2_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_q2_wide_impl<4>(C, Wt, Sct, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(128, 3) void gemm_mma_q2_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_q2_wide_impl<8>(C, Wt, Sct, X, M, K, N, Cf);
}

template <bool N_GT8>
__device__ __forceinline__ void gemm_mma_q2_splitk_ks4_impl(
    float* P, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    const int ntm = M >> 4, work = blockIdx.x;
    if (work >= ntm * nsplit) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = lane >> 2, t = lane & 3;
    const int nq4 = K >> 7, ngroups = K >> 8;

    const long long xr0 = (long long)(g_row     < N ? g_row     : N - 1) * K;
    const long long xr1 = N_GT8 ? (long long)(g_row + 8 < N ? g_row + 8 : N - 1) * K : 0;
    const uint4* Wt4 = reinterpret_cast<const uint4*>(Wt);
    const uint32_t* Sct32 = reinterpret_cast<const uint32_t*>(Sct);
    const uint32_t prmt_sel = (g_row & 1) ? 0x3232u : 0x1010u;
    const uint32_t lut_t2 = q2_lut_init(lane);
    const int chunk = (ngroups + nsplit - 1) / nsplit;

    const int mt = work / nsplit, s = work - mt * nsplit;
    const int g0 = s * chunk, g1 = min(g0 + chunk, ngroups);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    mma_q2_groups_ks4<N_GT8>(acc, g0 + warp, g1, Wt4, Sct32, X, xr0, xr1,
                             mt, nq4, ngroups, g_row, t, prmt_sel, lut_t2);

    __shared__ float sh[Q2_KS][8][32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh[warp][i][lane] = acc[0][i];
    if (N_GT8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh[warp][4 + i][lane] = acc[1][i];
    }
    __syncthreads();

    const int i = threadIdx.x >> 5, rlane = threadIdx.x & 31;
    P[(long long)work * 256 + threadIdx.x] =
        sh[0][i][rlane] + sh[1][i][rlane] + sh[2][i][rlane] + sh[3][i][rlane];
    if (N_GT8) {
        P[(long long)work * 256 + 128 + threadIdx.x] =
            sh[0][4 + i][rlane] + sh[1][4 + i][rlane] + sh[2][4 + i][rlane] + sh[3][4 + i][rlane];
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void gemm_mma_q2_splitk_n8_b(
    float* P, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    gemm_mma_q2_splitk_ks4_impl<false>(P, Wt, Sct, X, M, K, N, nsplit);
}

extern "C" __global__ __launch_bounds__(128, 6) void gemm_mma_q2_splitk_b(
    float* P, const uint8_t* __restrict__ Wt, const __nv_bfloat16* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    gemm_mma_q2_splitk_ks4_impl<true>(P, Wt, Sct, X, M, K, N, nsplit);
}

extern "C" __global__ void gemm_mma_q2_splitk_reduce_b(
    __nv_bfloat16* C, const float* __restrict__ P, int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const long long base = (long long)mt * nsplit * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; ++s) v += P[base + (long long)s * 256];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        if (Cf) Cf[(long long)n * M + m] = v;
        else    C[(long long)n * M + m] = f2b(v);
    }
}

__device__ __forceinline__ float q2_tiled_at(
    const uint8_t* Wt, const __nv_bfloat16* Sct, int nq4, int ngroups, int row, int col)
{
    const int mt = row >> 4, r = row & 15;
    const int p = col >> 5, c = col & 31;
    const int tile = c >> 4, cc = c & 15;
    const int lane = (r & 7) * 4 + ((cc & 7) >> 1);
    const int j = (r >> 3) | ((cc >> 3) << 1);
    const int e = j * 2 + (cc & 1);
    const int bit = tile * 16 + e * 2;
    const uint32_t w32 = reinterpret_cast<const uint32_t*>(Wt)[(((long long)mt * nq4 + (p >> 2)) * 32 + lane) * 4 + (p & 3)];
    const int q = (int)((w32 >> bit) & 3u) - 1;
    const float s = __bfloat162float(Sct[((long long)mt * ngroups + (col >> 8)) * 16 + r]);
    return (float)q * s;
}

extern "C" __global__ void dequant_q2_tiled_b(
    __nv_bfloat16* out, const uint8_t* Wt, const __nv_bfloat16* Sct, int M, int K)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * K) return;
    out[i] = f2b(q2_tiled_at(Wt, Sct, K >> 7, K >> 8, (int)(i / K), (int)(i % K)));
}

extern "C" __global__ void embed_gather_q2_tiled_b(
    __nv_bfloat16* out, const uint8_t* Wt, const __nv_bfloat16* Sct, const int* tokens, int h, int batch)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * batch) return;
    out[i] = f2b(q2_tiled_at(Wt, Sct, h >> 7, h >> 8, tokens[i / h], i % h));
}
