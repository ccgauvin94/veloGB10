// gpu_batch/09_gemm_mma_fp4.cuh: tensor-core quantized GEMM (gemm_mma_fp4_b family) and split-K reduce.
// The only GEMM the quantized serving path uses; batch-invariant: do not change reduction orders (gate: --probe-binv).
// Section 9 of 15 of gpu_batch.cu: included in order by gpu_batch.cu, one translation unit; text is moved verbatim.
// ================== TENSOR-CORE QUANTIZED GEMM — one fixed shape, flat in N ==================
//
// The ONLY GEMM the quantized serving path uses, at every decode/verify width. The SIMT dequant-GEMV
// it replaced is deleted, not kept as a fallback: it needed a different weight layout (row-major),
// which cannot carry a fused multi-tensor weight, and a second layout is exactly the kind of trap
// that has bitten this project repeatedly. The problem it solves, measured on 9B:
//
//     9B         decode (N=1)   verify (N=4)
//     bf16        73.3 ms        83.9 ms      <- cuBLAS at N=4: tensor cores, flat in N
//     NVFP4       31.6 ms        84.4 ms      <- our SIMT GEMV: 2.7x, and lands on bf16's time
//
// Quantization bought NOTHING at the width speculation actually needs. Per 16-element K-block a SIMT
// thread pays ~16 weight-decode ops (constant in N) + N*16 FMAs (linear in N). At N=1 the kernel sat
// at 83% of the bandwidth roofline — i.e. with almost no compute headroom — so the linear-in-N FMA
// term tipped it compute-bound almost immediately. Landing exactly on bf16's tensor-core time is what
// "the SIMT FMA pipe became the roofline" looks like. The fix is not a better GEMV. It is to move the
// FMAs off the SIMT pipe entirely.
//
// THE DESIGN (Marlin's, in essence):
//
//   * Weights stay PACKED in VRAM and are permuted offline into mma-fragment order (quant.rs).
//     One contiguous aligned load per lane per k-step; a warp's tile is one contiguous byte run.
//   * Dequantize in REGISTERS to bf16 fragments. This cost is per-WEIGHT, so it is constant in N.
//     It is the term that must not scale, and it doesn't.
//   * Feed `mma.sync.m16n8k16`. The N*K products now cost ~nothing: one HMMA covers 8 columns of N.
//     The kernel goes back to being bound by the packed-weight bytes — flat in N until activation
//     traffic matters, which at N<=16 it does not.
//
// WHY THIS IS STILL BITWISE BATCH-INVARIANT (the guarantee greedy-MTP losslessness rests on):
//
// The instinct is that tensor cores must cost us determinism, because cuBLAS does. But cuBLAS breaks
// invariance by SELECTING DIFFERENT KERNELS AND TILINGS PER SHAPE, not because `mma` is inherently
// unstable — an mma instruction is a deterministic function of its inputs. So:
//
//   1. Inside one mma: hardware reduction order is fixed for a given instruction shape, and the 8
//      output columns are INDEPENDENT dot products. Columns 1..15 cannot perturb column 0.
//   2. Across k-slices: the K loop is a fixed stride with no dependence on N.
//   3. Across the 8 warps' split-K partials: summed in warp-index order in shared memory. Fixed.
//      (Not atomicAdd — note vLLM's Marlin path sets VLLM_MARLIN_USE_ATOMIC_ADD=1, i.e. the
//      competition's reduction order is scheduler-dependent. That is a choice, not a necessity.)
//
// Then the move that makes invariance TRIVIAL rather than merely argued: N IS ALWAYS PADDED TO 16.
// Decode (N=1) and verify (N=2..16) execute the identical instruction sequence; the padded columns
// are separate accumulators that are computed and thrown away. Column 0 is bit-identical at every N
// BY CONSTRUCTION. The padding is free where it counts — the kernel is bound by packed-weight bytes,
// which are the same at N=1 and N=16, and the wasted HMMA slots ride a pipe the GEMV left idle.
//
// This also collapses the engineering surface: ONE kernel, no N-dispatch boundary. The old
// bf16-falls-to-cuBLAS-above-N=2 split was both a perf cliff and, historically, how invariance broke.

#define MMA_NW 8                       // warps per block; they split K and reduce in fixed order
#define MMA_SMEM (MMA_NW * 32 * 8)     // [8 acc slots][8 warps][32 lanes] f32

// D[16x8] += A[16x16] * B[16x8], bf16 in, f32 accumulate. A row-major, B col-major (= our X layout:
// X[n][k] with k contiguous IS "col" for B, so no transpose anywhere).
__device__ __forceinline__ void mma_m16n8k16(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two E2M1 nibbles -> a bf16x2 register, each PRE-SCALED by the block's E4M3 scale.
//
// Folding the scale in here is exact, and that is not a lucky accident: E2M1 magnitudes carry 1
// mantissa bit, E4M3 carries 3, so the product needs at most 5 — and bf16 has 7. Every scaled weight
// is therefore representable with ZERO rounding, and the mma's f32 accumulate is at least as accurate
// as the SIMT kernel's. The f32 TENSOR scale (`inv_gs`, arbitrary bits) is NOT folded here — it is
// constant over the whole tensor and is applied once to the f32 accumulator at the end.
__device__ __forceinline__ uint32_t fp4_pair_bf16(uint32_t byte, float s) {
    uint32_t h2;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(h2) : "r"(byte));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * s, f.y * s);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Unpack two E4M3 scale bytes (b_lo, b_hi) -> broadcast FP16x2 pairs (s_lo_h2, s_hi_h2) via sm_121a HW cvt.
__device__ __forceinline__ void e4m3_pair_to_h2_bcast(
    uint32_t b_lo, uint32_t b_hi, uint32_t& s_lo_h2, uint32_t& s_hi_h2
) {
    uint32_t h2;
    const uint16_t packed = (uint16_t)((b_lo & 0xFFu) | ((b_hi & 0xFFu) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(s_lo_h2) : "r"(h2));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(s_hi_h2) : "r"(h2));
}
// Blackwell sm_121a hardware E2M1x8 -> 4x bf16x2 pre-scaled by FP16x2 (s_lo_h2, s_hi_h2).
// 0-ULP bit-exact to 4x fp4_pair_bf16: E2M1 (1m) * E4M3 (3m, min 2^-9) has <= 5 mantissa bits and
// magnitude in {0} U [2^-10, 2688], which is normal and exact (zero rounding) in BOTH FP16 and BF16.
__device__ __forceinline__ void fp4_word_bf16_hw(
    uint32_t ra[4], uint32_t wq, uint32_t s_lo_h2, uint32_t s_hi_h2
) {
    uint32_t h0, h1, h2, h3;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(wq));
    const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&s_lo_h2));
    const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&s_hi_h2));
    const __half2 m2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&s_lo_h2));
    const __half2 m3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), *reinterpret_cast<const __half2*>(&s_hi_h2));
    const float2 f0 = __half22float2(m0);
    const float2 f1 = __half22float2(m1);
    const float2 f2 = __half22float2(m2);
    const float2 f3 = __half22float2(m3);
    const __nv_bfloat162 v0 = __floats2bfloat162_rn(f0.x, f0.y);
    const __nv_bfloat162 v1 = __floats2bfloat162_rn(f1.x, f1.y);
    const __nv_bfloat162 v2 = __floats2bfloat162_rn(f2.x, f2.y);
    const __nv_bfloat162 v3 = __floats2bfloat162_rn(f3.x, f3.y);
    ra[0] = *reinterpret_cast<const uint32_t*>(&v0);
    ra[1] = *reinterpret_cast<const uint32_t*>(&v1);
    ra[2] = *reinterpret_cast<const uint32_t*>(&v2);
    ra[3] = *reinterpret_cast<const uint32_t*>(&v3);
}
__device__ __forceinline__ uint32_t fp8_u16_bf16(uint16_t packed) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
    const float2 f = __half22float2(hh);
    const __nv_bfloat162 v = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t fp8_pair_bf16(uint32_t lo, uint32_t hi) {
    return fp8_u16_bf16((uint16_t)((lo & 0xFFu) | ((hi & 0xFFu) << 8)));
}

// Merge the 8 warps' fragment accumulators in FIXED warp order (shared memory, no atomics) and
// return this thread's element of the 16x16 tile: thread tid owns (rlane, rslot) = (tid&31, tid>>5).
// This is the whole cross-warp reduction of both the plain epilogue and the split-K partial; the
// caller owns the (m, n) fragment map and whatever it does with the value.
__device__ __forceinline__ float mma_warp_reduce(float* sh, float acc[2][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[i * 256 + warp * 32 + lane] = acc[i >> 2][i & 3];
    __syncthreads();

    // Re-slice the block: 256 threads, 256 (lane, acc-slot) pairs, one each. Keeping `lane` in the
    // low bits keeps both the store above and the load below bank-conflict-free.
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    float v = 0.0f;
    #pragma unroll
    for (int w = 0; w < MMA_NW; w++) v += sh[rslot * 256 + w * 32 + rlane];   // FIXED order
    return v;
}

// Coalesced-row twin of `mma_warp_reduce`: thread `tid` owns `(row_loc = tid & 15, col_n = tid >> 4)`
// so 16 consecutive threads access 16 contiguous rows of column `col_n` (eliminates 16x stride
// sector amplification on `hn` / `x_out`) while summing the exact same 8 warps in FIXED order 0..7
// -> 0-ULP bit-identical to `mma_warp_reduce`.
__device__ __forceinline__ float mma_warp_reduce_coalesced(float* sh, float acc[2][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[i * 256 + warp * 32 + lane] = acc[i >> 2][i & 3];
    __syncthreads();

    const int row_loc = threadIdx.x & 15;
    const int col_n   = threadIdx.x >> 4;
    const int ge  = row_loc & 7;
    const int te  = (col_n >> 1) & 3;
    const int sub = col_n >> 3;
    const int ie  = ((row_loc >> 3) << 1) | (col_n & 1);
    const int rslot = (sub << 2) | ie;
    const int rlane = (ge << 2) | te;
    float v = 0.0f;
    #pragma unroll
    for (int w = 0; w < MMA_NW; w++) v += sh[rslot * 256 + w * 32 + rlane];   // FIXED order
    return v;
}

// Reduce the 8 warps' fragment accumulators in fixed warp order, scale, and scatter to C[n][m].
// `rs` is the FP8 per-row scale (nullptr for NVFP4, where `gs` carries the tensor scale instead).
// `Cf` (optional): write the FP32 accumulator instead of rounding to bf16. This is the whole of the
// FP32-preserving TP=2 reduction — the row-parallel partial leaves the GEMM UNROUNDED, crosses the wire
// in FP32, is summed in FP32 on both ranks, and is rounded to bf16 exactly ONCE in tp_wait_add. The only
// remaining difference from a single-node full-K accumulation is FP32 addition association, which is
// reassociation-class, not a precision loss.
__device__ __forceinline__ void mma_epilogue(float* sh, float acc[2][4], __nv_bfloat16* C,
                                             const float* rs, const float* gs, int mt, int M, int N,
                                             float* Cf = nullptr, int col0 = 0) {
    const float v = mma_warp_reduce(sh, acc);

    // Invert the mma C-fragment map: c_i is row (g + 8*(i>=2)), col (2t + (i&1)) of the 16x8 subtile.
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    // FUSED weights hold several source tensors stacked along M, each with its own NVFP4 tensor
    // scale. Every segment boundary is 16-aligned, so a tile lies wholly inside one segment and the
    // scale is a per-TILE lookup — read once per block, no requantization, no precision loss.
    if (n < N && m < M) {
        const float o = v * (rs ? rs[m] : gs[mt]);
        if (Cf) Cf[(long long)n * M + m] = o;          // FP32-preserving partial (no round here)
        else    C[(long long)n * M + m] = f2b(o);
    }
}

// mma_epilogue with NO output-side scale: the DSV4 block-scale kernel promotes sa·sb into the
// accumulator inside the k-loop, so the fixed-order cross-warp reduce is written out as-is.
__device__ __forceinline__ void mma_epilogue_prescaled(float* sh, float acc[2][4], __nv_bfloat16* C,
                                                       int mt, int M, int N, float* Cf = nullptr,
                                                       int col0 = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[i * 256 + warp * 32 + lane] = acc[i >> 2][i & 3];
    __syncthreads();

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    float v = 0.0f;
    #pragma unroll
    for (int w = 0; w < MMA_NW; w++) v += sh[rslot * 256 + w * 32 + rlane];   // FIXED order

    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        if (Cf) Cf[(long long)n * M + m] = v;
        else    C[(long long)n * M + m] = f2b(v);
    }
}

// One warp's pass over k-block PAIRS p in [p_lo, p_hi) stepping MMA_NW, accumulating into acc —
// the exact body of gemm_mma_fp4_b's k-loop, shared verbatim with the split-K partial kernel
// (gemm_mma_fp4_splitk_b) so the two can never drift. xr0/xr1 are this lane's two X rows (already
// N-clamped by the caller); the rest of the geometry is the caller's.
//
// A warp takes an ADJACENT PAIR of k-blocks per iteration. The pairing is not for unrolling —
// it is to fix a DRAM sector waste that ncu found and that nothing else could see.
//
// The scale array holds 16 E4M3 bytes per 16x16 tile. Reading them the obvious way,
//
//     const uint8_t* sct = Sct + tile*16;   s_lo = sct[g];   s_hi = sct[g+8];   // g = lane>>2
//
// makes 32 lanes ask for only 16 DISTINCT BYTES -- half of a 32-byte DRAM sector. The weight load
// sitting next to it is perfect (128 contiguous bytes, 4 full sectors), but every scale fetch threw
// away half its sector. Measured: **18.7 of 32 bytes utilized** across the 64.6% of sectors that
// miss L2, on a kernel that ncu confirms is latency-starved (14 active warps per scheduler but only
// 0.82 ELIGIBLE -- they are all parked on `long_scoreboard`, waiting for memory).
//
// Consecutive tiles' scales are contiguous, so a warp that takes tiles 2p and 2p+1 reads
// Sct[..2p*16 .. 2p*16+32) -- 32 contiguous bytes, ONE FULL SECTOR, 32/32 utilized.
//
// NB: an earlier attempt at this failed and taught the lesson. It paired kb with kb+MMA_NW (a
// STRIDED pair), which gives the same instruction-level parallelism but leaves the two scale reads
// on DIFFERENT sectors -- still 50% each. It measured no faster. Adjacency is the entire point;
// "unroll by 2" is not.
//
// The k-visit order changes (2w, 2w+1, 2w+16, ... instead of w, w+8, ...) but it is still FIXED and
// N-INDEPENDENT, so column 0 is bit-identical at every N and batch-invariance is untouched. Gate:
// --probe-binv. K % 32 == 0 for every tensor in this family (asserted host-side).
// Streaming L1-bypassing read-only 32-bit load for NVFP4 weights & scales (1B):
// keeps streaming weight bytes from evicting the reused `X` activation vector out of L1
// while allowing deeper GDDR7/LPDDR5X memory-level parallelism with zero smem staging.
__device__ __forceinline__ uint32_t fp4_ldw_nc(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 fp8_ldw128_nc(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma_fp4_pairs(float acc[2][4], int p_lo, int p_hi,
                                              const uint32_t* Wt32, const uint8_t* Sct,
                                              const __nv_bfloat16* X, long long xr0, long long xr1,
                                              int mt, int nblk, int g, int t, bool wide) {
    const int lane = threadIdx.x & 31;
    const int s_lane_word = lane >> 2;
    const int s_src0 = (g >> 2) * 4;
    const int s_src1 = ((g + 8) >> 2) * 4;
    const int s_src2 = ((g + 16) >> 2) * 4;
    const int s_src3 = ((g + 24) >> 2) * 4;
    const int s_sh0  = (g & 3) * 8;
    const int s_sh1  = ((g + 8) & 3) * 8;
    const int s_sh2  = ((g + 16) & 3) * 8;
    const int s_sh3  = ((g + 24) & 3) * 8;
    const uint32_t* Sct32 = reinterpret_cast<const uint32_t*>(Sct);

    if (p_lo >= p_hi) return;

    // 1B: 2-deep streaming register prefetch (zero smem staging, zero cp.async wait barriers).
    // Preserves the EXACT adjacent-pair k-visit order (2p, 2p+1) and arithmetic -> 0-ULP exact.
    auto load_pair = [&](int p, uint32_t& wq0, uint32_t& wq1, uint32_t& sw) {
        const long long tile = (long long)mt * nblk + (p << 1);
        const uint32_t* wsrc = Wt32 + tile * 32;
        wq0 = fp4_ldw_nc(wsrc + lane);
        wq1 = fp4_ldw_nc(wsrc + 32 + lane);
        sw  = fp4_ldw_nc(Sct32 + tile * 4 + s_lane_word);
    };

    uint32_t wq0_0, wq1_0, sw_0;
    uint32_t wq0_1 = 0u, wq1_1 = 0u, sw_1 = 0u;
    load_pair(p_lo, wq0_0, wq1_0, sw_0);
    if (p_lo + MMA_NW < p_hi) {
        load_pair(p_lo + MMA_NW, wq0_1, wq1_1, sw_1);
    }

    for (int p = p_lo; p < p_hi; p += MMA_NW) {
        uint32_t wq0_n = 0u, wq1_n = 0u, sw_n = 0u;
        const int p2 = p + 2 * MMA_NW;
        if (p2 < p_hi) {
            load_pair(p2, wq0_n, wq1_n, sw_n);
        }

        const uint32_t wb   = __shfl_sync(0xffffffffu, sw_0, s_src0);
        const uint32_t wb8  = __shfl_sync(0xffffffffu, sw_0, s_src1);
        const uint32_t wb16 = __shfl_sync(0xffffffffu, sw_0, s_src2);
        const uint32_t wb24 = __shfl_sync(0xffffffffu, sw_0, s_src3);
        const uint32_t b0lo = (wb   >> s_sh0) & 0xFFu;
        const uint32_t b0hi = (wb8  >> s_sh1) & 0xFFu;
        const uint32_t b1lo = (wb16 >> s_sh2) & 0xFFu;
        const uint32_t b1hi = (wb24 >> s_sh3) & 0xFFu;

        const int k0 = (p << 5);                                  // 2 k-blocks = 32 elements of K
        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);

        uint32_t ra[4];
        {
            uint32_t s0lo_h2, s0hi_h2;
            e4m3_pair_to_h2_bcast(b0lo, b0hi, s0lo_h2, s0hi_h2);
            fp4_word_bf16_hw(ra, wq0_0, s0lo_h2, s0hi_h2);
        }
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(acc[0], ra, rb0);        // block 2p,   columns 0..7
        if (wide) {
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(acc[1], ra, rb1);    // block 2p,   columns 8..15
        }

        {
            uint32_t s1lo_h2, s1hi_h2;
            e4m3_pair_to_h2_bcast(b1lo, b1hi, s1lo_h2, s1hi_h2);
            fp4_word_bf16_hw(ra, wq1_0, s1lo_h2, s1hi_h2);
        }
        uint32_t rb2[2] = { Xl[t + 8], Xl[t + 12] };
        mma_m16n8k16(acc[0], ra, rb2);        // block 2p+1, columns 0..7
        if (wide) {
            uint32_t rb3[2] = { Xh[t + 8], Xh[t + 12] };
            mma_m16n8k16(acc[1], ra, rb3);    // block 2p+1, columns 8..15
        }

        wq0_0 = wq0_1; wq1_0 = wq1_1; sw_0 = sw_1;
        wq0_1 = wq0_n; wq1_1 = wq1_n; sw_1 = sw_n;
    }
}

// ---- NVFP4. One mma k-step consumes exactly one 16-element scale block, so the block scale is
// constant over the step and folds into the A-fragment for free. That alignment is the whole trick.
// Cf != nullptr => write the FP32 accumulator to Cf and leave C untouched (TP=2 FP32-preserving path).
//
// E9: the LAST argument is the PDL (programmatic dependent launch) flag. pdl==1 means this grid was
// launched as the programmatic-stream-serialization SECONDARY of a TP barrier chain: it publishes
// its own launch-completion edge, streams this block's weight bytes into L2 (read-only — no
// numerics change), and only then griddepcontrol.wait gates the (barrier-reduced) activation. pdl==0
// (the plain path, and every non-E9 caller) skips all three — byte-identical to the pre-E9 kernel.
extern "C" __global__ __launch_bounds__(256, 6) void gemm_mma_fp4_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, const __nv_bfloat16* __restrict__ X, int M, int K, int N,
    float* Cf, int pdl)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;

    if (pdl) {
        // E9 prologue: publish, prefetch this block's tiles' weights, then wait. The prefetch
        // issues exactly the weight/scale loads the k-loop below will perform (same tile range,
        // same lanes), so the compute hits L2; the loads are kept alive by the sink checksum and
        // the never-true store (a store under a false condition cannot affect C).
        asm volatile("griddepcontrol.launch_dependents;");
        const uint32_t* Wt32p = reinterpret_cast<const uint32_t*>(Wt);
        const int npairp = nblk >> 1;
        unsigned sink = 0u;
        for (int mtp = blockIdx.x; mtp < ntm; mtp += gridDim.x) {
            for (int p = warp; p < npairp; p += MMA_NW) {
                const long long tile = (long long)mtp * nblk + (p << 1);
                sink ^= Wt32p[tile * 32 + lane];
                sink ^= Wt32p[tile * 32 + 32 + lane];
                sink ^= (unsigned)Sct[tile * 16 + g] << 8;
                sink ^= (unsigned)Sct[tile * 16 + g + 8] << 16;
            }
        }
        if (sink == 0xDEADBEEFu) C[threadIdx.x] = f2b(0.f);   // never true — keeps the loads alive
        asm volatile("griddepcontrol.wait;");
    }

    // The two X rows this lane's B-fragments read (16-col tile at col0 = blockIdx.y * 16).
    // Columns >= N are padding: clamp them onto a valid row so the load stays in bounds. They feed
    // independent accumulators that are never written, so the garbage cannot reach valid columns.
    const int col0 = blockIdx.y * 16;
    const bool wide = (col0 + 8 < N);
    const int n_lo = col0 + g;
    const int n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;

    __shared__ float sh[MMA_SMEM];
    // Persistent output tiles: the grid is capped at the resident-block capacity (device SMs x the 6
    // blocks/SM __launch_bounds__ asserts) and block b computes tiles b, b+gridDim.x, ... . Every
    // tile's arithmetic is self-contained — the k-loop visits k-blocks in the same fixed order and
    // mma_epilogue reduces the warps in the same fixed order — so WHICH block runs a tile, and in
    // what order tiles are consumed, cannot change any tile's result. The tile->block map is a
    // function of the weight shape (ntm, gridDim.x) only, never of N: column 0 stays bit-identical
    // at every N and batch-invariance is untouched. Gate: --probe-binv.
    for (int mt = blockIdx.x; mt < ntm; mt += gridDim.x) {
        // `sh` is reused across tiles: mma_epilogue syncs write->read but NOT read->next-write, so
        // barrier here or a fast warp could overwrite sh while a slow one still reads the last tile.
        __syncthreads();
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        mma_fp4_pairs(acc, warp, npair, Wt32, Sct, X, xr0, xr1, mt, nblk, g, t, wide);

        mma_epilogue(sh, acc, C, nullptr, gs, mt, M, N, Cf, col0);
    }
}

// Single-weight-read wide-N NVFP4 MMA GEMM (`N = 17..=64` forest verify):
// Reads `Wt` and `Sct` via the exact same `cp.async` double-buffered adjacent-pair pipeline ONCE
// across all `NC` 8-column subtiles (`NC=4` -> 32 cols, `NC=8` -> 64 cols), avoiding 2x-4x
// redundant DRAM weight reads while keeping the EXACT same per-column K-visit & fixed warp-order
// epilogue reduction -> 0.000000e0 batch-invariant with `gemm_mma_fp4_b` at N=1.
template <int NC>
__device__ __forceinline__ void mma_fp4_pairs_wide(
    float acc[NC][4], int p_lo, int p_hi,
    const uint32_t* Wt32, const uint8_t* Sct,
    const __nv_bfloat16* X, int K, int N,
    int mt, int nblk, int g, int t)
{
    if (p_lo >= p_hi) return;
    const int lane = threadIdx.x & 31;
    const int s_lane_word = lane >> 2;
    const uint32_t* Sct32 = reinterpret_cast<const uint32_t*>(Sct);

    auto load_pair = [&](int p, uint32_t& wq0, uint32_t& wq1, uint32_t& sw) {
        const long long tile = (long long)mt * nblk + (p << 1);
        const uint32_t* wsrc = Wt32 + tile * 32;
        wq0 = fp4_ldw_nc(wsrc + lane);
        wq1 = fp4_ldw_nc(wsrc + 32 + lane);
        sw  = fp4_ldw_nc(Sct32 + tile * 4 + s_lane_word);
    };

    uint32_t wq0, wq1, sw;
    load_pair(p_lo, wq0, wq1, sw);
    for (int p = p_lo; p < p_hi; p += MMA_NW) {
        uint32_t wq0_n = 0u, wq1_n = 0u, sw_n = 0u;
        if (p + MMA_NW < p_hi) {
            load_pair(p + MMA_NW, wq0_n, wq1_n, sw_n);
        }

        const uint32_t wb   = __shfl_sync(0xffffffffu, sw, (g >> 2) * 4);
        const uint32_t wb8  = __shfl_sync(0xffffffffu, sw, ((g + 8) >> 2) * 4);
        const uint32_t wb16 = __shfl_sync(0xffffffffu, sw, ((g + 16) >> 2) * 4);
        const uint32_t wb24 = __shfl_sync(0xffffffffu, sw, ((g + 24) >> 2) * 4);
        const uint32_t b0lo = (wb   >> ((g & 3) * 8)) & 0xFFu;
        const uint32_t b0hi = (wb8  >> (((g + 8) & 3) * 8)) & 0xFFu;
        const uint32_t b1lo = (wb16 >> (((g + 16) & 3) * 8)) & 0xFFu;
        const uint32_t b1hi = (wb24 >> (((g + 24) & 3) * 8)) & 0xFFu;

        const int k0 = (p << 5);
        uint32_t ra[4];
        {
            uint32_t s0lo_h2, s0hi_h2;
            e4m3_pair_to_h2_bcast(b0lo, b0hi, s0lo_h2, s0hi_h2);
            fp4_word_bf16_hw(ra, wq0, s0lo_h2, s0hi_h2);
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c * 8 >= N) break;
            const int cn = c * 8 + g;
            const long long xr = (long long)(cn < N ? cn : N - 1) * K;
            const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
            uint32_t rb[2] = { Xc[t], Xc[t + 4] };
            mma_m16n8k16(acc[c], ra, rb);
        }
        {
            uint32_t s1lo_h2, s1hi_h2;
            e4m3_pair_to_h2_bcast(b1lo, b1hi, s1lo_h2, s1hi_h2);
            fp4_word_bf16_hw(ra, wq1, s1lo_h2, s1hi_h2);
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c * 8 >= N) break;
            const int cn = c * 8 + g;
            const long long xr = (long long)(cn < N ? cn : N - 1) * K;
            const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
            uint32_t rb[2] = { Xc[t + 8], Xc[t + 12] };
            mma_m16n8k16(acc[c], ra, rb);
        }

        wq0 = wq0_n; wq1 = wq1_n; sw = sw_n;
    }
}

template <int NC>
__device__ __forceinline__ void gemm_mma_fp4_wide_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, const __nv_bfloat16* __restrict__ X, int M, int K, int N,
    float* Cf)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;

    __shared__ float sh[MMA_SMEM];
    for (int mt = blockIdx.x; mt < ntm; mt += gridDim.x) {
        __syncthreads();
        float acc[NC][4];
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
        }
        mma_fp4_pairs_wide<NC>(acc, warp, npair, Wt32, Sct, X, K, N, mt, nblk, g, t);
        #pragma unroll
        for (int p = 0; p < NC; p += 2) {
            if (p > 0) __syncthreads();
            mma_epilogue(sh, &acc[p], C, nullptr, gs, mt, M, N, Cf, p * 8);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp4_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, const __nv_bfloat16* __restrict__ X, int M, int K, int N,
    float* Cf)
{
    gemm_mma_fp4_wide_impl<4>(C, Wt, Sct, gs, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp4_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, const __nv_bfloat16* __restrict__ X, int M, int K, int N,
    float* Cf)
{
    gemm_mma_fp4_wide_impl<8>(C, Wt, Sct, gs, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp4_n128_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const float* __restrict__ gs, const __nv_bfloat16* __restrict__ X, int M, int K, int N,
    float* Cf)
{
    gemm_mma_fp4_wide_impl<16>(C, Wt, Sct, gs, X, M, K, N, Cf);
}

// ---- SPLIT-K VARIANT for the shapes the persistent grid cannot fill: long-K, small-M (the FFN
// down-proj, M=5120 K=17408). There ntm=320 tiles is 1.11 waves of the 288 resident blocks AND each
// warp sits on a ~136-block serial k-chain, so the machine is both underfilled and latency-starved.
// Split the npair k-block-pair range into `nsplit` CONTIGUOUS chunks: work item (mt, s) accumulates
// chunk s of tile mt exactly as gemm_mma_fp4_b would, warp-reduces in the same fixed order, and
// writes the UNSCALED fp32 partial to P[(mt*nsplit+s)*256 + tid]. gemm_mma_splitk_reduce_b then
// sums the nsplit partials in FIXED s order and applies the epilogue.
//
// BATCH-INVARIANCE: nsplit and the chunk boundaries are functions of the weight shape (K, and M via
// the host-side tile cap) ONLY — never of N — and every reduction is fixed-order (no atomics, ever;
// see the Marlin note above). A decode (N=1) and a verify (N<=16) see identical split geometry and
// identical per-column arithmetic, so column 0 is bit-identical at every N. Gate: --probe-binv;
// force the path on small models with GB10_GEMM_SPLITK=<S>.
extern "C" __global__ __launch_bounds__(256, 6) void gemm_mma_fp4_splitk_b(
    float* P, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const bool wide = (N > 8);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;
    const int chunk = (npair + nsplit - 1) / nsplit;   // pair-range per split; K-only

    __shared__ float sh[MMA_SMEM];
    for (int work = blockIdx.x; work < ntm * nsplit; work += gridDim.x) {
        // `sh` is reused across work items — barrier here, same reason as the unsplit tile loop.
        __syncthreads();
        const int mt = work / nsplit, s = work - mt * nsplit;
        const int p0 = s * chunk;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        mma_fp4_pairs(acc, p0 + warp, min(p0 + chunk, npair), Wt32, Sct, X, xr0, xr1, mt, nblk, g, t, wide);

        P[(long long)work * 256 + threadIdx.x] = mma_warp_reduce(sh, acc);   // UNSCALED fp32 partial
    }
}

// 3A: Single-weight-read split-K NVFP4 MMA for concurrent batches `N = 17..=32`:
// Reads `Wt` and `Sct` ONCE across all 4x8=32 columns (`NC=4`) using `mma_fp4_pairs_wide<4>`,
// writing two 256-slot FP32 partials per (mt, split) -> 2x less weight DRAM bandwidth at c=17..32.
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp4_splitk_n32_b(
    float* P, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;
    const int chunk = (npair + nsplit - 1) / nsplit;

    __shared__ float sh[MMA_SMEM];
    for (int work = blockIdx.x; work < ntm * nsplit; work += gridDim.x) {
        __syncthreads();
        const int mt = work / nsplit, s = work - mt * nsplit;
        const int p0 = s * chunk;
        float acc[4][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};

        mma_fp4_pairs_wide<4>(acc, p0 + warp, min(p0 + chunk, npair), Wt32, Sct, X, K, N, mt, nblk, g, t);

        P[((long long)work * 2 + 0) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[0]);
        __syncthreads();
        P[((long long)work * 2 + 1) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[2]);
    }
}

// Single-weight-read 64-col split-K NVFP4 MMA (`N = 33..=64` packed verify & DWarp-v2 draft):
// Reads `Wt` and `Sct` ONCE across all 8x8=64 columns (`NC=8`) using `mma_fp4_pairs_wide<8>`,
// writing four 256-slot FP32 partials per (mt, split) -> 0-ULP batch-invariant with splitk[_n32].
extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp4_splitk_n64_b(
    float* P, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;
    const int chunk = (npair + nsplit - 1) / nsplit;

    __shared__ float sh[MMA_SMEM];
    for (int work = blockIdx.x; work < ntm * nsplit; work += gridDim.x) {
        __syncthreads();
        const int mt = work / nsplit, s = work - mt * nsplit;
        const int p0 = s * chunk;
        float acc[8][4];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
        }

        mma_fp4_pairs_wide<8>(acc, p0 + warp, min(p0 + chunk, npair), Wt32, Sct, X, K, N, mt, nblk, g, t);

        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
            if (cg > 0) __syncthreads();
            P[((long long)work * 4 + cg) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[cg * 2]);
        }
    }
}

// Single-weight-read 128-col split-K NVFP4 MMA (`N = 65..=128` packed c=16..32 verify & DWarp-v2 draft):
// Reads `Wt` and `Sct` ONCE across all 16x8=128 columns (`NC=16`) using `mma_fp4_pairs_wide<16>`,
// writing eight 256-slot FP32 partials per (mt, split) -> 0-ULP batch-invariant with splitk[_n32|_n64].
extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp4_splitk_n128_b(
    float* P, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sct,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    const int ntm = M >> 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const uint32_t* Wt32 = reinterpret_cast<const uint32_t*>(Wt);
    const int npair = nblk >> 1;
    const int chunk = (npair + nsplit - 1) / nsplit;

    __shared__ float sh[MMA_SMEM];
    for (int work = blockIdx.x; work < ntm * nsplit; work += gridDim.x) {
        __syncthreads();
        const int mt = work / nsplit, s = work - mt * nsplit;
        const int p0 = s * chunk;
        float acc[16][4];
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
        }

        mma_fp4_pairs_wide<16>(acc, p0 + warp, min(p0 + chunk, npair), Wt32, Sct, X, K, N, mt, nblk, g, t);

        #pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            if (cg > 0) __syncthreads();
            P[((long long)work * 8 + cg) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[cg * 2]);
        }
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_n32_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ gs,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 2 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 512];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = gs ? (v * gs[mt]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_n64_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ gs,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 4 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 1024];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = gs ? (v * gs[mt]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_n128_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ gs,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 8 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 2048];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = gs ? (v * gs[mt]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

// The second pass: one block per output tile, 256 threads = the 256 (m, n) fragment slots. Sum the
// nsplit partials in FIXED s order, then the usual epilogue — per-tile gs scale, bf16 store, or the
// unrounded fp32 store to Cf for the FP32-preserving TP=2 path (exactly mma_epilogue's semantics).
extern "C" __global__ void gemm_mma_splitk_reduce_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ gs,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const long long base = (long long)mt * nsplit * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 256];   // FIXED order s=0..S-1

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = gs ? (v * gs[mt]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;          // FP32-preserving partial (no round here)
        else    C[(long long)n * M + m] = f2b(o);
    }
}

// Per-row-scaled fixed-order split-K reduce twins (for W::Fp8 high-SM split-K).
extern "C" __global__ void gemm_mma_splitk_reduce_row_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ RowScale,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const long long base = (long long)mt * nsplit * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 256];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = RowScale ? (v * RowScale[m]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_row_n32_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ RowScale,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 2 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 512];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = RowScale ? (v * RowScale[m]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_row_n64_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ RowScale,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 4 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 1024];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = RowScale ? (v * RowScale[m]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

extern "C" __global__ void gemm_mma_splitk_reduce_row_n128_b(
    __nv_bfloat16* C, const float* __restrict__ P, const float* __restrict__ RowScale,
    int M, int N, int nsplit, float* Cf)
{
    const int mt = blockIdx.x;
    const int cg = blockIdx.y;
    const int col0 = cg * 16;
    if (col0 >= N) return;
    const long long base = ((long long)mt * nsplit * 8 + cg) * 256 + threadIdx.x;
    float v = 0.0f;
    for (int s = 0; s < nsplit; s++) v += P[base + (long long)s * 2048];

    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int g = rlane >> 2, t = rlane & 3, sub = rslot >> 2, i = rslot & 3;
    const int m = mt * 16 + g + ((i >= 2) ? 8 : 0);
    const int n = col0 + sub * 8 + 2 * t + (i & 1);
    if (n < N && m < M) {
        const float o = RowScale ? (v * RowScale[m]) : v;
        if (Cf) Cf[(long long)n * M + m] = o;
        else    C[(long long)n * M + m] = f2b(o);
    }
}

// ---- FP8 E4M3. Scales are per output ROW, constant over K, so nothing folds into the fragment and
// the row scale is applied once to the f32 accumulator in the epilogue.
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, col0 = blockIdx.y * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const bool wide = (col0 + 8 < N);

    const int n_lo = col0 + g, n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt) + (long long)mt * nblk * 32 + lane;

    if (warp < nblk) {
        uint2 w_cur = Wt64[(long long)warp * 32];
        for (int kb = warp; kb < nblk; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint2 w_next;
            if (kb_next < nblk) w_next = Wt64[(long long)kb_next * 32];

            uint32_t ra[4];
            ra[0] = fp8_u16_bf16((uint16_t)(w_cur.x));
            ra[1] = fp8_u16_bf16((uint16_t)(w_cur.x >> 16));
            ra[2] = fp8_u16_bf16((uint16_t)(w_cur.y));
            ra[3] = fp8_u16_bf16((uint16_t)(w_cur.y >> 16));

            const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 4));
            uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
            mma_m16n8k16(acc[0], ra, rb0);

            if (wide) {
                const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 4));
                uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                mma_m16n8k16(acc[1], ra, rb1);
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue(sh, acc, C, RowScale, nullptr, mt, M, N, Cf, col0);
}

// 2-tile-per-CTA FP8 k16 decode/verify GEMM (`M >= 4096`, `N <= 16`): shares X loads across two
// adjacent 16-row tiles and keeps two independent weight streams in flight to saturate LPDDR
// bandwidth on short-K shapes (e.g. Qwen3.6 GDN `in_proj` 12352x2048). 0-ULP identical to `gemm_mma_fp8_b`.
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_t2_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt0 = 2 * blockIdx.x, mt1 = mt0 + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const bool wide = (8 < N);

    const long long xr0 = (long long)(g < N ? g : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt0 = reinterpret_cast<const uint2*>(Wt) + (long long)mt0 * nblk * 32 + lane;
    const uint2* Wt1 = reinterpret_cast<const uint2*>(Wt) + (long long)mt1 * nblk * 32 + lane;

    if (warp < nblk) {
        uint2 w0_cur = Wt0[(long long)warp * 32];
        uint2 w1_cur = Wt1[(long long)warp * 32];
        for (int kb = warp; kb < nblk; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint2 w0_next, w1_next;
            if (kb_next < nblk) {
                w0_next = Wt0[(long long)kb_next * 32];
                w1_next = Wt1[(long long)kb_next * 32];
            }
            const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 4));
            uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
            uint32_t rb1[2];
            if (wide) {
                const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 4));
                rb1[0] = Xh[t]; rb1[1] = Xh[t + 4];
            }
            uint32_t ra0[4] = {
                fp8_u16_bf16((uint16_t)(w0_cur.x)),
                fp8_u16_bf16((uint16_t)(w0_cur.x >> 16)),
                fp8_u16_bf16((uint16_t)(w0_cur.y)),
                fp8_u16_bf16((uint16_t)(w0_cur.y >> 16))
            };
            mma_m16n8k16(acc0[0], ra0, rb0);
            if (wide) mma_m16n8k16(acc0[1], ra0, rb1);

            uint32_t ra1[4] = {
                fp8_u16_bf16((uint16_t)(w1_cur.x)),
                fp8_u16_bf16((uint16_t)(w1_cur.x >> 16)),
                fp8_u16_bf16((uint16_t)(w1_cur.y)),
                fp8_u16_bf16((uint16_t)(w1_cur.y >> 16))
            };
            mma_m16n8k16(acc1[0], ra1, rb0);
            if (wide) mma_m16n8k16(acc1[1], ra1, rb1);

            w0_cur = w0_next;
            w1_cur = w1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue(sh, acc0, C, RowScale, nullptr, mt0, M, N, Cf, 0);
    __syncthreads();
    mma_epilogue(sh, acc1, C, RowScale, nullptr, mt1, M, N, Cf, 0);
}

template <int NC>
__device__ __forceinline__ void gemm_mma_fp8_wide_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    float acc[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt) + (long long)mt * nblk * 32 + lane;
    if (warp < nblk) {
        uint2 w_cur = Wt64[(long long)warp * 32];
        for (int kb = warp; kb < nblk; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint2 w_next;
            if (kb_next < nblk) w_next = Wt64[(long long)kb_next * 32];
            uint32_t ra[4] = {
                fp8_u16_bf16((uint16_t)(w_cur.x)),
                fp8_u16_bf16((uint16_t)(w_cur.x >> 16)),
                fp8_u16_bf16((uint16_t)(w_cur.y)),
                fp8_u16_bf16((uint16_t)(w_cur.y >> 16))
            };
            const int k0 = kb << 4;
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int cn = c * 8 + g;
                const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                mma_m16n8k16(acc[c], ra, rb);
            }
            w_cur = w_next;
        }
    }
    __shared__ float sh[MMA_SMEM];
    #pragma unroll
    for (int p = 0; p < NC; p += 2) {
        if (p > 0) __syncthreads();
        mma_epilogue(sh, &acc[p], C, RowScale, nullptr, mt, M, N, Cf, p * 8);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_fp8_wide_impl<4>(C, Wt, RowScale, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp8_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_fp8_wide_impl<8>(C, Wt, RowScale, X, M, K, N, Cf);
}

// Phase P3: Unified single-k32-panel FP8 decode/verify GEMM (`gemm_mma_fp8_k32_b`).
// Reads the EXACT same `k32` A-frag panel buffer used by `gemm_fp8_row_mx8_b` prefill —
// eliminating the duplicate `fp8e_map` side-buffer (~3.1 GiB saved on TP=1, zero first-prefill
// repack pause) while issuing 128-bit coalesced `uint4` loads (half the load instructions of k16).
// Fixed warp-order K-reduction -> 0.000000e0 batch-invariant across N=1..MAX_VERIFY.
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_k32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, col0 = blockIdx.y * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (col0 + 8 < N);

    const int n_lo = col0 + g, n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < nk32) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);

            // First 16-K half (k = kb*32 .. kb*32 + 15) from (a0=x, a1=y)
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            // Second 16-K half (k = kb*32 + 16 .. kb*32 + 31) from (a2=z, a3=w)
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue(sh, acc, C, RowScale, nullptr, mt, M, N, Cf, col0);
}

// 2-tile-per-CTA unified k32 FP8 decode/verify GEMM (`M >= 4096`, `N <= 16`): keeps two
// independent 128-bit weight streams in flight and halves activation reads per CTA -> closes
// the LPDDR latency gap on short-K GDN/Attn projections. 0-ULP identical to `gemm_mma_fp8_k32_b`.
// `__launch_bounds__(256, 3)` (80 regs/thread) eliminates the 48-byte `ptxas` local-memory spill
// that `(256, 4)` (64-reg cap) incurred across the 2-tile double-buffered inner loop.
extern "C" __global__ __launch_bounds__(256, 3) void gemm_mma_fp8_k32_t2_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt0 = 2 * blockIdx.x, mt1 = mt0 + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);

    const long long xr0 = (long long)(g < N ? g : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We0 = reinterpret_cast<const uint4*>(We) + (long long)mt0 * nk32 * 32 + lane;
    const uint4* We1 = reinterpret_cast<const uint4*>(We) + (long long)mt1 * nk32 * 32 + lane;

    if (warp < nk32) {
        uint4 w0_cur = fp8_ldw128_nc(We0 + (long long)warp * 32);
        uint4 w1_cur = fp8_ldw128_nc(We1 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w0_next, w1_next;
            if (kb_next < nk32) {
                w0_next = fp8_ldw128_nc(We0 + (long long)kb_next * 32);
                w1_next = fp8_ldw128_nc(We1 + (long long)kb_next * 32);
            }
            const int k0 = kb << 5;
            // First 16-K half
            {
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                uint32_t rb1[2];
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    rb1[0] = Xh[t]; rb1[1] = Xh[t + 4];
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(acc0[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc0[1], ra, rb1);
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(acc1[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc1[1], ra, rb1);
                }
            }
            // Second 16-K half
            {
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                uint32_t rb1[2];
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    rb1[0] = Xh[t]; rb1[1] = Xh[t + 4];
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(acc0[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc0[1], ra, rb1);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(acc1[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc1[1], ra, rb1);
                }
            }
            w0_cur = w0_next;
            w1_cur = w1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue(sh, acc0, C, RowScale, nullptr, mt0, M, N, Cf, 0);
    __syncthreads();
    mma_epilogue(sh, acc1, C, RowScale, nullptr, mt1, M, N, Cf, 0);
}

// Single-weight-read wide-N unified k32 FP8 MMA GEMM (`N = 17..=64` forest verify):
// Reads `We` once and unpacks `ra[4]` once across all `NC` 8-column subtiles -> 2x-4x fewer
// DRAM weight reads & FP8->BF16 shuffles, 0.000000e0 batch-invariant with `gemm_mma_fp8_k32_b`.
template <int NC>
__device__ __forceinline__ void gemm_mma_fp8_k32_wide_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;

    float acc[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < nk32) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            const int k0 = kb << 5;

            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    #pragma unroll
    for (int p = 0; p < NC; p += 2) {
        if (p > 0) __syncthreads();
        mma_epilogue(sh, &acc[p], C, RowScale, nullptr, mt, M, N, Cf, p * 8);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_k32_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_fp8_k32_wide_impl<4>(C, We, RowScale, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp8_k32_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_fp8_k32_wide_impl<8>(C, We, RowScale, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp8_k32_n128_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ RowScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_fp8_k32_wide_impl<16>(C, We, RowScale, X, M, K, N, Cf);
}

// High-SM fixed-order split-K unified k32 FP8 decode/verify GEMMs (`sms > 48`):
// Saturates 84..188-SM discrete Blackwell GPUs on narrow-M dense projections (`out_proj`, `o_proj`,
// `shared_expert`, `qkv_proj`) with 0.0000000 batch-invariance (split count depends only on shape+SMs).
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_k32_splitk_b(
    float* __restrict__ P, const uint8_t* __restrict__ We,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < kb1) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    P[work * 256 + threadIdx.x] = mma_warp_reduce(sh, acc);
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_fp8_k32_splitk_n32_b(
    float* __restrict__ P, const uint8_t* __restrict__ We,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    float acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < kb1) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    P[(work * 2 + 0) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[0]);
    __syncthreads();
    P[(work * 2 + 1) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[2]);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp8_k32_splitk_n64_b(
    float* __restrict__ P, const uint8_t* __restrict__ We,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    float acc[8][4];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < kb1) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        if (cg > 0) __syncthreads();
        P[(work * 4 + cg) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[cg * 2]);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_fp8_k32_splitk_n128_b(
    float* __restrict__ P, const uint8_t* __restrict__ We,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    float acc[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < kb1) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    #pragma unroll
    for (int cg = 0; cg < 8; ++cg) {
        if (cg > 0) __syncthreads();
        P[(work * 8 + cg) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[cg * 2]);
    }
}

// ---- Deterministic 2D-tiled BF16 MMA GEMM (`gemm_bf16_mma_det_b`): C[N, M] = X[N, K] @ W[M, K]^T.
// Fixed 16x16x16 Tensor-Core tile, fixed warp-order K-reduction (zero atomics, zero cuBLAS heuristics).
// Address-invariant, rank-invariant across TP=1..8, and 0.000000e0 batch-invariant across ALL N=1..512!
// Replaces 42,000+ scalar `gemm_binv_b` 16-col slice launches on prefill router / QSA qk_proj / shared_gate.
// Grid: (ceil(M/16), ceil(N/16), 1), Block: (256, 1, 1). Requires K % 16 == 0, M >= 1.
extern "C" __global__ __launch_bounds__(256) void gemm_bf16_mma_det_b(
    __nv_bfloat16* C, const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N)
{
    const int mt = blockIdx.x, nt = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const int k_u32 = K >> 1;

    const int n0_base = nt * 16;
    const bool wide = (n0_base + 8 < N);
    const int n_lo = n0_base + g;
    const int n_hi = n0_base + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    const int mr0 = mt * 16 + g;
    const int mr1 = mt * 16 + g + 8;
    const bool ok0 = (mr0 < M);
    const bool ok1 = (mr1 < M);
    const uint32_t* W0 = reinterpret_cast<const uint32_t*>(W) + (long long)(ok0 ? mr0 : 0) * k_u32;
    const uint32_t* W1 = reinterpret_cast<const uint32_t*>(W) + (long long)(ok1 ? mr1 : 0) * k_u32;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        const int ku = kb << 3;
        uint32_t ra[4];
        ra[0] = ok0 ? W0[ku + t]     : 0u;
        ra[1] = ok1 ? W1[ku + t]     : 0u;
        ra[2] = ok0 ? W0[ku + t + 4] : 0u;
        ra[3] = ok1 ? W1[ku + t + 4] : 0u;

        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 4));
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        mma_m16n8k16(acc[0], ra, rb0);

        if (wide) {
            const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 4));
            uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
            mma_m16n8k16(acc[1], ra, rb1);
        }
    }

    __shared__ float sh[MMA_SMEM];
    const float v = mma_warp_reduce(sh, acc);
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int m = mt * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int n = n0_base + sub * 8 + 2 * te + (ie & 1);
    if (n < N && m < M) {
        C[(long long)n * M + m] = f2b(v);
    }
}

// ---- 48-SM Vectorized Small-M BF16 GEMV/GEMM (`gemm_bf16_vec_b`):
// 1 warp per output row (4 rows/block -> 64 blocks for M=256 router, 160 blocks for M=640 QSA,
// 1 block for M=1 shared_expert_gate), 128-bit `uint4` weight reuse across up to 16 columns per y-tile,
// zero smem, zero `.local` spills, fixed warp-shuffle reduction -> 0.000000e0 batch-invariant across ALL N!
// Grid: (ceil(M/4), ceil(N/16), 1), Block: (128, 1, 1). Requires K % 8 == 0.
extern "C" __global__ __launch_bounds__(128, 8) void gemm_bf16_vec_b(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= M) return;
    const int n0 = blockIdx.y * 16;
    const int n_rem = min(16, N - n0);
    const int k_u4 = K >> 3;
    const uint4* W8 = reinterpret_cast<const uint4*>(W) + (long long)m * k_u4;
    const uint4* X8 = reinterpret_cast<const uint4*>(X);

    if (n_rem <= 4) {
        const int c0 = n0 + 0;
        const int c1 = (n_rem > 1) ? (n0 + 1) : c0;
        const int c2 = (n_rem > 2) ? (n0 + 2) : c0;
        const int c3 = (n_rem > 3) ? (n0 + 3) : c0;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 wv = W8[k];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float f0 = b2f(w0.x), f1 = b2f(w0.y), f2 = b2f(w1.x), f3 = b2f(w1.y);
            const float f4 = b2f(w2.x), f5 = b2f(w2.y), f6 = b2f(w3.x), f7 = b2f(w3.y);
            auto acc_col = [&](float& acc, int col) {
                const uint4 xv = X8[(long long)col * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                acc += f0 * b2f(x0.x) + f1 * b2f(x0.y) + f2 * b2f(x1.x) + f3 * b2f(x1.y)
                     + f4 * b2f(x2.x) + f5 * b2f(x2.y) + f6 * b2f(x3.x) + f7 * b2f(x3.y);
            };
            acc_col(a0, c0);
            if (n_rem > 1) acc_col(a1, c1);
            if (n_rem > 2) acc_col(a2, c2);
            if (n_rem > 3) acc_col(a3, c3);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
            if (n_rem > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
            if (n_rem > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
            if (n_rem > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        }
        if (lane == 0) {
            C[(long long)(n0 + 0) * M + m] = f2b(a0);
            if (n_rem > 1) C[(long long)(n0 + 1) * M + m] = f2b(a1);
            if (n_rem > 2) C[(long long)(n0 + 2) * M + m] = f2b(a2);
            if (n_rem > 3) C[(long long)(n0 + 3) * M + m] = f2b(a3);
        }
    } else if (n_rem <= 8) {
        const int c0 = n0 + 0, c1 = n0 + 1, c2 = n0 + 2, c3 = n0 + 3, c4 = n0 + 4;
        const int c5 = (n_rem > 5) ? (n0 + 5) : c0;
        const int c6 = (n_rem > 6) ? (n0 + 6) : c0;
        const int c7 = (n_rem > 7) ? (n0 + 7) : c0;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 wv = W8[k];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float f0 = b2f(w0.x), f1 = b2f(w0.y), f2 = b2f(w1.x), f3 = b2f(w1.y);
            const float f4 = b2f(w2.x), f5 = b2f(w2.y), f6 = b2f(w3.x), f7 = b2f(w3.y);
            auto acc_col = [&](float& acc, int col) {
                const uint4 xv = X8[(long long)col * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                acc += f0 * b2f(x0.x) + f1 * b2f(x0.y) + f2 * b2f(x1.x) + f3 * b2f(x1.y)
                     + f4 * b2f(x2.x) + f5 * b2f(x2.y) + f6 * b2f(x3.x) + f7 * b2f(x3.y);
            };
            acc_col(a0, c0); acc_col(a1, c1); acc_col(a2, c2); acc_col(a3, c3); acc_col(a4, c4);
            if (n_rem > 5) acc_col(a5, c5);
            if (n_rem > 6) acc_col(a6, c6);
            if (n_rem > 7) acc_col(a7, c7);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
            a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
            if (n_rem > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
            if (n_rem > 6) a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off);
            if (n_rem > 7) a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
        }
        if (lane == 0) {
            C[(long long)(n0 + 0) * M + m] = f2b(a0);
            C[(long long)(n0 + 1) * M + m] = f2b(a1);
            C[(long long)(n0 + 2) * M + m] = f2b(a2);
            C[(long long)(n0 + 3) * M + m] = f2b(a3);
            C[(long long)(n0 + 4) * M + m] = f2b(a4);
            if (n_rem > 5) C[(long long)(n0 + 5) * M + m] = f2b(a5);
            if (n_rem > 6) C[(long long)(n0 + 6) * M + m] = f2b(a6);
            if (n_rem > 7) C[(long long)(n0 + 7) * M + m] = f2b(a7);
        }
    } else {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        float a8 = 0.f, a9 = 0.f, a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f, a14 = 0.f, a15 = 0.f;
        for (int k = lane; k < k_u4; k += 32) {
            const uint4 wv = W8[k];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float f0 = b2f(w0.x), f1 = b2f(w0.y), f2 = b2f(w1.x), f3 = b2f(w1.y);
            const float f4 = b2f(w2.x), f5 = b2f(w2.y), f6 = b2f(w3.x), f7 = b2f(w3.y);
            auto acc_col = [&](float& acc, int col) {
                const uint4 xv = X8[(long long)col * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                acc += f0 * b2f(x0.x) + f1 * b2f(x0.y) + f2 * b2f(x1.x) + f3 * b2f(x1.y)
                     + f4 * b2f(x2.x) + f5 * b2f(x2.y) + f6 * b2f(x3.x) + f7 * b2f(x3.y);
            };
            acc_col(a0, n0 + 0); acc_col(a1, n0 + 1); acc_col(a2, n0 + 2); acc_col(a3, n0 + 3);
            acc_col(a4, n0 + 4); acc_col(a5, n0 + 5); acc_col(a6, n0 + 6); acc_col(a7, n0 + 7);
            acc_col(a8, n0 + 8);
            if (n_rem > 9)  acc_col(a9,  n0 + 9);
            if (n_rem > 10) acc_col(a10, n0 + 10);
            if (n_rem > 11) acc_col(a11, n0 + 11);
            if (n_rem > 12) acc_col(a12, n0 + 12);
            if (n_rem > 13) acc_col(a13, n0 + 13);
            if (n_rem > 14) acc_col(a14, n0 + 14);
            if (n_rem > 15) acc_col(a15, n0 + 15);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off); a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off); a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off); a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
            a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off); a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
            a8 += __shfl_down_sync(0xFFFFFFFFu, a8, off);
            if (n_rem > 9)  a9  += __shfl_down_sync(0xFFFFFFFFu, a9,  off);
            if (n_rem > 10) a10 += __shfl_down_sync(0xFFFFFFFFu, a10, off);
            if (n_rem > 11) a11 += __shfl_down_sync(0xFFFFFFFFu, a11, off);
            if (n_rem > 12) a12 += __shfl_down_sync(0xFFFFFFFFu, a12, off);
            if (n_rem > 13) a13 += __shfl_down_sync(0xFFFFFFFFu, a13, off);
            if (n_rem > 14) a14 += __shfl_down_sync(0xFFFFFFFFu, a14, off);
            if (n_rem > 15) a15 += __shfl_down_sync(0xFFFFFFFFu, a15, off);
        }
        if (lane == 0) {
            C[(long long)(n0 + 0) * M + m] = f2b(a0); C[(long long)(n0 + 1) * M + m] = f2b(a1);
            C[(long long)(n0 + 2) * M + m] = f2b(a2); C[(long long)(n0 + 3) * M + m] = f2b(a3);
            C[(long long)(n0 + 4) * M + m] = f2b(a4); C[(long long)(n0 + 5) * M + m] = f2b(a5);
            C[(long long)(n0 + 6) * M + m] = f2b(a6); C[(long long)(n0 + 7) * M + m] = f2b(a7);
            C[(long long)(n0 + 8) * M + m] = f2b(a8);
            if (n_rem > 9)  C[(long long)(n0 + 9)  * M + m] = f2b(a9);
            if (n_rem > 10) C[(long long)(n0 + 10) * M + m] = f2b(a10);
            if (n_rem > 11) C[(long long)(n0 + 11) * M + m] = f2b(a11);
            if (n_rem > 12) C[(long long)(n0 + 12) * M + m] = f2b(a12);
            if (n_rem > 13) C[(long long)(n0 + 13) * M + m] = f2b(a13);
            if (n_rem > 14) C[(long long)(n0 + 14) * M + m] = f2b(a14);
            if (n_rem > 15) C[(long long)(n0 + 15) * M + m] = f2b(a15);
        }
    }
}

// High-SM 1-CTA-per-row BF16 GEMV/GEMM (`gemm_bf16_vec_hi_b`):
// Saturates 84..188-SM discrete Blackwell GPUs on narrow-M BF16 routers (`M=256, K=2048 -> 256 CTAs`
// = 1.5 waves, 1 single `uint4` load per thread across 8 warps, fixed-order warp+SMEM reduce ->
// 0.000000e0 batch-invariant across ALL N=1..64, 0 B spills).
// Grid: (M, ceil(N/8), 1), Block: (256, 1, 1). Requires K % 8 == 0.
extern "C" __global__ __launch_bounds__(256, 6) void gemm_bf16_vec_hi_b(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int n0 = blockIdx.y * 8;
    const int n_rem = min(8, N - n0);
    if (n_rem <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int k_u4 = K >> 3;
    const uint4* W8 = reinterpret_cast<const uint4*>(W) + (long long)m * k_u4;
    const uint4* X8 = reinterpret_cast<const uint4*>(X);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = tid; k < k_u4; k += 256) {
        const uint4 wv = W8[k];
        const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float f0 = b2f(w0.x), f1 = b2f(w0.y), f2 = b2f(w1.x), f3 = b2f(w1.y);
        const float f4 = b2f(w2.x), f5 = b2f(w2.y), f6 = b2f(w3.x), f7 = b2f(w3.y);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_rem) {
                const uint4 xv = X8[(long long)(n0 + c) * k_u4 + k];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                acc[c] += f0 * b2f(x0.x) + f1 * b2f(x0.y) + f2 * b2f(x1.x) + f3 * b2f(x1.y)
                        + f4 * b2f(x2.x) + f5 * b2f(x2.y) + f6 * b2f(x3.x) + f7 * b2f(x3.y);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_rem) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[c] += __shfl_down_sync(0xFFFFFFFFu, acc[c], off);
            }
        }
    }
    __shared__ float sh[8][8];
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sh[c][warp] = acc[c];
        }
    }
    __syncthreads();
    if (tid < n_rem) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sh[tid][w];
        C[(long long)(n0 + tid) * M + m] = f2b(s);
    }
}

// ---- Fused 48-SM Hyper-Connection FP8 Split-K Down (`hc_down_sk_fp8_b`):
// Computes unscaled FP32 split-K partials `dd_part[sk, n, m]` for `hc.down` [M=lr, K=rw] (M=256, K=8192).
// Grid: (M/16, SK, 1) = (16, 6, 1) = 96 blocks = exact 2.0 waves on 48 SMs (zero wave tail!).
// 2-stage register prefetch + hardware `cvt.rn.f16x2.e4m3x2` + `N<=8` half-MMA skip.
// Fixed SK across all N=1..=16 -> 0.000000e0 batch-invariant.
extern "C" __global__ __launch_bounds__(256, 4) void hc_down_sk_fp8_b(
    float* __restrict__ dd_part, const uint8_t* __restrict__ Wt,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int SK)
{
    const int mt = blockIdx.x, sk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4;
    const int kb0 = (sk * nblk) / SK;
    const int kb1 = ((sk + 1) * nblk) / SK;
    const bool wide = (N > 8);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt) + (long long)mt * nblk * 32 + lane;

    if (kb0 + warp < kb1) {
        uint2 w_cur = Wt64[(long long)(kb0 + warp) * 32];
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint2 w_next;
            if (kb_next < kb1) w_next = Wt64[(long long)kb_next * 32];

            uint32_t ra[4];
            ra[0] = fp8_u16_bf16((uint16_t)(w_cur.x));
            ra[1] = fp8_u16_bf16((uint16_t)(w_cur.x >> 16));
            ra[2] = fp8_u16_bf16((uint16_t)(w_cur.y));
            ra[3] = fp8_u16_bf16((uint16_t)(w_cur.y >> 16));

            const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 4));
            uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
            mma_m16n8k16(acc[0], ra, rb0);

            if (wide) {
                const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 4));
                uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                mma_m16n8k16(acc[1], ra, rb1);
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const float v = mma_warp_reduce(sh, acc);
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int m = mt * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * te + (ie & 1);
    if (n < N && m < M) {
        dd_part[((long long)sk * N + n) * M + m] = v;
    }
}

// Phase P3: Unified single-k32-panel twin of `hc_down_sk_fp8_b` (shares `We` with `hc_down_silu_mx8_b`).
extern "C" __global__ __launch_bounds__(256, 4) void hc_down_sk_fp8_k32_b(
    float* __restrict__ dd_part, const uint8_t* __restrict__ We,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int SK)
{
    const int mt = blockIdx.x, sk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (sk * nk32) / SK;
    const int kb1 = ((sk + 1) * nk32) / SK;
    const bool wide = (N > 8);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < kb1) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);

            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const float v = mma_warp_reduce(sh, acc);
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int m = mt * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * te + (ie & 1);
    if (n < N && m < M) {
        dd_part[((long long)sk * N + n) * M + m] = v;
    }
}

// ---- Fused 8-Warp Hyper-Connection SK-Reduce + SiLU/hc + FP8 Up + Stream Mix (`hc_up_mix_fp8_b`):
// 8 warps/block (`blockDim = 256`) issue all 8 DRAM tile reads simultaneously per stream `s` with
// 2-stage register prefetch + hardware `cvt.rn.f16x2.e4m3x2` + `N<=8` half-MMA skip!
// Dynamic smem: `(MMA_SMEM * 4 + N * lr * 2)` bytes (12-16 KB).
// Grid: (h/16, 1, 1), Block: (256, 1, 1). Requires N <= 16, h % 16 == 0, lr % 16 == 0.
extern "C" __global__ __launch_bounds__(256, 4) void hc_up_mix_fp8_b(
    __nv_bfloat16* __restrict__ x_out,
    const uint8_t* __restrict__ Wt_up,
    const float* __restrict__ up_scale,
    const __nv_bfloat16* __restrict__ hn,
    const float* __restrict__ dd_part,
    const float* __restrict__ down_scale,
    int h, int hc, int lr, int N, int SK)
{
    extern __shared__ unsigned char smem_raw[];
    float* sh = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* dd_sh = reinterpret_cast<__nv_bfloat16*>(sh + MMA_SMEM);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int mt_h = blockIdx.x;
    const int h_tiles = h >> 4;
    const int nblk = lr >> 4;
    const long long rw = (long long)h * hc;
    const float inv_hc = 1.0f / (float)hc;
    const bool wide = (N > 8);

    // 1) Fixed-order split-K sum + row scale + bf16 round + silu(v / hc) -> smem `dd_sh[N, lr]`.
    for (int idx = tid; idx < N * lr; idx += 256) {
        const int n = idx / lr, k = idx % lr;
        float sum = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            sum += dd_part[((long long)sk * N + n) * lr + k];
        }
        const float v = b2f(f2b(sum * down_scale[k]));
        dd_sh[idx] = f2b(silu_f(v * inv_hc));
    }
    __syncthreads();

    const int xr0 = (g     < N ? g     : N - 1) * lr;
    const int xr1 = (g + 8 < N ? g + 8 : N - 1) * lr;
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt_up);

    const int rlane = tid & 31, rslot = tid >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int row_i = mt_h * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int col_n = sub * 8 + 2 * te + (ie & 1);

    float mix_acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int mt = s * h_tiles + mt_h;
        const uint2* Wp = Wt64 + (long long)mt * nblk * 32 + lane;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if (warp < nblk) {
            uint2 w_cur = Wp[(long long)warp * 32];
            for (int kb = warp; kb < nblk; kb += MMA_NW) {
                const int kb_next = kb + MMA_NW;
                uint2 w_next;
                if (kb_next < nblk) w_next = Wp[(long long)kb_next * 32];

                uint32_t ra[4];
                ra[0] = fp8_u16_bf16((uint16_t)(w_cur.x));
                ra[1] = fp8_u16_bf16((uint16_t)(w_cur.x >> 16));
                ra[2] = fp8_u16_bf16((uint16_t)(w_cur.y));
                ra[3] = fp8_u16_bf16((uint16_t)(w_cur.y >> 16));

                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 4));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);

                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 4));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
                w_cur = w_next;
            }
        }
        const float v = mma_warp_reduce(sh, acc);
        if (s + 1 < hc) __syncthreads();
        if (col_n < N && row_i < h) {
            const long long u_row = (long long)s * h + row_i;
            const float u_val = b2f(f2b(v * up_scale[u_row]));
            const float gate = 1.0f / (1.0f + __expf(-u_val));
            mix_acc += gate * b2f(hn[(long long)col_n * rw + u_row]);
        }
    }

    if (col_n < N && row_i < h) {
        x_out[(long long)col_n * h + row_i] = f2b(mix_acc * inv_hc);
    }
}

// Phase P3: Unified single-k32-panel twin of `hc_up_mix_fp8_b` (shares `We_up` with `hc_up_mix_mx8_b`).
extern "C" __global__ __launch_bounds__(256, 4) void hc_up_mix_fp8_k32_b(
    __nv_bfloat16* __restrict__ x_out,
    const uint8_t* __restrict__ We_up,
    const float* __restrict__ up_scale,
    const __nv_bfloat16* __restrict__ hn,
    const float* __restrict__ dd_part,
    const float* __restrict__ down_scale,
    int h, int hc, int lr, int N, int SK)
{
    extern __shared__ unsigned char smem_raw[];
    float* sh = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* dd_sh = reinterpret_cast<__nv_bfloat16*>(sh + MMA_SMEM);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int mt_h = blockIdx.x;
    const int h_tiles = h >> 4;
    const int nk32 = lr >> 5;
    const long long rw = (long long)h * hc;
    const float inv_hc = 1.0f / (float)hc;
    const bool wide = (N > 8);
    const uint4* We128 = reinterpret_cast<const uint4*>(We_up);

    // 4-stream hoisted L1-bypass weight prefetch for Qwen4 (`hc == 4, lr == 256 -> nk32 == 8`):
    // issues ALL 4 streams' global DRAM loads in parallel BEFORE the `dd_part` reduction loop,
    // collapsing 4 serial DRAM round-trip stalls into 1 overlapped with L2 split-K reduction!
    const bool hoist4 = (hc == 4 && nk32 == MMA_NW);
    uint4 w_h0 = make_uint4(0, 0, 0, 0), w_h1 = make_uint4(0, 0, 0, 0);
    uint4 w_h2 = make_uint4(0, 0, 0, 0), w_h3 = make_uint4(0, 0, 0, 0);
    if (hoist4) {
        const long long base_w = (long long)warp * 32 + lane;
        w_h0 = fp8_ldw128_nc(We128 + (long long)(0 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h1 = fp8_ldw128_nc(We128 + (long long)(1 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h2 = fp8_ldw128_nc(We128 + (long long)(2 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h3 = fp8_ldw128_nc(We128 + (long long)(3 * h_tiles + mt_h) * nk32 * 32 + base_w);
    }

    const int lr4 = lr >> 2;
    const int tot4 = N * lr4;
    const float4* dp4_base = reinterpret_cast<const float4*>(dd_part);
    const float4* ds4_base = reinterpret_cast<const float4*>(down_scale);
    uint2* dd_sh4 = reinterpret_cast<uint2*>(dd_sh);
    for (int idx = tid; idx < tot4; idx += 256) {
        const int n  = (lr4 == 64) ? (idx >> 6) : (idx / lr4);
        const int k4 = (lr4 == 64) ? (idx & 63) : (idx % lr4);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float4* p = dp4_base + (long long)n * lr4 + k4;
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v4 = p[(long long)sk * tot4];
            s0 += v4.x; s1 += v4.y; s2 += v4.z; s3 += v4.w;
        }
        const float4 ds4 = __ldg(ds4_base + k4);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s0 * ds4.x)) * inv_hc),
            silu_f(b2f(f2b(s1 * ds4.y)) * inv_hc));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s2 * ds4.z)) * inv_hc),
            silu_f(b2f(f2b(s3 * ds4.w)) * inv_hc));
        uint2 out4;
        out4.x = *reinterpret_cast<const unsigned*>(&b01);
        out4.y = *reinterpret_cast<const unsigned*>(&b23);
        dd_sh4[idx] = out4;
    }
    __syncthreads();

    const int xr0 = (g     < N ? g     : N - 1) * lr;
    const int xr1 = (g + 8 < N ? g + 8 : N - 1) * lr;

    const int row_i = mt_h * 16 + (tid & 15);
    const int col_n = tid >> 4;

    float mix_acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int mt = s * h_tiles + mt_h;
        const uint4* Wp = We128 + (long long)mt * nk32 * 32 + lane;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if (hoist4) {
            const uint4 w_cur = (s == 0) ? w_h0 : ((s == 1) ? w_h1 : ((s == 2) ? w_h2 : w_h3));
            const int kb = warp;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                    fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
        } else if (warp < nk32) {
            uint4 w_cur = fp8_ldw128_nc(Wp + (long long)warp * 32);
            for (int kb = warp; kb < nk32; kb += MMA_NW) {
                const int kb_next = kb + MMA_NW;
                uint4 w_next;
                if (kb_next < nk32) w_next = fp8_ldw128_nc(Wp + (long long)kb_next * 32);

                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(u0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(u0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5));
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(acc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5));
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(acc[1], ra, rb1);
                    }
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16((uint16_t)(v0_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        fp8_u16_bf16((uint16_t)(v0_hi >> hi16)),
                        fp8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5) + 16);
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(acc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5) + 16);
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(acc[1], ra, rb1);
                    }
                }
                w_cur = w_next;
            }
        }
        const float v = mma_warp_reduce_coalesced(sh, acc);
        if (s + 1 < hc) __syncthreads();
        if (col_n < N && row_i < h) {
            const long long u_row = (long long)s * h + row_i;
            const float u_val = b2f(f2b(v * up_scale[u_row]));
            const float gate = 1.0f / (1.0f + __expf(-u_val));
            mix_acc += gate * b2f(hn[(long long)col_n * rw + u_row]);
        }
    }

    if (col_n < N && row_i < h) {
        x_out[(long long)col_n * h + row_i] = f2b(mix_acc * inv_hc);
    }
}

// ================== QWEN FINE-GRAINED FP8 (block-128) DECODE GEMV ==================
//
// C[n,m] = Σ over K/128 blocks kbb of ( Σ over that 128-K span of code·x ) · scale_inv[m/128, kbb]
//
// Qwen3.8-27B-FP8 layout (quant_method "fp8", weight_block_size [128,128]): weights are RAW
// row-major E4M3 (MMA-repacked at ingest by the loader — same tile order as gemm_mma_fp8_b),
// scales are BF16 weight_scale_inv [M/128, K/128] upcast to f32 on upload. Dequant direction
// verified numerically vs the BF16 source: w = code · scale_inv (rel-L2 2.65e-2, the E4M3 class).
//
// Every 16-row output tile lies wholly inside one 128-row scale band (16 | 128), so the band index
// is a per-block constant `mt>>3`. The k-loop accumulates each 128-K span into a private
// sub-accumulator and folds it × s into the main accumulator at span boundaries — a FIXED
// accumulation order independent of N, so batch-invariance (col 0 == a decode) is preserved the
// same way gemm_mma_fp4_b's is. Requires K % 128 == 0 (asserted at load: every Qwen tensor is).
extern "C" __global__ __launch_bounds__(256, 6) void gemm_mma_fp8_blk_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const float* __restrict__ BlkScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, col0 = blockIdx.y * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4, nkbb = K >> 7;

    const int band = mt >> 3;                       // 128-row scale band of this output tile
    const int n_lo = col0 + g, n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    float acc[2][4]  = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float accb[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);

    int kbb = 0; float s = BlkScale[band * nkbb];   // span 0's scale
    for (int kb = warp; kb < nblk; kb += MMA_NW) {
        if ((kb >> 3) != kbb) {                     // crossed a 128-K boundary: fold, reset, re-read
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[i >> 2][i & 3] += accb[i >> 2][i & 3] * s;
            #pragma unroll
            for (int i = 0; i < 8; i++) accb[i >> 2][i & 3] = 0.f;
            kbb = kb >> 3;
            s = BlkScale[band * nkbb + kbb];
        }
        const long long tile = (long long)mt * nblk + kb;
        const uint2 w8 = Wt64[tile * 32 + lane];            // ONE 8-byte load = the whole A-fragment

        uint32_t ra[4];
        ra[0] = fp8_pair_bf16(w8.x,       w8.x >>  8);      // row g,   cols 2t, 2t+1
        ra[1] = fp8_pair_bf16(w8.x >> 16, w8.x >> 24);      // row g+8, cols 2t, 2t+1
        ra[2] = fp8_pair_bf16(w8.y,       w8.y >>  8);      // row g,   cols 2t+8, 2t+9
        ra[3] = fp8_pair_bf16(w8.y >> 16, w8.y >> 24);      // row g+8, cols 2t+8, 2t+9

        const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 4));
        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 4));
        uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };

        mma_m16n8k16(accb[0], ra, rb0);
        mma_m16n8k16(accb[1], ra, rb1);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i >> 2][i & 3] += accb[i >> 2][i & 3] * s;   // final span

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc, C, mt, M, N, Cf, col0);
}
// ================== DSV4 FP8 BLOCK-SCALE EPILOGUE GEMM (§12.A.2, §C.3) ==================
//
// C[n,m] (bf16, or f32 into Cf for the TP path) =
//     Σ over K-128 blocks kb of ( raw fp32 block GEMM over codes ) · sa[n,kb] · sb[m/128,kb]
//
// DeepSeek-V4's FP8 weights are NOT our per-row-scaled FP8: the scales are per-128×128-block
// UE8M0 (sb), and the activations arrive pre-quantized as e4m3 codes [N,K] + per-128 UE8M0
// scales sa [N,K/128] (activation quant is a different kernel's job). The weight bytes are the
// SAME MMA-repacked 16x16 tiles as gemm_mma_fp8_b (quant.rs::repack_fp8_mma, 256 B/tile).
//
// EXACTNESS (why the only CPU-reference divergence is f32 addition ORDER):
//   * e4m3 -> bf16 is EXACT for both operands (4 significand bits <= bf16's 8), so the mma's
//     raw block GEMM is the reference's raw code GEMM bit-for-bit (fixed hw add order).
//   * UE8M0 scales are decoded IN-KERNEL as bare powers of two (bit shift, exact — no host
//     pre-decode pass, 4x less scale traffic, and the sa·sb product stays exact). b=0 is
//     2^-127, an f32 SUBNORMAL — the naive `b<<23` would give 0.0; the one-instruction fixup
//     keeps the decode equal to dsv4_load::e8m0_to_f32 on every byte.
//   * Promotion multiplies the raw block partial by sa·sb (pow2 x pow2 = exact in f32), so it
//     introduces NO rounding of its own; pow2 scaling commutes exactly with the f32 sums.
//
// THE WARP-OWNERSHIP RESTRUCTURE (the reason this is not just gemm_mma_fp8_b + a scale):
// the per-128-K promotion must happen on a whole 128-K block's raw partial, so a warp must
// OWN whole 128-K blocks. gemm_mma_fp8_b strides single 16-K blocks across the 8 warps and
// gemm_mma_fp4_b strides PAIRS — under either, one 128-K block (8 blocks = 4 pairs) is split
// across 4 warps and no warp can promote. Here warp w takes 128-blocks w, w+8, w+16, ... and
// walks the block's 4 ADJACENT k-block pairs in order. The pair step keeps fp4_b's DRAM-sector
// argument (:3128-3147): two adjacent 256 B tiles = 512 contiguous bytes per warp per step,
// every load a full sector run. The visit order (block-stride outside, ascending pairs inside)
// is FIXED and N-independent, each warp promotes its own partial in ascending owned-block
// order, and the cross-warp reduce is the existing fixed-order smem one — column 0 is
// bit-identical at every N (N padded to 16 by the usual row-clamps; no atomics anywhere).
//
// Host contract: M % 128 == 0 && K % 128 == 0 && 1 <= N <= 16 (asserted host-side).
extern "C" __global__ __launch_bounds__(256) void gemm_dsv4_fp8_bsb(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sb,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sa,
    int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4, nkb = K >> 7;

    // X rows / sa rows this lane reads, clamped onto valid rows for padding columns — the
    // padding feeds independent accumulators that are never written (invariance: :3120-3124).
    const int n0 = min(2 * t,     N - 1), n1 = min(2 * t + 1, N - 1);
    const int n2 = min(2 * t + 8, N - 1), n3 = min(2 * t + 9, N - 1);
    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const uint8_t* sa0 = Sa + n0 * nkb; const uint8_t* sa1 = Sa + n1 * nkb;
    const uint8_t* sa2 = Sa + n2 * nkb; const uint8_t* sa3 = Sa + n3 * nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);

    for (int kb = warp; kb < nkb; kb += MMA_NW) {
        float raw[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; q++) {                  // the block's 4 adjacent k-block pairs
            const long long tile = (long long)mt * nblk + (kb << 3) + 2 * q;
            const uint2 w0 = Wt64[tile * 32 + lane];        // 256 B tile, one 8 B lane run
            const uint2 w1 = Wt64[tile * 32 + 32 + lane];   // the next tile, back-to-back

            const int k0 = (kb << 7) + (q << 5);            // 2 k-blocks = 32 codes of K
            const uint16_t* Xl = reinterpret_cast<const uint16_t*>(X + xr0 + k0);
            const uint16_t* Xh = reinterpret_cast<const uint16_t*>(X + xr1 + k0);
            const uint32_t x0 = Xl[t], x1 = Xl[t + 4], x2 = Xh[t], x3 = Xh[t + 4];
            const uint32_t y0 = Xl[t + 8], y1 = Xl[t + 12], y2 = Xh[t + 8], y3 = Xh[t + 12];

            uint32_t ra[4];
            ra[0] = fp8_pair_bf16(w0.x,       w0.x >>  8);
            ra[1] = fp8_pair_bf16(w0.x >> 16, w0.x >> 24);
            ra[2] = fp8_pair_bf16(w0.y,       w0.y >>  8);
            ra[3] = fp8_pair_bf16(w0.y >> 16, w0.y >> 24);
            uint32_t rb0[2] = { fp8_pair_bf16(x0, x0 >> 8), fp8_pair_bf16(x1, x1 >> 8) };
            uint32_t rb1[2] = { fp8_pair_bf16(x2, x2 >> 8), fp8_pair_bf16(x3, x3 >> 8) };
            mma_m16n8k16(raw[0], ra, rb0);      // block 2q,   token columns 0..7
            mma_m16n8k16(raw[1], ra, rb1);      // block 2q,   token columns 8..15

            ra[0] = fp8_pair_bf16(w1.x,       w1.x >>  8);
            ra[1] = fp8_pair_bf16(w1.x >> 16, w1.x >> 24);
            ra[2] = fp8_pair_bf16(w1.y,       w1.y >>  8);
            ra[3] = fp8_pair_bf16(w1.y >> 16, w1.y >> 24);
            uint32_t rb2[2] = { fp8_pair_bf16(y0, y0 >> 8), fp8_pair_bf16(y1, y1 >> 8) };
            uint32_t rb3[2] = { fp8_pair_bf16(y2, y2 >> 8), fp8_pair_bf16(y3, y3 >> 8) };
            mma_m16n8k16(raw[0], ra, rb2);      // block 2q+1, token columns 0..7
            mma_m16n8k16(raw[1], ra, rb3);      // block 2q+1, token columns 8..15
        }

        // Promote the warp-local raw partial: sb is per (128-row, 128-K) block — constant over
        // this whole tile — and sa is per token column. All pow2, so every product is exact.
        const float sb = e8m0_f(Sb[(long long)(mt >> 3) * nkb + kb]);
        const float s0 = e8m0_f(sa0[kb]) * sb, s1 = e8m0_f(sa1[kb]) * sb;
        const float s2 = e8m0_f(sa2[kb]) * sb, s3 = e8m0_f(sa3[kb]) * sb;
        acc[0][0] += raw[0][0] * s0;  acc[0][1] += raw[0][1] * s1;   // cols 2t, 2t+1
        acc[0][2] += raw[0][2] * s0;  acc[0][3] += raw[0][3] * s1;
        acc[1][0] += raw[1][0] * s2;  acc[1][1] += raw[1][1] * s3;   // cols 2t+8, 2t+9
        acc[1][2] += raw[1][2] * s2;  acc[1][3] += raw[1][3] * s3;
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc, C, mt, M, N, Cf);
}

// ---- gemm_dsv4_fp8_bsb2 — TWO adjacent 16-row tiles per CTA (R3A.1 E1b).
// Identical per-element contract to gemm_dsv4_fp8_bsb (above): same K-partition (warp w owns
// 128-K blocks w, w+8, ...), same per-block 8 ascending-k mma into a zero-inited raw, same
// per-block promotion by sa*sb (pow2, exact), same fixed ascending-warp epilogue reduce, same
// clamp construction. The two tiles' chains are INDEPENDENT accumulators interleaved in the
// instruction stream (contract-sanctioned ILP); the X fragments are loaded once and shared
// (same values, same columns) — activation reads halve and each warp has two independent
// weight streams in flight, which is the whole point: the single-tile kernel's per-warp
// stream is too short to cover LPDDR latency at the decode shapes (143-165 GB/s ncu).
// Grid: one block per PAIR of 16-row tiles, (M+31)/32 CTAs; M % 128 == 0 in production so the
// has1 guard never fires (kept for generality — a lone-tile CTA's chain is unchanged).
extern "C" __global__ __launch_bounds__(256) void gemm_dsv4_fp8_bsb2(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sb,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sa,
    int M, int K, int N, float* Cf)
{
    const int mt0 = 2 * blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mt1 = mt0 + 1;
    const bool has1 = mt1 * 16 < M;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4, nkb = K >> 7;

    const int n0 = min(2 * t,     N - 1), n1 = min(2 * t + 1, N - 1);
    const int n2 = min(2 * t + 8, N - 1), n3 = min(2 * t + 9, N - 1);
    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const uint8_t* sa0 = Sa + n0 * nkb; const uint8_t* sa1 = Sa + n1 * nkb;
    const uint8_t* sa2 = Sa + n2 * nkb; const uint8_t* sa3 = Sa + n3 * nkb;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);

    for (int kb = warp; kb < nkb; kb += MMA_NW) {
        float raw0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float raw1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; q++) {                  // the block's 4 adjacent k-block pairs
            const long long tile0 = (long long)mt0 * nblk + (kb << 3) + 2 * q;
            const uint2 w00 = Wt64[tile0 * 32 + lane];
            const uint2 w01 = Wt64[tile0 * 32 + 32 + lane];

            const int k0 = (kb << 7) + (q << 5);            // 2 k-blocks = 32 codes of K
            const uint16_t* Xl = reinterpret_cast<const uint16_t*>(X + xr0 + k0);
            const uint16_t* Xh = reinterpret_cast<const uint16_t*>(X + xr1 + k0);
            const uint32_t x0 = Xl[t], x1 = Xl[t + 4], x2 = Xh[t], x3 = Xh[t + 4];
            const uint32_t y0 = Xl[t + 8], y1 = Xl[t + 12], y2 = Xh[t + 8], y3 = Xh[t + 12];
            const uint32_t rb0[2] = { fp8_pair_bf16(x0, x0 >> 8), fp8_pair_bf16(x1, x1 >> 8) };
            const uint32_t rb1[2] = { fp8_pair_bf16(x2, x2 >> 8), fp8_pair_bf16(x3, x3 >> 8) };
            const uint32_t rb2[2] = { fp8_pair_bf16(y0, y0 >> 8), fp8_pair_bf16(y1, y1 >> 8) };
            const uint32_t rb3[2] = { fp8_pair_bf16(y2, y2 >> 8), fp8_pair_bf16(y3, y3 >> 8) };

            uint32_t ra[4];
            ra[0] = fp8_pair_bf16(w00.x,       w00.x >>  8);
            ra[1] = fp8_pair_bf16(w00.x >> 16, w00.x >> 24);
            ra[2] = fp8_pair_bf16(w00.y,       w00.y >>  8);
            ra[3] = fp8_pair_bf16(w00.y >> 16, w00.y >> 24);
            mma_m16n8k16(raw0[0], ra, rb0);      // tile0 block 2q,   token columns 0..7
            mma_m16n8k16(raw0[1], ra, rb1);      // tile0 block 2q,   token columns 8..15
            ra[0] = fp8_pair_bf16(w01.x,       w01.x >>  8);
            ra[1] = fp8_pair_bf16(w01.x >> 16, w01.x >> 24);
            ra[2] = fp8_pair_bf16(w01.y,       w01.y >>  8);
            ra[3] = fp8_pair_bf16(w01.y >> 16, w01.y >> 24);
            mma_m16n8k16(raw0[0], ra, rb2);      // tile0 block 2q+1, token columns 0..7
            mma_m16n8k16(raw0[1], ra, rb3);      // tile0 block 2q+1, token columns 8..15

            if (has1) {
                const long long tile1 = (long long)mt1 * nblk + (kb << 3) + 2 * q;
                const uint2 w10 = Wt64[tile1 * 32 + lane];
                const uint2 w11 = Wt64[tile1 * 32 + 32 + lane];
                ra[0] = fp8_pair_bf16(w10.x,       w10.x >>  8);
                ra[1] = fp8_pair_bf16(w10.x >> 16, w10.x >> 24);
                ra[2] = fp8_pair_bf16(w10.y,       w10.y >>  8);
                ra[3] = fp8_pair_bf16(w10.y >> 16, w10.y >> 24);
                mma_m16n8k16(raw1[0], ra, rb0);  // tile1 block 2q — INDEPENDENT chain
                mma_m16n8k16(raw1[1], ra, rb1);
                ra[0] = fp8_pair_bf16(w11.x,       w11.x >>  8);
                ra[1] = fp8_pair_bf16(w11.x >> 16, w11.x >> 24);
                ra[2] = fp8_pair_bf16(w11.y,       w11.y >>  8);
                ra[3] = fp8_pair_bf16(w11.y >> 16, w11.y >> 24);
                mma_m16n8k16(raw1[0], ra, rb2);  // tile1 block 2q+1
                mma_m16n8k16(raw1[1], ra, rb3);
            }
        }

        // Promote each tile's raw partial by its own (sa*sb) — the same two-operand products
        // in the same ascending owned-block order as the single-tile kernel (all pow2, exact).
        const float s0 = e8m0_f(sa0[kb]), s1 = e8m0_f(sa1[kb]);
        const float s2 = e8m0_f(sa2[kb]), s3 = e8m0_f(sa3[kb]);
        {
            const float sb = e8m0_f(Sb[(long long)(mt0 >> 3) * nkb + kb]);
            const float t0 = s0 * sb, t1 = s1 * sb, t2 = s2 * sb, t3 = s3 * sb;
            acc0[0][0] += raw0[0][0] * t0;  acc0[0][1] += raw0[0][1] * t1;
            acc0[0][2] += raw0[0][2] * t0;  acc0[0][3] += raw0[0][3] * t1;
            acc0[1][0] += raw0[1][0] * t2;  acc0[1][1] += raw0[1][1] * t3;
            acc0[1][2] += raw0[1][2] * t2;  acc0[1][3] += raw0[1][3] * t3;
        }
        if (has1) {
            const float sb = e8m0_f(Sb[(long long)(mt1 >> 3) * nkb + kb]);
            const float t0 = s0 * sb, t1 = s1 * sb, t2 = s2 * sb, t3 = s3 * sb;
            acc1[0][0] += raw1[0][0] * t0;  acc1[0][1] += raw1[0][1] * t1;
            acc1[0][2] += raw1[0][2] * t0;  acc1[0][3] += raw1[0][3] * t1;
            acc1[1][0] += raw1[1][0] * t2;  acc1[1][1] += raw1[1][1] * t3;
            acc1[1][2] += raw1[1][2] * t2;  acc1[1][3] += raw1[1][3] * t3;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc0, C, mt0, M, N, Cf);
    __syncthreads();                 // sh reuse barrier between the two tiles' epilogues
    if (has1) mma_epilogue_prescaled(sh, acc1, C, mt1, M, N, Cf);
}

// ---- gemm_dsv4_fp8_bsb_tma — Tier-1 item 1.3 order-faithfulness PROBE: DeepGEMM-class
// (1d1d) memory structure — one cp.async.bulk (TMA) per 16 KB weight sweep into an
// FP8_TMA_NS-stage smem pipeline with mbarrier completion — hosting our LOCKED reduction
// order. PER-ELEMENT CONTRACT IS IDENTICAL TO gemm_dsv4_fp8_bsb: same warp ownership of
// whole 128-K blocks (warp w owns kb = w, w+8, ...), same per-block 4 ascending adjacent
// k-block pairs of mma into a zeroed raw, same per-block sa*sb promotion in ascending
// owned-block order, same clamp construction, same fixed-order cross-warp epilogue. The
// ONLY change is the weight data path: the tile's repacked weight region is consumed in
// 16 KB sweeps (8 128-K blocks = kb 8j..8j+7, CONTIGUOUS in the repacked layout), staged
// by bulk TMA; the fragment loads then read the same bytes from smem that bsb reads from
// global. Values, visit order, promotion order: untouched. Bitwise gate = bsb (the probe
// verdict in DSV4_SESSION_OPT_FINAL_LIST.md 1.3 decides port vs capped).
//
// Host contract: same as bsb PLUS K % 1024 == 0 (whole sweeps), dynamic smem =
// FP8_TMA_NS * (16384 + 8) bytes, grid = M/16. NS sweep (RUN 15): NS=5 → 1 CTA/SM
// (GB10 smem opt-in cap ~99 KB incl. the 8 KB static epilogue buffer) → 149–164 GB/s;
// NS=2 → 2 CTAs/SM → 191–230 GB/s ≈ parity with bsb2, never above — hence CAPPED at
// probe status, NOT wired into production (verdict: DSV4_SESSION_OPT_FINAL_LIST.md 1.3).
#define FP8_TMA_NS 2
extern "C" __global__ __launch_bounds__(256) void gemm_dsv4_fp8_bsb_tma(
    __nv_bfloat16* C, const uint8_t* __restrict__ Wt, const uint8_t* __restrict__ Sb,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sa,
    int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nkb = K >> 7;
    const int sweeps = nkb >> 3;             // 8 128-K blocks (16 KB) per sweep

    extern __shared__ __align__(128) uint8_t tsmem[];   // NS x 16 KB stages, then NS barriers
    uint64_t* bars = reinterpret_cast<uint64_t*>(tsmem + FP8_TMA_NS * 16384);

    if (threadIdx.x < FP8_TMA_NS) {
        const uint32_t baddr = (uint32_t)__cvta_generic_to_shared(&bars[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(baddr));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();

    // TMA issue for sweep j into stage j%NS (one thread; the barrier's single arrival is
    // the issuing thread's arrive.expect_tx; completion needs the 16384 tx bytes).
    const long long region = (long long)mt * nkb * 2048;    // this tile's weight region base
    auto issue = [&](int j) {
        const int s = j % FP8_TMA_NS;
        const uint32_t baddr = (uint32_t)__cvta_generic_to_shared(&bars[s]);
        const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(tsmem + s * 16384);
        const uint8_t* src = Wt + region + (long long)j * 16384;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(baddr), "r"(16384));
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1], %2, [%3];"
                     :: "r"(saddr), "l"(src), "r"(16384), "r"(baddr) : "memory");
    };
    if (threadIdx.x == 0) {
        const int pre = sweeps < FP8_TMA_NS ? sweeps : FP8_TMA_NS;
        for (int j = 0; j < pre; j++) issue(j);
    }

    // X rows / sa rows this lane reads, clamped onto valid rows for padding columns —
    // verbatim from bsb (activation path is unchanged).
    const int n0 = min(2 * t,     N - 1), n1 = min(2 * t + 1, N - 1);
    const int n2 = min(2 * t + 8, N - 1), n3 = min(2 * t + 9, N - 1);
    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const uint8_t* sa0 = Sa + n0 * nkb; const uint8_t* sa1 = Sa + n1 * nkb;
    const uint8_t* sa2 = Sa + n2 * nkb; const uint8_t* sa3 = Sa + n3 * nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int j = 0; j < sweeps; j++) {
        const int s = j % FP8_TMA_NS;
        const uint32_t baddr = (uint32_t)__cvta_generic_to_shared(&bars[s]);
        const int phase = (j / FP8_TMA_NS) & 1;
        uint32_t done = 0;
        while (!done) {
            asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                         " selp.u32 %0, 1, 0, p;}"
                         : "=r"(done) : "r"(baddr), "r"(phase));
        }

        // warp's 128-K block this sweep is kb = warp + 8j — the warp's 2 KB run inside the
        // staged 16 KB (offset warp*2048), then the verbatim bsb fragment walk.
        const int kb = warp + 8 * j;
        const uint2* Wt64 = reinterpret_cast<const uint2*>(tsmem + s * 16384 + warp * 2048);
        float raw[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; q++) {                  // the block's 4 adjacent k-block pairs
            const uint2 w0 = Wt64[q * 64 + lane];           // tile 2q   (256 B, 8 B/lane)
            const uint2 w1 = Wt64[q * 64 + 32 + lane];      // tile 2q+1, back-to-back

            const int k0 = (kb << 7) + (q << 5);            // 2 k-blocks = 32 codes of K
            const uint16_t* Xl = reinterpret_cast<const uint16_t*>(X + xr0 + k0);
            const uint16_t* Xh = reinterpret_cast<const uint16_t*>(X + xr1 + k0);
            const uint32_t x0 = Xl[t], x1 = Xl[t + 4], x2 = Xh[t], x3 = Xh[t + 4];
            const uint32_t y0 = Xl[t + 8], y1 = Xl[t + 12], y2 = Xh[t + 8], y3 = Xh[t + 12];

            uint32_t ra[4];
            ra[0] = fp8_pair_bf16(w0.x,       w0.x >>  8);
            ra[1] = fp8_pair_bf16(w0.x >> 16, w0.x >> 24);
            ra[2] = fp8_pair_bf16(w0.y,       w0.y >>  8);
            ra[3] = fp8_pair_bf16(w0.y >> 16, w0.y >> 24);
            uint32_t rb0[2] = { fp8_pair_bf16(x0, x0 >> 8), fp8_pair_bf16(x1, x1 >> 8) };
            uint32_t rb1[2] = { fp8_pair_bf16(x2, x2 >> 8), fp8_pair_bf16(x3, x3 >> 8) };
            mma_m16n8k16(raw[0], ra, rb0);      // block 2q,   token columns 0..7
            mma_m16n8k16(raw[1], ra, rb1);      // block 2q,   token columns 8..15

            ra[0] = fp8_pair_bf16(w1.x,       w1.x >>  8);
            ra[1] = fp8_pair_bf16(w1.x >> 16, w1.x >> 24);
            ra[2] = fp8_pair_bf16(w1.y,       w1.y >>  8);
            ra[3] = fp8_pair_bf16(w1.y >> 16, w1.y >> 24);
            uint32_t rb2[2] = { fp8_pair_bf16(y0, y0 >> 8), fp8_pair_bf16(y1, y1 >> 8) };
            uint32_t rb3[2] = { fp8_pair_bf16(y2, y2 >> 8), fp8_pair_bf16(y3, y3 >> 8) };
            mma_m16n8k16(raw[0], ra, rb2);      // block 2q+1, token columns 0..7
            mma_m16n8k16(raw[1], ra, rb3);      // block 2q+1, token columns 8..15
        }

        // Verbatim bsb promotion: sb per (128-row, 128-K) block, sa per token column, pow2.
        const float sb = e8m0_f(Sb[(long long)(mt >> 3) * nkb + kb]);
        const float s0 = e8m0_f(sa0[kb]) * sb, s1 = e8m0_f(sa1[kb]) * sb;
        const float s2 = e8m0_f(sa2[kb]) * sb, s3 = e8m0_f(sa3[kb]) * sb;
        acc[0][0] += raw[0][0] * s0;  acc[0][1] += raw[0][1] * s1;   // cols 2t, 2t+1
        acc[0][2] += raw[0][2] * s0;  acc[0][3] += raw[0][3] * s1;
        acc[1][0] += raw[1][0] * s2;  acc[1][1] += raw[1][1] * s3;   // cols 2t+8, 2t+9
        acc[1][2] += raw[1][2] * s2;  acc[1][3] += raw[1][3] * s3;

        __syncthreads();        // stage fully consumed before it is reissued
        if (threadIdx.x == 0 && j + FP8_TMA_NS < sweeps) issue(j + FP8_TMA_NS);
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc, C, mt, M, N, Cf);
}

// ---- gemm_dsv4_fp8_bsb2q — TWO-OP pair (R3A.1 E2 first rung): ONE launch computes two
// INDEPENDENT projections that share the activation (production: wq_a + wkv per layer, both
// read the same x codes/scales). CTAs [0, packs0) compute op0's tiles (2 per CTA), CTAs
// [packs0, packs0+packs1) compute op1's. Per-element contract per tile is IDENTICAL to
// gemm_dsv4_fp8_bsb2 on that op's weight (same K-partition, same per-block 8 ascending-k mma
// into zero-inited raw, same per-block sa*sb promotion, same fixed ascending-warp epilogue
// reduce) — the op select only routes tile indices; the gate compares against the two
// separate bsb2 launches bitwise. M0 % 128 == 0 && M1 % 128 == 0 in production (guard kept).
extern "C" __global__ __launch_bounds__(256) void gemm_dsv4_fp8_bsb2q(
    __nv_bfloat16* C0, const uint8_t* __restrict__ Wt0, const uint8_t* __restrict__ Sb0,
    __nv_bfloat16* C1, const uint8_t* __restrict__ Wt1, const uint8_t* __restrict__ Sb1,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sa,
    long long m01, long long kn, float* Cf)
{
    const int M0 = (int)(m01 & 0xffffffff), M1 = (int)(m01 >> 32);
    const int K = (int)(kn & 0xffffffff), N = (int)(kn >> 32);
    const int packs0 = (M0 + 31) / 32;
    const int op = (blockIdx.x >= packs0) ? 1 : 0;
    const int b = op ? (int)blockIdx.x - packs0 : (int)blockIdx.x;
    const int mt0 = 2 * b;
    const int M = op ? M1 : M0;
    const bool has1 = (mt0 + 1) * 16 < M;
    __nv_bfloat16* C = op ? C1 : C0;
    const uint8_t* Wt = op ? Wt1 : Wt0;
    const uint8_t* Sb = op ? Sb1 : Sb0;
    const int mt1 = mt0 + (has1 ? 1 : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nblk = K >> 4, nkb = K >> 7;

    const int n0 = min(2 * t,     N - 1), n1 = min(2 * t + 1, N - 1);
    const int n2 = min(2 * t + 8, N - 1), n3 = min(2 * t + 9, N - 1);
    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const uint8_t* sa0 = Sa + n0 * nkb; const uint8_t* sa1 = Sa + n1 * nkb;
    const uint8_t* sa2 = Sa + n2 * nkb; const uint8_t* sa3 = Sa + n3 * nkb;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint2* Wt64 = reinterpret_cast<const uint2*>(Wt);

    for (int kb = warp; kb < nkb; kb += MMA_NW) {
        float raw0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float raw1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; q++) {                  // the block's 4 adjacent k-block pairs
            const long long tile0 = (long long)mt0 * nblk + (kb << 3) + 2 * q;
            const uint2 w00 = Wt64[tile0 * 32 + lane];
            const uint2 w01 = Wt64[tile0 * 32 + 32 + lane];

            const int k0 = (kb << 7) + (q << 5);            // 2 k-blocks = 32 codes of K
            const uint16_t* Xl = reinterpret_cast<const uint16_t*>(X + xr0 + k0);
            const uint16_t* Xh = reinterpret_cast<const uint16_t*>(X + xr1 + k0);
            const uint32_t x0 = Xl[t], x1 = Xl[t + 4], x2 = Xh[t], x3 = Xh[t + 4];
            const uint32_t y0 = Xl[t + 8], y1 = Xl[t + 12], y2 = Xh[t + 8], y3 = Xh[t + 12];
            const uint32_t rb0[2] = { fp8_pair_bf16(x0, x0 >> 8), fp8_pair_bf16(x1, x1 >> 8) };
            const uint32_t rb1[2] = { fp8_pair_bf16(x2, x2 >> 8), fp8_pair_bf16(x3, x3 >> 8) };
            const uint32_t rb2[2] = { fp8_pair_bf16(y0, y0 >> 8), fp8_pair_bf16(y1, y1 >> 8) };
            const uint32_t rb3[2] = { fp8_pair_bf16(y2, y2 >> 8), fp8_pair_bf16(y3, y3 >> 8) };

            uint32_t ra[4];
            ra[0] = fp8_pair_bf16(w00.x,       w00.x >>  8);
            ra[1] = fp8_pair_bf16(w00.x >> 16, w00.x >> 24);
            ra[2] = fp8_pair_bf16(w00.y,       w00.y >>  8);
            ra[3] = fp8_pair_bf16(w00.y >> 16, w00.y >> 24);
            mma_m16n8k16(raw0[0], ra, rb0);      // tile0 block 2q,   token columns 0..7
            mma_m16n8k16(raw0[1], ra, rb1);      // tile0 block 2q,   token columns 8..15
            ra[0] = fp8_pair_bf16(w01.x,       w01.x >>  8);
            ra[1] = fp8_pair_bf16(w01.x >> 16, w01.x >> 24);
            ra[2] = fp8_pair_bf16(w01.y,       w01.y >>  8);
            ra[3] = fp8_pair_bf16(w01.y >> 16, w01.y >> 24);
            mma_m16n8k16(raw0[0], ra, rb2);      // tile0 block 2q+1, token columns 0..7
            mma_m16n8k16(raw0[1], ra, rb3);      // tile0 block 2q+1, token columns 8..15

            if (has1) {
                const long long tile1 = (long long)mt1 * nblk + (kb << 3) + 2 * q;
                const uint2 w10 = Wt64[tile1 * 32 + lane];
                const uint2 w11 = Wt64[tile1 * 32 + 32 + lane];
                ra[0] = fp8_pair_bf16(w10.x,       w10.x >>  8);
                ra[1] = fp8_pair_bf16(w10.x >> 16, w10.x >> 24);
                ra[2] = fp8_pair_bf16(w10.y,       w10.y >>  8);
                ra[3] = fp8_pair_bf16(w10.y >> 16, w10.y >> 24);
                mma_m16n8k16(raw1[0], ra, rb0);  // tile1 block 2q — INDEPENDENT chain
                mma_m16n8k16(raw1[1], ra, rb1);
                ra[0] = fp8_pair_bf16(w11.x,       w11.x >>  8);
                ra[1] = fp8_pair_bf16(w11.x >> 16, w11.x >> 24);
                ra[2] = fp8_pair_bf16(w11.y,       w11.y >>  8);
                ra[3] = fp8_pair_bf16(w11.y >> 16, w11.y >> 24);
                mma_m16n8k16(raw1[0], ra, rb2);  // tile1 block 2q+1
                mma_m16n8k16(raw1[1], ra, rb3);
            }
        }

        // Promote each tile's raw partial by its own (sa*sb) — the same two-operand products
        // in the same ascending owned-block order as the single-tile kernel (all pow2, exact).
        const float s0 = e8m0_f(sa0[kb]), s1 = e8m0_f(sa1[kb]);
        const float s2 = e8m0_f(sa2[kb]), s3 = e8m0_f(sa3[kb]);
        {
            const float sb = e8m0_f(Sb[(long long)(mt0 >> 3) * nkb + kb]);
            const float t0 = s0 * sb, t1 = s1 * sb, t2 = s2 * sb, t3 = s3 * sb;
            acc0[0][0] += raw0[0][0] * t0;  acc0[0][1] += raw0[0][1] * t1;
            acc0[0][2] += raw0[0][2] * t0;  acc0[0][3] += raw0[0][3] * t1;
            acc0[1][0] += raw0[1][0] * t2;  acc0[1][1] += raw0[1][1] * t3;
            acc0[1][2] += raw0[1][2] * t2;  acc0[1][3] += raw0[1][3] * t3;
        }
        if (has1) {
            const float sb = e8m0_f(Sb[(long long)(mt1 >> 3) * nkb + kb]);
            const float t0 = s0 * sb, t1 = s1 * sb, t2 = s2 * sb, t3 = s3 * sb;
            acc1[0][0] += raw1[0][0] * t0;  acc1[0][1] += raw1[0][1] * t1;
            acc1[0][2] += raw1[0][2] * t0;  acc1[0][3] += raw1[0][3] * t1;
            acc1[1][0] += raw1[1][0] * t2;  acc1[1][1] += raw1[1][1] * t3;
            acc1[1][2] += raw1[1][2] * t2;  acc1[1][3] += raw1[1][3] * t3;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc0, C, mt0, M, N, Cf);
    __syncthreads();                 // sh reuse barrier between the two tiles' epilogues
    if (has1) mma_epilogue_prescaled(sh, acc1, C, mt1, M, N, Cf);
}


// =============================================================================
// Group-128 Per-Row Symmetric INT8 (`W::Int8Grp`, `--dense-dtype int8-g128`):
//   Biased unsigned bytes `u = q + 128` (`q in [-127..+127]`, 0-ULP exact in BF16)
//   stored in the exact unified `k32` A-frag panel layout as `W::Fp8 { k32: true }`,
//   with row-major `f32` scales `GrpScale[row * (K / 128) + (col / 128)]`.
//   Delivers 39-44 dB dense SNR (+8..12 dB over FP8 E4M3) at FP8 decode bandwidth,
//   with exact 0.000000e0 batch invariance across N=1..MAX_VERIFY.
// =============================================================================
__device__ __forceinline__ uint32_t i8_u16_bf16(uint16_t packed) {
    const float f0 = __uint_as_float(0x4B000000u | (packed & 0xFFu)) - 8388736.0f;
    const float f1 = __uint_as_float(0x4B000000u | (packed >> 8))    - 8388736.0f;
    const __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&v);
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_i8g128_k32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, col0 = blockIdx.y * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (col0 + 8 < N);

    const int n_lo = col0 + g, n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;
    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    if (ng >= MMA_NW) {
        // Warp-owned whole 128-K groups: 4x fewer scale loads, 4x fewer pacc folds, 2 KB contiguous bursts!
        for (int grp = warp; grp < ng; grp += MMA_NW) {
            const int kb0 = grp << 2;
            uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
            float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kb = kb0 + q;
                uint4 w_next;
                if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(pacc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(pacc[1], ra, rb1);
                    }
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(pacc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(pacc[1], ra, rb1);
                    }
                }
                w_cur = w_next;
            }
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
            acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
            if (wide) {
                acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
                acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
            }
        }
    } else if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < nk32) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);

            float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            const int grp = kb >> 2;
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
            acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
            if (wide) {
                acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
                acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc, C, mt, M, N, Cf, col0);
}

// 3A: Single-weight-read 32-col INT8_g128 MMA (`N = 17..=32`): reads `We` + `GrpScale` ONCE across
// both 16-column halves -> 2x less weight bandwidth at c=17..32 while staying 0-ULP batch-invariant.
// `__launch_bounds__(256, 3)` (80 regs) eliminates the 48 B stack / 128 B spill stores of `(256, 4)`.
extern "C" __global__ __launch_bounds__(256, 3) void gemm_mma_i8g128_k32_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool has_c1 = (8 < N), has_c2 = (16 < N), has_c3 = (24 < N);

    const long long xr0 = (long long)(g      < N ? g      : N - 1) * K;
    const long long xr1 = (long long)(g + 8  < N ? g + 8  : N - 1) * K;
    const long long xr2 = (long long)(g + 16 < N ? g + 16 : N - 1) * K;
    const long long xr3 = (long long)(g + 24 < N ? g + 24 : N - 1) * K;
    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
    };
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    auto mma_cols = [&](float pacc[4][4], const uint32_t ra[4], int k_off) {
        {
            const uint32_t* X0 = reinterpret_cast<const uint32_t*>(X + xr0 + k_off);
            uint32_t rb[2] = { X0[t], X0[t + 4] };
            mma_m16n8k16(pacc[0], ra, rb);
        }
        if (has_c1) {
            const uint32_t* X1 = reinterpret_cast<const uint32_t*>(X + xr1 + k_off);
            uint32_t rb[2] = { X1[t], X1[t + 4] };
            mma_m16n8k16(pacc[1], ra, rb);
        }
        if (has_c2) {
            const uint32_t* X2 = reinterpret_cast<const uint32_t*>(X + xr2 + k_off);
            uint32_t rb[2] = { X2[t], X2[t + 4] };
            mma_m16n8k16(pacc[2], ra, rb);
        }
        if (has_c3) {
            const uint32_t* X3 = reinterpret_cast<const uint32_t*>(X + xr3 + k_off);
            uint32_t rb[2] = { X3[t], X3[t + 4] };
            mma_m16n8k16(pacc[3], ra, rb);
        }
    };

    if (ng >= MMA_NW) {
        for (int grp = warp; grp < ng; grp += MMA_NW) {
            const int kb0 = grp << 2;
            uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
            float pacc[4][4] = {
                {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
            };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kb = kb0 + q;
                uint4 w_next;
                if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_cols(pacc, ra, kb << 5);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_cols(pacc, ra, (kb << 5) + 16);
                }
                w_cur = w_next;
            }
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
                acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
            }
        }
    } else if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < nk32) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            float pacc[4][4] = {
                {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
            };
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                mma_cols(pacc, ra, kb << 5);
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                mma_cols(pacc, ra, (kb << 5) + 16);
            }
            const int grp = kb >> 2;
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
                acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, &acc[0], C, mt, M, N, Cf, 0);
    if (has_c2) {
        __syncthreads();
        mma_epilogue_prescaled(sh, &acc[2], C, mt, M, N, Cf, 16);
    }
}

// Single-weight-read 64-col INT8_g128 MMA (`N = 33..=64` packed forest verify):
// Reads `We` + `GrpScale` ONCE and unpacks `ra[4]` ONCE across all 8 8-col subtiles ->
// eliminates 3x-4x redundant GDDR7 reads on VeloQ2 `in_proj`/`qkv`/`hc` at c=16..32 while staying
// 0-ULP bit-identical to `gemm_mma_i8g128_k32_b` (`__launch_bounds__(256, 2)` -> 0 B spills).
extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_i8g128_k32_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;

    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[8][4];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    auto mma_cols8 = [&](float pacc[8][4], const uint32_t ra[4], int k_off) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int cn = c * 8 + g;
            const long long xr = (long long)(cn < N ? cn : N - 1) * K;
            const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k_off);
            uint32_t rb[2] = { Xc[t], Xc[t + 4] };
            mma_m16n8k16(pacc[c], ra, rb);
        }
    };

    if (ng >= MMA_NW) {
        for (int grp = warp; grp < ng; grp += MMA_NW) {
            const int kb0 = grp << 2;
            uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
            float pacc[8][4];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                pacc[c][0] = 0.f; pacc[c][1] = 0.f; pacc[c][2] = 0.f; pacc[c][3] = 0.f;
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kb = kb0 + q;
                uint4 w_next;
                if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_cols8(pacc, ra, kb << 5);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_cols8(pacc, ra, (kb << 5) + 16);
                }
                w_cur = w_next;
            }
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
                acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
            }
        }
    } else if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            if (kb_next < nk32) w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
            float pacc[8][4];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                pacc[c][0] = 0.f; pacc[c][1] = 0.f; pacc[c][2] = 0.f; pacc[c][3] = 0.f;
            }
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                mma_cols8(pacc, ra, kb << 5);
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                mma_cols8(pacc, ra, (kb << 5) + 16);
            }
            const int grp = kb >> 2;
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
                acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
            }
            w_cur = w_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    #pragma unroll
    for (int p = 0; p < 8; p += 2) {
        if (p * 8 < N) {
            if (p > 0) __syncthreads();
            mma_epilogue_prescaled(sh, &acc[p], C, mt, M, N, Cf, p * 8);
        }
    }
}

// High-SM split-K INT8_g128 MMA (`gemm_mma_i8g128_k32_splitk_b`, `gemm_mma_i8g128_k32_splitk_n32_b`):
// Saturates 84..188-SM discrete Blackwell GPUs on narrow-M INT8_g128 projections (Qwen4 VeloQ2
// `--dense-dtype auto`), reducing via `gemm_mma_splitk_reduce[_n32]_b` with `gs == nullptr`.
// Grid: (ntm, nsplit, 1), Block: (256, 1, 1). Fixed K-group split -> 0.0000000 batch-invariant.
extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_i8g128_k32_splitk_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);
    const int g0 = (s * ng) / nsplit;
    const int g1 = ((s + 1) * ng) / nsplit;

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    for (int grp = g0 + warp; grp < g1; grp += MMA_NW) {
        const int kb0 = grp << 2;
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
        float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kb = kb0 + q;
            uint4 w_next;
            if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            w_cur = w_next;
        }
        const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
        acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
        acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
        if (wide) {
            acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
            acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
        }
    }

    __shared__ float sh[MMA_SMEM];
    P[((long long)mt * nsplit + s) * 256 + threadIdx.x] = mma_warp_reduce(sh, acc);
}

extern "C" __global__ __launch_bounds__(256, 3) void gemm_mma_i8g128_k32_splitk_n32_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool has_c1 = (8 < N), has_c2 = (16 < N), has_c3 = (24 < N);
    const int g0 = (s * ng) / nsplit;
    const int g1 = ((s + 1) * ng) / nsplit;

    const long long xr0 = (long long)(g      < N ? g      : N - 1) * K;
    const long long xr1 = (long long)(g + 8  < N ? g + 8  : N - 1) * K;
    const long long xr2 = (long long)(g + 16 < N ? g + 16 : N - 1) * K;
    const long long xr3 = (long long)(g + 24 < N ? g + 24 : N - 1) * K;
    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
    };
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    auto mma_cols = [&](float pacc[4][4], const uint32_t ra[4], int k_off) {
        {
            const uint32_t* X0 = reinterpret_cast<const uint32_t*>(X + xr0 + k_off);
            uint32_t rb[2] = { X0[t], X0[t + 4] };
            mma_m16n8k16(pacc[0], ra, rb);
        }
        if (has_c1) {
            const uint32_t* X1 = reinterpret_cast<const uint32_t*>(X + xr1 + k_off);
            uint32_t rb[2] = { X1[t], X1[t + 4] };
            mma_m16n8k16(pacc[1], ra, rb);
        }
        if (has_c2) {
            const uint32_t* X2 = reinterpret_cast<const uint32_t*>(X + xr2 + k_off);
            uint32_t rb[2] = { X2[t], X2[t + 4] };
            mma_m16n8k16(pacc[2], ra, rb);
        }
        if (has_c3) {
            const uint32_t* X3 = reinterpret_cast<const uint32_t*>(X + xr3 + k_off);
            uint32_t rb[2] = { X3[t], X3[t + 4] };
            mma_m16n8k16(pacc[3], ra, rb);
        }
    };

    for (int grp = g0 + warp; grp < g1; grp += MMA_NW) {
        const int kb0 = grp << 2;
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
        float pacc[4][4] = {
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
        };
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kb = kb0 + q;
            uint4 w_next;
            if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                mma_cols(pacc, ra, kb << 5);
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                mma_cols(pacc, ra, (kb << 5) + 16);
            }
            w_cur = w_next;
        }
        const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
            acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    P[(work * 2 + 0) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[0]);
    __syncthreads();
    P[(work * 2 + 1) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[2]);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_i8g128_k32_splitk_n64_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int g0 = (s * ng) / nsplit;
    const int g1 = ((s + 1) * ng) / nsplit;

    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[8][4];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    auto mma_cols8 = [&](float pacc[8][4], const uint32_t ra[4], int k_off) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int cn = c * 8 + g;
            const long long xr = (long long)(cn < N ? cn : N - 1) * K;
            const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k_off);
            uint32_t rb[2] = { Xc[t], Xc[t + 4] };
            mma_m16n8k16(pacc[c], ra, rb);
        }
    };

    for (int grp = g0 + warp; grp < g1; grp += MMA_NW) {
        const int kb0 = grp << 2;
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
        float pacc[8][4];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            pacc[c][0] = 0.f; pacc[c][1] = 0.f; pacc[c][2] = 0.f; pacc[c][3] = 0.f;
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kb = kb0 + q;
            uint4 w_next;
            if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                mma_cols8(pacc, ra, kb << 5);
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                mma_cols8(pacc, ra, (kb << 5) + 16);
            }
            w_cur = w_next;
        }
        const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc[c][0] += pacc[c][0] * sl;   acc[c][1] += pacc[c][1] * sl;
            acc[c][2] += pacc[c][2] * sh_s; acc[c][3] += pacc[c][3] * sh_s;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        if (cg > 0) __syncthreads();
        P[(work * 4 + cg) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[cg * 2]);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_i8g128_k32_t2_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt0 = 2 * blockIdx.x, mt1 = mt0 + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);

    const long long xr0 = (long long)(g < N ? g : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const float* S0Lo = GrpScale + (long long)(mt0 * 16 + g) * ng;
    const float* S0Hi = GrpScale + (long long)(mt0 * 16 + g + 8) * ng;
    const float* S1Lo = GrpScale + (long long)(mt1 * 16 + g) * ng;
    const float* S1Hi = GrpScale + (long long)(mt1 * 16 + g + 8) * ng;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We0 = reinterpret_cast<const uint4*>(We) + (long long)mt0 * nk32 * 32 + lane;
    const uint4* We1 = reinterpret_cast<const uint4*>(We) + (long long)mt1 * nk32 * 32 + lane;

    if (ng >= MMA_NW) {
        for (int grp = warp; grp < ng; grp += MMA_NW) {
            const int kb0 = grp << 2;
            uint4 w0_cur = fp8_ldw128_nc(We0 + (long long)kb0 * 32);
            uint4 w1_cur = fp8_ldw128_nc(We1 + (long long)kb0 * 32);
            float pacc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            float pacc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kb = kb0 + q;
                uint4 w0_next, w1_next;
                if (q + 1 < 4) {
                    w0_next = fp8_ldw128_nc(We0 + (long long)(kb + 1) * 32);
                    w1_next = fp8_ldw128_nc(We1 + (long long)(kb + 1) * 32);
                }
                const int k0 = kb << 5;
                const uint32_t* Xl0 = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                const uint32_t* Xl1 = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rbl0[2] = { Xl0[t], Xl0[t + 4] };
                uint32_t rbl1[2] = { Xl1[t], Xl1[t + 4] };
                uint32_t rbh0[2], rbh1[2];
                if (wide) {
                    const uint32_t* Xh0 = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    const uint32_t* Xh1 = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    rbh0[0] = Xh0[t]; rbh0[1] = Xh0[t + 4];
                    rbh1[0] = Xh1[t]; rbh1[1] = Xh1[t + 4];
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc0[0], ra, rbl0);
                    if (wide) mma_m16n8k16(pacc0[1], ra, rbh0);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc0[0], ra, rbl1);
                    if (wide) mma_m16n8k16(pacc0[1], ra, rbh1);
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc1[0], ra, rbl0);
                    if (wide) mma_m16n8k16(pacc1[1], ra, rbh0);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc1[0], ra, rbl1);
                    if (wide) mma_m16n8k16(pacc1[1], ra, rbh1);
                }
                w0_cur = w0_next;
                w1_cur = w1_next;
            }
            {
                const float sl = __ldg(S0Lo + grp), sh_s = __ldg(S0Hi + grp);
                acc0[0][0] += pacc0[0][0] * sl;   acc0[0][1] += pacc0[0][1] * sl;
                acc0[0][2] += pacc0[0][2] * sh_s; acc0[0][3] += pacc0[0][3] * sh_s;
                if (wide) {
                    acc0[1][0] += pacc0[1][0] * sl;   acc0[1][1] += pacc0[1][1] * sl;
                    acc0[1][2] += pacc0[1][2] * sh_s; acc0[1][3] += pacc0[1][3] * sh_s;
                }
            }
            {
                const float sl = __ldg(S1Lo + grp), sh_s = __ldg(S1Hi + grp);
                acc1[0][0] += pacc1[0][0] * sl;   acc1[0][1] += pacc1[0][1] * sl;
                acc1[0][2] += pacc1[0][2] * sh_s; acc1[0][3] += pacc1[0][3] * sh_s;
                if (wide) {
                    acc1[1][0] += pacc1[1][0] * sl;   acc1[1][1] += pacc1[1][1] * sl;
                    acc1[1][2] += pacc1[1][2] * sh_s; acc1[1][3] += pacc1[1][3] * sh_s;
                }
            }
        }
    } else if (warp < nk32) {
        uint4 w0_cur = We0[(long long)warp * 32];
        uint4 w1_cur = We1[(long long)warp * 32];
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w0_next, w1_next;
            if (kb_next < nk32) {
                w0_next = We0[(long long)kb_next * 32];
                w1_next = We1[(long long)kb_next * 32];
            }
            const int k0 = kb << 5;
            const int grp = kb >> 2;
            const uint32_t* Xl0 = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
            const uint32_t* Xl1 = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
            uint32_t rbl0[2] = { Xl0[t], Xl0[t + 4] };
            uint32_t rbl1[2] = { Xl1[t], Xl1[t + 4] };
            uint32_t rbh0[2], rbh1[2];
            if (wide) {
                const uint32_t* Xh0 = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                const uint32_t* Xh1 = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                rbh0[0] = Xh0[t]; rbh0[1] = Xh0[t + 4];
                rbh1[0] = Xh1[t]; rbh1[1] = Xh1[t + 4];
            }
            {
                float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc[0], ra, rbl0);
                    if (wide) mma_m16n8k16(pacc[1], ra, rbh0);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc[0], ra, rbl1);
                    if (wide) mma_m16n8k16(pacc[1], ra, rbh1);
                }
                const float sl = __ldg(S0Lo + grp), sh_s = __ldg(S0Hi + grp);
                acc0[0][0] += pacc[0][0] * sl;   acc0[0][1] += pacc[0][1] * sl;
                acc0[0][2] += pacc[0][2] * sh_s; acc0[0][3] += pacc[0][3] * sh_s;
                if (wide) {
                    acc0[1][0] += pacc[1][0] * sl;   acc0[1][1] += pacc[1][1] * sl;
                    acc0[1][2] += pacc[1][2] * sh_s; acc0[1][3] += pacc[1][3] * sh_s;
                }
            }
            {
                float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc[0], ra, rbl0);
                    if (wide) mma_m16n8k16(pacc[1], ra, rbh0);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    mma_m16n8k16(pacc[0], ra, rbl1);
                    if (wide) mma_m16n8k16(pacc[1], ra, rbh1);
                }
                const float sl = __ldg(S1Lo + grp), sh_s = __ldg(S1Hi + grp);
                acc1[0][0] += pacc[0][0] * sl;   acc1[0][1] += pacc[0][1] * sl;
                acc1[0][2] += pacc[0][2] * sh_s; acc1[0][3] += pacc[0][3] * sh_s;
                if (wide) {
                    acc1[1][0] += pacc[1][0] * sl;   acc1[1][1] += pacc[1][1] * sl;
                    acc1[1][2] += pacc[1][2] * sh_s; acc1[1][3] += pacc[1][3] * sh_s;
                }
            }
            w0_cur = w0_next;
            w1_cur = w1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc0, C, mt0, M, N, Cf);
    __syncthreads();
    mma_epilogue_prescaled(sh, acc1, C, mt1, M, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 4) void hc_down_sk_i8g128_k32_b(
    float* __restrict__ dd_part, const uint8_t* __restrict__ We, const float* __restrict__ GrpScale,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int SK)
{
    const int mt = blockIdx.x, sk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5, ng = K >> 7;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int g0 = (sk * ng) / SK;
    const int g1 = ((sk + 1) * ng) / SK;
    const bool wide = (N > 8);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;
    const float* ScLo = GrpScale + (long long)(mt * 16 + g) * ng;
    const float* ScHi = GrpScale + (long long)(mt * 16 + g + 8) * ng;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;

    for (int grp = g0 + warp; grp < g1; grp += MMA_NW) {
        const int kb0 = grp << 2;
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)kb0 * 32);
        float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kb = kb0 + q;
            uint4 w_next;
            if (q + 1 < 4) w_next = fp8_ldw128_nc(We128 + (long long)(kb + 1) * 32);
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            w_cur = w_next;
        }
        const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
        acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
        acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
        if (wide) {
            acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
            acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const float v = mma_warp_reduce(sh, acc);
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int m = mt * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * te + (ie & 1);
    if (n < N && m < M) {
        dd_part[((long long)sk * N + n) * M + m] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void hc_up_mix_i8g128_k32_b(
    __nv_bfloat16* __restrict__ x_out,
    const uint8_t* __restrict__ We_up,
    const float* __restrict__ up_grp_scale,
    const __nv_bfloat16* __restrict__ hn,
    const float* __restrict__ dd_part,
    int h, int hc, int lr, int N, int SK)
{
    extern __shared__ unsigned char smem_raw[];
    float* sh = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* dd_sh = reinterpret_cast<__nv_bfloat16*>(sh + MMA_SMEM);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int mt_h = blockIdx.x;
    const int h_tiles = h >> 4;
    const int nk32 = lr >> 5, ng = lr >> 7;
    const long long rw = (long long)h * hc;
    const float inv_hc = 1.0f / (float)hc;
    const bool wide = (N > 8);
    const uint4* We128 = reinterpret_cast<const uint4*>(We_up);

    // 4-stream hoisted L1-bypass weight prefetch for Qwen4 (`hc == 4, lr == 256 -> nk32 == 8`):
    // issues ALL 4 streams' global DRAM loads in parallel BEFORE the `dd_part` reduction loop.
    const bool hoist4 = (hc == 4 && nk32 == MMA_NW);
    uint4 w_h0 = make_uint4(0, 0, 0, 0), w_h1 = make_uint4(0, 0, 0, 0);
    uint4 w_h2 = make_uint4(0, 0, 0, 0), w_h3 = make_uint4(0, 0, 0, 0);
    if (hoist4) {
        const long long base_w = (long long)warp * 32 + lane;
        w_h0 = fp8_ldw128_nc(We128 + (long long)(0 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h1 = fp8_ldw128_nc(We128 + (long long)(1 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h2 = fp8_ldw128_nc(We128 + (long long)(2 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h3 = fp8_ldw128_nc(We128 + (long long)(3 * h_tiles + mt_h) * nk32 * 32 + base_w);
    }

    const int lr4 = lr >> 2;
    const int tot4 = N * lr4;
    const float4* dp4_base = reinterpret_cast<const float4*>(dd_part);
    uint2* dd_sh4 = reinterpret_cast<uint2*>(dd_sh);
    for (int idx = tid; idx < tot4; idx += 256) {
        const int n  = (lr4 == 64) ? (idx >> 6) : (idx / lr4);
        const int k4 = (lr4 == 64) ? (idx & 63) : (idx % lr4);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float4* p = dp4_base + (long long)n * lr4 + k4;
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v4 = p[(long long)sk * tot4];
            s0 += v4.x; s1 += v4.y; s2 += v4.z; s3 += v4.w;
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s0)) * inv_hc),
            silu_f(b2f(f2b(s1)) * inv_hc));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s2)) * inv_hc),
            silu_f(b2f(f2b(s3)) * inv_hc));
        uint2 out4;
        out4.x = *reinterpret_cast<const unsigned*>(&b01);
        out4.y = *reinterpret_cast<const unsigned*>(&b23);
        dd_sh4[idx] = out4;
    }
    __syncthreads();

    const int xr0 = (g     < N ? g     : N - 1) * lr;
    const int xr1 = (g + 8 < N ? g + 8 : N - 1) * lr;

    const int row_i = mt_h * 16 + (tid & 15);
    const int col_n = tid >> 4;

    float mix_acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int mt = s * h_tiles + mt_h;
        const uint4* Wp = We128 + (long long)mt * nk32 * 32 + lane;
        const float* ScLo = up_grp_scale + (long long)(mt * 16 + g) * ng;
        const float* ScHi = up_grp_scale + (long long)(mt * 16 + g + 8) * ng;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if (hoist4) {
            const uint4 w_cur = (s == 0) ? w_h0 : ((s == 1) ? w_h1 : ((s == 2) ? w_h2 : w_h3));
            const int kb = warp;
            float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5));
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5));
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                    i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5) + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(pacc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5) + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(pacc[1], ra, rb1);
                }
            }
            const int grp = kb >> 2;
            const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
            acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
            acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
            if (wide) {
                acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
                acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
            }
        } else if (warp < nk32) {
            uint4 w_cur = fp8_ldw128_nc(Wp + (long long)warp * 32);
            for (int kb = warp; kb < nk32; kb += MMA_NW) {
                const int kb_next = kb + MMA_NW;
                uint4 w_next;
                if (kb_next < nk32) w_next = fp8_ldw128_nc(Wp + (long long)kb_next * 32);

                float pacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(u0_lo >> hi16)), i8_u16_bf16((uint16_t)(u1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(u0_hi >> hi16)), i8_u16_bf16((uint16_t)(u1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5));
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(pacc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5));
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(pacc[1], ra, rb1);
                    }
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        i8_u16_bf16((uint16_t)(v0_lo >> hi16)), i8_u16_bf16((uint16_t)(v1_lo >> hi16)),
                        i8_u16_bf16((uint16_t)(v0_hi >> hi16)), i8_u16_bf16((uint16_t)(v1_hi >> hi16))
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + (kb << 5) + 16);
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(pacc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + (kb << 5) + 16);
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(pacc[1], ra, rb1);
                    }
                }
                const int grp = kb >> 2;
                const float sl = __ldg(ScLo + grp), sh_s = __ldg(ScHi + grp);
                acc[0][0] += pacc[0][0] * sl;   acc[0][1] += pacc[0][1] * sl;
                acc[0][2] += pacc[0][2] * sh_s; acc[0][3] += pacc[0][3] * sh_s;
                if (wide) {
                    acc[1][0] += pacc[1][0] * sl;   acc[1][1] += pacc[1][1] * sl;
                    acc[1][2] += pacc[1][2] * sh_s; acc[1][3] += pacc[1][3] * sh_s;
                }
                w_cur = w_next;
            }
        }
        const float v = mma_warp_reduce_coalesced(sh, acc);
        if (s + 1 < hc) __syncthreads();
        if (col_n < N && row_i < h) {
            const long long u_row = (long long)s * h + row_i;
            const float u_val = b2f(f2b(v));
            const float gate = 1.0f / (1.0f + __expf(-u_val));
            mix_acc += gate * b2f(hn[(long long)col_n * rw + u_row]);
        }
    }

    if (col_n < N && row_i < h) {
        x_out[(long long)col_n * h + row_i] = f2b(mix_acc * inv_hc);
    }
}

// =================================================================================================
// Native OCP MXFP8 (`W::Mx8`: unified k32 E4M3 panels `We` + `[M/16, K/32, 16]` UE8M0 `Sc`):
// 0-ULP bit-exact weights (every E4M3 * 2^(e-127) has <= 4 sig bits -> exact in BF16!), zero
// accumulator doubling, 1.03125 B/weight, and 0.0000000 batch-invariant across N=1..=64.
// =================================================================================================
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return (e == 0u) ? __uint_as_float(0x00400000u)
         : ((e == 255u) ? __uint_as_float(0x7FC00000u) : __uint_as_float((uint32_t)e << 23));
}
// Fast 0-ULP exact OCP MXFP8 decode into bf16x2 (4 SASS ops vs 14, zero FP32):
// cvt.rn.f16x2.e4m3x2 maps every finite E4M3 (incl. all 14 subnormals & +-0) to a normal FP16
// (or +-0) with e5 in [6,23] and bottom 7 mantissa bits == 0. Shifting (h2 & 0x7FFF7FFF) >> 3
// gives exact bf16x2(e4m3 * 2^-112). For e in [0, 142] (scale 2^-127..2^+15, |w| <= 14.68M),
// mul.rn.bf16x2 by bf16x2(2^(e - 15)) is proven 0-ULP bit-exact across all 36,322 finite pairs.
__device__ __forceinline__ uint32_t ue8m0_to_bf16x2_sh(uint8_t e) {
    const uint32_t s = ((uint32_t)(e + 112u)) << 7;
    return s | (s << 16);
}
__device__ __forceinline__ uint32_t fp8_u16_bf16_sc_b2(uint16_t packed, uint32_t sc_b2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    const uint32_t b2 = (h2 & 0x80008000u) | ((h2 & 0x7FFF7FFFu) >> 3);
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(b2), "r"(sc_b2));
    return out;
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_mx8_k32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, col0 = blockIdx.y * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (col0 + 8 < N);

    const int n_lo = col0 + g, n_hi = col0 + g + 8;
    const long long xr0 = (long long)(n_lo < N ? n_lo : N - 1) * K;
    const long long xr1 = (long long)(n_hi < N ? n_hi : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;
    const uint8_t* ScBase = Sc + (long long)mt * nk32 * 16;

    if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        uint8_t s0_cur = __ldg(ScBase + (long long)warp * 16 + g);
        uint8_t s1_cur = __ldg(ScBase + (long long)warp * 16 + g + 8);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            uint8_t s0_next = 127u, s1_next = 127u;
            if (kb_next < nk32) {
                w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
                s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc, C, mt, M, N, Cf, col0);
}

extern "C" __global__ __launch_bounds__(256, 3) void gemm_mma_mx8_k32_t2_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt0 = blockIdx.x * 2, mt1 = mt0 + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We0 = reinterpret_cast<const uint4*>(We) + (long long)mt0 * nk32 * 32 + lane;
    const uint4* We1 = reinterpret_cast<const uint4*>(We) + (long long)mt1 * nk32 * 32 + lane;
    const uint8_t* Sc0 = Sc + (long long)mt0 * nk32 * 16;
    const uint8_t* Sc1 = Sc + (long long)mt1 * nk32 * 16;

    if (warp < nk32) {
        uint4 w0_cur = fp8_ldw128_nc(We0 + (long long)warp * 32);
        uint4 w1_cur = fp8_ldw128_nc(We1 + (long long)warp * 32);
        uint8_t s0l_c = __ldg(Sc0 + (long long)warp * 16 + g);
        uint8_t s0h_c = __ldg(Sc0 + (long long)warp * 16 + g + 8);
        uint8_t s1l_c = __ldg(Sc1 + (long long)warp * 16 + g);
        uint8_t s1h_c = __ldg(Sc1 + (long long)warp * 16 + g + 8);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w0_next, w1_next;
            uint8_t s0l_n = 127u, s0h_n = 127u, s1l_n = 127u, s1h_n = 127u;
            if (kb_next < nk32) {
                w0_next = fp8_ldw128_nc(We0 + (long long)kb_next * 32);
                w1_next = fp8_ldw128_nc(We1 + (long long)kb_next * 32);
                s0l_n = __ldg(Sc0 + (long long)kb_next * 16 + g);
                s0h_n = __ldg(Sc0 + (long long)kb_next * 16 + g + 8);
                s1l_n = __ldg(Sc1 + (long long)kb_next * 16 + g);
                s1h_n = __ldg(Sc1 + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl0 = ue8m0_to_bf16x2_sh(s0l_c), sh0 = ue8m0_to_bf16x2_sh(s0h_c);
            const uint32_t sl1 = ue8m0_to_bf16x2_sh(s1l_c), sh1 = ue8m0_to_bf16x2_sh(s1h_c);
            const int k0 = kb << 5;
            {
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                uint32_t rb1[2];
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    rb1[0] = Xh[t]; rb1[1] = Xh[t + 4];
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl0),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh0),
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl0),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh0)
                    };
                    mma_m16n8k16(acc0[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc0[1], ra, rb1);
                }
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl1),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh1),
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl1),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh1)
                    };
                    mma_m16n8k16(acc1[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc1[1], ra, rb1);
                }
            }
            {
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                uint32_t rb1[2];
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    rb1[0] = Xh[t]; rb1[1] = Xh[t + 4];
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w0_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl0),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh0),
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl0),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh0)
                    };
                    mma_m16n8k16(acc0[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc0[1], ra, rb1);
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl1),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh1),
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl1),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh1)
                    };
                    mma_m16n8k16(acc1[0], ra, rb0);
                    if (wide) mma_m16n8k16(acc1[1], ra, rb1);
                }
            }
            w0_cur = w0_next; w1_cur = w1_next;
            s0l_c = s0l_n; s0h_c = s0h_n; s1l_c = s1l_n; s1h_c = s1h_n;
        }
    }

    __shared__ float sh[MMA_SMEM];
    mma_epilogue_prescaled(sh, acc0, C, mt0, M, N, Cf, 0);
    __syncthreads();
    mma_epilogue_prescaled(sh, acc1, C, mt1, M, N, Cf, 0);
}

template <int NC>
__device__ __forceinline__ void gemm_mma_mx8_k32_wide_impl(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    const int mt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;

    float acc[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;
    const uint8_t* ScBase = Sc + (long long)mt * nk32 * 16;

    if (warp < nk32) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)warp * 32);
        uint8_t s0_cur = __ldg(ScBase + (long long)warp * 16 + g);
        uint8_t s1_cur = __ldg(ScBase + (long long)warp * 16 + g + 8);
        for (int kb = warp; kb < nk32; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            uint8_t s0_next = 127u, s1_next = 127u;
            if (kb_next < nk32) {
                w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
                s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    #pragma unroll
    for (int p = 0; p < NC; p += 2) {
        if (p > 0) __syncthreads();
        mma_epilogue_prescaled(sh, &acc[p], C, mt, M, N, Cf, p * 8);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_mx8_k32_n32_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_mx8_k32_wide_impl<4>(C, We, Sc, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_mx8_k32_n64_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_mx8_k32_wide_impl<8>(C, We, Sc, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_mx8_k32_n128_b(
    __nv_bfloat16* C, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, float* Cf)
{
    gemm_mma_mx8_k32_wide_impl<16>(C, We, Sc, X, M, K, N, Cf);
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_mx8_k32_splitk_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const bool wide = (8 < N);
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;
    const uint8_t* ScBase = Sc + (long long)mt * nk32 * 16;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        uint8_t s0_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g);
        uint8_t s1_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g + 8);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            uint8_t s0_next = 127u, s1_next = 127u;
            if (kb_next < kb1) {
                w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
                s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    P[work * 256 + threadIdx.x] = mma_warp_reduce(sh, acc);
}

template <int NC>
__device__ __forceinline__ void gemm_mma_mx8_k32_splitk_wide_impl(
    float* __restrict__ P, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int K, int N, int nsplit)
{
    const int mt = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (s * nk32) / nsplit;
    const int kb1 = ((s + 1) * nk32) / nsplit;

    float acc[NC][4];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c][0] = 0.f; acc[c][1] = 0.f; acc[c][2] = 0.f; acc[c][3] = 0.f;
    }
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;
    const uint8_t* ScBase = Sc + (long long)mt * nk32 * 16;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        uint8_t s0_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g);
        uint8_t s1_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g + 8);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            uint8_t s0_next = 127u, s1_next = 127u;
            if (kb_next < kb1) {
                w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
                s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c * 8 >= N) break;
                    const int cn = c * 8 + g;
                    const long long xr = (long long)(cn < N ? cn : N - 1) * K;
                    const uint32_t* Xc = reinterpret_cast<const uint32_t*>(X + xr + k0 + 16);
                    uint32_t rb[2] = { Xc[t], Xc[t + 4] };
                    mma_m16n8k16(acc[c], ra, rb);
                }
            }
            w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const long long work = (long long)mt * nsplit + s;
    constexpr int HALF = NC / 2;
    #pragma unroll
    for (int p = 0; p < HALF; ++p) {
        if (p > 0) __syncthreads();
        P[(work * HALF + p) * 256 + threadIdx.x] = mma_warp_reduce(sh, &acc[p * 2]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void gemm_mma_mx8_k32_splitk_n32_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    gemm_mma_mx8_k32_splitk_wide_impl<4>(P, We, Sc, X, K, N, nsplit);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_mx8_k32_splitk_n64_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    gemm_mma_mx8_k32_splitk_wide_impl<8>(P, We, Sc, X, K, N, nsplit);
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_mma_mx8_k32_splitk_n128_b(
    float* __restrict__ P, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int nsplit)
{
    (void)M;
    gemm_mma_mx8_k32_splitk_wide_impl<16>(P, We, Sc, X, K, N, nsplit);
}

extern "C" __global__ __launch_bounds__(256, 4) void hc_down_sk_mx8_k32_b(
    float* __restrict__ dd_part, const uint8_t* __restrict__ We, const uint8_t* __restrict__ Sc,
    const __nv_bfloat16* __restrict__ X, int M, int K, int N, int SK)
{
    const int mt = blockIdx.x, sk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, nk32 = K >> 5;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int kb0 = (sk * nk32) / SK;
    const int kb1 = ((sk + 1) * nk32) / SK;
    const bool wide = (N > 8);

    const long long xr0 = (long long)(g     < N ? g     : N - 1) * K;
    const long long xr1 = (long long)(g + 8 < N ? g + 8 : N - 1) * K;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const uint4* We128 = reinterpret_cast<const uint4*>(We) + (long long)mt * nk32 * 32 + lane;
    const uint8_t* ScBase = Sc + (long long)mt * nk32 * 16;

    if (kb0 + warp < kb1) {
        uint4 w_cur = fp8_ldw128_nc(We128 + (long long)(kb0 + warp) * 32);
        uint8_t s0_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g);
        uint8_t s1_cur = __ldg(ScBase + (long long)(kb0 + warp) * 16 + g + 8);
        for (int kb = kb0 + warp; kb < kb1; kb += MMA_NW) {
            const int kb_next = kb + MMA_NW;
            uint4 w_next;
            uint8_t s0_next = 127u, s1_next = 127u;
            if (kb_next < kb1) {
                w_next = fp8_ldw128_nc(We128 + (long long)kb_next * 32);
                s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
            }
            const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
            const int k0 = kb << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(X + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(X + xr1 + k0 + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
        }
    }

    __shared__ float sh[MMA_SMEM];
    const float v = mma_warp_reduce(sh, acc);
    const int rlane = threadIdx.x & 31, rslot = threadIdx.x >> 5;
    const int ge = rlane >> 2, te = rlane & 3, sub = rslot >> 2, ie = rslot & 3;
    const int m = mt * 16 + ge + ((ie >= 2) ? 8 : 0);
    const int n = sub * 8 + 2 * te + (ie & 1);
    if (n < N && m < M) {
        dd_part[((long long)sk * N + n) * M + m] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void hc_up_mix_mx8_k32_b(
    __nv_bfloat16* __restrict__ x_out,
    const uint8_t* __restrict__ We_up,
    const uint8_t* __restrict__ Sc_up,
    const __nv_bfloat16* __restrict__ hn,
    const float* __restrict__ dd_part,
    int h, int hc, int lr, int N, int SK)
{
    extern __shared__ unsigned char smem_raw[];
    float* sh = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* dd_sh = reinterpret_cast<__nv_bfloat16*>(sh + MMA_SMEM);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int src_lo = (g << 2) | (t >> 1), src_hi = src_lo + 2, hi16 = (t & 1) << 4;
    const int mt_h = blockIdx.x;
    const int h_tiles = h >> 4;
    const int nk32 = lr >> 5;
    const long long rw = (long long)h * hc;
    const float inv_hc = 1.0f / (float)hc;
    const bool wide = (N > 8);
    const uint4* We128 = reinterpret_cast<const uint4*>(We_up);

    const bool hoist4 = (hc == 4 && nk32 == MMA_NW);
    uint4 w_h0 = make_uint4(0, 0, 0, 0), w_h1 = make_uint4(0, 0, 0, 0);
    uint4 w_h2 = make_uint4(0, 0, 0, 0), w_h3 = make_uint4(0, 0, 0, 0);
    uint32_t sl_pack = 0x7f7f7f7fu, sh_pack = 0x7f7f7f7fu;
    if (hoist4) {
        const long long base_w = (long long)warp * 32 + lane;
        w_h0 = fp8_ldw128_nc(We128 + (long long)(0 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h1 = fp8_ldw128_nc(We128 + (long long)(1 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h2 = fp8_ldw128_nc(We128 + (long long)(2 * h_tiles + mt_h) * nk32 * 32 + base_w);
        w_h3 = fp8_ldw128_nc(We128 + (long long)(3 * h_tiles + mt_h) * nk32 * 32 + base_w);
        const uint8_t* sp0 = Sc_up + ((long long)(0 * h_tiles + mt_h) * nk32 + warp) * 16;
        const uint8_t* sp1 = Sc_up + ((long long)(1 * h_tiles + mt_h) * nk32 + warp) * 16;
        const uint8_t* sp2 = Sc_up + ((long long)(2 * h_tiles + mt_h) * nk32 + warp) * 16;
        const uint8_t* sp3 = Sc_up + ((long long)(3 * h_tiles + mt_h) * nk32 + warp) * 16;
        sl_pack = (uint32_t)__ldg(sp0 + g)
                | ((uint32_t)__ldg(sp1 + g) << 8)
                | ((uint32_t)__ldg(sp2 + g) << 16)
                | ((uint32_t)__ldg(sp3 + g) << 24);
        sh_pack = (uint32_t)__ldg(sp0 + g + 8)
                | ((uint32_t)__ldg(sp1 + g + 8) << 8)
                | ((uint32_t)__ldg(sp2 + g + 8) << 16)
                | ((uint32_t)__ldg(sp3 + g + 8) << 24);
    }

    const int lr4 = lr >> 2;
    const int tot4 = N * lr4;
    const float4* dp4_base = reinterpret_cast<const float4*>(dd_part);
    uint2* dd_sh4 = reinterpret_cast<uint2*>(dd_sh);
    for (int idx = tid; idx < tot4; idx += 256) {
        const int n  = (lr4 == 64) ? (idx >> 6) : (idx / lr4);
        const int k4 = (lr4 == 64) ? (idx & 63) : (idx % lr4);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float4* p = dp4_base + (long long)n * lr4 + k4;
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v4 = p[(long long)sk * tot4];
            s0 += v4.x; s1 += v4.y; s2 += v4.z; s3 += v4.w;
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s0)) * inv_hc),
            silu_f(b2f(f2b(s1)) * inv_hc));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(
            silu_f(b2f(f2b(s2)) * inv_hc),
            silu_f(b2f(f2b(s3)) * inv_hc));
        uint2 out4;
        out4.x = *reinterpret_cast<const unsigned*>(&b01);
        out4.y = *reinterpret_cast<const unsigned*>(&b23);
        dd_sh4[idx] = out4;
    }
    __syncthreads();

    const int xr0 = (g     < N ? g     : N - 1) * lr;
    const int xr1 = (g + 8 < N ? g + 8 : N - 1) * lr;

    const int row_i = mt_h * 16 + (tid & 15);
    const int col_n = tid >> 4;

    float mix_acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int mt = s * h_tiles + mt_h;
        const uint4* Wp = We128 + (long long)mt * nk32 * 32 + lane;
        const uint8_t* ScBase = Sc_up + (long long)mt * nk32 * 16;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if (hoist4) {
            const uint4 w_cur = (s == 0) ? w_h0 : ((s == 1) ? w_h1 : ((s == 2) ? w_h2 : w_h3));
            const uint32_t sl = ue8m0_to_bf16x2_sh((uint8_t)((sl_pack >> (s << 3)) & 0xFFu));
            const uint32_t sh_s = ue8m0_to_bf16x2_sh((uint8_t)((sh_pack >> (s << 3)) & 0xFFu));
            const int k0 = warp << 5;
            {
                const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + k0);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + k0);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
            {
                const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                uint32_t ra[4] = {
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                    fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                    fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                };
                const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + k0 + 16);
                uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                mma_m16n8k16(acc[0], ra, rb0);
                if (wide) {
                    const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + k0 + 16);
                    uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                    mma_m16n8k16(acc[1], ra, rb1);
                }
            }
        } else if (warp < nk32) {
            uint4 w_cur = fp8_ldw128_nc(Wp + (long long)warp * 32);
            uint8_t s0_cur = __ldg(ScBase + (long long)warp * 16 + g);
            uint8_t s1_cur = __ldg(ScBase + (long long)warp * 16 + g + 8);
            for (int kb = warp; kb < nk32; kb += MMA_NW) {
                const int kb_next = kb + MMA_NW;
                uint4 w_next;
                uint8_t s0_next = 127u, s1_next = 127u;
                if (kb_next < nk32) {
                    w_next = fp8_ldw128_nc(Wp + (long long)kb_next * 32);
                    s0_next = __ldg(ScBase + (long long)kb_next * 16 + g);
                    s1_next = __ldg(ScBase + (long long)kb_next * 16 + g + 8);
                }
                const uint32_t sl = ue8m0_to_bf16x2_sh(s0_cur), sh_s = ue8m0_to_bf16x2_sh(s1_cur);
                const int k0 = kb << 5;
                {
                    const unsigned u0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                    const unsigned u1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                    const unsigned u0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                    const unsigned u1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_lo >> hi16), sl),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_lo >> hi16), sh_s),
                        fp8_u16_bf16_sc_b2((uint16_t)(u0_hi >> hi16), sl),
                        fp8_u16_bf16_sc_b2((uint16_t)(u1_hi >> hi16), sh_s)
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + k0);
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(acc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + k0);
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(acc[1], ra, rb1);
                    }
                }
                {
                    const unsigned v0_lo = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                    const unsigned v1_lo = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                    const unsigned v0_hi = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                    const unsigned v1_hi = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                    uint32_t ra[4] = {
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_lo >> hi16), sl),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_lo >> hi16), sh_s),
                        fp8_u16_bf16_sc_b2((uint16_t)(v0_hi >> hi16), sl),
                        fp8_u16_bf16_sc_b2((uint16_t)(v1_hi >> hi16), sh_s)
                    };
                    const uint32_t* Xl = reinterpret_cast<const uint32_t*>(dd_sh + xr0 + k0 + 16);
                    uint32_t rb0[2] = { Xl[t], Xl[t + 4] };
                    mma_m16n8k16(acc[0], ra, rb0);
                    if (wide) {
                        const uint32_t* Xh = reinterpret_cast<const uint32_t*>(dd_sh + xr1 + k0 + 16);
                        uint32_t rb1[2] = { Xh[t], Xh[t + 4] };
                        mma_m16n8k16(acc[1], ra, rb1);
                    }
                }
                w_cur = w_next; s0_cur = s0_next; s1_cur = s1_next;
            }
        }
        const float v = mma_warp_reduce_coalesced(sh, acc);
        if (s + 1 < hc) __syncthreads();
        if (col_n < N && row_i < h) {
            const long long u_row = (long long)s * h + row_i;
            const float u_val = b2f(f2b(v));
            const float gate = 1.0f / (1.0f + __expf(-u_val));
            mix_acc += gate * b2f(hn[(long long)col_n * rw + u_row]);
        }
    }

    if (col_n < N && row_i < h) {
        x_out[(long long)col_n * h + row_i] = f2b(mix_acc * inv_hc);
    }
}
