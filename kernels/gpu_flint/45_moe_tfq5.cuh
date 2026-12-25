// =============================================================================
// gpu_flint/45_moe_tfq5.cuh — Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5 SwiGLU:
// `gate` 2.5 bpw `rx2=5`, `up` 3.0 bpw `rx2=6`, `down` 3.5 bpw `rx2=7`)
// Blackwell `sm_121a` Grouped Tensor-Core MoE Kernels for `Flint-v1.1-Asym-TFQ5-3.0bpw`.
//   - Consumes `flint_moe_build_tiles` (`sorted_tok`, `tile_e`, `tile_off`, `tile_cnt <= 16`,
//     `total_tiles[0]`) — 100% GPU-resident & CUDA-Graph-capturable across `M = 1..16`
//     (and handles wide prefill `M <= 1024` via multiple 16-row tiles!).
//   - Strictly 0 `.local` stack frames, 100% PDL (`griddepcontrol.wait`), fixed-order
//     `sk = 0..sk_n-1` sum (`0.000000e0` batch-invariant across `M = 1..16`!).
// =============================================================================
#pragma once

__device__ __forceinline__ void fl_fwht128_warp(float4& v) {
    {
        const float a0 = __fadd_rn(v.x, v.y), a1 = __fsub_rn(v.x, v.y);
        const float a2 = __fadd_rn(v.z, v.w), a3 = __fsub_rn(v.z, v.w);
        v.x = __fadd_rn(a0, a2);
        v.y = __fadd_rn(a1, a3);
        v.z = __fsub_rn(a0, a2);
        v.w = __fsub_rn(a1, a3);
    }
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool neg = (lane & (unsigned)d) != 0u;
        v.x = neg ? __fsub_rn(ox, v.x) : __fadd_rn(v.x, ox);
        v.y = neg ? __fsub_rn(oy, v.y) : __fadd_rn(v.y, oy);
        v.z = neg ? __fsub_rn(oz, v.z) : __fadd_rn(v.z, oz);
        v.w = neg ? __fsub_rn(ow, v.w) : __fadd_rn(v.w, ow);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v.x = __fmul_rn(v.x, INV_SQRT128);
    v.y = __fmul_rn(v.y, INV_SQRT128);
    v.z = __fmul_rn(v.z, INV_SQRT128);
    v.w = __fmul_rn(v.w, INV_SQRT128);
}

template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_load_lane_words(
        const uint32_t* __restrict__ w, uint32_t lane,
        uint32_t& t0, uint32_t& t1, uint32_t& t2) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? fl_ldw1_l1(&w[widx - 1u]) : 0u);
    t1 = ((widx + 1u) <= NW) ? fl_ldw1_l1(&w[widx]) : 0u;
    t2 = ((widx + 2u) <= NW) ? fl_ldw1_l1(&w[widx + 1u]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_unpack_lane_words_fp16(
        uint32_t t0, uint32_t t1, uint32_t t2,
        const uint16_t* __restrict__ sm_lut, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t off = b0 & 31u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    uint32_t st[8];
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

__device__ __forceinline__ void fl_tfq5_mma_f16_16x16x16(
        float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    fl_tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)warp * TW, lane, c0, c1, c2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        if (tc8 + 1u < 8u) {
            fl_tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 1u) + warp) * TW, lane, n0, n1, n2);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        fl_tfq5_unpack_lane_words_fp16<RATE_X2>(c0, c1, c2, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        fl_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        c0 = n0; c1 = n1; c2 = n2;
    }
}

#define FL_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        switch (RATE_EXPR) { \
            case 5u:  { constexpr int R__ = 5;  __VA_ARGS__; break; } \
            case 6u:  { constexpr int R__ = 6;  __VA_ARGS__; break; } \
            case 7u:  { constexpr int R__ = 7;  __VA_ARGS__; break; } \
            case 4u:  { constexpr int R__ = 4;  __VA_ARGS__; break; } \
            case 8u:  { constexpr int R__ = 8;  __VA_ARGS__; break; } \
            case 3u:  { constexpr int R__ = 3;  __VA_ARGS__; break; } \
            case 9u:  { constexpr int R__ = 9;  __VA_ARGS__; break; } \
            default:  { constexpr int R__ = 10; __VA_ARGS__; break; } \
        } \
    } while (0)

// ST-MOE-056: 128-bit LDG.E.CS.128 coalesced half-block register staging + direct SMEM unpack.
__device__ __forceinline__ uint32_t fl_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v; asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 fl_tfq5_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t fl_tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r; asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi)); return r;
}
template <uint32_t SH>
__device__ __forceinline__ uint32_t fl_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
    if constexpr (SH == 48u) return hi32 >> 16;
    else if constexpr (SH == 40u) { uint32_t r; asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(hi32)); return r; }
    else if constexpr (SH == 32u) { uint32_t r; asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(hi32)); return r; }
    else if constexpr (SH > 32u)  return (hi32 >> (SH - 32u)) & 0xFFFFu;
    else if constexpr (SH == 16u) return lo32 >> 16;
    else if constexpr (SH == 8u)  { uint32_t r; asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(lo32)); return r; }
    else if constexpr (SH == 0u)  { uint32_t r; asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(lo32)); return r; }
    else if constexpr (SH < 16u)  return (lo32 >> SH) & 0xFFFFu;
    else                          return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
}
template <int RATE_X2>
struct FlTfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;
    uint32_t src0, src1, src2, off;
    bool widx_eq0, widx_le_nw, widx1_le_nw, widx2_le_nw;
    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
        const uint32_t widx = b0 >> 5; off = b0 & 31u;
        src0 = (widx > 0u) ? (widx - 1u) : 0u;
        src1 = (widx < NW) ? widx : 0u;
        src2 = (widx + 1u < NW) ? (widx + 1u) : 0u;
        widx_eq0 = (widx == 0u); widx_le_nw = (widx <= NW);
        widx1_le_nw = ((widx + 1u) <= NW); widx2_le_nw = ((widx + 2u) <= NW);
    }
};
template <int RATE_X2> struct FlTfq5HalfReg { uint4 r0; };
template <> struct FlTfq5HalfReg<9>  { uint4 r0, r1; };
template <> struct FlTfq5HalfReg<10> { uint4 r0, r1; };

template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_load_half_reg(
        const uint32_t* __restrict__ g_src, uint32_t tid, FlTfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    if ((reinterpret_cast<uintptr_t>(g_src) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(g_src);
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = fl_tfq5_ld_cs_u4(&s4[tid]);
        } else {
            reg.r0 = fl_tfq5_ld_cs_u4(&s4[tid]);
            if (tid + 256u < HALF_U4) reg.r1 = fl_tfq5_ld_cs_u4(&s4[tid + 256u]);
        }
    } else {
        auto ld4 = [&](uint32_t idx) -> uint4 {
            const uint32_t* p = g_src + (idx << 2);
            return make_uint4(fl_tfq5_ld_cs_u32(p + 0u), fl_tfq5_ld_cs_u32(p + 1u),
                              fl_tfq5_ld_cs_u32(p + 2u), fl_tfq5_ld_cs_u32(p + 3u));
        };
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = ld4(tid);
        } else {
            reg.r0 = ld4(tid);
            if (tid + 256u < HALF_U4) reg.r1 = ld4(tid + 256u);
        }
    }
}
template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_store_half_smem(
        uint32_t* __restrict__ sm_dst, uint32_t tid, const FlTfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    uint4* d4 = reinterpret_cast<uint4*>(sm_dst);
    if constexpr (HALF_U4 <= 256u) {
        if (tid < HALF_U4) d4[tid] = reg.r0;
    } else {
        d4[tid] = reg.r0;
        if (tid + 256u < HALF_U4) d4[tid + 256u] = reg.r1;
    }
}
template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_mma_half_fp16_smem(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_sm,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t kc_base, uint32_t warp, uint32_t lane, const FlTfq5LaneMeta<RATE_X2>& lm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = FlTfq5LaneMeta<RATE_X2>::KO;
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t* wp = W_sm + (8u * t + warp) * TW;
        const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? wp[lm.src0] : 0u);
        const uint32_t t1 = lm.widx1_le_nw ? wp[lm.src1] : 0u;
        const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
        uint32_t lo32 = 0u;
        if constexpr (FlTfq5LaneMeta<RATE_X2>::NEEDS_LO) {
            lo32 = __funnelshift_l(lm.widx2_le_nw ? wp[lm.src2] : 0u, t1, lm.off);
        }
        const uint32_t b0_lo = fl_tfq5_pack_u16(sm_lut[(fl_tfq5_ext16_c<48u - 0u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                sm_lut[(fl_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b1_lo = fl_tfq5_pack_u16(sm_lut[(fl_tfq5_ext16_c<48u - 1u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                sm_lut[(fl_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b0_hi = fl_tfq5_pack_u16(sm_lut[(fl_tfq5_ext16_c<48u - 2u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                sm_lut[(fl_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b1_hi = fl_tfq5_pack_u16(sm_lut[(fl_tfq5_ext16_c<48u - 3u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                sm_lut[(fl_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        fl_tfq5_mma_f16_16x16x16(blk_acc, sm_a, kc_base + t * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

union FlTfq5SmBuf {
    __half a[2][16 * 136];
    float  out[16 * 128];
};

struct alignas(16) FlTfq5Sm {
    uint16_t    lut[2048];
    float       sc[2][16];
    FlTfq5SmBuf buf;
    alignas(16) uint32_t w[2][32 * 40];
};

// 1. Joint Gate (`rx2=5`) + Up (`rx2=6`) Split-K Tensor-Core Pass (`flint_tfq5_gu_part`)
//    Grid: `(max_tiles, 2 * (moe_ni / 128), sk_n)`, Block: `256` (`8` warps).
//    Fuses per-split `su * x -> FWHT-128 -> FP16` rotation directly in shared memory!
template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_gu_part_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ su_e,
        const uint16_t* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        FlTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int hidden, int br, int nbc, int bc0, int bc1) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    FlTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    FlTfq5HalfReg<RATE_X2> hreg;
    if (bc0 < bc1) {
        fl_tfq5_load_half_reg<RATE_X2>(W_rb + (size_t)bc0 * (64ull * TW), tid, hreg);
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = (bc - bc0) & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];

        const uint16_t rsu0 = __ldg(&su_e[bc * 128 + (int)lane +  0]);
        const uint16_t rsu1 = __ldg(&su_e[bc * 128 + (int)lane + 32]);
        const uint16_t rsu2 = __ldg(&su_e[bc * 128 + (int)lane + 64]);
        const uint16_t rsu3 = __ldg(&su_e[bc * 128 + (int)lane + 96]);
        const float su0 = __half2float(*reinterpret_cast<const __half*>(&rsu0));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&rsu1));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&rsu2));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&rsu3));

        for (int m = (int)warp; m < cnt; m += 8) {
            const int tok = sorted_tok[p0 + m];
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + (size_t)tok * hidden + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            fl_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = fl_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sm_sc[m] = sc_a;
            __half* dst = sm_a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        fl_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
        fl_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fl_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        fl_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            fl_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        fl_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 3) void flint_tfq5_gu_part(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_su,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_su,
        const uint16_t* __restrict__ lut_fp16,
        const uint16_t* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        unsigned long long gt_w_stride,
        unsigned long long up_w_stride,
        int hidden, int moe_ni, int gt_rx2, int up_rx2, int sk_n,
        const unsigned long long* __restrict__ gt_offs,
        const unsigned long long* __restrict__ up_offs) {
    FLINT_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ FlTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    const int sk = (int)blockIdx.z;
    if (gu >= 2 || sk >= sk_n) return;

    const int bc0 = (sk * nbc) / sk_n;
    const int bc1 = ((sk + 1) * nbc) / sk_n;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (gt_offs ? (size_t)gt_offs[e] : (size_t)e * gt_w_stride))
        : (up_w + (up_offs ? (size_t)up_offs[e] : (size_t)e * up_w_stride));
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0)
        ? (gt_su + (size_t)e * hidden)
        : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? gt_rx2 : up_rx2);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    FL_TFQ5_SWITCH_RATE(rx2, fl_tfq5_gu_part_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, cnt, hidden, br, nbc, bc0, bc1));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float* dst = gu_part + (((size_t)(p0 + m) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        dst[lane +  0u] = ys[lane +  0u];
        dst[lane + 32u] = ys[lane + 32u];
        dst[lane + 64u] = ys[lane + 64u];
        dst[lane + 96u] = ys[lane + 96u];
    }
}

// 2. Deterministic Split-K Reduce + Inverse FWHT-128 + BF16 SwiGLU + `dn_su * FWHT-128` Epilogue
//    Grid: `(max_tiles, moe_ni / 128, 1)`, Block: `128` (`4` warps).
extern "C" __global__ __launch_bounds__(128) void flint_tfq5_gu_epilogue(
        const float* __restrict__ gu_part,
        const uint16_t* __restrict__ gt_sv,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __half* __restrict__ act_rot,
        float* __restrict__ act_sc,
        int moe_ni, int sk_n) {
    FLINT_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    const uint16_t* gsv_e = gt_sv + (size_t)e * moe_ni + off128;
    const uint16_t* usv_e = up_sv + (size_t)e * moe_ni + off128;
    const uint16_t* dsu_e = dn_su + (size_t)e * moe_ni + off128;

    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 96u]));

    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 96u]));

    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 96u]));

    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int sk = 0; sk < sk_n; ++sk) {
            const float* pg = gu_part + ((pair_idx * 2 + 0) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            const float* pu = gu_part + ((pair_idx * 2 + 1) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            g.x = __fadd_rn(g.x, pg[lane +  0u]);
            g.y = __fadd_rn(g.y, pg[lane + 32u]);
            g.z = __fadd_rn(g.z, pg[lane + 64u]);
            g.w = __fadd_rn(g.w, pg[lane + 96u]);
            u.x = __fadd_rn(u.x, pu[lane +  0u]);
            u.y = __fadd_rn(u.y, pu[lane + 32u]);
            u.z = __fadd_rn(u.z, pu[lane + 64u]);
            u.w = __fadd_rn(u.w, pu[lane + 96u]);
        }
        fl_fwht128_warp(g);
        fl_fwht128_warp(u);

        const float gx0 = __fmul_rn(g.x, gsv0), ux0 = __fmul_rn(u.x, usv0);
        const float gx1 = __fmul_rn(g.y, gsv1), ux1 = __fmul_rn(u.y, usv1);
        const float gx2 = __fmul_rn(g.z, gsv2), ux2 = __fmul_rn(u.z, usv2);
        const float gx3 = __fmul_rn(g.w, gsv3), ux3 = __fmul_rn(u.w, usv3);

        // Exact BF16 intermediate rounding matching `eval_flint_kl.py` `(F.silu(g) * u).to(torch.bfloat16)`!
        float4 z;
        z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(fl_silu_mul(gx0, ux0))), dsu0);
        z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(fl_silu_mul(gx1, ux1))), dsu1);
        z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(fl_silu_mul(gx2, ux2))), dsu2);
        z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(fl_silu_mul(gx3, ux3))), dsu3);
        fl_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = fl_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        __half* dst = act_rot + pair_idx * (size_t)moe_ni + off128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(z.x, inv_o));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(z.y, inv_o));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(z.z, inv_o));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(z.w, inv_o));
    }
}

// 3. Down Projection (`rx2=7`, `[2048, 512]`) Tensor-Core Pass (`flint_tfq5_down`)
//    Grid: `(max_tiles, hidden / 128, 1)`, Block: `256` (`8` warps).
template <int RATE_X2>
__device__ __forceinline__ void fl_tfq5_down_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        FlTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int moe_ni, int br, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    FlTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    FlTfq5HalfReg<RATE_X2> hreg;
    if (nbc > 0) {
        fl_tfq5_load_half_reg<RATE_X2>(W_rb, tid, hreg);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair_idx = (size_t)(p0 + m);
            if (lane == 0u) sm_sc[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)moe_ni + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
        }
        fl_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        fl_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fl_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        fl_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            fl_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        fl_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 3) void flint_tfq5_down(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        unsigned long long dn_w_stride,
        int hidden, int moe_ni, int dn_rx2,
        const unsigned long long* __restrict__ dn_offs) {
    FLINT_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ FlTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e = dn_w + (dn_offs ? (size_t)dn_offs[e] : (size_t)e * dn_w_stride);
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    FL_TFQ5_SWITCH_RATE((uint32_t)dn_rx2, fl_tfq5_down_body<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, moe_ni, br, nbc));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        fl_fwht128_warp(y);
        float* dst = moe_yf + (size_t)(p0 + m) * (size_t)hidden + off128;
        dst[lane +  0u] = __fmul_rn(y.x, sv0);
        dst[lane + 32u] = __fmul_rn(y.y, sv1);
        dst[lane + 64u] = __fmul_rn(y.z, sv2);
        dst[lane + 96u] = __fmul_rn(y.w, sv3);
    }
}

// =============================================================================
// 4. Tiered MoE Expert Streaming Doorbell + MoEpic Split Barrier + Lookahead
//    Exact byte-for-byte ABI match with `src/moe_tier/doorbell.rs::TierDoorbell`
// =============================================================================
static constexpr unsigned int FLINT_TIER_MAX_EXPERTS = 1024u;

struct alignas(64) FlintTierDoorbell {
    // Cacheline 0 (bytes 0..64): GPU -> Host request header
    unsigned long long req_seq;
    unsigned long long gpu_seq;
    unsigned int       layer_id;
    unsigned int       n_req;
    unsigned int       pad0[10];

    // Cacheline 1 (bytes 64..128): Host -> GPU reply header
    unsigned long long ack_seq;
    unsigned int       n_patches;
    unsigned int       abort_flag;
    unsigned long long down_ack_seq;
    unsigned int       pad1[10];

    // Cacheline 2 (bytes 128..192): GPU -> Host fire-and-forget lookahead prefetch header
    unsigned long long prefetch_seq;
    unsigned long long gpu_pf_seq;
    unsigned int       prefetch_layer_id;
    unsigned int       n_prefetch;
    unsigned int       pad2[10];

    // Payloads (64-byte aligned, starting at byte 192)
    unsigned int       req_experts[FLINT_TIER_MAX_EXPERTS];
    unsigned int       patch_eid[FLINT_TIER_MAX_EXPERTS];
    unsigned long long patch_gt[FLINT_TIER_MAX_EXPERTS];
    unsigned long long patch_up[FLINT_TIER_MAX_EXPERTS];
    unsigned long long patch_dn[FLINT_TIER_MAX_EXPERTS];
    unsigned int       prefetch_experts[FLINT_TIER_MAX_EXPERTS];
};

__device__ __forceinline__ unsigned int fl_ld_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long fl_ld_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fl_st_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-block (256-thread) CUDA-graph-safe paging doorbell launched after `flint_moe_build_tiles`
// and before `flint_tfq5_gu_part` on tiered Flint Asym-TFQ5 layers.
extern "C" __global__ __launch_bounds__(256, 1) void flint_tfq5_tier_doorbell(
        FlintTierDoorbell* __restrict__ db,
        const int* __restrict__ tile_e,
        const int* __restrict__ total_tiles,
        unsigned long long* __restrict__ gt_offs,
        unsigned long long* __restrict__ up_offs,
        unsigned long long* __restrict__ dn_offs,
        unsigned int layer_id,
        unsigned int e_local) {
    FLINT_PDL_ENTRY();
    __shared__ unsigned int s_np;
    const unsigned int tid = threadIdx.x;

    if (tid == 0u) {
        s_np = 0u;
        const int nt = total_tiles[0];
        if (nt > 0) {
            unsigned int u = 0u;
            int prev = -1;
            for (int i = 0; i < nt && u < FLINT_TIER_MAX_EXPERTS; ++i) {
                const int e = tile_e[i];
                if (e >= 0 && (unsigned int)e < e_local && e != prev) {
                    fl_st_sys_u32(&db->req_experts[u], (unsigned int)e);
                    u += 1u;
                    prev = e;
                }
            }
            if (u > 0u) {
                fl_st_sys_u32(&db->layer_id, layer_id);
                fl_st_sys_u32(&db->n_req, u);
                const unsigned long long next_seq = db->gpu_seq + 1ull;
                db->gpu_seq = next_seq;
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(&db->req_seq), "l"(next_seq) : "memory");

                for (;;) {
                    unsigned long long ack = 0ull;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                 : "=l"(ack) : "l"(&db->ack_seq) : "memory");
                    if (ack >= next_seq) break;
                    unsigned int ab = 0u;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(ab) : "l"(&db->abort_flag) : "memory");
                    if (ab != 0u) break;
                    __nanosleep(64);
                }

                unsigned int np = fl_ld_sys_u32(&db->n_patches);
                if (np > FLINT_TIER_MAX_EXPERTS) np = FLINT_TIER_MAX_EXPERTS;
                s_np = np;
            }
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    if (np == 0u) return;

    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = fl_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            gt_offs[e] = fl_ld_sys_u64(&db->patch_gt[i]);
            up_offs[e] = fl_ld_sys_u64(&db->patch_up[i]);
            dn_offs[e] = fl_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

// MoEpic vertical-split barrier launched right before `flint_tfq5_down` when `split=on`.
extern "C" __global__ __launch_bounds__(32, 1) void flint_tfq5_tier_down_wait(
        FlintTierDoorbell* __restrict__ db) {
    FLINT_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const unsigned long long target = db->gpu_seq;
        for (;;) {
            unsigned long long ack = 0ull;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(ack) : "l"(&db->down_ack_seq) : "memory");
            if (ack >= target) break;
            unsigned int ab = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ab) : "l"(&db->abort_flag) : "memory");
            if (ab != 0u) break;
            __nanosleep(64);
        }
        __threadfence();
    }
}

// 1-block (256-thread) fire-and-forget pre-attention lookahead prefetch doorbell for Flint.
extern "C" __global__ __launch_bounds__(256, 1) void flint_tfq5_tier_prefetch(
        FlintTierDoorbell* __restrict__ db,
        const int* __restrict__ ids,
        int total_pairs,
        unsigned int layer_id,
        int e_base,
        unsigned int e_local) {
    FLINT_PDL_ENTRY();
    __shared__ unsigned int s_seen[FLINT_TIER_MAX_EXPERTS / 32u];
    const unsigned int tid = threadIdx.x;
    if (tid < (FLINT_TIER_MAX_EXPERTS / 32u)) {
        s_seen[tid] = 0u;
    }
    __syncthreads();

    const unsigned int cap = (e_local <= FLINT_TIER_MAX_EXPERTS) ? e_local : FLINT_TIER_MAX_EXPERTS;
    for (int i = (int)tid; i < total_pairs; i += 256) {
        const int loc = ids[i] - e_base;
        if (loc >= 0 && (unsigned int)loc < cap) {
            atomicOr(&s_seen[(unsigned int)loc >> 5], 1u << ((unsigned int)loc & 31u));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int u = 0u;
        const unsigned int nwords = (cap + 31u) >> 5;
        for (unsigned int w = 0u; w < nwords && u < FLINT_TIER_MAX_EXPERTS; ++w) {
            unsigned int mask = s_seen[w];
            while (mask != 0u && u < FLINT_TIER_MAX_EXPERTS) {
                const unsigned int b = (unsigned int)(__ffs(mask) - 1);
                mask &= (mask - 1u);
                fl_st_sys_u32(&db->prefetch_experts[u], (w << 5) | b);
                u += 1u;
            }
        }
        if (u > 0u) {
            fl_st_sys_u32(&db->prefetch_layer_id, layer_id);
            fl_st_sys_u32(&db->n_prefetch, u);
            const unsigned long long next_pf = db->gpu_pf_seq + 1ull;
            db->gpu_pf_seq = next_pf;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&db->prefetch_seq), "l"(next_pf) : "memory");
        }
    }
}
