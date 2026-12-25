// =============================================================================
// kernels/gpu_ergo/45_moe_tfq5.cuh — TensorFold `TFQ5` (`PWV5` v5 + `TFP5` v5)
// Blackwell `sm_121a` Grouped Tensor Core MoE Kernels for `Ergo-TFQ-Balanced`
// (Non-gated ReLU^2, distinct per-expert FP16 `su`/`sv`, L2::evict_first
// streaming, zero SMEM weight staging, 0 .local stack frames, 100% PDL).
//
// Kernels (8):
//   - ergo_tfq5_up_g1, ergo_tfq5_up_g2       : Grouped decode/verify (M=1..16, m16n8k16 FP16 TC)
//   - ergo_tfq5_down_g1, ergo_tfq5_down_g2   : Grouped decode/verify (M=1..16, m16n8k16 FP16 TC)
//   - ergo_tfq5_up_w_fp8, ergo_tfq5_down_w_fp8 : Wide prefill (BM=64, m16n8k32 FP8 E4M3 TC)
//   - ergo_tfq5_up_w_fp16, ergo_tfq5_down_w_fp16 : Wide prefill (BM=64, m16n8k16 FP16 TC ref)
// =============================================================================
#pragma once

// ---- 1. Strided Warp FWHT-128 (`lane + {0, 32, 64, 96}`) --------------------
__device__ __forceinline__ void ergo_fwht128_warp(float4& v) {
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

// ---- 2. Streaming L1::evict_first + L2::evict_first Direct-Register Decoders
// Each 16x16 tile is 96B (<= 1 L1 cache line): caching in L1::evict_first hits
// all 3 overlapping lane reads in 1 cycle with ZERO __shfl_sync MIO contention
// and ZERO L2 pollution!
template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_decode_lane_states(
    const uint32_t* __restrict__ w, uint32_t lane, uint32_t (&st)[8]
) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    const uint32_t off = b0 & 31u;
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? ergo_ldw1_l1(&w[widx - 1u]) : 0u);
    const uint32_t t1 = ((widx + 1u) <= NW) ? ergo_ldw1_l1(&w[widx]) : 0u;
    const uint32_t t2 = ((widx + 2u) <= NW) ? ergo_ldw1_l1(&w[widx + 1u]) : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_decode_b_fp16(
    const uint32_t* __restrict__ w, const uint16_t* __restrict__ sm_lut, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st[8];
    ergo_tfq5_decode_lane_states<RATE_X2>(w, lane, st);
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

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_load_lane_words(
    const uint32_t* __restrict__ w, uint32_t lane,
    uint32_t& t0, uint32_t& t1, uint32_t& t2
) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? ergo_ldw1_l1(&w[widx - 1u]) : 0u);
    t1 = ((widx + 1u) <= NW) ? ergo_ldw1_l1(&w[widx]) : 0u;
    t2 = ((widx + 2u) <= NW) ? ergo_ldw1_l1(&w[widx + 1u]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_unpack_lane_words_fp16(
    uint32_t t0, uint32_t t1, uint32_t t2,
    const uint16_t* __restrict__ sm_lut, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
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

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_decode_b_e4m3_pair(
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ sm_lut8, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st0[8], st1[8];
    ergo_tfq5_decode_lane_states<RATE_X2>(w0, lane, st0);
    ergo_tfq5_decode_lane_states<RATE_X2>(w1, lane, st1);
    b0_lo =  static_cast<uint32_t>(sm_lut8[(st0[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[3] * 0x61C88647u) >> 21]) << 24);
    b0_hi =  static_cast<uint32_t>(sm_lut8[(st0[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[7] * 0x61C88647u) >> 21]) << 24);
    b1_lo =  static_cast<uint32_t>(sm_lut8[(st1[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[3] * 0x61C88647u) >> 21]) << 24);
    b1_hi =  static_cast<uint32_t>(sm_lut8[(st1[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[7] * 0x61C88647u) >> 21]) << 24);
}

__device__ __forceinline__ void ergo_tfq5_mma_f16_16x16x16(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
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

#define ERGO_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        if ((RATE_EXPR) == 6u) { constexpr int R__ = 6; __VA_ARGS__; } \
        else { \
            switch (RATE_EXPR) { \
                case 3u:  { constexpr int R__ = 3;  __VA_ARGS__; break; } \
                case 4u:  { constexpr int R__ = 4;  __VA_ARGS__; break; } \
                case 5u:  { constexpr int R__ = 5;  __VA_ARGS__; break; } \
                case 7u:  { constexpr int R__ = 7;  __VA_ARGS__; break; } \
                case 8u:  { constexpr int R__ = 8;  __VA_ARGS__; break; } \
                case 9u:  { constexpr int R__ = 9;  __VA_ARGS__; break; } \
                default:  { constexpr int R__ = 10; __VA_ARGS__; break; } \
            } \
        } \
    } while (0)

// ---- 3. Kernel Parameter Structs (Mirrored in `src/ergo/gpu/mod.rs`) --------
struct ErgoTfq5PrepUpXArgs {
    const uint16_t* up_su;         // [n_local * H] FP16
    const __nv_bfloat16* x_bf16;   // [rows][H] BF16
    const ErgoMxPlan* plan;        // hoisted L2-resident ErgoMxPlan
    __half* x_rot;                 // [rows * top_k][H] FP16 pre-rotated (aliased to route_norm_bf16!)
    float* x_scale;                // [rows * top_k][H / 128] F32 (aliased to route_out_f32!)
    int top_k;
    int hidden;
};

struct ErgoTfq5UpArgs {
    const uint32_t* up_w;          // [n_local * up_w_stride]
    const uint16_t* up_scales;     // [n_local * (moe_ns/128) * (H/128)] FP16
    const uint16_t* up_sv;         // [n_local * moe_ns] FP16
    const uint16_t* down_su;       // [n_local * moe_ns] FP16 (fused into epilogue!)
    const uint16_t* lut_fp16;      // [2048] FP16
    const __half* x_rot;           // [rows * top_k][H] FP16 pre-rotated by ergo_tfq5_prep_up_x!
    const float* x_scale;          // [rows * top_k][H / 128] F32 pre-scaled by ergo_tfq5_prep_up_x!
    const ErgoMxPlan* plan;        // hoisted L2-resident ErgoMxPlan
    __half* act_rot;               // [rows * top_k][moe_ns] FP16 rotated+normalized (or float* partial in sk2)
    float* act_scale;              // [rows * top_k][moe_ns / 128] F32 per-row per-128-blk
    unsigned long long up_w_stride; // u32 words per local expert
    const unsigned long long* up_word_offs; // optional per-expert u32 word offset (tiering; null -> stride)
    int top_k;
    int hidden;
    int moe_ns;
    int rate_x2;
};

struct ErgoTfq5DownArgs {
    const uint32_t* down_w;        // [n_local * dn_w_stride]
    const uint16_t* down_scales;   // [n_local * (H/128) * (moe_ns/128)] FP16
    const uint16_t* down_sv;       // [n_local * H] FP16
    const uint16_t* lut_fp16;      // [2048] FP16
    const __half* act_rot;         // [rows * top_k][moe_ns] FP16
    const float* act_scale;        // [rows * top_k][moe_ns / 128] F32
    const ErgoMxPlan* plan;        // hoisted L2-resident ErgoMxPlan
    float* route_out;              // [rows * top_k][H] F32
    unsigned long long dn_w_stride; // u32 words per local expert
    const unsigned long long* dn_word_offs; // optional per-expert u32 word offset (tiering; null -> stride)
    int top_k;
    int hidden;
    int moe_ns;
    int rate_x2;
};

struct ErgoTfq5WideArgs {
    const uint32_t* w;             // [n_local * w_stride]
    const uint16_t* scales;        // [n_local * nbr * nbc] FP16
    const uint16_t* su;            // [n_local * K] FP16 (for up_w; null for down_w)
    const uint16_t* sv;            // [n_local * N] FP16
    const uint16_t* next_su;       // [n_local * N] FP16 (down_su for up_w; null for down_w)
    const void* lut;               // [2048] uint8_t (fp8) or uint16_t (fp16)
    const void* inp;               // up_w: BF16 [rows][H]; down_w: pre-swizzled E4M3 or FP16 [slots][moe_ns]
    const float* inp_scale;        // down_w: [slots][moe_ns/128] F32 (null for up_w)
    const int* list;               // plan_list
    const int* off;                // plan_off
    const int* tile_e;             // plan_tile_e
    const int* tile_s;             // plan_tile_s
    const int* n_tiles;            // plan_n_tiles
    void* out;                     // up_w: E4M3/FP16 act_rot [slots][moe_ns]; down_w: F32 route_out [slots][H]
    float* out_scale;              // up_w: [slots][moe_ns/128] F32 (null for down_w)
    unsigned long long w_stride;   // u32 words per local expert
    const unsigned long long* word_offs; // optional per-expert u32 word offset (tiering; null -> stride)
    int top_k;
    int n_out;                     // moe_ns (up_w) or H (down_w)
    int k_in;                      // H (up_w) or moe_ns (down_w)
    int rate_x2;
};

// ---- 4. Pre-Rotation Pass (`ergo_tfq5_prep_up_x`) & Grouped Decode/Verify ---
// Runs `up_su * x -> FWHT-128 -> amax scale -> FP16 x_rot` ONCE per active (expert, bc)
// instead of redundantly across 16-32 br-CTAs! Grid: (max_dist, H/128, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_tfq5_prep_up_x(ErgoTfq5PrepUpXArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ __half sm_su[128];
    const int d = (int)blockIdx.x;
    if (d >= A.plan->n_dist) return;
    const int bc = (int)blockIdx.y;
    const int nbc = A.hidden >> 7;
    if (bc >= nbc) return;

    const int e = (int)A.plan->dist_e[d];
    const int st = (int)A.plan->start[d];
    const int cnt = (int)A.plan->cnt[d];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    if (tid < 128u) {
        const uint16_t raw = __ldg(&A.up_su[(size_t)e * A.hidden + bc * 128 + (int)tid]);
        sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
    }
    __syncthreads();

    const float su0 = __half2float(sm_su[lane +  0u]);
    const float su1 = __half2float(sm_su[lane + 32u]);
    const float su2 = __half2float(sm_su[lane + 64u]);
    const float su3 = __half2float(sm_su[lane + 96u]);

    for (int m = (int)warp; m < cnt; m += 8) {
        const int slot = (int)A.plan->sorted[st + m];
        const int tok = slot / A.top_k;
        const __nv_bfloat16* xr = A.x_bf16 + (size_t)tok * A.hidden + bc * 128;
        float4 v;
        v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
        v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
        v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
        v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
        ergo_fwht128_warp(v);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = ergo_warp_max(am);
        const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) A.x_scale[(size_t)slot * nbc + bc] = sc_a;
        __half* dst = A.x_rot + (size_t)slot * A.hidden + bc * 128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
    }
}

// ST-MOE-056: 128-bit LDG.E.CS.128 coalesced half-block register staging + direct SMEM unpack.
__device__ __forceinline__ uint32_t ergo_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v; asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ergo_tfq5_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ergo_tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r; asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi)); return r;
}
template <uint32_t SH>
__device__ __forceinline__ uint32_t ergo_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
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
struct ErgoTfq5LaneMeta {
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
template <int RATE_X2> struct ErgoTfq5HalfReg { uint4 r0; };
template <> struct ErgoTfq5HalfReg<9>  { uint4 r0, r1; };
template <> struct ErgoTfq5HalfReg<10> { uint4 r0, r1; };

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_load_half_reg(
        const uint32_t* __restrict__ g_src, uint32_t tid, ErgoTfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    if ((reinterpret_cast<uintptr_t>(g_src) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(g_src);
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = ergo_tfq5_ld_cs_u4(&s4[tid]);
        } else {
            reg.r0 = ergo_tfq5_ld_cs_u4(&s4[tid]);
            if (tid + 256u < HALF_U4) reg.r1 = ergo_tfq5_ld_cs_u4(&s4[tid + 256u]);
        }
    } else {
        auto ld4 = [&](uint32_t idx) -> uint4 {
            const uint32_t* p = g_src + (idx << 2);
            return make_uint4(ergo_tfq5_ld_cs_u32(p + 0u), ergo_tfq5_ld_cs_u32(p + 1u),
                              ergo_tfq5_ld_cs_u32(p + 2u), ergo_tfq5_ld_cs_u32(p + 3u));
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
__device__ __forceinline__ void ergo_tfq5_store_half_smem(
        uint32_t* __restrict__ sm_dst, uint32_t tid, const ErgoTfq5HalfReg<RATE_X2>& reg) {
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
__device__ __forceinline__ void ergo_tfq5_mma_half_fp16_smem(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_sm,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t kc_base, uint32_t warp, uint32_t lane, const ErgoTfq5LaneMeta<RATE_X2>& lm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = ErgoTfq5LaneMeta<RATE_X2>::KO;
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t* wp = W_sm + (8u * t + warp) * TW;
        const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? wp[lm.src0] : 0u);
        const uint32_t t1 = lm.widx1_le_nw ? wp[lm.src1] : 0u;
        const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
        uint32_t lo32 = 0u;
        if constexpr (ErgoTfq5LaneMeta<RATE_X2>::NEEDS_LO) {
            lo32 = __funnelshift_l(lm.widx2_le_nw ? wp[lm.src2] : 0u, t1, lm.off);
        }
        const uint32_t b0_lo = ergo_tfq5_pack_u16(sm_lut[(ergo_tfq5_ext16_c<48u - 0u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                  sm_lut[(ergo_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b1_lo = ergo_tfq5_pack_u16(sm_lut[(ergo_tfq5_ext16_c<48u - 1u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                  sm_lut[(ergo_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b0_hi = ergo_tfq5_pack_u16(sm_lut[(ergo_tfq5_ext16_c<48u - 2u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                  sm_lut[(ergo_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        const uint32_t b1_hi = ergo_tfq5_pack_u16(sm_lut[(ergo_tfq5_ext16_c<48u - 3u * R>(hi32, lo32) * 0x61C88647u) >> 21],
                                                  sm_lut[(ergo_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32) * 0x61C88647u) >> 21]);
        ergo_tfq5_mma_f16_16x16x16(blk_acc, sm_a, kc_base + t * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

union ErgoTfq5DecSmBuf {
    __half a[2][16 * 136];
    float  out[16 * 128];
};

struct alignas(16) ErgoTfq5DecSm {
    uint16_t         lut[2048];
    float            a_scale[2][16];
    ErgoTfq5DecSmBuf buf;
    alignas(16) uint32_t w[2][32 * 40];
};

template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_mma_block_fp16(
    float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
    const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
    uint32_t warp, uint32_t lane,
    uint32_t& pf0, uint32_t& pf1, uint32_t& pf2,
    const uint32_t* __restrict__ W_next_blk
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    uint32_t c0 = pf0, c1 = pf1, c2 = pf2;
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        if (tc8 + 1u < 8u) {
            ergo_tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 1u) + warp) * TW, lane, n0, n1, n2);
        } else if (W_next_blk != nullptr) {
            ergo_tfq5_load_lane_words<RATE_X2>(W_next_blk + (size_t)warp * TW, lane, n0, n1, n2);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        ergo_tfq5_unpack_lane_words_fp16<RATE_X2>(c0, c1, c2, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        ergo_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        c0 = n0; c1 = n1; c2 = n2;
    }
    pf0 = c0; pf1 = c1; pf2 = c2;
}

template <int NB, int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_up_g_body(const ErgoTfq5UpArgs& A, ErgoTfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int d = (int)blockIdx.x;
    if (d >= A.plan->n_dist) return;
    const int br_base = (int)blockIdx.y * NB;
    const int nbr = A.moe_ns >> 7;
    if (br_base >= nbr) return;

    const int e = (int)A.plan->dist_e[d];
    const int st = (int)A.plan->start[d];
    const int cnt = (int)A.plan->cnt[d];
    const int nbc = A.hidden >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    uint16_t* const sm_lut = sm.lut;
    ErgoTfq5DecSmBuf& sm_buf = sm.buf;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = __ldg(&A.lut_fp16[i]);
    __syncthreads();

    const unsigned long long up_off = A.up_word_offs ? A.up_word_offs[e] : ((unsigned long long)e * A.up_w_stride);
    const uint32_t* W_e = A.up_w + (size_t)up_off;
    const uint16_t* sc_e = A.up_scales + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = A.up_sv + (size_t)e * A.moe_ns;
    const uint16_t* dn_su_e = A.down_su + (size_t)e * A.moe_ns;

    for (int m_off = 0; m_off < cnt; m_off += 16) {
        const int nb = min(16, cnt - m_off);
        float acc[NB][8];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[b][i] = 0.0f;
        }

        // Zero unused padding rows ONCE for both double-buffers (saves 64x redundant SMEM writes!)
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= nb) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm_buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm_buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }

        ErgoTfq5LaneMeta<RATE_X2> lm;
        lm.init(lane);
        ErgoTfq5HalfReg<RATE_X2> hreg;
        if (nbc > 0) {
            ergo_tfq5_load_half_reg<RATE_X2>(W_e + (size_t)br_base * nbc * (64ull * TW), tid, hreg);
        }

        for (int bc = 0; bc < nbc; ++bc) {
            const int stg = bc & 1;
            __half* sm_a = sm_buf.a[stg];
            float* sm_sc = sm.a_scale[stg];
            for (int m = (int)warp; m < nb; m += 8) {
                const int slot = (int)A.plan->sorted[st + m_off + m];
                if (lane == 0u) sm_sc[m] = A.x_scale[(size_t)slot * nbc + bc];
                const uint2* s2 = reinterpret_cast<const uint2*>(A.x_rot + (size_t)slot * A.hidden + bc * 128);
                reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
            }

            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int br = br_base + b;
                if (br >= nbr) continue;
                ergo_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
                __syncthreads();

                const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
                const uint32_t* W_nxt = nullptr;
                if (b + 1 < NB && (br + 1) < nbr) {
                    W_nxt = W_e + ((size_t)(br + 1) * nbc + bc) * (64ull * TW);
                } else if (bc + 1 < nbc) {
                    W_nxt = W_e + ((size_t)br_base * nbc + (bc + 1)) * (64ull * TW);
                }
                ergo_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

                const float s_lo = sm_sc[r_lo];
                const float s_hi = sm_sc[r_hi];
                float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm_lut, sm_a, 0u, warp, lane, lm);

                ergo_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
                __syncthreads();
                if (W_nxt != nullptr) {
                    ergo_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
                }
                ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm_lut, sm_a, 64u, warp, lane, lm);

                const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_e[br * nbc + bc]));
                const float fl = __fmul_rn(fsc, s_lo);
                const float fh = __fmul_rn(fsc, s_hi);
                acc[b][0] = __fmaf_rn(blk_acc[0], fl, acc[b][0]);
                acc[b][1] = __fmaf_rn(blk_acc[1], fl, acc[b][1]);
                acc[b][2] = __fmaf_rn(blk_acc[2], fh, acc[b][2]);
                acc[b][3] = __fmaf_rn(blk_acc[3], fh, acc[b][3]);
                acc[b][4] = __fmaf_rn(blk_acc[4], fl, acc[b][4]);
                acc[b][5] = __fmaf_rn(blk_acc[5], fl, acc[b][5]);
                acc[b][6] = __fmaf_rn(blk_acc[6], fh, acc[b][6]);
                acc[b][7] = __fmaf_rn(blk_acc[7], fh, acc[b][7]);
            }
        }
        __syncthreads();

        // Fused 5-step epilogue per block `b`: FWHT-128 -> *up.sv -> ReLU^2 -> *down.su -> FWHT-128 -> amax scale!
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int br = br_base + b;
            if (br >= nbr) continue;
            if ((int)r_lo < nb) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[b][0]; p[c_lo + 1u] = acc[b][1];
                p[c_hi + 0u] = acc[b][4]; p[c_hi + 1u] = acc[b][5];
            }
            if ((int)r_hi < nb) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[b][2]; p[c_lo + 1u] = acc[b][3];
                p[c_hi + 0u] = acc[b][6]; p[c_hi + 1u] = acc[b][7];
            }
            __syncthreads();

            const int off128 = br * 128;
            const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane +  0u]));
            const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 32u]));
            const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 64u]));
            const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 96u]));
            const float ds0 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[off128 + lane +  0u]));
            const float ds1 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[off128 + lane + 32u]));
            const float ds2 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[off128 + lane + 64u]));
            const float ds3 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[off128 + lane + 96u]));

            for (int m = (int)warp; m < nb; m += 8) {
                const float* ys = sm_buf.out + m * 128;
                float4 u = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                ergo_fwht128_warp(u);
                u.x = __fmul_rn(u.x, sv0); u.x = (u.x > 0.0f) ? __fmul_rn(__fmul_rn(u.x, u.x), ds0) : 0.0f;
                u.y = __fmul_rn(u.y, sv1); u.y = (u.y > 0.0f) ? __fmul_rn(__fmul_rn(u.y, u.y), ds1) : 0.0f;
                u.z = __fmul_rn(u.z, sv2); u.z = (u.z > 0.0f) ? __fmul_rn(__fmul_rn(u.z, u.z), ds2) : 0.0f;
                u.w = __fmul_rn(u.w, sv3); u.w = (u.w > 0.0f) ? __fmul_rn(__fmul_rn(u.w, u.w), ds3) : 0.0f;
                ergo_fwht128_warp(u);

                float am = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
                am = ergo_warp_max(am);
                const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
                const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
                const int slot = (int)A.plan->sorted[st + m_off + m];
                if (lane == 0u) A.act_scale[(size_t)slot * nbr + br] = sc_o;
                __half* dst = A.act_rot + (size_t)slot * A.moe_ns + off128;
                dst[lane +  0u] = __float2half_rn(__fmul_rn(u.x, inv_o));
                dst[lane + 32u] = __float2half_rn(__fmul_rn(u.y, inv_o));
                dst[lane + 64u] = __float2half_rn(__fmul_rn(u.z, inv_o));
                dst[lane + 96u] = __float2half_rn(__fmul_rn(u.w, inv_o));
            }
            __syncthreads();
        }
    }
}

// M=1 / Low-n_dist Split-K=2 UP kernel: Grid (max_dist, moe_ns/128, 2) -> 64 CTAs even at n_dist=1!
// Writes `[slot][2][moe_ns]` F32 partials into `reinterpret_cast<float*>(A.act_rot)`.
template <int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_up_g1_sk2_body(const ErgoTfq5UpArgs& A, ErgoTfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int d = (int)blockIdx.x;
    if (d >= A.plan->n_dist) return;
    const int br = (int)blockIdx.y;
    const int nbr = A.moe_ns >> 7;
    if (br >= nbr) return;
    const int z = (int)blockIdx.z;

    const int e = (int)A.plan->dist_e[d];
    const int st = (int)A.plan->start[d];
    const int cnt = (int)A.plan->cnt[d];
    const int nbc = A.hidden >> 7;
    const int bc0 = (z * nbc) >> 1;
    const int bc1 = ((z + 1) * nbc) >> 1;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    uint16_t* const sm_lut = sm.lut;
    ErgoTfq5DecSmBuf& sm_buf = sm.buf;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = __ldg(&A.lut_fp16[i]);
    __syncthreads();

    const unsigned long long up_off = A.up_word_offs ? A.up_word_offs[e] : ((unsigned long long)e * A.up_w_stride);
    const uint32_t* W_e = A.up_w + (size_t)up_off;
    const uint16_t* sc_e = A.up_scales + (size_t)e * nbr * nbc;
    float* partial = reinterpret_cast<float*>(A.act_rot);

    for (int m_off = 0; m_off < cnt; m_off += 16) {
        const int nb = min(16, cnt - m_off);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= nb) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm_buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm_buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }

        ErgoTfq5LaneMeta<RATE_X2> lm;
        lm.init(lane);
        ErgoTfq5HalfReg<RATE_X2> hreg;
        if (bc0 < bc1) {
            ergo_tfq5_load_half_reg<RATE_X2>(W_e + ((size_t)br * nbc + bc0) * (64ull * TW), tid, hreg);
        }
        for (int bc = bc0; bc < bc1; ++bc) {
            const int stg = (bc - bc0) & 1;
            __half* sm_a = sm_buf.a[stg];
            float* sm_sc = sm.a_scale[stg];
            for (int m = (int)warp; m < nb; m += 8) {
                const int slot = (int)A.plan->sorted[st + m_off + m];
                if (lane == 0u) sm_sc[m] = A.x_scale[(size_t)slot * nbc + bc];
                const uint2* s2 = reinterpret_cast<const uint2*>(A.x_rot + (size_t)slot * A.hidden + bc * 128);
                reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
            }
            ergo_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
            __syncthreads();

            const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
            const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
            ergo_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

            const float s_lo = sm_sc[r_lo];
            const float s_hi = sm_sc[r_hi];
            float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm_lut, sm_a, 0u, warp, lane, lm);

            ergo_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
            __syncthreads();
            if (W_nxt != nullptr) {
                ergo_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
            }
            ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm_lut, sm_a, 64u, warp, lane, lm);

            const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_e[br * nbc + bc]));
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

        if ((int)r_lo < nb) {
            float* p = sm_buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
            p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
        }
        if ((int)r_hi < nb) {
            float* p = sm_buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
            p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
        }
        __syncthreads();

        const int off128 = br * 128;
        for (int m = (int)warp; m < nb; m += 8) {
            const float* ys = sm_buf.out + m * 128;
            const int slot = (int)A.plan->sorted[st + m_off + m];
            float* dst = partial + ((size_t)slot * 2 + z) * A.moe_ns + off128;
            dst[lane +  0u] = ys[lane +  0u];
            dst[lane + 32u] = ys[lane + 32u];
            dst[lane + 64u] = ys[lane + 64u];
            dst[lane + 96u] = ys[lane + 96u];
        }
        __syncthreads();
    }
}

// Deterministic Split-K=2 Reduce + 5-Step Epilogue for TFQ5 UP: Grid (max_dist, moe_ns/128, 1), Block 32.
extern "C" __global__ void __launch_bounds__(32) ergo_tfq5_up_sk2_epilogue(
    const float* __restrict__ partial, ErgoTfq5UpArgs A
) {
    ERGO_PDL_ENTRY();
    const int d = (int)blockIdx.x;
    if (d >= A.plan->n_dist) return;
    const int br = (int)blockIdx.y;
    const int nbr = A.moe_ns >> 7;
    if (br >= nbr) return;

    const int e = (int)A.plan->dist_e[d];
    const int st = (int)A.plan->start[d];
    const int cnt = (int)A.plan->cnt[d];
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;
    const uint16_t* sv_e = A.up_sv + (size_t)e * A.moe_ns + off128;
    const uint16_t* dn_su_e = A.down_su + (size_t)e * A.moe_ns + off128;

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
    const float ds0 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[lane +  0u]));
    const float ds1 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[lane + 32u]));
    const float ds2 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[lane + 64u]));
    const float ds3 = __half2float(*reinterpret_cast<const __half*>(&dn_su_e[lane + 96u]));

    for (int m = 0; m < cnt; ++m) {
        const int slot = (int)A.plan->sorted[st + m];
        const float* p0 = partial + ((size_t)slot * 2 + 0) * A.moe_ns + off128;
        const float* p1 = partial + ((size_t)slot * 2 + 1) * A.moe_ns + off128;
        float4 u;
        u.x = __fadd_rn(p0[lane +  0u], p1[lane +  0u]);
        u.y = __fadd_rn(p0[lane + 32u], p1[lane + 32u]);
        u.z = __fadd_rn(p0[lane + 64u], p1[lane + 64u]);
        u.w = __fadd_rn(p0[lane + 96u], p1[lane + 96u]);
        ergo_fwht128_warp(u);
        u.x = __fmul_rn(u.x, sv0); u.x = (u.x > 0.0f) ? __fmul_rn(__fmul_rn(u.x, u.x), ds0) : 0.0f;
        u.y = __fmul_rn(u.y, sv1); u.y = (u.y > 0.0f) ? __fmul_rn(__fmul_rn(u.y, u.y), ds1) : 0.0f;
        u.z = __fmul_rn(u.z, sv2); u.z = (u.z > 0.0f) ? __fmul_rn(__fmul_rn(u.z, u.z), ds2) : 0.0f;
        u.w = __fmul_rn(u.w, sv3); u.w = (u.w > 0.0f) ? __fmul_rn(__fmul_rn(u.w, u.w), ds3) : 0.0f;
        ergo_fwht128_warp(u);

        float am = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
        am = ergo_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) A.act_scale[(size_t)slot * nbr + br] = sc_o;
        __half* dst = A.act_rot + (size_t)slot * A.moe_ns + off128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(u.x, inv_o));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(u.y, inv_o));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(u.z, inv_o));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(u.w, inv_o));
    }
}

template <int NB, int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_down_g_body(const ErgoTfq5DownArgs& A, ErgoTfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int d = (int)blockIdx.x;
    if (d >= A.plan->n_dist) return;
    const int br_base = (int)blockIdx.y * NB;
    const int nbr = A.hidden >> 7;
    if (br_base >= nbr) return;

    const int e = (int)A.plan->dist_e[d];
    const int st = (int)A.plan->start[d];
    const int cnt = (int)A.plan->cnt[d];
    const int nbc = A.moe_ns >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    uint16_t* const sm_lut = sm.lut;
    ErgoTfq5DecSmBuf& sm_buf = sm.buf;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = __ldg(&A.lut_fp16[i]);
    __syncthreads();

    const unsigned long long dn_off = A.dn_word_offs ? A.dn_word_offs[e] : ((unsigned long long)e * A.dn_w_stride);
    const uint32_t* W_e = A.down_w + (size_t)dn_off;
    const uint16_t* sc_e = A.down_scales + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = A.down_sv + (size_t)e * A.hidden;

    for (int m_off = 0; m_off < cnt; m_off += 16) {
        const int nb = min(16, cnt - m_off);
        float acc[NB][8];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[b][i] = 0.0f;
        }

        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= nb) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm_buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm_buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }

        ErgoTfq5LaneMeta<RATE_X2> lm;
        lm.init(lane);
        ErgoTfq5HalfReg<RATE_X2> hreg;
        if (nbc > 0) {
            ergo_tfq5_load_half_reg<RATE_X2>(W_e + (size_t)br_base * nbc * (64ull * TW), tid, hreg);
        }

        for (int bc = 0; bc < nbc; ++bc) {
            const int stg = bc & 1;
            __half* sm_a = sm_buf.a[stg];
            float* sm_sc = sm.a_scale[stg];
            for (int m = (int)warp; m < nb; m += 8) {
                const int slot = (int)A.plan->sorted[st + m_off + m];
                if (lane == 0u) sm_sc[m] = A.act_scale[(size_t)slot * nbc + bc];
                const uint2* s2 = reinterpret_cast<const uint2*>(A.act_rot + (size_t)slot * A.moe_ns + bc * 128);
                reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
            }

            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int br = br_base + b;
                if (br >= nbr) continue;
                ergo_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
                __syncthreads();

                const uint32_t* W_blk = W_e + ((size_t)br * nbc + bc) * (64ull * TW);
                const uint32_t* W_nxt = nullptr;
                if (b + 1 < NB && (br + 1) < nbr) {
                    W_nxt = W_e + ((size_t)(br + 1) * nbc + bc) * (64ull * TW);
                } else if (bc + 1 < nbc) {
                    W_nxt = W_e + ((size_t)br_base * nbc + (bc + 1)) * (64ull * TW);
                }
                ergo_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

                const float s_lo = sm_sc[r_lo];
                const float s_hi = sm_sc[r_hi];
                float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm_lut, sm_a, 0u, warp, lane, lm);

                ergo_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
                __syncthreads();
                if (W_nxt != nullptr) {
                    ergo_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
                }
                ergo_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm_lut, sm_a, 64u, warp, lane, lm);

                const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_e[br * nbc + bc]));
                const float fl = __fmul_rn(fsc, s_lo);
                const float fh = __fmul_rn(fsc, s_hi);
                acc[b][0] = __fmaf_rn(blk_acc[0], fl, acc[b][0]);
                acc[b][1] = __fmaf_rn(blk_acc[1], fl, acc[b][1]);
                acc[b][2] = __fmaf_rn(blk_acc[2], fh, acc[b][2]);
                acc[b][3] = __fmaf_rn(blk_acc[3], fh, acc[b][3]);
                acc[b][4] = __fmaf_rn(blk_acc[4], fl, acc[b][4]);
                acc[b][5] = __fmaf_rn(blk_acc[5], fl, acc[b][5]);
                acc[b][6] = __fmaf_rn(blk_acc[6], fh, acc[b][6]);
                acc[b][7] = __fmaf_rn(blk_acc[7], fh, acc[b][7]);
            }
        }
        __syncthreads();

        // Epilogue: FWHT-128 + *down.sv -> route_out_f32
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int br = br_base + b;
            if (br >= nbr) continue;
            if ((int)r_lo < nb) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[b][0]; p[c_lo + 1u] = acc[b][1];
                p[c_hi + 0u] = acc[b][4]; p[c_hi + 1u] = acc[b][5];
            }
            if ((int)r_hi < nb) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[b][2]; p[c_lo + 1u] = acc[b][3];
                p[c_hi + 0u] = acc[b][6]; p[c_hi + 1u] = acc[b][7];
            }
            __syncthreads();

            const int off128 = br * 128;
            const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane +  0u]));
            const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 32u]));
            const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 64u]));
            const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 96u]));

            for (int m = (int)warp; m < nb; m += 8) {
                const float* ys = sm_buf.out + m * 128;
                float4 y = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                ergo_fwht128_warp(y);
                const int slot = (int)A.plan->sorted[st + m_off + m];
                float* dst = A.route_out + (size_t)slot * A.hidden + off128;
                dst[lane +  0u] = __fmul_rn(y.x, sv0);
                dst[lane + 32u] = __fmul_rn(y.y, sv1);
                dst[lane + 64u] = __fmul_rn(y.z, sv2);
                dst[lane + 96u] = __fmul_rn(y.w, sv3);
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) ergo_tfq5_up_g1(ErgoTfq5UpArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5DecSm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_up_g_body<1, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_up_g2(ErgoTfq5UpArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5DecSm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_up_g_body<2, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 3) ergo_tfq5_up_g1_sk2(ErgoTfq5UpArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5DecSm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_up_g1_sk2_body<R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 3) ergo_tfq5_down_g1(ErgoTfq5DownArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5DecSm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_down_g_body<1, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_down_g2(ErgoTfq5DownArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5DecSm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_down_g_body<2, R__>(A, sm));
}

// ---- 5. Wide Prefill (`BM = 64` Slots/Tile) — Blackwell FP8 E4M3 TC ---------
union ErgoTfq5WideFp8SmBuf {
    uint32_t a[64 * 36];
    float    out[32 * 128];
};

struct ErgoTfq5WideFp8Sm {
    uint8_t  lut8[2048];
    __half   su[128];
    float    x_scale[64];
    float    row[8 * 128];
    ErgoTfq5WideFp8SmBuf buf;
};

template <bool IS_UP, int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_wide_fp8_body(const ErgoTfq5WideArgs& A, ErgoTfq5WideFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int ti = (int)blockIdx.x;
    if (ti >= *A.n_tiles) return;
    const int br = (int)blockIdx.y;
    const int nbr = A.n_out >> 7;
    if (br >= nbr) return;

    const int e = A.tile_e[ti];
    const int s0 = A.tile_s[ti];
    const int e_end = A.off[e + 1];
    const int nb = min(64, e_end - s0);
    if (nb <= 0) return;

    const int nbc = A.k_in >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    uint8_t* const sm_lut8 = sm.lut8;
    __half*  const sm_su = sm.su;
    float*   const sm_x_scale = sm.x_scale;
    float*   const sm_row = sm.row;
    ErgoTfq5WideFp8SmBuf& sm_buf = sm.buf;

    const uint8_t* lut8 = reinterpret_cast<const uint8_t*>(A.lut);
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut8[i]);
    __syncthreads();

    const unsigned long long w_off = A.word_offs ? A.word_offs[e] : ((unsigned long long)e * A.w_stride);
    const uint32_t* W_rb = A.w + (size_t)w_off + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = A.scales + ((size_t)e * nbr + br) * nbc;
    const uint16_t* su_e = IS_UP ? (A.su + (size_t)e * A.k_in) : nullptr;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc; ++bc) {
        if constexpr (IS_UP) {
            if (tid < 128u) {
                sm_su[tid] = *reinterpret_cast<const __half*>(&su_e[bc * 128 + (int)tid]);
            }
            __syncthreads();
            const __nv_bfloat16* x_base = reinterpret_cast<const __nv_bfloat16*>(A.inp);
            float* wrow = sm_row + warp * 128u;
            for (int m = (int)warp; m < 64; m += 8) {
                if (m < nb) {
                    const int slot = A.list[s0 + m];
                    const int tok = slot / A.top_k;
                    const __nv_bfloat16* xr = x_base + (size_t)tok * A.k_in + bc * 128;
                    float4 v;
                    v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), __half2float(sm_su[lane +  0u]));
                    v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), __half2float(sm_su[lane + 32u]));
                    v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), __half2float(sm_su[lane + 64u]));
                    v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), __half2float(sm_su[lane + 96u]));
                    ergo_fwht128_warp(v);
                    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    am = ergo_warp_max(am);
                    const float x_sc = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                    const float inv_x = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                    if (lane == 0u) sm_x_scale[m] = x_sc;
                    wrow[lane +  0u] = __fmul_rn(v.x, inv_x);
                    wrow[lane + 32u] = __fmul_rn(v.y, inv_x);
                    wrow[lane + 64u] = __fmul_rn(v.z, inv_x);
                    wrow[lane + 96u] = __fmul_rn(v.w, inv_x);
                    __syncwarp();
                    const float* vp = wrow + tc8_l * 16u;
                    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                        make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                        make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                    sm_buf.a[m * 36 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
                } else {
                    if (lane == 0u) sm_x_scale[m] = 0.0f;
                    sm_buf.a[m * 36 + lane] = 0u;
                }
            }
        } else {
            // down_w_fp8: inp is ALREADY pre-swizzled E4M3 `[slots][k_in / 4]` uint32_t!
            const uint32_t* act_u32 = reinterpret_cast<const uint32_t*>(A.inp);
            const int stride_u32 = A.k_in >> 2;
            for (int m = (int)warp; m < 64; m += 8) {
                if (m < nb) {
                    const int slot = A.list[s0 + m];
                    if (lane == 0u) sm_x_scale[m] = A.inp_scale[(size_t)slot * nbc + bc];
                    sm_buf.a[m * 36 + lane] = act_u32[(size_t)slot * stride_u32 + bc * 32 + lane];
                } else {
                    if (lane == 0u) sm_x_scale[m] = 0.0f;
                    sm_buf.a[m * 36 + lane] = 0u;
                }
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            ergo_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm_lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm_buf.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm_buf.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm_buf.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm_buf.a[ra1 * 36u + tc1 * 4u + t];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
                    );
                }
            }
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm_x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm_x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }

    const int off128 = br * 128;
    const uint16_t* sv_e = A.sv + (size_t)e * A.n_out;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 96u]));
    float ds0 = 1.0f, ds1 = 1.0f, ds2 = 1.0f, ds3 = 1.0f;
    if constexpr (IS_UP) {
        const uint16_t* nsu_e = A.next_su + (size_t)e * A.n_out;
        ds0 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane +  0u]));
        ds1 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 32u]));
        ds2 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 64u]));
        ds3 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 96u]));
    }

    float* wrow = sm_row + warp * 128u;
    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm_buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm_buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm_buf.out + rp * 128;
            float4 u = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            ergo_fwht128_warp(u);
            const int slot = A.list[s0 + m_base + rp];
            if constexpr (IS_UP) {
                u.x = __fmul_rn(u.x, sv0); u.x = (u.x > 0.0f) ? __fmul_rn(__fmul_rn(u.x, u.x), ds0) : 0.0f;
                u.y = __fmul_rn(u.y, sv1); u.y = (u.y > 0.0f) ? __fmul_rn(__fmul_rn(u.y, u.y), ds1) : 0.0f;
                u.z = __fmul_rn(u.z, sv2); u.z = (u.z > 0.0f) ? __fmul_rn(__fmul_rn(u.z, u.z), ds2) : 0.0f;
                u.w = __fmul_rn(u.w, sv3); u.w = (u.w > 0.0f) ? __fmul_rn(__fmul_rn(u.w, u.w), ds3) : 0.0f;
                ergo_fwht128_warp(u);
                float am = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
                am = ergo_warp_max(am);
                const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                if (lane == 0u) A.out_scale[(size_t)slot * nbr + br] = sc_o;
                wrow[lane +  0u] = __fmul_rn(u.x, inv_o);
                wrow[lane + 32u] = __fmul_rn(u.y, inv_o);
                wrow[lane + 64u] = __fmul_rn(u.z, inv_o);
                wrow[lane + 96u] = __fmul_rn(u.w, inv_o);
                __syncwarp();
                const float* vp = wrow + tc8_l * 16u;
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                uint32_t* dst = reinterpret_cast<uint32_t*>(A.out) + (size_t)slot * (A.n_out >> 2) + br * 32;
                dst[lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            } else {
                float* dst = reinterpret_cast<float*>(A.out) + (size_t)slot * A.n_out + off128;
                dst[lane +  0u] = __fmul_rn(u.x, sv0);
                dst[lane + 32u] = __fmul_rn(u.y, sv1);
                dst[lane + 64u] = __fmul_rn(u.z, sv2);
                dst[lane + 96u] = __fmul_rn(u.w, sv3);
            }
        }
        __syncthreads();
    }
}

// ---- 6. Wide Prefill (`BM = 64` Slots/Tile) — Reference FP16 TC -------------
union ErgoTfq5WideFp16SmBuf {
    __half a[64 * 136];
    float  out[32 * 128];
};

struct ErgoTfq5WideFp16Sm {
    uint16_t lut[2048];
    __half   su[128];
    float    x_scale[64];
    ErgoTfq5WideFp16SmBuf buf;
};

template <bool IS_UP, int RATE_X2>
__device__ __forceinline__ void ergo_tfq5_wide_fp16_body(const ErgoTfq5WideArgs& A, ErgoTfq5WideFp16Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int ti = (int)blockIdx.x;
    if (ti >= *A.n_tiles) return;
    const int br = (int)blockIdx.y;
    const int nbr = A.n_out >> 7;
    if (br >= nbr) return;

    const int e = A.tile_e[ti];
    const int s0 = A.tile_s[ti];
    const int e_end = A.off[e + 1];
    const int nb = min(64, e_end - s0);
    if (nb <= 0) return;

    const int nbc = A.k_in >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    uint16_t* const sm_lut = sm.lut;
    __half*   const sm_su = sm.su;
    float*    const sm_x_scale = sm.x_scale;
    ErgoTfq5WideFp16SmBuf& sm_buf = sm.buf;

    const uint16_t* lut16 = reinterpret_cast<const uint16_t*>(A.lut);
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = __ldg(&lut16[i]);
    __syncthreads();

    const unsigned long long w_off = A.word_offs ? A.word_offs[e] : ((unsigned long long)e * A.w_stride);
    const uint32_t* W_rb = A.w + (size_t)w_off + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = A.scales + ((size_t)e * nbr + br) * nbc;
    const uint16_t* su_e = IS_UP ? (A.su + (size_t)e * A.k_in) : nullptr;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc; ++bc) {
        if constexpr (IS_UP) {
            if (tid < 128u) {
                sm_su[tid] = *reinterpret_cast<const __half*>(&su_e[bc * 128 + (int)tid]);
            }
            __syncthreads();
            const __nv_bfloat16* x_base = reinterpret_cast<const __nv_bfloat16*>(A.inp);
            for (int m = (int)warp; m < 64; m += 8) {
                if (m < nb) {
                    const int slot = A.list[s0 + m];
                    const int tok = slot / A.top_k;
                    const __nv_bfloat16* xr = x_base + (size_t)tok * A.k_in + bc * 128;
                    float4 v;
                    v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), __half2float(sm_su[lane +  0u]));
                    v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), __half2float(sm_su[lane + 32u]));
                    v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), __half2float(sm_su[lane + 64u]));
                    v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), __half2float(sm_su[lane + 96u]));
                    ergo_fwht128_warp(v);
                    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    am = ergo_warp_max(am);
                    const float x_sc = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
                    const float inv_x = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
                    if (lane == 0u) sm_x_scale[m] = x_sc;
                    __half* dst = sm_buf.a + m * 136;
                    dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_x));
                    dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_x));
                    dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_x));
                    dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_x));
                } else {
                    if (lane == 0u) sm_x_scale[m] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(sm_buf.a + m * 136);
                    d2[lane] = make_uint2(0u, 0u);
                }
            }
        } else {
            const __half* act_h = reinterpret_cast<const __half*>(A.inp);
            for (int m = (int)warp; m < 64; m += 8) {
                if (m < nb) {
                    const int slot = A.list[s0 + m];
                    if (lane == 0u) sm_x_scale[m] = A.inp_scale[(size_t)slot * nbc + bc];
                    const uint2* s2 = reinterpret_cast<const uint2*>(act_h + (size_t)slot * A.k_in + bc * 128);
                    uint2* d2 = reinterpret_cast<uint2*>(sm_buf.a + m * 136);
                    d2[lane] = s2[lane];
                } else {
                    if (lane == 0u) sm_x_scale[m] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(sm_buf.a + m * 136);
                    d2[lane] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint32_t* tw_ptr = W_rb + blk_w + (size_t)(8u * tc8 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            ergo_tfq5_decode_b_fp16<RATE_X2>(tw_ptr, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    ergo_tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16 * 136, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm_x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm_x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }

    const int off128 = br * 128;
    const uint16_t* sv_e = A.sv + (size_t)e * A.n_out;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[off128 + lane + 96u]));
    float ds0 = 1.0f, ds1 = 1.0f, ds2 = 1.0f, ds3 = 1.0f;
    if constexpr (IS_UP) {
        const uint16_t* nsu_e = A.next_su + (size_t)e * A.n_out;
        ds0 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane +  0u]));
        ds1 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 32u]));
        ds2 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 64u]));
        ds3 = __half2float(*reinterpret_cast<const __half*>(&nsu_e[off128 + lane + 96u]));
    }

    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm_buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm_buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm_buf.out + rp * 128;
            float4 u = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            ergo_fwht128_warp(u);
            const int slot = A.list[s0 + m_base + rp];
            if constexpr (IS_UP) {
                u.x = __fmul_rn(u.x, sv0); u.x = (u.x > 0.0f) ? __fmul_rn(__fmul_rn(u.x, u.x), ds0) : 0.0f;
                u.y = __fmul_rn(u.y, sv1); u.y = (u.y > 0.0f) ? __fmul_rn(__fmul_rn(u.y, u.y), ds1) : 0.0f;
                u.z = __fmul_rn(u.z, sv2); u.z = (u.z > 0.0f) ? __fmul_rn(__fmul_rn(u.z, u.z), ds2) : 0.0f;
                u.w = __fmul_rn(u.w, sv3); u.w = (u.w > 0.0f) ? __fmul_rn(__fmul_rn(u.w, u.w), ds3) : 0.0f;
                ergo_fwht128_warp(u);
                float am = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
                am = ergo_warp_max(am);
                const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
                const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
                if (lane == 0u) A.out_scale[(size_t)slot * nbr + br] = sc_o;
                __half* dst = reinterpret_cast<__half*>(A.out) + (size_t)slot * A.n_out + off128;
                dst[lane +  0u] = __float2half_rn(__fmul_rn(u.x, inv_o));
                dst[lane + 32u] = __float2half_rn(__fmul_rn(u.y, inv_o));
                dst[lane + 64u] = __float2half_rn(__fmul_rn(u.z, inv_o));
                dst[lane + 96u] = __float2half_rn(__fmul_rn(u.w, inv_o));
            } else {
                float* dst = reinterpret_cast<float*>(A.out) + (size_t)slot * A.n_out + off128;
                dst[lane +  0u] = __fmul_rn(u.x, sv0);
                dst[lane + 32u] = __fmul_rn(u.y, sv1);
                dst[lane + 64u] = __fmul_rn(u.z, sv2);
                dst[lane + 96u] = __fmul_rn(u.w, sv3);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_up_w_fp8(ErgoTfq5WideArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5WideFp8Sm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_wide_fp8_body<true, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_down_w_fp8(ErgoTfq5WideArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5WideFp8Sm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_wide_fp8_body<false, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_up_w_fp16(ErgoTfq5WideArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5WideFp16Sm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_wide_fp16_body<true, R__>(A, sm));
}

extern "C" __global__ void __launch_bounds__(256, 2) ergo_tfq5_down_w_fp16(ErgoTfq5WideArgs A) {
    ERGO_PDL_ENTRY();
    __shared__ ErgoTfq5WideFp16Sm sm;
    ERGO_TFQ5_SWITCH_RATE((uint32_t)A.rate_x2, ergo_tfq5_wide_fp16_body<false, R__>(A, sm));
}

// ---- Tiered MoE Expert Streaming Doorbell & Lookahead Prefetch (UpDown2, 0-ULP, CUDA-Graph safe) ----
#define ERGO_TIER_MAX_EXPERTS 1024

struct alignas(64) ErgoTierDoorbell {
    unsigned long long req_seq;
    unsigned long long gpu_seq;
    unsigned int       layer_id;
    unsigned int       n_req;
    unsigned int       _pad0[10];

    unsigned long long ack_seq;
    unsigned int       n_patches;
    unsigned int       abort_flag;
    unsigned int       _pad1[12];

    unsigned long long prefetch_seq;
    unsigned long long gpu_pf_seq;
    unsigned int       prefetch_layer_id;
    unsigned int       n_prefetch;
    unsigned int       _pad2[10];

    unsigned int       req_experts[ERGO_TIER_MAX_EXPERTS];
    unsigned int       patch_eid[ERGO_TIER_MAX_EXPERTS];
    unsigned long long patch_gt[ERGO_TIER_MAX_EXPERTS];
    unsigned long long patch_up[ERGO_TIER_MAX_EXPERTS];
    unsigned long long patch_dn[ERGO_TIER_MAX_EXPERTS];
    unsigned int       prefetch_experts[ERGO_TIER_MAX_EXPERTS];
};

__device__ __forceinline__ unsigned int ergo_ld_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned long long ergo_ld_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void ergo_st_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-block (256-thread) mapped GPU doorbell for Ergo UpDown2 TFQ5 decode & verify.
// Reads distinct local experts directly from `plan->dist_e[0..plan->n_dist]`, rings host worker,
// and patches `up_word_offs` (from `patch_up`) + `dn_word_offs` (from `patch_dn`) in-place.
extern "C" __global__ __launch_bounds__(256, 1) void ergo_tfq5_tier_doorbell(
        ErgoTierDoorbell* __restrict__ db,
        const ErgoMxPlan* __restrict__ plan,
        unsigned long long* __restrict__ up_word_offs,
        unsigned long long* __restrict__ dn_word_offs,
        unsigned int layer_id,
        unsigned int e_local) {
    ERGO_PDL_ENTRY();
    __shared__ unsigned int s_np;
    const unsigned int tid = threadIdx.x;

    if (tid == 0u) {
        s_np = 0u;
        const int nd = plan->n_dist;
        if (nd > 0) {
            unsigned int u = 0u;
            for (int i = 0; i < nd && u < ERGO_TIER_MAX_EXPERTS; ++i) {
                const int e = (int)plan->dist_e[i];
                if (e >= 0 && (unsigned int)e < e_local) {
                    ergo_st_sys_u32(&db->req_experts[u], (unsigned int)e);
                    u += 1u;
                }
            }
            if (u > 0u) {
                ergo_st_sys_u32(&db->layer_id, layer_id);
                ergo_st_sys_u32(&db->n_req, u);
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

                unsigned int np = ergo_ld_sys_u32(&db->n_patches);
                if (np > ERGO_TIER_MAX_EXPERTS) np = ERGO_TIER_MAX_EXPERTS;
                s_np = np;
            }
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    if (np == 0u) return;

    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = ergo_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            up_word_offs[e] = ergo_ld_sys_u64(&db->patch_up[i]);
            dn_word_offs[e] = ergo_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

// 1-block (256-thread) fire-and-forget pre-attention lookahead prefetch doorbell for Ergo.
extern "C" __global__ __launch_bounds__(256, 1) void ergo_tfq5_tier_prefetch(
        ErgoTierDoorbell* __restrict__ db,
        const int* __restrict__ ids,
        int total_pairs,
        unsigned int layer_id,
        int e_base,
        unsigned int e_local) {
    ERGO_PDL_ENTRY();
    __shared__ unsigned int s_seen[ERGO_TIER_MAX_EXPERTS / 32u];
    const unsigned int tid = threadIdx.x;
    if (tid < (ERGO_TIER_MAX_EXPERTS / 32u)) {
        s_seen[tid] = 0u;
    }
    __syncthreads();

    const unsigned int cap = (e_local <= ERGO_TIER_MAX_EXPERTS) ? e_local : ERGO_TIER_MAX_EXPERTS;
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
        for (unsigned int w = 0u; w < nwords && u < ERGO_TIER_MAX_EXPERTS; ++w) {
            unsigned int mask = s_seen[w];
            while (mask != 0u && u < ERGO_TIER_MAX_EXPERTS) {
                const unsigned int b = (unsigned int)(__ffs(mask) - 1);
                mask &= (mask - 1u);
                ergo_st_sys_u32(&db->prefetch_experts[u], (w << 5) | b);
                u += 1u;
            }
        }
        if (u > 0u) {
            ergo_st_sys_u32(&db->prefetch_layer_id, layer_id);
            ergo_st_sys_u32(&db->n_prefetch, u);
            const unsigned long long next_pf = db->gpu_pf_seq + 1ull;
            db->gpu_pf_seq = next_pf;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&db->prefetch_seq), "l"(next_pf) : "memory");
        }
    }
}
