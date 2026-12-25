// gpu_inkling2/01_k1_common.cuh — K1 device helpers (prefix ika_). Section of gpu_inkling2.cu.
//
// Reduction contract (batch invariance, AGENTS §2.4): every reduction below has a FIXED order that
// depends only on the row length / thread geometry, never on how many rows a call carries. A row is
// always reduced by the same threads in the same order, so row 0 of an M-row call is bit-identical to
// the M = 1 call.
#pragma once

__device__ __forceinline__ float ika_b2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t ika_f2b(float v) {
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    return *reinterpret_cast<uint16_t*>(&h);
}
__device__ __forceinline__ float ika_sig(float v) { return 1.0f / (1.0f + __expf(-v)); }

// Streamed-once 16-B / 8-B load (weights): L1 bypass + L2 evict_first (sm_121a LDG.E.NA.CONSTANT).
__device__ __forceinline__ unsigned long long ika_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ika_ldw4(const void* p) {
    uint4 v;
    const unsigned long long pol = ika_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 ika_ldw2(const void* p) {
    uint2 v;
    const unsigned long long pol = ika_l2_ef();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 ika_lda4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ uint32_t ika_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ika_cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(ika_smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0));
}

// E4M3 PTX encode/decode (sm_121a): low byte = first element, high byte = second element.
__device__ __forceinline__ uint16_t ika_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ uint32_t ika_e4m3x2_to_f16x2(uint16_t q) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(q));
    return out;
}

// Inline NVFP4 KV cache (E2M1 + UE4M3 block-16, 72 B/head = 64 B nibbles + 8 B scales).
// Sentinel in `InkPrepArgs`/`InkAttnArgs`/`InkLaneSlot` `ks`/`vs`:
//   nullptr        -> FP16 KV (256 B/head)
//   (uintptr_t)1   -> NVFP4 inline KV (72 B/head, no separate scale plane)
//   (uintptr_t)>1  -> FP8 E4M3 KV (128 B/head + separate FP32 ks/vs)
#define IKA_NVFP4_SENTINEL ((uintptr_t)1u)
#define IKA_NVFP4_HB 72

__device__ __forceinline__ float ika_e2m1_f(uint32_t c) {
    uint32_t h2;
    const uint16_t packed = (uint16_t)(c & 0xFu);
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2) : "h"(packed));
    return __half2float(*reinterpret_cast<const __half*>(&h2));
}
__device__ __forceinline__ uint32_t ika_cvt_e2m1x2_canon(float lo, float hi) {
    uint32_t b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b) : "f"(lo), "f"(hi));
    b &= 0x77u | (((b & 0x77u) + 0x77u) & 0x88u);
    return b;
}
__device__ __forceinline__ uint8_t ika_f32_to_e4m3_pos(float v) {
    return (uint8_t)(ika_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
}
__device__ __forceinline__ float ika_e4m3_to_f32(uint8_t sc) {
    const uint32_t h2 = ika_e4m3x2_to_f16x2((uint16_t)sc);
    return __half2float(*reinterpret_cast<const __half*>(&h2));
}
__device__ __forceinline__ void ika_nvfp4_unpack4_f16(uint16_t nib4, uint8_t sc_b, __half2& h01, __half2& h23) {
    const uint32_t sc_r = ika_e4m3x2_to_f16x2((uint16_t)((uint32_t)sc_b | ((uint32_t)sc_b << 8)));
    const __half2 sc_h2 = *reinterpret_cast<const __half2*>(&sc_r);
    uint32_t r0, r1;
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %2; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; }"
        : "=r"(r0), "=r"(r1) : "h"(nib4));
    h01 = __hmul2(*reinterpret_cast<const __half2*>(&r0), sc_h2);
    h23 = __hmul2(*reinterpret_cast<const __half2*>(&r1), sc_h2);
}
__device__ __forceinline__ void ika_write_kv_nvfp4(
    __half* dst_base, unsigned slot, int nkv, int g, int lane,
    float v0, float v1, float v2, float v3
) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint8_t sc = (amax > 0.f) ? ika_f32_to_e4m3_pos(amax * (1.0f / 6.0f)) : (uint8_t)0;
    const float s = ika_e4m3_to_f32(sc);
    const float inv_s = (s > 0.f) ? (1.0f / s) : 0.f;
    const uint32_t b01 = ika_cvt_e2m1x2_canon(v0 * inv_s, v1 * inv_s);
    const uint32_t b23 = ika_cvt_e2m1x2_canon(v2 * inv_s, v3 * inv_s);
    const uint16_t packed2 = (uint16_t)(b01 | (b23 << 8));
    uint8_t* hdst = reinterpret_cast<uint8_t*>(dst_base)
        + (size_t)slot * ((size_t)nkv * IKA_NVFP4_HB) + (size_t)g * IKA_NVFP4_HB;
    *reinterpret_cast<uint16_t*>(hdst + 2 * lane) = packed2;
    if ((lane & 3) == 0) hdst[64 + (lane >> 2)] = sc;
}
template <int KSTR, int VSTR, int NTHREADS>
__device__ __forceinline__ void ika_stage_kv_nvfp4(
    __half* dstK, __half* dstV,
    const __half* kc, const __half* vc,
    unsigned cap_mask, int nkv, int kvh,
    int kb_cur, int lo, int hi
) {
    const uint8_t* kc8 = reinterpret_cast<const uint8_t*>(kc);
    const uint8_t* vc8 = reinterpret_cast<const uint8_t*>(vc);
    const size_t row_b = (size_t)nkv * IKA_NVFP4_HB;
    const int step = (NTHREADS > 0) ? NTHREADS : (int)blockDim.x;
    for (int i = threadIdx.x; i < 64 * 32; i += step) {
        const int r = i >> 5, w4 = i & 31, kp = kb_cur + r;
        __half2 k01 = __float2half2_rn(0.f), k23 = __float2half2_rn(0.f);
        __half2 v01 = __float2half2_rn(0.f), v23 = __float2half2_rn(0.f);
        if (kp >= lo && kp < hi) {
            const unsigned slot = (unsigned)(kp & cap_mask);
            const size_t base = (size_t)slot * row_b + (size_t)kvh * IKA_NVFP4_HB;
            const uint16_t kq = *reinterpret_cast<const uint16_t*>(kc8 + base + 2 * w4);
            const uint16_t vq = *reinterpret_cast<const uint16_t*>(vc8 + base + 2 * w4);
            const uint8_t ks = kc8[base + 64 + (w4 >> 2)];
            const uint8_t vs = vc8[base + 64 + (w4 >> 2)];
            ika_nvfp4_unpack4_f16(kq, ks, k01, k23);
            ika_nvfp4_unpack4_f16(vq, vs, v01, v23);
        }
        *reinterpret_cast<__half2*>(dstK + r * KSTR + 4 * w4) = k01;
        *reinterpret_cast<__half2*>(dstK + r * KSTR + 4 * w4 + 2) = k23;
        *reinterpret_cast<__half2*>(dstV + r * VSTR + 4 * w4) = v01;
        *reinterpret_cast<__half2*>(dstV + r * VSTR + 4 * w4 + 2) = v23;
    }
}
__device__ __forceinline__ uint32_t ika_bf16x2_to_f16x2(uint32_t b2) {
    const float f0 = fminf(fmaxf(ika_b2f((uint16_t)(b2 & 0xFFFFu)), -65504.f), 65504.f);
    const float f1 = fminf(fmaxf(ika_b2f((uint16_t)(b2 >> 16)), -65504.f), 65504.f);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void ika_mma_h(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Warp all-reduce sum / max, xor butterfly: every lane ends with the same value (fixed order).
__device__ __forceinline__ float ika_wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float ika_wmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block sum of NV values per thread (blockDim.x = 32 * NW): per-warp xor tree, then warp partials
// summed in ascending warp order by every thread. `red` = shared [NW][NV]. Result in v[].
template <int NV, int NW>
__device__ __forceinline__ void ika_bsum(float (&v)[NV], float* red) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = ika_wsum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) red[warp * NV + i] = v[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) s += red[w * NV + i];
        v[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ void ika_mma_bf(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Same sums as ika_bsum (per-warp xor tree, warp partials in ascending warp order), but the cross-warp pass is
// done ONCE per value (thread i sums value i) instead of redundantly by every thread: NV x NW shared loads per
// thread was the whole cost of a 30-value block reduction. `red` = shared [NW][NV], `tot` = shared [NV].
template <int NV, int NW>
__device__ __forceinline__ void ika_bsum_tot(float (&v)[NV], float* red, float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = ika_wsum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) red[warp * NV + i] = v[i];
    }
    __syncthreads();
    if (threadIdx.x < NV) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) s += red[w * NV + threadIdx.x];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}
