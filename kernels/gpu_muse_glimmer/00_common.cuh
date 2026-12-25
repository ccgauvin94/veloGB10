// gpu_muse_glimmer/00_common.cuh — SM121a L2 cache hints, E2M1/E4M3/E8M0/BF12/MMA helpers,
// inline NVFP4 & BF16 embed gather, weightless & weighted RMSNorm, fused post-norm+res+pre-norm+tap.
#pragma once

__device__ __forceinline__ uint4 mg_ldw4(const void* p) {
    uint4 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 mg_ldw2(const void* p) {
    uint2 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 mg_lda4_u16(const uint16_t* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 mg_lda4_f16(const __half* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void mg_cp16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void mg_cp4(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void mg_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void mg_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint32_t mg_e4m3x2(uint32_t two_bytes) {
    uint32_t r;
    const uint16_t v = (uint16_t)two_bytes;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ uint32_t mg_e4m3_bcast(uint32_t b) {
    return mg_e4m3x2((b & 0xFFu) | ((b & 0xFFu) << 8));
}

__device__ __forceinline__ uint32_t mg_e4m3_bcast_bf16(uint32_t b) {
    const uint32_t u = b & 0xFFu;
    const uint32_t h2 = mg_e4m3x2(u);
    const float f = __half2float(*reinterpret_cast<const __half*>(&h2));
    const __nv_bfloat16 bf = __float2bfloat16_rn(f);
    const uint32_t b16 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&bf));
    return b16 | (b16 << 16);
}

// Pure BF16 ALU decode of 8 E2M1 codes (`w` = 4 bytes, low nibble first per byte) * packed bf16x2
// scale `sc_bf2`: 0.0 ULP bit-identical to bf16(e2m1 * e4m3) with zero FP16/FP32 conversions.
__device__ __forceinline__ void mg_nv4_unpack8_bf16x2(uint32_t w, uint32_t sc_bf2, uint32_t o[4]) {
    uint32_t ev01, ev23, od01, od23;
    asm("{\n\t"
        ".reg .b32 m0, m1, t0, t1, h0, h1, l0, l1, hev, lev, hod, lod, sev;\n\t"
        "mov.b32 h0, 0x3F3F3F00;\n\t"
        "mov.b32 h1, 0x40404040;\n\t"
        "mov.b32 l0, 0xC0800000;\n\t"
        "mov.b32 l1, 0xC0804000;\n\t"
        "and.b32 t0, %4, 0x07070707;\n\t"
        "shr.b32 t1, t0, 4;\n\t"
        "or.b32  t0, t0, t1;\n\t"
        "prmt.b32 m0, t0, t0, 0x0020;\n\t"
        "shr.b32 t0, %4, 4;\n\t"
        "and.b32 t0, t0, 0x07070707;\n\t"
        "shr.b32 t1, t0, 4;\n\t"
        "or.b32  t0, t0, t1;\n\t"
        "prmt.b32 m1, t0, t0, 0x0020;\n\t"
        "prmt.b32 hev, h0, h1, m0;\n\t"
        "prmt.b32 lev, l0, l1, m0;\n\t"
        "prmt.b32 hod, h0, h1, m1;\n\t"
        "prmt.b32 lod, l0, l1, m1;\n\t"
        "shl.b32 sev, %4, 4;\n\t"
        "lop3.b32 hev, hev, sev, 0x80808080, 0xD8;\n\t"
        "lop3.b32 hod, hod, %4,  0x80808080, 0xD8;\n\t"
        "prmt.b32 %0, lev, hev, 0x5140;\n\t"
        "prmt.b32 %1, lev, hev, 0x7362;\n\t"
        "prmt.b32 %2, lod, hod, 0x5140;\n\t"
        "prmt.b32 %3, lod, hod, 0x7362;\n\t"
        "}"
        : "=&r"(ev01), "=&r"(ev23), "=&r"(od01), "=&r"(od23) : "r"(w));
    asm("{\n\t.reg .b32 z;\n\tmov.b32 z, 0x80008000;\n\t"
        "prmt.b32 %0, %4, %6, 0x5410;\n\t"
        "prmt.b32 %1, %4, %6, 0x7632;\n\t"
        "prmt.b32 %2, %5, %7, 0x5410;\n\t"
        "prmt.b32 %3, %5, %7, 0x7632;\n\t"
        "fma.rn.bf16x2 %0, %0, %8, z;\n\t"
        "fma.rn.bf16x2 %1, %1, %8, z;\n\t"
        "fma.rn.bf16x2 %2, %2, %8, z;\n\t"
        "fma.rn.bf16x2 %3, %3, %8, z;\n\t"
        "}"
        : "=&r"(o[0]), "=&r"(o[1]), "=&r"(o[2]), "=&r"(o[3])
        : "r"(ev01), "r"(ev23), "r"(od01), "r"(od23), "r"(sc_bf2));
}

__device__ __forceinline__ void mg_e2m1x8(uint32_t w, uint32_t o[4]) {
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(w));
}

__device__ __forceinline__ uint32_t mg_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t mg_f16x2_to_bf16x2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mg_mma_f16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mg_mma_bf16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mg_bf_group(float (&acc)[4], const uint4 xa, const uint4 xb, const uint4 w) {
    mg_mma_bf16(acc, xa.x, xb.x, xa.y, xb.y, w.x, w.y);
    mg_mma_bf16(acc, xa.z, xb.z, xa.w, xb.w, w.z, w.w);
}

__device__ __forceinline__ void mg_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mg_ldm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static constexpr float MG_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float mg_silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float mg_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float mg_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint16_t mg_f32x2_to_e4m3x2(float lo, float hi) {
    lo = fminf(fmaxf(lo, -448.0f), 448.0f);
    hi = fminf(fmaxf(hi, -448.0f), 448.0f);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
    return pair;
}

__device__ __forceinline__ uint8_t mg_f32_to_e4m3(float v) {
    return (uint8_t)(mg_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
}

__device__ __forceinline__ float mg_e4m3_to_f32(uint8_t b) {
    const uint32_t h2 = mg_e4m3x2((uint32_t)b);
    const __half h = *reinterpret_cast<const __half*>(&h2);
    return __half2float(h);
}

__device__ __forceinline__ float mg_ue8m0_to_f32(uint8_t b) {
    return __uint_as_float(((uint32_t)b) << 23);
}

// ---- Lossless BF12 B32 inline decoder ----
__device__ __forceinline__ uint32_t mg_bf12_dec2_m1(uint32_t sm16, uint32_t en8, uint32_t eb_m1) {
    const uint32_t s0 = sm16 & 0xFFu, s1 = (sm16 >> 8) & 0xFFu;
    const uint32_t c0 = en8 & 0xFu,   c1 = (en8 >> 4) & 0xFu;
    const uint32_t e0 = c0 ? (eb_m1 + c0) : 0u;
    const uint32_t e1 = c1 ? (eb_m1 + c1) : 0u;
    const uint32_t b0 = ((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu);
    const uint32_t b1 = ((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ uint4 mg_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    uint4 o;
    o.x = mg_bf12_dec2_m1(sm.x,        e_nib,       eb_m1);
    o.y = mg_bf12_dec2_m1(sm.x >> 16,  e_nib >> 8,  eb_m1);
    o.z = mg_bf12_dec2_m1(sm.y,        e_nib >> 16, eb_m1);
    o.w = mg_bf12_dec2_m1(sm.y >> 16,  e_nib >> 24, eb_m1);
    return o;
}

__device__ __forceinline__ bool mg_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t mg_bf12_esc_find(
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

__device__ __forceinline__ uint4 mg_bf12_dec8(
    uint2 sm, uint32_t e_nib, uint32_t eb_m1,
    const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base
) {
    uint4 o = mg_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(mg_bf12_has_esc(e_nib), 0)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)mg_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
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

// =============================================================================
// Embeddings & Weightless / Weighted RMSNorm + Fused Sandwich Residual
// =============================================================================

extern "C" __global__ void mg_embed_gather_bf16(
        const __nv_bfloat16* __restrict__ emb, const uint32_t* __restrict__ ids,
        __nv_bfloat16* __restrict__ out, int M, int D) {
    MG_PDL_ENTRY();
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || d >= D) return;
    out[(size_t)t * D + d] = emb[(size_t)ids[t] * D + d];
}

// Inline NVFP4 embedding gather: `emb_w [V, D/2] u8`, `emb_s [V, D/16] e4m3`, scalar `gs` (with optional `scale_mul`).
// Grid: (ceil(D / 256), M, 1), Block: 256. Reads 2 nibbles per thread? Actually 1 element/thread -> simple & coalesced!
extern "C" __global__ __launch_bounds__(256) void mg_embed_gather_nv4(
        const uint8_t* __restrict__ emb_w,
        const uint8_t* __restrict__ emb_s,
        float gs_scale,
        const uint32_t* __restrict__ ids,
        __nv_bfloat16* __restrict__ out,
        int M, int D) {
    MG_PDL_ENTRY();
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (t >= M || d >= D) return;
    const uint32_t id = ids[t];
    const uint8_t packed = __ldg(emb_w + ((size_t)id * (D >> 1)) + (d >> 1));
    const uint32_t nib = (d & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
    const uint8_t scb = __ldg(emb_s + ((size_t)id * (D >> 4)) + (d >> 4));
    uint32_t h2;
    const uint16_t p16 = (uint16_t)nib;
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h2) : "h"(p16));
    const float wv = __half2float(*reinterpret_cast<const __half*>(&h2));
    const float sv = mg_e4m3_to_f32(scb) * gs_scale;
    out[(size_t)t * D + d] = __float2bfloat16_rn(wv * sv);
}

// Weightless RMSNorm (`tok_norm` & `perception_emb_norm` — no learnable gain vector).
extern "C" __global__ __launch_bounds__(256) void mg_rmsnorm_noweight(
        const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ out_bf16,
        int M, int D, float eps) {
    MG_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = mg_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = mg_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        out_bf16[(size_t)t * D + i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv);
    }
}

// Weighted RMSNorm (`w` in FP32 so delta +1.0 weights have zero BF16 rounding error!).
extern "C" __global__ __launch_bounds__(256) void mg_rmsnorm_f32w(
        const __nv_bfloat16* __restrict__ x,
        const float* __restrict__ w,
        __nv_bfloat16* __restrict__ out_bf16,
        int M, int D, float eps) {
    MG_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = mg_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = mg_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        out_bf16[(size_t)t * D + i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv * w[i]);
    }
}

// Fused Muse-Glimmer Sandwich Epilogue:
//   1. Reads `delta_f32` (`o_proj` or `down_proj` output in F32), computes `pn = rmsnorm(delta, post_w, post_eps)`
//   2. Adds into residual stream: `h_new = h_res + pn` (written back as BF16 to `h_res`)
//   3. Optionally writes `h_new` into `df2_taps[((row * n_taps) + tap_idx) * D + c]` (when `df2_taps != nullptr`)
//   4. Computes next pre-norm: `out_bf16 = rmsnorm(h_new, pre_w, pre_eps)` (when `out_bf16 && pre_w`).
// Grid: `(M, 1, 1)`, Block: `256`. Zero `.local` spills!
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_res_prenorm(
        __nv_bfloat16* __restrict__ h_res,
        const float* __restrict__ delta_f32,
        const float* __restrict__ post_w,
        const float* __restrict__ pre_w,
        __nv_bfloat16* __restrict__ out_bf16,
        __nv_bfloat16* __restrict__ df2_taps,
        int M, int D, float post_eps, float pre_eps,
        int tap_idx, int n_taps) {
    MG_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* hr = h_res + (size_t)t * D;
    const float* dr = delta_f32 + (size_t)t * D;
    __shared__ float sw[8];

    const bool fast_vec = ((D & 7) == 0) && (D <= 8192)
        && (((((uintptr_t)hr) | ((uintptr_t)dr) | ((uintptr_t)post_w)
            | ((uintptr_t)pre_w) | ((uintptr_t)out_bf16) | ((uintptr_t)df2_taps)) & 15u) == 0u);

    if (fast_vec) {
        const int nv8 = D >> 3;
        const float4* dr4 = reinterpret_cast<const float4*>(dr);
        const float4* pw4 = reinterpret_cast<const float4*>(post_w);
        uint4* hr8 = reinterpret_cast<uint4*>(hr);
        float s_delta = 0.0f;
        #pragma unroll 4
        for (int c = tid; c < nv8; c += 256) {
            const float4 d0 = dr4[c * 2 + 0];
            const float4 d1 = dr4[c * 2 + 1];
            s_delta = fmaf(d0.x, d0.x, s_delta); s_delta = fmaf(d0.y, d0.y, s_delta);
            s_delta = fmaf(d0.z, d0.z, s_delta); s_delta = fmaf(d0.w, d0.w, s_delta);
            s_delta = fmaf(d1.x, d1.x, s_delta); s_delta = fmaf(d1.y, d1.y, s_delta);
            s_delta = fmaf(d1.z, d1.z, s_delta); s_delta = fmaf(d1.w, d1.w, s_delta);
        }
        s_delta = mg_warp_sum(s_delta);
        if ((tid & 31) == 0) sw[tid >> 5] = s_delta;
        __syncthreads();
        float tot_d = (tid < 8) ? sw[tid] : 0.0f;
        tot_d = mg_warp_sum(tot_d);
        if (tid == 0) sw[0] = rsqrtf(tot_d / (float)D + post_eps);
        __syncthreads();
        const float inv_post = sw[0];

        uint4* tap8 = df2_taps
            ? reinterpret_cast<uint4*>(df2_taps + ((size_t)t * n_taps + tap_idx) * D)
            : nullptr;
        uint4 hc0{}, hc1{}, hc2{}, hc3{};
        float s_res = 0.0f;
        auto do_step = [&](int c) -> uint4 {
            const float4 d0 = dr4[c * 2 + 0], d1 = dr4[c * 2 + 1];
            const float4 w0 = pw4[c * 2 + 0], w1 = pw4[c * 2 + 1];
            const uint4  hv = hr8[c];
            auto step2 = [&](uint32_t hpair, float dx, float dy, float wx, float wy) -> uint32_t {
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hpair));
                const float p0 = __bfloat162float(__float2bfloat16_rn(dx * inv_post * wx));
                const float p1 = __bfloat162float(__float2bfloat16_rn(dy * inv_post * wy));
                const __nv_bfloat162 hn = __floats2bfloat162_rn(hf.x + p0, hf.y + p1);
                const float2 hnf = __bfloat1622float2(hn);
                s_res = fmaf(hnf.x, hnf.x, s_res);
                s_res = fmaf(hnf.y, hnf.y, s_res);
                return *reinterpret_cast<const uint32_t*>(&hn);
            };
            uint4 ho;
            ho.x = step2(hv.x, d0.x, d0.y, w0.x, w0.y);
            ho.y = step2(hv.y, d0.z, d0.w, w0.z, w0.w);
            ho.z = step2(hv.z, d1.x, d1.y, w1.x, w1.y);
            ho.w = step2(hv.w, d1.z, d1.w, w1.z, w1.w);
            hr8[c] = ho;
            if (tap8) tap8[c] = ho;
            return ho;
        };
        if (tid < nv8)        hc0 = do_step(tid);
        if (tid + 256 < nv8)  hc1 = do_step(tid + 256);
        if (tid + 512 < nv8)  hc2 = do_step(tid + 512);
        if (tid + 768 < nv8)  hc3 = do_step(tid + 768);
        if (!out_bf16 || !pre_w) return;

        s_res = mg_warp_sum(s_res);
        if ((tid & 31) == 0) sw[tid >> 5] = s_res;
        __syncthreads();
        float tot_r = (tid < 8) ? sw[tid] : 0.0f;
        tot_r = mg_warp_sum(tot_r);
        if (tid == 0) sw[0] = rsqrtf(tot_r / (float)D + pre_eps);
        __syncthreads();
        const float inv_pre = sw[0];

        const float4* rw4 = reinterpret_cast<const float4*>(pre_w);
        uint4* dst8 = reinterpret_cast<uint4*>(out_bf16 + (size_t)t * D);
        auto do_out = [&](int c, uint4 ho) {
            const float4 q0 = rw4[c * 2 + 0], q1 = rw4[c * 2 + 1];
            auto norm2 = [&](uint32_t hpair, float wx, float wy) -> uint32_t {
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hpair));
                const __nv_bfloat162 out = __floats2bfloat162_rn(hf.x * inv_pre * wx, hf.y * inv_pre * wy);
                return *reinterpret_cast<const uint32_t*>(&out);
            };
            uint4 oo;
            oo.x = norm2(ho.x, q0.x, q0.y);
            oo.y = norm2(ho.y, q0.z, q0.w);
            oo.z = norm2(ho.z, q1.x, q1.y);
            oo.w = norm2(ho.w, q1.z, q1.w);
            dst8[c] = oo;
        };
        if (tid < nv8)        do_out(tid, hc0);
        if (tid + 256 < nv8)  do_out(tid + 256, hc1);
        if (tid + 512 < nv8)  do_out(tid + 512, hc2);
        if (tid + 768 < nv8)  do_out(tid + 768, hc3);
        return;
    }

    float s_delta = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = dr[i];
        s_delta = fmaf(d, d, s_delta);
    }
    s_delta = mg_warp_sum(s_delta);
    if ((tid & 31) == 0) sw[tid >> 5] = s_delta;
    __syncthreads();
    float tot_d = (tid < 8) ? sw[tid] : 0.0f;
    tot_d = mg_warp_sum(tot_d);
    if (tid == 0) sw[0] = rsqrtf(tot_d / (float)D + post_eps);
    __syncthreads();
    const float inv_post = sw[0];

    float s_res = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float pn = __bfloat162float(__float2bfloat16_rn(dr[i] * inv_post * post_w[i]));
        const __nv_bfloat16 h_new = __float2bfloat16_rn(__bfloat162float(hr[i]) + pn);
        hr[i] = h_new;
        if (df2_taps) {
            df2_taps[((size_t)t * n_taps + tap_idx) * D + i] = h_new;
        }
        const float hv = __bfloat162float(h_new);
        s_res = fmaf(hv, hv, s_res);
    }
    if (!out_bf16 || !pre_w) return;

    s_res = mg_warp_sum(s_res);
    if ((tid & 31) == 0) sw[tid >> 5] = s_res;
    __syncthreads();
    float tot_r = (tid < 8) ? sw[tid] : 0.0f;
    tot_r = mg_warp_sum(tot_r);
    if (tid == 0) sw[0] = rsqrtf(tot_r / (float)D + pre_eps);
    __syncthreads();
    const float inv_pre = sw[0];

    __nv_bfloat16* dst = out_bf16 + (size_t)t * D;
    for (int i = tid; i < D; i += 256) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * inv_pre * pre_w[i]);
    }
}

// Residual add (`h += delta` for DFlash-2 BF16 conv finish)
extern "C" __global__ void mg_residual_add_f32(
        __nv_bfloat16* __restrict__ h, const float* __restrict__ delta, int n) {
    MG_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + delta[i]);
}

extern "C" __global__ __launch_bounds__(256) void mg_res_add_rmsnorm_bf16w(
        __nv_bfloat16* __restrict__ h,
        const float* __restrict__ delta,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* __restrict__ y_bf16,
        int M, int D, float eps) {
    MG_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* hr = h + (size_t)t * D;
    const float* dr = delta + (size_t)t * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const __nv_bfloat16 hv = __float2bfloat16_rn(__bfloat162float(hr[i]) + dr[i]);
        hr[i] = hv;
        const float v = __bfloat162float(hv);
        s = fmaf(v, v, s);
    }
    s = mg_warp_sum(s);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = mg_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    if (y_bf16) {
        for (int i = tid; i < D; i += 256) {
            y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * inv * __bfloat162float(w[i]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_rmsnorm_bf16w(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* __restrict__ y_bf16,
        int M, int D, float eps) {
    MG_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    __shared__ float sw[8];
    if (((D & 7) == 0) && (((((uintptr_t)xr) | ((uintptr_t)w) | ((uintptr_t)y_bf16)) & 15u) == 0u)) {
        const int nv8 = D >> 3;
        const uint4* xr8 = reinterpret_cast<const uint4*>(xr);
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        uint4* y8 = reinterpret_cast<uint4*>(y_bf16 + (size_t)t * D);
        float s = 0.0f;
        for (int c = tid; c < nv8; c += 256) {
            const uint4 xrv = xr8[c];
            auto acc2 = [&](uint32_t hp) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hp));
                s = fmaf(f.x, f.x, s); s = fmaf(f.y, f.y, s);
            };
            acc2(xrv.x); acc2(xrv.y); acc2(xrv.z); acc2(xrv.w);
        }
        s = mg_warp_sum(s);
        if ((tid & 31) == 0) sw[tid >> 5] = s;
        __syncthreads();
        float tot = (tid < 8) ? sw[tid] : 0.0f;
        tot = mg_warp_sum(tot);
        if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
        __syncthreads();
        const float inv = sw[0];
        for (int c = tid; c < nv8; c += 256) {
            const uint4 xrv = xr8[c], wv = w8[c];
            auto mul2 = [&](uint32_t hp, uint32_t wp) -> uint32_t {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hp));
                const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp));
                const __nv_bfloat162 o = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
                return *reinterpret_cast<const uint32_t*>(&o);
            };
            uint4 oo;
            oo.x = mul2(xrv.x, wv.x); oo.y = mul2(xrv.y, wv.y);
            oo.z = mul2(xrv.z, wv.z); oo.w = mul2(xrv.w, wv.w);
            y8[c] = oo;
        }
        return;
    }
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = mg_warp_sum(s);
    if ((tid & 31) == 0) sw[tid >> 5] = s;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = mg_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < D; i += 256) {
        y_bf16[(size_t)t * D + i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
    }
}

extern "C" __global__ void mg_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    MG_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" __global__ void mg_bf16_to_f16(
        const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    MG_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}
