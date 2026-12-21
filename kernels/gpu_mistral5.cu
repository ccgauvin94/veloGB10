// gpu_mistral5.cu — Mistral 5 Nano (NemoChonk-Nano-95B-A7B) family kernels.
//
// Correctness-first set (eager, TP=1, contiguous KV):
//   embeddings / wide 3-stream residual read+write / RMSNorm
//   GDP (gating, conv1d, 3-Householder recurrence, gated output norm)
//   DSA (KV fp8 append, FP8 indexer prepare/score, sparse/dense MQA attention, LN 3072)
//   shortcut latent MoE (NVFP4 + MXFP4 expert up/down, combine)
// Linear projections and lm_head go through cuBLAS BF16xBF16->F32 with the epilogue kernel here.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cmath>
#include <cstring>

#include "../native/tp_doorbell.h"

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

// build.rs stamps -DKERNEL_BUILD_ID=<16 hex digits>? (it passes the macro as a string/number).
extern "C" __global__ void m5_kernel_build_id(unsigned long long* out) {
    if (out && threadIdx.x == 0 && blockIdx.x == 0) {
        *out = static_cast<unsigned long long>(KERNEL_BUILD_ID);
    }
}

// Row-batch descriptors for the packed slot/MTP verify path. One host-built
// buffer covers every row (`MAX_SLOT_ROWS` = 32) for a whole forward core and
// is uploaded once, so the GDP/DSA state kernels can process all rows (or all
// independent state chains) without per-row launches or per-layer H2D copies.
struct M5RowDesc {
    unsigned long long gdp_rec;     // layer-0 rec state base
    unsigned long long gdp_conv;    // layer-0 conv state base
    unsigned long long ckpt_rec;    // layer-0 rec checkpoint base (0 = none), row slice baked in
    unsigned long long ckpt_conv;   // layer-0 conv checkpoint base (0 = none), row slice baked in
    unsigned long long hidden_dst;  // final hidden destination (0 = none)
    unsigned long long kv_kc[8];
    unsigned long long kv_vc[8];
    unsigned long long kv_ks[8];
    unsigned long long kv_vs[8];
    unsigned long long idx_k[8];
    unsigned long long idx_ks[8];
    unsigned int pos;
    unsigned int ckpt_idx;
};

struct M5RowBatchDesc {
    M5RowDesc rows[32];
    unsigned int order[32];        // GDP state-chain order: row indices
    unsigned int group_start[33];  // group g occupies order[start[g]..start[g+1])
    unsigned int n_rows;
    unsigned int n_groups;
    unsigned int pad;
};

static_assert(sizeof(M5RowDesc) == 432, "M5RowDesc layout mismatch");
static_assert(sizeof(M5RowBatchDesc) == 14096, "M5RowBatchDesc layout mismatch");

namespace {

constexpr int kH = 3072;
constexpr int kS = 3;
constexpr int kGdpConvC = 16896;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}
__device__ __forceinline__ float warp_sum_down(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffffu, x, off);
    return x;
}

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) {
    return (x <= 20.0f) ? log1pf(__expf(x)) : x;
}
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    const float clamped = clamp_scale * tanhf(x * (1.0f / clamp_scale));
    const float c_bf16 = __bfloat162float(__float2bfloat16_rn(clamped));
    return c_bf16 * c_bf16;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 15;
    const int man = b & 7;
    float v;
    if (exp == 0) {
        v = ldexpf(static_cast<float>(man), -9);
    } else if (exp == 15 && man == 7) {
        v = __int_as_float(0x7fc00000);
    } else {
        v = ldexpf(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t code) {
    static const float tbl[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return tbl[code & 15];
}

__device__ __forceinline__ float2 e2m1x2_native(uint8_t b) {
    uint32_t r;
    uint16_t in = static_cast<uint16_t>(b);
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "mov.b16 {b0, b1}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}" : "=r"(r) : "h"(in));
    __half2 h = *reinterpret_cast<__half2*>(&r);
    return __half22float2(h);
}

__device__ __forceinline__ float e4m3_scale_native(uint8_t b) {
    uint32_t r;
    uint16_t in = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(in));
    __half2 h = *reinterpret_cast<__half2*>(&r);
    return __low2float(h);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float pow2_scale_from_amax(float amax) {
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_pow2_scale(float amax) {
    const float floored = fmaxf(amax, 1e-10f);
    const float raw = floored * (1.0f / 448.0f);
    const uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// Hardware E4M3 -> F32 conversion (exact: every finite E4M3 value, including
// subnormals and signed zero, is exactly representable in F16). Bit-identical
// to e4m3_to_f32 above but without ldexpf.
__device__ __forceinline__ float m5_fast_e4m3_to_f32(uint8_t b) {
    uint32_t r;
    uint16_t in = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(in));
    __half2 h = *reinterpret_cast<__half2*>(&r);
    return __low2float(h);
}

__device__ __forceinline__ float4 m5_fast_e4m3x4(uint32_t bits) {
    const uint16_t lo = static_cast<uint16_t>(bits);
    const uint16_t hi = static_cast<uint16_t>(bits >> 16);
    uint32_t r0, r1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r1) : "h"(hi));
    __half2 h0 = *reinterpret_cast<__half2*>(&r0);
    __half2 h1 = *reinterpret_cast<__half2*>(&r1);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Four independent warp sums with the exact scalar XOR reduction tree of
// warp_sum (verified bit-identical): result for input j lands in lane group
// (lane >> 3) == j (i.e. lanes 8j..8j+7).
__device__ __forceinline__ float m5_warp_sum4_exact(float v0, float v1, float v2, float v3, int lane) {
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(0xffffffffu, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(0xffffffffu, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    float sum = (upper8 ? pair1 : pair0) + __shfl_xor_sync(0xffffffffu, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    return sum;
}

// Same nesting/FMA order as dsa_score_one (q3*k3 innermost).
__device__ __forceinline__ float m5_dot4(float4 q, float4 k) {
    return fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w)));
}

}  // namespace

// -----------------------------------------------------------------------------
// Embeddings: gather [T][3072] and replicate into 3 residual streams X[T][3][3072]
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384) void m5_embed_gather(
    const __nv_bfloat16* __restrict__ table, const int* __restrict__ tokens,
    __nv_bfloat16* __restrict__ X, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int chunk = threadIdx.x;  // 0..383, each 8 bf16 = 1 uint4
    const long long row = tokens[t];
    const uint4 packed = reinterpret_cast<const uint4*>(table + row * kH)[chunk];
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        reinterpret_cast<uint4*>(X + (static_cast<long long>(t) * kS + s) * kH)[chunk] = packed;
    }
}

// -----------------------------------------------------------------------------
// Wide residual write + read+norm
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384) void m5_wr_write(
    __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra, int T, const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit, float max_forget) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int col_base = tid * 8;
    float upd[8];
    {
        const uint4 u_raw = *reinterpret_cast<const uint4*>(update + static_cast<long long>(t) * kH + col_base);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(u2[i]);
            upd[2 * i] = f.x;
            upd[2 * i + 1] = f.y;
        }
        if (extra != nullptr) {
            const uint4 e_raw = *reinterpret_cast<const uint4*>(extra + static_cast<long long>(t) * kH + col_base);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(e2[i]);
                upd[2 * i] += f.x;
                upd[2 * i + 1] += f.y;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        __nv_bfloat16* x_ptr = X + (static_cast<long long>(t) * kS + s) * kH + col_base;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(x_ptr);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
        const float wr = sigmoid_f32(write_logit[s]) * 2.0f;
        const float ret = fmaf(sigmoid_f32(-retention_logit[s]), -max_forget, 1.0f);
        __nv_bfloat16 out_b[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            out_b[2 * i] = __float2bfloat16_rn(fmaf(upd[2 * i], wr, f.x * ret));
            out_b[2 * i + 1] = __float2bfloat16_rn(fmaf(upd[2 * i + 1], wr, f.y * ret));
        }
        *reinterpret_cast<uint4*>(x_ptr) = *reinterpret_cast<const uint4*>(out_b);
    }
}

// Fused wide-residual write + one or two read+norm consumers. Produces the
// same bf16 X update as m5_wr_write and then computes the norm(s) that
// m5_wr_read would have computed from the freshly written X (values are read
// back through the same bf16 rounding so the result is bit-identical).
extern "C" __global__ __launch_bounds__(384) void m5_wr_write_norm(
    __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra, int T, const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit, float max_forget,
    const float* __restrict__ read_logit_a, const float* __restrict__ norm_w_a,
    __nv_bfloat16* __restrict__ out_a,
    const float* __restrict__ read_logit_b, const float* __restrict__ norm_w_b,
    __nv_bfloat16* __restrict__ out_b) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col_base = tid * 8;
    float upd[8];
    {
        const uint4 u_raw = *reinterpret_cast<const uint4*>(update + static_cast<long long>(t) * kH + col_base);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(u2[i]);
            upd[2 * i] = f.x;
            upd[2 * i + 1] = f.y;
        }
        if (extra != nullptr) {
            const uint4 e_raw = *reinterpret_cast<const uint4*>(extra + static_cast<long long>(t) * kH + col_base);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(e2[i]);
                upd[2 * i] += f.x;
                upd[2 * i + 1] += f.y;
            }
        }
    }
    __nv_bfloat16 xn[3][8];
    float wr[3], ret[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        wr[s] = sigmoid_f32(write_logit[s]) * 2.0f;
        ret[s] = fmaf(sigmoid_f32(-retention_logit[s]), -max_forget, 1.0f);
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        __nv_bfloat16* x_ptr = X + (static_cast<long long>(t) * kS + s) * kH + col_base;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(x_ptr);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            xn[s][2 * i] = __float2bfloat16_rn(fmaf(upd[2 * i], wr[s], f.x * ret[s]));
            xn[s][2 * i + 1] = __float2bfloat16_rn(fmaf(upd[2 * i + 1], wr[s], f.y * ret[s]));
        }
        *reinterpret_cast<uint4*>(x_ptr) = *reinterpret_cast<const uint4*>(&xn[s][0]);
    }
    __shared__ float smemA[12];
    __shared__ float smemB[12];
    float mixA[8], mixB[8];
    float sqA = 0.0f, sqB = 0.0f;
    const bool doA = (out_a != nullptr);
    const bool doB = (out_b != nullptr);
    if (doA) {
        float fac[3];
#pragma unroll
        for (int s = 0; s < 3; ++s)
            fac[s] = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(read_logit_a[s])));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s)
                m = fmaf(fac[s], __bfloat162float(xn[s][i]), m);
            const float xv = __bfloat162float(__float2bfloat16_rn(m));
            mixA[i] = xv;
            sqA += xv * xv;
        }
        sqA = warp_sum(sqA);
        if (lane == 0) smemA[warp] = sqA;
    }
    if (doB) {
        float fac[3];
#pragma unroll
        for (int s = 0; s < 3; ++s)
            fac[s] = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(read_logit_b[s])));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s)
                m = fmaf(fac[s], __bfloat162float(xn[s][i]), m);
            const float xv = __bfloat162float(__float2bfloat16_rn(m));
            mixB[i] = xv;
            sqB += xv * xv;
        }
        sqB = warp_sum(sqB);
        if (lane == 0) smemB[warp] = sqB;
    }
    if (doA || doB) __syncthreads();
    if (doA) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) total += smemA[w];
        const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + 1e-5f);
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16_rn(mixA[i] * inv_rms * norm_w_a[col_base + i]);
        *reinterpret_cast<uint4*>(out_a + static_cast<long long>(t) * kH + col_base) =
            *reinterpret_cast<const uint4*>(ob);
    }
    if (doB) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) total += smemB[w];
        const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + 1e-5f);
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16_rn(mixB[i] * inv_rms * norm_w_b[col_base + i]);
        *reinterpret_cast<uint4*>(out_b + static_cast<long long>(t) * kH + col_base) =
            *reinterpret_cast<const uint4*>(ob);
    }
}

// -----------------------------------------------------------------------------
// Fused Velo-Fabric world-2 BF16 all-reduce + wide-residual write + read/norm.
// One block per token row (384 threads, 8 elements/thread — same ownership and
// arithmetic as m5_wr_write_norm); stage_only_raw has already copied the local
// partial into the send ring and rung the doorbell. The collect half gates on
// the peer tail, sums rank0+rank1 in FP32 and rounds once to BF16 (identical
// to the separate collect kernel), applies the wide-residual write to all 3
// streams, and writes the one or two read+RMSNorm consumers from the freshly
// written (BF16-rounded) X. This removes one kernel launch and a 6 KB/token
// DRAM round-trip per boundary vs allreduce + m5_wr_write_norm.
// -----------------------------------------------------------------------------
static __device__ __forceinline__ unsigned long long m5x_xc_ld(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void m5x_xc_st_rel(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
static __device__ __forceinline__ unsigned long long m5x_xc_ld_gpu(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void m5x_xc_st_rel_gpu(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.gpu.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
static __device__ __forceinline__ unsigned long long m5x_xc_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
static __device__ __forceinline__ unsigned long long* m5x_xc_flag(tp_dev_ctx* c, int off) {
    return (unsigned long long*)((char*)c->flags + off);
}
static __device__ __forceinline__ int m5x_xc_poll_abort(tp_dev_ctx* c, const unsigned long long* ab,
                                                       unsigned& polls, unsigned long long& t0) {
    if ((++polls & 1023u) != 0) return 0;
    if (m5x_xc_ld(ab)) return 1;
    const unsigned long long now = m5x_xc_now();
    if (t0 == 0ull) { t0 = now; return 0; }
    if (now - t0 >= K1_GATE_WAIT_NS) {
        m5x_xc_st_rel(m5x_xc_flag(c, TP_F_ABORT), 11ull);
        return 1;
    }
    return 0;
}
static __device__ __forceinline__ int m5x_xc_gate_single(tp_dev_ctx* c, unsigned long long e) {
    const unsigned long long* ab = m5x_xc_flag(c, TP_F_ABORT);
    const unsigned long long* done = m5x_xc_flag(c, TP_F_CPU_DONE);
    unsigned polls = 0;
    unsigned long long t0 = 0ull;
    while (m5x_xc_ld(done) < e) {
        if (m5x_xc_poll_abort(c, ab, polls, t0)) return 1;
    }
    asm volatile("fence.acquire.sys;" ::: "memory");
    return 0;
}
static __device__ __forceinline__ int m5x_xc_gate_gpu_w2(tp_dev_ctx* c, unsigned long long e, unsigned wire) {
    const unsigned long long* ab = m5x_xc_flag(c, TP_F_ABORT);
    const unsigned char* slot = c->recv_ring + (size_t)(e & (TP_RING_SLOTS - 1)) * c->slot_stride;
    const unsigned long long* tail = (const unsigned long long*)(slot + wire);
    unsigned polls = 0;
    unsigned long long t0 = 0ull;
    while (m5x_xc_ld(tail) != e) {
        if (m5x_xc_poll_abort(c, ab, polls, t0)) return 1;
    }
    asm volatile("fence.acquire.sys;" ::: "memory");
    m5x_xc_st_rel(m5x_xc_flag(c, TP_F_RX_DONE), e);
    return 0;
}
static __device__ __forceinline__ uint2 m5x_xc_ldcv2_u32(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ float4 m5x_b16x4_to_f4(uint2 u) {
    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}
static __device__ __forceinline__ float4 m5x_add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
static __device__ __forceinline__ uint2 m5x_f4_to_b16x4(float4 v) {
    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<unsigned*>(&a);
    u.y = *reinterpret_cast<unsigned*>(&b);
    return u;
}

extern "C" __global__ __launch_bounds__(384) void m5_collect_wr_norm(
    tp_dev_ctx* c1, tp_dev_ctx* c2, int ha, int hb,
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ local,
    int T,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit_a, const float* __restrict__ norm_w_a,
    __nv_bfloat16* __restrict__ out_a,
    const float* __restrict__ read_logit_b, const float* __restrict__ norm_w_b,
    __nv_bfloat16* __restrict__ out_b,
    int gpu_recv, unsigned long long* rel) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col_base = tid * 8;
    const unsigned long long e1 = c1->epoch;
    const unsigned long long e2 = c2 ? c2->epoch : 0ull;
    const unsigned wire1 = ((unsigned)ha * 2u + 7u) & ~7u;
    const unsigned wire2 = c2 ? (((unsigned)hb * 2u + 7u) & ~7u) : 0u;
    const int world = (int)c1->world;
    const int rk = (int)c1->rank;
    __shared__ int s_ab;
    __shared__ const unsigned char* s_p1[8];
    __shared__ const unsigned char* s_p2[8];
    if (tid == 0) {
        int ab = 0;
        if (t == 0) {
            if (gpu_recv) ab = m5x_xc_gate_gpu_w2(c1, e1, wire1);
            else ab = m5x_xc_gate_single(c1, e1);
            if (!ab && c2 != nullptr) {
                if (gpu_recv) ab = m5x_xc_gate_gpu_w2(c2, e2, wire2);
                else ab = m5x_xc_gate_single(c2, e2);
            }
            if (rel != nullptr && T > 1) {
                m5x_xc_st_rel_gpu(rel, ab ? (e1 | 0x8000000000000000ull) : e1);
            }
        } else {
            unsigned long long rv;
            do { rv = m5x_xc_ld_gpu(rel); } while ((rv & 0x7fffffffffffffffull) < e1);
            ab = (int)(rv >> 63);
            if (!ab) asm volatile("fence.acquire.sys;" ::: "memory");
        }
        s_ab = ab;
    }
    if (tid < world) {
        s_p1[tid] = (tid == rk) ? nullptr : (c1->recv_ring + (size_t)(e1 & (TP_RING_SLOTS - 1)) * c1->slot_stride);
        if (c2) s_p2[tid] = (tid == rk) ? nullptr : (c2->recv_ring + (size_t)(e2 & (TP_RING_SLOTS - 1)) * c2->slot_stride);
    }
    __syncthreads();
    if (s_ab) return;

    const int h8 = kH >> 3;
    const int idx8 = t * h8 + tid;
    const int ha8 = ha >> 3;
    const bool use2 = (c2 != nullptr) && (idx8 >= ha8);
    const int oi8 = use2 ? (idx8 - ha8) : idx8;
    auto load_val8 = [&](int p) -> uint4 {
        if (p == rk) {
            return reinterpret_cast<const uint4*>(local)[idx8];
        }
        const unsigned char* base = use2 ? s_p2[p] : s_p1[p];
        const uint2* p2 = reinterpret_cast<const uint2*>(base) + (size_t)oi8 * 2;
        const uint2 lo = m5x_xc_ldcv2_u32(p2);
        const uint2 hi = m5x_xc_ldcv2_u32(p2 + 1);
        uint4 u;
        u.x = lo.x; u.y = lo.y; u.z = hi.x; u.w = hi.y;
        return u;
    };
    const uint4 v0 = load_val8(0);
    const uint4 v1 = load_val8(1);
    const uint2 m_lo = m5x_f4_to_b16x4(m5x_add_f4(
        m5x_b16x4_to_f4(make_uint2(v0.x, v0.y)), m5x_b16x4_to_f4(make_uint2(v1.x, v1.y))));
    const uint2 m_hi = m5x_f4_to_b16x4(m5x_add_f4(
        m5x_b16x4_to_f4(make_uint2(v0.z, v0.w)), m5x_b16x4_to_f4(make_uint2(v1.z, v1.w))));
    float upd[8];
    {
        const float4 lo = m5x_b16x4_to_f4(m_lo);
        const float4 hi = m5x_b16x4_to_f4(m_hi);
        upd[0] = lo.x; upd[1] = lo.y; upd[2] = lo.z; upd[3] = lo.w;
        upd[4] = hi.x; upd[5] = hi.y; upd[6] = hi.z; upd[7] = hi.w;
    }
    __nv_bfloat16 xn[3][8];
    float wr[3], ret[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        wr[s] = sigmoid_f32(write_logit[s]) * 2.0f;
        ret[s] = fmaf(sigmoid_f32(-retention_logit[s]), -max_forget, 1.0f);
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        __nv_bfloat16* x_ptr = X + (static_cast<long long>(t) * kS + s) * kH + col_base;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(x_ptr);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            xn[s][2 * i] = __float2bfloat16_rn(fmaf(upd[2 * i], wr[s], f.x * ret[s]));
            xn[s][2 * i + 1] = __float2bfloat16_rn(fmaf(upd[2 * i + 1], wr[s], f.y * ret[s]));
        }
        *reinterpret_cast<uint4*>(x_ptr) = *reinterpret_cast<const uint4*>(&xn[s][0]);
    }
    __shared__ float smemA[12];
    __shared__ float smemB[12];
    float mixA[8], mixB[8];
    float sqA = 0.0f, sqB = 0.0f;
    const bool doA = (out_a != nullptr);
    const bool doB = (out_b != nullptr);
    if (doA) {
        float fac[3];
#pragma unroll
        for (int s = 0; s < 3; ++s)
            fac[s] = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(read_logit_a[s])));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s)
                m = fmaf(fac[s], __bfloat162float(xn[s][i]), m);
            const float xv = __bfloat162float(__float2bfloat16_rn(m));
            mixA[i] = xv;
            sqA += xv * xv;
        }
        sqA = warp_sum(sqA);
        if (lane == 0) smemA[warp] = sqA;
    }
    if (doB) {
        float fac[3];
#pragma unroll
        for (int s = 0; s < 3; ++s)
            fac[s] = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(read_logit_b[s])));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s)
                m = fmaf(fac[s], __bfloat162float(xn[s][i]), m);
            const float xv = __bfloat162float(__float2bfloat16_rn(m));
            mixB[i] = xv;
            sqB += xv * xv;
        }
        sqB = warp_sum(sqB);
        if (lane == 0) smemB[warp] = sqB;
    }
    if (doA || doB) __syncthreads();
    if (doA) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) total += smemA[w];
        const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + 1e-5f);
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16_rn(mixA[i] * inv_rms * norm_w_a[col_base + i]);
        *reinterpret_cast<uint4*>(out_a + static_cast<long long>(t) * kH + col_base) =
            *reinterpret_cast<const uint4*>(ob);
    }
    if (doB) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) total += smemB[w];
        const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + 1e-5f);
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16_rn(mixB[i] * inv_rms * norm_w_b[col_base + i]);
        *reinterpret_cast<uint4*>(out_b + static_cast<long long>(t) * kH + col_base) =
            *reinterpret_cast<const uint4*>(ob);
    }
}

extern "C" __global__ __launch_bounds__(384) void m5_wr_read(
    const __nv_bfloat16* __restrict__ X, int T, const float* __restrict__ read_logit,
    const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col_base = tid * 8;
    float mix[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        const __nv_bfloat16* x_ptr = X + (static_cast<long long>(t) * kS + s) * kH + col_base;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(x_ptr);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
        const float fac = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(read_logit[s])));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            mix[2 * i] = fmaf(fac, f.x, mix[2 * i]);
            mix[2 * i + 1] = fmaf(fac, f.y, mix[2 * i + 1]);
        }
    }
    float x[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = __bfloat162float(__float2bfloat16_rn(mix[i]));
        sq += x[i] * x[i];
    }
    __shared__ float smem[12];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 12; ++w) total += smem[w];
    const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + 1e-5f);
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(x[i] * inv_rms * norm_w[col_base + i]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<long long>(t) * kH + col_base) =
        *reinterpret_cast<const uint4*>(ob);
}

// -----------------------------------------------------------------------------
// Generic epilogue: f32 [count] -> bf16 [count]
//   mode 0: store bf16
//   mode 1: clamped squared-ReLU -> bf16
//   mode 2: add to existing bf16 dst
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_epilogue(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, long long count, int mode) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float v = in[idx];
    if (mode == 0) {
        out[idx] = __float2bfloat16_rn(v);
    } else if (mode == 1) {
        out[idx] = __float2bfloat16_rn(clamped_relu2_f32(v, 16.0f));
    } else {
        out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + v);
    }
}

// -----------------------------------------------------------------------------
// RMSNorm over latent dim 768 (96 threads, 8 elems/thread), exact reference rounding
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(96) void m5_latent_rmsnorm(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int T) {
    const long long t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + t * 768 + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[3];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    const float total_sq = smem[0] + smem[1] + smem[2];
    const float inv_rms = rsqrtf(total_sq * (1.0f / 768.0f) + 1e-5f);
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv_rms * norm_w[col + i]);
    *reinterpret_cast<uint4*>(out + t * 768 + col) = *reinterpret_cast<const uint4*>(ob);
}

// -----------------------------------------------------------------------------
// GDP gating
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_gdp_gating(
    const float* __restrict__ decay_beta, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out,
    float* __restrict__ beta_out, int T, int H) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= T * H) return;
    const int t = idx / H;
    const int h = idx % H;
    const float* row = decay_beta + static_cast<long long>(t) * (4 * H);
    const float d = row[h];
    const float sp = softplus_f32(d + dt_bias[h]);
    g_out[idx] = -expf(A_log[h]) * sp;
    const float* b_in = row + H + h * 3;
    float* b_out = beta_out + static_cast<long long>(t) * (3 * H) + h * 3;
#pragma unroll
    for (int u = 0; u < 3; ++u) b_out[u] = sigmoid_f32(b_in[u]);
}

// -----------------------------------------------------------------------------
// GDP causal depthwise conv1d width 4 + SiLU (in-place state buffer [3][16896] bf16)
// -----------------------------------------------------------------------------
// The causal depthwise conv1d width-4 is a plain FIR over the last 4 inputs and
// carries no recurrent state beyond that history, so the time axis is fully
// parallel: tile T with a 64-token block grid and read the 3-token halo from
// qkv_gate (or the carried state for the first 3 tokens of the chunk).
extern "C" __global__ __launch_bounds__(256) void m5_gdp_conv(
    const __nv_bfloat16* __restrict__ qkv_gate, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ state_conv, __nv_bfloat16* __restrict__ conv_out, int T,
    __nv_bfloat16* __restrict__ ckpt, int C, int LD) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    constexpr int TT = 64;
    const int t0 = static_cast<int>(blockIdx.y) * TT;
    if (t0 >= T) return;
    const int t1 = (t0 + TT < T) ? (t0 + TT) : T;
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    auto getx = [&](int tt) -> float {
        if (tt >= 0) {
            return __bfloat162float(qkv_gate[static_cast<long long>(tt) * LD + c]);
        }
        // Initial state layout: state[k] == x_{k-3} (k=0 -> t=-3, k=2 -> t=-1).
        return __bfloat162float(state_conv[(tt + 3) * C + c]);
    };
    float h0 = getx(t0 - 3);
    float h1 = getx(t0 - 2);
    float h2 = getx(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float x = __bfloat162float(qkv_gate[static_cast<long long>(t) * LD + c]);
        const float y = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * x)));
        conv_out[static_cast<long long>(t) * C + c] = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (ckpt) {
            __nv_bfloat16* cp = ckpt + static_cast<long long>(t) * (3 * C);
            cp[0 * C + c] = __float2bfloat16_rn(h0);
            cp[1 * C + c] = __float2bfloat16_rn(h1);
            cp[2 * C + c] = __float2bfloat16_rn(h2);
        }
    }
    if (t1 == T) {
        state_conv[0 * C + c] = __float2bfloat16_rn(h0);
        state_conv[1 * C + c] = __float2bfloat16_rn(h1);
        state_conv[2 * C + c] = __float2bfloat16_rn(h2);
    }
}

// Row-batched GDP causal conv: grid.y selects one independent state chain
// (all rows sharing a slot's gdp_conv state, in original row order), so the
// per-token FIR arithmetic, state transitions and per-row checkpoints match
// m5_gdp_conv(qkv_row, T=1) launched once per row bit-for-bit.
extern "C" __global__ __launch_bounds__(256) void m5_gdp_conv_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_out,
    int gi, int conv_layer_bytes, int C, int LD) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= static_cast<int>(batch->n_groups)) return;
    const unsigned int r0 = batch->group_start[g];
    const unsigned int r1 = batch->group_start[g + 1];
    if (r0 >= r1) return;
    const M5RowDesc* first = &batch->rows[batch->order[r0]];
    __nv_bfloat16* state_conv = reinterpret_cast<__nv_bfloat16*>(
        first->gdp_conv + static_cast<long long>(gi) * conv_layer_bytes);
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    float h0 = __bfloat162float(state_conv[0 * C + c]);
    float h1 = __bfloat162float(state_conv[1 * C + c]);
    float h2 = __bfloat162float(state_conv[2 * C + c]);
    const long long ckpt_layer_bytes = 4LL * conv_layer_bytes;
    for (unsigned int oi = r0; oi < r1; ++oi) {
        const int r = static_cast<int>(batch->order[oi]);
        const M5RowDesc* rd = &batch->rows[r];
        const float x =
            __bfloat162float(qkv_gate[static_cast<long long>(r) * LD + c]);
        const float y = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * x)));
        conv_out[static_cast<long long>(r) * C + c] = __float2bfloat16_rn(silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (rd->ckpt_conv != 0) {
            __nv_bfloat16* cp = reinterpret_cast<__nv_bfloat16*>(
                rd->ckpt_conv + static_cast<long long>(gi) * ckpt_layer_bytes);
            cp[0 * C + c] = __float2bfloat16_rn(h0);
            cp[1 * C + c] = __float2bfloat16_rn(h1);
            cp[2 * C + c] = __float2bfloat16_rn(h2);
        }
    }
    state_conv[0 * C + c] = __float2bfloat16_rn(h0);
    state_conv[1 * C + c] = __float2bfloat16_rn(h1);
    state_conv[2 * C + c] = __float2bfloat16_rn(h2);
}

// -----------------------------------------------------------------------------
// GDP recurrence (3 Householder delta-product updates per token), exact reference math
// -----------------------------------------------------------------------------
namespace gdp {

constexpr int kDKey = 128;
constexpr int kDVal = 64;
constexpr int kNH = 3;
constexpr float kQScale = 0.08838834764831845f;  // 1/sqrt(128)
constexpr float kL2Eps = 1e-6f;

__device__ __forceinline__ int qk_vec_idx(int j) { return j ^ (j >> 3); }

__device__ __forceinline__ void load_norm_vec128_warp(
    const __nv_bfloat16* __restrict__ src, float* s_vec, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    const float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    const float inv = rsqrtf(sq + kL2Eps);
    reinterpret_cast<float4*>(s_vec)[qk_vec_idx(lane)] =
        make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    __syncwarp();
}

// Load one 128-d bf16 vector, L2-normalize it with a warp reduction, and
// store it into svec as 32 float4 chunks in the order
//   chunk p = i*8 + k_lane  <=>  k values [k_lane*16 + i*4, +3]
// (i = original chunk index within the lane's 4, k_lane = original lane/4).
// A reader with (k_lane, i) then reads svec4[i*8 + k_lane]; the 8 k_lanes map
// to disjoint bank quads, so a warp's 4 rows reading the same vector are
// conflict-free broadcasts.
__device__ __forceinline__ void load_norm_perm(
    const __nv_bfloat16* __restrict__ src, float4* __restrict__ svec4, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    const float sq = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    const float inv = rsqrtf(sq + kL2Eps);
    const int slot = (lane & 3) * 8 + (lane >> 2);
    svec4[slot] = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    __syncwarp();
}

}  // namespace gdp

// GDP recurrence: one warp per 8 v-rows of one head (96 warps on TP2).
// Software-pipelined: the four 128-d vectors (q, k0, k1, k2) for token t+1
// are L2-normalized into the alternate shared buffer while token t's
// recurrence runs, and raw q/k plus g/beta/v for t+1 are prefetched a full
// token ahead. Per-token state layout and arithmetic order match the
// original reference kernel bit-for-bit.
extern "C" __global__ __launch_bounds__(32) void m5_gdp_recurrent(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ state_rec,
    __nv_bfloat16* __restrict__ core_out, int T, float* __restrict__ ckpt,
    int H, int C) {
    const int hv = static_cast<int>(blockIdx.x);
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int lane = static_cast<int>(threadIdx.x);
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;
    const int q_dim = H * gdp::kDKey;
    const int k_dim = H * gdp::kNH * gdp::kDKey;

    float S_reg[32];
    const long long head_off = static_cast<long long>(h) * gdp::kDVal * gdp::kDKey +
                               static_cast<long long>(v_row) * gdp::kDKey + k_lane * 32;
    {
        const float4* sp = reinterpret_cast<const float4*>(state_rec + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = sp[i];
            S_reg[i * 4 + 0] = f.x;
            S_reg[i * 4 + 1] = f.y;
            S_reg[i * 4 + 2] = f.z;
            S_reg[i * 4 + 3] = f.w;
        }
    }
    __shared__ alignas(16) float4 s4[2][4][32];

    auto load_raw = [&](int tt, uint2 (&raw)[4]) {
        const __nv_bfloat16* row = conv_out + static_cast<long long>(tt) * C;
        const __nv_bfloat16* q_p = row + h * gdp::kDKey;
        const __nv_bfloat16* k_p = row + q_dim + h * (gdp::kNH * gdp::kDKey);
        raw[3] = *reinterpret_cast<const uint2*>(q_p + lane * 4);
#pragma unroll
        for (int u = 0; u < gdp::kNH; ++u) {
            raw[u] = *reinterpret_cast<const uint2*>(k_p + u * gdp::kDKey + lane * 4);
        }
    };
    auto load_aux = [&](int tt, float& gv, float (&bv)[3], float (&vv)[3]) {
        const __nv_bfloat16* row = conv_out + static_cast<long long>(tt) * C;
        const __nv_bfloat16* v_p = row + q_dim + k_dim + h * (gdp::kNH * gdp::kDVal);
        gv = g[static_cast<long long>(tt) * H + h];
        const float* b3 = beta + static_cast<long long>(tt) * (H * gdp::kNH) + h * gdp::kNH;
#pragma unroll
        for (int u = 0; u < gdp::kNH; ++u) {
            bv[u] = b3[u];
            vv[u] = __bfloat162float(v_p[u * gdp::kDVal + v_row]);
        }
    };
    auto norm_store = [&](const uint2 (&raw)[4], int buf) {
        float fv[4][4];
        float sq[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw[u]);
            const float2 a = __bfloat1622float2(p2[0]);
            const float2 b = __bfloat1622float2(p2[1]);
            fv[u][0] = a.x; fv[u][1] = a.y; fv[u][2] = b.x; fv[u][3] = b.y;
            sq[u] = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int u = 0; u < 4; ++u) sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off);
        }
        const int slot = lane ^ (lane >> 3);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float inv = rsqrtf(sq[u] + gdp::kL2Eps);
            s4[buf][u][slot] =
                make_float4(fv[u][0] * inv, fv[u][1] * inv, fv[u][2] * inv, fv[u][3] * inv);
        }
    };

    if (T <= 0) return;
    uint2 raw_n[4], raw_nn[4];
    float gc, gn, gnn;
    float bc[3], bn[3], bnn[3];
    float vc[3], vn[3], vnn[3];
    load_raw(0, raw_n);
    load_aux(0, gc, bc, vc);
    norm_store(raw_n, 0);
    __syncwarp();
    if (T > 1) { load_raw(1, raw_n); load_aux(1, gn, bn, vn); }

    int cur = 0;
    for (int t = 0; t < T; ++t) {
        const int nxt = cur ^ 1;
        const bool has1 = (t + 1 < T);
        if (t + 2 < T) { load_raw(t + 2, raw_nn); load_aux(t + 2, gnn, bnn, vnn); }
        if (has1) norm_store(raw_n, nxt);

        const float decay = __expf(gc);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;
#pragma unroll
        for (int u = 0; u < gdp::kNH; ++u) {
            float4 kv[8];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = s4[cur][u][gdp::qk_vec_idx(k_lane * 8 + i)];
                dot = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
                dot = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
                dot = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
                dot = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            const float delta = bc[u] * (vc[u] - dot);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
                S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
                S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
                S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
            }
        }
        float out_dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 qv = s4[cur][3][gdp::qk_vec_idx(k_lane * 8 + i)];
            out_dot = fmaf(S_reg[i * 4 + 0], qv.x, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 1], qv.y, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 2], qv.z, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 3], qv.w, out_dot);
        }
        out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
        out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
        if (k_lane == 0) {
            __nv_bfloat16* o_p =
                core_out + static_cast<long long>(t) * (H * gdp::kDVal) + h * gdp::kDVal;
            o_p[v_row] = __float2bfloat16_rn(out_dot * gdp::kQScale);
        }
        if (ckpt) {
            float* cp = ckpt + static_cast<long long>(t) * (H * 64 * 128) + head_off;
            float4* c4 = reinterpret_cast<float4*>(cp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c4[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1],
                                    S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
            }
        }
        __syncwarp();
        gc = gn; gn = gnn;
#pragma unroll
        for (int u = 0; u < 3; ++u) { bc[u] = bn[u]; bn[u] = bnn[u]; vc[u] = vn[u]; vn[u] = vnn[u]; }
#pragma unroll
        for (int u = 0; u < 4; ++u) raw_n[u] = raw_nn[u];
        cur = nxt;
    }
    {
        float4* dp = reinterpret_cast<float4*>(state_rec + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1],
                                S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
        }
    }
}

// Row-batched GDP recurrence: grid.y selects one independent state chain
// (rows sharing a slot's gdp_rec state, in original row order). Each block
// carries S_reg across the chain's rows; per-row math, state update and
// checkpoint snapshot are identical to m5_gdp_recurrent(T=1) per row.
extern "C" __global__ __launch_bounds__(32) void m5_gdp_recurrent_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g,
    const float* __restrict__ beta, __nv_bfloat16* __restrict__ core_out,
    int gi, int rec_layer_bytes, int H, int C) {
    const int hv = static_cast<int>(blockIdx.x);
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int lane = static_cast<int>(threadIdx.x);
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;
    const int q_dim = H * gdp::kDKey;
    const int k_dim = H * gdp::kNH * gdp::kDKey;
    const int gidx = static_cast<int>(blockIdx.y);
    if (gidx >= static_cast<int>(batch->n_groups)) return;
    const unsigned int r0 = batch->group_start[gidx];
    const unsigned int r1 = batch->group_start[gidx + 1];
    if (r0 >= r1) return;
    const M5RowDesc* first = &batch->rows[batch->order[r0]];
    float* state_rec = reinterpret_cast<float*>(
        first->gdp_rec + static_cast<long long>(gi) * rec_layer_bytes);

    const long long head_off = static_cast<long long>(h) * gdp::kDVal * gdp::kDKey +
                               static_cast<long long>(v_row) * gdp::kDKey + k_lane * 32;
    float S_reg[32];
    {
        const float4* sp = reinterpret_cast<const float4*>(state_rec + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = sp[i];
            S_reg[i * 4 + 0] = f.x;
            S_reg[i * 4 + 1] = f.y;
            S_reg[i * 4 + 2] = f.z;
            S_reg[i * 4 + 3] = f.w;
        }
    }
    __shared__ alignas(16) float4 s4[4][32];
    const long long ckpt_layer_bytes = 4LL * rec_layer_bytes;

    for (unsigned int oi = r0; oi < r1; ++oi) {
        const int r = static_cast<int>(batch->order[oi]);
        const M5RowDesc* rd = &batch->rows[r];
        const __nv_bfloat16* row = conv_out + static_cast<long long>(r) * C;
        const __nv_bfloat16* q_p = row + h * gdp::kDKey;
        const __nv_bfloat16* k_p = row + q_dim + h * (gdp::kNH * gdp::kDKey);
        uint2 raw[4];
        raw[3] = *reinterpret_cast<const uint2*>(q_p + lane * 4);
#pragma unroll
        for (int u = 0; u < gdp::kNH; ++u) {
            raw[u] = *reinterpret_cast<const uint2*>(k_p + u * gdp::kDKey + lane * 4);
        }

        float fv[4][4];
        float sq[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw[u]);
            const float2 a = __bfloat1622float2(p2[0]);
            const float2 b = __bfloat1622float2(p2[1]);
            fv[u][0] = a.x; fv[u][1] = a.y; fv[u][2] = b.x; fv[u][3] = b.y;
            sq[u] = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int u = 0; u < 4; ++u) sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off);
        }
        const int slot = lane ^ (lane >> 3);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float inv = rsqrtf(sq[u] + gdp::kL2Eps);
            s4[u][slot] = make_float4(fv[u][0] * inv, fv[u][1] * inv, fv[u][2] * inv, fv[u][3] * inv);
        }
        __syncwarp();

        const __nv_bfloat16* v_p = row + q_dim + k_dim + h * (gdp::kNH * gdp::kDVal);
        const float g_log = g[static_cast<long long>(r) * H + h];
        const float decay = __expf(g_log);
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] *= decay;
        const float* b3 = beta + static_cast<long long>(r) * (H * gdp::kNH) + h * gdp::kNH;
#pragma unroll
        for (int u = 0; u < gdp::kNH; ++u) {
            float4 kv[8];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = s4[u][gdp::qk_vec_idx(k_lane * 8 + i)];
                dot = fmaf(S_reg[i * 4 + 0], kv[i].x, dot);
                dot = fmaf(S_reg[i * 4 + 1], kv[i].y, dot);
                dot = fmaf(S_reg[i * 4 + 2], kv[i].z, dot);
                dot = fmaf(S_reg[i * 4 + 3], kv[i].w, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            const float v_val = __bfloat162float(v_p[u * gdp::kDVal + v_row]);
            const float delta = b3[u] * (v_val - dot);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S_reg[i * 4 + 0] = fmaf(delta, kv[i].x, S_reg[i * 4 + 0]);
                S_reg[i * 4 + 1] = fmaf(delta, kv[i].y, S_reg[i * 4 + 1]);
                S_reg[i * 4 + 2] = fmaf(delta, kv[i].z, S_reg[i * 4 + 2]);
                S_reg[i * 4 + 3] = fmaf(delta, kv[i].w, S_reg[i * 4 + 3]);
            }
        }
        float out_dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 qv = s4[3][gdp::qk_vec_idx(k_lane * 8 + i)];
            out_dot = fmaf(S_reg[i * 4 + 0], qv.x, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 1], qv.y, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 2], qv.z, out_dot);
            out_dot = fmaf(S_reg[i * 4 + 3], qv.w, out_dot);
        }
        out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 1);
        out_dot += __shfl_xor_sync(0xffffffffu, out_dot, 2);
        if (k_lane == 0) {
            __nv_bfloat16* o_p =
                core_out + static_cast<long long>(r) * (H * gdp::kDVal) + h * gdp::kDVal;
            o_p[v_row] = __float2bfloat16_rn(out_dot * gdp::kQScale);
        }
        if (rd->ckpt_rec != 0) {
            float* cp = reinterpret_cast<float*>(
                rd->ckpt_rec + static_cast<long long>(gi) * ckpt_layer_bytes) + head_off;
            float4* c4 = reinterpret_cast<float4*>(cp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c4[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1],
                                    S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
            }
        }
        __syncwarp();
    }
    {
        float4* dp = reinterpret_cast<float4*>(state_rec + head_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dp[i] = make_float4(S_reg[i * 4 + 0], S_reg[i * 4 + 1],
                                S_reg[i * 4 + 2], S_reg[i * 4 + 3]);
        }
    }
}

// -----------------------------------------------------------------------------
// GDP gated output norm (Mamba2 style, group_size 64, silu gate)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_gdp_out_norm(
    const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ o_norm_w, __nv_bfloat16* __restrict__ out, int T,
    int H, int C, int LD) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int th = static_cast<int>(blockIdx.x) * 8 + warp;
    if (th >= T * H) return;
    const long long t = th / H;
    const long long h = th % H;
    const __nv_bfloat16* c_ptr = core + t * (H * 64) + h * 64;
    const __nv_bfloat16* z_ptr = qkv_gate + t * LD + C + h * 64;
    const float* w_ptr = o_norm_w + h * 64;
    __nv_bfloat16* o_ptr = out + t * (H * 64) + h * 64;
    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    const float g0 = __bfloat162float(c_ptr[d0]) * silu_f32(__bfloat162float(z_ptr[d0]));
    const float g1 = __bfloat162float(c_ptr[d1]) * silu_f32(__bfloat162float(z_ptr[d1]));
    const float sq = warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
    o_ptr[d0] = __float2bfloat16_rn(g0 * inv_rms * w_ptr[d0]);
    o_ptr[d1] = __float2bfloat16_rn(g1 * inv_rms * w_ptr[d1]);
}

// Row-batched final hidden scatter (replaces the per-row d2d_copy loop in
// forward_core for packed slot/MTP verify rounds). Grid=(T,1,1), 384 threads,
// each thread copies one 16-byte chunk (8 bf16 = 3072/384 == 8 elements).
extern "C" __global__ __launch_bounds__(384) void m5_hidden_rows_copy(
    const M5RowBatchDesc* __restrict__ batch,
    const __nv_bfloat16* __restrict__ hidden, int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const M5RowDesc* rd = &batch->rows[row];
    if (rd->hidden_dst == 0) return;
    const int off = static_cast<int>(threadIdx.x) * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(hidden + static_cast<long long>(row) * kH + off);
    *reinterpret_cast<uint4*>(rd->hidden_dst + static_cast<long long>(off) * 2) = v;
}

// -----------------------------------------------------------------------------
// DSA LayerNorm(3072, eps 1e-6)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384) void m5_dsa_ln3072(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, __nv_bfloat16* __restrict__ out, int T) {
    const long long t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + t * kH + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sum += f.x + f.y;
    }
    __shared__ float smem_m[12];
    __shared__ float smem_v[12];
    sum = warp_sum(sum);
    if (lane == 0) smem_m[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) tot += smem_m[i];
    const float mean = tot * (1.0f / static_cast<float>(kH));
    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] -= mean;
        var += v[i] * v[i];
    }
    var = warp_sum(var);
    if (lane == 0) smem_v[warp] = var;
    __syncthreads();
    float vtot = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) vtot += smem_v[i];
    const float inv_std = rsqrtf(vtot * (1.0f / static_cast<float>(kH)) + 1e-6f);
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(v[i] * inv_std * w[col + i] + b[col + i]);
    }
    *reinterpret_cast<uint4*>(out + t * kH + col) = *reinterpret_cast<const uint4*>(ob);
}

// -----------------------------------------------------------------------------
// DSA KV append: qkv [T][4608] (Q 4096 | K 256 | V 256) -> fp8 KV cache at pos0+t
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void m5_dsa_kv_append(
    const __nv_bfloat16* __restrict__ qkv, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs,
    int pos0, int T, int QDIM) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int part = warp >> 1;
    const int grp = warp & 1;
    const long long slot = pos0 + t;
    const __nv_bfloat16* row = qkv + static_cast<long long>(t) * (QDIM + 2 * 256);
    const __nv_bfloat16* src = (part == 0 ? row + QDIM : row + QDIM + 256) + grp * 128 + lane * 4;
    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    amax = warp_max(amax);
    const float sc = pow2_scale_from_amax(amax);
    const float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
    uint8_t q4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
        q4[i] = f32_to_e4m3(s);
    }
    uint8_t* dst_codes = (part == 0 ? kc : vc);
    float* dst_scales = (part == 0 ? ks : vs);
    uint32_t packed;
    memcpy(&packed, q4, 4);
    *reinterpret_cast<uint32_t*>(dst_codes + slot * 256 + grp * 128 + lane * 4) = packed;
    if (lane == 0) dst_scales[slot * 2 + grp] = sc;
}

// Row-batched DSA KV append: grid=(T,1,1), one row per block, per-row slot KV
// pointers and position from the descriptor. Arithmetic matches
// m5_dsa_kv_append(qkv_row, pos=row.pos, T=1) bit-for-bit.
extern "C" __global__ __launch_bounds__(128) void m5_dsa_kv_append_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const __nv_bfloat16* __restrict__ qkv, int layer, int T, int QDIM) {
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= T) return;
    const M5RowDesc* rd = &batch->rows[row_idx];
    const int pos0 = static_cast<int>(rd->pos);
    uint8_t* kc = reinterpret_cast<uint8_t*>(rd->kv_kc[layer]);
    uint8_t* vc = reinterpret_cast<uint8_t*>(rd->kv_vc[layer]);
    float* ks = reinterpret_cast<float*>(rd->kv_ks[layer]);
    float* vs = reinterpret_cast<float*>(rd->kv_vs[layer]);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int part = warp >> 1;
    const int grp = warp & 1;
    const long long slot = static_cast<long long>(pos0);
    const __nv_bfloat16* row = qkv + static_cast<long long>(row_idx) * (QDIM + 2 * 256);
    const __nv_bfloat16* src = (part == 0 ? row + QDIM : row + QDIM + 256) + grp * 128 + lane * 4;
    float vals[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __bfloat162float(src[i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    amax = warp_max(amax);
    const float sc = pow2_scale_from_amax(amax);
    const float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
    uint8_t q4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
        q4[i] = f32_to_e4m3(s);
    }
    uint8_t* dst_codes = (part == 0 ? kc : vc);
    float* dst_scales = (part == 0 ? ks : vs);
    uint32_t packed;
    memcpy(&packed, q4, 4);
    *reinterpret_cast<uint32_t*>(dst_codes + slot * 256 + grp * 128 + lane * 4) = packed;
    if (lane == 0) dst_scales[slot * 2 + grp] = sc;
}

// -----------------------------------------------------------------------------
// DSA indexer prepare (160 threads per token: warps 0..3 Q head quant, warp 4 K cache)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(160) void m5_dsa_indexer_prepare(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ kw,
    const float* __restrict__ knw, const float* __restrict__ knb,
    int pos0, int T, uint8_t* __restrict__ kcache, float* __restrict__ kscache,
    uint8_t* __restrict__ qfp8, float* __restrict__ weff) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    int warp = tid >> 5;
    if (q_bf16 == nullptr) warp = 4;
    const float kWeightsScale = 0.04419417382415922f;
    const __nv_bfloat16* kw_row = kw + static_cast<long long>(t) * 132;
    if (warp < 4) {
        const __nv_bfloat16* qh = q_bf16 + static_cast<long long>(t) * 512 + warp * 128 + lane * 4;
        float vals[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[i] = __bfloat162float(qh[i]);
            amax = fmaxf(amax, fabsf(vals[i]));
        }
        amax = warp_max(amax);
        const float q_sc = ue8m0_pow2_scale(amax);
        const float inv = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        uint8_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
            q4[i] = f32_to_e4m3(s);
        }
        uint32_t packed;
        memcpy(&packed, q4, 4);
        if (qfp8 != nullptr) {
            *reinterpret_cast<uint32_t*>(qfp8 + static_cast<long long>(t) * 512 + warp * 128 + lane * 4) = packed;
        }
        if (lane == 0) {
            const float w_raw = __bfloat162float(kw_row[128 + warp]);
            weff[static_cast<long long>(t) * 4 + warp] = w_raw * q_sc * kWeightsScale;
        }
        return;
    }
    // warp 4: K LayerNorm(128, 1e-6) -> bf16 round -> FP8 -> cache
    const __nv_bfloat16* kh = kw_row + lane * 4;
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(kh[i]);
        sum += v[i];
    }
    const float mean = warp_sum(sum) * (1.0f / 128.0f);
    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] -= mean;
        var += v[i] * v[i];
    }
    const float inv_std = rsqrtf(warp_sum(var) * (1.0f / 128.0f) + 1e-6f);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float yn = v[i] * inv_std * knw[d] + knb[d];
        v[i] = __bfloat162float(__float2bfloat16_rn(yn));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_max(amax);
    const float k_sc = ue8m0_pow2_scale(amax);
    const float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
    uint8_t k4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(v[i] * inv, -448.0f), 448.0f);
        k4[i] = f32_to_e4m3(s);
    }
    uint32_t packed;
    memcpy(&packed, k4, 4);
    const long long slot = pos0 + t;
    *reinterpret_cast<uint32_t*>(kcache + slot * 128 + lane * 4) = packed;
    if (lane == 0) kscache[slot] = k_sc;
}

// Row-batched DSA indexer prepare: grid=(T,1,1), 160 threads/block. Sparse rows
// (pos >= 2048) quantize Q heads + K cache; dense rows only update the K cache
// (matching m5_dsa_indexer_prepare(q_bf16=0, T=1) per row).
extern "C" __global__ __launch_bounds__(160) void m5_dsa_indexer_prepare_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const __nv_bfloat16* __restrict__ idx_kw,
    const __nv_bfloat16* __restrict__ idx_q,
    uint8_t* __restrict__ idx_q_fp8, float* __restrict__ idx_weff,
    const float* __restrict__ knw, const float* __restrict__ knb,
    int layer, int T) {
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= T) return;
    const M5RowDesc* rd = &batch->rows[row_idx];
    const int pos0 = static_cast<int>(rd->pos);
    uint8_t* kcache = reinterpret_cast<uint8_t*>(rd->idx_k[layer]);
    float* kscache = reinterpret_cast<float*>(rd->idx_ks[layer]);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    int warp = tid >> 5;
    const bool sparse = (pos0 >= 2048);
    const float kWeightsScale = 0.04419417382415922f;
    const __nv_bfloat16* kw_row = idx_kw + static_cast<long long>(row_idx) * 132;
    if (warp < 4) {
        if (!sparse) return;
        const __nv_bfloat16* q_bf16 = idx_q;
        uint8_t* qfp8 = idx_q_fp8;
        float* weff = idx_weff;
        const __nv_bfloat16* qh =
            q_bf16 + static_cast<long long>(row_idx) * 512 + warp * 128 + lane * 4;
        float vals[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vals[i] = __bfloat162float(qh[i]);
            amax = fmaxf(amax, fabsf(vals[i]));
        }
        amax = warp_max(amax);
        const float q_sc = ue8m0_pow2_scale(amax);
        const float inv = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        uint8_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = fminf(fmaxf(vals[i] * inv, -448.0f), 448.0f);
            q4[i] = f32_to_e4m3(s);
        }
        uint32_t packed;
        memcpy(&packed, q4, 4);
        *reinterpret_cast<uint32_t*>(
            qfp8 + static_cast<long long>(row_idx) * 512 + warp * 128 + lane * 4) = packed;
        if (lane == 0) {
            const float w_raw = __bfloat162float(kw_row[128 + warp]);
            weff[static_cast<long long>(row_idx) * 4 + warp] = w_raw * q_sc * kWeightsScale;
        }
        return;
    }
    // warp 4: K LayerNorm(128, 1e-6) -> bf16 round -> FP8 -> cache
    const __nv_bfloat16* kh = kw_row + lane * 4;
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(kh[i]);
        sum += v[i];
    }
    const float mean = warp_sum(sum) * (1.0f / 128.0f);
    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] -= mean;
        var += v[i] * v[i];
    }
    const float inv_std = rsqrtf(warp_sum(var) * (1.0f / 128.0f) + 1e-6f);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float yn = v[i] * inv_std * knw[d] + knb[d];
        v[i] = __bfloat162float(__float2bfloat16_rn(yn));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_max(amax);
    const float k_sc = ue8m0_pow2_scale(amax);
    const float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
    uint8_t k4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = fminf(fmaxf(v[i] * inv, -448.0f), 448.0f);
        k4[i] = f32_to_e4m3(s);
    }
    uint32_t packed;
    memcpy(&packed, k4, 4);
    const long long slot = static_cast<long long>(pos0);
    *reinterpret_cast<uint32_t*>(kcache + slot * 128 + lane * 4) = packed;
    if (lane == 0) kscache[slot] = k_sc;
}

// -----------------------------------------------------------------------------
// DSA indexer score for one query token t over keys [0, n_keys)
//   score(t,s) = k_scale[s] * sum_h w_eff[t,h] * ReLU(dot(q_fp8[t,h], k_fp8[s]))
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_dsa_indexer_score(
    const uint8_t* __restrict__ qfp8, const float* __restrict__ weff,
    const uint8_t* __restrict__ kcache, const float* __restrict__ kscache,
    float* __restrict__ scores, int t, int n_keys, int stride) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int s = static_cast<int>(blockIdx.x) * 8 + warp;
    if (s >= n_keys) return;
    const int d = lane * 4;
    float score = 0.0f;
    const uint8_t* kp = kcache + static_cast<long long>(s) * 128 + d;
    const float k0 = e4m3_to_f32(kp[0]);
    const float k1 = e4m3_to_f32(kp[1]);
    const float k2 = e4m3_to_f32(kp[2]);
    const float k3 = e4m3_to_f32(kp[3]);
    for (int h = 0; h < 4; ++h) {
        const uint8_t* qp = qfp8 + static_cast<long long>(t) * 512 + h * 128 + d;
        const float q0 = e4m3_to_f32(qp[0]);
        const float q1 = e4m3_to_f32(qp[1]);
        const float q2 = e4m3_to_f32(qp[2]);
        const float q3 = e4m3_to_f32(qp[3]);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) score = fmaf(weff[t * 4 + h], dot, score);
    }
    if (lane == 0) scores[static_cast<long long>(t) * stride + s] = score * kscache[s];
}

// -----------------------------------------------------------------------------
// DSA indexer score + sparse top-k selection (one block per query token).
//
//   For token t in [0, T): pos = pos0 + t, n_keys = pos + 1, k = min(2048, n_keys).
//   Computes score(t,s) bit-identically to m5_dsa_indexer_score for s in [0,n_keys),
//   selects the k largest keys ordered by descending score with ties broken by
//   lower key index (identical to model.rs topk_2048), and writes:
//     selected[t*2048 + 0..k) = selected key indices in ranked order
//     counts[t]               = k
//   Dense rows (pos < 2048, n_keys <= 2048) are zeroed with counts[t] = 0,
//   matching the old host loop (attention ignores selected/counts in dense mode).
//
// Algorithm:
//   * Ordered score bits match Rust topk_2048: +-0 -> +0, negative -> ~bits,
//     non-negative -> bits ^ 0x80000000.
//   * Four 8-bit radix passes (MSB -> LSB) find the k-th largest ordered score
//     (thr) and G = #scores strictly above it; r = k - G tie slots remain.
//     Scores are cached in shared memory for n_keys <= 4096 (one scoring pass).
//     Larger contexts use m5_dsa_indexer_score_range/_rows once into a global
//     ordered-score workspace and m5_dsa_indexer_select_from_scores/_rows read
//     those cached scores (the unscored path here remains for legacy callers).
//   * A tile scan in increasing key-index order keeps every score > thr and the
//     first r scores == thr (block-wide prefix scan), matching the packed-key
//     tie-break ((ord << 32) | (0xFFFFFFFF - idx)).
//   * The k selected entries are packed into 64-bit keys and sorted descending
//     with a shared-memory bitonic sort of 2048 entries (zero padded).
//   * Grid (T,1,1), 512 threads/block (16 warps). Complexity per token:
//     O(n_keys * 4 * 512) score work (1x for n_keys <= 4096) + O(2048 log^2 2048);
//     never O(n_keys * 2048), and no D2H/host sort. Limit: one block per token,
//     so decode with T=1 and very large n_keys uses a single SM.
// -----------------------------------------------------------------------------
namespace {

constexpr int kDsaSelThreads = 512;
constexpr int kDsaSelWarps = kDsaSelThreads / 32;
constexpr int kDsaSelTopK = 2048;
constexpr int kDsaSelScoreCache = 4096;

struct DsaQPack {
    float q[16];
    float w[4];
};

__device__ __forceinline__ uint32_t dsa_order_f32(float s) {
    uint32_t bits = __float_as_uint(s);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Same arithmetic/reduction order as m5_dsa_indexer_score for one key s.
__device__ __forceinline__ float dsa_score_one(
    const uint8_t* __restrict__ kcache, const float* __restrict__ kscache,
    int s, int lane, const DsaQPack& qp) {
    const uint8_t* kp = kcache + static_cast<long long>(s) * 128 + lane * 4;
    const float k0 = e4m3_to_f32(kp[0]);
    const float k1 = e4m3_to_f32(kp[1]);
    const float k2 = e4m3_to_f32(kp[2]);
    const float k3 = e4m3_to_f32(kp[3]);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float q0 = qp.q[h * 4 + 0];
        const float q1 = qp.q[h * 4 + 1];
        const float q2 = qp.q[h * 4 + 2];
        const float q3 = qp.q[h * 4 + 3];
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) score = fmaf(qp.w[h], dot, score);
    }
    return score * kscache[s];
}

// Selection core over cached ordered scores (global workspace): four 8-bit
// radix passes find the k-th largest score (thr), G = #scores strictly above
// it, r = k - G tie slots; a tile scan in increasing key-index order keeps
// every score > thr plus the first r ties; the k packed 64-bit keys are sorted
// descending with a shared-memory bitonic sort. Bit-for-bit the same algorithm,
// tie-break, and output layout as m5_dsa_indexer_select / _rows.
__device__ __forceinline__ void dsa_select_from_scores(
    const uint32_t* __restrict__ scores_row, int n_keys,
    unsigned long long* s_keys, unsigned int* s_hist,
    unsigned int* s_warp_tie, uint32_t* s_prefix_val,
    uint32_t* s_prefix_mask, int* s_above, int* s_need,
    unsigned int* s_high_count, unsigned int* s_tie_taken,
    int* out_row, int* counts_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k = kDsaSelTopK;

    if (tid == 0) {
        *s_prefix_val = 0u;
        *s_prefix_mask = 0u;
        *s_above = 0;
        *s_need = k;
        *s_high_count = 0u;
        *s_tie_taken = 0u;
    }
    __syncthreads();

    // Radix-select the k-th largest ordered score; G keys strictly above, r ties.
    for (int b = 3; b >= 0; --b) {
        for (int i = tid; i < 256; i += kDsaSelThreads) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t pmask = *s_prefix_mask;
        const uint32_t pval = *s_prefix_val & pmask;
        const int shift = b * 8;
        for (int s = tid; s < n_keys; s += kDsaSelThreads) {
            const uint32_t ord = scores_row[s];
            if ((ord & pmask) == pval)
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int need = static_cast<unsigned int>(*s_need);
            unsigned int acc = 0u;
            int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const unsigned int c = s_hist[bin];
                if (acc + c >= need) {
                    chosen = bin;
                    break;
                }
                acc += c;
            }
            *s_above += static_cast<int>(acc);
            *s_need -= static_cast<int>(acc);
            *s_prefix_val |= (static_cast<uint32_t>(chosen) << shift);
            *s_prefix_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = *s_prefix_val;
    const int G = *s_above;
    const int r = *s_need;

    for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) s_keys[i] = 0ULL;
    if (tid == 0) {
        *s_high_count = 0u;
        *s_tie_taken = 0u;
    }
    __syncthreads();

    // Gather: all scores > thr plus the first r ties in key-index order.
    for (int base = 0; base < n_keys; base += kDsaSelThreads) {
        const int idx = base + tid;
        const bool valid = (idx < n_keys);
        uint32_t ord = 0u;
        if (valid) ord = scores_row[idx];
        const bool is_high = valid && (ord > thr);
        const bool is_tie = valid && (ord == thr);
        const unsigned long long packed =
            (static_cast<unsigned long long>(ord) << 32) |
            static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned int>(idx));
        if (is_high) {
            const unsigned int slot = atomicAdd(s_high_count, 1u);
            if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, is_tie);
        const unsigned int rank_in_warp = __popc(mask & (0xFFFFFFFFu >> (31 - lane)));
        if (lane == 0) s_warp_tie[warp] = __popc(mask);
        __syncthreads();
        unsigned int warp_off = 0u;
        unsigned int tile_total = 0u;
#pragma unroll
        for (int w = 0; w < kDsaSelWarps; ++w) {
            const unsigned int c = s_warp_tie[w];
            if (w < warp) warp_off += c;
            tile_total += c;
        }
        const unsigned int prev = *s_tie_taken;
        if (is_tie) {
            const unsigned int rank = prev + warp_off + rank_in_warp;
            if (rank <= static_cast<unsigned int>(r)) {
                const unsigned int slot = static_cast<unsigned int>(G) + rank - 1u;
                if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int nt = prev + tile_total;
            if (nt > static_cast<unsigned int>(r)) nt = static_cast<unsigned int>(r);
            *s_tie_taken = nt;
        }
        __syncthreads();
    }

    // Bitonic sort s_keys[0..2048) descending (unsigned packed keys).
    for (int size = 2; size <= kDsaSelTopK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) {
                if ((i & stride) == 0) {
                    const int p = i | stride;
                    const unsigned long long a = s_keys[i];
                    const unsigned long long b = s_keys[p];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (a < b) : (a > b)) {
                        s_keys[i] = b;
                        s_keys[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k; i += kDsaSelThreads) {
        const unsigned int low = static_cast<unsigned int>(s_keys[i] & 0xFFFFFFFFull);
        out_row[i] = static_cast<int>(0xFFFFFFFFu - low);
    }
    if (tid == 0) *counts_out = k;
}

}  // namespace

extern "C" __global__ __launch_bounds__(512) void m5_dsa_indexer_select(
    const uint8_t* __restrict__ qfp8, const float* __restrict__ weff,
    const uint8_t* __restrict__ kcache, const float* __restrict__ kscache,
    int* __restrict__ selected, int* __restrict__ counts, int pos0, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos0 + t;
    const int n_keys = pos + 1;
    int* row = selected + static_cast<long long>(t) * kDsaSelTopK;
    if (pos < kDsaSelTopK) {
        // Dense token (n_keys <= 2048): zero the selected row and signal
        // counts[t] = 0; m5_dsa_attention then attends all dense keys directly.
        for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) row[i] = 0;
        if (tid == 0) counts[t] = 0;
        return;
    }
    const int k = kDsaSelTopK;
    const bool cached = (n_keys <= kDsaSelScoreCache);

    __shared__ uint32_t s_ord[kDsaSelScoreCache];
    __shared__ unsigned long long s_keys[kDsaSelTopK];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_warp_tie[kDsaSelWarps];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_above;
    __shared__ int s_need;
    __shared__ unsigned int s_high_count;
    __shared__ unsigned int s_tie_taken;

    DsaQPack qp;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint8_t* qrow = qfp8 + static_cast<long long>(t) * 512 + h * 128 + lane * 4;
        qp.q[h * 4 + 0] = e4m3_to_f32(qrow[0]);
        qp.q[h * 4 + 1] = e4m3_to_f32(qrow[1]);
        qp.q[h * 4 + 2] = e4m3_to_f32(qrow[2]);
        qp.q[h * 4 + 3] = e4m3_to_f32(qrow[3]);
        qp.w[h] = weff[static_cast<long long>(t) * 4 + h];
    }

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_above = 0;
        s_need = k;
        s_high_count = 0u;
        s_tie_taken = 0u;
    }
    if (cached) {
        for (int s = warp; s < n_keys; s += kDsaSelWarps) {
            const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
            if (lane == 0) s_ord[s] = dsa_order_f32(sc);
        }
    }
    __syncthreads();

    // Radix-select the k-th largest ordered score; G keys strictly above, r ties.
    for (int b = 3; b >= 0; --b) {
        for (int i = tid; i < 256; i += kDsaSelThreads) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t pmask = s_prefix_mask;
        const uint32_t pval = s_prefix_val & pmask;
        const int shift = b * 8;
        if (cached) {
            for (int s = tid; s < n_keys; s += kDsaSelThreads) {
                const uint32_t ord = s_ord[s];
                if ((ord & pmask) == pval)
                    atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        } else {
            for (int s = warp; s < n_keys; s += kDsaSelWarps) {
                const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
                if (lane == 0) {
                    const uint32_t ord = dsa_order_f32(sc);
                    if ((ord & pmask) == pval)
                        atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int need = static_cast<unsigned int>(s_need);
            unsigned int acc = 0u;
            int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const unsigned int c = s_hist[bin];
                if (acc + c >= need) {
                    chosen = bin;
                    break;
                }
                acc += c;
            }
            s_above += static_cast<int>(acc);
            s_need -= static_cast<int>(acc);
            s_prefix_val |= (static_cast<uint32_t>(chosen) << shift);
            s_prefix_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix_val;
    const int G = s_above;
    const int r = s_need;

    for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) s_keys[i] = 0ULL;
    if (tid == 0) {
        s_high_count = 0u;
        s_tie_taken = 0u;
    }
    __syncthreads();

    // Gather: all scores > thr plus the first r ties in key-index order.
    for (int base = 0; base < n_keys; base += kDsaSelThreads) {
        const int idx = base + tid;
        const bool valid = (idx < n_keys);
        uint32_t ord = 0u;
        if (cached) {
            if (valid) ord = s_ord[idx];
        } else {
#pragma unroll 1
            for (int j = 0; j < 32; ++j) {
                const int s = base + warp * 32 + j;
                if (s < n_keys) {
                    const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
                    if (lane == 0) s_ord[warp * 32 + j] = dsa_order_f32(sc);
                }
            }
            __syncthreads();
            if (valid) ord = s_ord[tid];
        }
        const bool is_high = valid && (ord > thr);
        const bool is_tie = valid && (ord == thr);
        const unsigned long long packed =
            (static_cast<unsigned long long>(ord) << 32) |
            static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned int>(idx));
        if (is_high) {
            const unsigned int slot = atomicAdd(&s_high_count, 1u);
            if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, is_tie);
        const unsigned int rank_in_warp = __popc(mask & (0xFFFFFFFFu >> (31 - lane)));
        if (lane == 0) s_warp_tie[warp] = __popc(mask);
        __syncthreads();
        unsigned int warp_off = 0u;
        unsigned int tile_total = 0u;
#pragma unroll
        for (int w = 0; w < kDsaSelWarps; ++w) {
            const unsigned int c = s_warp_tie[w];
            if (w < warp) warp_off += c;
            tile_total += c;
        }
        const unsigned int prev = s_tie_taken;
        if (is_tie) {
            const unsigned int rank = prev + warp_off + rank_in_warp;
            if (rank <= static_cast<unsigned int>(r)) {
                const unsigned int slot = static_cast<unsigned int>(G) + rank - 1u;
                if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int nt = prev + tile_total;
            if (nt > static_cast<unsigned int>(r)) nt = static_cast<unsigned int>(r);
            s_tie_taken = nt;
        }
        __syncthreads();
    }

    // Bitonic sort s_keys[0..2048) descending (unsigned packed keys).
    for (int size = 2; size <= kDsaSelTopK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) {
                if ((i & stride) == 0) {
                    const int p = i | stride;
                    const unsigned long long a = s_keys[i];
                    const unsigned long long b = s_keys[p];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (a < b) : (a > b)) {
                        s_keys[i] = b;
                        s_keys[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int* out_row = selected + static_cast<long long>(t) * kDsaSelTopK;
    for (int i = tid; i < k; i += kDsaSelThreads) {
        const unsigned int low = static_cast<unsigned int>(s_keys[i] & 0xFFFFFFFFull);
        out_row[i] = static_cast<int>(0xFFFFFFFFu - low);
    }
    if (tid == 0) counts[t] = k;
}

// Row-batched DSA indexer score + sparse top-2048 select: grid=(T,1,1), one
// block per row, per-row slot indexer cache pointers and position from the
// descriptor. Dense rows (pos < 2048) return untouched, matching run_dsa_batch
// which only issues select for sparse rows. Sparse rows execute the identical
// score/radix/gather/bitonic-sort path as m5_dsa_indexer_select bit-for-bit.
extern "C" __global__ __launch_bounds__(512) void m5_dsa_indexer_select_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const uint8_t* __restrict__ qfp8_base, const float* __restrict__ weff_base,
    int* __restrict__ selected, int* __restrict__ counts, int layer, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const M5RowDesc* rd = &batch->rows[t];
    const int pos = static_cast<int>(rd->pos);
    if (pos < kDsaSelTopK) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_keys = pos + 1;
    const uint8_t* qfp8 = qfp8_base + static_cast<long long>(t) * 512;
    const float* weff = weff_base + static_cast<long long>(t) * 4;
    const uint8_t* kcache = reinterpret_cast<const uint8_t*>(rd->idx_k[layer]);
    const float* kscache = reinterpret_cast<const float*>(rd->idx_ks[layer]);
    const int k = kDsaSelTopK;
    const bool cached = (n_keys <= kDsaSelScoreCache);

    __shared__ uint32_t s_ord[kDsaSelScoreCache];
    __shared__ unsigned long long s_keys[kDsaSelTopK];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_warp_tie[kDsaSelWarps];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_above;
    __shared__ int s_need;
    __shared__ unsigned int s_high_count;
    __shared__ unsigned int s_tie_taken;

    DsaQPack qp;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint8_t* qrow = qfp8 + h * 128 + lane * 4;
        qp.q[h * 4 + 0] = e4m3_to_f32(qrow[0]);
        qp.q[h * 4 + 1] = e4m3_to_f32(qrow[1]);
        qp.q[h * 4 + 2] = e4m3_to_f32(qrow[2]);
        qp.q[h * 4 + 3] = e4m3_to_f32(qrow[3]);
        qp.w[h] = weff[h];
    }

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_above = 0;
        s_need = k;
        s_high_count = 0u;
        s_tie_taken = 0u;
    }
    if (cached) {
        for (int s = warp; s < n_keys; s += kDsaSelWarps) {
            const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
            if (lane == 0) s_ord[s] = dsa_order_f32(sc);
        }
    }
    __syncthreads();

    // Radix-select the k-th largest ordered score; G keys strictly above, r ties.
    for (int b = 3; b >= 0; --b) {
        for (int i = tid; i < 256; i += kDsaSelThreads) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t pmask = s_prefix_mask;
        const uint32_t pval = s_prefix_val & pmask;
        const int shift = b * 8;
        if (cached) {
            for (int s = tid; s < n_keys; s += kDsaSelThreads) {
                const uint32_t ord = s_ord[s];
                if ((ord & pmask) == pval)
                    atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        } else {
            for (int s = warp; s < n_keys; s += kDsaSelWarps) {
                const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
                if (lane == 0) {
                    const uint32_t ord = dsa_order_f32(sc);
                    if ((ord & pmask) == pval)
                        atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int need = static_cast<unsigned int>(s_need);
            unsigned int acc = 0u;
            int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const unsigned int c = s_hist[bin];
                if (acc + c >= need) {
                    chosen = bin;
                    break;
                }
                acc += c;
            }
            s_above += static_cast<int>(acc);
            s_need -= static_cast<int>(acc);
            s_prefix_val |= (static_cast<uint32_t>(chosen) << shift);
            s_prefix_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix_val;
    const int G = s_above;
    const int r = s_need;

    for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) s_keys[i] = 0ULL;
    if (tid == 0) {
        s_high_count = 0u;
        s_tie_taken = 0u;
    }
    __syncthreads();

    // Gather: all scores > thr plus the first r ties in key-index order.
    for (int base = 0; base < n_keys; base += kDsaSelThreads) {
        const int idx = base + tid;
        const bool valid = (idx < n_keys);
        uint32_t ord = 0u;
        if (cached) {
            if (valid) ord = s_ord[idx];
        } else {
#pragma unroll 1
            for (int j = 0; j < 32; ++j) {
                const int s = base + warp * 32 + j;
                if (s < n_keys) {
                    const float sc = dsa_score_one(kcache, kscache, s, lane, qp);
                    if (lane == 0) s_ord[warp * 32 + j] = dsa_order_f32(sc);
                }
            }
            __syncthreads();
            if (valid) ord = s_ord[tid];
        }
        const bool is_high = valid && (ord > thr);
        const bool is_tie = valid && (ord == thr);
        const unsigned long long packed =
            (static_cast<unsigned long long>(ord) << 32) |
            static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned int>(idx));
        if (is_high) {
            const unsigned int slot = atomicAdd(&s_high_count, 1u);
            if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, is_tie);
        const unsigned int rank_in_warp = __popc(mask & (0xFFFFFFFFu >> (31 - lane)));
        if (lane == 0) s_warp_tie[warp] = __popc(mask);
        __syncthreads();
        unsigned int warp_off = 0u;
        unsigned int tile_total = 0u;
#pragma unroll
        for (int w = 0; w < kDsaSelWarps; ++w) {
            const unsigned int c = s_warp_tie[w];
            if (w < warp) warp_off += c;
            tile_total += c;
        }
        const unsigned int prev = s_tie_taken;
        if (is_tie) {
            const unsigned int rank = prev + warp_off + rank_in_warp;
            if (rank <= static_cast<unsigned int>(r)) {
                const unsigned int slot = static_cast<unsigned int>(G) + rank - 1u;
                if (slot < static_cast<unsigned int>(k)) s_keys[slot] = packed;
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int nt = prev + tile_total;
            if (nt > static_cast<unsigned int>(r)) nt = static_cast<unsigned int>(r);
            s_tie_taken = nt;
        }
        __syncthreads();
    }

    // Bitonic sort s_keys[0..2048) descending (unsigned packed keys).
    for (int size = 2; size <= kDsaSelTopK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) {
                if ((i & stride) == 0) {
                    const int p = i | stride;
                    const unsigned long long a = s_keys[i];
                    const unsigned long long b = s_keys[p];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (a < b) : (a > b)) {
                        s_keys[i] = b;
                        s_keys[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int* out_row = selected + static_cast<long long>(t) * kDsaSelTopK;
    for (int i = tid; i < k; i += kDsaSelThreads) {
        const unsigned int low = static_cast<unsigned int>(s_keys[i] & 0xFFFFFFFFull);
        out_row[i] = static_cast<int>(0xFFFFFFFFu - low);
    }
    if (tid == 0) counts[t] = k;
}

// -----------------------------------------------------------------------------
// Long-context DSA indexer score caching (tiled, exact).
//
// Computes ordered scores once into a global workspace (uint32 [row][stride])
// so selection never rescores keys. Both kernels share one K/value pass across
// up to four rows of the same slot group (MTP verify rows), use hardware
// E4M3 -> F32 conversion and the 4-key warp reduction, and reproduce
// m5_dsa_indexer_score bit-for-bit.
//   Grid: (ceil(max_keys / 64), rows_or_groups), block 256 (8 warps).
//   Each block scores a 64-key tile: warp w handles keys w*8 .. w*8+7 in two
//   groups of four; rows share the loaded K tile and q lives in shared memory.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_dsa_indexer_score_range(
    const uint8_t* __restrict__ qfp8, const float* __restrict__ weff,
    const uint8_t* __restrict__ kcache, const float* __restrict__ kscache,
    uint32_t* __restrict__ scores, int pos0, int T, int stride) {
    const int row_base = static_cast<int>(blockIdx.y) * 4;
    if (row_base >= T) return;
    const int tile_rows = min(4, T - row_base);
    int sel_rows[4];
    int R = 0;
    int max_n = 0;
    for (int r = 0; r < tile_rows; ++r) {
        const int pos = pos0 + row_base + r;
        if (pos >= kDsaSelTopK) {
            sel_rows[R++] = r;
            if (pos + 1 > max_n) max_n = pos + 1;
        }
    }
    if (R == 0) return;  // all-dense tile: selects zero those rows
    const int key_base = static_cast<int>(blockIdx.x) * 64;
    if (key_base >= max_n) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float4 s_q[4][4][32];
    __shared__ float s_w[4][4];
    for (int i = tid; i < R * 4 * 32; i += 256) {
        const int ri = i / 128;
        const int h = (i / 32) & 3;
        const int l = i & 31;
        const int row = row_base + sel_rows[ri];
        const uint8_t* qp = qfp8 + static_cast<long long>(row) * 512 + h * 128 + l * 4;
        s_q[ri][h][l] = m5_fast_e4m3x4(*reinterpret_cast<const uint32_t*>(qp));
    }
    if (tid < R * 4) {
        const int ri = tid / 4;
        const int h = tid & 3;
        s_w[ri][h] = weff[static_cast<long long>(row_base + sel_rows[ri]) * 4 + h];
    }
    __syncthreads();
    const int kbase = key_base + warp * 8;
    if (kbase >= max_n) return;
    const int j_grp = lane >> 3;
    const bool writer = ((lane & 7) == 0);
    float4 k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int key = kbase + j;
        uint32_t bits = 0u;
        if (key < max_n) {
            bits = *reinterpret_cast<const uint32_t*>(kcache + static_cast<long long>(key) * 128 + lane * 4);
        }
        k[j] = m5_fast_e4m3x4(bits);
    }
    const int key0 = kbase + j_grp;
    const int key1 = key0 + 4;
    const bool v0 = key0 < max_n;
    const bool v1 = key1 < max_n;
    const float ks0 = v0 ? kscache[key0] : 0.0f;
    const float ks1 = v1 ? kscache[key1] : 0.0f;
    for (int ri = 0; ri < R; ++ri) {
        const int row = row_base + sel_rows[ri];
        const int n_r = pos0 + row + 1;
        float sc0 = 0.0f;
        float sc1 = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q = s_q[ri][h][lane];
            const float wa = s_w[ri][h];
            const float d0 = m5_warp_sum4_exact(
                m5_dot4(q, k[0]), m5_dot4(q, k[1]), m5_dot4(q, k[2]), m5_dot4(q, k[3]), lane);
            if (d0 > 0.0f) sc0 = fmaf(wa, d0, sc0);
            const float d1 = m5_warp_sum4_exact(
                m5_dot4(q, k[4]), m5_dot4(q, k[5]), m5_dot4(q, k[6]), m5_dot4(q, k[7]), lane);
            if (d1 > 0.0f) sc1 = fmaf(wa, d1, sc1);
        }
        if (writer) {
            if (v0 && key0 < n_r) {
                scores[static_cast<long long>(row) * stride + key0] = dsa_order_f32(sc0 * ks0);
            }
            if (v1 && key1 < n_r) {
                scores[static_cast<long long>(row) * stride + key1] = dsa_order_f32(sc1 * ks1);
            }
        }
    }
}


// -----------------------------------------------------------------------------
// Tensor-core DSA indexer scores: 16 query rows x 64 keys per CTA (8 warps,
// one m16n8k32 e4m3 tile of 8 keys per warp). Four indexer heads are four
// separate 128-d FP8 MMA accumulators, combined in the epilogue with the same
// per-head ReLU-then-weight formula and key-scale multiply as the scalar
// score kernel. Same FP8 q/k inputs and FP32 accumulation; only the summation
// order differs (tensor-core 32-wide k steps vs warp-shuffle scalar dots).
// Grid: x = ceil(max_n / 64), y = ceil(T / 16); block 256.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void m5_mma_fp8_e4m3_k32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_indexer_score_range_tc(
    const uint8_t* __restrict__ qfp8, const float* __restrict__ weff,
    const uint8_t* __restrict__ kcache, const float* __restrict__ kscache,
    uint32_t* __restrict__ scores, int pos0, int T, int stride) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int nrows = min(16, T - row_base);
    const int max_n = pos0 + T;
    constexpr int kQStride = 528;  // 512 B + 16 pad: row stride 132 words => conflict-free 4B reads
    __shared__ __align__(16) uint8_t sQ[16 * kQStride];
    __shared__ float sW[16 * 4];
    for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < nrows) {
            v = *reinterpret_cast<const uint4*>(
                qfp8 + static_cast<long long>(row_base + r) * 512 + c * 16);
        }
        *reinterpret_cast<uint4*>(sQ + r * kQStride + c * 16) = v;
    }
    if (tid < 64) {
        const int r = tid >> 2;
        const int h = tid & 3;
        sW[tid] = (r < nrows)
            ? weff[static_cast<long long>(row_base + r) * 4 + h]
            : 0.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int key_tile = static_cast<int>(blockIdx.x) * 64 + warp * 8;
    if (key_tile >= max_n) return;

    const int bkey = key_tile + g;
    uint32_t b[4][2];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (bkey < max_n) {
            const uint8_t* kp = kcache + static_cast<long long>(bkey) * 128 + kk * 32;
            b[kk][0] = *reinterpret_cast<const uint32_t*>(kp + 4 * t);
            b[kk][1] = *reinterpret_cast<const uint32_t*>(kp + 16 + 4 * t);
        } else {
            b[kk][0] = 0u;
            b[kk][1] = 0u;
        }
    }

    const int rlo = g;
    const int rhi = g + 8;
    float acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int hb = h * 128;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int off = hb + kk * 32;
            const uint32_t a0 =
                *reinterpret_cast<const uint32_t*>(sQ + rlo * kQStride + off + 4 * t);
            const uint32_t a1 =
                *reinterpret_cast<const uint32_t*>(sQ + rhi * kQStride + off + 4 * t);
            const uint32_t a2 =
                *reinterpret_cast<const uint32_t*>(sQ + rlo * kQStride + off + 16 + 4 * t);
            const uint32_t a3 =
                *reinterpret_cast<const uint32_t*>(sQ + rhi * kQStride + off + 16 + 4 * t);
            m5_mma_fp8_e4m3_k32(acc[h], a0, a1, a2, a3, b[kk][0], b[kk][1]);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = g + ((i >= 2) ? 8 : 0);
        const int lrow = row_base + m;
        const int keyc = key_tile + 2 * t + (i & 1);
        if (lrow < T && keyc < max_n) {
            const int pos = pos0 + lrow;
            if (pos >= kDsaSelTopK && keyc < pos + 1) {
                float sc = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float d = acc[h][i];
                    if (d > 0.0f) sc = fmaf(sW[m * 4 + h], d, sc);
                }
                const float ks = kscache[keyc];
                scores[static_cast<long long>(lrow) * stride + keyc] =
                    dsa_order_f32(sc * ks);
            }
        }
    }
}

// Row-batched tiled score kernel for packed slot/MTP rows. Rows are grouped by
// slot via the descriptor's order/group_start (rows in one group share the
// indexer cache and are scored in one K pass). When n_groups == 0 each row is
// its own group (descriptor rows carry independent caches).
extern "C" __global__ __launch_bounds__(256) void m5_dsa_indexer_score_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const uint8_t* __restrict__ qfp8_base, const float* __restrict__ weff_base,
    uint32_t* __restrict__ scores, int layer, int T, int stride) {
    const int n_groups = static_cast<int>(batch->n_groups);
    int gs, ge;
    if (n_groups > 0) {
        const int g = static_cast<int>(blockIdx.y);
        if (g >= n_groups) return;
        gs = static_cast<int>(batch->group_start[g]);
        ge = static_cast<int>(batch->group_start[g + 1]);
    } else {
        if (static_cast<int>(blockIdx.y) >= T) return;
        gs = static_cast<int>(blockIdx.y);
        ge = gs + 1;
    }
    const int key_base = static_cast<int>(blockIdx.x) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j_grp = lane >> 3;
    const bool writer = ((lane & 7) == 0);
    __shared__ float4 s_q[4][4][32];
    __shared__ float s_w[4][4];
    __shared__ int s_rows[4];
    for (int slab = gs; slab < ge; slab += 4) {
        const int slab_end = min(ge, slab + 4);
        int R = 0;
        int max_n = 0;
        for (int i = slab; i < slab_end; ++i) {
            const int ri = (n_groups > 0) ? static_cast<int>(batch->order[i]) : i;
            const int pos = static_cast<int>(batch->rows[ri].pos);
            if (pos < kDsaSelTopK) continue;  // dense row: select leaves it untouched
            if (tid == 0) s_rows[R] = ri;
            ++R;
            if (pos + 1 > max_n) max_n = pos + 1;
        }
        __syncthreads();
        if (R == 0 || key_base >= max_n) {
            __syncthreads();
            continue;
        }
        const int r0 = s_rows[0];
        const uint8_t* kcache = reinterpret_cast<const uint8_t*>(batch->rows[r0].idx_k[layer]);
        const float* kscache = reinterpret_cast<const float*>(batch->rows[r0].idx_ks[layer]);
        for (int i = tid; i < R * 4 * 32; i += 256) {
            const int ri = i / 128;
            const int h = (i / 32) & 3;
            const int l = i & 31;
            const int row = s_rows[ri];
            const uint8_t* qp = qfp8_base + static_cast<long long>(row) * 512 + h * 128 + l * 4;
            s_q[ri][h][l] = m5_fast_e4m3x4(*reinterpret_cast<const uint32_t*>(qp));
        }
        if (tid < R * 4) {
            const int ri = tid / 4;
            const int h = tid & 3;
            s_w[ri][h] = weff_base[static_cast<long long>(s_rows[ri]) * 4 + h];
        }
        __syncthreads();
        const int kbase = key_base + warp * 8;
        float4 k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = kbase + j;
            uint32_t bits = 0u;
            if (key < max_n) {
                bits = *reinterpret_cast<const uint32_t*>(kcache + static_cast<long long>(key) * 128 + lane * 4);
            }
            k[j] = m5_fast_e4m3x4(bits);
        }
        const int key0 = kbase + j_grp;
        const int key1 = key0 + 4;
        const bool v0 = key0 < max_n;
        const bool v1 = key1 < max_n;
        const float ks0 = v0 ? kscache[key0] : 0.0f;
        const float ks1 = v1 ? kscache[key1] : 0.0f;
        for (int ri = 0; ri < R; ++ri) {
            const int row = s_rows[ri];
            const int n_r = static_cast<int>(batch->rows[row].pos) + 1;
            float sc0 = 0.0f;
            float sc1 = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 q = s_q[ri][h][lane];
                const float wa = s_w[ri][h];
                const float d0 = m5_warp_sum4_exact(
                    m5_dot4(q, k[0]), m5_dot4(q, k[1]), m5_dot4(q, k[2]), m5_dot4(q, k[3]), lane);
                if (d0 > 0.0f) sc0 = fmaf(wa, d0, sc0);
                const float d1 = m5_warp_sum4_exact(
                    m5_dot4(q, k[4]), m5_dot4(q, k[5]), m5_dot4(q, k[6]), m5_dot4(q, k[7]), lane);
                if (d1 > 0.0f) sc1 = fmaf(wa, d1, sc1);
            }
            if (writer) {
                if (v0 && key0 < n_r) {
                    scores[static_cast<long long>(row) * stride + key0] = dsa_order_f32(sc0 * ks0);
                }
                if (v1 && key1 < n_r) {
                    scores[static_cast<long long>(row) * stride + key1] = dsa_order_f32(sc1 * ks1);
                }
            }
        }
        __syncthreads();
    }
}

// Sparse top-2048 selection from ordered scores cached once in the global
// workspace (m5_dsa_indexer_score_range). Identical radix/gather/bitonic-sort
// algorithm and output layout as m5_dsa_indexer_select; dense rows (pos < 2048)
// are zeroed with counts[t] = 0 exactly like that kernel.
extern "C" __global__ __launch_bounds__(512) void m5_dsa_indexer_select_from_scores(
    const uint32_t* __restrict__ scores, int* __restrict__ selected,
    int* __restrict__ counts, int pos0, int T, int stride) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int tid = static_cast<int>(threadIdx.x);
    int* row = selected + static_cast<long long>(t) * kDsaSelTopK;
    if (pos < kDsaSelTopK) {
        for (int i = tid; i < kDsaSelTopK; i += kDsaSelThreads) row[i] = 0;
        if (tid == 0) counts[t] = 0;
        return;
    }
    __shared__ unsigned long long s_keys[kDsaSelTopK];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_warp_tie[kDsaSelWarps];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_above;
    __shared__ int s_need;
    __shared__ unsigned int s_high_count;
    __shared__ unsigned int s_tie_taken;
    dsa_select_from_scores(
        scores + static_cast<long long>(t) * stride, pos + 1,
        s_keys, s_hist, s_warp_tie, &s_prefix_val, &s_prefix_mask,
        &s_above, &s_need, &s_high_count, &s_tie_taken, row, counts + t);
}

// Row-batched selection from cached global ordered scores
// (m5_dsa_indexer_score_rows). Dense rows (pos < 2048) return untouched,
// matching m5_dsa_indexer_select_rows.
extern "C" __global__ __launch_bounds__(512) void m5_dsa_indexer_select_rows_from_scores(
    const M5RowBatchDesc* __restrict__ batch,
    const uint32_t* __restrict__ scores, int* __restrict__ selected,
    int* __restrict__ counts, int T, int stride) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const M5RowDesc* rd = &batch->rows[t];
    const int pos = static_cast<int>(rd->pos);
    if (pos < kDsaSelTopK) return;
    int* row = selected + static_cast<long long>(t) * kDsaSelTopK;
    __shared__ unsigned long long s_keys[kDsaSelTopK];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_warp_tie[kDsaSelWarps];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_above;
    __shared__ int s_need;
    __shared__ unsigned int s_high_count;
    __shared__ unsigned int s_tie_taken;
    dsa_select_from_scores(
        scores + static_cast<long long>(t) * stride, pos + 1,
        s_keys, s_hist, s_warp_tie, &s_prefix_val, &s_prefix_mask,
        &s_above, &s_need, &s_high_count, &s_tie_taken, row, counts + t);
}

// -----------------------------------------------------------------------------
// Multi-block parallel top-2048 selection from cached ordered scores (long
// context). Same exact result as m5_dsa_indexer_select_rows_from_scores /
// _from_scores: 3 radix passes (11/11/10 bits) find the k-th ordered score,
// gather emits all strictly-greater keys plus the first r ties in key-index
// order, and a shared-memory bitonic sort orders packed (ord, ~idx) keys.
// Works over either a row-batch descriptor (batch != null) or contiguous rows
// whose positions are pos_base + row (batch == null).
// -----------------------------------------------------------------------------
struct M5SelState {
    uint32_t pval;
    uint32_t pmask;
    int above;
    int need;
    int gt_count;
    uint32_t pad;
};

constexpr int kM5SelMaxChunks = 64;

__device__ __forceinline__ int m5_sel_row_pos(
    const M5RowBatchDesc* batch, int pos_base, int row) {
    return batch ? static_cast<int>(batch->rows[row].pos) : (pos_base + row);
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_init(
    uint32_t* __restrict__ hist, M5SelState* __restrict__ st, int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < 2048; i += 256) hist[row * 2048 + i] = 0u;
    if (tid == 0) {
        st[row].pval = 0u;
        st[row].pmask = 0u;
        st[row].above = 0;
        st[row].need = kDsaSelTopK;
        st[row].gt_count = 0;
        st[row].pad = 0u;
    }
}

template <int BINS, int SHIFT>
__device__ __forceinline__ void m5_sel_hist_body(
    const M5RowBatchDesc* __restrict__ batch,
    const uint32_t* __restrict__ scores, int stride, int pos_base, int T, int chunks,
    const M5SelState* __restrict__ st, uint32_t* __restrict__ ghist) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    if (pos < 2048) return;
    const int n = pos + 1;
    const int chunk = static_cast<int>(blockIdx.x);
    if (chunk >= chunks || chunk >= kM5SelMaxChunks) return;
    const int per = (n + chunks - 1) / chunks;
    const int begin = chunk * per;
    int end = begin + per;
    if (end > n) end = n;
    if (begin >= end) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const uint32_t pval = st[row].pval;
    const uint32_t pmask = st[row].pmask;
    __shared__ uint32_t sh[BINS];
    for (int i = tid; i < BINS; i += 256) sh[i] = 0u;
    __syncthreads();
    const uint32_t* rp = scores + static_cast<long long>(row) * stride;
    for (int base = begin; base < end; base += 256) {
        const int i = base + tid;
        int digit = -1;
        if (i < end) {
            const uint32_t ord = rp[i];
            if ((ord & pmask) == pval) digit = static_cast<int>((ord >> SHIFT) & (BINS - 1));
        }
        const unsigned peers = __match_any_sync(0xffffffffu, digit);
        if (digit >= 0 && lane == __ffs(peers) - 1) {
            atomicAdd(&sh[digit], __popc(peers));
        }
    }
    __syncthreads();
    for (int i = tid; i < BINS; i += 256) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&ghist[row * 2048 + i], c);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_hist_hi(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, int chunks, const M5SelState* __restrict__ st,
    uint32_t* __restrict__ ghist) {
    m5_sel_hist_body<2048, 21>(batch, scores, stride, pos_base, T, chunks, st, ghist);
}
extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_hist_mid(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, int chunks, const M5SelState* __restrict__ st,
    uint32_t* __restrict__ ghist) {
    m5_sel_hist_body<2048, 10>(batch, scores, stride, pos_base, T, chunks, st, ghist);
}
extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_hist_lo(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, int chunks, const M5SelState* __restrict__ st,
    uint32_t* __restrict__ ghist) {
    m5_sel_hist_body<1024, 0>(batch, scores, stride, pos_base, T, chunks, st, ghist);
}

template <int BINS, int SHIFT, int DIGIT_BITS>
__device__ __forceinline__ void m5_sel_choose_body(
    const M5RowBatchDesc* __restrict__ batch, uint32_t* __restrict__ hist,
    M5SelState* __restrict__ st, int pos_base, int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    if (pos < 2048) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* h = hist + row * 2048;
    __shared__ uint32_t sh[2048];
    for (int i = tid; i < 2048; i += 256) {
        const uint32_t v = (i < BINS) ? h[i] : 0u;
        sh[i] = v;
        h[i] = 0u;
    }
    __syncthreads();
    constexpr int width = BINS / 256;
    const int first = BINS - 1 - tid * width;
    int count = 0;
#pragma unroll
    for (int j = 0; j < width; ++j) count += static_cast<int>(sh[first - j]);
    int inc = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int p = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += p;
    }
    __shared__ int warp_tot[8];
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    int prior = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) prior += warp_tot[w];
    }
    const int excl = prior + inc - count;
    const int need = st[row].need;
    __shared__ int picked_bin, picked_above, picked_need;
    if (tid == 0) {
        picked_bin = 0;
        picked_above = 0;
        picked_need = need;
    }
    __syncthreads();
    if (excl < need && need <= excl + count) {
        int rem = need - excl;
        int acc = 0;
        int bin = first;
        for (int j = 0; j < width; ++j) {
            const int b = first - j;
            if (acc + static_cast<int>(sh[b]) >= rem) {
                bin = b;
                break;
            }
            acc += static_cast<int>(sh[b]);
        }
        picked_bin = bin;
        picked_above = excl + acc;
        picked_need = need - picked_above;
    }
    __syncthreads();
    if (tid == 0) {
        st[row].above += picked_above;
        st[row].need = picked_need;
        st[row].pval |= (static_cast<uint32_t>(picked_bin) << SHIFT);
        st[row].pmask |= (((1u << DIGIT_BITS) - 1u) << SHIFT);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_choose_hi(
    const M5RowBatchDesc* __restrict__ batch, uint32_t* __restrict__ hist,
    M5SelState* __restrict__ st, int pos_base, int T) {
    m5_sel_choose_body<2048, 21, 11>(batch, hist, st, pos_base, T);
}
extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_choose_mid(
    const M5RowBatchDesc* __restrict__ batch, uint32_t* __restrict__ hist,
    M5SelState* __restrict__ st, int pos_base, int T) {
    m5_sel_choose_body<2048, 10, 11>(batch, hist, st, pos_base, T);
}
extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_choose_lo(
    const M5RowBatchDesc* __restrict__ batch, uint32_t* __restrict__ hist,
    M5SelState* __restrict__ st, int pos_base, int T) {
    m5_sel_choose_body<1024, 0, 10>(batch, hist, st, pos_base, T);
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_gather(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, int chunks, M5SelState* __restrict__ st,
    int* __restrict__ selected_tmp, int* __restrict__ tie_counts) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    if (pos < 2048) return;
    const int n = pos + 1;
    const int chunk = static_cast<int>(blockIdx.x);
    if (chunk >= chunks || chunk >= kM5SelMaxChunks) return;
    const int per = (n + chunks - 1) / chunks;
    const int begin = chunk * per;
    int end = begin + per;
    if (end > n) end = n;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t thr = st[row].pval;
    const uint32_t* rp = scores + static_cast<long long>(row) * stride;
    int* srow = selected_tmp + static_cast<long long>(row) * kDsaSelTopK;
    int local_ties = 0;
    if (begin < end) {
        for (int base = begin; base < end; base += 256) {
            const int i = base + tid;
            const bool valid = i < end;
            const uint32_t ord = valid ? rp[i] : 0u;
            if (valid && ord > thr) {
                const int pos_slot = atomicAdd(&st[row].gt_count, 1);
                if (pos_slot < kDsaSelTopK) srow[pos_slot] = i;
            }
            local_ties += (valid && ord == thr);
        }
    }
    int wt = local_ties;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) wt += __shfl_xor_sync(0xffffffffu, wt, d);
    __shared__ int sw[8];
    if (lane == 0) sw[warp] = wt;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += sw[w];
        tie_counts[row * kM5SelMaxChunks + chunk] = tot;
    }
}

extern "C" __global__ __launch_bounds__(64) void m5_dsa_sel_tie_prefix(
    const M5RowBatchDesc* __restrict__ batch, const M5SelState* __restrict__ st,
    const int* __restrict__ tie_counts, int* __restrict__ tie_prefix,
    int pos_base, int T, int chunks) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    if (pos < 2048) return;
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int c = 0; c < chunks; ++c) {
            tie_prefix[row * kM5SelMaxChunks + c] = acc;
            acc += tie_counts[row * kM5SelMaxChunks + c];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_dsa_sel_tie_gather(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, int chunks,
    const M5SelState* __restrict__ st, const int* __restrict__ tie_counts,
    const int* __restrict__ tie_prefix, int* __restrict__ selected_tmp) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    if (pos < 2048) return;
    const int chunk = static_cast<int>(blockIdx.x);
    if (chunk >= chunks || chunk >= kM5SelMaxChunks) return;
    const int tc = tie_counts[row * kM5SelMaxChunks + chunk];
    if (tc == 0) return;
    const int base_rank = tie_prefix[row * kM5SelMaxChunks + chunk];
    const int r = st[row].need;
    if (base_rank >= r) return;
    const int limit = min(tc, r - base_rank);
    const int n = pos + 1;
    const int per = (n + chunks - 1) / chunks;
    const int begin = chunk * per;
    int end = begin + per;
    if (end > n) end = n;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t thr = st[row].pval;
    const int G = st[row].above;
    const uint32_t* rp = scores + static_cast<long long>(row) * stride;
    int* srow = selected_tmp + static_cast<long long>(row) * kDsaSelTopK;
    __shared__ int sw[8];
    __shared__ int written;
    if (tid == 0) written = 0;
    __syncthreads();
    for (int base = begin; base < end; base += 256) {
        if (written >= limit) break;
        const int i = base + tid;
        const bool valid = i < end;
        const bool is_tie = valid && rp[i] == thr;
        const unsigned m = __ballot_sync(0xffffffffu, is_tie);
        const int rank_w = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) sw[warp] = __popc(m);
        __syncthreads();
        int off = 0;
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = sw[w];
            if (w < warp) off += c;
            tot += c;
        }
        const int wr = written + off + rank_w;
        if (is_tie && wr < limit) srow[G + base_rank + wr] = i;
        __syncthreads();
        if (tid == 0) written += tot;
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(512) void m5_dsa_sel_sort(
    const M5RowBatchDesc* __restrict__ batch, const uint32_t* __restrict__ scores,
    int stride, int pos_base, int T, const int* __restrict__ selected_tmp,
    int* __restrict__ counts, int* __restrict__ selected_out, int zero_dense) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int pos = m5_sel_row_pos(batch, pos_base, row);
    const int tid = static_cast<int>(threadIdx.x);
    const int* sin = selected_tmp + static_cast<long long>(row) * kDsaSelTopK;
    int* sout = selected_out + static_cast<long long>(row) * kDsaSelTopK;
    if (pos < 2048) {
        if (zero_dense) {
            for (int i = tid; i < kDsaSelTopK; i += 512) sout[i] = 0;
            if (tid == 0) counts[row] = 0;
        }
        return;
    }
    const uint32_t* rp = scores + static_cast<long long>(row) * stride;
    __shared__ unsigned long long s_keys[kDsaSelTopK];
    for (int i = tid; i < kDsaSelTopK; i += 512) {
        const int idx = sin[i];
        const uint32_t ord = rp[idx];
        s_keys[i] = (static_cast<unsigned long long>(ord) << 32) |
                    static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned int>(idx));
    }
    __syncthreads();
    for (int size = 2; size <= kDsaSelTopK; size <<= 1) {
        for (int st2 = size >> 1; st2 > 0; st2 >>= 1) {
            for (int i = tid; i < kDsaSelTopK; i += 512) {
                if ((i & st2) == 0) {
                    const int p = i | st2;
                    const unsigned long long a = s_keys[i];
                    const unsigned long long b = s_keys[p];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (a < b) : (a > b)) {
                        s_keys[i] = b;
                        s_keys[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < kDsaSelTopK; i += 512) {
        const unsigned int low = static_cast<unsigned int>(s_keys[i] & 0xFFFFFFFFull);
        sout[i] = static_cast<int>(0xFFFFFFFFu - low);
    }
    if (tid == 0) counts[row] = kDsaSelTopK;
}

// -----------------------------------------------------------------------------
// DSA sparse/dense MQA attention. Grid: (Q_HEADS, T rows), block 512 threads.
// Score/softmax arithmetic order matches the reference scalar kernel; pass 3
// uses 8 key-groups x 64 threads with vectorized 4-byte FP8 V loads and one
// shared-memory reduction (16 warps/block, half the previous round latency).
// -----------------------------------------------------------------------------
__device__ __forceinline__ void m5_dsa_attention_body(
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const __nv_bfloat16* __restrict__ qkv_row, const int* __restrict__ selected_row,
    int is_sparse, int total_k, int pos, int h,
    __nv_bfloat16* __restrict__ out_row) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_scores[2048];
    __shared__ int s_sel[2048];
    __shared__ float s_red[16];
    __shared__ float s_sum[16];
    __shared__ float s_part[8][256];
    if (is_sparse) {
        for (int i = tid; i < total_k; i += static_cast<int>(blockDim.x)) s_sel[i] = selected_row[i];
    } else {
        for (int i = tid; i < total_k; i += static_cast<int>(blockDim.x)) s_sel[i] = i;
    }
    const __nv_bfloat16* q_row = qkv_row + h * 256;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = __bfloat162float(q_row[lane * 8 + i]);
    const float kScaleLog2 = 0.0625f * 1.4426950408889634f;
    const int kscale_idx = (lane >= 16) ? 1 : 0;
    __syncthreads();
    // Pass 1: scores. Each warp handles 8 keys per iteration (same per-key
    // arithmetic/warp reduction order as the previous 8-warp kernel).
    for (int base = warp * 8; base < total_k; base += nwarps * 8) {
        uint2 raw[8];
        float ksc[8];
        int ok[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j;
            int o = 0;
            if (k < total_k) {
                const int posk = s_sel[k];
                if (posk >= 0 && posk <= pos) {
                    const uint8_t* krow = kc + static_cast<long long>(posk) * 256 + lane * 8;
                    raw[j] = *reinterpret_cast<const uint2*>(krow);
                    ksc[j] = ks[posk * 2 + kscale_idx];
                    o = 1;
                }
            }
            ok[j] = o;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j;
            if (k >= total_k) continue;
            if (!ok[j]) {
                if (lane == 0) s_scores[k] = -INFINITY;
                continue;
            }
            const float4 a = m5_fast_e4m3x4(raw[j].x);
            const float4 b = m5_fast_e4m3x4(raw[j].y);
            const float kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qreg[i], kv[i] * ksc[j], dot);
            dot = warp_sum(dot) * kScaleLog2;
            if (lane == 0) s_scores[k] = dot;
        }
    }
    __syncthreads();
    // Softmax: kept on the first 256 threads with the original stride/order so
    // gmax, lsum and the probabilities are bit-identical to the old kernel.
    if (tid < 256) {
        float lmax = -INFINITY;
        for (int k = tid; k < total_k; k += 256) lmax = fmaxf(lmax, s_scores[k]);
        lmax = warp_max(lmax);
        if (lane == 0) s_red[warp] = lmax;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float gmax = s_red[0];
    if (tid < 256) {
        float lsum = 0.0f;
        for (int k = tid; k < total_k; k += 256) {
            const float p = exp2f(s_scores[k] - gmax);
            s_scores[k] = p;
            lsum += p;
        }
        lsum = warp_sum(lsum);
        if (lane == 0) s_sum[warp] = lsum;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sum[0] = v;
    }
    __syncthreads();
    const float inv_l = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
    // Pass 3: 8 key-groups x 64 threads; each thread owns 4 adjacent output
    // dims (vectorized 4-byte FP8 V loads, 8x shorter accumulation chain).
    const int grp = tid >> 6;
    const int d4 = tid & 63;
    const int dbase = d4 * 4;
    const int grp_d = (dbase >= 128) ? 1 : 0;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = grp; k < total_k; k += 8) {
        const int posk = s_sel[k];
        if (posk < 0 || posk > pos) continue;
        const uint32_t vraw = *reinterpret_cast<const uint32_t*>(
            vc + static_cast<long long>(posk) * 256 + dbase);
        const float4 vf = m5_fast_e4m3x4(vraw);
        const float sc = vs[posk * 2 + grp_d];
        const float pv = s_scores[k] * inv_l;
        acc[0] = fmaf(pv, vf.x * sc, acc[0]);
        acc[1] = fmaf(pv, vf.y * sc, acc[1]);
        acc[2] = fmaf(pv, vf.z * sc, acc[2]);
        acc[3] = fmaf(pv, vf.w * sc, acc[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s_part[grp][dbase + i] = acc[i];
    __syncthreads();
    if (tid < 256) {
        float total = s_part[0][tid];
#pragma unroll
        for (int g = 1; g < 8; ++g) total += s_part[g][tid];
        out_row[h * 256 + tid] = __float2bfloat16_rn(total);
    }
}

extern "C" __global__ __launch_bounds__(512) void m5_dsa_attention(
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ selected,
    const int* __restrict__ counts, __nv_bfloat16* __restrict__ out,
    int pos0, int T, int Q_HEADS, int QKV_STRIDE, int OUT_STRIDE) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Q_HEADS) return;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int n_keys = pos + 1;
    const bool is_sparse = n_keys > 2048;
    int total_k = is_sparse ? counts[t] : n_keys;
    if (total_k < 0) total_k = 0;
    if (total_k > 2048) total_k = 2048;
    const int* sel = is_sparse ? (selected + static_cast<long long>(t) * 2048) : nullptr;
    m5_dsa_attention_body(
        kc, vc, ks, vs, qkv + static_cast<long long>(t) * QKV_STRIDE, sel,
        is_sparse ? 1 : 0, total_k, pos, h, out + static_cast<long long>(t) * OUT_STRIDE);
}

// Row-batched DSA attention: grid=(Q_HEADS, T, 1), one block per (head, row),
// per-row slot KV pointers/position from the descriptor.
extern "C" __global__ __launch_bounds__(512) void m5_dsa_attention_rows(
    const M5RowBatchDesc* __restrict__ batch,
    const __nv_bfloat16* __restrict__ qkv_base,
    const int* __restrict__ selected, const int* __restrict__ counts,
    __nv_bfloat16* __restrict__ out_base,
    int layer, int T, int Q_HEADS, int QKV_STRIDE, int OUT_STRIDE) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Q_HEADS) return;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const M5RowDesc* rd = &batch->rows[t];
    const int pos = static_cast<int>(rd->pos);
    const uint8_t* kc = reinterpret_cast<const uint8_t*>(rd->kv_kc[layer]);
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(rd->kv_vc[layer]);
    const float* ks = reinterpret_cast<const float*>(rd->kv_ks[layer]);
    const float* vs = reinterpret_cast<const float*>(rd->kv_vs[layer]);
    const int n_keys = pos + 1;
    const bool is_sparse = n_keys > 2048;
    int total_k = is_sparse ? counts[t] : n_keys;
    if (total_k < 0) total_k = 0;
    if (total_k > 2048) total_k = 2048;
    const int* sel = is_sparse ? (selected + static_cast<long long>(t) * 2048) : nullptr;
    m5_dsa_attention_body(
        kc, vc, ks, vs, qkv_base + static_cast<long long>(t) * QKV_STRIDE, sel,
        is_sparse ? 1 : 0, total_k, pos, h, out_base + static_cast<long long>(t) * OUT_STRIDE);
}

// -----------------------------------------------------------------------------
// Shortcut latent MoE experts: NVFP4 (block-16 E4M3 scale + per-matrix s2) and
// MXFP4 (block-32 UE8M0 scale). Warp-per-output-row.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_moe_up_nv4(
    const __nv_bfloat16* __restrict__ h_lat, const int* __restrict__ idx,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w1_scale,
    const float* __restrict__ w1_s2, __nv_bfloat16* __restrict__ act, int pairs) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= 4096 || pair >= pairs) return;
    const int e = idx[pair];
    const int t = pair / 10;
    const uint8_t* wrow = w1 + (static_cast<long long>(e) * 4096 + row) * 384;
    const uint8_t* srow = w1_scale + (static_cast<long long>(e) * 4096 + row) * 48;
    const __nv_bfloat16* xrow = h_lat + static_cast<long long>(t) * 768;
    float acc = 0.0f;
    for (int blk = lane; blk < 48; blk += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = e4m3_scale_native(srow[blk]);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = bytes[j];
            const float x0 = __bfloat162float(xrow[blk * 16 + 2 * j]);
            const float x1 = __bfloat162float(xrow[blk * 16 + 2 * j + 1]);
            d = fmaf(e2m1_to_f32(b & 15), x0, d);
            d = fmaf(e2m1_to_f32(b >> 4), x1, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float total = acc * w1_s2[e];
        act[static_cast<long long>(pair) * 4096 + row] =
            __float2bfloat16_rn(clamped_relu2_f32(total, 16.0f));
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_up_mx4(
    const __nv_bfloat16* __restrict__ h_lat, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale, __nv_bfloat16* __restrict__ act,
    int pairs, int inter_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= inter_local || pair >= pairs) return;
    if (wts[pair] == 0.0f) {
        // Dropped adaptive-topk slot: contribute nothing and skip all weight
        // reads for this pair. Down skips weight-0 pairs too and writes zero.
        if (lane == 0) {
            act[static_cast<long long>(pair) * inter_local + row] =
                __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const int e = idx[pair];
    const int t = pair / 10;
    const uint8_t* wrow = w1 + (static_cast<long long>(e) * inter_local + row) * 384;
    const uint8_t* srow = w1_scale + (static_cast<long long>(e) * inter_local + row) * 24;
    const __nv_bfloat16* xrow = h_lat + static_cast<long long>(t) * 768;
    float acc = 0.0f;
    for (int blk = lane; blk < 24; blk += 32) {
        const uint4 raw = *reinterpret_cast<const uint4*>(wrow + blk * 16);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = ue8m0_to_f32(srow[blk]);
        const uint4 xa = *reinterpret_cast<const uint4*>(xrow + blk * 32);
        const uint4 xb = *reinterpret_cast<const uint4*>(xrow + blk * 32 + 8);
        const uint4 xc = *reinterpret_cast<const uint4*>(xrow + blk * 32 + 16);
        const uint4 xd = *reinterpret_cast<const uint4*>(xrow + blk * 32 + 24);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xc);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xd);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 w2 = e2m1x2_native(bytes[j]);
            const __nv_bfloat162 xp = (j < 4) ? p0[j] : (j < 8) ? p1[j - 4] : (j < 12) ? p2[j - 8] : p3[j - 12];
            const float2 xf = __bfloat1622float2(xp);
            d = fmaf(w2.x, xf.x, d);
            d = fmaf(w2.y, xf.y, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        act[static_cast<long long>(pair) * inter_local + row] =
            __float2bfloat16_rn(clamped_relu2_f32(acc, 16.0f));
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_down_nv4(
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_s2,
    float* __restrict__ ytmp, int pairs) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= 768 || pair >= pairs) return;
    const int e = idx[pair];
    const uint8_t* wrow = w2 + (static_cast<long long>(e) * 768 + row) * 2048;
    const uint8_t* srow = w2_scale + (static_cast<long long>(e) * 768 + row) * 256;
    const __nv_bfloat16* arow = act + static_cast<long long>(pair) * 4096;
    float acc = 0.0f;
    for (int blk = lane; blk < 256; blk += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = e4m3_scale_native(srow[blk]);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = bytes[j];
            const float x0 = __bfloat162float(arow[blk * 16 + 2 * j]);
            const float x1 = __bfloat162float(arow[blk * 16 + 2 * j + 1]);
            d = fmaf(e2m1_to_f32(b & 15), x0, d);
            d = fmaf(e2m1_to_f32(b >> 4), x1, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        ytmp[static_cast<long long>(pair) * 768 + row] = acc * w2_s2[e] * wts[pair];
    }
}


// -----------------------------------------------------------------------------
// Lossless activation-sparse MXFP4 W2 decode (column-major shadow).
// Packed at load time: w2_col[e][k][384] (E2M1x2 along latent d=0..767),
// w2_col_scale[e][k_blocks][768] (UE8M0), w2_live[e][k_blocks] (bit k set iff
// the column has any nonzero weight nibble). The up kernel emits one 32-bit
// act_mask word per (pair, k_block) for bf16-nonzero clamped-ReLU2 outputs;
// the down kernel only reads columns where the activation is nonzero, which
// is mathematically exact (zero activations contribute exact zeros; the only
// difference from the dense kernel is the cross-block FP32 summation order).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(384) void m5_pack_w2_col(
    const uint8_t* __restrict__ w2, int inter_dim,
    uint8_t* __restrict__ w2_col, uint32_t* __restrict__ live_mask) {
    const int k = static_cast<int>(blockIdx.x);
    const int e = static_cast<int>(blockIdx.y);
    const int r2 = static_cast<int>(threadIdx.x);
    const int row_bytes = inter_dim >> 1;
    const int k_blocks = inter_dim >> 5;
    const int col_byte = k >> 1;
    const int odd = k & 1;
    const long long base0 = (static_cast<long long>(e) * 768 + 2 * r2) * row_bytes + col_byte;
    const uint8_t b0 = w2[base0];
    const uint8_t b1 = w2[base0 + row_bytes];
    const uint8_t nib0 = odd ? (b0 >> 4) : (b0 & 0xFu);
    const uint8_t nib1 = odd ? (b1 >> 4) : (b1 & 0xFu);
    w2_col[(static_cast<long long>(e) * inter_dim + k) * 384 + r2] =
        static_cast<uint8_t>(nib0 | (nib1 << 4));
    const int alive = ((nib0 & 7u) != 0u) || ((nib1 & 7u) != 0u);
    const int col_alive = __syncthreads_or(alive);
    if (r2 == 0 && col_alive) {
        atomicOr(&live_mask[static_cast<long long>(e) * k_blocks + (k >> 5)],
                 1u << (k & 31));
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_pack_w2_scale_col(
    const uint8_t* __restrict__ w2_scale, int inter_dim,
    uint8_t* __restrict__ scale_col) {
    const int kb = static_cast<int>(blockIdx.x);
    const int e = static_cast<int>(blockIdx.y);
    const int k_blocks = inter_dim >> 5;
    const long long dst_base = (static_cast<long long>(e) * k_blocks + kb) * 768;
    const long long src_e = static_cast<long long>(e) * 768;
    for (int d = static_cast<int>(threadIdx.x); d < 768; d += 256) {
        scale_col[dst_base + d] = w2_scale[(src_e + d) * k_blocks + kb];
    }
}

extern "C" __global__ __launch_bounds__(512) void m5_moe_down_sparse_mx4(
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ w2_col_scale, const uint32_t* __restrict__ live_mask,
    float* __restrict__ ytmp, int pairs, int k_local) {
    const int tile = static_cast<int>(blockIdx.x);   // 0..2: 256 latent rows each
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= pairs) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;                          // 0..15
    const int lane = tid & 31;
    const int d0 = tile * 256 + lane * 8;
    const int k_blocks = k_local >> 5;
    const float wt = wts[pair];
    if (wt == 0.0f) {
        if (kw == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ytmp[static_cast<long long>(pair) * 768 + d0 + i] = 0.0f;
            }
        }
        return;
    }
    const int e = idx[pair];
    const uint32_t* lp = live_mask + static_cast<long long>(e) * k_blocks;
    const __nv_bfloat16* ap = act + static_cast<long long>(pair) * k_local;
    const uint8_t* w_exp = w2_col + static_cast<long long>(e) * k_local * 384 + tile * 128 + lane * 4;
    const uint8_t* s_exp = w2_col_scale + static_cast<long long>(e) * k_blocks * 768 + d0;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kb = kw; kb < k_blocks; kb += 16) {
        // Build the 32-bit nonzero-activation mask for this k-block in one warp
        // ballot (lane j reads activation element kb*32+j). AND with the static
        // live-column mask so dead W2 columns are skipped even if act != 0.
        const __nv_bfloat16 av = ap[kb * 32 + lane];
        const uint32_t abits = *reinterpret_cast<const uint16_t*>(&av);
        const bool nz = ((abits & 0x7FFFu) != 0u);
        uint32_t m = __ballot_sync(0xffffffffu, nz) & lp[kb];
        if (m == 0u) continue;
        const uint2 sraw = *reinterpret_cast<const uint2*>(s_exp + static_cast<long long>(kb) * 768);
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sraw);
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i] = ue8m0_to_f32(sb[i]);
        float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* w_blk = w_exp + static_cast<long long>(kb * 32) * 384;
        const __nv_bfloat16* a_blk = ap + kb * 32;
        while (m) {
            const int j = __ffs(m) - 1;
            m &= (m - 1u);
            const uint32_t code = *reinterpret_cast<const uint32_t*>(w_blk + static_cast<long long>(j) * 384);
            const float xv = __bfloat162float(a_blk[j]);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 wf = e2m1x2_native(static_cast<uint8_t>((code >> (8 * b)) & 0xFFu));
                d[2 * b] = fmaf(wf.x, xv, d[2 * b]);
                d[2 * b + 1] = fmaf(wf.y, xv, d[2 * b + 1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(d[i], sc[i], acc[i]);
    }
    __shared__ float s_red[16][256];
#pragma unroll
    for (int i = 0; i < 8; ++i) s_red[kw][lane * 8 + i] = acc[i];
    __syncthreads();
    if (kw == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) tot += s_red[w][lane * 8 + i];
            ytmp[static_cast<long long>(pair) * 768 + d0 + i] = tot * wt;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_down_mx4(
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, float* __restrict__ ytmp, int pairs, int k_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= 768 || pair >= pairs) return;
    const float wt = wts[pair];
    if (wt == 0.0f) {
        // Dropped adaptive-topk slot: skip weight/act reads, but still write
        // zero so m5_moe_combine sums exactly 10 finite pair outputs.
        if (lane == 0) ytmp[static_cast<long long>(pair) * 768 + row] = 0.0f;
        return;
    }
    const int e = idx[pair];
    const uint8_t* wrow = w2 + (static_cast<long long>(e) * 768 + row) * (k_local / 2);
    const uint8_t* srow = w2_scale + (static_cast<long long>(e) * 768 + row) * (k_local / 32);
    const __nv_bfloat16* arow = act + static_cast<long long>(pair) * k_local;
    float acc = 0.0f;
    for (int blk = lane; blk < k_local / 32; blk += 32) {
        const uint4 raw = *reinterpret_cast<const uint4*>(wrow + blk * 16);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = ue8m0_to_f32(srow[blk]);
        const uint4 xa = *reinterpret_cast<const uint4*>(arow + blk * 32);
        const uint4 xb = *reinterpret_cast<const uint4*>(arow + blk * 32 + 8);
        const uint4 xc = *reinterpret_cast<const uint4*>(arow + blk * 32 + 16);
        const uint4 xd = *reinterpret_cast<const uint4*>(arow + blk * 32 + 24);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xc);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xd);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 w2v = e2m1x2_native(bytes[j]);
            const __nv_bfloat162 xp = (j < 4) ? p0[j] : (j < 8) ? p1[j - 4] : (j < 12) ? p2[j - 8] : p3[j - 12];
            const float2 xf = __bfloat1622float2(xp);
            d = fmaf(w2v.x, xf.x, d);
            d = fmaf(w2v.y, xf.y, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        ytmp[static_cast<long long>(pair) * 768 + row] = acc * wt;
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_combine(
    const float* __restrict__ ytmp, __nv_bfloat16* __restrict__ y_lat, int T) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long count = static_cast<long long>(T) * 768;
    if (idx >= count) return;
    const int t = static_cast<int>(idx / 768);
    const int r = static_cast<int>(idx % 768);
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
        acc += ytmp[(static_cast<long long>(t) * 10 + k) * 768 + r];
    }
    y_lat[idx] = __float2bfloat16_rn(acc);
}

// -----------------------------------------------------------------------------
// Fast decode helpers: native fp8/fp4 conversion instructions (sm_121a)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t v) {
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    __half2 h = *reinterpret_cast<__half2*>(&r);
    return __half22float2(h);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t b) {
    uint32_t r;
    uint16_t in = static_cast<uint16_t>(b);
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "mov.b16 {b0, b1}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}" : "=r"(r) : "h"(in));
    __half2 h = *reinterpret_cast<__half2*>(&r);
    return __half22float2(h);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float& inv_out) {
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(raw);
    const uint32_t e = (b >> 23) & 0xFFu;
    const uint32_t m = b & 0x7FFFFFu;
    const uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const uint32_t e8 = min(e + up, 254u);
    inv_out = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);
    return static_cast<uint8_t>(e8);
}

// -----------------------------------------------------------------------------
// Startup MXFP8 weight quantizers (block-32 UE8M0), matching the reference.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_quant_mxfp8_qscale(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ qscale,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, int n, int k) {
    const int blocks_per_row = k >> 5;
    const long long total_blocks = static_cast<long long>(n) * blocks_per_row;
    const long long blk = static_cast<long long>(blockIdx.x) * (blockDim.x >> 2) +
                          static_cast<long long>(threadIdx.x >> 2);
    if (blk >= total_blocks) return;
    const int sub = static_cast<int>(threadIdx.x) & 3;
    const float sc = qscale[blk];
    const uint32_t bits = __float_as_uint(sc);
    const uint8_t e8 = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const long long base = blk * 32 + sub * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        q8[2 * i] = f32_to_e4m3(fminf(fmaxf(f.x * inv_sc, -448.0f), 448.0f));
        q8[2 * i + 1] = f32_to_e4m3(fminf(fmaxf(f.y * inv_sc, -448.0f), 448.0f));
    }
    *reinterpret_cast<uint2*>(codes + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) scales[blk] = e8;
}

extern "C" __global__ __launch_bounds__(256) void m5_quant_mxfp8_auto(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, int n, int k) {
    const int blocks_per_row = k >> 5;
    const long long total_blocks = static_cast<long long>(n) * blocks_per_row;
    const long long blk = static_cast<long long>(blockIdx.x) * (blockDim.x >> 2) +
                          static_cast<long long>(threadIdx.x >> 2);
    if (blk >= total_blocks) return;
    const int sub = static_cast<int>(threadIdx.x) & 3;
    const long long base = blk * 32 + sub * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float vals[8];
    float lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
    float inv_sc = 0.0f;
    const uint8_t e8 = amax_to_ue8m0(lmax, inv_sc);
    uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q8[i] = f32_to_e4m3(fminf(fmaxf(vals[i] * inv_sc, -448.0f), 448.0f));
    }
    *reinterpret_cast<uint2*>(codes + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) scales[blk] = e8;
}

__device__ __forceinline__ void m5_out_store(
    float s, long long idx, float* __restrict__ y, __nv_bfloat16* __restrict__ ybf, int mode) {
    if (ybf != nullptr) {
        float v = s;
        if (mode == 1) {
            v = clamped_relu2_f32(s, 16.0f);
        } else if (mode == 2) {
            v = __bfloat162float(ybf[idx]) + s;
        }
        ybf[idx] = __float2bfloat16_rn(v);
    } else {
        y[idx] = s;
    }
}

// -----------------------------------------------------------------------------
// MXFP8 W8A16 GEMV/GEMM for small T (1..32): Y[T][N] f32 = X[T][K] bf16 @ W^T.
// One warp per output row; each lane handles 16-element half-blocks (K % 512 == 0).
// The 32-row bound covers a packed continuous-batching verify round (8 slots x 4
// rows) while keeping the exact per-row fp32 accumulation order of the T<=8 path.
// -----------------------------------------------------------------------------
constexpr int kSmallGemmMaxT = 32;
extern "C" __global__ __launch_bounds__(256) void m5_mxfp8_gemv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
    int N, int K, int T, int out_stride, int out_off,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wrow = w + static_cast<long long>(row) * K;
    const uint8_t* srow = ws + static_cast<long long>(row) * (K >> 5);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int pos = lane * 16; pos < K; pos += 512) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wrow + pos);
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
        float wv[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = e4m3x2_to_f32x2(wp[i]);
            wv[2 * i] = f.x;
            wv[2 * i + 1] = f.y;
        }
        const float sc = ue8m0_to_f32(srow[pos >> 5]);
        if (T == 1) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + pos);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + pos + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                s = fmaf(wv[2 * i], f0.x, s);
                s = fmaf(wv[2 * i + 1], f0.y, s);
                s = fmaf(wv[8 + 2 * i], f1.x, s);
                s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
            }
            acc[0] = fmaf(s, sc, acc[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + pos;
                const uint4 xa = *reinterpret_cast<const uint4*>(xp);
                const uint4 xb = *reinterpret_cast<const uint4*>(xp + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(p0[i]);
                    const float2 f1 = __bfloat1622float2(p1[i]);
                    s = fmaf(wv[2 * i], f0.x, s);
                    s = fmaf(wv[2 * i + 1], f0.y, s);
                    s = fmaf(wv[8 + 2 * i], f1.x, s);
                    s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
                }
                acc[t] = fmaf(s, sc, acc[t]);
            }
        }
    }
    if (T == 1) {
        const float s = warp_sum(acc[0]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(out_off) + row, y, ybf, mode);
        return;
    }
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(t) * out_stride + out_off + row, y, ybf, mode);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_mxfp8_gemv32(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
    int N, int K, int T, int out_stride, int out_off,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wrow = w + static_cast<long long>(row) * K;
    const uint8_t* srow = ws + static_cast<long long>(row) * (K >> 5);
    float acc[kSmallGemmMaxT];
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) acc[t] = 0.0f;
    for (int pos = lane * 16; pos < K; pos += 512) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wrow + pos);
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
        float wv[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = e4m3x2_to_f32x2(wp[i]);
            wv[2 * i] = f.x;
            wv[2 * i + 1] = f.y;
        }
        const float sc = ue8m0_to_f32(srow[pos >> 5]);
        if (T == 1) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + pos);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + pos + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                s = fmaf(wv[2 * i], f0.x, s);
                s = fmaf(wv[2 * i + 1], f0.y, s);
                s = fmaf(wv[8 + 2 * i], f1.x, s);
                s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
            }
            acc[0] = fmaf(s, sc, acc[0]);
        } else {
#pragma unroll
            for (int t = 0; t < kSmallGemmMaxT; ++t) {
                if (t < T) {
                    const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + pos;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xp);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(p0[i]);
                        const float2 f1 = __bfloat1622float2(p1[i]);
                        s = fmaf(wv[2 * i], f0.x, s);
                        s = fmaf(wv[2 * i + 1], f0.y, s);
                        s = fmaf(wv[8 + 2 * i], f1.x, s);
                        s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
                    }
                    acc[t] = fmaf(s, sc, acc[t]);
                }
            }
        }
    }
    if (T == 1) {
        const float s = warp_sum(acc[0]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(out_off) + row, y, ybf, mode);
        return;
    }
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) m5_out_store(s, static_cast<long long>(t) * out_stride + out_off + row, y, ybf, mode);
        }
    }
}


// -----------------------------------------------------------------------------
// Chonk-style specialized MXFP8 decode GEMV (T <= 8): 2 rows/warp, KSplit K
// warps cooperating per row, 2 lanes per 32-element MXFP8 block (coalesced
// 16-byte loads), software-pipelined next-block weight prefetch, dual
// accumulator FMA chains, and L1-bypass / L2-256B-prefetch weight loads.
// Dispatch configs (mirroring ChonkEngine):
//   K <= 1024            : R=2 RW=8 KS=1  (16 rows/CTA, 256 thr, no sync)
//   N <= 512             : R=2 RW=2 KS=4  ( 4 rows/CTA, 256 thr)
//   N <= 4096            : R=2 RW=2 KS=2  ( 4 rows/CTA, 128 thr)
//   otherwise            : R=2 RW=4 KS=2  ( 8 rows/CTA, 256 thr)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 m5_ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <int R>
__device__ __forceinline__ void m5_mx_load_tile(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    int N, int K, int k_blocks, int row_base, int kb, int half,
    uint4* wv, float* sv) {
    if (kb < k_blocks) {
        const long long k_off = static_cast<long long>(kb) * 32 + half * 16;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            if (row < N) {
                wv[r] = m5_ld_stream_u4(codes + static_cast<long long>(row) * K + k_off);
                sv[r] = ue8m0_to_f32(scales[static_cast<long long>(row) * k_blocks + kb]);
            } else {
                wv[r] = make_uint4(0u, 0u, 0u, 0u);
                sv[r] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = make_uint4(0u, 0u, 0u, 0u);
            sv[r] = 0.0f;
        }
    }
}

template <int Tokens, int R, int RW, int KS>
__device__ __forceinline__ void m5_mxfp8_gemv_impl(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
    int N, int K, int T, int out_stride, int out_off,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_warp = warp / KS;
    const int k_slice = warp % KS;
    const int row_base = (static_cast<int>(blockIdx.x) * RW + row_warp) * R;
    const int k_blocks = K >> 5;
    const int blk_in_warp = lane >> 1;
    const int half = lane & 1;
    const int kb_step = KS * 16;

    const int kb_cur = k_slice * 16 + blk_in_warp;
    uint4 w_cur[R];
    float sc_cur[R];
    m5_mx_load_tile<R>(w, ws, N, K, k_blocks, row_base, kb_cur, half, w_cur, sc_cur);

    float acc[R][Tokens];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[r][t] = 0.0f;
    }

    for (int kb = kb_cur; kb < k_blocks; kb += kb_step) {
        uint4 w_next[R];
        float sc_next[R];
        const int kb_nx = kb + kb_step;
        m5_mx_load_tile<R>(w, ws, N, K, k_blocks, row_base, kb_nx, half, w_next, sc_next);

        const int xoff = kb * 32 + half * 16;
        if constexpr (Tokens <= 4) {
            uint4 x_raw[Tokens][2];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < T) {
                    const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + xoff;
                    x_raw[t][0] = *reinterpret_cast<const uint4*>(xp);
                    x_raw[t][1] = *reinterpret_cast<const uint4*>(xp + 8);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row_base + r;
                if (row >= N) continue;
                float dot0[Tokens];
                float dot1[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    dot0[t] = 0.0f;
                    dot1[t] = 0.0f;
                }
                const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&w_cur[r]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 wf = e4m3x2_to_f32x2(h16[j]);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        if (t < T) {
                            const __nv_bfloat162* xp2 =
                                reinterpret_cast<const __nv_bfloat162*>(&x_raw[t][j >> 2]);
                            const float2 xf = __bfloat1622float2(xp2[j & 3]);
                            dot0[t] = fmaf(xf.x, wf.x, dot0[t]);
                            dot1[t] = fmaf(xf.y, wf.y, dot1[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t < T) acc[r][t] = fmaf(dot0[t] + dot1[t], sc_cur[r], acc[r][t]);
                }
            }
        } else {
#pragma unroll
            for (int t0 = 0; t0 < Tokens; t0 += 4) {
                uint4 x_raw[4][2];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int t = t0 + c;
                    if (t < Tokens && t < T) {
                        const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + xoff;
                        x_raw[c][0] = *reinterpret_cast<const uint4*>(xp);
                        x_raw[c][1] = *reinterpret_cast<const uint4*>(xp + 8);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row_base + r;
                    if (row >= N) continue;
                    float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&w_cur[r]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float2 wf = e4m3x2_to_f32x2(h16[j]);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int t = t0 + c;
                            if (t < Tokens && t < T) {
                                const __nv_bfloat162* xp2 =
                                    reinterpret_cast<const __nv_bfloat162*>(&x_raw[c][j >> 2]);
                                const float2 xf = __bfloat1622float2(xp2[j & 3]);
                                dot0[c] = fmaf(xf.x, wf.x, dot0[c]);
                                dot1[c] = fmaf(xf.y, wf.y, dot1[c]);
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int t = t0 + c;
                        if (t < Tokens && t < T) {
                            acc[r][t] = fmaf(dot0[c] + dot1[c], sc_cur[r], acc[r][t]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            w_cur[r] = w_next[r];
            sc_cur[r] = sc_next[r];
        }
    }

    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            if (row >= N) continue;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < T) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0) {
                        m5_out_store(s, static_cast<long long>(t) * out_stride + out_off + row, y, ybf, mode);
                    }
                }
            }
        }
    } else {
        __shared__ float smem[RW][KS][R][Tokens];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < T) {
                    const float s = warp_sum(acc[r][t]);
                    if (lane == 0) smem[row_warp][k_slice][r][t] = s;
                }
            }
        }
        __syncthreads();
        if (k_slice == 0 && lane < R) {
            const int row = row_base + lane;
            if (row < N) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t < T) {
                        float total = smem[row_warp][0][lane][t];
#pragma unroll
                        for (int ks = 1; ks < KS; ++ks) total += smem[row_warp][ks][lane][t];
                        m5_out_store(
                            total,
                            static_cast<long long>(t) * out_stride + out_off + row,
                            y, ybf, mode);
                    }
                }
            }
        }
    }
}

#define M5_MXFP8_GEMV_KERNEL(NAME, TOK, R, RW, KS)                                      \
extern "C" __global__ __launch_bounds__((RW) * (KS) * 32) void NAME(                    \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,                      \
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y,                         \
    int N, int K, int T, int out_stride, int out_off,                                   \
    __nv_bfloat16* __restrict__ ybf, int mode) {                                        \
    m5_mxfp8_gemv_impl<TOK, R, RW, KS>(w, ws, x, y, N, K, T, out_stride, out_off, ybf, mode); \
}

M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c0_t1, 1, 2, 8, 1)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c0_t2, 2, 2, 8, 1)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c0_t3, 3, 2, 8, 1)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c0_t4, 4, 2, 8, 1)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c0_t8, 8, 2, 8, 1)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c1_t1, 1, 2, 2, 4)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c1_t2, 2, 2, 2, 4)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c1_t3, 3, 2, 2, 4)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c1_t4, 4, 2, 2, 4)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c1_t8, 8, 2, 2, 4)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c2_t1, 1, 2, 2, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c2_t2, 2, 2, 2, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c2_t3, 3, 2, 2, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c2_t4, 4, 2, 2, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c2_t8, 8, 2, 2, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c3_t1, 1, 2, 4, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c3_t2, 2, 2, 4, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c3_t3, 3, 2, 4, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c3_t4, 4, 2, 4, 2)
M5_MXFP8_GEMV_KERNEL(m5_mxfp8_gemv_c3_t8, 8, 2, 4, 2)

// Small-T BF16 GEMM/GEMV: Y[T][N] f32 = X[T][K] bf16 @ W[N][K]^T, T <= 32.
// One CTA per output row; 4 warps split K (coalesced 16 B = 8 bf16 per lane) and
// reduce their partial sums in shared memory. Replaces 124 tiny cuBLAS calls per
// verify round (gate/down_proj/up_proj/decay/indexer matrices).
extern "C" __global__ __launch_bounds__(512) void m5_bf16_gemv(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int k8 = K >> 3;
    const __nv_bfloat16* wrow = w + static_cast<long long>(row) * K;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int g = warp * 32 + lane; g < k8; g += nwarps * 32) {
        const uint4 wr = *reinterpret_cast<const uint4*>(wrow + g * 8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(wp[i]);
            wv[2 * i] = f.x;
            wv[2 * i + 1] = f.y;
        }
        if (T == 1) {
            const uint4 xr = *reinterpret_cast<const uint4*>(x + g * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xp[i]);
                s = fmaf(wv[2 * i], f.x, s);
                s = fmaf(wv[2 * i + 1], f.y, s);
            }
            acc[0] += s;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(
                        x + static_cast<long long>(t) * K + g * 8);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(xp[i]);
                        s = fmaf(wv[2 * i], f.x, s);
                        s = fmaf(wv[2 * i + 1], f.y, s);
                    }
                    acc[t] += s;
                }
            }
        }
    }
    __shared__ float sm[16][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[warp][t] = s;
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < T) {
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += sm[w][tid];
        m5_out_store(s, static_cast<long long>(tid) * N + row, y, ybf, mode);
    }
}


// -----------------------------------------------------------------------------
// LBF12: bit-exact (0-ULP) packed BF16 weights for decode GEMV.
// Each block of 32 BF16 weights is stored as:
//   sm[n][k]     : 8 bits/wt = sign + 7-bit mantissa
//   ec[n][k/2]   : 4 bits/wt exponent delta from the block's e_base (15 = zero)
//   eb[n][k/32]  : block e_base (8-bit BF16 exponent, 255 = raw fallback)
// Blocks with a subnormal/Inf/NaN or exponent span > 14 fall back to reading the
// original BF16 matrix. Otherwise the kernel reconstructs the exact BF16->FP32
// weight bits, and the accumulation order matches m5_bf16_gemv bit-for-bit.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_pack_lbf12(
    const __nv_bfloat16* __restrict__ src, int n, int k,
    uint8_t* __restrict__ sm_out, uint8_t* __restrict__ ec_out,
    uint8_t* __restrict__ eb_out) {
    const long long blk = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
    const long long total = static_cast<long long>(n) * (k >> 5);
    if (blk >= total) return;
    const uint16_t* row_u = reinterpret_cast<const uint16_t*>(src) + (blk << 5);
    uint32_t e_max = 0u;
    uint32_t e_min = 255u;
    bool has_nonzero = false;
    bool fallback = false;
    uint16_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        u[i] = row_u[i];
        const uint32_t e = (u[i] >> 7) & 0xFFu;
        const uint32_t m = u[i] & 0x7Fu;
        if (e == 0u) {
            if (m != 0u) fallback = true;
        } else if (e == 255u) {
            fallback = true;
        } else {
            has_nonzero = true;
            if (e > e_max) e_max = e;
            if (e < e_min) e_min = e;
        }
    }
    if (!fallback && has_nonzero && (e_max - e_min) > 14u) fallback = true;
    if (fallback) {
        eb_out[blk] = 255u;
        return;
    }
    const uint32_t eb = has_nonzero ? e_max : 0u;
    eb_out[blk] = static_cast<uint8_t>(eb);
    uint8_t* sm_dst = sm_out + (blk << 5);
    uint8_t* ec_dst = ec_out + (blk << 4);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        sm_dst[i] = static_cast<uint8_t>(((u[i] >> 8) & 0x80u) | (u[i] & 0x7Fu));
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t e0 = (u[2 * i] >> 7) & 0xFFu;
        const uint32_t e1 = (u[2 * i + 1] >> 7) & 0xFFu;
        const uint32_t d0 = (e0 == 0u) ? 15u : (eb - e0);
        const uint32_t d1 = (e1 == 0u) ? 15u : (eb - e1);
        ec_dst[i] = static_cast<uint8_t>((d0 & 0xFu) | ((d1 & 0xFu) << 4));
    }
}

extern "C" __global__ __launch_bounds__(512) void m5_bf16_gemv_lbf12(
    const uint8_t* __restrict__ sm_w, const uint8_t* __restrict__ ec_w,
    const uint8_t* __restrict__ eb_w,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int k8 = K >> 3;
    const __nv_bfloat16* wrow = w + static_cast<long long>(row) * K;
    const uint8_t* sm_row = sm_w + static_cast<long long>(row) * K;
    const uint8_t* ec_row = ec_w + static_cast<long long>(row) * (K >> 1);
    const uint8_t* eb_row = eb_w + static_cast<long long>(row) * (K >> 5);
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int g = warp * 32 + lane; g < k8; g += nwarps * 32) {
        float wv[8];
        const uint32_t ebase = __ldg(eb_row + (g >> 2));
        if (ebase == 255u) {
            const uint4 wr = *reinterpret_cast<const uint4*>(wrow + g * 8);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(wp[i]);
                wv[2 * i] = f.x;
                wv[2 * i + 1] = f.y;
            }
        } else {
            const uint2 smv = *reinterpret_cast<const uint2*>(sm_row + g * 8);
            const uint32_t ecv = *reinterpret_cast<const uint32_t*>(ec_row + g * 4);
            const uint8_t* sb = reinterpret_cast<const uint8_t*>(&smv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t s_m = sb[i];
                const uint32_t d = (ecv >> (4 * i)) & 0xFu;
                const uint32_t sign = (s_m & 0x80u) << 24;
                const uint32_t bits = (d == 15u)
                    ? sign
                    : (sign | ((ebase - d) << 23) | ((s_m & 0x7Fu) << 16));
                wv[i] = __uint_as_float(bits);
            }
        }
        if (T == 1) {
            const uint4 xr = *reinterpret_cast<const uint4*>(x + g * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xp[i]);
                s = fmaf(wv[2 * i], f.x, s);
                s = fmaf(wv[2 * i + 1], f.y, s);
            }
            acc[0] += s;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(
                        x + static_cast<long long>(t) * K + g * 8);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(xp[i]);
                        s = fmaf(wv[2 * i], f.x, s);
                        s = fmaf(wv[2 * i + 1], f.y, s);
                    }
                    acc[t] += s;
                }
            }
        }
    }
    __shared__ float sm[16][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[warp][t] = s;
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < T) {
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += sm[w][tid];
        m5_out_store(s, static_cast<long long>(tid) * N + row, y, ybf, mode);
    }
}

extern "C" __global__ __launch_bounds__(512) void m5_bf16_gemv32(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int k8 = K >> 3;
    const __nv_bfloat16* wrow = w + static_cast<long long>(row) * K;
    float acc[kSmallGemmMaxT];
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) acc[t] = 0.0f;
    for (int g = warp * 32 + lane; g < k8; g += nwarps * 32) {
        const uint4 wr = *reinterpret_cast<const uint4*>(wrow + g * 8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(wp[i]);
            wv[2 * i] = f.x;
            wv[2 * i + 1] = f.y;
        }
        if (T == 1) {
            const uint4 xr = *reinterpret_cast<const uint4*>(x + g * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xp[i]);
                s = fmaf(wv[2 * i], f.x, s);
                s = fmaf(wv[2 * i + 1], f.y, s);
            }
            acc[0] += s;
        } else {
#pragma unroll
            for (int t = 0; t < kSmallGemmMaxT; ++t) {
                if (t < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(
                        x + static_cast<long long>(t) * K + g * 8);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(xp[i]);
                        s = fmaf(wv[2 * i], f.x, s);
                        s = fmaf(wv[2 * i + 1], f.y, s);
                    }
                    acc[t] += s;
                }
            }
        }
    }
    __shared__ float sm[16][kSmallGemmMaxT];
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) sm[warp][t] = s;
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < T) {
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += sm[w][tid];
        m5_out_store(s, static_cast<long long>(tid) * N + row, y, ybf, mode);
    }
}

// Two output rows per CTA (4 warps split K): x values are loaded once per g and
// reused for both row dot products, halving x traffic. Same accumulation order
// per output as m5_bf16_gemv.
extern "C" __global__ __launch_bounds__(128) void m5_bf16_gemv_r2(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T) {
    const int row0 = static_cast<int>(blockIdx.x) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has1 = row1 < N;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k8 = K >> 3;
    const __nv_bfloat16* wrow0 = w + static_cast<long long>(row0) * K;
    const __nv_bfloat16* wrow1 = w + static_cast<long long>(row1) * K;
    float acc0[8];
    float acc1[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int g = warp * 32 + lane; g < k8; g += 4 * 32) {
        const uint4 wr0 = *reinterpret_cast<const uint4*>(wrow0 + g * 8);
        const uint4 wr1 = has1 ? *reinterpret_cast<const uint4*>(wrow1 + g * 8)
                               : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wr0);
        const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wr1);
        float w0[8];
        float w1[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(wp0[i]);
            w0[2 * i] = f0.x;
            w0[2 * i + 1] = f0.y;
            const float2 f1 = __bfloat1622float2(wp1[i]);
            w1[2 * i] = f1.x;
            w1[2 * i + 1] = f1.y;
        }
        if (T == 1) {
            const uint4 xr = *reinterpret_cast<const uint4*>(x + g * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xp[i]);
                s0 = fmaf(w0[2 * i], f.x, s0);
                s0 = fmaf(w0[2 * i + 1], f.y, s0);
                s1 = fmaf(w1[2 * i], f.x, s1);
                s1 = fmaf(w1[2 * i + 1], f.y, s1);
            }
            acc0[0] += s0;
            acc1[0] += s1;
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(
                        x + static_cast<long long>(t) * K + g * 8);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(xp[i]);
                        s0 = fmaf(w0[2 * i], f.x, s0);
                        s0 = fmaf(w0[2 * i + 1], f.y, s0);
                        s1 = fmaf(w1[2 * i], f.x, s1);
                        s1 = fmaf(w1[2 * i + 1], f.y, s1);
                    }
                    acc0[t] += s0;
                    acc1[t] += s1;
                }
            }
        }
    }
    __shared__ float sm0[4][8];
    __shared__ float sm1[4][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float s0 = warp_sum(acc0[t]);
            const float s1 = warp_sum(acc1[t]);
            if (lane == 0) {
                sm0[warp][t] = s0;
                sm1[warp][t] = s1;
            }
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < T) {
        const float s0 = sm0[0][tid] + sm0[1][tid] + sm0[2][tid] + sm0[3][tid];
        y[static_cast<long long>(tid) * N + row0] = s0;
    }
    if (tid >= T && tid < 2 * T && has1) {
        const int tt = tid - T;
        const float s1 = sm1[0][tt] + sm1[1][tt] + sm1[2][tt] + sm1[3][tt];
        y[static_cast<long long>(tt) * N + row1] = s1;
    }
}

// Faster NVFP4 up/down using native cvt.e2m1x2 (bitwise-equivalent dequant)
extern "C" __global__ __launch_bounds__(256) void m5_moe_up_nv4f(
    const __nv_bfloat16* __restrict__ h_lat, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale, const float* __restrict__ w1_s2,
    __nv_bfloat16* __restrict__ act, int pairs, int inter_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= inter_local || pair >= pairs) return;
    if (wts[pair] == 0.0f) {
        // Dropped adaptive-topk slot: contribute nothing and skip all weight
        // reads for this pair. Down skips weight-0 pairs too and writes zero.
        if (lane == 0) {
            act[static_cast<long long>(pair) * inter_local + row] =
                __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const int e = idx[pair];
    const int t = pair / 10;
    const uint8_t* wrow = w1 + (static_cast<long long>(e) * inter_local + row) * 384;
    const uint8_t* srow = w1_scale + (static_cast<long long>(e) * inter_local + row) * 48;
    const __nv_bfloat16* xrow = h_lat + static_cast<long long>(t) * 768;
    float acc = 0.0f;
    for (int blk = lane; blk < 48; blk += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = e4m3_scale_native(srow[blk]);
        const uint4 xa = *reinterpret_cast<const uint4*>(xrow + blk * 16);
        const uint4 xb = *reinterpret_cast<const uint4*>(xrow + blk * 16 + 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 w2 = e2m1x2_to_f32x2(bytes[j]);
            const float2 xx = (j < 4) ? __bfloat1622float2(p0[j]) : __bfloat1622float2(p1[j - 4]);
            d = fmaf(w2.x, xx.x, d);
            d = fmaf(w2.y, xx.y, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float total = acc * w1_s2[e];
        act[static_cast<long long>(pair) * inter_local + row] =
            __float2bfloat16_rn(clamped_relu2_f32(total, 16.0f));
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_down_nv4f(
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
    const float* __restrict__ wts, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_s2,
    float* __restrict__ ytmp, int pairs, int k_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= 768 || pair >= pairs) return;
    const float wt = wts[pair];
    if (wt == 0.0f) {
        // Dropped adaptive-topk slot: skip weight/act reads, but still write
        // zero so m5_moe_combine sums exactly 10 finite pair outputs.
        if (lane == 0) ytmp[static_cast<long long>(pair) * 768 + row] = 0.0f;
        return;
    }
    const int e = idx[pair];
    const uint8_t* wrow = w2 + (static_cast<long long>(e) * 768 + row) * (k_local / 2);
    const uint8_t* srow = w2_scale + (static_cast<long long>(e) * 768 + row) * (k_local / 16);
    const __nv_bfloat16* arow = act + static_cast<long long>(pair) * k_local;
    float acc = 0.0f;
    for (int blk = lane; blk < k_local / 16; blk += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float sc = e4m3_scale_native(srow[blk]);
        const uint4 xa = *reinterpret_cast<const uint4*>(arow + blk * 16);
        const uint4 xb = *reinterpret_cast<const uint4*>(arow + blk * 16 + 8);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 w2v = e2m1x2_to_f32x2(bytes[j]);
            const float2 xx = (j < 4) ? __bfloat1622float2(p0[j]) : __bfloat1622float2(p1[j - 4]);
            d = fmaf(w2v.x, xx.x, d);
            d = fmaf(w2v.y, xx.y, d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        ytmp[static_cast<long long>(pair) * 768 + row] = acc * w2_s2[e] * wt;
    }
}

// -----------------------------------------------------------------------------
// MoE router: top-10 over sigmoid(logits) + bias (ties lower expert id),
// weights normalized to sum = ROUTED_SCALE (3.16) over all ten selected
// experts.  One 256-thread block per token; each thread owns 2 of the 512
// experts.  Writes idx[T][10] and wts[T][10].
//
// Adaptive top-k (`keep_full == 0`): keep the shortest prefix of the sorted
// top-10 whose sigmoid sum covers >= 90% of the top-10 total, but never fewer
// than 6 experts.  Retained weights are NOT renormalized (identical to the
// full top-10 values); dropped slots point at the token's top expert with
// weight 0 so grouped paths dedup the expert and ungrouped kernels skip the
// weight reads while adding exactly zero.  Layers 0, 1, 27 and the MTP draft
// layer pass `keep_full = 1` to keep all 10.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_route_top10(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int* __restrict__ out_idx, float* __restrict__ out_wts, int T,
    int keep_full) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_sig[512];
    __shared__ unsigned char s_used[512];
    __shared__ float s_vals[8];
    __shared__ int s_iids[8];
    __shared__ int s_ids[10];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        const float l = logits[t * 512 + e];
        // Double exp rounded to f32, then the same f32 add/divide as the host path:
        // bit-matches glibc expf and keeps greedy parity with the reference router.
        const float ex = static_cast<float>(exp(-static_cast<double>(l)));
        s_sig[e] = 1.0f / (1.0f + ex);
        s_used[e] = 0;
    }
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int k = 0; k < 10; ++k) {
        float best = -INFINITY;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = tid + j * 256;
            if (!s_used[e]) {
                const float val = s_sig[e] + biases[e];
                if (val > best || (val == best && e < best_i)) {
                    best = val;
                    best_i = e;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) {
                best = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_vals[warp] = best;
            s_iids[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int w = 0; w < 8; ++w) {
                if (s_vals[w] > bv || (s_vals[w] == bv && s_iids[w] < bi)) {
                    bv = s_vals[w];
                    bi = s_iids[w];
                }
            }
            s_ids[k] = bi;
            s_used[bi] = 1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 10; ++k) sum += s_sig[s_ids[k]];
        const float inv = (sum > 0.0f) ? (3.16f / sum) : 0.0f;
        int n_keep = 10;
        if (!keep_full && sum > 0.0f) {
            const float target = 0.9f * sum;
            float cum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                cum += s_sig[s_ids[k]];
                if (k >= 5 && cum >= target) {
                    n_keep = k + 1;
                    break;
                }
            }
        }
        const int top_id = s_ids[0];
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            if (k < n_keep) {
                out_idx[t * 10 + k] = s_ids[k];
                out_wts[t * 10 + k] = s_sig[s_ids[k]] * inv;
            } else {
                out_idx[t * 10 + k] = top_id;
                out_wts[t * 10 + k] = 0.0f;
            }
        }
    }
}


// -----------------------------------------------------------------------------
// MTP draft head helpers (RMSNorm over H=3072, input prepare, residual add+norm)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float mtp_block_sum12(float v, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 12) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ __launch_bounds__(384) void m5_mtp_rms_norm(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int col = static_cast<int>(threadIdx.x) * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<long long>(t) * kH + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[12];
    const float inv = rsqrtf(mtp_block_sum12(sq, smem) * (1.0f / 3072.0f) + 1e-5f);
    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + static_cast<long long>(t) * kH + col) =
        *reinterpret_cast<const uint4*>(ob);
}

extern "C" __global__ __launch_bounds__(384) void m5_mtp_add_rms_norm(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ weight, __nv_bfloat16* __restrict__ out, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int col = static_cast<int>(threadIdx.x) * 8;
    const uint4 r_raw = *reinterpret_cast<const uint4*>(residual + static_cast<long long>(t) * kH + col);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(update + static_cast<long long>(t) * kH + col);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rp[i]);
        const float2 uf = __bfloat1622float2(up[i]);
        v[2 * i] = rf.x + uf.x;
        v[2 * i + 1] = rf.y + uf.y;
    }
    __nv_bfloat16 rb[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rb[i] = __float2bfloat16_rn(v[i]);
        v[i] = __bfloat162float(rb[i]);
        sq += v[i] * v[i];
    }
    *reinterpret_cast<uint4*>(residual + static_cast<long long>(t) * kH + col) =
        *reinterpret_cast<const uint4*>(rb);
    __shared__ float smem[12];
    const float inv = rsqrtf(mtp_block_sum12(sq, smem) * (1.0f / 3072.0f) + 1e-5f);
    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + static_cast<long long>(t) * kH + col) =
        *reinterpret_cast<const uint4*>(ob);
}

// out[t][6144] = concat(RMSNorm(embed(tokens[t]), norm_e), RMSNorm(hidden[t], norm_h))
extern "C" __global__ __launch_bounds__(384) void m5_mtp_prepare_batch(
    const __nv_bfloat16* __restrict__ embed, const int* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ hidden, const float* __restrict__ norm_e,
    const float* __restrict__ norm_h, __nv_bfloat16* __restrict__ out, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int half = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(threadIdx.x) * 8;
    const __nv_bfloat16* src;
    const float* wt;
    if (half == 0) {
        const long long row = tokens[t];
        src = embed + row * kH + col;
        wt = norm_e;
    } else {
        src = hidden + static_cast<long long>(t) * kH + col;
        wt = norm_h;
    }
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[12];
    const float inv = rsqrtf(mtp_block_sum12(sq, smem) * (1.0f / 3072.0f) + 1e-5f);
    const float4 w0 = *reinterpret_cast<const float4*>(wt + col);
    const float4 w1 = *reinterpret_cast<const float4*>(wt + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + static_cast<long long>(t) * (2 * kH) + half * kH + col) =
        *reinterpret_cast<const uint4*>(ob);
}

extern "C" __global__ __launch_bounds__(384) void m5_mtp_prepare_one(
    const __nv_bfloat16* __restrict__ embed, int token,
    const __nv_bfloat16* __restrict__ hidden, const float* __restrict__ norm_e,
    const float* __restrict__ norm_h, __nv_bfloat16* __restrict__ out) {
    const int half = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(threadIdx.x) * 8;
    const __nv_bfloat16* src;
    const float* wt;
    if (half == 0) {
        src = embed + static_cast<long long>(token) * kH + col;
        wt = norm_e;
    } else {
        src = hidden + col;
        wt = norm_h;
    }
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[12];
    const float inv = rsqrtf(mtp_block_sum12(sq, smem) * (1.0f / 3072.0f) + 1e-5f);
    const float4 w0 = *reinterpret_cast<const float4*>(wt + col);
    const float4 w1 = *reinterpret_cast<const float4*>(wt + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + half * kH + col) = *reinterpret_cast<const uint4*>(ob);
}

// Greedy argmax over logits[T][262144]; ties pick the lower id (matches host greedy).
// Fill the logits tail [from, V) of each of `rows` rows with -INFINITY.
// Used by the MTP draft lm_head shortlist so softmax/sampling see zero mass
// outside the computed prefix while the target verifies the full vocabulary.
extern "C" __global__ __launch_bounds__(256) void m5_fill_neg_inf_rows(
    float* __restrict__ y, int rows, int V, int from) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = from + static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r < rows && c < V) {
        y[static_cast<long long>(r) * V + c] = -__int_as_float(0x7f800000);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_argmax_rows(
    const float* __restrict__ logits, int* __restrict__ out, int T) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const long long base = static_cast<long long>(t) * 262144;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float best = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = tid; i < 262144; i += 256) {
        const float v = logits[base + i];
        if (v > best || (v == best && i < best_i)) {
            best = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best || (ov == best && oi < best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float b = -INFINITY;
        int bi = 0x7fffffff;
        for (int w = 0; w < 8; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
                b = sv[w];
                bi = si[w];
            }
        }
        out[t] = bi;
    }
}


// -----------------------------------------------------------------------------
// Dense NVFP4 (E2M1 codes + block-16 E4M3 scales + per-row f32 global scale)
// weight quantizer + T<=8 W4A16 GEMV, used for GDP and shared-expert matrices.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t e2m1_code_from_f32(float v) {
    const float a = fminf(fabsf(v), 6.0f);
    int c = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3
          : (a < 2.5f) ? 4 : (a < 3.5f) ? 5 : (a < 5.0f) ? 6 : 7;
    if (v < 0.0f) c |= 8;
    return static_cast<uint8_t>(c);
}

extern "C" __global__ __launch_bounds__(32) void m5_quant_nvfp4(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ s2, int N, int K,
    const float* __restrict__ s2_in) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int nb = K >> 4;
    const __nv_bfloat16* xrow = src + static_cast<long long>(row) * K;
    float s2v;
    if (s2_in != nullptr) {
        // Full-row global scale supplied by the host (e.g. column-sharded TP
        // slices): skip the local row-amax pass.
        s2v = s2_in[row];
    } else {
        float amax = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const __nv_bfloat16* xp = xrow + b * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(xp[i])));
        }
        amax = warp_max(amax);
        s2v = amax * (1.0f / (448.0f * 6.0f));
    }
    if (lane == 0) s2[row] = s2v;
    const float inv_global = (s2v > 0.0f) ? (1.0f / s2v) : 0.0f;
    uint8_t* crow = codes + static_cast<long long>(row) * (K >> 1);
    uint8_t* srow = scales + static_cast<long long>(row) * nb;
    for (int b = lane; b < nb; b += 32) {
        const __nv_bfloat16* xp = xrow + b * 16;
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(xp[i]);
            bmax = fmaxf(bmax, fabsf(vals[i]));
        }
        float fs = (s2v > 0.0f) ? (bmax * inv_global * (1.0f / 6.0f)) : 0.0f;
        fs = fminf(fs, 448.0f);
        const uint8_t scode =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(fs, __NV_SATFINITE, __NV_E4M3));
        const float fsc = e4m3_scale_native(scode);
        srow[b] = scode;
        const float denom = s2v * fsc;
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        uint8_t outb[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t c0 = e2m1_code_from_f32(vals[2 * j] * inv);
            const uint8_t c1 = e2m1_code_from_f32(vals[2 * j + 1] * inv);
            outb[j] = static_cast<uint8_t>((c0 & 15u) | ((c1 & 15u) << 4));
        }
        *reinterpret_cast<uint2*>(crow + static_cast<long long>(b) * 8) =
            *reinterpret_cast<const uint2*>(outb);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_nvfp4_gemv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const float* __restrict__ s2, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T, int out_stride, int out_off,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int nb = K >> 4;
    const uint8_t* wrow = w + static_cast<long long>(row) * (K >> 1);
    const uint8_t* srow = ws + static_cast<long long>(row) * nb;
    const float s2v = s2[row];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + static_cast<long long>(b) * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        float wv[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = e2m1x2_native(bytes[j]);
            wv[2 * j] = f.x;
            wv[2 * j + 1] = f.y;
        }
        const float sc = s2v * e4m3_scale_native(srow[b]);
        const int xoff = b * 16;
        if (T == 1) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + xoff);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + xoff + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                s = fmaf(wv[2 * i], f0.x, s);
                s = fmaf(wv[2 * i + 1], f0.y, s);
                s = fmaf(wv[8 + 2 * i], f1.x, s);
                s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
            }
            acc[0] = fmaf(s, sc, acc[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + xoff;
                const uint4 xa = *reinterpret_cast<const uint4*>(xp);
                const uint4 xb = *reinterpret_cast<const uint4*>(xp + 8);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(p0[i]);
                    const float2 f1 = __bfloat1622float2(p1[i]);
                    s = fmaf(wv[2 * i], f0.x, s);
                    s = fmaf(wv[2 * i + 1], f0.y, s);
                    s = fmaf(wv[8 + 2 * i], f1.x, s);
                    s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
                }
                acc[t] = fmaf(s, sc, acc[t]);
            }
        }
    }
    if (T == 1) {
        const float s = warp_sum(acc[0]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(out_off) + row, y, ybf, mode);
        return;
    }
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(t) * out_stride + out_off + row, y, ybf, mode);
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_nvfp4_gemv32(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const float* __restrict__ s2, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T, int out_stride, int out_off,
    __nv_bfloat16* __restrict__ ybf, int mode) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int nb = K >> 4;
    const uint8_t* wrow = w + static_cast<long long>(row) * (K >> 1);
    const uint8_t* srow = ws + static_cast<long long>(row) * nb;
    const float s2v = s2[row];
    float acc[kSmallGemmMaxT];
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) acc[t] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint2 raw = *reinterpret_cast<const uint2*>(wrow + static_cast<long long>(b) * 8);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        float wv[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = e2m1x2_native(bytes[j]);
            wv[2 * j] = f.x;
            wv[2 * j + 1] = f.y;
        }
        const float sc = s2v * e4m3_scale_native(srow[b]);
        const int xoff = b * 16;
        if (T == 1) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + xoff);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + xoff + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                s = fmaf(wv[2 * i], f0.x, s);
                s = fmaf(wv[2 * i + 1], f0.y, s);
                s = fmaf(wv[8 + 2 * i], f1.x, s);
                s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
            }
            acc[0] = fmaf(s, sc, acc[0]);
        } else {
#pragma unroll
            for (int t = 0; t < kSmallGemmMaxT; ++t) {
                if (t < T) {
                    const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + xoff;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xp);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(p0[i]);
                        const float2 f1 = __bfloat1622float2(p1[i]);
                        s = fmaf(wv[2 * i], f0.x, s);
                        s = fmaf(wv[2 * i + 1], f0.y, s);
                        s = fmaf(wv[8 + 2 * i], f1.x, s);
                        s = fmaf(wv[8 + 2 * i + 1], f1.y, s);
                    }
                    acc[t] = fmaf(s, sc, acc[t]);
                }
            }
        }
    }
    if (T == 1) {
        const float s = warp_sum(acc[0]);
        if (lane == 0) m5_out_store(s, static_cast<long long>(out_off) + row, y, ybf, mode);
        return;
    }
#pragma unroll
    for (int t = 0; t < kSmallGemmMaxT; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) m5_out_store(s, static_cast<long long>(t) * out_stride + out_off + row, y, ybf, mode);
        }
    }
}

// Two output rows per warp: loads x once and reuses it across both rows
// (halves L1 x traffic for T>1; per-output arithmetic order identical to m5_nvfp4_gemv).
extern "C" __global__ __launch_bounds__(256) void m5_nvfp4_gemv_r2(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const float* __restrict__ s2, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y, int N, int K, int T) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has1 = row1 < N;
    const int nb = K >> 4;
    const uint8_t* wr0 = w + static_cast<long long>(row0) * (K >> 1);
    const uint8_t* wr1 = w + static_cast<long long>(row1) * (K >> 1);
    const uint8_t* sr0 = ws + static_cast<long long>(row0) * nb;
    const uint8_t* sr1 = ws + static_cast<long long>(row1) * nb;
    const float s20 = s2[row0];
    const float s21 = has1 ? s2[row1] : 0.0f;
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = lane; b < nb; b += 32) {
        const uint2 raw0 = *reinterpret_cast<const uint2*>(wr0 + static_cast<long long>(b) * 8);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(wr1 + static_cast<long long>(b) * 8);
        const uint8_t* bytes0 = reinterpret_cast<const uint8_t*>(&raw0);
        const uint8_t* bytes1 = reinterpret_cast<const uint8_t*>(&raw1);
        float w0[16];
        float w1[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f0 = e2m1x2_native(bytes0[j]);
            w0[2 * j] = f0.x;
            w0[2 * j + 1] = f0.y;
            const float2 f1 = e2m1x2_native(bytes1[j]);
            w1[2 * j] = f1.x;
            w1[2 * j + 1] = f1.y;
        }
        const float sc0 = s20 * e4m3_scale_native(sr0[b]);
        const float sc1 = s21 * e4m3_scale_native(sr1[b]);
        const int xoff = b * 16;
        if (T == 1) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + xoff);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + xoff + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                s0 = fmaf(w0[2 * i], f0.x, s0);
                s0 = fmaf(w0[2 * i + 1], f0.y, s0);
                s0 = fmaf(w0[8 + 2 * i], f1.x, s0);
                s0 = fmaf(w0[8 + 2 * i + 1], f1.y, s0);
                s1 = fmaf(w1[2 * i], f0.x, s1);
                s1 = fmaf(w1[2 * i + 1], f0.y, s1);
                s1 = fmaf(w1[8 + 2 * i], f1.x, s1);
                s1 = fmaf(w1[8 + 2 * i + 1], f1.y, s1);
            }
            acc0[0] = fmaf(s0, sc0, acc0[0]);
            acc1[0] = fmaf(s1, sc1, acc1[0]);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const __nv_bfloat16* xp = x + static_cast<long long>(t) * K + xoff;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xp);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xp + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(p0[i]);
                        const float2 f1 = __bfloat1622float2(p1[i]);
                        s0 = fmaf(w0[2 * i], f0.x, s0);
                        s0 = fmaf(w0[2 * i + 1], f0.y, s0);
                        s0 = fmaf(w0[8 + 2 * i], f1.x, s0);
                        s0 = fmaf(w0[8 + 2 * i + 1], f1.y, s0);
                        s1 = fmaf(w1[2 * i], f0.x, s1);
                        s1 = fmaf(w1[2 * i + 1], f0.y, s1);
                        s1 = fmaf(w1[8 + 2 * i], f1.x, s1);
                        s1 = fmaf(w1[8 + 2 * i + 1], f1.y, s1);
                    }
                    acc0[t] = fmaf(s0, sc0, acc0[t]);
                    acc1[t] = fmaf(s1, sc1, acc1[t]);
                }
            }
        }
    }
    if (T == 1) {
        const float s0 = warp_sum(acc0[0]);
        const float s1 = warp_sum(acc1[0]);
        if (lane == 0) {
            y[row0] = s0;
            if (has1) y[row1] = s1;
        }
        return;
    }
    for (int t = 0; t < T; ++t) {
        const float s0 = warp_sum(acc0[t]);
        const float s1 = warp_sum(acc1[t]);
        if (lane == 0) {
            y[static_cast<long long>(t) * N + row0] = s0;
            if (has1) y[static_cast<long long>(t) * N + row1] = s1;
        }
    }
}

// -----------------------------------------------------------------------------
// GPU-side MoE routing bucketing (T > 8). One 512-thread block replaces the old
// per-layer host readback + CPU count/prefix/bucketing/tile-list construction:
//   meta[0] = active expert count, meta[1] = TC tile count (when make_tiles).
// Writes exactly the arrays the host path produced: active_e/active_start/
// active_cnt in ascending expert order, flat_pairs in ascending pair order per
// expert, and TC tiles (chunks of up to 64 pairs) in ascending expert order.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int m5_block_scan512(int x, int* s_warp, int* total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int y = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, y, off);
        if (lane >= off) y += v;
    }
    if (lane == 31) s_warp[warp] = y;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < 16) ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += t;
        }
        __syncwarp();
        if (lane < 16) s_warp[lane] = v;
    }
    __syncthreads();
    const int warp_off = (warp == 0) ? 0 : s_warp[warp - 1];
    *total = s_warp[15];
    const int inc = warp_off + y;
    __syncthreads();
    return inc;
}

extern "C" __global__ __launch_bounds__(512) void m5_moe_bucket(
    const int* __restrict__ idx, int pairs,
    int* __restrict__ active_e, int* __restrict__ active_start,
    int* __restrict__ active_cnt, int* __restrict__ flat_pairs,
    int* __restrict__ meta, int make_tiles,
    int* __restrict__ tile_e, int* __restrict__ tile_start,
    int* __restrict__ tile_cnt) {
    constexpr int E = 512;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int s_cnt[E];
    __shared__ int s_ae[E];
    __shared__ int s_as[E];
    __shared__ int s_ac[E];
    __shared__ int s_warp[16];
    s_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < pairs; p += E) {
        const int e = idx[p];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    const int c = s_cnt[tid];
    int total_pairs = 0;
    const int inc = m5_block_scan512(c, s_warp, &total_pairs);
    (void)total_pairs;
    const int start = inc - c;
    int total_active = 0;
    const int ainc = m5_block_scan512(c > 0 ? 1 : 0, s_warp, &total_active);
    const int apos = ainc - (c > 0 ? 1 : 0);
    if (c > 0) {
        s_ae[apos] = tid;
        s_as[apos] = start;
        s_ac[apos] = c;
        active_e[apos] = tid;
        active_start[apos] = start;
        active_cnt[apos] = c;
    }
    __syncthreads();
    // Deterministic flat-pair permutation matching the old host loop: every
    // thread walks pair ids in ascending order and appends matches for its own
    // expert id into that expert's [start, start + count) range.
    int cursor = start;
    for (int p = 0; p < pairs; ++p) {
        if (idx[p] == tid) flat_pairs[cursor++] = p;
    }
    if (make_tiles) {
        int tcnt = 0;
        if (tid < total_active) {
            const int cc = s_ac[tid];
            tcnt = (cc + 63) >> 6;
        }
        int total_tiles = 0;
        const int tinc = m5_block_scan512(tcnt, s_warp, &total_tiles);
        const int tpos = tinc - tcnt;
        if (tid < total_active) {
            const int cc = s_ac[tid];
            int q = 0;
            int j = tpos;
            while (q < cc) {
                const int n = (cc - q < 64) ? (cc - q) : 64;
                tile_e[j] = s_ae[tid];
                tile_start[j] = s_as[tid] + q;
                tile_cnt[j] = n;
                q += n;
                ++j;
            }
        }
        if (tid == 0) meta[1] = total_tiles;
    }
    if (tid == 0) meta[0] = total_active;
}

// -----------------------------------------------------------------------------
// Grouped MoE expert prefill/verify kernels (T > 8): tokens are grouped by
// expert so each expert's weights are loaded once per tile of up to 8 pairs.
// Pair index p maps to up input h_lat[p / 10] and down input act[p] / wts[p].
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void m5_moe_up_mx4g(
    const __nv_bfloat16* __restrict__ h_lat, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale, __nv_bfloat16* __restrict__ act,
    const int* __restrict__ active_e, const int* __restrict__ starts,
    const int* __restrict__ counts, const int* __restrict__ flat_pairs,
    const int* __restrict__ meta, int inter_local) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = static_cast<int>(blockIdx.x) * 8;
    const int g = static_cast<int>(blockIdx.y);
    const int num_active = __ldg(meta);
    if (row_base >= inter_local || g >= num_active) return;
    const int row = row_base + warp;
    const bool valid = row < inter_local;
    const int e = active_e[g];
    const int start = starts[g];
    const int cnt = counts[g];
    if (cnt <= 0) return;
    const uint8_t* wrow = w1 + (static_cast<long long>(e) * inter_local + row) * 384;
    const uint8_t* srow = w1_scale + (static_cast<long long>(e) * inter_local + row) * 24;
    extern __shared__ __nv_bfloat16 sx[];
    for (int q0 = 0; q0 < cnt; q0 += 8) {
        const int qt = (cnt - q0 < 8) ? (cnt - q0) : 8;
        constexpr int NVEC = 768 / 8;
        for (int idx = tid; idx < qt * NVEC; idx += 256) {
            const int tt = idx / NVEC;
            const int jj = idx - tt * NVEC;
            const int pair = flat_pairs[start + q0 + tt];
            const int tok = pair / 10;
            reinterpret_cast<uint4*>(sx + tt * 768)[jj] =
                reinterpret_cast<const uint4*>(h_lat + static_cast<long long>(tok) * 768)[jj];
        }
        __syncthreads();
        if (valid) {
            float acc[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
            for (int blk = lane; blk < 24; blk += 32) {
                const uint4 raw = *reinterpret_cast<const uint4*>(wrow + blk * 16);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                float wv[32];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 f = e2m1x2_native(bytes[j]);
                    wv[2 * j] = f.x;
                    wv[2 * j + 1] = f.y;
                }
                const float sc = ue8m0_to_f32(srow[blk]);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < qt) {
                        const __nv_bfloat16* xrow = sx + t * 768 + blk * 32;
                        const uint4 xa = *reinterpret_cast<const uint4*>(xrow);
                        const uint4 xb = *reinterpret_cast<const uint4*>(xrow + 8);
                        const uint4 xc = *reinterpret_cast<const uint4*>(xrow + 16);
                        const uint4 xd = *reinterpret_cast<const uint4*>(xrow + 24);
                        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xc);
                        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xd);
                        float d = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const __nv_bfloat162 xp =
                                (j < 4) ? p0[j] : (j < 8) ? p1[j - 4] : (j < 12) ? p2[j - 8] : p3[j - 12];
                            const float2 xf = __bfloat1622float2(xp);
                            d = fmaf(wv[2 * j], xf.x, d);
                            d = fmaf(wv[2 * j + 1], xf.y, d);
                        }
                        acc[t] = fmaf(d, sc, acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < qt) {
                    const float s = warp_sum(acc[t]);
                    if (lane == 0) {
                        const int pair = flat_pairs[start + q0 + t];
                        act[static_cast<long long>(pair) * inter_local + row] =
                            __float2bfloat16_rn(clamped_relu2_f32(s, 16.0f));
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_down_mx4g(
    const __nv_bfloat16* __restrict__ act, const float* __restrict__ wts,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    float* __restrict__ ytmp, const int* __restrict__ active_e,
    const int* __restrict__ starts, const int* __restrict__ counts,
    const int* __restrict__ flat_pairs, const int* __restrict__ meta, int k_local) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = static_cast<int>(blockIdx.x) * 8;
    const int g = static_cast<int>(blockIdx.y);
    const int num_active = __ldg(meta);
    if (row_base >= 768 || g >= num_active) return;
    const int row = row_base + warp;
    const int e = active_e[g];
    const int start = starts[g];
    const int cnt = counts[g];
    if (cnt <= 0) return;
    const uint8_t* wrow = w2 + (static_cast<long long>(e) * 768 + row) * (k_local / 2);
    const uint8_t* srow = w2_scale + (static_cast<long long>(e) * 768 + row) * (k_local / 32);
    const int nblk = k_local / 32;
    const bool use_shared = k_local <= 3072;
    const int nvec = k_local / 8;
    extern __shared__ __nv_bfloat16 sx[];
    for (int q0 = 0; q0 < cnt; q0 += 8) {
        const int qt = (cnt - q0 < 8) ? (cnt - q0) : 8;
        if (use_shared) {
            for (int idx = tid; idx < qt * nvec; idx += 256) {
                const int tt = idx / nvec;
                const int jj = idx - tt * nvec;
                const int pair = flat_pairs[start + q0 + tt];
                reinterpret_cast<uint4*>(sx + tt * k_local)[jj] =
                    reinterpret_cast<const uint4*>(act + static_cast<long long>(pair) * k_local)[jj];
            }
            __syncthreads();
        }
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint4 raw = *reinterpret_cast<const uint4*>(wrow + blk * 16);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            float wv[32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float2 f = e2m1x2_native(bytes[j]);
                wv[2 * j] = f.x;
                wv[2 * j + 1] = f.y;
            }
            const float sc = ue8m0_to_f32(srow[blk]);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < qt) {
                    const int pair = flat_pairs[start + q0 + t];
                    const __nv_bfloat16* xrow = use_shared
                        ? (sx + t * k_local + blk * 32)
                        : (act + static_cast<long long>(pair) * k_local + blk * 32);
                    const uint4 xa = *reinterpret_cast<const uint4*>(xrow);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xrow + 8);
                    const uint4 xc = *reinterpret_cast<const uint4*>(xrow + 16);
                    const uint4 xd = *reinterpret_cast<const uint4*>(xrow + 24);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xc);
                    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xd);
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const __nv_bfloat162 xp =
                            (j < 4) ? p0[j] : (j < 8) ? p1[j - 4] : (j < 12) ? p2[j - 8] : p3[j - 12];
                        const float2 xf = __bfloat1622float2(xp);
                        d = fmaf(wv[2 * j], xf.x, d);
                        d = fmaf(wv[2 * j + 1], xf.y, d);
                    }
                    acc[t] = fmaf(d, sc, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < qt) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) {
                    const int pair = flat_pairs[start + q0 + t];
                    ytmp[static_cast<long long>(pair) * 768 + row] = s * wts[pair];
                }
            }
        }
        if (use_shared) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_up_nv4g(
    const __nv_bfloat16* __restrict__ h_lat, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale, const float* __restrict__ w1_s2,
    __nv_bfloat16* __restrict__ act, const int* __restrict__ active_e,
    const int* __restrict__ starts, const int* __restrict__ counts,
    const int* __restrict__ flat_pairs, const int* __restrict__ meta, int inter_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int g = static_cast<int>(blockIdx.y);
    const int num_active = __ldg(meta);
    if (row >= inter_local || g >= num_active) return;
    const int e = active_e[g];
    const int start = starts[g];
    const int cnt = counts[g];
    if (cnt <= 0) return;
    const float s2v = w1_s2[e];
    const uint8_t* wrow = w1 + (static_cast<long long>(e) * inter_local + row) * 384;
    const uint8_t* srow = w1_scale + (static_cast<long long>(e) * inter_local + row) * 48;
    for (int q0 = 0; q0 < cnt; q0 += 8) {
        const int qt = (cnt - q0 < 8) ? (cnt - q0) : 8;
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int blk = lane; blk < 48; blk += 32) {
            const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            float wv[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = e2m1x2_native(bytes[j]);
                wv[2 * j] = f.x;
                wv[2 * j + 1] = f.y;
            }
            const float sc = e4m3_scale_native(srow[blk]);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < qt) {
                    const int pair = flat_pairs[start + q0 + t];
                    const int tok = pair / 10;
                    const __nv_bfloat16* xrow = h_lat + static_cast<long long>(tok) * 768 + blk * 16;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xrow);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xrow + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const __nv_bfloat162 xp = (j < 4) ? p0[j] : p1[j - 4];
                        const float2 xf = __bfloat1622float2(xp);
                        d = fmaf(wv[2 * j], xf.x, d);
                        d = fmaf(wv[2 * j + 1], xf.y, d);
                    }
                    acc[t] = fmaf(d, sc, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < qt) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) {
                    const int pair = flat_pairs[start + q0 + t];
                    const float total = s * s2v;
                    act[static_cast<long long>(pair) * inter_local + row] =
                        __float2bfloat16_rn(clamped_relu2_f32(total, 16.0f));
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void m5_moe_down_nv4g(
    const __nv_bfloat16* __restrict__ act, const float* __restrict__ wts,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_s2, float* __restrict__ ytmp,
    const int* __restrict__ active_e, const int* __restrict__ starts,
    const int* __restrict__ counts, const int* __restrict__ flat_pairs,
    const int* __restrict__ meta, int k_local) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int g = static_cast<int>(blockIdx.y);
    const int num_active = __ldg(meta);
    if (row >= 768 || g >= num_active) return;
    const int e = active_e[g];
    const int start = starts[g];
    const int cnt = counts[g];
    if (cnt <= 0) return;
    const float s2v = w2_s2[e];
    const uint8_t* wrow = w2 + (static_cast<long long>(e) * 768 + row) * (k_local / 2);
    const uint8_t* srow = w2_scale + (static_cast<long long>(e) * 768 + row) * (k_local / 16);
    for (int q0 = 0; q0 < cnt; q0 += 8) {
        const int qt = (cnt - q0 < 8) ? (cnt - q0) : 8;
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int blk = lane; blk < k_local / 16; blk += 32) {
            const uint2 raw = *reinterpret_cast<const uint2*>(wrow + blk * 8);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            float wv[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = e2m1x2_native(bytes[j]);
                wv[2 * j] = f.x;
                wv[2 * j + 1] = f.y;
            }
            const float sc = e4m3_scale_native(srow[blk]);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < qt) {
                    const int pair = flat_pairs[start + q0 + t];
                    const __nv_bfloat16* xrow = act + static_cast<long long>(pair) * k_local + blk * 16;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xrow);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xrow + 8);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const __nv_bfloat162 xp = (j < 4) ? p0[j] : p1[j - 4];
                        const float2 xf = __bfloat1622float2(xp);
                        d = fmaf(wv[2 * j], xf.x, d);
                        d = fmaf(wv[2 * j + 1], xf.y, d);
                    }
                    acc[t] = fmaf(d, sc, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < qt) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) {
                    const int pair = flat_pairs[start + q0 + t];
                    ytmp[static_cast<long long>(pair) * 768 + row] = s * s2v * wts[pair];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Dense distribution sampling on GPU (single 1024-thread block over VOCAB=262144).
// Replaces the host-side 262k-element softmax/scan/sampling passes in the
// stochastic speculative decode path.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024) void m5_softmax_minp(
    const float* __restrict__ logits, float* __restrict__ probs,
    int V, float inv_temp, float min_p) {
    __shared__ float sm[1024];
    const long long row_off = static_cast<long long>(blockIdx.x) * V;
    logits += row_off;
    probs += row_off;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    float mx = -INFINITY;
    for (int i = tid; i < V; i += stride) {
        float v = logits[i];
        if (isfinite(v)) {
            v *= inv_temp;
            if (v > mx) mx = v;
        }
    }
    sm[tid] = mx;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] = fmaxf(sm[tid], sm[tid + off]);
        __syncthreads();
    }
    const float gmax = sm[0];
    if (!isfinite(gmax)) {
        for (int i = tid; i < V; i += stride) probs[i] = 0.0f;
        return;
    }
    float lsum = 0.0f;
    for (int i = tid; i < V; i += stride) {
        float v = logits[i];
        float e = 0.0f;
        if (isfinite(v)) {
            float d = v * inv_temp - gmax;
            e = (d < -104.0f) ? 0.0f : expf(d);
        }
        if (min_p > 0.0f && e < min_p) e = 0.0f;
        probs[i] = e;
        lsum += e;
    }
    sm[tid] = lsum;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    const float total = sm[0];
    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (int i = tid; i < V; i += stride) probs[i] *= inv;
}

// Batched m5_softmax_minp for independent slots: one 1024-thread block per
// batch row, with per-row source/destination row indices, temperature and
// min_p. Per-row arithmetic (reduction order, expf, normalization) is identical
// to m5_softmax_minp.
extern "C" __global__ __launch_bounds__(1024) void m5_softmax_minp_rows(
    const float* __restrict__ logits, float* __restrict__ probs,
    const int* __restrict__ src_rows, const int* __restrict__ dst_rows,
    const float* __restrict__ inv_temps, const float* __restrict__ min_ps,
    int V) {
    __shared__ float sm[1024];
    const int r = static_cast<int>(blockIdx.x);
    logits += static_cast<long long>(src_rows[r]) * V;
    probs += static_cast<long long>(dst_rows[r]) * V;
    const float inv_temp = inv_temps[r];
    const float min_p = min_ps[r];
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    float mx = -INFINITY;
    for (int i = tid; i < V; i += stride) {
        float v = logits[i];
        if (isfinite(v)) {
            v *= inv_temp;
            if (v > mx) mx = v;
        }
    }
    sm[tid] = mx;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] = fmaxf(sm[tid], sm[tid + off]);
        __syncthreads();
    }
    const float gmax = sm[0];
    if (!isfinite(gmax)) {
        for (int i = tid; i < V; i += stride) probs[i] = 0.0f;
        return;
    }
    float lsum = 0.0f;
    for (int i = tid; i < V; i += stride) {
        float v = logits[i];
        float e = 0.0f;
        if (isfinite(v)) {
            float d = v * inv_temp - gmax;
            e = (d < -104.0f) ? 0.0f : expf(d);
        }
        if (min_p > 0.0f && e < min_p) e = 0.0f;
        probs[i] = e;
        lsum += e;
    }
    sm[tid] = lsum;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    const float total = sm[0];
    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (int i = tid; i < V; i += stride) probs[i] *= inv;
}

// Inclusive scan of per-thread sums in sm[1024] (shared helper inline pattern).
extern "C" __global__ __launch_bounds__(1024) void m5_sample_dense(
    const float* __restrict__ probs, int V, float u, int* __restrict__ out_tok) {
    __shared__ float sm[1024];
    const int tid = static_cast<int>(threadIdx.x);
    const int per = (V + 1023) >> 10;
    const int start = tid * per;
    const int end = (start + per < V) ? (start + per) : V;
    float lsum = 0.0f;
    if (start < end) {
        for (int i = start; i < end; ++i) {
            const float p = probs[i];
            if (p > 0.0f && isfinite(p)) lsum += p;
        }
    }
    sm[tid] = lsum;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const float v = (tid >= off) ? sm[tid - off] : 0.0f;
        __syncthreads();
        sm[tid] += v;
        __syncthreads();
    }
    const float total = sm[1023];
    if (!(total > 0.0f)) {
        if (tid == 0) *out_tok = 0;
        return;
    }
    const float target = u * total;
    const bool mine = (sm[tid] > target) && (tid == 0 || sm[tid - 1] <= target);
    if (mine && start < end) {
        float acc = (tid > 0) ? sm[tid - 1] : 0.0f;
        for (int i = start; i < end; ++i) {
            const float p = probs[i];
            if (p > 0.0f && isfinite(p)) {
                acc += p;
                if (target < acc) {
                    *out_tok = i;
                    break;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(1024) void m5_sample_residual(
    const float* __restrict__ p, const float* __restrict__ q,
    int V, float u, int* __restrict__ out_tok) {
    __shared__ float sm[1024];
    const int tid = static_cast<int>(threadIdx.x);
    const int per = (V + 1023) >> 10;
    const int start = tid * per;
    const int end = (start + per < V) ? (start + per) : V;
    float lsum = 0.0f;
    if (start < end) {
        for (int i = start; i < end; ++i) {
            const float r = p[i] - q[i];
            if (r > 0.0f && isfinite(r)) lsum += r;
        }
    }
    sm[tid] = lsum;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const float v = (tid >= off) ? sm[tid - off] : 0.0f;
        __syncthreads();
        sm[tid] += v;
        __syncthreads();
    }
    const float total = sm[1023];
    if (!(total > 0.0f)) {
        if (tid == 0) *out_tok = 0;
        return;
    }
    const float target = u * total;
    const bool mine = (sm[tid] > target) && (tid == 0 || sm[tid - 1] <= target);
    if (mine && start < end) {
        float acc = (tid > 0) ? sm[tid - 1] : 0.0f;
        for (int i = start; i < end; ++i) {
            const float r = p[i] - q[i];
            if (r > 0.0f && isfinite(r)) {
                acc += r;
                if (target < acc) {
                    *out_tok = i;
                    break;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(1024) void m5_softmax_minp_sample(
    const float* __restrict__ logits, float* __restrict__ probs,
    int V, float inv_temp, float min_p, float u, int* __restrict__ out_tok) {
    __shared__ float sm[1024];
    const int tid = static_cast<int>(threadIdx.x);
    const int per = (V + 1023) >> 10;
    const int start = tid * per;
    const int end = (start + per < V) ? (start + per) : V;
    float mx = -INFINITY;
    if (start < end) {
        for (int i = start; i < end; ++i) {
            float v = logits[i];
            if (isfinite(v)) {
                v *= inv_temp;
                if (v > mx) mx = v;
            }
        }
    }
    sm[tid] = mx;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] = fmaxf(sm[tid], sm[tid + off]);
        __syncthreads();
    }
    const float gmax = sm[0];
    if (!isfinite(gmax)) {
        if (tid == 0) *out_tok = 0;
        return;
    }
    float lsum = 0.0f;
    if (start < end) {
        for (int i = start; i < end; ++i) {
            float v = logits[i];
            float e = 0.0f;
            if (isfinite(v)) {
                float d = v * inv_temp - gmax;
                e = (d < -104.0f) ? 0.0f : expf(d);
            }
            if (min_p > 0.0f && e < min_p) e = 0.0f;
            probs[i] = e;
            lsum += e;
        }
    }
    sm[tid] = lsum;
    __syncthreads();
    for (int off = 512; off > 0; off >>= 1) {
        if (tid < off) sm[tid] += sm[tid + off];
        __syncthreads();
    }
    const float total = sm[0];
    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    const float chunk_norm = lsum * inv;
    if (start < end) for (int i = start; i < end; ++i) probs[i] *= inv;
    sm[tid] = chunk_norm;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const float v = (tid >= off) ? sm[tid - off] : 0.0f;
        __syncthreads();
        sm[tid] += v;
        __syncthreads();
    }
    const float total_norm = sm[1023];
    if (!(total > 0.0f) || !(total_norm > 0.0f)) {
        if (tid == 0) *out_tok = 0;
        return;
    }
    const float target = u * total_norm;
    const bool mine = (sm[tid] > target) && (tid == 0 || sm[tid - 1] <= target);
    if (mine && start < end) {
        float acc = (tid > 0) ? sm[tid - 1] : 0.0f;
        for (int i = start; i < end; ++i) {
            const float p = probs[i];
            if (p > 0.0f && isfinite(p)) {
                acc += p;
                if (target < acc) {
                    *out_tok = i;
                    break;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void m5_gather_pq(
    const float* __restrict__ p, const float* __restrict__ q,
    const int* __restrict__ toks, int k, int V, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < k) {
        const int d = toks[i];
        out[2 * i] = p[static_cast<long long>(i) * V + d];
        out[2 * i + 1] = q[static_cast<long long>(i) * V + d];
    }
}

extern "C" __global__ __launch_bounds__(1024) void m5_sample_part(
    const float* __restrict__ p, const float* __restrict__ q, int residual,
    int V, int chunk, float* __restrict__ partials) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int start = blk * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;
    float s = 0.0f;
    for (int i = start + tid; i < end; i += static_cast<int>(blockDim.x)) {
        float val;
        if (residual) {
            val = p[i] - q[i];
        } else {
            val = p[i];
        }
        if (val > 0.0f && isfinite(val)) s += val;
    }
    __shared__ float sm[32];
    s = warp_sum(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = sm[tid];
        v = warp_sum(v);
        if (tid == 0) partials[blk] = v;
    }
}

extern "C" __global__ void m5_sample_finish(
    const float* __restrict__ p, const float* __restrict__ q, int residual,
    int V, int chunk, const float* __restrict__ partials, int nblocks,
    float u, int* __restrict__ out_tok) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float total = 0.0f;
    for (int b = 0; b < nblocks; ++b) total += partials[b];
    if (!(total > 0.0f)) {
        *out_tok = 0;
        return;
    }
    const float target = u * total;
    int bsel = nblocks - 1;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const float next = acc + partials[b];
        if (target < next) {
            bsel = b;
            break;
        }
        acc = next;
    }
    const int start = bsel * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;
    int last = start;
    for (int i = start; i < end; ++i) {
        float val;
        if (residual) {
            val = p[i] - q[i];
        } else {
            val = p[i];
        }
        if (val > 0.0f && isfinite(val)) {
            acc += val;
            last = i;
            if (target < acc) {
                *out_tok = i;
                return;
            }
        }
    }
    *out_tok = last;
}

// Batched m5_sample_part over independent rows (one grid.y slice per batch
// row). p_rows/q_rows select probability rows inside p/q and residuals[r]
// chooses p-q vs p. Per-row accumulation order matches m5_sample_part.
extern "C" __global__ __launch_bounds__(1024) void m5_sample_part_rows(
    const float* __restrict__ p, const float* __restrict__ q,
    int V, int chunk, float* __restrict__ partials,
    const int* __restrict__ p_rows, const int* __restrict__ q_rows,
    const int* __restrict__ residuals, int nblocks) {
    const int blk = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (blk >= nblocks) return;
    const float* pr = p + static_cast<long long>(p_rows[r]) * V;
    const int res = residuals[r];
    const float* qr = res ? (q + static_cast<long long>(q_rows[r]) * V) : nullptr;
    const int tid = static_cast<int>(threadIdx.x);
    const int start = blk * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;
    float s = 0.0f;
    for (int i = start + tid; i < end; i += static_cast<int>(blockDim.x)) {
        float val;
        if (res) {
            val = pr[i] - qr[i];
        } else {
            val = pr[i];
        }
        if (val > 0.0f && isfinite(val)) s += val;
    }
    __shared__ float sm[32];
    s = warp_sum(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = sm[tid];
        v = warp_sum(v);
        if (tid == 0) partials[static_cast<long long>(r) * nblocks + blk] = v;
    }
}

// Batched m5_sample_finish: one single-thread block per batch row, using that
// row's partials slice, uniform us[r], probability rows p_rows/q_rows and
// residual flag residuals[r]. Exact same sequential scan/tie behavior as
// m5_sample_finish.
extern "C" __global__ void m5_sample_finish_rows(
    const float* __restrict__ p, const float* __restrict__ q,
    int V, int chunk, const float* __restrict__ partials, int nblocks,
    const float* __restrict__ us, const int* __restrict__ p_rows,
    const int* __restrict__ q_rows, const int* __restrict__ residuals,
    int* __restrict__ out_tok) {
    if (threadIdx.x != 0) return;
    const int r = static_cast<int>(blockIdx.x);
    const float* pr = p + static_cast<long long>(p_rows[r]) * V;
    const int res = residuals[r];
    const float* qr = res ? (q + static_cast<long long>(q_rows[r]) * V) : nullptr;
    const float* part = partials + static_cast<long long>(r) * nblocks;
    const float u = us[r];
    float total = 0.0f;
    for (int b = 0; b < nblocks; ++b) total += part[b];
    if (!(total > 0.0f)) {
        out_tok[r] = 0;
        return;
    }
    const float target = u * total;
    int bsel = nblocks - 1;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const float next = acc + part[b];
        if (target < next) {
            bsel = b;
            break;
        }
        acc = next;
    }
    const int start = bsel * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;
    int last = start;
    for (int i = start; i < end; ++i) {
        float val;
        if (res) {
            val = pr[i] - qr[i];
        } else {
            val = pr[i];
        }
        if (val > 0.0f && isfinite(val)) {
            acc += val;
            last = i;
            if (target < acc) {
                out_tok[r] = i;
                return;
            }
        }
    }
    out_tok[r] = last;
}

// Batched gather_pq: for each pair i in 0..total read p[p_rows[i]][toks[i]]
// and q[q_rows[i]][toks[i]] into out[2*i], out[2*i+1]. Same per-element
// loads/stores as m5_gather_pq.
extern "C" __global__ __launch_bounds__(128) void m5_gather_pq_rows(
    const float* __restrict__ p, const float* __restrict__ q,
    const int* __restrict__ p_rows, const int* __restrict__ q_rows,
    const int* __restrict__ toks, int total, int V, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i < total) {
        const int d = toks[i];
        out[2 * i] = p[static_cast<long long>(p_rows[i]) * V + d];
        out[2 * i + 1] = q[static_cast<long long>(q_rows[i]) * V + d];
    }
}

// Restore GDP checkpoint `acc` for every layer from the [layers][4][elems]
// per-slot verify checkpoints into the contiguous per-layer state buffers.
// Pure bit-preserving copy (replaces 2*GDP_LAYERS tiny D2D copies per slot).
extern "C" __global__ __launch_bounds__(256) void m5_gdp_ckpt_restore(
    float* __restrict__ rec_dst, const float* __restrict__ rec_src,
    __nv_bfloat16* __restrict__ conv_dst, const __nv_bfloat16* __restrict__ conv_src,
    int layers, int rec_elems, int conv_elems, int acc) {
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total_rec = static_cast<long long>(layers) * rec_elems;
    const long long total_conv = static_cast<long long>(layers) * conv_elems;
    if (idx < total_rec) {
        const long long layer = idx / rec_elems;
        const long long off = idx % rec_elems;
        rec_dst[idx] = rec_src[(layer * 4 + acc) * rec_elems + off];
    } else if (idx < total_rec + total_conv) {
        const long long j = idx - total_rec;
        const long long layer = j / conv_elems;
        const long long off = j % conv_elems;
        conv_dst[j] = conv_src[(layer * 4 + acc) * conv_elems + off];
    }
}

// -----------------------------------------------------------------------------
// W4A8 tensor-core grouped MoE prefill (official MXFP4 experts x MXFP8 activations)
// Arithmetic contract: one block-scaled m16n8k32 MMA per 32-wide k-block with a
// zero accumulator, FP32 k-block sums added in ascending k order.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t m5_e2m1_4_to_containers(uint16_t w) {
    return ((uint32_t)(w & 0xFu) << 2)
         | ((uint32_t)((w >> 4) & 0xFu) << 10)
         | ((uint32_t)((w >> 8) & 0xFu) << 18)
         | ((uint32_t)((w >> 12) & 0xFu) << 26);
}

__device__ __forceinline__ void m5_mma_mxf8_k32(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(0), "r"(sfb));
}

// Activation quantize: each warp handles 8 consecutive 32-element blocks (256
// elements) with a fully coalesced uint4 load per lane and a coalesced uint2
// e4m3 store per lane. Four lanes cooperate on each 32-block (2 shuffles for
// amax); K is required to be a multiple of 256 so blocks never cross a row.
extern "C" __global__ __launch_bounds__(256) void m5_act_quant_mxf8(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q,
    uint8_t* __restrict__ s, int rows, int K) {
    const int kb_row = K >> 5;
    const long long total_groups = static_cast<long long>(rows) * kb_row;
    const int gw = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const long long gbase = static_cast<long long>(gw) * 8;
    if (gbase >= total_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2;       // 0..7 within this warp's 8 groups
    const int sub = lane & 3;        // 0..3 chunk of 8 elements inside the group
    const long long group = gbase + grp;
    const long long row = group / kb_row;
    const int kb = static_cast<int>(group - row * kb_row);
    const __nv_bfloat16* src = x + row * K + static_cast<long long>(kb) * 32 + sub * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p2[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, 1e-4f);
    const float rawf = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(rawf);
    const int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + (((bits & 0x7FFFFFu) != 0) ? 1 : 0);
    const uint32_t se = static_cast<uint32_t>(e + 127);
    const float inv = __uint_as_float((254u - se) << 23);
    uint16_t pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lo = fminf(fmaxf(v[2 * i] * inv, -448.0f), 448.0f);
        float hi = fminf(fmaxf(v[2 * i + 1] * inv, -448.0f), 448.0f);
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pairs[i]) : "f"(hi), "f"(lo));
    }
    uint2 packed;
    packed.x = static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16);
    packed.y = static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16);
    *reinterpret_cast<uint2*>(q + row * K + static_cast<long long>(kb) * 32 + sub * 8) = packed;
    const uint32_t my_se = se;
    const uint32_t gathered = __shfl_sync(0xffffffffu, my_se, (lane < 8 ? lane : 0) * 4);
    if (lane < 8) {
        const long long sw_group = gbase + lane;
        if (sw_group < total_groups) {
            const long long sw_row = sw_group / kb_row;
            const int sw_kb = static_cast<int>(sw_group - sw_row * kb_row);
            s[sw_row * kb_row + sw_kb] = static_cast<uint8_t>(gathered);
        }
    }
}

// Stage one 128-K quad of activations for up to 64 routed pairs into shared memory.
__device__ __forceinline__ void m5_tc_stage(
    uint8_t* __restrict__ sq, uint32_t* __restrict__ ss,
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs,
    const int* __restrict__ srow, int cnt, int kq, int K, int nkb, int tid) {
    const int nblocks = min(4, nkb - 4 * kq);
    const int valid_bytes = nblocks * 32;
    for (int idx = tid; idx < 64 * 8; idx += 256) {
        const int s = idx >> 3;
        const int ch = idx & 7;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (s < cnt && ch * 16 < valid_bytes) {
            const uint8_t* src = q + static_cast<long long>(srow[s]) * K + kq * 128 + ch * 16;
            val = *reinterpret_cast<const uint4*>(src);
        }
        *reinterpret_cast<uint4*>(sq + s * 144 + ch * 16) = val;
    }
    if (tid < 64) {
        uint32_t sc = 0u;
        if (tid < cnt) {
            sc = *reinterpret_cast<const uint32_t*>(
                qs + static_cast<long long>(srow[tid]) * nkb + kq * 4);
        }
        ss[tid] = sc;
    }
}

// Up projection: rows=inter_local output rows, K=768, tile TT=64 pairs, 8 warps x 16 rows.
extern "C" __global__ __launch_bounds__(256) void m5_moe_up_mx4_tc(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ act, const int* __restrict__ flat_pairs,
    const int* __restrict__ tile_e, const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt, int n_tiles, int inter_local) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= n_tiles) return;
    const int e = tile_e[tile];
    const int start = tile_start[tile];
    const int cnt = tile_cnt[tile];
    const int base_row = (static_cast<int>(blockIdx.x) * 8 + warp) * 16;
    constexpr int K = 768;
    constexpr int NKB = 24;
    constexpr int KQUADS = 6;
    __shared__ __align__(16) uint8_t sq[64 * 144];
    __shared__ uint32_t ss[64];
    __shared__ int spair[64];
    __shared__ int srow[64];
    for (int s = tid; s < 64; s += 256) {
        const int pair = (s < cnt) ? flat_pairs[start + s] : 0;
        spair[s] = pair;
        srow[s] = pair / 10;
    }
    __syncthreads();
    const int ntv = (cnt + 7) >> 3;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    const long long wrow_stride = K / 2;
    const long long roff_lo = static_cast<long long>(e) * inter_local + base_row + g;
    const uint8_t* wlo_base = w1 + roff_lo * wrow_stride;
    const uint8_t* whi_base = w1 + (roff_lo + 8) * wrow_stride;
    const uint8_t* slo_base = w1_scale + roff_lo * NKB;
    const uint8_t* shi_base = w1_scale + (roff_lo + 8) * NKB;
    for (int kq = 0; kq < KQUADS; ++kq) {
        m5_tc_stage(sq, ss, hq, hs, srow, cnt, kq, K, NKB, tid);
        __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kb = kq * 4 + v;
            const uint16_t lo0 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 2 * t));
            const uint16_t lo1 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 8 + 2 * t));
            const uint16_t hi0 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 2 * t));
            const uint16_t hi1 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 8 + 2 * t));
            const uint32_t a0 = m5_e2m1_4_to_containers(lo0);
            const uint32_t a1 = m5_e2m1_4_to_containers(hi0);
            const uint32_t a2 = m5_e2m1_4_to_containers(lo1);
            const uint32_t a3 = m5_e2m1_4_to_containers(hi1);
            uint32_t sfa = 0u;
            if (t == 0) sfa = slo_base[kb];
            else if (t == 1) sfa = shi_base[kb];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < ntv) {
                    const int s = nt * 8 + g;
                    const uint8_t* brow = sq + s * 144 + v * 32;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(brow + 16 + 4 * t);
                    const uint32_t sfb = (t == 0) ? ((ss[s] >> (8 * v)) & 0xFFu) : 0u;
                    m5_mma_mxf8_k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = nt * 8 + 2 * t + (i & 1);
            if (s < cnt) {
                const int row = base_row + g + ((i >= 2) ? 8 : 0);
                const int pair = spair[s];
                act[static_cast<long long>(pair) * inter_local + row] =
                    __float2bfloat16_rn(clamped_relu2_f32(acc[nt][i], 16.0f));
            }
        }
        }
    }
}

__device__ __forceinline__ float m5_up_relu2_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(clamped_relu2_f32(v, 16.0f)));
}

// Same scale/inv math as m5_act_quant_mxf8 (power-of-two scale, exact). 
__device__ __forceinline__ void m5_quant_scale(float amax, float& inv, uint8_t& se) {
    amax = fmaxf(amax, 1e-4f);
    const float rawf = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(rawf);
    const int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + (((bits & 0x7FFFFFu) != 0) ? 1 : 0);
    const uint32_t sev = static_cast<uint32_t>(e + 127);
    se = static_cast<uint8_t>(sev);
    inv = __uint_as_float((254u - sev) << 23);
}

__device__ __forceinline__ uint8_t m5_f32_to_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
    return static_cast<uint8_t>(pair & 0xFFu);
}

// Fused up projection + MXFP8 activation quantization: same math as
// m5_moe_up_mx4_tc followed by m5_act_quant_mxf8 over the bf16-rounded
// clamped-relu2 outputs, but writes the e4m3 codes and ue8m0 scales directly
// (no bf16 moe_act round trip). 32 output rows per quantization block = one
// warp pair in the CTA; per-pair maxima are reduced across the warp pair
// through shared memory.
extern "C" __global__ __launch_bounds__(256) void m5_moe_up_mx4_tc_q(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w1_scale,
    uint8_t* __restrict__ aq, uint8_t* __restrict__ as,
    const int* __restrict__ flat_pairs, const int* __restrict__ tile_e,
    const int* __restrict__ tile_start, const int* __restrict__ tile_cnt,
    const int* __restrict__ meta, int inter_local) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.y);
    const int n_tiles = __ldg(meta + 1);
    if (tile >= n_tiles) return;
    const int e = tile_e[tile];
    const int start = tile_start[tile];
    const int cnt = tile_cnt[tile];
    const int base_row = (static_cast<int>(blockIdx.x) * 8 + warp) * 16;
    constexpr int K = 768;
    constexpr int NKB = 24;
    constexpr int KQUADS = 6;
    __shared__ __align__(16) uint8_t sq[64 * 144];
    __shared__ uint32_t ss[64];
    __shared__ int spair[64];
    __shared__ int srow[64];
    __shared__ float smax[8][64];
    __shared__ __align__(16) uint8_t smq[64 * 128];
    __shared__ uint8_t sms[64 * 4];
    for (int s = tid; s < 64; s += 256) {
        const int pair = (s < cnt) ? flat_pairs[start + s] : 0;
        spair[s] = pair;
        srow[s] = pair / 10;
    }
    __syncthreads();
    const int ntv = (cnt + 7) >> 3;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    const long long wrow_stride = K / 2;
    const long long roff_lo = static_cast<long long>(e) * inter_local + base_row + g;
    const uint8_t* wlo_base = w1 + roff_lo * wrow_stride;
    const uint8_t* whi_base = w1 + (roff_lo + 8) * wrow_stride;
    const uint8_t* slo_base = w1_scale + roff_lo * NKB;
    const uint8_t* shi_base = w1_scale + (roff_lo + 8) * NKB;
    for (int kq = 0; kq < KQUADS; ++kq) {
        m5_tc_stage(sq, ss, hq, hs, srow, cnt, kq, K, NKB, tid);
        __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kb = kq * 4 + v;
            const uint16_t lo0 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 2 * t));
            const uint16_t lo1 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 8 + 2 * t));
            const uint16_t hi0 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 2 * t));
            const uint16_t hi1 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 8 + 2 * t));
            const uint32_t a0 = m5_e2m1_4_to_containers(lo0);
            const uint32_t a1 = m5_e2m1_4_to_containers(hi0);
            const uint32_t a2 = m5_e2m1_4_to_containers(lo1);
            const uint32_t a3 = m5_e2m1_4_to_containers(hi1);
            uint32_t sfa = 0u;
            if (t == 0) sfa = slo_base[kb];
            else if (t == 1) sfa = shi_base[kb];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < ntv) {
                    const int s = nt * 8 + g;
                    const uint8_t* brow = sq + s * 144 + v * 32;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(brow + 16 + 4 * t);
                    const uint32_t sfb = (t == 0) ? ((ss[s] >> (8 * v)) & 0xFFu) : 0u;
                    m5_mma_mxf8_k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }
    // pass 1: per-warp max |bf16(relu2(acc))| for each pair slot
    for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntv) {
            const float v0 = m5_up_relu2_bf16(acc[nt][0]);
            const float v1 = m5_up_relu2_bf16(acc[nt][1]);
            const float v2 = m5_up_relu2_bf16(acc[nt][2]);
            const float v3 = m5_up_relu2_bf16(acc[nt][3]);
            float m0 = fmaxf(fabsf(v0), fabsf(v2));
            float m1 = fmaxf(fabsf(v1), fabsf(v3));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            if (g == 0) {
                smax[warp][nt * 8 + 2 * t] = m0;
                smax[warp][nt * 8 + 2 * t + 1] = m1;
            }
        }
    }
    __syncthreads();
    // pass 2: combine the warp pair's maxima, quantize, stage in shared
    const int widx = warp >> 1;
    const int row0 = warp * 16 + g;
    for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntv) {
            const int s0 = nt * 8 + 2 * t;
            const int s1 = s0 + 1;
            const float v0 = m5_up_relu2_bf16(acc[nt][0]);
            const float v1 = m5_up_relu2_bf16(acc[nt][1]);
            const float v2 = m5_up_relu2_bf16(acc[nt][2]);
            const float v3 = m5_up_relu2_bf16(acc[nt][3]);
            const float mx0 = fmaxf(smax[2 * widx][s0], smax[2 * widx + 1][s0]);
            const float mx1 = fmaxf(smax[2 * widx][s1], smax[2 * widx + 1][s1]);
            float inv0, inv1;
            uint8_t se0, se1;
            m5_quant_scale(mx0, inv0, se0);
            m5_quant_scale(mx1, inv1, se1);
            smq[s0 * 128 + row0] = m5_f32_to_e4m3(v0 * inv0);
            smq[s1 * 128 + row0] = m5_f32_to_e4m3(v1 * inv1);
            smq[s0 * 128 + row0 + 8] = m5_f32_to_e4m3(v2 * inv0);
            smq[s1 * 128 + row0 + 8] = m5_f32_to_e4m3(v3 * inv1);
            if ((warp & 1) == 0 && g == 0) {
                sms[s0 * 4 + widx] = se0;
                sms[s1 * 4 + widx] = se1;
            }
        }
    }
    __syncthreads();
    const int kb_groups = inter_local / 32;
    for (int idx = tid; idx < cnt * 8; idx += 256) {
        const int s = idx >> 3;
        const int ch = idx & 7;
        const int pair = spair[s];
        const uint4 v = *reinterpret_cast<const uint4*>(smq + s * 128 + ch * 16);
        *reinterpret_cast<uint4*>(
            aq + static_cast<long long>(pair) * inter_local + blockIdx.x * 128 + ch * 16) = v;
    }
    if (tid < cnt) {
        const int pair = spair[tid];
        const uint32_t sc = *reinterpret_cast<const uint32_t*>(sms + tid * 4);
        *reinterpret_cast<uint32_t*>(
            as + static_cast<long long>(pair) * kb_groups + blockIdx.x * 4) = sc;
    }
}

// Down projection: rows=768 output rows, K=k_local, tile TT=64 pairs, 8 warps x 16 rows.
extern "C" __global__ __launch_bounds__(256) void m5_moe_down_mx4_tc(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ wts, float* __restrict__ ytmp,
    const int* __restrict__ flat_pairs, const int* __restrict__ tile_e,
    const int* __restrict__ tile_start, const int* __restrict__ tile_cnt,
    const int* __restrict__ meta, int k_local) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.y);
    const int n_tiles = __ldg(meta + 1);
    if (tile >= n_tiles) return;
    const int e = tile_e[tile];
    const int start = tile_start[tile];
    const int cnt = tile_cnt[tile];
    const int base_row = (static_cast<int>(blockIdx.x) * 8 + warp) * 16;
    const int nkb = k_local / 32;
    const int kquads = nkb / 4;
    __shared__ __align__(16) uint8_t sq[64 * 144];
    __shared__ uint32_t ss[64];
    __shared__ int spair[64];
    __shared__ int srow[64];
    for (int s = tid; s < 64; s += 256) {
        const int pair = (s < cnt) ? flat_pairs[start + s] : 0;
        spair[s] = pair;
        srow[s] = pair;
    }
    __syncthreads();
    const int ntv = (cnt + 7) >> 3;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    const long long wrow_stride = k_local / 2;
    const long long roff_lo = static_cast<long long>(e) * 768 + base_row + g;
    const uint8_t* wlo_base = w2 + roff_lo * wrow_stride;
    const uint8_t* whi_base = w2 + (roff_lo + 8) * wrow_stride;
    const uint8_t* slo_base = w2_scale + roff_lo * nkb;
    const uint8_t* shi_base = w2_scale + (roff_lo + 8) * nkb;
    for (int kq = 0; kq < kquads; ++kq) {
        m5_tc_stage(sq, ss, aq, as, srow, cnt, kq, k_local, nkb, tid);
        __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kb = kq * 4 + v;
            const uint16_t lo0 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 2 * t));
            const uint16_t lo1 = __ldg(reinterpret_cast<const uint16_t*>(wlo_base + kb * 16 + 8 + 2 * t));
            const uint16_t hi0 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 2 * t));
            const uint16_t hi1 = __ldg(reinterpret_cast<const uint16_t*>(whi_base + kb * 16 + 8 + 2 * t));
            const uint32_t a0 = m5_e2m1_4_to_containers(lo0);
            const uint32_t a1 = m5_e2m1_4_to_containers(hi0);
            const uint32_t a2 = m5_e2m1_4_to_containers(lo1);
            const uint32_t a3 = m5_e2m1_4_to_containers(hi1);
            uint32_t sfa = 0u;
            if (t == 0) sfa = slo_base[kb];
            else if (t == 1) sfa = shi_base[kb];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < ntv) {
                    const int s = nt * 8 + g;
                    const uint8_t* brow = sq + s * 144 + v * 32;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(brow + 16 + 4 * t);
                    const uint32_t sfb = (t == 0) ? ((ss[s] >> (8 * v)) & 0xFFu) : 0u;
                    m5_mma_mxf8_k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = nt * 8 + 2 * t + (i & 1);
            if (s < cnt) {
                const int row = base_row + g + ((i >= 2) ? 8 : 0);
                const int pair = spair[s];
                ytmp[static_cast<long long>(pair) * 768 + row] = acc[nt][i] * wts[pair];
            }
        }
        }
    }
}

// -----------------------------------------------------------------------------
// Prefill DSA attention (dense prefix, T >= threshold): f16 tensor-core
// flash-style kernel. Each CTA handles 96 rows = Br_t query tokens x Q_HEADS
// (token-major), one 32-key tile at a time, with online softmax in registers.
// K dot products are split into the two 128-dim scale halves (each multiplied
// by that key's f32 scale after the MMA); V is staged unscaled (e4m3 -> f16 is
// exact) and probabilities are multiplied by vs[key][dim-group] before being
// packed into the two group-specific P fragments.
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned m5_bf16x2_to_f16x2(unsigned b) {
    const float lo = __uint_as_float((b & 0xFFFFu) << 16);
    const float hi = __uint_as_float(b & 0xFFFF0000u);
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}

__device__ __forceinline__ uint4 m5_e4m3x8_to_f16x8(const uint8_t* p) {
    uint4 v;
    const uint16_t b0 = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t b1 = *reinterpret_cast<const uint16_t*>(p + 2);
    const uint16_t b2 = *reinterpret_cast<const uint16_t*>(p + 4);
    const uint16_t b3 = *reinterpret_cast<const uint16_t*>(p + 6);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v.x) : "h"(b0));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v.y) : "h"(b1));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v.z) : "h"(b2));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v.w) : "h"(b3));
    return v;
}

__device__ __forceinline__ void m5_mma_f16_k16(
    float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void m5_ldm_x4(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void m5_ldm_x4_trans(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

extern "C" __global__ __launch_bounds__(192, 1) void m5_dsa_attention_tc(
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
    int pos0, int Tdense, int Q_HEADS, int QKV_STRIDE, int OUT_STRIDE) {
    constexpr int HD = 256;
    constexpr int BC = 32;
    const int g = Q_HEADS;
    const int Br_t = 96 / g;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid = static_cast<int>(threadIdx.x);
    const int t0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * Br_t;
    const int kmax = min(pos0 + min(t0 + Br_t - 1, Tdense - 1), pos0 + Tdense - 1);
    __shared__ __align__(16) __half Ks[BC * HD];
    __shared__ __align__(16) __half Vs[BC * HD];
    __shared__ float sks[BC * 2];
    __shared__ float svs[BC * 2];
    const int rr0 = 16 * warp + (lane >> 2);
    const int rr1 = rr0 + 8;
    const int ttok0 = t0 + rr0 / g;
    const int ttok1 = t0 + rr1 / g;
    const int hed0 = rr0 % g;
    const int hed1 = rr1 % g;
    const int ctok0 = min(ttok0, Tdense - 1);
    const int ctok1 = min(ttok1, Tdense - 1);
    const long long qb0 = static_cast<long long>(ctok0) * QKV_STRIDE + hed0 * HD;
    const long long qb1 = static_cast<long long>(ctok1) * QKV_STRIDE + hed1 * HD;
    const int qpos0 = pos0 + ttok0;
    const int qpos1 = pos0 + ttok1;
    unsigned qf[HD / 16][4];
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * (lane & 3);
        const __nv_bfloat16* q0 = qkv + qb0 + doff;
        const __nv_bfloat16* q1 = qkv + qb1 + doff;
        qf[ks][0] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0));
        qf[ks][1] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q1));
        qf[ks][2] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0 + 8));
        qf[ks][3] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q1 + 8));
    }
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    constexpr float rsqrt_hd = 1.0f / 16.0f;
    for (int s0 = 0; s0 <= kmax; s0 += BC) {
        __syncthreads();
        for (int c = tid; c < BC * (HD >> 3); c += 192) {
            const int key = c / (HD >> 3);
            const int chunk = c % (HD >> 3);
            const int gkey = s0 + key;
            uint4 kk = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gkey <= kmax) {
                kk = m5_e4m3x8_to_f16x8(kc + static_cast<long long>(gkey) * HD + chunk * 8);
                vv = m5_e4m3x8_to_f16x8(vc + static_cast<long long>(gkey) * HD + chunk * 8);
            }
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            *reinterpret_cast<uint4*>(Ks + key * HD + (cs << 3)) = kk;
            *reinterpret_cast<uint4*>(Vs + key * HD + (cs << 3)) = vv;
        }
        if (tid < BC) {
            const int gkey = s0 + tid;
            if (gkey <= kmax) {
                sks[tid * 2] = ksc[gkey * 2];
                sks[tid * 2 + 1] = ksc[gkey * 2 + 1];
                svs[tid * 2] = vsc[gkey * 2];
                svs[tid * 2 + 1] = vsc[gkey * 2 + 1];
            } else {
                sks[tid * 2] = 0.f; sks[tid * 2 + 1] = 0.f;
                svs[tid * 2] = 0.f; svs[tid * 2 + 1] = 0.f;
            }
        }
        __syncthreads();
        float s0a[4][4], s1a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) { s0a[j][e] = 0.f; s1a[j][e] = 0.f; }
        for (int ks = 0; ks < HD / 16; ++ks) {
            const bool hi = (ks >= 8);
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(Ks + lkey * HD + (cs << 3)));
                unsigned r0, r1, r2, r3;
                m5_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                const unsigned (&qa)[4] = qf[ks];
                if (hi) {
                    m5_mma_f16_k16(s1a[2 * j2], qa, ba);
                    m5_mma_f16_k16(s1a[2 * j2 + 1], qa, bb);
                } else {
                    m5_mma_f16_k16(s0a[2 * j2], qa, ba);
                    m5_mma_f16_k16(s0a[2 * j2 + 1], qa, bb);
                }
            }
        }
        float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int kl = 8 * j + 2 * (lane & 3) + (e & 1);
                const float v0 = s0a[j][e] * sks[kl * 2];
                const float v1 = s1a[j][e] * sks[kl * 2 + 1];
                float v = (v0 + v1) * rsqrt_hd;
                const int gkey = s0 + kl;
                const int qp = (e < 2) ? qpos0 : qpos1;
                if (gkey > qp) v = -1e30f;
                s0a[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p =
                    (s0a[j][e] > -1e29f) ? __expf(s0a[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s0a[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        unsigned pa0[2][4], pa1[2][4];
        for (int kq = 0; kq < 2; ++kq) {
            const int j0 = 2 * kq, j1 = 2 * kq + 1;
            const int kl0 = 8 * j0 + 2 * (lane & 3);
            const int kl1 = 8 * j1 + 2 * (lane & 3);
            {
                __half2 a = __floats2half2_rn(s0a[j0][0] * svs[kl0 * 2], s0a[j0][1] * svs[(kl0 + 1) * 2]);
                __half2 b = __floats2half2_rn(s0a[j0][2] * svs[kl0 * 2], s0a[j0][3] * svs[(kl0 + 1) * 2]);
                __half2 c = __floats2half2_rn(s0a[j1][0] * svs[kl1 * 2], s0a[j1][1] * svs[(kl1 + 1) * 2]);
                __half2 d = __floats2half2_rn(s0a[j1][2] * svs[kl1 * 2], s0a[j1][3] * svs[(kl1 + 1) * 2]);
                pa0[kq][0] = *reinterpret_cast<unsigned*>(&a);
                pa0[kq][1] = *reinterpret_cast<unsigned*>(&b);
                pa0[kq][2] = *reinterpret_cast<unsigned*>(&c);
                pa0[kq][3] = *reinterpret_cast<unsigned*>(&d);
            }
            {
                __half2 a = __floats2half2_rn(s0a[j0][0] * svs[kl0 * 2 + 1], s0a[j0][1] * svs[(kl0 + 1) * 2 + 1]);
                __half2 b = __floats2half2_rn(s0a[j0][2] * svs[kl0 * 2 + 1], s0a[j0][3] * svs[(kl0 + 1) * 2 + 1]);
                __half2 c = __floats2half2_rn(s0a[j1][0] * svs[kl1 * 2 + 1], s0a[j1][1] * svs[(kl1 + 1) * 2 + 1]);
                __half2 d = __floats2half2_rn(s0a[j1][2] * svs[kl1 * 2 + 1], s0a[j1][3] * svs[(kl1 + 1) * 2 + 1]);
                pa1[kq][0] = *reinterpret_cast<unsigned*>(&a);
                pa1[kq][1] = *reinterpret_cast<unsigned*>(&b);
                pa1[kq][2] = *reinterpret_cast<unsigned*>(&c);
                pa1[kq][3] = *reinterpret_cast<unsigned*>(&d);
            }
        }
#pragma unroll
        for (int kq = 0; kq < 2; ++kq) {
#pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * kq + lane;            ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * kq + 8 + lane - 8;    ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * kq + lane - 16;       ldim = 16 * jn + 8; }
                else                { lkey = 16 * kq + 8 + lane - 24;   ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(Vs + lkey * HD + (cs << 3)));
                unsigned r0, r1, r2, r3;
                m5_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                const unsigned (&pa)[4] = (jn < 8) ? pa0[kq] : pa1[kq];
                m5_mma_f16_k16(o[2 * jn], pa, ba);
                m5_mma_f16_k16(o[2 * jn + 1], pa, bb);
            }
        }
    }
    const float il0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float il1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    if (ttok0 < Tdense) {
        const long long ob = static_cast<long long>(ttok0) * OUT_STRIDE + hed0 * HD;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            __nv_bfloat162 p = __floats2bfloat162_rn(o[j][0] * il0, o[j][1] * il0);
            *reinterpret_cast<__nv_bfloat162*>(out + ob + 8 * j + 2 * (lane & 3)) = p;
        }
    }
    if (ttok1 < Tdense) {
        const long long ob = static_cast<long long>(ttok1) * OUT_STRIDE + hed1 * HD;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            __nv_bfloat162 p = __floats2bfloat162_rn(o[j][2] * il1, o[j][3] * il1);
            *reinterpret_cast<__nv_bfloat162*>(out + ob + 8 * j + 2 * (lane & 3)) = p;
        }
    }
}

// Sparse DSA attention (positions >= 2048, prefill): one warp per query token,
// all Q_HEADS (8 or 16) in the mma M rows, gathering the token's selected keys
// tile by tile into the same swizzled f16 shared layout as the dense kernel.
extern "C" __global__ __launch_bounds__(32) void m5_dsa_attention_tc_sparse(
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ selected,
    const int* __restrict__ counts, __nv_bfloat16* __restrict__ out,
    int pos0, int Tsparse, int Q_HEADS, int QKV_STRIDE, int OUT_STRIDE) {
    constexpr int HD = 256;
    constexpr int BC = 32;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= Tsparse) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2;
    const int tt4 = lane & 3;
    const int pos = pos0 + t;
    int total_k = counts[t];
    if (total_k < 0) total_k = 0;
    if (total_k > 2048) total_k = 2048;
    const int* sel = selected + static_cast<long long>(t) * 2048;
    __shared__ __align__(16) __half Ks[BC * HD];
    __shared__ __align__(16) __half Vs[BC * HD];
    __shared__ float sks[BC * 2];
    __shared__ float svs[BC * 2];
    __shared__ int svalid[BC];
    __shared__ int sind[BC];
    const int h0 = g;
    const int h1 = g + 8;
    const bool has_h1 = (h1 < Q_HEADS);
    const long long qb0 = static_cast<long long>(t) * QKV_STRIDE + h0 * HD;
    const long long qb1 = static_cast<long long>(t) * QKV_STRIDE + h1 * HD;
    unsigned qf[HD / 16][4];
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * tt4;
        const __nv_bfloat16* q0 = qkv + qb0 + doff;
        qf[ks][0] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0));
        qf[ks][2] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0 + 8));
        if (has_h1) {
            const __nv_bfloat16* q1 = qkv + qb1 + doff;
            qf[ks][1] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q1));
            qf[ks][3] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q1 + 8));
        } else {
            qf[ks][1] = 0u;
            qf[ks][3] = 0u;
        }
    }
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    constexpr float rsqrt_hd = 1.0f / 16.0f;
    for (int s0 = 0; s0 < total_k; s0 += BC) {
        __syncwarp();
        if (lane < BC) {
            const int k = s0 + lane;
            int p = -1;
            if (k < total_k) {
                const int cand = sel[k];
                if (cand >= 0 && cand <= pos) p = cand;
            }
            sind[lane] = p;
            svalid[lane] = (p >= 0) ? 1 : 0;
            if (p >= 0) {
                sks[lane * 2] = ksc[p * 2];
                sks[lane * 2 + 1] = ksc[p * 2 + 1];
                svs[lane * 2] = vsc[p * 2];
                svs[lane * 2 + 1] = vsc[p * 2 + 1];
            } else {
                sks[lane * 2] = 0.f; sks[lane * 2 + 1] = 0.f;
                svs[lane * 2] = 0.f; svs[lane * 2 + 1] = 0.f;
            }
        }
        __syncwarp();
        for (int c = lane; c < BC * (HD >> 3); c += 32) {
            const int key = c / (HD >> 3);
            const int chunk = c % (HD >> 3);
            const int p = sind[key];
            uint4 kk = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (p >= 0) {
                kk = m5_e4m3x8_to_f16x8(kc + static_cast<long long>(p) * HD + chunk * 8);
                vv = m5_e4m3x8_to_f16x8(vc + static_cast<long long>(p) * HD + chunk * 8);
            }
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            *reinterpret_cast<uint4*>(Ks + key * HD + (cs << 3)) = kk;
            *reinterpret_cast<uint4*>(Vs + key * HD + (cs << 3)) = vv;
        }
        __syncwarp();
        float s0a[4][4], s1a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) { s0a[j][e] = 0.f; s1a[j][e] = 0.f; }
        for (int ks = 0; ks < HD / 16; ++ks) {
            const bool hi = (ks >= 8);
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * j2 + lane;          ldim = 16 * ks; }
                else if (lane < 16) { lkey = 16 * j2 + lane - 8;      ldim = 16 * ks + 8; }
                else if (lane < 24) { lkey = 16 * j2 + 8 + lane - 16; ldim = 16 * ks; }
                else                { lkey = 16 * j2 + 8 + lane - 24; ldim = 16 * ks + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(Ks + lkey * HD + (cs << 3)));
                unsigned r0, r1, r2, r3;
                m5_ldm_x4(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                const unsigned (&qa)[4] = qf[ks];
                if (hi) {
                    m5_mma_f16_k16(s1a[2 * j2], qa, ba);
                    m5_mma_f16_k16(s1a[2 * j2 + 1], qa, bb);
                } else {
                    m5_mma_f16_k16(s0a[2 * j2], qa, ba);
                    m5_mma_f16_k16(s0a[2 * j2 + 1], qa, bb);
                }
            }
        }
        float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int kl = 8 * j + 2 * tt4 + (e & 1);
                const float v0 = s0a[j][e] * sks[kl * 2];
                const float v1 = s1a[j][e] * sks[kl * 2 + 1];
                float v = (v0 + v1) * rsqrt_hd;
                if (!svalid[kl]) v = -1e30f;
                s0a[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
        const bool any0 = mx0 > -1e29f, any1 = mx1 > -1e29f;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (any0 && m0 > -1e29f) ? __expf(m0 - mn0) : (any0 ? 0.f : 1.f);
        const float al1 = (any1 && m1 > -1e29f) ? __expf(m1 - mn1) : (any1 ? 0.f : 1.f);
        float su0 = 0.f, su1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p =
                    (s0a[j][e] > -1e29f) ? __expf(s0a[j][e] - (e < 2 ? mn0 : mn1)) : 0.f;
                s0a[j][e] = p;
                if (e < 2) su0 += p; else su1 += p;
            }
        }
        su0 += __shfl_xor_sync(~0u, su0, 1); su0 += __shfl_xor_sync(~0u, su0, 2);
        su1 += __shfl_xor_sync(~0u, su1, 1); su1 += __shfl_xor_sync(~0u, su1, 2);
        l0 = l0 * al0 + su0; m0 = mn0;
        l1 = l1 * al1 + su1; m1 = mn1;
        if (al0 != 1.0f) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
        }
        if (al1 != 1.0f) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
        }
        unsigned pa0[2][4], pa1[2][4];
        for (int kq = 0; kq < 2; ++kq) {
            const int j0 = 2 * kq, j1 = 2 * kq + 1;
            const int kl0 = 8 * j0 + 2 * tt4;
            const int kl1 = 8 * j1 + 2 * tt4;
            {
                __half2 a = __floats2half2_rn(s0a[j0][0] * svs[kl0 * 2], s0a[j0][1] * svs[(kl0 + 1) * 2]);
                __half2 b = __floats2half2_rn(s0a[j0][2] * svs[kl0 * 2], s0a[j0][3] * svs[(kl0 + 1) * 2]);
                __half2 c = __floats2half2_rn(s0a[j1][0] * svs[kl1 * 2], s0a[j1][1] * svs[(kl1 + 1) * 2]);
                __half2 d = __floats2half2_rn(s0a[j1][2] * svs[kl1 * 2], s0a[j1][3] * svs[(kl1 + 1) * 2]);
                pa0[kq][0] = *reinterpret_cast<unsigned*>(&a);
                pa0[kq][1] = *reinterpret_cast<unsigned*>(&b);
                pa0[kq][2] = *reinterpret_cast<unsigned*>(&c);
                pa0[kq][3] = *reinterpret_cast<unsigned*>(&d);
            }
            {
                __half2 a = __floats2half2_rn(s0a[j0][0] * svs[kl0 * 2 + 1], s0a[j0][1] * svs[(kl0 + 1) * 2 + 1]);
                __half2 b = __floats2half2_rn(s0a[j0][2] * svs[kl0 * 2 + 1], s0a[j0][3] * svs[(kl0 + 1) * 2 + 1]);
                __half2 c = __floats2half2_rn(s0a[j1][0] * svs[kl1 * 2 + 1], s0a[j1][1] * svs[(kl1 + 1) * 2 + 1]);
                __half2 d = __floats2half2_rn(s0a[j1][2] * svs[kl1 * 2 + 1], s0a[j1][3] * svs[(kl1 + 1) * 2 + 1]);
                pa1[kq][0] = *reinterpret_cast<unsigned*>(&a);
                pa1[kq][1] = *reinterpret_cast<unsigned*>(&b);
                pa1[kq][2] = *reinterpret_cast<unsigned*>(&c);
                pa1[kq][3] = *reinterpret_cast<unsigned*>(&d);
            }
        }
#pragma unroll
        for (int kq = 0; kq < 2; ++kq) {
#pragma unroll
            for (int jn = 0; jn < HD / 16; ++jn) {
                int lkey, ldim;
                if (lane < 8)       { lkey = 16 * kq + lane;            ldim = 16 * jn; }
                else if (lane < 16) { lkey = 16 * kq + 8 + lane - 8;    ldim = 16 * jn; }
                else if (lane < 24) { lkey = 16 * kq + lane - 16;       ldim = 16 * jn + 8; }
                else                { lkey = 16 * kq + 8 + lane - 24;   ldim = 16 * jn + 8; }
                const int chunk = ldim >> 3;
                const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
                const unsigned addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(Vs + lkey * HD + (cs << 3)));
                unsigned r0, r1, r2, r3;
                m5_ldm_x4_trans(r0, r1, r2, r3, addr);
                const unsigned ba[2] = {r0, r1}, bb[2] = {r2, r3};
                const unsigned (&pa)[4] = (jn < 8) ? pa0[kq] : pa1[kq];
                m5_mma_f16_k16(o[2 * jn], pa, ba);
                m5_mma_f16_k16(o[2 * jn + 1], pa, bb);
            }
        }
    }
    const float il0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float il1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    {
        const long long ob = static_cast<long long>(t) * OUT_STRIDE + h0 * HD;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            __nv_bfloat162 p = __floats2bfloat162_rn(o[j][0] * il0, o[j][1] * il0);
            *reinterpret_cast<__nv_bfloat162*>(out + ob + 8 * j + 2 * tt4) = p;
        }
    }
    if (has_h1) {
        const long long ob = static_cast<long long>(t) * OUT_STRIDE + h1 * HD;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            __nv_bfloat162 p = __floats2bfloat162_rn(o[j][2] * il1, o[j][3] * il1);
            *reinterpret_cast<__nv_bfloat162*>(out + ob + 8 * j + 2 * tt4) = p;
        }
    }
}


// Q_HEADS=8 specialized sparse DSA attention (TP2): same math and layout as
// m5_dsa_attention_tc_sparse, but (a) uses BC=16 keys per shared-memory tile
// (16 KB for Ks+Vs instead of 34.6 KB) and (b) drops the never-used second
// head group (h+8) from Q registers, FP16 accumulators, softmax and the
// output array. The m16n8k16 MMA still has 16 rows (rows 8..15 feed zeros),
// but the persistent register footprint drops from 255 (capped) to ~150, so
// far more one-warp blocks fit per SM.
__device__ __forceinline__ void m5_mma_f16_k16_h0(
    float& c0, float& c1, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    float d0, d1, d2, d3;
    const unsigned z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(0.0f), "f"(0.0f));
    c0 = d0;
    c1 = d1;
}

extern "C" __global__ __launch_bounds__(32) void m5_dsa_attention_tc_sparse_q8(
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ selected,
    const int* __restrict__ counts, __nv_bfloat16* __restrict__ out,
    int pos0, int Tsparse, int Q_HEADS, int QKV_STRIDE, int OUT_STRIDE) {
    constexpr int HD = 256;
    constexpr int BC = 16;
    (void)Q_HEADS;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= Tsparse) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2;
    const int tt4 = lane & 3;
    const int pos = pos0 + t;
    int total_k = counts[t];
    if (total_k < 0) total_k = 0;
    if (total_k > 2048) total_k = 2048;
    const int* sel = selected + static_cast<long long>(t) * 2048;
    __shared__ __align__(16) __half Ks[BC * HD];
    __shared__ __align__(16) __half Vs[BC * HD];
    __shared__ float sks[BC * 2];
    __shared__ float svs[BC * 2];
    __shared__ int svalid[BC];
    __shared__ int sind[BC];
    const int h0 = g;
    const long long qb0 = static_cast<long long>(t) * QKV_STRIDE + h0 * HD;
    unsigned qf0[HD / 16], qf2[HD / 16];
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int doff = 16 * ks + 2 * tt4;
        const __nv_bfloat16* q0 = qkv + qb0 + doff;
        qf0[ks] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0));
        qf2[ks] = m5_bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(q0 + 8));
    }
    float o[HD / 8][2];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; }
    float m0 = -1e30f, l0 = 0.f;
    constexpr float rsqrt_hd = 1.0f / 16.0f;
    for (int s0i = 0; s0i < total_k; s0i += BC) {
        __syncwarp();
        if (lane < BC) {
            const int k = s0i + lane;
            int p = -1;
            if (k < total_k) {
                const int cand = sel[k];
                if (cand >= 0 && cand <= pos) p = cand;
            }
            sind[lane] = p;
            svalid[lane] = (p >= 0) ? 1 : 0;
            if (p >= 0) {
                sks[lane * 2] = ksc[p * 2];
                sks[lane * 2 + 1] = ksc[p * 2 + 1];
                svs[lane * 2] = vsc[p * 2];
                svs[lane * 2 + 1] = vsc[p * 2 + 1];
            } else {
                sks[lane * 2] = 0.f; sks[lane * 2 + 1] = 0.f;
                svs[lane * 2] = 0.f; svs[lane * 2 + 1] = 0.f;
            }
        }
        __syncwarp();
        for (int c = lane; c < BC * (HD >> 3); c += 32) {
            const int key = c / (HD >> 3);
            const int chunk = c % (HD >> 3);
            const int p = sind[key];
            uint4 kk = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (p >= 0) {
                kk = m5_e4m3x8_to_f16x8(kc + static_cast<long long>(p) * HD + chunk * 8);
                vv = m5_e4m3x8_to_f16x8(vc + static_cast<long long>(p) * HD + chunk * 8);
            }
            const int cs = (chunk & 24) | ((chunk & 7) ^ (key & 7));
            *reinterpret_cast<uint4*>(Ks + key * HD + (cs << 3)) = kk;
            *reinterpret_cast<uint4*>(Vs + key * HD + (cs << 3)) = vv;
        }
        __syncwarp();
        float sa[2][2], sb[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) { sa[j][e] = 0.f; sb[j][e] = 0.f; }
        for (int ks = 0; ks < HD / 16; ++ks) {
            const bool hi = (ks >= 8);
            int lkey, ldim;
            if (lane < 8)       { lkey = lane;                 ldim = 16 * ks; }
            else if (lane < 16) { lkey = lane - 8;             ldim = 16 * ks + 8; }
            else if (lane < 24) { lkey = 8 + lane - 16;        ldim = 16 * ks; }
            else                { lkey = 8 + lane - 24;        ldim = 16 * ks + 8; }
            const int chunk = ldim >> 3;
            const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
            const unsigned addr =
                static_cast<unsigned>(__cvta_generic_to_shared(Ks + lkey * HD + (cs << 3)));
            unsigned r0, r1, r2, r3;
            m5_ldm_x4(r0, r1, r2, r3, addr);
            if (hi) {
                m5_mma_f16_k16_h0(sb[0][0], sb[0][1], qf0[ks], qf2[ks], r0, r1);
                m5_mma_f16_k16_h0(sb[1][0], sb[1][1], qf0[ks], qf2[ks], r2, r3);
            } else {
                m5_mma_f16_k16_h0(sa[0][0], sa[0][1], qf0[ks], qf2[ks], r0, r1);
                m5_mma_f16_k16_h0(sa[1][0], sa[1][1], qf0[ks], qf2[ks], r2, r3);
            }
        }
        float mx = -1e30f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int kl = 8 * j + 2 * tt4 + e;
                const float v0 = sa[j][e] * sks[kl * 2];
                const float v1 = sb[j][e] * sks[kl * 2 + 1];
                float v = (v0 + v1) * rsqrt_hd;
                if (!svalid[kl]) v = -1e30f;
                sa[j][e] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
        const bool any = mx > -1e29f;
        const float mn = fmaxf(m0, mx);
        const float al = (any && m0 > -1e29f) ? __expf(m0 - mn) : (any ? 0.f : 1.f);
        float su = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float p = (sa[j][e] > -1e29f) ? __expf(sa[j][e] - mn) : 0.f;
                sa[j][e] = p;
                su += p;
            }
        }
        su += __shfl_xor_sync(~0u, su, 1);
        su += __shfl_xor_sync(~0u, su, 2);
        l0 = l0 * al + su;
        m0 = mn;
        if (al != 1.0f) {
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) { o[j][0] *= al; o[j][1] *= al; }
        }
        const int kl0 = 2 * tt4;
        const int kl1 = 8 + 2 * tt4;
        unsigned p0_a0, p0_a2, p1_a0, p1_a2;
        {
            __half2 a = __floats2half2_rn(sa[0][0] * svs[kl0 * 2], sa[0][1] * svs[(kl0 + 1) * 2]);
            __half2 c = __floats2half2_rn(sa[1][0] * svs[kl1 * 2], sa[1][1] * svs[(kl1 + 1) * 2]);
            __half2 b = __floats2half2_rn(sa[0][0] * svs[kl0 * 2 + 1], sa[0][1] * svs[(kl0 + 1) * 2 + 1]);
            __half2 d = __floats2half2_rn(sa[1][0] * svs[kl1 * 2 + 1], sa[1][1] * svs[(kl1 + 1) * 2 + 1]);
            p0_a0 = *reinterpret_cast<unsigned*>(&a);
            p0_a2 = *reinterpret_cast<unsigned*>(&c);
            p1_a0 = *reinterpret_cast<unsigned*>(&b);
            p1_a2 = *reinterpret_cast<unsigned*>(&d);
        }
#pragma unroll
        for (int jn = 0; jn < HD / 16; ++jn) {
            int lkey, ldim;
            if (lane < 8)       { lkey = lane;            ldim = 16 * jn; }
            else if (lane < 16) { lkey = lane;            ldim = 16 * jn; }
            else if (lane < 24) { lkey = lane - 16;       ldim = 16 * jn + 8; }
            else                { lkey = 8 + lane - 24;   ldim = 16 * jn + 8; }
            const int chunk = ldim >> 3;
            const int cs = (chunk & 24) | ((chunk & 7) ^ (lkey & 7));
            const unsigned addr =
                static_cast<unsigned>(__cvta_generic_to_shared(Vs + lkey * HD + (cs << 3)));
            unsigned r0, r1, r2, r3;
            m5_ldm_x4_trans(r0, r1, r2, r3, addr);
            const unsigned pa0 = (jn < 8) ? p0_a0 : p1_a0;
            const unsigned pa2 = (jn < 8) ? p0_a2 : p1_a2;
            m5_mma_f16_k16_h0(o[2 * jn][0], o[2 * jn][1], pa0, pa2, r0, r1);
            m5_mma_f16_k16_h0(o[2 * jn + 1][0], o[2 * jn + 1][1], pa0, pa2, r2, r3);
        }
    }
    const float il0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const long long ob = static_cast<long long>(t) * OUT_STRIDE + h0 * HD;
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        __nv_bfloat162 p = __floats2bfloat162_rn(o[j][0] * il0, o[j][1] * il0);
        *reinterpret_cast<__nv_bfloat162*>(out + ob + 8 * j + 2 * tt4) = p;
    }
}

// -----------------------------------------------------------------------------
// BF16 prefill GEMM for the bf16 latent projections (gate / down_proj / up_proj):
//   out[token][row] = X[t][K] @ W[N][K]^T, bf16 x bf16 -> f32 accumulate.
// Tile 128 rows x 128 tokens, 512 threads (two 8-warp token groups), 64-wide
// K chunks staged in shared with padded stride 72 bf16 (bank-conflict free for
// both the A and B fragment loads). Modes: 0 bf16 store, 1 bf16 clamped-relu2,
// 2 bf16 add, 3 f32 store.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void m5_mma_bf16_k16(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ __launch_bounds__(512, 2) void m5_bf16_gemm_tc(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int t_total, int N, int K, int out_stride, int mode) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.x) * 128;
    const int ntok = min(128, t_total - t0);
    if (ntok <= 0) return;
    const int row_tile0 = static_cast<int>(blockIdx.y) * 128;
    const int tok_group = warp >> 3;
    const int wrow_grp = warp & 7;
    const int rlocal = wrow_grp * 16;
    const int gtok = tok_group * 64;
    const int gt_cnt = max(0, min(64, ntok - gtok));
    const int ntv = (gt_cnt + 7) >> 3;
    constexpr int STRIDE = 72;  // 64 bf16 + 8 pad
    __shared__ __align__(16) __nv_bfloat16 sA[128 * STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sB[128 * STRIDE];
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    const __nv_bfloat16* wbase = w + static_cast<long long>(row_tile0) * K;
    for (int k0 = 0; k0 < K; k0 += 64) {
        for (int idx = tid; idx < 128 * 8; idx += 512) {
            const int r = idx >> 3;
            const int ch = idx & 7;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (row_tile0 + r < N) {
                va = *reinterpret_cast<const uint4*>(
                    wbase + static_cast<long long>(r) * K + k0 + ch * 8);
            }
            *reinterpret_cast<uint4*>(sA + r * STRIDE + ch * 8) = va;
            uint4 vb = make_uint4(0u, 0u, 0u, 0u);
            if (r < ntok) {
                vb = *reinterpret_cast<const uint4*>(
                    x + static_cast<long long>(t0 + r) * K + k0 + ch * 8);
            }
            *reinterpret_cast<uint4*>(sB + r * STRIDE + ch * 8) = vb;
        }
        __syncthreads();
        const int rlo = rlocal + g;
        const int rhi = rlo + 8;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kb = kk * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + rlo * STRIDE + kb + 2 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + rhi * STRIDE + kb + 2 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + rlo * STRIDE + kb + 8 + 2 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + rhi * STRIDE + kb + 8 + 2 * t);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int tr = gtok + nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + tr * STRIDE + kb + 2 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + tr * STRIDE + kb + 8 + 2 * t);
                m5_mma_bf16_k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + gtok + nt * 8 + 2 * t + (i & 1);
            const int row = row_tile0 + rlocal + g + ((i >= 2) ? 8 : 0);
            if (tok < t0 + ntok && row < N) {
                if (mode == 3) {
                    reinterpret_cast<float*>(out)[static_cast<long long>(tok) * out_stride + row] = acc[nt][i];
                } else {
                    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
                    const long long idx = static_cast<long long>(tok) * out_stride + row;
                    float v = acc[nt][i];
                    if (mode == 1) v = clamped_relu2_f32(v, 16.0f);
                    else if (mode == 2) v = __bfloat162float(o[idx]) + v;
                    o[idx] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// Generic MXFP8 prefill GEMM (MXFP8 weights x MXFP8 activations):
//   out[token][row] = X[t][K] @ W[N][K]^T, with fused bf16 epilogue mode.
__device__ __forceinline__ void m5_mma_mxf8_e4e4_k32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(0), "r"(sfb));
}

// CTA tile: 128 weight rows x 128 tokens, 512 threads (16 warps) split into two
// 8-warp token groups; each warp owns 16 rows and one 64-token half (8 n-tiles,
// 32 f32 acc) so two CTAs fit per SM (32 warps). Weights are staged once per
// k-quad into shared with coalesced uint4 loads and reused by both token groups;
// activations stage into the other shared slab. Grid: x = token tile
// (fast-varying), y = weight-row tile, so token tiles sharing a weight slab
// are co-scheduled through L2.
extern "C" __global__ __launch_bounds__(512, 2) void m5_mxf8_gemm_tc(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    __nv_bfloat16* __restrict__ out, int t_total, int N, int K,
    int out_stride, int mode) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.x) * 128;
    const int ntok = min(128, t_total - t0);
    if (ntok <= 0) return;
    const int nkb = K >> 5;
    const int kquads = nkb >> 2;
    const int row_tile0 = static_cast<int>(blockIdx.y) * 128;
    const int tok_group = warp >> 3;          // 0 or 1
    const int wrow_grp = warp & 7;            // 0..7
    const int rlocal = wrow_grp * 16;
    const int gtok = tok_group * 64;
    const int gt_cnt = max(0, min(64, ntok - gtok));
    const int ntv = (gt_cnt + 7) >> 3;
    __shared__ __align__(16) uint8_t sq[128 * 144];
    __shared__ __align__(16) uint8_t sw[128 * 144];
    __shared__ uint32_t ss[128];
    __shared__ uint32_t sws[128];
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    const uint8_t* wbase = w + static_cast<long long>(row_tile0) * K;
    const uint8_t* wsbase = ws + static_cast<long long>(row_tile0) * nkb;
    for (int kq = 0; kq < kquads; ++kq) {
        for (int idx = tid; idx < 128 * 8; idx += 512) {
            const int s = idx >> 3;
            const int ch = idx & 7;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (s < ntok) {
                val = *reinterpret_cast<const uint4*>(
                    xq + static_cast<long long>(t0 + s) * K + kq * 128 + ch * 16);
            }
            *reinterpret_cast<uint4*>(sq + s * 144 + ch * 16) = val;
        }
        if (tid < 128) {
            ss[tid] = (tid < ntok)
                ? *reinterpret_cast<const uint32_t*>(
                      xs + static_cast<long long>(t0 + tid) * nkb + kq * 4)
                : 0u;
        }
        for (int idx = tid; idx < 128 * 8; idx += 512) {
            const int r = idx >> 3;
            const int ch = idx & 7;
            const uint4 val = *reinterpret_cast<const uint4*>(
                wbase + static_cast<long long>(r) * K + kq * 128 + ch * 16);
            *reinterpret_cast<uint4*>(sw + r * 144 + ch * 16) = val;
        }
        if (tid < 128) {
            sws[tid] = *reinterpret_cast<const uint32_t*>(
                wsbase + static_cast<long long>(tid) * nkb + kq * 4);
        }
        __syncthreads();
        const int rlo = rlocal + g;
        const int rhi = rlo + 8;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int off = v * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sw + rlo * 144 + off + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sw + rhi * 144 + off + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sw + rlo * 144 + off + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sw + rhi * 144 + off + 16 + 4 * t);
            uint32_t sfa = 0u;
            if (t == 0) sfa = (sws[rlo] >> (8 * v)) & 0xFFu;
            else if (t == 1) sfa = (sws[rhi] >> (8 * v)) & 0xFFu;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < ntv) {
                    const int s = gtok + nt * 8 + g;
                    const uint8_t* brow = sq + s * 144 + off;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(brow + 16 + 4 * t);
                    const uint32_t sfb = (t == 0) ? ((ss[s] >> (8 * v)) & 0xFFu) : 0u;
                    m5_mma_mxf8_e4e4_k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + gtok + nt * 8 + 2 * t + (i & 1);
            if (tok < t0 + ntok) {
                const int row = row_tile0 + rlocal + g + ((i >= 2) ? 8 : 0);
                const long long idx = static_cast<long long>(tok) * out_stride + row;
                float v = acc[nt][i];
                if (mode == 1) {
                    v = clamped_relu2_f32(v, 16.0f);
                } else if (mode == 2) {
                    v = __bfloat162float(out[idx]) + v;
                }
                out[idx] = __float2bfloat16_rn(v);
            }
        }
        }
    }
}

// =============================================================================
// Pixtral 30-layer vision encoder (Mistral 5 Nano, head-only tower).
//   hidden = 2048, inter = 6144 (SwiGLU), 16 heads x head_dim 128,
//   RMSNorm(2048, eps=1e-5) with FP32 norm weights, interleaved complex 2D RoPE
//   (theta = 10000), bidirectional BF16 FlashAttention, channel-major 2x2 patch
//   merge unfold (8192 -> 2048), GeLU-tanh VL adapter (2048 -> 3072 -> 3072).
// Ported from the chonkengine-dual-sparks reference CUDA kernels (kernels/vision/vision.cu).
// =============================================================================

constexpr int kVisH = 2048;
constexpr int kVisD = 128;
constexpr float kVisEps = 1e-5f;
constexpr float kVisTheta = 10000.0f;
constexpr float kVisAttnScaleLog2 = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128))*log2(e)

// RMSNorm(2048, eps=1e-5): 256 threads x 8 elems = 2048; weight is FP32 [2048].
extern "C" __global__ __launch_bounds__(256) void m5_vis_rms_norm(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out) {
    const long long r = static_cast<long long>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + r * kVisH + col);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        sq += f.x * f.x + f.y * f.y;
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / static_cast<float>(kVisH)) + kVisEps);
    }
    __syncthreads();
    const float inv = smem[0];
    const float4 w0 = *reinterpret_cast<const float4*>(weight + col);
    const float4 w1 = *reinterpret_cast<const float4*>(weight + col + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(v[i] * inv * wf[i]);
    *reinterpret_cast<uint4*>(out + r * kVisH + col) = *reinterpret_cast<const uint4*>(ob);
}

// QKV split + interleaved complex 2D RoPE (pixtral.py precompute_freqs_cis_2d).
// Grid: (n_patches, local_heads). Block: 64 threads, m = complex pair index 0..63.
//   m in [0..31]:  angle = row * theta^(-4*m / 128)          (freqs[::2])
//   m in [32..63]: angle = col * theta^(-(4*(m-32)+2) / 128) (freqs[1::2])
extern "C" __global__ __launch_bounds__(64) void m5_vis_qkv_rope_split(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int grid_h, int grid_w, int local_heads) {
    const int p = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(threadIdx.x);
    const long long n = static_cast<long long>(grid_h) * grid_w;
    if (p >= n || h >= local_heads) return;
    const int row = p / grid_w;
    const int col = p % grid_w;
    const float exponent = (m < 32) ? (static_cast<float>(4 * m) / static_cast<float>(kVisD))
                                    : (static_cast<float>(4 * (m - 32) + 2) / static_cast<float>(kVisD));
    const float freq = powf(kVisTheta, -exponent);
    const float angle = static_cast<float>(m < 32 ? row : col) * freq;
    float s_ang = 0.0f, c_ang = 0.0f;
    __sincosf(angle, &s_ang, &c_ang);
    const int q_stride = local_heads * kVisD;
    const __nv_bfloat16* row_in = qkv + static_cast<long long>(p) * (3 * q_stride);
    const long long dst_off = (static_cast<long long>(h) * n + p) * kVisD + 2 * m;
    {
        const float re = __bfloat162float(row_in[h * kVisD + 2 * m]);
        const float im = __bfloat162float(row_in[h * kVisD + 2 * m + 1]);
        q_out[dst_off] = __float2bfloat16_rn(re * c_ang - im * s_ang);
        q_out[dst_off + 1] = __float2bfloat16_rn(re * s_ang + im * c_ang);
    }
    {
        const float re = __bfloat162float(row_in[q_stride + h * kVisD + 2 * m]);
        const float im = __bfloat162float(row_in[q_stride + h * kVisD + 2 * m + 1]);
        k_out[dst_off] = __float2bfloat16_rn(re * c_ang - im * s_ang);
        k_out[dst_off + 1] = __float2bfloat16_rn(re * s_ang + im * c_ang);
    }
    {
        v_out[dst_off] = row_in[2 * q_stride + h * kVisD + 2 * m];
        v_out[dst_off + 1] = row_in[2 * q_stride + h * kVisD + 2 * m + 1];
    }
}

// Bidirectional BF16 FlashAttention (head_dim=128, scale=1/sqrt(128), FP32 online softmax).
// Grid: (ceil(rows / 8), local_heads). Block: 256 threads (8 warps = 8 queries/CTA).
extern "C" __global__ __launch_bounds__(256) void m5_vis_flash_attn(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int n_patches, int local_heads, int first, int rows) {
    constexpr int kTileKv = 32;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid = static_cast<int>(threadIdx.x);
    const int q_local = static_cast<int>(blockIdx.x) * 8 + warp;
    const int h = static_cast<int>(blockIdx.y);
    const int q_idx = first + q_local;
    const bool valid_q = (q_local < rows) && (q_idx < n_patches);
    const long long h_base = static_cast<long long>(h) * n_patches * kVisD;
    float q_reg[4] = {0, 0, 0, 0};
    if (valid_q) {
        const __nv_bfloat16* qp = q + h_base + static_cast<long long>(q_idx) * kVisD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qp[i]);
    }
    float o_acc[4] = {0, 0, 0, 0};
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    __shared__ __nv_bfloat16 s_k[kTileKv][kVisD];
    __shared__ __nv_bfloat16 s_v[kTileKv][kVisD];
    for (int kv0 = 0; kv0 < n_patches; kv0 += kTileKv) {
        const int r0 = tid >> 3;
        const int c0 = (tid & 7) * 16;
        const int gk = kv0 + r0;
        if (gk < n_patches) {
            const __nv_bfloat16* kp = k + h_base + static_cast<long long>(gk) * kVisD + c0;
            const __nv_bfloat16* vp = v + h_base + static_cast<long long>(gk) * kVisD + c0;
            *reinterpret_cast<uint4*>(&s_k[r0][c0]) = *reinterpret_cast<const uint4*>(kp);
            *reinterpret_cast<uint4*>(&s_k[r0][c0 + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
            *reinterpret_cast<uint4*>(&s_v[r0][c0]) = *reinterpret_cast<const uint4*>(vp);
            *reinterpret_cast<uint4*>(&s_v[r0][c0 + 8]) = *reinterpret_cast<const uint4*>(vp + 8);
        }
        __syncthreads();
        if (valid_q) {
            const int kv_len = min(kTileKv, n_patches - kv0);
            for (int j = 0; j < kv_len; ++j) {
                const __nv_bfloat16* kr = &s_k[j][lane * 4];
                float qk = fmaf(q_reg[0], __bfloat162float(kr[0]),
                           fmaf(q_reg[1], __bfloat162float(kr[1]),
                           fmaf(q_reg[2], __bfloat162float(kr[2]),
                                q_reg[3] * __bfloat162float(kr[3]))));
                qk = warp_sum(qk) * kVisAttnScaleLog2;
                const float new_m = fmaxf(m_max, qk);
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2f(m_max - new_m);
                const float p_wt = exp2f(qk - new_m);
                l_sum = l_sum * alpha + p_wt;
                m_max = new_m;
                const __nv_bfloat16* vr = &s_v[j][lane * 4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[i] = fmaf(p_wt, __bfloat162float(vr[i]), o_acc[i] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op = out + (static_cast<long long>(q_idx) * local_heads + h) * kVisD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = __float2bfloat16_rn(o_acc[i] * inv_l);
    }
}

// residual[i] = bf16(float(residual[i]) + float(x[i])).
extern "C" __global__ __launch_bounds__(256) void m5_vis_residual_add(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ x,
    long long count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + __bfloat162float(x[i]));
    }
}

// Fused SwiGLU: gate_up [rows, 2*inter] (gate | up) -> out [rows, inter] = silu(gate) * up.
extern "C" __global__ __launch_bounds__(256) void m5_vis_swiglu(
    const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
    int rows, int inter) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long tot = static_cast<long long>(rows) * inter;
    if (idx >= tot) return;
    const long long r = idx / inter;
    const long long c = idx % inter;
    const float g = __bfloat162float(gate_up[r * (2 * inter) + c]);
    const float u = __bfloat162float(gate_up[r * (2 * inter) + inter + c]);
    out[idx] = __float2bfloat16_rn(silu_f32(g) * u);
}

// Channel-major 2x2 patch merger unfold:
//   out[mh*mw_tot + mw][d*4 + (dy*2+dx)] = in[(2*mh+dy)*grid_w + (2*mw+dx)][d]
extern "C" __global__ __launch_bounds__(256) void m5_vis_patch_merge_unfold(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int grid_h, int grid_w) {
    const int mh_tot = grid_h >> 1;
    const int mw_tot = grid_w >> 1;
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= mh_tot * mw_tot) return;
    const int mh = tok / mw_tot;
    const int mw = tok % mw_tot;
    const long long p00 = static_cast<long long>(2 * mh + 0) * grid_w + (2 * mw + 0);
    const long long p01 = static_cast<long long>(2 * mh + 0) * grid_w + (2 * mw + 1);
    const long long p10 = static_cast<long long>(2 * mh + 1) * grid_w + (2 * mw + 0);
    const long long p11 = static_cast<long long>(2 * mh + 1) * grid_w + (2 * mw + 1);
    __nv_bfloat16* dst = out + static_cast<long long>(tok) * (4 * kVisH);
    for (int d = static_cast<int>(threadIdx.x); d < kVisH; d += 256) {
        dst[d * 4 + 0] = in[p00 * kVisH + d];
        dst[d * 4 + 1] = in[p01 * kVisH + d];
        dst[d * 4 + 2] = in[p10 * kVisH + d];
        dst[d * 4 + 3] = in[p11 * kVisH + d];
    }
}

// Tanh-approximated GeLU (VisionLanguageAdapter, projector_gelu_tanh_approximate=true).
extern "C" __global__ __launch_bounds__(256) void m5_vis_gelu_tanh(
    __nv_bfloat16* __restrict__ x, long long count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

// Scatter projected image embeddings into the 3-stream wide residual rows at
// `pos[0..count]`: X[pos[i]][s][d] = embeds[i][d] for s = 0..2 (384 threads x 8 bf16).
extern "C" __global__ __launch_bounds__(384) void m5_vis_scatter_embed(
    const __nv_bfloat16* __restrict__ embeds, const int* __restrict__ pos,
    __nv_bfloat16* __restrict__ X, int count) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= count) return;
    const int chunk = static_cast<int>(threadIdx.x);
    const long long p = static_cast<long long>(pos[i]);
    const uint4 packed = reinterpret_cast<const uint4*>(embeds + static_cast<long long>(i) * kH)[chunk];
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        reinterpret_cast<uint4*>(X + (p * kS + s) * kH)[chunk] = packed;
    }
}
