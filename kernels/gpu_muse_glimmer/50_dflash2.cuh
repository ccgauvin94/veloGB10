// gpu_muse_glimmer/50_dflash2.cuh — SM121a Native DFlash2 Block-Diffusion Drafter Kernels
// (`Muse-Glimmer-1.5-30B-NVFP4-assistant` & `Muse-Glimmer-1.5-30B-assistant`):
//   - `mg_df2_conv2`: 2-tap dynamic causal grouped convolution (`mode=0` prepare, `mode=1` finish)
//   - `mg_df2_ctx_kv_write`: context K (`k_norm` regular weights + HF NeoX RoPE) & V 4096-slot ring writer
//   - `mg_df2_qk_rope`: block QKV `q_norm`/`k_norm` + NeoX RoPE splitter
//   - `mg_df2_attn_ring`: non-causal sliding-window (`|qp - kp| < W`) split-KV ring attention
//   - `mg_df2_sel_walk`: unified `T == 0` greedy & `T > 0` multinomial+top_p bilinear candidate-selector walk
#pragma once

extern "C" __global__ __launch_bounds__(256) void mg_df2_conv2_mode0_vec4(
        const __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int gsize, int blk_len) {
    MG_PDL_ENTRY();
    const int c0 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    const int r = (int)blockIdx.y;
    if (c0 >= D || r >= B) return;
    const int ng = D / gsize;
    const int g = c0 / gsize;
    const float* dr = dyn_all + (size_t)r * (4 * ng);
    const float d0 = dr[g];
    const float d1 = dr[ng + g];
    const int r_in_blk = (blk_len > 0) ? (r % blk_len) : r;

    const float4 bw0 = *reinterpret_cast<const float4*>(base_w + c0);
    const float4 bw1 = *reinterpret_cast<const float4*>(base_w + D + c0);
    const uint2 xr_u = *reinterpret_cast<const uint2*>(x_bf16 + (size_t)r * D + c0);
    const float2 xr0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr_u.x));
    const float2 xr1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr_u.y));
    float2 xp0 = make_float2(0.0f, 0.0f), xp1 = make_float2(0.0f, 0.0f);
    if (r_in_blk > 0) {
        const uint2 xp_u = *reinterpret_cast<const uint2*>(x_bf16 + (size_t)(r - 1) * D + c0);
        xp0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp_u.x));
        xp1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp_u.y));
    }
    uint2 out_u;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(
        fmaf(bw1.x + d1, xp0.x, (bw0.x + d0) * xr0.x),
        fmaf(bw1.y + d1, xp0.y, (bw0.y + d0) * xr0.y));
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(
        fmaf(bw1.z + d1, xp1.x, (bw0.z + d0) * xr1.x),
        fmaf(bw1.w + d1, xp1.y, (bw0.w + d0) * xr1.y));
    out_u.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(out_bf16 + (size_t)r * D + c0) = out_u;
}

template <bool X_IS_F32>
__device__ __forceinline__ void mg_df2_conv2_res_norm_body(
        const void* __restrict__ x_in,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int gsize, int blk_len, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= B) return;
    const int tid = (int)threadIdx.x;
    const int ng = D / gsize;
    const float* dr = dyn_all + (size_t)r * (4 * ng);
    const int r_in_blk = (blk_len > 0) ? (r % blk_len) : r;
    const bool has_prev = (r_in_blk > 0);
    __nv_bfloat16* hr = h + (size_t)r * D;
    __nv_bfloat16* yr = out_bf16 + (size_t)r * D;
    __shared__ float sw[8];

    const bool can_vec8 = ((D & 7) == 0) && ((gsize & 7) == 0) && (D <= 8192)
        && (((((uintptr_t)x_in) | ((uintptr_t)base_w) | ((uintptr_t)hr) | ((uintptr_t)norm_w) | ((uintptr_t)yr)) & 15u) == 0u);
    if (can_vec8) {
        const int nv8 = D >> 3;
        uint4* hr8 = reinterpret_cast<uint4*>(hr);
        const uint4* nw8 = reinterpret_cast<const uint4*>(norm_w);
        uint4* yr8 = reinterpret_cast<uint4*>(yr);
        const float4* bw0_4 = reinterpret_cast<const float4*>(base_w + (size_t)2 * D);
        const float4* bw1_4 = reinterpret_cast<const float4*>(base_w + (size_t)3 * D);
        uint4 h0 = make_uint4(0, 0, 0, 0), h1 = h0, h2 = h0, h3 = h0;
        float s = 0.0f;

        auto load_x_bf2 = [&](int row_idx, int c8, __nv_bfloat162 (&dst)[4]) {
            if constexpr (X_IS_F32) {
                const float* xf = reinterpret_cast<const float*>(x_in) + (size_t)row_idx * D;
                const float4 f0 = reinterpret_cast<const float4*>(xf)[c8 * 2 + 0];
                const float4 f1 = reinterpret_cast<const float4*>(xf)[c8 * 2 + 1];
                dst[0] = __floats2bfloat162_rn(f0.x, f0.y);
                dst[1] = __floats2bfloat162_rn(f0.z, f0.w);
                dst[2] = __floats2bfloat162_rn(f1.x, f1.y);
                dst[3] = __floats2bfloat162_rn(f1.z, f1.w);
            } else {
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_in) + (size_t)row_idx * D;
                const uint4 xu = reinterpret_cast<const uint4*>(xb)[c8];
                dst[0] = *reinterpret_cast<const __nv_bfloat162*>(&xu.x);
                dst[1] = *reinterpret_cast<const __nv_bfloat162*>(&xu.y);
                dst[2] = *reinterpret_cast<const __nv_bfloat162*>(&xu.z);
                dst[3] = *reinterpret_cast<const __nv_bfloat162*>(&xu.w);
            }
        };

        auto conv_step2 = [&](const __nv_bfloat162 h_pair, const __nv_bfloat162 xr_pair, const __nv_bfloat162 xp_pair,
                              float b0x, float b0y, float b1x, float b1y, float d0, float d1) -> uint32_t {
            const float2 hf = __bfloat1622float2(h_pair);
            const float2 rf = __bfloat1622float2(xr_pair);
            const float2 pf = __bfloat1622float2(xp_pair);
            const float c0 = __bfloat162float(__float2bfloat16_rn(fmaf(b1x + d1, pf.x, (b0x + d0) * rf.x)));
            const float c1 = __bfloat162float(__float2bfloat16_rn(fmaf(b1y + d1, pf.y, (b0y + d0) * rf.y)));
            const __nv_bfloat162 hv = __floats2bfloat162_rn(hf.x + c0, hf.y + c1);
            const float2 vf = __bfloat1622float2(hv);
            s = fmaf(vf.x, vf.x, s);
            s = fmaf(vf.y, vf.y, s);
            return *reinterpret_cast<const uint32_t*>(&hv);
        };

        auto pass1_chunk = [&](int c, uint4& h_slot) {
            if (c >= nv8) return;
            const int g = (c * 8) / gsize;
            const float d0 = dr[2 * ng + g];
            const float d1 = dr[3 * ng + g];
            const float4 bw0a = bw0_4[c * 2 + 0], bw0b = bw0_4[c * 2 + 1];
            const float4 bw1a = bw1_4[c * 2 + 0], bw1b = bw1_4[c * 2 + 1];
            __nv_bfloat162 xrp[4];
            load_x_bf2(r, c, xrp);
            __nv_bfloat162 xpp[4];
            if (has_prev) {
                load_x_bf2(r - 1, c, xpp);
            } else {
                const __nv_bfloat162 z = __floats2bfloat162_rn(0.0f, 0.0f);
                xpp[0] = z; xpp[1] = z; xpp[2] = z; xpp[3] = z;
            }
            const uint4 hu = hr8[c];
            uint4 hv;
            hv.x = conv_step2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x), xrp[0], xpp[0], bw0a.x, bw0a.y, bw1a.x, bw1a.y, d0, d1);
            hv.y = conv_step2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y), xrp[1], xpp[1], bw0a.z, bw0a.w, bw1a.z, bw1a.w, d0, d1);
            hv.z = conv_step2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z), xrp[2], xpp[2], bw0b.x, bw0b.y, bw1b.x, bw1b.y, d0, d1);
            hv.w = conv_step2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w), xrp[3], xpp[3], bw0b.z, bw0b.w, bw1b.z, bw1b.w, d0, d1);
            hr8[c] = hv;
            h_slot = hv;
        };
        pass1_chunk(tid +   0, h0);
        pass1_chunk(tid + 256, h1);
        pass1_chunk(tid + 512, h2);
        pass1_chunk(tid + 768, h3);

        s = mg_warp_sum(s);
        if ((tid & 31) == 0) sw[tid >> 5] = s;
        __syncthreads();
        float tot = (tid < 8) ? sw[tid] : 0.0f;
        tot = mg_warp_sum(tot);
        if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
        __syncthreads();
        const float inv = sw[0];

        auto norm_pair = [&](uint32_t hu, uint32_t wu) -> uint32_t {
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu));
            const __nv_bfloat162 o = __floats2bfloat162_rn(hf.x * inv * wf.x, hf.y * inv * wf.y);
            return *reinterpret_cast<const uint32_t*>(&o);
        };
        auto pass2_chunk = [&](int c, uint4 hu) {
            if (c >= nv8) return;
            const uint4 wu = nw8[c];
            uint4 yv;
            yv.x = norm_pair(hu.x, wu.x);
            yv.y = norm_pair(hu.y, wu.y);
            yv.z = norm_pair(hu.z, wu.z);
            yv.w = norm_pair(hu.w, wu.w);
            yr8[c] = yv;
        };
        pass2_chunk(tid +   0, h0);
        pass2_chunk(tid + 256, h1);
        pass2_chunk(tid + 512, h2);
        pass2_chunk(tid + 768, h3);
        return;
    }

    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const int g = i / gsize;
        const float w0 = base_w[(size_t)2 * D + i] + dr[2 * ng + g];
        const float w1 = base_w[(size_t)3 * D + i] + dr[3 * ng + g];
        float xr, xp = 0.0f;
        if constexpr (X_IS_F32) {
            const float* xf = reinterpret_cast<const float*>(x_in);
            xr = __bfloat162float(__float2bfloat16_rn(xf[(size_t)r * D + i]));
            if (has_prev) xp = __bfloat162float(__float2bfloat16_rn(xf[(size_t)(r - 1) * D + i]));
        } else {
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_in);
            xr = __bfloat162float(xb[(size_t)r * D + i]);
            if (has_prev) xp = __bfloat162float(xb[(size_t)(r - 1) * D + i]);
        }
        const float conv = __bfloat162float(__float2bfloat16_rn(fmaf(w1, xp, w0 * xr)));
        const __nv_bfloat16 hv = __float2bfloat16_rn(__bfloat162float(hr[i]) + conv);
        hr[i] = hv;
        const float v = __bfloat162float(hv);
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
        yr[i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * inv * __bfloat162float(norm_w[i]));
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_conv2_res_norm_bf16(
        const __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int gsize, int blk_len, float eps) {
    MG_PDL_ENTRY();
    mg_df2_conv2_res_norm_body<false>(x_bf16, base_w, dyn_all, h, norm_w, out_bf16, B, D, gsize, blk_len, eps);
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_conv2_res_norm_f32(
        const float* __restrict__ x_f32,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int gsize, int blk_len, float eps) {
    MG_PDL_ENTRY();
    mg_df2_conv2_res_norm_body<true>(x_f32, base_w, dyn_all, h, norm_w, out_bf16, B, D, gsize, blk_len, eps);
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_conv2(
        const __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ out_f32,
        int B, int D, int gsize, int mode, int blk_len) {
    MG_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= D || r >= B) return;
    const int ng = D / gsize;
    const int g = c / gsize;
    const float* dr = dyn_all + (size_t)r * (4 * ng);
    const float d0 = dr[(mode * 2 + 0) * ng + g];
    const float d1 = dr[(mode * 2 + 1) * ng + g];
    const float w0 = base_w[(size_t)(mode * 2 + 0) * D + c] + d0;
    const float w1 = base_w[(size_t)(mode * 2 + 1) * D + c] + d1;
    const float xr = __bfloat162float(x_bf16[(size_t)r * D + c]);
    const int r_in_blk = (blk_len > 0) ? (r % blk_len) : r;
    const float xp = (r_in_blk > 0) ? __bfloat162float(x_bf16[(size_t)(r - 1) * D + c]) : 0.0f;
    const float y = fmaf(w1, xp, w0 * xr);
    if (mode == 0) {
        out_bf16[(size_t)r * D + c] = __float2bfloat16_rn(y);
    } else {
        out_f32[(size_t)r * D + c] = __bfloat162float(__float2bfloat16_rn(y));
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_ctx_kv_write_dyn(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        __nv_bfloat16* __restrict__ kc,
        __nv_bfloat16* __restrict__ vc,
        int rows, int nkv, int ring_cap, const int* __restrict__ d_p0, float eps) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int total_h = 2 * nkv;
    if (h >= total_h || row >= rows) return;

    const int pos = d_p0[0] + row;
    const int slot = pos & (ring_cap - 1);
    const __nv_bfloat16* src = kv_bf16 + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nkv) {
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(k_norm_w[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(k_norm_w[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(k_norm_w[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(k_norm_w[3 * 32 + lane])));

        #define DF2_ROPE_DYN(IDX_EV, IDX_OD, J_OFF) do { \
            const double prod = (double)pos * (double)inv_freq[(J_OFF) + lane]; \
            const double trn = nearbyint(prod * 0.15915494309189533577); \
            const float ang = (float)(prod - trn * 6.28318530717958647692); \
            float s, c; __sincosf(ang, &s, &c); \
            const float x0 = IDX_EV, x1 = IDX_OD; \
            IDX_EV = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s)); \
            IDX_OD = __bfloat162float(__float2bfloat16_rn(x1 * c + x0 * s)); \
        } while (0)
        DF2_ROPE_DYN(r0, r2, 0);
        DF2_ROPE_DYN(r1, r3, 32);
        #undef DF2_ROPE_DYN

        __nv_bfloat16* dst = kc + ((size_t)slot * nkv + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    } else {
        const int kvh = h - nkv;
        __nv_bfloat16* dst = vc + ((size_t)slot * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_ctx_kv_write(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        __nv_bfloat16* __restrict__ kc,
        __nv_bfloat16* __restrict__ vc,
        int rows, int nkv, int ring_cap, int p0, float eps) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int total_h = 2 * nkv;
    if (h >= total_h || row >= rows) return;

    const int pos = p0 + row;
    const int slot = pos & (ring_cap - 1);
    const __nv_bfloat16* src = kv_bf16 + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nkv) {
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(k_norm_w[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(k_norm_w[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(k_norm_w[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(k_norm_w[3 * 32 + lane])));

        {
            const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
            const double t0 = nearbyint(prod0 * 0.15915494309189533577);
            const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
            float s0, c0; __sincosf(ang0, &s0, &c0);
            const float x0 = r0, x2 = r2;
            r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
            r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
        }
        {
            const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
            const double t1 = nearbyint(prod1 * 0.15915494309189533577);
            const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
            float s1, c1; __sincosf(ang1, &s1, &c1);
            const float x1 = r1, x3 = r3;
            r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
            r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
        }

        __nv_bfloat16* dst = kc + ((size_t)slot * nkv + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    } else {
        const int kvh = h - nkv;
        __nv_bfloat16* dst = vc + ((size_t)slot * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_qk_rope(
        const __nv_bfloat16* __restrict__ qkv_bf16,
        const __nv_bfloat16* __restrict__ q_norm_w,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const uint32_t* __restrict__ d_meta,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ bk_out,
        __nv_bfloat16* __restrict__ bv_out,
        int B, int nh, int nkv, float eps) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int total_h = nh + 2 * nkv;
    if (h >= total_h || row >= B) return;

    const int pos = (int)d_meta[0] + row;
    const __nv_bfloat16* src = qkv_bf16 + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nh + nkv) {
        const __nv_bfloat16* nw = (h < nh) ? q_norm_w : k_norm_w;
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(nw[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(nw[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(nw[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(nw[3 * 32 + lane])));

        {
            const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
            const double t0 = nearbyint(prod0 * 0.15915494309189533577);
            const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
            float s0, c0; __sincosf(ang0, &s0, &c0);
            const float x0 = r0, x2 = r2;
            r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
            r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
        }
        {
            const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
            const double t1 = nearbyint(prod1 * 0.15915494309189533577);
            const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
            float s1, c1; __sincosf(ang1, &s1, &c1);
            const float x1 = r1, x3 = r3;
            r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
            r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
        }

        if (h < nh) {
            __nv_bfloat16* dst = q_out + ((size_t)row * nh + h) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        } else {
            const int kvh = h - nh;
            __nv_bfloat16* dst = bk_out + ((size_t)row * nkv + kvh) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        }
    } else {
        const int kvh = h - nh - nkv;
        __nv_bfloat16* dst = bv_out + ((size_t)row * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_qk_rope_batch(
        const __nv_bfloat16* __restrict__ qkv,
        const __nv_bfloat16* __restrict__ q_norm_w,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const uint32_t* __restrict__ d_lane_p0,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ bk_out,
        __nv_bfloat16* __restrict__ bv_out,
        int B_tot, int blk_len, int nh, int nkv, float eps) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int total_h = nh + 2 * nkv;
    if (h >= total_h || row >= B_tot) return;
    const int lane_b = row / blk_len;
    const int r_in_blk = row - lane_b * blk_len;
    const int pos = (int)d_lane_p0[lane_b] + r_in_blk;
    const __nv_bfloat16* src = qkv + ((size_t)row * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nh + nkv) {
        const __nv_bfloat16* nw = (h < nh) ? q_norm_w : k_norm_w;
        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(nw[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(nw[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(nw[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(nw[3 * 32 + lane])));

        #define DF2B_ROPE(IDX_EV, IDX_OD, J_OFF) do { \
            const double prod = (double)pos * (double)inv_freq[(J_OFF) + lane]; \
            const double trn = nearbyint(prod * 0.15915494309189533577); \
            const float ang = (float)(prod - trn * 6.28318530717958647692); \
            float s, c; __sincosf(ang, &s, &c); \
            const float x0 = IDX_EV, x1 = IDX_OD; \
            IDX_EV = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s)); \
            IDX_OD = __bfloat162float(__float2bfloat16_rn(x1 * c + x0 * s)); \
        } while (0)
        DF2B_ROPE(r0, r2, 0);
        DF2B_ROPE(r1, r3, 32);
        #undef DF2B_ROPE

        if (h < nh) {
            __nv_bfloat16* dst = q_out + ((size_t)row * nh + h) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        } else {
            const int kvh = h - nh;
            __nv_bfloat16* dst = bk_out + ((size_t)row * nkv + kvh) * 128;
            dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
            dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
            dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
            dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
        }
    } else {
        const int kvh = h - nh - nkv;
        __nv_bfloat16* dst = bv_out + ((size_t)row * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_attn_ring(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ kc,
        const __nv_bfloat16* __restrict__ vc,
        const __nv_bfloat16* __restrict__ bk,
        const __nv_bfloat16* __restrict__ bv,
        const uint32_t* __restrict__ d_meta,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int nh, int nkv, int ring_cap, int sliding_window,
        int is_causal, int n_splits, float scale) {
    MG_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nh || row >= B || sp >= n_splits) return;

    const int P = (int)d_meta[0];
    const int qp = P + row;
    const int kvh = h / (nh / nkv);
    const int c_lo = (sliding_window > 0 && qp >= sliding_window) ? (qp - (sliding_window - 1)) : 0;
    const int n_ctx = max(0, P - c_lo);
    const int n_blk = is_causal ? (row + 1) : B;
    const int total = n_ctx + n_blk;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int k0 = sp * chunk;
    const int k1 = min(total, k0 + chunk);

    const size_t lse_idx = (((size_t)sp * B + row) * nh + h) * 2;
    const size_t o_base  = (((size_t)sp * B + row) * nh + h) * 128;

    float m_max = -3.402823466e+38f, l_sum = 0.0f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    if (k0 < k1) {
        const float scale_l2 = scale * MG_LOG2E;
        const __nv_bfloat16* qv = q + ((size_t)row * nh + h) * 128;
        const float qr0 = __bfloat162float(qv[0 * 32 + lane]) * scale_l2;
        const float qr1 = __bfloat162float(qv[1 * 32 + lane]) * scale_l2;
        const float qr2 = __bfloat162float(qv[2 * 32 + lane]) * scale_l2;
        const float qr3 = __bfloat162float(qv[3 * 32 + lane]) * scale_l2;
        const int ring_mask = ring_cap - 1;

        for (int ki = k0; ki < k1; ++ki) {
            const __nv_bfloat16* kp_ptr;
            const __nv_bfloat16* vp_ptr;
            if (ki < n_ctx) {
                const int slot = (c_lo + ki) & ring_mask;
                const size_t off = ((size_t)slot * nkv + kvh) * 128;
                kp_ptr = kc + off; vp_ptr = vc + off;
            } else {
                const int rb = ki - n_ctx;
                const size_t off = ((size_t)rb * nkv + kvh) * 128;
                kp_ptr = bk + off; vp_ptr = bv + off;
            }
            const float kk0 = __bfloat162float(kp_ptr[0 * 32 + lane]);
            const float kk1 = __bfloat162float(kp_ptr[1 * 32 + lane]);
            const float kk2 = __bfloat162float(kp_ptr[2 * 32 + lane]);
            const float kk3 = __bfloat162float(kp_ptr[3 * 32 + lane]);

            const float vv0 = __bfloat162float(vp_ptr[0 * 32 + lane]);
            const float vv1 = __bfloat162float(vp_ptr[1 * 32 + lane]);
            const float vv2 = __bfloat162float(vp_ptr[2 * 32 + lane]);
            const float vv3 = __bfloat162float(vp_ptr[3 * 32 + lane]);

            float dot = __fmaf_rn(qr0, kk0, __fmaf_rn(qr1, kk1, __fmaf_rn(qr2, kk2, __fmul_rn(qr3, kk3))));
            const float score = mg_warp_sum(dot);
            const float m_new = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.f) ? exp2f(__fsub_rn(m_max, m_new)) : 0.f;
            const float beta  = exp2f(__fsub_rn(score, m_new));
            l_sum = __fmaf_rn(l_sum, alpha, beta);
            m_max = m_new;
            acc0 = __fmaf_rn(acc0, alpha, __fmul_rn(beta, vv0));
            acc1 = __fmaf_rn(acc1, alpha, __fmul_rn(beta, vv1));
            acc2 = __fmaf_rn(acc2, alpha, __fmul_rn(beta, vv2));
            acc3 = __fmaf_rn(acc3, alpha, __fmul_rn(beta, vv3));
        }
    }

    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        __nv_bfloat16* dst = out_bf16 + ((size_t)row * nh + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc0, inv_l));
        dst[1 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc1, inv_l));
        dst[2 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc2, inv_l));
        dst[3 * 32 + lane] = __float2bfloat16_rn(__fmul_rn(acc3, inv_l));
    } else {
        part_o[o_base + 0 * 32 + lane] = acc0;
        part_o[o_base + 1 * 32 + lane] = acc1;
        part_o[o_base + 2 * 32 + lane] = acc2;
        part_o[o_base + 3 * 32 + lane] = acc3;
        if (lane == 0) {
            part_lse[lse_idx + 0] = m_max;
            part_lse[lse_idx + 1] = l_sum;
        }
    }
}

__device__ __forceinline__ unsigned long long mg_splitmix64_dev(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    unsigned long long z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_df2_sel_walk(
        const int* __restrict__ cand_ids,
        const float* __restrict__ unary,
        const float* __restrict__ hp,
        const __nv_bfloat16* __restrict__ pred_cb,
        const __nv_bfloat16* __restrict__ succ_cb,
        const uint32_t* __restrict__ d_blk_ids,
        const uint32_t* __restrict__ d_meta,
        uint32_t* __restrict__ out_toks,
        uint32_t* __restrict__ out_cands,
        float* __restrict__ out_q,
        int max_L, int rank, int cand_stride, int vocab_size,
        int block_sz, const uint32_t* __restrict__ schema_row0, int schema_nw) {
    MG_PDL_ENTRY();
    __shared__ float sh_sc[16];
    __shared__ float sh_q[16];
    __shared__ float sh_warp[8];
    __shared__ uint32_t sh_prev;

    const int lane_b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* lm = d_meta + (size_t)lane_b * 6;
    const int p0 = (int)lm[0];
    const int L = min(max_L, max(0, (int)lm[1]));
    const float temperature = __uint_as_float(lm[2]);
    const unsigned long long seed = ((unsigned long long)lm[4] << 32) | (unsigned long long)lm[3];
    const float top_p = __uint_as_float(lm[5]);

    const size_t blk_base = (size_t)lane_b * (size_t)block_sz;
    const size_t row_off = (size_t)lane_b * (size_t)max_L;
    const uint32_t* srow = (schema_row0 && schema_nw > 0) ? (schema_row0 + (size_t)lane_b * schema_nw) : nullptr;

    if (tid == 0) {
        const uint32_t a0 = d_blk_ids[blk_base];
        sh_prev = (a0 < (uint32_t)vocab_size) ? a0 : 0u;
    }
    __syncthreads();

    for (int p = 0; p < L; ++p) {
        const uint32_t prev = sh_prev;
        const __nv_bfloat16* pr = pred_cb + (size_t)prev * rank;
        const float* hpr = hp + (row_off + (size_t)p) * rank;
        const size_t cbase = (row_off + (size_t)p) * cand_stride;

        for (int k = 0; k < 16; ++k) {
            int cid = cand_ids[cbase + k];
            if (cid < 0 || cid >= vocab_size) cid = 0;
            const __nv_bfloat16* sr = succ_cb + (size_t)cid * rank;
            float dot = 0.0f;
            for (int r = tid; r < rank; r += 256) {
                const float ar = __bfloat162float(pr[r]) * hpr[r];
                dot = __fmaf_rn(ar, __bfloat162float(sr[r]), dot);
            }
            dot = mg_warp_sum(dot);
            if (lane == 0) sh_warp[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                float w = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) w = __fadd_rn(w, sh_warp[i]);
                float sc = __fadd_rn(unary[cbase + k], w);
                if (p == 0 && srow) {
                    const int wi = cid >> 5;
                    const uint32_t bit = 1u << (cid & 31);
                    if (wi >= schema_nw || (srow[wi] & bit) == 0u) sc = -3.402823466e+38f;
                }
                sh_sc[k] = sc;
            }
            __syncthreads();
        }

        if (tid == 0) {
            float mx = sh_sc[0];
            int best_k = 0;
            for (int k = 1; k < 16; ++k) {
                if (sh_sc[k] > mx) { mx = sh_sc[k]; best_k = k; }
            }
            int chosen = best_k;
            if (temperature <= 1e-5f || !isfinite(mx)) {
                for (int k = 0; k < 16; ++k) sh_q[k] = (k == best_k) ? 1.0f : 0.0f;
            } else {
                const float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    const float e = (sh_sc[k] > -1e37f) ? __expf((sh_sc[k] - mx) * inv_t) : 0.0f;
                    sh_q[k] = isfinite(e) ? e : 0.0f;
                    sum += sh_q[k];
                }
                if (sum <= 0.0f || !isfinite(sum)) {
                    for (int k = 0; k < 16; ++k) sh_q[k] = (k == best_k) ? 1.0f : 0.0f;
                } else {
                    for (int k = 0; k < 16; ++k) sh_q[k] /= sum;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        unsigned int used = 0u;
                        float cum_p = 0.0f;
                        for (int step = 0; step < 16; ++step) {
                            int bk = -1; float bv = -1.0f;
                            for (int k = 0; k < 16; ++k) {
                                if (!(used & (1u << k)) && sh_q[k] > bv) { bv = sh_q[k]; bk = k; }
                            }
                            if (bk < 0 || bv <= 0.0f) break;
                            used |= (1u << bk);
                            cum_p += bv;
                            if (cum_p >= top_p) break;
                        }
                        if (used != 0u && cum_p > 0.0f) {
                            const float inv_nuc = 1.0f / cum_p;
                            for (int k = 0; k < 16; ++k) {
                                sh_q[k] = (used & (1u << k)) ? (sh_q[k] * inv_nuc) : 0.0f;
                            }
                        }
                    }
                    const unsigned long long h = mg_splitmix64_dev(
                        seed ^ ((unsigned long long)(p0 + p) * 0xD1B54A32D192ED03ull) ^ 0xDF205E1EC70Full);
                    const float ru = (float)(h >> 40) * (1.0f / 16777216.0f);
                    float cum = 0.0f;
                    chosen = best_k;
                    for (int k = 0; k < 16; ++k) {
                        if (sh_q[k] <= 0.0f) continue;
                        chosen = k;
                        cum += sh_q[k];
                        if (ru < cum) break;
                    }
                }
            }

            const size_t obase = (row_off + (size_t)p) * 16;
            for (int k = 0; k < 16; ++k) {
                int cid = cand_ids[cbase + k];
                if (cid < 0 || cid >= vocab_size) cid = 0;
                out_cands[obase + k] = (uint32_t)cid;
                out_q[obase + k] = sh_q[k];
            }
            int win_cid = cand_ids[cbase + chosen];
            if (win_cid < 0 || win_cid >= vocab_size) win_cid = 0;
            out_toks[row_off + p] = (uint32_t)win_cid;
            sh_prev = (uint32_t)win_cid;
        }
        __syncthreads();
    }
}

// =============================================================================
// Tensor-Core 4:1 GQA Ring Attention (solo + multi-lane packed batched DF2)
// Grid: `(nkv, n_lanes * n_splits, 1)`, Block: `128` (`4` warps, `BM = 64` queries per KV head).
// Reads `P = d_lane_p0[lane_b]` dynamically and `kc_ptrs[li_off]` / `vc_ptrs[li_off]`!
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void mg_df2_attn_ring_tc(
        const __nv_bfloat16* __restrict__ q,
        const uint64_t* __restrict__ kc_ptrs,
        const uint64_t* __restrict__ vc_ptrs,
        const __nv_bfloat16* __restrict__ bk,
        const __nv_bfloat16* __restrict__ bv,
        const uint32_t* __restrict__ d_lane_p0,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int n_lanes, int blk_len, int nh, int nkv, int ring_cap, int sliding_window,
        int is_causal, int n_splits, float scale) {
    MG_PDL_ENTRY();
    const int kvh = (int)blockIdx.x;
    const int ls_idx = (int)blockIdx.y;
    const int lane_b = ls_idx / n_splits;
    const int sp = ls_idx - lane_b * n_splits;
    const int gqa = nh / nkv;
    if (kvh >= nkv || lane_b >= n_lanes || sp >= n_splits) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int lm = lane >> 3, lr = lane & 7;

    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(kc_ptrs[lane_b]);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[lane_b]);
    const int P = (int)d_lane_p0[lane_b];
    const int c_lo_min = (sliding_window > 0 && P >= sliding_window) ? (P - (sliding_window - 1)) : 0;
    const int n_ctx = max(0, P - c_lo_min);
    const int total = n_ctx + blk_len;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int k0 = sp * chunk;
    const int k1 = min(total, k0 + chunk);

    const int row0_lane = lane_b * blk_len;
    const int B_tot = n_lanes * blk_len;
    const int q_cnt = blk_len * gqa;
    const int qa_qi = warp * 16 + gid, qb_qi = qa_qi + 8;
    const bool va = (qa_qi < q_cnt), vb = (qb_qi < q_cnt);
    const int qa_loc = qa_qi / gqa, qb_loc = qb_qi / gqa;
    const int qa_glob = row0_lane + qa_loc, qb_glob = row0_lane + qb_loc;
    const int qa_h = kvh * gqa + (qa_qi % gqa), qb_h = kvh * gqa + (qb_qi % gqa);

    if (k0 >= k1) {
        if (n_splits > 1 && tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ __nv_bfloat16 Qs[64][136];
    __shared__ __nv_bfloat16 Ks[16][136];
    __shared__ __nv_bfloat16 Vs[16][136];

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int ql = idx >> 4, qc = (idx & 15) * 8;
        if (ql < q_cnt) {
            const int gr = row0_lane + ql / gqa;
            const int gh = kvh * gqa + (ql % gqa);
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * nh + gh) * 128 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const float scale_l2 = scale * MG_LOG2E;
    const int ring_mask = ring_cap - 1;
    const int min_ka = (sliding_window > 0 && (P + qa_loc) >= sliding_window)
        ? max(0, (P + qa_loc - (sliding_window - 1)) - c_lo_min) : 0;
    const int min_kb = (sliding_window > 0 && (P + qb_loc) >= sliding_window)
        ? max(0, (P + qb_loc - (sliding_window - 1)) - c_lo_min) : 0;
    const int max_ka = is_causal ? (n_ctx + qa_loc) : (total - 1);
    const int max_kb = is_causal ? (n_ctx + qb_loc) : (total - 1);

    float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
    float l_a = 0.0f, l_b = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    for (int kb = k0; kb < k1; kb += 16) {
        const int nt = min(16, k1 - kb);
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            const int ki = idx >> 4, kc_off = (idx & 15) * 8;
            if (ki < nt) {
                const int gk = kb + ki;
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (gk < n_ctx) {
                    const int slot = (c_lo_min + gk) & ring_mask;
                    const size_t off = ((size_t)slot * nkv + kvh) * 128 + kc_off;
                    kp = kc + off; vp = vc + off;
                } else {
                    const int rb = row0_lane + (gk - n_ctx);
                    const size_t off = ((size_t)rb * nkv + kvh) * 128 + kc_off;
                    kp = bk + off; vp = bv + off;
                }
                *reinterpret_cast<uint4*>(&Ks[ki][kc_off]) = __ldg(reinterpret_cast<const uint4*>(kp));
                *reinterpret_cast<uint4*>(&Vs[ki][kc_off]) = __ldg(reinterpret_cast<const uint4*>(vp));
            } else {
                *reinterpret_cast<uint4*>(&Ks[ki][kc_off]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&Vs[ki][kc_off]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            mg_ldm_x4(a0, a1, a2, a3, &Qs[warp * 16 + (lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
            mg_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
            mg_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
            mg_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
        }

        const int c00 = kb + 2 * tig, c01 = c00 + 1;
        const int c10 = kb + 8 + 2 * tig, c11 = c10 + 1;
        s0[0] = (va && c00 < k1 && c00 >= min_ka && c00 <= max_ka) ? (s0[0] * scale_l2) : -3.402823466e+38f;
        s0[1] = (va && c01 < k1 && c01 >= min_ka && c01 <= max_ka) ? (s0[1] * scale_l2) : -3.402823466e+38f;
        s1[0] = (va && c10 < k1 && c10 >= min_ka && c10 <= max_ka) ? (s1[0] * scale_l2) : -3.402823466e+38f;
        s1[1] = (va && c11 < k1 && c11 >= min_ka && c11 <= max_ka) ? (s1[1] * scale_l2) : -3.402823466e+38f;

        s0[2] = (vb && c00 < k1 && c00 >= min_kb && c00 <= max_kb) ? (s0[2] * scale_l2) : -3.402823466e+38f;
        s0[3] = (vb && c01 < k1 && c01 >= min_kb && c01 <= max_kb) ? (s0[3] * scale_l2) : -3.402823466e+38f;
        s1[2] = (vb && c10 < k1 && c10 >= min_kb && c10 <= max_kb) ? (s1[2] * scale_l2) : -3.402823466e+38f;
        s1[3] = (vb && c11 < k1 && c11 >= min_kb && c11 <= max_kb) ? (s1[3] * scale_l2) : -3.402823466e+38f;

        float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
            rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
        }
        const float m_new_a = fmaxf(m_a, rmax_a), m_new_b = fmaxf(m_b, rmax_b);
        const float alpha_a = (m_a > -1e37f) ? exp2f(__fsub_rn(m_a, m_new_a)) : 0.f;
        const float alpha_b = (m_b > -1e37f) ? exp2f(__fsub_rn(m_b, m_new_b)) : 0.f;

        const float p00_a = (s0[0] > -1e37f) ? exp2f(__fsub_rn(s0[0], m_new_a)) : 0.f;
        const float p01_a = (s0[1] > -1e37f) ? exp2f(__fsub_rn(s0[1], m_new_a)) : 0.f;
        const float p10_a = (s1[0] > -1e37f) ? exp2f(__fsub_rn(s1[0], m_new_a)) : 0.f;
        const float p11_a = (s1[1] > -1e37f) ? exp2f(__fsub_rn(s1[1], m_new_a)) : 0.f;

        const float p00_b = (s0[2] > -1e37f) ? exp2f(__fsub_rn(s0[2], m_new_b)) : 0.f;
        const float p01_b = (s0[3] > -1e37f) ? exp2f(__fsub_rn(s0[3], m_new_b)) : 0.f;
        const float p10_b = (s1[2] > -1e37f) ? exp2f(__fsub_rn(s1[2], m_new_b)) : 0.f;
        const float p11_b = (s1[3] > -1e37f) ? exp2f(__fsub_rn(s1[3], m_new_b)) : 0.f;

        float rsum_a = p00_a + p01_a + p10_a + p11_a;
        float rsum_b = p00_b + p01_b + p10_b + p11_b;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
            rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
        }
        l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
        l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
        m_a = m_new_a; m_b = m_new_b;

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
            acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
        }
        const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00_a, p01_a);
        const __nv_bfloat162 bf_b0 = __floats2bfloat162_rn(p00_b, p01_b);
        const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10_a, p11_a);
        const __nv_bfloat162 bf_b1 = __floats2bfloat162_rn(p10_b, p11_b);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bf_b0);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bf_a1);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bf_b1);

        #pragma unroll
        for (int dp2 = 0; dp2 < 8; ++dp2) {
            uint32_t vb0a, vb1a, vb0b, vb1b;
            mg_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
            mg_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
            mg_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nh + qa_h) * 128 + col]) = __floats2bfloat162_rn(acc_o[d][0] * inv_la, acc_o[d][1] * inv_la);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nh + qb_h) * 128 + col]) = __floats2bfloat162_rn(acc_o[d][2] * inv_lb, acc_o[d][3] * inv_lb);
        }
    } else {
        const size_t oa_base = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 128;
        const size_t ob_base = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 128;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&part_o[oa_base + col]) = make_float2(acc_o[d][0], acc_o[d][1]);
            if (vb) *reinterpret_cast<float2*>(&part_o[ob_base + col]) = make_float2(acc_o[d][2], acc_o[d][3]);
        }
        if (tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 2;
                part_lse[idx + 0] = m_a; part_lse[idx + 1] = l_a;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 2;
                part_lse[idx + 0] = m_b; part_lse[idx + 1] = l_b;
            }
        }
    }
}

// =============================================================================
// 2-Bit Symmetric Lloyd-Max Draft lm_head Screen + Exact Top-768 Rescore
// 4 centroids: c = {-3.34375, -1.0, +1.0, +3.34375} * E4M3(0.45278 * rms_16)
// Exact N16 x K128 NVFP4 warp fragment layout: 512 B weights + 128 B scales / blk!
// =============================================================================
__device__ __forceinline__ uint32_t mg_quant16_2bit_from_bf2(const uint32_t bf_pairs[8], uint8_t& out_sc) {
    float f[16], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf_pairs[j]));
        f[2 * j + 0] = p.x; f[2 * j + 1] = p.y;
        ss = __fmaf_rn(p.x, p.x, __fmaf_rn(p.y, p.y, ss));
    }
    const float rms = sqrtf(ss * (1.0f / 16.0f));
    const uint8_t scb = (rms > 1e-20f) ? mg_f32_to_e4m3(0.452780f * rms) : (uint8_t)0;
    out_sc = scb;
    const float sc = mg_e4m3_to_f32(scb);
    const float thr = (sc > 0.0f) ? (2.16785f * sc) : 1e30f; // midpoint between 1.0*sc and 3.3357*sc
    uint32_t ev = 0u, od = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t ce = ((f[2 * j + 0] < 0.0f) ? 2u : 0u) | ((fabsf(f[2 * j + 0]) > thr) ? 1u : 0u);
        const uint32_t co = ((f[2 * j + 1] < 0.0f) ? 2u : 0u) | ((fabsf(f[2 * j + 1]) > thr) ? 1u : 0u);
        ev |= (ce << (2 * j));
        od |= (co << (2 * j));
    }
    return (ev & 0xFFFFu) | ((od & 0xFFFFu) << 16);
}

extern "C" __global__ __launch_bounds__(128) void mg_df2_build_lmhead_2bit_nv4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        uint8_t* __restrict__ W2, uint8_t* __restrict__ S2,
        int ntiles, int K) {
    MG_PDL_ENTRY();
    const int tile = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    const int b = (int)blockIdx.y;
    const int lane = (int)(threadIdx.x & 31);
    const int KB = K >> 7;
    if (tile >= ntiles || b >= KB) return;

    const float gs = gs_tiles ? gs_tiles[tile] : gs_scalar;
    const uint32_t gs_bf2 = [&]() {
        const __nv_bfloat16 bf = __float2bfloat16_rn(gs);
        const uint32_t b16 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&bf));
        return b16 | (b16 << 16);
    }();
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint4 w0 = *reinterpret_cast<const uint4*>(W + (size_t)tile * tw_stride + (size_t)b * 1024 + lane * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(W + (size_t)tile * tw_stride + (size_t)b * 1024 + 512 + lane * 16);
    const uint32_t sc = *reinterpret_cast<const uint32_t*>(S + (size_t)tile * ts_stride + (size_t)b * 128 + lane * 4);

    auto quant_pair = [&](uint32_t wa, uint32_t wb, uint8_t sb, uint8_t& os) -> uint32_t {
        const uint32_t f_bf = mg_e4m3_bcast_bf16(sb);
        // Fold global scalar gs into unpacked weights cleanly before fitting 2-bit block RMS.
        uint32_t dec0[4], dec1[4], all[8];
        mg_nv4_unpack8_bf16x2(wa, f_bf, dec0);
        mg_nv4_unpack8_bf16x2(wb, f_bf, dec1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(all[i])     : "r"(dec0[i]), "r"(gs_bf2), "r"(0x80008000u));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(all[4 + i]) : "r"(dec1[i]), "r"(gs_bf2), "r"(0x80008000u));
        }
        return mg_quant16_2bit_from_bf2(all, os);
    };

    uint8_t s0, s1, s2, s3;
    const uint32_t q0 = quant_pair(w0.x, w0.y, sc & 0xFFu, s0);
    const uint32_t q1 = quant_pair(w0.z, w0.w, (sc >> 8) & 0xFFu, s1);
    const uint32_t q2 = quant_pair(w1.x, w1.y, (sc >> 16) & 0xFFu, s2);
    const uint32_t q3 = quant_pair(w1.z, w1.w, sc >> 24, s3);

    const size_t woff = ((size_t)tile * KB + b) * 512 + lane * 16;
    const size_t soff = ((size_t)tile * KB + b) * 128 + lane * 4;
    *reinterpret_cast<uint4*>(W2 + woff) = make_uint4(q0, q1, q2, q3);
    *reinterpret_cast<uint32_t*>(S2 + soff) = (uint32_t)s0 | ((uint32_t)s1 << 8) | ((uint32_t)s2 << 16) | ((uint32_t)s3 << 24);
}

__device__ __forceinline__ void mg_df2_build_2bit_from_smem_blk(
        const uint16_t (&sm)[16][128], uint8_t* W2, uint8_t* S2,
        int tile, int b, int KB, int lane) {
    const int gid = lane >> 2, tig = lane & 3;
    auto q_slice = [&](int r, int c0, uint8_t& os) -> uint32_t {
        uint32_t all[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            all[i] = *reinterpret_cast<const uint32_t*>(&sm[r][c0 + 2 * i]);
        }
        return mg_quant16_2bit_from_bf2(all, os);
    };
    uint8_t s0, s1, s2, s3;
    const uint32_t q0 = q_slice(gid,     16 * tig,      s0);
    const uint32_t q1 = q_slice(gid,     64 + 16 * tig, s1);
    const uint32_t q2 = q_slice(gid + 8, 16 * tig,      s2);
    const uint32_t q3 = q_slice(gid + 8, 64 + 16 * tig, s3);
    const size_t woff = ((size_t)tile * KB + b) * 512 + lane * 16;
    const size_t soff = ((size_t)tile * KB + b) * 128 + lane * 4;
    *reinterpret_cast<uint4*>(W2 + woff) = make_uint4(q0, q1, q2, q3);
    *reinterpret_cast<uint32_t*>(S2 + soff) = (uint32_t)s0 | ((uint32_t)s1 << 8) | ((uint32_t)s2 << 16) | ((uint32_t)s3 << 24);
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_build_lmhead_2bit_bf12(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        uint8_t* __restrict__ W2, uint8_t* __restrict__ S2,
        int ntiles, int K) {
    MG_PDL_ENTRY();
    const int tile = (int)blockIdx.x, b = (int)blockIdx.y, lane = (int)threadIdx.x;
    const int KB = K >> 7, G = K >> 5;
    if (tile >= ntiles || b >= KB) return;
    __shared__ uint16_t sm[16][128];
    const int gid = lane >> 2, tig = lane & 3;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int g = b * 4 + q;
        const uint8_t* bg = W12 + ((size_t)tile * G + g) * 768u;
        const uint4 smv = mg_ldw4(bg + lane * 16);
        const uint2 env = mg_ldw2(bg + 512 + lane * 8);
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 w0 = (e0 == e1) ? mg_bf12_dec8_fast(make_uint2(smv.x, smv.y), env.x, eb_m1)
                                    : mg_bf12_dec8(make_uint2(smv.x, smv.y), env.x, eb_m1, esc_kv, e0, e1, kb);
        const uint4 w1 = (e0 == e1) ? mg_bf12_dec8_fast(make_uint2(smv.z, smv.w), env.y, eb_m1)
                                    : mg_bf12_dec8(make_uint2(smv.z, smv.w), env.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        *reinterpret_cast<uint4*>(&sm[gid][q * 32 + 8 * tig])     = w0;
        *reinterpret_cast<uint4*>(&sm[gid + 8][q * 32 + 8 * tig]) = w1;
    }
    __syncwarp();
    mg_df2_build_2bit_from_smem_blk(sm, W2, S2, tile, b, KB, lane);
}

extern "C" __global__ __launch_bounds__(32) void mg_df2_build_lmhead_2bit_bf16_b32(
        const uint8_t* __restrict__ W16, uint8_t* __restrict__ W2, uint8_t* __restrict__ S2,
        int ntiles, int K) {
    MG_PDL_ENTRY();
    const int tile = (int)blockIdx.x, b = (int)blockIdx.y, lane = (int)threadIdx.x;
    const int KB = K >> 7, G = K >> 5;
    if (tile >= ntiles || b >= KB) return;
    __shared__ uint16_t sm[16][128];
    const int gid = lane >> 2, tig = lane & 3;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int g = b * 4 + q;
        const uint8_t* bg = W16 + ((size_t)tile * G + g) * 1024u;
        *reinterpret_cast<uint4*>(&sm[gid][q * 32 + 8 * tig])     = mg_ldw4(bg + lane * 16);
        *reinterpret_cast<uint4*>(&sm[gid + 8][q * 32 + 8 * tig]) = mg_ldw4(bg + 512 + lane * 16);
    }
    __syncwarp();
    mg_df2_build_2bit_from_smem_blk(sm, W2, S2, tile, b, KB, lane);
}

__device__ __forceinline__ void mg_2bit_word16_mma(
        float (&acc)[4], uint32_t q32, uint32_t sc_bf2,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q = (q32 >> (2 * j)) & 0x00030003u;
        const uint32_t bf2 = ((q & 0x00020002u) << 14) | ((q & 0x00010001u) * 0x00D6u + 0x3F803F80u);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b0[j]) : "r"(bf2), "r"(sc_bf2), "r"(0x80008000u));
    }
    mg_mma_bf16(acc, xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    mg_mma_bf16(acc, xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q = (q32 >> (8 + 2 * j)) & 0x00030003u;
        const uint32_t bf2 = ((q & 0x00020002u) << 14) | ((q & 0x00010001u) * 0x00D6u + 0x3F803F80u);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b0[j]) : "r"(bf2), "r"(sc_bf2), "r"(0x80008000u));
    }
    mg_mma_bf16(acc, xa1.x, xb1.x, xa1.y, xb1.y, b0[0], b0[1]);
    mg_mma_bf16(acc, xa1.z, xb1.z, xa1.w, xb1.w, b0[2], b0[3]);
}

// 2-Bit Symmetric Lloyd-Max Draft Screen GEMM (`512 B W2 + 128 B S2 / 16x128` block! 2-stage cp.async SMEM X, 8 warps = BN=128)
// Grid: `(ceil(ceil(N/16)/8), ceil(M/16), 1)`, Block: `256` (`BM=16, BN=128`).
extern "C" __global__ __launch_bounds__(256) void mg_df2_lmhead_2bit_screen(
        const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
        const uint16_t* __restrict__ X, float* __restrict__ out_f32,
        int M, int K, int N) {
    MG_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x * 8 + warp;
    const int m0 = (int)blockIdx.y * 16;
    if ((int)blockIdx.x * 8 >= ntiles || m0 >= M) return;
    const bool live_t = (tile < ntiles);

    __shared__ uint16_t Xs[2][16][136];
    auto load_x = [&](int s, int k_off) {
        const int qr = tid >> 4, kc = (tid & 15) * 8;
        const int gr = m0 + qr;
        void* dst = &Xs[s][qr][kc];
        if (gr < M) mg_cp16(dst, X + (size_t)gr * K + k_off + kc);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        mg_cp_commit();
    };

    const int KB = K >> 7;
    const int clamp_t = min(tile, max(0, ntiles - 1));
    const uint8_t* wt = W2 + (size_t)clamp_t * KB * 512 + lane * 16;
    const uint8_t* st = S2 + (size_t)clamp_t * KB * 128 + lane * 4;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    if (KB > 0) load_x(0, 0);
    for (int b = 0; b < KB; ++b) {
        const int cur = b & 1, nxt = cur ^ 1;
        if (b + 1 < KB) { load_x(nxt, (b + 1) * 128); mg_cp_wait<1>(); }
        else { mg_cp_wait<0>(); }
        __syncthreads();
        if (live_t) {
            const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 512));
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint4 xa0 = *reinterpret_cast<const uint4*>(&Xs[cur][gid][16 * tig]);
            const uint4 xb0 = *reinterpret_cast<const uint4*>(&Xs[cur][gid + 8][16 * tig]);
            const uint4 xa1 = *reinterpret_cast<const uint4*>(&Xs[cur][gid][8 + 16 * tig]);
            const uint4 xb1 = *reinterpret_cast<const uint4*>(&Xs[cur][gid + 8][8 + 16 * tig]);
            mg_2bit_word16_mma(acc[0], w4.x, mg_e4m3_bcast_bf16(sc & 0xFFu), xa0, xa1, xb0, xb1);
            mg_2bit_word16_mma(acc[1], w4.z, mg_e4m3_bcast_bf16((sc >> 16) & 0xFFu), xa0, xa1, xb0, xb1);
            const uint4 xa2 = *reinterpret_cast<const uint4*>(&Xs[cur][gid][64 + 16 * tig]);
            const uint4 xb2 = *reinterpret_cast<const uint4*>(&Xs[cur][gid + 8][64 + 16 * tig]);
            const uint4 xa3 = *reinterpret_cast<const uint4*>(&Xs[cur][gid][72 + 16 * tig]);
            const uint4 xb3 = *reinterpret_cast<const uint4*>(&Xs[cur][gid + 8][72 + 16 * tig]);
            mg_2bit_word16_mma(acc[0], w4.y, mg_e4m3_bcast_bf16((sc >> 8) & 0xFFu), xa2, xa3, xb2, xb3);
            mg_2bit_word16_mma(acc[1], w4.w, mg_e4m3_bcast_bf16(sc >> 24), xa2, xa3, xb2, xb3);
        }
        __syncthreads();
    }
    if (!live_t) return;
    const bool va = (m0 + gid) < M, vb = (m0 + gid + 8) < M;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 < N) {
            if (va) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid) * N + n])     = make_float2(acc[h][0], acc[h][1]);
            if (vb) *reinterpret_cast<float2*>(&out_f32[(size_t)(m0 + gid + 8) * N + n]) = make_float2(acc[h][2], acc[h][3]);
        } else if (n < N) {
            if (va) out_f32[(size_t)(m0 + gid) * N + n]     = acc[h][0];
            if (vb) out_f32[(size_t)(m0 + gid + 8) * N + n] = acc[h][2];
        }
    }
}

// Strided 256-bucket Top-3 screen selector (`768` candidates / row, zero clustered-token collisions!).
// Grid: `(256, M, 1)`, Block: `128`.
extern "C" __global__ __launch_bounds__(128) void mg_df2_lmhead_bucket_top3(
        const float* __restrict__ scores, int* __restrict__ out_ids, int M, int vn) {
    MG_PDL_ENTRY();
    const int buck = (int)blockIdx.x, r = (int)blockIdx.y, tid = (int)threadIdx.x;
    if (r >= M || buck >= 256) return;
    const int warp = tid >> 5, lane = tid & 31;
    const float* rptr = scores + (size_t)r * vn;
    float bv = -3.402823466e+38f;
    int bi = 0;
    for (int c = buck + tid * 256; c < vn; c += 256 * 128) {
        const float x = rptr[c];
        if (x > bv) { bv = x; bi = c; }
    }
    __shared__ float sv[128];
    __shared__ int   si[128];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    __shared__ float wv[4];
    __shared__ int   wi[4];
    __shared__ int   wp[4];
    for (int pick = 0; pick < 3; ++pick) {
        float lv = sv[tid];
        int   li = si[tid], lp = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
            const int   op = __shfl_xor_sync(0xFFFFFFFFu, lp, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lp = op; }
        }
        if (lane == 0) { wv[warp] = lv; wi[warp] = li; wp[warp] = lp; }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0]; int fi = wi[0], fp = wp[0];
            for (int w = 1; w < 4; ++w) {
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; fp = wp[w]; }
            }
            out_ids[(size_t)r * 768 + buck * 3 + pick] = fi;
            sv[fp] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}

// Sparse exact rescore of `n_cands <= 768` candidates / row using real `Nv4` / `Bf12` / `Bf16B32` `lm_head`.
// Grid: `(ceil(n_cands / 64), M, 1)`, Block: `256` (`8` warps x `8` cands/warp, `4` lanes/cand).
template <int FMT>
__device__ __forceinline__ void mg_df2_lmhead_rescore_body(
        const void* __restrict__ W, const void* __restrict__ S_or_off,
        const uint64_t* __restrict__ esc_kv, const float* __restrict__ gs_tiles,
        float gs_scalar, uint32_t eb,
        const uint16_t* __restrict__ X, const int* __restrict__ cand_ids,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int K, int N_tot, int v0, int n_cands, float mult, float softcap) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, c_loc = lane >> 2, tig = lane & 3;
    const int r = (int)blockIdx.y;
    const int cand_slot = (int)blockIdx.x * 64 + warp * 8 + c_loc;
    if (r >= M) return;

    const bool live = (cand_slot < n_cands);
    const int lid = live ? min(max(0, cand_ids[(size_t)r * n_cands + cand_slot]), N_tot - 1) : 0;
    const int tile = lid >> 4, h = (lid >> 3) & 1, gid = lid & 7;
    const int wlane = gid * 4 + tig;

    __shared__ uint16_t Xs[2048];
    const uint16_t* xr = X + (size_t)r * K;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 2048) {
        const int klen = min(2048, K - k0);
        for (int idx = tid; idx < klen; idx += 256) Xs[idx] = xr[k0 + idx];
        __syncthreads();

        if (live) {
            if constexpr (FMT == 0) {
                const uint8_t* W4 = reinterpret_cast<const uint8_t*>(W);
                const uint8_t* S4 = reinterpret_cast<const uint8_t*>(S_or_off);
                const int KB = K >> 7, has_64 = (K & 64) ? 1 : 0;
                const size_t tw = (size_t)KB * 1024 + (size_t)has_64 * 512;
                const size_t ts = (size_t)KB * 128 + (size_t)has_64 * 64;
                const int b0 = k0 >> 7, b1 = (k0 + klen) >> 7;
                for (int b = b0; b < b1; ++b) {
                    const int kl = (b << 7) - k0;
                    const uint4 ww = mg_ldw4(W4 + (size_t)tile * tw + (size_t)b * 1024 + h * 512 + wlane * 16);
                    const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(S4 + (size_t)tile * ts + (size_t)b * 128 + wlane * 4));
                    const uint32_t f0 = mg_e4m3_bcast_bf16((h == 0) ? (sc & 0xFFu) : ((sc >> 16) & 0xFFu));
                    const uint32_t f1 = mg_e4m3_bcast_bf16((h == 0) ? ((sc >> 8) & 0xFFu) : (sc >> 24));
                    uint32_t bf[4];
                    mg_nv4_unpack8_bf16x2(ww.x, f0, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                    mg_nv4_unpack8_bf16x2(ww.y, f0, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 8 + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                    mg_nv4_unpack8_bf16x2(ww.z, f1, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 64 + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                    mg_nv4_unpack8_bf16x2(ww.w, f1, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 72 + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                }
                if (has_64 && (k0 + klen == K)) {
                    const int kl = (KB << 7) - k0;
                    const uint2 wwh = __ldg(reinterpret_cast<const uint2*>(W4 + (size_t)tile * tw + (size_t)KB * 1024 + h * 256 + wlane * 8));
                    const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(S4 + (size_t)tile * ts + (size_t)KB * 128 + wlane * 2));
                    const uint32_t f0 = mg_e4m3_bcast_bf16((h == 0) ? (sch & 0xFFu) : (sch >> 8));
                    uint32_t bf[4];
                    mg_nv4_unpack8_bf16x2(wwh.x, f0, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                    mg_nv4_unpack8_bf16x2(wwh.y, f0, bf);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 8 + 16 * tig + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                }
            } else if constexpr (FMT == 1) {
                const uint8_t* W12 = reinterpret_cast<const uint8_t*>(W);
                const int* esc_off = reinterpret_cast<const int*>(S_or_off);
                const int G = K >> 5;
                const uint32_t eb_m1 = eb - 1u;
                const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
                const int g0 = k0 >> 5, g1 = (k0 + klen) >> 5;
                for (int g = g0; g < g1; ++g) {
                    const uint8_t* bg = W12 + ((size_t)tile * G + g) * 768u;
                    const uint4 sm = mg_ldw4(bg + wlane * 16);
                    const uint2 en = mg_ldw2(bg + 512 + wlane * 8);
                    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)wlane << 3);
                    const uint4 wv = (h == 0)
                        ? ((e0 == e1) ? mg_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1)
                                      : mg_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb))
                        : ((e0 == e1) ? mg_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1)
                                      : mg_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u));
                    const int kl = (g << 5) - k0 + 8 * tig;
                    const uint32_t warr[4] = {wv.x, wv.y, wv.z, wv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&warr[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                }
            } else {
                const uint8_t* W16 = reinterpret_cast<const uint8_t*>(W);
                const int G = K >> 5;
                const int g0 = k0 >> 5, g1 = (k0 + klen) >> 5;
                for (int g = g0; g < g1; ++g) {
                    const uint8_t* bg = W16 + ((size_t)tile * G + g) * 1024u;
                    const uint4 wv = mg_ldw4(bg + h * 512 + wlane * 16);
                    const int kl = (g << 5) - k0 + 8 * tig;
                    const uint32_t warr[4] = {wv.x, wv.y, wv.z, wv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&warr[i]));
                        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&Xs[kl + 2 * i]));
                        acc = __fmaf_rn(wb.x, xb.x, __fmaf_rn(wb.y, xb.y, acc));
                    }
                }
            }
        }
        __syncthreads();
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (tig == 0 && live) {
        if constexpr (FMT == 0) {
            acc *= (gs_tiles ? gs_tiles[tile] : gs_scalar);
        }
        if (softcap > 0.0f) acc = softcap * tanhf(acc * (mult / softcap));
        else if (mult != 1.0f) acc *= mult;
        out_vals[(size_t)r * n_cands + cand_slot] = acc;
        out_ids[(size_t)r * n_cands + cand_slot]  = v0 + lid;
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_lmhead_rescore_nv4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        const float* __restrict__ gs_tiles, float gs_scalar,
        const uint16_t* __restrict__ X, const int* __restrict__ cand_ids,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int K, int N_tot, int v0, int n_cands, float mult, float softcap) {
    MG_PDL_ENTRY();
    mg_df2_lmhead_rescore_body<0>(
        W, S, nullptr, gs_tiles, gs_scalar, 0u, X, cand_ids, out_vals, out_ids, M, K, N_tot, v0, n_cands, mult, softcap);
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_lmhead_rescore_bf12(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, const int* __restrict__ cand_ids,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int K, int N_tot, int v0, int n_cands, float mult, float softcap) {
    MG_PDL_ENTRY();
    mg_df2_lmhead_rescore_body<1>(
        W12, esc_off, esc_kv, nullptr, 1.0f, eb, X, cand_ids, out_vals, out_ids, M, K, N_tot, v0, n_cands, mult, softcap);
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_lmhead_rescore_bf16_b32(
        const uint8_t* __restrict__ W16,
        const uint16_t* __restrict__ X, const int* __restrict__ cand_ids,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int K, int N_tot, int v0, int n_cands, float mult, float softcap) {
    MG_PDL_ENTRY();
    mg_df2_lmhead_rescore_body<2>(
        W16, nullptr, nullptr, nullptr, 1.0f, 0u, X, cand_ids, out_vals, out_ids, M, K, N_tot, v0, n_cands, mult, softcap);
}

// Select Top-`k_pick <= 64` per row from `n_cands <= 768` rescored candidates.
// Grid: `(M, 1, 1)`, Block: `256`. Output stride `64` in `out_vals/out_ids`.
extern "C" __global__ __launch_bounds__(256) void mg_df2_rescore_top16(
        const float* __restrict__ in_vals, const int* __restrict__ in_ids,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int n_cands, int k_pick) {
    MG_PDL_ENTRY();
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (r >= M) return;
    __shared__ float sv[768];
    __shared__ int   si[768];
    for (int i = tid; i < 768; i += 256) {
        if (i < n_cands) {
            sv[i] = in_vals[(size_t)r * n_cands + i];
            si[i] = in_ids[(size_t)r * n_cands + i];
        } else {
            sv[i] = -3.402823466e+38f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    const int K = min(64, max(1, k_pick));
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float wv[8];
    __shared__ int   wi[8];
    __shared__ int   wp[8];
    for (int pick = 0; pick < K; ++pick) {
        float lv = -3.402823466e+38f; int li = 0x7fffffff, lp = -1;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int p = tid + s * 256;
            const float v = sv[p]; const int gi = si[p];
            if (v > lv || (v == lv && gi < li)) { lv = v; li = gi; lp = p; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
            const int   op = __shfl_xor_sync(0xFFFFFFFFu, lp, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lp = op; }
        }
        if (lane == 0) { wv[warp] = lv; wi[warp] = li; wp[warp] = lp; }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0]; int fi = wi[0], fp = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; fp = wp[w]; }
            }
            out_vals[(size_t)r * 64 + pick] = fv;
            out_ids[(size_t)r * 64 + pick]  = fi;
            if (fp >= 0) sv[fp] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}

// Graph-capturable TP rank-local Top-16 packer & cross-rank merger (`tp.x.all_reduce_f32_exact`!).
// Packs `(val, (float)id)` in active `rk == rank` slice and zeroes all other rank slices in 1 launch!
// Using exact float integers `(float)id` (`0..202047 < 2^24`) avoids subnormal/FTZ loss during float sum.
extern "C" __global__ __launch_bounds__(256) void mg_df2_pack_top16_rank(
        const float* __restrict__ in_vals, const int* __restrict__ in_ids,
        float* __restrict__ ag_buf, int M, int rank, int world, int vocab_size) {
    MG_PDL_ENTRY();
    const int tot = world * M * 16;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= tot) return;
    const int k = idx & 15;
    const int rm = idx >> 4;
    const int r = rm % M;
    const int rk = rm / M;
    const size_t dst = ((size_t)rk * M + r) * 32 + 2 * k;
    if (rk == rank) {
        const int gi = in_ids[(size_t)r * 64 + k];
        const bool ok = (gi >= 0 && gi < vocab_size);
        ag_buf[dst + 0] = ok ? in_vals[(size_t)r * 64 + k] : -3.402823466e+38f;
        ag_buf[dst + 1] = ok ? (float)gi : (float)vocab_size;
    } else {
        ag_buf[dst + 0] = 0.0f;
        ag_buf[dst + 1] = 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_df2_merge_top16_ranks(
        const float* __restrict__ ag_buf,
        float* __restrict__ out_vals, int* __restrict__ out_ids,
        int M, int world, int vocab_size) {
    MG_PDL_ENTRY();
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (r >= M) return;
    const int total = min(128, world * 16);
    __shared__ float sv[128];
    __shared__ int   si[128];
    if (tid < 128) {
        if (tid < total) {
            const int rk = tid >> 4, k = tid & 15;
            const size_t src = ((size_t)rk * M + r) * 32 + 2 * k;
            const float v = ag_buf[src + 0];
            const long long gi_ll = llroundf(ag_buf[src + 1]);
            const bool ok = (gi_ll >= 0 && gi_ll < (long long)vocab_size);
            sv[tid] = ok ? v : -3.402823466e+38f;
            si[tid] = ok ? (int)gi_ll : 0x7fffffff;
        } else {
            sv[tid] = -3.402823466e+38f;
            si[tid] = 0x7fffffff;
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int pick = 0; pick < 16; ++pick) {
        if (warp == 0) {
            float lv = (lane < total) ? sv[lane] : -3.402823466e+38f;
            int   li = (lane < total) ? si[lane] : 0x7fffffff;
            int   lp = lane;
            for (int base = 32; base < total; base += 32) {
                const int idx = base + lane;
                if (idx < total) {
                    const float ov = sv[idx]; const int oi = si[idx];
                    if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lp = idx; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
                const int   op = __shfl_xor_sync(0xFFFFFFFFu, lp, off);
                if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lp = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)r * 64 + pick] = lv;
                out_ids[(size_t)r * 64 + pick]  = li;
                if (lp >= 0 && lp < 128) sv[lp] = -3.402823466e+38f;
            }
        }
        __syncwarp();
    }
}
