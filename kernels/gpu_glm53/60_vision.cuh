#pragma once
// gpu_glm53/60_vision.cuh — Glm5NextVisionModel GPU primitives (24 blocks, D=1024, 16 heads, hd=64):
//   - Bias addition
//   - Per-head Q/K RMSNorm + Axial 2D RoPE (NeoX rotate_half, cos/sin [N, 64] F32)
//   - Bidirectional packed-sequence Flash-style ViT self-attention (per cu_seqlens image/video window)
//   - Spatial 2x2 downsample permute ([N_merged, 2, 2, 1024] -> [N_merged, 1024, 2, 2] = [N_merged, 4096])
//   - Exact erf GELU (`nn.GELU()`, approximate='none') for PatchMerger
//   - Vision token splice into LLM embeddings (`<|image|>` = 154854 / `<|video|>` = 154855)

// 1. Add 1D BF16 bias [D] to 2D BF16 matrix [M, D] in-place.
// grid: ((M * D + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_vis_add_bias_bf16(
        __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ bias,
        int M, int D) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * D;
    if (idx >= tot) return;
    const int col = idx % D;
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}

// 2. Unpack fused QKV [N, 3 * 1024] -> Q, K, V [N, 16, 64] with per-head RMSNorm + Axial 2D RoPE on Q & K!
//    Matches modeling_glm5_next.py L1720-1729:
//      qkv.reshape(N, 3, 16, 64) -> q_norm / k_norm -> apply_rotary_pos_emb_vision(q, k, cos, sin)
// grid: (N, 16), block: 64
extern "C" __global__ __launch_bounds__(64) void glm53_vis_qkv_norm_axial_rope_bf16(
        const __nv_bfloat16* __restrict__ qkv,     // [N, 3072]
        const __nv_bfloat16* __restrict__ q_norm,  // [64]
        const __nv_bfloat16* __restrict__ k_norm,  // [64]
        const float* __restrict__ cos_tab,         // [N, 64] F32
        const float* __restrict__ sin_tab,         // [N, 64] F32
        __nv_bfloat16* __restrict__ q_out,         // [N, 16, 64]
        __nv_bfloat16* __restrict__ k_out,         // [N, 16, 64]
        __nv_bfloat16* __restrict__ v_out,         // [N, 16, 64]
        int N, float eps) {
    GLM53_PDL_ENTRY();
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    if (n >= N || h >= 16) return;
    const int d = threadIdx.x; // 0..63
    const int lane = d & 31;
    const int warp = d >> 5;

    const __nv_bfloat16* row = qkv + (size_t)n * 3072;
    const float q_raw = __bfloat162float(row[0 * 1024 + h * 64 + d]);
    const float k_raw = __bfloat162float(row[1 * 1024 + h * 64 + d]);
    const __nv_bfloat16 v_raw = row[2 * 1024 + h * 64 + d];

    __shared__ float s_w[2];
    __shared__ float s_q[64];
    __shared__ float s_k[64];

    // Q RMSNorm (matching Glm5NextRMSNorm: bf16 cast before weight multiply, then float for RoPE)
    float q2 = glm53_warp_sum(q_raw * q_raw);
    if (lane == 0) s_w[warp] = q2;
    __syncthreads();
    if (d == 0) s_w[0] = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + eps);
    __syncthreads();
    const float q_inv = s_w[0];
    const float qn_bf = __bfloat162float(__float2bfloat16_rn(q_raw * q_inv));
    s_q[d] = __bfloat162float(__float2bfloat16_rn(qn_bf * __bfloat162float(q_norm[d])));
    __syncthreads();

    // K RMSNorm
    float k2 = glm53_warp_sum(k_raw * k_raw);
    if (lane == 0) s_w[warp] = k2;
    __syncthreads();
    if (d == 0) s_w[0] = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + eps);
    __syncthreads();
    const float k_inv = s_w[0];
    const float kn_bf = __bfloat162float(__float2bfloat16_rn(k_raw * k_inv));
    s_k[d] = __bfloat162float(__float2bfloat16_rn(kn_bf * __bfloat162float(k_norm[d])));
    __syncthreads();

    // NeoX rotate_half: cat(-x[32..64], x[0..32])
    const float cs = cos_tab[(size_t)n * 64 + d];
    const float sn = sin_tab[(size_t)n * 64 + d];
    const float q_rot = (d < 32) ? -s_q[d + 32] : s_q[d - 32];
    const float k_rot = (d < 32) ? -s_k[d + 32] : s_k[d - 32];

    const size_t out_idx = ((size_t)n * 16 + h) * 64 + d;
    q_out[out_idx] = __float2bfloat16_rn(fmaf(s_q[d], cs, q_rot * sn));
    k_out[out_idx] = __float2bfloat16_rn(fmaf(s_k[d], cs, k_rot * sn));
    v_out[out_idx] = v_raw;
}

// 3. Bidirectional ViT attention over packed variable-length sequences [cu_seqlens[s] .. cu_seqlens[s+1]).
// grid: (N, 16), block: 64
extern "C" __global__ __launch_bounds__(64) void glm53_vis_bidir_attn_bf16(
        const __nv_bfloat16* __restrict__ q,       // [N, 16, 64]
        const __nv_bfloat16* __restrict__ k,       // [N, 16, 64]
        const __nv_bfloat16* __restrict__ v,       // [N, 16, 64]
        const int* __restrict__ seq_bounds,        // [N, 2] -> (seq_start, seq_end) per token
        __nv_bfloat16* __restrict__ out,           // [N, 16, 64]
        int N) {
    GLM53_PDL_ENTRY();
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    if (qi >= N || h >= 16) return;
    const int d = threadIdx.x; // 0..63
    const int lane = d & 31;
    const int warp = d >> 5;

    const int s0 = seq_bounds[(size_t)qi * 2 + 0];
    const int s1 = seq_bounds[(size_t)qi * 2 + 1];
    const float qd = __bfloat162float(q[((size_t)qi * 16 + h) * 64 + d]);
    const float scale = 0.125f; // 64^-0.5

    __shared__ float s_w[2];
    __shared__ float s_dot;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int ki = s0; ki < s1; ++ki) {
        const size_t k_off = ((size_t)ki * 16 + h) * 64 + d;
        const float kd = __bfloat162float(k[k_off]);
        float prod = glm53_warp_sum(qd * kd);
        if (lane == 0) s_w[warp] = prod;
        __syncthreads();
        if (d == 0) s_dot = (s_w[0] + s_w[1]) * scale;
        __syncthreads();
        const float score = s_dot;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p = expf(score - m_new);
        const float vd = __bfloat162float(v[k_off]);
        acc = fmaf(acc, alpha, p * vd);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[((size_t)qi * 16 + h) * 64 + d] = __float2bfloat16_rn(acc * inv_l);
}

// 3b. High-throughput Tiled BF16 Tensor-Core FlashAttention-2 for packed bidirectional ViT (`D=64`, `H=16`).
//     - `BQ = 64` (4 warps x 16 query rows), `BK = 32` keys/tile, `D = 64`, static smem = 9.2 KiB, 0 `.local` spills.
//     - Every query tile belongs to ONE image `[seq_start, seq_end)` via `tile_desc[tile_idx * 4 + {0..3}]`.
//     - `Q @ K^T` (`m16n8k16`) output register layout matches `P @ V` (`m16n8k16`) A-operand layout directly,
//       eliminating intermediate P shared memory and extra barriers (only 2 `__syncthreads()` per 32-key tile).
// grid: (num_tiles, 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_vis_bidir_attn_tc_bf16(
        const __nv_bfloat16* __restrict__ q,       // [N, 16, 64]
        const __nv_bfloat16* __restrict__ k,       // [N, 16, 64]
        const __nv_bfloat16* __restrict__ v,       // [N, 16, 64]
        const int* __restrict__ tile_desc,         // [num_tiles, 4] -> (q0, q1, s0, s1)
        __nv_bfloat16* __restrict__ out,           // [N, 16, 64]
        int num_tiles) {
    GLM53_PDL_ENTRY();
    const int tile_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tile_idx >= num_tiles || h >= 16) return;

    const int q0 = tile_desc[tile_idx * 4 + 0];
    const int q1 = tile_desc[tile_idx * 4 + 1];
    const int s0 = tile_desc[tile_idx * 4 + 2];
    const int s1 = tile_desc[tile_idx * 4 + 3];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int r = lane & 3;      // 0..3

    const int q_lo = q0 + warp * 16 + g;
    const int q_hi = q_lo + 8;

    // Load Q[16, 64] once into warp registers (4 x m16k16 fragments)
    uint32_t qf[4][4];
    const uint32_t* q_lo32 = (q_lo < q1) ? reinterpret_cast<const uint32_t*>(q + ((size_t)q_lo * 16 + h) * 64) : nullptr;
    const uint32_t* q_hi32 = (q_hi < q1) ? reinterpret_cast<const uint32_t*>(q + ((size_t)q_hi * 16 + h) * 64) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int u0 = ks * 8 + r;
        const int u1 = u0 + 4;
        qf[ks][0] = q_lo32 ? __ldg(&q_lo32[u0]) : 0u;
        qf[ks][1] = q_hi32 ? __ldg(&q_hi32[u0]) : 0u;
        qf[ks][2] = q_lo32 ? __ldg(&q_lo32[u1]) : 0u;
        qf[ks][3] = q_hi32 ? __ldg(&q_hi32[u1]) : 0u;
    }

    // Output accumulator O[16, 64] = 8 x m16n8 tiles (32 float regs)
    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f, l_hi = 0.0f;

    __shared__ uint32_t s_k[32][36];
    __shared__ uint16_t s_v[32][72];

    const int load_row0 = tid >> 5; // 0..3
    const int load_u = tid & 31;    // 0..31 (covers all 64 BF16 elems per row)
    constexpr float scale = 0.125f; // 64^-0.5

    for (int k0 = s0; k0 < s1; k0 += 32) {
        const int n_cur = min(32, s1 - k0);
        // Cooperative coalesced load of K[32, 64] and V[32, 64] into padded shared memory
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int kr = rr * 4 + load_row0;
            const int ki = k0 + kr;
            if (ki < s1) {
                const size_t off = ((size_t)ki * 16 + h) * 64;
                const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k + off);
                const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v + off);
                s_k[kr][load_u] = __ldg(&k32[load_u]);
                reinterpret_cast<uint32_t*>(&s_v[kr][0])[load_u] = __ldg(&v32[load_u]);
            } else {
                s_k[kr][load_u] = 0u;
                reinterpret_cast<uint32_t*>(&s_v[kr][0])[load_u] = 0u;
            }
        }
        __syncthreads();

        // S = Q @ K^T -> [16, 32] = 4 x m16n8 tiles
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int u0 = ks * 8 + r;
            const int u1 = u0 + 4;
            const uint32_t a0 = qf[ks][0];
            const uint32_t a1 = qf[ks][1];
            const uint32_t a2 = qf[ks][2];
            const uint32_t a3 = qf[ks][3];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = s_k[nt * 8 + g][u0];
                const uint32_t b1 = s_k[nt * 8 + g][u1];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(s[nt][0]), "+f"(s[nt][1]), "+f"(s[nt][2]), "+f"(s[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        // Warp-local online softmax across the 4 lanes (r = 0..3) sharing each query row
        float t_lo = -1e30f;
        float t_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + r * 2;
            const int c1 = c0 + 1;
            s[nt][0] = (c0 < n_cur) ? (s[nt][0] * scale) : -1e30f;
            s[nt][1] = (c1 < n_cur) ? (s[nt][1] * scale) : -1e30f;
            s[nt][2] = (c0 < n_cur) ? (s[nt][2] * scale) : -1e30f;
            s[nt][3] = (c1 < n_cur) ? (s[nt][3] * scale) : -1e30f;
            t_lo = fmaxf(t_lo, fmaxf(s[nt][0], s[nt][1]));
            t_hi = fmaxf(t_hi, fmaxf(s[nt][2], s[nt][3]));
        }
        t_lo = fmaxf(t_lo, __shfl_xor_sync(0xFFFFFFFFu, t_lo, 1));
        t_lo = fmaxf(t_lo, __shfl_xor_sync(0xFFFFFFFFu, t_lo, 2));
        t_hi = fmaxf(t_hi, __shfl_xor_sync(0xFFFFFFFFu, t_hi, 1));
        t_hi = fmaxf(t_hi, __shfl_xor_sync(0xFFFFFFFFu, t_hi, 2));

        const float m_new_lo = fmaxf(m_lo, t_lo);
        const float m_new_hi = fmaxf(m_hi, t_hi);
        const float alpha_lo = (m_lo > -1e29f) ? expf(m_lo - m_new_lo) : 0.0f;
        const float alpha_hi = (m_hi > -1e29f) ? expf(m_hi - m_new_hi) : 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= alpha_lo;
            o[nt][1] *= alpha_lo;
            o[nt][2] *= alpha_hi;
            o[nt][3] *= alpha_hi;
        }

        uint32_t p_lo_u32[4];
        uint32_t p_hi_u32[4];
        float sum_lo = 0.0f;
        float sum_hi = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + r * 2;
            const int c1 = c0 + 1;
            const float p0 = (c0 < n_cur) ? expf(s[nt][0] - m_new_lo) : 0.0f;
            const float p1 = (c1 < n_cur) ? expf(s[nt][1] - m_new_lo) : 0.0f;
            const float p2 = (c0 < n_cur) ? expf(s[nt][2] - m_new_hi) : 0.0f;
            const float p3 = (c1 < n_cur) ? expf(s[nt][3] - m_new_hi) : 0.0f;
            sum_lo += p0 + p1;
            sum_hi += p2 + p3;
            const __nv_bfloat162 b_lo = __floats2bfloat162_rn(p0, p1);
            const __nv_bfloat162 b_hi = __floats2bfloat162_rn(p2, p3);
            p_lo_u32[nt] = *reinterpret_cast<const uint32_t*>(&b_lo);
            p_hi_u32[nt] = *reinterpret_cast<const uint32_t*>(&b_hi);
        }
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 1);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 1);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 2);
        l_lo = fmaf(l_lo, alpha_lo, sum_lo);
        l_hi = fmaf(l_hi, alpha_hi, sum_hi);
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        // O += P @ V -> 2 k-steps of 16 keys (ks=0: keys 0..15, ks=1: keys 16..31)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t a0 = p_lo_u32[ks * 2 + 0];
            const uint32_t a1 = p_hi_u32[ks * 2 + 0];
            const uint32_t a2 = p_lo_u32[ks * 2 + 1];
            const uint32_t a3 = p_hi_u32[ks * 2 + 1];
            const int ke0 = ks * 16 + r * 2;
            const int ke1 = ke0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col_n = nt * 8 + g;
                const uint32_t b0 = (uint32_t)s_v[ke0][col_n] | ((uint32_t)s_v[ke0 + 1][col_n] << 16);
                const uint32_t b1 = (uint32_t)s_v[ke1][col_n] | ((uint32_t)s_v[ke1 + 1][col_n] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    __nv_bfloat16* out_lo = (q_lo < q1) ? (out + ((size_t)q_lo * 16 + h) * 64) : nullptr;
    __nv_bfloat16* out_hi = (q_hi < q1) ? (out + ((size_t)q_hi * 16 + h) * 64) : nullptr;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + r * 2;
        if (out_lo) {
            out_lo[c]     = __float2bfloat16_rn(o[nt][0] * inv_lo);
            out_lo[c + 1] = __float2bfloat16_rn(o[nt][1] * inv_lo);
        }
        if (out_hi) {
            out_hi[c]     = __float2bfloat16_rn(o[nt][2] * inv_hi);
            out_hi[c + 1] = __float2bfloat16_rn(o[nt][3] * inv_hi);
        }
    }
}

// 4. Spatial 2x2 downsample input permute matching modeling_glm5_next.py L1962-1966:
//    src: [N_merged, 2, 2, C=1024] -> permute(0, 3, 1, 2) -> dst: [N_merged, C=1024, 2, 2] = [N_merged, 4096]
//    so Conv2d(1024->4096, k=2, s=2) executes as ONE coalesced 4096x4096 BF16 GEMM + bias!
// grid: (N_merged, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_vis_permute_2x2_bf16(
        const __nv_bfloat16* __restrict__ src,   // [N_merged * 4, 1024]
        __nv_bfloat16* __restrict__ dst,         // [N_merged, 4096]
        int N_merged, int C) {
    GLM53_PDL_ENTRY();
    const int m = blockIdx.x;
    if (m >= N_merged) return;
    const __nv_bfloat16* s_blk = src + (size_t)m * (size_t)(4 * C);
    __nv_bfloat16* d_blk = dst + (size_t)m * (size_t)(4 * C);
    for (int c = threadIdx.x; c < C; c += 256) {
        d_blk[(size_t)c * 4 + 0] = s_blk[(size_t)0 * C + c];
        d_blk[(size_t)c * 4 + 1] = s_blk[(size_t)1 * C + c];
        d_blk[(size_t)c * 4 + 2] = s_blk[(size_t)2 * C + c];
        d_blk[(size_t)c * 4 + 3] = s_blk[(size_t)3 * C + c];
    }
}

// 5. Exact erf GELU (`nn.GELU()`, approximate='none'): x * 0.5 * (1 + erf(x / sqrt(2))).
// grid: ((N + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_gelu_exact_bf16(
        __nv_bfloat16* __restrict__ x, int N) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float v = __bfloat162float(x[idx]);
    const float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16_rn(y);
}

// 6. Splice vision embeddings [N_vis, H] into token embeddings [M, H] at `pos_map[t] >= 0`.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_vision_splice_bf16(
        __nv_bfloat16* __restrict__ tok_emb,
        const __nv_bfloat16* __restrict__ vis_emb,
        const int* __restrict__ pos_map,
        int M, int H) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int vi = pos_map[t];
    if (vi < 0) return;
    __nv_bfloat16* dst = tok_emb + (size_t)t * H;
    const __nv_bfloat16* src = vis_emb + (size_t)vi * H;
    for (int i = threadIdx.x; i < H; i += 256) dst[i] = src[i];
}

// 7. Zero out image placeholder token slots (`pos_map[t] >= 0`) on non-head TP ranks BEFORE the
//    single embedding `all_reduce_bf16`, so text embeddings reduce cleanly (1x, never 2x/world-x)
//    while rank 0's spliced vision features broadcast across all ranks in the same single collective!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_vision_zero_slots_bf16(
        __nv_bfloat16* __restrict__ tok_emb,
        const int* __restrict__ pos_map,
        int M, int H) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    if (pos_map[t] < 0) return;
    __nv_bfloat16* dst = tok_emb + (size_t)t * H;
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int i = threadIdx.x; i < H; i += 256) dst[i] = z;
}
