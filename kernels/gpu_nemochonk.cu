// =============================================================================
// kernels/gpu_nemochonk.cu — Blackwell SM121a CUDA kernel suite for NemoChonk
//   (`Nano-95B-A7B` & `Flash-422B-A24B`):
//   - 00_common.cuh          : PDL ABI, norms, clamped ReLU^2, MTP concat, FP32 sampling/schema
//   - 10_dense_bf12_bf16.cuh : Lossless BF12 B32 + BF16 dense GEMM & FP32 LM head
//   - 20_wide_res.cuh        : 3-stream wide_residual fused single/dual read-norm & write
//   - 30_gdp_householder.cuh : Gated DeltaProduct (J=3 Householder) conv1d, recurrence, Mamba-2 gate
//   - 40_dsa_mqa.cuh         : DSA NoPE MQA (n_kv_heads=1) FP8/BF12/BF16/NVFP4 KV & FP8 indexer
//   - 50_moe_mxfp4.cuh       : Native OCP MXFP4 W4A8 TC 2-matrix clamped-ReLU^2 LatentMoE
//   - 55_moe_tfq5.cuh        : VeloQ1 TFP5 v5 2-matrix clamped-ReLU^2 LatentMoE
//   - 60_pixtral_vit.cuh     : 30-layer Pixtral ViT (2D interleaved RoPE, channel-major 2x2 merger)
//
// Invariants enforced by `parity_guards`:
//   - ZERO `.local` register spills across every `.entry` on `sm_121a`
//   - 100% Programmatic Dependent Launch (`NC_PDL_ENTRY()` in every `.entry`)
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0x0ULL
#endif

#include "gpu_nemochonk/00_common.cuh"
#include "gpu_nemochonk/10_dense_bf12_bf16.cuh"
#include "gpu_nemochonk/20_wide_res.cuh"
#include "gpu_nemochonk/30_gdp_householder.cuh"
#include "gpu_nemochonk/40_dsa_mqa.cuh"
#include "gpu_nemochonk/50_moe_mxfp4.cuh"
#include "gpu_nemochonk/55_moe_tfq5.cuh"
#include "gpu_nemochonk/60_pixtral_vit.cuh"
#include "gpu_nemochonk/70_dflash2.cuh"
