// =============================================================================
// kernels/gpu_glm53.cu — zai-org/GLM-5.3 (`glm_moe_dsa`) & GLM-5.3-Flash (`glm5_next`, sm_121a).
// Primary targets:
//   - wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC       (MCG codebook 0xCBAC1FED, K4 experts + K6 core + MTP L78)
//   - wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1 (MUL1 codebook 0x83DCD12D, K4 experts + K6 core + BF16 Vision + MTP L45)
//   - RedHatAI/GLM-5.3-{Flash-,}speculator.dspark (DSpark SWA-2048 + rank-256 Markov + confidence head)
//   - incoai/GLM-5.3-{Flash-,}DFlash2             (DFlash2 SWA-2048 + GroupedDynamicConv + rank-256 CandidateSelector)
//
// Section bands (all *.cuh under kernels/gpu_glm53/ are hashed into KERNEL_BUILD_ID by build.rs):
//   00_common.cuh         — build-id stamp, PDL macros, RMSNorm, LayerNorm+bias, unclamped & clamped SwiGLU, MTP concat-norm, schema mask, topk64
//   10_exl3_mcg_mul1.cuh  — EXL3 trellis GEMV/GEMM & Grouped K4 MoE kernels supporting BOTH MCG and MUL1 + BF16 dense GEMM
//   20_mhc.cuh            — GLM-5.3-Flash 4-stream manifold-constrained Hyper-Connections (20-iter Sinkhorn-Knopp)
//   30_kda.cuh            — GLM-5.3-Flash 64-head Kimi Delta Attention (safe_gate_lower_bound=-5.0, Base-S + Rank-1 verify rollback)
//   40_dsa_mla.cuh        — GLM-5.3 Interleaved-RoPE MLA + Full/Shared DSA & GLM-5.3-Flash NoPE MLA + index_kpool=4 DSA (+ lossless BF12 KV)
//   50_moe_router.cuh     — 256/288-expert sigmoid + e_score_correction_bias top-8 router (routed_scaling_factor=2.5)
//   60_vision.cuh         — Glm5NextVisionModel axial 2D RoPE, per-head QK RMSNorm, bidirectional ViT attn, exact-erf GELU, splice
//   70_dspark_dflash2.cuh — Unified DSpark + DFlash2 CUDA-graph-safe SWA attention, GroupedDynamicConv, and rank-0 T>=0 Markov/Selector walk
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ __launch_bounds__(32) void glm53_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) {
        *out = KERNEL_BUILD_ID;
    }
}

#define GLM53_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

#include "gpu_glm53/00_common.cuh"
#include "gpu_glm53/09_l2_paced.cuh"
#include "gpu_glm53/10_exl3_mcg_mul1.cuh"
#include "gpu_glm53/12_nvfp4_dense.cuh"
#include "gpu_glm53/13_fp8_b32.cuh"
#include "gpu_glm53/14_bf12_gemm.cuh"
#include "gpu_glm53/15_tfq5_moe.cuh"
#include "gpu_glm53/20_mhc.cuh"
#include "gpu_glm53/30_kda.cuh"
#include "gpu_glm53/40_dsa_mla.cuh"
#include "gpu_glm53/50_moe_router.cuh"
#include "gpu_glm53/60_vision.cuh"
#include "gpu_glm53/70_dspark_dflash2.cuh"
