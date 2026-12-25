// =============================================================================
// kernels/gpu_hy4.cu — HYV4Flash (`Hy4-flash-VeloQ1`, sm_121a PDL module).
// Supports:
//   - Hy4-flash-VeloQ1-2.00bpw-Speed (TFP5 v5 LatentMoE + CHALICE-NVFP4/BF12/FP8 Dense + Engram + 5L DFly2 + 27L ViT)
//   - Hy4-flash-VeloQ1-3.35bpw-Quality (TFP5 v5 LatentMoE + BF12/BF16 Dense + Engram + 5L DFly2 + 27L ViT)
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ __launch_bounds__(32) void hy4_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) {
        *out = KERNEL_BUILD_ID;
    }
}

#define HY4_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

#define GLM53_PDL_ENTRY() HY4_PDL_ENTRY()

#include "gpu_glm53/00_common.cuh"
#include "gpu_glm53/09_l2_paced.cuh"
#include "gpu_glm53/12_nvfp4_dense.cuh"
#include "gpu_glm53/13_fp8_b32.cuh"
#include "gpu_glm53/14_bf12_gemm.cuh"
#include "gpu_glm53/15_tfq5_moe.cuh"
#include "gpu_glm53/41_mla_tc_shared.cuh"
#include "gpu_glm53/50_moe_router.cuh"
#include "gpu_glm53/71_lm_head_2bit.cuh"

#include "gpu_hy4/00_hy4_common.cuh"
#include "gpu_hy4/10_ihc4_engram.cuh"
#include "gpu_hy4/20_indexer_mla.cuh"
#include "gpu_hy4/30_vit_dfly2.cuh"
