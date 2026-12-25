// =============================================================================
// kernels/gpu_muse_glimmer.cu — Meta Muse-Glimmer-1.5-30B (`model_type: "muse_glimmer"`)
// Blackwell SM121a PDL kernel suite:
//   1. `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`W4A16` F128 + `W4A4` OMMA prefill + MXFP8 ViT)
//   2. `meta-models/Muse-Glimmer-1.5-30B` (0-ULP lossless `Bf12B32` & raw `Bf16B32`)
//   3. `Muse-Glimmer-1.5-30B-*-assistant` (`DFlash2DraftModel` + grouped conv + bilinear selector)
// Strictly 0 `.local` stack frames across every kernel, 100% PDL (`griddepcontrol.wait`).
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <stdint.h>

#ifndef KERNEL_BUILD_ID
#define KERNEL_BUILD_ID 0ULL
#endif

extern "C" __global__ void mg_kernel_build_id(unsigned long long* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = KERNEL_BUILD_ID;
}

#define MG_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

__device__ __forceinline__ void mg_l2_prefetch(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

#define MG_PDL_ENTRY_PREFETCH(ptr, bytes) do { \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    if (threadIdx.x == 0 && (bytes) > 0) mg_l2_prefetch((ptr), (bytes)); \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
} while (0)

#include "gpu_muse_glimmer/00_common.cuh"
#include "gpu_muse_glimmer/10_nvfp4_gemm.cuh"
#include "gpu_muse_glimmer/20_bf12_gemm.cuh"
#include "gpu_muse_glimmer/30_attn_kv.cuh"
#include "gpu_muse_glimmer/40_sample_mask.cuh"
#include "gpu_muse_glimmer/50_dflash2.cuh"
#include "gpu_muse_glimmer/60_vision_mxfp8.cuh"
