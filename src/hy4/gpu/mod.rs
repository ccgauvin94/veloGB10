//! `hy4::gpu` — `gpu_hy4` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake (`hy4_kernel_build_id`),
//! dual-stream PDL dispatch, and unified `CHALICE-NVFP4` / `FP8-B32` / `BF12` / `BF16` GEMMs.

pub mod stage;
pub mod weights;

use crate::dispatch_assert;
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

pub const MAX_VERIFY_HY4: usize = 32;
const STRIP_BF16_ELEMS: usize = 8 * 1024 * 1024;
const CUBLAS_WS_BYTES: usize = 16 * 1024 * 1024;

struct SendCublas(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for SendCublas {}
unsafe impl Sync for SendCublas {}

static GLOBAL: OnceLock<Hy4Kernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "hy4_kernel_build_id",
    // shared glm53 primitives
    "glm53_rmsnorm_bf16",
    "glm53_mtp_concat_norm_bf16",
    "glm53_layernorm_bf16",
    "glm53_swiglu_bf16",
    "glm53_bf16_add_inplace",
    "glm53_bf16_add_slice_inplace",
    "glm53_bf16_to_f32",
    "glm53_f32_to_bf16",
    "glm53_embed_gather_bf16",
    "glm53_apply_schema_mask",
    "glm53_argmax_bf16",
    "glm53_topk64_bf16",
    "glm53_topk64_bf16_packed",
    "glm53_drafter_lm_head_2bit_screen",
    "glm53_drafter_shortlist_512",
    "glm53_drafter_rescore_nv4",
    "glm53_drafter_rescore_bf12",
    "glm53_drafter_rescore_fp8",
    "glm53_drafter_rescore_bf16",
    "glm53_drafter_topk_shortlist",
    "glm53_log_softmax_stats_bf16",
    "glm53_compact_rows_inplace_bf16",
    "glm53_l2_paced",
    // dense NVFP4 / FP8-B32 / BF12
    "glm53_nv4_gemm",
    "glm53_nv4_gemm_ks4",
    "glm53_nv4_gemm_ks8",
    "glm53_nv4_kda_qkv3",
    "glm53_nv4_pair2",
    "glm53_nv4_pair2_ks4",
    "glm53_nv4_pair2_ks8",
    "glm53_nv4_gemm_pf",
    "glm53_nv4_dequant_rows",
    "glm53_fp8_b32_dec_ks1",
    "glm53_fp8_b32_dec_ks2",
    "glm53_fp8_b32_dec_ks4",
    "glm53_fp8_b32_dec_ks8",
    "glm53_fp8_b32_kda_qkv3",
    "glm53_fp8_b32_pair2",
    "glm53_fp8_b32_triple3",
    "glm53_fp8_b32_dequant_rows",
    "glm53_fp8_b32_quant_x",
    "glm53_fp8_b32_gemm_tc_pf",
    "glm53_bf12_gemm_ks1",
    "glm53_bf12_gemm_ks4",
    "glm53_bf12_gemm_ks8",
    "glm53_bf12_gemm_ks8_m8",
    "glm53_bf12_kda_qkv3",
    "glm53_bf12_pair2",
    "glm53_bf12_pair2_m8",
    "glm53_bf12_triple3",
    "glm53_bf12_triple3_m8",
    "glm53_bf12_dequant_rows",
    "glm53_bf12_gemm_pf",
    // TFQ5 + router
    "glm53_moe_router_topk",
    "glm53_tfq5_moe_plan_dec",
    "glm53_tfq5_moe_plan_w64",
    "glm53_tfq5_moe_prep_w13",
    "glm53_tfq5_moe_w13_grouped",
    "glm53_tfq5_moe_swiglu_prep_w2",
    "glm53_tfq5_moe_w2_grouped",
    "glm53_tfq5_moe_post_reduce_bf16",
    "glm53_tfq5_moe_post_reduce_bf16_dpdl",
    "glm53_tfq5_moe_prep_w13_fp8",
    "glm53_tfq5_moe_w13_narrow_fp8",
    "glm53_tfq5_moe_w13_wide_fp8",
    "glm53_tfq5_moe_swiglu_prep_w2_fp8",
    "glm53_tfq5_moe_w2_narrow_fp8",
    "glm53_tfq5_moe_w2_wide_fp8",
    "glm53_tfq5_moe_plan_w64_wt",
    "glm53_tfq5_moe_prep_w13_fp8_wt",
    "glm53_tfq5_moe_gu_swiglu_wide_fp8",
    "glm53_tfq5_moe_down_wide_fp8_bf16",
    "glm53_tfq5_moe_down_wide_fp8_bf16_m",
    "glm53_tfq5_moe_plan_w128_wt",
    "glm53_tfq5_moe_prep_w13_fp8_wt128",
    "glm53_tfq5_moe_gu_swiglu_wide128_fp8",
    "glm53_tfq5_moe_down_wide128_fp8_bf16",
    "glm53_tfq5_moe_prep_w13_fp4_wt",
    "glm53_tfq5_moe_gu_swiglu_wide_fp4",
    "glm53_tfq5_moe_down_wide_fp4_bf16",
    "glm53_tfq5_moe_down_wide_fp4_bf16_m",
    "glm53_tfq5_tier_doorbell",
    "glm53_tfq5_tier_prefetch",
    // hy4 common + iHC-4 + Engram
    "hy4_embed_vision_tile4_bf16",
    "hy4_add_bias_bf16_inplace",
    "hy4_bf16_add_inplace_dpdl",
    "hy4_add2_rmsnorm_bf16",
    "hy4_bf16_add_inplace_scale",
    "hy4_apply_penalties_bf16",
    "hy4_sample_full_vocab_bf16",
    "hy4_topk64_sample_bf16",
    "hy4_pack_2bit_from_bf12",
    "hy4_shortlist512_sample_f32",
    "hy4_tp_gather_sample_row_f32",
    "hy4_ihc_pre_collapse_norm_bf16",
    "hy4_ihc_post_add_bf16",
    "hy4_hc_head_collapse_norm_bf16",
    "hy4_engram_fp8_norm_bf16",
    "hy4_engram_gate_add_bf16",
    // hy4 Compressed Indexer + Gated MLA
    "glm53_mla_absorb_q_tc",
    "hy4_mla_rope_q_interleave_bf16",
    "hy4_mla_absorb_q_bf16",
    "hy4_mla_prep_kv_interleave",
    "hy4_mla_prep_kv_interleave_batch",
    "hy4_idx_prep_q_tok_bf16",
    "hy4_idx_prep_q_tok_batch_bf16",
    "hy4_idx_compress_kpool_f32",
    "hy4_idx_compress_kpool_batch_f32",
    "hy4_idx_score_groups_bf16",
    "hy4_idx_score_groups_batch_bf16",
    "hy4_idx_select_topk_groups",
    "hy4_idx_select_topk_tree",
    "hy4_mla_decode_splitk",
    "hy4_mla_decode_splitk_batch",
    "hy4_mla_decode_splitk_tree",
    "hy4_tree_compact_kv_idx",
    "hy4_mla_decode_reduce_sink",
    "hy4_mla_project_o_gate_bf16",
    "hy4_mla_prefill_tc",
    "hy4_mla_project_o_gate_tc",
    // hy4 ViT + DFly2
    "hy4_vit_patch_pos_bf16",
    "hy4_vit_attn_bf16",
    "hy4_vit_pack_heads_bf16",
    "hy4_vit_unpack_heads_bf16",
    "hy4_vit_softmax_f32_to_bf16",
    "hy4_vit_gelu_bf16_inplace",
    "hy4_vit_perceive_gather_norm_bf16",
    "hy4_vit_append_newline_bf16",
    "hy4_dfly_mtp_slot0_add_bf16",
    "hy4_dfly_mla_attn_sink",
    "hy4_dfly_mla_attn_splitk",
];

pub struct KArgs {
    vals: [u64; 32],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 32], len: 0 }
    }
}

impl KArgs {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn v<T: Copy>(&mut self, v: T) -> &mut Self {
        debug_assert!(std::mem::size_of::<T>() <= 8 && self.len < self.vals.len());
        let mut word = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                &v as *const T as *const u8,
                &mut word as *mut u64 as *mut u8,
                std::mem::size_of::<T>(),
            );
        }
        self.vals[self.len] = word;
        self.len += 1;
        self
    }

    #[inline]
    pub fn ptrs(&mut self) -> ([*mut c_void; 32], usize) {
        let mut out = [std::ptr::null_mut(); 32];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

pub trait DevAddr {
    fn dev_addr(&self) -> u64;
}

impl<T> DevAddr for CudaSlice<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        *self.device_ptr()
    }
}

impl<T> DevAddr for crate::vmm_arena::WeightBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.device_ptr_u64()
    }
}

impl<T> DevAddr for crate::kv_vmm::planes::KvBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.ptr_u64()
    }
}

#[inline]
pub fn dp<S: DevAddr>(s: &S) -> u64 {
    s.dev_addr()
}

/// Zero-copy pinned host+device mapped buffer (`cuMemHostAlloc(..., DEVICEMAP)`).
pub struct MappedBuf<T> {
    host: *mut T,
    dev: sys::CUdeviceptr,
    len: usize,
}
unsafe impl<T: Send> Send for MappedBuf<T> {}
unsafe impl<T: Sync> Sync for MappedBuf<T> {}

impl<T: Default + Copy> MappedBuf<T> {
    pub fn alloc_zeros(dev: &CudaDevice, len: usize) -> Result<Self> {
        dev.bind_to_thread()?;
        let nbytes = len.max(1) * std::mem::size_of::<T>();
        let mut host: *mut c_void = std::ptr::null_mut();
        let flags = (sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) as u32;
        let r0 = unsafe { sys::cuMemHostAlloc(&mut host, nbytes, flags) };
        ensure!(
            r0 == sys::CUresult::CUDA_SUCCESS && !host.is_null(),
            "hy4 cuMemHostAlloc({nbytes} B): {r0:?}"
        );
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, nbytes) };
        let mut dptr: sys::CUdeviceptr = 0;
        let r1 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, host, 0) };
        if r1 != sys::CUresult::CUDA_SUCCESS {
            unsafe { let _ = sys::cuMemFreeHost(host); }
            anyhow::bail!("hy4 cuMemHostGetDevicePointer_v2: {r1:?}");
        }
        Ok(Self {
            host: host as *mut T,
            dev: dptr,
            len,
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.host, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.host, self.len) }
    }
}

impl<T> DevAddr for MappedBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.dev as u64
    }
}

impl<T> Drop for MappedBuf<T> {
    fn drop(&mut self) {
        if !self.host.is_null() {
            unsafe { let _ = sys::cuMemFreeHost(self.host as *mut c_void); }
            self.host = std::ptr::null_mut();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Hy4L2PacedArgs {
    pub ptr: [u64; 16],
    pub run: [u64; 16],
    pub stride: [u64; 16],
    pub count: [u64; 16],
    pub n: i32,
    pub pad_: i32,
    pub delay_ns: u64,
    pub wave_ns: u64,
}

impl Hy4L2PacedArgs {
    pub fn from_ranges(ranges: &[(u64, usize)], budget_bytes: usize) -> Self {
        let mut out = Self {
            ptr: [0u64; 16],
            run: [0u64; 16],
            stride: [0u64; 16],
            count: [0u64; 16],
            n: 0,
            pad_: 0,
            delay_ns: 0,
            wave_ns: 4559,
        };
        let mut rem = budget_bytes;
        for &(p, len) in ranges {
            if out.n >= 16 || rem < 16 {
                break;
            }
            let take = len.min(rem) & !15usize;
            if p == 0 || take == 0 {
                continue;
            }
            let idx = out.n as usize;
            out.ptr[idx] = p;
            out.run[idx] = take as u64;
            out.stride[idx] = take as u64;
            out.count[idx] = 1;
            out.n += 1;
            rem -= take;
        }
        out
    }
}

#[inline]
pub fn dtoh_subslice<T: cudarc::driver::DeviceRepr + Default + Clone>(
    dev: &CudaDevice,
    s: &CudaSlice<T>,
    len: usize,
) -> Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    ensure!(len <= s.len(), "hy4 dtoh_subslice len {len} > slice len {}", s.len());
    let nbytes = len * std::mem::size_of::<T>();
    let mut out = vec![T::default(); len];
    if let Some(k) = GLOBAL.get() {
        k.sync()?;
    }
    dev.bind_to_thread()?;
    let r = unsafe { sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, *s.device_ptr(), nbytes) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 cuMemcpyDtoH_v2({nbytes} B): {r:?}");
    Ok(out)
}

#[inline]
pub fn htod_async_subslice<T: cudarc::driver::DeviceRepr>(
    stream: sys::CUstream,
    src: &[T],
    dst: &mut CudaSlice<T>,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    ensure!(src.len() <= dst.len(), "hy4 htod_async_subslice len {} > {}", src.len(), dst.len());
    let nbytes = src.len() * std::mem::size_of::<T>();
    let r = unsafe { sys::cuMemcpyHtoDAsync_v2(*dst.device_ptr(), src.as_ptr() as *const c_void, nbytes, stream) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 cuMemcpyHtoDAsync_v2({nbytes} B): {r:?}");
    Ok(())
}

pub struct Hy4Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    pub ctx: sys::CUcontext,
    pub stream: sys::CUstream,
    pub aux_stream: sys::CUstream,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
    blas_main: SendCublas,
    blas_aux: SendCublas,
    _blas_ws_main: CudaSlice<u8>,
    _blas_ws_aux: CudaSlice<u8>,
    strip_main: CudaSlice<u16>,
    strip_aux: CudaSlice<u16>,
    pub pdl: bool,
}
unsafe impl Send for Hy4Kernels {}
unsafe impl Sync for Hy4Kernels {}

impl Hy4Kernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let loaded = Self::load(dev)?;
        let _ = GLOBAL.set(loaded);
        Ok(GLOBAL.get().expect("hy4 GLOBAL initialized"))
    }

    pub fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        dispatch_assert::init_from_opts();
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("hy4 ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_HY4).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_hy4: {e}"))?;
        let mut funcs = HashMap::with_capacity(FNS.len());
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_hy4::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        for &(name, smem_bytes) in &[
            ("glm53_tfq5_moe_down_wide_fp8_bf16_m", 86_528i32),
            ("glm53_tfq5_moe_down_wide_fp4_bf16_m", 56_320i32),
            ("glm53_tfq5_moe_gu_swiglu_wide128_fp8", 90_112i32),
            ("glm53_tfq5_moe_down_wide128_fp8_bf16", 57_344i32),
        ] {
            if let Some(&f) = funcs.get(name) {
                let r = unsafe {
                    sys::cuFuncSetAttribute(
                        f,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_bytes,
                    )
                };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuFuncSetAttribute({name}): {r:?}");
            }
        }

        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "hy4 cuStreamCreate: {sr:?}");

        let mut aux_st: sys::CUstream = std::ptr::null_mut();
        let ar = unsafe { sys::cuStreamCreate(&mut aux_st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(ar == sys::CUresult::CUDA_SUCCESS && !aux_st.is_null(), "hy4 aux cuStreamCreate: {ar:?}");

        let mut ev_fork: sys::CUevent = std::ptr::null_mut();
        let mut ev_join: sys::CUevent = std::ptr::null_mut();
        let ef = unsafe { sys::cuEventCreate(&mut ev_fork, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        let ej = unsafe { sys::cuEventCreate(&mut ev_join, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(ef == sys::CUresult::CUDA_SUCCESS && ej == sys::CUresult::CUDA_SUCCESS, "hy4 cuEventCreate");

        let make_blas = |s: sys::CUstream| -> Result<(SendCublas, CudaSlice<u8>)> {
            let mut bh: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
            let c0 = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut bh) };
            ensure!(c0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !bh.is_null(), "hy4 cublasCreate_v2: {c0:?}");
            let c1 = unsafe { cudarc::cublas::sys::cublasSetStream_v2(bh, s as _) };
            ensure!(c1 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "hy4 cublasSetStream_v2: {c1:?}");
            let ws = dev.alloc_zeros::<u8>(CUBLAS_WS_BYTES)?;
            let c2 = unsafe { cudarc::cublas::sys::cublasSetWorkspace_v2(bh, dp(&ws) as *mut c_void, CUBLAS_WS_BYTES) };
            ensure!(c2 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "hy4 cublasSetWorkspace_v2: {c2:?}");
            Ok((SendCublas(bh), ws))
        };
        let (blas_main, _blas_ws_main) = make_blas(st)?;
        let (blas_aux, _blas_ws_aux) = make_blas(aux_st)?;
        let strip_main = dev.alloc_zeros::<u16>(STRIP_BF16_ELEMS)?;
        let strip_aux = dev.alloc_zeros::<u16>(STRIP_BF16_ELEMS)?;

        let pdl = !crate::opts::lookup("no-pdl")
            .and_then(crate::opts::get)
            .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false);
        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: st,
            aux_stream: aux_st,
            ev_fork,
            ev_join,
            blas_main,
            blas_aux,
            _blas_ws_main,
            _blas_ws_aux,
            strip_main,
            strip_aux,
            pdl,
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        dev.synchronize()?;
        me.launch("hy4_kernel_build_id", (1, 1, 1), (32, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_hy4 build id {got:016x} != binary {want:016x} (stale PTX)");
        Ok(me)
    }

    #[inline]
    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("hy4 ctx bind: {e}"))
    }

    pub fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream, name, grid, block, smem, args)
    }

    pub fn launch_on(
        &self,
        stream: sys::CUstream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_hy4: unknown kernel {name}"))?;
        self.bind_ctx()?;
        let (mut ptrs, _) = args.ptrs();
        let r = if self.pdl {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: stream,
                attrs: &mut attr,
                numAttrs: 1,
            };
            unsafe { sys::cuLaunchKernelEx(&mut cfg, f, ptrs.as_mut_ptr(), std::ptr::null_mut()) }
        } else {
            unsafe {
                sys::cuLaunchKernel(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    smem,
                    stream,
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            }
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel({name}): {r:?}");
        Ok(())
    }

    pub fn fork_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_fork, self.stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_fork): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.aux_stream, self.ev_fork, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(aux, ev_fork): {r1:?}");
        Ok(())
    }

    pub fn join_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_join, self.aux_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_join): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.stream, self.ev_join, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(main, ev_join): {r1:?}");
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.stream).map_err(|e| anyhow!("hy4 stream_wait: {e:?}"))
    }

    pub fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.memset_zero_on(self.stream, ptr, bytes)
    }

    pub fn memset_zero_on(&self, stream: sys::CUstream, ptr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 cuMemsetD8Async: {r:?}");
        Ok(())
    }

    pub fn d2d_copy_async_on(&self, stream: sys::CUstream, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 cuMemcpyDtoDAsync_v2: {r:?}");
        Ok(())
    }

    pub fn launch_l2_paced(&self, args: &Hy4L2PacedArgs, stream: sys::CUstream) -> Result<()> {
        if args.n <= 0 {
            return Ok(());
        }
        let f = *self.funcs.get("glm53_l2_paced").ok_or_else(|| anyhow!("missing glm53_l2_paced"))?;
        self.bind_ctx()?;
        let mut a = *args;
        let mut params: [*mut c_void; 1] = [&mut a as *mut Hy4L2PacedArgs as *mut c_void];
        let r = unsafe { sys::cuLaunchKernel(f, 1, 1, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel(glm53_l2_paced): {r:?}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_gemm_on(
        &self,
        stream: sys::CUstream,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_bf16_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        ldc: usize,
    ) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t};
        self.bind_ctx()?;
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                x_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                0.0,
                y_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                ldc as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let bh = if stream == self.aux_stream { self.blas_aux.0 } else { self.blas_main.0 };
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                bh,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const _,
                y_bf16_ptr as *mut _,
                cudaDataType_t::CUDA_R_16BF,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(r == cublasStatus_t::CUBLAS_STATUS_SUCCESS, "hy4 cublasGemmEx({rows}x{n_out}x{k_dim}): {r:?}");
        Ok(())
    }

    /// Strided-batched BF16 Tensor-Core GEMM with F32 accumulation/output (`ST-VIS-004`).
    /// Column-major signature matching `cublasGemmStridedBatchedEx`.
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_strided_batched_gemm_on(
        &self,
        stream: sys::CUstream,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_bf16_ptr: u64,
        lda: usize,
        stride_a: usize,
        b_bf16_ptr: u64,
        ldb: usize,
        stride_b: usize,
        c_ptr: u64,
        ldc: usize,
        stride_c: usize,
        batch_count: usize,
        c_is_f32: bool,
    ) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t};
        self.bind_ctx()?;
        let bh = if stream == self.aux_stream { self.blas_aux.0 } else { self.blas_main.0 };
        let beta = 0.0f32;
        let op_a = if trans_a { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
        let op_b = if trans_b { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
        let c_type = if c_is_f32 { cudaDataType_t::CUDA_R_32F } else { cudaDataType_t::CUDA_R_16BF };
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            let op_a_lt = if trans_a { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
            let op_b_lt = if trans_b { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
            let c_lt = if c_is_f32 { ltsys::cudaDataType_t::CUDA_R_32F } else { ltsys::cudaDataType_t::CUDA_R_16BF };
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                op_a_lt,
                op_b_lt,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                lda as i64,
                stride_a as i64,
                b_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                ldb as i64,
                stride_b as i64,
                0.0,
                c_ptr,
                c_lt,
                ldc as i64,
                stride_c as i64,
                batch_count as i32,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmStridedBatchedEx(
                bh,
                op_a,
                op_b,
                m as i32,
                n as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                a_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                lda as i32,
                stride_a as i64,
                b_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                ldb as i32,
                stride_b as i64,
                &beta as *const f32 as *const _,
                c_ptr as *mut _,
                c_type,
                ldc as i32,
                stride_c as i64,
                batch_count as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "hy4 cublasGemmStridedBatchedEx(b={batch_count} {m}x{n}x{k}): {r:?}"
        );
        Ok(())
    }

    fn fp8_b32_prefill_group(
        &self,
        stream: sys::CUstream,
        x_ptr: u64,
        m: usize,
        k: usize,
        mats: &[(&crate::vmm_arena::WeightBuf<u8>, &CudaSlice<f32>, usize, usize, u64)],
    ) -> Result<()> {
        let strip_ptr = if stream == self.aux_stream { dp(&self.strip_aux) } else { dp(&self.strip_main) };
        let x8_cap_bytes = 15 * 1024 * 1024usize;
        let xsc_ptr = strip_ptr + x8_cap_bytes as u64;
        let max_m_by_x8 = (x8_cap_bytes / k) & !127usize;
        let max_m_by_sc = (1024 * 1024 / 4) & !127usize;
        let strip_m = max_m_by_x8.min(max_m_by_sc).max(128).min(m);

        let mut m0 = 0usize;
        while m0 < m {
            let sub = (m - m0).min(strip_m);
            self.launch_on(
                stream,
                "glm53_fp8_b32_quant_x",
                (sub as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_ptr + (m0 * k * 2) as u64)
                    .v(strip_ptr)
                    .v(xsc_ptr)
                    .v(sub as i32)
                    .v(k as i32),
            )?;
            for &(w8, sc, nt, n_out, y_ptr) in mats {
                self.launch_on(
                    stream,
                    "glm53_fp8_b32_gemm_tc_pf",
                    (((n_out + 127) / 128) as u32, ((sub + 127) / 128) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w8))
                        .v(dp(sc))
                        .v(strip_ptr)
                        .v(xsc_ptr)
                        .v(y_ptr + (m0 * n_out * 2) as u64)
                        .v(sub as i32)
                        .v(k as i32)
                        .v(nt as i32)
                        .v(n_out as i32),
                )?;
            }
            m0 += sub;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_pair2_on(
        &self,
        stream: sys::CUstream,
        w0: &weights::Hy4LinearWeight,
        y0_ptr: u64,
        w1: &weights::Hy4LinearWeight,
        y1_ptr: u64,
        x_ptr: u64,
        m: usize,
        site0: &'static str,
        site1: &'static str,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m <= MAX_VERIFY_HY4 {
            match (w0, w1) {
                (
                    weights::Hy4LinearWeight::Bf12 { w12: a0, esc_off: eo0, esc_kv: ek0, eb: eb0, k_in: k0, n_out: n0 },
                    weights::Hy4LinearWeight::Bf12 { w12: a1, esc_off: eo1, esc_kv: ek1, eb: eb1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_HY4, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_HY4, site1);
                    let gx = (n0.div_ceil(16) + n1.div_ceil(16)) as u32;
                    let kname = if m <= 8 { "glm53_bf12_pair2_m8" } else { "glm53_bf12_pair2" };
                    return self.launch_on(
                        stream,
                        kname,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(eo0)).v(dp(ek0)).v(*eb0).v(y0_ptr).v(*n0 as i32)
                            .v(dp(a1)).v(dp(eo1)).v(dp(ek1)).v(*eb1).v(y1_ptr).v(*n1 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                (
                    weights::Hy4LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
                    weights::Hy4LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_HY4, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_HY4, site1);
                    return self.launch_on(
                        stream,
                        "glm53_fp8_b32_pair2",
                        ((*nt0 + *nt1) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(s0)).v(y0_ptr).v(*nt0 as i32).v(*n0 as i32)
                            .v(dp(a1)).v(dp(s1)).v(y1_ptr).v(*nt1 as i32).v(*n1 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                (
                    weights::Hy4LinearWeight::Nvfp4 { w: a0, s: s0, gs: gs0, k_in: k0, n_out: n0 },
                    weights::Hy4LinearWeight::Nvfp4 { w: a1, s: s1, gs: gs1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && (*k0 & 127) == 0 && *n0 % 16 == 0 && *n1 % 16 == 0 => {
                    dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, dispatch_assert::ARM_MMA, MAX_VERIFY_HY4, site0);
                    dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, dispatch_assert::ARM_MMA, MAX_VERIFY_HY4, site1);
                    let nmax = (*n0).max(*n1);
                    if *k0 >= 1024 && nmax <= 1024 {
                        let gx = (n0.div_ceil(16) + n1.div_ceil(16)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2_ks8",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    } else if *k0 >= 512 && nmax <= 1536 {
                        let gx = (n0.div_ceil(16).div_ceil(2) + n1.div_ceil(16).div_ceil(2)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2_ks4",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    } else {
                        let gx = (n0.div_ceil(64) + n1.div_ceil(64)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    }
                }
                _ => {}
            }
        } else if let (
            weights::Hy4LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
            weights::Hy4LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
        ) = (w0, w1) {
            if *k0 == *k1 && (*k0 & 127) == 0 {
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_HY4, site0);
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_HY4, site1);
                return self.fp8_b32_prefill_group(
                    stream,
                    x_ptr,
                    m,
                    *k0,
                    &[(a0, s0, *nt0, *n0, y0_ptr), (a1, s1, *nt1, *n1, y1_ptr)],
                );
            }
        }
        self.linear_forward_on(stream, w0, x_ptr, y0_ptr, m, site0)?;
        self.linear_forward_on(stream, w1, x_ptr, y1_ptr, m, site1)
    }

    pub fn linear_forward(
        &self,
        w: &weights::Hy4LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
        site: &'static str,
    ) -> Result<()> {
        self.linear_forward_on(self.stream, w, x_ptr, y_ptr, m, site)
    }

    pub fn linear_forward_on(
        &self,
        stream: sys::CUstream,
        w: &weights::Hy4LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
        site: &'static str,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match w {
            weights::Hy4LinearWeight::Nvfp4 { w, s, gs, k_in, n_out } => {
                let n = *n_out;
                let k = *k_in;
                let arm = if m <= MAX_VERIFY_HY4 { dispatch_assert::ARM_MMA } else { dispatch_assert::ARM_PREFILL };
                dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, arm, MAX_VERIFY_HY4, site);
                if m > MAX_VERIFY_HY4 {
                    let strip_ptr = if stream == self.aux_stream { dp(&self.strip_aux) } else { dp(&self.strip_main) };
                    let ntiles = n.div_ceil(16);
                    let max_tiles = (STRIP_BF16_ELEMS / (16 * k)).max(1);
                    let kb_grid = (k / 128) + usize::from((k & 64) != 0);
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let nt_sub = (ntiles - tile0).min(max_tiles);
                        let n0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - n0);
                        self.launch_on(
                            stream,
                            "glm53_nv4_dequant_rows",
                            (nt_sub as u32, kb_grid as u32, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new().v(dp(w)).v(dp(s)).v(*gs).v(strip_ptr).v(tile0 as i32).v(nt_sub as i32).v(n as i32).v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(stream, x_ptr, strip_ptr, y_ptr + (n0 * 2) as u64, m, n_sub, k, n)?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else if (k & 127) == 0 && k >= 1024 && n <= 1024 {
                    self.launch_on(
                        stream,
                        "glm53_nv4_gemm_ks8",
                        (n.div_ceil(16) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(w)).v(dp(s)).v(*gs).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(n as i32),
                    )
                } else if (k & 127) == 0 && k >= 512 && n <= 1536 {
                    let ntiles = n.div_ceil(16);
                    self.launch_on(
                        stream,
                        "glm53_nv4_gemm_ks4",
                        (ntiles.div_ceil(2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(w)).v(dp(s)).v(*gs).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(n as i32),
                    )
                } else {
                    self.launch_on(
                        stream,
                        "glm53_nv4_gemm",
                        (n.div_ceil(64) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new().v(dp(w)).v(dp(s)).v(*gs).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(n as i32),
                    )
                }
            }
            weights::Hy4LinearWeight::Fp8B32 { w8, sc, ntiles, k_in, n_out } => {
                let n = *n_out;
                let k = *k_in;
                let nt = *ntiles;
                let arm = if m <= MAX_VERIFY_HY4 { dispatch_assert::ARM_BF16_BINV } else { dispatch_assert::ARM_BF16_SLICE };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_HY4, site);
                if m > MAX_VERIFY_HY4 {
                    if (k & 127) == 0 {
                        return self.fp8_b32_prefill_group(stream, x_ptr, m, k, &[(w8, sc, nt, n, y_ptr)]);
                    }
                    let strip_ptr = if stream == self.aux_stream { dp(&self.strip_aux) } else { dp(&self.strip_main) };
                    let max_tiles = (STRIP_BF16_ELEMS / (16 * k)).max(1);
                    let g_cnt = k / 32;
                    let mut tile0 = 0usize;
                    while tile0 < nt {
                        let nt_sub = (nt - tile0).min(max_tiles);
                        let r0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - r0);
                        let total_blk = nt_sub * g_cnt;
                        self.launch_on(
                            stream,
                            "glm53_fp8_b32_dequant_rows",
                            (total_blk.div_ceil(8) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(dp(w8)).v(dp(sc)).v(strip_ptr).v(r0 as i32).v(n_sub as i32).v(n as i32).v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(stream, x_ptr, strip_ptr, y_ptr + (r0 * 2) as u64, m, n_sub, k, n)?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else {
                    let (kname, gx) = if k >= 256 {
                        ("glm53_fp8_b32_dec_ks8", nt as u32)
                    } else if k >= 128 {
                        ("glm53_fp8_b32_dec_ks4", nt.div_ceil(2) as u32)
                    } else if k >= 64 {
                        ("glm53_fp8_b32_dec_ks2", nt.div_ceil(4) as u32)
                    } else {
                        ("glm53_fp8_b32_dec_ks1", nt.div_ceil(8) as u32)
                    };
                    self.launch_on(
                        stream,
                        kname,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(w8)).v(dp(sc)).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(nt as i32).v(n as i32),
                    )
                }
            }
            weights::Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
                let n = *n_out;
                let k = *k_in;
                let ntiles = n.div_ceil(16);
                let arm = if m <= MAX_VERIFY_HY4 { dispatch_assert::ARM_BF16_BINV } else { dispatch_assert::ARM_BF16_SLICE };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_HY4, site);
                if m > MAX_VERIFY_HY4 {
                    let strip_ptr = if stream == self.aux_stream { dp(&self.strip_aux) } else { dp(&self.strip_main) };
                    let l2_cap_elems = STRIP_BF16_ELEMS / 2;
                    let max_tiles = (l2_cap_elems / (16 * k)).max(1);
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let nt_sub = (ntiles - tile0).min(max_tiles);
                        let n0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - n0);
                        self.launch_on(
                            stream,
                            "glm53_bf12_dequant_rows",
                            (nt_sub as u32, (k / 32) as u32, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new().v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(strip_ptr).v(tile0 as i32).v(nt_sub as i32).v(n as i32).v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(stream, x_ptr, strip_ptr, y_ptr + (n0 * 2) as u64, m, n_sub, k, n)?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else if k >= 256 {
                    let kname = if m <= 8 { "glm53_bf12_gemm_ks8_m8" } else { "glm53_bf12_gemm_ks8" };
                    self.launch_on(
                        stream,
                        kname,
                        (ntiles as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(n as i32).v(k as i32),
                    )
                } else {
                    self.launch_on(
                        stream,
                        "glm53_bf12_gemm_ks4",
                        (ntiles.div_ceil(2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(x_ptr).v(y_ptr).v(m as i32).v(k as i32).v(n as i32).v(k as i32),
                    )
                }
            }
            weights::Hy4LinearWeight::Bf16 { w, n_out, k_in } => {
                let arm = if m <= MAX_VERIFY_HY4 { dispatch_assert::ARM_BF16_BINV } else { dispatch_assert::ARM_BF16_SLICE };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_HY4, site);
                self.cublas_bf16_gemm_on(stream, x_ptr, dp(w), y_ptr, m, *n_out, *k_in, *n_out)
            }
        }
    }
}
