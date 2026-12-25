//! `muse_glimmer::gpu` — `gpu_muse_glimmer` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake,
//! PDL launch wrapper, `host_wait::stream_wait` sync, and typed dispatchers across
//! `W4A16_NVFP4`, native SM121a `W4A4` (`OMMA.SF.16864` prefill), `Bf12B32`, `Bf16B32`,
//! Vision OCP `MXFP8`, and `DFlash-2`.

pub mod stage;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};
use weights::{EmbedTable, LinearWeight, SwigluPairWeight};

static GLOBAL: OnceLock<MuseKernels> = OnceLock::new();

pub const W4A4_THRESHOLD: usize = 33;

pub const FNS: &[&str] = &[
    "mg_kernel_build_id",
    // 00_common
    "mg_embed_gather_bf16",
    "mg_embed_gather_nv4",
    "mg_rmsnorm_noweight",
    "mg_rmsnorm_f32w",
    "mg_post_norm_res_prenorm",
    "mg_residual_add_f32",
    "mg_res_add_rmsnorm_bf16w",
    "mg_rmsnorm_bf16w",
    "mg_f32_to_bf16",
    "mg_bf16_to_f16",
    // 10_nvfp4_gemm (W4A16 + M=17..32 weight reuse + W4A4 OMMA prefill)
    "mg_nv4_gemm",
    "mg_nv4_gemm_m32",
    "mg_nv4_gemm_softcap",
    "mg_nv4_gemm_m32_softcap",
    "mg_nv4_gemm_w1",
    "mg_nv4_gemm_ks4",
    "mg_nv4_gemm_ks4_m32",
    "mg_nv4_gemm_ks8",
    "mg_nv4_gemm_ks8_m32",
    "mg_nv4_gemm_pf",
    "mg_nv4_gu_swiglu",
    "mg_nv4_gu_swiglu_m32",
    "mg_nv4_gu_swiglu_w1",
    "mg_nv4_gu_swiglu_ks4",
    "mg_nv4_gu_swiglu_ks4_m32",
    "mg_nv4_gu_swiglu_ks8",
    "mg_nv4_gu_swiglu_ks8_m32",
    "mg_nv4_gu_swiglu_pf",
    "mg_w4a4_quant_pack_b",
    "mg_w4a4_silu_quant_pack_b",
    "mg_w4a4_gemm_prefill",
    "mg_w4a4_gemm_prefill_bf16",
    // 20_bf12_gemm
    "mg_bf12_gemm_ks1",
    "mg_bf12_gemm_ks1_m32",
    "mg_bf12_gemm_ks1_softcap",
    "mg_bf12_gemm_ks1_m32_softcap",
    "mg_bf12_gemm_ks4",
    "mg_bf12_gemm_ks4_m32",
    "mg_bf12_gemm_ks8",
    "mg_bf12_gemm_ks8_m32",
    "mg_bf12_gemm_pf",
    "mg_bf12_gu_swiglu",
    "mg_bf12_gu_swiglu_m32",
    "mg_bf12_gu_swiglu_ks4",
    "mg_bf12_gu_swiglu_ks4_m32",
    "mg_bf12_gu_swiglu_ks8",
    "mg_bf12_gu_swiglu_ks8_m32",
    "mg_bf12_gu_swiglu_pf",
    "mg_bf12_unpack_to_bf16",
    "mg_bf12_unpack_gu_to_bf16",
    "mg_bf16_b32_gemm",
    "mg_bf16_b32_gemm_m32",
    "mg_bf16_b32_gemm_softcap",
    "mg_bf16_b32_gemm_m32_softcap",
    "mg_bf16_b32_gemm_ks4",
    "mg_bf16_b32_gemm_ks4_m32",
    "mg_bf16_b32_gemm_pf",
    "mg_bf16_b32_gu_swiglu",
    "mg_bf16_b32_gu_swiglu_m32",
    "mg_bf16_b32_gu_swiglu_ks4",
    "mg_bf16_b32_gu_swiglu_ks4_m32",
    "mg_bf16_b32_gu_swiglu_pf",
    "mg_bf16_b32_unpack_to_bf16",
    "mg_bf16_b32_unpack_gu_to_bf16",
    "mg_bf16_swiglu_split",
    // 30_attn_kv
    "mg_qknorm_scale_neox_rope_kv_write",
    "mg_attn_dec_splitkv",
    "mg_attn_dec_tc_gqa",
    "mg_attn_dec_combine",
    "mg_attn_prefill_exact",
    "mg_attn_prefill_tc",
    // 40_sample_mask
    "mg_logit_scale_softcap",
    "mg_apply_penalties_sparse",
    "mg_apply_schema_mask",
    "mg_ban_tokens_rows",
    "mg_gumbel_sample_rows",
    "mg_extract_row_top64",
    "mg_log_softmax_stats",
    "mg_verify_top64_gpu",
    "mg_nucleus_bins",
    "mg_collect_above_thresh",
    // 50_dflash2
    "mg_df2_conv2",
    "mg_df2_conv2_mode0_vec4",
    "mg_df2_conv2_res_norm_bf16",
    "mg_df2_conv2_res_norm_f32",
    "mg_df2_ctx_kv_write",
    "mg_df2_ctx_kv_write_dyn",
    "mg_df2_qk_rope",
    "mg_df2_qk_rope_batch",
    "mg_df2_attn_ring",
    "mg_df2_attn_ring_tc",
    "mg_df2_sel_walk",
    "mg_df2_build_lmhead_2bit_nv4",
    "mg_df2_build_lmhead_2bit_bf12",
    "mg_df2_build_lmhead_2bit_bf16_b32",
    "mg_df2_lmhead_2bit_screen",
    "mg_df2_lmhead_bucket_top3",
    "mg_df2_lmhead_rescore_nv4",
    "mg_df2_lmhead_rescore_bf12",
    "mg_df2_lmhead_rescore_bf16_b32",
    "mg_df2_rescore_top16",
    "mg_df2_pack_top16_rank",
    "mg_df2_merge_top16_ranks",
    // 60_vision_mxfp8
    "mg_vit_mx8_gemm",
    "mg_vit_mx8_gemm_pf",
    "mg_vit_bias_gelu",
    "mg_vit_add_bf16",
    "mg_vit_layernorm",
    "mg_vit_rope2d_interleaved",
    "mg_vit_attn_hd96",
    "mg_vit_attn_hd96_tc",
    "mg_scatter_vision_embeds",
    "mg_vit_pool_pixel_shuffle",
    "mg_vit_bf16_linear",
    "mg_vit_permute_gather",
];

pub struct KArgs {
    vals: [u64; 28],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 28], len: 0 }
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
    fn ptrs(&mut self) -> ([*mut c_void; 28], usize) {
        let mut out = [std::ptr::null_mut(); 28];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

#[inline]
pub fn dp<T>(s: &cudarc::driver::CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

pub struct OwnedCublas {
    pub handle: cudarc::cublas::sys::cublasHandle_t,
    _ws: cudarc::driver::CudaSlice<u8>,
}
unsafe impl Send for OwnedCublas {}
unsafe impl Sync for OwnedCublas {}

impl OwnedCublas {
    pub fn new(dev: &Arc<CudaDevice>, stream: sys::CUstream, ws_bytes: usize) -> Result<Self> {
        let mut h: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let cb0 = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut h) };
        ensure!(
            cb0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !h.is_null(),
            "mg cublasCreate_v2: {cb0:?}"
        );
        let cb1 = unsafe { cudarc::cublas::sys::cublasSetStream_v2(h, stream as _) };
        ensure!(
            cb1 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "mg cublasSetStream_v2: {cb1:?}"
        );
        let ws = dev.alloc_zeros::<u8>(ws_bytes.max(4096))?;
        let cb2 = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(h, dp(&ws) as *mut c_void, ws_bytes.max(4096))
        };
        ensure!(
            cb2 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "mg cublasSetWorkspace_v2: {cb2:?}"
        );
        Ok(Self { handle: h, _ws: ws })
    }
}

impl Drop for OwnedCublas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = cudarc::cublas::sys::cublasDestroy_v2(self.handle);
            }
        }
    }
}

struct BfUnpackWork {
    w_bf16: cudarc::driver::CudaSlice<u16>,
    c_f32: cudarc::driver::CudaSlice<f32>,
}

const BF_UNPACK_W_BYTES: usize = 32usize << 20;
const BF_UNPACK_C_BYTES: usize = 32usize << 20;
const BF_TC_PREFILL_M: usize = 64;

pub struct MuseKernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: std::cell::Cell<sys::CUstream>,
    pub pdl: std::cell::Cell<bool>,
    blas: OwnedCublas,
    bf_work: OnceLock<BfUnpackWork>,
}
unsafe impl Send for MuseKernels {}
unsafe impl Sync for MuseKernels {}

impl MuseKernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let loaded = Self::load(dev)?;
        let _ = GLOBAL.set(loaded);
        Ok(GLOBAL.get().expect("GLOBAL initialized"))
    }

    pub fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_MUSE_GLIMMER).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_muse_glimmer: {e}"))?;
        let mut funcs = HashMap::new();
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_muse_glimmer::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "mg cuStreamCreate: {sr:?}");
        let blas = OwnedCublas::new(dev, st, 32usize << 20)?;
        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: std::cell::Cell::new(st),
            pdl: std::cell::Cell::new(true),
            blas,
            bf_work: OnceLock::new(),
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("mg_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_muse_glimmer build id {got:016x} != binary {want:016x}");
        Ok(me)
    }

    #[inline]
    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream.get(), name, grid, block, smem, args)
    }

    pub fn launch_on(
        &self,
        stream: sys::CUstream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_muse_glimmer::{name} missing"))?;
        self.bind_ctx()?;
        let (mut p, n) = args.ptrs();
        if self.pdl.get() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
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
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "launch (PDL) {name} grid={grid:?} block={block:?}: {r:?}");
            return Ok(());
        }
        unsafe { result::launch_kernel(f, grid, block, smem, stream, &mut p[..n]) }
            .map_err(|e| anyhow!("launch {name} grid={grid:?} block={block:?}: {e}"))
    }

    #[track_caller]
    pub fn sync(&self) -> Result<()> {
        self.dev.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
        crate::host_wait::stream_wait(self.stream.get()).map_err(|e| anyhow!("sync: {e}"))
    }

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn dtoh_into<T>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(dst);
        let r = unsafe { sys::cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, bytes) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH({bytes} B): {r:?}");
        Ok(())
    }

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn memset_zero_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async({bytes} B): {r:?}");
        Ok(())
    }

    pub fn embed_raw(&self, emb: &EmbedTable, ids: u64, out_bf16: u64, m: usize, d: usize) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match emb {
            EmbedTable::Nv4 { w, s, gs, .. } => self.launch(
                "mg_embed_gather_nv4",
                (d.div_ceil(256) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(w)).v(dp(s)).v(*gs).v(ids).v(out_bf16).v(m as i32).v(d as i32),
            ),
            EmbedTable::Bf16(b) => self.launch(
                "mg_embed_gather_bf16",
                (d.div_ceil(256) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(b)).v(ids).v(out_bf16).v(m as i32).v(d as i32),
            ),
        }
    }

    pub fn embed_tokens(&self, emb: &EmbedTable, ids: u64, out_bf16: u64, m: usize, d: usize, tok_norm_eps: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.embed_raw(emb, ids, out_bf16, m, d)?;
        self.rmsnorm_noweight(out_bf16, out_bf16, m, d, tok_norm_eps)
    }

    pub fn rmsnorm_bf16w(&self, x_bf16: u64, w_bf16: u64, out_bf16: u64, m: usize, d: usize, eps: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_rmsnorm_bf16w",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(x_bf16).v(w_bf16).v(out_bf16).v(m as i32).v(d as i32).v(eps),
        )
    }

    pub fn res_add_rmsnorm_bf16w(&self, h: u64, delta_f32: u64, w_bf16: u64, out_bf16: u64, m: usize, d: usize, eps: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_res_add_rmsnorm_bf16w",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(h).v(delta_f32).v(w_bf16).v(out_bf16).v(m as i32).v(d as i32).v(eps),
        )
    }

    pub fn rmsnorm_noweight(&self, x_bf16: u64, out_bf16: u64, m: usize, d: usize, eps: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_rmsnorm_noweight",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(x_bf16).v(out_bf16).v(m as i32).v(d as i32).v(eps),
        )
    }

    pub fn rmsnorm_f32w(&self, x_bf16: u64, w_f32: u64, out_bf16: u64, m: usize, d: usize, eps: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_rmsnorm_f32w",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(x_bf16).v(w_f32).v(out_bf16).v(m as i32).v(d as i32).v(eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_norm_res_prenorm(
        &self,
        h_res: u64,
        delta_f32: u64,
        post_w: u64,
        pre_w: u64,
        out_bf16: u64,
        df2_taps: u64,
        m: usize,
        d: usize,
        post_eps: f32,
        pre_eps: f32,
        tap_idx: i32,
        n_taps: i32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_post_norm_res_prenorm",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(h_res).v(delta_f32).v(post_w).v(pre_w)
                .v(out_bf16).v(df2_taps)
                .v(m as i32).v(d as i32).v(post_eps).v(pre_eps)
                .v(tap_idx).v(n_taps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_quant_pack_b(&self, x: u64, k: usize, m: usize, x_is_f32: bool, bp: u64, sfb: u64, x_gs: f32) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "mg_w4a4_quant_pack_b",
            ((k / 64) as u32, m.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(x).v(k as i32).v(m as i32).v(i32::from(x_is_f32)).v(bp).v(sfb).v(x_gs),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_gemm_prefill(
        &self,
        aimg: u64,
        sfa: u64,
        bp: u64,
        sfb: u64,
        out: u64,
        mf: usize,
        nt: usize,
        k: usize,
        out_scale: f32,
        out_bf16: bool,
    ) -> Result<()> {
        if mf == 0 || nt == 0 {
            return Ok(());
        }
        let tm = mf.div_ceil(128);
        let grid_x = (nt.div_ceil(128).div_ceil(8) * 8 * tm) as u32;
        let name = if out_bf16 { "mg_w4a4_gemm_prefill_bf16" } else { "mg_w4a4_gemm_prefill" };
        self.launch(
            name,
            (grid_x, 1, 1),
            (256, 1, 1),
            36_864,
            KArgs::new()
                .v(aimg).v(sfa).v(bp).v(sfb).v(out)
                .v(mf as i32).v(nt as i32).v(k as i32).v(out_scale),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm(
        &self,
        lin: &LinearWeight,
        x_bf16: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        out_mode: i32,
        w4a4_scratch: Option<(u64, u64)>, // (Bp, SFB) prepacked or scratch for online W4A4
        w4a4_prepacked: bool,
    ) -> Result<()> {
        if m == 0 || lin.n() == 0 {
            return Ok(());
        }
        let max_v = crate::muse_glimmer::model::MAX_VERIFY;
        match lin {
            LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, omma, n, k } => {
                if m >= W4A4_THRESHOLD {
                    if let (Some((aimg, sfa)), Some((bp, sfb))) = (omma, w4a4_scratch) {
                        ensure!(out_mode == 0 || out_mode == 1, "w4a4 out_mode {out_mode}");
                        if !w4a4_prepacked {
                            self.w4a4_quant_pack_b(x_bf16, *k, m, false, bp, sfb, 1.0)?;
                        }
                        let out = if out_mode == 0 { out_bf16 } else { out_f32 };
                        return self.w4a4_gemm_prefill(
                            dp(aimg), dp(sfa), bp, sfb, out, *n, m, *k, *gs_scalar, out_mode == 0,
                        );
                    }
                }
                let gsp = gs_tiles.as_ref().map_or(0u64, dp);
                if m > max_v {
                    crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, m, crate::dispatch_assert::ARM_PREFILL, max_v, "mg_nv4_gemm_pf");
                    self.launch(
                        "mg_nv4_gemm_pf",
                        ((m.div_ceil(64) * n.div_ceil(16).div_ceil(8)) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(gsp).v(*gs_scalar)
                            .v(x_bf16).v(out_bf16).v(out_f32).v(0u64)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                } else {
                    crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, m, crate::dispatch_assert::ARM_MMA, max_v, "mg_nv4_gemm");
                    let ntiles = n.div_ceil(16);
                    let kb = (*k) / 128;
                    let aligned_128 = ((*k) & 127) == 0;
                    let m32 = m > 16;
                    let (fn_name, gx, blk) = if aligned_128 && ntiles <= 192 && kb >= 8 && kb % 8 == 0 {
                        (if m32 { "mg_nv4_gemm_ks8_m32" } else { "mg_nv4_gemm_ks8" }, ntiles as u32, 256u32)
                    } else if aligned_128 && ntiles <= 1100 && kb >= 4 && kb % 4 == 0 {
                        (if m32 { "mg_nv4_gemm_ks4_m32" } else { "mg_nv4_gemm_ks4" }, ntiles.div_ceil(2) as u32, 256u32)
                    } else {
                        (if m32 { "mg_nv4_gemm_m32" } else { "mg_nv4_gemm" }, ntiles.div_ceil(4) as u32, 128u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (blk, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(gsp).v(*gs_scalar)
                            .v(x_bf16).v(out_bf16).v(out_f32).v(0u64)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                }
            }
            LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, n, k } => {
                let ntiles = n.div_ceil(16);
                let tile_w_bytes = 16 * (*k) * 2;
                let max_strip_tiles = BF_UNPACK_W_BYTES / tile_w_bytes.max(1);
                if m >= BF_TC_PREFILL_M && max_strip_tiles >= 1 {
                    let work = self.bf_work()?;
                    let w_strip = dp(&work.w_bf16);
                    let g_cnt = (*k / 32) as u32;
                    let elem_bytes = if out_mode == 0 { 2u64 } else { 4u64 };
                    let out_base = if out_mode == 0 { out_bf16 } else { out_f32 };
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let sub_tiles = (ntiles - tile0).min(max_strip_tiles);
                        let row0 = tile0 * 16;
                        let n_strip = (*n - row0).min(sub_tiles * 16);
                        self.launch(
                            "mg_bf12_unpack_to_bf16",
                            (sub_tiles as u32, g_cnt, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                                .v(w_strip)
                                .v(tile0 as i32).v(sub_tiles as i32).v(*n as i32).v(*k as i32),
                        )?;
                        self.bf16_gemm_ldc(
                            x_bf16,
                            w_strip,
                            out_base + (row0 as u64) * elem_bytes,
                            m,
                            n_strip,
                            *k,
                            *n,
                            out_mode,
                        )?;
                        tile0 += sub_tiles;
                    }
                    Ok(())
                } else if m > max_v {
                    self.launch(
                        "mg_bf12_gemm_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                } else {
                    let g = (*k) / 32;
                    let m32 = m > 16;
                    let (fn_name, gx) = if ntiles <= 192 && g >= 8 && g % 8 == 0 {
                        (if m32 { "mg_bf12_gemm_ks8_m32" } else { "mg_bf12_gemm_ks8" }, ntiles as u32)
                    } else if ntiles <= 1100 && g >= 4 && g % 4 == 0 {
                        (if m32 { "mg_bf12_gemm_ks4_m32" } else { "mg_bf12_gemm_ks4" }, ntiles.div_ceil(2) as u32)
                    } else {
                        (if m32 { "mg_bf12_gemm_ks1_m32" } else { "mg_bf12_gemm_ks1" }, ntiles.div_ceil(8) as u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                }
            }
            LinearWeight::Bf16B32 { w16, n, k } => {
                let ntiles = n.div_ceil(16);
                let tile_w_bytes = 16 * (*k) * 2;
                let max_strip_tiles = BF_UNPACK_W_BYTES / tile_w_bytes.max(1);
                if m >= BF_TC_PREFILL_M && max_strip_tiles >= 1 {
                    let work = self.bf_work()?;
                    let w_strip = dp(&work.w_bf16);
                    let g_cnt = (*k / 32) as u32;
                    let elem_bytes = if out_mode == 0 { 2u64 } else { 4u64 };
                    let out_base = if out_mode == 0 { out_bf16 } else { out_f32 };
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let sub_tiles = (ntiles - tile0).min(max_strip_tiles);
                        let row0 = tile0 * 16;
                        let n_strip = (*n - row0).min(sub_tiles * 16);
                        self.launch(
                            "mg_bf16_b32_unpack_to_bf16",
                            (sub_tiles as u32, g_cnt, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w16))
                                .v(w_strip)
                                .v(tile0 as i32).v(sub_tiles as i32).v(*n as i32).v(*k as i32),
                        )?;
                        self.bf16_gemm_ldc(
                            x_bf16,
                            w_strip,
                            out_base + (row0 as u64) * elem_bytes,
                            m,
                            n_strip,
                            *k,
                            *n,
                            out_mode,
                        )?;
                        tile0 += sub_tiles;
                    }
                    Ok(())
                } else if m > max_v {
                    self.launch(
                        "mg_bf16_b32_gemm_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w16)).v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                } else {
                    let g = (*k) / 32;
                    let m32 = m > 16;
                    let (fn_name, gx) = if ntiles <= 1100 && g >= 4 && g % 4 == 0 {
                        (if m32 { "mg_bf16_b32_gemm_ks4_m32" } else { "mg_bf16_b32_gemm_ks4" }, ntiles.div_ceil(2) as u32)
                    } else {
                        (if m32 { "mg_bf16_b32_gemm_m32" } else { "mg_bf16_b32_gemm" }, ntiles.div_ceil(8) as u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w16)).v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                }
            }
        }
    }

    /// Decode/verify `lm_head` with fused output scale + tanh softcap in registers (`0`-ULP exact).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm_softcap(
        &self,
        lin: &LinearWeight,
        x_bf16: u64,
        out_f32: u64,
        m: usize,
        mult: f32,
        softcap: f32,
    ) -> Result<()> {
        if m == 0 || lin.n() == 0 {
            return Ok(());
        }
        let max_v = crate::muse_glimmer::model::MAX_VERIFY;
        let inv_cap = if softcap > 0.0 { mult / softcap } else { 0.0 };
        if m <= max_v && softcap > 0.0 {
            let ntiles = lin.n().div_ceil(16);
            if ntiles > 1100 {
                let m32 = m > 16;
                let gx = match lin {
                    LinearWeight::Nv4 { .. } => ntiles.div_ceil(4) as u32,
                    LinearWeight::Bf12 { .. } | LinearWeight::Bf16B32 { .. } => ntiles.div_ceil(8) as u32,
                };
                let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                match lin {
                    LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, n, k, .. } => {
                        let gsp = gs_tiles.as_ref().map_or(0u64, dp);
                        let fn_name = if m32 { "mg_nv4_gemm_m32_softcap" } else { "mg_nv4_gemm_softcap" };
                        return self.launch(
                            fn_name,
                            (gx, gy, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w)).v(dp(s)).v(gsp).v(*gs_scalar)
                                .v(x_bf16).v(0u64).v(out_f32).v(0u64)
                                .v(m as i32).v(*k as i32).v(*n as i32).v(1i32)
                                .v(inv_cap).v(softcap),
                        );
                    }
                    LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, n, k } => {
                        let fn_name = if m32 { "mg_bf12_gemm_ks1_m32_softcap" } else { "mg_bf12_gemm_ks1_softcap" };
                        return self.launch(
                            fn_name,
                            (gx, gy, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                                .v(x_bf16).v(0u64).v(out_f32)
                                .v(m as i32).v(*k as i32).v(*n as i32).v(1i32)
                                .v(inv_cap).v(softcap),
                        );
                    }
                    LinearWeight::Bf16B32 { w16, n, k } => {
                        let fn_name = if m32 { "mg_bf16_b32_gemm_m32_softcap" } else { "mg_bf16_b32_gemm_softcap" };
                        return self.launch(
                            fn_name,
                            (gx, gy, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w16)).v(x_bf16).v(0u64).v(out_f32)
                                .v(m as i32).v(*k as i32).v(*n as i32).v(1i32)
                                .v(inv_cap).v(softcap),
                        );
                    }
                }
            }
        }
        self.linear_gemm(lin, x_bf16, 0, out_f32, m, 1, None, false)?;
        let total = m * lin.n();
        self.launch(
            "mg_logit_scale_softcap",
            ((total as u32).div_ceil(4 * 256), 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(out_f32).v(total as i32).v(mult).v(softcap),
        )
    }

    /// Execute full MLP `(gate_up + silu_mul) -> down_proj [out_f32]`, automatically choosing W4A4 OMMA
    /// fusion for `M >= 33` when OMMA weights are present and W4A16/Bf12/Bf16B32 for decode/verify.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_mlp(
        &self,
        gu: &SwigluPairWeight,
        down: &LinearWeight,
        x_bf16: u64,
        din_bf16: u64,
        out_f32: u64,
        m: usize,
        w4a4_bp: u64,
        w4a4_sfb: u64,
        w4a4_gate_f32: u64,
        w4a4_up_f32: u64,
    ) -> Result<()> {
        self.swiglu_mlp_out(
            gu,
            down,
            x_bf16,
            din_bf16,
            0,
            out_f32,
            m,
            1,
            w4a4_bp,
            w4a4_sfb,
            w4a4_gate_f32,
            w4a4_up_f32,
        )
    }

    /// Execute full MLP with selectable down-projection output buffer and precision mode (`0` = bf16, `1` = f32).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_mlp_out(
        &self,
        gu: &SwigluPairWeight,
        down: &LinearWeight,
        x_bf16: u64,
        din_bf16: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        out_mode: i32,
        w4a4_bp: u64,
        w4a4_sfb: u64,
        w4a4_gate_f32: u64,
        w4a4_up_f32: u64,
    ) -> Result<()> {
        if m == 0 || gu.ni() == 0 {
            return Ok(());
        }
        let max_v = crate::muse_glimmer::model::MAX_VERIFY;
        if m >= W4A4_THRESHOLD {
            if let (
                SwigluPairWeight::Nv4 {
                    gate_omma: Some((ga, gsf)),
                    up_omma: Some((ua, usf)),
                    gs_gate,
                    gs_up,
                    ni,
                    k,
                    ..
                },
                LinearWeight::Nv4 { omma: Some(_), .. },
            ) = (gu, down)
            {
                self.w4a4_quant_pack_b(x_bf16, *k, m, false, w4a4_bp, w4a4_sfb, 1.0)?;
                self.w4a4_gemm_prefill(dp(ga), dp(gsf), w4a4_bp, w4a4_sfb, w4a4_gate_f32, *ni, m, *k, *gs_gate, false)?;
                self.w4a4_gemm_prefill(dp(ua), dp(usf), w4a4_bp, w4a4_sfb, w4a4_up_f32, *ni, m, *k, *gs_up, false)?;
                self.launch(
                    "mg_w4a4_silu_quant_pack_b",
                    ((*ni / 64) as u32, m.div_ceil(8) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(w4a4_gate_f32).v(w4a4_up_f32)
                        .v(*ni as i32).v(m as i32).v(1i32)
                        .v(w4a4_bp).v(w4a4_sfb).v(1.0f32),
                )?;
                return self.linear_gemm(down, din_bf16, out_bf16, out_f32, m, out_mode, Some((w4a4_bp, w4a4_sfb)), true);
            }
        }

        match gu {
            SwigluPairWeight::Nv4 { w13, s13, gs_gate, gs_up, ni, k, .. } => {
                if m > max_v && (*k % 128 == 0) {
                    self.launch(
                        "mg_nv4_gu_swiglu_pf",
                        ((m.div_ceil(64) * ni.div_ceil(8).div_ceil(8)) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(*gs_gate).v(*gs_up)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                } else {
                    let ntiles = ni.div_ceil(8);
                    let kb = (*k) / 128;
                    let aligned_128 = ((*k) & 127) == 0;
                    let m32 = m > 16;
                    let (fn_name, gx, blk) = if aligned_128 && ntiles <= 192 && kb >= 8 && kb % 8 == 0 {
                        (if m32 { "mg_nv4_gu_swiglu_ks8_m32" } else { "mg_nv4_gu_swiglu_ks8" }, ntiles as u32, 256u32)
                    } else if aligned_128 && ntiles <= 2600 && kb >= 4 && kb % 4 == 0 {
                        (if m32 { "mg_nv4_gu_swiglu_ks4_m32" } else { "mg_nv4_gu_swiglu_ks4" }, ntiles.div_ceil(2) as u32, 256u32)
                    } else {
                        (if m32 { "mg_nv4_gu_swiglu_m32" } else { "mg_nv4_gu_swiglu" }, ntiles.div_ceil(4) as u32, 128u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (blk, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(*gs_gate).v(*gs_up)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                }
            }
            SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, eb, ni, k } => {
                let ntiles = ni.div_ceil(8);
                let max_strip_tiles = (BF_UNPACK_W_BYTES / (16 * (*k).max(1) * 2))
                    .min(BF_UNPACK_C_BYTES / (m * 16 * 4).max(1));
                if m >= BF_TC_PREFILL_M && max_strip_tiles >= 1 {
                    let work = self.bf_work()?;
                    let w_strip = dp(&work.w_bf16);
                    let c_strip = dp(&work.c_f32);
                    let g_cnt = (*k / 32) as u32;
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let sub_tiles = (ntiles - tile0).min(max_strip_tiles);
                        let col0 = tile0 * 8;
                        let sub_n = (*ni - col0).min(sub_tiles * 8);
                        self.launch(
                            "mg_bf12_unpack_gu_to_bf16",
                            (sub_tiles as u32, g_cnt, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                                .v(w_strip)
                                .v(tile0 as i32).v(sub_tiles as i32).v(sub_n as i32).v(*ni as i32).v(*k as i32),
                        )?;
                        self.bf16_gemm_ldc(x_bf16, w_strip, c_strip, m, 2 * sub_n, *k, 2 * sub_n, 1)?;
                        self.launch(
                            "mg_bf16_swiglu_split",
                            (sub_n.div_ceil(512) as u32, m as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(c_strip).v(din_bf16)
                                .v(m as i32).v(sub_n as i32).v(col0 as i32).v(*ni as i32),
                        )?;
                        tile0 += sub_tiles;
                    }
                } else if m > max_v {
                    self.launch(
                        "mg_bf12_gu_swiglu_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                } else {
                    let g = (*k) / 32;
                    let m32 = m > 16;
                    let (fn_name, gx) = if ntiles <= 192 && g >= 8 && g % 8 == 0 {
                        (if m32 { "mg_bf12_gu_swiglu_ks8_m32" } else { "mg_bf12_gu_swiglu_ks8" }, ntiles as u32)
                    } else if ntiles <= 2600 && g >= 4 && g % 4 == 0 {
                        (if m32 { "mg_bf12_gu_swiglu_ks4_m32" } else { "mg_bf12_gu_swiglu_ks4" }, ntiles.div_ceil(2) as u32)
                    } else {
                        (if m32 { "mg_bf12_gu_swiglu_m32" } else { "mg_bf12_gu_swiglu" }, ntiles.div_ceil(8) as u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                }
            }
            SwigluPairWeight::Bf16B32 { w16, ni, k } => {
                let ntiles = ni.div_ceil(8);
                let max_strip_tiles = (BF_UNPACK_W_BYTES / (16 * (*k).max(1) * 2))
                    .min(BF_UNPACK_C_BYTES / (m * 16 * 4).max(1));
                if m >= BF_TC_PREFILL_M && max_strip_tiles >= 1 {
                    let work = self.bf_work()?;
                    let w_strip = dp(&work.w_bf16);
                    let c_strip = dp(&work.c_f32);
                    let g_cnt = (*k / 32) as u32;
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let sub_tiles = (ntiles - tile0).min(max_strip_tiles);
                        let col0 = tile0 * 8;
                        let sub_n = (*ni - col0).min(sub_tiles * 8);
                        self.launch(
                            "mg_bf16_b32_unpack_gu_to_bf16",
                            (sub_tiles as u32, g_cnt, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w16))
                                .v(w_strip)
                                .v(tile0 as i32).v(sub_tiles as i32).v(sub_n as i32).v(*ni as i32).v(*k as i32),
                        )?;
                        self.bf16_gemm_ldc(x_bf16, w_strip, c_strip, m, 2 * sub_n, *k, 2 * sub_n, 1)?;
                        self.launch(
                            "mg_bf16_swiglu_split",
                            (sub_n.div_ceil(512) as u32, m as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(c_strip).v(din_bf16)
                                .v(m as i32).v(sub_n as i32).v(col0 as i32).v(*ni as i32),
                        )?;
                        tile0 += sub_tiles;
                    }
                } else if m > max_v {
                    self.launch(
                        "mg_bf16_b32_gu_swiglu_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w16)).v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                } else {
                    let g = (*k) / 32;
                    let m32 = m > 16;
                    let (fn_name, gx) = if ntiles <= 2600 && g >= 4 && g % 4 == 0 {
                        (if m32 { "mg_bf16_b32_gu_swiglu_ks4_m32" } else { "mg_bf16_b32_gu_swiglu_ks4" }, ntiles.div_ceil(2) as u32)
                    } else {
                        (if m32 { "mg_bf16_b32_gu_swiglu_m32" } else { "mg_bf16_b32_gu_swiglu" }, ntiles.div_ceil(8) as u32)
                    };
                    let gy = m.div_ceil(if m32 { 32 } else { 16 }) as u32;
                    self.launch(
                        fn_name,
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w16)).v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )?;
                }
            }
        }
        self.linear_gemm(down, din_bf16, out_bf16, out_f32, m, out_mode, Some((w4a4_bp, w4a4_sfb)), false)
    }

    /// Pre-allocate scratch buffers for strip-mined BF12/BF16 Tensor-Core prefill at boot (`0` impact on NVFP4).
    pub fn warmup_bf_work(&self) -> Result<()> {
        let _ = self.bf_work()?;
        Ok(())
    }

    fn bf_work(&self) -> Result<&BfUnpackWork> {
        if let Some(w) = self.bf_work.get() {
            return Ok(w);
        }
        self.bind_ctx()?;
        let work = BfUnpackWork {
            w_bf16: unsafe { self.dev.alloc::<u16>(BF_UNPACK_W_BYTES / 2)? },
            c_f32: unsafe { self.dev.alloc::<f32>(BF_UNPACK_C_BYTES / 4)? },
        };
        let _ = self.bf_work.set(work);
        Ok(self.bf_work.get().expect("bf_work initialized"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_ldc_on(
        &self,
        blas: cudarc::cublas::sys::cublasHandle_t,
        stream: sys::CUstream,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        ldc: usize,
        out_mode: i32,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t,
        };
        self.bind_ctx()?;
        let st_r = unsafe { cudarc::cublas::sys::cublasSetStream_v2(blas, stream as _) };
        ensure!(st_r == cublasStatus_t::CUBLAS_STATUS_SUCCESS, "mg cublasSetStream_v2: {st_r:?}");
        let alpha = 1.0f32;
        let beta = if out_mode == 2 { 1.0f32 } else { 0.0f32 };
        let c_type = if out_mode == 0 {
            cudaDataType_t::CUDA_R_16BF
        } else {
            cudaDataType_t::CUDA_R_32F
        };
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                blas,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const c_void,
                w_bf16_ptr as *const c_void,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16_ptr as *const c_void,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const c_void,
                y_ptr as *mut c_void,
                c_type,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "mg cublasGemmEx ({rows}x{n_out}x{k_dim}, ldc={ldc}, mode={out_mode}): {r:?}"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_ldc(
        &self,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        ldc: usize,
        out_mode: i32,
    ) -> Result<()> {
        self.bf16_gemm_ldc_on(
            self.blas.handle,
            self.stream.get(),
            x_bf16_ptr,
            w_bf16_ptr,
            y_ptr,
            rows,
            n_out,
            k_dim,
            ldc,
            out_mode,
        )
    }
}
