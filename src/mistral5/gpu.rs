//! GPU side of the Mistral 5 Nano family: `gpu_mistral5` PTX module, raw device-memory helper,
//! cuBLAS BF16xBF16->F32 GEMM wrapper, and thin launch wrappers for every kernel.

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::cublas::sys as blsys;
use cudarc::driver::{sys, CudaDevice};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::Arc;

pub const MODULE: &str = "gpu_mistral5";

pub const FNS: &[&str] = &[
    "m5_kernel_build_id",
    "m5_embed_gather",
    "m5_wr_write",
    "m5_wr_read",
    "m5_wr_write_norm",
    "m5_collect_wr_norm",
    "m5_epilogue",
    "m5_latent_rmsnorm",
    "m5_gdp_gating",
    "m5_gdp_conv",
    "m5_gdp_conv_rows",
    "m5_gdp_recurrent",
    "m5_gdp_recurrent_rows",
    "m5_gdp_out_norm",
    "m5_hidden_rows_copy",
    "m5_gdp_ckpt_restore",
    "m5_dsa_ln3072",
    "m5_dsa_kv_append",
    "m5_dsa_kv_append_rows",
    "m5_dsa_indexer_prepare",
    "m5_dsa_indexer_prepare_rows",
    "m5_dsa_indexer_score",
    "m5_dsa_indexer_score_range",
    "m5_dsa_indexer_score_range_tc",
    "m5_dsa_indexer_score_rows",
    "m5_dsa_indexer_select",
    "m5_dsa_indexer_select_rows",
    "m5_dsa_indexer_select_from_scores",
    "m5_dsa_indexer_select_rows_from_scores",
    "m5_dsa_sel_init",
    "m5_dsa_sel_hist_hi",
    "m5_dsa_sel_hist_mid",
    "m5_dsa_sel_hist_lo",
    "m5_dsa_sel_choose_hi",
    "m5_dsa_sel_choose_mid",
    "m5_dsa_sel_choose_lo",
    "m5_dsa_sel_gather",
    "m5_dsa_sel_tie_prefix",
    "m5_dsa_sel_tie_gather",
    "m5_dsa_sel_sort",
    "m5_dsa_attention",
    "m5_dsa_attention_rows",
    "m5_moe_up_nv4",
    "m5_moe_up_mx4",
    "m5_moe_down_sparse_mx4",
    "m5_pack_w2_col",
    "m5_pack_w2_scale_col",
    "m5_moe_down_nv4",
    "m5_moe_down_mx4",
    "m5_moe_combine",
    "m5_quant_mxfp8_qscale",
    "m5_quant_mxfp8_auto",
    "m5_mxfp8_gemv",
    "m5_mxfp8_gemv32",
    "m5_mxfp8_gemv_c0_t1",
    "m5_mxfp8_gemv_c0_t2",
    "m5_mxfp8_gemv_c0_t3",
    "m5_mxfp8_gemv_c0_t4",
    "m5_mxfp8_gemv_c0_t8",
    "m5_mxfp8_gemv_c1_t1",
    "m5_mxfp8_gemv_c1_t2",
    "m5_mxfp8_gemv_c1_t3",
    "m5_mxfp8_gemv_c1_t4",
    "m5_mxfp8_gemv_c1_t8",
    "m5_mxfp8_gemv_c2_t1",
    "m5_mxfp8_gemv_c2_t2",
    "m5_mxfp8_gemv_c2_t3",
    "m5_mxfp8_gemv_c2_t4",
    "m5_mxfp8_gemv_c2_t8",
    "m5_mxfp8_gemv_c3_t1",
    "m5_mxfp8_gemv_c3_t2",
    "m5_mxfp8_gemv_c3_t3",
    "m5_mxfp8_gemv_c3_t4",
    "m5_mxfp8_gemv_c3_t8",
    "m5_bf16_gemv",
    "m5_bf16_gemv32",
    "m5_bf16_gemv_lbf12",
    "m5_pack_lbf12",
    "m5_softmax_minp",
    "m5_softmax_minp_rows",
    "m5_sample_dense",
    "m5_sample_residual",
    "m5_softmax_minp_sample",
    "m5_gather_pq",
    "m5_gather_pq_rows",
    "m5_nvfp4_gemv_r2",
    "m5_bf16_gemv_r2",
    "m5_sample_part",
    "m5_sample_part_rows",
    "m5_sample_finish",
    "m5_sample_finish_rows",
    "m5_moe_up_nv4f",
    "m5_moe_down_nv4f",
    "m5_route_top10",
    "m5_mtp_rms_norm",
    "m5_mtp_add_rms_norm",
    "m5_mtp_prepare_batch",
    "m5_mtp_prepare_one",
    "m5_argmax_rows",
    "m5_fill_neg_inf_rows",
    "m5_quant_nvfp4",
    "m5_nvfp4_gemv",
    "m5_nvfp4_gemv32",
    "m5_moe_up_mx4g",
    "m5_moe_down_mx4g",
    "m5_moe_up_nv4g",
    "m5_moe_down_nv4g",
    "m5_moe_bucket",
    "m5_act_quant_mxf8",
    "m5_moe_up_mx4_tc",
    "m5_moe_up_mx4_tc_q",
    "m5_moe_down_mx4_tc",
    "m5_dsa_attention_tc",
    "m5_dsa_attention_tc_sparse",
    "m5_dsa_attention_tc_sparse_q8",
    "m5_mxf8_gemm_tc",
    "m5_bf16_gemm_tc",
    // Pixtral vision tower (head-only)
    "m5_vis_rms_norm",
    "m5_vis_qkv_rope_split",
    "m5_vis_flash_attn",
    "m5_vis_residual_add",
    "m5_vis_swiglu",
    "m5_vis_patch_merge_unfold",
    "m5_vis_gelu_tanh",
    "m5_vis_scatter_embed",
];

/// Owned device allocation (raw CUdeviceptr) that frees on drop.
pub struct DevBuf {
    pub ptr: u64,
    pub bytes: usize,
    ctx: usize,
}
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn empty() -> Self {
        Self { ptr: 0, bytes: 0, ctx: 0 }
    }
    pub fn is_empty(&self) -> bool {
        self.ptr == 0 || self.bytes == 0
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = cudarc::driver::result::ctx::set_current(self.ctx as sys::CUcontext);
                let _ = sys::cuMemFree_v2(self.ptr as sys::CUdeviceptr);
            }
            self.ptr = 0;
        }
    }
}

pub struct KArgs {
    vals: [u64; 32],
    len: usize,
}
impl Default for KArgs {
    fn default() -> Self {
        Self { vals: [0u64; 32], len: 0 }
    }
}
impl KArgs {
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
    fn ptrs(&mut self) -> [*mut c_void; 32] {
        let mut out = [std::ptr::null_mut(); 32];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        out
    }
}

struct Prof {
    events: Vec<sys::CUevent>,
    labels: Vec<&'static str>,
    idx: usize,
    start_ev: sys::CUevent,
}

/// Instantiated CUDA graph executable (RAII). Replays the captured decode round
/// on the main stream via [`Gpu::graph_launch`].
pub struct GraphExec {
    exec: sys::CUgraphExec,
}

// Safe: used only from the single scheduler thread that owns the model.
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
        }
    }
}

pub struct Gpu {
    pub dev: Arc<CudaDevice>,
    ctx: sys::CUcontext,
    pub stream: sys::CUstream,
    stream2: sys::CUstream,
    alt_ev: sys::CUevent,
    alt_start_ev: sys::CUevent,
    alt: std::sync::atomic::AtomicBool,
    capturing: std::sync::atomic::AtomicBool,
    pub blas: blsys::cublasHandle_t,
    funcs: HashMap<&'static str, sys::CUfunction>,
    prof: Option<std::sync::Mutex<Prof>>,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn new() -> Result<Self> {
        let dev = CudaDevice::new(0)?;
        let ctx = *dev.cu_primary_ctx();
        unsafe { cudarc::driver::result::ctx::set_current(ctx) }
            .map_err(|e| anyhow!("set current ctx: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_MISTRAL5).unwrap();
        let mut module: sys::CUmodule = std::ptr::null_mut();
        let r = unsafe {
            sys::cuModuleLoadDataEx(
                &mut module,
                ptx.as_ptr() as *const c_void,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuModuleLoadDataEx gpu_mistral5 failed: {r:?}");
        let mut funcs = HashMap::new();
        for &n in FNS {
            let cn = CString::new(n).unwrap();
            let mut f: sys::CUfunction = std::ptr::null_mut();
            let r = unsafe { sys::cuModuleGetFunction(&mut f, module, cn.as_ptr()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_mistral5::{n} missing: {r:?}");
            funcs.insert(n, f);
        }
        let mut stream: sys::CUstream = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamCreate(&mut stream, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !stream.is_null(), "cuStreamCreate failed: {r:?}");
        let mut stream2: sys::CUstream = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamCreate(&mut stream2, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !stream2.is_null(), "cuStreamCreate(2) failed: {r:?}");
        let mut alt_ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe {
            sys::cuEventCreate(&mut alt_ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !alt_ev.is_null(), "cuEventCreate(alt) failed: {r:?}");
        let mut alt_start_ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe {
            sys::cuEventCreate(
                &mut alt_start_ev,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !alt_start_ev.is_null(), "cuEventCreate(alt start) failed: {r:?}");
        let handle = cudarc::cublas::result::create_handle()
            .map_err(|e| anyhow!("cublasCreate: {e:?}"))?;
        unsafe { cudarc::cublas::result::set_stream(handle, stream as *mut _) }
            .map_err(|e| anyhow!("cublasSetStream: {e:?}"))?;

        let prof = if crate::mistral5::opt_bool("MISTRAL5_PROF", false) {
            let ev = std::ptr::null_mut();
            let mut start_ev = ev;
            let r = unsafe { sys::cuEventCreate(&mut start_ev, 0) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate(prof start): {r:?}");
            let mut events = Vec::with_capacity(4096);
            for _ in 0..4096 {
                let mut e = ev;
                let r = unsafe { sys::cuEventCreate(&mut e, 0) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate(prof): {r:?}");
                events.push(e);
            }
            Some(std::sync::Mutex::new(Prof { events, labels: Vec::with_capacity(2048), idx: 0, start_ev }))
        } else {
            None
        };
        let gpu = Self {
            dev, ctx, stream, stream2, alt_ev, alt_start_ev,
            alt: std::sync::atomic::AtomicBool::new(false),
            capturing: std::sync::atomic::AtomicBool::new(false),
            blas: handle, funcs, prof,
        };
        // Handshake the embedded PTX build id with the binary.
        let out = gpu.alloc(8)?;
        let mut a = KArgs::new();
        a.v(out.ptr);
        gpu.launch("m5_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, &mut a)?;
        gpu.sync()?;
        let mut got = [0u64; 1];
        gpu.dtoh(&out, &mut got)?;
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got[0] == want, "gpu_mistral5 build id {:016x} != binary {:016x}", got[0], want);
        Ok(gpu)
    }

    fn active_stream(&self) -> sys::CUstream {
        if self.alt.load(std::sync::atomic::Ordering::SeqCst) { self.stream2 } else { self.stream }
    }

    pub fn alt_active(&self) -> bool {
        self.alt.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn set_alt_stream(&self, on: bool) {
        self.alt.store(on, std::sync::atomic::Ordering::SeqCst);
    }

    /// Switch launches to the alternate stream, first making stream2 wait for
    /// all work already queued on the main stream (so the alternate stream
    /// observes the main stream's inputs before running concurrently).
    pub fn begin_alt_from_main(&self) -> Result<()> {
        self.bind()?;
        let r = unsafe { sys::cuEventRecord(self.alt_start_ev, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(alt start): {r:?}");
        let r = unsafe { sys::cuStreamWaitEvent(self.stream2, self.alt_start_ev, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(main->alt): {r:?}");
        self.alt.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Make the main stream wait for all work queued on the alternate stream
    /// without changing the active launch stream (for fork-join overlap where
    /// launches were switched back to main before the join point).
    pub fn wait_alt_on_main(&self) -> Result<()> {
        self.bind()?;
        let r = unsafe { sys::cuEventRecord(self.alt_ev, self.stream2) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(alt): {r:?}");
        let r = unsafe { sys::cuStreamWaitEvent(self.stream, self.alt_ev, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(alt->main): {r:?}");
        Ok(())
    }

    /// Make the main stream wait for all work queued on the alternate stream,
    /// then switch launches back to the main stream.
    pub fn join_alt_to_main(&self) -> Result<()> {
        if !self.alt_active() {
            return Ok(());
        }
        self.bind()?;
        let r = unsafe { sys::cuEventRecord(self.alt_ev, self.stream2) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(alt): {r:?}");
        let r = unsafe { sys::cuStreamWaitEvent(self.stream, self.alt_ev, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(alt->main): {r:?}");
        self.alt.store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    pub fn sync_active(&self) -> Result<()> {
        self.bind()?;
        let st = self.active_stream();
        crate::host_wait::stream_wait(st)
            .map_err(|e| anyhow!("host_wait stream_wait(active): {e}"))?;
        if st == self.stream {
            self.prof_flush();
        }
        Ok(())
    }

    // ---- CUDA graph capture (Mistral5 decode verify round) -----------------

    /// Begin capturing the main stream (thread-local capture; the alternate
    /// stream joins through the alt start/join events recorded on this stream).
    pub fn begin_capture(&self) -> Result<()> {
        self.bind()?;
        ensure!(!self.alt_active(), "begin_capture: alternate stream must be joined first");
        let r = unsafe {
            sys::cuStreamBeginCapture_v2(
                self.stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamBeginCapture_v2: {r:?}");
        self.capturing.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// End capture on the main stream and instantiate a replayable graph exec.
    pub fn end_capture(&self) -> Result<GraphExec> {
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(self.stream, &mut graph) };
        self.capturing.store(false, std::sync::atomic::Ordering::SeqCst);
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS && !graph.is_null(),
            "cuStreamEndCapture: {r:?}"
        );
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe {
            let _ = sys::cuGraphDestroy(graph);
        }
        ensure!(
            ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null(),
            "cuGraphInstantiateWithFlags: {ri:?}"
        );
        Ok(GraphExec { exec })
    }

    /// Abort an open capture without instantiating it (drains the capture on
    /// the main stream; any partial graph is destroyed).
    pub fn cancel_capture(&self) -> Result<()> {
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(self.stream, &mut graph) };
        self.capturing.store(false, std::sync::atomic::Ordering::SeqCst);
        if !graph.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
        if r != sys::CUresult::CUDA_SUCCESS && r != sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED {
            ensure!(false, "cuStreamEndCapture (cancel): {r:?}");
        }
        Ok(())
    }

    pub fn graph_launch(&self, g: &GraphExec) -> Result<()> {
        self.bind()?;
        let r = unsafe { sys::cuGraphLaunch(g.exec, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuGraphLaunch: {r:?}");
        Ok(())
    }

    pub fn bind(&self) -> Result<()> {
        unsafe { cudarc::driver::result::ctx::set_current(self.ctx) }
            .map_err(|e| anyhow!("set_current ctx: {e}"))
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        self.alloc_named(bytes, "buf")
    }

    pub fn alloc_named(&self, bytes: usize, name: &str) -> Result<DevBuf> {
        self.bind()?;
        let bytes_aligned = (bytes.max(1) + 255) & !255;
        let mut ptr: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemAlloc_v2(&mut ptr, bytes_aligned) };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(anyhow!(
                "cuMemAlloc {name} ({} B, {:.1} MiB) failed: {r:?}",
                bytes_aligned,
                bytes_aligned as f64 / 1_048_576.0
            ));
        }
        Ok(DevBuf { ptr: ptr as u64, bytes: bytes_aligned, ctx: self.ctx as usize })
    }

    pub fn alloc_zeroed(&self, bytes: usize, name: &str) -> Result<DevBuf> {
        let b = self.alloc_named(bytes, name)?;
        self.memset_zero(&b)?;
        Ok(b)
    }

    pub fn memset_zero(&self, buf: &DevBuf) -> Result<()> {
        self.bind()?;
        let r = unsafe { sys::cuMemsetD8_v2(buf.ptr as sys::CUdeviceptr, 0, buf.bytes) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8_v2: {r:?}");
        self.sync()
    }

    pub fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.bind()?;
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("unknown kernel {name}"))?;
        let mut ptrs = args.ptrs();
        let st = self.active_stream();
        let prof_on = !self.capturing.load(std::sync::atomic::Ordering::Relaxed);
        if prof_on {
            self.prof_begin();
        }
        let r = unsafe {
            sys::cuLaunchKernel(
                f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                st,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel({name}, {grid:?}): {r:?}");
        if prof_on {
            self.prof_end(name);
        }
        Ok(())
    }

    fn prof_begin(&self) {
        if let Some(p) = &self.prof {
            let p = p.lock().unwrap();
            if p.idx < 2048 {
                unsafe {
                    let _ = sys::cuEventRecord(p.events[p.idx * 2], self.active_stream());
                }
            }
        }
    }

    fn prof_end(&self, name: &'static str) {
        if let Some(p) = &self.prof {
            let mut p = p.lock().unwrap();
            if p.idx < 2048 {
                unsafe {
                    let _ = sys::cuEventRecord(p.events[p.idx * 2 + 1], self.active_stream());
                }
                p.labels.push(name);
                p.idx += 1;
            }
        }
    }

    fn prof_flush(&self) {
        let Some(pm) = &self.prof else { return };
        let mut p = pm.lock().unwrap();
        if p.idx == 0 {
            return;
        }
        let mut totals: HashMap<&'static str, (f64, u32)> = HashMap::new();
        let mut total = 0.0f64;
        for i in 0..p.idx {
            let mut ms = 0f32;
            let r = unsafe { sys::cuEventElapsedTime(&mut ms, p.events[i * 2], p.events[i * 2 + 1]) };
            if r == sys::CUresult::CUDA_SUCCESS {
                let d = ms as f64;
                total += d;
                let e = totals.entry(p.labels[i]).or_insert((0.0, 0));
                e.0 += d;
                e.1 += 1;
            }
        }
        let mut v: Vec<_> = totals.into_iter().collect();
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        let s: Vec<String> = v
            .iter()
            .take(24)
            .map(|(k, (ms, n))| format!("{}:{:.2}ms x{}", k, ms, n))
            .collect();
        eprintln!("[prof] total={:.2}ms events={} | {}", total, p.idx, s.join("  "));
        p.idx = 0;
        p.labels.clear();
    }

    pub fn sync(&self) -> Result<()> {
        self.bind()?;
        crate::host_wait::stream_wait(self.stream)
            .map_err(|e| anyhow!("host_wait stream_wait: {e}"))?;
        self.prof_flush();
        Ok(())
    }

    pub fn htod(&self, dst: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst as sys::CUdeviceptr,
                src.as_ptr() as *const c_void,
                src.len(),
                self.active_stream(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync_v2({} B): {r:?}", src.len());
        Ok(())
    }

    pub fn htod_f32(&self, dst: u64, src: &[f32]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.htod(dst, bytes)
    }

    pub fn htod_i32(&self, dst: u64, src: &[i32]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.htod(dst, bytes)
    }

    pub fn dtoh<T: Copy>(&self, src: &DevBuf, out: &mut [T]) -> Result<()> {
        self.sync_active()?;
        let bytes = std::mem::size_of_val(out);
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, src.ptr as sys::CUdeviceptr, bytes)
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH_v2({bytes} B): {r:?}");
        Ok(())
    }

    pub fn dtoh_at<T: Copy>(&self, src_ptr: u64, out: &mut [T]) -> Result<()> {
        self.sync_active()?;
        let bytes = std::mem::size_of_val(out);
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, src_ptr as sys::CUdeviceptr, bytes)
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH_v2({bytes} B): {r:?}");
        Ok(())
    }

    /// Queue an async device->host copy on the main stream into a
    /// pre-touched host buffer. The caller must call `sync()` before reading
    /// the destination; batching copies avoids the per-call page-fault cost
    /// of fresh host memory during prefix-snapshot capture.
    pub fn dtoh_async_at(&self, src_ptr: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                out.as_mut_ptr() as *mut c_void,
                src_ptr as sys::CUdeviceptr,
                out.len(),
                self.stream,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoHAsync_v2({} B): {r:?}", out.len());
        Ok(())
    }

    /// Row-major C[T, N] (f32) = X[T, K] (bf16) @ W[N, K]^T (bf16)
    pub fn gemm_f32(&self, w: u64, n: usize, k: usize, x: u64, t: usize, c: u64) -> Result<()> {
        if t == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.bind()?;
        let alpha: f32 = 1.0f32;
        let beta: f32 = 0.0f32;
        self.prof_begin();
        let r = unsafe {
            cudarc::cublas::result::gemm_ex(
                self.blas,
                blsys::cublasOperation_t::CUBLAS_OP_T,
                blsys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                t as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                w as *const c_void,
                blsys::cudaDataType_t::CUDA_R_16BF,
                k as i32,
                x as *const c_void,
                blsys::cudaDataType_t::CUDA_R_16BF,
                k as i32,
                &beta as *const f32 as *const c_void,
                c as *mut c_void,
                blsys::cudaDataType_t::CUDA_R_32F,
                n as i32,
                blsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                blsys::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            )
        };
        r.map_err(|e| anyhow!("cublasGemmEx(N={n},T={t},K={k}): {e:?}"))?;
        self.prof_end("cublas_gemm");
        Ok(())
    }

    pub fn epilogue(&self, src: u64, dst: u64, count: usize, mode: i32) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let grid = (count.div_ceil(256) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(src).v(dst).v(count as i64).v(mode);
        self.launch("m5_epilogue", grid, (256, 1, 1), 0, &mut a)
    }

    pub fn embed_gather(&self, table: u64, tokens: u64, x: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(table).v(tokens).v(x).v(t as i32);
        self.launch("m5_embed_gather", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn wr_write(
        &self,
        x: u64,
        update: u64,
        extra: u64,
        t: usize,
        write_logit: u64,
        retention_logit: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(update).v(extra).v(t as i32).v(write_logit).v(retention_logit).v(0.1f32);
        self.launch("m5_wr_write", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wr_write_norm(
        &self,
        x: u64,
        update: u64,
        extra: u64,
        t: usize,
        write_logit: u64,
        retention_logit: u64,
        read_logit_a: u64,
        norm_w_a: u64,
        out_a: u64,
        read_logit_b: u64,
        norm_w_b: u64,
        out_b: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(update).v(extra).v(t as i32).v(write_logit).v(retention_logit).v(0.1f32)
            .v(read_logit_a).v(norm_w_a).v(out_a)
            .v(read_logit_b).v(norm_w_b).v(out_b);
        self.launch("m5_wr_write_norm", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_wr_norm(
        &self,
        plan: &crate::dsv41::tp::rdma::M5StagePlan,
        x: u64,
        local: u64,
        t: usize,
        write_logit: u64,
        retention_logit: u64,
        read_logit_a: u64,
        norm_w_a: u64,
        out_a: u64,
        read_logit_b: u64,
        norm_w_b: u64,
        out_b: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(plan.c1).v(plan.c2).v(plan.ha as i32).v(plan.hb as i32)
            .v(x).v(local).v(t as i32)
            .v(write_logit).v(retention_logit).v(0.1f32)
            .v(read_logit_a).v(norm_w_a).v(out_a)
            .v(read_logit_b).v(norm_w_b).v(out_b)
            .v(i32::from(plan.gpu_recv)).v(plan.rel);
        self.launch("m5_collect_wr_norm", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn wr_read(
        &self,
        x: u64,
        t: usize,
        read_logit: u64,
        norm_w: u64,
        out: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(t as i32).v(read_logit).v(norm_w).v(out);
        self.launch("m5_wr_read", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn latent_rmsnorm(&self, x: u64, w: u64, out: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(w).v(out).v(t as i32);
        self.launch("m5_latent_rmsnorm", (t as u32, 1, 1), (96, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_gating(
        &self,
        decay_beta: u64,
        a_log: u64,
        dt_bias: u64,
        g_out: u64,
        beta_out: u64,
        t: usize,
        h_local: usize,
    ) -> Result<()> {
        let n = t * h_local;
        let mut a = KArgs::new();
        a.v(decay_beta).v(a_log).v(dt_bias).v(g_out).v(beta_out).v(t as i32).v(h_local as i32);
        self.launch(
            "m5_gdp_gating",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv(
        &self,
        qkv_gate: u64,
        conv_w: u64,
        state_conv: u64,
        conv_out: u64,
        t: usize,
        ckpt: u64,
        c_local: usize,
        ld_local: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(qkv_gate).v(conv_w).v(state_conv).v(conv_out).v(t as i32).v(ckpt)
            .v(c_local as i32).v(ld_local as i32);
        let gy = t.div_ceil(64) as u32;
        self.launch("m5_gdp_conv", (c_local.div_ceil(256) as u32, gy, 1), (256, 1, 1), 0, &mut a)
    }

    /// Row-batched GDP causal conv across independent per-slot state chains.
    /// Descriptor buffer is built/uploaded once per forward core by the model.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv_rows(
        &self,
        desc: u64,
        conv_w: u64,
        qkv_gate: u64,
        conv_out: u64,
        gi: usize,
        conv_layer_bytes: usize,
        c_local: usize,
        ld_local: usize,
        n_groups: usize,
    ) -> Result<()> {
        if n_groups == 0 || c_local == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(conv_w).v(qkv_gate).v(conv_out)
            .v(gi as i32).v(conv_layer_bytes as i32)
            .v(c_local as i32).v(ld_local as i32);
        self.launch(
            "m5_gdp_conv_rows",
            (c_local.div_ceil(256) as u32, n_groups as u32, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent(
        &self,
        conv_out: u64,
        g: u64,
        beta: u64,
        state_rec: u64,
        core_out: u64,
        t: usize,
        ckpt: u64,
        h_local: usize,
        c_local: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(conv_out).v(g).v(beta).v(state_rec).v(core_out).v(t as i32).v(ckpt)
            .v(h_local as i32).v(c_local as i32);
        self.launch("m5_gdp_recurrent", ((h_local * 8) as u32, 1, 1), (32, 1, 1), 0, &mut a)
    }

    /// Row-batched GDP recurrence across independent per-slot state chains.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_rows(
        &self,
        desc: u64,
        conv_out: u64,
        g: u64,
        beta: u64,
        core_out: u64,
        gi: usize,
        rec_layer_bytes: usize,
        h_local: usize,
        c_local: usize,
        n_groups: usize,
    ) -> Result<()> {
        if n_groups == 0 || h_local == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(conv_out).v(g).v(beta).v(core_out)
            .v(gi as i32).v(rec_layer_bytes as i32)
            .v(h_local as i32).v(c_local as i32);
        self.launch(
            "m5_gdp_recurrent_rows",
            ((h_local * 8) as u32, n_groups as u32, 1),
            (32, 1, 1),
            0,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_out_norm(
        &self,
        core: u64,
        qkv_gate: u64,
        o_norm: u64,
        out: u64,
        t: usize,
        h_local: usize,
        c_local: usize,
        ld_local: usize,
    ) -> Result<()> {
        let n = t * h_local;
        let mut a = KArgs::new();
        a.v(core).v(qkv_gate).v(o_norm).v(out).v(t as i32)
            .v(h_local as i32).v(c_local as i32).v(ld_local as i32);
        self.launch(
            "m5_gdp_out_norm",
            (n.div_ceil(8) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    /// Batched final-hidden scatter for packed rows (one launch replaces the
    /// per-row d2d_copy loop; rows with hidden_dst == 0 are skipped).
    pub fn hidden_rows_copy(&self, desc: u64, hidden: u64, t: usize) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(hidden).v(t as i32);
        self.launch("m5_hidden_rows_copy", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn dsa_ln3072(&self, x: u64, w: u64, b: u64, out: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(w).v(b).v(out).v(t as i32);
        self.launch("m5_dsa_ln3072", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_append(
        &self,
        qkv: u64,
        kc: u64,
        vc: u64,
        ks: u64,
        vs: u64,
        pos0: usize,
        t: usize,
        qdim: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(qkv).v(kc).v(vc).v(ks).v(vs).v(pos0 as i32).v(t as i32).v(qdim as i32);
        self.launch("m5_dsa_kv_append", (t as u32, 1, 1), (128, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_append_rows(
        &self,
        desc: u64,
        qkv: u64,
        layer: usize,
        t: usize,
        qdim: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(qkv).v(layer as i32).v(t as i32).v(qdim as i32);
        self.launch("m5_dsa_kv_append_rows", (t as u32, 1, 1), (128, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_prepare(
        &self,
        q_bf16: u64,
        kw: u64,
        knw: u64,
        knb: u64,
        pos0: usize,
        t: usize,
        kcache: u64,
        kscache: u64,
        qfp8: u64,
        weff: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(q_bf16).v(kw).v(knw).v(knb).v(pos0 as i32).v(t as i32).v(kcache).v(kscache)
            .v(qfp8).v(weff);
        let threads = if q_bf16 == 0 { 32u32 } else { 160u32 };
        self.launch("m5_dsa_indexer_prepare", (t as u32, 1, 1), (threads, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_prepare_rows(
        &self,
        desc: u64,
        idx_kw: u64,
        idx_q: u64,
        idx_q_fp8: u64,
        idx_weff: u64,
        knw: u64,
        knb: u64,
        layer: usize,
        t: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(idx_kw).v(idx_q).v(idx_q_fp8).v(idx_weff)
            .v(knw).v(knb).v(layer as i32).v(t as i32);
        self.launch(
            "m5_dsa_indexer_prepare_rows",
            (t as u32, 1, 1),
            (160, 1, 1),
            0,
            &mut a,
        )
    }

    pub fn dsa_indexer_score(
        &self,
        qfp8: u64,
        weff: u64,
        kcache: u64,
        kscache: u64,
        scores: u64,
        n_keys: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(qfp8).v(weff).v(kcache).v(kscache).v(scores).v(0i32).v(n_keys as i32).v(1i32);
        self.launch(
            "m5_dsa_indexer_score",
            ((n_keys.div_ceil(8).max(1)) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    /// Fused DSA indexer score + top-2048 selection for all `t` tokens in one launch.
    /// For dense rows (`pos0 + t < 2048`): zeroes `selected[t*2048..]` and writes
    /// `counts[t] = 0` (attention uses dense keys directly, ignoring `selected`/`counts`).
    /// For sparse rows (`pos0 + t >= 2048`): writes the top-2048 sorted indices
    /// (ties lower index first) to `selected[t*2048..]` and `counts[t] = 2048`,
    /// replacing the per-token host loop.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_select(
        &self,
        qfp8: u64,
        weff: u64,
        kcache: u64,
        kscache: u64,
        selected: u64,
        counts: u64,
        pos0: usize,
        t: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(qfp8).v(weff).v(kcache).v(kscache).v(selected).v(counts)
            .v(pos0 as i32).v(t as i32);
        self.launch("m5_dsa_indexer_select", (t as u32, 1, 1), (512, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_select_rows(
        &self,
        desc: u64,
        idx_q_fp8: u64,
        idx_weff: u64,
        selected: u64,
        counts: u64,
        layer: usize,
        t: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(idx_q_fp8).v(idx_weff).v(selected).v(counts)
            .v(layer as i32).v(t as i32);
        self.launch(
            "m5_dsa_indexer_select_rows",
            (t as u32, 1, 1),
            (512, 1, 1),
            0,
            &mut a,
        )
    }

    /// Tensor-core long-context indexer score cache: 16 query rows x 64 keys
    /// per CTA (8 warps, one m16n8k32 FP8 tile per warp), grid=(key tiles,
    /// query tiles). Same ordered-score layout as `dsa_indexer_score_range`.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_score_range_tc(
        &self,
        qfp8: u64,
        weff: u64,
        kcache: u64,
        kscache: u64,
        scores: u64,
        pos0: usize,
        t: usize,
        stride: usize,
    ) -> Result<()> {
        let max_n = pos0 + t;
        let gx = max_n.div_ceil(64) as u32;
        let gy = t.div_ceil(16) as u32;
        let mut a = KArgs::new();
        a.v(qfp8).v(weff).v(kcache).v(kscache).v(scores)
            .v(pos0 as i32).v(t as i32).v(stride as i32);
        self.launch("m5_dsa_indexer_score_range_tc", (gx, gy, 1), (256, 1, 1), 0, &mut a)
    }

    /// Long-context contiguous indexer score cache: computes ordered scores for
    /// rows [0, T) at positions pos0+t over keys [0, pos0+t] into
    /// `scores[t * stride + s]`, grid=(key blocks of 8, T). Dense rows
    /// (pos < 2048) are skipped.
    pub fn dsa_indexer_score_range(
        &self,
        qfp8: u64,
        weff: u64,
        kcache: u64,
        kscache: u64,
        scores: u64,
        pos0: usize,
        t: usize,
        stride: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let gx = (pos0 + t).div_ceil(64).max(1) as u32;
        let gy = t.div_ceil(4).max(1) as u32;
        let mut a = KArgs::new();
        a.v(qfp8).v(weff).v(kcache).v(kscache).v(scores)
            .v(pos0 as i32).v(t as i32).v(stride as i32);
        self.launch(
            "m5_dsa_indexer_score_range",
            (gx, gy, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    /// Long-context packed-row indexer score cache: per-row positions and
    /// per-layer idx_k/idx_ks pointers from the descriptor, grid=(key blocks
    /// of 8 covering max_n_keys, T). Dense rows return untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_score_rows(
        &self,
        desc: u64,
        qfp8: u64,
        weff: u64,
        scores: u64,
        layer: usize,
        t: usize,
        stride: usize,
        max_n_keys: usize,
    ) -> Result<()> {
        if t == 0 || max_n_keys == 0 {
            return Ok(());
        }
        let gx = max_n_keys.div_ceil(64).max(1) as u32;
        let mut a = KArgs::new();
        a.v(desc).v(qfp8).v(weff).v(scores)
            .v(layer as i32).v(t as i32).v(stride as i32);
        self.launch(
            "m5_dsa_indexer_score_rows",
            (gx, t as u32, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }

    /// Top-2048 selection from cached ordered scores (`scores[t*stride + s]`),
    /// contiguous query rows; identical outputs to [`Self::dsa_indexer_select`]
    /// (dense rows zeroed with counts[t] = 0).
    pub fn dsa_indexer_select_from_scores(
        &self,
        scores: u64,
        selected: u64,
        counts: u64,
        pos0: usize,
        t: usize,
        stride: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(scores).v(selected).v(counts)
            .v(pos0 as i32).v(t as i32).v(stride as i32);
        self.launch(
            "m5_dsa_indexer_select_from_scores",
            (t as u32, 1, 1),
            (512, 1, 1),
            0,
            &mut a,
        )
    }

    /// Top-2048 selection for packed descriptor rows from cached ordered scores
    /// (`scores[t*stride + s]`); dense rows return untouched, matching
    /// [`Self::dsa_indexer_select_rows`].
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_select_rows_from_scores(
        &self,
        desc: u64,
        scores: u64,
        selected: u64,
        counts: u64,
        t: usize,
        stride: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(scores).v(selected).v(counts)
            .v(t as i32).v(stride as i32);
        self.launch(
            "m5_dsa_indexer_select_rows_from_scores",
            (t as u32, 1, 1),
            (512, 1, 1),
            0,
            &mut a,
        )
    }

    /// Multi-block parallel top-2048 selection from cached ordered scores.
    /// `desc == 0` selects contiguous rows at positions `pos_base + row`;
    /// otherwise positions come from the row-batch descriptor. Dense rows are
    /// skipped (or zeroed with counts=0 when `zero_dense`), sparse rows get
    /// `counts[row] = 2048`. Exact output match with the single-block selectors.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_indexer_select_parallel(
        &self,
        desc: u64,
        scores: u64,
        selected_tmp: u64,
        selected: u64,
        counts: u64,
        pos_base: usize,
        t: usize,
        stride: usize,
        chunks: usize,
        hist: u64,
        state: u64,
        tie_counts: u64,
        tie_prefix: u64,
        zero_dense: bool,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let chunks = chunks.clamp(1, 64);
        let rows = t as u32;
        let ch = chunks as u32;
        let pos_base_i = pos_base as i32;
        let stride_i = stride as i32;
        let zero_i = if zero_dense { 1i32 } else { 0i32 };
        // init
        {
            let mut a = KArgs::new();
            a.v(hist).v(state).v(t as i32);
            self.launch("m5_dsa_sel_init", (rows, 1, 1), (256, 1, 1), 0, &mut a)?;
        }
        let hist_choose = [
            ("m5_dsa_sel_hist_hi", "m5_dsa_sel_choose_hi"),
            ("m5_dsa_sel_hist_mid", "m5_dsa_sel_choose_mid"),
            ("m5_dsa_sel_hist_lo", "m5_dsa_sel_choose_lo"),
        ];
        for (hist_name, choose_name) in hist_choose {
            {
                let mut a = KArgs::new();
                a.v(desc).v(scores).v(stride_i).v(pos_base_i).v(t as i32)
                    .v(chunks as i32).v(state).v(hist);
                self.launch(hist_name, (ch, rows, 1), (256, 1, 1), 0, &mut a)?;
            }
            {
                let mut a = KArgs::new();
                a.v(desc).v(hist).v(state).v(pos_base_i).v(t as i32);
                self.launch(choose_name, (rows, 1, 1), (256, 1, 1), 0, &mut a)?;
            }
        }
        // gather strict winners + per-chunk tie counts
        {
            let mut a = KArgs::new();
            a.v(desc).v(scores).v(stride_i).v(pos_base_i).v(t as i32)
                .v(chunks as i32).v(state).v(selected_tmp).v(tie_counts);
            self.launch("m5_dsa_sel_gather", (ch, rows, 1), (256, 1, 1), 0, &mut a)?;
        }
        // exclusive prefix of tie counts per chunk
        {
            let mut a = KArgs::new();
            a.v(desc).v(state).v(tie_counts).v(tie_prefix)
                .v(pos_base_i).v(t as i32).v(chunks as i32);
            self.launch("m5_dsa_sel_tie_prefix", (rows, 1, 1), (64, 1, 1), 0, &mut a)?;
        }
        // gather threshold ties in key-index order
        {
            let mut a = KArgs::new();
            a.v(desc).v(scores).v(stride_i).v(pos_base_i).v(t as i32).v(chunks as i32)
                .v(state).v(tie_counts).v(tie_prefix).v(selected_tmp);
            self.launch("m5_dsa_sel_tie_gather", (ch, rows, 1), (256, 1, 1), 0, &mut a)?;
        }
        // pack, sort descending, write indices + counts
        {
            let mut a = KArgs::new();
            a.v(desc).v(scores).v(stride_i).v(pos_base_i).v(t as i32)
                .v(selected_tmp).v(counts).v(selected).v(zero_i);
            self.launch("m5_dsa_sel_sort", (rows, 1, 1), (512, 1, 1), 0, &mut a)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_attention(
        &self,
        kc: u64,
        vc: u64,
        ks: u64,
        vs: u64,
        qkv: u64,
        selected: u64,
        counts: u64,
        out: u64,
        pos0: usize,
        t: usize,
        q_heads: usize,
        qkv_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(kc).v(vc).v(ks).v(vs).v(qkv).v(selected).v(counts).v(out).v(pos0 as i32).v(t as i32)
            .v(q_heads as i32).v(qkv_stride as i32).v(out_stride as i32);
        self.launch("m5_dsa_attention", (q_heads as u32, t as u32, 1), (512, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_attention_rows(
        &self,
        desc: u64,
        qkv: u64,
        selected: u64,
        counts: u64,
        out: u64,
        layer: usize,
        t: usize,
        q_heads: usize,
        qkv_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        if t == 0 || q_heads == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(desc).v(qkv).v(selected).v(counts).v(out)
            .v(layer as i32).v(t as i32).v(q_heads as i32)
            .v(qkv_stride as i32).v(out_stride as i32);
        self.launch(
            "m5_dsa_attention_rows",
            (q_heads as u32, t as u32, 1),
            (512, 1, 1),
            0,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_attention_tc(
        &self,
        kc: u64,
        vc: u64,
        ks: u64,
        vs: u64,
        qkv: u64,
        out: u64,
        pos0: usize,
        t_dense: usize,
        q_heads: usize,
        qkv_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(kc).v(vc).v(ks).v(vs).v(qkv).v(out)
            .v(pos0 as i32).v(t_dense as i32).v(q_heads as i32)
            .v(qkv_stride as i32).v(out_stride as i32);
        let br_t = 96 / q_heads;
        let gx = t_dense.div_ceil(br_t) as u32;
        self.launch("m5_dsa_attention_tc", (gx, 1, 1), (192, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_attention_tc_sparse(
        &self,
        kc: u64,
        vc: u64,
        ks: u64,
        vs: u64,
        qkv: u64,
        selected: u64,
        counts: u64,
        out: u64,
        pos0: usize,
        t_sparse: usize,
        q_heads: usize,
        qkv_stride: usize,
        out_stride: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(kc).v(vc).v(ks).v(vs).v(qkv).v(selected).v(counts).v(out)
            .v(pos0 as i32).v(t_sparse as i32).v(q_heads as i32)
            .v(qkv_stride as i32).v(out_stride as i32);
        let kern = if q_heads == 8 {
            "m5_dsa_attention_tc_sparse_q8"
        } else {
            "m5_dsa_attention_tc_sparse"
        };
        self.launch(kern, (t_sparse as u32, 1, 1), (32, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_up(
        &self,
        mx4: bool,
        h_lat: u64,
        idx: u64,
        wts: u64,
        w1: u64,
        w1_scale: u64,
        w1_s2: u64,
        act: u64,
        pairs: usize,
        inter_local: usize,
    ) -> Result<()> {
        crate::dispatch_assert::record(
            if mx4 { crate::dispatch_assert::FMT_MXFP4 } else { crate::dispatch_assert::FMT_NVFP4 },
            pairs,
            crate::dispatch_assert::ARM_MXFP4_NATIVE,
            32,
            "mistral5.moe_up",
        );
        let mut a = KArgs::new();
        let gx = inter_local.div_ceil(8) as u32;
        if mx4 {
            a.v(h_lat).v(idx).v(wts).v(w1).v(w1_scale).v(act).v(pairs as i32).v(inter_local as i32);
            self.launch("m5_moe_up_mx4", (gx, pairs as u32, 1), (256, 1, 1), 0, &mut a)
        } else {
            a.v(h_lat).v(idx).v(wts).v(w1).v(w1_scale).v(w1_s2).v(act).v(pairs as i32).v(inter_local as i32);
            self.launch("m5_moe_up_nv4f", (gx, pairs as u32, 1), (256, 1, 1), 0, &mut a)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down(
        &self,
        mx4: bool,
        act: u64,
        idx: u64,
        wts: u64,
        w2: u64,
        w2_scale: u64,
        w2_s2: u64,
        ytmp: u64,
        pairs: usize,
        k_local: usize,
    ) -> Result<()> {
        crate::dispatch_assert::record(
            if mx4 { crate::dispatch_assert::FMT_MXFP4 } else { crate::dispatch_assert::FMT_NVFP4 },
            pairs,
            crate::dispatch_assert::ARM_MXFP4_NATIVE,
            32,
            "mistral5.moe_down",
        );
        let mut a = KArgs::new();
        if mx4 {
            a.v(act).v(idx).v(wts).v(w2).v(w2_scale).v(ytmp).v(pairs as i32).v(k_local as i32);
            self.launch("m5_moe_down_mx4", (96, pairs as u32, 1), (256, 1, 1), 0, &mut a)
        } else {
            a.v(act).v(idx).v(wts).v(w2).v(w2_scale).v(w2_s2).v(ytmp).v(pairs as i32).v(k_local as i32);
            self.launch("m5_moe_down_nv4f", (96, pairs as u32, 1), (256, 1, 1), 0, &mut a)
        }
    }

    /// Activation-sparse MXFP4 W2 down using the column-major shadow.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_sparse(
        &self,
        act: u64,
        idx: u64,
        wts: u64,
        w2_col: u64,
        w2_col_scale: u64,
        live_mask: u64,
        ytmp: u64,
        pairs: usize,
        k_local: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(act).v(idx).v(wts).v(w2_col).v(w2_col_scale).v(live_mask)
            .v(ytmp).v(pairs as i32).v(k_local as i32);
        self.launch("m5_moe_down_sparse_mx4", (3, pairs as u32, 1), (512, 1, 1), 0, &mut a)
    }

    /// Build the column-major W2 shadow and live-column mask at load time.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_w2_col(
        &self,
        w2: u64,
        w2_scale: u64,
        inter_dim: usize,
        w2_col: u64,
        w2_col_scale: u64,
        live_mask: u64,
        experts: usize,
        live_mask_bytes: usize,
    ) -> Result<()> {
        self.memset_zero_async(live_mask, live_mask_bytes)?;
        let k_blocks = inter_dim >> 5;
        {
            let mut a = KArgs::new();
            a.v(w2).v(inter_dim as i32).v(w2_col).v(live_mask);
            self.launch(
                "m5_pack_w2_col",
                (inter_dim as u32, experts as u32, 1),
                (384, 1, 1),
                0,
                &mut a,
            )?;
        }
        {
            let mut a = KArgs::new();
            a.v(w2_scale).v(inter_dim as i32).v(w2_col_scale);
            self.launch(
                "m5_pack_w2_scale_col",
                (k_blocks as u32, experts as u32, 1),
                (256, 1, 1),
                0,
                &mut a,
            )?;
        }
        Ok(())
    }

    /// `keep_full`: keep all 10 experts even if adaptive top-k is enabled
    /// (layers 0, 1, 27 and the MTP draft MoE layer). The model applies the
    /// `MISTRAL5_TOPK_ADAPTIVE` env opt-out before calling.
    pub fn route_top10(
        &self,
        logits: u64,
        biases: u64,
        idx: u64,
        wts: u64,
        t: usize,
        keep_full: bool,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(logits).v(biases).v(idx).v(wts).v(t as i32).v(keep_full as i32);
        self.launch("m5_route_top10", (t as u32, 1, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn moe_combine(&self, ytmp: u64, y_lat: u64, t: usize) -> Result<()> {
        let count = t * 768;
        let mut a = KArgs::new();
        a.v(ytmp).v(y_lat).v(t as i32);
        self.launch(
            "m5_moe_combine",
            (count.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut a,
        )
    }
}

impl Gpu {
    pub fn quant_mxfp8_qscale(&self, src: u64, qscale: u64, codes: u64, scales: u64, n: usize, k: usize) -> Result<()> {
        let total_blocks = n * (k / 32);
        let grid = (total_blocks.div_ceil(64) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(src).v(qscale).v(codes).v(scales).v(n as i32).v(k as i32);
        self.launch("m5_quant_mxfp8_qscale", grid, (256, 1, 1), 0, &mut a)
    }
    pub fn quant_mxfp8_auto(&self, src: u64, codes: u64, scales: u64, n: usize, k: usize) -> Result<()> {
        let total_blocks = n * (k / 32);
        let grid = (total_blocks.div_ceil(64) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(src).v(codes).v(scales).v(n as i32).v(k as i32);
        self.launch("m5_quant_mxfp8_auto", grid, (256, 1, 1), 0, &mut a)
    }
    pub fn mxfp8_gemv(
        &self,
        w: u64,
        ws: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        t: usize,
        out_stride: usize,
        out_off: usize,
        ybf: u64,
        mode: i32,
    ) -> Result<()> {
        if t <= 8 && k % 32 == 0 {
            // Specialized decode configs (ChonkEngine dispatch):
            //   c0: K<=1024            R=2 RW=8 KS=1 (16 rows/CTA, 256t)
            //   c1: N<=512             R=2 RW=2 KS=4 ( 4 rows/CTA, 256t)
            //   c2: N<=4096            R=2 RW=2 KS=2 ( 4 rows/CTA, 128t)
            //   c3: otherwise          R=2 RW=4 KS=2 ( 8 rows/CTA, 256t)
            let (cfg, rows_per_cta, threads): (u8, usize, u32) = if k <= 1024 {
                (0, 16, 256)
            } else if n <= 512 {
                (1, 4, 256)
            } else if n <= 4096 {
                (2, 4, 128)
            } else {
                (3, 8, 256)
            };
            let tk = match t {
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                _ => 8,
            };
            let name: &'static str = match (cfg, tk) {
                (0, 1) => "m5_mxfp8_gemv_c0_t1",
                (0, 2) => "m5_mxfp8_gemv_c0_t2",
                (0, 3) => "m5_mxfp8_gemv_c0_t3",
                (0, 4) => "m5_mxfp8_gemv_c0_t4",
                (0, 8) => "m5_mxfp8_gemv_c0_t8",
                (1, 1) => "m5_mxfp8_gemv_c1_t1",
                (1, 2) => "m5_mxfp8_gemv_c1_t2",
                (1, 3) => "m5_mxfp8_gemv_c1_t3",
                (1, 4) => "m5_mxfp8_gemv_c1_t4",
                (1, 8) => "m5_mxfp8_gemv_c1_t8",
                (2, 1) => "m5_mxfp8_gemv_c2_t1",
                (2, 2) => "m5_mxfp8_gemv_c2_t2",
                (2, 3) => "m5_mxfp8_gemv_c2_t3",
                (2, 4) => "m5_mxfp8_gemv_c2_t4",
                (2, 8) => "m5_mxfp8_gemv_c2_t8",
                (3, 1) => "m5_mxfp8_gemv_c3_t1",
                (3, 2) => "m5_mxfp8_gemv_c3_t2",
                (3, 3) => "m5_mxfp8_gemv_c3_t3",
                (3, 4) => "m5_mxfp8_gemv_c3_t4",
                (3, 8) => "m5_mxfp8_gemv_c3_t8",
                _ => unreachable!(),
            };
            let grid = (n.div_ceil(rows_per_cta) as u32, 1, 1);
            let mut a = KArgs::new();
            a.v(w).v(ws).v(x).v(y).v(n as i32).v(k as i32).v(t as i32)
                .v(out_stride as i32).v(out_off as i32).v(ybf).v(mode);
            return self.launch(name, grid, (threads, 1, 1), 0, &mut a);
        }
        let grid = (n.div_ceil(8) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(w).v(ws).v(x).v(y).v(n as i32).v(k as i32).v(t as i32)
            .v(out_stride as i32).v(out_off as i32).v(ybf).v(mode);
        let kern = if t <= 8 { "m5_mxfp8_gemv" } else { "m5_mxfp8_gemv32" };
        self.launch(kern, grid, (256, 1, 1), 0, &mut a)
    }

    pub fn softmax_minp(
        &self,
        logits: u64,
        probs: u64,
        rows: usize,
        v: usize,
        inv_temp: f32,
        min_p: f32,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(logits).v(probs).v(v as i32).v(inv_temp).v(min_p);
        self.launch("m5_softmax_minp", (rows as u32, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    /// Batched softmax over independent rows with per-row source/destination
    /// rows, temperature and min_p. One launch for all rows.
    #[allow(clippy::too_many_arguments)]
    pub fn softmax_minp_rows(
        &self,
        logits: u64,
        probs: u64,
        src_rows: u64,
        dst_rows: u64,
        inv_temps: u64,
        min_ps: u64,
        rows: usize,
        v: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(logits).v(probs).v(src_rows).v(dst_rows).v(inv_temps).v(min_ps).v(v as i32);
        self.launch("m5_softmax_minp_rows", (rows as u32, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    pub fn softmax_minp_sample(
        &self,
        logits: u64,
        probs: u64,
        v: usize,
        inv_temp: f32,
        min_p: f32,
        u: f32,
        out_tok: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(logits).v(probs).v(v as i32).v(inv_temp).v(min_p).v(u).v(out_tok);
        self.launch("m5_softmax_minp_sample", (1, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    pub fn sample_part(
        &self,
        p: u64,
        q: u64,
        residual: i32,
        v: usize,
        chunk: usize,
        partials: u64,
    ) -> Result<()> {
        let nblocks = v.div_ceil(chunk).max(1);
        let mut a = KArgs::new();
        a.v(p).v(q).v(residual).v(v as i32).v(chunk as i32).v(partials);
        self.launch("m5_sample_part", (nblocks as u32, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    pub fn sample_finish(
        &self,
        p: u64,
        q: u64,
        residual: i32,
        v: usize,
        chunk: usize,
        partials: u64,
        nblocks: usize,
        u: f32,
        out_tok: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(residual).v(v as i32).v(chunk as i32).v(partials)
            .v(nblocks as i32).v(u).v(out_tok);
        self.launch("m5_sample_finish", (1, 1, 1), (1, 1, 1), 0, &mut a)
    }

    /// Batched `sample_part` over `rows` independent rows (p_rows/q_rows
    /// select probability rows; residuals[r] chooses residual vs plain).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_part_rows(
        &self,
        p: u64,
        q: u64,
        v: usize,
        chunk: usize,
        partials: u64,
        p_rows: u64,
        q_rows: u64,
        residuals: u64,
        nblocks: usize,
        rows: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(v as i32).v(chunk as i32).v(partials)
            .v(p_rows).v(q_rows).v(residuals).v(nblocks as i32);
        self.launch(
            "m5_sample_part_rows",
            (nblocks as u32, rows as u32, 1),
            (1024, 1, 1),
            0,
            &mut a,
        )
    }

    /// Batched `sample_finish` over `rows` independent rows (one block per row).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_finish_rows(
        &self,
        p: u64,
        q: u64,
        v: usize,
        chunk: usize,
        partials: u64,
        nblocks: usize,
        us: u64,
        p_rows: u64,
        q_rows: u64,
        residuals: u64,
        out_tok: u64,
        rows: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(v as i32).v(chunk as i32).v(partials)
            .v(nblocks as i32).v(us).v(p_rows).v(q_rows).v(residuals).v(out_tok);
        self.launch("m5_sample_finish_rows", (rows as u32, 1, 1), (1, 1, 1), 0, &mut a)
    }

    /// Batched `gather_pq` over `total` (p_row, q_row, token) triples.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_pq_rows(
        &self,
        p: u64,
        q: u64,
        p_rows: u64,
        q_rows: u64,
        toks: u64,
        total: usize,
        v: usize,
        out: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(p_rows).v(q_rows).v(toks).v(total as i32).v(v as i32).v(out);
        let grid = ((total as u32).div_ceil(128).max(1), 1, 1);
        self.launch("m5_gather_pq_rows", grid, (128, 1, 1), 0, &mut a)
    }

    /// Restore GDP checkpoint `acc` for every layer in one kernel launch.
    pub fn gdp_ckpt_restore(
        &self,
        rec_dst: u64,
        rec_src: u64,
        conv_dst: u64,
        conv_src: u64,
        layers: usize,
        rec_elems: usize,
        conv_elems: usize,
        acc: usize,
    ) -> Result<()> {
        let total = layers * rec_elems + layers * conv_elems;
        let grid = (total.div_ceil(256).max(1) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(rec_dst).v(rec_src).v(conv_dst).v(conv_src)
            .v(layers as i32).v(rec_elems as i32).v(conv_elems as i32).v(acc as i32);
        self.launch("m5_gdp_ckpt_restore", grid, (256, 1, 1), 0, &mut a)
    }

    pub fn gather_pq(
        &self,
        p: u64,
        q: u64,
        toks: u64,
        k: usize,
        v: usize,
        out: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(toks).v(k as i32).v(v as i32).v(out);
        let grid = ((k as u32).div_ceil(128).max(1), 1, 1);
        self.launch("m5_gather_pq", grid, (128, 1, 1), 0, &mut a)
    }

    pub fn sample_dense(&self, probs: u64, v: usize, u: f32, out_tok: u64) -> Result<()> {
        let mut a = KArgs::new();
        a.v(probs).v(v as i32).v(u).v(out_tok);
        self.launch("m5_sample_dense", (1, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    pub fn sample_residual(
        &self,
        p: u64,
        q: u64,
        v: usize,
        u: f32,
        out_tok: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(p).v(q).v(v as i32).v(u).v(out_tok);
        self.launch("m5_sample_residual", (1, 1, 1), (1024, 1, 1), 0, &mut a)
    }

    pub fn memset_zero_async(&self, ptr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind()?;
        let r = unsafe {
            sys::cuMemsetD8Async(ptr as sys::CUdeviceptr, 0, bytes, self.stream)
        };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS,
            "cuMemsetD8Async({bytes} B): {r:?}"
        );
        Ok(())
    }

    pub fn bf16_gemv(
        &self,
        w: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        t: usize,
        ybf: u64,
        mode: i32,
    ) -> Result<()> {
        let arm = if t <= 8 { crate::dispatch_assert::ARM_BF16_SLICE } else { crate::dispatch_assert::ARM_BF16_BINV };
        crate::dispatch_assert::record(crate::dispatch_assert::FMT_BF16, t, arm, 8, "mistral5.bf16_gemv");
        let k8 = k >> 3;
        let nwarps = k8.div_ceil(32).clamp(1, 16);
        let mut a = KArgs::new();
        a.v(w).v(x).v(y).v(n as i32).v(k as i32).v(t as i32).v(ybf).v(mode);
        let kern = if t <= 8 { "m5_bf16_gemv" } else { "m5_bf16_gemv32" };
        self.launch(
            kern,
            (n as u32, 1, 1),
            ((nwarps * 32) as u32, 1, 1),
            0,
            &mut a,
        )
    }

    /// Bit-exact LBF12-packed BF16 decode GEMV (T <= 8).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemv_lbf12(
        &self,
        sm: u64,
        ec: u64,
        eb: u64,
        w: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        t: usize,
        ybf: u64,
        mode: i32,
    ) -> Result<()> {
        crate::dispatch_assert::record(
            crate::dispatch_assert::FMT_BF16, t, crate::dispatch_assert::ARM_BF16_SLICE, 8,
            "mistral5.bf16_gemv_lbf12",
        );
        let k8 = k >> 3;
        let nwarps = k8.div_ceil(32).clamp(1, 16);
        let mut a = KArgs::new();
        a.v(sm).v(ec).v(eb).v(w).v(x).v(y).v(n as i32).v(k as i32).v(t as i32)
            .v(ybf).v(mode);
        self.launch(
            "m5_bf16_gemv_lbf12",
            (n as u32, 1, 1),
            ((nwarps * 32) as u32, 1, 1),
            0,
            &mut a,
        )
    }

    /// Pack BF16 [n][k] weights into bit-exact LBF12 blocks (k % 32 == 0).
    pub fn pack_bf16_lbf12(
        &self,
        src: u64,
        n: usize,
        k: usize,
        sm: u64,
        ec: u64,
        eb: u64,
    ) -> Result<()> {
        let total = (n * (k >> 5)) as u64;
        let grid = total.div_ceil(256).max(1) as u32;
        let mut a = KArgs::new();
        a.v(src).v(n as i32).v(k as i32).v(sm).v(ec).v(eb);
        self.launch("m5_pack_lbf12", (grid, 1, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn mtp_rms_norm(&self, x: u64, w: u64, out: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(x).v(w).v(out).v(t as i32);
        self.launch("m5_mtp_rms_norm", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn mtp_add_rms_norm(&self, res: u64, upd: u64, w: u64, out: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(res).v(upd).v(w).v(out).v(t as i32);
        self.launch("m5_mtp_add_rms_norm", (t as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn mtp_prepare_batch(
        &self, embed: u64, tokens: u64, hidden: u64, ne: u64, nh: u64, out: u64, t: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(embed).v(tokens).v(hidden).v(ne).v(nh).v(out).v(t as i32);
        self.launch("m5_mtp_prepare_batch", (t as u32, 2, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn mtp_prepare_one(
        &self, embed: u64, token: i32, hidden: u64, ne: u64, nh: u64, out: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(embed).v(token).v(hidden).v(ne).v(nh).v(out);
        self.launch("m5_mtp_prepare_one", (1, 2, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn argmax_rows(&self, logits: u64, out: u64, t: usize) -> Result<()> {
        let mut a = KArgs::new();
        a.v(logits).v(out).v(t as i32);
        self.launch("m5_argmax_rows", (t as u32, 1, 1), (256, 1, 1), 0, &mut a)
    }

    /// Fill columns `[from, v)` of each of `rows` f32 rows (row stride `v`)
    /// with `-INFINITY`.
    pub fn fill_neg_inf_rows(&self, y: u64, rows: usize, v: usize, from: usize) -> Result<()> {
        if rows == 0 || from >= v {
            return Ok(());
        }
        let cols = v - from;
        let grid = ((cols + 255) / 256) as u32;
        let mut a = KArgs::new();
        a.v(y).v(rows as i32).v(v as i32).v(from as i32);
        self.launch("m5_fill_neg_inf_rows", (grid, rows as u32, 1), (256, 1, 1), 0, &mut a)
    }

    /// Quantize BF16 `[n, k]` to NVFP4. If `s2_in` is nonzero it points to a
    /// device `[n]` f32 array supplying the per-row global scale (skipping the
    /// kernel's row-amax pass); pass 0 to compute the scale from `src`.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_nvfp4(
        &self, src: u64, codes: u64, scales: u64, s2: u64, n: usize, k: usize, s2_in: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(src).v(codes).v(scales).v(s2).v(n as i32).v(k as i32).v(s2_in);
        self.launch("m5_quant_nvfp4", (n as u32, 1, 1), (32, 1, 1), 0, &mut a)
    }

    pub fn nvfp4_gemv(
        &self,
        w: u64,
        ws: u64,
        s2: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        t: usize,
        out_stride: usize,
        out_off: usize,
        ybf: u64,
        mode: i32,
    ) -> Result<()> {
        let grid = (n.div_ceil(8) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(w).v(ws).v(s2).v(x).v(y).v(n as i32).v(k as i32).v(t as i32)
            .v(out_stride as i32).v(out_off as i32).v(ybf).v(mode);
        let kern = if t <= 8 { "m5_nvfp4_gemv" } else { "m5_nvfp4_gemv32" };
        self.launch(kern, grid, (256, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gemv_r2(
        &self,
        w: u64,
        ws: u64,
        s2: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        t: usize,
    ) -> Result<()> {
        let grid = (n.div_ceil(16) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(w).v(ws).v(s2).v(x).v(y).v(n as i32).v(k as i32).v(t as i32);
        self.launch("m5_nvfp4_gemv_r2", grid, (256, 1, 1), 0, &mut a)
    }

    pub fn bf16_gemv_r2(&self, w: u64, x: u64, y: u64, n: usize, k: usize, t: usize) -> Result<()> {
        let grid = (n.div_ceil(2) as u32, 1, 1);
        let mut a = KArgs::new();
        a.v(w).v(x).v(y).v(n as i32).v(k as i32).v(t as i32);
        self.launch("m5_bf16_gemv_r2", grid, (128, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_bucket(
        &self,
        idx: u64,
        pairs: usize,
        active_e: u64,
        active_start: u64,
        active_cnt: u64,
        flat_pairs: u64,
        meta: u64,
        make_tiles: bool,
        tile_e: u64,
        tile_start: u64,
        tile_cnt: u64,
    ) -> Result<()> {
        let mut a = KArgs::new();
        a.v(idx).v(pairs as i32).v(active_e).v(active_start).v(active_cnt)
            .v(flat_pairs).v(meta).v(make_tiles as i32)
            .v(tile_e).v(tile_start).v(tile_cnt);
        self.launch("m5_moe_bucket", (1, 1, 1), (512, 1, 1), 0, &mut a)
    }

    pub fn moe_up_grouped(
        &self,
        mx4: bool,
        h_lat: u64,
        w1: u64,
        w1_scale: u64,
        w1_s2: u64,
        act: u64,
        active_e: u64,
        starts: u64,
        counts: u64,
        flat_pairs: u64,
        meta: u64,
        max_active: usize,
        inter_local: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        let gx = inter_local.div_ceil(8) as u32;
        let gy = max_active.max(1) as u32;
        if mx4 {
            a.v(h_lat).v(w1).v(w1_scale).v(act).v(active_e).v(starts).v(counts)
                .v(flat_pairs).v(meta).v(inter_local as i32);
            let smem = (8 * 768 * 2) as u32;
            self.launch("m5_moe_up_mx4g", (gx, gy, 1), (256, 1, 1), smem, &mut a)
        } else {
            a.v(h_lat).v(w1).v(w1_scale).v(w1_s2).v(act).v(active_e).v(starts).v(counts)
                .v(flat_pairs).v(meta).v(inter_local as i32);
            self.launch("m5_moe_up_nv4g", (gx, gy, 1), (256, 1, 1), 0, &mut a)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped(
        &self,
        mx4: bool,
        act: u64,
        wts: u64,
        w2: u64,
        w2_scale: u64,
        w2_s2: u64,
        ytmp: u64,
        active_e: u64,
        starts: u64,
        counts: u64,
        flat_pairs: u64,
        meta: u64,
        max_active: usize,
        k_local: usize,
    ) -> Result<()> {
        let mut a = KArgs::new();
        let gy = max_active.max(1) as u32;
        if mx4 {
            a.v(act).v(wts).v(w2).v(w2_scale).v(ytmp).v(active_e).v(starts).v(counts)
                .v(flat_pairs).v(meta).v(k_local as i32);
            let smem = if k_local <= 3072 { (8 * k_local * 2) as u32 } else { 0 };
            self.launch("m5_moe_down_mx4g", (96, gy, 1), (256, 1, 1), smem, &mut a)
        } else {
            a.v(act).v(wts).v(w2).v(w2_scale).v(w2_s2).v(ytmp).v(active_e).v(starts).v(counts)
                .v(flat_pairs).v(meta).v(k_local as i32);
            self.launch("m5_moe_down_nv4g", (96, gy, 1), (256, 1, 1), 0, &mut a)
        }
    }

    pub fn act_quant_mxf8(
        &self,
        x: u64,
        q: u64,
        s: u64,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let groups = rows * (k / 32);
        // One warp covers 8 groups (256 elements); block = 8 warps.
        let blocks = groups.div_ceil(64).max(1) as u32;
        let mut a = KArgs::new();
        a.v(x).v(q).v(s).v(rows as i32).v(k as i32);
        self.launch("m5_act_quant_mxf8", (blocks, 1, 1), (256, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mxf8_gemm_tc(
        &self,
        xq: u64,
        xs: u64,
        w: u64,
        ws: u64,
        out: u64,
        t_total: usize,
        n: usize,
        k: usize,
        out_stride: usize,
        mode: i32,
    ) -> Result<()> {
        let gn = (n / 128) as u32;
        let gt = t_total.div_ceil(128) as u32;
        let mut a = KArgs::new();
        a.v(xq).v(xs).v(w).v(ws).v(out)
            .v(t_total as i32).v(n as i32).v(k as i32)
            .v(out_stride as i32).v(mode);
        // x = token tile so all token tiles for one weight slab are co-scheduled (L2 reuse)
        self.launch("m5_mxf8_gemm_tc", (gt, gn, 1), (512, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tc(
        &self,
        x: u64,
        w: u64,
        out: u64,
        t_total: usize,
        n: usize,
        k: usize,
        out_stride: usize,
        mode: i32,
    ) -> Result<()> {
        let gn = n.div_ceil(128) as u32;
        let gt = t_total.div_ceil(128) as u32;
        let mut a = KArgs::new();
        a.v(x).v(w).v(out).v(t_total as i32).v(n as i32).v(k as i32)
            .v(out_stride as i32).v(mode);
        self.launch("m5_bf16_gemm_tc", (gt, gn, 1), (512, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_up_grouped_tc(
        &self,
        hq: u64,
        hs: u64,
        w1: u64,
        w1_scale: u64,
        act: u64,
        flat_pairs: u64,
        tile_e: u64,
        tile_start: u64,
        tile_cnt: u64,
        n_tiles: usize,
        inter_local: usize,
    ) -> Result<()> {
        let gx = (inter_local / 128) as u32;
        let mut a = KArgs::new();
        a.v(hq).v(hs).v(w1).v(w1_scale).v(act).v(flat_pairs)
            .v(tile_e).v(tile_start).v(tile_cnt).v(n_tiles as i32).v(inter_local as i32);
        self.launch("m5_moe_up_mx4_tc", (gx, n_tiles as u32, 1), (256, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_up_grouped_tc_q(
        &self,
        hq: u64,
        hs: u64,
        w1: u64,
        w1_scale: u64,
        aq: u64,
        as_: u64,
        flat_pairs: u64,
        tile_e: u64,
        tile_start: u64,
        tile_cnt: u64,
        meta: u64,
        max_tiles: usize,
        inter_local: usize,
    ) -> Result<()> {
        let gx = (inter_local / 128) as u32;
        let gy = max_tiles.max(1) as u32;
        let mut a = KArgs::new();
        a.v(hq).v(hs).v(w1).v(w1_scale).v(aq).v(as_).v(flat_pairs)
            .v(tile_e).v(tile_start).v(tile_cnt).v(meta).v(inter_local as i32);
        self.launch("m5_moe_up_mx4_tc_q", (gx, gy, 1), (256, 1, 1), 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped_tc(
        &self,
        aq: u64,
        as_: u64,
        w2: u64,
        w2_scale: u64,
        wts: u64,
        ytmp: u64,
        flat_pairs: u64,
        tile_e: u64,
        tile_start: u64,
        tile_cnt: u64,
        meta: u64,
        max_tiles: usize,
        k_local: usize,
    ) -> Result<()> {
        let gy = max_tiles.max(1) as u32;
        let mut a = KArgs::new();
        a.v(aq).v(as_).v(w2).v(w2_scale).v(wts).v(ytmp).v(flat_pairs)
            .v(tile_e).v(tile_start).v(tile_cnt).v(meta).v(k_local as i32);
        self.launch("m5_moe_down_mx4_tc", (6, gy, 1), (256, 1, 1), 0, &mut a)
    }

    // ---- Pixtral vision tower kernels (head-only) ----

    /// RMSNorm(2048, eps=1e-5) with FP32 weights over `rows` BF16 rows.
    pub fn vis_rms_norm(&self, x: u64, w: u64, out: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(x).v(w).v(out);
        self.launch("m5_vis_rms_norm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut a)
    }

    /// Split packed QKV [N, 3*H*128] into head-major Q/K/V and apply interleaved 2D RoPE.
    pub fn vis_qkv_rope_split(
        &self,
        qkv: u64,
        q: u64,
        k: u64,
        v: u64,
        grid_h: usize,
        grid_w: usize,
        heads: usize,
    ) -> Result<()> {
        let n = grid_h * grid_w;
        if n == 0 || heads == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(qkv).v(q).v(k).v(v).v(grid_h as i32).v(grid_w as i32).v(heads as i32);
        self.launch(
            "m5_vis_qkv_rope_split",
            (n as u32, heads as u32, 1),
            (64, 1, 1),
            0,
            &mut a,
        )
    }

    /// Bidirectional BF16 FlashAttention over `n_patches` patches for `heads` heads.
    pub fn vis_flash_attn(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        n_patches: usize,
        heads: usize,
        first: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 || n_patches == 0 || heads == 0 {
            return Ok(());
        }
        let gx = rows.div_ceil(8) as u32;
        let mut a = KArgs::new();
        a.v(q).v(k).v(v).v(out)
            .v(n_patches as i32)
            .v(heads as i32)
            .v(first as i32)
            .v(rows as i32);
        self.launch("m5_vis_flash_attn", (gx, heads as u32, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn vis_residual_add(&self, residual: u64, x: u64, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let grid = count.div_ceil(256) as u32;
        let mut a = KArgs::new();
        a.v(residual).v(x).v(count as i64);
        self.launch("m5_vis_residual_add", (grid, 1, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn vis_swiglu(&self, gate_up: u64, out: u64, rows: usize, inter: usize) -> Result<()> {
        let tot = rows.saturating_mul(inter);
        if tot == 0 {
            return Ok(());
        }
        let grid = tot.div_ceil(256) as u32;
        let mut a = KArgs::new();
        a.v(gate_up).v(out).v(rows as i32).v(inter as i32);
        self.launch("m5_vis_swiglu", (grid, 1, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn vis_patch_merge_unfold(
        &self,
        inp: u64,
        out: u64,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<()> {
        let toks = (grid_h / 2).saturating_mul(grid_w / 2);
        if toks == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(inp).v(out).v(grid_h as i32).v(grid_w as i32);
        self.launch("m5_vis_patch_merge_unfold", (toks as u32, 1, 1), (256, 1, 1), 0, &mut a)
    }

    pub fn vis_gelu_tanh(&self, x: u64, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let grid = count.div_ceil(256) as u32;
        let mut a = KArgs::new();
        a.v(x).v(count as i64);
        self.launch("m5_vis_gelu_tanh", (grid, 1, 1), (256, 1, 1), 0, &mut a)
    }

    /// Scatter `count` BF16 embedding rows into `X[pos[i]][0..3][3072]`.
    pub fn vis_scatter_embed(&self, embeds: u64, pos: u64, x: u64, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut a = KArgs::new();
        a.v(embeds).v(pos).v(x).v(count as i32);
        self.launch("m5_vis_scatter_embed", (count as u32, 1, 1), (384, 1, 1), 0, &mut a)
    }

    pub fn d2d_copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                dst as sys::CUdeviceptr,
                src as sys::CUdeviceptr,
                bytes,
                self.stream,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync_v2({bytes} B): {r:?}");
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some(pm) = &self.prof {
            let mut p = pm.lock().unwrap();
            unsafe {
                let _ = sys::cuEventDestroy_v2(p.start_ev);
                for e in p.events.drain(..) {
                    let _ = sys::cuEventDestroy_v2(e);
                }
            }
            p.idx = 0;
        }
        unsafe {
            let _ = cudarc::driver::result::ctx::set_current(self.ctx);
            if !self.blas.is_null() {
                let _ = cudarc::cublas::result::destroy_handle(self.blas);
            }
            if !self.stream.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.stream);
            }
        }
    }
}

pub fn context_err(e: impl std::fmt::Debug) -> anyhow::Error {
    anyhow!("cuda error: {e:?}")
}
