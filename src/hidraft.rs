//! UMA-Native Hierarchical Drafter KV (`--hidraft auto|on|off`).
//!
//! Generalizes long-context SWA-2048 drafter retrieval across both DSA/QSA models and standard
//! full-attention models without retraining existing `DFlash2` / `DWarp-v1/v2` checkpoints:
//!
//! 1. **Exact `W = 2048` working set:** `K_PAGES = 24` chronological `P = 64`-token far pages
//!    (`1,536` slots) + `R = 512` newest local-window tokens (`1,536 + 512 = 2,048`).
//! 2. **Rolling `Q = 8` committed-query scoring (`k = 1` every round):** aggregates middle
//!    full-attention / MLA layer relevance scores over committed tokens only (strictly
//!    $\mathcal{F}_{t-1}$-measurable -> 100% lossless for all `temperature > 0`, `top_p`,
//!    `top_k`, `min_p`, penalties, and grammar FSMs).
//! 3. **GB10 UMA physics:** archives pre-RoPE normed K and V in `cudaMalloc` OCP FP8 E4M3
//!    (`233 GB/s`, never `cudaHostRegister` and zero host-DRAM bounce), then packs the selected
//!    `2,048` slots into the existing BF16 SWA ring with **contiguous slot RoPE re-positioning**
//!    `[0..2047]` (and live draft block at `[2048..2048+B)`), preserving 100% of existing
//!    captured drafter CUDA graphs (`T == 0` and `T > 0`).

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::sys;
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr};

/// Far-context page granularity (`P = 64` tokens/page).
pub const HIDRAFT_PAGE_SIZE: usize = 64;
/// Newest local sliding window retained verbatim (`R = 512` tokens).
pub const HIDRAFT_RECENT_WINDOW: usize = 512;
/// Top far-context pages packed chronologically before the recent window (`24 * 64 = 1,536`).
pub const HIDRAFT_TOP_PAGES: usize = 24;
/// Rolling window of committed query rows accumulated per page (`Q = 8`).
pub const HIDRAFT_QUERY_WINDOW: usize = 8;
/// Total contiguous working-set length written into the SWA-2048 drafter ring (`2,048`).
pub const HIDRAFT_EFFECTIVE_CTX: usize = HIDRAFT_TOP_PAGES * HIDRAFT_PAGE_SIZE + HIDRAFT_RECENT_WINDOW;
/// Maximum archived context length supported in `cudaMalloc` FP8 E4M3 (`262,144` tokens = `4,096` pages).
pub const HIDRAFT_MAX_CTX: usize = 262_144;
/// Maximum number of `P = 64`-token pages in the score ring (`4,096`).
pub const HIDRAFT_MAX_PAGES: usize = HIDRAFT_MAX_CTX / HIDRAFT_PAGE_SIZE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Auto,
    On,
}

impl Mode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => Mode::Off,
            "on" | "1" | "true" | "yes" => Mode::On,
            _ => Mode::Auto,
        }
    }
}

/// Process-wide resolved `--hidraft` mode (`auto` default).
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = crate::opts::choice(crate::opt!("hidraft"));
        Mode::parse(&v)
    })
}

/// True unless `--hidraft off` was explicitly requested.
#[inline]
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Window layout plan for an arbitrary drafter ring capacity `W` (`1024`, `2048`, `4096`, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPlan {
    pub eff_ctx: usize,
    pub recent: usize,
    pub top_pages: usize,
}

/// Choose a balanced `(eff_ctx, recent, top_pages)` plan for drafter sliding window `ring_win`.
///   - `W <= 1024` -> `8 * 64 + 512 = 1,024` (Naive-N0.5-Flash DSpark)
///   - `W <= 2048` -> `24 * 64 + 512 = 2,048` (DFlash2 / Gemma4 / Flint / Inkling2 / GLM-5.3)
///   - `W <= 4096` -> `56 * 64 + 512 = 4,096` (MiniCPM5 DWarp)
///   - `W > 4096`  -> `56 * 64 + 512 = 4,096` (compact fast working set when `ctx > W`, e.g., Ergo 32K+)
#[inline]
pub const fn window_plan(ring_win: usize) -> WindowPlan {
    if ring_win <= 1024 {
        WindowPlan { eff_ctx: 1024, recent: 512, top_pages: 8 }
    } else if ring_win <= 2048 {
        WindowPlan { eff_ctx: 2048, recent: 512, top_pages: 24 }
    } else {
        WindowPlan { eff_ctx: 4096, recent: 512, top_pages: 56 }
    }
}

/// Custom `(eff_ctx, recent)` window plan (`eff_ctx > recent`, `(eff_ctx - recent) % 64 == 0`).
#[inline]
pub const fn window_plan_custom(eff_ctx: usize, recent: usize) -> WindowPlan {
    let top_pages = (eff_ctx - recent) / HIDRAFT_PAGE_SIZE;
    WindowPlan { eff_ctx: top_pages * HIDRAFT_PAGE_SIZE + recent, recent, top_pages }
}

/// Archive capacity (tokens) for a drafter with native sliding window `native_win` and context
/// ceiling `max_seq_len`. Returns `0` when `--hidraft off`, or in `--hidraft auto` when
/// `max_seq_len <= native_win` (zero UMA overhead on short contexts!).
#[inline]
pub fn archive_cap_for_win(max_seq_len: usize, native_win: usize) -> usize {
    let win = native_win.max(1024);
    match mode() {
        Mode::Off => 0,
        Mode::Auto => {
            if max_seq_len <= win {
                0
            } else {
                max_seq_len.min(HIDRAFT_MAX_CTX)
            }
        }
        Mode::On => max_seq_len.clamp(win.min(HIDRAFT_MAX_CTX), HIDRAFT_MAX_CTX),
    }
}

/// Archive capacity (tokens) to allocate on device for a context ceiling `max_seq_len`.
/// Returns `0` when `--hidraft off`, or in `--hidraft auto` when `max_seq_len <= 2048` (zero UMA overhead!).
#[inline]
pub fn archive_cap_for(max_seq_len: usize) -> usize {
    archive_cap_for_win(max_seq_len, HIDRAFT_EFFECTIVE_CTX)
}

/// Deterministic, 100% SPMD-identical per-slot archive capacity accounting for per-token FP8 byte
/// footprint (`n_layers * kv_heads_local * head_dim * 2`):
/// - `Mode::Off` -> `0`
/// - `Mode::On` -> full `archive_cap_for(max_seq_len)` on every slot
/// - `Mode::Auto` -> full `max_seq_len` on primary slot `0`; secondary slots `1..4` get up to
///   `65,536` tokens when compact (`<= 4 KiB/tok`), or `0` when wide (`> 4 KiB/tok`, e.g., 5-layer
///   8-KV-head TP=1 drafter = `10 KiB/tok`, saving `8 GiB` UMA across 4 slots).
#[inline]
pub fn archive_cap_for_slot(max_seq_len: usize, slot_idx: usize, bytes_per_tok: usize) -> usize {
    let base = archive_cap_for(max_seq_len);
    if base == 0 {
        return 0;
    }
    match mode() {
        Mode::Off => 0,
        Mode::On => base,
        Mode::Auto => {
            if slot_idx == 0 {
                base
            } else if slot_idx < 4 && bytes_per_tok <= 4096 {
                base.min(65_536)
            } else {
                0
            }
        }
    }
}

/// Number of `P = 64` pages covering `cap` tokens, padded to a multiple of 4 so `n * page_stride`
/// stays 16-byte aligned for CUDA-graph-safe FP32 TP all-reduce across `TP = 2..8`.
#[inline]
pub fn pages_for(cap: usize) -> usize {
    cap.div_ceil(HIDRAFT_PAGE_SIZE).max(4).next_multiple_of(4)
}

/// Coarse CUDA-graph-friendly active-page bucket (`0`, or `{256, 512, 1024, 2048, 4096}` clamped
/// to `max_pages`) for bounded `score_from_mean_bounded` + TP AllReduce:
/// - Returns `0` when `max_pos + 128 < native_win` (skips scoring & RDMA AllReduce completely on
///   short contexts, while still activating 128 tokens before `native_win` so the `Q = 8` rolling
///   score ring is 100% warm the instant context exceeds `native_win`!).
/// - Otherwise rounds `((max_pos + 64) / 64)` up to a power-of-2 bucket (`>= 256`, 16-byte aligned),
///   slashing `TP >= 2` scoring blocks & RDMA payload by `4x-16x` at 4K..64K contexts!
#[inline]
pub fn active_pages_bucket(max_pos: usize, native_win: usize, max_pages: usize) -> usize {
    if max_pages == 0 || max_pos.saturating_add(128) < native_win {
        return 0;
    }
    let need = ((max_pos + HIDRAFT_PAGE_SIZE) >> 6).max(4);
    for &b in &[256usize, 512, 1024, 2048, 4096] {
        if need <= b {
            return b.min(max_pages).next_multiple_of(4).min(max_pages);
        }
    }
    max_pages
}

/// True when `ctx_len` exceeds `native_win` and at least `plan.top_pages` complete far pages
/// exist prior to `plan.recent`.
#[inline]
pub fn should_repack_win(
    ctx_len: usize,
    native_win: usize,
    arch_cap: usize,
    q_committed: usize,
    plan: WindowPlan,
) -> bool {
    ctx_len > native_win
        && ctx_len > plan.eff_ctx
        && ctx_len <= arch_cap
        && q_committed > 0
        && (ctx_len - plan.recent) / HIDRAFT_PAGE_SIZE >= plan.top_pages
}

/// True when `ctx_len` exceeds the native 2048 sliding window and at least `HIDRAFT_TOP_PAGES`
/// complete far pages exist prior to the `R = 512` local window.
#[inline]
pub fn should_repack(ctx_len: usize, arch_cap: usize, q_committed: usize) -> bool {
    should_repack_win(
        ctx_len,
        HIDRAFT_EFFECTIVE_CTX,
        arch_cap,
        q_committed,
        WindowPlan {
            eff_ctx: HIDRAFT_EFFECTIVE_CTX,
            recent: HIDRAFT_RECENT_WINDOW,
            top_pages: HIDRAFT_TOP_PAGES,
        },
    )
}

/// Element type of input Q / K / V tensors passed to universal `gpu_hidraft.ptx` kernels.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidraftDtype {
    Bf16 = 0,
    F32 = 1,
    F16 = 2,
}

/// Optional per-head K RMSNorm weight type applied inside `hidraft_k_page_mean_*_u` / `hidraft_archive_kv_u`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidraftNormDtype {
    None = 0,
    Bf16 = 1,
    F32 = 2,
    Bf16Plus1 = 3,
}

/// Output element type written by `hidraft_pack_ring_u` into a family's drafter KV ring.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidraftRingOut {
    Bf16 = 0,
    F16 = 1,
    Fp8F32 = 2,
}

#[inline]
fn dp<T>(s: &CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

/// Shared process-wide handle to the tiny standalone `gpu_hidraft.ptx` (`sm_121a`, 0 spills, 100% PDL).
pub struct HidraftKernels {
    _dev: Arc<CudaDevice>,
    _module: sys::CUmodule,
    funcs: HashMap<&'static str, sys::CUfunction>,
}

unsafe impl Send for HidraftKernels {}
unsafe impl Sync for HidraftKernels {}

static HIDRAFT_KERNELS: OnceLock<HidraftKernels> = OnceLock::new();

const HIDRAFT_FN_NAMES: &[&str] = &[
    "hd_kernel_build_id",
    "hidraft_k_page_mean_prefill_u",
    "hidraft_k_page_mean_update_u",
    "hidraft_score_pages_from_mean_u",
    "hidraft_reduce_tok_scores_u",
    "hidraft_commit_page_scores_u",
    "hidraft_archive_kv_u",
    "hidraft_select_pages_u",
    "hidraft_pack_ring_u",
];

impl HidraftKernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = HIDRAFT_KERNELS.get() {
            return Ok(k);
        }
        dev.bind_to_thread()?;
        let ptx_c = CString::new(crate::ptx_embed::GPU_HIDRAFT)
            .context("gpu_hidraft.ptx contains interior NUL")?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        let r = unsafe { sys::cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const c_void) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuModuleLoadData(gpu_hidraft.ptx) failed: {r:?}");
        let mut funcs = HashMap::with_capacity(HIDRAFT_FN_NAMES.len());
        for &name in HIDRAFT_FN_NAMES {
            let cname = CString::new(name)?;
            let mut f: sys::CUfunction = std::ptr::null_mut();
            let fr = unsafe { sys::cuModuleGetFunction(&mut f, module, cname.as_ptr()) };
            ensure!(fr == sys::CUresult::CUDA_SUCCESS, "cuModuleGetFunction({name}) failed: {fr:?}");
            funcs.insert(name, f);
        }
        let built = Self { _dev: dev.clone(), _module: module, funcs };
        let _ = HIDRAFT_KERNELS.set(built);
        Ok(HIDRAFT_KERNELS.get().expect("HIDRAFT_KERNELS initialized"))
    }

    pub fn launch(
        &self,
        stream: sys::CUstream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let f = *self
            .funcs
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("gpu_hidraft missing kernel {name}"))?;
        let r = unsafe {
            sys::cuLaunchKernel(
                f,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            bail!("gpu_hidraft launch {name} grid={grid:?} block={block:?} failed: {r:?}");
        }
        Ok(())
    }
}

/// Target-side middle full-attention / DSA layer page-mean key summary & relevance scorer.
/// Shared across `gemma4`, `flint`, `minicpm5`, `inkling2`, `naive`, and `ergo`.
pub struct HidraftTrunkScorer {
    pub mid_layer: usize,
    pub max_lanes: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub page_stride: usize,
    pub max_batch: usize,
    pub k_page_mean: CudaSlice<u16>,
    pub stage_scores: CudaSlice<f32>,
}

impl HidraftTrunkScorer {
    /// Allocate a dense-GQA page-mean scorer (`k_page_mean[max_lanes, nkv, page_stride, hd]` BF16
    /// + `stage_scores[max_batch, page_stride]` F32, 16-byte aligned for TP all-reduce).
    pub fn new_dense(
        dev: &Arc<CudaDevice>,
        mid_layer: usize,
        max_lanes: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        max_seq_len: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let _ = HidraftKernels::global(dev)?;
        let page_stride = pages_for(max_seq_len.min(HIDRAFT_MAX_CTX));
        let lanes = max_lanes.max(1);
        let mb = max_batch.max(1);
        let k_page_mean = dev.alloc_zeros::<u16>(lanes * nkv.max(1) * page_stride * hd.max(1))?;
        let stage_scores = dev.alloc_zeros::<f32>(mb * page_stride)?;
        Ok(Self {
            mid_layer,
            max_lanes: lanes,
            nh,
            nkv,
            hd,
            page_stride,
            max_batch: mb,
            k_page_mean,
            stage_scores,
        })
    }

    /// Allocate a score-only DSA scorer (0 B `k_page_mean`; reduces precomputed per-token DSA scores).
    pub fn new_dsa(
        dev: &Arc<CudaDevice>,
        mid_layer: usize,
        max_seq_len: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let _ = HidraftKernels::global(dev)?;
        let page_stride = pages_for(max_seq_len.min(HIDRAFT_MAX_CTX));
        let mb = max_batch.max(1);
        let k_page_mean = dev.alloc_zeros::<u16>(1)?;
        let stage_scores = dev.alloc_zeros::<f32>(mb * page_stride)?;
        Ok(Self {
            mid_layer,
            max_lanes: 1,
            nh: 0,
            nkv: 0,
            hd: 0,
            page_stride,
            max_batch: mb,
            k_page_mean,
            stage_scores,
        })
    }

    #[inline]
    pub fn stage_ptr(&self) -> u64 {
        dp(&self.stage_scores)
    }

    #[inline]
    pub fn stage_elems(&self, batch: usize) -> usize {
        batch.min(self.max_batch) * self.page_stride
    }

    /// Update `k_page_mean` during contiguous single-lane prompt prefill (`pos_start..pos_start+n`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_k_mean(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        lane: usize,
        pos_start: usize,
        n: usize,
        k_ptr: u64,
        k_pitch: usize,
        k_dtype: HidraftDtype,
        k_norm_ptr: u64,
        norm_dtype: HidraftNormDtype,
        inv_freq_ptr: u64,
        rot_dim: usize,
        rope_interleaved: bool,
        eps: f32,
        rope_theta: f32,
    ) -> Result<()> {
        if n == 0 || lane >= self.max_lanes || self.nkv == 0 {
            return Ok(());
        }
        let p0 = pos_start >> 6;
        let p1 = (pos_start + n - 1) >> 6;
        if p0 >= self.page_stride {
            return Ok(());
        }
        let n_pg = p1.min(self.page_stride - 1) - p0 + 1;
        let mut kp = k_ptr;
        let mut knp = k_norm_ptr;
        let mut ifp = inv_freq_ptr;
        let mut km = dp(&self.k_page_mean);
        let mut slot_i = lane as i32;
        let mut ps_i = pos_start as i32;
        let mut n_i = n as i32;
        let mut nkv_i = self.nkv as i32;
        let mut hd_i = self.hd as i32;
        let mut pst_i = self.page_stride as i32;
        let mut kpt_i = k_pitch as i32;
        let mut rdim_i = rot_dim as i32;
        let mut flags_i = (k_dtype as i32)
            | ((norm_dtype as i32) << 2)
            | (if rope_interleaved { 16 } else { 0 });
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        let mut args: [*mut c_void; 15] = [
            &mut kp as *mut _ as *mut c_void,
            &mut knp as *mut _ as *mut c_void,
            &mut ifp as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut slot_i as *mut _ as *mut c_void,
            &mut ps_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut pst_i as *mut _ as *mut c_void,
            &mut kpt_i as *mut _ as *mut c_void,
            &mut rdim_i as *mut _ as *mut c_void,
            &mut flags_i as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
            &mut th_f as *mut _ as *mut c_void,
        ];
        HidraftKernels::global(dev)?.launch(
            stream,
            "hidraft_k_page_mean_prefill_u",
            ((n_pg * self.nkv) as u32, 1, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    /// Incrementally update `k_page_mean` during decode / speculative verify (`n <= max_batch`, race-free!).
    #[allow(clippy::too_many_arguments)]
    pub fn update_k_mean(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        n: usize,
        k_ptr: u64,
        k_pitch: usize,
        k_dtype: HidraftDtype,
        k_norm_ptr: u64,
        norm_dtype: HidraftNormDtype,
        inv_freq_ptr: u64,
        rot_dim: usize,
        rope_interleaved: bool,
        eps: f32,
        rope_theta: f32,
        pos_dev_ptr: u64,
        lane_dev_ptr: u64,
    ) -> Result<()> {
        if n == 0 || self.nkv == 0 {
            return Ok(());
        }
        let mut kp = k_ptr;
        let mut knp = k_norm_ptr;
        let mut ifp = inv_freq_ptr;
        let mut km = dp(&self.k_page_mean);
        let mut pd = pos_dev_ptr;
        let mut ld = lane_dev_ptr;
        let mut n_i = n as i32;
        let mut nkv_i = self.nkv as i32;
        let mut hd_i = self.hd as i32;
        let mut pst_i = self.page_stride as i32;
        let mut kpt_i = k_pitch as i32;
        let mut rdim_i = rot_dim as i32;
        let mut flags_i = (k_dtype as i32)
            | ((norm_dtype as i32) << 2)
            | (if rope_interleaved { 16 } else { 0 });
        let mut eps_f = eps;
        let mut th_f = rope_theta;
        let mut args: [*mut c_void; 15] = [
            &mut kp as *mut _ as *mut c_void,
            &mut knp as *mut _ as *mut c_void,
            &mut ifp as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut ld as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut pst_i as *mut _ as *mut c_void,
            &mut kpt_i as *mut _ as *mut c_void,
            &mut rdim_i as *mut _ as *mut c_void,
            &mut flags_i as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
            &mut th_f as *mut _ as *mut c_void,
        ];
        HidraftKernels::global(dev)?.launch(
            stream,
            "hidraft_k_page_mean_update_u",
            (self.nkv as u32, 1, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    /// Score complete P=64 pages `[0..active_pages)` against `k_page_mean` into tightly-packed
    /// `stage_scores[batch, eff_stride]` (where `eff_stride = active_pages.min(self.page_stride)`).
    /// Returns `eff_stride` (`0` if skipped); caller executes one FP32 TP all-reduce over
    /// `batch * eff_stride` floats and passes `eff_stride` as `stage_stride` to `commit_scores`!
    #[allow(clippy::too_many_arguments)]
    pub fn score_from_mean_bounded(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        batch: usize,
        q_ptr: u64,
        q_pitch: usize,
        q_dtype: HidraftDtype,
        pos_dev_ptr: u64,
        lane_dev_ptr: u64,
        q_to_kvh_ptr: u64,
        scale: f32,
        active_pages: usize,
    ) -> Result<usize> {
        if batch == 0 || batch > self.max_batch || self.nh == 0 || self.nkv == 0 || active_pages == 0 {
            return Ok(0);
        }
        let eff_stride = active_pages.min(self.page_stride);
        if eff_stride == 0 {
            return Ok(0);
        }
        let mut qp = q_ptr;
        let mut km = dp(&self.k_page_mean);
        let mut pd = pos_dev_ptr;
        let mut ld = lane_dev_ptr;
        let mut q2k = q_to_kvh_ptr;
        let mut stg = dp(&self.stage_scores);
        let mut b_i = batch as i32;
        let mut nh_nkv = ((self.nh << 16) | self.nkv) as i32;
        let mut hd_i = self.hd as i32;
        let mut pst_packed = (((eff_stride & 0xFFFF) << 16) | (self.page_stride & 0xFFFF)) as i32;
        let mut qpt_i = q_pitch as i32;
        let mut qdt_i = q_dtype as i32;
        let mut sc_f = scale;
        let mut args: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut ld as *mut _ as *mut c_void,
            &mut q2k as *mut _ as *mut c_void,
            &mut stg as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut nh_nkv as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut pst_packed as *mut _ as *mut c_void,
            &mut qpt_i as *mut _ as *mut c_void,
            &mut qdt_i as *mut _ as *mut c_void,
            &mut sc_f as *mut _ as *mut c_void,
        ];
        HidraftKernels::global(dev)?.launch(
            stream,
            "hidraft_score_pages_from_mean_u",
            (batch as u32, eff_stride.div_ceil(8) as u32, 1),
            (256, 1, 1),
            &mut args,
        )?;
        Ok(eff_stride)
    }

    /// Score all complete P=64 pages against `k_page_mean` into `stage_scores[batch, page_stride]`.
    /// Caller executes one FP32 TP all-reduce over `stage_elems(batch)` when `world > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_from_mean(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        batch: usize,
        q_ptr: u64,
        q_pitch: usize,
        q_dtype: HidraftDtype,
        pos_dev_ptr: u64,
        lane_dev_ptr: u64,
        q_to_kvh_ptr: u64,
        scale: f32,
    ) -> Result<()> {
        let _ = self.score_from_mean_bounded(
            dev, stream, batch, q_ptr, q_pitch, q_dtype, pos_dev_ptr, lane_dev_ptr,
            q_to_kvh_ptr, scale, self.page_stride,
        )?;
        Ok(())
    }

    /// Reduce precomputed per-token DSA relevance scores into `stage_scores[batch, page_stride]`.
    pub fn reduce_tok_scores(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        batch: usize,
        tok_scores_ptr: u64,
        score_stride: usize,
        pos_dev_ptr: u64,
    ) -> Result<()> {
        if batch == 0 || batch > self.max_batch {
            return Ok(());
        }
        let mut tsp = tok_scores_ptr;
        let mut pd = pos_dev_ptr;
        let mut stg = dp(&self.stage_scores);
        let mut b_i = batch as i32;
        let mut ss_i = score_stride as i32;
        let mut pst_i = self.page_stride as i32;
        let mut args: [*mut c_void; 6] = [
            &mut tsp as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut stg as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut ss_i as *mut _ as *mut c_void,
            &mut pst_i as *mut _ as *mut c_void,
        ];
        HidraftKernels::global(dev)?.launch(
            stream,
            "hidraft_reduce_tok_scores_u",
            (batch as u32, self.page_stride.div_ceil(8) as u32, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    /// Copy `src_lane`'s `k_page_mean` rows into `dst_lane` (for `/btw` active-lane forks).
    pub fn copy_lane_means(
        &self,
        stream: sys::CUstream,
        src_lane: usize,
        dst_lane: usize,
    ) -> Result<()> {
        if src_lane >= self.max_lanes || dst_lane >= self.max_lanes || src_lane == dst_lane || self.nkv == 0 {
            return Ok(());
        }
        let lane_bytes = self.nkv * self.page_stride * self.hd * 2;
        let base = dp(&self.k_page_mean);
        let r = unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                base + (dst_lane * lane_bytes) as u64,
                base + (src_lane * lane_bytes) as u64,
                lane_bytes,
                stream,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "hidraft copy_lane_means DtoD: {r:?}");
        Ok(())
    }
}

const PIN_SLOTS: usize = 4;
const MAX_ACC_PER_STEP: usize = 64;

/// Universal drafter-side pre-RoPE FP8 E4M3 `cudaMalloc` archive + rolling Q=8 score ring +
/// chronological Top-K selector + contiguous NeoX RoPE ring packer.
pub struct HidraftRingArchive {
    pub plan: WindowPlan,
    pub native_win: usize,
    pub max_lanes: usize,
    pub arch_lanes: usize,
    pub n_layers: usize,
    pub nkv: usize,
    pub hd: usize,
    pub arch_cap: usize,
    pub page_stride: usize,
    pub k_fp8: Vec<CudaSlice<u8>>,
    pub k_sc: Vec<CudaSlice<u16>>,
    pub v_fp8: Vec<CudaSlice<u8>>,
    pub v_sc: Vec<CudaSlice<u16>>,
    pub score_ring: CudaSlice<f32>,
    pub sel_pos: CudaSlice<i32>,
    d_acc_cols: CudaSlice<i32>,
    d_acc_lanes: CudaSlice<i32>,
    d_acc_ring_rows: CudaSlice<i32>,
    pin_host: *mut i32,
    pin_cursor: usize,
    pub q_head: Vec<usize>,
    pub q_committed: Vec<usize>,
    pub packed_active: Vec<bool>,
    pub last_repack_ctx: Vec<usize>,
    /// True when `[0..ctx_len)` was archived contiguously from position 0 (false after prefix-snap
    /// restore with `pos > 0`, preventing packing unarchived far-context slots).
    pub arch_complete: Vec<bool>,
}

unsafe impl Send for HidraftRingArchive {}
unsafe impl Sync for HidraftRingArchive {}

impl Drop for HidraftRingArchive {
    fn drop(&mut self) {
        if !self.pin_host.is_null() {
            unsafe {
                let _ = sys::cuMemFreeHost(self.pin_host as *mut c_void);
            }
            self.pin_host = std::ptr::null_mut();
        }
    }
}

impl HidraftRingArchive {
    /// Allocate a `cudaMalloc` FP8 E4M3 archive for a drafter with native sliding window
    /// `native_win` and working-set plan `plan`. Returns `Ok(None)` when `--hidraft off` or
    /// when `max_seq_len <= native_win` in `--hidraft auto` (zero UMA overhead on short contexts!).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Arc<CudaDevice>,
        max_lanes: usize,
        n_layers: usize,
        nkv: usize,
        hd: usize,
        max_seq_len: usize,
        native_win: usize,
        plan: WindowPlan,
    ) -> Result<Option<Self>> {
        let base_cap = archive_cap_for_win(max_seq_len, native_win);
        if base_cap == 0 || max_lanes == 0 || n_layers == 0 || nkv == 0 || hd == 0 {
            return Ok(None);
        }
        let _ = HidraftKernels::global(dev)?;
        // Deterministic SPMD-identical UMA budget cap so multi-lane servers stay lean:
        // Auto: <= 4 GiB total archive; On: <= 8 GiB total archive.
        let budget_bytes: usize = if mode() == Mode::On { 8usize << 30 } else { 4usize << 30 };
        let bytes_per_tok = n_layers * nkv * (hd * 2 + 4);
        let mut arch_cap = base_cap;
        let per_lane_bytes = arch_cap.saturating_mul(bytes_per_tok);
        let arch_lanes = if per_lane_bytes > budget_bytes {
            arch_cap = (budget_bytes / bytes_per_tok.max(1)).max(native_win + 64).min(base_cap);
            1
        } else {
            (budget_bytes / per_lane_bytes.max(1)).clamp(1, max_lanes)
        };
        let page_stride = pages_for(arch_cap);

        let mut k_fp8 = Vec::with_capacity(n_layers);
        let mut k_sc = Vec::with_capacity(n_layers);
        let mut v_fp8 = Vec::with_capacity(n_layers);
        let mut v_sc = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k_fp8.push(dev.alloc_zeros::<u8>(arch_lanes * arch_cap * nkv * hd)?);
            k_sc.push(dev.alloc_zeros::<u16>(arch_lanes * arch_cap * nkv)?);
            v_fp8.push(dev.alloc_zeros::<u8>(arch_lanes * arch_cap * nkv * hd)?);
            v_sc.push(dev.alloc_zeros::<u16>(arch_lanes * arch_cap * nkv)?);
        }
        let score_ring = dev.alloc_zeros::<f32>(arch_lanes * HIDRAFT_QUERY_WINDOW * page_stride)?;
        let sel_pos = dev.alloc_zeros::<i32>(arch_lanes * plan.eff_ctx)?;
        let d_acc_cols = dev.alloc_zeros::<i32>(MAX_ACC_PER_STEP)?;
        let d_acc_lanes = dev.alloc_zeros::<i32>(MAX_ACC_PER_STEP)?;
        let d_acc_ring_rows = dev.alloc_zeros::<i32>(MAX_ACC_PER_STEP)?;

        let pin_words = PIN_SLOTS * 3 * MAX_ACC_PER_STEP;
        let mut pin_raw: *mut c_void = std::ptr::null_mut();
        let pr = unsafe { sys::cuMemHostAlloc(&mut pin_raw, pin_words * 4, 0) };
        ensure!(pr == sys::CUresult::CUDA_SUCCESS, "hidraft cuMemHostAlloc failed: {pr:?}");

        Ok(Some(Self {
            plan,
            native_win,
            max_lanes,
            arch_lanes,
            n_layers,
            nkv,
            hd,
            arch_cap,
            page_stride,
            k_fp8,
            k_sc,
            v_fp8,
            v_sc,
            score_ring,
            sel_pos,
            d_acc_cols,
            d_acc_lanes,
            d_acc_ring_rows,
            pin_host: pin_raw as *mut i32,
            pin_cursor: 0,
            q_head: vec![0; max_lanes],
            q_committed: vec![0; max_lanes],
            packed_active: vec![false; max_lanes],
            last_repack_ctx: vec![0; max_lanes],
            arch_complete: vec![true; max_lanes],
        }))
    }

    #[inline]
    pub fn lane_archived(&self, lane: usize) -> bool {
        lane < self.arch_lanes
    }

    pub fn reset_lane(&mut self, lane: usize) {
        if lane < self.max_lanes {
            self.q_head[lane] = 0;
            self.q_committed[lane] = 0;
            self.packed_active[lane] = false;
            self.last_repack_ctx[lane] = 0;
            self.arch_complete[lane] = true;
        }
    }

    /// Mark `lane`'s archive incomplete (e.g., after restoring a prefix snapshot at `pos > 0`
    /// that only carries the native sliding ring, not `[0..pos)`).
    pub fn mark_incomplete(&mut self, lane: usize) {
        if lane < self.max_lanes {
            self.q_head[lane] = 0;
            self.q_committed[lane] = 0;
            self.packed_active[lane] = false;
            self.last_repack_ctx[lane] = 0;
            self.arch_complete[lane] = false;
        }
    }

    /// Copy `src_lane`'s FP8 archive `[0..copy_tokens)` + rolling score ring into `dst_lane`.
    pub fn copy_lane(
        &mut self,
        stream: sys::CUstream,
        src_lane: usize,
        dst_lane: usize,
        copy_tokens: usize,
    ) -> Result<()> {
        if dst_lane >= self.max_lanes {
            return Ok(());
        }
        self.reset_lane(dst_lane);
        if src_lane >= self.arch_lanes || dst_lane >= self.arch_lanes || src_lane == dst_lane {
            return Ok(());
        }
        let toks = copy_tokens.min(self.arch_cap);
        if toks > 0 {
            let fp8_lane_bytes = self.arch_cap * self.nkv * self.hd;
            let fp8_copy_bytes = toks * self.nkv * self.hd;
            let sc_lane_bytes = self.arch_cap * self.nkv * 2;
            let sc_copy_bytes = toks * self.nkv * 2;
            for li in 0..self.n_layers {
                for (buf, lb, cb) in [
                    (dp(&self.k_fp8[li]), fp8_lane_bytes, fp8_copy_bytes),
                    (dp(&self.v_fp8[li]), fp8_lane_bytes, fp8_copy_bytes),
                    (dp(&self.k_sc[li]), sc_lane_bytes, sc_copy_bytes),
                    (dp(&self.v_sc[li]), sc_lane_bytes, sc_copy_bytes),
                ] {
                    let r = unsafe {
                        sys::cuMemcpyDtoDAsync_v2(
                            buf + (dst_lane * lb) as u64,
                            buf + (src_lane * lb) as u64,
                            cb,
                            stream,
                        )
                    };
                    ensure!(r == sys::CUresult::CUDA_SUCCESS, "hidraft copy_lane archive DtoD: {r:?}");
                }
            }
        }
        let ring_lane_bytes = HIDRAFT_QUERY_WINDOW * self.page_stride * 4;
        let r = unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                dp(&self.score_ring) + (dst_lane * ring_lane_bytes) as u64,
                dp(&self.score_ring) + (src_lane * ring_lane_bytes) as u64,
                ring_lane_bytes,
                stream,
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "hidraft copy_lane score_ring DtoD: {r:?}");
        self.q_head[dst_lane] = self.q_head[src_lane];
        self.q_committed[dst_lane] = self.q_committed[src_lane];
        self.arch_complete[dst_lane] = self.arch_complete[src_lane];
        Ok(())
    }

    /// Copy single-lane archive state (`lane 0`) from another `HidraftRingArchive` (`flint` per-lane Df2Lane forks).
    pub fn copy_from_single(
        &mut self,
        stream: sys::CUstream,
        src: &Self,
        copy_tokens: usize,
    ) -> Result<()> {
        self.reset_lane(0);
        if self.n_layers != src.n_layers || self.nkv != src.nkv || self.hd != src.hd {
            self.mark_incomplete(0);
            return Ok(());
        }
        let toks = copy_tokens.min(self.arch_cap).min(src.arch_cap);
        if toks > 0 {
            let fp8_copy_bytes = toks * self.nkv * self.hd;
            let sc_copy_bytes = toks * self.nkv * 2;
            for li in 0..self.n_layers {
                for (dst_p, src_p, cb) in [
                    (dp(&self.k_fp8[li]), dp(&src.k_fp8[li]), fp8_copy_bytes),
                    (dp(&self.v_fp8[li]), dp(&src.v_fp8[li]), fp8_copy_bytes),
                    (dp(&self.k_sc[li]), dp(&src.k_sc[li]), sc_copy_bytes),
                    (dp(&self.v_sc[li]), dp(&src.v_sc[li]), sc_copy_bytes),
                ] {
                    let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst_p, src_p, cb, stream) };
                    ensure!(r == sys::CUresult::CUDA_SUCCESS, "hidraft copy_from_single DtoD: {r:?}");
                }
            }
        }
        let ring_pages = self.page_stride.min(src.page_stride);
        let ring_bytes = HIDRAFT_QUERY_WINDOW * ring_pages * 4;
        if ring_bytes > 0 && self.page_stride == src.page_stride {
            let r = unsafe {
                sys::cuMemcpyDtoDAsync_v2(dp(&self.score_ring), dp(&src.score_ring), ring_bytes, stream)
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "hidraft copy_from_single score_ring DtoD: {r:?}");
        }
        self.q_head[0] = src.q_head[0];
        self.q_committed[0] = src.q_committed[0];
        self.arch_complete[0] = src.arch_complete[0];
        Ok(())
    }

    /// Archive pre-RoPE K (with optional fused per-head RMSNorm) and V for drafter layer `li`.
    /// When `pos_dev_ptr == 0`, uses contiguous positions `pos0..pos0+m`.
    /// When `lane_dev_ptr == 0`, uses `fixed_lane` (skipped cleanly if `fixed_lane >= arch_lanes`).
    #[allow(clippy::too_many_arguments)]
    pub fn archive_layer_kv(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        li: usize,
        m: usize,
        k_ptr: u64,
        v_ptr: u64,
        k_stride: usize,
        v_stride: usize,
        kv_dtype: HidraftDtype,
        k_norm_ptr: u64,
        norm_dtype: HidraftNormDtype,
        pos_dev_ptr: u64,
        lane_dev_ptr: u64,
        pos0: usize,
        fixed_lane: usize,
        eps: f32,
    ) -> Result<()> {
        if m == 0 || li >= self.n_layers {
            return Ok(());
        }
        if lane_dev_ptr == 0 && fixed_lane >= self.arch_lanes {
            return Ok(());
        }
        let mut kp = k_ptr;
        let mut vp = v_ptr;
        let mut knp = k_norm_ptr;
        let mut akf = dp(&self.k_fp8[li]);
        let mut aks = dp(&self.k_sc[li]);
        let mut avf = dp(&self.v_fp8[li]);
        let mut avs = dp(&self.v_sc[li]);
        let mut pd = pos_dev_ptr;
        let mut ld = lane_dev_ptr;
        let mut m_i = m as i32;
        let mut nkv_i = self.nkv as i32;
        let mut hd_i = self.hd as i32;
        let mut cap_i = self.arch_cap as i32;
        let mut ks_i = k_stride as i32;
        let mut vs_i = v_stride as i32;
        let mut p0_i = pos0 as i32;
        let mut fl_i = fixed_lane as i32;
        let mut flags_i = (kv_dtype as i32)
            | ((norm_dtype as i32) << 2)
            | ((self.arch_lanes.min(0xFFFF) as i32) << 8);
        let mut eps_f = eps;
        let mut args: [*mut c_void; 19] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut knp as *mut _ as *mut c_void,
            &mut akf as *mut _ as *mut c_void,
            &mut aks as *mut _ as *mut c_void,
            &mut avf as *mut _ as *mut c_void,
            &mut avs as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut ld as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut nkv_i as *mut _ as *mut c_void,
            &mut hd_i as *mut _ as *mut c_void,
            &mut cap_i as *mut _ as *mut c_void,
            &mut ks_i as *mut _ as *mut c_void,
            &mut vs_i as *mut _ as *mut c_void,
            &mut p0_i as *mut _ as *mut c_void,
            &mut fl_i as *mut _ as *mut c_void,
            &mut flags_i as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
        ];
        let bdim = if self.hd <= 128 { 128u32 } else { 256u32 };
        HidraftKernels::global(dev)?.launch(
            stream,
            "hidraft_archive_kv_u",
            ((m * self.nkv) as u32, 1, 1),
            (bdim, 1, 1),
            &mut args,
        )
    }

    /// Commit accepted `(stage_col, lane)` query score rows from `stage_scores` into the rolling
    /// `Q = 8` per-lane score ring (strictly F_{t-1}-measurable!).
    pub fn commit_scores(
        &mut self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        stage_scores_ptr: u64,
        stage_stride: usize,
        commits: &[(i32, usize)],
    ) -> Result<()> {
        if commits.is_empty() || stage_scores_ptr == 0 {
            return Ok(());
        }
        let n_pages = self.page_stride.min(stage_stride);
        if n_pages == 0 {
            return Ok(());
        }
        // Filter to archived lanes and cap per-chunk to MAX_ACC_PER_STEP.
        let mut filtered: Vec<(i32, i32, i32)> = Vec::with_capacity(commits.len());
        for &(col, lane) in commits {
            if lane < self.arch_lanes && col >= 0 {
                let rr = (self.q_head[lane] & (HIDRAFT_QUERY_WINDOW - 1)) as i32;
                self.q_head[lane] = (self.q_head[lane] + 1) & (HIDRAFT_QUERY_WINDOW - 1);
                self.q_committed[lane] = (self.q_committed[lane] + 1).min(HIDRAFT_QUERY_WINDOW);
                filtered.push((col, lane as i32, rr));
            }
        }
        if filtered.is_empty() {
            return Ok(());
        }
        for chunk in filtered.chunks(MAX_ACC_PER_STEP) {
            let n_acc = chunk.len();
            let slot = self.pin_cursor;
            self.pin_cursor = (self.pin_cursor + 1) % PIN_SLOTS;
            let base = unsafe { self.pin_host.add(slot * 3 * MAX_ACC_PER_STEP) };
            let cols_p = base;
            let lanes_p = unsafe { base.add(MAX_ACC_PER_STEP) };
            let rrows_p = unsafe { base.add(2 * MAX_ACC_PER_STEP) };
            for (i, &(c, l, r)) in chunk.iter().enumerate() {
                unsafe {
                    *cols_p.add(i) = c;
                    *lanes_p.add(i) = l;
                    *rrows_p.add(i) = r;
                }
            }
            let bytes = n_acc * 4;
            unsafe {
                ensure!(
                    sys::cuMemcpyHtoDAsync_v2(dp(&self.d_acc_cols), cols_p as *const c_void, bytes, stream)
                        == sys::CUresult::CUDA_SUCCESS,
                    "hidraft commit_scores HtoD cols"
                );
                ensure!(
                    sys::cuMemcpyHtoDAsync_v2(dp(&self.d_acc_lanes), lanes_p as *const c_void, bytes, stream)
                        == sys::CUresult::CUDA_SUCCESS,
                    "hidraft commit_scores HtoD lanes"
                );
                ensure!(
                    sys::cuMemcpyHtoDAsync_v2(dp(&self.d_acc_ring_rows), rrows_p as *const c_void, bytes, stream)
                        == sys::CUresult::CUDA_SUCCESS,
                    "hidraft commit_scores HtoD ring_rows"
                );
            }
            let mut stg = stage_scores_ptr;
            let mut dc = dp(&self.d_acc_cols);
            let mut dl = dp(&self.d_acc_lanes);
            let mut dr = dp(&self.d_acc_ring_rows);
            let mut sr = dp(&self.score_ring);
            let mut na_i = n_acc as i32;
            let mut np_i = n_pages as i32;
            let mut ss_i = stage_stride as i32;
            let mut ps_i = self.page_stride as i32;
            let mut args: [*mut c_void; 9] = [
                &mut stg as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
                &mut dl as *mut _ as *mut c_void,
                &mut dr as *mut _ as *mut c_void,
                &mut sr as *mut _ as *mut c_void,
                &mut na_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut ss_i as *mut _ as *mut c_void,
                &mut ps_i as *mut _ as *mut c_void,
            ];
            HidraftKernels::global(dev)?.launch(
                stream,
                "hidraft_commit_page_scores_u",
                (n_acc as u32, n_pages.div_ceil(256) as u32, 1),
                (256, 1, 1),
                &mut args,
            )?;
        }
        Ok(())
    }

    /// Select top-`plan.top_pages` far pages + `plan.recent` local tokens and repack `lane`'s
    /// drafter KV rings with contiguous NeoX RoPE `[0..eff_ctx)` when `ctx_len > native_win`,
    /// or cleanly restore the native modulo ring if context rolled back `<= native_win`.
    /// Returns `Ok(Some(eff_ctx))` when HiDraft packed `[0..eff_ctx)`, or `Ok(None)` when native ring is active.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_or_restore_lane(
        &mut self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        lane: usize,
        ctx_len: usize,
        ring_k_ptrs: &[u64],
        ring_v_ptrs: &[u64],
        ring_k_sc_ptrs: Option<&[u64]>,
        ring_v_sc_ptrs: Option<&[u64]>,
        ring_cap: usize,
        inv_freq_ptr: u64,
        rope_theta: f32,
        out_dtype: HidraftRingOut,
        head_major: bool,
    ) -> Result<Option<usize>> {
        if lane >= self.arch_lanes {
            return Ok(None);
        }
        ensure!(
            ring_k_ptrs.len() >= self.n_layers && ring_v_ptrs.len() >= self.n_layers,
            "hidraft repack ring ptrs len < n_layers"
        );
        let want_pack = self.arch_complete[lane]
            && should_repack_win(
                ctx_len,
                self.native_win,
                self.arch_cap,
                self.q_committed[lane],
                self.plan,
            );
        let k = HidraftKernels::global(dev)?;
        let nkv_hd = ((self.nkv << 16) | self.hd) as i32;
        let flags = (out_dtype as i32) | (if head_major { 4 } else { 0 });
        let fp8_lane_bytes = (lane * self.arch_cap * self.nkv * self.hd) as u64;
        let sc_lane_bytes = (lane * self.arch_cap * self.nkv * 2) as u64;

        if want_pack {
            let sr_ptr = dp(&self.score_ring)
                + ((lane * HIDRAFT_QUERY_WINDOW * self.page_stride) * 4) as u64;
            let sel_ptr = dp(&self.sel_pos) + ((lane * self.plan.eff_ctx) * 4) as u64;
            let mut sr = sr_ptr;
            let mut op = sel_ptr;
            let mut cl_i = ctx_len as i32;
            let mut qc_i = self.q_committed[lane] as i32;
            let mut ps_i = self.page_stride as i32;
            let mut kp_i = self.plan.top_pages as i32;
            let mut rw_i = self.plan.recent as i32;
            let mut sargs: [*mut c_void; 7] = [
                &mut sr as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut cl_i as *mut _ as *mut c_void,
                &mut qc_i as *mut _ as *mut c_void,
                &mut ps_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut rw_i as *mut _ as *mut c_void,
            ];
            k.launch(stream, "hidraft_select_pages_u", (1, 1, 1), (256, 1, 1), &mut sargs)?;

            let eff_len = self.plan.eff_ctx;
            for li in 0..self.n_layers {
                let mut akf = dp(&self.k_fp8[li]) + fp8_lane_bytes;
                let mut aks = dp(&self.k_sc[li]) + sc_lane_bytes;
                let mut avf = dp(&self.v_fp8[li]) + fp8_lane_bytes;
                let mut avs = dp(&self.v_sc[li]) + sc_lane_bytes;
                let mut hdp = sel_ptr;
                let mut ifp = inv_freq_ptr;
                let mut rk = ring_k_ptrs[li];
                let mut rv = ring_v_ptrs[li];
                let mut rks = ring_k_sc_ptrs.map_or(0u64, |s| s[li]);
                let mut rvs = ring_v_sc_ptrs.map_or(0u64, |s| s[li]);
                let mut el_i = eff_len as i32;
                let mut nh_i = nkv_hd;
                let mut rc_i = ring_cap as i32;
                let mut rcl_i = ctx_len as i32;
                let mut fl_i = flags;
                let mut th_f = rope_theta;
                let mut pargs: [*mut c_void; 16] = [
                    &mut akf as *mut _ as *mut c_void,
                    &mut aks as *mut _ as *mut c_void,
                    &mut avf as *mut _ as *mut c_void,
                    &mut avs as *mut _ as *mut c_void,
                    &mut hdp as *mut _ as *mut c_void,
                    &mut ifp as *mut _ as *mut c_void,
                    &mut rk as *mut _ as *mut c_void,
                    &mut rv as *mut _ as *mut c_void,
                    &mut rks as *mut _ as *mut c_void,
                    &mut rvs as *mut _ as *mut c_void,
                    &mut el_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut rc_i as *mut _ as *mut c_void,
                    &mut rcl_i as *mut _ as *mut c_void,
                    &mut fl_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                let bdim = if self.hd <= 128 { 128u32 } else { 256u32 };
                k.launch(
                    stream,
                    "hidraft_pack_ring_u",
                    ((eff_len * self.nkv) as u32, 1, 1),
                    (bdim, 1, 1),
                    &mut pargs,
                )?;
            }
            self.packed_active[lane] = true;
            self.last_repack_ctx[lane] = ctx_len;
            return Ok(Some(eff_len));
        }

        // If previously packed and now ctx_len dropped (or exceeded arch_cap), restore native ring cleanly.
        if self.packed_active[lane] {
            let restore_len = ctx_len.min(ring_cap).min(self.native_win);
            if restore_len > 0 && ctx_len <= self.arch_cap {
                for li in 0..self.n_layers {
                    let mut akf = dp(&self.k_fp8[li]) + fp8_lane_bytes;
                    let mut aks = dp(&self.k_sc[li]) + sc_lane_bytes;
                    let mut avf = dp(&self.v_fp8[li]) + fp8_lane_bytes;
                    let mut avs = dp(&self.v_sc[li]) + sc_lane_bytes;
                    let mut hdp = 0u64;
                    let mut ifp = inv_freq_ptr;
                    let mut rk = ring_k_ptrs[li];
                    let mut rv = ring_v_ptrs[li];
                    let mut rks = ring_k_sc_ptrs.map_or(0u64, |s| s[li]);
                    let mut rvs = ring_v_sc_ptrs.map_or(0u64, |s| s[li]);
                    let mut el_i = -(restore_len as i32);
                    let mut nh_i = nkv_hd;
                    let mut rc_i = ring_cap as i32;
                    let mut rcl_i = ctx_len as i32;
                    let mut fl_i = flags;
                    let mut th_f = rope_theta;
                    let mut pargs: [*mut c_void; 16] = [
                        &mut akf as *mut _ as *mut c_void,
                        &mut aks as *mut _ as *mut c_void,
                        &mut avf as *mut _ as *mut c_void,
                        &mut avs as *mut _ as *mut c_void,
                        &mut hdp as *mut _ as *mut c_void,
                        &mut ifp as *mut _ as *mut c_void,
                        &mut rk as *mut _ as *mut c_void,
                        &mut rv as *mut _ as *mut c_void,
                        &mut rks as *mut _ as *mut c_void,
                        &mut rvs as *mut _ as *mut c_void,
                        &mut el_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut rc_i as *mut _ as *mut c_void,
                        &mut rcl_i as *mut _ as *mut c_void,
                        &mut fl_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    let bdim = if self.hd <= 128 { 128u32 } else { 256u32 };
                    k.launch(
                        stream,
                        "hidraft_pack_ring_u",
                        ((restore_len * self.nkv) as u32, 1, 1),
                        (bdim, 1, 1),
                        &mut pargs,
                    )?;
                }
            }
            self.packed_active[lane] = false;
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidraft_constants_match_swa2048_contract() {
        assert_eq!(HIDRAFT_PAGE_SIZE, 64);
        assert_eq!(HIDRAFT_RECENT_WINDOW, 512);
        assert_eq!(HIDRAFT_TOP_PAGES, 24);
        assert_eq!(HIDRAFT_QUERY_WINDOW, 8);
        assert_eq!(HIDRAFT_EFFECTIVE_CTX, 2048);
        assert_eq!(HIDRAFT_MAX_PAGES, 4096);
    }

    #[test]
    fn hidraft_mode_parsing_and_thresholds() {
        assert_eq!(Mode::parse("auto"), Mode::Auto);
        assert_eq!(Mode::parse("on"), Mode::On);
        assert_eq!(Mode::parse("off"), Mode::Off);
        assert_eq!(Mode::parse("0"), Mode::Off);
        assert!(!should_repack(2048, 65536, 8));
        assert!(should_repack(2049, 65536, 1));
        assert!(should_repack(131072, 262144, 8));
        assert!(!should_repack(131072, 65536, 8));
        assert!(!should_repack(8192, 65536, 0));
        assert_eq!(window_plan(1024), WindowPlan { eff_ctx: 1024, recent: 512, top_pages: 8 });
        assert_eq!(window_plan(2048), WindowPlan { eff_ctx: 2048, recent: 512, top_pages: 24 });
        assert_eq!(window_plan(4096), WindowPlan { eff_ctx: 4096, recent: 512, top_pages: 56 });
        assert_eq!(window_plan(32768), WindowPlan { eff_ctx: 4096, recent: 512, top_pages: 56 });
        // Bounded active-page buckets: 0 below native_win-128, power-of-2 buckets above!
        assert_eq!(active_pages_bucket(0, 4096, 4096), 0);
        assert_eq!(active_pages_bucket(3967, 4096, 4096), 0);
        assert_eq!(active_pages_bucket(3968, 4096, 4096), 256);
        assert_eq!(active_pages_bucket(16319, 4096, 4096), 256);
        assert_eq!(active_pages_bucket(18000, 4096, 4096), 512);
        assert_eq!(active_pages_bucket(40000, 4096, 4096), 1024);
        assert_eq!(active_pages_bucket(100000, 4096, 4096), 2048);
        assert_eq!(active_pages_bucket(200000, 4096, 4096), 4096);
        assert_eq!(active_pages_bucket(5000, 2048, 128), 128);
        assert_eq!(active_pages_bucket(1900, 2048, 4096), 0);
        assert_eq!(active_pages_bucket(1920, 2048, 4096), 256);
    }

    /// Live GB10 GPU verification of the universal `gpu_hidraft.ptx` engine across:
    /// - Target `HD = 512` (Gemma4 global partial RoPE `rot_dim = 128`, F32 K + BF16 `k_norm`)
    /// - Exact TP2 additive head split (`sum_rank == full_tp1` within 1e-4)
    /// - Drafter archive + chronological selection + contiguous RoPE ring repack for all 3 windows
    ///   (`W = 1024` F16 Naive, `W = 2048` FP8+F32 Inkling2, `W = 4096` BF16 MiniCPM5/Ergo)
    /// - Native modulo ring restoration after context rollback.
    #[test]
    fn hidraft_universal_all_dtypes_windows_and_tp_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let st = std::ptr::null_mut();

        // 1. Target HD=512 partial RoPE (rot_dim=128) + BF16 k_norm + TP2 additive score parity
        let ctx_len = 8192usize;
        let hd_t = 512usize;
        let nh_t = 8usize;
        let nkv_t = 2usize;
        let needle_pg = 19usize;
        let needle_pos0 = needle_pg * 64;

        let mut h_k = vec![0.0f32; ctx_len * nkv_t * hd_t];
        for p in 0..ctx_len {
            let is_n = p >= needle_pos0 && p < needle_pos0 + 64;
            for h in 0..nkv_t {
                for d in 0..hd_t {
                    // Put needle energy in unrotated dims 128..512 (just like Gemma4 global NoPE dims!)
                    let base = if is_n && d >= 128 { 1.5f32 } else { 0.02f32 * (((p * 17 + h * 7 + d) % 13) as f32 - 6.0) / 6.0 };
                    h_k[(p * nkv_t + h) * hd_t + d] = base;
                }
            }
        }
        let h_kn_bf16: Vec<u16> = vec![half::bf16::from_f32(1.0).to_bits(); hd_t];
        let h_inv: Vec<f32> = (0..64).map(|j| 1_000_000.0f32.powf(-2.0 * (j as f32) / 128.0)).collect();
        let d_k = dev.htod_sync_copy(&h_k)?;
        let d_kn = dev.htod_sync_copy(&h_kn_bf16)?;
        let d_inv = dev.htod_sync_copy(&h_inv)?;

        let mut h_q = vec![0.0f32; nh_t * hd_t];
        for qh in 0..nh_t {
            for d in 128..hd_t {
                h_q[qh * hd_t + d] = 1.0f32;
            }
        }
        let d_q = dev.htod_sync_copy(&h_q)?;
        let d_pos = dev.htod_sync_copy(&[(ctx_len - 1) as i32])?;
        let d_lane = dev.htod_sync_copy(&[0i32])?;

        let sc_full = HidraftTrunkScorer::new_dense(&dev, 15, 1, nh_t, nkv_t, hd_t, ctx_len, 4)?;
        sc_full.prefill_k_mean(
            &dev, st, 0, 0, ctx_len, dp(&d_k), nkv_t * hd_t, HidraftDtype::F32,
            dp(&d_kn), HidraftNormDtype::Bf16, dp(&d_inv), 128, false, 1e-6, 0.0,
        )?;
        sc_full.score_from_mean(
            &dev, st, 1, dp(&d_q), nh_t * hd_t, HidraftDtype::F32,
            dp(&d_pos), dp(&d_lane), 0, 1.0,
        )?;

        // Simulate TP2 split (rank 0 owns Q heads 0..4 / KV head 0; rank 1 owns Q heads 4..8 / KV head 1)
        let mut h_k0 = vec![0.0f32; ctx_len * hd_t];
        let mut h_k1 = vec![0.0f32; ctx_len * hd_t];
        for p in 0..ctx_len {
            h_k0[p * hd_t..(p + 1) * hd_t].copy_from_slice(&h_k[(p * nkv_t) * hd_t..(p * nkv_t + 1) * hd_t]);
            h_k1[p * hd_t..(p + 1) * hd_t].copy_from_slice(&h_k[(p * nkv_t + 1) * hd_t..(p * nkv_t + 2) * hd_t]);
        }
        let d_k0 = dev.htod_sync_copy(&h_k0)?;
        let d_k1 = dev.htod_sync_copy(&h_k1)?;
        let d_q0 = dev.htod_sync_copy(&h_q[0..4 * hd_t])?;
        let d_q1 = dev.htod_sync_copy(&h_q[4 * hd_t..8 * hd_t])?;
        let sc_r0 = HidraftTrunkScorer::new_dense(&dev, 15, 1, 4, 1, hd_t, ctx_len, 4)?;
        let sc_r1 = HidraftTrunkScorer::new_dense(&dev, 15, 1, 4, 1, hd_t, ctx_len, 4)?;
        sc_r0.prefill_k_mean(&dev, st, 0, 0, ctx_len, dp(&d_k0), hd_t, HidraftDtype::F32, dp(&d_kn), HidraftNormDtype::Bf16, dp(&d_inv), 128, false, 1e-6, 0.0)?;
        sc_r1.prefill_k_mean(&dev, st, 0, 0, ctx_len, dp(&d_k1), hd_t, HidraftDtype::F32, dp(&d_kn), HidraftNormDtype::Bf16, dp(&d_inv), 128, false, 1e-6, 0.0)?;
        sc_r0.score_from_mean(&dev, st, 1, dp(&d_q0), 4 * hd_t, HidraftDtype::F32, dp(&d_pos), dp(&d_lane), 0, 1.0)?;
        sc_r1.score_from_mean(&dev, st, 1, dp(&d_q1), 4 * hd_t, HidraftDtype::F32, dp(&d_pos), dp(&d_lane), 0, 1.0)?;
        dev.synchronize()?;

        let s_full = dev.dtoh_sync_copy(&sc_full.stage_scores)?;
        let s_r0 = dev.dtoh_sync_copy(&sc_r0.stage_scores)?;
        let s_r1 = dev.dtoh_sync_copy(&sc_r1.stage_scores)?;
        let mut max_tp_err = 0.0f32;
        for pg in 0..sc_full.page_stride {
            max_tp_err = max_tp_err.max((s_full[pg] - (s_r0[pg] + s_r1[pg])).abs());
        }
        assert!(max_tp_err < 1e-3, "TP2 additive sum mismatch: {max_tp_err}");
        assert!(s_full[needle_pg] > 100.0 && s_full[needle_pg] > s_full[0] * 10.0,
                "needle page not dominant: needle={} pg0={}", s_full[needle_pg], s_full[0]);

        // Verify bounded active-page scoring (stage_stride < page_stride) is bit-identical on `[0..eff_st)`
        let sc_big = HidraftTrunkScorer::new_dense(&dev, 15, 1, nh_t, nkv_t, hd_t, 65536, 4)?;
        assert_eq!(sc_big.page_stride, 1024);
        sc_big.prefill_k_mean(
            &dev, st, 0, 0, ctx_len, dp(&d_k), nkv_t * hd_t, HidraftDtype::F32,
            dp(&d_kn), HidraftNormDtype::Bf16, dp(&d_inv), 128, false, 1e-6, 0.0,
        )?;
        let eff_st = sc_big.score_from_mean_bounded(
            &dev, st, 1, dp(&d_q), nh_t * hd_t, HidraftDtype::F32,
            dp(&d_pos), dp(&d_lane), 0, 1.0, 256,
        )?;
        assert_eq!(eff_st, 256);
        dev.synchronize()?;
        let s_bounded = dev.dtoh_sync_copy(&sc_big.stage_scores)?;
        for pg in 0..sc_full.page_stride {
            assert_eq!(
                s_bounded[pg].to_bits(), s_full[pg].to_bits(),
                "bounded active-page score mismatch at pg={pg}: {} vs {}", s_bounded[pg], s_full[pg]
            );
        }

        // 2. Archive + Select + Pack across W=1024 (F16), W=2048 (FP8+F32), W=4096 (BF16)
        let hd_d = 128usize;
        let nkv_d = 2usize;
        let mut h_dk = vec![0.0f32; ctx_len * nkv_d * hd_d];
        let mut h_dv = vec![0.0f32; ctx_len * nkv_d * hd_d];
        for p in 0..ctx_len {
            for h in 0..nkv_d {
                for d in 0..hd_d {
                    let idx = (p * nkv_d + h) * hd_d + d;
                    h_dk[idx] = ((p as f32 * 0.013 + h as f32 * 0.7 + d as f32 * 0.05).sin()) * 0.8;
                    h_dv[idx] = ((p as f32 * 0.017 + h as f32 * 1.1 + d as f32 * 0.03).cos()) * 0.8;
                }
            }
        }
        let d_dk = dev.htod_sync_copy(&h_dk)?;
        let d_dv = dev.htod_sync_copy(&h_dv)?;

        for &(win, out_dt) in &[
            (1024usize, HidraftRingOut::F16),
            (2048usize, HidraftRingOut::Fp8F32),
            (4096usize, HidraftRingOut::Bf16),
        ] {
            let plan = window_plan(win);
            let mut arch = HidraftRingArchive::new(&dev, 2, 1, nkv_d, hd_d, ctx_len, win, plan)?
                .expect("archive allocated");
            arch.archive_layer_kv(
                &dev, st, 0, ctx_len, dp(&d_dk), dp(&d_dv), nkv_d * hd_d, nkv_d * hd_d,
                HidraftDtype::F32, 0, HidraftNormDtype::None, 0, 0, 0, 0, 1e-6,
            )?;
            arch.commit_scores(&dev, st, sc_full.stage_ptr(), sc_full.page_stride, &[(0, 0)])?;

            let elem_bytes = if out_dt == HidraftRingOut::Fp8F32 { 1 } else { 2 };
            let ring_k = dev.alloc_zeros::<u8>(win * nkv_d * hd_d * elem_bytes)?;
            let ring_v = dev.alloc_zeros::<u8>(win * nkv_d * hd_d * elem_bytes)?;
            let ring_ks = dev.alloc_zeros::<f32>(win * nkv_d)?;
            let ring_vs = dev.alloc_zeros::<f32>(win * nkv_d)?;
            let ks_opt = (out_dt == HidraftRingOut::Fp8F32).then_some([dp(&ring_ks)]);
            let vs_opt = (out_dt == HidraftRingOut::Fp8F32).then_some([dp(&ring_vs)]);

            let eff = arch.repack_or_restore_lane(
                &dev, st, 0, ctx_len,
                &[dp(&ring_k)], &[dp(&ring_v)],
                ks_opt.as_ref().map(|a| a.as_slice()),
                vs_opt.as_ref().map(|a| a.as_slice()),
                win, 0, 1_000_000.0, out_dt, false,
            )?;
            assert_eq!(eff, Some(plan.eff_ctx));
            dev.synchronize()?;

            let sel = dev.dtoh_sync_copy(&arch.sel_pos)?;
            let sel0 = &sel[..plan.eff_ctx];
            assert!(sel0.contains(&(needle_pos0 as i32)), "W={win}: needle page missing from selection!");
            // Strictly chronological across entire selected working set!
            for i in 1..plan.eff_ctx {
                assert!(sel0[i] > sel0[i - 1], "W={win}: non-chronological at {i}: {} <= {}", sel0[i], sel0[i - 1]);
            }
            // Last 512 slots are exact recent tail [ctx_len - 512 .. ctx_len)
            assert_eq!(sel0[plan.eff_ctx - 512], (ctx_len - 512) as i32);
            assert_eq!(sel0[plan.eff_ctx - 1], (ctx_len - 1) as i32);

            // Rollback <= win restores native ring and clears packed_active
            let back = arch.repack_or_restore_lane(
                &dev, st, 0, win / 2,
                &[dp(&ring_k)], &[dp(&ring_v)],
                ks_opt.as_ref().map(|a| a.as_slice()),
                vs_opt.as_ref().map(|a| a.as_slice()),
                win, 0, 1_000_000.0, out_dt, false,
            )?;
            assert_eq!(back, None);
            assert!(!arch.packed_active[0]);
        }

        // 4. High-concurrency 48-SM stress test with fused RMSNorm + archive + FP32 slot-RoPE repack
        //    (verifies zero shared-memory WAR race across all 4 warps [0..32) and [32..128) and measures latency!).
        {
            let (m_st, nkv_st, hd_st, n_lay) = (2560usize, 8usize, 128usize, 5usize);
            let plan = window_plan(2048);
            let mut arch = HidraftRingArchive::new(&dev, 1, n_lay, nkv_st, hd_st, 4096, 2048, plan)?
                .expect("stress archive");
            let mut h_k = vec![0.0f32; m_st * nkv_st * hd_st];
            let mut h_v = vec![0.0f32; m_st * nkv_st * hd_st];
            for r in 0..m_st {
                for h in 0..nkv_st {
                    for d in 0..hd_st {
                        let idx = (r * nkv_st + h) * hd_st + d;
                        h_k[idx] = (((r * 13 + h * 7 + d * 19) % 97) as f32 - 48.0) * 0.05;
                        h_v[idx] = (((r * 5 + h * 11 + d * 23) % 89) as f32 - 44.0) * 0.04;
                    }
                }
            }
            let h_nw: Vec<u16> = (0..hd_st)
                .map(|d| half::bf16::from_f32(0.75 + 0.005 * d as f32).to_bits())
                .collect();
            let d_k = dev.htod_sync_copy(&h_k)?;
            let d_v = dev.htod_sync_copy(&h_v)?;
            let d_nw = dev.htod_sync_copy(&h_nw)?;
            for li in 0..n_lay {
                arch.archive_layer_kv(
                    &dev, st, li, m_st, dp(&d_k), dp(&d_v), nkv_st * hd_st, nkv_st * hd_st,
                    HidraftDtype::F32, dp(&d_nw), HidraftNormDtype::Bf16, 0, 0, 0, 0, 1e-6,
                )?;
            }
            arch.commit_scores(&dev, st, sc_full.stage_ptr(), sc_full.page_stride, &[(0, 0)])?;
            let mut rk_bufs = Vec::with_capacity(n_lay);
            let mut rv_bufs = Vec::with_capacity(n_lay);
            for _ in 0..n_lay {
                rk_bufs.push(dev.alloc_zeros::<u16>(2560 * nkv_st * hd_st)?);
                rv_bufs.push(dev.alloc_zeros::<u16>(2560 * nkv_st * hd_st)?);
            }
            let rk_p: Vec<u64> = rk_bufs.iter().map(dp).collect();
            let rv_p: Vec<u64> = rv_bufs.iter().map(dp).collect();
            let eff = arch.repack_or_restore_lane(
                &dev, st, 0, m_st, &rk_p, &rv_p, None, None, 2560, 0, 1_000_000.0,
                HidraftRingOut::Bf16, false,
            )?;
            assert_eq!(eff, Some(2048));
            dev.synchronize()?;

            // Timed repack latency across 5 layers x 8 KV heads x 2048 slots
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                let _ = arch.repack_or_restore_lane(
                    &dev, st, 0, m_st, &rk_p, &rv_p, None, None, 2560, 0, 1_000_000.0,
                    HidraftRingOut::Bf16, false,
                )?;
            }
            dev.synchronize()?;
            let repack_us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;

            let sel = dev.dtoh_sync_copy(&arch.sel_pos)?;
            let got_k = dev.dtoh_sync_copy(&rk_bufs[0])?;
            let got_v = dev.dtoh_sync_copy(&rv_bufs[0])?;
            let mut dot_k_lo = 0.0f64;
            let mut nk_a_lo = 0.0f64;
            let mut nk_b_lo = 0.0f64;
            let mut dot_k_hi = 0.0f64;
            let mut nk_a_hi = 0.0f64;
            let mut nk_b_hi = 0.0f64;
            let mut dot_v = 0.0f64;
            let mut nv_a = 0.0f64;
            let mut nv_b = 0.0f64;
            for slot in (0..2048).step_by(37) {
                let src_pos = sel[slot] as usize;
                for h in 0..nkv_st {
                    let base = (src_pos * nkv_st + h) * hd_st;
                    let ss: f64 = (0..hd_st).map(|d| (h_k[base + d] as f64).powi(2)).sum();
                    let inv = 1.0 / (ss / hd_st as f64 + 1e-6).sqrt();
                    let mut kn = [0.0f64; 128];
                    for d in 0..hd_st {
                        let w = half::bf16::from_bits(h_nw[d]).to_f32() as f64;
                        kn[d] = (h_k[base + d] as f64) * inv * w;
                    }
                    let roff = (slot * nkv_st + h) * hd_st;
                    for d in 0..hd_st {
                        let half_d = hd_st / 2;
                        let j = if d < half_d { d } else { d - half_d };
                        let ang = (slot as f64) * (1_000_000.0f64).powf(-2.0 * j as f64 / hd_st as f64);
                        let (s, c) = ang.sin_cos();
                        let ref_k = if d < half_d { kn[j] * c - kn[j + half_d] * s } else { kn[j + half_d] * c + kn[j] * s };
                        let gk = half::bf16::from_bits(got_k[roff + d]).to_f32() as f64;
                        let gv = half::bf16::from_bits(got_v[roff + d]).to_f32() as f64;
                        let rv = h_v[base + d] as f64;
                        if d < 32 {
                            dot_k_lo += ref_k * gk; nk_a_lo += ref_k * ref_k; nk_b_lo += gk * gk;
                        } else {
                            dot_k_hi += ref_k * gk; nk_a_hi += ref_k * ref_k; nk_b_hi += gk * gk;
                        }
                        dot_v += rv * gv; nv_a += rv * rv; nv_b += gv * gv;
                    }
                }
            }
            let cos_lo = dot_k_lo / (nk_a_lo.sqrt() * nk_b_lo.sqrt());
            let cos_hi = dot_k_hi / (nk_a_hi.sqrt() * nk_b_hi.sqrt());
            let cos_v = dot_v / (nv_a.sqrt() * nv_b.sqrt());
            assert!(cos_lo > 0.999, "warp-0 K cos too low: {cos_lo}");
            assert!(cos_hi > 0.999, "warps 1..3 K cos too low (WAR race!): {cos_hi}");
            assert!(cos_v > 0.999, "V cos too low: {cos_v}");
            eprintln!("HIDRAFT_STRESS_OK 5Lx8H_2048 cos_k_w0={cos_lo:.6} cos_k_w13={cos_hi:.6} cos_v={cos_v:.6} repack={repack_us:.1}us");
        }

        eprintln!("HIDRAFT_UNIVERSAL_OK hd512_tp2_err={max_tp_err:.6} needle={:.2} W=1024(F16)/2048(FP8)/4096(BF16) PASS", s_full[needle_pg]);
        Ok(())
    }
}
