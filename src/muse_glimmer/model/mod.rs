//! `muse_glimmer::model` — SM121a GPU execution engine for Meta `Muse-Glimmer-1.5-30B`:
//! - Dual hybrid attention (`39` SWA-2048 NeoX RoPE with `SWA_RING_CAP = 4096` + `13` Global NoPE)
//!   supporting `BF16` / `BF12` / `FP8` / QAT `NVFP4` KV cache + CUDA VMM `PlanePool` + `PFXPOOL2`.
//! - Inline `mg_scatter_vision_embeds` splice of Vision/Video embeddings at `<|patch|>` positions.
//! - Native SM121a `W4A4` `OMMA.SF.16864` MLP prefill (`M >= 33`), F128 W4A16 & `Bf12B32` decode/verify.
//! - Bounded LRU CUDA `GraphCache` (`M = 1..=32`) active across BOTH `T == 0` AND `T > 0`.
//! - Exact Real-Q / Deterministic Leviathan rejection sampling, sparse penalties, schema masking,
//!   and GPU Top-64 + Full-Vocab logprobs (`mg_log_softmax_stats`).

pub mod prefix;
pub mod serve;

use crate::kv_vmm::planes::{KvBuf, PlanePool};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::gpu::weights::{ModelWeights, StockWeightMode};
use crate::muse_glimmer::gpu::{dp, KArgs, MuseKernels};
use crate::muse_glimmer::tp::shard::{Rank, HEAD_DIM};
use crate::muse_glimmer::tp::TpRank;
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const MAX_CHUNK: usize = 2048;
pub const MAX_VERIFY: usize = 32;
pub const MAX_COPYPF: usize = 256;
pub const SWA_RING_CAP: usize = 4096;
pub const MAX_SPLITS: usize = 16;
pub const GRAPH_CAP: usize = 256;

#[inline]
pub fn spec_verify_block_enabled() -> bool {
    crate::opts::get(crate::opt!("spec-verify"))
        .map(|v| v != "token")
        .unwrap_or(true)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf16,
    Bf12,
    Fp8,
    Nvfp4,
}

impl KvMode {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(|x| x.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") | Some("bf16") | Some("bfloat16") | Some("f16") | Some("fp16") => Ok(Self::Bf16),
            Some("bf12") | Some("lossless") => Ok(Self::Bf12),
            Some("fp8") | Some("fp8_e4m3") | Some("e4m3") => Ok(Self::Fp8),
            Some("nvfp4") | Some("fp4") => Ok(Self::Nvfp4),
            Some(other) => bail!("muse_glimmer --kv-type: expected bf16|bf12|fp8|nvfp4, got {other:?}"),
        }
    }
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::Bf12 => 1,
            Self::Fp8 => 2,
            Self::Nvfp4 => 3,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

pub struct LayerKvSlab {
    pub k_bf16: Option<KvBuf<u16>>,
    pub v_bf16: Option<KvBuf<u16>>,
    pub k_u8: Option<KvBuf<u8>>,
    pub v_u8: Option<KvBuf<u8>>,
    pub k_meta: Option<KvBuf<u8>>,
    pub v_meta: Option<KvBuf<u8>>,
    pub k_f32: Option<KvBuf<f32>>,
    pub v_f32: Option<KvBuf<f32>>,
    pub kv_cap: usize,
    pub is_sliding: bool,
}

impl LayerKvSlab {
    #[inline]
    pub fn ptrs(&self) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        (
            self.k_bf16.as_deref().map_or(0, dp),
            self.v_bf16.as_deref().map_or(0, dp),
            self.k_u8.as_deref().map_or(0, dp),
            self.v_u8.as_deref().map_or(0, dp),
            self.k_meta.as_deref().map_or(0, dp),
            self.v_meta.as_deref().map_or(0, dp),
            self.k_f32.as_deref().map_or(0, dp),
            self.v_f32.as_deref().map_or(0, dp),
        )
    }
}

pub struct KvSlab {
    pub layers: Vec<LayerKvSlab>,
    pub n_lanes: usize,
    pub nkv: usize,
    pub kv_mode: KvMode,
    pub vmm_pool: Option<PlanePool>,
}

impl KvSlab {
    pub fn estimate_boot_bytes(
        cfg: &MuseGlimmerConfig,
        nkv: usize,
        n_lanes: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        n_layers: usize,
        allow_vmm: bool,
    ) -> u64 {
        let nl = n_lanes.max(1) as u64;
        let full_cap = max_seq_len.max(64) as u64;
        let swa_cap = SWA_RING_CAP as u64;
        let row_bytes_per_head: u64 = match kv_mode {
            KvMode::Bf16 => 128 * 4,
            KvMode::Bf12 => 192 * 2 + 2,
            KvMode::Fp8 => 128 * 2 + 8,
            KvMode::Nvfp4 => 72 * 2,
        };
        let n_swa = (0..n_layers).filter(|&l| cfg.text.is_sliding(l)).count() as u64;
        let n_full = (n_layers as u64).saturating_sub(n_swa);
        let swa_bytes = n_swa * nl * swa_cap * (nkv as u64) * row_bytes_per_head;
        let full_bytes = if allow_vmm && crate::kv_vmm::mode_from_opts() == Some(crate::kv_vmm::Mode::Lazy) {
            if let Some(pb) = crate::kv_vmm::pool_bytes_from_opts() {
                pb as u64
            } else {
                n_full * nl * 4096u64.min(full_cap) * (nkv as u64) * row_bytes_per_head
            }
        } else {
            n_full * nl * full_cap * (nkv as u64) * row_bytes_per_head
        };
        swa_bytes.saturating_add(full_bytes)
    }

    pub fn alloc_vmm(
        dev: &Arc<CudaDevice>,
        cfg: &MuseGlimmerConfig,
        nkv: usize,
        n_lanes: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        n_layers: usize,
        allow_vmm: bool,
    ) -> Result<Arc<Self>> {
        let nl = n_lanes.max(1);
        let full_cap = max_seq_len.max(64);
        let vmm_built: Option<(PlanePool, Vec<Option<(u64, u64, u64, u64)>>)> = if allow_vmm {
            match PlanePool::from_opts(dev.clone(), nl, full_cap, 4096) {
                Ok(Some(mut pool)) => {
                    let res = (|| -> Result<Vec<Option<(u64, u64, u64, u64)>>> {
                        let mut addrs = Vec::with_capacity(n_layers);
                        for l in 0..n_layers {
                            if cfg.text.is_sliding(l) {
                                addrs.push(None);
                                continue;
                            }
                            let tup = match kv_mode {
                                KvMode::Bf16 => {
                                    let rb = nkv * 128 * 2;
                                    let k = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let v = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    (k, v, 0, 0)
                                }
                                KvMode::Bf12 => {
                                    let rb = nkv * 192;
                                    let k = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let v = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let km = pool.reserve_slab_linear(1, full_cap, nkv, 1, false)?;
                                    let vm = pool.reserve_slab_linear(1, full_cap, nkv, 1, false)?;
                                    (k, v, km, vm)
                                }
                                KvMode::Fp8 => {
                                    let rb = nkv * 128;
                                    let k = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let v = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let ks = pool.reserve_slab_linear(1, full_cap, nkv * 4, 1, false)?;
                                    let vs = pool.reserve_slab_linear(1, full_cap, nkv * 4, 1, false)?;
                                    (k, v, ks, vs)
                                }
                                KvMode::Nvfp4 => {
                                    let rb = nkv * 72;
                                    let k = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    let v = pool.reserve_slab_linear(1, full_cap, rb, 1, false)?;
                                    (k, v, 0, 0)
                                }
                            };
                            addrs.push(Some(tup));
                        }
                        pool.seal_and_map_floor()?;
                        Ok(addrs)
                    })();
                    match res {
                        Ok(addrs) => Some((pool, addrs)),
                        Err(e) => {
                            if crate::kv_vmm::is_oom_or_budget_err(&e) {
                                return Err(e);
                            }
                            crate::kv_vmm::note_fallback_once(
                                2,
                                &format!("muse_glimmer kv_vmm init failed ({e:#}); falling back to static KV slabs"),
                            );
                            None
                        }
                    }
                }
                Ok(None) => None,
                Err(e) => {
                    if crate::kv_vmm::is_oom_or_budget_err(&e) {
                        return Err(e);
                    }
                    crate::kv_vmm::note_fallback_once(
                        2,
                        &format!("muse_glimmer kv_vmm init failed ({e:#}); falling back to static KV slabs"),
                    );
                    None
                }
            }
        } else {
            None
        };

        let (vmm_pool, vmm_addrs) = match vmm_built {
            Some((p, a)) => (Some(p), Some(a)),
            None => (None, None),
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let is_sliding = cfg.text.is_sliding(l);
            let kv_cap = if is_sliding { SWA_RING_CAP } else { full_cap };
            let heads = nl * kv_cap * nkv;
            let vmm_l = vmm_addrs.as_ref().and_then(|a| a[l]);
            let lk = match kv_mode {
                KvMode::Bf16 => {
                    let (k, v) = if let Some((ka, va, _, _)) = vmm_l {
                        unsafe { (KvBuf::from_vmm(dev, ka, heads * 128), KvBuf::from_vmm(dev, va, heads * 128)) }
                    } else {
                        (KvBuf::owned(dev.alloc_zeros::<u16>(heads * 128)?), KvBuf::owned(dev.alloc_zeros::<u16>(heads * 128)?))
                    };
                    LayerKvSlab {
                        k_bf16: Some(k), v_bf16: Some(v),
                        k_u8: None, v_u8: None, k_meta: None, v_meta: None, k_f32: None, v_f32: None,
                        kv_cap, is_sliding,
                    }
                }
                KvMode::Bf12 => {
                    let (ku, vu, km, vm) = if let Some((ka, va, kma, vma)) = vmm_l {
                        unsafe {
                            (
                                KvBuf::from_vmm(dev, ka, heads * 192),
                                KvBuf::from_vmm(dev, va, heads * 192),
                                KvBuf::from_vmm(dev, kma, heads),
                                KvBuf::from_vmm(dev, vma, heads),
                            )
                        }
                    } else {
                        (
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads * 192)?),
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads * 192)?),
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads)?),
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads)?),
                        )
                    };
                    LayerKvSlab {
                        k_bf16: None, v_bf16: None,
                        k_u8: Some(ku), v_u8: Some(vu), k_meta: Some(km), v_meta: Some(vm), k_f32: None, v_f32: None,
                        kv_cap, is_sliding,
                    }
                }
                KvMode::Fp8 => {
                    let (ku, vu, kf, vf) = if let Some((ka, va, kfa, vfa)) = vmm_l {
                        unsafe {
                            (
                                KvBuf::from_vmm(dev, ka, heads * 128),
                                KvBuf::from_vmm(dev, va, heads * 128),
                                KvBuf::from_vmm(dev, kfa, heads),
                                KvBuf::from_vmm(dev, vfa, heads),
                            )
                        }
                    } else {
                        (
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads * 128)?),
                            KvBuf::owned(dev.alloc_zeros::<u8>(heads * 128)?),
                            KvBuf::owned(dev.alloc_zeros::<f32>(heads)?),
                            KvBuf::owned(dev.alloc_zeros::<f32>(heads)?),
                        )
                    };
                    LayerKvSlab {
                        k_bf16: None, v_bf16: None,
                        k_u8: Some(ku), v_u8: Some(vu), k_meta: None, v_meta: None, k_f32: Some(kf), v_f32: Some(vf),
                        kv_cap, is_sliding,
                    }
                }
                KvMode::Nvfp4 => {
                    let (k, v) = if let Some((ka, va, _, _)) = vmm_l {
                        unsafe { (KvBuf::from_vmm(dev, ka, heads * 72), KvBuf::from_vmm(dev, va, heads * 72)) }
                    } else {
                        (KvBuf::owned(dev.alloc_zeros::<u8>(heads * 72)?), KvBuf::owned(dev.alloc_zeros::<u8>(heads * 72)?))
                    };
                    LayerKvSlab {
                        k_bf16: None, v_bf16: None,
                        k_u8: Some(k), v_u8: Some(v), k_meta: None, v_meta: None, k_f32: None, v_f32: None,
                        kv_cap, is_sliding,
                    }
                }
            };
            layers.push(lk);
        }
        Ok(Arc::new(Self { layers, n_lanes: nl, nkv, kv_mode, vmm_pool }))
    }

    pub fn vmm_lazy(&self) -> bool {
        self.vmm_pool.as_ref().is_some_and(|p| p.is_lazy())
    }

    pub fn vmm_boot_digest(&self) -> u64 {
        self.vmm_pool.as_ref().map_or(0, |p| p.boot_digest())
    }

    pub fn kv_bytes(&self) -> u64 {
        if let Some(ref pool) = self.vmm_pool {
            return pool.stats().0 as u64;
        }
        let mut tot = 0u64;
        for lk in &self.layers {
            let heads = self.n_lanes * lk.kv_cap * self.nkv;
            tot += match self.kv_mode {
                KvMode::Bf16 => (heads * 128 * 2 * 2) as u64,
                KvMode::Bf12 => (heads * (192 * 2 + 2)) as u64,
                KvMode::Fp8 => (heads * (128 * 2 + 8)) as u64,
                KvMode::Nvfp4 => (heads * 72 * 2) as u64,
            };
        }
        tot
    }

    pub fn vmm_fork_from(
        &self,
        dev: &Arc<CudaDevice>,
        src_lane: usize,
        dst_lane: usize,
        reuse: usize,
        want_rows: usize,
    ) -> Result<(usize, usize)> {
        let k = MuseKernels::global(dev)?;
        let st = k.stream.get();
        let pool = self
            .vmm_pool
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse_glimmer: vmm_fork without lazy pool"))?;
        let plan = pool.alias_fork(src_lane, dst_lane, reuse, st)?;
        if let Err(e) = pool.ensure(dst_lane, want_rows) {
            pool.alias_rollback(dst_lane, &plan, st);
            let _ = pool.truncate(dst_lane, 0, st);
            return Err(e);
        }
        if let Err(e) = pool.copy_fork_tail(&plan, st) {
            pool.alias_rollback(dst_lane, &plan, st);
            let _ = pool.truncate(dst_lane, 0, st);
            return Err(e);
        }
        self.copy_sliding_lane(k, src_lane, dst_lane)?;
        Ok((plan.shared_pages(), plan.copy_bytes()))
    }

    pub fn copy_sliding_lane(&self, k: &MuseKernels, src: usize, dst: usize) -> Result<()> {
        ensure!(src < self.n_lanes && dst < self.n_lanes && src != dst);
        for lk in &self.layers {
            if !lk.is_sliding {
                continue;
            }
            let heads = lk.kv_cap * self.nkv;
            let sh = src * heads;
            let dh = dst * heads;
            match self.kv_mode {
                KvMode::Bf16 => {
                    let b = heads * 128 * 2;
                    k.dtod_async(dp(lk.k_bf16.as_deref().unwrap()) + (dh * 128 * 2) as u64, dp(lk.k_bf16.as_deref().unwrap()) + (sh * 128 * 2) as u64, b)?;
                    k.dtod_async(dp(lk.v_bf16.as_deref().unwrap()) + (dh * 128 * 2) as u64, dp(lk.v_bf16.as_deref().unwrap()) + (sh * 128 * 2) as u64, b)?;
                }
                KvMode::Bf12 => {
                    let bu = heads * 192;
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dh * 192) as u64, dp(lk.k_u8.as_deref().unwrap()) + (sh * 192) as u64, bu)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dh * 192) as u64, dp(lk.v_u8.as_deref().unwrap()) + (sh * 192) as u64, bu)?;
                    k.dtod_async(dp(lk.k_meta.as_deref().unwrap()) + dh as u64, dp(lk.k_meta.as_deref().unwrap()) + sh as u64, heads)?;
                    k.dtod_async(dp(lk.v_meta.as_deref().unwrap()) + dh as u64, dp(lk.v_meta.as_deref().unwrap()) + sh as u64, heads)?;
                }
                KvMode::Fp8 => {
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dh * 128) as u64, dp(lk.k_u8.as_deref().unwrap()) + (sh * 128) as u64, heads * 128)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dh * 128) as u64, dp(lk.v_u8.as_deref().unwrap()) + (sh * 128) as u64, heads * 128)?;
                    k.dtod_async(dp(lk.k_f32.as_deref().unwrap()) + (dh * 4) as u64, dp(lk.k_f32.as_deref().unwrap()) + (sh * 4) as u64, heads * 4)?;
                    k.dtod_async(dp(lk.v_f32.as_deref().unwrap()) + (dh * 4) as u64, dp(lk.v_f32.as_deref().unwrap()) + (sh * 4) as u64, heads * 4)?;
                }
                KvMode::Nvfp4 => {
                    let bu = heads * 72;
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dh * 72) as u64, dp(lk.k_u8.as_deref().unwrap()) + (sh * 72) as u64, bu)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dh * 72) as u64, dp(lk.v_u8.as_deref().unwrap()) + (sh * 72) as u64, bu)?;
                }
            }
        }
        Ok(())
    }
}

pub struct Lane {
    pub lane_id: usize,
    pub pos: usize,
    pub max_seq_len: usize,
    pub slab: Arc<KvSlab>,
    pub last_hidden: CudaSlice<u16>,
}

impl Lane {
    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

pub struct Work {
    pub max_m: usize,
    pub d_ids: CudaSlice<u32>,
    pub d_row_pos: CudaSlice<i32>,
    pub d_row_lane: CudaSlice<i32>,
    pub h: CudaSlice<u16>,
    pub x_bf16: CudaSlice<u16>,
    pub qkvg_bf16: CudaSlice<u16>,
    pub q_bf16: CudaSlice<u16>,
    pub attn_bf16: CudaSlice<u16>,
    pub din_bf16: CudaSlice<u16>,
    pub delta_f32: CudaSlice<f32>,
    pub attn_part_o: CudaSlice<f32>,
    pub attn_part_lse: CudaSlice<f32>,
    pub w4a4_bp: CudaSlice<u32>,
    pub w4a4_sfb: CudaSlice<u32>,
    pub w4a4_gate_f32: CudaSlice<f32>,
    pub w4a4_up_f32: CudaSlice<f32>,
    pub logits: CudaSlice<f32>,
    pub d_drafts: CudaSlice<u32>,
    pub d_top_vals: CudaSlice<f32>,
    pub d_top_ids: CudaSlice<i32>,
    pub d_draft_logits: CudaSlice<f32>,
    pub d_pen_rows: CudaSlice<i32>,
    pub d_pen_toks: CudaSlice<u32>,
    pub d_pen_cnts: CudaSlice<i32>,
    pub d_pen_rep: CudaSlice<f32>,
    pub d_pen_freq: CudaSlice<f32>,
    pub d_pen_pres: CudaSlice<f32>,
    pub pen_cap: usize,
    pub d_schema_words: CudaSlice<u32>,
    pub d_schema_flags: CudaSlice<i32>,
    pub schema_cap_words: usize,
    pub d_verify_out: CudaSlice<u32>,
    pub d_lsm_max: CudaSlice<f32>,
    pub d_lsm_sum: CudaSlice<f32>,
    pub d_lsm_chosen: CudaSlice<f32>,
    pub d_nuc_rows: CudaSlice<i32>,
    pub d_nuc_gmax: CudaSlice<f32>,
    pub d_nuc_invt: CudaSlice<f32>,
    pub d_nuc_thresh: CudaSlice<f32>,
    pub d_nuc_bins: CudaSlice<f32>,
    pub d_nuc_vals: CudaSlice<f32>,
    pub d_nuc_ids: CudaSlice<i32>,
    pub d_nuc_cnt: CudaSlice<i32>,
    pub nuc_cap: usize,
    pub d_ban_rows: CudaSlice<i32>,
    pub d_ban_toks: CudaSlice<u32>,
    pub df2_taps: CudaSlice<u16>,
    pub d_vis_embs: CudaSlice<u16>,
    pub d_vis_rows: CudaSlice<i32>,
    pub vis_cap: usize,
    pub hidraft: Option<crate::hidraft::HidraftTrunkScorer>,
    pub hidraft_scored_rows: std::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleStatus {
    Ok,
}

#[inline]
pub fn attn_splits(seq_len: usize) -> i32 {
    if seq_len < 64 {
        1
    } else if seq_len < 256 {
        4
    } else if seq_len < 1024 {
        8
    } else {
        16
    }
}

struct GraphExec {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    last_used: u64,
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GraphKey {
    slab_ptr: u64,
    m: usize,
    r_per_lane: usize,
    n_splits_full: i32,
    n_splits_swa: i32,
    logits_rows: usize,
    record_taps: bool,
}

pub struct GraphCache {
    map: HashMap<GraphKey, GraphExec>,
    tick: u64,
    cap: usize,
}

impl GraphCache {
    pub fn new(cap: usize) -> Self {
        Self { map: HashMap::new(), tick: 0, cap: cap.max(8) }
    }
    pub fn clear(&mut self) {
        self.map.clear();
    }
    fn get(&mut self, key: &GraphKey) -> Option<sys::CUgraphExec> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(key).map(|g| {
            g.last_used = t;
            g.exec
        })
    }
    fn insert(&mut self, key: GraphKey, mut g: GraphExec) {
        if self.map.len() >= self.cap && !self.map.contains_key(&key) {
            if let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_used).map(|(k, _)| *k) {
                self.map.remove(&victim);
            }
        }
        self.tick += 1;
        g.last_used = self.tick;
        self.map.insert(key, g);
    }
}

pub struct VerifyOut {
    pub drafted: usize,
    pub accepted: usize,
    pub bonus: u32,
    pub emitted: Vec<u32>,
    pub hit_stop: bool,
    pub captured_graph: bool,
}

pub struct GpuModel {
    pub dev: Arc<CudaDevice>,
    pub cfg: MuseGlimmerConfig,
    pub rank: Rank,
    pub w: ModelWeights,
    pub kv_mode: KvMode,
    pub tp: Option<TpRank>,
    pub tap_layers: Vec<usize>,
    pub graphs_enabled: bool,
    graphs: Mutex<GraphCache>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn uniform01(seed: u64, pos: usize, channel: u64) -> f32 {
    let h = splitmix64(seed ^ ((pos as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ channel);
    ((h >> 40) as f32) * (1.0f32 / ((1u64 << 24) as f32))
}

#[inline]
pub fn build_nucleus_probs(cands: &[(f32, u32)], temperature: f32, min_p: f32, top_p: f32) -> Vec<(u32, f32)> {
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if temperature <= 1e-5 || cands.len() == 1 {
        return vec![(cands[0].1, 1.0)];
    }
    let inv_t = 1.0f32 / temperature;
    let m0 = cands[0].0;
    let mut weights: Vec<(u32, f32)> = cands
        .iter()
        .filter(|&&(l, _)| l > -1e37f32)
        .map(|&(l, id)| (id, ((l - m0) * inv_t).exp()))
        .collect();
    if weights.is_empty() {
        return vec![(cands[0].1, 1.0)];
    }
    if min_p > 0.0 {
        let keep = weights.iter().take_while(|&&(_, w)| w >= min_p).count().max(1);
        weights.truncate(keep);
    }
    let sum_w: f32 = weights.iter().map(|&(_, w)| w).sum();
    if sum_w <= 0.0 {
        return vec![(weights[0].0, 1.0)];
    }
    for (_, w) in &mut weights {
        *w /= sum_w;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cutoff = weights.len() - 1;
        for (i, &(_, p)) in weights.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i;
                break;
            }
        }
        weights.truncate(cutoff + 1);
        let nuc_sum: f32 = weights.iter().map(|&(_, p)| p).sum();
        if nuc_sum > 0.0 {
            for (_, p) in &mut weights {
                *p /= nuc_sum;
            }
        }
    }
    weights
}

#[inline]
fn draw_categorical(probs: &[(u32, f32)], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if u < acc {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

fn leviathan_verify_one(probs: &[(u32, f32)], draft_tok: u32, u_accept: f32, u_resid: f32) -> (bool, u32) {
    let p_draft = probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, p)| p);
    if u_accept < p_draft {
        return (true, draft_tok);
    }
    let rem = 1.0f32 - p_draft;
    if rem <= 1e-12 {
        return (true, draft_tok);
    }
    let target = u_resid * rem;
    let mut acc = 0.0f32;
    let mut fallback = None;
    for &(id, p) in probs {
        if id == draft_tok {
            continue;
        }
        fallback = Some(id);
        acc += p;
        if target < acc {
            return (false, id);
        }
    }
    (false, fallback.unwrap_or(draft_tok))
}

fn leviathan_verify_rq(
    probs: &[(u32, f32)],
    draft_tok: u32,
    q_cands: Option<&[(u32, f32)]>,
    u_accept: f32,
    u_resid: f32,
) -> (bool, u32) {
    let Some(qc) = q_cands else {
        return leviathan_verify_one(probs, draft_tok, u_accept, u_resid);
    };
    let p_d = probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, p)| p);
    let q_d: f32 = qc.iter().filter(|&&(id, _)| id == draft_tok).map(|&(_, q)| q).sum();
    if q_d <= 0.0 {
        if p_d > 0.0 && u_accept < p_d {
            return (true, draft_tok);
        }
        return (false, draw_categorical(probs, u_resid));
    }
    if p_d >= q_d || u_accept * q_d < p_d {
        return (true, draft_tok);
    }
    let mut residual = Vec::with_capacity(probs.len());
    let mut r_sum = 0.0f32;
    for &(id, p) in probs {
        let q: f32 = qc.iter().filter(|&&(cid, _)| cid == id).map(|&(_, w)| w).sum();
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            residual.push((id, diff));
            r_sum += diff;
        }
    }
    if r_sum <= 1e-12 {
        return leviathan_verify_one(probs, draft_tok, u_accept, u_resid);
    }
    let target = u_resid * r_sum;
    let mut acc = 0.0f32;
    for &(id, r) in &residual {
        acc += r;
        if target < acc {
            return (false, id);
        }
    }
    (false, residual.last().map_or(draft_tok, |&(id, _)| id))
}

impl GpuModel {
    pub fn load(
        dir: &Path,
        dev: Arc<CudaDevice>,
        rank: Rank,
        stock_mode: StockWeightMode,
        kv_mode: KvMode,
        tp: Option<TpRank>,
        tap_layers: Vec<usize>,
        n_layers_limit: Option<usize>,
        use_stage_cache: bool,
    ) -> Result<Self> {
        let k = MuseKernels::global(&dev)?;
        let (w, cfg) = ModelWeights::load(dir, &dev, &rank, stock_mode, n_layers_limit, use_stage_cache)?;
        let l2_armed = crate::l2_pin::init_persisting_l2(&dev);
        if l2_armed > 0 {
            let embed_ptr = match &w.embed {
                crate::muse_glimmer::gpu::weights::EmbedTable::Nv4 { w: ref ew, .. } => dp(ew),
                crate::muse_glimmer::gpu::weights::EmbedTable::Bf16(ref ew) => dp(ew),
            };
            let _ = crate::l2_pin::pin_stream_window(k.stream.get(), embed_ptr, l2_armed, 1.0);
        }
        if matches!(stock_mode, StockWeightMode::Bf12 | StockWeightMode::Bf16) {
            k.warmup_bf_work()?;
        }
        Ok(Self {
            dev,
            cfg,
            rank,
            w,
            kv_mode,
            tp,
            tap_layers,
            graphs_enabled: true,
            graphs: Mutex::new(GraphCache::new(GRAPH_CAP)),
        })
    }

    pub fn set_tp(&mut self, tp: Option<TpRank>) {
        self.tp = tp;
        self.graphs.lock().unwrap().clear();
    }

    #[inline]
    pub fn can_graph(&self) -> bool {
        self.graphs_enabled && self.tp.as_ref().is_none_or(|t| t.x.can_graph())
    }

    pub fn new_work(&self, max_m: usize) -> Result<Work> {
        let m = max_m.clamp(1, MAX_CHUNK);
        let d = self.cfg.text.hidden_size;
        let nh = self.rank.nh;
        let nkv = self.rank.nkv;
        let qkvg_h = self.rank.qkvg_rows() / HEAD_DIM;
        let ni = self.rank.dense_inner();
        let vn = self.rank.vn.max(1);
        let k_max = d.max(ni);
        let m_q8 = m.div_ceil(8);
        let bp_elems = m_q8 * (k_max / 64) * 64;
        let sfb_elems = m_q8 * (k_max / 64) * 8;
        let schema_cap_words = (MAX_VERIFY + 4) * self.cfg.text.vocab_size.div_ceil(32);
        let pen_cap = (MAX_COPYPF + 4) * 4096;
        let vis_cap = 4096usize;
        let ws = Work {
            max_m: m,
            d_ids: self.dev.alloc_zeros::<u32>(m)?,
            d_row_pos: self.dev.alloc_zeros::<i32>(m)?,
            d_row_lane: self.dev.alloc_zeros::<i32>(m)?,
            h: self.dev.alloc_zeros::<u16>(m * d)?,
            x_bf16: self.dev.alloc_zeros::<u16>(m * d)?,
            qkvg_bf16: self.dev.alloc_zeros::<u16>(m * qkvg_h * HEAD_DIM)?,
            q_bf16: self.dev.alloc_zeros::<u16>(m * nh * HEAD_DIM)?,
            attn_bf16: self.dev.alloc_zeros::<u16>(m * nh * HEAD_DIM)?,
            din_bf16: self.dev.alloc_zeros::<u16>(m * ni.max(1))?,
            delta_f32: self.dev.alloc_zeros::<f32>(m * d)?,
            attn_part_o: self.dev.alloc_zeros::<f32>(MAX_SPLITS * MAX_VERIFY.max(m.min(256)) * nh * HEAD_DIM)?,
            attn_part_lse: self.dev.alloc_zeros::<f32>(MAX_SPLITS * MAX_VERIFY.max(m.min(256)) * nh * 2)?,
            w4a4_bp: self.dev.alloc_zeros::<u32>(bp_elems.max(1))?,
            w4a4_sfb: self.dev.alloc_zeros::<u32>(sfb_elems.max(1))?,
            w4a4_gate_f32: self.dev.alloc_zeros::<f32>(m * ni.max(1))?,
            w4a4_up_f32: self.dev.alloc_zeros::<f32>(m * ni.max(1))?,
            logits: self.dev.alloc_zeros::<f32>(MAX_COPYPF.max(1) * vn)?,
            d_drafts: self.dev.alloc_zeros::<u32>(MAX_COPYPF + 4)?,
            d_top_vals: self.dev.alloc_zeros::<f32>((MAX_COPYPF + 4) * 64)?,
            d_top_ids: self.dev.alloc_zeros::<i32>((MAX_COPYPF + 4) * 64)?,
            d_draft_logits: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_rows: self.dev.alloc_zeros::<i32>(pen_cap)?,
            d_pen_toks: self.dev.alloc_zeros::<u32>(pen_cap)?,
            d_pen_cnts: self.dev.alloc_zeros::<i32>(pen_cap)?,
            d_pen_rep: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_freq: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_pen_pres: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            pen_cap,
            d_schema_words: self.dev.alloc_zeros::<u32>(schema_cap_words)?,
            d_schema_flags: self.dev.alloc_zeros::<i32>(MAX_VERIFY + 4)?,
            schema_cap_words,
            d_verify_out: self.dev.alloc_zeros::<u32>(36)?,
            d_lsm_max: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_lsm_sum: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_lsm_chosen: self.dev.alloc_zeros::<f32>(MAX_COPYPF + 4)?,
            d_nuc_rows: self.dev.alloc_zeros::<i32>(MAX_VERIFY + 4)?,
            d_nuc_gmax: self.dev.alloc_zeros::<f32>(MAX_VERIFY + 4)?,
            d_nuc_invt: self.dev.alloc_zeros::<f32>(MAX_VERIFY + 4)?,
            d_nuc_thresh: self.dev.alloc_zeros::<f32>(MAX_VERIFY + 4)?,
            d_nuc_bins: self.dev.alloc_zeros::<f32>((MAX_VERIFY + 4) * 256)?,
            d_nuc_vals: self.dev.alloc_zeros::<f32>((MAX_VERIFY + 4) * 2048)?,
            d_nuc_ids: self.dev.alloc_zeros::<i32>((MAX_VERIFY + 4) * 2048)?,
            d_nuc_cnt: self.dev.alloc_zeros::<i32>(MAX_VERIFY + 4)?,
            nuc_cap: 2048,
            d_ban_rows: self.dev.alloc_zeros::<i32>(MAX_VERIFY + 4)?,
            d_ban_toks: self.dev.alloc_zeros::<u32>(MAX_VERIFY + 4)?,
            df2_taps: self.dev.alloc_zeros::<u16>(if self.tap_layers.is_empty() {
                1
            } else {
                m * self.tap_layers.len() * d
            })?,
            d_vis_embs: self.dev.alloc_zeros::<u16>(vis_cap * d)?,
            d_vis_rows: self.dev.alloc_zeros::<i32>(vis_cap)?,
            vis_cap,
            hidraft: None,
            hidraft_scored_rows: std::sync::atomic::AtomicUsize::new(0),
        };
        let _ = nkv;
        self.dev.synchronize()?;
        Ok(ws)
    }

    pub fn boot_lanes_bytes(&self, n_lanes: usize, max_seq_len: usize, allow_vmm: bool) -> u64 {
        KvSlab::estimate_boot_bytes(
            &self.cfg,
            self.rank.nkv,
            n_lanes,
            max_seq_len,
            self.kv_mode,
            self.w.layers.len(),
            allow_vmm,
        )
    }

    pub fn new_lanes_vmm(&self, n_lanes: usize, max_seq_len: usize, allow_vmm: bool) -> Result<Vec<Lane>> {
        let nl = n_lanes.max(1);
        let slab = KvSlab::alloc_vmm(
            &self.dev,
            &self.cfg,
            self.rank.nkv,
            nl,
            max_seq_len,
            self.kv_mode,
            self.w.layers.len(),
            allow_vmm,
        )?;
        let d = self.cfg.text.hidden_size;
        let mut lanes = Vec::with_capacity(nl);
        for lid in 0..nl {
            lanes.push(Lane {
                lane_id: lid,
                pos: 0,
                max_seq_len,
                slab: Arc::clone(&slab),
                last_hidden: self.dev.alloc_zeros::<u16>(d)?,
            });
        }
        Ok(lanes)
    }

    pub fn precapture_graphs(&self, ws: &Work, lanes: &[Lane]) -> Result<usize> {
        if !self.can_graph() || lanes.is_empty() || self.w.layers.len() != self.cfg.text.num_hidden_layers {
            return Ok(0);
        }
        let slab = &lanes[0].slab;
        let k = MuseKernels::global(&self.dev)?;
        let sw = self.cfg.text.sliding_window.max(1);
        let split_tiers = [1usize, 64, 256, 1024];
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        // M=1..MAX_VERIFY with r_per_lane=1 (plain single & batched decode)
        for b in 1..=lanes.len().min(MAX_VERIFY) {
            pairs.push((b, 1));
        }
        // Solo speculative verification sizes (`r_per_lane == m`)
        for &m in &[2usize, 4, 6, 8, 12, 16] {
            if !pairs.contains(&(m, m)) {
                pairs.push((m, m));
            }
        }
        // Packed multi-lane DFlash2 verify aligned cleanly with `select_df2_cap_for_batch`.
        for &(b, rpl) in &[
            (2usize, 4usize), (2, 8), (2, 12), (2, 16),
            (3, 4), (3, 6), (3, 8), (3, 10),
            (4, 4), (4, 6), (4, 8),
            (5, 4), (5, 5), (5, 6),
            (6, 4), (6, 5),
            (7, 4),
            (8, 4),
        ] {
            if b <= lanes.len() {
                let m = b * rpl;
                if m <= MAX_VERIFY && !pairs.contains(&(m, rpl)) {
                    pairs.push((m, rpl));
                }
            }
        }
        let mut captured = 0usize;
        for &pos_tier in &split_tiers {
            let ns_full = attn_splits(pos_tier);
            let ns_swa = attn_splits(pos_tier.min(sw));
            for &(m, r_per_lane) in &pairs {
                let ids = vec![1u32; m];
                let row_pos: Vec<i32> = (0..m).map(|i| (i + 1) as i32).collect();
                let row_lane: Vec<i32> = (0..m).map(|i| (i / r_per_lane).min(lanes.len() - 1) as i32).collect();
                k.htod_async(&ids, dp(&ws.d_ids))?;
                k.htod_async(&row_pos, dp(&ws.d_row_pos))?;
                k.htod_async(&row_lane, dp(&ws.d_row_lane))?;
                let slab_ptr = slab.layers.first().map_or(0, |lk| {
                    let p = lk.ptrs();
                    p.0.max(p.2)
                });
                let gkey = GraphKey {
                    slab_ptr,
                    m,
                    r_per_lane,
                    n_splits_full: ns_full,
                    n_splits_swa: ns_swa,
                    logits_rows: m,
                    record_taps: true,
                };
                if self.graphs.lock().unwrap().get(&gkey).is_some() {
                    continue;
                }
                k.sync()?;
                k.bind_ctx()?;
                let st = k.stream.get();
                if unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) }
                    == sys::CUresult::CUDA_SUCCESS
                {
                    let res = self.launch_forward_ops(k, ws, slab, m, r_per_lane, None, 1, ns_full, ns_swa, m, true, None);
                    let mut graph: sys::CUgraph = std::ptr::null_mut();
                    let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                    if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                        if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                            == sys::CUresult::CUDA_SUCCESS
                            && !exec.is_null()
                        {
                            self.graphs.lock().unwrap().insert(gkey, GraphExec { graph, exec, last_used: 0 });
                            captured += 1;
                            continue;
                        }
                    }
                    if !graph.is_null() {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                    }
                }
            }
        }
        Ok(captured)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_forward_ops(
        &self,
        k: &MuseKernels,
        ws: &Work,
        slab: &KvSlab,
        m: usize,
        r_per_lane: usize,
        single_lane_id: Option<usize>,
        _pf_pos0: usize,
        n_splits_full: i32,
        n_splits_swa: i32,
        logits_rows: usize,
        record_taps: bool,
        vis_splice: Option<usize>,
    ) -> Result<()> {
        let d = self.cfg.text.hidden_size;
        let nl = self.w.layers.len();
        let nq = self.rank.nh;
        let nkv = self.rank.nkv;
        let qkvg_h = self.rank.qkvg_rows() / HEAD_DIM;
        let gate_stride = qkvg_h * HEAD_DIM;
        let gate_ptr = dp(&ws.qkvg_bf16) + (((nq + 2 * nkv) * HEAD_DIM * 2) as u64);
        let pre_eps = self.cfg.text.rms_norm_eps;
        let post_eps = self.cfg.text.post_norm_eps;
        let qk_scale = self.cfg.text.qk_scale_factor;
        let attn_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let kv_code = self.kv_mode.code();

        // 1. Embeddings (+ weightless `tok_norm`) and optional multimodal Vision/Video scatter splice!
        k.embed_tokens(&self.w.embed, dp(&ws.d_ids), dp(&ws.h), m, d, pre_eps)?;
        if let Some(n_vis) = vis_splice {
            if n_vis > 0 {
                k.launch(
                    "mg_scatter_vision_embeds",
                    (d.div_ceil(256) as u32, n_vis as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.d_vis_embs))
                        .v(dp(&ws.d_vis_rows))
                        .v(dp(&ws.h))
                        .v(n_vis as i32)
                        .v(d as i32),
                )?;
            }
        }
        k.rmsnorm_f32w(dp(&ws.h), dp(&self.w.layers[0].attn.input_norm), dp(&ws.x_bf16), m, d, pre_eps)?;

        // 2. 52 Dense Hybrid Layers
        for l in 0..nl {
            let lw = &self.w.layers[l];
            let lk = &slab.layers[l];
            let is_sliding = self.cfg.text.is_sliding(l);
            let sw = if is_sliding { self.cfg.text.sliding_window as i32 } else { 0 };
            let skip_rope = i32::from(!is_sliding);
            let (kb16, vb16, ku8, vu8, km, vm, kf32, vf32) = lk.ptrs();

            // 2a. Fused Q|K|V|Gate projection -> `ws.qkvg_bf16`
            k.linear_gemm(&lw.attn.qkvg, dp(&ws.x_bf16), dp(&ws.qkvg_bf16), 0, m, 0, None, false)?;

            // 2b. Weightless Q/K RMSNorm + `qk_scale` + NeoX RoPE (if sliding) + KV store
            k.launch(
                "mg_qknorm_scale_neox_rope_kv_write",
                ((nq + 2 * nkv) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.qkvg_bf16))
                    .v(dp(&self.w.inv_freq))
                    .v(dp(&ws.d_row_pos))
                    .v(dp(&ws.d_row_lane))
                    .v(dp(&ws.q_bf16))
                    .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                    .v(m as i32).v(nq as i32).v(nkv as i32).v(qkvg_h as i32)
                    .v(lk.kv_cap as i32).v(sw).v(skip_rope).v(kv_code).v(pre_eps).v(qk_scale),
            )?;

            // 2c. Causal / SWA FlashAttention + fused `sigmoid(gate)` store -> `ws.attn_bf16`
            let use_splitkv = single_lane_id.is_none() || m <= MAX_VERIFY;
            let use_tc_gqa = use_splitkv
                && (r_per_lane >= 2 || single_lane_id.is_some())
                && (m % r_per_lane == 0)
                && nkv > 0
                && (nq % nkv == 0)
                && (nq / nkv >= 4);
            if use_tc_gqa {
                let ns = if is_sliding { n_splits_swa } else { n_splits_full };
                let gqa = nq / nkv;
                let b_lanes = m / r_per_lane;
                let n_qtiles = (r_per_lane * gqa).div_ceil(64);
                k.launch(
                    "mg_attn_dec_tc_gqa",
                    (nkv as u32, (b_lanes * n_qtiles) as u32, ns as u32),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.q_bf16))
                        .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                        .v(gate_ptr)
                        .v(dp(&ws.d_row_pos))
                        .v(dp(&ws.d_row_lane))
                        .v(dp(&ws.attn_part_o))
                        .v(dp(&ws.attn_part_lse))
                        .v(dp(&ws.attn_bf16))
                        .v(m as i32).v(r_per_lane as i32).v(nq as i32).v(nkv as i32)
                        .v(gate_stride as i32).v(lk.kv_cap as i32).v(sw).v(ns).v(kv_code).v(attn_scale),
                )?;
                if ns > 1 {
                    k.launch(
                        "mg_attn_dec_combine",
                        (nq as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.attn_part_o))
                            .v(dp(&ws.attn_part_lse))
                            .v(gate_ptr)
                            .v(dp(&ws.attn_bf16))
                            .v(m as i32).v(nq as i32).v(gate_stride as i32).v(ns),
                    )?;
                }
            } else if use_splitkv {
                let ns = if is_sliding { n_splits_swa } else { n_splits_full };
                k.launch(
                    "mg_attn_dec_splitkv",
                    (nq.div_ceil(8) as u32, m as u32, ns as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.q_bf16))
                        .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                        .v(gate_ptr)
                        .v(dp(&ws.d_row_pos))
                        .v(dp(&ws.d_row_lane))
                        .v(dp(&self.w.q_to_kvh))
                        .v(dp(&ws.attn_part_o))
                        .v(dp(&ws.attn_part_lse))
                        .v(dp(&ws.attn_bf16))
                        .v(m as i32).v(nq as i32).v(nkv as i32).v(gate_stride as i32)
                        .v(lk.kv_cap as i32).v(sw).v(ns).v(kv_code).v(attn_scale),
                )?;
                if ns > 1 {
                    k.launch(
                        "mg_attn_dec_combine",
                        (nq as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.attn_part_o))
                            .v(dp(&ws.attn_part_lse))
                            .v(gate_ptr)
                            .v(dp(&ws.attn_bf16))
                            .v(m as i32).v(nq as i32).v(gate_stride as i32).v(ns),
                    )?;
                }
            } else {
                let lid = single_lane_id.unwrap_or(0) as i32;
                if m >= 16 {
                    let gqa = if nkv > 0 && nq % nkv == 0 { nq / nkv } else { 0 };
                    let (gx, gy) = if gqa >= 8 {
                        (nq.div_ceil(8) as u32, m.div_ceil(16) as u32)
                    } else if gqa == 4 {
                        (nq.div_ceil(4) as u32, m.div_ceil(32) as u32)
                    } else {
                        (nq as u32, m.div_ceil(64) as u32)
                    };
                    k.launch(
                        "mg_attn_prefill_tc",
                        (gx, gy, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.q_bf16))
                            .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                            .v(gate_ptr)
                            .v(dp(&ws.d_row_pos))
                            .v(lid)
                            .v(dp(&self.w.q_to_kvh))
                            .v(dp(&ws.attn_bf16))
                            .v(m as i32).v(nq as i32).v(nkv as i32).v(gate_stride as i32)
                            .v(lk.kv_cap as i32).v(sw).v(kv_code).v(attn_scale),
                    )?;
                } else {
                    k.launch(
                        "mg_attn_prefill_exact",
                        (nq as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.q_bf16))
                            .v(kb16).v(vb16).v(ku8).v(vu8).v(km).v(vm).v(kf32).v(vf32)
                            .v(gate_ptr)
                            .v(dp(&ws.d_row_pos))
                            .v(dp(&ws.d_row_lane))
                            .v(dp(&self.w.q_to_kvh))
                            .v(dp(&ws.attn_bf16))
                            .v(m as i32).v(nq as i32).v(nkv as i32).v(gate_stride as i32)
                            .v(lk.kv_cap as i32).v(sw).v(kv_code).v(attn_scale),
                    )?;
                }
            }

            // 2d. Attention O-proj -> `ws.delta_f32`
            k.linear_gemm(&lw.attn.o_proj, dp(&ws.attn_bf16), 0, dp(&ws.delta_f32), m, 1, None, false)?;

            // 2e. TP AllReduce + Fused Post-Attn RMSNorm (1e-8) + Residual Add + Pre-FFN RMSNorm (1e-5)
            if let Some(tp) = &self.tp {
                tp.x.all_reduce_f32(&self.dev, dp(&ws.delta_f32), m * d)?;
            }
            k.post_norm_res_prenorm(
                dp(&ws.h),
                dp(&ws.delta_f32),
                dp(&lw.attn.post_attn_norm),
                dp(&lw.mlp.pre_ffn_norm),
                dp(&ws.x_bf16),
                0,
                m,
                d,
                post_eps,
                pre_eps,
                -1,
                0,
            )?;

            // 2f. Dense SwiGLU MLP -> `ws.delta_f32`
            k.swiglu_mlp(
                &lw.mlp.gu,
                &lw.mlp.down,
                dp(&ws.x_bf16),
                dp(&ws.din_bf16),
                dp(&ws.delta_f32),
                m,
                dp(&ws.w4a4_bp),
                dp(&ws.w4a4_sfb),
                dp(&ws.w4a4_gate_f32),
                dp(&ws.w4a4_up_f32),
            )?;

            // 2g. TP AllReduce + Fused Post-FFN RMSNorm (1e-8) + Residual Add + DFlash2 Tap + Next Pre-Attn/Final Norm!
            if let Some(tp) = &self.tp {
                tp.x.all_reduce_f32(&self.dev, dp(&ws.delta_f32), m * d)?;
            }
            let tap_idx = if record_taps {
                self.tap_layers.iter().position(|&tl| tl == l).map_or(-1i32, |idx| idx as i32)
            } else {
                -1i32
            };
            let tap_ptr = if tap_idx >= 0 { dp(&ws.df2_taps) } else { 0u64 };
            let next_norm = if l + 1 < nl {
                dp(&self.w.layers[l + 1].attn.input_norm)
            } else if logits_rows == m {
                dp(&self.w.norm)
            } else {
                0u64
            };
            k.post_norm_res_prenorm(
                dp(&ws.h),
                dp(&ws.delta_f32),
                dp(&lw.mlp.post_ffn_norm),
                next_norm,
                if next_norm != 0 { dp(&ws.x_bf16) } else { 0 },
                tap_ptr,
                m,
                d,
                post_eps,
                pre_eps,
                tap_idx,
                self.tap_layers.len() as i32,
            )?;
        }

        // 3. Vocab-parallel `lm_head` + output scale + softcap (`cap * tanh(logits * mult / cap)`)
        let vn = self.rank.vn;
        let mult = self.cfg.text.output_multiplier;
        let cap = self.cfg.text.final_logit_softcapping;
        if logits_rows == m && m > 0 {
            if vn > 0 {
                k.linear_gemm_softcap(&self.w.lm_head, dp(&ws.x_bf16), dp(&ws.logits), m, mult, cap)?;
            }
        } else if logits_rows == 1 && m > 1 {
            let last_h = dp(&ws.h) + (((m - 1) * d * 2) as u64);
            k.rmsnorm_f32w(last_h, dp(&self.w.norm), dp(&ws.x_bf16), 1, d, pre_eps)?;
            if vn > 0 {
                k.linear_gemm_softcap(&self.w.lm_head, dp(&ws.x_bf16), dp(&ws.logits), 1, mult, cap)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_forward_opts(
        &self,
        ws: &Work,
        slab: &KvSlab,
        ids: &[u32],
        row_pos: &[i32],
        row_lane: &[i32],
        r_per_lane: usize,
        single_lane_id: Option<usize>,
        logits_rows: usize,
        record_taps: bool,
        vis_splice: Option<(&[u16], &[i32])>,
    ) -> Result<bool> {
        let m = ids.len();
        ensure!(
            m > 0 && m <= ws.max_m && row_pos.len() == m && row_lane.len() == m && logits_rows <= MAX_COPYPF,
            "muse run_forward invalid m={m} logits_rows={logits_rows}"
        );
        let k = MuseKernels::global(&self.dev)?;
        k.htod_async(ids, dp(&ws.d_ids))?;
        k.htod_async(row_pos, dp(&ws.d_row_pos))?;
        k.htod_async(row_lane, dp(&ws.d_row_lane))?;
        let vis_cnt = if let Some((vembs, vrows)) = vis_splice {
            let nv = vrows.len();
            ensure!(nv <= ws.vis_cap && vembs.len() == nv * self.cfg.text.hidden_size, "vision splice overflow");
            if nv > 0 {
                k.htod_async(vembs, dp(&ws.d_vis_embs))?;
                k.htod_async(vrows, dp(&ws.d_vis_rows))?;
            }
            Some(nv)
        } else {
            None
        };

        let max_pos = row_pos.iter().copied().max().unwrap_or(0).max(0) as usize;
        let pf_pos0 = row_pos.first().copied().unwrap_or(0).max(0) as usize;
        let ns_full = attn_splits(max_pos + 1);
        let ns_swa = attn_splits((max_pos + 1).min(self.cfg.text.sliding_window.max(1)));
        let rpl = r_per_lane.max(1);

        if vis_cnt.is_none() && m <= MAX_VERIFY && self.can_graph() && self.w.layers.len() == self.cfg.text.num_hidden_layers {
            let slab_ptr = slab.layers.first().map_or(0, |lk| {
                let p = lk.ptrs();
                p.0.max(p.2)
            });
            let gkey = GraphKey {
                slab_ptr,
                m,
                r_per_lane: rpl,
                n_splits_full: ns_full,
                n_splits_swa: ns_swa,
                logits_rows,
                record_taps,
            };
            if let Some(exec) = self.graphs.lock().unwrap().get(&gkey) {
                k.bind_ctx()?;
                let r = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "muse cuGraphLaunch(m={m}): {r:?}");
                return Ok(false);
            }
            k.sync()?;
            k.bind_ctx()?;
            let st = k.stream.get();
            if unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) }
                == sys::CUresult::CUDA_SUCCESS
            {
                let res = self.launch_forward_ops(
                    k, ws, slab, m, rpl, single_lane_id, pf_pos0, ns_full, ns_swa, logits_rows, record_taps, None,
                );
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                        == sys::CUresult::CUDA_SUCCESS
                        && !exec.is_null()
                    {
                        let r_launch = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_launch == sys::CUresult::CUDA_SUCCESS, "muse cuGraphLaunch first(m={m}): {r_launch:?}");
                        self.graphs.lock().unwrap().insert(gkey, GraphExec { graph, exec, last_used: 0 });
                        return Ok(true);
                    }
                    unsafe { let _ = sys::cuGraphDestroy(graph); }
                } else if !graph.is_null() {
                    unsafe { let _ = sys::cuGraphDestroy(graph); }
                }
            }
        }

        self.launch_forward_ops(
            k, ws, slab, m, rpl, single_lane_id, pf_pos0, ns_full, ns_swa, logits_rows, record_taps, vis_cnt,
        )?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_forward(
        &self,
        ws: &Work,
        slab: &KvSlab,
        ids: &[u32],
        row_pos: &[i32],
        row_lane: &[i32],
        single_lane_id: Option<usize>,
        logits_rows: usize,
        vis_splice: Option<(&[u16], &[i32])>,
    ) -> Result<bool> {
        let rpl = if single_lane_id.is_some() { ids.len().max(1) } else { 1 };
        self.run_forward_opts(ws, slab, ids, row_pos, row_lane, rpl, single_lane_id, logits_rows, true, vis_splice)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_vision_opts(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        vis_splice: Option<(&[u16], &[i32])>,
        need_logits: bool,
        all_row_logits: bool,
        record_taps: bool,
    ) -> Result<()> {
        if let Some((_, vrows)) = vis_splice {
            if vrows.len() > ws.vis_cap {
                let new_cap = vrows.len().next_power_of_two();
                ws.d_vis_embs = self.dev.alloc_zeros::<u16>(new_cap * self.cfg.text.hidden_size)?;
                ws.d_vis_rows = self.dev.alloc_zeros::<i32>(new_cap)?;
                ws.vis_cap = new_cap;
            }
        }
        let m = ids.len();
        ensure!(m > 0 && m <= ws.max_m, "muse forward_tokens m={m} out of 1..={}", ws.max_m);
        let p0 = lane.pos;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        let logits_rows = if !need_logits { 0 } else if all_row_logits { m } else { 1 };
        self.run_forward_opts(ws, &lane.slab, ids, &row_pos, &row_lane, m, Some(lane.lane_id), logits_rows, record_taps, vis_splice)?;
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;
        k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (((m - 1) * d * 2) as u64), d * 2)?;
        lane.pos = p0 + m;
        Ok(())
    }

    pub fn forward_tokens_with_vision(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        vis_splice: Option<(&[u16], &[i32])>,
        need_logits: bool,
        all_row_logits: bool,
    ) -> Result<()> {
        self.forward_tokens_with_vision_opts(ws, lane, ids, vis_splice, need_logits, all_row_logits, true)
    }

    pub fn forward_tokens(&self, ws: &mut Work, lane: &mut Lane, ids: &[u32], need_logits: bool, all_row_logits: bool) -> Result<()> {
        self.forward_tokens_with_vision(ws, lane, ids, None, need_logits, all_row_logits)
    }

    pub fn logits_from_last_hidden(&self, ws: &mut Work, lane: &Lane) -> Result<()> {
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;
        k.rmsnorm_f32w(dp(&lane.last_hidden), dp(&self.w.norm), dp(&ws.x_bf16), 1, d, self.cfg.text.rms_norm_eps)?;
        let vn = self.rank.vn;
        if vn > 0 {
            k.linear_gemm_softcap(
                &self.w.lm_head,
                dp(&ws.x_bf16),
                dp(&ws.logits),
                1,
                self.cfg.text.output_multiplier,
                self.cfg.text.final_logit_softcapping,
            )?;
        }
        Ok(())
    }

    pub fn apply_penalties_sparse(&self, ws: &mut Work, sp: &crate::sampler::SparsePenalties) -> Result<()> {
        if sp.rows == 0 || sp.entries.is_empty() || self.rank.vn == 0 {
            return Ok(());
        }
        let k = MuseKernels::global(&self.dev)?;
        k.htod_async(&sp.rep[..sp.rows], dp(&ws.d_pen_rep))?;
        k.htod_async(&sp.freq[..sp.rows], dp(&ws.d_pen_freq))?;
        k.htod_async(&sp.pres[..sp.rows], dp(&ws.d_pen_pres))?;
        for chunk in sp.entries.chunks(ws.pen_cap) {
            let nnz = chunk.len();
            let rows_i: Vec<i32> = chunk.iter().map(|&(r, _, _)| r as i32).collect();
            let toks_u: Vec<u32> = chunk.iter().map(|&(_, t, _)| t).collect();
            let cnts_i: Vec<i32> = chunk.iter().map(|&(_, _, c)| c as i32).collect();
            k.htod_async(&rows_i, dp(&ws.d_pen_rows))?;
            k.htod_async(&toks_u, dp(&ws.d_pen_toks))?;
            k.htod_async(&cnts_i, dp(&ws.d_pen_cnts))?;
            k.launch(
                "mg_apply_penalties_sparse",
                ((nnz as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(dp(&ws.d_pen_rows))
                    .v(dp(&ws.d_pen_toks))
                    .v(dp(&ws.d_pen_cnts))
                    .v(dp(&ws.d_pen_rep))
                    .v(dp(&ws.d_pen_freq))
                    .v(dp(&ws.d_pen_pres))
                    .v(nnz as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32),
            )?;
        }
        Ok(())
    }

    pub fn ban_tokens_rows(&self, ws: &Work, pairs: &[(i32, u32)]) -> Result<()> {
        if pairs.is_empty() || self.rank.vn == 0 {
            return Ok(());
        }
        ensure!(pairs.len() <= ws.d_ban_rows.len(), "muse ban_tokens_rows overflow");
        let k = MuseKernels::global(&self.dev)?;
        let rows: Vec<i32> = pairs.iter().map(|&(r, _)| r).collect();
        let toks: Vec<u32> = pairs.iter().map(|&(_, t)| t).collect();
        k.htod_async(&rows, dp(&ws.d_ban_rows))?;
        k.htod_async(&toks, dp(&ws.d_ban_toks))?;
        k.launch(
            "mg_ban_tokens_rows",
            ((pairs.len() as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ws.logits))
                .v(dp(&ws.d_ban_rows))
                .v(dp(&ws.d_ban_toks))
                .v(pairs.len() as i32)
                .v(self.rank.v0 as i32)
                .v(self.rank.vn as i32),
        )
    }

    pub fn apply_schema_mask(&self, ws: &mut Work, rows: usize, words: &[u32], nw: usize, flags: &[i32]) -> Result<()> {
        if rows == 0 || words.is_empty() || self.rank.vn == 0 {
            return Ok(());
        }
        ensure!(words.len() <= ws.schema_cap_words && flags.len() >= rows, "muse schema mask overflow");
        let k = MuseKernels::global(&self.dev)?;
        k.htod_async(words, dp(&ws.d_schema_words))?;
        k.htod_async(&flags[..rows], dp(&ws.d_schema_flags))?;
        k.launch(
            "mg_apply_schema_mask",
            ((self.rank.vn as u32).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ws.logits))
                .v(dp(&ws.d_schema_words))
                .v(dp(&ws.d_schema_flags))
                .v(rows as i32)
                .v(self.rank.v0 as i32)
                .v(self.rank.vn as i32)
                .v(nw as i32),
        )
    }

    pub fn extract_row_candidates(
        &self,
        ws: &Work,
        m: usize,
        temps: &[f32],
        top_ks: &[usize],
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        self.extract_row_candidates_with_bounds(ws, m, temps, top_ks, None, None)
    }

    pub fn extract_row_candidates_with_bounds(
        &self,
        ws: &Work,
        m: usize,
        temps: &[f32],
        top_ks: &[usize],
        top_ps: Option<&[f32]>,
        min_ps: Option<&[f32]>,
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        let k = MuseKernels::global(&self.dev)?;
        let any_unbounded = (0..m).any(|r| temps[r] > 1e-5 && (top_ks[r] == 0 || top_ks[r] > 64));
        let top_p_sub1 = any_unbounded
            && top_ps.is_some_and(|ps| {
                (0..m).all(|r| temps[r] <= 1e-5 || (top_ks[r] > 0 && top_ks[r] <= 64) || (ps[r] > 0.0 && ps[r] < 1.0))
            })
            && (0..m).all(|r| temps[r] <= 1e-5 || (top_ks[r] > 0 && top_ks[r] <= 64) || (temps[r] - temps[0]).abs() <= 1e-6);

        if !any_unbounded || top_p_sub1 {
            let max_k = if top_p_sub1 {
                64
            } else {
                (0..m)
                    .map(|r| if temps[r] <= 1e-5 || top_ks[r] <= 1 { 1 } else { top_ks[r] })
                    .max()
                    .unwrap_or(1)
                    .clamp(1, 64)
            };
            if self.rank.vn > 0 {
                if top_p_sub1 {
                    let inv_t = 1.0f32 / temps[0].max(1e-5);
                    k.launch(
                        "mg_log_softmax_stats",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.logits))
                            .v(0u64)
                            .v(dp(&ws.d_lsm_max))
                            .v(dp(&ws.d_lsm_sum))
                            .v(0u64)
                            .v(m as i32)
                            .v(self.rank.v0 as i32)
                            .v(self.rank.vn as i32)
                            .v(inv_t),
                    )?;
                }
                k.launch(
                    "mg_extract_row_top64",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.logits))
                        .v(0u64)
                        .v(dp(&ws.d_top_vals))
                        .v(dp(&ws.d_top_ids))
                        .v(0u64)
                        .v(m as i32)
                        .v(self.rank.v0 as i32)
                        .v(self.rank.vn as i32)
                        .v(max_k as i32),
                )?;
            }
            k.sync()?;
            let mut h_vals = vec![-3.4028235e38f32; m * 64];
            let mut h_ids = vec![0i32; m * 64];
            let mut h_max = vec![-3.4028235e38f32; m];
            let mut h_sum = vec![0.0f32; m];
            if self.rank.vn > 0 {
                k.dtoh_into(dp(&ws.d_top_vals), &mut h_vals)?;
                k.dtoh_into(dp(&ws.d_top_ids), &mut h_ids)?;
                if top_p_sub1 {
                    k.dtoh_into(dp(&ws.d_lsm_max), &mut h_max)?;
                    k.dtoh_into(dp(&ws.d_lsm_sum), &mut h_sum)?;
                }
            }
            let (mut out, global_max, global_sum) = if let Some(tp) = &self.tp {
                let mut my_pack = Vec::with_capacity(m * (max_k * 2 + if top_p_sub1 { 2 } else { 0 }));
                for r in 0..m {
                    if top_p_sub1 {
                        my_pack.push(h_max[r]);
                        my_pack.push(h_sum[r]);
                    }
                    for j in 0..max_k {
                        my_pack.push(h_vals[r * 64 + j]);
                        my_pack.push(f32::from_bits(h_ids[r * 64 + j] as u32));
                    }
                }
                let gathered = tp.x.all_gather_f32_host(&self.dev, &my_pack)?;
                let stride = m * (max_k * 2 + if top_p_sub1 { 2 } else { 0 });
                let row_floats = max_k * 2 + if top_p_sub1 { 2 } else { 0 };
                let mut out = Vec::with_capacity(m);
                let mut gmax = vec![-3.4028235e38f32; m];
                let mut gsum = vec![0.0f32; m];
                for r in 0..m {
                    let mut cands = Vec::with_capacity(self.rank.world * max_k);
                    let mut rm = -3.4028235e38f32;
                    for rk in 0..self.rank.world {
                        let base = rk * stride + r * row_floats;
                        if top_p_sub1 {
                            rm = rm.max(gathered[base]);
                        }
                        let cbase = base + if top_p_sub1 { 2 } else { 0 };
                        for j in 0..max_k {
                            let val = gathered[cbase + 2 * j];
                            let id = gathered[cbase + 2 * j + 1].to_bits();
                            if id < self.cfg.text.vocab_size as u32 {
                                cands.push((val, id));
                            }
                        }
                    }
                    if top_p_sub1 {
                        let inv_t = 1.0f32 / temps[r].max(1e-5);
                        let mut rs = 0.0f32;
                        for rk in 0..self.rank.world {
                            let base = rk * stride + r * row_floats;
                            let sm = gathered[base];
                            let ss = gathered[base + 1];
                            if ss > 0.0 {
                                rs += ss * ((sm - rm) * inv_t).exp();
                            }
                        }
                        gmax[r] = rm;
                        gsum[r] = rs;
                    }
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
                    let kr = if top_p_sub1 && (top_ks[r] == 0 || top_ks[r] > 64) {
                        64
                    } else if temps[r] <= 1e-5 || top_ks[r] <= 1 {
                        1
                    } else {
                        top_ks[r]
                    };
                    cands.truncate(kr);
                    out.push(cands);
                }
                (out, gmax, gsum)
            } else {
                let mut out = Vec::with_capacity(m);
                for r in 0..m {
                    let kr = if top_p_sub1 && (top_ks[r] == 0 || top_ks[r] > 64) {
                        64
                    } else if temps[r] <= 1e-5 || top_ks[r] <= 1 {
                        1
                    } else {
                        top_ks[r]
                    };
                    let mut cands = Vec::with_capacity(kr);
                    for j in 0..kr {
                        cands.push((h_vals[r * 64 + j], h_ids[r * 64 + j] as u32));
                    }
                    out.push(cands);
                }
                (out, h_max, h_sum)
            };

            if !top_p_sub1 {
                return Ok(out);
            }
            let ps = top_ps.unwrap();
            let mut miss_rows = Vec::new();
            for r in 0..m {
                if temps[r] <= 1e-5 || (top_ks[r] > 0 && top_ks[r] <= 64) {
                    continue;
                }
                let inv_t = 1.0f32 / temps[r].max(1e-5);
                let gmax = global_max[r];
                let gsum = global_sum[r];
                if gsum <= 0.0 || out[r].is_empty() {
                    miss_rows.push(r);
                    continue;
                }
                let s64: f32 = out[r]
                    .iter()
                    .filter(|&&(v, _)| v > -1e37f32)
                    .map(|&(v, _)| ((v - gmax) * inv_t).exp())
                    .sum();
                let cov = s64 / gsum;
                let mp = min_ps.map_or(0.0, |m| m[r]);
                let last_ok = if mp > 0.0 && out[r].len() == 64 {
                    ((out[r][63].0 - out[r][0].0) * inv_t).exp() < mp
                } else {
                    true
                };
                if !(cov >= ps[r] && last_ok) {
                    miss_rows.push(r);
                }
            }
            if miss_rows.is_empty() {
                return Ok(out);
            }

            // Fast GPU histogram-cutoff nucleus collection for uncovered rows (eliminates 13 MB D2H + 202K CPU sort).
            if miss_rows.len() <= ws.d_nuc_rows.len() {
                let nm = miss_rows.len();
                let mut h_rows_i32 = Vec::with_capacity(nm);
                let mut h_gmax = Vec::with_capacity(nm);
                let mut h_invt = Vec::with_capacity(nm);
                for &r in &miss_rows {
                    h_rows_i32.push(r as i32);
                    h_gmax.push(global_max[r]);
                    h_invt.push(1.0f32 / temps[r].max(1e-5));
                }
                k.htod_async(&h_rows_i32, dp(&ws.d_nuc_rows))?;
                k.htod_async(&h_gmax, dp(&ws.d_nuc_gmax))?;
                k.htod_async(&h_invt, dp(&ws.d_nuc_invt))?;
                if self.rank.vn > 0 {
                    k.launch(
                        "mg_nucleus_bins",
                        (nm as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.logits))
                            .v(dp(&ws.d_nuc_rows))
                            .v(dp(&ws.d_nuc_gmax))
                            .v(dp(&ws.d_nuc_invt))
                            .v(dp(&ws.d_nuc_bins))
                            .v(nm as i32)
                            .v(self.rank.vn as i32),
                    )?;
                }
                if let Some(tp) = &self.tp {
                    tp.x.all_reduce_f32(&self.dev, dp(&ws.d_nuc_bins), nm * 256)?;
                }
                k.sync()?;
                let mut h_bins = vec![0.0f32; nm * 256];
                if self.rank.vn > 0 || self.tp.is_some() {
                    k.dtoh_into(dp(&ws.d_nuc_bins), &mut h_bins)?;
                }

                let mut h_thresh = Vec::with_capacity(nm);
                let mut within_range = vec![true; nm];
                for (bi, &r) in miss_rows.iter().enumerate() {
                    let gmax = global_max[r];
                    let gsum = global_sum[r];
                    let need = (ps[r] * gsum * 1.0002).min(gsum);
                    let mut acc = 0.0f32;
                    let mut b_cut = 255usize;
                    for b in 0..255 {
                        acc += h_bins[bi * 256 + b];
                        if acc >= need {
                            b_cut = b;
                            break;
                        }
                    }
                    if b_cut >= 255 {
                        within_range[bi] = false;
                        h_thresh.push(f32::MAX);
                    } else {
                        let mut th = gmax - ((b_cut + 1) as f32) * 0.0625 * temps[r].max(1e-5) - 1e-4;
                        let mp = min_ps.map_or(0.0, |v| v[r]);
                        if mp > 0.0 {
                            th = th.max(gmax + mp.ln() * temps[r].max(1e-5) - 1e-4);
                        }
                        h_thresh.push(th);
                    }
                }
                k.htod_async(&h_thresh, dp(&ws.d_nuc_thresh))?;
                if self.rank.vn > 0 {
                    k.launch(
                        "mg_collect_above_thresh",
                        (nm as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws.logits))
                            .v(dp(&ws.d_nuc_rows))
                            .v(dp(&ws.d_nuc_thresh))
                            .v(dp(&ws.d_nuc_vals))
                            .v(dp(&ws.d_nuc_ids))
                            .v(dp(&ws.d_nuc_cnt))
                            .v(ws.nuc_cap as i32)
                            .v(nm as i32)
                            .v(self.rank.v0 as i32)
                            .v(self.rank.vn as i32),
                    )?;
                }
                k.sync()?;
                let mut h_cnt = vec![0i32; nm];
                if self.rank.vn > 0 {
                    k.dtoh_into(dp(&ws.d_nuc_cnt), &mut h_cnt)?;
                }
                let max_c = h_cnt.iter().copied().max().unwrap_or(0).max(0) as usize;
                let mut h_nvals = if max_c > 0 && self.rank.vn > 0 {
                    let mut v = vec![0.0f32; nm * ws.nuc_cap];
                    k.dtoh_into(dp(&ws.d_nuc_vals), &mut v)?;
                    v
                } else {
                    Vec::new()
                };
                let mut h_nids = if max_c > 0 && self.rank.vn > 0 {
                    let mut v = vec![0i32; nm * ws.nuc_cap];
                    k.dtoh_into(dp(&ws.d_nuc_ids), &mut v)?;
                    v
                } else {
                    Vec::new()
                };

                let mut all_resolved = true;
                let mut unresolved = Vec::new();
                if let Some(tp) = &self.tp {
                    // Exchange per-row overflow flags and compact candidate pairs via all_gather.
                    let mut send = vec![0.0f32; nm * (1 + ws.nuc_cap * 2)];
                    for bi in 0..nm {
                        let cnt = if within_range[bi] { h_cnt[bi].max(0) as usize } else { ws.nuc_cap + 1 };
                        send[bi * (1 + ws.nuc_cap * 2)] = cnt as f32;
                        if cnt <= ws.nuc_cap && self.rank.vn > 0 {
                            let sb = bi * ws.nuc_cap;
                            let db = bi * (1 + ws.nuc_cap * 2) + 1;
                            for j in 0..cnt {
                                send[db + 2 * j] = h_nvals[sb + j];
                                send[db + 2 * j + 1] = f32::from_bits(h_nids[sb + j] as u32);
                            }
                        }
                    }
                    let stride = send.len();
                    let gathered = tp.x.all_gather_f32_host(&self.dev, &send)?;
                    for (bi, &r) in miss_rows.iter().enumerate() {
                        let mut ok_row = within_range[bi];
                        let mut row_cands = Vec::new();
                        for rk in 0..self.rank.world {
                            let rb = rk * stride + bi * (1 + ws.nuc_cap * 2);
                            let cnt = gathered[rb] as usize;
                            if cnt > ws.nuc_cap {
                                ok_row = false;
                                break;
                            }
                            for j in 0..cnt {
                                row_cands.push((gathered[rb + 1 + 2 * j], gathered[rb + 1 + 2 * j + 1].to_bits()));
                            }
                        }
                        if ok_row && !row_cands.is_empty() {
                            row_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
                            out[r] = row_cands;
                        } else {
                            all_resolved = false;
                            unresolved.push(r);
                        }
                    }
                } else {
                    for (bi, &r) in miss_rows.iter().enumerate() {
                        let cnt = h_cnt[bi].max(0) as usize;
                        if within_range[bi] && cnt > 0 && cnt <= ws.nuc_cap {
                            let sb = bi * ws.nuc_cap;
                            let mut row_cands: Vec<(f32, u32)> = (0..cnt)
                                .map(|j| (h_nvals[sb + j], h_nids[sb + j] as u32))
                                .collect();
                            row_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
                            out[r] = row_cands;
                        } else {
                            all_resolved = false;
                            unresolved.push(r);
                        }
                    }
                }
                let _ = (&mut h_nvals, &mut h_nids);
                if all_resolved {
                    return Ok(out);
                }
                // Rare flat-logit fallback: only re-solve the specific `unresolved` rows.
                let full_logits = self.gather_full_logits_rows(ws, m)?;
                let v_tot = self.cfg.text.vocab_size;
                for &r in &unresolved {
                    let row = &full_logits[r * v_tot..(r + 1) * v_tot];
                    let gmax = global_max[r];
                    let need = ps[r] * global_sum[r];
                    let inv_t = 1.0f32 / temps[r].max(1e-5);
                    let mut pairs: Vec<(f32, u32)> = row
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v > -1e37f32)
                        .map(|(i, &v)| (v, i as u32))
                        .collect();
                    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
                    let mut acc = 0.0f32;
                    let mut keep = pairs.len();
                    for (j, &(v, _)) in pairs.iter().enumerate() {
                        acc += ((v - gmax) * inv_t).exp();
                        if acc >= need {
                            keep = (j + 1).max(1);
                            break;
                        }
                    }
                    pairs.truncate(keep);
                    out[r] = pairs;
                }
                return Ok(out);
            }
        }

        let full_logits = self.gather_full_logits_rows(ws, m)?;
        let v_tot = self.cfg.text.vocab_size;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let row = &full_logits[r * v_tot..(r + 1) * v_tot];
            let kr = if temps[r] <= 1e-5 || top_ks[r] == 1 {
                1
            } else if top_ks[r] == 0 {
                v_tot
            } else {
                top_ks[r].min(v_tot)
            };
            let mut idxs: Vec<u32> = (0..v_tot as u32).collect();
            if kr < v_tot {
                idxs.select_nth_unstable_by(kr, |&a, &b| {
                    row[b as usize]
                        .partial_cmp(&row[a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
            }
            let mut cands: Vec<(f32, u32)> = idxs[..kr].iter().map(|&i| (row[i as usize], i)).collect();
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
            out.push(cands);
        }
        Ok(out)
    }

    pub fn gather_full_logits_rows(&self, ws: &Work, m: usize) -> Result<Vec<f32>> {
        let k = MuseKernels::global(&self.dev)?;
        k.sync()?;
        let vn = self.rank.vn;
        let mut local_logits = vec![0.0f32; m * vn];
        if vn > 0 {
            k.dtoh_into(dp(&ws.logits), &mut local_logits)?;
        }
        if let Some(tp) = &self.tp {
            let v_tot = self.cfg.text.vocab_size;
            let max_vn = (0..self.rank.world)
                .map(|rk| crate::muse_glimmer::tp::shard::vocab_range(v_tot, self.rank.world, rk).map_or(0, |(_, x)| x))
                .max()
                .unwrap_or(vn);
            let mut padded = vec![-3.4028235e38f32; m * max_vn];
            for r in 0..m {
                padded[r * max_vn..r * max_vn + vn].copy_from_slice(&local_logits[r * vn..(r + 1) * vn]);
            }
            let gathered = tp.x.all_gather_f32_host(&self.dev, &padded)?;
            let mut full = vec![-3.4028235e38f32; m * v_tot];
            for rk in 0..self.rank.world {
                let (rv0, rvn) = crate::muse_glimmer::tp::shard::vocab_range(v_tot, self.rank.world, rk)?;
                let g_base = rk * m * max_vn;
                for r in 0..m {
                    full[r * v_tot + rv0..r * v_tot + rv0 + rvn]
                        .copy_from_slice(&gathered[g_base + r * max_vn..g_base + r * max_vn + rvn]);
                }
            }
            Ok(full)
        } else {
            Ok(local_logits)
        }
    }

    pub fn extract_top16_for_df2(&self, ws: &Work, m: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let temps = vec![1.0f32; m];
        let top_ks = vec![16usize; m];
        self.extract_row_candidates(ws, m, &temps, &top_ks)
    }

    pub fn sample_last_row(
        &self,
        ws: &Work,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<u32> {
        if temperature > 1e-5 && top_k == 0 && (top_p <= 0.0 || top_p >= 1.0) && min_p <= 0.0 {
            let k = MuseKernels::global(&self.dev)?;
            if self.rank.vn > 0 {
                k.launch(
                    "mg_gumbel_sample_rows",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws.logits))
                        .v(seed)
                        .v(pos0 as i32)
                        .v(1.0f32 / temperature)
                        .v(dp(&ws.d_lsm_max))
                        .v(dp(&ws.d_top_ids))
                        .v(1i32)
                        .v(self.rank.v0 as i32)
                        .v(self.rank.vn as i32),
                )?;
            }
            k.sync()?;
            let mut sc = [-3.4028235e38f32; 1];
            let mut id = [0i32; 1];
            if self.rank.vn > 0 {
                k.dtoh_into(dp(&ws.d_lsm_max), &mut sc)?;
                k.dtoh_into(dp(&ws.d_top_ids), &mut id)?;
            }
            if let Some(tp) = &self.tp {
                let gathered = tp.x.all_gather_f32_host(&self.dev, &[sc[0], f32::from_bits(id[0] as u32)])?;
                let mut best_v = -3.4028235e38f32;
                let mut best_id = 0u32;
                for rk in 0..self.rank.world {
                    let v = gathered[rk * 2];
                    let tid = gathered[rk * 2 + 1].to_bits();
                    if tid < self.cfg.text.vocab_size as u32 && (v > best_v || (v == best_v && tid < best_id)) {
                        best_v = v;
                        best_id = tid;
                    }
                }
                return Ok(best_id);
            }
            return Ok(id[0] as u32);
        }
        let cands = self.extract_row_candidates_with_bounds(
            ws,
            1,
            &[temperature],
            &[top_k],
            Some(&[top_p]),
            Some(&[min_p]),
        )?;
        let probs = build_nucleus_probs(&cands[0], temperature, min_p, top_p);
        if temperature <= 1e-5 || probs.len() <= 1 {
            return Ok(probs[0].0);
        }
        Ok(draw_categorical(&probs, uniform01(seed, pos0, 0)))
    }

    pub fn collect_logprob_row(&self, ws: &Work, row: usize, chosen: u32, top_n: usize) -> Result<crate::request_opts::TokenLogprob> {
        let m = row + 1;
        let k_top = top_n.clamp(1, 20).min(self.cfg.text.vocab_size);
        let k = MuseKernels::global(&self.dev)?;
        let mut h_chosen_id = vec![0u32; m];
        h_chosen_id[row] = chosen;
        k.htod_async(&h_chosen_id, dp(&ws.d_drafts))?;
        if self.rank.vn > 0 {
            k.launch(
                "mg_log_softmax_stats",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(dp(&ws.d_drafts))
                    .v(dp(&ws.d_lsm_max))
                    .v(dp(&ws.d_lsm_sum))
                    .v(dp(&ws.d_lsm_chosen))
                    .v(m as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32)
                    .v(1.0f32),
            )?;
            k.launch(
                "mg_extract_row_top64",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(0u64)
                    .v(dp(&ws.d_top_vals))
                    .v(dp(&ws.d_top_ids))
                    .v(0u64)
                    .v(m as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32)
                    .v(k_top as i32),
            )?;
        }
        k.sync()?;
        let mut h_max = vec![-3.4028235e38f32; m];
        let mut h_sum = vec![0.0f32; m];
        let mut h_ch = vec![-3.4028235e38f32; m];
        let mut h_vals = vec![-3.4028235e38f32; m * 64];
        let mut h_ids = vec![0i32; m * 64];
        if self.rank.vn > 0 {
            k.dtoh_into(dp(&ws.d_lsm_max), &mut h_max)?;
            k.dtoh_into(dp(&ws.d_lsm_sum), &mut h_sum)?;
            k.dtoh_into(dp(&ws.d_lsm_chosen), &mut h_ch)?;
            k.dtoh_into(dp(&ws.d_top_vals), &mut h_vals)?;
            k.dtoh_into(dp(&ws.d_top_ids), &mut h_ids)?;
        }
        let rbase = row * 64;
        if let Some(tp) = &self.tp {
            let mut my_pack = Vec::with_capacity(3 + k_top * 2);
            my_pack.push(h_max[row]);
            my_pack.push(h_sum[row]);
            my_pack.push(h_ch[row]);
            for j in 0..k_top {
                my_pack.push(h_vals[rbase + j]);
                my_pack.push(f32::from_bits(h_ids[rbase + j] as u32));
            }
            let gathered = tp.x.all_gather_f32_host(&self.dev, &my_pack)?;
            let rlen = 3 + k_top * 2;
            let mut g_max = -3.4028235e38f32;
            let mut g_ch = -3.4028235e38f32;
            for rk in 0..self.rank.world {
                let b = rk * rlen;
                g_max = g_max.max(gathered[b]);
                g_ch = g_ch.max(gathered[b + 2]);
            }
            let mut g_sum = 0.0f32;
            let mut cands = Vec::with_capacity(self.rank.world * k_top);
            for rk in 0..self.rank.world {
                let b = rk * rlen;
                let rm = gathered[b];
                let rs = gathered[b + 1];
                if rs > 0.0 {
                    g_sum += rs * (rm - g_max).exp();
                }
                for j in 0..k_top {
                    let v = gathered[b + 3 + 2 * j];
                    let tid = gathered[b + 3 + 2 * j + 1].to_bits();
                    if tid < self.cfg.text.vocab_size as u32 {
                        cands.push((v, tid));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(k_top);
            let lse = g_max + g_sum.max(1e-30).ln();
            let top = cands.into_iter().map(|(v, id)| (id, v - lse)).collect();
            return Ok(crate::request_opts::TokenLogprob { token_id: chosen, logprob: g_ch - lse, top });
        }
        let lse = h_max[row] + h_sum[row].max(1e-30).ln();
        let top = (0..k_top).map(|j| (h_ids[rbase + j] as u32, h_vals[rbase + j] - lse)).collect();
        Ok(crate::request_opts::TokenLogprob { token_id: chosen, logprob: h_ch[row] - lse, top })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lids: &[usize],
        ids: &[u32],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<Vec<u32>> {
        self.forward_lanes_batched_opts(ws, lanes, lids, ids, temps, top_ps, min_ps, top_ks, seeds, pen, schema_mask, &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched_opts(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lids: &[usize],
        ids: &[u32],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
        ban_pairs: &[(i32, u32)],
    ) -> Result<Vec<u32>> {
        let b = lids.len();
        ensure!(b > 0 && b <= MAX_VERIFY && ids.len() == b, "muse forward_lanes_batched invalid B={b}");
        let row_pos: Vec<i32> = lids.iter().map(|&lid| lanes[lid].pos as i32).collect();
        let row_lane: Vec<i32> = lids.iter().map(|&lid| lanes[lid].lane_id as i32).collect();
        let slab = Arc::clone(&lanes[lids[0]].slab);

        self.run_forward(ws, &slab, ids, &row_pos, &row_lane, None, b, None)?;
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;
        for (r, &lid) in lids.iter().enumerate() {
            k.dtod_async(dp(&lanes[lid].last_hidden), dp(&ws.h) + ((r * d * 2) as u64), d * 2)?;
            lanes[lid].pos += 1;
        }
        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        if let Some((words, nw, flags)) = schema_mask {
            self.apply_schema_mask(ws, b, words, nw, flags)?;
        }
        if !ban_pairs.is_empty() {
            self.ban_tokens_rows(ws, ban_pairs)?;
        }
        let cands = self.extract_row_candidates_with_bounds(ws, b, temps, top_ks, Some(top_ps), Some(min_ps))?;
        let mut toks = Vec::with_capacity(b);
        for r in 0..b {
            let probs = build_nucleus_probs(&cands[r], temps[r], min_ps[r], top_ps[r]);
            let tok = if temps[r] <= 1e-5 || probs.len() <= 1 {
                probs[0].0
            } else {
                draw_categorical(&probs, uniform01(seeds[r], lanes[lids[r]].pos, 0))
            };
            toks.push(tok);
        }
        Ok(toks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        q_cands: Option<&[Vec<(u32, f32)>]>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
    ) -> Result<VerifyOut> {
        self.verify_and_commit_opts(
            ws, lane, p0, ids, q_cands, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen, schema_mask, &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit_opts(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        q_cands: Option<&[Vec<(u32, f32)>]>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
        ban_pairs: &[(i32, u32)],
    ) -> Result<VerifyOut> {
        let m = ids.len();
        ensure!(m >= 2 && m <= MAX_VERIFY, "muse verify_and_commit m={m}");
        let drafts = &ids[1..];
        let k_drafts = drafts.len();
        lane.pos = p0;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        let captured_graph = self.run_forward(ws, &lane.slab, ids, &row_pos, &row_lane, Some(lane.lane_id), m, None)?;

        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        if let Some((words, nw, flags)) = schema_mask {
            self.apply_schema_mask(ws, m, words, nw, flags)?;
        }
        if !ban_pairs.is_empty() {
            self.ban_tokens_rows(ws, ban_pairs)?;
        }

        let eos = &self.cfg.text.eos_token_ids;
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;

        // GPU-native 144B D2H verify path (TP=1, deterministic-q OR greedy/top_k==1, T==0 and T>0!)
        let gpu_fast_ok = self.tp.is_none()
            && (q_cands.is_none() || temperature <= 1e-5 || top_k == 1)
            && eos.len() <= 4
            && (temperature <= 1e-5 || (top_k > 0 && top_k <= 64));
        if gpu_fast_ok {
            let k_lim = if temperature <= 1e-5 || top_k <= 1 { 1 } else { top_k.clamp(1, 64) };
            k.htod_async(drafts, dp(&ws.d_drafts))?;
            k.launch(
                "mg_extract_row_top64",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(0u64)
                    .v(dp(&ws.d_top_vals))
                    .v(dp(&ws.d_top_ids))
                    .v(0u64)
                    .v(m as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32)
                    .v(k_lim as i32),
            )?;
            let eos0 = *eos.first().unwrap_or(&u32::MAX);
            let eos1 = *eos.get(1).unwrap_or(&u32::MAX);
            let eos2 = *eos.get(2).unwrap_or(&u32::MAX);
            let eos3 = *eos.get(3).unwrap_or(&u32::MAX);
            k.launch(
                "mg_verify_top64_gpu",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.d_top_vals))
                    .v(dp(&ws.d_top_ids))
                    .v(dp(&ws.d_drafts))
                    .v(dp(&ws.d_verify_out))
                    .v(m as i32)
                    .v(temperature)
                    .v(top_p)
                    .v(min_p)
                    .v(k_lim as i32)
                    .v(seed)
                    .v(pos0 as i32)
                    .v(rem_new as i32)
                    .v(i32::from(spec_verify_block_enabled()))
                    .v(eos0)
                    .v(eos1)
                    .v(eos2)
                    .v(eos3)
                    .v(eos.len() as i32),
            )?;
            k.sync()?;
            let mut vout = [0u32; 36];
            k.dtoh_into(dp(&ws.d_verify_out), &mut vout)?;
            let accepted = vout[0] as usize;
            let bonus = vout[1];
            let elen = (vout[2] as usize).min(m);
            let hit_stop = vout[3] != 0;
            let emitted = vout[4..4 + elen].to_vec();
            let kept_rows = if hit_stop { emitted.len().min(m) } else { (accepted + 1).min(m) }.max(1);
            k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64), d * 2)?;
            lane.pos = p0 + kept_rows;
            return Ok(VerifyOut { drafted: k_drafts, accepted, bonus, emitted, hit_stop, captured_graph });
        }

        // Exact full-vocab unfiltered Gumbel-max + log-softmax Z fast path (`top_k==0 && top_p>=1.0 && min_p<=0.0`)
        if self.tp.is_none()
            && q_cands.is_none()
            && temperature > 1e-5
            && top_k == 0
            && (top_p <= 0.0 || top_p >= 1.0)
            && min_p <= 0.0
        {
            let inv_t = 1.0f32 / temperature;
            k.htod_async(drafts, dp(&ws.d_drafts))?;
            k.launch(
                "mg_log_softmax_stats",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(dp(&ws.d_drafts))
                    .v(dp(&ws.d_lsm_max))
                    .v(dp(&ws.d_lsm_sum))
                    .v(dp(&ws.d_lsm_chosen))
                    .v(m as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32)
                    .v(inv_t),
            )?;
            k.launch(
                "mg_gumbel_sample_rows",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&ws.logits))
                    .v(seed)
                    .v(pos0 as i32)
                    .v(inv_t)
                    .v(dp(&ws.d_top_vals))
                    .v(dp(&ws.d_draft_logits))
                    .v(m as i32)
                    .v(self.rank.v0 as i32)
                    .v(self.rank.vn as i32),
            )?;
            k.sync()?;
            let mut h_max = vec![0.0f32; m];
            let mut h_sum = vec![0.0f32; m];
            let mut h_dl = vec![0.0f32; m];
            let mut h_gumbel_id = vec![0i32; m];
            k.dtoh_into(dp(&ws.d_lsm_max), &mut h_max)?;
            k.dtoh_into(dp(&ws.d_lsm_sum), &mut h_sum)?;
            k.dtoh_into(dp(&ws.d_lsm_chosen), &mut h_dl)?;
            k.dtoh_into(dp(&ws.d_draft_logits), &mut h_gumbel_id)?;

            let mut p_d = vec![0.0f32; k_drafts];
            for r in 0..k_drafts {
                if h_dl[r] > -1e37f32 && h_sum[r] > 0.0 {
                    p_d[r] = (((h_dl[r] - h_max[r]) * inv_t).exp() / h_sum[r]).clamp(0.0, 1.0);
                }
            }
            let block_on = spec_verify_block_enabled() && k_drafts >= 2;
            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(m);
            let mut bonus = ids[0];
            let mut hit_stop = false;
            if block_on {
                let mut tau = 0usize;
                let mut p_prod = 1.0f32;
                for i in 1..=k_drafts {
                    p_prod = (p_prod * p_d[i - 1]).min(1.0);
                    if p_prod <= 0.0 {
                        break;
                    }
                    let thresh = if i < k_drafts {
                        let ex = (p_prod * (1.0 - p_d[i])).max(0.0);
                        let denom = ex + (1.0 - p_prod);
                        if ex > 0.0 && denom > 0.0 { (ex / denom).min(1.0) } else { 0.0 }
                    } else {
                        p_prod
                    };
                    if thresh > 0.0 && uniform01(seed, pos0 + i - 1, 2) < thresh {
                        tau = i;
                    }
                }
                for &d_tok in &drafts[..tau] {
                    accepted += 1;
                    emitted.push(d_tok);
                    bonus = d_tok;
                    if eos.contains(&d_tok) || emitted.len() >= rem_new {
                        hit_stop = true;
                        break;
                    }
                }
                if !hit_stop {
                    let chosen = if tau == k_drafts {
                        h_gumbel_id[k_drafts] as u32
                    } else {
                        // Draw residual token excluding `drafts[tau]` using Gumbel sample if != drafts[tau], else top non-draft fallback.
                        let cand = h_gumbel_id[tau] as u32;
                        if cand != drafts[tau] {
                            cand
                        } else {
                            self.sample_residual_full_row(ws, tau, drafts[tau], temperature, seed, pos0 + tau)?
                        }
                    };
                    bonus = chosen;
                    emitted.push(chosen);
                    if eos.contains(&chosen) || emitted.len() >= rem_new {
                        hit_stop = true;
                    }
                }
            } else {
                for r in 0..m {
                    if r < k_drafts {
                        let d_tok = drafts[r];
                        if uniform01(seed, pos0 + r, 0) < p_d[r] {
                            accepted += 1;
                            emitted.push(d_tok);
                            bonus = d_tok;
                            if eos.contains(&d_tok) || emitted.len() >= rem_new {
                                hit_stop = true;
                                break;
                            }
                        } else {
                            let cand = h_gumbel_id[r] as u32;
                            let chosen = if cand != d_tok {
                                cand
                            } else {
                                self.sample_residual_full_row(ws, r, d_tok, temperature, seed, pos0 + r)?
                            };
                            bonus = chosen;
                            emitted.push(chosen);
                            if eos.contains(&chosen) || emitted.len() >= rem_new {
                                hit_stop = true;
                            }
                            break;
                        }
                    } else {
                        let chosen = h_gumbel_id[r] as u32;
                        bonus = chosen;
                        emitted.push(chosen);
                        if eos.contains(&chosen) || emitted.len() >= rem_new {
                            hit_stop = true;
                        }
                    }
                }
            }
            let kept_rows = if hit_stop { emitted.len().min(m) } else { (accepted + 1).min(m) }.max(1);
            k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64), d * 2)?;
            lane.pos = p0 + kept_rows;
            return Ok(VerifyOut { drafted: k_drafts, accepted, bonus, emitted, hit_stop, captured_graph });
        }

        let temps = vec![temperature; m];
        let top_ks = vec![top_k; m];
        let top_ps = vec![top_p; m];
        let min_ps = vec![min_p; m];
        let cands = self.extract_row_candidates_with_bounds(ws, m, &temps, &top_ks, Some(&top_ps), Some(&min_ps))?;

        let mut out = self.verify_slice_from_cands(
            ids[0],
            drafts,
            &cands,
            q_cands,
            temperature,
            top_p,
            min_p,
            seed,
            pos0,
            rem_new,
            captured_graph,
        );
        let kept_rows = if out.hit_stop { out.emitted.len().min(m) } else { (out.accepted + 1).min(m) }.max(1);
        k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64), d * 2)?;
        lane.pos = p0 + kept_rows;
        out.captured_graph = captured_graph;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_slice_from_cands(
        &self,
        anchor: u32,
        drafts: &[u32],
        cands: &[Vec<(f32, u32)>],
        q_cands: Option<&[Vec<(u32, f32)>]>,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        captured_graph: bool,
    ) -> VerifyOut {
        let m = cands.len();
        let k_drafts = drafts.len();
        let eos = &self.cfg.text.eos_token_ids;
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut bonus = anchor;
        let mut hit_stop = false;

        if temperature > 1e-5 && k_drafts >= 2 && spec_verify_block_enabled() {
            let p_dists: Vec<Vec<(u32, f32)>> = (0..m)
                .map(|r| build_nucleus_probs(&cands[r], temperature, min_p, top_p))
                .collect();
            let lookup_q = |r: usize, d_tok: u32, id: u32| -> f32 {
                if let Some(qc) = q_cands.and_then(|q| q.get(r)) {
                    qc.iter().filter(|&&(cid, _)| cid == id).map(|&(_, v)| v).sum()
                } else if id == d_tok {
                    1.0
                } else {
                    0.0
                }
            };
            let mut tau = 0usize;
            let mut p_tau = 1.0f32;
            let mut p_prod = 1.0f32;
            for i in 1..=k_drafts {
                let col = i - 1;
                let d_tok = drafts[col];
                let pd = p_dists[col].iter().find(|&&(id, _)| id == d_tok).map_or(0.0, |&(_, v)| v);
                let qd = lookup_q(col, d_tok, d_tok);
                p_prod = if qd > 0.0 && pd > 0.0 { (p_prod * pd / qd).min(1.0) } else { 0.0 };
                if p_prod <= 0.0 {
                    break;
                }
                let thresh = if i < k_drafts {
                    let nd = drafts[i];
                    let ex: f32 = p_dists[i]
                        .iter()
                        .filter(|&&(_, pv)| pv > 0.0)
                        .map(|&(id, pv)| (p_prod * pv - lookup_q(i, nd, id)).max(0.0))
                        .sum();
                    let denom = ex + (1.0 - p_prod);
                    if ex > 0.0 && denom > 0.0 { (ex / denom).min(1.0) } else { 0.0 }
                } else {
                    p_prod
                };
                if thresh > 0.0 && uniform01(seed, pos0 + col, 2) < thresh {
                    tau = i;
                    p_tau = p_prod;
                }
            }
            for &d_tok in &drafts[..tau] {
                accepted += 1;
                emitted.push(d_tok);
                bonus = d_tok;
                if eos.contains(&d_tok) || emitted.len() >= rem_new {
                    hit_stop = true;
                    break;
                }
            }
            if !hit_stop {
                let chosen = if tau == k_drafts {
                    if p_dists[k_drafts].len() <= 1 {
                        p_dists[k_drafts][0].0
                    } else {
                        draw_categorical(&p_dists[k_drafts], uniform01(seed, pos0 + k_drafts, 0))
                    }
                } else {
                    let xd = drafts[tau];
                    let mut res = Vec::with_capacity(p_dists[tau].len());
                    let mut r_sum = 0.0f32;
                    for &(id, pv) in &p_dists[tau] {
                        let qv = lookup_q(tau, xd, id);
                        let diff = (p_tau * pv - qv).max(0.0);
                        if diff > 0.0 {
                            res.push((id, diff));
                            r_sum += diff;
                        }
                    }
                    if r_sum > 1e-12 && r_sum.is_finite() {
                        let target = uniform01(seed, pos0 + tau, 3) * r_sum;
                        let mut acc = 0.0f32;
                        let mut picked = res.last().map_or(p_dists[tau][0].0, |&(id, _)| id);
                        for &(id, v) in &res {
                            acc += v;
                            if target < acc {
                                picked = id;
                                break;
                            }
                        }
                        picked
                    } else {
                        draw_categorical(&p_dists[tau], uniform01(seed, pos0 + tau, 3))
                    }
                };
                bonus = chosen;
                emitted.push(chosen);
                if eos.contains(&chosen) || emitted.len() >= rem_new {
                    hit_stop = true;
                }
            }
        } else {
            for r in 0..m {
                let probs = build_nucleus_probs(&cands[r], temperature, min_p, top_p);
                if r < k_drafts {
                    let d_tok = drafts[r];
                    let row_q = q_cands.and_then(|qc| qc.get(r).map(Vec::as_slice));
                    let (ok, chosen) = if temperature <= 1e-5 || probs.len() <= 1 {
                        let g = probs[0].0;
                        (g == d_tok, g)
                    } else {
                        leviathan_verify_rq(&probs, d_tok, row_q, uniform01(seed, pos0 + r, 0), uniform01(seed, pos0 + r, 1))
                    };
                    if ok {
                        accepted += 1;
                        emitted.push(d_tok);
                        bonus = d_tok;
                        if eos.contains(&d_tok) || emitted.len() >= rem_new {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        bonus = chosen;
                        emitted.push(chosen);
                        if eos.contains(&chosen) || emitted.len() >= rem_new {
                            hit_stop = true;
                        }
                        break;
                    }
                } else {
                    let chosen = if temperature <= 1e-5 || probs.len() <= 1 {
                        probs[0].0
                    } else {
                        draw_categorical(&probs, uniform01(seed, pos0 + r, 0))
                    };
                    bonus = chosen;
                    emitted.push(chosen);
                    if eos.contains(&chosen) || emitted.len() >= rem_new {
                        hit_stop = true;
                    }
                }
            }
        }
        VerifyOut { drafted: k_drafts, accepted, bonus, emitted, hit_stop, captured_graph }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_batched_packed_and_commit(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lids: &[usize],
        p0s: &[usize],
        ids: &[u32],
        r_per_lane: usize,
        q_cands: &[Option<Vec<Vec<(u32, f32)>>>],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        pos0s: &[usize],
        rem_news: &[usize],
        pen: Option<&crate::sampler::SparsePenalties>,
        schema_mask: Option<(&[u32], usize, &[i32])>,
        ban_pairs: &[(i32, u32)],
    ) -> Result<(Vec<VerifyOut>, bool)> {
        let b = lids.len();
        let m = b * r_per_lane;
        ensure!(b >= 2 && r_per_lane >= 2 && m <= MAX_VERIFY && ids.len() == m, "muse packed verify m={m}");
        let mut row_pos = Vec::with_capacity(m);
        let mut row_lane = Vec::with_capacity(m);
        let mut row_temps = Vec::with_capacity(m);
        let mut row_top_ks = Vec::with_capacity(m);
        let mut row_top_ps = Vec::with_capacity(m);
        let mut row_min_ps = Vec::with_capacity(m);
        for (i, &lid) in lids.iter().enumerate() {
            lanes[lid].pos = p0s[i];
            let li = lanes[lid].lane_id as i32;
            for r in 0..r_per_lane {
                row_pos.push((p0s[i] + r) as i32);
                row_lane.push(li);
                row_temps.push(temps[i]);
                row_top_ks.push(top_ks[i]);
                row_top_ps.push(top_ps[i]);
                row_min_ps.push(min_ps[i]);
            }
        }
        let slab = Arc::clone(&lanes[lids[0]].slab);
        let captured_graph = self.run_forward_opts(ws, &slab, ids, &row_pos, &row_lane, r_per_lane, None, m, true, None)?;
        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        if let Some((words, nw, flags)) = schema_mask {
            self.apply_schema_mask(ws, m, words, nw, flags)?;
        }
        if !ban_pairs.is_empty() {
            self.ban_tokens_rows(ws, ban_pairs)?;
        }
        let all_cands = self.extract_row_candidates_with_bounds(
            ws,
            m,
            &row_temps,
            &row_top_ks,
            Some(&row_top_ps),
            Some(&row_min_ps),
        )?;
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;
        let mut outs = Vec::with_capacity(b);
        for (i, &lid) in lids.iter().enumerate() {
            let row0 = i * r_per_lane;
            let drafts = &ids[row0 + 1..row0 + r_per_lane];
            let out = self.verify_slice_from_cands(
                ids[row0],
                drafts,
                &all_cands[row0..row0 + r_per_lane],
                q_cands[i].as_deref(),
                temps[i],
                top_ps[i],
                min_ps[i],
                seeds[i],
                pos0s[i],
                rem_news[i],
                captured_graph,
            );
            let kept_rows = if out.hit_stop { out.emitted.len().min(r_per_lane) } else { (out.accepted + 1).min(r_per_lane) }.max(1);
            k.dtod_async(
                dp(&lanes[lid].last_hidden),
                dp(&ws.h) + (((row0 + kept_rows - 1) * d * 2) as u64),
                d * 2,
            )?;
            lanes[lid].pos = p0s[i] + kept_rows;
            outs.push(out);
        }
        Ok((outs, captured_graph))
    }

    fn sample_residual_full_row(
        &self,
        ws: &Work,
        row: usize,
        exclude_tok: u32,
        temperature: f32,
        seed: u64,
        pos: usize,
    ) -> Result<u32> {
        let full = self.gather_full_logits_rows(ws, row + 1)?;
        let v = self.cfg.text.vocab_size;
        let sl = &full[row * v..(row + 1) * v];
        let inv_t = 1.0f32 / temperature.max(1e-5);
        let max_v = sl
            .iter()
            .enumerate()
            .filter(|&(i, &x)| i != exclude_tok as usize && x > -1e37f32)
            .map(|(_, &x)| x)
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_v.is_finite() {
            return Ok(exclude_tok);
        }
        let mut sum = 0.0f32;
        for (i, &x) in sl.iter().enumerate() {
            if i != exclude_tok as usize && x > -1e37f32 {
                sum += ((x - max_v) * inv_t).exp();
            }
        }
        if sum <= 0.0 {
            return Ok(exclude_tok);
        }
        let target = uniform01(seed, pos, 4) * sum;
        let mut acc = 0.0f32;
        let mut last = exclude_tok;
        for (i, &x) in sl.iter().enumerate() {
            if i != exclude_tok as usize && x > -1e37f32 {
                last = i as u32;
                acc += ((x - max_v) * inv_t).exp();
                if target < acc {
                    return Ok(last);
                }
            }
        }
        Ok(last)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copypf_verify_and_commit(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
    ) -> Result<VerifyOut> {
        let m = ids.len();
        ensure!(m >= 2 && m <= MAX_COPYPF, "muse copypf m={m} out of 2..={MAX_COPYPF}");
        let drafts = &ids[1..];
        let k_drafts = drafts.len();
        lane.pos = p0;
        let row_pos: Vec<i32> = (0..m).map(|i| (p0 + i) as i32).collect();
        let row_lane = vec![lane.lane_id as i32; m];
        self.run_forward(ws, &lane.slab, ids, &row_pos, &row_lane, Some(lane.lane_id), m, None)?;

        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }

        let temps = vec![temperature; m];
        let top_ks = vec![top_k; m];
        let cands = self.extract_row_candidates(ws, m, &temps, &top_ks)?;

        let eos = &self.cfg.text.eos_token_ids;
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut bonus = ids[0];
        let mut hit_stop = false;

        for r in 0..m {
            let probs = build_nucleus_probs(&cands[r], temperature, min_p, top_p);
            if r < k_drafts {
                let d_tok = drafts[r];
                let (ok, chosen) = if temperature <= 1e-5 || probs.len() <= 1 {
                    let g = probs[0].0;
                    (g == d_tok, g)
                } else {
                    let u_acc = uniform01(seed, pos0 + r, 0);
                    let u_res = uniform01(seed, pos0 + r, 1);
                    leviathan_verify_one(&probs, d_tok, u_acc, u_res)
                };
                if ok {
                    accepted += 1;
                    emitted.push(d_tok);
                    bonus = d_tok;
                    if eos.contains(&d_tok) || emitted.len() >= rem_new {
                        hit_stop = true;
                        break;
                    }
                } else {
                    bonus = chosen;
                    emitted.push(chosen);
                    if eos.contains(&chosen) || emitted.len() >= rem_new {
                        hit_stop = true;
                    }
                    break;
                }
            } else {
                let chosen = if temperature <= 1e-5 || probs.len() <= 1 {
                    probs[0].0
                } else {
                    draw_categorical(&probs, uniform01(seed, pos0 + r, 0))
                };
                bonus = chosen;
                emitted.push(chosen);
                if eos.contains(&chosen) || emitted.len() >= rem_new {
                    hit_stop = true;
                }
            }
        }

        let kept_rows = if hit_stop { emitted.len().min(m) } else { (accepted + 1).min(m) };
        let d = self.cfg.text.hidden_size;
        let k = MuseKernels::global(&self.dev)?;
        k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (((kept_rows - 1) * d * 2) as u64), d * 2)?;
        lane.pos = p0 + kept_rows;

        Ok(VerifyOut { drafted: k_drafts, accepted, bonus, emitted, hit_stop, captured_graph: false })
    }

    pub fn read_last_logits_host(&self, ws: &Work, m: usize) -> Result<Vec<f32>> {
        self.gather_full_logits_rows(ws, m)
    }

    pub fn snap_restore_chain(
        &self,
        lane: &mut Lane,
        chain: &[(&prefix::Snap, usize, usize)],
        leaf: &prefix::Snap,
        pos: usize,
    ) -> Result<()> {
        let k = MuseKernels::global(&self.dev)?;
        if let Some(pool) = lane.slab.vmm_pool.as_ref() {
            pool.ensure(lane.lane_id, pos.max(1))?;
        }
        for &(snap, lo, hi) in chain {
            if lo < pos {
                snap.restore_full_rows(k, lane, lo, hi.min(pos))?;
            }
        }
        leaf.restore_leaf(k, lane, pos)
    }

    pub fn kv_heads_uniform(&self) -> bool {
        let w = self.rank.world;
        if w <= 1 {
            return true;
        }
        let first = self.rank.nkv;
        (0..w).all(|r| Rank::new(r, w, &self.cfg).is_ok_and(|rk| rk.nkv == first))
    }

    pub fn ensure_hidraft(&self, ws: &mut Work, n_lanes: usize, max_seq_len: usize) -> Result<()> {
        if ws.hidraft.is_some() {
            return Ok(());
        }
        let full_layers: Vec<usize> = (0..self.cfg.text.num_hidden_layers)
            .filter(|&l| !self.cfg.text.is_sliding(l))
            .collect();
        if full_layers.is_empty() {
            return Ok(());
        }
        let mid_layer = full_layers[full_layers.len() / 2];
        ws.hidraft = Some(crate::hidraft::HidraftTrunkScorer::new_dense(
            &self.dev,
            mid_layer,
            n_lanes.max(1),
            self.rank.nh,
            self.rank.nkv,
            HEAD_DIM,
            max_seq_len,
            MAX_VERIFY,
        )?);
        Ok(())
    }

    /// Reset logical cursor position on a lane without unmapping its `PlanePool` pages.
    ///
    /// VMM page lifecycles belong strictly to `muse_vmm_prepare` / idle eviction / fork;
    /// calling `pool.truncate` here after `muse_vmm_prepare` has mapped `plen` pages at
    /// admission would strip all pages above `floor_extent` before prefill writes them.
    pub fn reset_lane(&self, lane: &mut Lane) -> Result<()> {
        lane.reset();
        Ok(())
    }

    pub fn vmm_fork_from(
        &self,
        lane: &mut Lane,
        src_lane: usize,
        reuse: usize,
        want_rows: usize,
    ) -> Result<(usize, usize)> {
        let k = MuseKernels::global(&self.dev)?;
        let st = k.stream.get();
        let pool = lane
            .slab
            .vmm_pool
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse_glimmer: vmm_fork without lazy pool"))?;
        let plan = pool.alias_fork(src_lane, lane.lane_id, reuse, st)?;
        if let Err(e) = pool.ensure(lane.lane_id, want_rows) {
            pool.alias_rollback(lane.lane_id, &plan, st);
            let _ = pool.truncate(lane.lane_id, 0, st);
            return Err(e);
        }
        if let Err(e) = pool.copy_fork_tail(&plan, st) {
            pool.alias_rollback(lane.lane_id, &plan, st);
            let _ = pool.truncate(lane.lane_id, 0, st);
            return Err(e);
        }
        lane.slab.copy_sliding_lane(k, src_lane, lane.lane_id)?;
        Ok((plan.shared_pages(), plan.copy_bytes()))
    }
}
