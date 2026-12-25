//! `minicpm5::model::kv` — GPU KV Cache Pool supporting:
//!   - `SealKvK4V2` (`3.69 bpw`, `1,888 B / 16-tok block` — DEFAULT; fits 512K & c=32!)
//!   - `SealKvK2V2` (`2.69 bpw`, `1,376 B / 16-tok block`)
//!   - `Bf16` (exact reference)
//!   - Delayed-seal `[Sink-128 | Sealed B=16 | Tail-4096]` with GPU-resident `seal_end_dev[max_lanes]`
//!     (100% CUDA-Graph safe with ZERO recaptures as context seals!)
//!   - Speculative Branch-B slot relocator (`mc5_kv_relocate_slots`)

use crate::kv_vmm::planes::{page_aligned_units, KvBuf, PlanePool};
use crate::minicpm5::config::{MiniCpm5Config, MiniCpm5KvDtype};
use crate::minicpm5::gpu::{KArgs, MiniCpm5Kernels};
use crate::minicpm5::tp::shard::MiniCpm5Rank;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use std::sync::Arc;

pub const SEALKV_SINK_CAP: usize = 128;
pub const SEALKV_TAIL_CAP: usize = 4096;
pub const SEALKV_BLK_TOKS: usize = 16;
pub const SEALKV_SEAL_LAG: usize = 256;
pub const SEALKV_K4V2_BLK_BYTES: usize = 1888;
pub const SEALKV_K2V2_BLK_BYTES: usize = 1376;

/// Exact 1,024-entry Gaussian FP16 LUT for SealKV L=10 Viterbi (reuses verified `ergo` bijection!).
pub fn build_sealkv_lut1024_f16() -> Vec<u16> {
    crate::ergo::model::kv::build_sealkv_lut1024_f16()
}

/// Target `seal_end` position for a sequence of committed length `seq_len`.
#[inline]
pub fn sealkv_target_end(seq_len: usize) -> usize {
    if seq_len < SEALKV_SINK_CAP + SEALKV_SEAL_LAG + SEALKV_BLK_TOKS {
        return SEALKV_SINK_CAP;
    }
    let raw = seq_len - SEALKV_SEAL_LAG;
    let blks = (raw - SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
    SEALKV_SINK_CAP + blks * SEALKV_BLK_TOKS
}

pub enum Mc5LayerKv {
    Bf16 {
        k: KvBuf<u16>, // [max_lanes][kv_cap][nkv * 128]
        v: KvBuf<u16>,
    },
    Nvfp4 {
        k: KvBuf<u8>,  // [max_lanes][kv_cap][nkv * 72]
        v: KvBuf<u8>,
    },
    SealKv {
        k_sink: CudaSlice<u16>,     // [max_lanes][128][nkv * 128]
        v_sink: CudaSlice<u16>,
        k_tail: CudaSlice<u16>,     // [max_lanes][4096][nkv * 128]
        v_tail: CudaSlice<u16>,
        sealed_buf: KvBuf<u8>,      // [max_lanes][max_blocks][nkv * blk_bytes]
    },
}

pub struct MiniCpm5KvPool {
    pub dtype: MiniCpm5KvDtype,
    pub n_layers: usize,
    pub nkv: usize,
    pub max_lanes: usize,
    pub kv_cap: usize,
    pub max_blocks: usize,
    pub seal_lut_f16: Option<CudaSlice<u16>>,
    pub seal_end_host: Vec<i32>,
    pub seal_end_dev: CudaSlice<i32>,
    pub layers: Vec<Mc5LayerKv>,
    pub phys_bytes: usize,
    /// Shared CUDA VMM pool backing positional KV (`Bf16` K/V or `SealKv` `sealed_buf`).
    /// Declared LAST so `layers` drops before `vmm_pool`.
    pub vmm_pool: Option<PlanePool>,
}

impl MiniCpm5KvPool {
    pub fn estimate_bytes(
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> usize {
        let nl = cfg.num_hidden_layers;
        let nkv = rank.kv_hn;
        let hd = cfg.head_dim;
        match dtype {
            MiniCpm5KvDtype::Bf16 => nl * 2 * max_lanes * max_seq_len * nkv * hd * 2,
            MiniCpm5KvDtype::Nvfp4 => nl * 2 * max_lanes * max_seq_len * nkv * 72,
            MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                let blk_bytes = if dtype == MiniCpm5KvDtype::SealKvK4V2 {
                    SEALKV_K4V2_BLK_BYTES
                } else {
                    SEALKV_K2V2_BLK_BYTES
                };
                let max_blks = max_seq_len.saturating_sub(SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKS).max(1);
                let sink = 2 * max_lanes * SEALKV_SINK_CAP * nkv * hd * 2;
                let tail = 2 * max_lanes * SEALKV_TAIL_CAP * nkv * hd * 2;
                let sealed = max_lanes * max_blks * nkv * blk_bytes;
                nl * (sink + tail + sealed)
            }
        }
    }

    /// Estimated UMA boot footprint in bytes (accounts for SealKV sink+tail+sealed or VMM pool size).
    pub fn estimate_boot_bytes(
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
        allow_vmm: bool,
    ) -> u64 {
        let nl = cfg.num_hidden_layers;
        let nkv = rank.kv_hn;
        let hd = cfg.head_dim;
        if allow_vmm && nkv > 0 {
            if let Some(crate::kv_vmm::Mode::Lazy) = crate::kv_vmm::mode_from_opts() {
                if let Some(pb) = crate::kv_vmm::pool_bytes_from_opts() {
                    let owned_b = if dtype.is_sealkv() {
                        (nl * 2 * max_lanes * (SEALKV_SINK_CAP + SEALKV_TAIL_CAP) * nkv * hd * 2) as u64
                    } else {
                        0
                    };
                    return owned_b.saturating_add(pb as u64);
                }
            }
        }
        Self::estimate_bytes(cfg, rank, dtype, max_lanes, max_seq_len) as u64
    }

    pub fn new(
        dev: &Arc<CudaDevice>,
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::new_vmm(dev, cfg, rank, dtype, max_lanes, max_seq_len, false)
    }

    pub fn new_vmm(
        dev: &Arc<CudaDevice>,
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
        allow_vmm: bool,
    ) -> Result<Self> {
        let n_layers = cfg.num_hidden_layers;
        let nkv = rank.kv_hn;
        let hd = cfg.head_dim;
        let usable_blocks = max_seq_len.saturating_sub(SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKS).max(1);
        let boot_bytes = Self::estimate_boot_bytes(cfg, rank, dtype, max_lanes, max_seq_len, allow_vmm);
        crate::memwatch::check_boot_kv_fit(
            "minicpm5",
            max_lanes,
            max_seq_len,
            boot_bytes,
            crate::memwatch::default_boot_headroom_bytes(rank.world <= 1),
        )?;

        let seal_lut_f16 = if dtype.is_sealkv() {
            Some(dev.htod_copy(build_sealkv_lut1024_f16())?)
        } else {
            None
        };
        let seal_end_host = vec![SEALKV_SINK_CAP as i32; max_lanes];
        let seal_end_dev = dev.htod_copy(seal_end_host.clone())?;

        if allow_vmm && nkv > 0 {
            if let Some(mode) = crate::kv_vmm::mode_from_opts() {
                let is_lazy = mode == crate::kv_vmm::Mode::Lazy;
                let blk_bytes = if dtype == MiniCpm5KvDtype::SealKvK4V2 {
                    SEALKV_K4V2_BLK_BYTES
                } else {
                    SEALKV_K2V2_BLK_BYTES
                };
                // Under `--kv-pool lazy` with >1 lane, align slot stride to 2 MiB so every slot
                // shares identical 2 MiB page phase for zero-copy `/btw` page aliasing!
                let kv_cap_vmm = if is_lazy && max_lanes > 1 && !dtype.is_sealkv() {
                    let row_b = if dtype == MiniCpm5KvDtype::Nvfp4 { nkv * 72 } else { nkv * hd * 2 };
                    page_aligned_units(max_seq_len, row_b, 1)
                } else {
                    max_seq_len
                };
                let max_blocks_vmm = if is_lazy && max_lanes > 1 && dtype.is_sealkv() {
                    page_aligned_units(usable_blocks, nkv * blk_bytes, 1)
                } else {
                    usable_blocks
                };
                let floor = 4096usize.min(kv_cap_vmm);
                let pool_bytes = crate::kv_vmm::pool_bytes_from_opts();
                match PlanePool::new(dev.clone(), mode, pool_bytes, max_lanes, kv_cap_vmm, floor) {
                    Ok(mut pool) => {
                        let build: Result<Vec<Mc5LayerKv>> = (|| {
                            let mut vmm_layers = Vec::with_capacity(n_layers);
                            for _ in 0..n_layers {
                                match dtype {
                                    MiniCpm5KvDtype::Bf16 => {
                                        let row_b = nkv * hd * 2;
                                        let elems = max_lanes * kv_cap_vmm * nkv * hd;
                                        let ka = pool.reserve_slab_linear(1, kv_cap_vmm, row_b, 1, true)?;
                                        let va = pool.reserve_slab_linear(1, kv_cap_vmm, row_b, 1, true)?;
                                        vmm_layers.push(Mc5LayerKv::Bf16 {
                                            k: unsafe { KvBuf::from_vmm(dev, ka, elems) },
                                            v: unsafe { KvBuf::from_vmm(dev, va, elems) },
                                        });
                                    }
                                    MiniCpm5KvDtype::Nvfp4 => {
                                        let row_b = nkv * 72;
                                        let bytes = max_lanes * kv_cap_vmm * row_b;
                                        let ka = pool.reserve_slab_linear(1, kv_cap_vmm, row_b, 1, true)?;
                                        let va = pool.reserve_slab_linear(1, kv_cap_vmm, row_b, 1, true)?;
                                        vmm_layers.push(Mc5LayerKv::Nvfp4 {
                                            k: unsafe { KvBuf::from_vmm(dev, ka, bytes) },
                                            v: unsafe { KvBuf::from_vmm(dev, va, bytes) },
                                        });
                                    }
                                    MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                                        let sink_e = max_lanes * SEALKV_SINK_CAP * nkv * hd;
                                        let tail_e = max_lanes * SEALKV_TAIL_CAP * nkv * hd;
                                        let seal_b = max_lanes * max_blocks_vmm * nkv * blk_bytes;
                                        let sa = pool.reserve_slab_sealed(
                                            max_blocks_vmm,
                                            usable_blocks,
                                            SEALKV_SINK_CAP,
                                            SEALKV_BLK_TOKS,
                                            nkv * blk_bytes,
                                            true,
                                        )?;
                                        vmm_layers.push(Mc5LayerKv::SealKv {
                                            k_sink: dev.alloc_zeros(sink_e)?,
                                            v_sink: dev.alloc_zeros(sink_e)?,
                                            k_tail: dev.alloc_zeros(tail_e)?,
                                            v_tail: dev.alloc_zeros(tail_e)?,
                                            sealed_buf: unsafe { KvBuf::from_vmm(dev, sa, seal_b) },
                                        });
                                    }
                                }
                            }
                            pool.seal_and_map_floor()?;
                            Ok(vmm_layers)
                        })();
                        match build {
                            Ok(layers) => {
                                let owned_b = if dtype.is_sealkv() {
                                    n_layers * 2 * max_lanes * (SEALKV_SINK_CAP + SEALKV_TAIL_CAP) * nkv * hd * 2
                                } else {
                                    0
                                };
                                let phys_bytes = owned_b + pool.pool_bytes();
                                return Ok(Self {
                                    dtype,
                                    n_layers,
                                    nkv,
                                    max_lanes,
                                    kv_cap: kv_cap_vmm,
                                    max_blocks: max_blocks_vmm,
                                    seal_lut_f16,
                                    seal_end_host,
                                    seal_end_dev,
                                    layers,
                                    phys_bytes,
                                    vmm_pool: Some(pool),
                                });
                            }
                            Err(e) => {
                                if crate::kv_vmm::requested_mode().is_some()
                                    && crate::kv_vmm::is_oom_or_budget_err(&e)
                                {
                                    return Err(e);
                                }
                                crate::kv_vmm::note_fallback_once(
                                    2,
                                    &format!("minicpm5 --kv-pool fell back to standard KV allocation: {e:#}"),
                                );
                            }
                        }
                    }
                    Err(e) => {
                        if crate::kv_vmm::requested_mode().is_some()
                            && crate::kv_vmm::is_oom_or_budget_err(&e)
                        {
                            return Err(e);
                        }
                        crate::kv_vmm::note_fallback_once(
                            2,
                            &format!("minicpm5 --kv-pool fell back to standard KV allocation: {e:#}"),
                        );
                    }
                }
            }
        }

        let max_blocks = usable_blocks;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match dtype {
                MiniCpm5KvDtype::Bf16 => {
                    let elems = max_lanes * max_seq_len * nkv * hd;
                    layers.push(Mc5LayerKv::Bf16 {
                        k: KvBuf::owned(dev.alloc_zeros(elems)?),
                        v: KvBuf::owned(dev.alloc_zeros(elems)?),
                    });
                }
                MiniCpm5KvDtype::Nvfp4 => {
                    let bytes = max_lanes * max_seq_len * nkv * 72;
                    layers.push(Mc5LayerKv::Nvfp4 {
                        k: KvBuf::owned(dev.alloc_zeros(bytes)?),
                        v: KvBuf::owned(dev.alloc_zeros(bytes)?),
                    });
                }
                MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                    let blk_bytes = if dtype == MiniCpm5KvDtype::SealKvK4V2 {
                        SEALKV_K4V2_BLK_BYTES
                    } else {
                        SEALKV_K2V2_BLK_BYTES
                    };
                    let sink_e = max_lanes * SEALKV_SINK_CAP * nkv * hd;
                    let tail_e = max_lanes * SEALKV_TAIL_CAP * nkv * hd;
                    let seal_b = max_lanes * max_blocks * nkv * blk_bytes;
                    layers.push(Mc5LayerKv::SealKv {
                        k_sink: dev.alloc_zeros(sink_e)?,
                        v_sink: dev.alloc_zeros(sink_e)?,
                        k_tail: dev.alloc_zeros(tail_e)?,
                        v_tail: dev.alloc_zeros(tail_e)?,
                        sealed_buf: KvBuf::owned(dev.alloc_zeros(seal_b)?),
                    });
                }
            }
        }
        let phys_bytes = Self::estimate_bytes(cfg, rank, dtype, max_lanes, max_seq_len);

        Ok(Self {
            dtype,
            n_layers,
            nkv,
            max_lanes,
            kv_cap: max_seq_len,
            max_blocks,
            seal_lut_f16,
            seal_end_host,
            seal_end_dev,
            layers,
            phys_bytes,
            vmm_pool: None,
        })
    }

    #[inline]
    pub fn vmm_lazy(&self) -> bool {
        self.vmm_pool.as_ref().is_some_and(|p| p.is_lazy())
    }

    pub fn vmm_boot_digest(&self) -> u64 {
        self.vmm_pool.as_ref().map_or(0, |p| p.boot_digest())
    }

    pub fn vmm_ensure(&self, lane_id: usize, want_rows: usize) -> Result<()> {
        if let Some(pool) = self.vmm_pool.as_ref() {
            pool.ensure(lane_id, want_rows)?;
        }
        Ok(())
    }

    pub fn vmm_prepare(
        &self,
        lane_id: usize,
        keep_rows: usize,
        want_rows: usize,
        victims: &[usize],
        stream: sys::CUstream,
    ) -> Result<()> {
        let Some(pool) = self.vmm_pool.as_ref() else {
            return Ok(());
        };
        if !pool.is_lazy() {
            return Ok(());
        }
        for &v in victims {
            pool.truncate(v, 0, stream)?;
            crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        pool.privatize_past(lane_id, keep_rows, stream)?;
        pool.ensure(lane_id, want_rows)?;
        Ok(())
    }

    /// Compute the effective reusable token prefix and sealed boundary when forking `src -> dst`
    /// at common prefix length `reuse`.
    pub fn fork_effective_reuse(&self, src: usize, reuse: usize) -> (usize, usize) {
        if !self.dtype.is_sealkv() {
            return (reuse, SEALKV_SINK_CAP);
        }
        let src_seal = self.seal_end_host.get(src).copied().unwrap_or(SEALKV_SINK_CAP as i32) as usize;
        if reuse <= SEALKV_SINK_CAP {
            (reuse, SEALKV_SINK_CAP)
        } else if reuse <= src_seal {
            let aligned = SEALKV_SINK_CAP + ((reuse - SEALKV_SINK_CAP) / SEALKV_BLK_TOKS) * SEALKV_BLK_TOKS;
            (aligned, aligned)
        } else {
            (reuse, src_seal)
        }
    }

    /// Zero-copy active-lane `/btw` fork `src -> dst` under `--kv-pool lazy` (works for BOTH
    /// `Bf16` and `SealKv`!): aliases immutable 2 MiB pages with hardware `PROT_READ` COW
    /// protection, copies unaligned tail + SealKV sink/active-tail ring, and returns
    /// `(reuse_eff, shared_pages, copy_bytes)`.
    pub fn vmm_fork_from(
        &mut self,
        kernels: &MiniCpm5Kernels,
        src: usize,
        dst: usize,
        reuse: usize,
        want_rows: usize,
        victims: &[usize],
    ) -> Result<(usize, usize, usize)> {
        ensure!(src < self.max_lanes && dst < self.max_lanes && src != dst, "mc5 fork invalid {src} -> {dst}");
        let (reuse_eff, fork_seal) = self.fork_effective_reuse(src, reuse);
        let st = kernels.stream;
        let (shared_pages, mut copy_bytes) = {
            let pool = self.vmm_pool.as_ref().context("mc5 vmm_fork_from requires --kv-pool lazy")?;
            for &v in victims {
                pool.truncate(v, 0, st)?;
                crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let alias_rows = if self.dtype.is_sealkv() { fork_seal } else { reuse_eff };
            let plan = pool.alias_fork(src, dst, alias_rows, st)?;
            if let Err(e) = pool.ensure(dst, want_rows) {
                pool.alias_rollback(dst, &plan, st);
                return Err(e);
            }
            pool.copy_fork_tail(&plan, st)?;
            pool.note_fork();
            (plan.shared_pages(), plan.copy_bytes())
        };

        if self.dtype.is_sealkv() {
            let hd = 128usize;
            let row_b = self.nkv * hd * 2;
            let sink_b = reuse_eff.min(SEALKV_SINK_CAP) * row_b;
            let sink_src_off = (src * SEALKV_SINK_CAP * row_b) as u64;
            let sink_dst_off = (dst * SEALKV_SINK_CAP * row_b) as u64;
            let tail_start = fork_seal.max(SEALKV_SINK_CAP);
            let tail_cnt = reuse_eff.saturating_sub(tail_start).min(SEALKV_TAIL_CAP);
            let tail_src_base = (src * SEALKV_TAIL_CAP * row_b) as u64;
            let tail_dst_base = (dst * SEALKV_TAIL_CAP * row_b) as u64;
            let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
            let first = tail_cnt.min(SEALKV_TAIL_CAP - slot0);
            let first_b = first * row_b;
            let rem_b = tail_cnt.saturating_sub(first) * row_b;
            let d2d = |d: u64, s: u64, n: usize| -> Result<()> {
                if n == 0 {
                    return Ok(());
                }
                let r = unsafe { sys::cuMemcpyDtoDAsync_v2(d, s, n, st) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 fork d2d({n}): {r:?}");
                Ok(())
            };
            kernels.bind_ctx()?;
            for layer in &self.layers {
                if let Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, .. } = layer {
                    d2d(*k_sink.device_ptr() + sink_dst_off, *k_sink.device_ptr() + sink_src_off, sink_b)?;
                    d2d(*v_sink.device_ptr() + sink_dst_off, *v_sink.device_ptr() + sink_src_off, sink_b)?;
                    copy_bytes += 2 * sink_b;
                    if first_b > 0 {
                        let s0_off = (slot0 * row_b) as u64;
                        d2d(*k_tail.device_ptr() + tail_dst_base + s0_off, *k_tail.device_ptr() + tail_src_base + s0_off, first_b)?;
                        d2d(*v_tail.device_ptr() + tail_dst_base + s0_off, *v_tail.device_ptr() + tail_src_base + s0_off, first_b)?;
                        copy_bytes += 2 * first_b;
                    }
                    if rem_b > 0 {
                        d2d(*k_tail.device_ptr() + tail_dst_base, *k_tail.device_ptr() + tail_src_base, rem_b)?;
                        d2d(*v_tail.device_ptr() + tail_dst_base, *v_tail.device_ptr() + tail_src_base, rem_b)?;
                        copy_bytes += 2 * rem_b;
                    }
                }
            }
            self.seal_end_host[dst] = fork_seal as i32;
            kernels.htod_async(&self.seal_end_host, *self.seal_end_dev.device_ptr())?;
        }

        Ok((reuse_eff, shared_pages, copy_bytes))
    }

    pub fn reset_lane(&mut self, kernels: &MiniCpm5Kernels, lane_id: usize) -> Result<()> {
        if lane_id < self.max_lanes {
            self.seal_end_host[lane_id] = SEALKV_SINK_CAP as i32;
            kernels.htod_async(&self.seal_end_host, *self.seal_end_dev.device_ptr())?;
        }
        Ok(())
    }

    /// Seal any newly eligible 16-token blocks for `lane_id` up to `sealkv_target_end(seq_len)`.
    #[inline]
    pub fn needs_seal(&self, lane_id: usize, seq_len: usize) -> bool {
        self.dtype.is_sealkv()
            && lane_id < self.max_lanes
            && sealkv_target_end(seq_len) > self.seal_end_host[lane_id] as usize
    }

    pub fn seal_pending(&mut self, kernels: &MiniCpm5Kernels, lane_id: usize, seq_len: usize) -> Result<usize> {
        if !self.dtype.is_sealkv() || lane_id >= self.max_lanes {
            return Ok(0);
        }
        let target = sealkv_target_end(seq_len);
        let cur = self.seal_end_host[lane_id] as usize;
        if target <= cur {
            return Ok(0);
        }
        let first_blk = (cur - SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
        let num_new = (target - cur) / SEALKV_BLK_TOKS;
        let lut_ptr = *self.seal_lut_f16.as_ref().unwrap().device_ptr();
        let kname = if self.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            "mc5_sealkv_seal_blocks_k4v2"
        } else {
            "mc5_sealkv_seal_blocks_k2v2"
        };
        let blocks_total = num_new * self.nkv;
        let z_ctas: u32 = if blocks_total >= 48 {
            1
        } else if blocks_total >= 24 {
            2
        } else if blocks_total >= 12 {
            4
        } else if blocks_total >= 6 {
            8
        } else {
            16
        };
        for layer in &self.layers {
            if let Mc5LayerKv::SealKv { k_tail, v_tail, sealed_buf, .. } = layer {
                let mut ka = KArgs::new();
                ka.ptr(*k_tail.device_ptr())
                    .ptr(*v_tail.device_ptr())
                    .ptr(*sealed_buf.device_ptr())
                    .ptr(lut_ptr)
                    .i32(lane_id as i32)
                    .i32(self.nkv as i32)
                    .i32(self.max_blocks as i32)
                    .i32(first_blk as i32)
                    .i32(num_new as i32);
                kernels.launch(kname, (num_new as u32, self.nkv as u32, z_ctas), (128, 1, 1), 0, &mut ka)?;
            }
        }
        self.seal_end_host[lane_id] = target as i32;
        kernels.htod_async(&self.seal_end_host, *self.seal_end_dev.device_ptr())?;
        Ok(num_new)
    }

    /// Relocate accepted SpecTr / Pivot-Tree Branch-B KV slots (`dst_pos0 <= src_pos0`) across all 28 layers.
    pub fn relocate_slots(
        &self,
        kernels: &MiniCpm5Kernels,
        lane_id: usize,
        dst_pos0: usize,
        src_pos0: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 || dst_pos0 == src_pos0 {
            return Ok(());
        }
        for layer in &self.layers {
            let mut ka = KArgs::new();
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    ka.ptr(*k.device_ptr()).ptr(0).ptr(*v.device_ptr()).ptr(0).i32(0);
                }
                Mc5LayerKv::Nvfp4 { k, v } => {
                    ka.ptr(*k.device_ptr()).ptr(0).ptr(*v.device_ptr()).ptr(0).i32(2);
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, .. } => {
                    ka.ptr(*k_sink.device_ptr())
                        .ptr(*k_tail.device_ptr())
                        .ptr(*v_sink.device_ptr())
                        .ptr(*v_tail.device_ptr())
                        .i32(1);
                }
            }
            ka.i32(lane_id as i32)
                .i32(self.nkv as i32)
                .i32(self.kv_cap as i32)
                .i32(dst_pos0 as i32)
                .i32(src_pos0 as i32)
                .i32(count as i32);
            kernels.launch("mc5_kv_relocate_slots", (self.nkv as u32, 1, 1), (128, 1, 1), 0, &mut ka)?;
        }
        Ok(())
    }
}
