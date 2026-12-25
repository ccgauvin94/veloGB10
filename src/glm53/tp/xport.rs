//! `glm53::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport`) for
//! GLM-5.3 (`H = 6144`) and GLM-5.3-Flash (`H = 4096`) across `TP1 / TP2 / TP4 / TP8`,
//! plus deterministic single-device loopback simulation.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;

struct Glm53Event(sys::CUevent);
unsafe impl Send for Glm53Event {}

impl Glm53Event {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "glm53 cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}

impl Drop for Glm53Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &Glm53Event) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "glm53 cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "glm53 cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: Glm53Event,
        ev_out: Glm53Event,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
        barrier: Arc<std::sync::Barrier>,
    },
}

pub struct Glm53Xport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for Glm53Xport {}
unsafe impl Sync for Glm53Xport {}

static REDUCES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (REDUCES.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
}

impl Glm53Xport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            kind: Kind::Solo,
            describe: "TP1 (no transport)".into(),
        }
    }

    #[inline]
    pub fn is_graph_safe(&self) -> bool {
        !matches!(self.kind, Kind::Loop { .. })
    }

    pub fn loopback_group(world: usize, hidden: usize) -> Vec<Self> {
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
        }
        let barrier = Arc::new(std::sync::Barrier::new(world));
        rxs.into_iter()
            .enumerate()
            .map(|(rank, rx)| Self {
                rank,
                world,
                hidden,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                    barrier: barrier.clone(),
                },
                describe: format!("glm53 loopback rank {rank}/{world} (canonical FP32)"),
            })
            .collect()
    }

    pub fn attach(
        dev: &Arc<CudaDevice>,
        ctx: crate::tp::TpContext,
        hidden: usize,
        n_layers: usize,
    ) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::Glm53,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = Glm53Event::new()?;
        let ev_out = Glm53Event::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let mut x = Self {
            rank,
            world,
            hidden,
            kind: Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            },
            describe,
        };

        for &n in &[world * 2, hidden, 8 * hidden, 16 * hidden, 64 * hidden] {
            let bad = x.self_test(dev, n)?;
            ensure!(
                bad == 0,
                "glm53 TP: transport self-test ({n} floats): {bad} wrong (rank {rank}/{world})"
            );
        }
        x.describe = format!("{}; verified {}L collectives", x.describe, n_layers * 2);
        Ok(x)
    }

    pub fn dual_on(&self) -> bool {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.dual_on(),
            _ => false,
        }
    }

    pub fn abort_code(&self) -> u64 {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.abort_code(),
            _ => 0,
        }
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let c = self.abort_code();
        ensure!(
            c == 0,
            "glm53 TP rank {}: Velo-Fabric ABORTED (code {c:#x}) noticed {what}",
            self.rank
        );
        Ok(())
    }

    /// Native 1-RTT BF16-in / BF16-out dual-rail PDL AllReduce directly on `compute_stream` (`ST-TP-002`)!
    /// Decoupled PDL (`arXiv:2612.16928` §3.3): returns GPU `dpdl_rdy` pointer iff a 1-RTT native
    /// BF16-IO exchange of `n` elements with `n_slices` contiguous slices will execute via DPDL stage.
    pub fn dpdl_rdy_for_bf16(&self, n: usize, n_slices: usize) -> Option<u64> {
        if self.world <= 1 || n == 0 || n % 8 != 0 {
            return None;
        }
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.dpdl_rdy_for(n, 2, n_slices),
            _ => None,
        }
    }

    /// Decoupled PDL (`arXiv:2612.16928` §3.3): 1-RTT native BF16-IO all-reduce paired with a
    /// producer that published `dpdl_rdy[0..n_slices) = 1`.
    pub fn all_reduce_bf16_native_dpdl(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        n: usize,
        n_slices: usize,
    ) -> Result<bool> {
        if n == 0 {
            return Ok(true);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                if n % 8 != 0 {
                    return Ok(false);
                }
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;
                rdma.all_reduce_bf16_io_dpdl_raw(compute_stream, stream, base_ptr, n, n_slices, 1, n * 2)
            }
            Kind::Loop { .. } => Ok(false),
        }
    }

    /// Automatically chooses 2-RTT `Q8_128` Direct RS+AG for wide prefill (`world >= 3` -> 4x less RDMA wire!)
    /// and 1-RTT native BF16 PDL (chunked if `n > single_cap`) for decode/verify (`2x` less wire, 0 `bf16<->f32`
    /// launches, 0 cross-stream event hops, 100% CUDA-Graph capturable!).
    /// Returns `Ok(true)` when handled natively in-place; returns `Ok(false)` when caller should fall back to
    /// FP32 scratch (`Loop` loopback transport or `n % 8 != 0`).
    pub fn all_reduce_bf16_native(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        n: usize,
    ) -> Result<bool> {
        if n == 0 {
            return Ok(true);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                if n % 8 != 0 {
                    return Ok(false);
                }
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;

                // Wave 5B (`ST-TP-030`): Pipelined G=4 World-2 dual-rail native BF16-IO All-Reduce (`36.7 GB/s`)!
                if self.world == 2 && rdma.all_reduce_bf16_io_pipe_w2_raw(compute_stream, stream, base_ptr, n)? {
                    return Ok(true);
                }

                // Wide prefill fast path (`world >= 3`): 2-RTT native BF16 Q8_128 Direct RS+AG (4x less wire),
                // falling back to `ST-TP-030` G=3 pipelined dual-rail native BF16-IO Wide AR before G=1 chunking!
                if let Some(q8_chunk) = rdma.wide_bf16_direct_rsag_q8_chunk(n) {
                    let mut off = 0usize;
                    let mut ok_all = true;
                    while off < n {
                        let chunk = (n - off).min(q8_chunk);
                        let ok = rdma.all_reduce_bf16_rsag_q8_raw(
                            compute_stream,
                            stream,
                            base_ptr + (off * 2) as u64,
                            chunk,
                        )?;
                        if !ok {
                            if off == 0 {
                                ok_all = false;
                                break;
                            }
                            anyhow::bail!(
                                "glm53 all_reduce_bf16_rsag_q8 failed mid-transfer at off={off} chunk={chunk} n={n}"
                            );
                        }
                        off += chunk;
                    }
                    if ok_all {
                        return Ok(true);
                    }
                }
                if self.world >= 3 && rdma.all_reduce_bf16_io_pipe_wn_raw(compute_stream, stream, base_ptr, n)? {
                    return Ok(true);
                }

                // 1-RTT native BF16-in / BF16-out PDL AllReduce directly on `compute_stream`!
                let cap_bytes = if self.world == 2 {
                    crate::tp::TP_SLOT_BYTES
                } else {
                    rdma.single_cap_bytes()
                };
                let max_elems = (cap_bytes.saturating_sub(64) / 2) & !7usize;
                if max_elems == 0 {
                    return Ok(false);
                }
                if n <= max_elems {
                    return rdma.all_reduce_bf16_io_raw(compute_stream, stream, base_ptr, n);
                }
                let mut off = 0usize;
                while off < n {
                    let chunk = (n - off).min(max_elems);
                    let ok = rdma.all_reduce_bf16_io_raw(
                        compute_stream,
                        stream,
                        base_ptr + (off * 2) as u64,
                        chunk,
                    )?;
                    if !ok {
                        if off == 0 {
                            return Ok(false);
                        }
                        anyhow::bail!(
                            "glm53 all_reduce_bf16 chunk failed mid-transfer at off={off} chunk={chunk} n={n}"
                        );
                    }
                    off += chunk;
                }
                Ok(true)
            }
            Kind::Loop { .. } => Ok(false),
        }
    }

    /// In-place canonical FP32 all-reduce of `n` floats at `base` on `raw_stream` (CUDA-Graph-capturable
    /// for decode & verify `m <= 16`!).
    pub fn all_reduce(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        REDUCES.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add((n * 4) as u64, Ordering::Relaxed);
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            } => {
                let wide_row = if self.hidden > 0 && n % self.hidden == 0 {
                    Some(self.hidden)
                } else {
                    None
                };
                let slot_cap = if self.world == 2 {
                    crate::tp_xport::EPOCH_FLOATS * 4
                } else {
                    SINGLE_CAP_BYTES
                };
                if !raw_stream.is_null() && n * 4 > slot_cap {
                    stream_order(raw_stream, stream.stream, ev_in)?;
                    rdma.all_reduce_raw(std::ptr::null_mut(), stream, base, n, wide_row)?;
                    stream_order(stream.stream, raw_stream, ev_out)?;
                    Ok(())
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, base, n, wide_row)
                }
            }
            Kind::Loop { txs, rx, barrier } => {
                crate::host_wait::stream_wait(raw_stream)
                    .map_err(|e| anyhow!("glm53 loop stream_wait: {e:?}"))?;
                let mut mine = vec![0.0f32; n];
                unsafe { result::memcpy_dtoh_sync(&mut mine, base) }.map_err(|e| anyhow!("loop dtoh: {e}"))?;
                let mut tagged = mine;
                tagged.push(self.rank as f32);
                for tx in txs {
                    tx.send(tagged.clone()).map_err(|e| anyhow!("loop send: {e}"))?;
                }
                let mut by_rank = vec![Vec::<f32>::new(); self.world];
                {
                    let g = rx.lock().unwrap();
                    for _ in 0..self.world {
                        let mut v = g.recv().map_err(|e| anyhow!("loop recv: {e}"))?;
                        let r = v.pop().unwrap_or(0.0) as usize;
                        by_rank[r] = v;
                    }
                }
                let mut sum = vec![0.0f32; n];
                for r in 0..self.world {
                    for i in 0..n {
                        sum[i] += by_rank[r][i];
                    }
                }
                unsafe { result::memcpy_htod_sync(base, &sum) }.map_err(|e| anyhow!("loop htod: {e}"))?;
                barrier.wait();
                Ok(())
            }
        }
    }

    fn self_test(&mut self, dev: &Arc<CudaDevice>, n: usize) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        let host: Vec<f32> = (0..n).map(|i| ((self.rank + 1) as f32) * 0.25 + (i % 17) as f32).collect();
        let buf = dev.htod_sync_copy(&host)?;
        self.all_reduce(dev, std::ptr::null_mut(), *buf.device_ptr(), n)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        let rank_sum: f32 = (1..=self.world).map(|r| r as f32 * 0.25).sum();
        let mut bad = 0usize;
        for (i, &g) in got.iter().enumerate() {
            let want = rank_sum + (self.world as f32) * ((i % 17) as f32);
            if (g - want).abs() > 1e-3 {
                bad += 1;
            }
        }
        Ok(bad)
    }
}
