//! `muse_glimmer::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport` with
//! `TpBranch::MuseGlimmer`, `row_bytes = 6656 * 4`, default-ON BF16 wire compression `all_reduce_raw_b16`),
//! plus host loopback simulation for single-box multi-rank tests.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr, DeviceSlice};
use std::sync::Arc;

const SINGLE_CAP_BYTES: usize = 768 * 1024;
const HIDDEN_DIM: usize = 6656;

struct MgEvent(sys::CUevent);
unsafe impl Send for MgEvent {}
unsafe impl Sync for MgEvent {}

impl MgEvent {
    fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for MgEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

fn stream_order(from: sys::CUstream, to: sys::CUstream, ev: &MgEvent) -> Result<()> {
    let r1 = unsafe { sys::cuEventRecord(ev.0, from) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r1:?}");
    let r2 = unsafe { sys::cuStreamWaitEvent(to, ev.0, 0) };
    ensure!(r2 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent: {r2:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: MgEvent,
        ev_out: MgEvent,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
        barrier: Arc<std::sync::Barrier>,
    },
}

pub struct Xport {
    pub rank: usize,
    pub world: usize,
    kind: Kind,
    pub describe: String,
    ag_buf: std::sync::Mutex<Option<cudarc::driver::CudaSlice<f32>>>,
}
unsafe impl Send for Xport {}

impl Xport {
    pub fn solo() -> Self {
        Self {
            rank: 0,
            world: 1,
            kind: Kind::Solo,
            describe: "TP=1 (solo)".into(),
            ag_buf: std::sync::Mutex::new(None),
        }
    }

    pub fn loopback_group(world: usize) -> Vec<Self> {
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
                kind: Kind::Loop { txs: txs.clone(), rx: std::sync::Mutex::new(rx), barrier: barrier.clone() },
                describe: format!("loopback simulation rank {rank}/{world}"),
                ag_buf: std::sync::Mutex::new(None),
            })
            .collect()
    }

    pub fn can_graph(&self) -> bool {
        !matches!(self.kind, Kind::Loop { .. })
    }

    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            HIDDEN_DIM * 4,
            &crate::tp::TpBranch::MuseGlimmer,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = MgEvent::new()?;
        let ev_out = MgEvent::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let x = Self {
            rank,
            world,
            kind: Kind::Rdma { rdma, stream, ev_in, ev_out },
            describe,
            ag_buf: std::sync::Mutex::new(None),
        };
        for &n in &[world * 2, HIDDEN_DIM, 8 * HIDDEN_DIM] {
            let bad = x.self_test(dev, n)?;
            ensure!(bad == 0, "muse_glimmer TP self-test ({n} floats) failed: {bad} wrong on rank {rank}/{world}");
        }
        Ok(x)
    }

    pub fn self_test(&self, dev: &Arc<CudaDevice>, n: usize) -> Result<usize> {
        let w = self.world;
        let mine: Vec<f32> = (0..n).map(|i| (self.rank as f32 + 1.0) * (i % 7) as f32).collect();
        let want: Vec<f32> = (0..n).map(|i| (1..=w).map(|r| r as f32).sum::<f32>() * (i % 7) as f32).collect();
        let buf = dev.htod_sync_copy(&mine)?;
        self.all_reduce_f32_exact(dev, *buf.device_ptr(), n)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        Ok(got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
    }

    pub fn all_reduce_f32_exact(&self, dev: &Arc<CudaDevice>, ptr: u64, n_floats: usize) -> Result<()> {
        self.all_reduce_impl(dev, ptr, n_floats, false)
    }

    pub fn all_reduce_f32(&self, dev: &Arc<CudaDevice>, ptr: u64, n_floats: usize) -> Result<()> {
        self.all_reduce_impl(dev, ptr, n_floats, true)
    }

    fn all_reduce_impl(&self, dev: &Arc<CudaDevice>, ptr: u64, n_floats: usize, allow_b16: bool) -> Result<()> {
        if self.world <= 1 || n_floats == 0 {
            return Ok(());
        }
        let raw_stream = crate::muse_glimmer::gpu::MuseKernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                let wire_b16 = allow_b16 && rdma.wire_bf16_on() && n_floats % 4 == 0;
                let wide_row = if n_floats % HIDDEN_DIM == 0 { Some(HIDDEN_DIM) } else { None };
                let slot_cap = if self.world == 2 { crate::tp_xport::EPOCH_FLOATS * 4 } else { SINGLE_CAP_BYTES };
                let eff_bytes = if wire_b16 { n_floats * 2 } else { n_floats * 4 };
                if !raw_stream.is_null() && eff_bytes > slot_cap {
                    stream_order(raw_stream, stream.stream, ev_in)?;
                    if wire_b16 {
                        rdma.all_reduce_raw_b16(std::ptr::null_mut(), stream, ptr, n_floats, wide_row)?;
                    } else {
                        rdma.all_reduce_raw(std::ptr::null_mut(), stream, ptr, n_floats, wide_row)?;
                    }
                    stream_order(stream.stream, raw_stream, ev_out)
                } else if wire_b16 {
                    rdma.all_reduce_raw_b16(raw_stream, stream, ptr, n_floats, wide_row)
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, ptr, n_floats, wide_row)
                }
            }
            Kind::Loop { txs, rx, barrier } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop ar sync: {e}"))?;
                let mut host = vec![0.0f32; n_floats];
                unsafe { result::memcpy_dtoh_sync(&mut host, ptr)?; }
                let mut tagged = host.clone();
                tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send(tagged.clone())?;
                    }
                }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; self.world];
                parts[self.rank] = Some(host);
                let rx_g = rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = rx_g.recv()?;
                    let r = v.pop().unwrap() as usize;
                    parts[r] = Some(v);
                }
                drop(rx_g);
                barrier.wait();
                let owned: Vec<Vec<f32>> = parts.into_iter().map(|o| o.unwrap()).collect();
                let sum = crate::dist::xport::canonical_reduce_f32(&owned)?;
                unsafe { result::memcpy_htod_sync(ptr, &sum)?; }
                Ok(())
            }
        }
    }

    pub fn all_gather_f32_host(&self, dev: &Arc<CudaDevice>, my_vals: &[f32]) -> Result<Vec<f32>> {
        if self.world <= 1 {
            return Ok(my_vals.to_vec());
        }
        let m = my_vals.len();
        let total = self.world * m;
        let mut full = vec![0.0f32; total];
        full[self.rank * m..(self.rank + 1) * m].copy_from_slice(my_vals);
        let k = crate::muse_glimmer::gpu::MuseKernels::global(dev)?;
        let mut guard = self.ag_buf.lock().unwrap();
        let need_alloc = guard.as_ref().is_none_or(|b| b.len() < total);
        if need_alloc {
            *guard = Some(dev.alloc_zeros::<f32>(total.max(self.world * 128))?);
        }
        let ptr = *guard.as_ref().unwrap().device_ptr();
        k.htod_async(&full, ptr)?;
        self.all_reduce_f32_exact(dev, ptr, total)?;
        k.sync()?;
        let mut out = vec![0.0f32; total];
        k.dtoh_into(ptr, &mut out)?;
        Ok(out)
    }

    pub fn check(&self, ctx: &str) -> Result<()> {
        if let Kind::Rdma { rdma, .. } = &self.kind {
            let c = rdma.abort_code();
            ensure!(c == 0, "muse_glimmer TP rank {}: transport aborted ({c:#x}) {ctx}", self.rank);
        }
        Ok(())
    }
}
