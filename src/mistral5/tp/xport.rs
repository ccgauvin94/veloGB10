//! Velo-Fabric RDMA transport wrapper for Mistral 5 TP2.
//! Uses the canonical world-2 dual-rail PDL all-reduce (`RdmaXport::all_reduce_bf16_io_raw`),
//! chunking wide prefill buffers to the single-slot cap.

use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice};
use std::sync::Arc;

pub struct Xport {
    pub rank: usize,
    pub world: usize,
    rdma: crate::dsv41::tp::rdma::RdmaXport,
    stream: cudarc::driver::CudaStream,
    pub describe: String,
}

impl Xport {
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, hidden: usize) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::Mistral5,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("Velo-Fabric RDMA ({}, row_bytes={})", rdma.describe, hidden * 4);
        Ok(Self { rank, world, rdma, stream, describe })
    }

    /// In-place BF16 all-reduce on `compute_stream`.
    pub fn all_reduce_bf16(&self, compute_stream: sys::CUstream, bf16_ptr: u64, n: usize) -> Result<()> {
        if n == 0 || self.world <= 1 {
            return Ok(());
        }
        ensure!(self.world == 2, "mistral5 TP xport: world {} unsupported", self.world);
        ensure!(n % 8 == 0, "mistral5 all_reduce_bf16 needs n % 8 == 0 (n={n})");
        let max_elems = ((crate::tp::TP_SLOT_BYTES.saturating_sub(64)) / 2) & !7usize;
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(max_elems);
            let ok = self.rdma.all_reduce_bf16_io_raw(
                compute_stream,
                &self.stream,
                bf16_ptr + (off * 2) as u64,
                chunk,
            )?;
            ensure!(ok, "mistral5 all_reduce_bf16: transport did not accept chunk n={chunk}");
            off += chunk;
        }
        Ok(())
    }

    /// Stage a Mistral5 wide-res BF16 partial for the fused collect+write_norm
    /// kernel. Returns None when the frame does not fit one exchange (prefill
    /// chunks above the slot cap) so the caller can fall back to chunked
    /// all_reduce + wr_write_norm.
    pub fn fused_wr_stage(
        &self,
        compute_stream: sys::CUstream,
        local_ptr: u64,
        n: usize,
    ) -> Result<Option<crate::dsv41::tp::rdma::M5StagePlan>> {
        if self.world <= 1 {
            return Ok(None);
        }
        ensure!(self.world == 2, "mistral5 TP xport: world {} unsupported", self.world);
        self.rdma.m5_stage_plan(compute_stream, local_ptr, n, false)
    }

    /// In-place exact FP32 all-reduce on `compute_stream` (chunked to the RDMA slot size).
    pub fn all_reduce_f32(&self, compute_stream: sys::CUstream, f32_ptr: u64, n: usize) -> Result<()> {
        if n == 0 || self.world <= 1 {
            return Ok(());
        }
        ensure!(self.world == 2, "mistral5 TP xport: world {} unsupported", self.world);
        ensure!(n % 4 == 0, "mistral5 all_reduce_f32 needs n % 4 == 0 (n={n})");
        let max_elems = crate::tp_xport::EPOCH_FLOATS;
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(max_elems);
            ensure!(chunk % 4 == 0, "mistral5 all_reduce_f32 chunk not 16 B multiple ({chunk})");
            self.rdma
                .all_reduce_raw(
                    compute_stream,
                    &self.stream,
                    f32_ptr + (off * 4) as u64,
                    chunk,
                    None,
                )
                .map_err(|e| anyhow::anyhow!("mistral5 all_reduce_f32: {e}"))?;
            off += chunk;
        }
        Ok(())
    }

    pub fn abort_code(&self) -> u64 {
        self.rdma.abort_code()
    }
}
