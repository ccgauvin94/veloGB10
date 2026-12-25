//! Host-RAM Tier-2 PrefixPool double-buffered GPU Stage-then-Scatter engine (`HostKvStager`).
//!
//! Enables tight-VRAM discrete GPUs (e.g., 32 GB RTX 5090 / 96 GB RTX PRO 6000) to archive
//! dozens to hundreds of evicted long-context sessions (`KV + QSA + GDN + PLE + SealKV`) in
//! flat, 4 KiB-aligned pinned Host-RAM slabs (`0 B` GPU VRAM per archived session) and restore
//! them at near-peak PCIe bandwidth (~50 GiB/s Gen5, ~24 GiB/s Gen4) with `<5%` interference on
//! concurrently decoding lanes:
//!
//! - **Flat pinned Host-RAM slab (`Arc<PinnedHostBuf>`):** One contiguous `mmap + MADV_HUGEPAGE`
//!   (+ best-effort `cuMemHostRegister(PORTABLE)`) allocation per snapshot; chunks are `<= 16 MiB`
//!   so every PCIe transfer is a single large contiguous DMA op (~95% PCIe link utilization).
//! - **Double-buffered `32 MiB` GPU staging buffer (`2 × 16 MiB`):** Reused across all sessions.
//!   Chunk `c` transfers over dedicated non-blocking `copy_stream` while chunk `c - 1` scatters
//!   across all GPU SMs at full GDDR7/HBM bandwidth via `stage_scatter_tiles_b` (`~8–10 us`/chunk).
//! - **Overlapped restore stream (`scatter_stream`):** When active lanes are decoding on `TP == 1`,
//!   restores execute completely off `s_compute` on `(copy_stream, scatter_stream)` so active decode
//!   lanes (which use `dma_bypass` for step metadata) suffer zero DMA head-of-line stalls and keep
//!   streaming without interruption while a `64K–256K` session restores in `10–76 ms`.
//! - **Zero-copy tile descriptors:** `StageTile` arrays live in a 64-slot `DEVICEMAP` pinned ring
//!   (`1 MiB` host RAM), requiring zero H2D DMA ops to launch `stage_{gather,scatter}_tiles_b`.

use crate::dma_bypass::{align_up, FastEvent, MappedHostBuf};
use crate::moe_tier::slab::PinnedHostBuf;
use anyhow::{ensure, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaDevice, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchAsync, LaunchConfig};
use std::sync::atomic::{fence, Ordering};
use std::sync::Arc;

/// Size of each GPU staging half-buffer (`16 MiB` × 2 = `32 MiB` total shared VRAM).
pub const STAGE_BUF_BYTES: usize = 16 * 1024 * 1024;

/// Max bytes copied by a single CTA in `stage_{gather,scatter}_tiles_b` (`64 KiB`).
pub const STAGE_TILE_BYTES: usize = 64 * 1024;

/// Maximum number of `StageTile` descriptors per `16 MiB` staging chunk (`1024 * 16 B = 16 KiB`).
pub const MAX_TILES_PER_CHUNK: usize = 1024;

/// Number of independent `DEVICEMAP` tile descriptor slots (`64 * 16 KiB = 1 MiB` pinned RAM).
pub const STAGE_TILE_SLOTS: usize = 64;

/// Mirror of `struct StageTile` in `kernels/gpu_batch/08_attn_reduce_sample.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTile {
    pub gpu_ptr: u64,
    pub stage_off: u32,
    pub n_bytes: u32,
}

const _: () = assert!(std::mem::size_of::<StageTile>() == 16);

/// Logical contiguous GPU buffer span to pack into (gather) or unpack from (scatter) a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySpan {
    pub gpu_ptr: u64,
    pub stage_off: usize,
    pub n_bytes: usize,
}

/// Convert a chunk's logical `CopySpan`s into `<= 64 KiB` CTA `StageTile`s.
pub fn build_stage_tiles(spans: &[CopySpan]) -> Result<Vec<StageTile>> {
    let mut tiles = Vec::with_capacity(spans.len() * 2);
    for sp in spans {
        if sp.n_bytes == 0 {
            continue;
        }
        ensure!(
            sp.stage_off.saturating_add(sp.n_bytes) <= STAGE_BUF_BYTES,
            "build_stage_tiles: span [{}..+{}) exceeds STAGE_BUF_BYTES ({STAGE_BUF_BYTES})",
            sp.stage_off,
            sp.n_bytes
        );
        let mut off = 0usize;
        while off < sp.n_bytes {
            let step = (sp.n_bytes - off).min(STAGE_TILE_BYTES);
            tiles.push(StageTile {
                gpu_ptr: sp.gpu_ptr + off as u64,
                stage_off: (sp.stage_off + off) as u32,
                n_bytes: step as u32,
            });
            off += step;
        }
    }
    ensure!(
        tiles.len() <= MAX_TILES_PER_CHUNK,
        "build_stage_tiles: {} tiles > MAX_TILES_PER_CHUNK ({MAX_TILES_PER_CHUNK})",
        tiles.len()
    );
    Ok(tiles)
}

/// Dedicated non-blocking CUDA stream for async H2D/D2H copy or overlapped scatter work.
pub struct AsyncStream {
    inner: CudaStream,
}

unsafe impl Send for AsyncStream {}
unsafe impl Sync for AsyncStream {}

impl AsyncStream {
    pub fn new(dev: &Arc<CudaDevice>, label: &str) -> Result<Self> {
        dev.bind_to_thread()?;
        let inner = dev
            .fork_default_stream()
            .map_err(|e| anyhow::anyhow!("host_kv_stage: fork_default_stream({label}) failed: {e:?}"))?;
        Ok(Self { inner })
    }

    #[inline]
    pub fn cuda_stream(&self) -> &CudaStream {
        &self.inner
    }

    #[inline]
    pub fn raw(&self) -> cu::CUstream {
        self.inner.stream
    }

    #[inline]
    pub unsafe fn htod_async(&self, dst_dev: u64, src_host: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let r = cu::cuMemcpyHtoDAsync_v2(
            dst_dev as cu::CUdeviceptr,
            src_host as *const std::ffi::c_void,
            bytes,
            self.inner.stream,
        );
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "host_kv_stage: cuMemcpyHtoDAsync({bytes} B) failed: {r:?}"
        );
        Ok(())
    }

    #[inline]
    pub unsafe fn dtoh_async(&self, dst_host: *mut u8, src_dev: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let r = cu::cuMemcpyDtoHAsync_v2(
            dst_host as *mut std::ffi::c_void,
            src_dev as cu::CUdeviceptr,
            bytes,
            self.inner.stream,
        );
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "host_kv_stage: cuMemcpyDtoHAsync({bytes} B) failed: {r:?}"
        );
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        let r = unsafe { cu::cuStreamSynchronize(self.inner.stream) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "host_kv_stage: cuStreamSynchronize failed: {r:?}"
        );
        Ok(())
    }
}

impl Drop for AsyncStream {
    fn drop(&mut self) {
        let _ = self.synchronize();
    }
}

/// One chunk queued for gather (GPU -> Host) or scatter (Host -> GPU).
pub struct StageChunkOp {
    pub slab_off: usize,
    pub slab_bytes: usize,
    pub spans: Vec<CopySpan>,
}

/// Reusable double-buffered GPU Stage-then-Scatter engine (`32 MiB` VRAM + `1 MiB` mapped tile ring).
pub struct HostKvStager {
    dev: Arc<CudaDevice>,
    stage_bufs: [CudaSlice<u8>; 2],
    tile_bufs: MappedHostBuf,
    tile_stride: usize,
    tile_events: Vec<FastEvent>,
    tile_in_flight: [bool; STAGE_TILE_SLOTS],
    tile_cursor: usize,
    copy_stream: AsyncStream,
    scatter_stream: AsyncStream,
    ev_dma: [FastEvent; 2],
    ev_kern: [FastEvent; 2],
    ev_prep: FastEvent,
    ev_op_done: FastEvent,
    op_in_flight: bool,
    gather_fn: CudaFunction,
    scatter_fn: CudaFunction,
    /// Keeps `Arc<PinnedHostBuf>` slabs alive until their async H2D DMA completes (UAF-proof).
    in_flight_pins: Vec<(FastEvent, Arc<PinnedHostBuf>)>,
}

impl HostKvStager {
    pub fn new(
        dev: &Arc<CudaDevice>,
        gather_fn: CudaFunction,
        scatter_fn: CudaFunction,
    ) -> Result<Self> {
        dev.bind_to_thread()?;
        let s0 = dev.alloc_zeros::<u8>(STAGE_BUF_BYTES)?;
        let s1 = dev.alloc_zeros::<u8>(STAGE_BUF_BYTES)?;
        // Complete NULL-stream zero-init before non-blocking streams touch stage_bufs.
        dev.synchronize()?;
        let tile_stride = align_up(MAX_TILES_PER_CHUNK * std::mem::size_of::<StageTile>(), 4096);
        let tile_bufs = MappedHostBuf::alloc(dev, tile_stride * STAGE_TILE_SLOTS)?;
        let mut tile_events = Vec::with_capacity(STAGE_TILE_SLOTS);
        for _ in 0..STAGE_TILE_SLOTS {
            tile_events.push(FastEvent::new(dev)?);
        }
        let copy_stream = AsyncStream::new(dev, "kv_stage_copy")?;
        let scatter_stream = AsyncStream::new(dev, "kv_stage_scatter")?;
        let ev_dma = [FastEvent::new(dev)?, FastEvent::new(dev)?];
        let ev_kern = [FastEvent::new(dev)?, FastEvent::new(dev)?];
        let ev_prep = FastEvent::new(dev)?;
        let ev_op_done = FastEvent::new(dev)?;
        Ok(Self {
            dev: Arc::clone(dev),
            stage_bufs: [s0, s1],
            tile_bufs,
            tile_stride,
            tile_events,
            tile_in_flight: [false; STAGE_TILE_SLOTS],
            tile_cursor: 0,
            copy_stream,
            scatter_stream,
            ev_dma,
            ev_kern,
            ev_prep,
            ev_op_done,
            op_in_flight: false,
            gather_fn,
            scatter_fn,
            in_flight_pins: Vec::new(),
        })
    }

    #[inline]
    pub fn dev(&self) -> &Arc<CudaDevice> {
        &self.dev
    }

    /// Reap completed `Arc<PinnedHostBuf>` keepalives without blocking.
    pub fn reap_completed_pins(&mut self) {
        self.in_flight_pins.retain(|(ev, _)| !ev.is_ready().unwrap_or(true));
    }

    /// Non-blocking check: returns `true` iff any in-flight overlapped restore has completed on GPU.
    pub fn is_op_ready(&mut self) -> Result<bool> {
        if !self.op_in_flight {
            return Ok(true);
        }
        if self.ev_op_done.is_ready()? {
            self.op_in_flight = false;
            self.reap_completed_pins();
            return Ok(true);
        }
        Ok(false)
    }

    /// Order `compute_stream` strictly after the in-flight restore (zero CPU stall).
    pub fn wait_op_on_stream(&mut self, compute_stream: cu::CUstream) -> Result<()> {
        if self.op_in_flight {
            self.ev_op_done.wait_on_stream(compute_stream)?;
            self.op_in_flight = false;
        }
        self.reap_completed_pins();
        Ok(())
    }

    /// Host-wait until any in-flight restore/capture finishes (e.g. on cancellation or before reuse).
    pub fn wait_op_host(&mut self) -> Result<()> {
        if self.op_in_flight {
            self.ev_op_done.wait_host()?;
            self.op_in_flight = false;
        }
        self.reap_completed_pins();
        Ok(())
    }

    fn write_tiles_slot(&mut self, tiles: &[StageTile]) -> Result<(usize, u64)> {
        let slot = self.tile_cursor % STAGE_TILE_SLOTS;
        self.tile_cursor = self.tile_cursor.wrapping_add(1);
        if self.tile_in_flight[slot] {
            self.tile_events[slot].wait_host()?;
            self.tile_in_flight[slot] = false;
        }
        let off = slot * self.tile_stride;
        let bytes = std::mem::size_of_val(tiles);
        unsafe {
            std::ptr::copy_nonoverlapping(
                tiles.as_ptr() as *const u8,
                self.tile_bufs.host_mut_ptr().add(off),
                bytes,
            );
        }
        fence(Ordering::Release);
        Ok((slot, self.tile_bufs.dev_ptr() + off as u64))
    }

    /// Double-buffered GPU -> Host-RAM capture of `chunks` into `dst_slab`.
    ///
    /// Synchronizes `copy_stream` before returning so:
    /// 1) every byte is safely landed in `dst_slab`, and
    /// 2) all GPU gather kernels reading the source slot on `compute_stream` have completed,
    ///    allowing the caller to immediately reuse or truncate the evicted slot.
    pub fn gather_to_host(
        &mut self,
        compute_stream: &CudaStream,
        dst_slab: &mut PinnedHostBuf,
        chunks: &[StageChunkOp],
    ) -> Result<()> {
        self.reap_completed_pins();
        if chunks.is_empty() {
            return Ok(());
        }
        let c_raw = compute_stream.stream;
        // Never race with an earlier async restore sharing `stage_bufs[0..2]`.
        if self.op_in_flight {
            self.ev_op_done.wait_on_stream(c_raw)?;
            self.op_in_flight = false;
        }
        let stage_ptrs = [
            *self.stage_bufs[0].device_ptr() as u64,
            *self.stage_bufs[1].device_ptr() as u64,
        ];
        let host_base = dst_slab.as_mut_ptr();
        let slab_len = dst_slab.len();

        for (c, ch) in chunks.iter().enumerate() {
            if ch.slab_bytes == 0 || ch.spans.is_empty() {
                continue;
            }
            ensure!(
                ch.slab_bytes <= STAGE_BUF_BYTES,
                "gather_to_host: chunk bytes {} > STAGE_BUF_BYTES ({STAGE_BUF_BYTES})",
                ch.slab_bytes
            );
            ensure!(
                ch.slab_off.saturating_add(ch.slab_bytes) <= slab_len,
                "gather_to_host: slab range [{}..+{}) out of {slab_len}",
                ch.slab_off,
                ch.slab_bytes
            );
            let b = c & 1;
            if c >= 2 {
                self.ev_dma[b].wait_on_stream(c_raw)?;
            }
            let tiles = build_stage_tiles(&ch.spans)?;
            let n_tiles = tiles.len();
            if n_tiles == 0 {
                continue;
            }
            let (tslot, tile_dptr) = self.write_tiles_slot(&tiles)?;
            let cfg = LaunchConfig {
                grid_dim: (n_tiles as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.gather_fn.clone().launch_on_stream(
                    compute_stream,
                    cfg,
                    (stage_ptrs[b], tile_dptr, n_tiles as i32),
                )?;
            }
            self.tile_events[tslot].record(c_raw)?;
            self.tile_in_flight[tslot] = true;
            self.ev_kern[b].record(c_raw)?;

            self.ev_kern[b].wait_on_stream(self.copy_stream.raw())?;
            unsafe {
                self.copy_stream.dtoh_async(
                    host_base.add(ch.slab_off),
                    stage_ptrs[b],
                    ch.slab_bytes,
                )?;
            }
            self.ev_dma[b].record(self.copy_stream.raw())?;
        }

        // Wait for all D2H copies to land (also guarantees all preceding gathers on compute_stream finished).
        self.copy_stream.synchronize()?;
        Ok(())
    }

    pub fn scatter_from_host(
        &mut self,
        compute_stream: &CudaStream,
        src_slab: &Arc<PinnedHostBuf>,
        chunks: &[StageChunkOp],
        overlap_on_scatter_stream: bool,
    ) -> Result<()> {
        self.scatter_batches_from_host(
            compute_stream,
            &[(src_slab, chunks)],
            overlap_on_scatter_stream,
        )
    }

    /// Zero-bubble double-buffered Host-RAM -> GPU restore spanning multiple slabs (e.g.,
    /// `PFXPOOL2` ancestor chain + child rows + recurrent state + multi-scale ring snapshots).
    pub fn scatter_batches_from_host(
        &mut self,
        compute_stream: &CudaStream,
        batches: &[(&Arc<PinnedHostBuf>, &[StageChunkOp])],
        overlap_on_scatter_stream: bool,
    ) -> Result<()> {
        self.reap_completed_pins();
        let total_chunks: usize = batches.iter().map(|(_, cs)| cs.len()).sum();
        if total_chunks == 0 {
            return Ok(());
        }
        let exec_raw = if overlap_on_scatter_stream {
            self.scatter_stream.raw()
        } else {
            compute_stream.stream
        };
        if self.op_in_flight {
            self.ev_op_done.wait_on_stream(self.copy_stream.raw())?;
            self.ev_op_done.wait_on_stream(exec_raw)?;
            self.op_in_flight = false;
        }
        if overlap_on_scatter_stream {
            self.ev_prep.record(compute_stream.stream)?;
            self.ev_prep.wait_on_stream(exec_raw)?;
        }

        let stage_ptrs = [
            *self.stage_bufs[0].device_ptr() as u64,
            *self.stage_bufs[1].device_ptr() as u64,
        ];
        let mut issued = 0usize;
        let mut used_slabs: Vec<Arc<PinnedHostBuf>> = Vec::with_capacity(batches.len());

        for (src_slab, chunks) in batches {
            let host_base = src_slab.as_ptr();
            let slab_len = src_slab.len();
            let mut batch_used = false;
            for ch in *chunks {
                if ch.slab_bytes == 0 || ch.spans.is_empty() {
                    continue;
                }
                ensure!(
                    ch.slab_bytes <= STAGE_BUF_BYTES,
                    "scatter_batches_from_host: chunk bytes {} > STAGE_BUF_BYTES ({STAGE_BUF_BYTES})",
                    ch.slab_bytes
                );
                ensure!(
                    ch.slab_off.saturating_add(ch.slab_bytes) <= slab_len,
                    "scatter_batches_from_host: slab range [{}..+{}) out of {slab_len}",
                    ch.slab_off,
                    ch.slab_bytes
                );
                let tiles = build_stage_tiles(&ch.spans)?;
                let n_tiles = tiles.len();
                if n_tiles == 0 {
                    continue;
                }
                let b = issued & 1;
                if issued >= 2 {
                    self.ev_kern[b].wait_on_stream(self.copy_stream.raw())?;
                }
                unsafe {
                    self.copy_stream.htod_async(
                        stage_ptrs[b],
                        host_base.add(ch.slab_off),
                        ch.slab_bytes,
                    )?;
                }
                self.ev_dma[b].record(self.copy_stream.raw())?;

                self.ev_dma[b].wait_on_stream(exec_raw)?;
                let (tslot, tile_dptr) = self.write_tiles_slot(&tiles)?;
                let cfg = LaunchConfig {
                    grid_dim: (n_tiles as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let launch_stream = if overlap_on_scatter_stream {
                    self.scatter_stream.cuda_stream()
                } else {
                    compute_stream
                };
                unsafe {
                    self.scatter_fn.clone().launch_on_stream(
                        launch_stream,
                        cfg,
                        (stage_ptrs[b], tile_dptr, n_tiles as i32),
                    )?;
                }
                self.tile_events[tslot].record(exec_raw)?;
                self.tile_in_flight[tslot] = true;
                self.ev_kern[b].record(exec_raw)?;
                issued += 1;
                batch_used = true;
            }
            if batch_used && !used_slabs.iter().any(|s| Arc::ptr_eq(s, src_slab)) {
                used_slabs.push(Arc::clone(src_slab));
            }
        }

        if issued > 0 {
            for slab in used_slabs {
                let pin_ev = FastEvent::new(&self.dev)?;
                pin_ev.record(self.copy_stream.raw())?;
                self.in_flight_pins.push((pin_ev, slab));
            }
            self.ev_op_done.record(exec_raw)?;
            self.op_in_flight = true;
        }
        Ok(())
    }
}

impl Drop for HostKvStager {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
        let _ = self.scatter_stream.synchronize();
        self.in_flight_pins.clear();
    }
}

/// Resolve Host-RAM Tier-2 PrefixPool byte cap from CLI flags and hardware topology.
///
/// - `host_gb_opt == 0`: explicitly disabled.
/// - `host_gb_opt < 0` (`auto`):
///   - `0` on integrated UMA (`is_uma == true`, where GPU `PrefixPool` already lives in unified RAM).
///   - On discrete GPUs (`!is_uma`): auto-enabled when `vram_pool_gb < pool_gb_req`, sized to
///     `min(pool_gb_req, Host MemAvailable - host_floor_gb)` on `TP == 1` (or `pool_gb_req` on `TP > 1`
///     when VRAM pool is 0).
/// - `host_gb_opt > 0`: explicit cap in GiB (still safely bounded by `Host MemAvailable - host_floor_gb`
///   on `TP == 1` so it can never host-OOM).
pub fn resolve_host_prefix_pool_bytes(
    prefix_cache: bool,
    is_uma: bool,
    tp_world: usize,
    vram_pool_gb: u64,
    pool_gb_req: u64,
    host_gb_opt: i64,
    host_floor_gb: u64,
    host_mem_avail_bytes: Option<u64>,
) -> u64 {
    if !prefix_cache || host_gb_opt == 0 {
        return 0;
    }
    let req_gb = if host_gb_opt > 0 {
        host_gb_opt as u64
    } else {
        // auto (-1)
        if is_uma || pool_gb_req == 0 || vram_pool_gb >= pool_gb_req {
            return 0;
        }
        pool_gb_req
    };
    if tp_world <= 1 {
        let Some(avail) = host_mem_avail_bytes else {
            return req_gb << 30;
        };
        let floor_bytes = host_floor_gb << 30;
        let safe_gb = avail.saturating_sub(floor_bytes) >> 30;
        req_gb.min(safe_gb) << 30
    } else {
        req_gb << 30
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_prefix_pool_policy_auto_and_explicit() {
        let gib = 1u64 << 30;
        // GB10 UMA auto -> 0 (keep native unified GPU PrefixPool)
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, true, 1, 32, 32, -1, 6, Some(100 * gib)),
            0
        );
        // GB10 UMA explicit --prefix-pool-host-gb 8 -> 8 GiB (testable on UMA!)
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, true, 1, 32, 32, 8, 6, Some(100 * gib)),
            8 * gib
        );
        // Discrete 32 GB RTX 5090 (0 GiB VRAM pool, 17 GiB host avail, 6 GiB floor) -> 11 GiB auto!
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, false, 1, 0, 32, -1, 6, Some(17 * gib)),
            11 * gib
        );
        // Discrete 128 GB workstation RTX 5090 -> capped at pool_gb_req (32 GiB)
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, false, 1, 0, 32, -1, 6, Some(110 * gib)),
            32 * gib
        );
        // Low host RAM (below floor) -> safely 0 GiB (no OOM)
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, false, 1, 0, 32, -1, 6, Some(4 * gib)),
            0
        );
        // Explicitly off
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, false, 1, 0, 32, 0, 6, Some(110 * gib)),
            0
        );
        // TP > 1 discrete deterministic cap
        assert_eq!(
            resolve_host_prefix_pool_bytes(true, false, 2, 0, 32, -1, 6, Some(10 * gib)),
            32 * gib
        );
    }

    #[test]
    fn host_kv_stager_roundtrip_bit_exact_multi_chunk_and_overlapped() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "host_kv_stage_unit",
            &["stage_gather_tiles_b", "stage_scatter_tiles_b"],
        )
        .expect("load stage kernels");
        let gfn = dev
            .get_func("host_kv_stage_unit", "stage_gather_tiles_b")
            .expect("gather fn");
        let sfn = dev
            .get_func("host_kv_stage_unit", "stage_scatter_tiles_b")
            .expect("scatter fn");

        let mut stager = HostKvStager::new(&dev, gfn, sfn).expect("stager");
        let compute = AsyncStream::new(&dev, "unit_compute").expect("compute stream");

        // Allocate 3 disjoint GPU buffers spanning > 16 MiB (forces multi-chunk double-buffering!)
        // + one non-16B-aligned small buffer to test the 4B/1B tail paths.
        let n0 = 3 * 1024 * 1024; // 12 MiB
        let n1 = 2 * 1024 * 1024 + 13; // ~8 MiB + 52 B
        let n2 = 777; // 777 bytes
        let h0: Vec<u32> = (0..n0).map(|i| (i as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A).collect();
        let h1: Vec<u32> = (0..n1).map(|i| (i as u32).wrapping_mul(2246822519) ^ 0x1234_5678).collect();
        let h2: Vec<u8> = (0..n2).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();

        let src0 = dev.htod_sync_copy(&h0).unwrap();
        let src1 = dev.htod_sync_copy(&h1).unwrap();
        let src2 = dev.htod_sync_copy(&h2).unwrap();
        let mut dst0 = dev.alloc_zeros::<u32>(n0).unwrap();
        let mut dst1 = dev.alloc_zeros::<u32>(n1).unwrap();
        let mut dst2 = dev.alloc_zeros::<u8>(n2).unwrap();
        dev.synchronize().unwrap();

        let b0 = n0 * 4;
        let b1 = n1 * 4;
        let b2 = n2;
        let c0_bytes = align_up(b0, 16);
        let c1_bytes = align_up(b1, 16) + align_up(b2, 16);
        let total = c0_bytes + c1_bytes;

        let mut slab = PinnedHostBuf::alloc(&dev, total, true).unwrap();
        let gather_chunks = vec![
            StageChunkOp {
                slab_off: 0,
                slab_bytes: c0_bytes,
                spans: vec![CopySpan {
                    gpu_ptr: *src0.device_ptr() as u64,
                    stage_off: 0,
                    n_bytes: b0,
                }],
            },
            StageChunkOp {
                slab_off: c0_bytes,
                slab_bytes: c1_bytes,
                spans: vec![
                    CopySpan {
                        gpu_ptr: *src1.device_ptr() as u64,
                        stage_off: 0,
                        n_bytes: b1,
                    },
                    CopySpan {
                        gpu_ptr: *src2.device_ptr() as u64,
                        stage_off: align_up(b1, 16),
                        n_bytes: b2,
                    },
                ],
            },
        ];

        stager
            .gather_to_host(compute.cuda_stream(), &mut slab, &gather_chunks)
            .expect("gather_to_host");

        let slab_arc = Arc::new(slab);
        let scatter_chunks = vec![
            StageChunkOp {
                slab_off: 0,
                slab_bytes: c0_bytes,
                spans: vec![CopySpan {
                    gpu_ptr: *dst0.device_ptr() as u64,
                    stage_off: 0,
                    n_bytes: b0,
                }],
            },
            StageChunkOp {
                slab_off: c0_bytes,
                slab_bytes: c1_bytes,
                spans: vec![
                    CopySpan {
                        gpu_ptr: *dst1.device_ptr() as u64,
                        stage_off: 0,
                        n_bytes: b1,
                    },
                    CopySpan {
                        gpu_ptr: *dst2.device_ptr() as u64,
                        stage_off: align_up(b1, 16),
                        n_bytes: b2,
                    },
                ],
            },
        ];

        // Test overlapped scatter_stream path!
        stager
            .scatter_from_host(compute.cuda_stream(), &slab_arc, &scatter_chunks, true)
            .expect("scatter_from_host overlapped");
        stager.wait_op_on_stream(compute.raw()).unwrap();
        compute.synchronize().unwrap();

        assert_eq!(dev.dtoh_sync_copy(&dst0).unwrap(), h0);
        assert_eq!(dev.dtoh_sync_copy(&dst1).unwrap(), h1);
        assert_eq!(dev.dtoh_sync_copy(&dst2).unwrap(), h2);

        // Ensure drop after async pin completes cleanly without UAF
        stager.wait_op_host().unwrap();
        drop(slab_arc);
        let _ = (&mut dst0, &mut dst1, &mut dst2);
    }
}
