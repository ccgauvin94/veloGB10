//! Zero-copy pinned `DEVICEMAP` step-input/output staging (`--dma-bypass auto|on|off`).
//!
//! Replaces 6..36 separate pageable `cuMemcpyHtoDAsync` metadata uploads per decode/draft/verify
//! step with ONE 1-CTA kernel launch (`dma_bypass_scatter_b`) reading directly from a ring of
//! pinned `CU_MEMHOSTALLOC_DEVICEMAP` host frames, plus a matching 1-CTA readback kernel
//! (`dma_bypass_gather_b`) for small per-step device-to-host results (`out_nacc`, `out_term`,
//! `sample_host_pack`).
//!
//! Key properties:
//! - **Zero PCIe H2D/D2H copy-engine traffic** for step metadata: active decode steps never sit
//!   behind queued background weight (`moe_tier`) or Host-RAM KV restoration DMAs.
//! - **Zero pageable bounce-buffer overhead**: CPU writes directly into a 16B-aligned mapped frame;
//!   the GPU pulls/pushes with coalesced `uint4` transactions in a single 1-CTA launch (`~3–6 us`).
//! - **100% async race-free**: ring of `N_RING = 8` frames guarded by lightweight non-timing
//!   `CUevent`s (`cuEventQuery` fast path, `cuEventSynchronize` only if a slot is still in flight).
//! - **Automatic fallback**: if `--dma-bypass off` or `cuMemHostAlloc(DEVICEMAP | PORTABLE)` is
//!   rejected by container `RLIMIT_MEMLOCK`, transparently falls back to `cuMemcpyHtoDAsync` /
//!   `cuMemcpyDtoHAsync` with zero behavioral change.

use anyhow::{bail, ensure, Result};
use cudarc::driver::sys as cu;
use cudarc::driver::CudaDevice;
use std::sync::atomic::{fence, Ordering};
use std::sync::Arc;

/// Maximum number of disjoint device targets packed into a single 1-CTA scatter/gather launch.
pub const MAX_DMA_BYPASS_SEGS: usize = 24;

/// Size of the 16-byte-aligned descriptor table at the start of every frame (`24 * 16 = 384 B`).
pub const DMA_BYPASS_HEADER_BYTES: usize = MAX_DMA_BYPASS_SEGS * std::mem::size_of::<DmaBypassSeg>();

/// Number of independent ring frames per upload/readback ring (prevents host-GPU races even
/// across multiple back-to-back async uploads within one step without an intervening sync).
pub const DMA_BYPASS_RING_SLOTS: usize = 8;

/// Mirror of `struct DmaBypassSeg` in `kernels/gpu_batch/08_attn_reduce_sample.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaBypassSeg {
    pub dev_ptr: u64,
    pub host_off: u32,
    pub n_bytes: u32,
}

const _: () = assert!(std::mem::size_of::<DmaBypassSeg>() == 16);
const _: () = assert!(DMA_BYPASS_HEADER_BYTES % 16 == 0);

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

/// Resolved `--dma-bypass` policy (`auto` / `on` -> enabled; `off` -> legacy `cuMemcpy*Async`).
pub fn dma_bypass_enabled() -> bool {
    match crate::opts::var(crate::opt!("dma-bypass"))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("off" | "0" | "false" | "no") => false,
        _ => true,
    }
}

/// Pinned, device-mapped host memory allocation (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`).
///
/// Safe to read/write on CPU (cache-coherent normal memory, NOT write-combined) AND directly
/// accessible from CUDA kernels via `dev_ptr()`.
pub struct MappedHostBuf {
    dev: Arc<CudaDevice>,
    host_ptr: *mut u8,
    dev_ptr: u64,
    len: usize,
}

unsafe impl Send for MappedHostBuf {}
unsafe impl Sync for MappedHostBuf {}

impl MappedHostBuf {
    /// Allocate `len` bytes of pinned `DEVICEMAP | PORTABLE` host memory.
    pub fn alloc(dev: &Arc<CudaDevice>, len: usize) -> Result<Self> {
        ensure!(len > 0, "MappedHostBuf::alloc(0)");
        dev.bind_to_thread()?;
        let mut host: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = (cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE) as u32;
        let r0 = unsafe { cu::cuMemHostAlloc(&mut host, len, flags) };
        if r0 != cu::CUresult::CUDA_SUCCESS || host.is_null() {
            bail!("cuMemHostAlloc(DEVICEMAP|PORTABLE, {len} B) failed: {r0:?}");
        }
        let mut dptr: cu::CUdeviceptr = 0;
        let r1 = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dptr, host, 0) };
        if r1 != cu::CUresult::CUDA_SUCCESS || dptr == 0 {
            unsafe {
                let _ = cu::cuMemFreeHost(host);
            }
            bail!("cuMemHostGetDevicePointer_v2({len} B) failed: {r1:?}");
        }
        unsafe {
            std::ptr::write_bytes(host as *mut u8, 0, len);
        }
        Ok(Self {
            dev: Arc::clone(dev),
            host_ptr: host as *mut u8,
            dev_ptr: dptr as u64,
            len,
        })
    }

    #[inline]
    pub fn host_ptr(&self) -> *const u8 {
        self.host_ptr
    }

    #[inline]
    pub fn host_mut_ptr(&mut self) -> *mut u8 {
        self.host_ptr
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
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
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }
}

impl Drop for MappedHostBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = self.dev.bind_to_thread();
            unsafe {
                let _ = cu::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
            }
            self.host_ptr = std::ptr::null_mut();
            self.dev_ptr = 0;
            self.len = 0;
        }
    }
}

/// Lightweight RAII wrapper around a non-timing CUDA event (`CU_EVENT_DISABLE_TIMING`).
pub struct FastEvent {
    dev: Arc<CudaDevice>,
    raw: cu::CUevent,
}

unsafe impl Send for FastEvent {}
unsafe impl Sync for FastEvent {}

impl FastEvent {
    pub fn new(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread()?;
        let mut raw: cu::CUevent = std::ptr::null_mut();
        let r = unsafe {
            cu::cuEventCreate(&mut raw, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "cuEventCreate failed: {r:?}"
        );
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
        })
    }

    #[inline]
    pub fn raw(&self) -> cu::CUevent {
        self.raw
    }

    #[inline]
    pub fn record(&self, stream: cu::CUstream) -> Result<()> {
        let r = unsafe { cu::cuEventRecord(self.raw, stream) };
        ensure!(r == cu::CUresult::CUDA_SUCCESS, "cuEventRecord failed: {r:?}");
        Ok(())
    }

    /// Returns `true` if completed, `false` if still in flight.
    #[inline]
    pub fn is_ready(&self) -> Result<bool> {
        let r = unsafe { cu::cuEventQuery(self.raw) };
        match r {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => bail!("cuEventQuery failed: {other:?}"),
        }
    }

    /// Wait on CPU until event completes (fast non-blocking query first).
    #[inline]
    pub fn wait_host(&self) -> Result<()> {
        if self.is_ready()? {
            return Ok(());
        }
        let r = unsafe { cu::cuEventSynchronize(self.raw) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "cuEventSynchronize failed: {r:?}"
        );
        Ok(())
    }

    /// Make `stream` wait until this event completes (GPU-side, zero CPU stall).
    #[inline]
    pub fn wait_on_stream(&self, stream: cu::CUstream) -> Result<()> {
        let r = unsafe { cu::cuStreamWaitEvent(stream, self.raw, 0) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "cuStreamWaitEvent failed: {r:?}"
        );
        Ok(())
    }
}

impl Drop for FastEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.dev.bind_to_thread();
            unsafe {
                let _ = cu::cuEventDestroy_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Raw `CUfunction` handle for `dma_bypass_scatter_b` / `dma_bypass_gather_b` fetched once from a
/// loaded CUDA module (allows launching on any raw `CUstream` without extra hash lookups).
#[derive(Clone, Copy)]
pub struct RawKernelFn(pub cu::CUfunction);

unsafe impl Send for RawKernelFn {}
unsafe impl Sync for RawKernelFn {}

/// Resolve raw `CUfunction` from a `cudarc::driver::CudaFunction`.
///
/// NOTE: `cudarc` 0.9 exposes `CudaFunction::launch_on_stream` directly, so we store
/// `cudarc::driver::CudaFunction` in `StepUploadRing` and launch via `LaunchAsync::launch_on_stream`
/// (100% safe & version-independent!).
use cudarc::driver::{CudaFunction, CudaStream, LaunchAsync, LaunchConfig};

/// Safe `CUfunction` wrapper for `PtxModule`-backed engines using raw CUDA driver handles.
#[derive(Clone, Copy)]
pub struct RawCuFn(pub cu::CUfunction);
unsafe impl Send for RawCuFn {}
unsafe impl Sync for RawCuFn {}

enum StepKernel {
    Cudarc(CudaFunction),
    Raw(RawCuFn),
}

impl StepKernel {
    fn launch_1cta(
        &self,
        cudarc_stream: Option<&CudaStream>,
        raw_stream: cu::CUstream,
        frame_dev_ptr: u64,
        n_segs: i32,
    ) -> Result<()> {
        match self {
            Self::Cudarc(f) => {
                let st = cudarc_stream.expect("StepKernel::Cudarc requires CudaStream");
                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe { f.clone().launch_on_stream(st, cfg, (frame_dev_ptr, n_segs)) }?;
                Ok(())
            }
            Self::Raw(RawCuFn(f)) => {
                let mut a0 = frame_dev_ptr;
                let mut a1 = n_segs;
                let mut params = [
                    (&mut a0 as *mut u64) as *mut std::ffi::c_void,
                    (&mut a1 as *mut i32) as *mut std::ffi::c_void,
                ];
                let r = unsafe {
                    cu::cuLaunchKernel(
                        *f,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        raw_stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                ensure!(r == cu::CUresult::CUDA_SUCCESS, "StepKernel::Raw cuLaunchKernel: {r:?}");
                Ok(())
            }
        }
    }
}

/// Ring-buffered 1-CTA `DEVICEMAP` DMA-bypass staging ring for per-step H2D metadata uploads
/// (`dma_bypass_scatter_b`) and D2H small readbacks (`dma_bypass_gather_b`).
///
/// Thread-safety: wrap in `parking_lot::Mutex` or own `&mut` inside scratch structs (`PackedBatchScratch`).
pub struct StepUploadRing {
    /// Backing pinned `DEVICEMAP` buffer of `DMA_BYPASS_RING_SLOTS * frame_stride` bytes.
    /// `None` when `--dma-bypass off` or pinned allocation fell back to legacy async copies.
    buf: Option<MappedHostBuf>,
    frame_stride: usize,
    events: Vec<FastEvent>,
    in_flight: [bool; DMA_BYPASS_RING_SLOTS],
    cursor: usize,
    scatter_fn: StepKernel,
    gather_fn: StepKernel,
    /// Persistent host fallback staging buffer for readbacks when `buf` is `None`.
    fallback_buf: Vec<u8>,
}

impl StepUploadRing {
    fn new_with_kernels(
        dev: &Arc<CudaDevice>,
        frame_payload_bytes: usize,
        scatter_fn: StepKernel,
        gather_fn: StepKernel,
    ) -> Self {
        let frame_stride = align_up(DMA_BYPASS_HEADER_BYTES + frame_payload_bytes.max(4096), 4096);
        let total_bytes = frame_stride * DMA_BYPASS_RING_SLOTS;
        let enabled = dma_bypass_enabled();
        let (buf, events) = if enabled {
            match MappedHostBuf::alloc(dev, total_bytes) {
                Ok(b) => {
                    let mut evs = Vec::with_capacity(DMA_BYPASS_RING_SLOTS);
                    let mut ok = true;
                    for _ in 0..DMA_BYPASS_RING_SLOTS {
                        match FastEvent::new(dev) {
                            Ok(e) => evs.push(e),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        (Some(b), evs)
                    } else {
                        (None, Vec::new())
                    }
                }
                Err(_) => (None, Vec::new()),
            }
        } else {
            (None, Vec::new())
        };
        Self {
            buf,
            frame_stride,
            events,
            in_flight: [false; DMA_BYPASS_RING_SLOTS],
            cursor: 0,
            scatter_fn,
            gather_fn,
            fallback_buf: Vec::new(),
        }
    }

    /// Create a ring with `DMA_BYPASS_RING_SLOTS` frames of `frame_payload_bytes` payload each.
    pub fn new(
        dev: &Arc<CudaDevice>,
        frame_payload_bytes: usize,
        scatter_fn: CudaFunction,
        gather_fn: CudaFunction,
    ) -> Self {
        Self::new_with_kernels(
            dev,
            frame_payload_bytes,
            StepKernel::Cudarc(scatter_fn),
            StepKernel::Cudarc(gather_fn),
        )
    }

    /// Create a ring bound to raw `CUfunction` handles (for `PtxModule`-based engines).
    pub fn new_raw(
        dev: &Arc<CudaDevice>,
        frame_payload_bytes: usize,
        scatter_fn: cu::CUfunction,
        gather_fn: cu::CUfunction,
    ) -> Self {
        Self::new_with_kernels(
            dev,
            frame_payload_bytes,
            StepKernel::Raw(RawCuFn(scatter_fn)),
            StepKernel::Raw(RawCuFn(gather_fn)),
        )
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.buf.is_some()
    }

    #[inline]
    pub fn frame_payload_cap(&self) -> usize {
        self.frame_stride - DMA_BYPASS_HEADER_BYTES
    }

    /// Begin packing a batch of H2D segments destined for `stream`.
    /// Call `push_slice` / `push_bytes` for each target, then `commit()` to fire ONE
    /// 1-CTA `dma_bypass_scatter_b` kernel (or legacy `cuMemcpyHtoDAsync` when disabled).
    pub fn begin_upload<'a>(&'a mut self, stream: &'a CudaStream) -> StepUploadBatch<'a> {
        self.begin_upload_inner(Some(stream), stream.stream)
    }

    /// Begin packing an H2D batch targeting a raw `CUstream` (for `PtxModule`-based engines).
    pub fn begin_upload_raw<'a>(&'a mut self, stream: cu::CUstream) -> StepUploadBatch<'a> {
        self.begin_upload_inner(None, stream)
    }

    fn begin_upload_inner<'a>(
        &'a mut self,
        cudarc_stream: Option<&'a CudaStream>,
        raw_stream: cu::CUstream,
    ) -> StepUploadBatch<'a> {
        let slot = self.cursor % DMA_BYPASS_RING_SLOTS;
        self.cursor = self.cursor.wrapping_add(1);
        if self.buf.is_some() && self.in_flight[slot] {
            let _ = self.events[slot].wait_host();
            self.in_flight[slot] = false;
        }
        StepUploadBatch {
            ring: self,
            slot,
            cudarc_stream,
            raw_stream,
            n_segs: 0,
            payload_off: DMA_BYPASS_HEADER_BYTES,
            segs: [DmaBypassSeg::default(); MAX_DMA_BYPASS_SEGS],
            overflowed: false,
        }
    }

    /// Enqueue a 1-CTA GPU -> pinned-host readback of up to `MAX_DMA_BYPASS_SEGS` small device
    /// slices on `stream`, returning a `ReadbackTicket` whose slices are readable after the caller's
    /// single `cuStreamSynchronize(stream)`.
    ///
    /// - When `DEVICEMAP` is active: launches ONE 1-CTA `dma_bypass_gather_b` on `stream` (ZERO
    ///   D2H DMA copy-engine ops, ZERO extra syncs!).
    /// - When disabled: enqueues `cuMemcpyDtoHAsync_v2` into `fallback_buf` on `stream`.
    pub fn begin_readback<'a>(&'a mut self, stream: &'a CudaStream) -> StepReadbackBatch<'a> {
        self.begin_readback_inner(Some(stream), stream.stream)
    }

    /// Begin packing a D2H readback targeting a raw `CUstream` (for `PtxModule`-based engines).
    pub fn begin_readback_raw<'a>(&'a mut self, stream: cu::CUstream) -> StepReadbackBatch<'a> {
        self.begin_readback_inner(None, stream)
    }

    fn begin_readback_inner<'a>(
        &'a mut self,
        cudarc_stream: Option<&'a CudaStream>,
        raw_stream: cu::CUstream,
    ) -> StepReadbackBatch<'a> {
        let slot = self.cursor % DMA_BYPASS_RING_SLOTS;
        self.cursor = self.cursor.wrapping_add(1);
        if self.buf.is_some() && self.in_flight[slot] {
            let _ = self.events[slot].wait_host();
            self.in_flight[slot] = false;
        }
        StepReadbackBatch {
            ring: self,
            slot,
            cudarc_stream,
            raw_stream,
            n_segs: 0,
            payload_off: DMA_BYPASS_HEADER_BYTES,
            segs: [DmaBypassSeg::default(); MAX_DMA_BYPASS_SEGS],
        }
    }

    /// Borrow the raw bytes of a previously committed readback frame (`slot`) AFTER `stream` sync.
    #[inline]
    pub fn readback_bytes(&self, slot: usize, host_off: usize, n_bytes: usize) -> &[u8] {
        if let Some(buf) = &self.buf {
            let base = slot * self.frame_stride + host_off;
            &buf.as_slice()[base..base + n_bytes]
        } else {
            let off = host_off - DMA_BYPASS_HEADER_BYTES;
            &self.fallback_buf[off..off + n_bytes]
        }
    }

    /// Copy typed slice out of a completed readback ticket segment.
    #[inline]
    pub fn readback_copy_slice<T: Copy>(&self, ticket: &ReadbackTicket, seg_idx: usize, dst: &mut [T]) {
        let seg = ticket.segs[seg_idx];
        let want_bytes = std::mem::size_of_val(dst);
        debug_assert_eq!(seg.n_bytes as usize, want_bytes);
        let src = self.readback_bytes(ticket.slot, seg.host_off as usize, want_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut u8, want_bytes);
        }
    }

    /// Return a `Vec<T>` from a completed readback ticket segment.
    #[inline]
    pub fn readback_vec<T: Copy + Default>(&self, ticket: &ReadbackTicket, seg_idx: usize) -> Vec<T> {
        let seg = ticket.segs[seg_idx];
        let elem = std::mem::size_of::<T>();
        debug_assert_eq!(seg.n_bytes as usize % elem, 0);
        let mut out = vec![T::default(); seg.n_bytes as usize / elem];
        self.readback_copy_slice(ticket, seg_idx, &mut out);
        out
    }
}

/// Active H2D batch builder writing directly into a pinned `DEVICEMAP` ring frame.
pub struct StepUploadBatch<'a> {
    ring: &'a mut StepUploadRing,
    slot: usize,
    cudarc_stream: Option<&'a CudaStream>,
    raw_stream: cu::CUstream,
    n_segs: usize,
    payload_off: usize,
    segs: [DmaBypassSeg; MAX_DMA_BYPASS_SEGS],
    overflowed: bool,
}

impl<'a> StepUploadBatch<'a> {
    /// Append a typed host slice targeting device pointer `dst_dev_ptr`.
    #[inline]
    pub fn push_slice<T: Copy>(&mut self, dst_dev_ptr: u64, src: &[T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.push_bytes(dst_dev_ptr, bytes)
    }

    /// Append raw host bytes targeting device pointer `dst_dev_ptr`.
    #[inline]
    pub fn push_bytes(&mut self, dst_dev_ptr: u64, src: &[u8]) -> Result<()> {
        let nb = src.len();
        if nb == 0 {
            return Ok(());
        }
        // Check whether this segment fits in the mapped frame; if not (or if bypass is disabled),
        // fall back directly to stream-ordered `cuMemcpyHtoDAsync_v2` for this segment.
        let off = align_up(self.payload_off, 16);
        let fits = self.ring.buf.is_some()
            && !self.overflowed
            && self.n_segs < MAX_DMA_BYPASS_SEGS
            && off.saturating_add(nb) <= self.ring.frame_stride;
        if fits {
            let base = self.slot * self.ring.frame_stride;
            let buf = self.ring.buf.as_mut().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    buf.host_mut_ptr().add(base + off),
                    nb,
                );
            }
            self.segs[self.n_segs] = DmaBypassSeg {
                dev_ptr: dst_dev_ptr,
                host_off: off as u32,
                n_bytes: nb as u32,
            };
            self.n_segs += 1;
            self.payload_off = off + nb;
            Ok(())
        } else {
            if self.ring.buf.is_some() {
                self.overflowed = true;
            }
            let r = unsafe {
                cu::cuMemcpyHtoDAsync_v2(
                    dst_dev_ptr as cu::CUdeviceptr,
                    src.as_ptr() as *const std::ffi::c_void,
                    nb,
                    self.raw_stream,
                )
            };
            ensure!(
                r == cu::CUresult::CUDA_SUCCESS,
                "StepUploadBatch fallback cuMemcpyHtoDAsync({nb} B) failed: {r:?}"
            );
            Ok(())
        }
    }

    /// Commit all queued segments in ONE 1-CTA `dma_bypass_scatter_b` launch on `self.stream`.
    pub fn commit(self) -> Result<()> {
        if self.n_segs == 0 {
            return Ok(());
        }
        let Some(buf) = self.ring.buf.as_mut() else {
            return Ok(());
        };
        let base_off = self.slot * self.ring.frame_stride;
        let hdr_bytes = self.n_segs * std::mem::size_of::<DmaBypassSeg>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.segs.as_ptr() as *const u8,
                buf.host_mut_ptr().add(base_off),
                hdr_bytes,
            );
        }
        // Ensure CPU stores to pinned host RAM are globally visible before GPU doorbell launch.
        fence(Ordering::Release);
        let frame_dev_ptr = buf.dev_ptr() + base_off as u64;
        self.ring
            .scatter_fn
            .launch_1cta(self.cudarc_stream, self.raw_stream, frame_dev_ptr, self.n_segs as i32)?;
        self.ring.events[self.slot].record(self.raw_stream)?;
        self.ring.in_flight[self.slot] = true;
        Ok(())
    }
}

/// Ticket returned by [`StepReadbackBatch::commit`]; valid after syncing the stream.
#[derive(Clone, Copy)]
pub struct ReadbackTicket {
    pub slot: usize,
    pub n_segs: usize,
    pub segs: [DmaBypassSeg; MAX_DMA_BYPASS_SEGS],
}

/// Active D2H batch builder packing small device-to-host readbacks into ONE 1-CTA launch.
pub struct StepReadbackBatch<'a> {
    ring: &'a mut StepUploadRing,
    slot: usize,
    cudarc_stream: Option<&'a CudaStream>,
    raw_stream: cu::CUstream,
    n_segs: usize,
    payload_off: usize,
    segs: [DmaBypassSeg; MAX_DMA_BYPASS_SEGS],
}

impl<'a> StepReadbackBatch<'a> {
    /// Queue a device buffer `[src_dev_ptr .. +n_bytes)` to be copied into this readback frame.
    /// Returns the segment index to pass to `StepUploadRing::readback_copy_slice` / `readback_vec`.
    pub fn push_dev(&mut self, src_dev_ptr: u64, n_bytes: usize) -> Result<usize> {
        ensure!(
            self.n_segs < MAX_DMA_BYPASS_SEGS,
            "StepReadbackBatch exceeded MAX_DMA_BYPASS_SEGS ({MAX_DMA_BYPASS_SEGS})"
        );
        let off = align_up(self.payload_off, 16);
        if self.ring.buf.is_some() {
            ensure!(
                off + n_bytes <= self.ring.frame_stride,
                "StepReadbackBatch payload {} exceeds frame_stride {}",
                off + n_bytes,
                self.ring.frame_stride
            );
        }
        let idx = self.n_segs;
        self.segs[idx] = DmaBypassSeg {
            dev_ptr: src_dev_ptr,
            host_off: off as u32,
            n_bytes: n_bytes as u32,
        };
        self.n_segs += 1;
        self.payload_off = off + n_bytes;
        Ok(idx)
    }

    /// Launch ONE 1-CTA `dma_bypass_gather_b` on `self.stream` (or fallback `cuMemcpyDtoHAsync_v2`).
    pub fn commit(self) -> Result<ReadbackTicket> {
        let ticket = ReadbackTicket {
            slot: self.slot,
            n_segs: self.n_segs,
            segs: self.segs,
        };
        if self.n_segs == 0 {
            return Ok(ticket);
        }
        if let Some(buf) = self.ring.buf.as_mut() {
            let base_off = self.slot * self.ring.frame_stride;
            let hdr_bytes = self.n_segs * std::mem::size_of::<DmaBypassSeg>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.segs.as_ptr() as *const u8,
                    buf.host_mut_ptr().add(base_off),
                    hdr_bytes,
                );
            }
            fence(Ordering::Release);
            let frame_dev_ptr = buf.dev_ptr() + base_off as u64;
            self.ring
                .gather_fn
                .launch_1cta(self.cudarc_stream, self.raw_stream, frame_dev_ptr, self.n_segs as i32)?;
            self.ring.events[self.slot].record(self.raw_stream)?;
            self.ring.in_flight[self.slot] = true;
        } else {
            let total_payload = self.payload_off - DMA_BYPASS_HEADER_BYTES;
            if self.ring.fallback_buf.len() < total_payload {
                self.ring.fallback_buf.resize(total_payload, 0);
            }
            for s in 0..self.n_segs {
                let seg = self.segs[s];
                if seg.n_bytes == 0 {
                    continue;
                }
                let off = seg.host_off as usize - DMA_BYPASS_HEADER_BYTES;
                let r = unsafe {
                    cu::cuMemcpyDtoHAsync_v2(
                        self.ring.fallback_buf.as_mut_ptr().add(off) as *mut std::ffi::c_void,
                        seg.dev_ptr as cu::CUdeviceptr,
                        seg.n_bytes as usize,
                        self.raw_stream,
                    )
                };
                ensure!(
                    r == cu::CUresult::CUDA_SUCCESS,
                    "StepReadbackBatch fallback cuMemcpyDtoHAsync({} B) failed: {r:?}",
                    seg.n_bytes
                );
            }
        }
        Ok(ticket)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::DevicePtr;

    #[test]
    fn dma_bypass_scatter_and_gather_bit_exact_and_unaligned() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "dma_bypass_unit",
            &["dma_bypass_scatter_b", "dma_bypass_gather_b"],
        )
        .expect("load dma_bypass kernels");
        let sf = dev
            .get_func("dma_bypass_unit", "dma_bypass_scatter_b")
            .expect("scatter fn");
        let gf = dev
            .get_func("dma_bypass_unit", "dma_bypass_gather_b")
            .expect("gather fn");

        let mut ring = StepUploadRing::new(&dev, 128 * 1024, sf, gf);
        assert!(ring.is_active(), "DEVICEMAP pinned ring must be active on CUDA GPU");

        let stream = dev.fork_default_stream().expect("fork stream");

        // Test 16B-aligned, 4B-aligned, and 1B-tail unaligned slices across multiple ring wraps!
        let mut d_a = dev.alloc_zeros::<u32>(1027).unwrap();
        let mut d_b = dev.alloc_zeros::<u64>(513).unwrap();
        let mut d_c = dev.alloc_zeros::<u8>(73).unwrap();
        dev.synchronize().unwrap();

        for iter in 0..(DMA_BYPASS_RING_SLOTS * 3) {
            let h_a: Vec<u32> = (0..1027).map(|i| (iter as u32).wrapping_mul(1315423911) ^ (i as u32)).collect();
            let h_b: Vec<u64> = (0..513).map(|i| ((iter as u64) << 32) | (i as u64).wrapping_mul(0x9E37_79B9)).collect();
            let h_c: Vec<u8> = (0..73).map(|i| ((iter * 17 + i * 31) & 0xFF) as u8).collect();

            let mut up = ring.begin_upload(&stream);
            up.push_slice(*d_a.device_ptr() as u64, &h_a).unwrap();
            up.push_slice(*d_b.device_ptr() as u64, &h_b).unwrap();
            // Intentionally write at +1 byte offset to exercise unaligned byte path too
            up.push_bytes(*d_c.device_ptr() as u64 + 1, &h_c[..72]).unwrap();
            up.commit().unwrap();

            let mut rb = ring.begin_readback(&stream);
            let s0 = rb.push_dev(*d_a.device_ptr() as u64, h_a.len() * 4).unwrap();
            let s1 = rb.push_dev(*d_b.device_ptr() as u64, h_b.len() * 8).unwrap();
            let s2 = rb.push_dev(*d_c.device_ptr() as u64 + 1, 72).unwrap();
            let ticket = rb.commit().unwrap();

            unsafe {
                assert_eq!(cu::cuStreamSynchronize(stream.stream), cu::CUresult::CUDA_SUCCESS);
            }
            assert_eq!(ring.readback_vec::<u32>(&ticket, s0), h_a);
            assert_eq!(ring.readback_vec::<u64>(&ticket, s1), h_b);
            assert_eq!(ring.readback_vec::<u8>(&ticket, s2), h_c[..72].to_vec());
        }

        let _ = (&mut d_a, &mut d_b, &mut d_c);
    }
}
