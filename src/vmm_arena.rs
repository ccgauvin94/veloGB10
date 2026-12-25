//! `vmm_arena` — Cross-family 2 MiB-granularity CUDA VMM arena (`cuMemCreate` pinned device memory)
//! backing large static weight slabs (`>= 2 MiB`) on GB10 UMA (`ST-PTX-001`).
//!
//! Empirically probed on NVIDIA GB10 (`sm_121a`, CUDA 13.0):
//!   - `cuMemCreate` (`CU_MEM_ALLOCATION_TYPE_PINNED`, `2 MiB` granularity) sustains
//!     `+7.6% to +14.9%` higher sequential read bandwidth than default 4 KiB `cudaMalloc`
//!     while preserving non-coherent GPU-direct memory semantics (whereas `cudaHostRegister`
//!     or `cudaMallocManaged` + `MADV_HUGEPAGE` forces C2C coherent snooping and loses `12–24%`).
//!   - Sub-allocating 256-byte-aligned slabs out of 64 MiB VMM chunks eliminates per-slab 2 MiB
//!     rounding waste while guaranteeing clean RAII unmap/release/free on drop (never calls
//!     `cuMemFree` on VMM addresses).

use crate::stage_cache::{StageReader, StageWriter};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice, CudaSlice, DevicePtr, DeviceRepr, DeviceSlice, ValidAsZeroBits};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

const PAGE_2M: usize = 2 << 20;
const CHUNK_256M: usize = 256 << 20;
const CHUNK_64M: usize = 64 << 20;
const CHUNK_32M: usize = 32 << 20;
const SLAB_ALIGN: usize = 256;
/// Minimum tensor size routed into the 2 MiB VMM arena (tiny vectors/scales stay in `CudaSlice`).
pub const VMM_MIN_BYTES: usize = 2 << 20;

fn vmm_chunk_target(is_uma: bool, total_vram_bytes: Option<u64>) -> usize {
    if is_uma {
        return CHUNK_256M;
    }
    match total_vram_bytes {
        Some(t) if t <= (16u64 << 30) => CHUNK_32M,
        Some(t) if t <= (36u64 << 30) => CHUNK_64M,
        _ => CHUNK_256M,
    }
}

struct VmmChunk {
    va: cu::CUdeviceptr,
    bytes: usize,
    handle: cu::CUmemGenericAllocationHandle,
    cursor: usize,
}

struct VmmArenaInner {
    dev_id: i32,
    gran: usize,
    chunk_target: usize,
    chunks: Vec<VmmChunk>,
    total_allocated: usize,
    total_used: usize,
}

pub struct VmmArena {
    dev: Arc<CudaDevice>,
    inner: Mutex<VmmArenaInner>,
}

unsafe impl Send for VmmArena {}
unsafe impl Sync for VmmArena {}

impl VmmArena {
    pub fn new(dev: &Arc<CudaDevice>) -> Result<Arc<Self>> {
        dev.bind_to_thread()?;
        let dev_id = dev.ordinal() as i32;
        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev_id;
        let mut gran = 0usize;
        let r = unsafe {
            cu::cuMemGetAllocationGranularity(
                &mut gran,
                &prop,
                cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && gran > 0 && PAGE_2M % gran == 0,
            "vmm: cuMemGetAllocationGranularity failed ({r:?}, gran={gran})"
        );
        let is_uma = crate::memwatch::is_integrated_uma();
        let total_vram = if is_uma { None } else { crate::memwatch::device_mem_info().map(|(_, t)| t) };
        let chunk_target = vmm_chunk_target(is_uma, total_vram);
        Ok(Arc::new(Self {
            dev: Arc::clone(dev),
            inner: Mutex::new(VmmArenaInner {
                dev_id,
                gran,
                chunk_target,
                chunks: Vec::new(),
                total_allocated: 0,
                total_used: 0,
            }),
        }))
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<u64> {
        ensure!(bytes > 0, "vmm: zero-byte alloc");
        self.dev.bind_to_thread()?;
        let mut g = self.inner.lock().unwrap();
        // First-fit scan across existing chunks (tiny vec, prevents tail fragmentation between
        // large expert/head slabs and 4-50 MiB dense slabs).
        for ch in g.chunks.iter_mut() {
            let off = (ch.cursor + SLAB_ALIGN - 1) & !(SLAB_ALIGN - 1);
            if off.saturating_add(bytes) <= ch.bytes {
                ch.cursor = off + bytes;
                let ptr = ch.va + off as u64;
                g.total_used += bytes;
                return Ok(ptr);
            }
        }
        // Allocate a fresh 2 MiB-aligned chunk (256 MiB on UMA / >36 GiB GPUs; 32–64 MiB on smaller discrete cards to limit tail waste).
        let min_chunk = bytes.max(g.chunk_target);
        let step = PAGE_2M.max(g.gran);
        let chunk_bytes = min_chunk.div_ceil(step) * step;

        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = g.dev_id;

        let mut handle: cu::CUmemGenericAllocationHandle = 0;
        let r_create = unsafe { cu::cuMemCreate(&mut handle, chunk_bytes, &prop, 0) };
        if r_create != cu::CUresult::CUDA_SUCCESS {
            bail!("vmm: cuMemCreate({chunk_bytes} B) failed: {r_create:?}");
        }
        let mut va: cu::CUdeviceptr = 0;
        let r_res = unsafe { cu::cuMemAddressReserve(&mut va, chunk_bytes, step, 0, 0) };
        if r_res != cu::CUresult::CUDA_SUCCESS {
            unsafe { let _ = cu::cuMemRelease(handle); }
            bail!("vmm: cuMemAddressReserve({chunk_bytes} B) failed: {r_res:?}");
        }
        let r_map = unsafe { cu::cuMemMap(va, chunk_bytes, 0, handle, 0) };
        if r_map != cu::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = cu::cuMemAddressFree(va, chunk_bytes);
                let _ = cu::cuMemRelease(handle);
            }
            bail!("vmm: cuMemMap({chunk_bytes} B) failed: {r_map:?}");
        }
        let mut ad: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        ad.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        ad.location.id = g.dev_id;
        ad.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        let r_acc = unsafe { cu::cuMemSetAccess(va, chunk_bytes, &ad, 1) };
        if r_acc != cu::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = cu::cuMemUnmap(va, chunk_bytes);
                let _ = cu::cuMemAddressFree(va, chunk_bytes);
                let _ = cu::cuMemRelease(handle);
            }
            bail!("vmm: cuMemSetAccess({chunk_bytes} B) failed: {r_acc:?}");
        }

        g.total_allocated += chunk_bytes;
        g.total_used += bytes;
        g.chunks.push(VmmChunk {
            va,
            bytes: chunk_bytes,
            handle,
            cursor: bytes,
        });
        Ok(va)
    }

    pub fn stats_bytes(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.total_used, g.total_allocated)
    }
}

impl Drop for VmmArena {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        let mut g = self.inner.lock().unwrap();
        for c in g.chunks.drain(..) {
            unsafe {
                let _ = cu::cuMemUnmap(c.va, c.bytes);
                let _ = cu::cuMemRelease(c.handle);
                let _ = cu::cuMemAddressFree(c.va, c.bytes);
            }
        }
    }
}

/// GPU weight buffer backed either by 2 MiB-granularity VMM (`VmmArena`, for slabs >= 2 MiB)
/// or standard `CudaSlice<T>` (fallback / tiny tensors). Safe RAII on drop.
pub enum WeightBuf<T> {
    Cuda(CudaSlice<T>),
    Vmm {
        _arena: Arc<VmmArena>,
        ptr: u64,
        len: usize,
        _marker: PhantomData<T>,
    },
}

unsafe impl<T: Send> Send for WeightBuf<T> {}
unsafe impl<T: Sync> Sync for WeightBuf<T> {}

impl<T> WeightBuf<T> {
    #[inline]
    pub fn from_cuda(slice: CudaSlice<T>) -> Self {
        Self::Cuda(slice)
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm { .. })
    }

    #[inline]
    pub fn device_ptr(&self) -> &u64 {
        match self {
            Self::Cuda(s) => s.device_ptr(),
            Self::Vmm { ptr, .. } => ptr,
        }
    }

    #[inline]
    pub fn device_ptr_u64(&self) -> u64 {
        *self.device_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Cuda(s) => s.len(),
            Self::Vmm { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn write_stage(&self, wr: &mut StageWriter, dev: &Arc<CudaDevice>) -> Result<()> {
        let nbytes = self.len() * std::mem::size_of::<T>();
        wr.write_raw_device(dev, self.device_ptr_u64(), nbytes)
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> WeightBuf<T> {
    pub fn alloc_uninit(dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>, len: usize) -> Result<Self> {
        let nbytes = len * std::mem::size_of::<T>();
        if nbytes >= VMM_MIN_BYTES {
            if let Some(a) = arena {
                if let Ok(ptr) = a.alloc_bytes(nbytes) {
                    return Ok(Self::Vmm {
                        _arena: Arc::clone(a),
                        ptr,
                        len,
                        _marker: PhantomData,
                    });
                }
            }
        }
        Ok(Self::Cuda(unsafe { dev.alloc::<T>(len)? }))
    }

    pub fn copy_to_cuda(&self, dev: &Arc<CudaDevice>) -> Result<CudaSlice<T>> {
        match self {
            Self::Cuda(s) => Ok(s.clone()),
            Self::Vmm { ptr, len, .. } => {
                dev.bind_to_thread()?;
                let dst = unsafe { dev.alloc::<T>(*len)? };
                let nbytes = (*len) * std::mem::size_of::<T>();
                if nbytes > 0 {
                    let r = unsafe { cu::cuMemcpyDtoD_v2(*dst.device_ptr(), *ptr, nbytes) };
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "vmm dtod ({nbytes} B): {r:?}");
                }
                Ok(dst)
            }
        }
    }

    pub fn try_clone(&self, dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>) -> Result<Self> {
        match self {
            Self::Cuda(s) => Ok(Self::Cuda(s.clone())),
            Self::Vmm { ptr, len, .. } => {
                let nbytes = (*len) * std::mem::size_of::<T>();
                let dst = Self::alloc_uninit(dev, arena, *len)?;
                if nbytes > 0 {
                    dev.bind_to_thread()?;
                    let r = unsafe { cu::cuMemcpyDtoD_v2(*dst.device_ptr(), *ptr, nbytes) };
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "vmm clone dtod ({nbytes} B): {r:?}");
                }
                Ok(dst)
            }
        }
    }

    pub fn upload(dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>, host: &[T]) -> Result<Self> {
        let nbytes = host.len() * std::mem::size_of::<T>();
        if nbytes >= VMM_MIN_BYTES {
            if let Some(a) = arena {
                if let Ok(ptr) = a.alloc_bytes(nbytes) {
                    dev.bind_to_thread()?;
                    let r = unsafe {
                        cu::cuMemcpyHtoD_v2(ptr, host.as_ptr() as *const std::ffi::c_void, nbytes)
                    };
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "vmm htod ({nbytes} B): {r:?}");
                    return Ok(Self::Vmm {
                        _arena: Arc::clone(a),
                        ptr,
                        len: host.len(),
                        _marker: PhantomData,
                    });
                }
            }
        }
        Ok(Self::Cuda(dev.htod_sync_copy(host)?))
    }

    pub fn copy_to_host(&self, dev: &Arc<CudaDevice>) -> Result<Vec<T>>
    where
        T: Default + Clone,
    {
        match self {
            Self::Cuda(s) => Ok(dev.dtoh_sync_copy(s)?),
            Self::Vmm { ptr, len, .. } => {
                dev.bind_to_thread()?;
                let mut out = vec![T::default(); *len];
                let nbytes = (*len) * std::mem::size_of::<T>();
                if nbytes > 0 {
                    let r = unsafe {
                        cu::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut std::ffi::c_void, *ptr, nbytes)
                    };
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "vmm dtoh ({nbytes} B): {r:?}");
                }
                Ok(out)
            }
        }
    }

    pub fn from_stage(rd: &mut StageReader, dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>) -> Result<Self> {
        let nbytes = rd
            .peek_next_len()
            .ok_or_else(|| anyhow::anyhow!("stage_cache reader: blob stream exhausted"))?;
        let elem = std::mem::size_of::<T>();
        ensure!(nbytes % elem == 0, "stage_cache blob {nbytes} not multiple of {elem}");
        let len = nbytes / elem;
        if nbytes >= VMM_MIN_BYTES {
            if let Some(a) = arena {
                if let Ok(ptr) = a.alloc_bytes(nbytes) {
                    rd.next_raw_into(dev, ptr, nbytes)?;
                    return Ok(Self::Vmm {
                        _arena: Arc::clone(a),
                        ptr,
                        len,
                        _marker: PhantomData,
                    });
                }
            }
        }
        Ok(Self::Cuda(rd.next_slice::<T>(dev)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmm_chunk_target_scales_for_discrete_vram() {
        assert_eq!(vmm_chunk_target(true, None), CHUNK_256M);
        assert_eq!(vmm_chunk_target(true, Some(16 << 30)), CHUNK_256M);
        assert_eq!(vmm_chunk_target(false, Some(8 << 30)), CHUNK_32M);
        assert_eq!(vmm_chunk_target(false, Some(16 << 30)), CHUNK_32M);
        assert_eq!(vmm_chunk_target(false, Some(24 << 30)), CHUNK_64M);
        assert_eq!(vmm_chunk_target(false, Some(32 << 30)), CHUNK_64M);
        assert_eq!(vmm_chunk_target(false, Some(96 << 30)), CHUNK_256M);
        assert_eq!(vmm_chunk_target(false, None), CHUNK_256M);
    }
}
