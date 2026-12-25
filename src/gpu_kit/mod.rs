//! Shared zero-hot-path-cost CUDA PTX module loader, stack kernel argument builder,
//! Programmatic Dependent Launch (PDL) dispatcher, and stream/copy helpers.
//!
//! Ownership contract: [`PtxModule`] retains `Arc<CudaDevice>` so the primary CUDA context
//! remains alive for the full lifetime of any `OnceLock<FamilyKernels>` cache.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// Maximum kernel arguments packed on stack by [`KArgs`].
pub const KARGS_CAP: usize = 64;

/// Zero-allocation stack kernel argument builder (up to 64 pointer/scalar args <= 8 B each).
pub struct KArgs {
    vals: [u64; KARGS_CAP],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; KARGS_CAP], len: 0 }
    }
}

impl KArgs {
    #[inline]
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

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn ptrs(&mut self) -> ([*mut c_void; KARGS_CAP], usize) {
        let mut out = [std::ptr::null_mut(); KARGS_CAP];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

/// Extract raw 64-bit CUDA device pointer from a [`CudaSlice`].
#[inline]
pub fn dp<T>(s: &CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

/// Loaded embedded PTX module paired with primary-context lifetime ownership, a compute stream,
/// and default-ON Programmatic Dependent Launch (PDL) dispatch.
pub struct PtxModule {
    /// Mandatory primary-context owner (guarantees `cuCtx` outlives module/function handles).
    pub dev: Arc<CudaDevice>,
    module_name: &'static str,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: Cell<sys::CUstream>,
    pub pdl: Cell<bool>,
}

unsafe impl Send for PtxModule {}
unsafe impl Sync for PtxModule {}

impl PtxModule {
    /// Load an embedded PTX source, resolve and verify all `required_symbols` upfront at boot,
    /// allocate the compute stream, and optionally run the `KERNEL_BUILD_ID` handshake kernel.
    pub fn load_embedded(
        dev: &Arc<CudaDevice>,
        module_name: &'static str,
        ptx_src: &'static str,
        required_symbols: &[&'static str],
        build_id_kernel: Option<&'static str>,
    ) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }
            .map_err(|e| anyhow!("{module_name}: ctx bind failed: {e}"))?;
        let ptx = CString::new(ptx_src)
            .map_err(|e| anyhow!("{module_name}: embedded PTX contains interior NUL: {e}"))?;
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("{module_name}: cuModuleLoadData failed: {e}"))?;

        let mut funcs = HashMap::with_capacity(required_symbols.len());
        for &sym in required_symbols {
            let cname = CString::new(sym)
                .map_err(|e| anyhow!("{module_name}: invalid symbol name {sym:?}: {e}"))?;
            let f = unsafe { result::module::get_function(module, cname) }
                .map_err(|e| anyhow!("{module_name}::{sym} missing in PTX: {e}"))?;
            funcs.insert(sym, f);
        }

        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(
            sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(),
            "{module_name}: cuStreamCreate failed: {sr:?}"
        );

        let me = Self {
            dev: Arc::clone(dev),
            module_name,
            funcs,
            ctx,
            stream: Cell::new(st),
            pdl: Cell::new(true),
        };

        if let Some(id_fn) = build_id_kernel {
            let out = dev.htod_sync_copy(&[0u64])?;
            me.launch(id_fn, (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
            me.sync()?;
            let got = dev.dtoh_sync_copy(&out)?[0];
            let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
            ensure!(
                got == want,
                "{module_name}: build id {got:016x} != binary {want:016x} (stale PTX)"
            );
        }

        Ok(me)
    }

    #[inline]
    pub fn module_name(&self) -> &'static str {
        self.module_name
    }

    #[inline]
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.dev
    }

    #[inline]
    pub fn func(&self, name: &str) -> Result<sys::CUfunction> {
        self.funcs
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("{}::{name} not loaded", self.module_name))
    }

    #[inline]
    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }
            .map_err(|e| anyhow!("{}: ctx bind failed: {e}", self.module_name))
    }

    #[inline]
    pub fn set_pdl(&self, enabled: bool) {
        self.pdl.set(enabled);
    }

    #[inline]
    pub fn pdl_enabled(&self) -> bool {
        self.pdl.get()
    }

    /// Create an additional non-blocking CUDA stream (e.g. for RDMA comm or isolated vision work).
    pub fn create_nonblocking_stream(&self) -> Result<sys::CUstream> {
        self.bind_ctx()?;
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(
            sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(),
            "{}: cuStreamCreate(NON_BLOCKING) failed: {sr:?}",
            self.module_name
        );
        Ok(st)
    }

    /// Launch kernel `name` on this module's active stream (with PDL enabled when `self.pdl` is true).
    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream.get(), name, grid, block, smem, args)
    }

    /// Launch kernel `name` on an explicit `stream` (with PDL enabled when `self.pdl` is true).
    pub fn launch_on(
        &self,
        stream: sys::CUstream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = self.func(name)?;
        self.bind_ctx()?;
        let (mut p, n) = args.ptrs();
        if self.pdl.get() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: stream,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(
                r == sys::CUresult::CUDA_SUCCESS,
                "{}: launch (PDL) {name} grid={grid:?} block={block:?}: {r:?}",
                self.module_name
            );
            return Ok(());
        }
        unsafe { result::launch_kernel(f, grid, block, smem, stream, &mut p[..n]) }
            .map_err(|e| anyhow!("{}: launch {name} grid={grid:?} block={block:?}: {e}", self.module_name))
    }

    #[track_caller]
    pub fn sync(&self) -> Result<()> {
        self.dev.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
        crate::host_wait::stream_wait(self.stream.get()).map_err(|e| anyhow!("sync: {e}"))
    }

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn dtoh_async<T>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(dst);
        let r = unsafe { sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoHAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn memset_zero_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async({bytes} B): {r:?}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kargs_packs_scalars_and_pointers_without_heap_alloc() {
        let mut a = KArgs::new();
        assert!(a.is_empty());
        let ptr: u64 = 0x1234_5678_9ABC_DEF0;
        let dim: i32 = 6144;
        let scale: f32 = 0.612;
        a.v(ptr).v(dim).v(scale);
        assert_eq!(a.len(), 3);
        let (ptrs, n) = a.ptrs();
        assert_eq!(n, 3);
        unsafe {
            assert_eq!(*(ptrs[0] as *const u64), ptr);
            assert_eq!(*(ptrs[1] as *const i32), dim);
            assert!((*(ptrs[2] as *const f32) - scale).abs() < 1e-7);
        }
    }
}
