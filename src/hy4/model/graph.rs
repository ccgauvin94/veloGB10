//! `hy4::model::graph` — Bounded LRU `GraphCache` (`crate::cuda_graph::GraphCache`) for
//! `HYV4Flash` CUDA-graphed decode (`M = 1`), speculative verify (`M = 2..=32`), and 5L `DFly2`.

use anyhow::{ensure, Result};
use cudarc::driver::sys;

/// Graph key: `(tag_kind, m_rows, split_k, slot_idx, state_tag)`
pub type Hy4GraphKey = (u8, usize, usize, usize, u64);

pub struct Hy4Graphs {
    pub cache: crate::cuda_graph::GraphCache<Hy4GraphKey>,
    pub enabled: bool,
}

impl Hy4Graphs {
    pub fn new(enabled: bool) -> Self {
        Self {
            cache: crate::cuda_graph::GraphCache::new(48),
            enabled,
        }
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    pub fn run_or_capture<F>(
        &mut self,
        stream: sys::CUstream,
        key: Hy4GraphKey,
        body: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        if !self.enabled {
            body()?;
            return Ok(false);
        }
        if let Some((exec, ())) = self.cache.get_for_replay(&key) {
            let r = unsafe { sys::cuGraphLaunch(exec, stream) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 cuGraphLaunch({key:?}): {r:?}");
            return Ok(true);
        }

        let r0 = unsafe {
            sys::cuStreamBeginCapture_v2(
                stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "hy4 cuStreamBeginCapture({key:?}): {r0:?}");
        let body_res = body();
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r1 = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe { let _ = sys::cuGraphDestroy(graph); }
            }
            return Err(e);
        }
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null(), "hy4 cuStreamEndCapture({key:?}): {r1:?}");
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let mut err_node: sys::CUgraphNode = std::ptr::null_mut();
        let mut log_buf = [0u8; 512];
        let r2 = unsafe {
            sys::cuGraphInstantiate_v2(
                &mut exec,
                graph,
                &mut err_node,
                log_buf.as_mut_ptr() as *mut std::ffi::c_char,
                log_buf.len(),
            )
        };
        unsafe { let _ = sys::cuGraphDestroy(graph); }
        ensure!(r2 == sys::CUresult::CUDA_SUCCESS && !exec.is_null(), "hy4 cuGraphInstantiate({key:?}): {r2:?}");

        self.cache.insert(key.clone(), exec, (), 0);
        let r3 = unsafe { sys::cuGraphLaunch(exec, stream) };
        ensure!(r3 == sys::CUresult::CUDA_SUCCESS, "hy4 initial cuGraphLaunch({key:?}): {r3:?}");
        Ok(true)
    }
}
