//! `glm53::model::graph` — Bounded LRU `GraphCache` (`crate::cuda_graph::GraphCache`) for GLM-5.3
//! and GLM-5.3-Flash decode (`M = 1`), speculative verify (`M = 2..=16`), and bundled MTP!

use anyhow::{ensure, Result};
use cudarc::driver::sys;

/// Graph key: `(m_rows, split_k, is_verify_with_snap, is_tree, want_taps, state_tag)`
pub type Glm53GraphKey = (usize, usize, bool, bool, bool, u64);

/// Multi-slot batch graph key: `(per_slot: Vec<(state_tag, r_s, split_k_s, use_snap)>, want_taps)`
pub type Glm53BatchGraphKey = (Vec<(u64, usize, usize, bool)>, bool);

pub struct Glm53Graphs {
    pub cache: crate::cuda_graph::GraphCache<Glm53GraphKey>,
    pub batch_cache: crate::cuda_graph::GraphCache<Glm53BatchGraphKey>,
    pub enabled: bool,
}

impl Glm53Graphs {
    pub fn new(enabled: bool) -> Self {
        Self {
            cache: crate::cuda_graph::GraphCache::new(32),
            batch_cache: crate::cuda_graph::GraphCache::new(32),
            enabled,
        }
    }

    pub fn run_or_capture<F>(
        &mut self,
        stream: sys::CUstream,
        key: Glm53GraphKey,
        body: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        run_or_capture_key(&mut self.cache, self.enabled, stream, key, body)
    }

    pub fn run_or_capture_batch<F>(
        &mut self,
        stream: sys::CUstream,
        enabled: bool,
        key: Glm53BatchGraphKey,
        body: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        run_or_capture_key(&mut self.batch_cache, self.enabled && enabled, stream, key, body)
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.batch_cache.clear();
    }
}

/// Generic bounded-LRU CUDA Graph capture & replay helper shared by `Glm53Engine` and `Glm53Drafter`.
pub fn run_or_capture_key<K, F>(
    cache: &mut crate::cuda_graph::GraphCache<K>,
    enabled: bool,
    stream: sys::CUstream,
    key: K,
    body: F,
) -> Result<bool>
where
    K: Eq + std::hash::Hash + Clone + std::fmt::Debug,
    F: FnOnce() -> Result<()>,
{
    if !enabled {
        body()?;
        return Ok(false);
    }
    if let Some((exec, ())) = cache.get_for_replay(&key) {
        let r = unsafe { sys::cuGraphLaunch(exec, stream) };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS,
            "glm53 cuGraphLaunch({key:?}): {r:?}"
        );
        return Ok(true);
    }

    let r0 = unsafe {
        sys::cuStreamBeginCapture_v2(
            stream,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    ensure!(
        r0 == sys::CUresult::CUDA_SUCCESS,
        "glm53 cuStreamBeginCapture({key:?}): {r0:?}"
    );
    let body_res = body();
    let mut graph: sys::CUgraph = std::ptr::null_mut();
    let r1 = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
    if let Err(e) = body_res {
        if !graph.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
        return Err(e);
    }
    ensure!(
        r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null(),
        "glm53 cuStreamEndCapture({key:?}): {r1:?}"
    );
    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
    let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    unsafe {
        let _ = sys::cuGraphDestroy(graph);
    }
    ensure!(
        ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null(),
        "glm53 cuGraphInstantiateWithFlags({key:?}): {ri:?}"
    );
    let rl = unsafe { sys::cuGraphLaunch(exec, stream) };
    if rl != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec);
        }
        anyhow::bail!("glm53 cuGraphLaunch({key:?}): {rl:?}");
    }
    cache.insert(key, exec, (), 0);
    Ok(false)
}
