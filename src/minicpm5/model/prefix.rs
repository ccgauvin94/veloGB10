//! `minicpm5::model::prefix` — GPU-resident DtoD LRU `PrefixPool` (`--prefix-cache`, `ST-PF-001`):
//!   - Async GPU `cuMemcpyDtoDAsync_v2` snapshots (zero `kernels.sync()`, zero host-RAM DtoH bounce!)
//!   - Snapshots BOTH Target KV (`Bf16` OR compact active-tail `SealKv`) AND 5-layer DWarp 4K context KV ring!
//!   - Longest-prefix matching (`find_longest_prefix`) in a single O(n) 128-bit double-hash pass
//!     so VeloBench (`1K→2K→4K→8K→16K→32K→64K→128K→192K`) & multi-turn chat hit WITH DWarp active!

use super::dwarp::{MiniCpm5DwarpGpu, DWARP_RING_CAP};
use super::kv::{
    Mc5LayerKv, MiniCpm5KvPool, SEALKV_BLK_TOKS, SEALKV_K2V2_BLK_BYTES, SEALKV_K4V2_BLK_BYTES,
    SEALKV_SINK_CAP, SEALKV_TAIL_CAP,
};
use crate::minicpm5::config::MiniCpm5KvDtype;
use crate::minicpm5::gpu::MiniCpm5Kernels;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

#[inline]
pub fn hash_tokens(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Secondary independent 64-bit hash (splitmix-mixed) paired with `hash_tokens` for 128-bit collision safety.
#[inline]
fn hash_tokens_alt(toks: &[u32]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    for &t in toks {
        let mut x = (t as u64).wrapping_add(0x517c_c1b7_2722_0a95);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = h.rotate_left(13) ^ x;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^ (h >> 31)
}

#[inline]
fn d2d_async(st: sys::CUstream, dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, st) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 prefix cuMemcpyDtoDAsync_v2({bytes}): {r:?}");
    Ok(())
}

enum LayerSnapGpu {
    Bf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    Nvfp4 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    SealKv {
        k_sink: CudaSlice<u8>,
        v_sink: CudaSlice<u8>,
        /// Compact active unsealed tail `[seal_end .. seq_len)` stored linearly starting at offset 0.
        k_tail_act: Option<CudaSlice<u8>>,
        v_tail_act: Option<CudaSlice<u8>>,
        tail_cnt: usize,
        sealed: Option<CudaSlice<u8>>,
    },
}

struct DwarpSnapGpu {
    ctx_len: i32,
    valid_rows: usize,
    /// Per-layer `(ctx_k_slice, ctx_v_slice)` of `valid_rows * nkv * 128 * 2` bytes.
    layers: Vec<(CudaSlice<u8>, CudaSlice<u8>)>,
}

struct PrefixSnap {
    row_start: usize,
    seal_blk_start: usize,
    seq_len: usize,
    alt_hash: u64,
    seal_end: i32,
    parent: Option<u64>,
    depth: usize,
    last_used: u64,
    bytes: usize,
    layers: Vec<LayerSnapGpu>,
    dwarp: Option<DwarpSnapGpu>,
}

pub struct MiniCpm5PrefixCache {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    snaps: HashMap<u64, PrefixSnap>,
}

impl MiniCpm5PrefixCache {
    pub fn new(max_bytes: usize) -> Self {
        Self { max_bytes, used_bytes: 0, clock: 0, snaps: HashMap::new() }
    }

    pub fn contains(&self, key: u64) -> bool {
        self.snaps.contains_key(&key)
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn clear(&mut self) {
        self.snaps.clear();
        self.used_bytes = 0;
    }

    /// Sync the stream before freeing all cached GPU prefix snapshots (used under UMA pressure).
    pub fn clear_synced(&mut self, kernels: &MiniCpm5Kernels) -> Result<usize> {
        if self.snaps.is_empty() {
            return Ok(0);
        }
        kernels.sync()?;
        let freed = self.used_bytes;
        self.snaps.clear();
        self.used_bytes = 0;
        Ok(freed)
    }

    /// Find the longest cached prefix of `prompt_ids` (`64 <= len <= prompt_ids.len() - 1`) in a single O(n) pass.
    /// When `require_dwarp` is true, only matches snapshots that include a valid 5-layer DWarp context ring!
    pub fn find_longest_prefix(&self, prompt_ids: &[u32], require_dwarp: bool) -> Option<(u64, usize)> {
        if self.snaps.is_empty() || prompt_ids.len() < 65 {
            return None;
        }
        let max_len = prompt_ids.len() - 1;
        let mut lengths: BTreeSet<usize> = BTreeSet::new();
        for snap in self.snaps.values() {
            if snap.seq_len >= 64
                && snap.seq_len <= max_len
                && (!require_dwarp || snap.dwarp.is_some())
            {
                lengths.insert(snap.seq_len);
            }
        }
        if lengths.is_empty() {
            return None;
        }

        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut cur = 0usize;
        let mut best: Option<(u64, usize)> = None;

        for target_len in lengths {
            for &t in &prompt_ids[cur..target_len] {
                for b in t.to_le_bytes() {
                    h1 ^= b as u64;
                    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                }
                let mut x = (t as u64).wrapping_add(0x517c_c1b7_2722_0a95);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                h2 = h2.rotate_left(13) ^ x;
                h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
            }
            cur = target_len;
            let alt = h2 ^ (h2 >> 31);
            if let Some(snap) = self.snaps.get(&h1) {
                if snap.seq_len == target_len
                    && snap.alt_hash == alt
                    && (!require_dwarp || snap.dwarp.is_some())
                {
                    best = Some((h1, target_len));
                }
            }
        }
        best
    }

    fn chain_keys(&self, key: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut cur = Some(key);
        while let Some(k) = cur {
            if out.len() > crate::prefix_pool::PFXPOOL2_MAX_DEPTH + 2 || out.contains(&k) {
                break;
            }
            out.push(k);
            cur = self.snaps.get(&k).and_then(|s| s.parent);
        }
        out
    }

    fn descendants_of(&self, root: u64) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .snaps
            .keys()
            .copied()
            .filter(|&k| k != root && self.chain_keys(k).contains(&root))
            .collect();
        out.sort_unstable();
        out
    }

    /// Find the deepest cached strict-prefix snapshot key for `tokens` eligible as a `PFXPOOL2` parent.
    pub fn best_parent_for_tokens(&self, tokens: &[u32], require_dwarp: bool) -> Option<u64> {
        if self.snaps.is_empty() || tokens.len() < 65 {
            return None;
        }
        let max_len = tokens.len() - 1;
        let mut lengths: BTreeSet<usize> = BTreeSet::new();
        for snap in self.snaps.values() {
            if snap.seq_len >= 64
                && snap.seq_len <= max_len
                && snap.depth + 1 <= crate::prefix_pool::PFXPOOL2_MAX_DEPTH
                && (!require_dwarp || snap.dwarp.is_some())
            {
                lengths.insert(snap.seq_len);
            }
        }
        if lengths.is_empty() {
            return None;
        }
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut cur = 0usize;
        let mut best: Option<u64> = None;
        for target_len in lengths {
            for &t in &tokens[cur..target_len] {
                for b in t.to_le_bytes() {
                    h1 ^= b as u64;
                    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                }
                let mut x = (t as u64).wrapping_add(0x517c_c1b7_2722_0a95);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                h2 = h2.rotate_left(13) ^ x;
                h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
            }
            cur = target_len;
            let alt = h2 ^ (h2 >> 31);
            if let Some(snap) = self.snaps.get(&h1) {
                if snap.seq_len == target_len
                    && snap.alt_hash == alt
                    && snap.depth + 1 <= crate::prefix_pool::PFXPOOL2_MAX_DEPTH
                    && (!require_dwarp || snap.dwarp.is_some())
                {
                    best = Some(h1);
                }
            }
        }
        best
    }

    fn evict_to_keeping(
        &mut self,
        kernels: &MiniCpm5Kernels,
        need: usize,
        keep_parent: Option<u64>,
    ) -> Result<bool> {
        let protected: Vec<u64> = keep_parent.map_or_else(Vec::new, |pk| self.chain_keys(pk));
        let mut evicted_any = false;
        while self.used_bytes + need > self.max_bytes && !self.snaps.is_empty() {
            let victim = self
                .snaps
                .iter()
                .filter(|(&k, _)| !protected.contains(&k))
                .min_by_key(|(&k, s)| (s.last_used, k))
                .map(|(&k, _)| k);
            let Some(k) = victim else {
                return Ok(false);
            };
            if !evicted_any {
                // Ensure no in-flight async DtoD restore is still reading evicted buffers before freeing.
                kernels.sync()?;
                evicted_any = true;
            }
            let mut fam = self.descendants_of(k);
            fam.push(k);
            for fk in fam {
                if let Some(rm) = self.snaps.remove(&fk) {
                    self.used_bytes = self.used_bytes.saturating_sub(rm.bytes);
                }
            }
        }
        Ok(self.used_bytes + need <= self.max_bytes)
    }

    /// Snapshot target KV (and optional 5-layer DWarp 4K context ring) asynchronously via GPU DtoD.
    #[allow(clippy::too_many_arguments)]
    pub fn save_lane(
        &mut self,
        dev: &Arc<CudaDevice>,
        kernels: &MiniCpm5Kernels,
        kv: &MiniCpm5KvPool,
        dwarp: Option<&MiniCpm5DwarpGpu>,
        lane_id: usize,
        key: u64,
        alt_hash: u64,
        seq_len: usize,
    ) -> Result<bool> {
        self.save_lane_with_parent(dev, kernels, kv, dwarp, lane_id, key, alt_hash, seq_len, None)
    }

    /// `PFXPOOL2` delta GPU DtoD snapshot: shares leading `[0..row_start)` target KV rows (or
    /// `[0..seal_blk_start)` sealed blocks for SealKv) from `parent_key` while storing full leaf
    /// SealKv sink/tail and DWarp ring.
    #[allow(clippy::too_many_arguments)]
    pub fn save_lane_with_parent(
        &mut self,
        dev: &Arc<CudaDevice>,
        kernels: &MiniCpm5Kernels,
        kv: &MiniCpm5KvPool,
        dwarp: Option<&MiniCpm5DwarpGpu>,
        lane_id: usize,
        key: u64,
        alt_hash: u64,
        seq_len: usize,
        parent_key: Option<u64>,
    ) -> Result<bool> {
        if self.max_bytes == 0 || seq_len == 0 || lane_id >= kv.max_lanes {
            return Ok(false);
        }
        let (parent, row_start, seal_blk_start, depth) = match parent_key.and_then(|pk| self.snaps.get(&pk).map(|p| (pk, p))) {
            Some((pk, p)) if pk != key && p.seq_len < seq_len && p.depth + 1 <= crate::prefix_pool::PFXPOOL2_MAX_DEPTH => {
                let p_seal_u = (p.seal_end as usize).min(p.seq_len);
                let p_blks = p_seal_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                (Some(pk), p.seq_len, p_blks, p.depth + 1)
            }
            _ => (None, 0usize, 0usize, 0usize),
        };
        let n_rows = seq_len - row_start;
        let hd = 128usize;
        let nkv = kv.nkv;
        let row_b = nkv * hd * 2;
        let seal_end = kv.seal_end_host[lane_id];
        let seal_end_u = (seal_end as usize).min(seq_len);
        let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            SEALKV_K4V2_BLK_BYTES
        } else {
            SEALKV_K2V2_BLK_BYTES
        };

        // Pre-calculate exact delta bytes before allocating anything on GPU.
        let kv_bytes: usize = match kv.dtype {
            MiniCpm5KvDtype::Bf16 => kv.n_layers * 2 * n_rows * row_b,
            MiniCpm5KvDtype::Nvfp4 => kv.n_layers * 2 * n_rows * (nkv * 72),
            MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                let sink_b = seq_len.min(SEALKV_SINK_CAP) * row_b;
                let tail_cnt = seq_len.saturating_sub(seal_end_u.max(SEALKV_SINK_CAP)).min(SEALKV_TAIL_CAP);
                let tail_b = tail_cnt * row_b;
                let n_blks = seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                let d_blks = n_blks.saturating_sub(seal_blk_start);
                let sb_b = d_blks * nkv * blk_b;
                kv.n_layers * (2 * sink_b + 2 * tail_b + sb_b)
            }
        };
        let dw_bytes: usize = if let Some(dw) = dwarp {
            let (dw_nkv, ctx_len, ptrs) = dw.lane_ring_ptrs(lane_id);
            let valid_rows = (ctx_len.max(0) as usize).min(DWARP_RING_CAP);
            ptrs.len() * 2 * valid_rows * dw_nkv * hd * 2
        } else {
            0
        };
        let total_b = kv_bytes + dw_bytes;
        if total_b == 0 || total_b > self.max_bytes {
            return Ok(false);
        }

        if self.snaps.contains_key(&key) {
            kernels.sync()?;
            let mut fam = self.descendants_of(key);
            fam.push(key);
            for fk in fam {
                if let Some(old) = self.snaps.remove(&fk) {
                    self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                }
            }
        }
        if !self.evict_to_keeping(kernels, total_b, parent)? {
            return Ok(false);
        }

        kernels.bind_ctx()?;
        let st = kernels.stream;
        let mut layers = Vec::with_capacity(kv.n_layers);

        for layer in &kv.layers {
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    let copy_b = n_rows * row_b;
                    let lane_off = ((lane_id * kv.kv_cap + row_start) * row_b) as u64;
                    let dk: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                    let dv: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                    d2d_async(st, *dk.device_ptr(), *k.device_ptr() + lane_off, copy_b)?;
                    d2d_async(st, *dv.device_ptr(), *v.device_ptr() + lane_off, copy_b)?;
                    layers.push(LayerSnapGpu::Bf16 { k: dk, v: dv });
                }
                Mc5LayerKv::Nvfp4 { k, v } => {
                    let rb4 = nkv * 72;
                    let copy_b = n_rows * rb4;
                    let lane_off = ((lane_id * kv.kv_cap + row_start) * rb4) as u64;
                    let dk: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                    let dv: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                    d2d_async(st, *dk.device_ptr(), *k.device_ptr() + lane_off, copy_b)?;
                    d2d_async(st, *dv.device_ptr(), *v.device_ptr() + lane_off, copy_b)?;
                    layers.push(LayerSnapGpu::Nvfp4 { k: dk, v: dv });
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf } => {
                    let sink_b = seq_len.min(SEALKV_SINK_CAP) * row_b;
                    let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                    let dks: CudaSlice<u8> = unsafe { dev.alloc(sink_b.max(1))? };
                    let dvs: CudaSlice<u8> = unsafe { dev.alloc(sink_b.max(1))? };
                    d2d_async(st, *dks.device_ptr(), *k_sink.device_ptr() + sink_off, sink_b)?;
                    d2d_async(st, *dvs.device_ptr(), *v_sink.device_ptr() + sink_off, sink_b)?;

                    // Compact active unsealed tail `[tail_start .. seq_len)` in ring `k_tail/v_tail`
                    let tail_start = seal_end_u.max(SEALKV_SINK_CAP);
                    let tail_cnt = seq_len.saturating_sub(tail_start).min(SEALKV_TAIL_CAP);
                    let (k_tail_act, v_tail_act) = if tail_cnt > 0 {
                        let tail_b = tail_cnt * row_b;
                        let dkt: CudaSlice<u8> = unsafe { dev.alloc(tail_b)? };
                        let dvt: CudaSlice<u8> = unsafe { dev.alloc(tail_b)? };
                        let lane_base = (lane_id * SEALKV_TAIL_CAP * row_b) as u64;
                        let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                        let first = tail_cnt.min(SEALKV_TAIL_CAP - slot0);
                        let first_b = first * row_b;
                        d2d_async(st, *dkt.device_ptr(), *k_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, first_b)?;
                        d2d_async(st, *dvt.device_ptr(), *v_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, first_b)?;
                        if tail_cnt > first {
                            let rem_b = (tail_cnt - first) * row_b;
                            d2d_async(st, *dkt.device_ptr() + first_b as u64, *k_tail.device_ptr() + lane_base, rem_b)?;
                            d2d_async(st, *dvt.device_ptr() + first_b as u64, *v_tail.device_ptr() + lane_base, rem_b)?;
                        }
                        (Some(dkt), Some(dvt))
                    } else {
                        (None, None)
                    };

                    let n_blks = seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                    let blk0 = seal_blk_start.min(n_blks);
                    let d_blks = n_blks - blk0;
                    let sb_b = d_blks * nkv * blk_b;
                    let sealed = if sb_b > 0 {
                        let dsb: CudaSlice<u8> = unsafe { dev.alloc(sb_b)? };
                        let sb_off = ((lane_id * kv.max_blocks + blk0) * nkv * blk_b) as u64;
                        d2d_async(st, *dsb.device_ptr(), *sealed_buf.device_ptr() + sb_off, sb_b)?;
                        Some(dsb)
                    } else {
                        None
                    };

                    layers.push(LayerSnapGpu::SealKv {
                        k_sink: dks,
                        v_sink: dvs,
                        k_tail_act,
                        v_tail_act,
                        tail_cnt,
                        sealed,
                    });
                }
            }
        }

        let dw_snap = if let Some(dw) = dwarp {
            let (dw_nkv, ctx_len, ptrs) = dw.lane_ring_ptrs(lane_id);
            let valid_rows = (ctx_len.max(0) as usize).min(DWARP_RING_CAP);
            let copy_b = valid_rows * dw_nkv * hd * 2;
            let mut dlayers = Vec::with_capacity(ptrs.len());
            for (kp, vp) in ptrs {
                let dk: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                let dv: CudaSlice<u8> = unsafe { dev.alloc(copy_b.max(1))? };
                d2d_async(st, *dk.device_ptr(), kp, copy_b)?;
                d2d_async(st, *dv.device_ptr(), vp, copy_b)?;
                dlayers.push((dk, dv));
            }
            Some(DwarpSnapGpu { ctx_len, valid_rows, layers: dlayers })
        } else {
            None
        };

        self.clock += 1;
        let t = self.clock;
        self.used_bytes += total_b;
        self.snaps.insert(
            key,
            PrefixSnap {
                row_start,
                seal_blk_start,
                seq_len,
                alt_hash,
                seal_end,
                parent,
                depth,
                last_used: t,
                bytes: total_b,
                layers,
                dwarp: dw_snap,
            },
        );
        for ck in self.chain_keys(key) {
            if let Some(e) = self.snaps.get_mut(&ck) {
                e.last_used = t;
            }
        }
        Ok(true)
    }

    /// Restore `PFXPOOL2` target KV chain (and leaf 5-layer DWarp 4K context ring) asynchronously via GPU DtoD.
    pub fn restore_lane(
        &mut self,
        kernels: &MiniCpm5Kernels,
        kv: &mut MiniCpm5KvPool,
        dwarp: Option<&mut MiniCpm5DwarpGpu>,
        lane_id: usize,
        key: u64,
    ) -> Result<Option<usize>> {
        self.clock += 1;
        if !self.snaps.contains_key(&key) {
            return Ok(None);
        }
        if dwarp.is_some() && self.snaps.get(&key).unwrap().dwarp.is_none() {
            return Ok(None);
        }
        let mut chain = self.chain_keys(key);
        let t = self.clock;
        for &ck in &chain {
            if let Some(e) = self.snaps.get_mut(&ck) {
                e.last_used = t;
            }
        }
        chain.reverse(); // root -> ... -> leaf
        let leaf = self.snaps.get(&key).unwrap();
        let leaf_seq_len = leaf.seq_len;
        let leaf_seal_end = leaf.seal_end;
        let leaf_seal_end_u = (leaf_seal_end as usize).min(leaf_seq_len);
        kv.vmm_ensure(lane_id, leaf_seq_len)?;
        kernels.bind_ctx()?;
        let st = kernels.stream;
        let hd = 128usize;
        let nkv = kv.nkv;
        let row_b = nkv * hd * 2;
        let blk_b = if kv.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            SEALKV_K4V2_BLK_BYTES
        } else {
            SEALKV_K2V2_BLK_BYTES
        };

        for &ck in &chain {
            let snap = self.snaps.get(&ck).unwrap();
            let is_leaf = ck == key;
            let n_rows = snap.seq_len.saturating_sub(snap.row_start);
            let snap_seal_end_u = (snap.seal_end as usize).min(snap.seq_len);
            for (layer, s) in kv.layers.iter().zip(snap.layers.iter()) {
                match (layer, s) {
                    (Mc5LayerKv::Bf16 { k, v }, LayerSnapGpu::Bf16 { k: sk, v: sv }) => {
                        let lane_off = ((lane_id * kv.kv_cap + snap.row_start) * row_b) as u64;
                        let copy_b = n_rows * row_b;
                        d2d_async(st, *k.device_ptr() + lane_off, *sk.device_ptr(), copy_b)?;
                        d2d_async(st, *v.device_ptr() + lane_off, *sv.device_ptr(), copy_b)?;
                    }
                    (Mc5LayerKv::Nvfp4 { k, v }, LayerSnapGpu::Nvfp4 { k: sk, v: sv }) => {
                        let rb4 = nkv * 72;
                        let lane_off = ((lane_id * kv.kv_cap + snap.row_start) * rb4) as u64;
                        let copy_b = n_rows * rb4;
                        d2d_async(st, *k.device_ptr() + lane_off, *sk.device_ptr(), copy_b)?;
                        d2d_async(st, *v.device_ptr() + lane_off, *sv.device_ptr(), copy_b)?;
                    }
                    (
                        Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf },
                        LayerSnapGpu::SealKv { k_sink: sks, v_sink: svs, k_tail_act, v_tail_act, tail_cnt, sealed },
                    ) => {
                        if let Some(ssb) = sealed {
                            let n_blks = snap_seal_end_u.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
                            let blk0 = snap.seal_blk_start.min(n_blks);
                            let d_blks = n_blks - blk0;
                            let sb_b = d_blks * nkv * blk_b;
                            let sb_off = ((lane_id * kv.max_blocks + blk0) * nkv * blk_b) as u64;
                            d2d_async(st, *sealed_buf.device_ptr() + sb_off, *ssb.device_ptr(), sb_b)?;
                        }
                        if is_leaf {
                            let sink_b = leaf_seq_len.min(SEALKV_SINK_CAP) * row_b;
                            let sink_off = (lane_id * SEALKV_SINK_CAP * row_b) as u64;
                            d2d_async(st, *k_sink.device_ptr() + sink_off, *sks.device_ptr(), sink_b)?;
                            d2d_async(st, *v_sink.device_ptr() + sink_off, *svs.device_ptr(), sink_b)?;

                            if let (Some(skt), Some(svt)) = (k_tail_act, v_tail_act) {
                                let tail_start = leaf_seal_end_u.max(SEALKV_SINK_CAP);
                                let lane_base = (lane_id * SEALKV_TAIL_CAP * row_b) as u64;
                                let slot0 = tail_start & (SEALKV_TAIL_CAP - 1);
                                let first = (*tail_cnt).min(SEALKV_TAIL_CAP - slot0);
                                let first_b = first * row_b;
                                d2d_async(st, *k_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, *skt.device_ptr(), first_b)?;
                                d2d_async(st, *v_tail.device_ptr() + lane_base + (slot0 * row_b) as u64, *svt.device_ptr(), first_b)?;
                                if *tail_cnt > first {
                                    let rem_b = (*tail_cnt - first) * row_b;
                                    d2d_async(st, *k_tail.device_ptr() + lane_base, *skt.device_ptr() + first_b as u64, rem_b)?;
                                    d2d_async(st, *v_tail.device_ptr() + lane_base, *svt.device_ptr() + first_b as u64, rem_b)?;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        kv.seal_end_host[lane_id] = leaf_seal_end;
        kernels.htod_async(&kv.seal_end_host, *kv.seal_end_dev.device_ptr())?;

        if let (Some(dw), Some(dws)) = (dwarp, leaf.dwarp.as_ref()) {
            let (dw_nkv, _, ptrs) = dw.lane_ring_ptrs(lane_id);
            let copy_b = dws.valid_rows * dw_nkv * hd * 2;
            for ((kp, vp), (sk, sv)) in ptrs.into_iter().zip(dws.layers.iter()) {
                d2d_async(st, kp, *sk.device_ptr(), copy_b)?;
                d2d_async(st, vp, *sv.device_ptr(), copy_b)?;
            }
            dw.set_lane_ctx_len(lane_id, dws.ctx_len)?;
            if dws.ctx_len > 0 {
                dw.mark_hidraft_incomplete(lane_id);
            }
        }

        Ok(Some(leaf_seq_len))
    }

    pub fn hash_pair(toks: &[u32]) -> (u64, u64) {
        (hash_tokens(toks), hash_tokens_alt(toks))
    }
}
