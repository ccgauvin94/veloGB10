//! Prefix-cache snapshot & cost-weighted, UMA-pressure-aware LRU pool for Flint 1.1:
//! saves & restores ONLY `[0..pos]` on the 14 full-attention layers and `[0..pos.min(SWA_RING_CAP)]`
//! on the 35 sliding-window layers + `last_hidden` via stream-ordered async D2D copies (AGENTS §2.3).

use super::{KvMode, KvSlab, Lane};
use crate::flint::gpu::{dp, FlintKernels};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

pub struct LayerSnap {
    pub k_bf16: Option<CudaSlice<u16>>,
    pub v_bf16: Option<CudaSlice<u16>>,
    pub k_u8: Option<CudaSlice<u8>>,
    pub v_u8: Option<CudaSlice<u8>>,
    pub k_meta: Option<CudaSlice<u8>>,
    pub v_meta: Option<CudaSlice<u8>>,
    pub k_f32: Option<CudaSlice<f32>>,
    pub v_f32: Option<CudaSlice<f32>>,
    pub cap: usize,
    pub nkv: usize,
    pub kv_mode: KvMode,
}

impl LayerSnap {
    fn alloc(dev: &Arc<CudaDevice>, cap: usize, nkv: usize, kv_mode: KvMode) -> Result<Self> {
        let heads = cap * nkv;
        match kv_mode {
            KvMode::Bf16 => Ok(Self {
                k_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                v_bf16: Some(dev.alloc_zeros::<u16>(heads * 128)?),
                k_u8: None,
                v_u8: None,
                k_meta: None,
                v_meta: None,
                k_f32: None,
                v_f32: None,
                cap,
                nkv,
                kv_mode,
            }),
            KvMode::Bf12 => Ok(Self {
                k_bf16: None,
                v_bf16: None,
                k_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                v_u8: Some(dev.alloc_zeros::<u8>(heads * 192)?),
                k_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                v_meta: Some(dev.alloc_zeros::<u8>(heads)?),
                k_f32: None,
                v_f32: None,
                cap,
                nkv,
                kv_mode,
            }),
            KvMode::Fp8 => Ok(Self {
                k_bf16: None,
                v_bf16: None,
                k_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                v_u8: Some(dev.alloc_zeros::<u8>(heads * 128)?),
                k_meta: None,
                v_meta: None,
                k_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                v_f32: Some(dev.alloc_zeros::<f32>(heads)?),
                cap,
                nkv,
                kv_mode,
            }),
            KvMode::Nvfp4 => Ok(Self {
                k_bf16: None,
                v_bf16: None,
                k_u8: Some(dev.alloc_zeros::<u8>(heads * 72)?),
                v_u8: Some(dev.alloc_zeros::<u8>(heads * 72)?),
                k_meta: None,
                v_meta: None,
                k_f32: None,
                v_f32: None,
                cap,
                nkv,
                kv_mode,
            }),
        }
    }

    fn bytes(&self) -> u64 {
        let mut b = 0u64;
        if let Some(s) = &self.k_bf16 { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.v_bf16 { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.k_u8 { b += s.len() as u64; }
        if let Some(s) = &self.v_u8 { b += s.len() as u64; }
        if let Some(s) = &self.k_meta { b += s.len() as u64; }
        if let Some(s) = &self.v_meta { b += s.len() as u64; }
        if let Some(s) = &self.k_f32 { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.v_f32 { b += (s.len() * 4) as u64; }
        b
    }
}

pub struct Snap {
    pub pos: usize,
    /// `PFXPOOL2`: leading full-attention rows `[0..row_start)` live in `parent_slot`'s ancestor chain.
    pub row_start: usize,
    pub parent_slot: Option<usize>,
    pub depth: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerSnap>,
    pub last_hidden: CudaSlice<u16>,
    pub df2: Option<crate::flint::dflash2::Df2Snap>,
}

impl Snap {
    pub fn alloc(dev: &Arc<CudaDevice>, lane: &Lane) -> Result<Self> {
        Self::alloc_delta(dev, lane, 0)
    }

    /// Tight-size the 14 full-attention layers to delta rows `[row_start..lane.pos)` (`PFXPOOL2`),
    /// while keeping the 35 sliding-window rings whole on the leaf.
    pub fn alloc_delta(dev: &Arc<CudaDevice>, lane: &Lane, row_start: usize) -> Result<Self> {
        let row_start = row_start.min(lane.pos);
        let full_delta = lane.pos.saturating_sub(row_start).max(1);
        let mut s = Self::alloc_for(dev, lane, Some(full_delta))?;
        s.row_start = row_start;
        Ok(s)
    }

    pub fn alloc_for(dev: &Arc<CudaDevice>, lane: &Lane, full_cap_override: Option<usize>) -> Result<Self> {
        let slab: &KvSlab = &lane.slab;
        let mut layers = Vec::with_capacity(slab.layers.len());
        for lk in &slab.layers {
            let cap = if !lk.is_sliding {
                full_cap_override.map_or(lk.kv_cap, |c| c.min(lk.kv_cap))
            } else {
                lk.kv_cap
            };
            layers.push(LayerSnap::alloc(dev, cap, slab.nkv, slab.kv_mode)?);
        }
        let last_hidden = dev.alloc_zeros::<u16>(lane.last_hidden.len())?;
        dev.synchronize()?;
        Ok(Self {
            pos: 0,
            row_start: 0,
            parent_slot: None,
            depth: 0,
            tokens: Vec::new(),
            layers,
            last_hidden,
            df2: None,
        })
    }

    pub fn full_cap(&self) -> usize {
        self.layers.iter().map(|l| l.cap).max().unwrap_or(0)
    }

    pub fn save(&mut self, k: &FlintKernels, lane: &Lane) -> Result<()> {
        self.save_from(k, lane, self.row_start, self.parent_slot, self.depth)
    }

    pub fn save_from(
        &mut self,
        k: &FlintKernels,
        lane: &Lane,
        row_start: usize,
        parent_slot: Option<usize>,
        depth: usize,
    ) -> Result<()> {
        let pos = lane.pos;
        let row_start = row_start.min(pos);
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter_mut().zip(lane.slab.layers.iter()) {
            let (src_row0, slots) = if lk.is_sliding {
                (0usize, pos.min(lk.kv_cap).min(ls.cap))
            } else {
                (row_start, pos.saturating_sub(row_start).min(lk.kv_cap.saturating_sub(row_start)).min(ls.cap))
            };
            let heads = slots * ls.nkv;
            if heads > 0 {
                let base_h = (lid * lk.kv_cap + src_row0) * ls.nkv;
                match ls.kv_mode {
                    KvMode::Bf16 => {
                        let off_b = (base_h * 128 * 2) as u64;
                        let len_b = heads * 128 * 2;
                        k.dtod_async(dp(ls.k_bf16.as_ref().unwrap()), dp(lk.k_bf16.as_deref().unwrap()) + off_b, len_b)?;
                        k.dtod_async(dp(ls.v_bf16.as_ref().unwrap()), dp(lk.v_bf16.as_deref().unwrap()) + off_b, len_b)?;
                    }
                    KvMode::Bf12 => {
                        let off_u8 = (base_h * 192) as u64;
                        let off_m = base_h as u64;
                        k.dtod_async(dp(ls.k_u8.as_ref().unwrap()), dp(lk.k_u8.as_deref().unwrap()) + off_u8, heads * 192)?;
                        k.dtod_async(dp(ls.v_u8.as_ref().unwrap()), dp(lk.v_u8.as_deref().unwrap()) + off_u8, heads * 192)?;
                        k.dtod_async(dp(ls.k_meta.as_ref().unwrap()), dp(lk.k_meta.as_deref().unwrap()) + off_m, heads)?;
                        k.dtod_async(dp(ls.v_meta.as_ref().unwrap()), dp(lk.v_meta.as_deref().unwrap()) + off_m, heads)?;
                    }
                    KvMode::Fp8 => {
                        let off_u8 = (base_h * 128) as u64;
                        let off_f = (base_h * 4) as u64;
                        k.dtod_async(dp(ls.k_u8.as_ref().unwrap()), dp(lk.k_u8.as_deref().unwrap()) + off_u8, heads * 128)?;
                        k.dtod_async(dp(ls.v_u8.as_ref().unwrap()), dp(lk.v_u8.as_deref().unwrap()) + off_u8, heads * 128)?;
                        k.dtod_async(dp(ls.k_f32.as_ref().unwrap()), dp(lk.k_f32.as_deref().unwrap()) + off_f, heads * 4)?;
                        k.dtod_async(dp(ls.v_f32.as_ref().unwrap()), dp(lk.v_f32.as_deref().unwrap()) + off_f, heads * 4)?;
                    }
                    KvMode::Nvfp4 => {
                        let off_u8 = (base_h * 72) as u64;
                        k.dtod_async(dp(ls.k_u8.as_ref().unwrap()), dp(lk.k_u8.as_deref().unwrap()) + off_u8, heads * 72)?;
                        k.dtod_async(dp(ls.v_u8.as_ref().unwrap()), dp(lk.v_u8.as_deref().unwrap()) + off_u8, heads * 72)?;
                    }
                }
            }
        }
        k.dtod_async(dp(&self.last_hidden), dp(&lane.last_hidden), lane.last_hidden.len() * 2)?;
        self.pos = pos;
        self.row_start = row_start;
        self.parent_slot = parent_slot;
        self.depth = depth;
        Ok(())
    }

    /// Restore ONLY full-attention delta rows `[lo..hi)` from this snapshot into `lane`.
    pub fn restore_full_rows(&self, k: &FlintKernels, lane: &Lane, lo: usize, hi: usize) -> Result<()> {
        if hi <= lo {
            return Ok(());
        }
        anyhow::ensure!(
            lo >= self.row_start && hi <= self.pos,
            "flint restore_full_rows: [{lo}..{hi}) out of snap [{}, {})",
            self.row_start,
            self.pos
        );
        let lid = lane.lane_id;
        let rel = lo - self.row_start;
        let n_rows = hi - lo;
        for (ls, lk) in self.layers.iter().zip(lane.slab.layers.iter()) {
            if lk.is_sliding {
                continue;
            }
            let heads = n_rows.min(lk.kv_cap.saturating_sub(lo)) * ls.nkv;
            if heads == 0 {
                continue;
            }
            let dst_h = (lid * lk.kv_cap + lo) * ls.nkv;
            let src_h = rel * ls.nkv;
            match ls.kv_mode {
                KvMode::Bf16 => {
                    let dst_b = (dst_h * 128 * 2) as u64;
                    let src_b = (src_h * 128 * 2) as u64;
                    let len_b = heads * 128 * 2;
                    k.dtod_async(dp(lk.k_bf16.as_deref().unwrap()) + dst_b, dp(ls.k_bf16.as_ref().unwrap()) + src_b, len_b)?;
                    k.dtod_async(dp(lk.v_bf16.as_deref().unwrap()) + dst_b, dp(ls.v_bf16.as_ref().unwrap()) + src_b, len_b)?;
                }
                KvMode::Bf12 => {
                    let dst_u8 = (dst_h * 192) as u64;
                    let src_u8 = (src_h * 192) as u64;
                    let dst_m = dst_h as u64;
                    let src_m = src_h as u64;
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + dst_u8, dp(ls.k_u8.as_ref().unwrap()) + src_u8, heads * 192)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + dst_u8, dp(ls.v_u8.as_ref().unwrap()) + src_u8, heads * 192)?;
                    k.dtod_async(dp(lk.k_meta.as_deref().unwrap()) + dst_m, dp(ls.k_meta.as_ref().unwrap()) + src_m, heads)?;
                    k.dtod_async(dp(lk.v_meta.as_deref().unwrap()) + dst_m, dp(ls.v_meta.as_ref().unwrap()) + src_m, heads)?;
                }
                KvMode::Fp8 => {
                    let dst_u8 = (dst_h * 128) as u64;
                    let src_u8 = (src_h * 128) as u64;
                    let dst_f = (dst_h * 4) as u64;
                    let src_f = (src_h * 4) as u64;
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + dst_u8, dp(ls.k_u8.as_ref().unwrap()) + src_u8, heads * 128)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + dst_u8, dp(ls.v_u8.as_ref().unwrap()) + src_u8, heads * 128)?;
                    k.dtod_async(dp(lk.k_f32.as_deref().unwrap()) + dst_f, dp(ls.k_f32.as_ref().unwrap()) + src_f, heads * 4)?;
                    k.dtod_async(dp(lk.v_f32.as_deref().unwrap()) + dst_f, dp(ls.v_f32.as_ref().unwrap()) + src_f, heads * 4)?;
                }
                KvMode::Nvfp4 => {
                    let dst_u8 = (dst_h * 72) as u64;
                    let src_u8 = (src_h * 72) as u64;
                    k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + dst_u8, dp(ls.k_u8.as_ref().unwrap()) + src_u8, heads * 72)?;
                    k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + dst_u8, dp(ls.v_u8.as_ref().unwrap()) + src_u8, heads * 72)?;
                }
            }
        }
        Ok(())
    }

    /// Restore ONLY the 35 sliding-window rings + `last_hidden` + `lane.pos` from the leaf snapshot.
    pub fn restore_leaf(&self, k: &FlintKernels, lane: &mut Lane, pos: usize) -> Result<()> {
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter().zip(lane.slab.layers.iter()) {
            if !lk.is_sliding {
                continue;
            }
            let slots = self.pos.min(lk.kv_cap);
            let heads = slots * ls.nkv;
            if heads > 0 {
                let base_h = lid * lk.kv_cap * ls.nkv;
                match ls.kv_mode {
                    KvMode::Bf16 => {
                        let off_b = (base_h * 128 * 2) as u64;
                        let len_b = heads * 128 * 2;
                        k.dtod_async(dp(lk.k_bf16.as_deref().unwrap()) + off_b, dp(ls.k_bf16.as_ref().unwrap()), len_b)?;
                        k.dtod_async(dp(lk.v_bf16.as_deref().unwrap()) + off_b, dp(ls.v_bf16.as_ref().unwrap()), len_b)?;
                    }
                    KvMode::Bf12 => {
                        let off_u8 = (base_h * 192) as u64;
                        let off_m = base_h as u64;
                        k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + off_u8, dp(ls.k_u8.as_ref().unwrap()), heads * 192)?;
                        k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + off_u8, dp(ls.v_u8.as_ref().unwrap()), heads * 192)?;
                        k.dtod_async(dp(lk.k_meta.as_deref().unwrap()) + off_m, dp(ls.k_meta.as_ref().unwrap()), heads)?;
                        k.dtod_async(dp(lk.v_meta.as_deref().unwrap()) + off_m, dp(ls.v_meta.as_ref().unwrap()), heads)?;
                    }
                    KvMode::Fp8 => {
                        let off_u8 = (base_h * 128) as u64;
                        let off_f = (base_h * 4) as u64;
                        k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + off_u8, dp(ls.k_u8.as_ref().unwrap()), heads * 128)?;
                        k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + off_u8, dp(ls.v_u8.as_ref().unwrap()), heads * 128)?;
                        k.dtod_async(dp(lk.k_f32.as_deref().unwrap()) + off_f, dp(ls.k_f32.as_ref().unwrap()), heads * 4)?;
                        k.dtod_async(dp(lk.v_f32.as_deref().unwrap()) + off_f, dp(ls.v_f32.as_ref().unwrap()), heads * 4)?;
                    }
                    KvMode::Nvfp4 => {
                        let off_u8 = (base_h * 72) as u64;
                        k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + off_u8, dp(ls.k_u8.as_ref().unwrap()), heads * 72)?;
                        k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + off_u8, dp(ls.v_u8.as_ref().unwrap()), heads * 72)?;
                    }
                }
            }
        }
        if pos == self.pos {
            k.dtod_async(dp(&lane.last_hidden), dp(&self.last_hidden), lane.last_hidden.len() * 2)?;
        }
        lane.pos = pos;
        Ok(())
    }

    pub fn restore(&self, k: &FlintKernels, lane: &mut Lane, pos: usize) -> Result<()> {
        anyhow::ensure!(self.row_start == 0, "flint restore called on delta snap (row_start={})", self.row_start);
        if let Some(pool) = lane.slab.vmm_pool.as_ref() {
            pool.ensure(lane.lane_id, pos.max(1))?;
        }
        self.restore_full_rows(k, lane, 0, pos)?;
        self.restore_leaf(k, lane, pos)
    }

    pub fn bytes(&self) -> u64 {
        let kv_b: u64 = self.layers.iter().map(LayerSnap::bytes).sum();
        let df2_b: u64 = self.df2.as_ref().map_or(0, |d| d.bytes());
        (kv_b + df2_b + (self.last_hidden.len() * 2) as u64).max(1)
    }
}

/// PFXPOOL3 cost-weighted victim selection over `(pos, lru)`: refuses to evict a deeper session.
pub fn pick_cost_weighted_victim(slots: &[(usize, u64)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _))| pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru))| (pos, lru))
        .map(|(i, _)| i)
}

pub struct PrefixCache {
    slots: Vec<Option<Snap>>,
    lru: Vec<u64>,
    tick: u64,
}

impl PrefixCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: (0..cap).map(|_| None).collect(),
            lru: vec![0u64; cap],
            tick: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub fn lookup(&mut self, prompt: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == 0 {
                    continue;
                }
                let max_cmp = sn.pos.min(prompt.len()).min(sn.tokens.len());
                let common = prompt[..max_cmp]
                    .iter()
                    .zip(&sn.tokens[..max_cmp])
                    .take_while(|(a, b)| a == b)
                    .count();
                if common == 0 {
                    continue;
                }
                // SWA ring-wrap safety: if `sn` wrapped past `SWA_RING_CAP`, slots `[common..sn.pos)` must not
                // have overwritten `[common - 512 .. common)` inside the `SWA_RING_CAP` ring!
                let ring_safe = sn.pos <= super::SWA_RING_CAP
                    || (sn.pos - common) <= (super::SWA_RING_CAP - 513);
                let df2_safe = sn.df2.as_ref().map_or(true, |d| {
                    sn.pos <= d.ring_cap || (sn.pos - common) <= d.ring_cap.saturating_sub(d.sliding_window)
                });
                if ring_safe && df2_safe && best.map_or(true, |(_, bp)| common > bp) {
                    best = Some((i, common));
                }
            }
        }
        if let Some((slot, _)) = best {
            self.tick += 1;
            let t = self.tick;
            for s in self.chain_slots(slot) {
                self.lru[s] = t;
            }
        }
        best
    }

    pub fn get(&self, slot: usize) -> Option<&Snap> {
        self.slots.get(slot).and_then(|s| s.as_ref())
    }

    pub fn get_mut(&mut self, slot: usize) -> Option<&mut Snap> {
        self.slots.get_mut(slot).and_then(|s| s.as_mut())
    }

    pub fn chain_slots(&self, slot: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut cur = Some(slot);
        while let Some(s) = cur {
            if out.len() > crate::prefix_pool::PFXPOOL2_MAX_DEPTH + 2 || out.contains(&s) {
                break;
            }
            out.push(s);
            cur = self.slots.get(s).and_then(|x| x.as_ref()).and_then(|sn| sn.parent_slot);
        }
        out
    }

    pub fn descendants_of(&self, root: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for i in 0..self.slots.len() {
            if i != root && self.slots[i].is_some() && self.chain_slots(i).contains(&root) {
                out.push(i);
            }
        }
        out
    }

    pub fn row_parts(&self, slot: usize, target_pos: usize) -> Option<Vec<(usize, usize, usize)>> {
        let mut out = Vec::new();
        let mut cur = slot;
        let mut hi = target_pos;
        let mut hops = 0usize;
        while hi > 0 {
            if hops > crate::prefix_pool::PFXPOOL2_MAX_DEPTH + 2 {
                return None;
            }
            hops += 1;
            let sn = self.slots.get(cur)?.as_ref()?;
            let lo = if sn.parent_slot.is_some() { sn.row_start.min(hi) } else { 0 };
            if hi > lo {
                out.push((cur, lo, hi));
            }
            if lo == 0 {
                out.reverse();
                return Some(out);
            }
            hi = lo;
            cur = sn.parent_slot?;
        }
        out.reverse();
        Some(out)
    }

    pub fn best_parent(&self, prompt: &[u32]) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let Some(sn) = s else { continue };
            if sn.pos < 64
                || sn.pos >= prompt.len()
                || sn.depth + 1 > crate::prefix_pool::PFXPOOL2_MAX_DEPTH
            {
                continue;
            }
            if prompt[..sn.pos] == sn.tokens[..sn.pos] && best.map_or(true, |(_, br, _)| sn.pos > br) {
                best = Some((i, sn.pos, sn.depth + 1));
            }
        }
        best
    }

    pub fn pick_slot_keeping(&mut self, prompt: &[u32], keep_parent: Option<usize>) -> Option<(usize, Vec<usize>)> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.tokens == prompt {
                    self.tick += 1;
                    self.lru[i] = self.tick;
                    let desc = self.descendants_of(i);
                    for &d in &desc {
                        self.slots[d] = None;
                    }
                    return Some((i, desc));
                }
            }
        }
        if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
            self.tick += 1;
            self.lru[i] = self.tick;
            return Some((i, Vec::new()));
        }
        let protected: Vec<usize> = keep_parent.map_or_else(Vec::new, |p| self.chain_slots(p));
        let desc: Vec<(usize, u64)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if protected.contains(&i) {
                    (usize::MAX, u64::MAX)
                } else {
                    let fam_max = self
                        .descendants_of(i)
                        .into_iter()
                        .filter_map(|d| self.slots[d].as_ref().map(|sn| sn.pos))
                        .fold(s.as_ref().map_or(0, |sn| sn.pos), usize::max);
                    (fam_max, self.lru[i])
                }
            })
            .collect();
        let victim = pick_cost_weighted_victim(&desc, prompt.len())?;
        let cascaded = self.descendants_of(victim);
        for &d in &cascaded {
            self.slots[d] = None;
        }
        self.tick += 1;
        self.lru[victim] = self.tick;
        Some((victim, cascaded))
    }

    pub fn pick_slot(&mut self, prompt: &[u32]) -> Option<usize> {
        self.pick_slot_keeping(prompt, None).map(|(s, _)| s)
    }

    pub fn evict_for_pressure(&mut self, deficit: u64) -> Vec<usize> {
        if deficit == 0 {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        while freed < deficit {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|_| (i, self.lru[i])))
                .min_by_key(|&(_, u)| u)
                .map(|(i, _)| i);
            let Some(slot) = victim else { break };
            let mut fam = self.descendants_of(slot);
            fam.push(slot);
            for s in fam {
                if let Some(old) = self.slots[s].take() {
                    freed = freed.saturating_add(old.bytes());
                    evicted.push(s);
                }
            }
        }
        evicted
    }

    pub fn alloc_slot_delta<'a>(
        &'a mut self,
        slot: usize,
        dev: &Arc<CudaDevice>,
        lane: &Lane,
        row_start: usize,
    ) -> Result<&'a mut Snap> {
        self.slots[slot] = Some(Snap::alloc_delta(dev, lane, row_start)?);
        Ok(self.slots[slot].as_mut().unwrap())
    }

    pub fn discard_slot(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            *entry = None;
        }
    }

    pub fn ensure_slot<'a>(&'a mut self, slot: usize, dev: &Arc<CudaDevice>, lane: &Lane) -> Result<&'a mut Snap> {
        let need_grow = self.slots[slot]
            .as_ref()
            .map_or(true, |sn| sn.row_start != 0 || sn.full_cap() < lane.pos);
        if need_grow {
            self.slots[slot] = Some(Snap::alloc(dev, lane)?);
        }
        Ok(self.slots[slot].as_mut().unwrap())
    }
}
