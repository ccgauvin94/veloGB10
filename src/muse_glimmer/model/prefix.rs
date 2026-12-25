//! Prefix-cache snapshot & cost-weighted, UMA-pressure-aware `PFXPOOL2` LRU pool for
//! `MuseGlimmer` (`39` sliding-window `SWA_RING_CAP = 4096` + `13` global full-attention layers,
//! multimodal content hash tags via `hash_vl_tag`).

use super::{KvMode, KvSlab, Lane};
use crate::muse_glimmer::dflash2::Df2Snap;
use crate::muse_glimmer::gpu::{dp, MuseKernels};
use anyhow::{bail, ensure, Result};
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
    pub row_start: usize,
    pub parent_slot: Option<usize>,
    pub layers: Vec<LayerSnap>,
    pub last_hidden: CudaSlice<u16>,
    pub df2: Option<Df2Snap>,
}

impl Snap {
    pub fn capture_from(
        dev: &Arc<CudaDevice>,
        k: &MuseKernels,
        lane: &Lane,
        pos: usize,
        row_start: usize,
        parent_slot: Option<usize>,
    ) -> Result<Self> {
        ensure!(pos > 0 && row_start < pos, "invalid snap range [{row_start}, {pos})");
        let slab = &lane.slab;
        let lid = lane.lane_id;
        let mut layers = Vec::with_capacity(slab.layers.len());
        for lk in &slab.layers {
            if lk.is_sliding {
                let slots = pos.min(lk.kv_cap);
                let ls = LayerSnap::alloc(dev, slots, slab.nkv, slab.kv_mode)?;
                let heads = slots * slab.nkv;
                if heads > 0 {
                    let base_h = lid * lk.kv_cap * slab.nkv;
                    copy_kv_slab_to_snap(k, lk, &ls, base_h, 0, heads)?;
                }
                layers.push(ls);
            } else {
                let rows = pos - row_start;
                let ls = LayerSnap::alloc(dev, rows, slab.nkv, slab.kv_mode)?;
                let heads = rows * slab.nkv;
                if heads > 0 {
                    let src_h = (lid * lk.kv_cap + row_start) * slab.nkv;
                    copy_kv_slab_to_snap(k, lk, &ls, src_h, 0, heads)?;
                }
                layers.push(ls);
            }
        }
        let d = lane.last_hidden.len();
        let last_hidden = dev.alloc_zeros::<u16>(d)?;
        k.dtod_async(dp(&last_hidden), dp(&lane.last_hidden), d * 2)?;
        Ok(Self { pos, row_start, parent_slot, layers, last_hidden, df2: None })
    }

    pub fn restore_full_rows(
        &self,
        k: &MuseKernels,
        lane: &Lane,
        full_start: usize,
        full_end: usize,
    ) -> Result<()> {
        if full_start >= full_end {
            return Ok(());
        }
        ensure!(
            full_start >= self.row_start && full_end <= self.pos,
            "snap full_rows [{full_start}, {full_end}) out of [{}, {})",
            self.row_start,
            self.pos
        );
        let rows = full_end - full_start;
        let rel = full_start - self.row_start;
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter().zip(lane.slab.layers.iter()) {
            if lk.is_sliding {
                continue;
            }
            let heads = rows * ls.nkv;
            if heads == 0 {
                continue;
            }
            let dst_h = (lid * lk.kv_cap + full_start) * ls.nkv;
            let src_h = rel * ls.nkv;
            copy_kv_snap_to_slab(k, ls, lk, src_h, dst_h, heads)?;
        }
        Ok(())
    }

    pub fn restore_leaf(&self, k: &MuseKernels, lane: &mut Lane, pos: usize) -> Result<()> {
        let lid = lane.lane_id;
        for (ls, lk) in self.layers.iter().zip(lane.slab.layers.iter()) {
            if !lk.is_sliding {
                continue;
            }
            let slots = self.pos.min(lk.kv_cap);
            let heads = slots * ls.nkv;
            if heads > 0 {
                let dst_h = lid * lk.kv_cap * ls.nkv;
                copy_kv_snap_to_slab(k, ls, lk, 0, dst_h, heads)?;
            }
        }
        if pos == self.pos {
            k.dtod_async(dp(&lane.last_hidden), dp(&self.last_hidden), lane.last_hidden.len() * 2)?;
        }
        lane.pos = pos;
        Ok(())
    }

    pub fn restore(&self, k: &MuseKernels, lane: &mut Lane, pos: usize) -> Result<()> {
        ensure!(self.row_start == 0, "restore called on delta snap (row_start={})", self.row_start);
        if let Some(pool) = lane.slab.vmm_pool.as_ref() {
            pool.ensure(lane.lane_id, pos.max(1))?;
        }
        self.restore_full_rows(k, lane, 0, pos)?;
        self.restore_leaf(k, lane, pos)
    }

    pub fn bytes(&self) -> u64 {
        let kv_b: u64 = self.layers.iter().map(LayerSnap::bytes).sum();
        let df_b: u64 = self.df2.as_ref().map_or(0, Df2Snap::bytes);
        (kv_b + df_b + (self.last_hidden.len() * 2) as u64).max(1)
    }
}

fn copy_kv_slab_to_snap(
    k: &MuseKernels,
    lk: &super::LayerKvSlab,
    ls: &LayerSnap,
    src_h: usize,
    dst_h: usize,
    heads: usize,
) -> Result<()> {
    match ls.kv_mode {
        KvMode::Bf16 => {
            k.dtod_async(dp(ls.k_bf16.as_ref().unwrap()) + (dst_h * 128 * 2) as u64, dp(lk.k_bf16.as_deref().unwrap()) + (src_h * 128 * 2) as u64, heads * 128 * 2)?;
            k.dtod_async(dp(ls.v_bf16.as_ref().unwrap()) + (dst_h * 128 * 2) as u64, dp(lk.v_bf16.as_deref().unwrap()) + (src_h * 128 * 2) as u64, heads * 128 * 2)
        }
        KvMode::Bf12 => {
            k.dtod_async(dp(ls.k_u8.as_ref().unwrap()) + (dst_h * 192) as u64, dp(lk.k_u8.as_deref().unwrap()) + (src_h * 192) as u64, heads * 192)?;
            k.dtod_async(dp(ls.v_u8.as_ref().unwrap()) + (dst_h * 192) as u64, dp(lk.v_u8.as_deref().unwrap()) + (src_h * 192) as u64, heads * 192)?;
            k.dtod_async(dp(ls.k_meta.as_ref().unwrap()) + dst_h as u64, dp(lk.k_meta.as_deref().unwrap()) + src_h as u64, heads)?;
            k.dtod_async(dp(ls.v_meta.as_ref().unwrap()) + dst_h as u64, dp(lk.v_meta.as_deref().unwrap()) + src_h as u64, heads)
        }
        KvMode::Fp8 => {
            k.dtod_async(dp(ls.k_u8.as_ref().unwrap()) + (dst_h * 128) as u64, dp(lk.k_u8.as_deref().unwrap()) + (src_h * 128) as u64, heads * 128)?;
            k.dtod_async(dp(ls.v_u8.as_ref().unwrap()) + (dst_h * 128) as u64, dp(lk.v_u8.as_deref().unwrap()) + (src_h * 128) as u64, heads * 128)?;
            k.dtod_async(dp(ls.k_f32.as_ref().unwrap()) + (dst_h * 4) as u64, dp(lk.k_f32.as_deref().unwrap()) + (src_h * 4) as u64, heads * 4)?;
            k.dtod_async(dp(ls.v_f32.as_ref().unwrap()) + (dst_h * 4) as u64, dp(lk.v_f32.as_deref().unwrap()) + (src_h * 4) as u64, heads * 4)
        }
        KvMode::Nvfp4 => {
            k.dtod_async(dp(ls.k_u8.as_ref().unwrap()) + (dst_h * 72) as u64, dp(lk.k_u8.as_deref().unwrap()) + (src_h * 72) as u64, heads * 72)?;
            k.dtod_async(dp(ls.v_u8.as_ref().unwrap()) + (dst_h * 72) as u64, dp(lk.v_u8.as_deref().unwrap()) + (src_h * 72) as u64, heads * 72)
        }
    }
}

fn copy_kv_snap_to_slab(
    k: &MuseKernels,
    ls: &LayerSnap,
    lk: &super::LayerKvSlab,
    src_h: usize,
    dst_h: usize,
    heads: usize,
) -> Result<()> {
    match ls.kv_mode {
        KvMode::Bf16 => {
            k.dtod_async(dp(lk.k_bf16.as_deref().unwrap()) + (dst_h * 128 * 2) as u64, dp(ls.k_bf16.as_ref().unwrap()) + (src_h * 128 * 2) as u64, heads * 128 * 2)?;
            k.dtod_async(dp(lk.v_bf16.as_deref().unwrap()) + (dst_h * 128 * 2) as u64, dp(ls.v_bf16.as_ref().unwrap()) + (src_h * 128 * 2) as u64, heads * 128 * 2)
        }
        KvMode::Bf12 => {
            k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dst_h * 192) as u64, dp(ls.k_u8.as_ref().unwrap()) + (src_h * 192) as u64, heads * 192)?;
            k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dst_h * 192) as u64, dp(ls.v_u8.as_ref().unwrap()) + (src_h * 192) as u64, heads * 192)?;
            k.dtod_async(dp(lk.k_meta.as_deref().unwrap()) + dst_h as u64, dp(ls.k_meta.as_ref().unwrap()) + src_h as u64, heads)?;
            k.dtod_async(dp(lk.v_meta.as_deref().unwrap()) + dst_h as u64, dp(ls.v_meta.as_ref().unwrap()) + src_h as u64, heads)
        }
        KvMode::Fp8 => {
            k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dst_h * 128) as u64, dp(ls.k_u8.as_ref().unwrap()) + (src_h * 128) as u64, heads * 128)?;
            k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dst_h * 128) as u64, dp(ls.v_u8.as_ref().unwrap()) + (src_h * 128) as u64, heads * 128)?;
            k.dtod_async(dp(lk.k_f32.as_deref().unwrap()) + (dst_h * 4) as u64, dp(ls.k_f32.as_ref().unwrap()) + (src_h * 4) as u64, heads * 4)?;
            k.dtod_async(dp(lk.v_f32.as_deref().unwrap()) + (dst_h * 4) as u64, dp(ls.v_f32.as_ref().unwrap()) + (src_h * 4) as u64, heads * 4)
        }
        KvMode::Nvfp4 => {
            k.dtod_async(dp(lk.k_u8.as_deref().unwrap()) + (dst_h * 72) as u64, dp(ls.k_u8.as_ref().unwrap()) + (src_h * 72) as u64, heads * 72)?;
            k.dtod_async(dp(lk.v_u8.as_deref().unwrap()) + (dst_h * 72) as u64, dp(ls.v_u8.as_ref().unwrap()) + (src_h * 72) as u64, heads * 72)
        }
    }
}

pub fn pick_cost_weighted_victim(slots: &[(usize, u64)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _))| pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru))| (pos, lru))
        .map(|(idx, _)| idx)
}

#[inline]
pub fn pfx_prefix_overlap(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut k = 0;
    while k < n && a[k] == b[k] {
        k += 1;
    }
    k
}

#[inline]
pub fn hash_vl_tag(toks: &[u32], vl_key: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xff51afd7ed558ccdu64;
    for &b in vl_key.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub const DEFAULT_SLOTS: usize = 4;

pub struct Entry {
    pub toks: Vec<u32>,
    pub vl_hash: u64,
    pub snap: Option<Snap>,
    pub last_used: u64,
}

pub struct PrefixCache {
    pub entries: Vec<Option<Entry>>,
    pub max_slots: usize,
    tick: u64,
}

impl PrefixCache {
    pub fn new(max_slots: usize) -> Self {
        let max_slots = max_slots.max(1);
        let entries = (0..max_slots).map(|_| None).collect();
        Self { entries, max_slots, tick: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }

    pub fn get(&self, slot: usize) -> Option<&Entry> {
        self.entries.get(slot).and_then(|o| o.as_ref())
    }

    pub fn get_mut(&mut self, slot: usize) -> Option<&mut Entry> {
        self.entries.get_mut(slot).and_then(|o| o.as_mut())
    }

    pub fn row_parts(&self, slot: usize, target_pos: usize) -> Option<Vec<(usize, usize, usize)>> {
        let (parts, total, _) = self.pfx2_chain(slot).ok()?;
        if target_pos > total {
            return None;
        }
        Some(
            parts
                .into_iter()
                .filter(|&(_, r0, _)| r0 < target_pos)
                .map(|(s, r0, r1)| (s, r0, r1.min(target_pos)))
                .collect(),
        )
    }

    pub fn lookup(&mut self, prompt: &[u32], vl_key: &str) -> Option<(usize, usize)> {
        let want_hash = if vl_key.is_empty() { 0 } else { hash_vl_tag(prompt, vl_key) };
        let mut best: Option<(usize, usize)> = None;
        for (slot, e_opt) in self.entries.iter().enumerate() {
            let Some(e) = e_opt else { continue };
            let Some(sn) = e.snap.as_ref() else { continue };
            if sn.pos == 0 || e.vl_hash != want_hash {
                continue;
            }
            let max_cmp = sn.pos.min(prompt.len()).min(e.toks.len());
            let common = pfx_prefix_overlap(&prompt[..max_cmp], &e.toks[..max_cmp]);
            if common == 0 {
                continue;
            }
            let ring_safe = sn.pos <= super::SWA_RING_CAP
                || (sn.pos - common) <= (super::SWA_RING_CAP - 513);
            let df2_safe = sn.df2.as_ref().map_or(true, |d| {
                sn.pos <= d.ring_cap || (sn.pos - common) <= d.ring_cap.saturating_sub(d.sliding_window)
            });
            if ring_safe && df2_safe && best.is_none_or(|(_, bl)| common > bl) {
                best = Some((slot, common));
            }
        }
        if let Some((slot, _)) = best {
            self.tick += 1;
            if let Some(Some(e)) = self.entries.get_mut(slot) {
                e.last_used = self.tick;
            }
        }
        best
    }

    pub fn is_child_slot(&self, slot: usize) -> bool {
        self.entries.iter().any(|o| {
            o.as_ref()
                .and_then(|e| e.snap.as_ref())
                .is_some_and(|s| s.parent_slot == Some(slot))
        })
    }

    fn pfx2_chain(&self, leaf_slot: usize) -> Result<(Vec<(usize, usize, usize)>, usize, usize)> {
        let mut chain = Vec::new();
        let mut cur = leaf_slot;
        loop {
            let e = self.entries.get(cur).and_then(|o| o.as_ref())
                .ok_or_else(|| anyhow::anyhow!("pfxpool2 missing slot {cur}"))?;
            let s = e.snap.as_ref().ok_or_else(|| anyhow::anyhow!("slot {cur} no snap"))?;
            chain.push((cur, s.row_start, s.pos));
            match s.parent_slot {
                Some(p) => {
                    ensure!(chain.len() < crate::prefix_pool::PFXPOOL2_MAX_DEPTH, "pfxpool2 depth overflow");
                    cur = p;
                }
                None => {
                    ensure!(s.row_start == 0, "pfxpool2 root row_start={}", s.row_start);
                    break;
                }
            }
        }
        chain.reverse();
        let total = chain.last().map_or(0, |&(_, _, e)| e);
        Ok((chain, total, leaf_slot))
    }

    pub fn restore(&mut self, k: &MuseKernels, lane: &mut Lane, slot: usize, pos: usize) -> Result<()> {
        self.tick += 1;
        let (parts, snap_pos, _) = self.pfx2_chain(slot)?;
        ensure!(pos <= snap_pos);
        if let Some(pool) = lane.slab.vmm_pool.as_ref() {
            pool.ensure(lane.lane_id, pos.max(1))?;
        }
        for &(pslot, r0, r1) in &parts {
            if r0 >= pos {
                break;
            }
            let e = self.entries[pslot].as_mut().unwrap();
            e.last_used = self.tick;
            if let Some(s) = e.snap.as_ref() {
                s.restore_full_rows(k, lane, r0, r1.min(pos))?;
            }
        }
        let leaf = self.entries[slot].as_mut().unwrap();
        leaf.last_used = self.tick;
        if let Some(s) = leaf.snap.as_ref() {
            s.restore_leaf(k, lane, pos)?;
        }
        Ok(())
    }

    pub fn restore_parts(&mut self, k: &MuseKernels, lane: &mut Lane, parts: &[(usize, usize, usize)], leaf_slot: usize, pos: usize) -> Result<()> {
        self.tick += 1;
        if let Some(pool) = lane.slab.vmm_pool.as_ref() {
            pool.ensure(lane.lane_id, pos.max(1))?;
        }
        for &(pslot, r0, r1) in parts {
            if r0 >= pos {
                break;
            }
            let e = self.entries.get_mut(pslot).and_then(|o| o.as_mut())
                .ok_or_else(|| anyhow::anyhow!("pfxpool2 missing slot {pslot}"))?;
            e.last_used = self.tick;
            if let Some(s) = e.snap.as_ref() {
                s.restore_full_rows(k, lane, r0, r1.min(pos))?;
            }
        }
        let leaf = self.entries.get_mut(leaf_slot).and_then(|o| o.as_mut())
            .ok_or_else(|| anyhow::anyhow!("pfxpool2 missing leaf {leaf_slot}"))?;
        leaf.last_used = self.tick;
        if let Some(s) = leaf.snap.as_ref() {
            s.restore_leaf(k, lane, pos)?;
        }
        Ok(())
    }

    pub fn plan_save(&mut self, prompt: &[u32], vl_key: &str) -> Result<(usize, usize, Option<usize>, Option<usize>)> {
        let pos = prompt.len();
        let want_hash = if vl_key.is_empty() { 0 } else { hash_vl_tag(prompt, vl_key) };
        if let Some(slot) = self.entries.iter().position(|o| o.is_none()) {
            let parent = self.find_best_parent(prompt, want_hash);
            let r0 = parent.map_or(0, |p| self.entries[p].as_ref().map_or(0, |e| e.toks.len()));
            return Ok((slot, r0, parent, None));
        }
        let leaf_slots: Vec<(usize, u64)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.as_ref().filter(|_| !self.is_child_slot(i)).map(|e| (i, (e.toks.len(), e.last_used))))
            .map(|(_, (l, u))| (l, u))
            .collect();
        let _ = leaf_slots;
        let mut eligible = Vec::new();
        for (i, o) in self.entries.iter().enumerate() {
            if let Some(e) = o {
                if !self.is_child_slot(i) {
                    eligible.push((i, e.toks.len(), e.last_used));
                }
            }
        }
        let scores: Vec<(usize, u64)> = eligible.iter().map(|&(_, l, u)| (l, u)).collect();
        let victim_rel = pick_cost_weighted_victim(&scores, pos)
            .ok_or_else(|| anyhow::anyhow!("pfxpool2: entrant pos={pos} <= every live slot"))?;
        let slot = eligible[victim_rel].0;
        let parent = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(p, o)| {
                if p == slot {
                    return None;
                }
                let e = o.as_ref()?;
                if e.vl_hash != want_hash || e.toks.len() >= pos || !prompt.starts_with(&e.toks) {
                    return None;
                }
                let mut depth = 1usize;
                let mut c = e.snap.as_ref()?.parent_slot;
                while let Some(cp) = c {
                    depth += 1;
                    c = self.entries[cp].as_ref()?.snap.as_ref()?.parent_slot;
                }
                if depth >= crate::prefix_pool::PFXPOOL2_MAX_DEPTH {
                    return None;
                }
                Some((p, e.toks.len()))
            })
            .max_by_key(|&(_, len)| len)
            .map(|(p, _)| p);
        let r0 = parent.map_or(0, |p| self.entries[p].as_ref().map_or(0, |e| e.toks.len()));
        Ok((slot, r0, parent, Some(slot)))
    }

    fn find_best_parent(&self, prompt: &[u32], want_hash: u64) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(p, o)| {
                let e = o.as_ref()?;
                if e.vl_hash != want_hash || e.toks.len() >= prompt.len() || !prompt.starts_with(&e.toks) {
                    return None;
                }
                Some((p, e.toks.len()))
            })
            .max_by_key(|&(_, l)| l)
            .map(|(p, _)| p)
    }

    pub fn insert(&mut self, slot: usize, toks: Vec<u32>, vl_key: &str, snap: Option<Snap>) {
        self.tick += 1;
        let vl_hash = if vl_key.is_empty() { 0 } else { hash_vl_tag(&toks, vl_key) };
        if slot < self.entries.len() {
            self.entries[slot] = Some(Entry { toks, vl_hash, snap, last_used: self.tick });
        }
    }

    pub fn evict_slot(&mut self, slot: usize) {
        if slot < self.entries.len() {
            self.entries[slot] = None;
        }
    }

    pub fn evict_for_deficit(&mut self, deficit: u64) -> Vec<usize> {
        if deficit == 0 {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        while freed < deficit {
            let Some(victim) = self
                .entries
                .iter()
                .enumerate()
                .filter_map(|(i, o)| o.as_ref().filter(|_| !self.is_child_slot(i)).map(|e| (i, e.toks.len(), e.last_used)))
                .min_by_key(|&(_, len, lru)| (len, lru))
                .map(|(i, _, _)| i)
            else {
                break;
            };
            freed += self.entries[victim].as_ref().and_then(|e| e.snap.as_ref()).map_or(1, Snap::bytes);
            self.entries[victim] = None;
            evicted.push(victim);
        }
        evicted
    }

    pub fn evict_for_pressure(&mut self, need_bytes: u64, min_available: u64) -> Vec<usize> {
        let mut evicted = Vec::new();
        loop {
            let cur = crate::memwatch::mem_available_bytes().unwrap_or(u64::MAX);
            if cur >= min_available.saturating_add(need_bytes) {
                break;
            }
            let Some(victim) = self
                .entries
                .iter()
                .enumerate()
                .filter_map(|(i, o)| o.as_ref().filter(|_| !self.is_child_slot(i)).map(|e| (i, e.toks.len(), e.last_used)))
                .min_by_key(|&(_, len, lru)| (len, lru))
                .map(|(i, _, _)| i)
            else {
                break;
            };
            self.entries[victim] = None;
            evicted.push(victim);
        }
        evicted
    }

    pub fn total_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter_map(|o| o.as_ref().and_then(|e| e.snap.as_ref()).map(Snap::bytes))
            .sum()
    }
}
