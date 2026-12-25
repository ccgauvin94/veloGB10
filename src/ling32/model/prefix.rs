//! Hybrid prefix-cache snapshot & multi-entry LRU pool for Ling-3.2:
//! saves & restores all 35 KDA recurrent states + 3× conv1d rings + 7 compressed MLA latent KV prefixes
//! (BF16 or FP8) + Layer-42 MTP latent KV prefix via stream-ordered async D2D copies (AGENTS §2.3).

use super::Lane;
use crate::ling32::gpu::{dp, Ling32Kernels};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

pub struct Snap {
    pub pos: usize,
    /// `PFXPOOL2`: leading rows `[0..row_start)` live in `parent_slot`'s ancestor chain.
    pub row_start: usize,
    /// Local Helix-sharded MLA row offset corresponding to `row_start`.
    pub mla_row_start: usize,
    pub parent_slot: Option<usize>,
    pub depth: usize,
    pub mla_rows_cap: usize,
    pub mtp_rows_cap: usize,
    pub last_pos_3d: [i32; 3],
    pub tokens: Vec<u32>,
    /// Deterministic VL vision-splice digest (`0` for text-only; isolates distinct images cleanly).
    pub img_digest: u64,
    pub kda_state: CudaSlice<f32>,
    pub kda_conv: CudaSlice<f32>,
    pub mla_kv: Option<CudaSlice<u16>>,
    pub mtp_kv: Option<CudaSlice<u16>>,
    pub mla_kv_u8: Option<CudaSlice<u8>>,
    pub mla_kv_scale: Option<CudaSlice<f32>>,
    pub mla_kv_base: Option<CudaSlice<u16>>,
    pub mla_kv_nv4_meta: Option<CudaSlice<u64>>,
    pub mtp_kv_u8: Option<CudaSlice<u8>>,
    pub mtp_kv_scale: Option<CudaSlice<f32>>,
    pub mtp_kv_base: Option<CudaSlice<u16>>,
    pub mtp_kv_nv4_meta: Option<CudaSlice<u64>>,
    pub last_hidden: CudaSlice<u16>,
}

#[inline]
pub fn helix_row_align(helix_world: usize) -> usize {
    if helix_world > 1 { 16 * helix_world } else { 1 }
}

#[inline]
fn mla_rows_for_pos(lane: &Lane, pos: usize) -> usize {
    if lane.helix_world > 1 {
        super::helix_local_cap(pos, lane.helix_world).min(lane.mla_kv_cap)
    } else {
        pos.min(lane.mla_kv_cap)
    }
}

#[inline]
fn mla_start_for_pos(lane: &Lane, row_start: usize) -> usize {
    if lane.helix_world > 1 {
        (row_start / lane.helix_world).min(lane.mla_kv_cap)
    } else {
        row_start.min(lane.mla_kv_cap)
    }
}

#[inline]
fn mla_u8_stride(mode: super::KvMode) -> usize {
    match mode {
        super::KvMode::Fp8 => 576,
        super::KvMode::Bf12 => 864,
        super::KvMode::Nvfp4 => 384,
        super::KvMode::Bf16 => 0,
    }
}

impl Snap {
    pub fn alloc(dev: &Arc<CudaDevice>, lane: &Lane) -> Result<Self> {
        Self::alloc_delta(dev, lane, 0)
    }

    /// Tight-size MLA/MTP delta buffers for `[row_start..lane.pos)` (`PFXPOOL2` parent row sharing).
    pub fn alloc_delta(dev: &Arc<CudaDevice>, lane: &Lane, row_start: usize) -> Result<Self> {
        let align = helix_row_align(lane.helix_world);
        let row_start = (row_start.min(lane.pos) / align) * align;
        let mla_row_start = mla_start_for_pos(lane, row_start);
        let mla_end = mla_rows_for_pos(lane, lane.pos);
        let mla_rows_cap = mla_end
            .saturating_sub(mla_row_start)
            .max(1)
            .min(lane.mla_kv_cap.max(1));
        let mtp_rows_cap = lane
            .pos
            .saturating_sub(row_start)
            .max(1)
            .min(lane.max_seq_len.max(1));
        let n_mla = lane.n_mla.max(1);
        let u8_w = mla_u8_stride(lane.kv_mode);

        let mla_kv = lane.mla_kv.as_ref().map(|_| dev.alloc_zeros::<u16>(n_mla * mla_rows_cap * 576)).transpose()?;
        let mtp_kv = lane.mtp_kv.as_ref().map(|_| dev.alloc_zeros::<u16>(mtp_rows_cap * 576)).transpose()?;
        let mla_kv_u8 = lane.mla_kv_u8.as_ref().map(|_| dev.alloc_zeros::<u8>(n_mla * mla_rows_cap * u8_w)).transpose()?;
        let mla_kv_scale = lane.mla_kv_scale.as_ref().map(|_| dev.alloc_zeros::<f32>(n_mla * mla_rows_cap)).transpose()?;
        let mla_kv_base = lane.mla_kv_base.as_ref().map(|_| dev.alloc_zeros::<u16>(n_mla * mla_rows_cap)).transpose()?;
        let mla_kv_nv4_meta = lane.mla_kv_nv4_meta.as_ref().map(|_| dev.alloc_zeros::<u64>(n_mla * mla_rows_cap)).transpose()?;
        let mtp_kv_u8 = lane.mtp_kv_u8.as_ref().map(|_| dev.alloc_zeros::<u8>(mtp_rows_cap * u8_w)).transpose()?;
        let mtp_kv_scale = lane.mtp_kv_scale.as_ref().map(|_| dev.alloc_zeros::<f32>(mtp_rows_cap)).transpose()?;
        let mtp_kv_base = lane.mtp_kv_base.as_ref().map(|_| dev.alloc_zeros::<u16>(mtp_rows_cap)).transpose()?;
        let mtp_kv_nv4_meta = lane.mtp_kv_nv4_meta.as_ref().map(|_| dev.alloc_zeros::<u64>(mtp_rows_cap)).transpose()?;
        Ok(Self {
            pos: 0,
            row_start,
            mla_row_start,
            parent_slot: None,
            depth: 0,
            mla_rows_cap,
            mtp_rows_cap,
            last_pos_3d: [0, 0, 0],
            tokens: Vec::new(),
            img_digest: 0,
            kda_state: dev.alloc_zeros::<f32>(lane.kda_state.len())?,
            kda_conv: dev.alloc_zeros::<f32>(lane.kda_conv.len())?,
            mla_kv,
            mtp_kv,
            mla_kv_u8,
            mla_kv_scale,
            mla_kv_base,
            mla_kv_nv4_meta,
            mtp_kv_u8,
            mtp_kv_scale,
            mtp_kv_base,
            mtp_kv_nv4_meta,
            last_hidden: dev.alloc_zeros::<u16>(lane.last_hidden.len())?,
        })
    }

    pub fn save(&mut self, k: &Ling32Kernels, lane: &Lane) -> Result<()> {
        self.save_from(k, lane, self.row_start, self.parent_slot, self.depth)
    }

    pub fn save_from(
        &mut self,
        k: &Ling32Kernels,
        lane: &Lane,
        row_start: usize,
        parent_slot: Option<usize>,
        depth: usize,
    ) -> Result<()> {
        let align = helix_row_align(lane.helix_world);
        let row_start = (row_start.min(lane.pos) / align) * align;
        let mla_row_start = mla_start_for_pos(lane, row_start);
        k.dtod_async(dp(&self.kda_state), dp(&lane.kda_state), lane.kda_state.len() * 4)?;
        k.dtod_async(dp(&self.kda_conv), dp(&lane.kda_conv), lane.kda_conv.len() * 4)?;
        let n_mla = lane.n_mla.max(1);
        let mla_r = mla_rows_for_pos(lane, lane.pos).saturating_sub(mla_row_start).min(self.mla_rows_cap);
        let mtp_r = lane.pos.saturating_sub(row_start).min(self.mtp_rows_cap);
        let u8_w = mla_u8_stride(lane.kv_mode);

        let copy_mla = |dst_base: u64, src_base: u64, row_b: usize| -> Result<()> {
            if mla_r == 0 || row_b == 0 {
                return Ok(());
            }
            let src_stride = (lane.mla_kv_cap * row_b) as u64;
            let src_off = (mla_row_start * row_b) as u64;
            let dst_stride = (self.mla_rows_cap * row_b) as u64;
            let bytes = mla_r * row_b;
            for l in 0..n_mla {
                k.dtod_async(
                    dst_base + (l as u64) * dst_stride,
                    src_base + (l as u64) * src_stride + src_off,
                    bytes,
                )?;
            }
            Ok(())
        };

        if let (Some(dst), Some(src)) = (&self.mla_kv, &lane.mla_kv) {
            copy_mla(dp(dst), dp(src), 576 * 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv, &lane.mtp_kv) {
            if mtp_r > 0 { k.dtod_async(dp(dst), dp(src) + (row_start * 576 * 2) as u64, mtp_r * 576 * 2)?; }
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_u8, &lane.mla_kv_u8) {
            copy_mla(dp(dst), dp(src), u8_w)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_scale, &lane.mla_kv_scale) {
            copy_mla(dp(dst), dp(src), 4)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_base, &lane.mla_kv_base) {
            copy_mla(dp(dst), dp(src), 2)?;
        }
        if let (Some(dst), Some(src)) = (&self.mla_kv_nv4_meta, &lane.mla_kv_nv4_meta) {
            copy_mla(dp(dst), dp(src), 8)?;
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_u8, &lane.mtp_kv_u8) {
            if mtp_r > 0 { k.dtod_async(dp(dst), dp(src) + (row_start * u8_w) as u64, mtp_r * u8_w)?; }
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_scale, &lane.mtp_kv_scale) {
            if mtp_r > 0 { k.dtod_async(dp(dst), dp(src) + (row_start * 4) as u64, mtp_r * 4)?; }
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_base, &lane.mtp_kv_base) {
            if mtp_r > 0 { k.dtod_async(dp(dst), dp(src) + (row_start * 2) as u64, mtp_r * 2)?; }
        }
        if let (Some(dst), Some(src)) = (&self.mtp_kv_nv4_meta, &lane.mtp_kv_nv4_meta) {
            if mtp_r > 0 { k.dtod_async(dp(dst), dp(src) + (row_start * 8) as u64, mtp_r * 8)?; }
        }
        k.dtod_async(dp(&self.last_hidden), dp(&lane.last_hidden), lane.last_hidden.len() * 2)?;
        self.pos = lane.pos;
        self.row_start = row_start;
        self.mla_row_start = mla_row_start;
        self.parent_slot = parent_slot;
        self.depth = depth;
        self.last_pos_3d = lane.last_pos_3d;
        Ok(())
    }

    /// Restore MLA + MTP positional rows `[lo..hi)` from this (possibly delta) snapshot into `lane`.
    pub fn restore_mla_mtp_rows(&self, k: &Ling32Kernels, lane: &Lane, lo: usize, hi: usize) -> Result<()> {
        if hi <= lo {
            return Ok(());
        }
        anyhow::ensure!(
            lo >= self.row_start && hi <= self.pos,
            "ling32 restore_mla_mtp_rows: [{lo}..{hi}) out of snap [{}, {})",
            self.row_start,
            self.pos
        );
        let n_mla = lane.n_mla.max(1);
        let mla_lo = mla_start_for_pos(lane, lo);
        let mla_hi = mla_rows_for_pos(lane, hi);
        let mla_rel = mla_lo.saturating_sub(self.mla_row_start);
        let mla_r = mla_hi.saturating_sub(mla_lo).min(self.mla_rows_cap.saturating_sub(mla_rel));
        let mtp_rel = lo - self.row_start;
        let mtp_r = (hi - lo).min(self.mtp_rows_cap.saturating_sub(mtp_rel));
        let u8_w = mla_u8_stride(lane.kv_mode);

        let copy_mla = |dst_base: u64, src_base: u64, row_b: usize| -> Result<()> {
            if mla_r == 0 || row_b == 0 {
                return Ok(());
            }
            let dst_stride = (lane.mla_kv_cap * row_b) as u64;
            let dst_off = (mla_lo * row_b) as u64;
            let src_stride = (self.mla_rows_cap * row_b) as u64;
            let src_off = (mla_rel * row_b) as u64;
            let bytes = mla_r * row_b;
            for l in 0..n_mla {
                k.dtod_async(
                    dst_base + (l as u64) * dst_stride + dst_off,
                    src_base + (l as u64) * src_stride + src_off,
                    bytes,
                )?;
            }
            Ok(())
        };

        if let (Some(dst), Some(src)) = (&lane.mla_kv, &self.mla_kv) {
            copy_mla(dp(dst), dp(src), 576 * 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv, &self.mtp_kv) {
            if mtp_r > 0 { k.dtod_async(dp(dst) + (lo * 576 * 2) as u64, dp(src) + (mtp_rel * 576 * 2) as u64, mtp_r * 576 * 2)?; }
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_u8, &self.mla_kv_u8) {
            copy_mla(dp(dst), dp(src), u8_w)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_scale, &self.mla_kv_scale) {
            copy_mla(dp(dst), dp(src), 4)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_base, &self.mla_kv_base) {
            copy_mla(dp(dst), dp(src), 2)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mla_kv_nv4_meta, &self.mla_kv_nv4_meta) {
            copy_mla(dp(dst), dp(src), 8)?;
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_u8, &self.mtp_kv_u8) {
            if mtp_r > 0 { k.dtod_async(dp(dst) + (lo * u8_w) as u64, dp(src) + (mtp_rel * u8_w) as u64, mtp_r * u8_w)?; }
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_scale, &self.mtp_kv_scale) {
            if mtp_r > 0 { k.dtod_async(dp(dst) + (lo * 4) as u64, dp(src) + (mtp_rel * 4) as u64, mtp_r * 4)?; }
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_base, &self.mtp_kv_base) {
            if mtp_r > 0 { k.dtod_async(dp(dst) + (lo * 2) as u64, dp(src) + (mtp_rel * 2) as u64, mtp_r * 2)?; }
        }
        if let (Some(dst), Some(src)) = (&lane.mtp_kv_nv4_meta, &self.mtp_kv_nv4_meta) {
            if mtp_r > 0 { k.dtod_async(dp(dst) + (lo * 8) as u64, dp(src) + (mtp_rel * 8) as u64, mtp_r * 8)?; }
        }
        Ok(())
    }

    pub fn restore(&self, k: &Ling32Kernels, lane: &mut Lane, pos: usize) -> Result<()> {
        anyhow::ensure!(self.row_start == 0, "ling32 restore called on delta snap (row_start={})", self.row_start);
        self.restore_mla_mtp_rows(k, lane, 0, pos)?;
        self.restore_kda_only(k, lane, pos)
    }

    /// Restore ONLY KDA recurrent/conv state + `last_hidden` (used by `--kv-pool lazy` active-lane
    /// `/btw` forks where all 7 MLA + MTP 2 MiB pages are aliased zero-copy!).
    pub fn restore_kda_only(&self, k: &Ling32Kernels, lane: &mut Lane, pos: usize) -> Result<()> {
        k.dtod_async(dp(&lane.kda_state), dp(&self.kda_state), lane.kda_state.len() * 4)?;
        k.dtod_async(dp(&lane.kda_conv), dp(&self.kda_conv), lane.kda_conv.len() * 4)?;
        k.dtod_async(dp(&lane.last_hidden), dp(&self.last_hidden), lane.last_hidden.len() * 2)?;
        lane.pos = pos;
        lane.last_pos_3d = self.last_pos_3d;
        Ok(())
    }

    /// Total GPU device bytes owned by this snapshot (for UMA pressure eviction).
    pub fn bytes(&self) -> u64 {
        let mut b = (self.kda_state.len() * 4 + self.kda_conv.len() * 4 + self.last_hidden.len() * 2) as u64;
        if let Some(s) = &self.mla_kv { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mtp_kv { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mla_kv_u8 { b += s.len() as u64; }
        if let Some(s) = &self.mla_kv_scale { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.mla_kv_base { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mla_kv_nv4_meta { b += (s.len() * 8) as u64; }
        if let Some(s) = &self.mtp_kv_u8 { b += s.len() as u64; }
        if let Some(s) = &self.mtp_kv_scale { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.mtp_kv_base { b += (s.len() * 2) as u64; }
        if let Some(s) = &self.mtp_kv_nv4_meta { b += (s.len() * 8) as u64; }
        b.max(1)
    }
}

/// Deterministic 64-bit digest over VL `(span_start, bf16_embeddings)` splices (`0` when text-only).
pub fn hash_vis_splices(vis_splices: &[(usize, Vec<u16>)]) -> u64 {
    if vis_splices.is_empty() {
        return 0;
    }
    let mut parts_owned: Vec<Vec<u8>> = Vec::with_capacity(vis_splices.len());
    for (start, emb) in vis_splices {
        let mut v = Vec::with_capacity(8 + emb.len() * 2);
        v.extend_from_slice(&(*start as u64).to_le_bytes());
        for &w in emb {
            v.extend_from_slice(&w.to_le_bytes());
        }
        parts_owned.push(v);
    }
    let refs: Vec<&[u8]> = parts_owned.iter().map(|v| v.as_slice()).collect();
    crate::prefix_pool::hash_vl_tag(&refs)
}

/// Pure PFXPOOL3 cost-weighted victim selection over slot descriptors `(pos, lru)`:
/// refuses to evict a slot deeper than `entrant_len` so a short helper never displaces a deep session.
pub fn pick_cost_weighted_victim(slots: &[(usize, u64)], entrant_len: usize) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, &(pos, _))| pos <= entrant_len)
        .min_by_key(|(_, &(pos, lru))| (pos, lru))
        .map(|(i, _)| i)
}

/// Multi-entry cost-weighted, VL-safe, UMA-pressure-aware prefix-cache pool (`slot`-indexed for exact head/node lockstep).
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

    /// Find the longest exact cached prefix (`<= prompt.len()`) matching `img_digest`, returning `(slot, pos)`.
    pub fn lookup(&mut self, prompt: &[u32], img_digest: u64) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos > 0
                    && sn.img_digest == img_digest
                    && sn.pos <= prompt.len()
                    && prompt[..sn.pos] == sn.tokens[..sn.pos]
                {
                    if best.map_or(true, |(_, bp)| sn.pos > bp) {
                        best = Some((i, sn.pos));
                    }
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

    /// Ancestor chain `[slot, parent, ...]` (nearest first).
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

    /// All descendants of `root` (slots whose ancestor chain passes through `root`, excluding `root`).
    pub fn descendants_of(&self, root: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for i in 0..self.slots.len() {
            if i != root && self.slots[i].is_some() && self.chain_slots(i).contains(&root) {
                out.push(i);
            }
        }
        out
    }

    /// Ascending `(slot, lo, hi)` slices covering `[0..target_pos)` along `slot`'s `PFXPOOL2` lineage.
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

    /// Find the deepest compatible strict-prefix parent slot for `prompt` (`row_start` aligned to `align`).
    /// Returns `(parent_slot, row_start, child_depth)`.
    pub fn best_parent(&self, prompt: &[u32], img_digest: u64, align: usize) -> Option<(usize, usize, usize)> {
        let align = align.max(1);
        let mut best: Option<(usize, usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let Some(sn) = s else { continue };
            if sn.pos == 0
                || sn.pos >= prompt.len()
                || sn.img_digest != img_digest
                || sn.depth + 1 > crate::prefix_pool::PFXPOOL2_MAX_DEPTH
            {
                continue;
            }
            if prompt[..sn.pos] != sn.tokens[..sn.pos] {
                continue;
            }
            let aligned = (sn.pos / align) * align;
            if aligned >= 64 && aligned < prompt.len() && best.map_or(true, |(_, br, _)| aligned > br) {
                best = Some((i, aligned, sn.depth + 1));
            }
        }
        best
    }

    /// Choose a slot for saving `(prompt, img_digest)` using PFXPOOL3 cost-weighted retention while
    /// protecting `keep_parent` (and all its ancestors) from eviction. Returns `(chosen_slot, cascaded_evictions)`
    /// where `cascaded_evictions` lists any descendants cleared because their ancestor slot was reused.
    pub fn pick_slot_keeping(
        &mut self,
        prompt: &[u32],
        img_digest: u64,
        keep_parent: Option<usize>,
    ) -> Option<(usize, Vec<usize>)> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(sn) = s {
                if sn.pos == prompt.len() && sn.img_digest == img_digest && sn.tokens == prompt {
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
        let desc_slots: Vec<(usize, u64)> = self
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
        let victim = pick_cost_weighted_victim(&desc_slots, prompt.len())?;
        let cascaded = self.descendants_of(victim);
        for &d in &cascaded {
            self.slots[d] = None;
        }
        self.tick += 1;
        self.lru[victim] = self.tick;
        Some((victim, cascaded))
    }

    pub fn pick_slot(&mut self, prompt: &[u32], img_digest: u64) -> Option<usize> {
        self.pick_slot_keeping(prompt, img_digest, None).map(|(s, _)| s)
    }

    /// Evict oldest-LRU slots (with descendants) until at least `deficit` device bytes are freed.
    /// Returns all evicted slot indices so TP ranks drop identically in lockstep.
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

    pub fn ensure_slot<'a>(&'a mut self, slot: usize, dev: &Arc<CudaDevice>, lane: &Lane) -> Result<&'a mut Snap> {
        let need_mla = mla_rows_for_pos(lane, lane.pos);
        let need_grow = self.slots[slot]
            .as_ref()
            .map_or(true, |sn| sn.row_start != 0 || sn.mla_rows_cap < need_mla || sn.mtp_rows_cap < lane.pos);
        if need_grow {
            self.slots[slot] = Some(Snap::alloc(dev, lane)?);
        }
        Ok(self.slots[slot].as_mut().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_weighted_victim_protects_deep_sessions_from_short_prompts() {
        let slots = vec![(100_000, 1), (50_000, 2), (2_000, 5), (2_000, 3)];
        // A 500-token helper cannot displace any deeper entry
        assert_eq!(pick_cost_weighted_victim(&slots, 500), None);
        // A 4,000-token prompt evicts the older 2,000-token slot (index 3), never the 100K/50K ones
        assert_eq!(pick_cost_weighted_victim(&slots, 4_000), Some(3));
    }

    #[test]
    fn vis_splice_digest_isolates_distinct_images_and_matches_identical() {
        assert_eq!(hash_vis_splices(&[]), 0);
        let a = vec![(10usize, vec![1u16, 2, 3, 4])];
        let b = vec![(10usize, vec![1u16, 2, 3, 5])];
        let da = hash_vis_splices(&a);
        let db = hash_vis_splices(&b);
        assert_ne!(da, 0);
        assert_ne!(da, db);
        assert_eq!(da, hash_vis_splices(&a));
    }
}
