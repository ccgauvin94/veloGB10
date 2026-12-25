//! S4 prefix cache: a snapshot of one lane's position-dependent state at a prompt end, so the next request whose
//! prompt starts with that whole prompt resumes there instead of prefilling it again (multi-turn chat: the Inkling-2
//! template appends messages and adds no generation prompt, so turn N's prompt is a prefix of turn N + 1's).
//!
//! What a lane needs at position p (`Lane`, mod.rs):
//!   * full-attention K / V rows [0, p): linear in the slot, never overwritten by later positions -> left in place
//!     (the entry is valid only while the lane has not started another prompt);
//!   * sliding K / V rows [p - 1024, p): a 4,096-row ring that the reply overwrites -> copied out;
//!   * the conv input rings (32 rows, rows p - 3 .. p - 1 are read): overwritten by the reply -> copied out whole.
//! Restore copies them back and sets pos = p; the rest of the prompt prefills from p.
//! Prefill chunking is numerically consistent within probe tolerances (chunk 512 vs 2,048 match in argmax and
//! `rel_l2`, not bitwise): rows processed by different attention kernel classes (`m <= 16` CUDA-core split-KV vs
//! `m > 16` Tensor-Core prefill) or verified via `Auto` MR-TC (`--inkling2-mr-tc auto`) can differ by floating-point
//! rounding on tight greedy ties. Pass `--inkling2-mr-tc off` when strict CUDA-core verify parity across RAM prefix
//! hits is required.

use super::{GpuModel, Lane};
use crate::inkling2::gpu::dp;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaSlice, DeviceSlice};

/// Rows of the sliding window kept per sliding slot.
pub(super) const WIN: usize = 1024;
/// Bytes of one K (or V) cache row of slot `slot` (8 heads x 128 x f16 at TP1; the rank's KV heads under TP).
fn rowb(lane: &Lane, slot: usize) -> usize { lane.kc[slot].len() / lane.cap[slot] * 2 }

pub struct Snap {
    /// per slot: [K rows WIN][V rows WIN] (sliding slots only; full slots: None)
    kv: Vec<Option<CudaSlice<u16>>>,
    /// per slot: [Ks rows WIN][Vs rows WIN] FP32 scales (sliding slots only when FP8 KV is active)
    ks_vs: Vec<Option<CudaSlice<f32>>>,
    /// per slot: the 4 conv rings, concatenated
    rings: Vec<CudaSlice<f32>>,
}

/// A saved prompt end on one lane.
/// `mtp`: the drafter's lane state at the same prompt end (speculation on), so a resumed prompt speculates too.
/// `img`: (first row, rows, image hash) of the images inside `toks` (a hit needs the same images at the same rows).
pub struct Entry { pub toks: Vec<u32>, pub snap: Snap, pub mtp: Option<crate::inkling2::mtp::serve::SpecSnap>, pub img: Vec<(usize, usize, u64)> }

/// Cross-lane archived full-attention KV rows `[row_start..p)` for slots not covered by `Snap`
/// (full-attention visits only), enabling `crate::prefix_pool::Pool` to restore an evicted conversation
/// onto ANY free lane and share leading `[0..row_start)` rows from a parent chain (`PFXPOOL2`).
pub struct FullKv {
    pub row_start: usize,
    pub p: usize,
    kv: Vec<Option<CudaSlice<u16>>>,
    ks_vs: Vec<Option<CudaSlice<f32>>>,
}

impl Snap {
    /// Total GPU device bytes owned by this sliding+conv snapshot.
    pub fn bytes(&self) -> u64 {
        let mut b = 0u64;
        for s in self.kv.iter().flatten() { b += (s.len() * 2) as u64; }
        for s in self.ks_vs.iter().flatten() { b += (s.len() * 4) as u64; }
        for r in &self.rings { b += (r.len() * 4) as u64; }
        b.max(1)
    }
}

impl FullKv {
    /// Total GPU device bytes owned by these archived full-attention KV rows.
    pub fn bytes(&self) -> u64 {
        let mut b = 0u64;
        for s in self.kv.iter().flatten() { b += (s.len() * 2) as u64; }
        for s in self.ks_vs.iter().flatten() { b += (s.len() * 4) as u64; }
        b.max(1)
    }
}

/// Complete cross-lane pooled entry (sliding `Snap` + full-attention `FullKv` + optional drafter `SpecSnap` + VL sig).
pub struct PoolEntry {
    pub id: u64,
    pub snap: Snap,
    pub full: FullKv,
    pub mtp: Option<crate::inkling2::mtp::serve::SpecSnap>,
    pub img: Vec<(usize, usize, u64)>,
}

fn d2d(dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, std::ptr::null_mut()) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "prefix cache copy: {r:?}");
    Ok(())
}

/// Copy positions [a, b) between a cache of `cap_x` rows (row = q & (cap_x - 1)) and one of `cap_y` rows, in
/// contiguous pieces. `to_snap`: cache (x) -> snapshot (y), else snapshot -> cache.
fn copy_rows(cache: u64, cap: usize, snap: u64, a: usize, b: usize, to_snap: bool, rb: usize) -> Result<()> {
    let mut q = a;
    while q < b {
        let (rc, rs) = (q & (cap - 1), q & (WIN - 1));
        let n = (b - q).min(cap - rc).min(WIN - rs);
        let (c, s) = (cache + (rc * rb) as u64, snap + (rs * rb) as u64);
        if to_snap { d2d(s, c, n * rb)?; } else { d2d(c, s, n * rb)?; }
        q += n;
    }
    Ok(())
}

impl GpuModel {
    pub fn new_snap(&self, lane: &Lane) -> Result<Snap> {
        let n = self.cfg.visits();
        let mut kv = Vec::with_capacity(n);
        let mut ks_vs = Vec::with_capacity(n);
        let mut rings = Vec::with_capacity(n);
        for slot in 0..n {
            let l = if slot < self.cfg.layers { slot } else { self.cfg.loop_start + (slot - self.cfg.layers) % self.cfg.loop_len() };
            let sl = self.cfg.is_sliding[l];
            kv.push(if sl { Some(self.dev.alloc_zeros::<u16>(2 * WIN * rowb(lane, slot) / 2)?) } else { None });
            ks_vs.push(if sl && lane.kv_fp8 { Some(self.dev.alloc_zeros::<f32>(2 * WIN * lane.nkv)?) } else { None });
            let tot: usize = lane.ring[slot].iter().map(|r| r.len()).sum();
            rings.push(self.dev.alloc_zeros::<f32>(tot)?);
        }
        Ok(Snap { kv, ks_vs, rings })
    }

    /// Save `lane`'s state at its current position (a prompt end) into `snap`. Stream-ordered (NULL stream).
    pub fn snap_save(&self, lane: &Lane, snap: &mut Snap) -> Result<()> {
        self.mirror(|| crate::inkling2::tp::Op::SnapSave { lane: lane.id, pos: lane.pos })?;
        self.snap_copy(lane, snap, true)
    }
    /// Restore `snap` (saved at position p) into `lane`; the caller sets `lane.pos = p`.
    pub fn snap_restore(&self, lane: &Lane, snap: &Snap, p: usize) -> Result<()> {
        self.mirror(|| crate::inkling2::tp::Op::SnapRestore { lane: lane.id, p })?;
        self.snap_copy_at(lane, snap, false, p)
    }

    /// Local-only snapshot copy (no TP mirror; used by cross-lane `PoolRestore` which sends its own op).
    pub(crate) fn snap_copy_local(&self, lane: &Lane, snap: &Snap, to_snap: bool, p: usize) -> Result<()> {
        self.snap_copy_at(lane, snap, to_snap, p)
    }

    /// Copy full-attention KV rows `[0..p)` out of `lane` into a self-contained `FullKv` for cross-lane pooling.
    pub fn save_full_kv(&self, lane: &Lane, p: usize) -> Result<FullKv> {
        self.save_full_kv_from(lane, 0, p)
    }

    /// Copy delta full-attention KV rows `[row_start..p)` out of `lane` for `PFXPOOL2` parent-child sharing.
    pub fn save_full_kv_from(&self, lane: &Lane, row_start: usize, p: usize) -> Result<FullKv> {
        ensure!(row_start <= p, "save_full_kv_from: row_start {row_start} > p {p}");
        let n_rows = p - row_start;
        let n = lane.kc.len();
        let mut kv = Vec::with_capacity(n);
        let mut ks_vs = Vec::with_capacity(n);
        for slot in 0..n {
            let l = if slot < self.cfg.layers { slot } else { self.cfg.loop_start + (slot - self.cfg.layers) % self.cfg.loop_len() };
            if self.cfg.is_sliding[l] || n_rows == 0 {
                kv.push(None);
                ks_vs.push(None);
                continue;
            }
            ensure!(p <= lane.cap[slot], "save_full_kv_from: p {p} > cap {}", lane.cap[slot]);
            let rb = rowb(lane, slot);
            let bytes = n_rows * rb;
            let row_off = (row_start * rb) as u64;
            let buf = self.dev.alloc_zeros::<u16>(bytes)?; // 2 * (n_rows * rb / 2) u16 = K[row_start..p] + V[row_start..p]
            d2d(dp(&buf), lane.kc[slot].ptr() + row_off, bytes)?;
            d2d(dp(&buf) + bytes as u64, lane.vc[slot].ptr() + row_off, bytes)?;
            kv.push(Some(buf));
            if let (Some(ks), Some(vs)) = (&lane.ks, &lane.vs) {
                let srb = lane.nkv * 4;
                let sbytes = n_rows * srb;
                let srow_off = (row_start * srb) as u64;
                let sbuf = self.dev.alloc_zeros::<f32>(2 * n_rows * lane.nkv)?;
                d2d(dp(&sbuf), dp(&ks[slot]) + srow_off, sbytes)?;
                d2d(dp(&sbuf) + sbytes as u64, dp(&vs[slot]) + srow_off, sbytes)?;
                ks_vs.push(Some(sbuf));
            } else {
                ks_vs.push(None);
            }
        }
        Ok(FullKv { row_start, p, kv, ks_vs })
    }

    /// Restore full-attention KV rows `[lo..hi)` from a (possibly delta) `FullKv` into `lane`.
    pub fn restore_full_kv_rows(&self, lane: &Lane, full: &FullKv, lo: usize, hi: usize) -> Result<()> {
        if hi <= lo { return Ok(()); }
        ensure!(
            lo >= full.row_start && hi <= full.p,
            "restore_full_kv_rows: [{lo}..{hi}) out of full [{}, {})",
            full.row_start,
            full.p
        );
        let rel = lo - full.row_start;
        let n_rows = hi - lo;
        let full_rows = full.p - full.row_start;
        for slot in 0..lane.kc.len() {
            if let Some(buf) = &full.kv[slot] {
                ensure!(hi <= lane.cap[slot], "restore_full_kv_rows: hi {hi} > cap {}", lane.cap[slot]);
                let rb = rowb(lane, slot);
                let full_b = full_rows * rb;
                let copy_b = n_rows * rb;
                let dst_off = (lo * rb) as u64;
                let src_rel = (rel * rb) as u64;
                d2d(lane.kc[slot].ptr() + dst_off, dp(buf) + src_rel, copy_b)?;
                d2d(lane.vc[slot].ptr() + dst_off, dp(buf) + (full_b as u64) + src_rel, copy_b)?;
                if let (Some(sb), Some(ks), Some(vs)) = (&full.ks_vs[slot], &lane.ks, &lane.vs) {
                    let srb = lane.nkv * 4;
                    let full_sb = full_rows * srb;
                    let copy_sb = n_rows * srb;
                    let dst_soff = (lo * srb) as u64;
                    let src_srel = (rel * srb) as u64;
                    d2d(dp(&ks[slot]) + dst_soff, dp(sb) + src_srel, copy_sb)?;
                    d2d(dp(&vs[slot]) + dst_soff, dp(sb) + (full_sb as u64) + src_srel, copy_sb)?;
                }
            }
        }
        Ok(())
    }

    /// Restore full-attention KV rows `[0..full.p)` into `lane` (works on ANY free lane).
    pub fn restore_full_kv(&self, lane: &Lane, full: &FullKv) -> Result<()> {
        ensure!(full.row_start == 0, "restore_full_kv called on delta FullKv (row_start={})", full.row_start);
        self.restore_full_kv_rows(lane, full, 0, full.p)
    }

    /// Mirror cross-lane pool ops across TP ranks so every rank archives, restores, and evicts identically.
    pub fn mirror_pool_save(&self, lane: usize, id: u64, pos: usize, row_start: usize) -> Result<()> {
        self.mirror(|| crate::inkling2::tp::Op::PoolSave { lane, id, pos, row_start })
    }
    pub fn mirror_pool_restore(&self, lane: usize, id: u64, p: usize, parts: &[(u64, usize, usize)]) -> Result<()> {
        self.mirror(|| crate::inkling2::tp::Op::PoolRestore { lane, id, p, parts: parts.to_vec() })
    }
    pub fn mirror_pool_drop(&self, ids: &[u64]) -> Result<()> {
        if ids.is_empty() { return Ok(()); }
        self.mirror(|| crate::inkling2::tp::Op::PoolDrop { ids: ids.to_vec() })
    }

    fn snap_copy(&self, lane: &Lane, snap: &Snap, to_snap: bool) -> Result<()> { self.snap_copy_at(lane, snap, to_snap, lane.pos) }

    fn snap_copy_at(&self, lane: &Lane, snap: &Snap, to_snap: bool, p: usize) -> Result<()> {
        for slot in 0..lane.kc.len() {
            if let Some(buf) = &snap.kv[slot] {
                let cap = lane.cap[slot];
                ensure!(cap >= WIN && cap.is_power_of_two(), "sliding cache rows {cap}");
                let a = p.saturating_sub(WIN);
                let rb = rowb(lane, slot);
                copy_rows(lane.kc[slot].ptr(), cap, dp(buf), a, p, to_snap, rb)?;
                copy_rows(lane.vc[slot].ptr(), cap, dp(buf) + (WIN * rb) as u64, a, p, to_snap, rb)?;
                if let (Some(sb), Some(ks), Some(vs)) = (&snap.ks_vs[slot], &lane.ks, &lane.vs) {
                    let srb = lane.nkv * 4;
                    copy_rows(dp(&ks[slot]), cap, dp(sb), a, p, to_snap, srb)?;
                    copy_rows(dp(&vs[slot]), cap, dp(sb) + (WIN * srb) as u64, a, p, to_snap, srb)?;
                }
            }
            let mut off = 0u64;
            for r in &lane.ring[slot] {
                let bytes = r.len() * 4;
                if to_snap { d2d(dp(&snap.rings[slot]) + off, dp(r), bytes)?; } else { d2d(dp(r), dp(&snap.rings[slot]) + off, bytes)?; }
                off += bytes as u64;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prefix_doc_matches_probe_contract_and_auto_mr_tc_default() {
        let src = include_str!("prefix.rs");
        let hdr = src.split("use super::").next().unwrap();
        assert!(!hdr.contains("chunk 512 == chunk 2,048 bitwise"),
                "prefix.rs must not claim bitwise chunk equality across <=16 vs >16 kernel classes");
        assert!(hdr.contains("--inkling2-mr-tc off"),
                "prefix.rs must document --inkling2-mr-tc off for strict greedy prefix-hit parity");
        assert_eq!(crate::opt!("inkling2-mr-tc").def().def, "auto",
                   "default --inkling2-mr-tc must remain auto to preserve long-context throughput");
    }
}
