//! `nemochonk::tp::shard` — Exact per-rank weight slicing plan for `TP ∈ {1, 2, 3, 4, 6, 8}`.
//!
//! Supports BOTH:
//!   - `NemoChonkMoeLayout::InnerTp` (default): slices `D_exp` (`4096` Nano / `7168` Flash)
//!     on 32-col (MXFP4) or 128-col (`TFP5` v5) boundaries across all `TP` worlds with 0 straggler skew.
//!   - `NemoChonkMoeLayout::Ep`: shards the `512` experts across ranks with full `D_exp`.
//!
//! In BOTH layouts, NemoChonk's `LatentMoE` has NO nonlinear per-expert norm before weighted
//! combine, so each rank combines locally into `[rows, D_lat]` (`768` Nano / `1536` Flash) and
//! fuses the Mixer `[rows, D]` + Routed `[rows, D_lat]` AllReduce into ONE `[rows, D + D_lat]`
//! collective per ShortcutMoE block!

use crate::inkling2::tp::shard::{heavy_ranks_mask, kv_has_rem, moe_has_rem, shard_balance, ShardBalance};
use crate::nemochonk::config::{NemoChonkConfig, NemoChonkPackKind};
use crate::nemochonk::pack::NemoChonkExpertGeom;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const SUPPORTED_WORLDS: [usize; 6] = [1, 2, 3, 4, 6, 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkMoeLayout {
    /// Default: slice `D_exp` across ranks (`0` straggler skew, every rank computes every active expert).
    InnerTp,
    /// Expert-parallel: shard the `512` experts across ranks with full `D_exp`.
    Ep,
    /// 2D EP x Inner-TP hybrid (`world ∈ {4, 6, 8}`): `world/2` expert groups x 2-way `D_exp` split.
    Ep2d,
}

impl NemoChonkMoeLayout {
    pub fn parse(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("ep" | "expert") => Self::Ep,
            Some("ep2d" | "2d") => Self::Ep2d,
            _ => Self::InnerTp,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InnerTp => "inner-tp",
            Self::Ep => "ep",
            Self::Ep2d => "ep2d",
        }
    }
}

/// Effective shard balance policy (CLI `--shard-balance light-head|uniform`, default `LightHead`).
#[inline]
fn resolve_balance() -> (ShardBalance, u8) {
    if let Some(raw) = crate::opts::lookup("shard-balance").and_then(crate::opts::get) {
        if matches!(raw.trim().to_ascii_lowercase().as_str(), "uniform" | "legacy") {
            return (ShardBalance::Uniform, heavy_ranks_mask());
        }
    }
    (shard_balance(), heavy_ranks_mask())
}

/// Split `total` across `world` ranks in multiples of `align` (legacy lower-ranks-first helper).
pub fn split_aligned(total: usize, world: usize, rank: usize, align: usize) -> Result<(usize, usize)> {
    split_aligned_balanced(total, world, rank, align, ShardBalance::Uniform, 0, false)
}

/// Remainder-aware aligned split across `world` ranks keeping Rank 0 head light under `ShardBalance::LightHead`:
/// - `kv_side = true`: places remainder blocks on `1..=rem` (`kv_has_rem`), anti-correlated with `moe_has_rem`.
/// - `kv_side = false`: places remainder blocks on heavy / tail ranks (`moe_has_rem`).
pub fn split_aligned_balanced(
    total: usize,
    world: usize,
    rank: usize,
    align: usize,
    bal: ShardBalance,
    heavy_mask: u8,
    kv_side: bool,
) -> Result<(usize, usize)> {
    ensure!(world >= 1 && rank < world, "invalid rank {rank}/{world}");
    ensure!(
        align >= 1 && total % align == 0,
        "total {total} not divisible by align {align}"
    );
    let blocks = total / align;
    ensure!(
        blocks >= world,
        "total {total} ({blocks} x {align}) too small for world={world}"
    );
    let base = blocks / world;
    let rem = blocks % world;
    let has = |r: usize| -> usize {
        let f = if kv_side {
            kv_has_rem(world, rem, r, bal)
        } else {
            moe_has_rem(world, rem, r, bal, heavy_mask)
        };
        usize::from(f)
    };
    let start_blocks: usize = (0..rank).map(has).map(|h| base + h).sum();
    let my_blocks = base + has(rank);
    Ok((start_blocks * align, my_blocks * align))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NemoChonkShard {
    pub world: usize,
    pub rank: usize,
    pub moe_layout: NemoChonkMoeLayout,

    /// Vocab slice for `output.weight` (`[v0 .. v0 + vn)`).
    pub v0: usize,
    pub vn: usize,

    /// GDP (`M`) head slice (`[gdp_h0 .. gdp_h0 + gdp_hn)`).
    pub gdp_h0: usize,
    pub gdp_hn: usize,

    /// DSA (`*` & MTP) Q-head slice (`[dsa_h0 .. dsa_h0 + dsa_hn)`). KV (`n_kv_heads=1`) & indexer are replicated.
    pub dsa_h0: usize,
    pub dsa_hn: usize,
    /// Per-rank `(dsa_h0, dsa_hn)` spans across `0..world` (length `world`).
    #[serde(default)]
    pub dsa_h_spans: Vec<(usize, usize)>,

    /// Dense FFN (`-`) hidden slice (`[ff_i0 .. ff_i0 + ff_ns)`).
    pub ff_i0: usize,
    pub ff_ns: usize,

    /// Shared expert hidden slice (`[sh_i0 .. sh_i0 + sh_ns)`).
    pub sh_i0: usize,
    pub sh_ns: usize,

    /// Latent `up_proj` column slice (`[lat_i0 .. lat_i0 + lat_ns)`, folded into `shared_w2` AllReduce on `TP > 1`!).
    pub lat_i0: usize,
    pub lat_ns: usize,

    /// Routed MoE local expert range `[e_first .. e_first + n_local_experts)` and `D_exp` slice `[moe_i0 .. moe_i0 + moe_ns)`.
    pub e_first: usize,
    pub n_local_experts: usize,
    pub moe_i0: usize,
    pub moe_ns: usize,
    pub d_lat: usize,
    pub d_exp: usize,

    /// ST-MOE-045 Circulant EP Buddy-Mirroring (`--moe-layout ep --ep-mirror`, `world >= 3`):
    /// Each rank loads primary experts + buddy `(rank+1)%world`'s experts so the GPU augmenting-path
    /// min-max flow solver balances straggler expert skew across ranks with zero extra collectives!
    #[serde(default)]
    pub ep_mirror: bool,
    /// Global expert IDs loaded at local slots `0..n_local_experts` (empty when `!ep_mirror`).
    #[serde(default)]
    pub ep_local_gids: Vec<usize>,
    /// Global expert -> local slot (`i16`, `-1` if absent on this rank). Empty when `!ep_mirror`.
    #[serde(default)]
    pub slot_of_e: Vec<i16>,
    /// Global expert -> primary owner rank (`0..world`). Empty when `!ep_mirror`.
    #[serde(default)]
    pub owner_of_e: Vec<u8>,
    /// Global expert -> buddy mirror rank (`0..world`, or `0xFF` if unmirrored). Empty when `!ep_mirror`.
    #[serde(default)]
    pub mirror_of_e: Vec<u8>,
}

impl NemoChonkShard {
    pub fn build(
        cfg: &NemoChonkConfig,
        world: usize,
        rank: usize,
        moe_layout: NemoChonkMoeLayout,
    ) -> Result<Self> {
        Self::build_with_mirror(cfg, world, rank, moe_layout, false)
    }

    pub fn build_with_mirror(
        cfg: &NemoChonkConfig,
        world: usize,
        rank: usize,
        moe_layout: NemoChonkMoeLayout,
        ep_mirror_req: bool,
    ) -> Result<Self> {
        ensure!(
            SUPPORTED_WORLDS.contains(&world),
            "unsupported TP world={world} (supported: {SUPPORTED_WORLDS:?})"
        );
        ensure!(rank < world, "invalid rank {rank}/{world}");

        let effective_layout = if moe_layout == NemoChonkMoeLayout::Ep2d
            && (cfg.pack_kind == NemoChonkPackKind::Tfq5 || world < 4 || world % 2 != 0)
        {
            if world >= 3 && cfg.pack_kind == NemoChonkPackKind::Tfq5 {
                NemoChonkMoeLayout::Ep
            } else {
                NemoChonkMoeLayout::InnerTp
            }
        } else {
            moe_layout
        };
        let (bal, heavy_mask) = resolve_balance();

        let (v0, vn) = split_aligned_balanced(cfg.vocab_size, world, rank, 32, bal, heavy_mask, false)?;
        let (gdp_h0, gdp_hn) = split_aligned_balanced(cfg.gdp.n_heads, world, rank, 1, bal, heavy_mask, true)?;
        let dsa_h_spans: Vec<(usize, usize)> = (0..world)
            .map(|r| split_aligned_balanced(cfg.n_heads, world, r, 1, bal, heavy_mask, true))
            .collect::<Result<Vec<_>>>()?;
        let (dsa_h0, dsa_hn) = dsa_h_spans[rank];
        let (ff_i0, ff_ns) = split_aligned_balanced(cfg.hidden_dim, world, rank, 32, bal, heavy_mask, false)?;
        let shared_total = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts.max(1);
        let (sh_i0, sh_ns) = split_aligned_balanced(shared_total, world, rank, 32, bal, heavy_mask, false)?;

        let d_lat = cfg.moe.expert_latent_dim;
        let d_exp = cfg.moe.expert_hidden_dim;
        let (lat_i0, lat_ns) = split_aligned_balanced(d_lat, world, rank, 32, bal, heavy_mask, false)?;
        let ep_mirror = ep_mirror_req && effective_layout == NemoChonkMoeLayout::Ep && world >= 3;

        let (e_first, n_local_experts, moe_i0, moe_ns, ep_local_gids, slot_of_e, owner_of_e, mirror_of_e) =
            match effective_layout {
                NemoChonkMoeLayout::InnerTp => {
                    let align = match cfg.pack_kind {
                        NemoChonkPackKind::Tfq5 => 128,
                        NemoChonkPackKind::Mxfp4Native => 32,
                    };
                    let (i0, ns) = split_aligned_balanced(d_exp, world, rank, align, bal, heavy_mask, false)?;
                    (0, cfg.moe.num_experts, i0, ns, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                }
                NemoChonkMoeLayout::Ep2d => {
                    let ep_groups = world / 2;
                    let ep_g = rank / 2;
                    let tp_l = rank % 2;
                    let (e0, en) = split_aligned_balanced(cfg.moe.num_experts, ep_groups, ep_g, 1, bal, heavy_mask, false)?;
                    let (i0, ns) = split_aligned(d_exp, 2, tp_l, 32)?;
                    (e0, en, i0, ns, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                }
                NemoChonkMoeLayout::Ep if !ep_mirror => {
                    let (e0, en) = split_aligned_balanced(cfg.moe.num_experts, world, rank, 1, bal, heavy_mask, false)?;
                    (e0, en, 0, d_exp, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                }
                NemoChonkMoeLayout::Ep => {
                    // Two-Chord Circulant C_W(1, c) Buddy-Mirroring (`c = 3` at W>=8, `c = 2` at W=4..7,
                    // `0` at W=3): each expert has exact degree-2 (1 owner + 1 mirror, 0 extra VRAM!) while
                    // shrinking augmenting-path diameter to <= 2 across TP=4/6/8!
                    let e_tot = cfg.moe.num_experts;
                    let chord2 = if world >= 8 { 3 } else if world >= 4 { 2 } else { 0 };
                    let mut owner = vec![0u8; e_tot];
                    let mut mirror = vec![0xFFu8; e_tot];
                    let mut per_rank_primary: Vec<(usize, usize)> = Vec::with_capacity(world);
                    for r in 0..world {
                        let (r_e0, r_en) = split_aligned_balanced(e_tot, world, r, 1, bal, heavy_mask, false)?;
                        per_rank_primary.push((r_e0, r_en));
                        let mir1 = (r + world - 1) % world;
                        let mir2 = if chord2 > 0 { (r + world - chord2) % world } else { mir1 };
                        let split = if chord2 > 0 { r_en / 2 } else { r_en };
                        for g in r_e0..r_e0 + split {
                            owner[g] = r as u8;
                            mirror[g] = mir1 as u8;
                        }
                        for g in r_e0 + split..r_e0 + r_en {
                            owner[g] = r as u8;
                            mirror[g] = mir2 as u8;
                        }
                    }
                    let (my_e0, my_en) = per_rank_primary[rank];
                    let mut local_gids = Vec::with_capacity(my_en * 2 + 2);
                    let mut slot_tbl = vec![-1i16; e_tot];
                    for g in my_e0..my_e0 + my_en {
                        slot_tbl[g] = local_gids.len() as i16;
                        local_gids.push(g);
                    }
                    let b1 = (rank + 1) % world;
                    let (b1_e0, b1_en) = per_rank_primary[b1];
                    let b1_end = if chord2 > 0 { b1_e0 + b1_en / 2 } else { b1_e0 + b1_en };
                    for g in b1_e0..b1_end {
                        slot_tbl[g] = local_gids.len() as i16;
                        local_gids.push(g);
                    }
                    if chord2 > 0 {
                        let b2 = (rank + chord2) % world;
                        let (b2_e0, b2_en) = per_rank_primary[b2];
                        for g in b2_e0 + b2_en / 2..b2_e0 + b2_en {
                            if slot_tbl[g] < 0 {
                                slot_tbl[g] = local_gids.len() as i16;
                                local_gids.push(g);
                            }
                        }
                    }
                    (my_e0, local_gids.len(), 0, d_exp, local_gids, slot_tbl, owner, mirror)
                }
            };

        let s = Self {
            world,
            rank,
            moe_layout: effective_layout,
            v0,
            vn,
            gdp_h0,
            gdp_hn,
            dsa_h0,
            dsa_hn,
            dsa_h_spans,
            ff_i0,
            ff_ns,
            sh_i0,
            sh_ns,
            lat_i0,
            lat_ns,
            e_first,
            n_local_experts,
            moe_i0,
            moe_ns,
            d_lat,
            d_exp,
            ep_mirror,
            ep_local_gids,
            slot_of_e,
            owner_of_e,
            mirror_of_e,
        };
        for (&bidx, &w) in &cfg.moe.pruned_block_widths {
            s.expert_geom_for(w).map_err(|e| {
                anyhow::anyhow!(
                    "pruned block {bidx} width {w} incompatible with TP={world} ({}): {e}",
                    moe_layout.as_str()
                )
            })?;
        }
        Ok(s)
    }

    pub fn solo(cfg: &NemoChonkConfig) -> Result<Self> {
        Self::build(cfg, 1, 0, NemoChonkMoeLayout::InnerTp)
    }

    #[inline]
    pub fn expert_geom(&self) -> NemoChonkExpertGeom {
        NemoChonkExpertGeom {
            d_lat: self.d_lat,
            d_exp: self.d_exp,
            i0: self.moe_i0,
            ns: self.moe_ns,
        }
    }

    /// Per-layer routed-expert geometry supporting variable per-block `mxfp4_pruned_experts` widths.
    /// In `InnerTp`, splits `d_exp_layer` across ranks on 32-col boundaries; in `Ep`, keeps full `d_exp_layer`.
    pub fn expert_geom_for(&self, d_exp_layer: usize) -> Result<NemoChonkExpertGeom> {
        if d_exp_layer == self.d_exp {
            return Ok(self.expert_geom());
        }
        ensure!(
            d_exp_layer >= 32 && d_exp_layer % 32 == 0 && d_exp_layer <= self.d_exp,
            "invalid layer d_exp={d_exp_layer} (base d_exp={})",
            self.d_exp
        );
        let (bal, heavy_mask) = resolve_balance();
        let (i0, ns) = match self.moe_layout {
            NemoChonkMoeLayout::InnerTp => split_aligned_balanced(d_exp_layer, self.world, self.rank, 32, bal, heavy_mask, false)?,
            NemoChonkMoeLayout::Ep => (0, d_exp_layer),
            NemoChonkMoeLayout::Ep2d => split_aligned(d_exp_layer, 2, self.rank % 2, 32)?,
        };
        let g = NemoChonkExpertGeom {
            d_lat: self.d_lat,
            d_exp: d_exp_layer,
            i0,
            ns,
        };
        g.validate()?;
        Ok(g)
    }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.world > 1
    }

    #[inline]
    pub fn is_head(&self) -> bool {
        self.rank == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn nano_shards_cover_all_supported_tp_worlds() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        for &w in &SUPPORTED_WORLDS {
            for layout in [NemoChonkMoeLayout::InnerTp, NemoChonkMoeLayout::Ep] {
                let mut sum_v = 0;
                let mut sum_gdp = 0;
                let mut sum_dsa = 0;
                let mut sum_ff = 0;
                let mut sum_sh = 0;
                let mut sum_exp = 0;
                let mut sum_dexp = 0;
                for r in 0..w {
                    let s = NemoChonkShard::build(&cfg, w, r, layout).unwrap();
                    s.expert_geom().validate().unwrap();
                    sum_v += s.vn;
                    sum_gdp += s.gdp_hn;
                    sum_dsa += s.dsa_hn;
                    sum_ff += s.ff_ns;
                    sum_sh += s.sh_ns;
                    sum_exp += s.n_local_experts;
                    sum_dexp += s.moe_ns;
                }
                assert_eq!(sum_v, cfg.vocab_size);
                assert_eq!(sum_gdp, cfg.gdp.n_heads);
                assert_eq!(sum_dsa, cfg.n_heads);
                assert_eq!(sum_ff, cfg.hidden_dim);
                assert_eq!(sum_sh, cfg.moe.expert_hidden_dim);
                match layout {
                    NemoChonkMoeLayout::InnerTp => assert_eq!(sum_dexp, cfg.moe.expert_hidden_dim),
                    NemoChonkMoeLayout::Ep => assert_eq!(sum_exp, cfg.moe.num_experts),
                    NemoChonkMoeLayout::Ep2d => {
                        if w >= 4 && w % 2 == 0 {
                            assert_eq!(sum_exp, cfg.moe.num_experts * 2);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn circulant_ep_mirror_covers_tp3_4_6_8() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        for &w in &[3usize, 4, 6, 8] {
            let shards: Vec<_> = (0..w)
                .map(|r| NemoChonkShard::build_with_mirror(&cfg, w, r, NemoChonkMoeLayout::Ep, true).unwrap())
                .collect();
            for g in 0..cfg.moe.num_experts {
                let ow = shards[0].owner_of_e[g] as usize;
                let mi = shards[0].mirror_of_e[g] as usize;
                assert_ne!(ow, mi, "owner == mirror for g={g} world={w}");
                assert!(ow < w && mi < w);
                let mut owners_with_slot = 0usize;
                for r in 0..w {
                    let sl = shards[r].slot_of_e[g];
                    if r == ow || r == mi {
                        assert!(sl >= 0 && (sl as usize) < shards[r].n_local_experts);
                        assert_eq!(shards[r].ep_local_gids[sl as usize], g);
                        owners_with_slot += 1;
                    } else {
                        assert_eq!(sl, -1);
                    }
                }
                assert_eq!(owners_with_slot, 2, "each expert must live on exactly owner + buddy");
            }
        }
    }

    #[test]
    fn pruned_per_layer_widths_shard_across_all_supported_tp_worlds() {
        let dir = Path::new("/models/mistralai/NemoChonk-Flash-422B-A24B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        let mut cfg = NemoChonkConfig::from_dir(dir).unwrap();
        let pruned_spec: [(usize, usize); 16] = [
            (3, 2560), (4, 5248), (5, 6144), (7, 1920),
            (8, 5760), (9, 1792), (11, 4224), (12, 2304),
            (13, 3712), (15, 3328), (16, 3072), (17, 4224),
            (19, 6656), (20, 6656), (21, 6272), (23, 7040),
        ];
        for (bidx, w) in pruned_spec {
            cfg.moe.pruned_block_widths.insert(bidx, w);
        }
        assert!(cfg.has_pruned_moe());
        for &world in &SUPPORTED_WORLDS {
            for layout in [NemoChonkMoeLayout::InnerTp, NemoChonkMoeLayout::Ep] {
                let shards: Vec<_> = (0..world)
                    .map(|r| NemoChonkShard::build(&cfg, world, r, layout).unwrap())
                    .collect();
                for (bidx, w_expected) in pruned_spec {
                    assert_eq!(cfg.block_expert_hidden_dim(bidx), w_expected);
                    let mut sum_ns = 0usize;
                    let mut prev_end = 0usize;
                    for s in &shards {
                        let g = s.expert_geom_for(w_expected).unwrap();
                        g.validate().unwrap();
                        assert_eq!(g.d_exp, w_expected);
                        if layout == NemoChonkMoeLayout::InnerTp {
                            assert_eq!(g.i0, prev_end, "contiguous InnerTp slices");
                            prev_end = g.i0 + g.ns;
                            sum_ns += g.ns;
                        } else {
                            assert_eq!(g.i0, 0);
                            assert_eq!(g.ns, w_expected);
                        }
                    }
                    if layout == NemoChonkMoeLayout::InnerTp {
                        assert_eq!(sum_ns, w_expected, "InnerTp sum must equal pruned width {w_expected} at TP={world}");
                    }
                }
            }
        }
    }

    #[test]
    fn light_head_and_ep2d_cover_tp3_4_6_8() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        for &w in &[3usize, 4, 6, 8] {
            let shards_tp: Vec<_> = (0..w)
                .map(|r| NemoChonkShard::build(&cfg, w, r, NemoChonkMoeLayout::InnerTp).unwrap())
                .collect();
            if cfg.n_heads % w != 0 {
                let min_dsa = shards_tp.iter().map(|s| s.dsa_hn).min().unwrap();
                assert_eq!(shards_tp[0].dsa_hn, min_dsa, "rank 0 head must stay light at TP={w}");
            }
            if w >= 4 && w % 2 == 0 {
                let ep2d: Vec<_> = (0..w)
                    .map(|r| NemoChonkShard::build(&cfg, w, r, NemoChonkMoeLayout::Ep2d).unwrap())
                    .collect();
                for r in 0..w {
                    assert_eq!(ep2d[r].moe_ns, cfg.moe.expert_hidden_dim / 2);
                }
                assert_eq!(ep2d.iter().map(|s| s.n_local_experts).sum::<usize>(), cfg.moe.num_experts * 2);
            }
        }
    }
}
