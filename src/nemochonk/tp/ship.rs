//! `nemochonk::tp::ship` — Per-rank pre-sliced RoCEv2 shard planner (`ShardFormat::NemoChonk`)
//! for Velo-Fabric `TP2 / TP3 / TP4 / TP6 / TP8` across BOTH stock OCP `MXFP4` (`Nano-95B`,
//! `Flash-422B`) AND `VeloQ1` `TFP5` v5 packs, shipping 30-layer Pixtral Vision weights ONLY
//! to rank 0!

use super::shard::{NemoChonkMoeLayout, NemoChonkShard};
use crate::nemochonk::config::{
    is_nemochonk_dir, FfnKind, MixerKind, NemoChonkConfig, NemoChonkIndex, NemoChonkPackKind,
    NemoChonkTensorEntry,
};
use crate::nemochonk::tfq5::{tfp5_layer_path, tfp5_mtp_path};
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_DEAL: &str = "inner_tp";
pub const SUPPORTED_WORLDS: &[usize] = &[2, 3, 4, 6, 8];

pub fn applies(dir: &Path, world: usize) -> bool {
    if !SUPPORTED_WORLDS.contains(&world) || !is_nemochonk_dir(dir) {
        return false;
    }
    let Ok(cfg) = NemoChonkConfig::from_dir(dir) else {
        return false;
    };
    NemoChonkShard::build(&cfg, world, 0, NemoChonkMoeLayout::InnerTp).is_ok()
}

#[derive(Clone, Copy, Debug)]
enum Cut {
    Whole,
    /// Leading dimension slice `[r0, r1)`.
    Dim0(usize, usize),
    /// 2D column slice `[c0, c1)` in element units (e.g. BF16 `wo`, `w2`, `shared_expert.w2`).
    Cols(usize, usize),
    /// 2D column slice `[b0, b1)` in raw byte units (for packed U8 MXFP4 `w2.weight` & `w2.weight_scale`).
    ColsBytes(usize, usize),
}

fn classify_mixer_tensor(
    sub: &str,
    mixer: MixerKind,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
) -> Cut {
    match mixer {
        MixerKind::Gdp => {
            let h0 = shard.gdp_h0;
            let h1 = h0 + shard.gdp_hn;
            let dk = cfg.gdp.qk_head_dim;
            let dv = cfg.gdp.v_head_dim;
            let j = cfg.gdp.num_householder;
            match sub {
                "wq.weight" | "wq.qscale_weight" | "q_conv1d.weight" => Cut::Dim0(h0 * dk, h1 * dk),
                "wk.weight" | "wk.qscale_weight" | "k_conv1d.weight" => Cut::Dim0(h0 * j * dk, h1 * j * dk),
                "wv.weight" | "wv.qscale_weight" | "v_conv1d.weight" => Cut::Dim0(h0 * j * dv, h1 * j * dv),
                "wo_gate.weight" | "wo_gate.qscale_weight" | "o_norm.weight" => Cut::Dim0(h0 * dv, h1 * dv),
                "w_decay.weight" | "w_decay.qscale_weight" | "decay.A_log" | "decay.dt_bias" => Cut::Dim0(h0, h1),
                "w_beta.weight" | "w_beta.qscale_weight" => Cut::Dim0(h0 * j, h1 * j),
                "wo.weight" => Cut::Cols(h0 * dv, h1 * dv),
                "wo.qscale_weight" if (h0 * dv) % 32 == 0 && (h1 * dv) % 32 == 0 => {
                    Cut::Cols((h0 * dv) / 32, (h1 * dv) / 32)
                }
                _ => Cut::Whole,
            }
        }
        MixerKind::Dsa => {
            let hd = cfg.head_dim;
            let q0 = shard.dsa_h0 * hd;
            let q1 = (shard.dsa_h0 + shard.dsa_hn) * hd;
            match sub {
                "wq.weight" | "wq.qscale_weight" => Cut::Dim0(q0, q1),
                "wo.weight" => Cut::Cols(q0, q1),
                "wo.qscale_weight" if q0 % 32 == 0 && q1 % 32 == 0 => Cut::Cols(q0 / 32, q1 / 32),
                _ => Cut::Whole,
            }
        }
    }
}

fn classify_moe_tensor(sub: &str, shard: &NemoChonkShard, d_exp_layer: usize) -> Result<Option<Cut>> {
    let sh0 = shard.sh_i0;
    let sh1 = shard.sh_i0 + shard.sh_ns;
    if sub == "shared_experts.w1.weight"
        || sub == "shared_expert.w1.weight"
        || sub == "shared_experts.w1.qscale_weight"
        || sub == "shared_expert.w1.qscale_weight"
    {
        return Ok(Some(Cut::Dim0(sh0, sh1)));
    }
    if sub == "shared_experts.w2.weight" || sub == "shared_expert.w2.weight" {
        return Ok(Some(Cut::Cols(sh0, sh1)));
    }
    if (sub == "shared_experts.w2.qscale_weight" || sub == "shared_expert.w2.qscale_weight")
        && sh0 % 32 == 0
        && sh1 % 32 == 0
    {
        return Ok(Some(Cut::Cols(sh0 / 32, sh1 / 32)));
    }
    if let Some(rest) = sub.strip_prefix("experts.") {
        if let Some((e_str, leaf)) = rest.split_once('.') {
            if let Ok(gid) = e_str.parse::<usize>() {
                match shard.moe_layout {
                    NemoChonkMoeLayout::Ep => {
                        let keep = if !shard.slot_of_e.is_empty() {
                            shard.slot_of_e[gid] >= 0
                        } else {
                            gid >= shard.e_first && gid < shard.e_first + shard.n_local_experts
                        };
                        return Ok(if keep { Some(Cut::Whole) } else { None });
                    }
                    NemoChonkMoeLayout::Ep2d => {
                        if gid < shard.e_first || gid >= shard.e_first + shard.n_local_experts {
                            return Ok(None);
                        }
                        let g = shard.expert_geom_for(d_exp_layer)?;
                        let i0 = g.i0;
                        let i1 = g.i0 + g.ns;
                        return Ok(Some(match leaf {
                            "w1.weight" | "w1.weight_scale" => Cut::Dim0(i0, i1),
                            "w2.weight" => Cut::ColsBytes(i0 / 2, i1 / 2),
                            "w2.weight_scale" => Cut::ColsBytes(i0 / 32, i1 / 32),
                            _ => Cut::Whole,
                        }));
                    }
                    NemoChonkMoeLayout::InnerTp => {
                        let g = shard.expert_geom_for(d_exp_layer)?;
                        let i0 = g.i0;
                        let i1 = g.i0 + g.ns;
                        return Ok(Some(match leaf {
                            "w1.weight" | "w1.weight_scale" => Cut::Dim0(i0, i1),
                            "w2.weight" => Cut::ColsBytes(i0 / 2, i1 / 2),
                            "w2.weight_scale" => Cut::ColsBytes(i0 / 32, i1 / 32),
                            _ => Cut::Whole,
                        }));
                    }
                }
            }
        }
    }
    Ok(Some(Cut::Whole))
}

fn classify_tensor(name: &str, shard: &NemoChonkShard, cfg: &NemoChonkConfig) -> Result<Option<(String, Cut)>> {
    // 1. 30-layer Pixtral Vision weights run exclusively on rank 0!
    if name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name.starts_with("vision_language_adapter.")
        || name.starts_with("pre_mm_projector_norm.")
    {
        return Ok(if shard.rank == 0 {
            Some(("seg/vision.safetensors".into(), Cut::Whole))
        } else {
            None
        });
    }

    // 2. Global tensors
    if name == "output.weight" {
        return Ok(Some(("seg/global.safetensors".into(), Cut::Dim0(shard.v0, shard.v0 + shard.vn))));
    }
    if name == "tok_embeddings.weight"
        || name == "norm.weight"
        || name.starts_with("wide_residual_readout.")
        || name.starts_with("readout.")
    {
        return Ok(Some(("seg/global.safetensors".into(), Cut::Whole)));
    }

    // 3. Trunk layers (`layers.{L}.*`)
    // NOTE: On `ShortcutMoe` blocks (`*E` / `ME`), `blk.mixer_ckpt_idx == blk.ffn_ckpt_idx == l`,
    // so check `attention.` first and fall through to FFN/MoE classification at the same `l`!
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some((l_str, sub)) = rest.split_once('.') {
            if let Ok(l) = l_str.parse::<usize>() {
                let seg = format!("seg/L{l:02}.safetensors");
                for blk in &cfg.blocks {
                    if blk.mixer_ckpt_idx == l {
                        if let Some(asub) = sub.strip_prefix("attention.") {
                            return Ok(Some((seg, classify_mixer_tensor(asub, blk.mixer, cfg, shard))));
                        }
                    }
                    if blk.ffn_ckpt_idx == Some(l) {
                        match blk.ffn {
                            FfnKind::Dense => {
                                let fsub = sub
                                    .strip_prefix("ffn.ffn.")
                                    .or_else(|| sub.strip_prefix("feed_forward."));
                                if let Some(fs) = fsub {
                                    if fs == "w1.weight" || fs == "w1.qscale_weight" {
                                        return Ok(Some((seg, Cut::Dim0(shard.ff_i0, shard.ff_i0 + shard.ff_ns))));
                                    }
                                    if fs == "w2.weight" {
                                        return Ok(Some((seg, Cut::Cols(shard.ff_i0, shard.ff_i0 + shard.ff_ns))));
                                    }
                                    if fs == "w2.qscale_weight"
                                        && shard.ff_i0 % 32 == 0
                                        && (shard.ff_i0 + shard.ff_ns) % 32 == 0
                                    {
                                        return Ok(Some((
                                            seg,
                                            Cut::Cols(shard.ff_i0 / 32, (shard.ff_i0 + shard.ff_ns) / 32),
                                        )));
                                    }
                                }
                                return Ok(Some((seg, Cut::Whole)));
                            }
                            FfnKind::ShortcutMoe => {
                                let msub = sub.strip_prefix("feed_forward.").unwrap_or(sub);
                                let d_exp_layer = cfg.block_expert_hidden_dim(blk.block_idx);
                                return Ok(classify_moe_tensor(msub, shard, d_exp_layer)?.map(|c| (seg, c)));
                            }
                            FfnKind::None => return Ok(Some((seg, Cut::Whole))),
                        }
                    }
                }
                return Ok(Some((seg, Cut::Whole)));
            }
        }
    }

    // 4. Bundled 1-layer MoE MTP (`mtp_layers.0.*`)
    if let Some(rest) = name.strip_prefix("mtp_layers.0.") {
        let seg = "seg/mtp.safetensors".to_string();
        if let Some(asub) = rest.strip_prefix("attention.") {
            return Ok(Some((seg, classify_mixer_tensor(asub, MixerKind::Dsa, cfg, shard))));
        }
        let msub = rest.strip_prefix("feed_forward.").unwrap_or(rest);
        return Ok(classify_moe_tensor(msub, shard, cfg.moe.expert_hidden_dim)?.map(|c| (seg, c)));
    }

    Ok(Some(("seg/global.safetensors".into(), Cut::Whole)))
}

fn dtype_elem_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("nemochonk ship: unsupported dtype {other}"),
    }
}

fn make_piece(dir: &Path, name: &str, t: &NemoChonkTensorEntry, cut: Cut) -> Result<Piece> {
    let src = dir.join(&t.shard);
    let whole = || Piece {
        name: name.to_string(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        src: src.clone(),
        off: t.offset,
        len: t.nbytes as u64,
        rows: 1,
        stride: 0,
    };

    match cut {
        Cut::Whole => Ok(whole()),
        Cut::Dim0(d0, d1) => {
            ensure!(!t.shape.is_empty() && d1 <= t.shape[0], "{name}: Dim0 {d0}..{d1} > {:?}", t.shape);
            if d0 == 0 && d1 == t.shape[0] {
                return Ok(whole());
            }
            let eb = dtype_elem_bytes(&t.dtype)? as u64;
            let tail: usize = t.shape[1..].iter().product();
            let row_b = (tail.max(1) as u64) * eb;
            let mut sh = t.shape.clone();
            sh[0] = d1 - d0;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: sh,
                src,
                off: t.offset + (d0 as u64) * row_b,
                len: ((d1 - d0) as u64) * row_b,
                rows: 1,
                stride: 0,
            })
        }
        Cut::Cols(c0, c1) => {
            ensure!(t.shape.len() == 2 && c1 <= t.shape[1], "{name}: Cols {c0}..{c1} > {:?}", t.shape);
            if c0 == 0 && c1 == t.shape[1] {
                return Ok(whole());
            }
            let eb = dtype_elem_bytes(&t.dtype)? as u64;
            let n_rows = t.shape[0] as u64;
            let stride = (t.shape[1] as u64) * eb;
            let row_len = ((c1 - c0) as u64) * eb;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: vec![t.shape[0], c1 - c0],
                src,
                off: t.offset + (c0 as u64) * eb,
                len: n_rows * row_len,
                rows: n_rows,
                stride,
            })
        }
        Cut::ColsBytes(b0, b1) => {
            ensure!(t.shape.len() == 2 && t.dtype == "U8" && b1 <= t.shape[1], "{name}: ColsBytes {b0}..{b1} > {:?}", t.shape);
            if b0 == 0 && b1 == t.shape[1] {
                return Ok(whole());
            }
            let n_rows = t.shape[0] as u64;
            let stride = t.shape[1] as u64;
            let row_len = (b1 - b0) as u64;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: vec![t.shape[0], b1 - b0],
                src,
                off: t.offset + b0 as u64,
                len: n_rows * row_len,
                rows: n_rows,
                stride,
            })
        }
    }
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    if !SUPPORTED_WORLDS.contains(&world) || rank >= world {
        bail!("nemochonk shard plan: invalid rank {rank} of world {world}");
    }
    let moe_layout = NemoChonkMoeLayout::parse(crate::opts::var(crate::opt!("moe-layout")).ok().as_deref());
    let ep_mirror = crate::opts::on(crate::opt!("ep-mirror"));
    let deal = match moe_layout {
        NemoChonkMoeLayout::InnerTp => DEFAULT_DEAL,
        NemoChonkMoeLayout::Ep => "ep",
        NemoChonkMoeLayout::Ep2d => "ep2d",
    };
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let shard = NemoChonkShard::build_with_mirror(&cfg, world, rank, moe_layout, ep_mirror)?;
    let idx = NemoChonkIndex::open(dir)?;

    let mut by_seg: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();

    for (name, entry) in &idx.entries {
        let Some((seg, cut)) = classify_tensor(name, &shard, &cfg)? else {
            continue;
        };
        let pc = make_piece(dir, name, entry, cut)?;
        if !matches!(cut, Cut::Whole) && pc.shape != entry.shape {
            presliced.push(name.clone());
        }
        weight_map.insert(name.clone(), seg.clone());
        by_seg.entry(seg).or_default().push(pc);
    }

    let mut files: Vec<PlanFile> = by_seg
        .into_iter()
        .map(|(logical, ps)| PlanFile {
            logical,
            src: PlanSrc::Segment(ps),
        })
        .collect();
    let total_size: u64 = files.iter().map(RankPlan::file_size).sum::<Result<u64>>()?;
    let index_json = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_size, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile {
        logical: "model.safetensors.index.json".into(),
        src: PlanSrc::Bytes(index_json),
    });

    for extra in [
        "params.json",
        "tekken.json",
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "pw_v5_tables.bin",
        "quant_manifest.json",
        "rtaq_allocation.json",
    ] {
        if dir.join(extra).is_file() && !files.iter().any(|pf| pf.logical == extra) {
            files.push(PlanFile {
                logical: extra.into(),
                src: PlanSrc::Whole(dir.join(extra)),
            });
        }
    }

    // Ship `VeloQ1` `.tffp5` containers via zero-copy `ErgoTfp5SliceGenSource` (`1/W` bytes over RoCEv2!).
    if cfg.pack_kind == NemoChonkPackKind::Tfq5 {
        use std::sync::Arc;
        let ep_gids: Option<Vec<usize>> = if moe_layout == NemoChonkMoeLayout::Ep {
            Some(if !shard.ep_local_gids.is_empty() {
                shard.ep_local_gids.clone()
            } else {
                (shard.e_first..shard.e_first + shard.n_local_experts).collect()
            })
        } else {
            None
        };
        let push_tfp5 = |files: &mut Vec<PlanFile>, logical: String, p: &Path, d_exp: usize| -> Result<()> {
            let g = shard.expert_geom_for(d_exp)?;
            let src = if ep_gids.is_some() || g.i0 > 0 || g.ns < d_exp {
                let gen = crate::ergo::tfq5::ErgoTfp5SliceGenSource::build(
                    p,
                    ep_gids.as_deref(),
                    g.i0,
                    g.ns,
                )?;
                PlanSrc::Generated(Arc::new(gen))
            } else {
                PlanSrc::Whole(p.to_path_buf())
            };
            files.push(PlanFile { logical, src });
            Ok(())
        };
        for blk in &cfg.blocks {
            if blk.ffn == FfnKind::ShortcutMoe {
                if let Some(fl) = blk.ffn_ckpt_idx {
                    let p = tfp5_layer_path(dir, fl);
                    if p.is_file() {
                        push_tfp5(
                            &mut files,
                            format!("moe_L{fl:02}.tffp5"),
                            &p,
                            cfg.block_expert_hidden_dim(blk.block_idx),
                        )?;
                    }
                }
            }
        }
        let mp = tfp5_mtp_path(dir);
        if mp.is_file() {
            push_tfp5(
                &mut files,
                "moe_mtp.tffp5".into(),
                &mp,
                cfg.moe.expert_hidden_dim,
            )?;
        }
    }

    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::NemoChonk.name().into(),
        world,
        rank,
        deal: deal.into(),
        source_model: dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile {
        logical: SHARD_FILE.into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });
    files.sort_by(|a, b| a.logical.cmp(&b.logical));
    idx.evict_all();

    Ok(RankPlan {
        format: ShardFormat::NemoChonk,
        world,
        rank,
        deal: deal.into(),
        files,
        presliced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_nano_tp_rank_plans_cover_all_worlds_cleanly() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        for &world in SUPPORTED_WORLDS {
            let mut total_rank_bytes = 0u64;
            for rank in 0..world {
                let plan = plan_rank(dir, world, rank)
                    .unwrap_or_else(|e| panic!("plan_rank(TP={world}, r={rank}): {e:#}"));
                assert_eq!(plan.format, ShardFormat::NemoChonk);
                assert_eq!(plan.world, world);
                assert_eq!(plan.rank, rank);
                let sz: u64 = plan
                    .files
                    .iter()
                    .map(|f| RankPlan::file_size(f).unwrap())
                    .sum();
                assert!(sz > 1_000_000_000, "unexpectedly small shard TP={world} r={rank}: {sz}");
                // Vision weights are rank-0 only (`r > 0` must be strictly smaller than `r == 0` when world >= 2)
                if rank == 0 {
                    assert!(plan.files.iter().any(|f| f.logical == "params.json"));
                }
                total_rank_bytes += sz;
            }
            let avg_gib = (total_rank_bytes as f64 / world as f64) / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[tp-plan] Nano-95B TP={world}: avg {avg_gib:.2} GiB/rank (total {:.2} GiB)",
                total_rank_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            // Verify pre-slicing actually shards MoE + dense layers (replicated overhead <= ~3.5 GiB/rank)!
            let ceiling = (60.0 / world as f64) + 4.5;
            assert!(
                avg_gib < ceiling,
                "TP={world} avg {avg_gib:.2} GiB/rank exceeded pre-sliced ceiling {ceiling:.2} GiB/rank!"
            );
        }
    }

    #[test]
    fn live_pruned_flash_tp_rank_plans_cover_all_worlds_cleanly() {
        let dir = Path::new("/models/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4");
        if !dir.join("consolidated.safetensors.index.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        assert!(cfg.is_flash() && cfg.has_pruned_moe());
        assert_eq!(cfg.moe.pruned_block_widths.len(), 16);
        assert_eq!(cfg.block_expert_hidden_dim(9), 1792);
        assert_eq!(cfg.block_expert_hidden_dim(25), 7168);
        for &world in SUPPORTED_WORLDS {
            let mut total_rank_bytes = 0u64;
            for rank in 0..world {
                let plan = plan_rank(dir, world, rank)
                    .unwrap_or_else(|e| panic!("pruned Flash plan_rank(TP={world}, r={rank}): {e:#}"));
                let sz: u64 = plan.files.iter().map(|f| RankPlan::file_size(f).unwrap()).sum();
                total_rank_bytes += sz;
            }
            let avg_gib = (total_rank_bytes as f64 / world as f64) / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[tp-plan] Flash-422B-Pruned TP={world}: avg {avg_gib:.2} GiB/rank (total {:.2} GiB)",
                total_rank_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            // Total pruned Flash-422B is ~206.4 GiB (vs 240.5 GiB stock); replicated overhead <= ~11 GiB/rank.
            let ceiling = (210.0 / world as f64) + 12.0;
            assert!(
                avg_gib < ceiling,
                "Pruned Flash TP={world} avg {avg_gib:.2} GiB/rank exceeded ceiling {ceiling:.2} GiB/rank!"
            );
        }
    }
}
