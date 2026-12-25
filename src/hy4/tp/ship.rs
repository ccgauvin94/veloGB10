//! `hy4::tp::ship` — Per-rank safetensors + `TFP5` shard planner (`ShardFormat::Hy4`) for
//! `HYV4Flash` across `TP = 2, 3, 4, 6, 8` (`~20 GiB/rank` at TP3, zero-copy `Tfp5SliceGenSource`,
//! Vision Tower `vit.*` shipped ONLY to rank 0, External Engram read once on rank 0).

use super::shard::{Hy4Shard, MoeParallelMode};
use crate::hy4::config::{Hy4Config, LayerAttnKind, LayerMlpKind};
use crate::hy4::pack::{Hy4Pack, Hy4TensorMeta};
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_DEAL: &str = "tp_ep";
pub const SUPPORTED_WORLDS: &[usize] = &[2, 3, 4, 6, 8];

pub fn applies(dir: &Path, world: usize) -> bool {
    if !SUPPORTED_WORLDS.contains(&world) || !crate::hy4::config::is_hy4_dir(dir) {
        return false;
    }
    let Ok(cfg) = Hy4Config::from_dir(dir) else { return false };
    Hy4Shard::new(&cfg, world, 0).is_ok()
}

#[derive(Clone, Copy, Debug)]
enum Cut {
    Whole,
    Out(usize, usize),
    In(usize, usize),
    Dim0(usize, usize),
}

fn classify_tensor(name: &str, shard: &Hy4Shard, cfg: &Hy4Config, dfly_inter: Option<usize>) -> Option<(String, Cut)> {
    // ViT lives solely on rank 0
    if name.starts_with("vit.") {
        return if shard.rank == 0 { Some(("seg/vision.safetensors".into(), Cut::Whole)) } else { None };
    }
    if name == "model.embed_tokens.weight" {
        return Some(("seg/global.safetensors".into(), Cut::Dim0(shard.v0, shard.v1)));
    }
    if name.starts_with("lm_head.") {
        let cut = if name.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(shard.v0, shard.v1) };
        return Some(("seg/global.safetensors".into(), cut));
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((ls, sub)) = rest.split_once('.') {
            if let Ok(l) = ls.parse::<usize>() {
                if l < cfg.num_hidden_layers {
                    let seg = format!("seg/L{l:02}.safetensors");
                    let is_sparse = cfg.layer_attn[l] == LayerAttnKind::IndexedSparse;
                    let (h0, h1) = shard.layer_heads(is_sparse);

                    if sub.starts_with("mlp.shared_experts.gate_proj.") || sub.starts_with("mlp.shared_experts.up_proj.") {
                        let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(shard.shared_i0, shard.shared_i1) };
                        return Some((seg, cut));
                    }
                    if sub.starts_with("mlp.shared_experts.down_proj.") {
                        let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::In(shard.shared_i0, shard.shared_i1) };
                        return Some((seg, cut));
                    }
                    if cfg.layer_mlp[l] == LayerMlpKind::Dense {
                        if sub.starts_with("mlp.gate_proj.") || sub.starts_with("mlp.up_proj.") {
                            let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(shard.dense_i0, shard.dense_i1) };
                            return Some((seg, cut));
                        }
                        if sub.starts_with("mlp.down_proj.") {
                            let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::In(shard.dense_i0, shard.dense_i1) };
                            return Some((seg, cut));
                        }
                    }
                    if sub.starts_with("self_attn.q_b_proj.") || sub.starts_with("self_attn.linear_gate.") {
                        let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(h0 * 256, h1 * 256) };
                        return Some((seg, cut));
                    }
                    if sub.starts_with("self_attn.o_proj.") {
                        let cut = if sub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::In(h0 * 256, h1 * 256) };
                        return Some((seg, cut));
                    }
                    if sub == "self_attn.kv_b_proj.weight" {
                        let per = cfg.qk_nope_head_dim + cfg.v_head_dim;
                        return Some((seg, Cut::Dim0(h0 * per, h1 * per)));
                    }
                    if sub == "self_attn.learnable_sink_param" {
                        return Some((seg, Cut::Dim0(h0, h1)));
                    }
                    return Some((seg, Cut::Whole));
                }
            }
        }
    }
    if let Some(sub) = name.strip_prefix("model.dfly_layers.") {
        if let Some((ls, asub)) = sub.split_once('.') {
            if ls.parse::<usize>().is_ok() {
                let (h0, h1) = (shard.sparse_h0, shard.sparse_h1);
                if asub.starts_with("self_attn.q_b_proj.") || asub.starts_with("self_attn.linear_gate.") {
                    let cut = if asub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(h0 * 256, h1 * 256) };
                    return Some(("seg/dfly.safetensors".into(), cut));
                }
                if asub.starts_with("self_attn.o_proj.") {
                    let cut = if asub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::In(h0 * 256, h1 * 256) };
                    return Some(("seg/dfly.safetensors".into(), cut));
                }
                if asub == "self_attn.kv_b_proj.weight" {
                    let per = cfg.qk_nope_head_dim + cfg.v_head_dim;
                    return Some(("seg/dfly.safetensors".into(), Cut::Dim0(h0 * per, h1 * per)));
                }
                if asub == "self_attn.learnable_sink_param" {
                    return Some(("seg/dfly.safetensors".into(), Cut::Dim0(h0, h1)));
                }
                if asub.starts_with("mlp.gate_proj.") || asub.starts_with("mlp.up_proj.") {
                    let inter = dfly_inter.unwrap_or(cfg.moe_intermediate_size);
                    let (df_i0, df_i1) = super::shard::aligned128_band(inter, shard.world, shard.rank);
                    let cut = if asub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::Out(df_i0, df_i1) };
                    return Some(("seg/dfly.safetensors".into(), cut));
                }
                if asub.starts_with("mlp.down_proj.") {
                    let inter = dfly_inter.unwrap_or(cfg.moe_intermediate_size);
                    let (df_i0, df_i1) = super::shard::aligned128_band(inter, shard.world, shard.rank);
                    let cut = if asub.ends_with(".weight_scale_2") { Cut::Whole } else { Cut::In(df_i0, df_i1) };
                    return Some(("seg/dfly.safetensors".into(), cut));
                }
            }
        }
        return Some(("seg/dfly.safetensors".into(), Cut::Whole));
    }
    Some(("seg/global.safetensors".into(), Cut::Whole))
}

fn dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("hy4 ship: unsupported dtype {other}"),
    }
}

fn make_piece(dir: &Path, name: &str, t: &Hy4TensorMeta, cut: Cut) -> Result<Piece> {
    let whole = || Piece {
        name: name.to_string(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        src: dir.join(&t.shard),
        off: t.data_offset,
        len: t.data_len,
        rows: 1,
        stride: 0,
    };
    match cut {
        Cut::Whole => Ok(whole()),
        Cut::Dim0(d0, d1) => {
            ensure!(!t.shape.is_empty() && d1 <= t.shape[0], "{name}: Dim0 {d0}..{d1} > {:?}", t.shape);
            let eb = dtype_bytes(&t.dtype)? as u64;
            let tail: usize = t.shape[1..].iter().product();
            let row_b = (tail.max(1) as u64) * eb;
            let mut ns = t.shape.clone();
            ns[0] = d1 - d0;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: ns,
                src: dir.join(&t.shard),
                off: t.data_offset + (d0 as u64) * row_b,
                len: ((d1 - d0) as u64) * row_b,
                rows: 1,
                stride: 0,
            })
        }
        Cut::Out(n0, n1) => {
            if t.shape.len() == 2 && (name.ends_with(".weight") || name.ends_with(".weight_scale")) {
                make_piece(dir, name, t, Cut::Dim0(n0, n1))
            } else {
                Ok(whole())
            }
        }
        Cut::In(k0, k1) => {
            if t.shape.len() == 2 && name.ends_with(".weight") {
                let (nr, cols_full) = (t.shape[0], t.shape[1]);
                let (c0, c1) = if t.dtype == "U8" {
                    ensure!(k0 % 2 == 0 && k1 % 2 == 0);
                    (k0 / 2, k1 / 2)
                } else {
                    (k0, k1)
                };
                ensure!(c1 <= cols_full);
                let eb = dtype_bytes(&t.dtype)? as u64;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![nr, c1 - c0],
                    src: dir.join(&t.shard),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (nr as u64) * ((c1 - c0) as u64) * eb,
                    rows: nr as u64,
                    stride: (cols_full as u64) * eb,
                })
            } else if t.shape.len() == 2 && name.ends_with(".weight_scale") {
                let (nr, cols_full) = (t.shape[0], t.shape[1]);
                ensure!(k0 % 16 == 0 && k1 % 16 == 0);
                let (c0, c1) = (k0 / 16, k1 / 16);
                let eb = dtype_bytes(&t.dtype)? as u64;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![nr, c1 - c0],
                    src: dir.join(&t.shard),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (nr as u64) * ((c1 - c0) as u64) * eb,
                    rows: nr as u64,
                    stride: (cols_full as u64) * eb,
                })
            } else {
                Ok(whole())
            }
        }
    }
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    if !SUPPORTED_WORLDS.contains(&world) || rank >= world {
        bail!("hy4 ship: invalid rank {rank}/{world}");
    }
    let pack = Hy4Pack::open(dir)?;
    let shard = Hy4Shard::new(&pack.cfg, world, rank)?;
    let dfly_inter = if pack.cfg.dfly.is_some() && pack.has("model.dfly_layers.0.mlp.gate_proj.weight") {
        Some(match pack.linear_storage("model.dfly_layers.0.mlp.gate_proj")? {
            crate::hy4::pack::Hy4LinearStorage::Bf16 { out_features, .. }
            | crate::hy4::pack::Hy4LinearStorage::Nvfp4 { out_features, .. } => out_features,
        })
    } else {
        None
    };

    let mut by_seg: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();
    let mut names: Vec<&String> = pack.tensors.keys().collect();
    names.sort();

    for name in names {
        let t = &pack.tensors[name];
        let Some((seg, cut)) = classify_tensor(name, &shard, &pack.cfg, dfly_inter) else {
            continue;
        };
        let pc = make_piece(dir, name, t, cut)?;
        if !matches!(cut, Cut::Whole) && pc.shape != t.shape {
            presliced.push(name.clone());
        }
        weight_map.insert(name.clone(), seg.clone());
        by_seg.entry(seg).or_default().push(pc);
    }

    let mut files: Vec<PlanFile> = by_seg
        .into_iter()
        .map(|(logical, ps)| PlanFile { logical, src: PlanSrc::Segment(ps) })
        .collect();
    let total_size: u64 = files.iter().map(RankPlan::file_size).sum::<Result<u64>>()?;
    let index = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_size, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile { logical: "model.safetensors.index.json".into(), src: PlanSrc::Bytes(index) });

    for f in crate::cluster::PACK_READ_FILES {
        if *f != *"model.safetensors.index.json" && dir.join(f).is_file() {
            files.push(PlanFile { logical: (*f).to_string(), src: PlanSrc::Whole(dir.join(f)) });
        }
    }
    for extra in ["processor_config.json", "quant_manifest.json", "pw_v5_tables.bin", "rtaq_allocation.json", "expert_routing_profile.json"] {
        if dir.join(extra).is_file() && !files.iter().any(|pf| pf.logical == extra) {
            files.push(PlanFile { logical: extra.into(), src: PlanSrc::Whole(dir.join(extra)) });
        }
    }

    for l in 0..pack.cfg.num_hidden_layers {
        if pack.cfg.layer_mlp[l] != LayerMlpKind::LatentMoe {
            continue;
        }
        let src_path = crate::kimi31::tfq5::tfq5_layer_path(dir, l);
        ensure!(src_path.is_file(), "hy4 ship: missing {}", src_path.display());
        let gen = match shard.moe {
            MoeParallelMode::TpSlice { i0, i1 } => crate::kimi31::tfq5::Tfp5SliceGenSource::build_tp(
                &src_path,
                pack.cfg.n_routed_experts,
                i0,
                i1,
                pack.cfg.moe_hidden_size,
                pack.cfg.moe_intermediate_size,
            )?,
            MoeParallelMode::EpRange { e0, e1 } => crate::kimi31::tfq5::Tfp5SliceGenSource::build(&src_path, e0, e1)?,
        };
        files.push(PlanFile { logical: format!("moe_L{l:02}.tffp5"), src: PlanSrc::Generated(std::sync::Arc::new(gen)) });
    }

    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Hy4.name().into(),
        world,
        rank,
        deal: DEFAULT_DEAL.into(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile { logical: SHARD_FILE.into(), src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?) });
    files.sort_by(|a, b| a.logical.cmp(&b.logical));

    Ok(RankPlan { format: ShardFormat::Hy4, world, rank, deal: DEFAULT_DEAL.into(), files, presliced })
}
