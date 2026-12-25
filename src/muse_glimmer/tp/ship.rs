//! Per-rank shard shipping (`ShardFormat::MuseGlimmer`) for Velo-Fabric multi-node clusters.

use super::shard::{Rank, HEAD_DIM};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DEFAULT_DEAL: &str = "muse-glimmer-tp-v1";
const MAX_SEG_BYTES: u64 = 2 << 30;

pub fn applies(dir: &Path, world: usize) -> bool {
    matches!(world, 2 | 3 | 4 | 6 | 8) && MuseGlimmerConfig::is_muse_glimmer_dir(dir)
}

fn dtype_bytes(dt: &str) -> Result<usize> {
    Ok(match dt {
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        "F64" | "I64" | "U64" => 8,
        o => bail!("muse_glimmer ship: unsupported dtype {o}"),
    })
}

enum SliceAction {
    Skip,
    Whole,
    RowRange(usize, usize),
    ColRange2D(usize, usize),
}

fn col_range_for_dtype(dtype: &str, suffix: &str, c0: usize, c1: usize) -> SliceAction {
    if suffix == "weight_scale" {
        SliceAction::ColRange2D(c0 / 16, c1 / 16)
    } else if dtype == "U8" {
        SliceAction::ColRange2D(c0 / 2, c1 / 2)
    } else {
        SliceAction::ColRange2D(c0, c1)
    }
}

fn classify_slice(name: &str, dtype: &str, _shape: &[usize], r: &Rank) -> SliceAction {
    if name.starts_with("model.vision_") {
        return if r.rank == 0 { SliceAction::Whole } else { SliceAction::Skip };
    }
    if name == "lm_head.weight" || name == "lm_head.weight_scale" {
        return SliceAction::RowRange(r.v0, r.v0 + r.vn);
    }
    let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
        return SliceAction::Whole;
    };
    let Some((_ls, tail)) = rest.split_once('.') else {
        return SliceAction::Whole;
    };
    if tail.contains("layernorm") || tail.ends_with(".weight_scale_2") || tail.ends_with(".input_scale") {
        return SliceAction::Whole;
    }
    if let Some(at) = tail.strip_prefix("self_attn.") {
        if matches!(at, "q_proj.weight" | "q_proj.weight_scale" | "gate_proj.weight" | "gate_proj.weight_scale") {
            return SliceAction::RowRange(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
        }
        if matches!(at, "k_proj.weight" | "k_proj.weight_scale" | "v_proj.weight" | "v_proj.weight_scale") {
            return SliceAction::RowRange(r.kv0 * HEAD_DIM, (r.kv0 + r.nkv) * HEAD_DIM);
        }
        if let Some(suf) = at.strip_prefix("o_proj.") {
            if suf == "weight" || suf == "weight_scale" {
                return col_range_for_dtype(dtype, suf, r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
        }
        return SliceAction::Whole;
    }
    if let Some(mt) = tail.strip_prefix("mlp.") {
        if matches!(mt, "gate_proj.weight" | "gate_proj.weight_scale" | "up_proj.weight" | "up_proj.weight_scale") {
            return SliceAction::RowRange(r.d0, r.d1);
        }
        if let Some(suf) = mt.strip_prefix("down_proj.") {
            if suf == "weight" || suf == "weight_scale" {
                return col_range_for_dtype(dtype, suf, r.d0, r.d1);
            }
        }
    }
    SliceAction::Whole
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize, deal: &str) -> Result<RankPlan> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8) && rank < world, "muse ship: invalid rank {rank}/{world}");
    let cfg = MuseGlimmerConfig::load(dir)?;
    let r = Rank::new(rank, world, &cfg)?;

    let mut files: Vec<PlanFile> = Vec::new();
    let mut presliced: Vec<String> = Vec::new();

    for fname in [
        "config.json",
        "generation_config.json",
        "hf_quant_config.json",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "qat_quantization_spec.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            files.push(PlanFile { logical: fname.to_string(), src: PlanSrc::Whole(p) });
        }
    }

    let mut st_files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read_dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    st_files.sort();
    ensure!(!st_files.is_empty(), "muse_glimmer ship: no *.safetensors in {}", dir.display());

    let mut segments: Vec<Vec<Piece>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;
    for st_path in &st_files {
        let hdr = crate::exl3::shard_header(&st_path.to_string_lossy())?;
        let mut ents: Vec<(&String, &crate::exl3::HdrEntry)> = hdr.iter().collect();
        ents.sort_by_key(|(_, e)| e.offset);
        for (name, e) in ents {
            let eb = dtype_bytes(&e.dtype)? as u64;
            let piece = match classify_slice(name, &e.dtype, &e.shape, &r) {
                SliceAction::Skip => continue,
                SliceAction::Whole => Piece {
                    name: name.clone(),
                    dtype: e.dtype.clone(),
                    shape: e.shape.clone(),
                    src: st_path.clone(),
                    off: e.offset as u64,
                    len: e.n_bytes as u64,
                    rows: 1,
                    stride: 0,
                },
                SliceAction::RowRange(a, b) => {
                    ensure!(a <= b && b <= e.shape[0], "muse ship: {name} row [{a},{b}) > {}", e.shape[0]);
                    let tail: u64 = e.shape[1..].iter().map(|&d| d as u64).product::<u64>().max(1);
                    let rb = tail * eb;
                    let mut sh = e.shape.clone();
                    sh[0] = b - a;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: sh,
                        src: st_path.clone(),
                        off: e.offset as u64 + (a as u64) * rb,
                        len: ((b - a) as u64) * rb,
                        rows: 1,
                        stride: 0,
                    }
                }
                SliceAction::ColRange2D(c0, c1) => {
                    ensure!(e.shape.len() == 2 && c0 <= c1 && c1 <= e.shape[1], "muse ship: {name} col");
                    let rows = e.shape[0] as u64;
                    let stride = e.shape[1] as u64 * eb;
                    let local_rb = (c1 - c0) as u64 * eb;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: vec![e.shape[0], c1 - c0],
                        src: st_path.clone(),
                        off: e.offset as u64 + (c0 as u64) * eb,
                        len: rows * local_rb,
                        rows,
                        stride,
                    }
                }
            };
            if cur_bytes > 0 && cur_bytes + piece.len > MAX_SEG_BYTES {
                segments.push(Vec::new());
                cur_bytes = 0;
            }
            cur_bytes += piece.len;
            segments.last_mut().unwrap().push(piece);
        }
    }

    let mut weight_map = BTreeMap::<String, String>::new();
    let mut total_bytes = 0u64;
    for (idx, ps) in segments.into_iter().enumerate() {
        if ps.is_empty() { continue; }
        let logical = format!("seg/muse-r{rank}-{idx:03}.safetensors");
        for p in &ps {
            weight_map.insert(p.name.clone(), logical.clone());
            total_bytes += p.len;
        }
        files.push(PlanFile { logical, src: PlanSrc::Segment(ps) });
    }
    let idx_bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_bytes, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile { logical: "model.safetensors.index.json".into(), src: PlanSrc::Bytes(idx_bytes) });

    let deal_s = if deal.is_empty() { DEFAULT_DEAL } else { deal };
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::MuseGlimmer.name().into(),
        world,
        rank,
        deal: deal_s.into(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile { logical: SHARD_FILE.into(), src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?) });

    let mut seen = BTreeSet::new();
    for f in &files {
        ensure!(seen.insert(f.logical.clone()), "duplicate logical path {}", f.logical);
    }
    Ok(RankPlan {
        format: ShardFormat::MuseGlimmer,
        world,
        rank,
        deal: deal_s.into(),
        files,
        presliced,
    })
}
