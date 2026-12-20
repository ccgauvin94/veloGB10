//! `mistral5::tp::ship` — Per-rank shard planner (`ShardFormat::Mistral5`) for Mistral 5 Nano TP=2.
//!
//! The Mistral consolidated checkpoint is `params.json` + `consolidated.safetensors.index.json` +
//! 4 `consolidated-0000N-of-00004.safetensors` shards + `tekken.json` (~63.3 GB total):
//!
//! * routed experts (`layers.N.experts.M.*`): 47.92 GB (NVFP4/MXFP4 packed U8 + scales),
//! * attention + dense/shared FFN + norms/connections: ~13.4 GB,
//! * MTP (`mtp_*`, `mtp_layers.0.*`): 1.88 GB,
//! * Pixtral vision tower (`vision_encoder.*`, `vision_language_adapter.*`, `patch_merger.*`,
//!   `pre_mm_projector_norm.*`): 3.34 GB — **head-only**: the TP2 head (rank 0) loads the full
//!   tower directly from the source pack (`mistral5::weights::load_weights` reads it when
//!   `rank == 0` / TP1), encodes images, and broadcasts the projected BF16 image embeddings to
//!   the node via a lockstep all-reduce. The node's shard **keeps excluding** every vision
//!   tensor (`is_vision`), so existing `~/.cache/gb10_tp` node caches remain valid and need no
//!   invalidation/re-ship for vision support.
//!
//! # Two layouts
//!
//! 1. **Safe layout**: every tensor the loader reads, with its ORIGINAL full shape/bytes, excluding
//!    only the head-only vision tower. This is byte-for-byte loadable by `PackReader` (which opens
//!    `consolidated.safetensors.index.json`, reads the referenced shard headers, and reads tensors
//!    by name). It removes the 3.34 GB vision tower from the node's shard dir (~59.94 GB instead of
//!    63.28 GB). Kept as the fallback when `LOADER_READS_PRESLICED` is false / for older shards.
//!
//! 2. **Pre-sliced layout (default)**: splits the TP-shardable tensors exactly as
//!    `mistral5::weights` TP=2 gathers/slices them, shrinking each rank's shard from ~59.94 GB to
//!    ~33–35 GB (the two large matrices whose full-row NVFP4 global scale `weight_scale_2` is computed
//!    from the full row — GDP `attention.wo.weight` and `shared_experts.w2.weight` — stay whole and
//!    are sliced on the host, matching the TP1/full-row numeric result).
//!
//! ## Loader contract
//!
//! `gb10_shard.json` carries `format: "mistral5"` and `presliced: [tensor names whose shape/bytes
//! differ from the original pack]`. `PackReader::open` reads it (`crate::shard_plan::
//! read_shard_info`), records the per-tensor pre-sliced set, and `load_weights` validates
//! rank/world with `check_shard_dir`. When a tensor name is pre-sliced, the loaders skip the
//! host-side slice/concat step and consume the file's local shape directly:
//!   * `load_gdp`: `wq/wk/wv/wo_gate/w_decay/w_beta/q/k/v_conv1d/decay.A_log/decay.dt_bias/o_norm`
//!     raw directly; `attention.wo.weight` stays whole and is sliced on the host (full-row `s2`);
//!   * `load_dsa`: `wq` / `wq.qscale_weight` / `wo` / `wo.qscale_weight` raw directly (wk/wv and
//!     all indexer tensors remain whole);
//!   * dense FFN: `w1` / `w1.qscale_weight` / `w2` / `w2.qscale_weight` raw directly;
//!   * shared experts: `w1` / `w1.qscale_weight` / `w2.qscale_weight` raw directly;
//!     `shared_experts.w2.weight` stays whole and is sliced on the host (full-row `s2`);
//!   * `load_experts`: per expert, `w1.weight` / `w1.weight_scale` / `w2.weight` /
//!     `w2.weight_scale` raw directly (all 512 experts still present, each holding only this rank's
//!     inner-channel slice; `weight_scale_2`, if present in NVFP4 packs, stays whole/per-expert).
//! MTP (`mtp_*`, `mtp_layers.0.*`) is loaded with `TpGeom::solo()` and stays replicated whole.

use crate::mistral5::config::{
    ExpertFmt, Mistral5Config, BLOCK_SPECS, DSA_HEAD_DIM, GDP_HOUSEHOLDER, GDP_QK_HEAD_DIM,
    GDP_V_HEAD_DIM, VOCAB,
};
use crate::mistral5::tp::shard::TpGeom;
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Deal name recorded in `RankPlan` / `gb10_shard.json`.
pub const DEAL: &str = "tp";

/// True once `mistral5::weights::load_weights`/`PackReader` understands pre-sliced shard files
/// (see the module docs for the exact hook). Flip to `true` after applying that loader change.
pub const LOADER_READS_PRESLICED: bool = true;

/// Vision-tower tensors are head-only: loaded by TP1 / TP2 rank 0 from the full source pack,
/// never shipped to the TP2 node (its loader skips the tower when `geom.rank != 0`).
pub fn is_vision(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name.starts_with("vision_language_adapter.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
}

fn read_index(dir: &Path) -> Result<(BTreeMap<String, String>, Vec<String>)> {
    let path = dir.join("consolidated.safetensors.index.json");
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("mistral5 shard plan: read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("mistral5 shard plan: parse {}", path.display()))?;
    let wm = v
        .get("weight_map")
        .and_then(|x| x.as_object())
        .with_context(|| format!("mistral5 shard plan: {} has no weight_map", path.display()))?;
    let mut map = BTreeMap::new();
    let mut files = BTreeSet::new();
    for (k, val) in wm {
        let f = val
            .as_str()
            .with_context(|| format!("mistral5 shard plan: weight_map[{k}] not a string"))?;
        files.insert(f.to_string());
        map.insert(k.clone(), f.to_string());
    }
    ensure!(!map.is_empty(), "mistral5 shard plan: empty weight_map");
    Ok((map, files.into_iter().collect()))
}

/// Is `dir` a Mistral 5 consolidated pack (`params.json` + `consolidated.safetensors.index.json`
/// with 4 existing safetensors shards + `tekken.json`, and params passing `Mistral5Config`)?
pub fn is_pack(dir: &Path) -> bool {
    if !dir.join("params.json").is_file()
        || !dir.join("consolidated.safetensors.index.json").is_file()
        || !dir.join("tekken.json").is_file()
    {
        return false;
    }
    if !Mistral5Config::is_dir(dir) {
        return false;
    }
    if Mistral5Config::from_dir(dir).is_err() {
        return false;
    }
    let Ok((_wm, files)) = read_index(dir) else {
        return false;
    };
    files.len() == 4
        && files
            .iter()
            .all(|f| f.ends_with(".safetensors") && dir.join(f).is_file())
}

/// `shard_plan::applies` predicate: Mistral5 consolidated packs at TP=2 only (our TP support is TP2;
/// other worlds keep the whole-pack path).
pub fn applies(dir: &Path, world: usize) -> bool {
    world == 2 && is_pack(dir)
}

fn whole_piece(name: &str, e: &crate::exl3::HdrEntry, src: &Path) -> Piece {
    Piece {
        name: name.to_string(),
        dtype: e.dtype.clone(),
        shape: e.shape.clone(),
        src: src.to_path_buf(),
        off: e.offset as u64,
        len: e.n_bytes as u64,
        rows: 1,
        stride: 0,
    }
}

/// Contiguous slice of `nrows` leading rows starting at `r0` (row-major tensor; also handles 1-D
/// vectors by using row = element).
fn rows_piece(
    name: &str,
    e: &crate::exl3::HdrEntry,
    src: &Path,
    r0: usize,
    nrows: usize,
) -> Result<Piece> {
    ensure!(!e.shape.is_empty(), "mistral5 shard plan: {name} has empty shape");
    let full_rows = e.shape[0];
    ensure!(
        full_rows > 0 && r0 + nrows <= full_rows,
        "mistral5 shard plan: {name} row slice {r0}..{} exceeds shape {:?}",
        r0 + nrows,
        e.shape
    );
    ensure!(
        e.n_bytes % full_rows == 0,
        "mistral5 shard plan: {name} bytes {} not divisible by rows {full_rows}",
        e.n_bytes
    );
    let row_bytes = e.n_bytes / full_rows;
    let mut shape = e.shape.clone();
    shape[0] = nrows;
    Ok(Piece {
        name: name.to_string(),
        dtype: e.dtype.clone(),
        shape,
        src: src.to_path_buf(),
        off: e.offset as u64 + (r0 as u64) * (row_bytes as u64),
        len: (nrows as u64) * (row_bytes as u64),
        rows: 1,
        stride: 0,
    })
}

/// Strided slice of `ncols` columns starting at `c0` of a 2-D row-major tensor.
fn cols_piece(
    name: &str,
    e: &crate::exl3::HdrEntry,
    src: &Path,
    c0: usize,
    ncols: usize,
) -> Result<Piece> {
    ensure!(
        e.shape.len() == 2,
        "mistral5 shard plan: {name} column slice expects a 2-D tensor, got {:?}",
        e.shape
    );
    let (nrows, full_cols) = (e.shape[0], e.shape[1]);
    ensure!(
        nrows > 0 && full_cols > 0 && c0 + ncols <= full_cols,
        "mistral5 shard plan: {name} column slice {c0}..{} exceeds shape {:?}",
        c0 + ncols,
        e.shape
    );
    ensure!(
        e.n_bytes % nrows == 0,
        "mistral5 shard plan: {name} bytes {} not divisible by rows {nrows}",
        e.n_bytes
    );
    let row_bytes = e.n_bytes / nrows;
    ensure!(
        row_bytes % full_cols == 0,
        "mistral5 shard plan: {name} row bytes {row_bytes} not divisible by cols {full_cols}"
    );
    let col_bytes = row_bytes / full_cols;
    let mut shape = e.shape.clone();
    shape[1] = ncols;
    let row_len = (ncols as u64) * (col_bytes as u64);
    Ok(Piece {
        name: name.to_string(),
        dtype: e.dtype.clone(),
        shape,
        src: src.to_path_buf(),
        off: e.offset as u64 + (c0 as u64) * (col_bytes as u64),
        len: (nrows as u64) * row_len,
        rows: nrows as u64,
        stride: row_bytes as u64,
    })
}

fn layer_is_dsa(layer: usize) -> Option<bool> {
    BLOCK_SPECS
        .iter()
        .find(|s| s.mixer_sublayer == layer)
        .map(|s| s.is_dsa)
}

/// The pre-sliced layout of one tensor for `geom`. Every slice mirrors the byte gather in
/// `mistral5::weights` (TP=2); replicated tensors (norms, connections, routers, gate,
/// down/up projections, indexer, embeddings, lm_head, all MTP) stay whole.
fn slice_piece(
    name: &str,
    e: &crate::exl3::HdrEntry,
    src: &Path,
    geom: &TpGeom,
    mx4: bool,
    presliced: &mut Vec<String>,
) -> Result<Piece> {
    let whole = || whole_piece(name, e, src);
    // Vocab-sharded lm_head: BOTH ranks ship only their contiguous vocabulary half
    // (used by the sharded trunk lm_head and the sharded MTP draft head).
    if name == "output.weight" {
        let half = VOCAB / 2;
        let piece = rows_piece(name, e, src, geom.rank * half, half)?;
        if piece.shape != e.shape || piece.len != e.n_bytes as u64 {
            presliced.push(name.to_string());
        }
        return Ok(piece);
    }
    let Some(layer_rest) = name.strip_prefix("layers.") else {
        return Ok(whole());
    };
    let Some((l_str, rest)) = layer_rest.split_once('.') else {
        return Ok(whole());
    };
    let Ok(layer) = l_str.parse::<usize>() else {
        return Ok(whole());
    };

    let piece = if let Some(ep) = rest.strip_prefix("experts.") {
        let Some((e_str, tail)) = ep.split_once('.') else {
            return Ok(whole());
        };
        if e_str.parse::<usize>().is_err() {
            return Ok(whole());
        }
        let local_k0 = geom.expert_inter0();
        let local_inter = geom.expert_inter();
        match tail {
            // w1: output rows sliced [expert_inter0 .. + expert_inter)
            "w1.weight" => rows_piece(name, e, src, local_k0, local_inter)?,
            "w1.weight_scale" => rows_piece(name, e, src, local_k0, local_inter)?,
            // per-matrix multiplier (NVFP4 only): scalar replicated
            "w1.weight_scale_2" | "w2.weight_scale_2" => whole(),
            // w2: input K columns sliced [expert_inter0/2 .. + expert_inter/2) (packed codes)
            "w2.weight" => cols_piece(name, e, src, local_k0 / 2, local_inter / 2)?,
            // w2.weight_scale: block-32 (MXFP4) or block-16 (NVFP4) scale columns
            "w2.weight_scale" => {
                let div = if mx4 { 32 } else { 16 };
                cols_piece(name, e, src, local_k0 / div, local_inter / div)?
            }
            _ => whole(),
        }
    } else if let Some(ff) = rest.strip_prefix("ffn.ffn.") {
        match ff {
            "w1.weight" | "w1.qscale_weight" => {
                rows_piece(name, e, src, geom.dense_i0(), geom.dense_inter())?
            }
            "w2.weight" => cols_piece(name, e, src, geom.dense_i0(), geom.dense_inter())?,
            "w2.qscale_weight" => cols_piece(
                name,
                e,
                src,
                geom.dense_i0() / 32,
                geom.dense_inter() / 32,
            )?,
            _ => whole(),
        }
    } else if let Some(sh) = rest.strip_prefix("shared_experts.") {
        match sh {
            "w1.weight" | "w1.qscale_weight" => {
                rows_piece(name, e, src, geom.shared_i0(), geom.shared_inter())?
            }
            // Kept whole: the loader computes the full-row NVFP4 global scale (`s2`) over
            // all SHARED_INTER columns before slicing locally (TP1/TP2 numeric match).
            "w2.weight" => whole(),
            "w2.qscale_weight" => cols_piece(
                name,
                e,
                src,
                geom.shared_i0() / 32,
                geom.shared_inter() / 32,
            )?,
            _ => whole(),
        }
    } else if let Some(att) = rest.strip_prefix("attention.") {
        match layer_is_dsa(layer) {
            Some(true) => match att {
                // DSA (8 NoPE sparse MQA layers): q heads 16 -> 8/rank, single KV head replicated.
                "wq.weight" | "wq.qscale_weight" => rows_piece(
                    name,
                    e,
                    src,
                    geom.dsa_q0() * DSA_HEAD_DIM,
                    geom.dsa_qdim(),
                )?,
                "wo.weight" => cols_piece(
                    name,
                    e,
                    src,
                    geom.dsa_q0() * DSA_HEAD_DIM,
                    geom.dsa_qdim(),
                )?,
                "wo.qscale_weight" => cols_piece(
                    name,
                    e,
                    src,
                    geom.dsa_q0() * DSA_HEAD_DIM / 32,
                    geom.dsa_qdim() / 32,
                )?,
                _ => whole(), // wk/wv + qscales, indexer: replicated
            },
            Some(false) => {
                let h0 = geom.gdp_h0();
                match att {
                    // GDP (32 linear-attention layers): 24 heads -> 12/rank.
                    "wq.weight" => {
                        rows_piece(name, e, src, h0 * GDP_QK_HEAD_DIM, geom.gdp_q())?
                    }
                    "wk.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM,
                        geom.gdp_k(),
                    )?,
                    "wv.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM,
                        geom.gdp_v(),
                    )?,
                    "wo_gate.weight" => {
                        rows_piece(name, e, src, h0 * GDP_V_HEAD_DIM, geom.gdp_gate())?
                    }
                    "w_decay.weight" => rows_piece(name, e, src, h0, geom.gdp_h())?,
                    "w_beta.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_HOUSEHOLDER,
                        geom.gdp_h() * GDP_HOUSEHOLDER,
                    )?,
                    // Kept whole: the loader computes the full-row NVFP4 global scale (`s2`,
                    // amax/(448*6) over all GDP_OUT_DIM columns) before slicing columns locally,
                    // so TP2 ranks match the TP1/full-row quantization exactly.
                    "wo.weight" => whole(),
                    "q_conv1d.weight" => {
                        rows_piece(name, e, src, h0 * GDP_QK_HEAD_DIM, geom.gdp_q())?
                    }
                    "k_conv1d.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM,
                        geom.gdp_k(),
                    )?,
                    "v_conv1d.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM,
                        geom.gdp_v(),
                    )?,
                    "decay.A_log" | "decay.dt_bias" => {
                        rows_piece(name, e, src, h0, geom.gdp_h())?
                    }
                    "o_norm.weight" => rows_piece(
                        name,
                        e,
                        src,
                        h0 * GDP_V_HEAD_DIM,
                        geom.gdp_h() * GDP_V_HEAD_DIM,
                    )?,
                    _ => whole(),
                }
            }
            None => whole(),
        }
    } else {
        whole()
    };

    if piece.shape != e.shape || piece.len != e.n_bytes as u64 {
        presliced.push(name.to_string());
    }
    Ok(piece)
}

fn build_plan(dir: &Path, world: usize, rank: usize, presliced_layout: bool) -> Result<RankPlan> {
    ensure!(
        world == 2,
        "mistral5 shard plan: TP=2 only (got world {world})"
    );
    ensure!(
        rank < world,
        "mistral5 shard plan: rank {rank} out of range for world {world}"
    );
    let cfg = Mistral5Config::from_dir(dir)
        .with_context(|| format!("mistral5 shard plan: {}", dir.display()))?;
    let (_old_map, files) = read_index(dir)?;
    ensure!(
        files.len() == 4,
        "mistral5 shard plan: expected 4 consolidated shards, got {}",
        files.len()
    );
    let geom = TpGeom::new(rank, world)?;
    let mx4 = cfg.expert_fmt == ExpertFmt::Mxfp4;

    let mut out: Vec<PlanFile> = Vec::new();
    let mut new_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();
    let mut tensor_bytes: u64 = 0;

    for f in &files {
        let path = dir.join(f);
        let hdr = crate::exl3::shard_header(path.to_string_lossy().as_ref())
            .with_context(|| format!("mistral5 shard plan: header {}", path.display()))?;
        let mut ents: Vec<(String, crate::exl3::HdrEntry)> = hdr.into_iter().collect();
        // Keep source order so segment synthesis/streaming reads each shard sequentially.
        ents.sort_by(|a, b| a.1.offset.cmp(&b.1.offset).then_with(|| a.0.cmp(&b.0)));
        let mut pieces: Vec<Piece> = Vec::with_capacity(ents.len());
        for (name, e) in ents {
            if is_vision(&name) {
                continue; // head-only vision tower: loaded from the source pack on rank 0 only
            }
            let piece = if presliced_layout {
                slice_piece(&name, &e, &path, &geom, mx4, &mut presliced)?
            } else {
                whole_piece(&name, &e, &path)
            };
            tensor_bytes += piece.len;
            new_map.insert(name, f.clone());
            pieces.push(piece);
        }
        if !pieces.is_empty() {
            // Keep the consolidated shard filename (`consolidated-0000N-of-00004.safetensors`):
            // the rewritten index below points at these same logical names, and PackReader opens
            // every file referenced by weight_map.
            out.push(PlanFile {
                logical: f.clone(),
                src: PlanSrc::Segment(pieces),
            });
        }
    }

    for meta in ["params.json", "tekken.json"] {
        let p = dir.join(meta);
        ensure!(
            p.is_file(),
            "mistral5 shard plan: {}/{} missing",
            dir.display(),
            meta
        );
        out.push(PlanFile {
            logical: meta.to_string(),
            src: PlanSrc::Whole(p),
        });
    }

    presliced.sort();
    presliced.dedup();
    let idx = serde_json::json!({
        "metadata": { "total_size": tensor_bytes },
        "weight_map": new_map,
    });
    out.push(PlanFile {
        logical: "consolidated.safetensors.index.json".into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&idx)?),
    });

    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Mistral5.name().into(),
        world,
        rank,
        deal: DEAL.into(),
        source_model: dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        presliced: presliced.clone(),
    };
    out.push(PlanFile {
        logical: SHARD_FILE.into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });
    out.sort_by(|a, b| a.logical.cmp(&b.logical));

    Ok(RankPlan {
        format: ShardFormat::Mistral5,
        world,
        rank,
        deal: DEAL.into(),
        files: out,
        presliced,
    })
}

/// Rank `rank`'s shard plan (`ShardFormat::Mistral5`). Defaults to the layout the current loader
/// can read (`LOADER_READS_PRESLICED == false`: full loader-read tensors, vision omitted).
pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    build_plan(dir, world, rank, LOADER_READS_PRESLICED)
}

/// Rank `rank`'s pre-sliced shard plan (TP=2 slices matching `mistral5::weights`). Only loadable
/// once the weights loader reads the pre-sliced layout described in the module docs.
pub fn plan_rank_presliced(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    build_plan(dir, world, rank, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn hdr(dtype: &str, shape: Vec<usize>, n_bytes: usize) -> crate::exl3::HdrEntry {
        crate::exl3::HdrEntry {
            dtype: dtype.to_string(),
            shape,
            offset: 4096,
            n_bytes,
        }
    }

    #[test]
    fn applies_requires_tp2_pack() {
        let missing = PathBuf::from("/nonexistent/mistral5-consolidated-pack");
        assert!(!applies(&missing, 2));
        assert!(!applies(&missing, 4));
        assert!(!is_pack(&missing));
    }

    #[test]
    fn vision_tower_is_head_only() {
        assert!(is_vision("vision_encoder.patch_conv.weight"));
        assert!(is_vision("vision_encoder.transformer.layers.0.attention.wq.weight"));
        assert!(is_vision("vision_language_adapter.w_in.weight"));
        assert!(is_vision("patch_merger.merging_layer.weight"));
        assert!(is_vision("pre_mm_projector_norm.weight"));
        assert!(!is_vision("layers.0.attention.wq.weight"));
        assert!(!is_vision("tok_embeddings.weight"));
        assert!(!is_vision("output.weight"));
        assert!(!is_vision("mtp_layers.0.experts.0.w1.weight"));
    }

    #[test]
    fn presliced_pieces_match_tp2_loader_layouts() {
        let geom = TpGeom::new(1, 2).unwrap();
        let src = PathBuf::from("/nonexistent/consolidated-00001-of-00004.safetensors");
        let mut pre: Vec<String> = Vec::new();

        // GDP layer 0 (pattern 'M'): wq rows [12*128 .. +12*128) of [24*128, 3072].
        let e = hdr("BF16", vec![3072, 3072], 3072 * 3072 * 2);
        let p = slice_piece("layers.0.attention.wq.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![1536, 3072]);
        assert_eq!(p.off, 4096 + (1536u64) * (3072u64) * 2);
        assert_eq!(p.len, 1536u64 * 3072 * 2);
        assert_eq!(p.rows, 1);

        // GDP wo stays WHOLE so the loader can compute the full-row NVFP4 s2 hint before
        // column-slicing locally (see load_gdp).
        let e = hdr("BF16", vec![3072, 1536], 3072 * 1536 * 2);
        let p = slice_piece("layers.0.attention.wo.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![3072, 1536]);
        assert_eq!(p.off, 4096);
        assert_eq!(p.stride, 0);
        assert_eq!(p.rows, 1);
        assert_eq!(p.len, 3072u64 * 1536 * 2);

        // DSA layer 5 (pattern '*'): q heads 16 -> 8/rank; wo columns 4096 -> 2048.
        let e = hdr("BF16", vec![4096, 3072], 4096 * 3072 * 2);
        let p = slice_piece("layers.5.attention.wq.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![2048, 3072]);
        assert_eq!(p.off, 4096 + 2048u64 * 3072 * 2);
        assert_eq!(p.len, 2048u64 * 3072 * 2);

        let e = hdr("BF16", vec![3072, 4096], 3072 * 4096 * 2);
        let p = slice_piece("layers.5.attention.wo.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![3072, 2048]);
        assert_eq!(p.off, 4096 + 2048u64 * 2);
        assert_eq!(p.stride, 4096u64 * 2);
        assert_eq!(p.rows, 3072);

        let e = hdr("F32", vec![3072, 128], 3072 * 128 * 4);
        let p = slice_piece("layers.5.attention.wo.qscale_weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![3072, 64]);
        assert_eq!(p.off, 4096 + 64u64 * 4);
        assert_eq!(p.stride, 128u64 * 4);

        // DSA layer 5 wk/wv + indexer stay replicated.
        let e = hdr("BF16", vec![256, 3072], 256 * 3072 * 2);
        let p = slice_piece("layers.5.attention.wk.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![256, 3072]);
        assert_eq!(p.len, 256u64 * 3072 * 2);

        // Dense FFN layer 1: w1 rows half, w2 columns half.
        let e = hdr("BF16", vec![12288, 3072], 12288 * 3072 * 2);
        let p = slice_piece("layers.1.ffn.ffn.w1.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![6144, 3072]);
        let e = hdr("BF16", vec![3072, 12288], 3072 * 12288 * 2);
        let p = slice_piece("layers.1.ffn.ffn.w2.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![3072, 6144]);
        assert_eq!(p.off, 4096 + 6144u64 * 2);
        assert_eq!(p.stride, 12288u64 * 2);

        // Shared expert layer 12: w1 rows half, w2 stays WHOLE (full-row NVFP4 s2 hint),
        // w2.qscale_weight columns half.
        let e = hdr("BF16", vec![4096, 3072], 4096 * 3072 * 2);
        let p = slice_piece(
            "layers.12.shared_experts.w1.weight",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![2048, 3072]);
        assert_eq!(p.off, 4096 + 2048u64 * 3072 * 2);
        let e = hdr("BF16", vec![3072, 4096], 3072 * 4096 * 2);
        let p = slice_piece(
            "layers.12.shared_experts.w2.weight",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![3072, 4096]);
        assert_eq!(p.len, 3072u64 * 4096 * 2);
        let e = hdr("F32", vec![3072, 128], 3072 * 128 * 4);
        let p = slice_piece(
            "layers.12.shared_experts.w2.qscale_weight",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![3072, 64]);
        assert_eq!(p.off, 4096 + 64u64 * 4);
        assert_eq!(p.stride, 128u64 * 4);

        // Routed expert layer 12: w1 output rows [2048 .. +2048), w2 K columns [1024 .. +1024).
        let e = hdr("U8", vec![768, 2048], 768 * 2048);
        let p = slice_piece(
            "layers.12.experts.7.w2.weight",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![768, 1024]);
        assert_eq!(p.off, 4096 + 1024);
        assert_eq!(p.stride, 2048);
        assert_eq!(p.rows, 768);
        assert_eq!(p.len, 768u64 * 1024);

        let e = hdr("U8", vec![4096, 24], 4096 * 24);
        let p = slice_piece(
            "layers.12.experts.7.w1.weight_scale",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![2048, 24]);
        assert_eq!(p.off, 4096 + 2048u64 * 24);
        assert_eq!(p.len, 2048u64 * 24);

        // MTP stays whole (loaded with TpGeom::solo), as do embeddings.
        let e = hdr("U8", vec![4096, 384], 4096 * 384);
        let p = slice_piece(
            "mtp_layers.0.experts.0.w1.weight",
            &e,
            &src,
            &geom,
            true,
            &mut pre,
        )
        .unwrap();
        assert_eq!(p.shape, vec![4096, 384]);
        assert_eq!(p.len, 4096u64 * 384);
        // lm_head is vocab-sharded on rank 1 (rank 0 keeps the full BF16 copy for the draft head).
        let e = hdr("BF16", vec![262144, 3072], 262144 * 3072 * 2);
        let p = slice_piece("output.weight", &e, &src, &geom, true, &mut pre).unwrap();
        assert_eq!(p.shape, vec![131072, 3072]);
        assert_eq!(p.len, 131072u64 * 3072 * 2);
        assert_eq!(p.off, 4096 + 131072u64 * 3072 * 2);
        assert!(pre.contains(&"output.weight".to_string()));

        assert!(pre.contains(&"layers.0.attention.wq.weight".to_string()));
        assert!(!pre.contains(&"layers.0.attention.wo.weight".to_string()));
        assert!(!pre.contains(&"layers.5.attention.wk.weight".to_string()));
        assert!(!pre.contains(&"layers.12.shared_experts.w2.weight".to_string()));
        assert!(pre.contains(&"layers.12.shared_experts.w2.qscale_weight".to_string()));
        assert!(!pre.contains(&"mtp_layers.0.experts.0.w1.weight".to_string()));
    }
}
