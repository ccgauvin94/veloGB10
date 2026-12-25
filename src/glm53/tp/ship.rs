//! `glm53::tp::ship` — Per-rank EXL3 + BF16 shard planner (`ShardFormat::Glm53`) for Velo-Fabric
//! `TP2 / TP4 / TP8` RoCEv2 shard shipping across BOTH GLM-5.3 (`GlmMoeDsaForCausalLM`, `359 GiB` ->
//! `~46 GiB/rank` at TP8!) and GLM-5.3-Flash (`Glm5NextForConditionalGeneration`, `154 GiB` ->
//! `~20.5 GiB/rank` at TP8, with `model.visual.*` shipped ONLY to rank 0!).

use super::shard::Glm53Shard;
use crate::glm53::config::{Glm53Config, LayerAttnKind, LayerMlpKind};
use crate::glm53::pack::{Glm53Pack, TensorInfo};
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_DEAL: &str = "tp_ep";
pub const SUPPORTED_WORLDS: &[usize] = &[2, 4, 8];

pub fn applies(dir: &Path, world: usize) -> bool {
    if !SUPPORTED_WORLDS.contains(&world) {
        return false;
    }
    if !Glm53Config::is_glm53_dir(dir) {
        return false;
    }
    let Ok(cfg) = Glm53Config::load(dir, None) else { return false };
    Glm53Shard::new(&cfg, world, 0).is_ok()
}

#[derive(Clone, Copy, Debug)]
enum Cut {
    Whole,
    /// Output feature slice `[n0, n1)` on EXL3 `[kt, nt, dim2]` / `.svh [N]` or 2D/3D/1D dim-0 `[r0, r1)`.
    Out(usize, usize),
    /// Input feature slice `[k0, k1)` on EXL3 `[kt, nt, dim2]` / `.suh [K]` or 2D dim-1 `[c0, c1)`.
    In(usize, usize),
    /// Pure leading-dimension slice `[d0, d1)` on 1D/2D/3D tensors (`embed_tokens`, `conv1d`, `A_log`, `dt_bias`, `kv_b_proj`).
    Dim0(usize, usize),
}

fn classify_tensor(name: &str, shard: &Glm53Shard, cfg: &Glm53Config) -> Option<(String, Cut)> {
    // 1. Vision encoder (`model.visual.*`) runs exclusively on head (rank 0)
    if name.starts_with("model.visual.") {
        return if shard.rank == 0 {
            Some(("seg/vision.safetensors".into(), Cut::Whole))
        } else {
            None
        };
    }

    let pfx = cfg.arch.text_prefix();
    let emb_key = format!("{pfx}.embed_tokens.weight");
    if name == emb_key {
        return Some(("seg/global.safetensors".into(), Cut::Dim0(shard.v0, shard.v1)));
    }
    if name.starts_with("lm_head.") {
        return Some(("seg/global.safetensors".into(), Cut::Out(shard.v0, shard.v1)));
    }

    let layers_pfx = format!("{pfx}.layers.");
    if let Some(rest) = name.strip_prefix(&layers_pfx) {
        if let Some((l_str, sub)) = rest.split_once('.') {
            if let Ok(l) = l_str.parse::<usize>() {
                let is_mtp = cfg.mtp_layer_idx() == Some(l);
                if l < cfg.num_hidden_layers || is_mtp {
                    let seg = format!("seg/L{l:02}.safetensors");

                    // Routed MoE experts: contiguous EP range [e0, e1)
                    if let Some(exp_rest) = sub.strip_prefix("mlp.experts.") {
                        if let Some((e_str, _)) = exp_rest.split_once('.') {
                            if let Ok(e) = e_str.parse::<usize>() {
                                return if e >= shard.e0 && e < shard.e1 {
                                    Some((seg, Cut::Whole))
                                } else {
                                    None
                                };
                            }
                        }
                    }

                    // Shared experts (MoE layers + MTP)
                    if sub.starts_with("mlp.shared_experts.gate_proj.")
                        || sub.starts_with("mlp.shared_experts.up_proj.")
                    {
                        return Some((seg, Cut::Out(shard.shared_i0, shard.shared_i1)));
                    }
                    if sub.starts_with("mlp.shared_experts.down_proj.") {
                        return Some((seg, Cut::In(shard.shared_i0, shard.shared_i1)));
                    }

                    // Dense MLP layers (layers 0..first_k_dense_replace)
                    if !is_mtp && cfg.mlp_kinds[l] == LayerMlpKind::Dense {
                        if sub.starts_with("mlp.gate_proj.") || sub.starts_with("mlp.up_proj.") {
                            return Some((seg, Cut::Out(shard.dense_i0, shard.dense_i1)));
                        }
                        if sub.starts_with("mlp.down_proj.") {
                            return Some((seg, Cut::In(shard.dense_i0, shard.dense_i1)));
                        }
                    }

                    // Attention block (KDA or MLA)
                    let attn_kind = if is_mtp {
                        cfg.mtp_attn_kind.unwrap_or(LayerAttnKind::Mla {
                            full_indexer: true,
                            kpool: cfg.index_kpool,
                            has_rope: cfg.qk_rope_head_dim > 0,
                        })
                    } else {
                        cfg.attn_kinds[l]
                    };

                    match attn_kind {
                        LayerAttnKind::Kda => {
                            let c0 = shard.kda_h0 * 128;
                            let c1 = shard.kda_h1 * 128;
                            if sub.starts_with("self_attn.q_proj.")
                                || sub.starts_with("self_attn.k_proj.")
                                || sub.starts_with("self_attn.v_proj.")
                                || sub.starts_with("self_attn.f_b_proj.")
                                || sub.starts_with("self_attn.g_b_proj.")
                            {
                                return Some((seg, Cut::Out(c0, c1)));
                            }
                            if sub.starts_with("self_attn.o_proj.") {
                                return Some((seg, Cut::In(c0, c1)));
                            }
                            if sub == "self_attn.q_conv1d.weight"
                                || sub == "self_attn.k_conv1d.weight"
                                || sub == "self_attn.v_conv1d.weight"
                                || sub == "self_attn.dt_bias"
                            {
                                return Some((seg, Cut::Dim0(c0, c1)));
                            }
                            if sub == "self_attn.b_proj.weight" || sub == "self_attn.A_log" {
                                return Some((seg, Cut::Dim0(shard.kda_h0, shard.kda_h1)));
                            }
                        }
                        LayerAttnKind::Mla { .. } => {
                            let q0 = shard.h0 * 256;
                            let q1 = shard.h1 * 256;
                            let kv_per_head = cfg.qk_nope_head_dim + 256;
                            if sub.starts_with("self_attn.q_b_proj.") {
                                return Some((seg, Cut::Out(q0, q1)));
                            }
                            if sub == "self_attn.kv_b_proj.weight" {
                                return Some((
                                    seg,
                                    Cut::Dim0(shard.h0 * kv_per_head, shard.h1 * kv_per_head),
                                ));
                            }
                            if sub.starts_with("self_attn.o_proj.") {
                                return Some((seg, Cut::In(q0, q1)));
                            }
                        }
                    }
                    return Some((seg, Cut::Whole));
                }
            }
        }
    }

    Some(("seg/global.safetensors".into(), Cut::Whole))
}

fn dtype_elem_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("glm53 ship: unsupported dtype {other}"),
    }
}

fn make_piece(name: &str, t: &TensorInfo, cut: Cut) -> Result<Piece> {
    let whole = || Piece {
        name: name.to_string(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        src: t.file.clone(),
        off: t.data_offset,
        len: t.data_len,
        rows: 1,
        stride: 0,
    };

    match cut {
        Cut::Whole => Ok(whole()),
        Cut::Dim0(d0, d1) => {
            ensure!(!t.shape.is_empty() && d1 <= t.shape[0], "{name}: Dim0 {d0}..{d1} > {:?}", t.shape);
            let eb = dtype_elem_bytes(&t.dtype)? as u64;
            let tail_elems: usize = t.shape[1..].iter().product();
            let row_b = (tail_elems.max(1) as u64) * eb;
            let mut new_shape = t.shape.clone();
            new_shape[0] = d1 - d0;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: new_shape,
                src: t.file.clone(),
                off: t.data_offset + (d0 as u64) * row_b,
                len: ((d1 - d0) as u64) * row_b,
                rows: 1,
                stride: 0,
            })
        }
        Cut::Out(n_lo, n_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt, nt_full, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (nb0, nnb) = (n_lo / 16, (n_hi - n_lo) / 16);
                ensure!(nb0 + nnb <= nt_full, "{name}: out slice {n_lo}..{n_hi} exceeds {:?}", t.shape);
                let row_len = (nnb as u64) * tile_b;
                let stride = (nt_full as u64) * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![kt, nnb, dim2],
                    src: t.file.clone(),
                    off: t.data_offset + (nb0 as u64) * tile_b,
                    len: (kt as u64) * row_len,
                    rows: kt as u64,
                    stride,
                })
            } else if name.ends_with(".svh") && t.shape.len() == 1 {
                ensure!(n_hi <= t.shape[0], "{name}: svh slice {n_lo}..{n_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_hi - n_lo],
                    src: t.file.clone(),
                    off: t.data_offset + (n_lo * 2) as u64,
                    len: ((n_hi - n_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2 && (name.ends_with(".weight") || name.ends_with(".weight_scale")) {
                make_piece(name, t, Cut::Dim0(n_lo, n_hi))
            } else {
                Ok(whole())
            }
        }
        Cut::In(k_lo, k_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt_full, nt, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (kb0, nkb) = (k_lo / 16, (k_hi - k_lo) / 16);
                ensure!(kb0 + nkb <= kt_full, "{name}: in slice {k_lo}..{k_hi} exceeds {:?}", t.shape);
                let k_row_b = (nt as u64) * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![nkb, nt, dim2],
                    src: t.file.clone(),
                    off: t.data_offset + (kb0 as u64) * k_row_b,
                    len: (nkb as u64) * k_row_b,
                    rows: 1,
                    stride: 0,
                })
            } else if name.ends_with(".suh") && t.shape.len() == 1 {
                ensure!(k_hi <= t.shape[0], "{name}: suh slice {k_lo}..{k_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![k_hi - k_lo],
                    src: t.file.clone(),
                    off: t.data_offset + (k_lo * 2) as u64,
                    len: ((k_hi - k_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2 && name.ends_with(".weight") {
                let (n_rows, cols_full) = (t.shape[0], t.shape[1]);
                // ModelOpt NVFP4 `.weight` is packed `U8 [N, K/2]` (2 E2M1 nibbles/byte); BF16/F16 is `[N, K]`!
                let (c0, c1) = if t.dtype == "U8" {
                    ensure!(k_lo % 2 == 0 && k_hi % 2 == 0, "{name}: NVFP4 in slice {k_lo}..{k_hi} odd");
                    (k_lo / 2, k_hi / 2)
                } else {
                    (k_lo, k_hi)
                };
                ensure!(c1 <= cols_full, "{name}: in slice {c0}..{c1} > {cols_full}");
                let eb = dtype_elem_bytes(&t.dtype)? as u64;
                let stride = (cols_full as u64) * eb;
                let row_len = ((c1 - c0) as u64) * eb;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_rows, c1 - c0],
                    src: t.file.clone(),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (n_rows as u64) * row_len,
                    rows: n_rows as u64,
                    stride,
                })
            } else if t.shape.len() == 2 && name.ends_with(".weight_scale") {
                let (n_rows, cols_full) = (t.shape[0], t.shape[1]);
                ensure!(k_lo % 16 == 0 && k_hi % 16 == 0, "{name}: NVFP4 scale slice {k_lo}..{k_hi} not 16-aligned");
                let (c0, c1) = (k_lo / 16, k_hi / 16);
                ensure!(c1 <= cols_full, "{name}: scale in slice {c0}..{c1} > {cols_full}");
                let eb = dtype_elem_bytes(&t.dtype)? as u64;
                let stride = (cols_full as u64) * eb;
                let row_len = ((c1 - c0) as u64) * eb;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_rows, c1 - c0],
                    src: t.file.clone(),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (n_rows as u64) * row_len,
                    rows: n_rows as u64,
                    stride,
                })
            } else {
                Ok(whole())
            }
        }
    }
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    if !SUPPORTED_WORLDS.contains(&world) || rank >= world {
        bail!("glm53 shard plan: invalid rank {rank} of world {world}");
    }
    let pack = Glm53Pack::open(dir, None)?;
    let shard = Glm53Shard::new(&pack.cfg, world, rank)?;

    let mut by_seg: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();

    let mut names: Vec<&String> = pack.tensors.keys().collect();
    names.sort();
    for name in names {
        let t = &pack.tensors[name];
        let Some((seg, cut)) = classify_tensor(name, &shard, &pack.cfg) else {
            continue;
        };
        let pc = make_piece(name, t, cut)?;
        if !matches!(cut, Cut::Whole) && pc.shape != t.shape {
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
    let index = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_size, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile {
        logical: "model.safetensors.index.json".into(),
        src: PlanSrc::Bytes(index),
    });

    for f in crate::cluster::PACK_READ_FILES {
        if f != "model.safetensors.index.json" && dir.join(f).is_file() {
            files.push(PlanFile {
                logical: f.to_string(),
                src: PlanSrc::Whole(dir.join(f)),
            });
        }
    }
    for extra in ["processor_config.json", "hf_quant_config.json", "quant_manifest.json", "pw_v5_tables.bin", "rtaq_allocation.json"] {
        if dir.join(extra).is_file() && !files.iter().any(|pf| pf.logical == extra) {
            files.push(PlanFile {
                logical: extra.into(),
                src: PlanSrc::Whole(dir.join(extra)),
            });
        }
    }

    // VeloQ1 TP-sharded `.tffp5` MoE containers (zero-disk-copy 1/W RoCEv2 streaming, strict 1.000x load balance!):
    if pack.cfg.pack_format.is_tfq5 {
        let mut tfp5_layers: Vec<usize> = (0..pack.cfg.num_hidden_layers)
            .filter(|&l| pack.cfg.mlp_kinds[l] == LayerMlpKind::Moe)
            .collect();
        if let Some(ml) = pack.cfg.mtp_layer_idx() {
            tfp5_layers.push(ml);
        }
        for l in tfp5_layers {
            let src_path = crate::kimi31::tfq5::tfq5_layer_path(dir, l);
            ensure!(src_path.is_file(), "glm53 ship: missing VeloQ1 {}", src_path.display());
            let gen = crate::kimi31::tfq5::Tfp5SliceGenSource::build_tp(
                &src_path,
                pack.cfg.n_routed_experts,
                shard.shared_i0,
                shard.shared_i1,
                pack.cfg.hidden_size,
                pack.cfg.moe_intermediate_size,
            )?;
            files.push(PlanFile {
                logical: format!("moe_L{l:02}.tffp5"),
                src: PlanSrc::Generated(std::sync::Arc::new(gen)),
            });
        }
    }

    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Glm53.name().into(),
        world,
        rank,
        deal: DEFAULT_DEAL.into(),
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

    Ok(RankPlan {
        format: ShardFormat::Glm53,
        world,
        rank,
        deal: DEFAULT_DEAL.into(),
        files,
        presliced,
    })
}
