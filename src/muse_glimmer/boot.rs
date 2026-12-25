//! `muse_glimmer::boot` — unified startup config rows and boot report formatting for `--server`.

use super::config::{MuseDFlash2Config, MuseGlimmerConfig};
use super::pack::{MusePack, TensorClass};
use std::path::Path;

pub fn config_rows(dir: &Path, tp_world: Option<usize>) -> Option<Vec<(String, String)>> {
    if !MuseGlimmerConfig::is_muse_glimmer_dir(dir) {
        return None;
    }
    let cfg = MuseGlimmerConfig::load(dir).ok()?;
    let t = &cfg.text;
    let swa = t.num_sliding_layers();
    let full = t.num_full_layers();
    let vis_s = cfg
        .vision
        .as_ref()
        .map(|v| format!(" + ViT({}L, {}d, vid_pool={}x)", v.num_hidden_layers, v.hidden_size, v.video_pool_factor))
        .unwrap_or_default();
    let mut rows = vec![
        (
            "muse_glimmer".to_string(),
            format!(
                "{} layers ({swa} sliding-{} NeoX RoPE + {full} full NoPE), hidden {}, inter {}, {}Q/{}KV GQA HD={}{vis_s}",
                t.num_hidden_layers, t.sliding_window, t.hidden_size, t.intermediate_size,
                t.num_attention_heads, t.num_key_value_heads, t.head_dim
            ),
        ),
        ("checkpoint".to_string(), cfg.pack_format.label().to_string()),
    ];
    if let Ok(pack) = MusePack::open(dir) {
        let census = pack.census();
        let parts: Vec<String> = census
            .iter()
            .filter(|(_, (cnt, _))| *cnt > 0)
            .map(|(cls, (cnt, bytes))| format!("{}={cnt} ({:.2} GiB)", cls.name(), *bytes as f64 / (1u64 << 30) as f64))
            .collect();
        if !parts.is_empty() {
            rows.push(("pack census".to_string(), parts.join(", ")));
        }
        let total_b: u64 = census.values().map(|(_, b)| *b).sum();
        if total_b > 0 {
            rows.push(("checkpoint GB".to_string(), format!("{:.2} GiB", total_b as f64 / (1u64 << 30) as f64)));
        }
    }
    if let Some(w) = tp_world {
        let ok = crate::muse_glimmer::tp::shard::SUPPORTED_WORLDS.contains(&w);
        rows.push((
            "tp sharding".to_string(),
            if ok {
                format!("Velo-Fabric TP={w} (dense inner-TP, vocab-sharded lm_head)")
            } else {
                format!("unsupported TP={w} (supported: {:?})", crate::muse_glimmer::tp::shard::SUPPORTED_WORLDS)
            },
        ));
    }
    let _ = TensorClass::Vision;
    Some(rows)
}

pub fn resolve_draft_dir(dir: &Path, explicit: Option<&str>) -> Option<std::path::PathBuf> {
    if let Some(raw) = explicit {
        let s = raw.trim();
        let low = s.to_ascii_lowercase();
        if matches!(low.as_str(), "off" | "none" | "false" | "0") {
            return None;
        }
        if !s.is_empty() {
            return Some(std::path::PathBuf::from(s));
        }
    }
    if !MuseGlimmerConfig::is_muse_glimmer_dir(dir) {
        return None;
    }
    let abs = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut cands = Vec::new();
    if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name().and_then(|s| s.to_str())) {
        cands.push(parent.join(format!("{name}-assistant")));
    }
    cands.push(abs.join("assistant"));
    cands.push(abs.join("dflash2"));
    cands.into_iter().find(|p| p.is_dir() && MuseDFlash2Config::load(p).is_ok())
}

pub fn speculation_row(dir: &Path, mtp: Option<&str>, draft_dir: Option<&str>) -> Option<String> {
    if !MuseGlimmerConfig::is_muse_glimmer_dir(dir) {
        return None;
    }
    if matches!(mtp, Some("off" | "0" | "false" | "no")) {
        return Some("off (disabled via --mtp)".to_string());
    }
    let auto = draft_dir.map_or(true, |s| s.trim().is_empty());
    if let Some(dp) = resolve_draft_dir(dir, draft_dir) {
        let tag = if auto { " [auto]" } else { "" };
        if let Ok(dc) = MuseDFlash2Config::load(&dp) {
            return Some(format!(
                "DFlash2{tag} ({}, {}L, blk={}, rank={}, topk={}) + CopySpan + SuffixDraft",
                dc.pack_format.label(),
                dc.num_hidden_layers,
                dc.block_size,
                dc.selector_rank,
                dc.selector_top_k
            ));
        }
        return Some(format!("DFlash2{tag} (--draft-dir {}) + CopySpan + SuffixDraft", dp.display()));
    }
    Some("auto (CopySpan + SuffixDraft; pass --draft-dir <Muse-Glimmer-1.5-30B-*-assistant> for DFlash2)".to_string())
}
