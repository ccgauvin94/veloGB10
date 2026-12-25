//! Muse-Glimmer 1.5-30B post-repack `O_DIRECT` flat-binary NVMe stage cache adapter (`crate::stage_cache`).

use super::weights::{
    AttnWeights, EmbedTable, LayerWeights, LinearWeight, MlpWeights, ModelWeights, StockWeightMode,
    SwigluPairWeight,
};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::tp::shard::Rank;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct EmbedMeta {
    is_nv4: bool,
    gs_bits: u32,
    vocab: usize,
    hidden: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0=Nv4, 1=Bf12, 2=Bf16B32
    has_gs_tiles: bool,
    has_omma: bool,
    gs_bits: u32,
    eb: u32,
    n: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct SwigluMeta {
    kind: u8, // 0=Nv4, 1=Bf12, 2=Bf16B32
    has_omma: bool,
    gs_gate_bits: u32,
    gs_up_bits: u32,
    eb: u32,
    ni: usize,
    k: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    qkvg: LinMeta,
    o_proj: LinMeta,
    gu: SwigluMeta,
    down: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct MuseStageMeta {
    n_layers: usize,
    hidden_size: usize,
    device_bytes: u64,
    embed: EmbedMeta,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
}

fn rank_words(rank: &Rank) -> [u64; 10] {
    [
        rank.world as u64,
        rank.rank as u64,
        rank.h0 as u64,
        rank.nh as u64,
        rank.kv0 as u64,
        rank.nkv as u64,
        rank.d0 as u64,
        rank.d1 as u64,
        rank.v0 as u64,
        rank.vn as u64,
    ]
}

fn plan_embed(e: &EmbedTable, lens: &mut Vec<usize>) -> EmbedMeta {
    match e {
        EmbedTable::Nv4 { w, s, gs, vocab, hidden } => {
            lens.push(w.len());
            lens.push(s.len());
            EmbedMeta { is_nv4: true, gs_bits: gs.to_bits(), vocab: *vocab, hidden: *hidden }
        }
        EmbedTable::Bf16(b) => {
            lens.push(b.len() * 2);
            EmbedMeta { is_nv4: false, gs_bits: 0, vocab: 0, hidden: 0 }
        }
    }
}

fn plan_lin(l: &LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match l {
        LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, omma, n, k } => {
            lens.push(w.len());
            lens.push(s.len());
            if let Some(gt) = gs_tiles {
                lens.push(gt.len() * 4);
            }
            if let Some((a, sf)) = omma {
                lens.push(a.len());
                lens.push(sf.len());
            }
            LinMeta {
                kind: 0,
                has_gs_tiles: gs_tiles.is_some(),
                has_omma: omma.is_some(),
                gs_bits: gs_scalar.to_bits(),
                eb: 0,
                n: *n,
                k: *k,
            }
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, n, k } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            LinMeta { kind: 1, has_gs_tiles: false, has_omma: false, gs_bits: 0, eb: *eb, n: *n, k: *k }
        }
        LinearWeight::Bf16B32 { w16, n, k } => {
            lens.push(w16.len());
            LinMeta { kind: 2, has_gs_tiles: false, has_omma: false, gs_bits: 0, eb: 0, n: *n, k: *k }
        }
    }
}

fn plan_swiglu(g: &SwigluPairWeight, lens: &mut Vec<usize>) -> SwigluMeta {
    match g {
        SwigluPairWeight::Nv4 { w13, s13, gs_gate, gs_up, gate_omma, up_omma, ni, k } => {
            lens.push(w13.len());
            lens.push(s13.len());
            if let Some((ga, gsf)) = gate_omma {
                lens.push(ga.len());
                lens.push(gsf.len());
            }
            if let Some((ua, usf)) = up_omma {
                lens.push(ua.len());
                lens.push(usf.len());
            }
            SwigluMeta {
                kind: 0,
                has_omma: gate_omma.is_some() && up_omma.is_some(),
                gs_gate_bits: gs_gate.to_bits(),
                gs_up_bits: gs_up.to_bits(),
                eb: 0,
                ni: *ni,
                k: *k,
            }
        }
        SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, eb, ni, k } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            SwigluMeta { kind: 1, has_omma: false, gs_gate_bits: 0, gs_up_bits: 0, eb: *eb, ni: *ni, k: *k }
        }
        SwigluPairWeight::Bf16B32 { w16, ni, k } => {
            lens.push(w16.len());
            SwigluMeta { kind: 2, has_omma: false, gs_gate_bits: 0, gs_up_bits: 0, eb: 0, ni: *ni, k: *k }
        }
    }
}

fn write_lin(wr: &mut StageWriter, dev: &Arc<CudaDevice>, l: &LinearWeight) -> Result<()> {
    match l {
        LinearWeight::Nv4 { w, s, gs_tiles, omma, .. } => {
            wr.write_slice(dev, w)?;
            wr.write_slice(dev, s)?;
            if let Some(gt) = gs_tiles {
                wr.write_slice(dev, gt)?;
            }
            if let Some((a, sf)) = omma {
                wr.write_slice(dev, a)?;
                wr.write_slice(dev, sf)?;
            }
            Ok(())
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            wr.write_slice(dev, w12)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
        LinearWeight::Bf16B32 { w16, .. } => wr.write_slice(dev, w16),
    }
}

fn read_lin(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &LinMeta) -> Result<LinearWeight> {
    match m.kind {
        0 => Ok(LinearWeight::Nv4 {
            w: rd.next_slice::<u8>(dev)?,
            s: rd.next_slice::<u8>(dev)?,
            gs_tiles: if m.has_gs_tiles { Some(rd.next_slice::<f32>(dev)?) } else { None },
            gs_scalar: f32::from_bits(m.gs_bits),
            omma: if m.has_omma {
                Some((rd.next_slice::<u8>(dev)?, rd.next_slice::<u8>(dev)?))
            } else {
                None
            },
            n: m.n,
            k: m.k,
        }),
        1 => Ok(LinearWeight::Bf12 {
            w12: rd.next_slice::<u8>(dev)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            n: m.n,
            k: m.k,
        }),
        2 => Ok(LinearWeight::Bf16B32 { w16: rd.next_slice::<u8>(dev)?, n: m.n, k: m.k }),
        other => bail!("muse_glimmer stage_cache: unknown linear kind {other}"),
    }
}

fn write_swiglu(wr: &mut StageWriter, dev: &Arc<CudaDevice>, g: &SwigluPairWeight) -> Result<()> {
    match g {
        SwigluPairWeight::Nv4 { w13, s13, gate_omma, up_omma, .. } => {
            wr.write_slice(dev, w13)?;
            wr.write_slice(dev, s13)?;
            if let Some((ga, gsf)) = gate_omma {
                wr.write_slice(dev, ga)?;
                wr.write_slice(dev, gsf)?;
            }
            if let Some((ua, usf)) = up_omma {
                wr.write_slice(dev, ua)?;
                wr.write_slice(dev, usf)?;
            }
            Ok(())
        }
        SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            wr.write_slice(dev, w12)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
        SwigluPairWeight::Bf16B32 { w16, .. } => wr.write_slice(dev, w16),
    }
}

fn read_swiglu(rd: &mut StageReader, dev: &Arc<CudaDevice>, m: &SwigluMeta) -> Result<SwigluPairWeight> {
    match m.kind {
        0 => Ok(SwigluPairWeight::Nv4 {
            w13: rd.next_slice::<u8>(dev)?,
            s13: rd.next_slice::<u8>(dev)?,
            gs_gate: f32::from_bits(m.gs_gate_bits),
            gs_up: f32::from_bits(m.gs_up_bits),
            gate_omma: if m.has_omma {
                Some((rd.next_slice::<u8>(dev)?, rd.next_slice::<u8>(dev)?))
            } else {
                None
            },
            up_omma: if m.has_omma {
                Some((rd.next_slice::<u8>(dev)?, rd.next_slice::<u8>(dev)?))
            } else {
                None
            },
            ni: m.ni,
            k: m.k,
        }),
        1 => Ok(SwigluPairWeight::Bf12 {
            w12: rd.next_slice::<u8>(dev)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            ni: m.ni,
            k: m.k,
        }),
        2 => Ok(SwigluPairWeight::Bf16B32 { w16: rd.next_slice::<u8>(dev)?, ni: m.ni, k: m.k }),
        other => bail!("muse_glimmer stage_cache: unknown swiglu kind {other}"),
    }
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &MuseGlimmerConfig,
    rank: &Rank,
    stock_mode: StockWeightMode,
) -> Result<Option<ModelWeights>> {
    if stage_cache::mode() != StageMode::Auto {
        return Ok(None);
    }
    let tag = format!("v1-{}-{}", cfg.pack_format.label(), stock_mode.label());
    let fp = stage_cache::compute_fingerprint(dir, "muse_glimmer", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("muse_glimmer", rank.world, rank.rank, &fp);
    let t0 = std::time::Instant::now();
    let Some((meta, mut rd)) = StageReader::open::<MuseStageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    if meta.n_layers != cfg.text.num_hidden_layers || meta.hidden_size != cfg.text.hidden_size {
        return Ok(None);
    }

    let embed = if meta.embed.is_nv4 {
        EmbedTable::Nv4 {
            w: rd.next_slice::<u8>(dev)?,
            s: rd.next_slice::<u8>(dev)?,
            gs: f32::from_bits(meta.embed.gs_bits),
            vocab: meta.embed.vocab,
            hidden: meta.embed.hidden,
        }
    } else {
        EmbedTable::Bf16(rd.next_slice::<u16>(dev)?)
    };
    let norm = rd.next_slice::<f32>(dev)?;
    let inv_freq = rd.next_slice::<f32>(dev)?;
    let q_to_kvh = rd.next_slice::<i32>(dev)?;
    let lm_head = read_lin(&mut rd, dev, &meta.lm_head)?;

    let mut layers = Vec::with_capacity(meta.n_layers);
    for lm in &meta.layers {
        let input_norm = rd.next_slice::<f32>(dev)?;
        let post_attn_norm = rd.next_slice::<f32>(dev)?;
        let pre_ffn_norm = rd.next_slice::<f32>(dev)?;
        let post_ffn_norm = rd.next_slice::<f32>(dev)?;
        let qkvg = read_lin(&mut rd, dev, &lm.qkvg)?;
        let o_proj = read_lin(&mut rd, dev, &lm.o_proj)?;
        let gu = read_swiglu(&mut rd, dev, &lm.gu)?;
        let down = read_lin(&mut rd, dev, &lm.down)?;
        layers.push(LayerWeights {
            attn: AttnWeights { qkvg, o_proj, input_norm, post_attn_norm },
            mlp: MlpWeights { gu, down, pre_ffn_norm, post_ffn_norm },
        });
    }
    let bytes = rd.total_payload_bytes;
    let direct = rd.used_direct;
    rd.finish()?;
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    crate::boot_report::notice(&format!(
        "Muse-Glimmer stage cache HIT (rank {}/{}, {:.2} GB in {:.2}s, {:.2} GB/s, O_DIRECT={direct})",
        rank.rank,
        rank.world,
        bytes as f64 / 1e9,
        dt,
        (bytes as f64 / 1e9) / dt,
    ));
    Ok(Some(ModelWeights {
        embed,
        norm,
        lm_head,
        layers,
        inv_freq,
        q_to_kvh,
        device_bytes: meta.device_bytes,
    }))
}

pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &MuseGlimmerConfig,
    rank: &Rank,
    stock_mode: StockWeightMode,
    mw: &ModelWeights,
) -> Result<()> {
    let m = stage_cache::mode();
    if m == StageMode::Off {
        return Ok(());
    }
    let tag = format!("v1-{}-{}", cfg.pack_format.label(), stock_mode.label());
    let fp = stage_cache::compute_fingerprint(dir, "muse_glimmer", &rank_words(rank), &tag);
    let path = stage_cache::stage_path("muse_glimmer", rank.world, rank.rank, &fp);
    if m == StageMode::Auto && path.is_file() {
        return Ok(());
    }

    let mut lens = Vec::with_capacity(mw.layers.len() * 20 + 16);
    let embed_meta = plan_embed(&mw.embed, &mut lens);
    lens.push(mw.norm.len() * 4);
    lens.push(mw.inv_freq.len() * 4);
    lens.push(mw.q_to_kvh.len() * 4);
    let lm_head_meta = plan_lin(&mw.lm_head, &mut lens);
    let mut layer_metas = Vec::with_capacity(mw.layers.len());
    for lw in &mw.layers {
        lens.push(lw.attn.input_norm.len() * 4);
        lens.push(lw.attn.post_attn_norm.len() * 4);
        lens.push(lw.mlp.pre_ffn_norm.len() * 4);
        lens.push(lw.mlp.post_ffn_norm.len() * 4);
        layer_metas.push(LayerMeta {
            qkvg: plan_lin(&lw.attn.qkvg, &mut lens),
            o_proj: plan_lin(&lw.attn.o_proj, &mut lens),
            gu: plan_swiglu(&lw.mlp.gu, &mut lens),
            down: plan_lin(&lw.mlp.down, &mut lens),
        });
    }
    let total_bytes: u64 = lens.iter().map(|&n| n as u64).sum();
    if !stage_cache::has_headroom(path.parent().unwrap_or(dir), total_bytes) {
        return Ok(());
    }
    let meta = MuseStageMeta {
        n_layers: mw.layers.len(),
        hidden_size: cfg.text.hidden_size,
        device_bytes: mw.device_bytes,
        embed: embed_meta,
        lm_head: lm_head_meta,
        layers: layer_metas,
    };
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, true)? else {
        return Ok(());
    };
    match &mw.embed {
        EmbedTable::Nv4 { w, s, .. } => {
            wr.write_slice(dev, w)?;
            wr.write_slice(dev, s)?;
        }
        EmbedTable::Bf16(b) => wr.write_slice(dev, b)?,
    }
    wr.write_slice(dev, &mw.norm)?;
    wr.write_slice(dev, &mw.inv_freq)?;
    wr.write_slice(dev, &mw.q_to_kvh)?;
    write_lin(&mut wr, dev, &mw.lm_head)?;
    for lw in &mw.layers {
        wr.write_slice(dev, &lw.attn.input_norm)?;
        wr.write_slice(dev, &lw.attn.post_attn_norm)?;
        wr.write_slice(dev, &lw.mlp.pre_ffn_norm)?;
        wr.write_slice(dev, &lw.mlp.post_ffn_norm)?;
        write_lin(&mut wr, dev, &lw.attn.qkvg)?;
        write_lin(&mut wr, dev, &lw.attn.o_proj)?;
        write_swiglu(&mut wr, dev, &lw.mlp.gu)?;
        write_lin(&mut wr, dev, &lw.mlp.down)?;
    }
    wr.finish()?;
    Ok(())
}
