//! `nemochonk::gpu::stage` — Post-repack `O_DIRECT` flat-binary NVMe stage cache adapter
//! (backed by `crate::stage_cache` + `crate::vmm_arena`) for NemoChonk (`Nano-95B` & `Flash-422B`)!
//!
//! Caches all rank-local GPU-ready slabs (`bf12` / `bf16` dense weights, `"mx1"` OCP MXFP4 or
//! `TFP5` v5 MoE banks, `wide_residual` logits, and bundled `MTP`) directly into 2 MiB `VmmArena`
//! slabs on warm reboot at ~6.6 GB/s NVMe DMA!

use super::weights::{
    BlockDev, DsaIndexerDev, DsaMixerDev, FfnDev, GdpMixerDev, MixerDev, MtpDev,
    NemoChonkDenseDev, NemoChonkDraftHeadDev, NemoChonkModelDev, NemoChonkMoeWeightsDev,
    NemoChonkTfq5TablesDev, ShortcutMoeDev, WideConnDev,
};
use crate::nemochonk::config::{NemoChonkConfig, NemoChonkDenseDtype, NemoChonkMtpPrec};
use crate::nemochonk::pack::NemoChonkExpertGeom;
use crate::nemochonk::tp::shard::NemoChonkShard;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::Result;
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
enum DenseKind {
    Bf12,
    Bf16B32,
    Bf16,
    Mxfp8,
    Nvfp4,
}

#[derive(Serialize, Deserialize)]
struct DenseMeta {
    kind: DenseKind,
    e_base: u32,
    ntiles: usize,
    k: usize,
    n_valid: usize,
}

#[derive(Serialize, Deserialize)]
struct DraftHeadMeta {
    ntiles: usize,
    k: usize,
    n_valid: usize,
    #[serde(default)]
    is_lloyd2: bool,
}

#[derive(Serialize, Deserialize)]
enum MoeExpertsMeta {
    Mxfp4 {
        d_lat: usize,
        d_exp: usize,
        i0: usize,
        ns: usize,
    },
    Tfq5 {
        up_w_stride: u64,
        dn_w_stride: u64,
        up_rate_x2: u32,
        down_rate_x2: u32,
        moe_ns: usize,
    },
}

#[derive(Serialize, Deserialize)]
struct DsaMeta {
    w_qkv: DenseMeta,
    wo: DenseMeta,
    indexer: Option<(DenseMeta, DenseMeta, DenseMeta)>,
}

#[derive(Serialize, Deserialize)]
struct GdpMeta {
    w_qkvz: DenseMeta,
    w_ab: DenseMeta,
    wo: DenseMeta,
}

#[derive(Serialize, Deserialize)]
enum MixerMeta {
    Gdp(GdpMeta),
    Dsa(DsaMeta),
}

#[derive(Serialize, Deserialize)]
struct ShortcutMoeMeta {
    gate_w: DenseMeta,
    down_proj: DenseMeta,
    up_proj: DenseMeta,
    experts: MoeExpertsMeta,
    shared_w1: DenseMeta,
    shared_w2: DenseMeta,
}

#[derive(Serialize, Deserialize)]
enum FfnMeta {
    None,
    Dense { w1: DenseMeta, w2: DenseMeta },
    ShortcutMoe(ShortcutMoeMeta),
}

#[derive(Serialize, Deserialize)]
struct BlockMeta {
    block_idx: usize,
    mixer_ckpt_idx: usize,
    gdp_idx: Option<usize>,
    dsa_idx: Option<usize>,
    mixer: MixerMeta,
    ffn: FfnMeta,
}

#[derive(Serialize, Deserialize)]
struct MtpMeta {
    linear: DenseMeta,
    dsa: DsaMeta,
    has_shortcut_pre_norm: bool,
    moe: ShortcutMoeMeta,
}

#[derive(Serialize, Deserialize)]
struct NemoChonkStageMeta {
    has_tfq5_tables: bool,
    output: DenseMeta,
    draft_head: Option<DraftHeadMeta>,
    blocks: Vec<BlockMeta>,
    mtp: Option<MtpMeta>,
    total_weight_bytes: u64,
}

fn dense_meta(d: &NemoChonkDenseDev) -> DenseMeta {
    match d {
        NemoChonkDenseDev::Bf12 {
            e_base,
            ntiles,
            k,
            n_valid,
            ..
        } => DenseMeta {
            kind: DenseKind::Bf12,
            e_base: *e_base,
            ntiles: *ntiles,
            k: *k,
            n_valid: *n_valid,
        },
        NemoChonkDenseDev::Bf16B32 {
            ntiles, k, n_valid, ..
        } => DenseMeta {
            kind: DenseKind::Bf16B32,
            e_base: 0,
            ntiles: *ntiles,
            k: *k,
            n_valid: *n_valid,
        },
        NemoChonkDenseDev::Bf16 { k, n_valid, .. } => DenseMeta {
            kind: DenseKind::Bf16,
            e_base: 0,
            ntiles: 0,
            k: *k,
            n_valid: *n_valid,
        },
        NemoChonkDenseDev::Mxfp8 {
            ntiles, k, n_valid, ..
        } => DenseMeta {
            kind: DenseKind::Mxfp8,
            e_base: 0,
            ntiles: *ntiles,
            k: *k,
            n_valid: *n_valid,
        },
        NemoChonkDenseDev::Nvfp4 {
            ntiles, k, n_valid, ..
        } => DenseMeta {
            kind: DenseKind::Nvfp4,
            e_base: 0,
            ntiles: *ntiles,
            k: *k,
            n_valid: *n_valid,
        },
    }
}

fn write_dense(wr: &mut StageWriter, dev: &Arc<CudaDevice>, d: &NemoChonkDenseDev) -> Result<()> {
    match d {
        NemoChonkDenseDev::Bf12 {
            buf,
            esc_off,
            esc_kv,
            ..
        } => {
            buf.write_stage(wr, dev)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)?;
        }
        NemoChonkDenseDev::Bf16B32 { buf, .. } | NemoChonkDenseDev::Bf16 { buf, .. } => {
            buf.write_stage(wr, dev)?;
        }
        NemoChonkDenseDev::Mxfp8 { buf, .. } => {
            buf.write_stage(wr, dev)?;
        }
        NemoChonkDenseDev::Nvfp4 { buf, gs_row, .. } => {
            buf.write_stage(wr, dev)?;
            wr.write_slice(dev, gs_row)?;
        }
    }
    Ok(())
}

fn read_dense(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    m: &DenseMeta,
) -> Result<NemoChonkDenseDev> {
    match m.kind {
        DenseKind::Bf12 => {
            let buf = WeightBuf::<u8>::from_stage(rd, dev, vmm)?;
            let esc_off = rd.next_slice::<i32>(dev)?;
            let esc_kv = rd.next_slice::<u64>(dev)?;
            Ok(NemoChonkDenseDev::Bf12 {
                buf,
                esc_off,
                esc_kv,
                e_base: m.e_base,
                ntiles: m.ntiles,
                k: m.k,
                n_valid: m.n_valid,
            })
        }
        DenseKind::Bf16B32 => {
            let buf = WeightBuf::<u16>::from_stage(rd, dev, vmm)?;
            Ok(NemoChonkDenseDev::Bf16B32 {
                buf,
                ntiles: m.ntiles,
                k: m.k,
                n_valid: m.n_valid,
            })
        }
        DenseKind::Bf16 => {
            let buf = WeightBuf::<u16>::from_stage(rd, dev, vmm)?;
            Ok(NemoChonkDenseDev::Bf16 {
                buf,
                k: m.k,
                n_valid: m.n_valid,
            })
        }
        DenseKind::Mxfp8 => {
            let buf = WeightBuf::<u8>::from_stage(rd, dev, vmm)?;
            Ok(NemoChonkDenseDev::Mxfp8 {
                buf,
                ntiles: m.ntiles,
                k: m.k,
                n_valid: m.n_valid,
            })
        }
        DenseKind::Nvfp4 => {
            let buf = WeightBuf::<u8>::from_stage(rd, dev, vmm)?;
            let gs_row = rd.next_slice::<f32>(dev)?;
            Ok(NemoChonkDenseDev::Nvfp4 {
                buf,
                gs_row,
                ntiles: m.ntiles,
                k: m.k,
                n_valid: m.n_valid,
            })
        }
    }
}

fn write_conn(wr: &mut StageWriter, dev: &Arc<CudaDevice>, c: &WideConnDev) -> Result<()> {
    wr.write_slice(dev, &c.read_logit)?;
    wr.write_slice(dev, &c.write_logit)?;
    wr.write_slice(dev, &c.retention_logit)?;
    Ok(())
}

fn read_conn(rd: &mut StageReader, dev: &Arc<CudaDevice>) -> Result<WideConnDev> {
    Ok(WideConnDev {
        read_logit: rd.next_slice::<f32>(dev)?,
        write_logit: rd.next_slice::<f32>(dev)?,
        retention_logit: rd.next_slice::<f32>(dev)?,
    })
}

fn dsa_meta(d: &DsaMixerDev) -> DsaMeta {
    DsaMeta {
        w_qkv: dense_meta(&d.w_qkv),
        wo: dense_meta(&d.wo),
        indexer: d.indexer.as_ref().map(|ix| {
            (
                dense_meta(&ix.wq_b),
                dense_meta(&ix.wk),
                dense_meta(&ix.weights_proj),
            )
        }),
    }
}

fn write_dsa(wr: &mut StageWriter, dev: &Arc<CudaDevice>, d: &DsaMixerDev) -> Result<()> {
    write_dense(wr, dev, &d.w_qkv)?;
    write_dense(wr, dev, &d.wo)?;
    if let Some(ref ix) = d.indexer {
        wr.write_slice(dev, &ix.q_input_norm_w)?;
        wr.write_slice(dev, &ix.q_input_norm_b)?;
        wr.write_slice(dev, &ix.k_norm_w)?;
        wr.write_slice(dev, &ix.k_norm_b)?;
        write_dense(wr, dev, &ix.wq_b)?;
        write_dense(wr, dev, &ix.wk)?;
        write_dense(wr, dev, &ix.weights_proj)?;
    }
    Ok(())
}

fn read_dsa(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    m: &DsaMeta,
) -> Result<DsaMixerDev> {
    let w_qkv = read_dense(rd, dev, vmm, &m.w_qkv)?;
    let wo = read_dense(rd, dev, vmm, &m.wo)?;
    let indexer = if let Some((ref mq, ref mk, ref mw)) = m.indexer {
        Some(DsaIndexerDev {
            q_input_norm_w: rd.next_slice::<u16>(dev)?,
            q_input_norm_b: rd.next_slice::<u16>(dev)?,
            k_norm_w: rd.next_slice::<u16>(dev)?,
            k_norm_b: rd.next_slice::<u16>(dev)?,
            wq_b: read_dense(rd, dev, vmm, mq)?,
            wk: read_dense(rd, dev, vmm, mk)?,
            weights_proj: read_dense(rd, dev, vmm, mw)?,
        })
    } else {
        None
    };
    Ok(DsaMixerDev { w_qkv, wo, indexer })
}

fn moe_meta(m: &ShortcutMoeDev) -> ShortcutMoeMeta {
    let experts = match &m.experts {
        NemoChonkMoeWeightsDev::Mxfp4 { geom, .. } => MoeExpertsMeta::Mxfp4 {
            d_lat: geom.d_lat,
            d_exp: geom.d_exp,
            i0: geom.i0,
            ns: geom.ns,
        },
        NemoChonkMoeWeightsDev::Tfq5 {
            up_w_stride,
            dn_w_stride,
            up_rate_x2,
            down_rate_x2,
            moe_ns,
            ..
        } => MoeExpertsMeta::Tfq5 {
            up_w_stride: *up_w_stride,
            dn_w_stride: *dn_w_stride,
            up_rate_x2: *up_rate_x2,
            down_rate_x2: *down_rate_x2,
            moe_ns: *moe_ns,
        },
    };
    ShortcutMoeMeta {
        gate_w: dense_meta(&m.gate_w),
        down_proj: dense_meta(&m.down_proj),
        up_proj: dense_meta(&m.up_proj),
        experts,
        shared_w1: dense_meta(&m.shared_w1),
        shared_w2: dense_meta(&m.shared_w2),
    }
}

fn write_moe(wr: &mut StageWriter, dev: &Arc<CudaDevice>, m: &ShortcutMoeDev) -> Result<()> {
    write_dense(wr, dev, &m.gate_w)?;
    wr.write_slice(dev, &m.router_biases)?;
    write_dense(wr, dev, &m.down_proj)?;
    wr.write_slice(dev, &m.routed_norm)?;
    write_dense(wr, dev, &m.up_proj)?;
    match &m.experts {
        NemoChonkMoeWeightsDev::Mxfp4 { w1_mx1, w2_mx1, .. } => {
            w1_mx1.write_stage(wr, dev)?;
            w2_mx1.write_stage(wr, dev)?;
        }
        NemoChonkMoeWeightsDev::Tfq5 {
            up_w,
            down_w,
            up_scales,
            down_scales,
            up_su,
            up_sv,
            down_su,
            down_sv,
            ..
        } => {
            up_w.write_stage(wr, dev)?;
            down_w.write_stage(wr, dev)?;
            wr.write_slice(dev, up_scales)?;
            wr.write_slice(dev, down_scales)?;
            wr.write_slice(dev, up_su)?;
            wr.write_slice(dev, up_sv)?;
            wr.write_slice(dev, down_su)?;
            wr.write_slice(dev, down_sv)?;
        }
    }
    write_dense(wr, dev, &m.shared_w1)?;
    write_dense(wr, dev, &m.shared_w2)?;
    Ok(())
}

fn read_moe(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    meta: &ShortcutMoeMeta,
) -> Result<ShortcutMoeDev> {
    let gate_w = read_dense(rd, dev, vmm, &meta.gate_w)?;
    let router_biases = rd.next_slice::<f32>(dev)?;
    let down_proj = read_dense(rd, dev, vmm, &meta.down_proj)?;
    let routed_norm = rd.next_slice::<u16>(dev)?;
    let up_proj = read_dense(rd, dev, vmm, &meta.up_proj)?;
    let experts = match &meta.experts {
        MoeExpertsMeta::Mxfp4 { d_lat, d_exp, i0, ns } => NemoChonkMoeWeightsDev::Mxfp4 {
            w1_mx1: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
            w2_mx1: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
            geom: NemoChonkExpertGeom {
                d_lat: *d_lat,
                d_exp: *d_exp,
                i0: *i0,
                ns: *ns,
            },
            tier_layer: None,
            up_offs: None,
            dn_offs: None,
        },
        MoeExpertsMeta::Tfq5 {
            up_w_stride,
            dn_w_stride,
            up_rate_x2,
            down_rate_x2,
            moe_ns,
        } => NemoChonkMoeWeightsDev::Tfq5 {
            up_w: WeightBuf::<u32>::from_stage(rd, dev, vmm)?,
            down_w: WeightBuf::<u32>::from_stage(rd, dev, vmm)?,
            up_scales: rd.next_slice::<u16>(dev)?,
            down_scales: rd.next_slice::<u16>(dev)?,
            up_su: rd.next_slice::<u16>(dev)?,
            up_sv: rd.next_slice::<u16>(dev)?,
            down_su: rd.next_slice::<u16>(dev)?,
            down_sv: rd.next_slice::<u16>(dev)?,
            up_w_stride: *up_w_stride,
            dn_w_stride: *dn_w_stride,
            up_rate_x2: *up_rate_x2,
            down_rate_x2: *down_rate_x2,
            moe_ns: *moe_ns,
            tier_layer: None,
            up_word_offs: None,
            dn_word_offs: None,
        },
    };
    let shared_w1 = read_dense(rd, dev, vmm, &meta.shared_w1)?;
    let shared_w2 = read_dense(rd, dev, vmm, &meta.shared_w2)?;
    Ok(ShortcutMoeDev {
        gate_w,
        router_biases,
        down_proj,
        routed_norm,
        up_proj,
        experts,
        shared_w1,
        shared_w2,
    })
}

pub fn stage_fingerprint(
    dir: &Path,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    enable_mtp: bool,
    dense_dtype: NemoChonkDenseDtype,
    mtp_prec: NemoChonkMtpPrec,
) -> String {
    let words = [
        shard.world as u64,
        shard.rank as u64,
        shard.v0 as u64,
        shard.vn as u64,
        shard.e_first as u64,
        shard.n_local_experts as u64,
        shard.moe_i0 as u64,
        shard.moe_ns as u64,
    ];
    let pruned_suffix = if cfg.moe.pruned_block_widths.is_empty() {
        String::new()
    } else {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (&b, &w) in &cfg.moe.pruned_block_widths {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= w as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("_pr{}_{h:016x}", cfg.moe.pruned_block_widths.len())
    };
    let tag = format!(
        "nc_v4_{}_{}_mir{}_mtp{}_{}_{}{}",
        cfg.pack_kind.as_str(),
        shard.moe_layout.as_str(),
        u8::from(shard.ep_mirror),
        u8::from(enable_mtp),
        dense_dtype.as_str(),
        mtp_prec.as_str(),
        pruned_suffix
    );
    stage_cache::compute_fingerprint(dir, "nemochonk", &words, &tag)
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    enable_mtp: bool,
    dense_dtype: NemoChonkDenseDtype,
    mtp_prec: NemoChonkMtpPrec,
) -> Result<Option<NemoChonkModelDev>> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off || mode == StageMode::On {
        return Ok(None);
    }
    let fp = stage_fingerprint(dir, cfg, shard, enable_mtp, dense_dtype, mtp_prec);
    let path = stage_cache::stage_path("nemochonk", shard.world, shard.rank, &fp);
    let Some((meta, mut rd)) = StageReader::open::<NemoChonkStageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let res: Result<NemoChonkModelDev> = (|| {
        let vmm = VmmArena::new(dev).ok();
        let tfq5_tables = if meta.has_tfq5_tables {
            Some(NemoChonkTfq5TablesDev {
                lut_fp16: rd.next_slice::<u16>(dev)?,
                lut_e4m3: rd.next_slice::<u8>(dev)?,
            })
        } else {
            None
        };
        let tok_embeddings = WeightBuf::<u16>::from_stage(&mut rd, dev, vmm.as_ref())?;
        let readout_logit = rd.next_slice::<f32>(dev)?;
        let norm = rd.next_slice::<u16>(dev)?;
        let output = read_dense(&mut rd, dev, vmm.as_ref(), &meta.output)?;
        let draft_head = if let Some(ref dhm) = meta.draft_head {
            Some(NemoChonkDraftHeadDev {
                w4_buf: WeightBuf::<u8>::from_stage(&mut rd, dev, vmm.as_ref())?,
                gs_row: rd.next_slice::<f32>(dev)?,
                ntiles: dhm.ntiles,
                k: dhm.k,
                n_valid: dhm.n_valid,
                is_lloyd2: dhm.is_lloyd2,
            })
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(meta.blocks.len());
        for bm in &meta.blocks {
            let attn_conn = read_conn(&mut rd, dev)?;
            let attention_norm = rd.next_slice::<u16>(dev)?;
            let mixer = match &bm.mixer {
                MixerMeta::Gdp(gm) => MixerDev::Gdp(GdpMixerDev {
                    w_qkvz: read_dense(&mut rd, dev, vmm.as_ref(), &gm.w_qkvz)?,
                    w_ab: read_dense(&mut rd, dev, vmm.as_ref(), &gm.w_ab)?,
                    wo: read_dense(&mut rd, dev, vmm.as_ref(), &gm.wo)?,
                    q_conv1d: rd.next_slice::<u16>(dev)?,
                    k_conv1d: rd.next_slice::<u16>(dev)?,
                    v_conv1d: rd.next_slice::<u16>(dev)?,
                    a_log: rd.next_slice::<f32>(dev)?,
                    dt_bias: rd.next_slice::<f32>(dev)?,
                    o_norm: rd.next_slice::<u16>(dev)?,
                }),
                MixerMeta::Dsa(dm) => MixerDev::Dsa(read_dsa(&mut rd, dev, vmm.as_ref(), dm)?),
            };
            let ffn = match &bm.ffn {
                FfnMeta::None => FfnDev::None,
                FfnMeta::Dense { w1, w2 } => FfnDev::Dense {
                    conn: read_conn(&mut rd, dev)?,
                    ffn_norm: rd.next_slice::<u16>(dev)?,
                    w1: read_dense(&mut rd, dev, vmm.as_ref(), w1)?,
                    w2: read_dense(&mut rd, dev, vmm.as_ref(), w2)?,
                },
                FfnMeta::ShortcutMoe(sm) => FfnDev::ShortcutMoe {
                    conn: read_conn(&mut rd, dev)?,
                    ffn_norm: rd.next_slice::<u16>(dev)?,
                    shortcut_read_logit: rd.next_slice::<f32>(dev)?,
                    shortcut_pre_norm: rd.next_slice::<u16>(dev)?,
                    moe: read_moe(&mut rd, dev, vmm.as_ref(), sm)?,
                },
            };
            blocks.push(BlockDev {
                block_idx: bm.block_idx,
                mixer_ckpt_idx: bm.mixer_ckpt_idx,
                gdp_idx: bm.gdp_idx,
                dsa_idx: bm.dsa_idx,
                attn_conn,
                attention_norm,
                mixer,
                ffn,
            });
        }

        let mtp = if let Some(ref mtm) = meta.mtp {
            let norm_e = rd.next_slice::<u16>(dev)?;
            let norm_h = rd.next_slice::<u16>(dev)?;
            let linear = read_dense(&mut rd, dev, vmm.as_ref(), &mtm.linear)?;
            let attention_norm = rd.next_slice::<u16>(dev)?;
            let dsa = read_dsa(&mut rd, dev, vmm.as_ref(), &mtm.dsa)?;
            let ffn_norm = rd.next_slice::<u16>(dev)?;
            let shortcut_pre_norm = if mtm.has_shortcut_pre_norm {
                Some(rd.next_slice::<u16>(dev)?)
            } else {
                None
            };
            let moe = read_moe(&mut rd, dev, vmm.as_ref(), &mtm.moe)?;
            let out_norm = rd.next_slice::<u16>(dev)?;
            Some(MtpDev {
                norm_e,
                norm_h,
                linear,
                attention_norm,
                dsa,
                ffn_norm,
                shortcut_pre_norm,
                moe,
                out_norm,
            })
        } else {
            None
        };
        let (ep_slot_of_e, ep_owner_of_e, ep_mirror_of_e) = if shard.ep_mirror {
            (
                Some(dev.htod_sync_copy(&shard.slot_of_e)?),
                Some(dev.htod_sync_copy(&shard.owner_of_e)?),
                Some(dev.htod_sync_copy(&shard.mirror_of_e)?),
            )
        } else {
            (None, None, None)
        };
        rd.finish()?;
        crate::uma_mem::trim(dev);
        Ok(NemoChonkModelDev {
            cfg: cfg.clone(),
            shard: shard.clone(),
            dense_dtype,
            mtp_prec,
            vmm_arena: vmm,
            tfq5_tables,
            tok_embeddings,
            readout_logit,
            norm,
            output,
            draft_head,
            ep_slot_of_e,
            ep_owner_of_e,
            ep_mirror_of_e,
            blocks,
            mtp,
            total_weight_bytes: meta.total_weight_bytes,
            moe_tier: None,
            blob_tier: None,
        })
    })();

    match res {
        Ok(m) => {
            let gb = m.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let dt = t0.elapsed().as_secs_f64();
            crate::rprintln!(
                "[nemochonk] stage-cache HIT: {:.2} GiB in {:.2}s ({:.2} GB/s)",
                gb,
                dt,
                gb / dt.max(1e-6)
            );
            Ok(Some(m))
        }
        Err(e) => {
            crate::deprintln!("[nemochonk] stage-cache miss/corrupt ({e:#}); falling back to normal load");
            Ok(None)
        }
    }
}

pub fn save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    model: &NemoChonkModelDev,
) -> Result<()> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off {
        return Ok(());
    }
    let fp = stage_fingerprint(
        dir,
        &model.cfg,
        &model.shard,
        model.mtp.is_some(),
        model.dense_dtype,
        model.mtp_prec,
    );
    let path = stage_cache::stage_path("nemochonk", model.shard.world, model.shard.rank, &fp);
    if !stage_cache::has_headroom(path.parent().unwrap_or(Path::new("/")), model.total_weight_bytes) {
        return Ok(());
    }
    let blocks_meta: Vec<BlockMeta> = model
        .blocks
        .iter()
        .map(|b| BlockMeta {
            block_idx: b.block_idx,
            mixer_ckpt_idx: b.mixer_ckpt_idx,
            gdp_idx: b.gdp_idx,
            dsa_idx: b.dsa_idx,
            mixer: match &b.mixer {
                MixerDev::Gdp(g) => MixerMeta::Gdp(GdpMeta {
                    w_qkvz: dense_meta(&g.w_qkvz),
                    w_ab: dense_meta(&g.w_ab),
                    wo: dense_meta(&g.wo),
                }),
                MixerDev::Dsa(d) => MixerMeta::Dsa(dsa_meta(d)),
            },
            ffn: match &b.ffn {
                FfnDev::None => FfnMeta::None,
                FfnDev::Dense { w1, w2, .. } => FfnMeta::Dense {
                    w1: dense_meta(w1),
                    w2: dense_meta(w2),
                },
                FfnDev::ShortcutMoe { moe, .. } => FfnMeta::ShortcutMoe(moe_meta(moe)),
            },
        })
        .collect();
    let mtp_meta = model.mtp.as_ref().map(|mt| MtpMeta {
        linear: dense_meta(&mt.linear),
        dsa: dsa_meta(&mt.dsa),
        has_shortcut_pre_norm: mt.shortcut_pre_norm.is_some(),
        moe: moe_meta(&mt.moe),
    });
    let meta = NemoChonkStageMeta {
        has_tfq5_tables: model.tfq5_tables.is_some(),
        output: dense_meta(&model.output),
        draft_head: model.draft_head.as_ref().map(|dh| DraftHeadMeta {
            ntiles: dh.ntiles,
            k: dh.k,
            n_valid: dh.n_valid,
            is_lloyd2: dh.is_lloyd2,
        }),
        blocks: blocks_meta,
        mtp: mtp_meta,
        total_weight_bytes: model.total_weight_bytes,
    };

fn push_slice<T>(lens: &mut Vec<usize>, s: &cudarc::driver::CudaSlice<T>) {
    use cudarc::driver::DeviceSlice;
    lens.push(s.len() * std::mem::size_of::<T>());
}

fn push_wb<T>(lens: &mut Vec<usize>, w: &WeightBuf<T>) {
    lens.push(w.len() * std::mem::size_of::<T>());
}

fn plan_dense(lens: &mut Vec<usize>, d: &NemoChonkDenseDev) {
    match d {
        NemoChonkDenseDev::Bf12 { buf, esc_off, esc_kv, .. } => {
            push_wb(lens, buf);
            push_slice(lens, esc_off);
            push_slice(lens, esc_kv);
        }
        NemoChonkDenseDev::Bf16B32 { buf, .. } | NemoChonkDenseDev::Bf16 { buf, .. } => {
            push_wb(lens, buf);
        }
        NemoChonkDenseDev::Mxfp8 { buf, .. } => {
            push_wb(lens, buf);
        }
        NemoChonkDenseDev::Nvfp4 { buf, gs_row, .. } => {
            push_wb(lens, buf);
            push_slice(lens, gs_row);
        }
    }
}

fn plan_conn(lens: &mut Vec<usize>, c: &WideConnDev) {
    push_slice(lens, &c.read_logit);
    push_slice(lens, &c.write_logit);
    push_slice(lens, &c.retention_logit);
}

fn plan_dsa(lens: &mut Vec<usize>, d: &DsaMixerDev) {
    plan_dense(lens, &d.w_qkv);
    plan_dense(lens, &d.wo);
    if let Some(ref ix) = d.indexer {
        push_slice(lens, &ix.q_input_norm_w);
        push_slice(lens, &ix.q_input_norm_b);
        push_slice(lens, &ix.k_norm_w);
        push_slice(lens, &ix.k_norm_b);
        plan_dense(lens, &ix.wq_b);
        plan_dense(lens, &ix.wk);
        plan_dense(lens, &ix.weights_proj);
    }
}

fn plan_moe(lens: &mut Vec<usize>, m: &ShortcutMoeDev) {
    plan_dense(lens, &m.gate_w);
    push_slice(lens, &m.router_biases);
    plan_dense(lens, &m.down_proj);
    push_slice(lens, &m.routed_norm);
    plan_dense(lens, &m.up_proj);
    match &m.experts {
        NemoChonkMoeWeightsDev::Mxfp4 { w1_mx1, w2_mx1, .. } => {
            push_wb(lens, w1_mx1);
            push_wb(lens, w2_mx1);
        }
        NemoChonkMoeWeightsDev::Tfq5 {
            up_w, down_w, up_scales, down_scales, up_su, up_sv, down_su, down_sv, ..
        } => {
            push_wb(lens, up_w);
            push_wb(lens, down_w);
            push_slice(lens, up_scales);
            push_slice(lens, down_scales);
            push_slice(lens, up_su);
            push_slice(lens, up_sv);
            push_slice(lens, down_su);
            push_slice(lens, down_sv);
        }
    }
    plan_dense(lens, &m.shared_w1);
    plan_dense(lens, &m.shared_w2);
}

fn plan_blob_lens(model: &NemoChonkModelDev) -> Vec<usize> {
    let mut lens = Vec::with_capacity(1024);
    if let Some(ref tbl) = model.tfq5_tables {
        push_slice(&mut lens, &tbl.lut_fp16);
        push_slice(&mut lens, &tbl.lut_e4m3);
    }
    push_wb(&mut lens, &model.tok_embeddings);
    push_slice(&mut lens, &model.readout_logit);
    push_slice(&mut lens, &model.norm);
    plan_dense(&mut lens, &model.output);
    if let Some(ref dh) = model.draft_head {
        push_wb(&mut lens, &dh.w4_buf);
        push_slice(&mut lens, &dh.gs_row);
    }
    for b in &model.blocks {
        plan_conn(&mut lens, &b.attn_conn);
        push_slice(&mut lens, &b.attention_norm);
        match &b.mixer {
            MixerDev::Gdp(g) => {
                plan_dense(&mut lens, &g.w_qkvz);
                plan_dense(&mut lens, &g.w_ab);
                plan_dense(&mut lens, &g.wo);
                push_slice(&mut lens, &g.q_conv1d);
                push_slice(&mut lens, &g.k_conv1d);
                push_slice(&mut lens, &g.v_conv1d);
                push_slice(&mut lens, &g.a_log);
                push_slice(&mut lens, &g.dt_bias);
                push_slice(&mut lens, &g.o_norm);
            }
            MixerDev::Dsa(d) => plan_dsa(&mut lens, d),
        }
        match &b.ffn {
            FfnDev::None => {}
            FfnDev::Dense { conn, ffn_norm, w1, w2 } => {
                plan_conn(&mut lens, conn);
                push_slice(&mut lens, ffn_norm);
                plan_dense(&mut lens, w1);
                plan_dense(&mut lens, w2);
            }
            FfnDev::ShortcutMoe {
                conn, ffn_norm, shortcut_read_logit, shortcut_pre_norm, moe,
            } => {
                plan_conn(&mut lens, conn);
                push_slice(&mut lens, ffn_norm);
                push_slice(&mut lens, shortcut_read_logit);
                push_slice(&mut lens, shortcut_pre_norm);
                plan_moe(&mut lens, moe);
            }
        }
    }
    if let Some(ref mt) = model.mtp {
        push_slice(&mut lens, &mt.norm_e);
        push_slice(&mut lens, &mt.norm_h);
        plan_dense(&mut lens, &mt.linear);
        push_slice(&mut lens, &mt.attention_norm);
        plan_dsa(&mut lens, &mt.dsa);
        push_slice(&mut lens, &mt.ffn_norm);
        if let Some(ref spn) = mt.shortcut_pre_norm {
            push_slice(&mut lens, spn);
        }
        plan_moe(&mut lens, &mt.moe);
        push_slice(&mut lens, &mt.out_norm);
    }
    lens
}

    let blob_lens = plan_blob_lens(model);
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, blob_lens, true)? else {
        return Ok(());
    };
    if let Some(ref tbl) = model.tfq5_tables {
        wr.write_slice(dev, &tbl.lut_fp16)?;
        wr.write_slice(dev, &tbl.lut_e4m3)?;
    }
    model.tok_embeddings.write_stage(&mut wr, dev)?;
    wr.write_slice(dev, &model.readout_logit)?;
    wr.write_slice(dev, &model.norm)?;
    write_dense(&mut wr, dev, &model.output)?;
    if let Some(ref dh) = model.draft_head {
        dh.w4_buf.write_stage(&mut wr, dev)?;
        wr.write_slice(dev, &dh.gs_row)?;
    }
    for b in &model.blocks {
        write_conn(&mut wr, dev, &b.attn_conn)?;
        wr.write_slice(dev, &b.attention_norm)?;
        match &b.mixer {
            MixerDev::Gdp(g) => {
                write_dense(&mut wr, dev, &g.w_qkvz)?;
                write_dense(&mut wr, dev, &g.w_ab)?;
                write_dense(&mut wr, dev, &g.wo)?;
                wr.write_slice(dev, &g.q_conv1d)?;
                wr.write_slice(dev, &g.k_conv1d)?;
                wr.write_slice(dev, &g.v_conv1d)?;
                wr.write_slice(dev, &g.a_log)?;
                wr.write_slice(dev, &g.dt_bias)?;
                wr.write_slice(dev, &g.o_norm)?;
            }
            MixerDev::Dsa(d) => write_dsa(&mut wr, dev, d)?,
        }
        match &b.ffn {
            FfnDev::None => {}
            FfnDev::Dense {
                conn,
                ffn_norm,
                w1,
                w2,
            } => {
                write_conn(&mut wr, dev, conn)?;
                wr.write_slice(dev, ffn_norm)?;
                write_dense(&mut wr, dev, w1)?;
                write_dense(&mut wr, dev, w2)?;
            }
            FfnDev::ShortcutMoe {
                conn,
                ffn_norm,
                shortcut_read_logit,
                shortcut_pre_norm,
                moe,
            } => {
                write_conn(&mut wr, dev, conn)?;
                wr.write_slice(dev, ffn_norm)?;
                wr.write_slice(dev, shortcut_read_logit)?;
                wr.write_slice(dev, shortcut_pre_norm)?;
                write_moe(&mut wr, dev, moe)?;
            }
        }
    }
    if let Some(ref mt) = model.mtp {
        wr.write_slice(dev, &mt.norm_e)?;
        wr.write_slice(dev, &mt.norm_h)?;
        write_dense(&mut wr, dev, &mt.linear)?;
        wr.write_slice(dev, &mt.attention_norm)?;
        write_dsa(&mut wr, dev, &mt.dsa)?;
        wr.write_slice(dev, &mt.ffn_norm)?;
        if let Some(ref spn) = mt.shortcut_pre_norm {
            wr.write_slice(dev, spn)?;
        }
        write_moe(&mut wr, dev, &mt.moe)?;
        wr.write_slice(dev, &mt.out_norm)?;
    }
    wr.finish()?;
    Ok(())
}
