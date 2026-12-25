//! SM121a weight structures and parallel loader for Meta `Muse-Glimmer-1.5-30B`:
//!   - `PackFormat::ModelOptMixed`:
//!     - `embed_tokens` kept native NVFP4 (`EmbedTable::Nv4`, ~672 MB vs 2.69 GB BF16)
//!     - `qkvg` (`Q | K | V | Gate`) fused `W4A16_NVFP4` with per-tile `gs_tiles` + `o_proj`, `lm_head`
//!     - `mlp.{gate,up,down}_proj` with BOTH `W4A16` F128 (`M <= 32`) AND native SM121a `W4A4` `OMMA.SF.16864` (`M >= 33`)
//!   - `PackFormat::StockBf16`: lossless `Bf12B32` (-25% DRAM), raw `Bf16B32`, or 4/6-MSE `Nvfp4` via `--dense`
//!   - All layer norms converted to BF16-rounded zero-centered `bf16(w + 1.0)` gains held in FP32;
//!     final norm held in FP32 (`bf16(w + 0.0)`).

use crate::muse_glimmer::config::{MuseGlimmerConfig, PackFormat};
use crate::muse_glimmer::pack::{
    b32_pack_bf16, nv4_frag_into, nv4_omma_pack, pair_gate_up_tiles,
    quantize_bf16_to_nvfp4, slice_cols_2d, slice_rows, MusePack,
};
use crate::muse_glimmer::tp::shard::{Rank, HEAD_DIM};
use crate::bf12::{b32_pack_bf12, Bf12B32};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StockWeightMode {
    Bf12,
    Bf16,
    Nvfp4,
}

impl StockWeightMode {
    pub fn parse(v: Option<&str>) -> Result<Self> {
        let s = v.unwrap_or("").trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "auto" | "bf12" | "lossless" => Ok(Self::Bf12),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("muse_glimmer stock weights: expected bf12|bf16|nvfp4, got {other:?}"),
        }
    }

    pub fn parse_df2(v: Option<&str>) -> Result<Self> {
        let s = v.unwrap_or("").trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "auto" | "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            "bf12" | "lossless" => Ok(Self::Bf12),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            other => bail!("muse_glimmer df2 weights: expected auto|nvfp4|bf12|bf16, got {other:?}"),
        }
    }

    pub fn from_opts() -> Result<Self> {
        let raw = crate::opts::lookup("muse-stock-weights")
            .and_then(crate::opts::get)
            .unwrap_or_default();
        Self::parse(Some(&raw))
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4-46mse",
        }
    }
}

pub enum EmbedTable {
    Nv4 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        gs: f32,
        vocab: usize,
        hidden: usize,
    },
    Bf16(CudaSlice<u16>),
}

impl EmbedTable {
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w, s, .. } => (w.len() + s.len()) as u64,
            Self::Bf16(b) => (b.len() * 2) as u64,
        }
    }
}

pub enum LinearWeight {
    Nv4 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        gs_tiles: Option<CudaSlice<f32>>,
        gs_scalar: f32,
        omma: Option<(CudaSlice<u8>, CudaSlice<u8>)>,
        n: usize,
        k: usize,
    },
    Bf12 {
        w12: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        n: usize,
        k: usize,
    },
    Bf16B32 {
        w16: CudaSlice<u8>,
        n: usize,
        k: usize,
    },
}

impl LinearWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Nv4 { n, .. } | Self::Bf12 { n, .. } | Self::Bf16B32 { n, .. } => *n,
        }
    }
    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Nv4 { k, .. } | Self::Bf12 { k, .. } | Self::Bf16B32 { k, .. } => *k,
        }
    }
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w, s, gs_tiles, omma, .. } => {
                (w.len()
                    + s.len()
                    + gs_tiles.as_ref().map_or(0, |g| g.len() * 4)
                    + omma.as_ref().map_or(0, |(a, sf)| a.len() + sf.len())) as u64
            }
            Self::Bf12 { w12, esc_off, esc_kv, .. } => {
                (w12.len() + esc_off.len() * 4 + esc_kv.len() * 8) as u64
            }
            Self::Bf16B32 { w16, .. } => w16.len() as u64,
        }
    }
}

pub enum SwigluPairWeight {
    Nv4 {
        w13: CudaSlice<u8>,
        s13: CudaSlice<u8>,
        gs_gate: f32,
        gs_up: f32,
        gate_omma: Option<(CudaSlice<u8>, CudaSlice<u8>)>,
        up_omma: Option<(CudaSlice<u8>, CudaSlice<u8>)>,
        ni: usize,
        k: usize,
    },
    Bf12 {
        w12: CudaSlice<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        ni: usize,
        k: usize,
    },
    Bf16B32 {
        w16: CudaSlice<u8>,
        ni: usize,
        k: usize,
    },
}

impl SwigluPairWeight {
    #[inline]
    pub fn ni(&self) -> usize {
        match self {
            Self::Nv4 { ni, .. } | Self::Bf12 { ni, .. } | Self::Bf16B32 { ni, .. } => *ni,
        }
    }
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Nv4 { w13, s13, gate_omma, up_omma, .. } => {
                (w13.len()
                    + s13.len()
                    + gate_omma.as_ref().map_or(0, |(a, sf)| a.len() + sf.len())
                    + up_omma.as_ref().map_or(0, |(a, sf)| a.len() + sf.len())) as u64
            }
            Self::Bf12 { w12, esc_off, esc_kv, .. } => {
                (w12.len() + esc_off.len() * 4 + esc_kv.len() * 8) as u64
            }
            Self::Bf16B32 { w16, .. } => w16.len() as u64,
        }
    }
}

pub struct AttnWeights {
    pub qkvg: LinearWeight,
    pub o_proj: LinearWeight,
    pub input_norm: CudaSlice<f32>,
    pub post_attn_norm: CudaSlice<f32>,
}

pub struct MlpWeights {
    pub gu: SwigluPairWeight,
    pub down: LinearWeight,
    pub pre_ffn_norm: CudaSlice<f32>,
    pub post_ffn_norm: CudaSlice<f32>,
}

pub struct LayerWeights {
    pub attn: AttnWeights,
    pub mlp: MlpWeights,
}

pub struct ModelWeights {
    pub embed: EmbedTable,
    pub norm: CudaSlice<f32>,
    pub lm_head: LinearWeight,
    pub layers: Vec<LayerWeights>,
    pub inv_freq: CudaSlice<f32>,
    pub q_to_kvh: CudaSlice<i32>,
    pub device_bytes: u64,
}

pub(crate) fn upload_nv4_linear(
    dev: &Arc<CudaDevice>,
    codes: &[u8],
    scales: &[u8],
    gs_tiles: Option<&[f32]>,
    gs_scalar: f32,
    n: usize,
    k: usize,
    with_omma: bool,
) -> Result<LinearWeight> {
    ensure!(n % 16 == 0 && k % 64 == 0, "muse nv4 linear [{n}, {k}] must be 16x64 aligned");
    let mut w = vec![0u8; codes.len()];
    let mut s = vec![0u8; scales.len()];
    nv4_frag_into(codes, scales, n, k, &mut w, &mut s);
    let gt = match gs_tiles {
        Some(g) => Some(dev.htod_sync_copy(g)?),
        None => None,
    };
    let omma = if with_omma {
        let (a, sf) = nv4_omma_pack(codes, scales, n, k);
        Some((dev.htod_sync_copy(&a)?, dev.htod_sync_copy(&sf)?))
    } else {
        None
    };
    Ok(LinearWeight::Nv4 {
        w: dev.htod_sync_copy(&w)?,
        s: dev.htod_sync_copy(&s)?,
        gs_tiles: gt,
        gs_scalar,
        omma,
        n,
        k,
    })
}

pub(crate) fn upload_nv4_swiglu(
    dev: &Arc<CudaDevice>,
    cg: &[u8],
    sg: &[u8],
    gs_gate: f32,
    cu: &[u8],
    su: &[u8],
    gs_up: f32,
    ni: usize,
    k: usize,
    with_omma: bool,
) -> Result<SwigluPairWeight> {
    ensure!(ni % 16 == 0 && k % 64 == 0, "muse nv4 swiglu [{ni}, {k}] must be 16x64 aligned");
    let c13 = pair_gate_up_tiles(cg, cu, ni, k / 2);
    let s13_rm = pair_gate_up_tiles(sg, su, ni, k / 16);
    let mut w13 = vec![0u8; c13.len()];
    let mut s13 = vec![0u8; s13_rm.len()];
    nv4_frag_into(&c13, &s13_rm, 2 * ni, k, &mut w13, &mut s13);
    let (gate_omma, up_omma) = if with_omma {
        let (ga, gsf) = nv4_omma_pack(cg, sg, ni, k);
        let (ua, usf) = nv4_omma_pack(cu, su, ni, k);
        (
            Some((dev.htod_sync_copy(&ga)?, dev.htod_sync_copy(&gsf)?)),
            Some((dev.htod_sync_copy(&ua)?, dev.htod_sync_copy(&usf)?)),
        )
    } else {
        (None, None)
    };
    Ok(SwigluPairWeight::Nv4 {
        w13: dev.htod_sync_copy(&w13)?,
        s13: dev.htod_sync_copy(&s13)?,
        gs_gate,
        gs_up,
        gate_omma,
        up_omma,
        ni,
        k,
    })
}

pub(crate) fn upload_bf_linear(
    dev: &Arc<CudaDevice>,
    bits: &[u16],
    n: usize,
    k: usize,
    mode: StockWeightMode,
) -> Result<LinearWeight> {
    match mode {
        StockWeightMode::Bf12 => {
            let p: Bf12B32 = b32_pack_bf12(bits, n, k);
            Ok(LinearWeight::Bf12 {
                w12: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                eb: p.e_base,
                n,
                k,
            })
        }
        StockWeightMode::Bf16 => {
            let b32 = b32_pack_bf16(bits, n, k);
            Ok(LinearWeight::Bf16B32 { w16: dev.htod_sync_copy(&b32)?, n, k })
        }
        StockWeightMode::Nvfp4 => {
            let (codes, scales, gs) = quantize_bf16_to_nvfp4(bits, n, k);
            upload_nv4_linear(dev, &codes, &scales, None, gs, n, k, true)
        }
    }
}

pub(crate) fn upload_bf_swiglu(
    dev: &Arc<CudaDevice>,
    gate_u16: &[u16],
    up_u16: &[u16],
    ni: usize,
    k: usize,
    mode: StockWeightMode,
) -> Result<SwigluPairWeight> {
    match mode {
        StockWeightMode::Bf12 => {
            let paired = pair_gate_up_tiles(gate_u16, up_u16, ni, k);
            let p = b32_pack_bf12(&paired, 2 * ni, k);
            Ok(SwigluPairWeight::Bf12 {
                w12: dev.htod_sync_copy(&p.buf)?,
                esc_off: dev.htod_sync_copy(&p.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                eb: p.e_base,
                ni,
                k,
            })
        }
        StockWeightMode::Bf16 => {
            let paired = pair_gate_up_tiles(gate_u16, up_u16, ni, k);
            let b32 = b32_pack_bf16(&paired, 2 * ni, k);
            Ok(SwigluPairWeight::Bf16B32 { w16: dev.htod_sync_copy(&b32)?, ni, k })
        }
        StockWeightMode::Nvfp4 => {
            let (cg, sg, gsg) = quantize_bf16_to_nvfp4(gate_u16, ni, k);
            let (cu, su, gsu) = quantize_bf16_to_nvfp4(up_u16, ni, k);
            upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k, true)
        }
    }
}

fn read_nv4_row_band(
    pack: &MusePack,
    prefix: &str,
    r0: usize,
    r1: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (codes, scales, gs, n, k) = pack.read_nvfp4_raw(prefix)?;
    if pack.presliced || (r0 == 0 && r1 == n) {
        ensure!(n == r1 - r0, "{prefix}: expected {} rows, got {n}", r1 - r0);
        return Ok((codes, scales, gs, n, k));
    }
    let rn = r1 - r0;
    Ok((
        slice_rows(&codes, r0, rn, k / 2),
        slice_rows(&scales, r0, rn, k / 16),
        gs,
        rn,
        k,
    ))
}

fn read_nv4_col_band(
    pack: &MusePack,
    prefix: &str,
    c0: usize,
    c1: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (codes, scales, gs, n, k) = pack.read_nvfp4_raw(prefix)?;
    if pack.presliced || (c0 == 0 && c1 == k) {
        ensure!(k == c1 - c0, "{prefix}: expected {} cols, got {k}", c1 - c0);
        return Ok((codes, scales, gs, n, k));
    }
    Ok((
        slice_cols_2d(&codes, n, k / 2, c0 / 2, c1 / 2),
        slice_cols_2d(&scales, n, k / 16, c0 / 16, c1 / 16),
        gs,
        n,
        c1 - c0,
    ))
}

fn read_bf_row_band(pack: &MusePack, prefix: &str, r0: usize, r1: usize) -> Result<(Vec<u16>, usize, usize)> {
    let wname = format!("{prefix}.weight");
    let wr = pack.st.get(&wname)?;
    let (n, k) = (wr.shape[0], wr.shape[1]);
    let bits = pack.read_bf16_u16(&wname)?;
    if pack.presliced || (r0 == 0 && r1 == n) {
        ensure!(n == r1 - r0, "{wname}: expected {} rows, got {n}", r1 - r0);
        return Ok((bits, n, k));
    }
    let rn = r1 - r0;
    Ok((slice_rows(&bits, r0, rn, k), rn, k))
}

fn read_bf_col_band(pack: &MusePack, prefix: &str, c0: usize, c1: usize) -> Result<(Vec<u16>, usize, usize)> {
    let wname = format!("{prefix}.weight");
    let wr = pack.st.get(&wname)?;
    let (n, k) = (wr.shape[0], wr.shape[1]);
    let bits = pack.read_bf16_u16(&wname)?;
    if pack.presliced || (c0 == 0 && c1 == k) {
        ensure!(k == c1 - c0, "{wname}: expected {} cols, got {k}", c1 - c0);
        return Ok((bits, n, k));
    }
    Ok((slice_cols_2d(&bits, n, k, c0, c1), n, c1 - c0))
}

fn read_f32_gain(pack: &MusePack, name: &str, delta_offset: f32) -> Result<Vec<f32>> {
    Ok(pack
        .read_f32_with_offset(name, delta_offset)?
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_f32())
        .collect())
}

fn load_layer(
    dev: &Arc<CudaDevice>,
    pack: &MusePack,
    layer: usize,
    rank: &Rank,
    cfg: &MuseGlimmerConfig,
    stock_mode: StockWeightMode,
) -> Result<LayerWeights> {
    let p = format!("model.language_model.layers.{layer}");
    let input_norm = dev.htod_sync_copy(&read_f32_gain(pack, &format!("{p}.input_layernorm.weight"), 1.0)?)?;
    let post_attn_norm = dev.htod_sync_copy(&read_f32_gain(pack, &format!("{p}.post_attention_layernorm.weight"), 1.0)?)?;
    let pre_ffn_norm = dev.htod_sync_copy(&read_f32_gain(pack, &format!("{p}.pre_feedforward_layernorm.weight"), 1.0)?)?;
    let post_ffn_norm = dev.htod_sync_copy(&read_f32_gain(pack, &format!("{p}.post_feedforward_layernorm.weight"), 1.0)?)?;

    let q0 = rank.h0 * HEAD_DIM;
    let q1 = (rank.h0 + rank.nh) * HEAD_DIM;
    let k0 = rank.kv0 * HEAD_DIM;
    let k1 = (rank.kv0 + rank.nkv) * HEAD_DIM;

    let (qkvg, o_proj) = if cfg.pack_format == PackFormat::ModelOptMixed {
        let (cq, sq, gsq, nq_rows, h) = read_nv4_row_band(pack, &format!("{p}.self_attn.q_proj"), q0, q1)?;
        let (ck, sk, gsk, nkv_rows, _) = read_nv4_row_band(pack, &format!("{p}.self_attn.k_proj"), k0, k1)?;
        let (cv, sv, gsv, _, _) = read_nv4_row_band(pack, &format!("{p}.self_attn.v_proj"), k0, k1)?;
        let (cg, sg, gsg, _, _) = read_nv4_row_band(pack, &format!("{p}.self_attn.gate_proj"), q0, q1)?;
        let mut c_qkvg = Vec::with_capacity(cq.len() + ck.len() + cv.len() + cg.len());
        let mut s_qkvg = Vec::with_capacity(sq.len() + sk.len() + sv.len() + sg.len());
        c_qkvg.extend_from_slice(&cq);
        c_qkvg.extend_from_slice(&ck);
        c_qkvg.extend_from_slice(&cv);
        c_qkvg.extend_from_slice(&cg);
        s_qkvg.extend_from_slice(&sq);
        s_qkvg.extend_from_slice(&sk);
        s_qkvg.extend_from_slice(&sv);
        s_qkvg.extend_from_slice(&sg);
        let n_qkvg = nq_rows + 2 * nkv_rows + nq_rows;
        let mut gs_tiles = Vec::with_capacity(n_qkvg / 16);
        gs_tiles.extend(std::iter::repeat_n(gsq, nq_rows / 16));
        gs_tiles.extend(std::iter::repeat_n(gsk, nkv_rows / 16));
        gs_tiles.extend(std::iter::repeat_n(gsv, nkv_rows / 16));
        gs_tiles.extend(std::iter::repeat_n(gsg, nq_rows / 16));
        let (co, so, gso, no, ko) = read_nv4_col_band(pack, &format!("{p}.self_attn.o_proj"), q0, q1)?;
        (
            upload_nv4_linear(dev, &c_qkvg, &s_qkvg, Some(&gs_tiles), gsq, n_qkvg, h, false)?,
            upload_nv4_linear(dev, &co, &so, None, gso, no, ko, false)?,
        )
    } else {
        let (bq, nq_rows, h) = read_bf_row_band(pack, &format!("{p}.self_attn.q_proj"), q0, q1)?;
        let (bk, nkv_rows, _) = read_bf_row_band(pack, &format!("{p}.self_attn.k_proj"), k0, k1)?;
        let (bv, _, _) = read_bf_row_band(pack, &format!("{p}.self_attn.v_proj"), k0, k1)?;
        let (bg, _, _) = read_bf_row_band(pack, &format!("{p}.self_attn.gate_proj"), q0, q1)?;
        let mut b_qkvg = Vec::with_capacity(bq.len() + bk.len() + bv.len() + bg.len());
        b_qkvg.extend_from_slice(&bq);
        b_qkvg.extend_from_slice(&bk);
        b_qkvg.extend_from_slice(&bv);
        b_qkvg.extend_from_slice(&bg);
        let n_qkvg = nq_rows + 2 * nkv_rows + nq_rows;
        let (bo, no, ko) = read_bf_col_band(pack, &format!("{p}.self_attn.o_proj"), q0, q1)?;
        (
            upload_bf_linear(dev, &b_qkvg, n_qkvg, h, stock_mode)?,
            upload_bf_linear(dev, &bo, no, ko, stock_mode)?,
        )
    };

    let (gu, down) = if cfg.pack_format == PackFormat::ModelOptMixed {
        let (cg, sg, gsg, ni, k) = read_nv4_row_band(pack, &format!("{p}.mlp.gate_proj"), rank.d0, rank.d1)?;
        let (cu, su, gsu, _, _) = read_nv4_row_band(pack, &format!("{p}.mlp.up_proj"), rank.d0, rank.d1)?;
        let (cd, sd, gsd, n_dn, k_dn) = read_nv4_col_band(pack, &format!("{p}.mlp.down_proj"), rank.d0, rank.d1)?;
        (
            upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k, true)?,
            upload_nv4_linear(dev, &cd, &sd, None, gsd, n_dn, k_dn, true)?,
        )
    } else {
        let (bg, ni, k) = read_bf_row_band(pack, &format!("{p}.mlp.gate_proj"), rank.d0, rank.d1)?;
        let (bu, _, _) = read_bf_row_band(pack, &format!("{p}.mlp.up_proj"), rank.d0, rank.d1)?;
        let (bd, n_dn, k_dn) = read_bf_col_band(pack, &format!("{p}.mlp.down_proj"), rank.d0, rank.d1)?;
        (
            upload_bf_swiglu(dev, &bg, &bu, ni, k, stock_mode)?,
            upload_bf_linear(dev, &bd, n_dn, k_dn, stock_mode)?,
        )
    };

    Ok(LayerWeights {
        attn: AttnWeights { qkvg, o_proj, input_norm, post_attn_norm },
        mlp: MlpWeights { gu, down, pre_ffn_norm, post_ffn_norm },
    })
}

impl ModelWeights {
    pub fn load(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: &Rank,
        stock_mode: StockWeightMode,
        n_layers_limit: Option<usize>,
        use_stage_cache: bool,
    ) -> Result<(Self, MuseGlimmerConfig)> {
        let pack = MusePack::open(dir)?;
        let cfg = pack.cfg.clone();
        let nl = n_layers_limit.unwrap_or(cfg.text.num_hidden_layers).min(cfg.text.num_hidden_layers);

        if use_stage_cache && nl == cfg.text.num_hidden_layers {
            if let Some(cached) = super::stage::try_load(dev, dir, &cfg, rank, stock_mode)? {
                return Ok((cached, cfg));
            }
        }

        let t0 = std::time::Instant::now();
        let embed = if cfg.pack_format == PackFormat::ModelOptMixed {
            let (codes, scales, gs, vocab, hidden) =
                pack.read_nvfp4_raw("model.language_model.embed_tokens")?;
            EmbedTable::Nv4 {
                w: dev.htod_sync_copy(&codes)?,
                s: dev.htod_sync_copy(&scales)?,
                gs,
                vocab,
                hidden,
            }
        } else {
            EmbedTable::Bf16(dev.htod_sync_copy(&pack.read_bf16_u16("model.language_model.embed_tokens.weight")?)?)
        };

        // Final norm is standard non-delta RMSNorm (`offset = 0.0`).
        let norm = dev.htod_sync_copy(&read_f32_gain(&pack, "model.language_model.norm.weight", 0.0)?)?;
        let lm_head = if cfg.pack_format == PackFormat::ModelOptMixed {
            let (c, s, gs, vn, k) = read_nv4_row_band(&pack, "lm_head", rank.v0, rank.v0 + rank.vn)?;
            upload_nv4_linear(dev, &c, &s, None, gs, vn, k, false)?
        } else {
            let (bits, vn, k) = read_bf_row_band(&pack, "lm_head", rank.v0, rank.v0 + rank.vn)?;
            upload_bf_linear(dev, &bits, vn, k, stock_mode)?
        };

        // Parallel layer packing / upload (bound worker threads safely across CudaDevice).
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(8).min(nl.max(1));
        let layers: Vec<LayerWeights> = std::thread::scope(|sc| -> Result<Vec<LayerWeights>> {
            let per = nl.div_ceil(nthreads);
            let mut handles = Vec::new();
            let pack_ref = &pack;
            let cfg_ref = &cfg;
            for tid in 0..nthreads {
                let l0 = tid * per;
                let l1 = (l0 + per).min(nl);
                if l0 >= l1 {
                    break;
                }
                let dev_c = dev.clone();
                handles.push(sc.spawn(move || -> Result<Vec<LayerWeights>> {
                    dev_c.bind_to_thread()?;
                    let mut chunk = Vec::with_capacity(l1 - l0);
                    for l in l0..l1 {
                        chunk.push(load_layer(&dev_c, pack_ref, l, rank, cfg_ref, stock_mode)?);
                    }
                    Ok(chunk)
                }));
            }
            let mut all = Vec::with_capacity(nl);
            for h in handles {
                let chunk = h.join().map_err(|_| anyhow::anyhow!("muse_glimmer weight loader thread panicked"))??;
                all.extend(chunk);
            }
            Ok(all)
        })?;

        let inv_freq = dev.htod_sync_copy(&cfg.text.inv_freq_64())?;
        let q_to_kvh = dev.htod_sync_copy(&rank.q_to_local_kvh)?;

        let mut device_bytes = embed.device_bytes()
            + ((norm.len() + inv_freq.len() + q_to_kvh.len()) * 4) as u64
            + lm_head.device_bytes();
        for lw in &layers {
            device_bytes += ((lw.attn.input_norm.len()
                + lw.attn.post_attn_norm.len()
                + lw.mlp.pre_ffn_norm.len()
                + lw.mlp.post_ffn_norm.len())
                * 4) as u64;
            device_bytes += lw.attn.qkvg.device_bytes()
                + lw.attn.o_proj.device_bytes()
                + lw.mlp.gu.device_bytes()
                + lw.mlp.down.device_bytes();
        }

        let mw = Self { embed, norm, lm_head, layers, inv_freq, q_to_kvh, device_bytes };
        if nl == cfg.text.num_hidden_layers {
            let fmt_lbl = match cfg.pack_format {
                PackFormat::ModelOptMixed => "nvfp4-w4a4mlp",
                PackFormat::StockBf16 => stock_mode.label(),
            };
            crate::boot_report::notice(&format!(
                "Muse-Glimmer weights loaded on rank {}/{} ({}, {:.2} GB GPU in {:.2}s)",
                rank.rank,
                rank.world,
                fmt_lbl,
                device_bytes as f64 / 1e9,
                t0.elapsed().as_secs_f64(),
            ));
            if use_stage_cache {
                let _ = super::stage::try_save(dev, dir, &cfg, rank, stock_mode, &mw);
            }
        }
        Ok((mw, cfg))
    }
}
