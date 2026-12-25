//! Native SM121a `DFlash2DraftModel` speculative assistant for Meta `Muse-Glimmer-1.5-30B`:
//!   - Supports BOTH `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`W4A16_NVFP4`) and
//!     `Muse-Glimmer-1.5-30B-assistant` (`Bf12B32` / `Bf16B32` / `Nvfp4`).
//!   - Shares `embed_tokens` (raw gather without `tok_norm`) and `lm_head` with the target `GpuModel`.
//!   - Full TP support (`TP = 1, 2, 3, 4, 6, 8`): backbone sharded on `TP = 2, 4, 8` (all-reduce before
//!     `conv2` finish), replicated on `TP = 3, 6`, with 2-bit draft `lm_head` screening + sparse exact
//!     rescoring + GPU cross-rank Top-16 merge inside a single CUDA Graph on `TP = 1..8`!
//!   - Supports solo (`block = 16`), packed multi-lane batched drafting (`c = 2..8`, `ST-SPEC-030`),
//!     and `GaaD` grammar-guided step-0 candidate masking (`schema_row0`) at BOTH `T == 0` AND `T > 0`.

use crate::fp4l::pack::Dt;
use crate::muse_glimmer::config::{MuseDFlash2Config, PackFormat};
use crate::muse_glimmer::gpu::weights::{
    upload_bf_linear, upload_bf_swiglu, upload_nv4_linear, upload_nv4_swiglu, LinearWeight,
    StockWeightMode, SwigluPairWeight,
};
use crate::muse_glimmer::gpu::{dp, KArgs, MuseKernels};
use crate::muse_glimmer::model::{GpuModel, Work};
use crate::muse_glimmer::pack::{slice_cols_2d, slice_rows, MuseDFlash2Pack};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const DF2_RING_CAP: usize = 4096;
pub const DF2_MAX_SPLITS: usize = 8;
pub const MAX_DF2_LANES: usize = 8;
pub const MAX_DF2_ROWS: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct Df2Shard {
    pub rank: usize,
    pub world: usize,
    pub backbone_sharded: bool,
    pub h0: usize,
    pub nh: usize,
    pub kv0: usize,
    pub nkv: usize,
    pub d0: usize,
    pub d1: usize,
}

impl Df2Shard {
    fn compute(cfg: &MuseDFlash2Config, rank: usize, world: usize) -> Self {
        let nh_tot = cfg.num_attention_heads;
        let nkv_tot = cfg.num_key_value_heads;
        let ni_tot = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let backbone_sharded = world > 1
            && nh_tot % world == 0
            && nkv_tot % world == 0
            && ni_tot % world == 0
            && (ni_tot / world) % 64 == 0
            && ((nh_tot / world) * hd) % 64 == 0;
        if backbone_sharded {
            let nh = nh_tot / world;
            let nkv = nkv_tot / world;
            let ni = ni_tot / world;
            Self {
                rank,
                world,
                backbone_sharded: true,
                h0: rank * nh,
                nh,
                kv0: rank * nkv,
                nkv,
                d0: rank * ni,
                d1: (rank + 1) * ni,
            }
        } else {
            Self {
                rank,
                world,
                backbone_sharded: false,
                h0: 0,
                nh: nh_tot,
                kv0: 0,
                nkv: nkv_tot,
                d0: 0,
                d1: ni_tot,
            }
        }
    }

    #[inline]
    pub fn ni(&self) -> usize {
        self.d1 - self.d0
    }
}

pub struct LmHead2Bit {
    pub w2: CudaSlice<u8>,
    pub s2: CudaSlice<u8>,
    pub ntiles: usize,
    pub k: usize,
    pub vn: usize,
    pub v0: usize,
}

impl LmHead2Bit {
    fn build(dev: &Arc<CudaDevice>, g: &GpuModel) -> Result<Option<Self>> {
        let k = g.w.lm_head.k();
        let vn = g.rank.vn;
        if k % 128 != 0 || vn < 768 {
            return Ok(None);
        }
        let ntiles = vn.div_ceil(16);
        let kb = k / 128;
        let w2 = dev.alloc_zeros::<u8>(ntiles * kb * 512)?;
        let s2 = dev.alloc_zeros::<u8>(ntiles * kb * 128)?;
        let kerns = MuseKernels::global(dev)?;
        match &g.w.lm_head {
            LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, .. } => {
                kerns.launch(
                    "mg_df2_build_lmhead_2bit_nv4",
                    ((ntiles as u32).div_ceil(4), kb as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w))
                        .v(dp(s))
                        .v(gs_tiles.as_ref().map_or(0u64, dp))
                        .v(*gs_scalar)
                        .v(dp(&w2))
                        .v(dp(&s2))
                        .v(ntiles as i32)
                        .v(k as i32),
                )?;
            }
            LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } => {
                kerns.launch(
                    "mg_df2_build_lmhead_2bit_bf12",
                    (ntiles as u32, kb as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w12))
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*eb)
                        .v(dp(&w2))
                        .v(dp(&s2))
                        .v(ntiles as i32)
                        .v(k as i32),
                )?;
            }
            LinearWeight::Bf16B32 { w16, .. } => {
                kerns.launch(
                    "mg_df2_build_lmhead_2bit_bf16_b32",
                    (ntiles as u32, kb as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w16))
                        .v(dp(&w2))
                        .v(dp(&s2))
                        .v(ntiles as i32)
                        .v(k as i32),
                )?;
            }
        }
        kerns.sync()?;
        Ok(Some(Self { w2, s2, ntiles, k, vn, v0: g.rank.v0 }))
    }

    pub fn device_bytes(&self) -> u64 {
        (self.w2.len() + self.s2.len()) as u64
    }
}

pub struct Df2Layer {
    pub in_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub attn_base: CudaSlice<f32>,
    pub mlp_base: CudaSlice<f32>,
    pub attn_kp: LinearWeight,
    pub mlp_kp: LinearWeight,
    pub kv: LinearWeight,
    pub qkv: LinearWeight,
    pub o_proj: LinearWeight,
    pub gu: SwigluPairWeight,
    pub down: LinearWeight,
}

pub struct Df2Lane {
    pub pos: usize,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
    pub hidraft: Option<crate::hidraft::HidraftRingArchive>,
}

pub struct Df2Snap {
    pub pos: usize,
    pub ring_cap: usize,
    pub sliding_window: usize,
    pub nkv: usize,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
}

impl Df2Snap {
    pub fn bytes(&self) -> u64 {
        (self.kc.iter().chain(self.vc.iter()).map(|s| s.len() * 2).sum::<usize>()) as u64
    }
}

pub struct Df2Work {
    pub ctx_fc: CudaSlice<u16>,
    pub ctx_th: CudaSlice<u16>,
    pub ctx_kv: CudaSlice<u16>,
    pub d_ctx_p0: CudaSlice<i32>,
    pub d_blk_ids: CudaSlice<u32>,
    pub d_meta: CudaSlice<u32>,
    pub d_lane_p0: CudaSlice<u32>,
    pub d_kc_ptrs: CudaSlice<u64>,
    pub d_vc_ptrs: CudaSlice<u64>,
    pub d_schema_row0: CudaSlice<u32>,
    pub schema_nw: usize,
    pub h: CudaSlice<u16>,
    pub x_bf16: CudaSlice<u16>,
    pub conv_bf16: CudaSlice<u16>,
    pub sub_bf16: CudaSlice<u16>,
    pub delta_f32: CudaSlice<f32>,
    pub dyn_attn: CudaSlice<f32>,
    pub dyn_mlp: CudaSlice<f32>,
    pub qkv_bf16: CudaSlice<u16>,
    pub q_bf16: CudaSlice<u16>,
    pub bk_bf16: CudaSlice<u16>,
    pub bv_bf16: CudaSlice<u16>,
    pub attn_bf16: CudaSlice<u16>,
    pub part_o: CudaSlice<f32>,
    pub part_lse: CudaSlice<f32>,
    pub din_bf16: CudaSlice<u16>,
    pub logits: CudaSlice<f32>,
    pub hp_out: CudaSlice<f32>,
    pub cand_ids: CudaSlice<i32>,
    pub cand_vals: CudaSlice<f32>,
    pub cand_out_ids: CudaSlice<i32>,
    pub top_vals: CudaSlice<f32>,
    pub top_ids: CudaSlice<i32>,
    pub tp_ag: CudaSlice<f32>,
    pub out_toks: CudaSlice<u32>,
    pub out_cands: CudaSlice<u32>,
    pub out_q: CudaSlice<f32>,
}

pub struct Df2Draft {
    pub toks: Vec<u32>,
    pub q_cands: Vec<Vec<(u32, f32)>>,
    pub captured_graph: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Df2GraphKey {
    n_lanes: usize,
    blk_len: usize,
    n_splits: i32,
    use_schema: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CommitGraphKey {
    lane_kc0: u64,
    taps_ptr: u64,
    rows: usize,
}

struct Df2GraphExec {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    last_used: u64,
}
unsafe impl Send for Df2GraphExec {}
unsafe impl Sync for Df2GraphExec {}

impl Drop for Df2GraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

struct LruGraphCache<K: Eq + Hash + Copy> {
    map: HashMap<K, Df2GraphExec>,
    tick: u64,
    cap: usize,
}

impl<K: Eq + Hash + Copy> LruGraphCache<K> {
    fn new(cap: usize) -> Self {
        Self { map: HashMap::new(), tick: 0, cap: cap.max(8) }
    }
    fn get(&mut self, key: &K) -> Option<sys::CUgraphExec> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(key).map(|g| {
            g.last_used = t;
            g.exec
        })
    }
    fn insert(&mut self, key: K, mut g: Df2GraphExec) {
        if self.map.len() >= self.cap && !self.map.contains_key(&key) {
            if let Some(v) = self.map.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| *k) {
                self.map.remove(&v);
            }
        }
        self.tick += 1;
        g.last_used = self.tick;
        self.map.insert(key, g);
    }
}

pub struct MuseDFlash2 {
    pub dev: Arc<CudaDevice>,
    pub cfg: MuseDFlash2Config,
    pub shard: Df2Shard,
    pub block: usize,
    pub graphs_enabled: bool,
    pub fc: LinearWeight,
    pub hidden_norm: CudaSlice<u16>,
    pub norm: CudaSlice<u16>,
    pub hp: LinearWeight,
    pub pred_cb: CudaSlice<u16>,
    pub succ_cb: CudaSlice<u16>,
    pub inv_freq: CudaSlice<f32>,
    pub lm_head_2bit: Option<LmHead2Bit>,
    pub layers: Vec<Df2Layer>,
    pub device_bytes: u64,
    graphs: Mutex<LruGraphCache<Df2GraphKey>>,
    commit_graphs: Mutex<LruGraphCache<CommitGraphKey>>,
}

fn load_linear_df2_band(
    dev: &Arc<CudaDevice>,
    pack: &MuseDFlash2Pack,
    prefix: &str,
    stock_mode: StockWeightMode,
    row_band: Option<(usize, usize)>,
    col_band: Option<(usize, usize)>,
) -> Result<LinearWeight> {
    let wname = format!("{prefix}.weight");
    let wr = pack.st.get(&wname)?;
    match wr.dtype {
        Dt::U8 => {
            let (mut codes, mut scales, gs, mut n, mut k) = pack.read_nvfp4_raw(prefix)?;
            if let Some((r0, r1)) = row_band {
                let rn = r1 - r0;
                codes = slice_rows(&codes, r0, rn, k / 2);
                scales = slice_rows(&scales, r0, rn, k / 16);
                n = rn;
            } else if let Some((c0, c1)) = col_band {
                codes = slice_cols_2d(&codes, n, k / 2, c0 / 2, c1 / 2);
                scales = slice_cols_2d(&scales, n, k / 16, c0 / 16, c1 / 16);
                k = c1 - c0;
            }
            upload_nv4_linear(dev, &codes, &scales, None, gs, n, k, false)
        }
        Dt::Bf16 | Dt::F16 | Dt::F32 => {
            let (mut n, mut k) = (wr.shape[0], wr.shape[1]);
            let mut bits = pack.read_bf16_u16(&wname)?;
            if let Some((r0, r1)) = row_band {
                let rn = r1 - r0;
                bits = slice_rows(&bits, r0, rn, k);
                n = rn;
            } else if let Some((c0, c1)) = col_band {
                bits = slice_cols_2d(&bits, n, k, c0, c1);
                k = c1 - c0;
            }
            upload_bf_linear(dev, &bits, n, k, stock_mode)
        }
        other => bail!("dflash2 linear {prefix}: unsupported dtype {other:?}"),
    }
}

fn load_qkv_and_kv_df2(
    dev: &Arc<CudaDevice>,
    pack: &MuseDFlash2Pack,
    p: &str,
    stock_mode: StockWeightMode,
    shard: &Df2Shard,
    hd: usize,
) -> Result<(LinearWeight, LinearWeight)> {
    let q0 = shard.h0 * hd;
    let qn = shard.nh * hd;
    let kv0 = shard.kv0 * hd;
    let kvn = shard.nkv * hd;
    let wr = pack.st.get(&format!("{p}.q_proj.weight"))?;
    if wr.dtype == Dt::U8 {
        let (mut cq, mut sq, gsq, nq_tot, k) = pack.read_nvfp4_raw(&format!("{p}.q_proj"))?;
        let (mut ck, mut sk, gsk, nkv_tot, _) = pack.read_nvfp4_raw(&format!("{p}.k_proj"))?;
        let (mut cv, mut sv, gsv, _, _) = pack.read_nvfp4_raw(&format!("{p}.v_proj"))?;
        if shard.backbone_sharded {
            cq = slice_rows(&cq, q0, qn, k / 2);
            sq = slice_rows(&sq, q0, qn, k / 16);
            ck = slice_rows(&ck, kv0, kvn, k / 2);
            sk = slice_rows(&sk, kv0, kvn, k / 16);
            cv = slice_rows(&cv, kv0, kvn, k / 2);
            sv = slice_rows(&sv, kv0, kvn, k / 16);
        } else {
            ensure!(nq_tot == qn && nkv_tot == kvn, "df2 qkv head mismatch");
        }

        let mut kv_codes = Vec::with_capacity(ck.len() + cv.len());
        let mut kv_scales = Vec::with_capacity(sk.len() + sv.len());
        kv_codes.extend_from_slice(&ck);
        kv_codes.extend_from_slice(&cv);
        kv_scales.extend_from_slice(&sk);
        kv_scales.extend_from_slice(&sv);
        let n_kv = 2 * kvn;
        let mut gs_kv = Vec::with_capacity(n_kv / 16);
        gs_kv.extend(std::iter::repeat_n(gsk, kvn / 16));
        gs_kv.extend(std::iter::repeat_n(gsv, kvn / 16));
        let kv_lin = upload_nv4_linear(dev, &kv_codes, &kv_scales, Some(&gs_kv), gsk, n_kv, k, false)?;

        let mut codes = Vec::with_capacity(cq.len() + kv_codes.len());
        let mut scales = Vec::with_capacity(sq.len() + kv_scales.len());
        codes.extend_from_slice(&cq);
        codes.extend_from_slice(&kv_codes);
        scales.extend_from_slice(&sq);
        scales.extend_from_slice(&kv_scales);
        let n = qn + n_kv;
        let mut gs_tiles = Vec::with_capacity(n / 16);
        gs_tiles.extend(std::iter::repeat_n(gsq, qn / 16));
        gs_tiles.extend_from_slice(&gs_kv);
        let qkv_lin = upload_nv4_linear(dev, &codes, &scales, Some(&gs_tiles), gsq, n, k, false)?;
        Ok((kv_lin, qkv_lin))
    } else {
        let mut q = pack.read_bf16_u16(&format!("{p}.q_proj.weight"))?;
        let mut k_w = pack.read_bf16_u16(&format!("{p}.k_proj.weight"))?;
        let mut v = pack.read_bf16_u16(&format!("{p}.v_proj.weight"))?;
        let k = wr.shape[1];
        if shard.backbone_sharded {
            q = slice_rows(&q, q0, qn, k);
            k_w = slice_rows(&k_w, kv0, kvn, k);
            v = slice_rows(&v, kv0, kvn, k);
        }
        let mut kv_all = Vec::with_capacity(k_w.len() + v.len());
        kv_all.extend_from_slice(&k_w);
        kv_all.extend_from_slice(&v);
        let kv_lin = upload_bf_linear(dev, &kv_all, 2 * kvn, k, stock_mode)?;
        let mut all = Vec::with_capacity(q.len() + kv_all.len());
        all.extend_from_slice(&q);
        all.extend_from_slice(&kv_all);
        let qkv_lin = upload_bf_linear(dev, &all, qn + 2 * kvn, k, stock_mode)?;
        Ok((kv_lin, qkv_lin))
    }
}

fn load_swiglu_df2(
    dev: &Arc<CudaDevice>,
    pack: &MuseDFlash2Pack,
    p: &str,
    stock_mode: StockWeightMode,
    shard: &Df2Shard,
) -> Result<SwigluPairWeight> {
    let wr = pack.st.get(&format!("{p}.gate_proj.weight"))?;
    let ni = shard.ni();
    if wr.dtype == Dt::U8 {
        let (mut cg, mut sg, gsg, _, k) = pack.read_nvfp4_raw(&format!("{p}.gate_proj"))?;
        let (mut cu, mut su, gsu, _, _) = pack.read_nvfp4_raw(&format!("{p}.up_proj"))?;
        if shard.backbone_sharded {
            cg = slice_rows(&cg, shard.d0, ni, k / 2);
            sg = slice_rows(&sg, shard.d0, ni, k / 16);
            cu = slice_rows(&cu, shard.d0, ni, k / 2);
            su = slice_rows(&su, shard.d0, ni, k / 16);
        }
        upload_nv4_swiglu(dev, &cg, &sg, gsg, &cu, &su, gsu, ni, k, false)
    } else {
        let mut bg = pack.read_bf16_u16(&format!("{p}.gate_proj.weight"))?;
        let mut bu = pack.read_bf16_u16(&format!("{p}.up_proj.weight"))?;
        let k = wr.shape[1];
        if shard.backbone_sharded {
            bg = slice_rows(&bg, shard.d0, ni, k);
            bu = slice_rows(&bu, shard.d0, ni, k);
        }
        upload_bf_swiglu(dev, &bg, &bu, ni, k, stock_mode)
    }
}

#[inline]
fn df2_splits(pos: usize) -> i32 {
    if pos < 128 {
        1
    } else if pos < 512 {
        4
    } else {
        DF2_MAX_SPLITS as i32
    }
}

impl MuseDFlash2 {
    pub fn load(dir: &Path, g: &GpuModel, stock_mode: StockWeightMode) -> Result<Self> {
        let kerns = MuseKernels::global(&g.dev)?;
        let pack = MuseDFlash2Pack::open(dir)?;
        let cfg = pack.cfg.clone();
        ensure!(cfg.vocab_size == g.cfg.text.vocab_size, "df2 vocab mismatch");
        ensure!(cfg.hidden_size == g.cfg.text.hidden_size, "df2 hidden mismatch");
        let dev = g.dev.clone();
        let shard = Df2Shard::compute(&cfg, g.rank.rank, g.rank.world);
        let hd = cfg.head_dim;

        let fc = load_linear_df2_band(&dev, &pack, "fc", stock_mode, None, None)?;
        let hidden_norm = dev.htod_sync_copy(&pack.read_bf16_u16("hidden_norm.weight")?)?;
        let norm = dev.htod_sync_copy(&pack.read_bf16_u16("norm.weight")?)?;
        let hp = load_linear_df2_band(
            &dev,
            &pack,
            "candidate_selector.hidden_projection",
            stock_mode,
            None,
            None,
        )?;
        let pred_cb = dev.htod_sync_copy(&pack.read_bf16_u16("candidate_selector.predecessor_codebook")?)?;
        let succ_cb = dev.htod_sync_copy(&pack.read_bf16_u16("candidate_selector.successor_codebook")?)?;

        let o_col = shard.backbone_sharded.then_some((shard.h0 * hd, (shard.h0 + shard.nh) * hd));
        let d_col = shard.backbone_sharded.then_some((shard.d0, shard.d1));

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let (kv, qkv) = load_qkv_and_kv_df2(&dev, &pack, &format!("{p}.self_attn"), stock_mode, &shard, hd)?;
            layers.push(Df2Layer {
                in_norm: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.input_layernorm.weight"))?)?,
                post_norm: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.post_attention_layernorm.weight"))?)?,
                q_norm: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.self_attn.k_norm.weight"))?)?,
                attn_base: dev.htod_sync_copy(&pack.st.plain_f32(&format!("{p}.attention_conv.base_kernel"))?)?,
                mlp_base: dev.htod_sync_copy(&pack.st.plain_f32(&format!("{p}.mlp_conv.base_kernel"))?)?,
                attn_kp: load_linear_df2_band(&dev, &pack, &format!("{p}.attention_conv.kernel_projection"), stock_mode, None, None)?,
                mlp_kp: load_linear_df2_band(&dev, &pack, &format!("{p}.mlp_conv.kernel_projection"), stock_mode, None, None)?,
                kv,
                qkv,
                o_proj: load_linear_df2_band(&dev, &pack, &format!("{p}.self_attn.o_proj"), stock_mode, None, o_col)?,
                gu: load_swiglu_df2(&dev, &pack, &format!("{p}.mlp"), stock_mode, &shard)?,
                down: load_linear_df2_band(&dev, &pack, &format!("{p}.mlp.down_proj"), stock_mode, None, d_col)?,
            });
        }

        let half = cfg.head_dim / 2;
        let inv_vec: Vec<f32> = (0..half)
            .map(|i| (1.0f64 / cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64)) as f32)
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_vec)?;
        let lm_head_2bit = LmHead2Bit::build(&dev, g)?;

        let mut bytes = fc.device_bytes()
            + hp.device_bytes()
            + lm_head_2bit.as_ref().map_or(0, LmHead2Bit::device_bytes)
            + ((hidden_norm.len() + norm.len() + pred_cb.len() + succ_cb.len()) * 2 + inv_freq.len() * 4) as u64;
        for lw in &layers {
            bytes += ((lw.in_norm.len() + lw.post_norm.len() + lw.q_norm.len() + lw.k_norm.len()) * 2
                + (lw.attn_base.len() + lw.mlp_base.len()) * 4) as u64
                + lw.attn_kp.device_bytes()
                + lw.mlp_kp.device_bytes()
                + lw.kv.device_bytes()
                + lw.qkv.device_bytes()
                + lw.o_proj.device_bytes()
                + lw.gu.device_bytes()
                + lw.down.device_bytes();
        }
        let fmt_lbl = match cfg.pack_format {
            PackFormat::ModelOptMixed => "nvfp4",
            PackFormat::StockBf16 => stock_mode.label(),
        };
        if shard.rank == 0 {
            crate::boot_report::notice(&format!(
                "Muse-Glimmer DFlash-2 assistant loaded ({}, {}L block={}, tp_shard={} [Q={} KV={} I={}], {:.2} GB GPU{})",
                fmt_lbl,
                cfg.num_hidden_layers,
                cfg.block_size,
                shard.backbone_sharded,
                shard.nh,
                shard.nkv,
                shard.ni(),
                bytes as f64 / 1e9,
                if lm_head_2bit.is_some() { ", 2-bit head" } else { "" },
            ));
        }
        let _ = kerns;
        Ok(Self {
            dev,
            shard,
            block: cfg.block_size,
            graphs_enabled: g.graphs_enabled,
            cfg,
            fc,
            hidden_norm,
            norm,
            hp,
            pred_cb,
            succ_cb,
            inv_freq,
            lm_head_2bit,
            layers,
            device_bytes: bytes,
            graphs: Mutex::new(LruGraphCache::new(64)),
            commit_graphs: Mutex::new(LruGraphCache::new(32)),
        })
    }

    pub fn new_work(&self, g: &GpuModel) -> Result<Df2Work> {
        let m_max = crate::muse_glimmer::model::MAX_CHUNK;
        let d = self.cfg.hidden_size;
        let nh = self.shard.nh;
        let nkv = self.shard.nkv;
        let ni = self.shard.ni();
        let hd = self.cfg.head_dim;
        let nl = self.layers.len();
        let ng = d / self.cfg.conv_group_size;
        let schema_nw = self.cfg.vocab_size.div_ceil(32);
        let max_rows = MAX_DF2_ROWS;
        let max_lanes = MAX_DF2_LANES;
        let logit_cols = if self.lm_head_2bit.is_some() {
            g.rank.vn.max(1)
        } else {
            g.rank.vn.max(self.cfg.vocab_size)
        };
        Ok(Df2Work {
            ctx_fc: self.dev.alloc_zeros::<u16>(m_max * d)?,
            ctx_th: self.dev.alloc_zeros::<u16>(m_max * d)?,
            ctx_kv: self.dev.alloc_zeros::<u16>(m_max * 2 * nkv * hd)?,
            d_ctx_p0: self.dev.alloc_zeros::<i32>(1)?,
            d_blk_ids: self.dev.alloc_zeros::<u32>(max_rows)?,
            d_meta: self.dev.alloc_zeros::<u32>(max_lanes * 6)?,
            d_lane_p0: self.dev.alloc_zeros::<u32>(max_lanes)?,
            d_kc_ptrs: self.dev.alloc_zeros::<u64>(nl * max_lanes)?,
            d_vc_ptrs: self.dev.alloc_zeros::<u64>(nl * max_lanes)?,
            d_schema_row0: self.dev.alloc_zeros::<u32>(max_lanes * schema_nw)?,
            schema_nw,
            h: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            x_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            conv_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            sub_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            delta_f32: self.dev.alloc_zeros::<f32>(max_rows * d)?,
            dyn_attn: self.dev.alloc_zeros::<f32>(max_rows * 2 * self.cfg.conv_kernel_size * ng)?,
            dyn_mlp: self.dev.alloc_zeros::<f32>(max_rows * 2 * self.cfg.conv_kernel_size * ng)?,
            qkv_bf16: self.dev.alloc_zeros::<u16>(max_rows * (nh + 2 * nkv) * hd)?,
            q_bf16: self.dev.alloc_zeros::<u16>(max_rows * nh * hd)?,
            bk_bf16: self.dev.alloc_zeros::<u16>(max_rows * nkv * hd)?,
            bv_bf16: self.dev.alloc_zeros::<u16>(max_rows * nkv * hd)?,
            attn_bf16: self.dev.alloc_zeros::<u16>(max_rows * nh * hd)?,
            part_o: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * max_rows * nh * hd)?,
            part_lse: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * max_rows * nh * 2)?,
            din_bf16: self.dev.alloc_zeros::<u16>(max_rows * ni)?,
            logits: self.dev.alloc_zeros::<f32>(max_rows * logit_cols)?,
            hp_out: self.dev.alloc_zeros::<f32>(max_rows * self.cfg.selector_rank)?,
            cand_ids: self.dev.alloc_zeros::<i32>(max_rows * 768)?,
            cand_vals: self.dev.alloc_zeros::<f32>(max_rows * 768)?,
            cand_out_ids: self.dev.alloc_zeros::<i32>(max_rows * 768)?,
            top_vals: self.dev.alloc_zeros::<f32>(max_rows * 64)?,
            top_ids: self.dev.alloc_zeros::<i32>(max_rows * 64)?,
            tp_ag: self.dev.alloc_zeros::<f32>(g.rank.world.max(1) * max_rows * 32)?,
            out_toks: self.dev.alloc_zeros::<u32>(max_rows)?,
            out_cands: self.dev.alloc_zeros::<u32>(max_rows * 16)?,
            out_q: self.dev.alloc_zeros::<f32>(max_rows * 16)?,
        })
    }

    pub fn estimate_lanes_bytes(&self, n_lanes: usize, _max_seq_len: usize) -> u64 {
        let per_lane = self.layers.len() * DF2_RING_CAP * self.shard.nkv * self.cfg.head_dim * 4;
        (n_lanes.max(1) * per_lane) as u64
    }

    pub fn new_lane_with_ctx(&self, lane_idx: usize, max_seq_len: usize) -> Result<Df2Lane> {
        let elems = DF2_RING_CAP * self.shard.nkv * self.cfg.head_dim;
        let mut kc = Vec::with_capacity(self.layers.len());
        let mut vc = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            kc.push(self.dev.alloc_zeros::<u16>(elems)?);
            vc.push(self.dev.alloc_zeros::<u16>(elems)?);
        }
        let sw = self.cfg.sliding_window.max(2048);
        let bytes_per_tok = self.layers.len() * self.shard.nkv * (self.cfg.head_dim * 2 + 4);
        let cap = crate::hidraft::archive_cap_for_slot(max_seq_len, lane_idx, bytes_per_tok);
        let hidraft = if cap > 0 {
            crate::hidraft::HidraftRingArchive::new(
                &self.dev,
                1,
                self.layers.len(),
                self.shard.nkv,
                self.cfg.head_dim,
                cap,
                sw,
                crate::hidraft::window_plan(sw),
            )?
        } else {
            None
        };
        Ok(Df2Lane { pos: 0, kc, vc, hidraft })
    }

    pub fn new_lanes_with_ctx(&self, n_lanes: usize, max_seq_len: usize) -> Result<Vec<Df2Lane>> {
        (0..n_lanes.max(1)).map(|i| self.new_lane_with_ctx(i, max_seq_len)).collect()
    }

    pub fn new_snap(&self) -> Result<Df2Snap> {
        let elems = DF2_RING_CAP * self.shard.nkv * self.cfg.head_dim;
        let mut kc = Vec::with_capacity(self.layers.len());
        let mut vc = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            kc.push(self.dev.alloc_zeros::<u16>(elems)?);
            vc.push(self.dev.alloc_zeros::<u16>(elems)?);
        }
        Ok(Df2Snap {
            pos: 0,
            ring_cap: DF2_RING_CAP,
            sliding_window: self.cfg.sliding_window,
            nkv: self.shard.nkv,
            kc,
            vc,
        })
    }

    pub fn snap_save(&self, lane: &Df2Lane, snap: &mut Df2Snap) -> Result<()> {
        let k = MuseKernels::global(&self.dev)?;
        let slots = lane.pos.min(DF2_RING_CAP);
        let bytes = slots * self.shard.nkv * self.cfg.head_dim * 2;
        if bytes > 0 {
            for li in 0..self.layers.len() {
                k.dtod_async(dp(&snap.kc[li]), dp(&lane.kc[li]), bytes)?;
                k.dtod_async(dp(&snap.vc[li]), dp(&lane.vc[li]), bytes)?;
            }
        }
        snap.pos = lane.pos;
        Ok(())
    }

    pub fn snap_restore(&self, lane: &mut Df2Lane, snap: &Df2Snap, pos: usize) -> Result<()> {
        let k = MuseKernels::global(&self.dev)?;
        let slots = snap.pos.min(DF2_RING_CAP);
        let bytes = slots * self.shard.nkv * self.cfg.head_dim * 2;
        if bytes > 0 {
            for li in 0..self.layers.len() {
                k.dtod_async(dp(&lane.kc[li]), dp(&snap.kc[li]), bytes)?;
                k.dtod_async(dp(&lane.vc[li]), dp(&snap.vc[li]), bytes)?;
            }
        }
        lane.pos = pos;
        if let Some(ref mut hd) = lane.hidraft {
            if pos == 0 { hd.reset_lane(0); } else { hd.mark_incomplete(0); }
        }
        Ok(())
    }

    pub fn copy_lane(&self, src: &Df2Lane, dst: &mut Df2Lane, pos: usize) -> Result<()> {
        let k = MuseKernels::global(&self.dev)?;
        let slots = pos.min(src.pos).min(DF2_RING_CAP);
        let bytes = slots * self.shard.nkv * self.cfg.head_dim * 2;
        if bytes > 0 {
            for li in 0..self.layers.len() {
                k.dtod_async(dp(&dst.kc[li]), dp(&src.kc[li]), bytes)?;
                k.dtod_async(dp(&dst.vc[li]), dp(&src.vc[li]), bytes)?;
            }
        }
        dst.pos = pos;
        if let Some(ref mut hd) = dst.hidraft {
            if pos == 0 { hd.reset_lane(0); } else { hd.mark_incomplete(0); }
        }
        Ok(())
    }

    pub fn read_final_h_f32(&self, dfw: &Df2Work) -> Result<Vec<f32>> {
        let k = MuseKernels::global(&self.dev)?;
        k.sync()?;
        let mut raw = vec![0u16; self.block * self.cfg.hidden_size];
        k.dtoh_into(dp(&dfw.x_bf16), &mut raw)?;
        Ok(raw.into_iter().map(|u| half::bf16::from_bits(u).to_f32()).collect())
    }

    fn launch_commit_ctx_ops_dyn(
        &self,
        k: &MuseKernels,
        dfw: &Df2Work,
        lane: &Df2Lane,
        taps_ptr: u64,
        rows: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let nkv = self.shard.nkv;
        let eps = self.cfg.rms_norm_eps;
        k.linear_gemm(&self.fc, taps_ptr, dp(&dfw.ctx_fc), 0, rows, 0, None, false)?;
        k.rmsnorm_bf16w(dp(&dfw.ctx_fc), dp(&self.hidden_norm), dp(&dfw.ctx_th), rows, d, eps)?;
        for (li, lw) in self.layers.iter().enumerate() {
            k.linear_gemm(&lw.kv, dp(&dfw.ctx_th), dp(&dfw.ctx_kv), 0, rows, 0, None, false)?;
            k.launch(
                "mg_df2_ctx_kv_write_dyn",
                ((2 * nkv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.ctx_kv))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&lane.kc[li]))
                    .v(dp(&lane.vc[li]))
                    .v(rows as i32)
                    .v(nkv as i32)
                    .v(DF2_RING_CAP as i32)
                    .v(dp(&dfw.d_ctx_p0))
                    .v(eps),
            )?;
        }
        Ok(())
    }

    pub fn commit_ctx_from_ptr(
        &self,
        dfw: &mut Df2Work,
        lane: &mut Df2Lane,
        taps_ptr: u64,
        rows: usize,
        p0: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let d = self.cfg.hidden_size;
        let nkv = self.shard.nkv;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let k = MuseKernels::global(&self.dev)?;

        if lane.hidraft.is_none() {
            k.htod_async(&[p0 as i32], dp(&dfw.d_ctx_p0))?;
            let can_graph = self.graphs_enabled && rows <= 16;
            let ckey = CommitGraphKey { lane_kc0: dp(&lane.kc[0]), taps_ptr, rows };
            let cached = if can_graph { self.commit_graphs.lock().unwrap().get(&ckey) } else { None };
            if let Some(exec) = cached {
                k.bind_ctx()?;
                let r = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "df2 commit cuGraphLaunch: {r:?}");
            } else if can_graph {
                k.sync()?;
                k.bind_ctx()?;
                let st = k.stream.get();
                if unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) }
                    == sys::CUresult::CUDA_SUCCESS
                {
                    let res = self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows);
                    let mut graph: sys::CUgraph = std::ptr::null_mut();
                    let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                    if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                        if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                            == sys::CUresult::CUDA_SUCCESS
                            && !exec.is_null()
                        {
                            let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                            ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "df2 commit cuGraphLaunch first: {r_l:?}");
                            self.commit_graphs.lock().unwrap().insert(ckey, Df2GraphExec { graph, exec, last_used: 0 });
                        } else {
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                            self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
                        }
                    } else {
                        if !graph.is_null() {
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                        }
                        self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
                    }
                } else {
                    self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
                }
            } else {
                self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
            }
            lane.pos = p0 + rows;
            return Ok(());
        }

        k.linear_gemm(&self.fc, taps_ptr, dp(&dfw.ctx_fc), 0, rows, 0, None, false)?;
        k.rmsnorm_bf16w(dp(&dfw.ctx_fc), dp(&self.hidden_norm), dp(&dfw.ctx_th), rows, d, eps)?;
        for (li, lw) in self.layers.iter().enumerate() {
            k.linear_gemm(&lw.kv, dp(&dfw.ctx_th), dp(&dfw.ctx_kv), 0, rows, 0, None, false)?;
            if let Some(ref mut hd_ring) = lane.hidraft {
                let k_ptr = dp(&dfw.ctx_kv);
                let v_ptr = k_ptr + (nkv * hd * 2) as u64;
                let stride = 2 * nkv * hd;
                hd_ring.archive_layer_kv(
                    &self.dev,
                    k.stream.get(),
                    li,
                    rows,
                    k_ptr,
                    v_ptr,
                    stride,
                    stride,
                    crate::hidraft::HidraftDtype::Bf16,
                    dp(&lw.k_norm),
                    crate::hidraft::HidraftNormDtype::Bf16,
                    0,
                    0,
                    p0,
                    0,
                    eps,
                )?;
            }
            k.launch(
                "mg_df2_ctx_kv_write",
                ((2 * nkv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.ctx_kv))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&lane.kc[li]))
                    .v(dp(&lane.vc[li]))
                    .v(rows as i32)
                    .v(nkv as i32)
                    .v(DF2_RING_CAP as i32)
                    .v(p0 as i32)
                    .v(eps),
            )?;
        }
        lane.pos = p0 + rows;
        Ok(())
    }

    pub fn commit_ctx(&self, ws: &Work, dfw: &mut Df2Work, lane: &mut Df2Lane, rows: usize, p0: usize) -> Result<()> {
        self.commit_ctx_from_ptr(dfw, lane, dp(&ws.df2_taps), rows, p0)?;
        let scored = ws.hidraft_scored_rows.load(std::sync::atomic::Ordering::Relaxed);
        if scored > 0 {
            if let (Some(ref trk), Some(ref mut hd)) = (ws.hidraft.as_ref(), lane.hidraft.as_mut()) {
                let k = MuseKernels::global(&self.dev)?;
                let n = rows.min(scored);
                let commits: Vec<(i32, usize)> = (0..n).map(|r| (r as i32, 0usize)).collect();
                hd.commit_scores(&self.dev, k.stream.get(), trk.stage_ptr(), trk.page_stride, &commits)?;
            }
        }
        Ok(())
    }

    /// Batched context commit for `(lane_idx, tap_row_off, rows, p0)` slices stored contiguously in `ws.df2_taps`.
    pub fn commit_ctx_batched_slices(
        &self,
        ws: &Work,
        dfw: &mut Df2Work,
        dfl: &mut [Df2Lane],
        slices: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        let mut tot_rows = 0usize;
        let mut contiguous = true;
        for &(_, row_off, rows, _) in slices {
            if rows == 0 {
                continue;
            }
            if row_off != tot_rows {
                contiguous = false;
            }
            tot_rows += rows;
        }
        if tot_rows == 0 {
            return Ok(());
        }
        let tap_stride = (self.cfg.tap_concat_dim() * 2) as u64;
        if !contiguous || tot_rows > crate::muse_glimmer::model::MAX_CHUNK {
            let base = dp(&ws.df2_taps);
            for &(lid, row_off, rows, p0) in slices {
                if rows == 0 {
                    continue;
                }
                self.commit_ctx_from_ptr(dfw, &mut dfl[lid], base + (row_off as u64) * tap_stride, rows, p0)?;
                if rows == 1 {
                    self.commit_hidraft_row(ws, &mut dfl[lid], row_off)?;
                }
            }
            return Ok(());
        }

        let k = MuseKernels::global(&self.dev)?;
        let d = self.cfg.hidden_size;
        let nkv = self.shard.nkv;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let kv_row_bytes = (2 * nkv * hd * 2) as u64;

        k.linear_gemm(&self.fc, dp(&ws.df2_taps), dp(&dfw.ctx_fc), 0, tot_rows, 0, None, false)?;
        k.rmsnorm_bf16w(dp(&dfw.ctx_fc), dp(&self.hidden_norm), dp(&dfw.ctx_th), tot_rows, d, eps)?;
        let kv_base = dp(&dfw.ctx_kv);
        for (li, lw) in self.layers.iter().enumerate() {
            k.linear_gemm(&lw.kv, dp(&dfw.ctx_th), kv_base, 0, tot_rows, 0, None, false)?;
            for &(lid, row_off, rows, p0) in slices {
                if rows == 0 {
                    continue;
                }
                let src_ptr = kv_base + (row_off as u64) * kv_row_bytes;
                let lane = &mut dfl[lid];
                if let Some(ref mut hd_ring) = lane.hidraft {
                    let v_ptr = src_ptr + (nkv * hd * 2) as u64;
                    let stride = 2 * nkv * hd;
                    hd_ring.archive_layer_kv(
                        &self.dev,
                        k.stream.get(),
                        li,
                        rows,
                        src_ptr,
                        v_ptr,
                        stride,
                        stride,
                        crate::hidraft::HidraftDtype::Bf16,
                        dp(&lw.k_norm),
                        crate::hidraft::HidraftNormDtype::Bf16,
                        0,
                        0,
                        p0,
                        0,
                        eps,
                    )?;
                }
                k.launch(
                    "mg_df2_ctx_kv_write",
                    ((2 * nkv) as u32, rows as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(src_ptr)
                        .v(dp(&lw.k_norm))
                        .v(dp(&self.inv_freq))
                        .v(dp(&lane.kc[li]))
                        .v(dp(&lane.vc[li]))
                        .v(rows as i32)
                        .v(nkv as i32)
                        .v(DF2_RING_CAP as i32)
                        .v(p0 as i32)
                        .v(eps),
                )?;
            }
        }
        let scored = ws.hidraft_scored_rows.load(std::sync::atomic::Ordering::Relaxed);
        for &(lid, row_off, rows, p0) in slices {
            if rows == 0 {
                continue;
            }
            dfl[lid].pos = p0 + rows;
            if scored > row_off {
                if let (Some(ref trk), Some(ref mut hd_ring)) = (ws.hidraft.as_ref(), dfl[lid].hidraft.as_mut()) {
                    let n = rows.min(scored - row_off);
                    let commits: Vec<(i32, usize)> = (0..n).map(|r| ((row_off + r) as i32, 0usize)).collect();
                    hd_ring.commit_scores(&self.dev, k.stream.get(), trk.stage_ptr(), trk.page_stride, &commits)?;
                }
            }
        }
        Ok(())
    }

    pub fn commit_hidraft_row(&self, ws: &Work, lane: &mut Df2Lane, stage_col: usize) -> Result<()> {
        let scored = ws.hidraft_scored_rows.load(std::sync::atomic::Ordering::Relaxed);
        if stage_col < scored {
            if let (Some(ref trk), Some(ref mut hd)) = (ws.hidraft.as_ref(), lane.hidraft.as_mut()) {
                let k = MuseKernels::global(&self.dev)?;
                hd.commit_scores(&self.dev, k.stream.get(), trk.stage_ptr(), trk.page_stride, &[(stage_col as i32, 0)])?;
            }
        }
        Ok(())
    }

    fn launch_backbone_ops(
        &self,
        k: &MuseKernels,
        g: &GpuModel,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        n_splits: i32,
    ) -> Result<()> {
        let b_tot = n_lanes * blk_len;
        let d = self.cfg.hidden_size;
        let nh = self.shard.nh;
        let nkv = self.shard.nkv;
        let hd = self.cfg.head_dim;
        let gs = self.cfg.conv_group_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let sw = self.cfg.sliding_window as i32;
        let is_causal = 0i32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let tp = g.tp.as_ref().filter(|_| self.shard.backbone_sharded);

        // Raw token embeddings (shares `target.embed_tokens`, no `tok_norm`).
        k.embed_raw(&g.w.embed, dp(&dfw.d_blk_ids), dp(&dfw.h), b_tot, d)?;

        let launch_conv2_mode0 = |base_w: u64, dyn_ptr: u64| -> Result<()> {
            if (d & 3) == 0 && (gs & 3) == 0 {
                k.launch(
                    "mg_df2_conv2_mode0_vec4",
                    (((d / 4) as u32).div_ceil(256), b_tot as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.x_bf16))
                        .v(base_w)
                        .v(dyn_ptr)
                        .v(dp(&dfw.conv_bf16))
                        .v(b_tot as i32)
                        .v(d as i32)
                        .v(gs)
                        .v(blk_len as i32),
                )
            } else {
                k.launch(
                    "mg_df2_conv2",
                    ((d as u32).div_ceil(256), b_tot as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.x_bf16))
                        .v(base_w)
                        .v(dyn_ptr)
                        .v(dp(&dfw.conv_bf16))
                        .v(0u64)
                        .v(b_tot as i32)
                        .v(d as i32)
                        .v(gs)
                        .v(0i32)
                        .v(blk_len as i32),
                )
            }
        };
        let launch_conv2_res_norm = |base_w: u64, dyn_ptr: u64, norm_w: u64| -> Result<()> {
            let (fn_name, x_in) = if tp.is_some() {
                ("mg_df2_conv2_res_norm_f32", dp(&dfw.delta_f32))
            } else {
                ("mg_df2_conv2_res_norm_bf16", dp(&dfw.sub_bf16))
            };
            k.launch(
                fn_name,
                (b_tot as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_in)
                    .v(base_w)
                    .v(dyn_ptr)
                    .v(dp(&dfw.h))
                    .v(norm_w)
                    .v(dp(&dfw.x_bf16))
                    .v(b_tot as i32)
                    .v(d as i32)
                    .v(gs)
                    .v(blk_len as i32)
                    .v(eps),
            )
        };

        let nl = self.layers.len();
        for (li, lw) in self.layers.iter().enumerate() {
            if li == 0 {
                k.rmsnorm_bf16w(dp(&dfw.h), dp(&lw.in_norm), dp(&dfw.x_bf16), b_tot, d, eps)?;
            }

            k.linear_gemm(&lw.attn_kp, dp(&dfw.x_bf16), 0, dp(&dfw.dyn_attn), b_tot, 1, None, false)?;
            launch_conv2_mode0(dp(&lw.attn_base), dp(&dfw.dyn_attn))?;

            k.linear_gemm(&lw.qkv, dp(&dfw.conv_bf16), dp(&dfw.qkv_bf16), 0, b_tot, 0, None, false)?;
            k.launch(
                "mg_df2_qk_rope_batch",
                ((nh + 2 * nkv) as u32, b_tot as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.qkv_bf16))
                    .v(dp(&lw.q_norm))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&dfw.d_lane_p0))
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(b_tot as i32)
                    .v(blk_len as i32)
                    .v(nh as i32)
                    .v(nkv as i32)
                    .v(eps),
            )?;

            let ptr_off = (li * n_lanes * 8) as u64;
            k.launch(
                "mg_df2_attn_ring_tc",
                (nkv as u32, (n_lanes * n_splits as usize) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&dfw.d_kc_ptrs) + ptr_off)
                    .v(dp(&dfw.d_vc_ptrs) + ptr_off)
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(dp(&dfw.d_lane_p0))
                    .v(dp(&dfw.part_o))
                    .v(dp(&dfw.part_lse))
                    .v(dp(&dfw.attn_bf16))
                    .v(n_lanes as i32)
                    .v(blk_len as i32)
                    .v(nh as i32)
                    .v(nkv as i32)
                    .v(DF2_RING_CAP as i32)
                    .v(sw)
                    .v(is_causal)
                    .v(n_splits)
                    .v(scale),
            )?;
            if n_splits > 1 {
                k.launch(
                    "mg_attn_dec_combine",
                    (nh as u32, b_tot as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.part_o))
                        .v(dp(&dfw.part_lse))
                        .v(0u64)
                        .v(dp(&dfw.attn_bf16))
                        .v(b_tot as i32)
                        .v(nh as i32)
                        .v(0i32)
                        .v(n_splits),
                )?;
            }

            if let Some(t) = tp {
                k.linear_gemm(&lw.o_proj, dp(&dfw.attn_bf16), 0, dp(&dfw.delta_f32), b_tot, 1, None, false)?;
                t.x.all_reduce_f32(&self.dev, dp(&dfw.delta_f32), b_tot * d)?;
            } else {
                k.linear_gemm(&lw.o_proj, dp(&dfw.attn_bf16), dp(&dfw.sub_bf16), 0, b_tot, 0, None, false)?;
            }
            launch_conv2_res_norm(dp(&lw.attn_base), dp(&dfw.dyn_attn), dp(&lw.post_norm))?;

            k.linear_gemm(&lw.mlp_kp, dp(&dfw.x_bf16), 0, dp(&dfw.dyn_mlp), b_tot, 1, None, false)?;
            launch_conv2_mode0(dp(&lw.mlp_base), dp(&dfw.dyn_mlp))?;
            if let Some(t) = tp {
                k.swiglu_mlp_out(
                    &lw.gu,
                    &lw.down,
                    dp(&dfw.conv_bf16),
                    dp(&dfw.din_bf16),
                    0,
                    dp(&dfw.delta_f32),
                    b_tot,
                    1,
                    0,
                    0,
                    0,
                    0,
                )?;
                t.x.all_reduce_f32(&self.dev, dp(&dfw.delta_f32), b_tot * d)?;
            } else {
                k.swiglu_mlp_out(
                    &lw.gu,
                    &lw.down,
                    dp(&dfw.conv_bf16),
                    dp(&dfw.din_bf16),
                    dp(&dfw.sub_bf16),
                    0,
                    b_tot,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
            }
            let next_norm = if li + 1 < nl { dp(&self.layers[li + 1].in_norm) } else { dp(&self.norm) };
            launch_conv2_res_norm(dp(&lw.mlp_base), dp(&dfw.dyn_mlp), next_norm)?;
        }
        Ok(())
    }

    fn maybe_scale_softcap_unary(&self, k: &MuseKernels, logits_ptr: u64, elems: usize) -> Result<()> {
        let mult = self.cfg.output_multiplier;
        let cap = self.cfg.final_logit_softcapping.unwrap_or(0.0);
        if (mult - 1.0).abs() > 1e-6 || cap > 0.0 {
            k.launch(
                "mg_logit_scale_softcap",
                ((elems as u32).div_ceil(4 * 256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(logits_ptr).v(elems as i32).v(mult).v(cap),
            )?;
        }
        Ok(())
    }

    fn launch_head_top16_gpu(
        &self,
        k: &MuseKernels,
        g: &GpuModel,
        dfw: &Df2Work,
        h2: &LmHead2Bit,
        x_mask_ptr: u64,
        m_mask: usize,
    ) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        let top_k = self.cfg.selector_top_k.clamp(1, 64);
        let mult = self.cfg.output_multiplier;
        let softcap = self.cfg.final_logit_softcapping.unwrap_or(0.0);

        k.launch(
            "mg_df2_lmhead_2bit_screen",
            ((h2.ntiles as u32).div_ceil(8), (m_mask as u32).div_ceil(16), 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&h2.w2))
                .v(dp(&h2.s2))
                .v(x_mask_ptr)
                .v(dp(&dfw.logits))
                .v(m_mask as i32)
                .v(h2.k as i32)
                .v(h2.vn as i32),
        )?;
        k.launch(
            "mg_df2_lmhead_bucket_top3",
            (256, m_mask as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&dfw.logits)).v(dp(&dfw.cand_ids)).v(m_mask as i32).v(h2.vn as i32),
        )?;

        let n_cands = 768i32;
        let res_grid = ((n_cands as u32).div_ceil(64), m_mask as u32, 1);
        match &g.w.lm_head {
            LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, .. } => {
                k.launch(
                    "mg_df2_lmhead_rescore_nv4",
                    res_grid,
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w))
                        .v(dp(s))
                        .v(gs_tiles.as_ref().map_or(0u64, dp))
                        .v(*gs_scalar)
                        .v(x_mask_ptr)
                        .v(dp(&dfw.cand_ids))
                        .v(dp(&dfw.cand_vals))
                        .v(dp(&dfw.cand_out_ids))
                        .v(m_mask as i32)
                        .v(h2.k as i32)
                        .v(h2.vn as i32)
                        .v(h2.v0 as i32)
                        .v(n_cands)
                        .v(mult)
                        .v(softcap),
                )?;
            }
            LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } => {
                k.launch(
                    "mg_df2_lmhead_rescore_bf12",
                    res_grid,
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w12))
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*eb)
                        .v(x_mask_ptr)
                        .v(dp(&dfw.cand_ids))
                        .v(dp(&dfw.cand_vals))
                        .v(dp(&dfw.cand_out_ids))
                        .v(m_mask as i32)
                        .v(h2.k as i32)
                        .v(h2.vn as i32)
                        .v(h2.v0 as i32)
                        .v(n_cands)
                        .v(mult)
                        .v(softcap),
                )?;
            }
            LinearWeight::Bf16B32 { w16, .. } => {
                k.launch(
                    "mg_df2_lmhead_rescore_bf16_b32",
                    res_grid,
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w16))
                        .v(x_mask_ptr)
                        .v(dp(&dfw.cand_ids))
                        .v(dp(&dfw.cand_vals))
                        .v(dp(&dfw.cand_out_ids))
                        .v(m_mask as i32)
                        .v(h2.k as i32)
                        .v(h2.vn as i32)
                        .v(h2.v0 as i32)
                        .v(n_cands)
                        .v(mult)
                        .v(softcap),
                )?;
            }
        }
        k.launch(
            "mg_df2_rescore_top16",
            (m_mask as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.cand_vals))
                .v(dp(&dfw.cand_out_ids))
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.top_ids))
                .v(m_mask as i32)
                .v(n_cands)
                .v(top_k as i32),
        )?;

        if let Some(ref tp) = g.tp {
            if g.rank.world > 1 {
                let tot = g.rank.world * m_mask * 16;
                k.launch(
                    "mg_df2_pack_top16_rank",
                    ((tot as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.top_vals))
                        .v(dp(&dfw.top_ids))
                        .v(dp(&dfw.tp_ag))
                        .v(m_mask as i32)
                        .v(g.rank.rank as i32)
                        .v(g.rank.world as i32)
                        .v(vocab as i32),
                )?;
                tp.x.all_reduce_f32_exact(&self.dev, dp(&dfw.tp_ag), g.rank.world * m_mask * 32)?;
                k.launch(
                    "mg_df2_merge_top16_ranks",
                    (m_mask as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.tp_ag))
                        .v(dp(&dfw.top_vals))
                        .v(dp(&dfw.top_ids))
                        .v(m_mask as i32)
                        .v(g.rank.world as i32)
                        .v(vocab as i32),
                )?;
            }
        }
        Ok(())
    }

    fn gather_x_mask(&self, k: &MuseKernels, dfw: &Df2Work, n_lanes: usize, blk_len: usize) -> Result<u64> {
        let d = self.cfg.hidden_size;
        if n_lanes == 1 {
            return Ok(dp(&dfw.x_bf16) + (d * 2) as u64);
        }
        let l_per = blk_len - 1;
        let row_bytes = l_per * d * 2;
        let src_base = dp(&dfw.x_bf16);
        let dst_base = dp(&dfw.sub_bf16);
        for lb in 0..n_lanes {
            let src = src_base + ((lb * blk_len + 1) * d * 2) as u64;
            let dst = dst_base + (lb * row_bytes) as u64;
            k.dtod_async(dst, src, row_bytes)?;
        }
        Ok(dst_base)
    }

    fn launch_round_ops(
        &self,
        k: &MuseKernels,
        g: &GpuModel,
        ws: &Work,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        n_splits: i32,
        use_schema: bool,
    ) -> Result<()> {
        let l_per = blk_len - 1;
        let m_mask = n_lanes * l_per;
        let vocab = self.cfg.vocab_size;
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;

        self.launch_backbone_ops(k, g, dfw, n_lanes, blk_len, n_splits)?;
        let x_mask_ptr = self.gather_x_mask(k, dfw, n_lanes, blk_len)?;
        k.linear_gemm(&self.hp, x_mask_ptr, 0, dp(&dfw.hp_out), m_mask, 1, None, false)?;

        if let Some(ref h2) = self.lm_head_2bit {
            self.launch_head_top16_gpu(k, g, dfw, h2, x_mask_ptr, m_mask)?;
        } else if g.tp.is_none() {
            k.linear_gemm(&g.w.lm_head, x_mask_ptr, 0, dp(&dfw.logits), m_mask, 1, None, false)?;
            self.maybe_scale_softcap_unary(k, dp(&dfw.logits), m_mask * vocab)?;
            k.launch(
                "mg_extract_row_top64",
                (m_mask as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.logits))
                    .v(0u64)
                    .v(dp(&dfw.top_vals))
                    .v(dp(&dfw.top_ids))
                    .v(0u64)
                    .v(m_mask as i32)
                    .v(0i32)
                    .v(vocab as i32)
                    .v(top_k as i32),
            )?;
        } else {
            k.linear_gemm(&g.w.lm_head, x_mask_ptr, 0, dp(&ws.logits), m_mask, 1, None, false)?;
            self.maybe_scale_softcap_unary(k, dp(&ws.logits), m_mask * g.rank.vn)?;
            let cands = g.extract_top16_for_df2(ws, m_mask)?;
            let mut h_ids = vec![0i32; m_mask * 64];
            let mut h_vals = vec![-3.4028235e38f32; m_mask * 64];
            for (r, row) in cands.iter().enumerate() {
                for (j, &(val, id)) in row.iter().take(16).enumerate() {
                    h_ids[r * 64 + j] = id as i32;
                    h_vals[r * 64 + j] = val;
                }
            }
            k.htod_async(&h_ids, dp(&dfw.top_ids))?;
            k.htod_async(&h_vals, dp(&dfw.top_vals))?;
        }

        let schema_ptr = if use_schema { dp(&dfw.d_schema_row0) } else { 0u64 };
        k.launch(
            "mg_df2_sel_walk",
            (n_lanes as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.top_ids))
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.hp_out))
                .v(dp(&self.pred_cb))
                .v(dp(&self.succ_cb))
                .v(dp(&dfw.d_blk_ids))
                .v(dp(&dfw.d_meta))
                .v(dp(&dfw.out_toks))
                .v(dp(&dfw.out_cands))
                .v(dp(&dfw.out_q))
                .v(l_per as i32)
                .v(rank as i32)
                .v(64i32)
                .v(vocab as i32)
                .v(blk_len as i32)
                .v(schema_ptr)
                .v(dfw.schema_nw as i32),
        )
    }

    fn run_round_with_graph(
        &self,
        k: &MuseKernels,
        g: &GpuModel,
        ws: &Work,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        ns: i32,
        use_schema: bool,
    ) -> Result<bool> {
        let graphable = g.can_graph() && (self.lm_head_2bit.is_some() || g.tp.is_none());
        let mut captured_graph = false;
        let gkey = Df2GraphKey { n_lanes, blk_len, n_splits: ns, use_schema };
        let cached = if graphable { self.graphs.lock().unwrap().get(&gkey) } else { None };
        if let Some(exec) = cached {
            k.bind_ctx()?;
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "df2 cuGraphLaunch: {r:?}");
        } else if graphable {
            k.sync()?;
            k.bind_ctx()?;
            let st = k.stream.get();
            if unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) }
                == sys::CUresult::CUDA_SUCCESS
            {
                let res = self.launch_round_ops(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema);
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                        == sys::CUresult::CUDA_SUCCESS
                        && !exec.is_null()
                    {
                        let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "df2 cuGraphLaunch first: {r_l:?}");
                        self.graphs.lock().unwrap().insert(gkey, Df2GraphExec { graph, exec, last_used: 0 });
                        captured_graph = true;
                    } else {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                        self.launch_round_ops(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema)?;
                    }
                } else {
                    if !graph.is_null() {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                    }
                    self.launch_round_ops(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema)?;
                }
            } else {
                self.launch_round_ops(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema)?;
            }
        } else {
            self.launch_round_ops(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema)?;
        }
        Ok(captured_graph)
    }

    fn upload_kv_ptrs(&self, k: &MuseKernels, dfw: &Df2Work, lanes: &[&Df2Lane]) -> Result<()> {
        let nl = self.layers.len();
        let n_lanes = lanes.len();
        let mut kc_ptrs = Vec::with_capacity(nl * n_lanes);
        let mut vc_ptrs = Vec::with_capacity(nl * n_lanes);
        for li in 0..nl {
            for ln in lanes {
                kc_ptrs.push(dp(&ln.kc[li]));
                vc_ptrs.push(dp(&ln.vc[li]));
            }
        }
        k.htod_async(&kc_ptrs, dp(&dfw.d_kc_ptrs))?;
        k.htod_async(&vc_ptrs, dp(&dfw.d_vc_ptrs))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        g: &GpuModel,
        ws: &Work,
        dfw: &mut Df2Work,
        lane: &mut Df2Lane,
        anchor: u32,
        p0: usize,
        cap: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<Df2Draft> {
        self.draft_opts(g, ws, dfw, lane, anchor, p0, cap, temperature, top_p, seed, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_opts(
        &self,
        g: &GpuModel,
        ws: &Work,
        dfw: &mut Df2Work,
        lane: &mut Df2Lane,
        anchor: u32,
        p0: usize,
        cap: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        schema_row0: Option<&[u32]>,
    ) -> Result<Df2Draft> {
        let max_l = self.block - 1;
        let l_steps = cap.clamp(1, max_l);
        let k = MuseKernels::global(&self.dev)?;

        let eff_p0 = if let Some(ref mut hd) = lane.hidraft {
            let rk: Vec<u64> = lane.kc.iter().map(dp).collect();
            let rv: Vec<u64> = lane.vc.iter().map(dp).collect();
            hd.repack_or_restore_lane(
                &self.dev,
                k.stream.get(),
                0,
                p0,
                &rk,
                &rv,
                None,
                None,
                DF2_RING_CAP,
                dp(&self.inv_freq),
                0.0,
                crate::hidraft::HidraftRingOut::Bf16,
                false,
            )?
            .unwrap_or(p0)
        } else {
            p0
        };

        let mut blk_ids = vec![self.cfg.mask_token_id; self.block];
        blk_ids[0] = anchor;
        let meta: [u32; 6] = [
            eff_p0 as u32,
            l_steps as u32,
            temperature.to_bits(),
            seed as u32,
            (seed >> 32) as u32,
            top_p.to_bits(),
        ];
        k.htod_async(&blk_ids, dp(&dfw.d_blk_ids))?;
        k.htod_async(&meta, dp(&dfw.d_meta))?;
        k.htod_async(&[eff_p0 as u32], dp(&dfw.d_lane_p0))?;
        self.upload_kv_ptrs(k, dfw, &[&*lane])?;

        let use_schema = if let Some(sr) = schema_row0 {
            ensure!(sr.len() == dfw.schema_nw, "df2 schema_row0 len {} != {}", sr.len(), dfw.schema_nw);
            k.htod_async(sr, dp(&dfw.d_schema_row0))?;
            true
        } else {
            false
        };

        let ns = df2_splits(eff_p0);
        let captured_graph = self.run_round_with_graph(k, g, ws, dfw, 1, self.block, ns, use_schema)?;

        k.sync()?;
        let mut h_toks = vec![0u32; max_l];
        let mut h_cands = vec![0u32; max_l * 16];
        let mut h_q = vec![0.0f32; max_l * 16];
        k.dtoh_into(dp(&dfw.out_toks), &mut h_toks)?;
        k.dtoh_into(dp(&dfw.out_cands), &mut h_cands)?;
        k.dtoh_into(dp(&dfw.out_q), &mut h_q)?;

        h_toks.truncate(l_steps);
        let mut q_cands = Vec::with_capacity(l_steps);
        for p in 0..l_steps {
            let mut row = Vec::with_capacity(16);
            for j in 0..16 {
                row.push((h_cands[p * 16 + j], h_q[p * 16 + j]));
            }
            q_cands.push(row);
        }
        Ok(Df2Draft { toks: h_toks, q_cands, captured_graph })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_batched(
        &self,
        g: &GpuModel,
        ws: &Work,
        dfw: &mut Df2Work,
        dfl: &mut [Df2Lane],
        lane_ids: &[usize],
        anchors: &[u32],
        p0s: &[usize],
        blk_len: usize,
        cap: usize,
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        schema_rows: Option<(&[u32], usize)>,
    ) -> Result<Vec<Df2Draft>> {
        let n_lanes = lane_ids.len();
        ensure!(n_lanes >= 1 && n_lanes <= MAX_DF2_LANES, "df2 batch lanes {n_lanes}");
        ensure!(blk_len >= 2 && n_lanes * blk_len <= MAX_DF2_ROWS, "df2 packed rows {} > {MAX_DF2_ROWS}", n_lanes * blk_len);
        let l_per = blk_len - 1;
        let l_steps = cap.clamp(1, l_per);
        let k = MuseKernels::global(&self.dev)?;

        let mut eff_p0s = Vec::with_capacity(n_lanes);
        let mut max_p0 = 0usize;
        for (&lid, &p0) in lane_ids.iter().zip(p0s) {
            let lane = &mut dfl[lid];
            let eff_p0 = if let Some(ref mut hd) = lane.hidraft {
                let rk: Vec<u64> = lane.kc.iter().map(dp).collect();
                let rv: Vec<u64> = lane.vc.iter().map(dp).collect();
                hd.repack_or_restore_lane(
                    &self.dev,
                    k.stream.get(),
                    0,
                    p0,
                    &rk,
                    &rv,
                    None,
                    None,
                    DF2_RING_CAP,
                    dp(&self.inv_freq),
                    0.0,
                    crate::hidraft::HidraftRingOut::Bf16,
                    false,
                )?
                .unwrap_or(p0)
            } else {
                p0
            };
            max_p0 = max_p0.max(eff_p0);
            eff_p0s.push(eff_p0 as u32);
        }

        let mut blk_ids = vec![self.cfg.mask_token_id; n_lanes * blk_len];
        let mut meta = vec![0u32; n_lanes * 6];
        for i in 0..n_lanes {
            blk_ids[i * blk_len] = anchors[i];
            let mb = i * 6;
            meta[mb + 0] = eff_p0s[i];
            meta[mb + 1] = l_steps as u32;
            meta[mb + 2] = temps[i].to_bits();
            meta[mb + 3] = seeds[i] as u32;
            meta[mb + 4] = (seeds[i] >> 32) as u32;
            meta[mb + 5] = top_ps[i].to_bits();
        }
        k.htod_async(&blk_ids, dp(&dfw.d_blk_ids))?;
        k.htod_async(&meta, dp(&dfw.d_meta))?;
        k.htod_async(&eff_p0s, dp(&dfw.d_lane_p0))?;
        let lane_refs: Vec<&Df2Lane> = lane_ids.iter().map(|&lid| &dfl[lid]).collect();
        self.upload_kv_ptrs(k, dfw, &lane_refs)?;

        let use_schema = if let Some((words, nw)) = schema_rows {
            ensure!(nw == dfw.schema_nw && words.len() == n_lanes * nw, "df2 batch schema len mismatch");
            k.htod_async(words, dp(&dfw.d_schema_row0))?;
            true
        } else {
            false
        };

        let ns = df2_splits(max_p0);
        let captured_graph = self.run_round_with_graph(k, g, ws, dfw, n_lanes, blk_len, ns, use_schema)?;

        k.sync()?;
        let tot_mask = n_lanes * l_per;
        let mut h_toks = vec![0u32; tot_mask];
        let mut h_cands = vec![0u32; tot_mask * 16];
        let mut h_q = vec![0.0f32; tot_mask * 16];
        k.dtoh_into(dp(&dfw.out_toks), &mut h_toks)?;
        k.dtoh_into(dp(&dfw.out_cands), &mut h_cands)?;
        k.dtoh_into(dp(&dfw.out_q), &mut h_q)?;

        let mut out = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let row0 = i * l_per;
            let toks = h_toks[row0..row0 + l_steps].to_vec();
            let mut q_cands = Vec::with_capacity(l_steps);
            for p in 0..l_steps {
                let r_off = (row0 + p) * 16;
                let mut row = Vec::with_capacity(16);
                for j in 0..16 {
                    row.push((h_cands[r_off + j], h_q[r_off + j]));
                }
                q_cands.push(row);
            }
            out.push(Df2Draft { toks, q_cands, captured_graph });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::config::MuseDFlash2Config;

    fn sample_cfg() -> MuseDFlash2Config {
        MuseDFlash2Config {
            pack_format: PackFormat::ModelOptMixed,
            hidden_size: 6656,
            intermediate_size: 19968,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            vocab_size: 202048,
            sliding_window: 512,
            block_size: 16,
            mask_token_id: 200018,
            target_layer_ids: vec![1, 7, 13, 19, 25],
            conv_kernel_size: 2,
            conv_group_size: 32,
            selector_rank: 512,
            selector_top_k: 16,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
            input_embedding_scale: 1.0,
        }
    }

    #[test]
    fn df2_shard_layout_covers_all_tp_worlds() {
        let cfg = sample_cfg();
        for &(world, expect_sharded) in &[(1, false), (2, true), (3, false), (4, true), (6, false), (8, true)] {
            let mut sum_nh = 0usize;
            let mut sum_nkv = 0usize;
            let mut sum_ni = 0usize;
            for rank in 0..world {
                let s = Df2Shard::compute(&cfg, rank, world);
                assert_eq!(s.backbone_sharded, expect_sharded, "world={world} rank={rank}");
                if expect_sharded {
                    sum_nh += s.nh;
                    sum_nkv += s.nkv;
                    sum_ni += s.ni();
                } else {
                    assert_eq!(s.nh, cfg.num_attention_heads);
                    assert_eq!(s.nkv, cfg.num_key_value_heads);
                    assert_eq!(s.ni(), cfg.intermediate_size);
                }
            }
            if expect_sharded {
                assert_eq!(sum_nh, cfg.num_attention_heads);
                assert_eq!(sum_nkv, cfg.num_key_value_heads);
                assert_eq!(sum_ni, cfg.intermediate_size);
            }
        }
    }
}
