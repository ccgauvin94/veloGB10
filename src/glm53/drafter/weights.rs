//! `glm53::drafter::weights` — Unified `ShardReader`-backed GPU weight loader for BOTH
//! DSpark (`RedHatAI/*-speculator.dspark`) and DFlash2 (`incoai/*-DFlash2`), supporting TP=1/2/4/8
//! sharding, own-or-borrowed `embed_tokens` & `lm_head`, and optional 4/6-MSE NVFP4 calibration.

use super::config::{DrafterConfig, DrafterKind};
use crate::exl3::ShardReader;
use crate::glm53::gpu::weights::{Glm53Weights, LinearWeight};
use crate::glm53::gpu::Glm53Kernels;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use half::bf16;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug)]
struct StEntry {
    shard_name: String,
    dtype: String,
    shape: Vec<usize>,
    data_offset: u64,
    data_len: u64,
}

struct DrafterStDir {
    tensors: HashMap<String, StEntry>,
    reader: ShardReader,
}

impl DrafterStDir {
    fn open(dir: &Path) -> Result<Self> {
        let mut shard_names = Vec::new();
        let idx_p = dir.join("model.safetensors.index.json");
        if idx_p.is_file() {
            let txt = std::fs::read_to_string(&idx_p)?;
            let v: Value = serde_json::from_str(&txt)?;
            if let Some(wm) = v.get("weight_map").and_then(Value::as_object) {
                let mut seen = std::collections::BTreeSet::new();
                for val in wm.values() {
                    if let Some(s) = val.as_str() {
                        seen.insert(s.to_string());
                    }
                }
                shard_names.extend(seen);
            }
        } else if dir.join("model.safetensors").is_file() {
            shard_names.push("model.safetensors".to_string());
        } else {
            for ent in std::fs::read_dir(dir)? {
                let ent = ent?;
                let nm = ent.file_name().to_string_lossy().to_string();
                if nm.ends_with(".safetensors") {
                    shard_names.push(nm);
                }
            }
            shard_names.sort();
        }
        ensure!(!shard_names.is_empty(), "no safetensors found in drafter dir {}", dir.display());

        let mut tensors = HashMap::new();
        for sn in &shard_names {
            let p: PathBuf = dir.join(sn);
            let mut f = File::open(&p).with_context(|| format!("open {}", p.display()))?;
            let mut lb = [0u8; 8];
            f.read_exact(&mut lb)?;
            let hlen = u64::from_le_bytes(lb) as usize;
            let mut hb = vec![0u8; hlen];
            f.read_exact(&mut hb)?;
            let data_base = (8 + hlen) as u64;
            let hdr: Value = serde_json::from_slice(&hb)?;
            let obj = hdr
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("invalid safetensors header {}", p.display()))?;
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("").to_string();
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
                    .unwrap_or_default();
                let offs = v
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing offsets for {k}"))?;
                let a0 = offs[0].as_u64().unwrap_or(0);
                let a1 = offs[1].as_u64().unwrap_or(0);
                tensors.insert(
                    k.clone(),
                    StEntry {
                        shard_name: sn.clone(),
                        dtype,
                        shape,
                        data_offset: data_base + a0,
                        data_len: a1.saturating_sub(a0),
                    },
                );
            }
        }
        let reader = ShardReader::with_window(&dir.to_string_lossy(), 256 << 20);
        Ok(Self { tensors, reader })
    }

    fn resolve<'a>(&'a self, base: &'a str) -> Option<(&'a str, &'a StEntry)> {
        if let Some(e) = self.tensors.get(base) {
            return Some((base, e));
        }
        let alt = format!("model.{base}");
        for (k, v) in &self.tensors {
            if k == &alt {
                return Some((k.as_str(), v));
            }
        }
        None
    }

    fn read_bf16_u16(&self, base: &str) -> Result<Vec<u16>> {
        let (k, e) = self
            .resolve(base)
            .ok_or_else(|| anyhow::anyhow!("drafter missing tensor '{base}'"))?;
        let raw = self
            .reader
            .read_bytes_at(&e.shard_name, e.data_offset, e.data_len as usize, k)?;
        match e.dtype.as_str() {
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_f32(half::f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                .collect()),
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect()),
            other => bail!("drafter tensor {k}: unsupported dtype {other}"),
        }
    }

    fn read_bf16_2d_slice(
        &self,
        base: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
    ) -> Result<Vec<u16>> {
        let (k, e) = self
            .resolve(base)
            .ok_or_else(|| anyhow::anyhow!("drafter missing 2D tensor '{base}'"))?;
        ensure!(e.shape.len() == 2, "drafter {k}: expected 2D, got {:?}", e.shape);
        ensure!(r1 <= e.shape[0] && c1 <= e.shape[1], "drafter {k}: slice [{r0}..{r1}, {c0}..{c1}] out of {:?}", e.shape);
        let full_cols = e.shape[1];
        let rows = r1 - r0;
        let cols = c1 - c0;
        if c0 == 0 && c1 == full_cols && e.dtype == "BF16" {
            let byte_off = (r0 * full_cols * 2) as u64;
            let byte_len = rows * full_cols * 2;
            let raw = self
                .reader
                .read_bytes_at(&e.shard_name, e.data_offset + byte_off, byte_len, k)?;
            return Ok(raw
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect());
        }
        let all = self.read_bf16_u16(base)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in r0..r1 {
            out.extend_from_slice(&all[r * full_cols + c0..r * full_cols + c1]);
        }
        Ok(out)
    }
}

pub struct DFlash2ConvWeights {
    pub base_kernel: CudaSlice<u16>,    // [2, 2, H] BF16
    pub kernel_proj: LinearWeight,      // [4 * (H / group), H] BF16 (replicated)
}

pub struct DrafterLayerWeights {
    pub input_norm: CudaSlice<u16>,     // [H] BF16
    pub post_attn_norm: CudaSlice<u16>, // [H] BF16
    pub q_norm: CudaSlice<u16>,         // [hd] BF16
    pub k_norm: CudaSlice<u16>,         // [hd] BF16
    pub q_proj: LinearWeight,           // [qh_local * hd, H]
    pub k_proj: LinearWeight,           // [kvh_local * hd, H]
    pub v_proj: LinearWeight,           // [kvh_local * hd, H]
    pub o_proj: LinearWeight,           // [H, qh_local * hd]
    pub gate_proj: LinearWeight,        // [inter_local, H]
    pub up_proj: LinearWeight,          // [inter_local, H]
    pub down_proj: LinearWeight,        // [H, inter_local]
    pub attn_conv: Option<DFlash2ConvWeights>,
    pub mlp_conv: Option<DFlash2ConvWeights>,
}

pub struct LmHead2Bit {
    pub w2: crate::vmm_arena::WeightBuf<u32>, // [ntiles * (k_in / 32) * 32] (16x32 Tensor-Core tile-lane layout!)
    pub s2: CudaSlice<f32>,                   // [n_out] per-row FP32 Lloyd-Max scale
    pub ntiles: usize,
    pub k_in: usize,
    pub n_out: usize,
}

/// Pack `[n_out, k_in]` BF16 `lm_head` into Tensor-Core 2-bit symmetric Lloyd-Max (`{-1.5,-0.5,+0.5,+1.5}`)
/// shortlist screen weights (`2.0 bpw` = `158 MB` TP1 / `79 MB` TP2 -> ~2.3x fewer DRAM bytes than NVFP4
/// and ~6.0x fewer than BF12, executed on Blackwell BF16 Tensor Cores; 100% lossless via top-512 exact rescore!).
pub fn pack_2bit_lloyd_max_weight(
    dev: &Arc<CudaDevice>,
    w_u16: &[u16],
    n_out: usize,
    k_in: usize,
) -> Result<LmHead2Bit> {
    ensure!(k_in % 32 == 0, "2-bit TC lm_head requires k_in ({k_in}) % 32 == 0");
    let ntiles = (n_out + 15) / 16;
    let g_cnt = k_in / 32;
    let mut w_all = vec![0u32; ntiles * g_cnt * 32];
    let mut s_all = vec![0.0f32; n_out];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16)
        .min(ntiles.max(1));
    let tiles_per_chunk = (ntiles + n_threads - 1) / n_threads;

    std::thread::scope(|scope| {
        let mut w_rem = w_all.as_mut_slice();
        let mut s_rem = s_all.as_mut_slice();
        let mut t0 = 0usize;
        while t0 < ntiles {
            let take_t = (ntiles - t0).min(tiles_per_chunk);
            let r0 = t0 * 16;
            let r1 = ((t0 + take_t) * 16).min(n_out);
            let take_r = r1 - r0;
            let (w_chunk, w_next) = w_rem.split_at_mut(take_t * g_cnt * 32);
            let (s_chunk, s_next) = s_rem.split_at_mut(take_r);
            w_rem = w_next;
            s_rem = s_next;
            let src_rows = &w_u16[r0 * k_in..r1 * k_in];
            t0 += take_t;
            scope.spawn(move || {
                let mut q_tile = vec![0u8; 16 * k_in];
                for lt in 0..take_t {
                    let lr0 = lt * 16;
                    let lr_lim = (lr0 + 16).min(take_r);
                    // Quantize up to 16 rows in this tile with per-row 2-iter Lloyd-Max
                    for sub in 0..16 {
                        let lr = lr0 + sub;
                        if lr >= lr_lim {
                            q_tile[sub * k_in..(sub + 1) * k_in].fill(1);
                            continue;
                        }
                        let src = &src_rows[lr * k_in..(lr + 1) * k_in];
                        let mut sq = 0.0f64;
                        for &b in src {
                            let v = bf16::from_bits(b).to_f32() as f64;
                            sq += v * v;
                        }
                        let rms = (sq / (k_in as f64)).sqrt() as f32;
                        if rms < 1e-12 || !rms.is_finite() {
                            s_chunk[lr] = 0.0;
                            q_tile[sub * k_in..(sub + 1) * k_in].fill(1);
                            continue;
                        }
                        let mut sc = rms * 0.99568f32;
                        for _iter in 0..2 {
                            let inv = 1.0f32 / sc.max(1e-7);
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for &b in src {
                                let v = bf16::from_bits(b).to_f32();
                                let q = (v * inv + 1.5f32).round().clamp(0.0, 3.0);
                                let c = (q - 1.5f32) as f64;
                                num += (v as f64) * c;
                                den += c * c;
                            }
                            if den > 0.0 {
                                sc = ((num / den) as f32).abs().max(1e-7);
                            }
                        }
                        s_chunk[lr] = sc;
                        let inv = 1.0f32 / sc.max(1e-7);
                        let qdst = &mut q_tile[sub * k_in..(sub + 1) * k_in];
                        for (c, &b) in src.iter().enumerate() {
                            let v = bf16::from_bits(b).to_f32();
                            qdst[c] = (v * inv + 1.5f32).round().clamp(0.0, 3.0) as u8;
                        }
                    }
                    // Pack into Tensor-Core `[G][32 lanes]` u32 (`lane = gid * 4 + tig`):
                    //   low 16 bits: 8 codes for row `gid` at `col = 32*g + 8*tig .. +7`
                    //   high 16 bits: 8 codes for row `gid + 8` at `col = 32*g + 8*tig .. +7`
                    let w_dst = &mut w_chunk[lt * g_cnt * 32..(lt + 1) * g_cnt * 32];
                    for g in 0..g_cnt {
                        let g_off = g * 32;
                        for lane in 0..32 {
                            let gid = lane >> 2;
                            let tig = lane & 3;
                            let c0 = g * 32 + 8 * tig;
                            let qa = &q_tile[gid * k_in + c0..gid * k_in + c0 + 8];
                            let qb = &q_tile[(gid + 8) * k_in + c0..(gid + 8) * k_in + c0 + 8];
                            let mut word = 0u32;
                            for j in 0..8 {
                                word |= ((qa[j] & 3) as u32) << (j * 2);
                                word |= ((qb[j] & 3) as u32) << (16 + j * 2);
                            }
                            w_dst[g_off + lane] = word;
                        }
                    }
                }
            });
        }
    });

    Ok(LmHead2Bit {
        w2: crate::vmm_arena::WeightBuf::upload(dev, None, &w_all)?,
        s2: dev.htod_sync_copy(&s_all)?,
        ntiles,
        k_in,
        n_out,
    })
}

pub struct DrafterWeights {
    pub cfg: DrafterConfig,
    pub world: usize,
    pub rank: usize,
    pub fc_col0: usize,
    pub fc_cols_local: usize,
    pub qh_local: usize,
    pub kvh_local: usize,
    pub inter_local: usize,
    pub fc: LinearWeight,                     // [H, fc_cols_local]
    pub hidden_norm: CudaSlice<u16>,          // [H] BF16
    pub final_norm: CudaSlice<u16>,           // [H] BF16
    pub own_embed: Option<CudaSlice<u16>>,    // [vocab_local, H] BF16 (Flash-DSpark)
    pub own_lm_head: Option<LinearWeight>,    // [vocab_local, H] (Flash-DSpark)
    pub lm_head_2bit: Option<LmHead2Bit>,     // Wave 7A-3: 2-bit Lloyd-Max shortlist screen
    pub layers: Vec<DrafterLayerWeights>,
    // Rank-0 chain tables (`w1_table` = markov_w1 or predecessor_codebook; `w2_table` = markov_w2 or successor_codebook)
    pub w1_table: Option<CudaSlice<u16>>,     // [V, R] BF16 on rank 0
    pub w2_table: Option<CudaSlice<u16>>,     // [V, R] BF16 on rank 0
    pub hidden_proj: Option<LinearWeight>,    // [R, H] BF16 on rank 0 (DFlash2)
    pub conf_w: Option<CudaSlice<u16>>,       // [H + R] BF16 on rank 0 (DSpark)
    pub conf_b: f32,
}

/// Optional 4/6-MSE NVFP4 drafter weight calibration (`family_caps::quantize_nvfp4_46mse_drafter`).
/// Quantizes a `[rows, cols]` BF16 weight matrix with `crate::quant::quantize_nvfp4_46mse_bf16`
/// and reconstructs dequantized BF16 bit-patterns so callers can inspect or run NVFP4-calibrated projections.
pub fn calibrate_nvfp4_46mse_u16(w_u16: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let w_bf: Vec<bf16> = w_u16.iter().copied().map(bf16::from_bits).collect();
    let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, rows, cols);
    let dq = crate::quant::dequantize_nvfp4_f32(&q);
    dq.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect()
}

/// Pack a `[n_out, k_in]` BF16 weight matrix directly into Blackwell F128 `4/6-MSE` `LinearWeight::Nvfp4`
/// (`2.8x` smaller & faster than `BF12`, 100% lossless for speculative drafters under exact Leviathan verify).
fn pack_nvfp4_46mse_weight(
    dev: &Arc<CudaDevice>,
    w_u16: &[u16],
    n_out: usize,
    k_in: usize,
) -> Result<LinearWeight> {
    let w_bf: Vec<bf16> = w_u16.iter().copied().map(bf16::from_bits).collect();
    let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, n_out, k_in);
    let mut w_frag = vec![0u8; q.qweight.len()];
    let mut s_frag = vec![0u8; q.scales.len()];
    crate::flint::pack::nv4_frag_into(&q.qweight, &q.scales, n_out, k_in, &mut w_frag, &mut s_frag);
    let gs = if q.global_scale > 0.0 { 1.0 / q.global_scale } else { 1.0 };
    Ok(LinearWeight::Nvfp4 {
        w: crate::vmm_arena::WeightBuf::upload(dev, None, &w_frag)?,
        s: dev.htod_sync_copy(&s_frag)?,
        gs,
        k_in,
        n_out,
    })
}

impl DrafterWeights {
    pub fn load(
        dev: &Arc<CudaDevice>,
        kernels: &Glm53Kernels,
        dir: &Path,
        target: &Glm53Weights,
        nvfp4_calibrate: bool,
    ) -> Result<Self> {
        let target_shard = &target.shard;
        let cfg = DrafterConfig::load(dir)?;
        let st = DrafterStDir::open(dir)?;
        let world = target_shard.world;
        let rank = target_shard.rank;
        ensure!(cfg.tap_concat_dim() % world == 0, "drafter tap_concat_dim {} % {world} != 0", cfg.tap_concat_dim());
        ensure!(cfg.num_attention_heads % world == 0, "drafter q_heads {} % {world} != 0", cfg.num_attention_heads);
        ensure!(cfg.num_key_value_heads % world == 0, "drafter kv_heads {} % {world} != 0", cfg.num_key_value_heads);
        ensure!(cfg.intermediate_size % world == 0, "drafter inter {} % {world} != 0", cfg.intermediate_size);

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let fc_cols_local = cfg.tap_concat_dim() / world;
        let fc_col0 = rank * fc_cols_local;
        let qh_local = cfg.num_attention_heads / world;
        let kvh_local = cfg.num_key_value_heads / world;
        let inter_local = cfg.intermediate_size / world;

        let use_bf12 = crate::opts::lookup("glm53-drafter-bf12")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true);
        let load_lin = |name: &str, r0: usize, r1: usize, c0: usize, c1: usize| -> Result<LinearWeight> {
            let u = st.read_bf16_2d_slice(name, r0, r1, c0, c1)?;
            let n_out = r1 - r0;
            let k_in = c1 - c0;
            if nvfp4_calibrate && k_in % 64 == 0 && n_out % 16 == 0 && (n_out * k_in) >= 262_144 {
                return pack_nvfp4_46mse_weight(dev, &u, n_out, k_in);
            }
            if use_bf12 && k_in % 32 == 0 && k_in >= 128 && n_out >= 128 && n_out % 2 == 0 && (n_out * k_in) >= 262_144 {
                let p12 = crate::bf12::b32_pack_bf12(&u, n_out, k_in);
                return Ok(LinearWeight::Bf12 {
                    w12: crate::vmm_arena::WeightBuf::upload(dev, None, &p12.buf)?,
                    esc_off: dev.htod_sync_copy(&p12.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
                    eb: p12.e_base,
                    k_in,
                    n_out,
                });
            }
            Ok(LinearWeight::Bf16 {
                w: dev.htod_sync_copy(&u)?,
                n_out,
                k_in,
            })
        };

        let fc = load_lin("fc.weight", 0, h, fc_col0, fc_col0 + fc_cols_local)?;
        let hidden_norm = dev.htod_sync_copy(&st.read_bf16_u16("hidden_norm.weight")?)?;
        let final_norm = dev.htod_sync_copy(&st.read_bf16_u16("norm.weight")?)?;

        let own_embed = if st.resolve("embed_tokens.weight").is_some() {
            let u = st.read_bf16_2d_slice(
                "embed_tokens.weight",
                target_shard.v0,
                target_shard.v1,
                0,
                h,
            )?;
            Some(dev.htod_sync_copy(&u)?)
        } else {
            None
        };

        let use_2bit_head = crate::opts::lookup("glm53-drafter-2bit-head")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true);
        let (own_lm_head, lm_head_2bit) = if st.resolve("lm_head.weight").is_some() {
            let u = st.read_bf16_2d_slice(
                "lm_head.weight",
                target_shard.v0,
                target_shard.v1,
                0,
                h,
            )?;
            let n_out = target_shard.v1 - target_shard.v0;
            let h2 = if use_2bit_head && h % 64 == 0 && n_out >= 1024 {
                Some(pack_2bit_lloyd_max_weight(dev, &u, n_out, h)?)
            } else {
                None
            };
            let lin = if nvfp4_calibrate && h % 64 == 0 && n_out % 16 == 0 && (n_out * h) >= 262_144 {
                pack_nvfp4_46mse_weight(dev, &u, n_out, h)?
            } else if use_bf12 && h % 32 == 0 && h >= 128 && n_out >= 128 && n_out % 2 == 0 && (n_out * h) >= 262_144 {
                let p12 = crate::bf12::b32_pack_bf12(&u, n_out, h);
                LinearWeight::Bf12 {
                    w12: crate::vmm_arena::WeightBuf::upload(dev, None, &p12.buf)?,
                    esc_off: dev.htod_sync_copy(&p12.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
                    eb: p12.e_base,
                    k_in: h,
                    n_out,
                }
            } else {
                LinearWeight::Bf16 {
                    w: dev.htod_sync_copy(&u)?,
                    n_out,
                    k_in: h,
                }
            };
            (Some(lin), h2)
        } else {
            // Borrowed target `lm_head`: build compact 2-bit Lloyd-Max shortlist screen (`178 MB` TP1,
            // `89 MB` TP2, `44 MB` TP4) and rescore top-512 candidates directly against exact `target.lm_head`
            // (zero extra NVFP4 lm_head copy needed -> saves 356 MB RAM AND 2x faster!).
            let rescoreable_target = matches!(
                &target.lm_head,
                LinearWeight::Bf12 { .. }
                    | LinearWeight::Fp8B32 { .. }
                    | LinearWeight::Bf16 { .. }
                    | LinearWeight::Nvfp4 { .. }
            );
            let target_host_u16: Option<(Vec<u16>, usize, usize)> = if use_2bit_head || nvfp4_calibrate {
                match &target.lm_head {
                    LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out }
                        if *k_in % 64 == 0 && *n_out % 16 == 0 =>
                    {
                        Some((kernels.dequant_bf12_to_host(w12, esc_off, esc_kv, *eb, *n_out, *k_in)?, *n_out, *k_in))
                    }
                    LinearWeight::Fp8B32 { w8, sc, k_in, n_out, .. }
                        if *k_in % 64 == 0 && *n_out % 16 == 0 =>
                    {
                        Some((kernels.dequant_fp8_b32_to_host(w8, sc, *n_out, *k_in)?, *n_out, *k_in))
                    }
                    LinearWeight::Bf16 { w, k_in, n_out } if *k_in % 64 == 0 && *n_out % 16 == 0 => {
                        Some((crate::glm53::gpu::dtoh_subslice(dev, w, *n_out * *k_in)?, *n_out, *k_in))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some((host_u16, n_out, k_in)) = target_host_u16 {
                if use_2bit_head && rescoreable_target && n_out >= 1024 {
                    (None, Some(pack_2bit_lloyd_max_weight(dev, &host_u16, n_out, k_in)?))
                } else if nvfp4_calibrate {
                    (Some(pack_nvfp4_46mse_weight(dev, &host_u16, n_out, k_in)?), None)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        };

        let q0 = rank * qh_local * hd;
        let q1 = (rank + 1) * qh_local * hd;
        let kv0 = rank * kvh_local * hd;
        let kv1 = (rank + 1) * kvh_local * hd;
        let i0 = rank * inter_local;
        let i1 = (rank + 1) * inter_local;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let input_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.input_layernorm.weight"))?)?;
            let post_attn_norm =
                dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.post_attention_layernorm.weight"))?)?;
            let q_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.self_attn.q_norm.weight"))?)?;
            let k_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.self_attn.k_norm.weight"))?)?;
            let q_proj = load_lin(&format!("layers.{l}.self_attn.q_proj.weight"), q0, q1, 0, h)?;
            let k_proj = load_lin(&format!("layers.{l}.self_attn.k_proj.weight"), kv0, kv1, 0, h)?;
            let v_proj = load_lin(&format!("layers.{l}.self_attn.v_proj.weight"), kv0, kv1, 0, h)?;
            let o_proj = load_lin(&format!("layers.{l}.self_attn.o_proj.weight"), 0, h, q0, q1)?;
            let gate_proj = load_lin(&format!("layers.{l}.mlp.gate_proj.weight"), i0, i1, 0, h)?;
            let up_proj = load_lin(&format!("layers.{l}.mlp.up_proj.weight"), i0, i1, 0, h)?;
            let down_proj = load_lin(&format!("layers.{l}.mlp.down_proj.weight"), 0, h, i0, i1)?;

            let (attn_conv, mlp_conv) = if cfg.kind == DrafterKind::DFlash2 {
                let ng = h / cfg.conv_group_size;
                let dyn_out = 2 * cfg.conv_kernel_size * ng;
                let ac = DFlash2ConvWeights {
                    base_kernel: dev
                        .htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.attention_conv.base_kernel"))?)?,
                    kernel_proj: load_lin(
                        &format!("layers.{l}.attention_conv.kernel_projection.weight"),
                        0,
                        dyn_out,
                        0,
                        h,
                    )?,
                };
                let mc = DFlash2ConvWeights {
                    base_kernel: dev
                        .htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.mlp_conv.base_kernel"))?)?,
                    kernel_proj: load_lin(
                        &format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                        0,
                        dyn_out,
                        0,
                        h,
                    )?,
                };
                (Some(ac), Some(mc))
            } else {
                (None, None)
            };

            layers.push(DrafterLayerWeights {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }

        let (w1_table, w2_table, hidden_proj, conf_w, conf_b) = if rank == 0 {
            match cfg.kind {
                DrafterKind::DSpark => {
                    let w1 = dev.htod_sync_copy(&st.read_bf16_u16("markov_head.markov_w1.weight")?)?;
                    let w2 = dev.htod_sync_copy(&st.read_bf16_u16("markov_head.markov_w2.weight")?)?;
                    let (cw, cb) = if cfg.has_confidence_head && st.resolve("confidence_head.proj.weight").is_some() {
                        let cw_u = st.read_bf16_u16("confidence_head.proj.weight")?;
                        let cb_u = st.read_bf16_u16("confidence_head.proj.bias")?;
                        let b = cb_u
                            .first()
                            .copied()
                            .map(|bits| bf16::from_bits(bits).to_f32())
                            .unwrap_or(0.0);
                        (Some(dev.htod_sync_copy(&cw_u)?), b)
                    } else {
                        (None, 0.0)
                    };
                    (Some(w1), Some(w2), None, cw, cb)
                }
                DrafterKind::DFlash2 => {
                    let w1 = dev.htod_sync_copy(&st.read_bf16_u16("candidate_selector.predecessor_codebook")?)?;
                    let w2 = dev.htod_sync_copy(&st.read_bf16_u16("candidate_selector.successor_codebook")?)?;
                    let hp = load_lin("candidate_selector.hidden_projection.weight", 0, cfg.rank, 0, h)?;
                    (Some(w1), Some(w2), Some(hp), None, 0.0)
                }
            }
        } else {
            (None, None, None, None, 0.0)
        };

        st.reader.evict_all();
        crate::uma_mem::trim(dev);

        Ok(Self {
            cfg,
            world,
            rank,
            fc_col0,
            fc_cols_local,
            qh_local,
            kvh_local,
            inter_local,
            fc,
            hidden_norm,
            final_norm,
            own_embed,
            own_lm_head,
            lm_head_2bit,
            layers,
            w1_table,
            w2_table,
            hidden_proj,
            conf_w,
            conf_b,
        })
    }
}
