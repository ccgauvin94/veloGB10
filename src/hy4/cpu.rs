//! `hy4::cpu` — Exact pure-Rust CPU reference oracle (`FP32` / `FP64` intermediates + `BF16`
//! boundary casts) for `HYV4Flash`:
//! - `iHC-4` HyperConnections (`Pre` / `Post` / `HYV4FlashHyperHead`)
//! - External `Engram` (`L1, 11, 21, 31`: E4M3FN round-trip, per-head RMSNorm `eps=f32::EPSILON`,
//!   sqrt-signed sigmoid gate + `unified_pre_gamma` + `unified_per_hc_scales` + `ple_mask`)
//! - Interleaved mRoPE `[12, 10, 10]` (`1e7` IndexedSparse / `1e4` SWA-512)
//! - `HYV4FlashKeyCompressor` + `HYV4FlashCompressedIndexer` (FP32 group pooling + causal top-k)
//! - Absorbed Gated MLA w/ `learnable_sink_param`, `sigmoid(linear_gate)`, and `post_proj_norm`
//! - Dense MLP (`post_fc2_norm`) & `LatentMoE` (`TFP5` v5 + clamped SwiGLU + FWHT-128 + `combine_output_norm`)
//! - 5L `DFly2` drafter (`mtp_fusion` `"slot0"`, target KV/index sharing, `hidden_correction`, `confidence_head`,
//!   lossless Leviathan `T = 0` & `T > 0` rejection sampling)
//! - 27L ViT (`bilinear (size+0.1)/edge` position interpolation + `perceive` + `image_newline` + `get_vision_position_ids`)

use crate::ergo::pack::e4m3_to_f32;
use crate::ergo::tfq5::Tfq5Tables;
use crate::hy4::config::{Hy4Config, LayerAttnKind, LayerMlpKind};
use crate::hy4::engram::{Hy4EngramLayerHash, Hy4EngramRuntime};
use crate::hy4::pack::Hy4LinearStorage;
use crate::hy4::pack::Hy4Pack;
use crate::kimi31::tfq5::{tfq5_gemv_cpu_f32, KimiTfq5LayerHost};
use anyhow::{ensure, Result};
use half::bf16;
use std::path::Path;

#[inline]
pub fn bf16_round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
pub fn fp8_e4m3fn_rt(x: f32) -> f32 {
    // Hardware E4M3FN finite clamp [-448, 448], exact 3-bit mantissa round-to-nearest-even
    if x == 0.0 || !x.is_finite() {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = x.abs().min(448.0);
    // Find best representable E4M3FN code [0..126]
    let mut best = 0.0f32;
    let mut best_err = a;
    for code in 1u8..127 {
        let v = e4m3_to_f32(code);
        let err = (a - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best = v;
        }
    }
    sign * best
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    // Standard approximate GELU (matches PyTorch `gelu_pytorch_tanh` / ViT) or erf GELU:
    // Use exact `0.5 * x * (1 + erf(x / sqrt(2)))` via high-accuracy rational approx or `erff`.
    0.5f32 * x * (1.0f32 + libm_erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn libm_erff(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max error)
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let a = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-a * a).exp();
    (sign * y) as f32
}

#[derive(Clone, Debug)]
pub struct CpuLinear {
    pub out_f: usize,
    pub in_f: usize,
    pub w: Vec<f32>, // row-major [out_f, in_f]
    pub bias: Option<Vec<f32>>,
}

impl CpuLinear {
    pub fn load(pack: &Hy4Pack, prefix: &str, with_bias: bool) -> Result<Self> {
        let (out_f, in_f, w) = match pack.linear_storage(prefix)? {
            Hy4LinearStorage::Bf16 { out_features, in_features } => {
                (out_features, in_features, pack.read_f32(&format!("{prefix}.weight"))?)
            }
            Hy4LinearStorage::Nvfp4 { out_features, in_features } => {
                let qw = pack.read_raw(&format!("{prefix}.weight"))?;
                let sc = pack.read_raw(&format!("{prefix}.weight_scale"))?;
                let s2_bytes = pack.read_raw(&format!("{prefix}.weight_scale_2"))?;
                ensure!(s2_bytes.len() >= 4, "{prefix}.weight_scale_2 too short");
                let s2 = f32::from_le_bytes([s2_bytes[0], s2_bytes[1], s2_bytes[2], s2_bytes[3]]);
                const E2M1: [f32; 16] = [
                    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
                    -4.0, -6.0,
                ];
                let mut w = vec![0.0f32; out_features * in_features];
                let half_k = in_features / 2;
                let nb_k = in_features / 16;
                for r in 0..out_features {
                    for c2 in 0..half_k {
                        let byte = qw[r * half_k + c2];
                        let lo = (byte & 0x0F) as usize;
                        let hi = ((byte >> 4) & 0x0F) as usize;
                        let blk = (c2 * 2) / 16;
                        let sf = e4m3_to_f32(sc[r * nb_k + blk]) * s2;
                        w[r * in_features + c2 * 2] = E2M1[lo] * sf;
                        w[r * in_features + c2 * 2 + 1] = E2M1[hi] * sf;
                    }
                }
                (out_features, in_features, w)
            }
        };
        let bias = if with_bias && pack.has(&format!("{prefix}.bias")) {
            Some(pack.read_f32(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self { out_f, in_f, w, bias })
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_f);
        let mut y = vec![0.0f32; self.out_f];
        for r in 0..self.out_f {
            let row = &self.w[r * self.in_f..(r + 1) * self.in_f];
            let mut acc = 0.0f64;
            for c in 0..self.in_f {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            if let Some(ref b) = self.bias {
                acc += b[r] as f64;
            }
            y[r] = bf16_round(acc as f32);
        }
        y
    }

    pub fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_f);
        let mut y = vec![0.0f32; self.out_f];
        for r in 0..self.out_f {
            let row = &self.w[r * self.in_f..(r + 1) * self.in_f];
            let mut acc = 0.0f64;
            for c in 0..self.in_f {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            if let Some(ref b) = self.bias {
                acc += b[r] as f64;
            }
            y[r] = acc as f32;
        }
        y
    }
}

pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0f32 / ((sq as f32) / (n as f32) + eps).sqrt();
    (0..n)
        .map(|i| bf16_round(bf16_round(x[i] * inv) * w[i]))
        .collect()
}

pub fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = (1.0f64 / ((sq / n as f64) + eps as f64).sqrt()) as f32;
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

pub fn rms_norm_unweighted_inv(x: &[f32], eps: f32) -> f32 {
    let sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (1.0f64 / ((sq / x.len() as f64) + eps as f64).sqrt()) as f32
}

pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    let var: f64 = x
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let inv = 1.0f64 / (var + eps as f64).sqrt();
    (0..n)
        .map(|i| {
            let z = (((x[i] as f64) - mean) * inv) as f32;
            bf16_round(z * w[i] + b[i])
        })
        .collect()
}

pub fn rope_inv_freqs(theta: f64, rotary_dim: usize) -> Vec<f32> {
    let half = rotary_dim / 2;
    (0..half)
        .map(|j| (theta.powf(-2.0 * (j as f64) / (rotary_dim as f64))) as f32)
        .collect()
}

/// Compute `[half]` `(cos, sin)` using interleaved 3D mRoPE `section = [12, 10, 10]` + `recomposition_frequencies`.
pub fn mrope_cos_sin(pos3: [usize; 3], inv_freq: &[f32], section: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let half = inv_freq.len();
    let mut freqs_t = vec![0.0f32; half];
    let mut freqs_h = vec![0.0f32; half];
    let mut freqs_w = vec![0.0f32; half];
    for j in 0..half {
        freqs_t[j] = (pos3[0] as f32) * inv_freq[j];
        freqs_h[j] = (pos3[1] as f32) * inv_freq[j];
        freqs_w[j] = (pos3[2] as f32) * inv_freq[j];
    }
    let mut merged = freqs_t;
    let h_end = (section[1] * 3).min(half);
    let mut idx = 1usize;
    while idx < h_end {
        merged[idx] = freqs_h[idx];
        idx += 3;
    }
    let w_end = (section[2] * 3).min(half);
    idx = 2;
    while idx < w_end {
        merged[idx] = freqs_w[idx];
        idx += 3;
    }
    let cos = merged.iter().map(|a| a.cos()).collect();
    let sin = merged.iter().map(|a| a.sin()).collect();
    (cos, sin)
}

/// Interleaved rotary rotation (`pair = (x[2*j], x[2*j+1])`, writing back in-place in `[2*j, 2*j+1]`).
pub fn apply_interleaved_rope_inplace(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    debug_assert_eq!(x.len(), half * 2);
    for j in 0..half {
        let a = x[2 * j];
        let b = x[2 * j + 1];
        let c = cos[j];
        let s = sin[j];
        x[2 * j] = a * c - b * s;
        x[2 * j + 1] = b * c + a * s;
    }
}

pub struct CpuIhc {
    pub hc_fn: Vec<f32>,    // [8, 4*H]
    pub hc_base: Vec<f32>,  // [8]
    pub hc_scale: Vec<f32>, // [2]
}

impl CpuIhc {
    pub fn load(pack: &Hy4Pack, prefix: &str) -> Result<Self> {
        Ok(Self {
            hc_fn: pack.read_f32(&format!("{prefix}.hc_pre.hc_fn"))?,
            hc_base: pack.read_f32(&format!("{prefix}.hc_pre.hc_base"))?,
            hc_scale: pack.read_f32(&format!("{prefix}.hc_pre.hc_scale"))?,
        })
    }

    pub fn pre_collapse_norm(
        &self,
        streams: &[f32], // [4, H]
        norm_w: &[f32],
        hc_mult: usize,
        h: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
    ) -> ([f32; 4], Vec<f32>) {
        let flat_len = hc_mult * h;
        let inv = rms_norm_unweighted_inv(streams, rms_eps);
        let mut pre = [0.0f32; 4];
        let mut post = [0.0f32; 4];
        for c in 0..hc_mult {
            let mut d_pre = 0.0f64;
            let mut d_post = 0.0f64;
            let r_pre = &self.hc_fn[c * flat_len..(c + 1) * flat_len];
            let r_post = &self.hc_fn[(hc_mult + c) * flat_len..(hc_mult + c + 1) * flat_len];
            for i in 0..flat_len {
                let sv = streams[i] as f64;
                d_pre += sv * (r_pre[i] as f64);
                d_post += sv * (r_post[i] as f64);
            }
            let lp = (d_pre as f32) * inv * self.hc_scale[0] + self.hc_base[c];
            let lq = (d_post as f32) * inv * self.hc_scale[1] + self.hc_base[hc_mult + c];
            pre[c] = sigmoid_f32(lp) + hc_eps;
            post[c] = hc_mag * sigmoid_f32(lq) + hc_eps;
        }
        let mut collapsed = vec![0.0f32; h];
        for d in 0..h {
            let mut s = 0.0f32;
            for c in 0..hc_mult {
                s += pre[c] * streams[c * h + d];
            }
            collapsed[d] = bf16_round(s);
        }
        (post, rms_norm(&collapsed, norm_w, rms_eps))
    }

    pub fn post_add(streams: &mut [f32], sublayer: &[f32], post: &[f32; 4], hc_mult: usize, h: usize) {
        for c in 0..hc_mult {
            let p = post[c];
            for d in 0..h {
                streams[c * h + d] = bf16_round(streams[c * h + d] + p * sublayer[d]);
            }
        }
    }
}

pub struct CpuHyperHead {
    pub fn_w: Vec<f32>,  // [4, 4*H]
    pub base: Vec<f32>,  // [4]
    pub scale: Vec<f32>, // [1]
}

impl CpuHyperHead {
    pub fn load(pack: &Hy4Pack) -> Result<Self> {
        Ok(Self {
            fn_w: pack.read_f32("model.hc_head.hc_head_fn")?,
            base: pack.read_f32("model.hc_head.hc_head_base")?,
            scale: pack.read_f32("model.hc_head.hc_head_scale")?,
        })
    }

    pub fn collapse(&self, streams: &[f32], hc_mult: usize, h: usize, rms_eps: f32, hc_eps: f32) -> Vec<f32> {
        let flat = hc_mult * h;
        let inv = rms_norm_unweighted_inv(streams, rms_eps);
        let mut w = [0.0f32; 4];
        for c in 0..hc_mult {
            let row = &self.fn_w[c * flat..(c + 1) * flat];
            let dot: f64 = (0..flat).map(|i| (streams[i] as f64) * (row[i] as f64)).sum();
            w[c] = sigmoid_f32((dot as f32) * inv * self.scale[0] + self.base[c]) + hc_eps;
        }
        let mut out = vec![0.0f32; h];
        for d in 0..h {
            let s: f32 = (0..hc_mult).map(|c| w[c] * streams[c * h + d]).sum();
            out[d] = bf16_round(s);
        }
        out
    }
}

pub struct CpuCompressedIndexer {
    pub head_weight_proj: CpuLinear, // [idx_heads, H]
    pub query_proj: CpuLinear,       // [idx_heads * idx_hd, q_lora]
    pub token_key_proj: CpuLinear,   // [idx_hd, H]
    pub token_key_norm: Vec<f32>,    // [idx_hd]
    pub key_val_proj: CpuLinear,     // [idx_hd, idx_hd] F32
    pub key_gate_proj: CpuLinear,    // [idx_hd, idx_hd] F32
    pub intra_group_ape: Vec<f32>,   // [kpool * idx_hd] F32
    pub key_norm: Vec<f32>,          // [idx_hd] F32
}

impl CpuCompressedIndexer {
    pub fn load(pack: &Hy4Pack, attn_prefix: &str) -> Result<Self> {
        let p = format!("{attn_prefix}.compressed_indexer");
        Ok(Self {
            head_weight_proj: CpuLinear::load(pack, &format!("{p}.head_weight_projection"), false)?,
            query_proj: CpuLinear::load(pack, &format!("{p}.query_projection"), false)?,
            token_key_proj: CpuLinear::load(pack, &format!("{p}.token_key_projection"), false)?,
            token_key_norm: pack.read_f32(&format!("{p}.token_key_norm.weight"))?,
            key_val_proj: CpuLinear::load(pack, &format!("{p}.key_value_projection"), false)?,
            key_gate_proj: CpuLinear::load(pack, &format!("{p}.key_gate_projection"), false)?,
            intra_group_ape: pack.read_f32(&format!("{p}.intra_group_ape"))?,
            key_norm: pack.read_f32(&format!("{p}.key_norm.weight"))?,
        })
    }

    pub fn compress_group(&self, group_token_keys: &[Vec<f32>], group_start_pos: [usize; 3], inv_freq: &[f32], cfg: &Hy4Config) -> Vec<f32> {
        let kpool = cfg.index_kpool;
        let hd = cfg.index_head_dim;
        debug_assert_eq!(group_token_keys.len(), kpool);
        let mut vals = Vec::with_capacity(kpool);
        let mut gates = Vec::with_capacity(kpool);
        for s in 0..kpool {
            vals.push(self.key_val_proj.forward_f32(&group_token_keys[s]));
            let mut g = self.key_gate_proj.forward_f32(&group_token_keys[s]);
            for d in 0..hd {
                g[d] += self.intra_group_ape[s * hd + d];
            }
            gates.push(g);
        }
        let mut pooled = vec![0.0f32; hd];
        for d in 0..hd {
            let mut mx = f32::NEG_INFINITY;
            for s in 0..kpool {
                if gates[s][d] > mx {
                    mx = gates[s][d];
                }
            }
            let mut den = 0.0f32;
            let mut ex = [0.0f32; 8];
            for s in 0..kpool {
                ex[s] = (gates[s][d] - mx).exp();
                den += ex[s];
            }
            let mut sum = 0.0f32;
            for s in 0..kpool {
                sum += vals[s][d] * (ex[s] / den);
            }
            pooled[d] = sum;
        }
        let normed = rms_norm_f32(&pooled, &self.key_norm, cfg.rms_norm_eps);
        let mut out: Vec<f32> = normed.into_iter().map(bf16_round).collect();
        let rope_d = cfg.qk_rope_head_dim;
        let nope_d = hd - rope_d;
        let (cos, sin) = mrope_cos_sin(group_start_pos, inv_freq, cfg.mrope_section);
        apply_interleaved_rope_inplace(&mut out[nope_d..hd], &cos, &sin);
        out
    }

    pub fn select_indices_for_query(
        &self,
        x_norm: &[f32],
        q_lat: &[f32],
        pos3: [usize; 3],
        inv_freq: &[f32],
        compressed_groups: &[Vec<f32>],
        q_seq_rank: usize,
        cfg: &Hy4Config,
    ) -> Vec<usize> {
        let nh = cfg.index_n_heads;
        let hd = cfg.index_head_dim;
        let rope_d = cfg.qk_rope_head_dim;
        let nope_d = hd - rope_d;
        let kpool = cfg.index_kpool;

        let mut q = self.query_proj.forward(q_lat);
        let (cos, sin) = mrope_cos_sin(pos3, inv_freq, cfg.mrope_section);
        for h in 0..nh {
            apply_interleaved_rope_inplace(&mut q[h * hd + nope_d..(h + 1) * hd], &cos, &sin);
        }
        let hw = self.head_weight_proj.forward(x_norm);
        let scale = (nh as f32).powf(-0.5) * (hd as f32).powf(-0.5);

        let own_group = q_seq_rank / kpool;
        let prior_groups_available = own_group.min(compressed_groups.len());
        let prior_budget_groups = (cfg.index_topk - kpool) / kpool;

        let selected_groups: Vec<usize> = if prior_groups_available <= prior_budget_groups {
            (0..prior_groups_available).collect()
        } else {
            let mut scored: Vec<(f32, usize)> = (0..prior_groups_available)
                .map(|g| {
                    let kg = &compressed_groups[g];
                    let mut sc = 0.0f32;
                    for h in 0..nh {
                        let qh = &q[h * hd..(h + 1) * hd];
                        let dot: f32 = (0..hd).map(|d| qh[d] * kg[d]).sum();
                        if dot > 0.0 {
                            sc += (hw[h] * scale) * dot;
                        }
                    }
                    (sc, g)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut gs: Vec<usize> = scored[..prior_budget_groups].iter().map(|x| x.1).collect();
            gs.sort_unstable();
            gs
        };

        let mut indices = Vec::with_capacity(cfg.index_topk);
        for g in selected_groups {
            for s in 0..kpool {
                indices.push(g * kpool + s);
            }
        }
        for t in own_group * kpool..=q_seq_rank {
            indices.push(t);
        }
        indices
    }
}

pub struct CpuEngramLayer {
    pub layer0: usize,
    pub hash: Hy4EngramLayerHash,
    pub lookup_table: Vec<i32>,
    pub per_head_norms: Vec<Vec<f32>>, // [total_heads][head_dim]
    pub value_proj: CpuLinear,
    pub key_projs: [CpuLinear; 4],
    pub norm_key: [Vec<f32>; 4],
    pub norm_query: [Vec<f32>; 4],
    pub unified_pre_gamma: Vec<f32>,
    pub unified_per_hc_scales: [Vec<f32>; 4],
}

impl CpuEngramLayer {
    pub fn load(pack: &Hy4Pack, layer0: usize) -> Result<Self> {
        let lp = format!("model.layers.{layer0}.engram_layer");
        let ecfg = pack
            .cfg
            .engram
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing engram cfg for layer {layer0}"))?;
        let lookup_table = pack.read_i32(&format!("{lp}.lookup_table"))?;
        let hash = Hy4EngramLayerHash::build(ecfg, layer0, &lookup_table)?;
        let n_heads = hash.n_heads();
        let mut per_head_norms = Vec::with_capacity(n_heads);
        for hh in 0..n_heads {
            per_head_norms.push(pack.read_f32(&format!("{lp}.lookup_per_head_norms.{hh}.weight"))?);
        }
        let value_proj = CpuLinear::load(pack, &format!("{lp}.value_proj"), true)?;
        let key_projs = [
            CpuLinear::load(pack, &format!("{lp}.key_projs.0"), true)?,
            CpuLinear::load(pack, &format!("{lp}.key_projs.1"), true)?,
            CpuLinear::load(pack, &format!("{lp}.key_projs.2"), true)?,
            CpuLinear::load(pack, &format!("{lp}.key_projs.3"), true)?,
        ];
        let norm_key = [
            pack.read_f32(&format!("{lp}.norm_key.0.weight"))?,
            pack.read_f32(&format!("{lp}.norm_key.1.weight"))?,
            pack.read_f32(&format!("{lp}.norm_key.2.weight"))?,
            pack.read_f32(&format!("{lp}.norm_key.3.weight"))?,
        ];
        let norm_query = [
            pack.read_f32(&format!("{lp}.norm_query.0.weight"))?,
            pack.read_f32(&format!("{lp}.norm_query.1.weight"))?,
            pack.read_f32(&format!("{lp}.norm_query.2.weight"))?,
            pack.read_f32(&format!("{lp}.norm_query.3.weight"))?,
        ];
        let unified_pre_gamma = pack.read_f32(&format!("{lp}.unified_pre_gamma"))?;
        let unified_per_hc_scales = [
            pack.read_f32(&format!("{lp}.unified_per_hc_scales.0"))?,
            pack.read_f32(&format!("{lp}.unified_per_hc_scales.1"))?,
            pack.read_f32(&format!("{lp}.unified_per_hc_scales.2"))?,
            pack.read_f32(&format!("{lp}.unified_per_hc_scales.3"))?,
        ];
        Ok(Self {
            layer0,
            hash,
            lookup_table,
            per_head_norms,
            value_proj,
            key_projs,
            norm_key,
            norm_query,
            unified_pre_gamma,
            unified_per_hc_scales,
        })
    }

    pub fn forward_sequence(
        &self,
        rt: &Hy4EngramRuntime,
        tokens: &[u32],
        history_tail: &[u32],
        pos_start: usize,
        streams: &mut [Vec<f32>], // [T][4*H]
        cfg: &Hy4Config,
    ) -> Result<()> {
        let eps = f32::EPSILON; // matches PyTorch BF16 nn.RMSNorm(eps=None) & calib_ops.cu
        let nh = self.hash.n_heads();
        let ehd = cfg.engram.as_ref().unwrap().head_dim;
        let h = cfg.hidden_size;
        let (row_ids, ple_mask) = self.hash.hash_sequence(
            tokens,
            history_tail,
            pos_start,
            &self.lookup_table,
            cfg.image_token_id,
            cfg.video_token_id,
        );
        let raw_bf16 = rt.fetch_rows_bf16(self.layer0, &row_ids)?;

        for t in 0..tokens.len() {
            if ple_mask[t] == 0 {
                continue;
            }
            let mut emb = vec![0.0f32; nh * ehd];
            for hh in 0..nh {
                let src = &raw_bf16[(t * nh + hh) * ehd..(t * nh + hh + 1) * ehd];
                let vals: Vec<f32> = src.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
                let mx = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = mx.max(1e-12) / 448.0;
                let rt_vals: Vec<f32> = vals
                    .iter()
                    .map(|&v| bf16_round(fp8_e4m3fn_rt(v / sc) * sc))
                    .collect();
                let inv = rms_norm_unweighted_inv(&rt_vals, eps);
                for d in 0..ehd {
                    emb[hh * ehd + d] = bf16_round((rt_vals[d] * inv) * self.per_head_norms[hh][d]);
                }
            }

            let val = self.value_proj.forward(&emb);
            let inv_v = rms_norm_unweighted_inv(&val, eps);
            let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();
            for c in 0..cfg.hc_mult {
                let key_c = self.key_projs[c].forward(&emb);
                let k_norm = rms_norm(&key_c, &self.norm_key[c], eps);
                let q_row = &streams[t][c * h..(c + 1) * h];
                let q_norm = rms_norm(q_row, &self.norm_query[c], eps);
                let dot: f64 = (0..h).map(|d| (k_norm[d] as f64) * (q_norm[d] as f64)).sum();
                let g_raw = (dot as f32) * inv_sqrt_h;
                let sgn = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
                let gate_c = sigmoid_f32(g_raw.abs().max(1e-6).sqrt() * sgn);
                for d in 0..h {
                    let vn = bf16_round(val[d] * inv_v);
                    let main_d = bf16_round(self.unified_pre_gamma[d] * vn);
                    let add_d = gate_c * main_d + self.unified_per_hc_scales[c][d] * main_d;
                    streams[t][c * h + d] = bf16_round(streams[t][c * h + d] + add_d);
                }
            }
        }
        Ok(())
    }
}

pub struct CpuMlaAttn {
    pub nh: usize,
    pub window: usize, // 0 = full/indexed, >0 = sliding
    pub theta: f64,
    pub q_a_proj: CpuLinear,
    pub q_a_norm: Vec<f32>,
    pub q_b_proj: CpuLinear,
    pub kv_a_proj: CpuLinear,
    pub kv_a_norm: Vec<f32>,
    pub w_uk: Vec<f32>, // [nh, qk_nope, kv_lora]
    pub w_uv: Vec<f32>, // [nh, v_hd, kv_lora]
    pub linear_gate: CpuLinear,
    pub o_proj: CpuLinear,
    pub sinks: Vec<f32>,
    pub post_proj_norm: Vec<f32>,
    pub indexer: Option<CpuCompressedIndexer>,
}

impl CpuMlaAttn {
    pub fn load(pack: &Hy4Pack, attn_prefix: &str, nh: usize, window: usize, theta: f64, has_indexer: bool, cfg: &Hy4Config) -> Result<Self> {
        let kvb = pack.read_f32(&format!("{attn_prefix}.kv_b_proj.weight"))?;
        let row_per_h = cfg.qk_nope_head_dim + cfg.v_head_dim;
        let mut w_uk = Vec::with_capacity(nh * cfg.qk_nope_head_dim * cfg.kv_lora_rank);
        let mut w_uv = Vec::with_capacity(nh * cfg.v_head_dim * cfg.kv_lora_rank);
        for h in 0..nh {
            let base = h * row_per_h * cfg.kv_lora_rank;
            w_uk.extend_from_slice(&kvb[base..base + cfg.qk_nope_head_dim * cfg.kv_lora_rank]);
            w_uv.extend_from_slice(
                &kvb[base + cfg.qk_nope_head_dim * cfg.kv_lora_rank..base + row_per_h * cfg.kv_lora_rank],
            );
        }
        let indexer = if has_indexer && pack.has(&format!("{attn_prefix}.compressed_indexer.token_key_projection.weight")) {
            Some(CpuCompressedIndexer::load(pack, attn_prefix)?)
        } else {
            None
        };
        Ok(Self {
            nh,
            window,
            theta,
            q_a_proj: CpuLinear::load(pack, &format!("{attn_prefix}.q_a_proj"), false)?,
            q_a_norm: pack.read_f32(&format!("{attn_prefix}.q_a_layernorm.weight"))?,
            q_b_proj: CpuLinear::load(pack, &format!("{attn_prefix}.q_b_proj"), false)?,
            kv_a_proj: CpuLinear::load(pack, &format!("{attn_prefix}.kv_a_proj_with_mqa"), false)?,
            kv_a_norm: pack.read_f32(&format!("{attn_prefix}.kv_a_layernorm.weight"))?,
            w_uk,
            w_uv,
            linear_gate: CpuLinear::load(pack, &format!("{attn_prefix}.linear_gate"), false)?,
            o_proj: CpuLinear::load(pack, &format!("{attn_prefix}.o_proj"), false)?,
            sinks: pack.read_f32(&format!("{attn_prefix}.learnable_sink_param"))?,
            post_proj_norm: pack.read_f32(&format!("{attn_prefix}.post_proj_norm.weight"))?,
            indexer,
        })
    }
}

#[derive(Default, Clone)]
pub struct CpuAttnKvLayer {
    pub kv_cat: Vec<Vec<f32>>,              // [seq][576]
    pub indexer_token_keys: Vec<Vec<f32>>,  // [seq][128]
    pub indexer_pos: Vec<[usize; 3]>,       // [seq][3]
    pub compressed_groups: Vec<Vec<f32>>,   // [G][128]
}

pub enum CpuMlp {
    Dense {
        gate: CpuLinear,
        up: CpuLinear,
        down: CpuLinear,
        post_norm: Option<Vec<f32>>,
    },
    LatentMoe {
        router_gate: CpuLinear,
        router_bias: Vec<f32>,
        routed_down: CpuLinear,
        routed_up: CpuLinear,
        shared_gate: CpuLinear,
        shared_up: CpuLinear,
        shared_down: CpuLinear,
        combine_norm: Vec<f32>,
        tfp5: KimiTfq5LayerHost,
    },
}

impl CpuMlp {
    pub fn forward(&self, x: &[f32], tables: &Tfq5Tables, cfg: &Hy4Config) -> Vec<f32> {
        match self {
            CpuMlp::Dense { gate, up, down, post_norm } => {
                let g = gate.forward(x);
                let u = up.forward(x);
                let act: Vec<f32> = (0..g.len()).map(|i| bf16_round(silu_f32(g[i]) * u[i])).collect();
                let d = down.forward(&act);
                if let Some(nw) = post_norm {
                    rms_norm(&d, nw, cfg.rms_norm_eps)
                } else {
                    d
                }
            }
            CpuMlp::LatentMoe {
                router_gate,
                router_bias,
                routed_down,
                routed_up,
                shared_gate,
                shared_up,
                shared_down,
                combine_norm,
                tfp5,
            } => {
                let logits = router_gate.forward_f32(x);
                let ne = cfg.n_routed_experts;
                let mut scores = Vec::with_capacity(ne);
                for e in 0..ne {
                    let s = sigmoid_f32(logits[e]);
                    scores.push((s + router_bias[e], s, e));
                }
                scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                let k = cfg.num_experts_per_tok;
                let mut wsum = 0.0f32;
                for i in 0..k {
                    wsum += scores[i].1;
                }
                let routed_in = routed_down.forward(x);
                let ml = cfg.moe_hidden_size;
                let mi = cfg.moe_intermediate_size;
                let n_sc_gu = (mi / 128) * (ml / 128);
                let n_sc_dn = (ml / 128) * (mi / 128);
                let mut routed_acc = vec![0.0f32; ml];

                for i in 0..k {
                    let (_, s_raw, e) = scores[i];
                    let weight = if cfg.norm_topk_prob {
                        (s_raw / (wsum + 1e-20)) * cfg.routed_scaling_factor
                    } else {
                        s_raw * cfg.routed_scaling_factor
                    };
                    let w1_s = tfp5.w1_word_offs[e] as usize;
                    let w1_e = if e + 1 < ne { tfp5.w1_word_offs[e + 1] as usize } else { tfp5.w1_w.len() };
                    let w3_s = tfp5.w3_word_offs[e] as usize;
                    let w3_e = if e + 1 < ne { tfp5.w3_word_offs[e + 1] as usize } else { tfp5.w3_w.len() };
                    let w2_s = tfp5.w2_word_offs[e] as usize;
                    let w2_e = if e + 1 < ne { tfp5.w2_word_offs[e + 1] as usize } else { tfp5.w2_w.len() };

                    let gv = tfq5_gemv_cpu_f32(
                        &tfp5.w1_w[w1_s..w1_e],
                        &tfp5.w1_scales[e * n_sc_gu..(e + 1) * n_sc_gu],
                        &tfp5.w1_su[e * ml..(e + 1) * ml],
                        &tfp5.w1_sv[e * mi..(e + 1) * mi],
                        &tables.lut_f32,
                        tfp5.w1_rx2[e] as u32,
                        mi,
                        ml,
                        &routed_in,
                    );
                    let uv = tfq5_gemv_cpu_f32(
                        &tfp5.w3_w[w3_s..w3_e],
                        &tfp5.w3_scales[e * n_sc_gu..(e + 1) * n_sc_gu],
                        &tfp5.w3_su[e * ml..(e + 1) * ml],
                        &tfp5.w3_sv[e * mi..(e + 1) * mi],
                        &tables.lut_f32,
                        tfp5.w3_rx2[e] as u32,
                        mi,
                        ml,
                        &routed_in,
                    );
                    let limit = cfg.swiglu_limit;
                    let hidden: Vec<f32> = (0..mi)
                        .map(|j| {
                            let gc = if limit > 0.0 { gv[j].min(limit) } else { gv[j] };
                            let uc = if limit > 0.0 { uv[j].clamp(-limit, limit) } else { uv[j] };
                            silu_f32(gc) * uc
                        })
                        .collect();
                    let dv = tfq5_gemv_cpu_f32(
                        &tfp5.w2_w[w2_s..w2_e],
                        &tfp5.w2_scales[e * n_sc_dn..(e + 1) * n_sc_dn],
                        &tfp5.w2_su[e * mi..(e + 1) * mi],
                        &tfp5.w2_sv[e * ml..(e + 1) * ml],
                        &tables.lut_f32,
                        tfp5.w2_rx2[e] as u32,
                        ml,
                        mi,
                        &hidden,
                    );
                    for j in 0..ml {
                        routed_acc[j] += weight * dv[j];
                    }
                }
                let routed_bf16: Vec<f32> = routed_acc.into_iter().map(bf16_round).collect();
                let routed_out = routed_up.forward(&routed_bf16);

                let sg = shared_gate.forward(x);
                let su = shared_up.forward(x);
                let sact: Vec<f32> = (0..sg.len()).map(|i| bf16_round(silu_f32(sg[i]) * su[i])).collect();
                let shared_out = shared_down.forward(&sact);

                let sum: Vec<f32> = (0..cfg.hidden_size)
                    .map(|i| bf16_round(routed_out[i] + shared_out[i]))
                    .collect();
                rms_norm(&sum, combine_norm, cfg.rms_norm_eps)
            }
        }
    }
}

pub struct CpuTargetLayer {
    pub hc_attn: CpuIhc,
    pub input_norm: Vec<f32>,
    pub attn: CpuMlaAttn,
    pub hc_mlp: CpuIhc,
    pub post_attn_norm: Vec<f32>,
    pub engram: Option<CpuEngramLayer>,
    pub mlp: CpuMlp,
}

pub struct CpuDflyLayer {
    pub input_norm: Vec<f32>,
    pub attn: CpuMlaAttn,
    pub post_attn_norm: Vec<f32>,
    pub mlp: CpuMlp,
}

pub struct CpuHiddenCorrection {
    pub hidden_norm: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub gate_proj: CpuLinear,
    pub up_proj: CpuLinear,
    pub down_proj: CpuLinear,
}

pub struct CpuDflyModel {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: CpuLinear,
    pub gate: Vec<f32>,
    pub layers: Vec<CpuDflyLayer>,
    pub final_norm: Vec<f32>,
    pub hidden_correction: Option<CpuHiddenCorrection>,
    pub confidence_head: Option<CpuLinear>,
}

pub struct CpuVitLayer {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub q_proj: CpuLinear,
    pub k_proj: CpuLinear,
    pub v_proj: CpuLinear,
    pub o_proj: CpuLinear,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1: CpuLinear,
    pub fc2: CpuLinear,
}

pub struct CpuVit {
    pub patch_w: Vec<f32>, // [1152, 3*16*16]
    pub patch_b: Vec<f32>,
    pub pos_embed: Vec<f32>, // [16385, 1152]
    pub layers: Vec<CpuVitLayer>,
    pub perceive_norm: Vec<f32>,
    pub perceive_proj0_w: Vec<f32>, // [4608, 1152*4]
    pub perceive_proj0_b: Vec<f32>,
    pub perceive_proj2: CpuLinear,  // [3072, 4608]
    pub image_newline: Vec<f32>,
}

pub struct Hy4CpuModel {
    pub cfg: Hy4Config,
    pub tables: Tfq5Tables,
    pub embed_tokens: Vec<f32>,
    pub lm_head: CpuLinear,
    pub norm_w: Vec<f32>,
    pub hc_head: CpuHyperHead,
    pub layers: Vec<CpuTargetLayer>,
    pub engram_rt: Option<Hy4EngramRuntime>,
    pub dfly: Option<CpuDflyModel>,
    pub vit: Option<CpuVit>,
}

impl Hy4CpuModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let pack = Hy4Pack::open(dir)?;
        let cfg = pack.cfg.clone();
        let tables = pack.read_tfq5_tables()?;
        let embed_tokens = pack.read_f32("model.embed_tokens.weight")?;
        let lm_head = CpuLinear::load(&pack, "lm_head", false)?;
        let norm_w = pack.read_f32("model.norm.weight")?;
        let hc_head = CpuHyperHead::load(&pack)?;
        let engram_rt = Hy4EngramRuntime::open(dir, &cfg, crate::hy4::config::EngramRamMode::Off, 64)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.layers.{l}");
            let is_sparse = cfg.layer_attn[l] == LayerAttnKind::IndexedSparse;
            let nh = cfg.num_heads_for_layer(l);
            let win = if is_sparse { 0 } else { cfg.sliding_window };
            let theta = cfg.rope_theta_for_layer(l);
            let engram = if cfg
                .engram
                .as_ref()
                .map_or(false, |e| e.layer_ids_1based.contains(&(l + 1)))
            {
                Some(CpuEngramLayer::load(&pack, l)?)
            } else {
                None
            };
            let mlp = match cfg.layer_mlp[l] {
                LayerMlpKind::Dense => CpuMlp::Dense {
                    gate: CpuLinear::load(&pack, &format!("{lp}.mlp.gate_proj"), false)?,
                    up: CpuLinear::load(&pack, &format!("{lp}.mlp.up_proj"), false)?,
                    down: CpuLinear::load(&pack, &format!("{lp}.mlp.down_proj"), false)?,
                    post_norm: if pack.has(&format!("{lp}.mlp.post_fc2_norm.weight")) {
                        Some(pack.read_f32(&format!("{lp}.mlp.post_fc2_norm.weight"))?)
                    } else {
                        None
                    },
                },
                LayerMlpKind::LatentMoe => {
                    let rd = pack.open_tfq5_layer(l)?;
                    let tfp5 = rd.load_ep_range(0, cfg.n_routed_experts, cfg.moe_hidden_size, cfg.moe_intermediate_size)?;
                    CpuMlp::LatentMoe {
                        router_gate: CpuLinear::load(&pack, &format!("{lp}.mlp.gate"), false)?,
                        router_bias: pack.read_f32(&format!("{lp}.mlp.gate.e_score_correction_bias"))?,
                        routed_down: CpuLinear::load(&pack, &format!("{lp}.mlp.routed_expert_down_proj"), false)?,
                        routed_up: CpuLinear::load(&pack, &format!("{lp}.mlp.routed_expert_up_proj"), false)?,
                        shared_gate: CpuLinear::load(&pack, &format!("{lp}.mlp.shared_experts.gate_proj"), false)?,
                        shared_up: CpuLinear::load(&pack, &format!("{lp}.mlp.shared_experts.up_proj"), false)?,
                        shared_down: CpuLinear::load(&pack, &format!("{lp}.mlp.shared_experts.down_proj"), false)?,
                        combine_norm: pack.read_f32(&format!("{lp}.mlp.combine_output_norm.weight"))?,
                        tfp5,
                    }
                }
            };
            layers.push(CpuTargetLayer {
                hc_attn: CpuIhc::load(&pack, &format!("{lp}.hc_attn_layer"))?,
                input_norm: pack.read_f32(&format!("{lp}.input_layernorm.weight"))?,
                attn: CpuMlaAttn::load(&pack, &format!("{lp}.self_attn"), nh, win, theta, is_sparse, &cfg)?,
                hc_mlp: CpuIhc::load(&pack, &format!("{lp}.hc_mlp_layer"))?,
                post_attn_norm: pack.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?,
                engram,
                mlp,
            });
        }

        let dfly = if let Some(ref dc) = cfg.dfly {
            if pack.has("model.dfly_layers.0.self_attn.q_a_proj.weight") {
                let mut dl = Vec::with_capacity(dc.num_hidden_layers);
                for i in 0..dc.num_hidden_layers {
                    let dp = format!("model.dfly_layers.{i}");
                    dl.push(CpuDflyLayer {
                        input_norm: pack.read_f32(&format!("{dp}.input_layernorm.weight"))?,
                        attn: CpuMlaAttn::load(
                            &pack,
                            &format!("{dp}.self_attn"),
                            cfg.sparse_num_heads,
                            0,
                            cfg.rope_theta_sparse,
                            false,
                            &cfg,
                        )?,
                        post_attn_norm: pack.read_f32(&format!("{dp}.post_attention_layernorm.weight"))?,
                        mlp: CpuMlp::Dense {
                            gate: CpuLinear::load(&pack, &format!("{dp}.mlp.gate_proj"), false)?,
                            up: CpuLinear::load(&pack, &format!("{dp}.mlp.up_proj"), false)?,
                            down: CpuLinear::load(&pack, &format!("{dp}.mlp.down_proj"), false)?,
                            post_norm: None,
                        },
                    });
                }
                let hidden_correction = if pack.has("model.dfly_layers.hidden_correction.gate_proj.weight") {
                    Some(CpuHiddenCorrection {
                        hidden_norm: pack.read_f32("model.dfly_layers.hidden_correction.hidden_norm.weight")?,
                        embed_norm: pack.read_f32("model.dfly_layers.hidden_correction.embed_norm.weight")?,
                        gate_proj: CpuLinear::load(&pack, "model.dfly_layers.hidden_correction.gate_proj", false)?,
                        up_proj: CpuLinear::load(&pack, "model.dfly_layers.hidden_correction.up_proj", false)?,
                        down_proj: CpuLinear::load(&pack, "model.dfly_layers.hidden_correction.down_proj", false)?,
                    })
                } else {
                    None
                };
                let confidence_head = if pack.has("model.dfly_layers.confidence_head.proj.weight") {
                    Some(CpuLinear::load(&pack, "model.dfly_layers.confidence_head.proj", true)?)
                } else {
                    None
                };
                Some(CpuDflyModel {
                    enorm: pack.read_f32("model.dfly_layers.mtp_fusion.enorm.weight")?,
                    hnorm: pack.read_f32("model.dfly_layers.mtp_fusion.hnorm.weight")?,
                    eh_proj: CpuLinear::load(&pack, "model.dfly_layers.mtp_fusion.eh_proj", false)?,
                    gate: pack.read_f32("model.dfly_layers.mtp_fusion.gate")?,
                    layers: dl,
                    final_norm: pack.read_f32("model.dfly_layers.final_norm.weight")?,
                    hidden_correction,
                    confidence_head,
                })
            } else {
                None
            }
        } else {
            None
        };

        let vit = if pack.has("vit.embeddings.patch_embedding.weight") {
            let vcfg = cfg.vision.as_ref().unwrap();
            let mut vl = Vec::with_capacity(vcfg.num_hidden_layers);
            for i in 0..vcfg.num_hidden_layers {
                let vp = format!("vit.layers.{i}");
                vl.push(CpuVitLayer {
                    ln1_w: pack.read_f32(&format!("{vp}.input_layernorm.weight"))?,
                    ln1_b: pack.read_f32(&format!("{vp}.input_layernorm.bias"))?,
                    q_proj: CpuLinear::load(&pack, &format!("{vp}.self_attn.q_proj"), true)?,
                    k_proj: CpuLinear::load(&pack, &format!("{vp}.self_attn.k_proj"), true)?,
                    v_proj: CpuLinear::load(&pack, &format!("{vp}.self_attn.v_proj"), true)?,
                    o_proj: CpuLinear::load(&pack, &format!("{vp}.self_attn.o_proj"), true)?,
                    ln2_w: pack.read_f32(&format!("{vp}.post_attention_layernorm.weight"))?,
                    ln2_b: pack.read_f32(&format!("{vp}.post_attention_layernorm.bias"))?,
                    fc1: CpuLinear::load(&pack, &format!("{vp}.mlp.dense_h_to_4h"), true)?,
                    fc2: CpuLinear::load(&pack, &format!("{vp}.mlp.dense_4h_to_h"), true)?,
                });
            }
            Some(CpuVit {
                patch_w: pack.read_f32("vit.embeddings.patch_embedding.weight")?,
                patch_b: pack.read_f32("vit.embeddings.patch_embedding.bias")?,
                pos_embed: pack.read_f32("vit.embeddings.position_embedding.weight")?,
                layers: vl,
                perceive_norm: pack.read_f32("vit.perceive.norm.weight")?,
                perceive_proj0_w: pack.read_f32("vit.perceive.proj.0.weight")?,
                perceive_proj0_b: pack.read_f32("vit.perceive.proj.0.bias")?,
                perceive_proj2: CpuLinear::load(&pack, "vit.perceive.proj.2", true)?,
                image_newline: pack.read_f32("vit.perceive.image_newline")?,
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            tables,
            embed_tokens,
            lm_head,
            norm_w,
            hc_head,
            layers,
            engram_rt,
            dfly,
            vit,
        })
    }

    pub fn embed_token(&self, id: u32) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let idx = (id as usize).min(self.cfg.vocab_size - 1);
        self.embed_tokens[idx * h..(idx + 1) * h].to_vec()
    }

    pub(crate) fn attn_token(
        &self,
        attn: &CpuMlaAttn,
        x_norm: &[f32],
        pos3: [usize; 3],
        inv_freq: &[f32],
        kv_state: &mut CpuAttnKvLayer,
        external_kv: Option<(&CpuAttnKvLayer, &[usize])>,
    ) -> Vec<f32> {
        let h_in = self.cfg.hidden_size;
        let nh = attn.nh;
        let kv_lora = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let qk_dim = qk_nope + qk_rope;
        let v_hd = self.cfg.v_head_dim;
        let scale = (qk_dim as f32).powf(-0.5);

        let ql = rms_norm(&attn.q_a_proj.forward(x_norm), &attn.q_a_norm, self.cfg.rms_norm_eps);
        let mut q_full = attn.q_b_proj.forward(&ql);
        let (cos, sin) = mrope_cos_sin(pos3, inv_freq, self.cfg.mrope_section);
        for hd in 0..nh {
            let r_off = hd * qk_dim + qk_nope;
            apply_interleaved_rope_inplace(&mut q_full[r_off..r_off + qk_rope], &cos, &sin);
        }

        let kv_raw = attn.kv_a_proj.forward(x_norm);
        let c_kv = rms_norm(&kv_raw[..kv_lora], &attn.kv_a_norm, self.cfg.rms_norm_eps);
        let mut k_rope = kv_raw[kv_lora..kv_lora + qk_rope].to_vec();
        apply_interleaved_rope_inplace(&mut k_rope, &cos, &sin);
        let mut kv_cat = Vec::with_capacity(kv_lora + qk_rope);
        kv_cat.extend_from_slice(&c_kv);
        kv_cat.extend_from_slice(&k_rope);

        let q_rank = kv_state.kv_cat.len();
        kv_state.kv_cat.push(kv_cat);

        // Determine attended keys in self KV state + optional external target KV (for DFly2)
        let allowed_self: Vec<usize> = if let Some(ref idx) = attn.indexer {
            let tk = rms_norm(&idx.token_key_proj.forward(x_norm), &idx.token_key_norm, self.cfg.rms_norm_eps);
            kv_state.indexer_token_keys.push(tk);
            kv_state.indexer_pos.push(pos3);
            if kv_state.indexer_token_keys.len() % self.cfg.index_kpool == 0 {
                let n = kv_state.indexer_token_keys.len();
                let g0 = n - self.cfg.index_kpool;
                let grp = idx.compress_group(
                    &kv_state.indexer_token_keys[g0..n],
                    kv_state.indexer_pos[g0],
                    inv_freq,
                    &self.cfg,
                );
                kv_state.compressed_groups.push(grp);
            }
            idx.select_indices_for_query(
                x_norm,
                &ql,
                pos3,
                inv_freq,
                &kv_state.compressed_groups,
                q_rank,
                &self.cfg,
            )
        } else if attn.window > 0 {
            let start = (q_rank + 1).saturating_sub(attn.window);
            (start..=q_rank).collect()
        } else {
            (0..=q_rank).collect()
        };

        // Absorbed attention per head
        let gate_act = attn.linear_gate.forward(x_norm);
        let mut o_pre = vec![0.0f32; nh * v_hd];
        for head in 0..nh {
            let q_h = &q_full[head * qk_dim..(head + 1) * qk_dim];
            // q_abs = [q_nope @ w_uk_h, q_rope]
            let wuk_h = &attn.w_uk[head * qk_nope * kv_lora..(head + 1) * qk_nope * kv_lora];
            let mut q_abs = vec![0.0f32; kv_lora + qk_rope];
            for r in 0..kv_lora {
                let mut acc = 0.0f64;
                for d in 0..qk_nope {
                    acc += (q_h[d] as f64) * (wuk_h[d * kv_lora + r] as f64);
                }
                q_abs[r] = acc as f32;
            }
            q_abs[kv_lora..kv_lora + qk_rope].copy_from_slice(&q_h[qk_nope..qk_dim]);

            let mut m_run = attn.sinks[head];
            let mut l_run = 1.0f32;
            let mut o_lat = vec![0.0f32; kv_lora];

            let mut visit_kv = |kj: &[f32]| {
                let mut dot = 0.0f64;
                for d in 0..kv_lora + qk_rope {
                    dot += (q_abs[d] as f64) * (kj[d] as f64);
                }
                let sc = (dot as f32) * scale;
                let m_new = m_run.max(sc);
                let alpha = (m_run - m_new).exp();
                let p = (sc - m_new).exp();
                for d in 0..kv_lora {
                    o_lat[d] = o_lat[d] * alpha + p * kj[d];
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
            };

            if let Some((ext_kv, ext_idx)) = external_kv {
                for &ei in ext_idx {
                    visit_kv(&ext_kv.kv_cat[ei]);
                }
            }
            for &si in &allowed_self {
                visit_kv(&kv_state.kv_cat[si]);
            }
            let inv_l = 1.0f32 / l_run;
            for d in 0..kv_lora {
                o_lat[d] *= inv_l;
            }

            let wuv_h = &attn.w_uv[head * v_hd * kv_lora..(head + 1) * v_hd * kv_lora];
            for r in 0..v_hd {
                let mut acc = 0.0f64;
                for c in 0..kv_lora {
                    acc += (wuv_h[r * kv_lora + c] as f64) * (o_lat[c] as f64);
                }
                let g = sigmoid_f32(gate_act[head * v_hd + r]);
                o_pre[head * v_hd + r] = bf16_round((acc as f32) * g);
            }
        }
        let proj = attn.o_proj.forward(&o_pre);
        debug_assert_eq!(proj.len(), h_in);
        rms_norm(&proj, &attn.post_proj_norm, self.cfg.rms_norm_eps)
    }

    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        vis: Option<(&[f32], &[[usize; 3]])>,
        kv: &mut [CpuAttnKvLayer],
        history_tokens: &mut Vec<u32>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.cfg.hidden_size;
        let t_tot = tokens.len();
        ensure!(kv.len() == self.cfg.num_hidden_layers);

        let pos_start = history_tokens.len();
        let pos3_list: Vec<[usize; 3]> = if let Some((_, p3)) = vis {
            p3.to_vec()
        } else {
            (0..t_tot).map(|t| [pos_start + t; 3]).collect()
        };

        let mut streams: Vec<Vec<f32>> = Vec::with_capacity(t_tot);
        let mut vis_cur = 0usize;
        for &id in tokens.iter() {
            let emb = if let Some((vfeats, _)) = vis {
                if id == self.cfg.image_token_id || id == self.cfg.video_token_id {
                    let s = vfeats[vis_cur * h..(vis_cur + 1) * h].to_vec();
                    vis_cur += 1;
                    s
                } else {
                    self.embed_token(id)
                }
            } else {
                self.embed_token(id)
            };
            let mut st = Vec::with_capacity(self.cfg.hc_mult * h);
            for _ in 0..self.cfg.hc_mult {
                st.extend_from_slice(&emb);
            }
            streams.push(st);
        }

        let inv_sparse = rope_inv_freqs(self.cfg.rope_theta_sparse, self.cfg.qk_rope_head_dim);
        let inv_swa = rope_inv_freqs(self.cfg.rope_theta_swa, self.cfg.qk_rope_head_dim);

        for (l, layer) in self.layers.iter().enumerate() {
            let inv_f = if self.cfg.layer_attn[l] == LayerAttnKind::IndexedSparse {
                &inv_sparse
            } else {
                &inv_swa
            };

            if let Some(ref eng) = layer.engram {
                if let Some(ref rt) = self.engram_rt {
                    eng.forward_sequence(rt, tokens, history_tokens, pos_start, &mut streams, &self.cfg)?;
                }
            }

            for t in 0..t_tot {
                let (post_a, x_norm) = layer.hc_attn.pre_collapse_norm(
                    &streams[t],
                    &layer.input_norm,
                    self.cfg.hc_mult,
                    h,
                    self.cfg.rms_norm_eps,
                    self.cfg.hc_eps,
                    self.cfg.hc_magnitude,
                );
                let a_out = self.attn_token(&layer.attn, &x_norm, pos3_list[t], inv_f, &mut kv[l], None);
                CpuIhc::post_add(&mut streams[t], &a_out, &post_a, self.cfg.hc_mult, h);
            }

            for t in 0..t_tot {
                let (post_m, x_norm) = layer.hc_mlp.pre_collapse_norm(
                    &streams[t],
                    &layer.post_attn_norm,
                    self.cfg.hc_mult,
                    h,
                    self.cfg.rms_norm_eps,
                    self.cfg.hc_eps,
                    self.cfg.hc_magnitude,
                );
                let m_out = layer.mlp.forward(&x_norm, &self.tables, &self.cfg);
                CpuIhc::post_add(&mut streams[t], &m_out, &post_m, self.cfg.hc_mult, h);
            }
        }

        history_tokens.extend_from_slice(tokens);

        let mut last_hidden_all = vec![0.0f32; t_tot * h];
        for t in 0..t_tot {
            let col = self.hc_head.collapse(
                &streams[t],
                self.cfg.hc_mult,
                h,
                self.cfg.rms_norm_eps,
                self.cfg.hc_eps,
            );
            let fn_out = rms_norm(&col, &self.norm_w, self.cfg.rms_norm_eps);
            last_hidden_all[t * h..(t + 1) * h].copy_from_slice(&fn_out);
        }
        let last_logits = self.lm_head.forward_f32(&last_hidden_all[(t_tot - 1) * h..t_tot * h]);
        Ok((last_logits, last_hidden_all))
    }

    /// Run 5L `DFly2` block drafting from anchor token `anchor` at KV position `anchor_pos` (`ctx_len` prior tokens).
    /// Returns `(proposals, probs_per_slot, confidences)`.
    pub fn draft_dfly_block(
        &self,
        anchor: u32,
        anchor_pos: usize,
        prev_target_hidden: Option<&[f32]>,
        target_kv: &[CpuAttnKvLayer],
        target_last_x_norm: Option<&[f32]>,
        target_last_q_lat: Option<&[f32]>,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
        let dfly = self.dfly.as_ref().ok_or_else(|| anyhow::anyhow!("dfly not loaded"))?;
        let dcfg = self.cfg.dfly.as_ref().unwrap();
        let bsz = dcfg.block_size;
        let h = self.cfg.hidden_size;
        let inv_sparse = rope_inv_freqs(self.cfg.rope_theta_sparse, self.cfg.qk_rope_head_dim);

        let mut block_h: Vec<Vec<f32>> = Vec::with_capacity(bsz);
        let a_emb = self.embed_token(anchor);
        let m_emb = self.embed_token(dcfg.mask_token_id);

        let mut slot0 = a_emb.clone();
        if let Some(prev_h) = prev_target_hidden {
            let en = rms_norm(&a_emb, &dfly.enorm, self.cfg.rms_norm_eps);
            let hn = rms_norm(prev_h, &dfly.hnorm, self.cfg.rms_norm_eps);
            let mut cat = Vec::with_capacity(2 * h);
            cat.extend_from_slice(&en);
            cat.extend_from_slice(&hn);
            let f = dfly.eh_proj.forward(&cat);
            for d in 0..h {
                slot0[d] = bf16_round(slot0[d] + dfly.gate[d] * f[d]);
            }
        }
        block_h.push(slot0);
        for _ in 1..bsz {
            block_h.push(m_emb.clone());
        }

        for (i, dl) in dfly.layers.iter().enumerate() {
            let t_kv_idx = dcfg.target_kv_layers[i.min(dcfg.target_kv_layers.len() - 1)];
            let ext_kv = &target_kv[t_kv_idx];
            // Pick up to target_index_topk target keys (or all available when anchor_pos <= topk)
            let n_ctx = anchor_pos.min(ext_kv.kv_cat.len());
            let ext_idx: Vec<usize> = if n_ctx <= dcfg.target_index_topk {
                (0..n_ctx).collect()
            } else if let (Some(idxr), Some(xn), Some(ql)) = (&self.layers[t_kv_idx].attn.indexer, target_last_x_norm, target_last_q_lat) {
                idxr.select_indices_for_query(
                    xn,
                    ql,
                    [anchor_pos.saturating_sub(1); 3],
                    &inv_sparse,
                    &ext_kv.compressed_groups,
                    n_ctx.saturating_sub(1),
                    &self.cfg,
                )
            } else {
                (n_ctx - dcfg.target_index_topk..n_ctx).collect()
            };

            let mut local_kv = CpuAttnKvLayer::default();
            let mut normed_in = Vec::with_capacity(bsz);
            for j in 0..bsz {
                normed_in.push(rms_norm(&block_h[j], &dl.input_norm, self.cfg.rms_norm_eps));
            }
            if dcfg.attn_causal {
                for j in 0..bsz {
                    let a_out = self.attn_token(
                        &dl.attn,
                        &normed_in[j],
                        [anchor_pos + j; 3],
                        &inv_sparse,
                        &mut local_kv,
                        Some((ext_kv, &ext_idx)),
                    );
                    for d in 0..h {
                        block_h[j][d] = bf16_round(block_h[j][d] + a_out[d]);
                    }
                }
            } else {
                // Non-causal block attention: first build all block KVs, then attend across full block
                for j in 0..bsz {
                    let _ = self.attn_token(
                        &dl.attn,
                        &normed_in[j],
                        [anchor_pos + j; 3],
                        &inv_sparse,
                        &mut local_kv,
                        None,
                    );
                }
                let mut full_kv = CpuAttnKvLayer::default();
                let mut full_idx = Vec::with_capacity(ext_idx.len() + bsz);
                for &ei in &ext_idx {
                    full_kv.kv_cat.push(ext_kv.kv_cat[ei].clone());
                    full_idx.push(full_idx.len());
                }
                for j in 0..bsz {
                    full_kv.kv_cat.push(local_kv.kv_cat[j].clone());
                    full_idx.push(full_idx.len());
                }
                for j in 0..bsz {
                    let mut tmp = CpuAttnKvLayer::default();
                    let a_out = self.attn_token(
                        &dl.attn,
                        &normed_in[j],
                        [anchor_pos + j; 3],
                        &inv_sparse,
                        &mut tmp,
                        Some((&full_kv, &full_idx)),
                    );
                    for d in 0..h {
                        block_h[j][d] = bf16_round(block_h[j][d] + a_out[d]);
                    }
                }
            }
            for j in 0..bsz {
                let mn = rms_norm(&block_h[j], &dl.post_attn_norm, self.cfg.rms_norm_eps);
                let mo = dl.mlp.forward(&mn, &self.tables, &self.cfg);
                for d in 0..h {
                    block_h[j][d] = bf16_round(block_h[j][d] + mo[d]);
                }
            }
        }

        let mut proposals = Vec::with_capacity(bsz - 1);
        let mut draft_probs = Vec::with_capacity(bsz - 1);
        let mut confs = Vec::with_capacity(bsz - 1);
        let mut prev_tok = anchor;
        for j in 1..bsz {
            let fn_j = rms_norm(&block_h[j], &dfly.final_norm, self.cfg.rms_norm_eps);
            if let Some(ref ch) = dfly.confidence_head {
                let cl = ch.forward_f32(&fn_j)[0];
                confs.push(sigmoid_f32(cl));
            }
            let corr = if let Some(ref hc) = dfly.hidden_correction {
                let h_n = rms_norm(&fn_j, &hc.hidden_norm, self.cfg.rms_norm_eps);
                let e_n = rms_norm(&self.embed_token(prev_tok), &hc.embed_norm, self.cfg.rms_norm_eps);
                let mut cat = Vec::with_capacity(2 * h);
                cat.extend_from_slice(&h_n);
                cat.extend_from_slice(&e_n);
                let g = hc.gate_proj.forward(&cat);
                let u = hc.up_proj.forward(&cat);
                let act: Vec<f32> = (0..g.len()).map(|k| bf16_round(silu_f32(g[k]) * u[k])).collect();
                let dlt = hc.down_proj.forward(&act);
                (0..h).map(|d| bf16_round(fn_j[d] + dlt[d])).collect()
            } else {
                fn_j
            };
            let logits = self.lm_head.forward_f32(&corr);
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut probs = vec![0.0f32; logits.len()];
            let mut best_id = 0usize;
            for (v, &lv) in logits.iter().enumerate() {
                if lv == mx {
                    best_id = v;
                }
                let p = (lv - mx).exp();
                probs[v] = p;
                sum += p;
            }
            let inv_s = 1.0f32 / sum;
            for p in &mut probs {
                *p *= inv_s;
            }
            proposals.push(best_id as u32);
            draft_probs.push(probs[best_id]);
            prev_tok = best_id as u32;
        }
        Ok((proposals, draft_probs, confs))
    }

    pub fn vision_position_ids(
        &self,
        expanded_ids: &[u32],
        image_grids_hm_wm: &[(usize, usize)],
    ) -> Result<Vec<[usize; 3]>> {
        let mut out = Vec::with_capacity(expanded_ids.len());
        let mut pos = 0usize;
        let mut i = 0usize;
        let mut img_idx = 0usize;
        while i < expanded_ids.len() {
            if expanded_ids[i] == self.cfg.image_token_id || expanded_ids[i] == self.cfg.video_token_id {
                let (hm, wm) = image_grids_hm_wm[img_idx];
                let expected = hm * (wm + 1);
                img_idx += 1;
                for r in 0..hm {
                    for c in 0..(wm + 1) {
                        ensure!(i < expanded_ids.len() && (expanded_ids[i] == self.cfg.image_token_id || expanded_ids[i] == self.cfg.video_token_id));
                        out.push([pos, pos + r, pos + c]);
                        i += 1;
                    }
                }
                let _ = expected;
                pos += hm.max(wm + 1);
            } else {
                out.push([pos, pos, pos]);
                pos += 1;
                i += 1;
            }
        }
        Ok(out)
    }

    pub fn encode_image_patches_cpu(
        &self,
        patches_nchw: &[f32], // [gh * gw, 3, 16, 16] normalized RGB patches in row-major `(gh, gw)` order
        gh: usize,
        gw: usize,
    ) -> Result<Vec<f32>> {
        let vit = self.vit.as_ref().ok_or_else(|| anyhow::anyhow!("no ViT weights"))?;
        let vcfg = self.cfg.vision.as_ref().unwrap();
        let hv = vcfg.hidden_size;
        let ph = vcfg.patch_size;
        let np = gh * gw;
        let pdim = 3 * ph * ph;

        // 1. Patch conv + bias + bilinear interpolated 2D pos embedding `(x + 0.1) / pos_edge`
        let pe = vcfg.position_edge as f32;
        let mut tokens = vec![0.0f32; np * hv];
        for r in 0..gh {
            for c in 0..gw {
                let p = r * gw + c;
                let px = &patches_nchw[p * pdim..(p + 1) * pdim];
                // Bilinear coords over `[pe, pe]` ignoring CLS slot 0 (`vit.pos_embed[1..]`)
                let yr = ((r as f32 + 0.5) * (pe / (gh as f32 + 0.1)) - 0.5).clamp(0.0, pe - 1.0);
                let xc = ((c as f32 + 0.5) * (pe / (gw as f32 + 0.1)) - 0.5).clamp(0.0, pe - 1.0);
                let y0 = yr.floor() as usize;
                let x0 = xc.floor() as usize;
                let y1 = (y0 + 1).min(vcfg.position_edge - 1);
                let x1 = (x0 + 1).min(vcfg.position_edge - 1);
                let wy = yr - y0 as f32;
                let wx = xc - x0 as f32;
                for d in 0..hv {
                    let mut acc = vit.patch_b[d] as f64;
                    let wr = &vit.patch_w[d * pdim..(d + 1) * pdim];
                    for k in 0..pdim {
                        acc += (px[k] as f64) * (wr[k] as f64);
                    }
                    let pe00 = vit.pos_embed[(1 + y0 * vcfg.position_edge + x0) * hv + d];
                    let pe01 = vit.pos_embed[(1 + y0 * vcfg.position_edge + x1) * hv + d];
                    let pe10 = vit.pos_embed[(1 + y1 * vcfg.position_edge + x0) * hv + d];
                    let pe11 = vit.pos_embed[(1 + y1 * vcfg.position_edge + x1) * hv + d];
                    let pos_v = (1.0 - wy) * ((1.0 - wx) * pe00 + wx * pe01)
                        + wy * ((1.0 - wx) * pe10 + wx * pe11);
                    tokens[p * hv + d] = bf16_round(acc as f32 + pos_v);
                }
            }
        }

        // 2. 27 bidirectional ViT Transformer layers (LayerNorm + MHA w/ bias + GELU MLP)
        let nh = vcfg.num_attention_heads;
        let hd = hv / nh;
        let scale = (hd as f32).powf(-0.5);
        for ly in &vit.layers {
            let mut ln1 = Vec::with_capacity(np);
            let mut qs = Vec::with_capacity(np);
            let mut ks = Vec::with_capacity(np);
            let mut vs = Vec::with_capacity(np);
            for t in 0..np {
                let n1 = layer_norm(&tokens[t * hv..(t + 1) * hv], &ly.ln1_w, &ly.ln1_b, vcfg.layer_norm_eps);
                qs.push(ly.q_proj.forward(&n1));
                ks.push(ly.k_proj.forward(&n1));
                vs.push(ly.v_proj.forward(&n1));
                ln1.push(n1);
            }
            for t in 0..np {
                let mut ao = vec![0.0f32; hv];
                for head in 0..nh {
                    let qh = &qs[t][head * hd..(head + 1) * hd];
                    let mut scs = vec![0.0f32; np];
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..np {
                        let kh = &ks[s][head * hd..(head + 1) * hd];
                        let dot: f32 = (0..hd).map(|d| qh[d] * kh[d]).sum();
                        let sc = dot * scale;
                        scs[s] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut den = 0.0f32;
                    for s in 0..np {
                        scs[s] = (scs[s] - mx).exp();
                        den += scs[s];
                    }
                    let inv = 1.0f32 / den;
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for s in 0..np {
                            acc += (scs[s] * inv) * vs[s][head * hd + d];
                        }
                        ao[head * hd + d] = bf16_round(acc);
                    }
                }
                let o = ly.o_proj.forward(&ao);
                for d in 0..hv {
                    tokens[t * hv + d] = bf16_round(tokens[t * hv + d] + o[d]);
                }
                let n2 = layer_norm(&tokens[t * hv..(t + 1) * hv], &ly.ln2_w, &ly.ln2_b, vcfg.layer_norm_eps);
                let h4 = ly.fc1.forward(&n2);
                let g: Vec<f32> = h4.into_iter().map(|v| bf16_round(gelu_tanh_f32(v))).collect();
                let f2 = ly.fc2.forward(&g);
                for d in 0..hv {
                    tokens[t * hv + d] = bf16_round(tokens[t * hv + d] + f2[d]);
                }
            }
        }

        // 3. `vit.perceive`: RMSNorm -> 2x2 Conv2d (`stride=2`) -> GELU -> 1x1 Linear -> append `image_newline` per row
        let hm = gh / 2;
        let wm = gw / 2;
        let mut normed = vec![0.0f32; np * hv];
        for t in 0..np {
            let nr = rms_norm(&tokens[t * hv..(t + 1) * hv], &vit.perceive_norm, vcfg.rms_norm_eps);
            normed[t * hv..(t + 1) * hv].copy_from_slice(&nr);
        }
        let h_out = vcfg.out_hidden_size;
        let c4 = hv * 4;
        let mut out = Vec::with_capacity(hm * (wm + 1) * h_out);
        for rr in 0..hm {
            for cc in 0..wm {
                let mut conv = vec![0.0f32; c4];
                let p00 = (rr * 2) * gw + (cc * 2);
                let p01 = p00 + 1;
                let p10 = p00 + gw;
                let p11 = p10 + 1;
                for co in 0..c4 {
                    let wr = &vit.perceive_proj0_w[co * c4..(co + 1) * c4];
                    let mut acc = vit.perceive_proj0_b[co] as f64;
                    for ci in 0..hv {
                        acc += (normed[p00 * hv + ci] as f64) * (wr[ci * 4 + 0] as f64)
                            + (normed[p01 * hv + ci] as f64) * (wr[ci * 4 + 1] as f64)
                            + (normed[p10 * hv + ci] as f64) * (wr[ci * 4 + 2] as f64)
                            + (normed[p11 * hv + ci] as f64) * (wr[ci * 4 + 3] as f64);
                    }
                    conv[co] = bf16_round(gelu_tanh_f32(bf16_round(acc as f32)));
                }
                let tok = vit.perceive_proj2.forward(&conv);
                out.extend_from_slice(&tok);
            }
            out.extend_from_slice(&vit.image_newline);
        }
        Ok(out)
    }
}

/// Lossless Leviathan rejection sampling on CPU (`temp == 0.0` exact greedy OR `temp > 0` stochastic!).
/// Returns `(accepted_tokens, all_accepted)`.
pub fn leviathan_verify_cpu(
    draft_tokens: &[u32],
    draft_probs: &[f32],
    target_logits_per_step: &[Vec<f32>], // length = draft_tokens.len() + 1
    temp: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> (Vec<u32>, bool) {
    let mut next_u = |s: &mut u64| -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32) / 16777216.0
    };
    let mut to_probs = |logits: &[f32]| -> Vec<f32> {
        if temp <= 0.0 {
            let mut best = 0;
            let mut mv = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > mv {
                    mv = v;
                    best = i;
                }
            }
            let mut p = vec![0.0f32; logits.len()];
            p[best] = 1.0;
            return p;
        }
        let inv_t = 1.0f32 / temp;
        let mx = logits.iter().map(|&v| v * inv_t).fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = logits.iter().map(|&v| (v * inv_t - mx).exp()).collect();
        let sum: f32 = p.iter().sum();
        for x in &mut p {
            *x /= sum;
        }
        if top_p < 1.0 {
            let mut ord: Vec<(f32, usize)> = p.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            ord.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut cum = 0.0f32;
            let mut keep = vec![false; p.len()];
            for (pv, idx) in ord {
                keep[idx] = true;
                cum += pv;
                if cum >= top_p {
                    break;
                }
            }
            let mut ns = 0.0f32;
            for (i, x) in p.iter_mut().enumerate() {
                if !keep[i] {
                    *x = 0.0;
                } else {
                    ns += *x;
                }
            }
            for x in &mut p {
                *x /= ns.max(1e-12);
            }
        }
        p
    };

    let mut accepted = Vec::with_capacity(draft_tokens.len() + 1);
    let mut all_ok = true;
    for (s, &dt) in draft_tokens.iter().enumerate() {
        let pt = to_probs(&target_logits_per_step[s]);
        if temp <= 0.0 {
            let gt = pt.iter().position(|&v| v == 1.0).unwrap_or(0) as u32;
            if dt == gt {
                accepted.push(dt);
            } else {
                accepted.push(gt);
                all_ok = false;
                break;
            }
        } else {
            let qt = draft_probs[s].max(1e-12);
            let p_tok = pt[dt as usize];
            if p_tok >= qt || next_u(rng_state) < (p_tok / qt) {
                accepted.push(dt);
            } else {
                // Residual sampling max(0, p_target - p_draft)
                let mut res = pt.clone();
                res[dt as usize] = (res[dt as usize] - qt).max(0.0);
                let rsum: f32 = res.iter().sum();
                let u = next_u(rng_state) * rsum.max(1e-12);
                let mut acc = 0.0f32;
                let mut picked = 0usize;
                for (i, &rv) in res.iter().enumerate() {
                    acc += rv;
                    if acc >= u {
                        picked = i;
                        break;
                    }
                }
                accepted.push(picked as u32);
                all_ok = false;
                break;
            }
        }
    }
    if all_ok {
        let pt = to_probs(&target_logits_per_step[draft_tokens.len()]);
        if temp <= 0.0 {
            accepted.push(pt.iter().position(|&v| v == 1.0).unwrap_or(0) as u32);
        } else {
            let u = next_u(rng_state);
            let mut acc = 0.0f32;
            let mut picked = pt.len() - 1;
            for (i, &pv) in pt.iter().enumerate() {
                acc += pv;
                if acc >= u {
                    picked = i;
                    break;
                }
            }
            accepted.push(picked as u32);
        }
    }
    (accepted, all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hy4::pack::write_synthetic_hy4_pack;

    #[test]
    fn cpu_oracle_forward_dfly2_and_leviathan_temp_gt0() {
        let dir = std::env::temp_dir().join(format!("hy4_cpu_oracle_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_synthetic_hy4_pack(&dir, true, true).unwrap();

        let model = Hy4CpuModel::load(&dir).unwrap();
        let mut kv: Vec<CpuAttnKvLayer> = (0..model.cfg.num_hidden_layers).map(|_| CpuAttnKvLayer::default()).collect();
        let mut hist = Vec::new();
        let prompt = vec![1u32, 17, 2, 45, 99, 12]; // includes pad_id=2
        let (logits, hiddens) = model.forward_tokens(&prompt, None, &mut kv, &mut hist).unwrap();
        assert_eq!(logits.len(), model.cfg.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(kv[0].compressed_groups.len(), 1); // 6 / 4 = 1 complete kpool group!

        // Check incremental decode parity: token-by-token vs batch prefill logits match!
        let mut kv_inc: Vec<CpuAttnKvLayer> = (0..model.cfg.num_hidden_layers).map(|_| CpuAttnKvLayer::default()).collect();
        let mut hist_inc = Vec::new();
        let mut inc_logits = Vec::new();
        for &tok in &prompt {
            let (lg, _) = model.forward_tokens(&[tok], None, &mut kv_inc, &mut hist_inc).unwrap();
            inc_logits = lg;
        }
        let max_diff = logits
            .iter()
            .zip(inc_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "batch vs incremental decode diff {max_diff}");

        // Exercise DFly2 drafting from anchor=prompt[5] with prev_target_hidden=hiddens[4]
        let h = model.cfg.hidden_size;
        let prev_h = &hiddens[4 * h..5 * h];
        let (props, probs, confs) = model
            .draft_dfly_block(prompt[5], prompt.len() - 1, Some(prev_h), &kv, None, None)
            .unwrap();
        assert_eq!(props.len(), 3); // block_size=4 -> 3 draft tokens!
        assert_eq!(confs.len(), 3);
        assert!(confs.iter().all(|&c| (0.0..=1.0).contains(&c)));

        // Exercise Leviathan T=0 & T>0 rejection sampling distribution unbiasedness!
        let t_logits = vec![logits.clone(); props.len() + 1];
        let mut rng = 0x123456789abcdef0u64;
        let (acc_t0, _) = leviathan_verify_cpu(&props, &probs, &t_logits, 0.0, 1.0, &mut rng);
        let (acc_t1, _) = leviathan_verify_cpu(&props, &probs, &t_logits, 0.9, 0.95, &mut rng);
        assert!(!acc_t0.is_empty() && !acc_t1.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_vision_position_ids_grid_layout() {
        let dir = std::env::temp_dir().join(format!("hy4_vpos_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = write_synthetic_hy4_pack(&dir, false, false).unwrap();
        let m = Hy4CpuModel::load(&dir).unwrap();
        // Image Hm=2, Wm=2 -> 2*(2+1)=6 tokens
        let ids = vec![10u32, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id, 20];
        let pos = m.vision_position_ids(&ids, &[(2, 2)]).unwrap();
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]); // (pos=1, r=0, c=0)
        assert_eq!(pos[3], [1, 1, 3]); // (pos=1, r=0, c=2 newline)
        assert_eq!(pos[4], [1, 2, 1]); // (pos=1, r=1, c=0)
        assert_eq!(pos[7], [4, 4, 4]); // 1 + max(2, 3) = 4
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_vit_patch_interp_and_perceive_roundtrip() {
        let dir = std::env::temp_dir().join(format!("hy4_vit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = write_synthetic_hy4_pack(&dir, false, false).unwrap();
        let hv = 64usize;
        let ph = 16usize;
        let pe = 4usize;
        let mut model = Hy4CpuModel::load(&dir).unwrap();
        cfg.vision = Some(crate::hy4::config::Hy4VisionConfig {
            hidden_size: hv,
            intermediate_size: 128,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            head_dim: hv / 4,
            num_channels: 3,
            patch_size: ph,
            spatial_merge_size: 2,
            max_image_size: 512,
            position_edge: pe,
            out_hidden_size: cfg.hidden_size,
            rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            interpolate_mode: "bilinear".into(),
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_pixels: 4096,
            max_pixels: 4194304,
        });
        model.cfg.vision = cfg.vision.clone();
        let pdim = 3 * ph * ph;
        model.vit = Some(CpuVit {
            patch_w: vec![0.01; hv * pdim],
            patch_b: vec![0.02; hv],
            pos_embed: vec![0.03; (1 + pe * pe) * hv],
            layers: vec![CpuVitLayer {
                ln1_w: vec![1.0; hv],
                ln1_b: vec![0.0; hv],
                q_proj: CpuLinear { out_f: hv, in_f: hv, w: vec![0.02; hv * hv], bias: Some(vec![0.0; hv]) },
                k_proj: CpuLinear { out_f: hv, in_f: hv, w: vec![0.02; hv * hv], bias: Some(vec![0.0; hv]) },
                v_proj: CpuLinear { out_f: hv, in_f: hv, w: vec![0.02; hv * hv], bias: Some(vec![0.0; hv]) },
                o_proj: CpuLinear { out_f: hv, in_f: hv, w: vec![0.02; hv * hv], bias: Some(vec![0.0; hv]) },
                ln2_w: vec![1.0; hv],
                ln2_b: vec![0.0; hv],
                fc1: CpuLinear { out_f: 128, in_f: hv, w: vec![0.02; 128 * hv], bias: Some(vec![0.0; 128]) },
                fc2: CpuLinear { out_f: hv, in_f: 128, w: vec![0.02; hv * 128], bias: Some(vec![0.0; hv]) },
            }],
            perceive_norm: vec![1.0; hv],
            perceive_proj0_w: vec![0.01; (hv * 4) * (hv * 4)],
            perceive_proj0_b: vec![0.0; hv * 4],
            perceive_proj2: CpuLinear {
                out_f: cfg.hidden_size,
                in_f: hv * 4,
                w: vec![0.01; cfg.hidden_size * hv * 4],
                bias: Some(vec![0.0; cfg.hidden_size]),
            },
            image_newline: vec![0.5; cfg.hidden_size],
        });
        let patches = vec![0.1f32; 4 * pdim]; // 2x2 patches -> Hm=1, Wm=1 -> 1*(1+1) = 2 output tokens!
        let vis = model.encode_image_patches_cpu(&patches, 2, 2).unwrap();
        assert_eq!(vis.len(), 2 * cfg.hidden_size);
        assert!(vis[cfg.hidden_size..].iter().all(|&x| (x - 0.5).abs() < 1e-4));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
