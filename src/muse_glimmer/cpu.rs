//! Exact FP32/BF16-rounded CPU reference for `MuseGlimmer` (`MuseGlimmerModel` in `muse_ref/et/model.py`).
//! Used for unit tests, logit/tap parity verification vs Python reference, and GPU kernel bring-up.

use super::config::{MuseGlimmerConfig, PackFormat};
use super::pack::MusePack;
use anyhow::Result;

#[inline]
fn round_bf16(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

fn rms_norm_row(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0f32 / (ss + eps).sqrt();
    match w {
        Some(wt) => x.iter().zip(wt.iter()).map(|(&v, &g)| round_bf16(v * inv * g)).collect(),
        None => x.iter().map(|&v| round_bf16(v * inv)).collect(),
    }
}

fn matmul_rm(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += xr[i] * wr[i];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn neox_rope_inplace(head: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = head.len() / 2;
    for j in 0..half {
        let ang = (pos as f64) * (inv_freq[j] as f64);
        let (s, c) = ang.sin_cos();
        let (s, c) = (s as f32, c as f32);
        let x0 = head[j];
        let x1 = head[j + half];
        head[j] = round_bf16(x0 * c - x1 * s);
        head[j + half] = round_bf16(x1 * c + x0 * s);
    }
}

pub struct CpuLayer {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub pre_ffn_norm: Vec<f32>,
    pub post_ffn_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub mlp_gate: Vec<f32>,
    pub mlp_up: Vec<f32>,
    pub mlp_down: Vec<f32>,
}

pub struct CpuModel {
    pub cfg: MuseGlimmerConfig,
    pub embed: Vec<f32>,
    pub norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub inv_freq: Vec<f32>,
    pub layers: Vec<CpuLayer>,
}

impl CpuModel {
    pub fn load(dir: &std::path::Path, max_layers: Option<usize>) -> Result<Self> {
        let pack = MusePack::open(dir)?;
        let cfg = pack.cfg.clone();
        let nl = max_layers.unwrap_or(cfg.text.num_hidden_layers).min(cfg.text.num_hidden_layers);

        let (embed, _, _) = pack.read_linear_f32("model.language_model.embed_tokens")?;
        let norm: Vec<f32> = pack
            .read_f32("model.language_model.norm.weight")?
            .into_iter()
            .map(round_bf16)
            .collect();
        let (lm_head, _, _) = pack.read_linear_f32("lm_head")?;

        let read_delta_gain = |name: &str| -> Result<Vec<f32>> {
            Ok(pack
                .read_f32_with_offset(name, 1.0)?
                .into_iter()
                .map(round_bf16)
                .collect())
        };

        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("model.language_model.layers.{l}");
            layers.push(CpuLayer {
                input_norm: read_delta_gain(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: read_delta_gain(&format!("{p}.post_attention_layernorm.weight"))?,
                pre_ffn_norm: read_delta_gain(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ffn_norm: read_delta_gain(&format!("{p}.post_feedforward_layernorm.weight"))?,
                q_proj: pack.read_linear_f32(&format!("{p}.self_attn.q_proj"))?.0,
                k_proj: pack.read_linear_f32(&format!("{p}.self_attn.k_proj"))?.0,
                v_proj: pack.read_linear_f32(&format!("{p}.self_attn.v_proj"))?.0,
                gate_proj: pack.read_linear_f32(&format!("{p}.self_attn.gate_proj"))?.0,
                o_proj: pack.read_linear_f32(&format!("{p}.self_attn.o_proj"))?.0,
                mlp_gate: pack.read_linear_f32(&format!("{p}.mlp.gate_proj"))?.0,
                mlp_up: pack.read_linear_f32(&format!("{p}.mlp.up_proj"))?.0,
                mlp_down: pack.read_linear_f32(&format!("{p}.mlp.down_proj"))?.0,
            });
        }
        let inv_freq = cfg.text.inv_freq_64();
        Ok(Self { cfg, embed, norm, lm_head, inv_freq, layers })
    }

    pub fn embed_tokens_raw(&self, tokens: &[u32]) -> Vec<f32> {
        let d = self.cfg.text.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * d];
        for (t, &id) in tokens.iter().enumerate() {
            let row = &self.embed[id as usize * d..(id as usize + 1) * d];
            let norm = rms_norm_row(row, None, self.cfg.text.rms_norm_eps);
            out[t * d..(t + 1) * d].copy_from_slice(&norm);
        }
        out
    }

    pub fn forward_embeds(&self, embeds: &[f32], pos0: usize) -> Vec<f32> {
        let d = self.cfg.text.hidden_size;
        let m = embeds.len() / d;
        let nq = self.cfg.text.num_attention_heads;
        let nkv = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let gqa = nq / nkv;
        let inter = self.cfg.text.intermediate_size;
        let v = self.cfg.text.vocab_size;
        let pre_eps = self.cfg.text.rms_norm_eps;
        let post_eps = self.cfg.text.post_norm_eps;
        let qk_scale = self.cfg.text.qk_scale_factor;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let swa = self.cfg.text.sliding_window;

        let mut h = embeds.to_vec();
        for (li, l) in self.layers.iter().enumerate() {
            let is_sliding = self.cfg.text.is_sliding(li);
            let mut hn = vec![0.0f32; m * d];
            for t in 0..m {
                hn[t * d..(t + 1) * d].copy_from_slice(&rms_norm_row(&h[t * d..(t + 1) * d], Some(&l.input_norm), pre_eps));
            }
            let mut q = matmul_rm(&hn, &l.q_proj, m, d, nq * hd);
            let mut k = matmul_rm(&hn, &l.k_proj, m, d, nkv * hd);
            let val = matmul_rm(&hn, &l.v_proj, m, d, nkv * hd);
            let og = matmul_rm(&hn, &l.gate_proj, m, d, nq * hd);

            for t in 0..m {
                for head in 0..nq {
                    let s = &mut q[(t * nq + head) * hd..(t * nq + head + 1) * hd];
                    let mut nrm = rms_norm_row(s, None, pre_eps);
                    for x in &mut nrm {
                        *x = round_bf16(*x * qk_scale);
                    }
                    if is_sliding {
                        neox_rope_inplace(&mut nrm, pos0 + t, &self.inv_freq);
                    }
                    s.copy_from_slice(&nrm);
                }
                for head in 0..nkv {
                    let s = &mut k[(t * nkv + head) * hd..(t * nkv + head + 1) * hd];
                    let mut nrm = rms_norm_row(s, None, pre_eps);
                    if is_sliding {
                        neox_rope_inplace(&mut nrm, pos0 + t, &self.inv_freq);
                    }
                    s.copy_from_slice(&nrm);
                }
            }

            let mut ctx = vec![0.0f32; m * nq * hd];
            for t in 0..m {
                let lo = if is_sliding && t >= swa { t + 1 - swa } else { 0 };
                for head in 0..nq {
                    let kvh = head / gqa;
                    let qv = &q[(t * nq + head) * hd..(t * nq + head + 1) * hd];
                    let mut scores = Vec::with_capacity(t + 1 - lo);
                    let mut mmax = f32::NEG_INFINITY;
                    for kp in lo..=t {
                        let kv = &k[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        let s = qv.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                        mmax = mmax.max(s);
                        scores.push(s);
                    }
                    let mut lsum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mmax).exp();
                        lsum += *sc;
                    }
                    let dst = &mut ctx[(t * nq + head) * hd..(t * nq + head + 1) * hd];
                    for (idx, kp) in (lo..=t).enumerate() {
                        let w = scores[idx] / lsum;
                        let vv = &val[(kp * nkv + kvh) * hd..(kp * nkv + kvh + 1) * hd];
                        for c in 0..hd {
                            dst[c] += w * vv[c];
                        }
                    }
                    let g = &og[(t * nq + head) * hd..(t * nq + head + 1) * hd];
                    for c in 0..hd {
                        let gate = 1.0f32 / (1.0f32 + (-round_bf16(g[c])).exp());
                        dst[c] = round_bf16(round_bf16(dst[c]) * gate);
                    }
                }
            }
            let aout = matmul_rm(&ctx, &l.o_proj, m, nq * hd, d);
            for t in 0..m {
                let pn = rms_norm_row(&aout[t * d..(t + 1) * d], Some(&l.post_attn_norm), post_eps);
                for c in 0..d {
                    h[t * d + c] = round_bf16(h[t * d + c] + pn[c]);
                }
            }

            let mut mn = vec![0.0f32; m * d];
            for t in 0..m {
                mn[t * d..(t + 1) * d].copy_from_slice(&rms_norm_row(&h[t * d..(t + 1) * d], Some(&l.pre_ffn_norm), pre_eps));
            }
            let g = matmul_rm(&mn, &l.mlp_gate, m, d, inter);
            let u = matmul_rm(&mn, &l.mlp_up, m, d, inter);
            let mut din = vec![0.0f32; m * inter];
            for i in 0..m * inter {
                let s = g[i] / (1.0f32 + (-g[i]).exp());
                din[i] = round_bf16(s * u[i]);
            }
            let fout = matmul_rm(&din, &l.mlp_down, m, inter, d);
            for t in 0..m {
                let pn = rms_norm_row(&fout[t * d..(t + 1) * d], Some(&l.post_ffn_norm), post_eps);
                for c in 0..d {
                    h[t * d + c] = round_bf16(h[t * d + c] + pn[c]);
                }
            }
        }

        let mut hnorm = vec![0.0f32; m * d];
        for t in 0..m {
            hnorm[t * d..(t + 1) * d].copy_from_slice(&rms_norm_row(&h[t * d..(t + 1) * d], Some(&self.norm), pre_eps));
        }
        let mut logits = matmul_rm(&hnorm, &self.lm_head, m, d, v);
        let mult = self.cfg.text.output_multiplier;
        let cap = self.cfg.text.final_logit_softcapping;
        for x in &mut logits {
            *x = ( *x * mult / cap ).tanh() * cap;
        }
        logits
    }

    pub fn forward_ids(&self, tokens: &[u32], pos0: usize) -> Vec<f32> {
        let embs = self.embed_tokens_raw(tokens);
        let _ = PackFormat::ModelOptMixed;
        self.forward_embeds(&embs, pos0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_and_rope_sanity() {
        let x = vec![1.0f32, -2.0, 0.5, 1.5];
        let y = rms_norm_row(&x, None, 1e-5);
        assert!(y.iter().all(|v| v.is_finite()));
        let mut q = vec![1.0f32, 0.0, 0.0, 1.0];
        neox_rope_inplace(&mut q, 3, &[1.0, 0.1]);
        assert!(q.iter().all(|v| v.is_finite()));
    }
}
