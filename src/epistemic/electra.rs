//! Pure-Rust native `ElectraForSequenceClassification` inference engine.
//!
//! Loads `config.json`, `calibration.json`, `tokenizer.json`, and `model.safetensors`
//! exclusively through `crate::io::ShardReader` (0 GPU VRAM, 0 external runtime dependencies,
//! exact FP32 parity with the exported student checkpoint).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use tokenizers::{PaddingParams, Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

extern "C" {
    fn erff(x: f32) -> f32;
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + unsafe { erff(x * FRAC_1_SQRT_2) })
}

#[derive(Debug, Deserialize)]
struct ElectraConfigJson {
    #[serde(default)]
    model_type: String,
    vocab_size: usize,
    embedding_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    max_position_embeddings: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_eps: f32,
}

fn default_ln_eps() -> f32 {
    1e-12
}

#[derive(Debug, Deserialize)]
struct CalibrationJson {
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_thresh")]
    threshold: f32,
    #[serde(default = "default_max_len")]
    max_len: usize,
    #[serde(default = "default_labels")]
    labels: Vec<String>,
}

fn default_temp() -> f32 {
    1.0
}
fn default_thresh() -> f32 {
    0.21
}
fn default_max_len() -> usize {
    224
}
fn default_labels() -> Vec<String> {
    vec![
        "NON_EPISTEMIC".to_string(),
        "EPISTEMIC_LOOKUP".to_string(),
        "EPISTEMIC_COMPUTE".to_string(),
    ]
}

#[derive(Debug, Deserialize)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Output probabilities and raw logits from one classifier evaluation.
#[derive(Clone, Copy, Debug)]
pub struct ClassifierScores {
    pub p_non_epistemic: f32,
    pub p_lookup: f32,
    pub p_compute: f32,
    pub p_epistemic: f32,
    pub logits: [f32; 3],
    pub latency_ms: f32,
}

struct ElectraLayer {
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    attn_out_w: Vec<f32>,
    attn_out_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    inter_w: Vec<f32>,
    inter_b: Vec<f32>,
    ffn_out_w: Vec<f32>,
    ffn_out_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
}

/// Thread-safe, immutable pure-Rust `ElectraForSequenceClassification` scorer.
pub struct ElectraClassifier {
    tokenizer: Tokenizer,
    vocab_size: usize,
    emb_size: usize,
    hidden_size: usize,
    inter_size: usize,
    num_heads: usize,
    head_dim: usize,
    max_pos: usize,
    max_len: usize,
    ln_eps: f32,
    temperature: f32,
    pub default_threshold: f32,
    idx_non_epi: usize,
    idx_lookup: usize,
    idx_compute: usize,

    // Embeddings
    word_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    type_emb_0: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    emb_proj_w: Vec<f32>,
    emb_proj_b: Vec<f32>,

    // Encoder stack
    layers: Vec<ElectraLayer>,

    // Classification head (CLS -> dense -> gelu -> out_proj)
    cls_dense_w: Vec<f32>,
    cls_dense_b: Vec<f32>,
    cls_out_w: Vec<f32>,
    cls_out_b: Vec<f32>,
}

impl ElectraClassifier {
    /// Load an exported `ElectraForSequenceClassification` directory (`config.json`,
    /// `calibration.json`, `tokenizer.json`, `model.safetensors`).
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", dir.display()))?;
        let cfg: ElectraConfigJson =
            serde_json::from_str(&cfg_raw).context("parse classifier config.json")?;
        anyhow::ensure!(
            cfg.model_type.is_empty() || cfg.model_type == "electra",
            "unsupported classifier model_type '{}' (expected 'electra')",
            cfg.model_type
        );
        anyhow::ensure!(
            cfg.hidden_size % cfg.num_attention_heads == 0,
            "hidden_size {} not divisible by num_attention_heads {}",
            cfg.hidden_size,
            cfg.num_attention_heads
        );

        let cal: CalibrationJson = match std::fs::read_to_string(dir.join("calibration.json")) {
            Ok(s) => serde_json::from_str(&s).context("parse classifier calibration.json")?,
            Err(_) => CalibrationJson {
                temperature: default_temp(),
                threshold: default_thresh(),
                max_len: default_max_len(),
                labels: default_labels(),
            },
        };
        let max_len = cal.max_len.min(cfg.max_position_embeddings).max(16);

        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("load {}/tokenizer.json: {e}", dir.display()))?;
        let _ = tokenizer.with_truncation(Some(TruncationParams {
            max_length: max_len,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            direction: TruncationDirection::Right,
        }));
        tokenizer.with_padding(None::<PaddingParams>);

        // Load model.safetensors exclusively via crate::io::ShardReader (Guard 3 compliant).
        let dir_str = dir.to_string_lossy().to_string();
        let reader =
            crate::io::ShardReader::with_window(&dir_str, crate::io::PREFETCH_WINDOW_UMA);
        let mut hlen_buf = [0u8; 8];
        reader
            .read_exact_into(&mut hlen_buf, "model.safetensors", 0, "electra header len")
            .context("read model.safetensors header length")?;
        let hdr_len = u64::from_le_bytes(hlen_buf);
        anyhow::ensure!(
            hdr_len > 0 && hdr_len < 64 * 1024 * 1024,
            "invalid safetensors header length {hdr_len}"
        );
        let hdr_bytes =
            reader.read_bytes_at("model.safetensors", 8, hdr_len as usize, "electra header")?;
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&hdr_bytes).context("parse safetensors header JSON")?;
        let data_base = 8u64 + hdr_len;

        let mut infos: HashMap<String, StTensorInfo> = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let info: StTensorInfo =
                serde_json::from_value(v).with_context(|| format!("parse tensor meta '{k}'"))?;
            infos.insert(k, info);
        }

        let load_f32 = |name: &str, expect_elems: usize| -> Result<Vec<f32>> {
            let info = infos
                .get(name)
                .ok_or_else(|| anyhow!("missing tensor '{name}' in model.safetensors"))?;
            let n_elems: usize = info.shape.iter().product();
            anyhow::ensure!(
                n_elems == expect_elems,
                "tensor '{name}' has {n_elems} elems (shape {:?}), expected {expect_elems}",
                info.shape
            );
            let n_bytes = (info.data_offsets[1] - info.data_offsets[0]) as usize;
            let raw = reader.read_bytes_at(
                "model.safetensors",
                data_base + info.data_offsets[0],
                n_bytes,
                name,
            )?;
            match info.dtype.as_str() {
                "F32" => Ok(crate::podread::pod_vec::<f32>(&raw)),
                "BF16" => {
                    let u16s = crate::podread::pod_vec::<u16>(&raw);
                    Ok(u16s
                        .into_iter()
                        .map(|b| half::bf16::from_bits(b).to_f32())
                        .collect())
                }
                "F16" => {
                    let u16s = crate::podread::pod_vec::<u16>(&raw);
                    Ok(u16s
                        .into_iter()
                        .map(|b| half::f16::from_bits(b).to_f32())
                        .collect())
                }
                other => Err(anyhow!("unsupported dtype '{other}' for tensor '{name}'")),
            }
        };

        let e = cfg.embedding_size;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let word_emb = load_f32("electra.embeddings.word_embeddings.weight", cfg.vocab_size * e)?;
        let pos_emb = load_f32(
            "electra.embeddings.position_embeddings.weight",
            cfg.max_position_embeddings * e,
        )?;
        let type_emb_all = load_f32("electra.embeddings.token_type_embeddings.weight", 2 * e)?;
        let type_emb_0 = type_emb_all[..e].to_vec();
        let emb_ln_w = load_f32("electra.embeddings.LayerNorm.weight", e)?;
        let emb_ln_b = load_f32("electra.embeddings.LayerNorm.bias", e)?;
        let (emb_proj_w, emb_proj_b) = if e != h {
            (
                load_f32("electra.embeddings_project.weight", h * e)?,
                load_f32("electra.embeddings_project.bias", h)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("electra.encoder.layer.{i}");
            layers.push(ElectraLayer {
                q_w: load_f32(&format!("{p}.attention.self.query.weight"), h * h)?,
                q_b: load_f32(&format!("{p}.attention.self.query.bias"), h)?,
                k_w: load_f32(&format!("{p}.attention.self.key.weight"), h * h)?,
                k_b: load_f32(&format!("{p}.attention.self.key.bias"), h)?,
                v_w: load_f32(&format!("{p}.attention.self.value.weight"), h * h)?,
                v_b: load_f32(&format!("{p}.attention.self.value.bias"), h)?,
                attn_out_w: load_f32(&format!("{p}.attention.output.dense.weight"), h * h)?,
                attn_out_b: load_f32(&format!("{p}.attention.output.dense.bias"), h)?,
                attn_ln_w: load_f32(&format!("{p}.attention.output.LayerNorm.weight"), h)?,
                attn_ln_b: load_f32(&format!("{p}.attention.output.LayerNorm.bias"), h)?,
                inter_w: load_f32(&format!("{p}.intermediate.dense.weight"), inter * h)?,
                inter_b: load_f32(&format!("{p}.intermediate.dense.bias"), inter)?,
                ffn_out_w: load_f32(&format!("{p}.output.dense.weight"), h * inter)?,
                ffn_out_b: load_f32(&format!("{p}.output.dense.bias"), h)?,
                ffn_ln_w: load_f32(&format!("{p}.output.LayerNorm.weight"), h)?,
                ffn_ln_b: load_f32(&format!("{p}.output.LayerNorm.bias"), h)?,
            });
        }

        let cls_dense_w = load_f32("classifier.dense.weight", h * h)?;
        let cls_dense_b = load_f32("classifier.dense.bias", h)?;
        let cls_out_w = load_f32("classifier.out_proj.weight", 3 * h)?;
        let cls_out_b = load_f32("classifier.out_proj.bias", 3)?;

        reader.evict_all();

        let idx_non_epi = cal
            .labels
            .iter()
            .position(|l| l == "NON_EPISTEMIC")
            .unwrap_or(0);
        let idx_lookup = cal
            .labels
            .iter()
            .position(|l| l == "EPISTEMIC_LOOKUP")
            .unwrap_or(1);
        let idx_compute = cal
            .labels
            .iter()
            .position(|l| l == "EPISTEMIC_COMPUTE")
            .unwrap_or(2);

        Ok(Self {
            tokenizer,
            vocab_size: cfg.vocab_size,
            emb_size: e,
            hidden_size: h,
            inter_size: inter,
            num_heads: cfg.num_attention_heads,
            head_dim: h / cfg.num_attention_heads,
            max_pos: cfg.max_position_embeddings,
            max_len,
            ln_eps: cfg.layer_norm_eps,
            temperature: cal.temperature.max(1e-4),
            default_threshold: cal.threshold,
            idx_non_epi,
            idx_lookup,
            idx_compute,
            word_emb,
            pos_emb,
            type_emb_0,
            emb_ln_w,
            emb_ln_b,
            emb_proj_w,
            emb_proj_b,
            layers,
            cls_dense_w,
            cls_dense_b,
            cls_out_w,
            cls_out_b,
        })
    }

    /// Tokenize and run the full ELECTRA forward pass for one formatted causal spike string.
    pub fn score_text(&self, text: &str) -> Result<ClassifierScores> {
        let t0 = Instant::now();
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow!("classifier tokenize error: {e}"))?;
        let ids = enc.get_ids();
        let seq_len = ids.len().min(self.max_len).min(self.max_pos);
        anyhow::ensure!(seq_len > 0, "classifier produced empty token sequence");
        let mut scores = self.forward_ids(&ids[..seq_len]);
        scores.latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(scores)
    }

    /// Pure forward pass over token IDs `[CLS, ..., SEP]` (unpadded, batch=1).
    pub fn forward_ids(&self, ids: &[u32]) -> ClassifierScores {
        let s = ids.len().min(self.max_pos);
        let e = self.emb_size;
        let h = self.hidden_size;
        let inter = self.inter_size;
        let n_heads = self.num_heads;
        let hd = self.head_dim;

        // 1. Embeddings + LayerNorm + optional factorized projection (128 -> 256)
        let mut emb = vec![0.0f32; s * e];
        for (pos, &raw_id) in ids[..s].iter().enumerate() {
            let id = (raw_id as usize).min(self.vocab_size - 1);
            let w_off = id * e;
            let p_off = pos * e;
            let dst = &mut emb[pos * e..(pos + 1) * e];
            for d in 0..e {
                dst[d] = self.word_emb[w_off + d] + self.pos_emb[p_off + d] + self.type_emb_0[d];
            }
            layer_norm_row(dst, &self.emb_ln_w, &self.emb_ln_b, self.ln_eps);
        }

        let mut hidden = vec![0.0f32; s * h];
        if !self.emb_proj_w.is_empty() {
            linear_2d(&emb, s, e, &self.emb_proj_w, &self.emb_proj_b, h, &mut hidden);
        } else {
            hidden.copy_from_slice(&emb);
        }

        // Reusable layer scratch buffers
        let mut q = vec![0.0f32; s * h];
        let mut k = vec![0.0f32; s * h];
        let mut v = vec![0.0f32; s * h];
        let mut ctx = vec![0.0f32; s * h];
        let mut proj = vec![0.0f32; s * h];
        let mut ffn_mid = vec![0.0f32; s * inter];

        let inv_sqrt_d = 1.0 / (hd as f32).sqrt();

        // 2. 12x Encoder layers
        for layer in &self.layers {
            linear_2d(&hidden, s, h, &layer.q_w, &layer.q_b, h, &mut q);
            linear_2d(&hidden, s, h, &layer.k_w, &layer.k_b, h, &mut k);
            linear_2d(&hidden, s, h, &layer.v_w, &layer.v_b, h, &mut v);

            // Multi-head self-attention (parallel across heads via host_pool)
            let ctx_ptr = crate::host_pool::SendMutPtr(ctx.as_mut_ptr());
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            crate::host_pool::parallel_for(n_heads, 1, |h_start, h_end| {
                let mut scores = vec![0.0f32; s];
                for head in h_start..h_end {
                    let h_off = head * hd;
                    for i in 0..s {
                        let qi = &q_ref[i * h + h_off..i * h + h_off + hd];
                        let mut max_sc = f32::NEG_INFINITY;
                        for j in 0..s {
                            let kj = &k_ref[j * h + h_off..j * h + h_off + hd];
                            let sc = dot_f32(qi, kj) * inv_sqrt_d;
                            scores[j] = sc;
                            if sc > max_sc {
                                max_sc = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for j in 0..s {
                            let ex = (scores[j] - max_sc).exp();
                            scores[j] = ex;
                            sum_exp += ex;
                        }
                        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                        let out_slice = unsafe { ctx_ptr.slice_mut(i * h + h_off, hd) };
                        out_slice.fill(0.0);
                        for j in 0..s {
                            let p = scores[j] * inv_sum;
                            let vj = &v_ref[j * h + h_off..j * h + h_off + hd];
                            for d in 0..hd {
                                out_slice[d] += p * vj[d];
                            }
                        }
                    }
                }
            });

            // Attention output projection + residual + LayerNorm
            linear_2d(&ctx, s, h, &layer.attn_out_w, &layer.attn_out_b, h, &mut proj);
            for i in 0..s {
                let row = &mut hidden[i * h..(i + 1) * h];
                let prow = &proj[i * h..(i + 1) * h];
                for d in 0..h {
                    row[d] += prow[d];
                }
                layer_norm_row(row, &layer.attn_ln_w, &layer.attn_ln_b, self.ln_eps);
            }

            // FFN intermediate (256 -> 1024) + exact GELU
            linear_2d(&hidden, s, h, &layer.inter_w, &layer.inter_b, inter, &mut ffn_mid);
            for x in ffn_mid.iter_mut() {
                *x = gelu_exact(*x);
            }

            // FFN output (1024 -> 256) + residual + LayerNorm
            linear_2d(&ffn_mid, s, inter, &layer.ffn_out_w, &layer.ffn_out_b, h, &mut proj);
            for i in 0..s {
                let row = &mut hidden[i * h..(i + 1) * h];
                let prow = &proj[i * h..(i + 1) * h];
                for d in 0..h {
                    row[d] += prow[d];
                }
                layer_norm_row(row, &layer.ffn_ln_w, &layer.ffn_ln_b, self.ln_eps);
            }
        }

        // 3. ElectraClassificationHead on [CLS] (position 0): dense -> gelu -> out_proj
        let cls_in = &hidden[0..h];
        let mut cls_mid = vec![0.0f32; h];
        for o in 0..h {
            let w_row = &self.cls_dense_w[o * h..(o + 1) * h];
            cls_mid[o] = gelu_exact(dot_f32(cls_in, w_row) + self.cls_dense_b[o]);
        }
        let mut logits = [0.0f32; 3];
        for o in 0..3 {
            let w_row = &self.cls_out_w[o * h..(o + 1) * h];
            logits[o] = dot_f32(&cls_mid, w_row) + self.cls_out_b[o];
        }

        // Temperature-calibrated softmax
        let inv_t = 1.0 / self.temperature;
        let scaled = [logits[0] * inv_t, logits[1] * inv_t, logits[2] * inv_t];
        let mx = scaled[0].max(scaled[1]).max(scaled[2]);
        let ex = [
            (scaled[0] - mx).exp(),
            (scaled[1] - mx).exp(),
            (scaled[2] - mx).exp(),
        ];
        let sum = ex[0] + ex[1] + ex[2];
        let probs = [ex[0] / sum, ex[1] / sum, ex[2] / sum];

        let p_non = probs[self.idx_non_epi];
        let p_lkp = probs[self.idx_lookup];
        let p_cmp = probs[self.idx_compute];

        ClassifierScores {
            p_non_epistemic: p_non,
            p_lookup: p_lkp,
            p_compute: p_cmp,
            p_epistemic: p_lkp + p_cmp,
            logits,
            latency_ms: 0.0,
        }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}

/// 4-token x 4-output NEON FMA micro-tile (`aarch64`): loads 4 X vectors + 4 W vectors to drive
/// 16 `vfmaq_f32` accumulators per 4-float K-step (2:1 FMA-to-load ratio, fits 100% in 32 NEON regs).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn matmul_4x4_neon(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    biases: [f32; 4],
) -> [[f32; 4]; 4] {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = x0.len();
    let mut c00 = vdupq_n_f32(0.0);
    let mut c01 = vdupq_n_f32(0.0);
    let mut c02 = vdupq_n_f32(0.0);
    let mut c03 = vdupq_n_f32(0.0);
    let mut c10 = vdupq_n_f32(0.0);
    let mut c11 = vdupq_n_f32(0.0);
    let mut c12 = vdupq_n_f32(0.0);
    let mut c13 = vdupq_n_f32(0.0);
    let mut c20 = vdupq_n_f32(0.0);
    let mut c21 = vdupq_n_f32(0.0);
    let mut c22 = vdupq_n_f32(0.0);
    let mut c23 = vdupq_n_f32(0.0);
    let mut c30 = vdupq_n_f32(0.0);
    let mut c31 = vdupq_n_f32(0.0);
    let mut c32 = vdupq_n_f32(0.0);
    let mut c33 = vdupq_n_f32(0.0);

    let mut k = 0;
    while k + 4 <= n {
        let vx0 = vld1q_f32(x0.as_ptr().add(k));
        let vx1 = vld1q_f32(x1.as_ptr().add(k));
        let vx2 = vld1q_f32(x2.as_ptr().add(k));
        let vx3 = vld1q_f32(x3.as_ptr().add(k));
        let vw0 = vld1q_f32(w0.as_ptr().add(k));
        let vw1 = vld1q_f32(w1.as_ptr().add(k));
        let vw2 = vld1q_f32(w2.as_ptr().add(k));
        let vw3 = vld1q_f32(w3.as_ptr().add(k));
        c00 = vfmaq_f32(c00, vx0, vw0);
        c01 = vfmaq_f32(c01, vx0, vw1);
        c02 = vfmaq_f32(c02, vx0, vw2);
        c03 = vfmaq_f32(c03, vx0, vw3);
        c10 = vfmaq_f32(c10, vx1, vw0);
        c11 = vfmaq_f32(c11, vx1, vw1);
        c12 = vfmaq_f32(c12, vx1, vw2);
        c13 = vfmaq_f32(c13, vx1, vw3);
        c20 = vfmaq_f32(c20, vx2, vw0);
        c21 = vfmaq_f32(c21, vx2, vw1);
        c22 = vfmaq_f32(c22, vx2, vw2);
        c23 = vfmaq_f32(c23, vx2, vw3);
        c30 = vfmaq_f32(c30, vx3, vw0);
        c31 = vfmaq_f32(c31, vx3, vw1);
        c32 = vfmaq_f32(c32, vx3, vw2);
        c33 = vfmaq_f32(c33, vx3, vw3);
        k += 4;
    }
    let mut out = [
        [
            vaddvq_f32(c00) + biases[0],
            vaddvq_f32(c01) + biases[1],
            vaddvq_f32(c02) + biases[2],
            vaddvq_f32(c03) + biases[3],
        ],
        [
            vaddvq_f32(c10) + biases[0],
            vaddvq_f32(c11) + biases[1],
            vaddvq_f32(c12) + biases[2],
            vaddvq_f32(c13) + biases[3],
        ],
        [
            vaddvq_f32(c20) + biases[0],
            vaddvq_f32(c21) + biases[1],
            vaddvq_f32(c22) + biases[2],
            vaddvq_f32(c23) + biases[3],
        ],
        [
            vaddvq_f32(c30) + biases[0],
            vaddvq_f32(c31) + biases[1],
            vaddvq_f32(c32) + biases[2],
            vaddvq_f32(c33) + biases[3],
        ],
    ];
    while k < n {
        let xs = [x0[k], x1[k], x2[k], x3[k]];
        let ws = [w0[k], w1[k], w2[k], w3[k]];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] += xs[i] * ws[j];
            }
        }
        k += 1;
    }
    out
}

/// Blocked 4x4 matrix multiply `out[s, out_dim] = x[s, in_dim] @ w[out_dim, in_dim]^T + b`,
/// parallelized across `out_dim` on `host_pool` X925 threads (keeping 4 weight rows hot in L1
/// across all `seq_len` tokens).
fn linear_2d(
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    w: &[f32],
    b: &[f32],
    out_dim: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), seq_len * in_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(b.len(), out_dim);
    debug_assert_eq!(out.len(), seq_len * out_dim);

    let out_ptr = crate::host_pool::SendMutPtr(out.as_mut_ptr());
    let chunk = if out_dim >= 512 { 64 } else { 32 };
    let compute_range = |o_start: usize, o_end: usize| {
        #[cfg(target_arch = "aarch64")]
        {
            let mut o = o_start;
            while o + 4 <= o_end {
                let w0 = &w[o * in_dim..(o + 1) * in_dim];
                let w1 = &w[(o + 1) * in_dim..(o + 2) * in_dim];
                let w2 = &w[(o + 2) * in_dim..(o + 3) * in_dim];
                let w3 = &w[(o + 3) * in_dim..(o + 4) * in_dim];
                let bs = [b[o], b[o + 1], b[o + 2], b[o + 3]];
                let mut t = 0;
                while t + 4 <= seq_len {
                    let x0 = &x[t * in_dim..(t + 1) * in_dim];
                    let x1 = &x[(t + 1) * in_dim..(t + 2) * in_dim];
                    let x2 = &x[(t + 2) * in_dim..(t + 3) * in_dim];
                    let x3 = &x[(t + 3) * in_dim..(t + 4) * in_dim];
                    let res = unsafe { matmul_4x4_neon(x0, x1, x2, x3, w0, w1, w2, w3, bs) };
                    for ti in 0..4 {
                        let base = (t + ti) * out_dim + o;
                        unsafe {
                            out_ptr.write_at(base, res[ti][0]);
                            out_ptr.write_at(base + 1, res[ti][1]);
                            out_ptr.write_at(base + 2, res[ti][2]);
                            out_ptr.write_at(base + 3, res[ti][3]);
                        }
                    }
                    t += 4;
                }
                while t < seq_len {
                    let xt = &x[t * in_dim..(t + 1) * in_dim];
                    let base = t * out_dim + o;
                    unsafe {
                        out_ptr.write_at(base, dot_f32(xt, w0) + bs[0]);
                        out_ptr.write_at(base + 1, dot_f32(xt, w1) + bs[1]);
                        out_ptr.write_at(base + 2, dot_f32(xt, w2) + bs[2]);
                        out_ptr.write_at(base + 3, dot_f32(xt, w3) + bs[3]);
                    }
                    t += 1;
                }
                o += 4;
            }
            while o < o_end {
                let wr = &w[o * in_dim..(o + 1) * in_dim];
                let bias = b[o];
                for t in 0..seq_len {
                    let xt = &x[t * in_dim..(t + 1) * in_dim];
                    unsafe {
                        out_ptr.write_at(t * out_dim + o, dot_f32(xt, wr) + bias);
                    }
                }
                o += 1;
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for o in o_start..o_end {
                let wr = &w[o * in_dim..(o + 1) * in_dim];
                let bias = b[o];
                let mut t = 0;
                while t + 4 <= seq_len {
                    let x0 = &x[t * in_dim..(t + 1) * in_dim];
                    let x1 = &x[(t + 1) * in_dim..(t + 2) * in_dim];
                    let x2 = &x[(t + 2) * in_dim..(t + 3) * in_dim];
                    let x3 = &x[(t + 3) * in_dim..(t + 4) * in_dim];
                    let mut a0 = [0.0f32; 8];
                    let mut a1 = [0.0f32; 8];
                    let mut a2 = [0.0f32; 8];
                    let mut a3 = [0.0f32; 8];
                    let wc_it = wr.chunks_exact(8);
                    let c0_it = x0.chunks_exact(8);
                    let c1_it = x1.chunks_exact(8);
                    let c2_it = x2.chunks_exact(8);
                    let c3_it = x3.chunks_exact(8);
                    let wr_rem = wc_it.remainder();
                    let x0_rem = c0_it.remainder();
                    let x1_rem = c1_it.remainder();
                    let x2_rem = c2_it.remainder();
                    let x3_rem = c3_it.remainder();
                    for ((((wc, c0), c1), c2), c3) in wc_it
                        .zip(c0_it)
                        .zip(c1_it)
                        .zip(c2_it)
                        .zip(c3_it)
                    {
                        for j in 0..8 {
                            let wv = wc[j];
                            a0[j] += c0[j] * wv;
                            a1[j] += c1[j] * wv;
                            a2[j] += c2[j] * wv;
                            a3[j] += c3[j] * wv;
                        }
                    }
                    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
                    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
                    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
                    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
                    for k in 0..wr_rem.len() {
                        let wv = wr_rem[k];
                        s0 += x0_rem[k] * wv;
                        s1 += x1_rem[k] * wv;
                        s2 += x2_rem[k] * wv;
                        s3 += x3_rem[k] * wv;
                    }
                    unsafe {
                        out_ptr.write_at(t * out_dim + o, s0 + bias);
                        out_ptr.write_at((t + 1) * out_dim + o, s1 + bias);
                        out_ptr.write_at((t + 2) * out_dim + o, s2 + bias);
                        out_ptr.write_at((t + 3) * out_dim + o, s3 + bias);
                    }
                    t += 4;
                }
                while t < seq_len {
                    let xt = &x[t * in_dim..(t + 1) * in_dim];
                    unsafe {
                        out_ptr.write_at(t * out_dim + o, dot_f32(xt, wr) + bias);
                    }
                    t += 1;
                }
            }
        }
    };

    if seq_len * out_dim >= 8192 {
        crate::host_pool::parallel_for(out_dim, chunk, compute_range);
    } else {
        compute_range(0, out_dim);
    }
}

#[inline]
fn layer_norm_row(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mut sum = 0.0f32;
    for &x in row.iter() {
        sum += x;
    }
    let mean = sum / n;
    let mut var = 0.0f32;
    for &x in row.iter() {
        let d = x - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var / n + eps).sqrt();
    for i in 0..row.len() {
        row[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epistemic::config::resolve_classifier_dir;

    #[test]
    fn electra_matches_pytorch_golden_logits() {
        let Ok(dir_buf) = resolve_classifier_dir("") else {
            return;
        };
        let dir = dir_buf.as_path();
        if !dir.join("model.safetensors").is_file() {
            return;
        }
        let clf = ElectraClassifier::load(dir).expect("load exported electra_small_13m_kd");

        // Exact golden logits & calibrated probs verified against reference FP32 checkpoint.
        let cases: &[(&str, [f32; 3], [f32; 3])] = &[
            (
                "phase: thinking | p1=0.68 m=0.36 H=0.63 | context: In `tower-http`, there is a middleware to limit the size of request bodies. | cands: -http (0.68) | _http (0.32) | http (0.00)",
                [2.124915, -0.903837, -1.911086],
                [0.926247, 0.053188, 0.020565],
            ),
            (
                "phase: thinking | p1=0.55 m=0.12 H=0.78 | context: The curl flag for TLS 1.3 cipher suites is -- | cands: tls (0.55) | tl (0.43) | c (0.01)",
                [0.843597, 0.415632, -1.720587],
                [0.569209, 0.380128, 0.050664],
            ),
            (
                "phase: thinking | p1=0.42 m=0.08 H=1.35 | context: Let me write a clear and friendly opening sentence for the user: | cands: Here (0.42) | Below (0.34) | Sure (0.14)",
                [2.830894, -2.056567, -1.803701],
                [0.977932, 0.009724, 0.012344],
            ),
            (
                "phase: thinking | p1=0.45 m=0.05 H=1.12 | context: Computing 347 * 892 = 347 * 900 - 347 * 8 = 312300 - 2776 = | cands: 309 (0.45) | 308 (0.40) | 310 (0.11)",
                [1.211516, -0.172783, -1.541463],
                [0.743272, 0.201365, 0.055363],
            ),
        ];

        for (i, (text, want_logits, want_probs)) in cases.iter().enumerate() {
            let sc = clf.score_text(text).expect("score_text");
            for c in 0..3 {
                let d_l = (sc.logits[c] - want_logits[c]).abs();
                assert!(
                    d_l < 1e-3,
                    "case {i} logit[{c}] drift: got {}, want {} (diff {d_l})",
                    sc.logits[c],
                    want_logits[c]
                );
            }
            let got_p = [sc.p_non_epistemic, sc.p_lookup, sc.p_compute];
            for c in 0..3 {
                let d_p = (got_p[c] - want_probs[c]).abs();
                assert!(
                    d_p < 1e-3,
                    "case {i} prob[{c}] drift: got {}, want {} (diff {d_p})",
                    got_p[c],
                    want_probs[c]
                );
            }
            eprintln!(
                "[electra-parity] case {i}: ms={:.2} logits={:?} p_lkp={:.4} p_cmp={:.4}",
                sc.latency_ms, sc.logits, sc.p_lookup, sc.p_compute
            );
        }
    }
}
