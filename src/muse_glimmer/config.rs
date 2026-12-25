//! Configuration parser & validation for Meta `Muse-Glimmer-1.5-30B` (`muse_glimmer`)
//! and paired `DFlash2DraftModel` speculative assistants.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PackFormat {
    /// `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`quant_method: "modelopt"`, `quant_algo: "MIXED_PRECISION"`):
    /// NVFP4 E2M1 text + W4A4 QAT MLP + MXFP8/NVFP4/BF16 Perception Vision Tower.
    ModelOptMixed,
    /// `meta-models/Muse-Glimmer-1.5-30B` (Stock BF16, served as 0-ULP `bf12` B32, raw `bf16` B32, or `--dense nvfp4`).
    StockBf16,
}

impl PackFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelOptMixed => "modelopt-mixed-nvfp4",
            Self::StockBf16 => "stock-bf16-lossless",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerAttnKind {
    Sliding,
    Full,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub layer_attn: Vec<LayerAttnKind>,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

impl MuseTextConfig {
    #[inline]
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_attn[layer] == LayerAttnKind::Sliding
    }
    #[inline]
    pub fn num_sliding_layers(&self) -> usize {
        self.layer_attn.iter().filter(|&&k| k == LayerAttnKind::Sliding).count()
    }
    #[inline]
    pub fn num_full_layers(&self) -> usize {
        self.layer_attn.iter().filter(|&&k| k == LayerAttnKind::Full).count()
    }
    pub fn inv_freq_64(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|i| (1.0f64 / self.rope_theta.powf((2.0 * i as f64) / self.head_dim as f64)) as f32)
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub patch_dim: usize,
    pub merge_size: usize,
    pub max_image_tokens: usize,
    pub max_video_frame_tokens: usize,
    pub position_embedding_size: usize,
    pub rope_theta: f64,
    pub layer_norm_eps: f32,
    pub window_size: usize,
    pub use_ij_pos_encoding: bool,
    pub video_compression_ratio: usize,
    pub video_pool_factor: usize,
    pub is_window_layer: Vec<bool>,
    pub projector_hidden_size: usize,
    pub out_hidden_size: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub pack_format: PackFormat,
    pub text: MuseTextConfig,
    pub vision: Option<MuseVisionConfig>,
}

impl MuseGlimmerConfig {
    pub fn is_muse_glimmer_dir(dir: &Path) -> bool {
        let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        is_muse_glimmer_value(&v)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_p = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_p)
            .with_context(|| format!("read {}", cfg_p.display()))?;
        let v: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", cfg_p.display()))?;
        ensure!(
            is_muse_glimmer_value(&v),
            "{}: not a Muse-Glimmer checkpoint (model_type={:?})",
            cfg_p.display(),
            v.get("model_type")
        );

        let tv = v.get("text_config").unwrap_or(&v);
        let qv = v.get("quantization_config");
        let quant_method = qv.and_then(|q| q.get("quant_method")).and_then(Value::as_str);
        let pack_format = if quant_method == Some("modelopt") || dir.join("hf_quant_config.json").is_file() {
            PackFormat::ModelOptMixed
        } else {
            PackFormat::StockBf16
        };

        let vocab_size = usize_field(tv, "vocab_size")?;
        let hidden_size = usize_field(tv, "hidden_size")?;
        let intermediate_size = usize_field(tv, "intermediate_size")?;
        let num_hidden_layers = usize_field(tv, "num_hidden_layers")?;
        let num_attention_heads = usize_field(tv, "num_attention_heads")?;
        let num_key_value_heads = usize_field(tv, "num_key_value_heads")?;
        let head_dim = tv.get("head_dim").and_then(Value::as_u64).map(|x| x as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        let max_position_embeddings = tv
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1_048_576);
        let rms_norm_eps = tv.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
        let post_norm_eps = tv.get("post_norm_eps").and_then(Value::as_f64).unwrap_or(1e-8) as f32;
        let rope_theta = tv
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| tv.get("rope_theta").and_then(Value::as_f64))
            .unwrap_or(500_000.0);
        let sliding_window = tv.get("sliding_window").and_then(Value::as_u64).unwrap_or(2048) as usize;
        let qk_scale_factor = tv.get("qk_scale_factor").and_then(Value::as_f64).unwrap_or(3.87) as f32;
        let output_multiplier = tv
            .get("output_multiplier")
            .and_then(Value::as_f64)
            .unwrap_or(0.19611613513818404) as f32;
        let final_logit_softcapping = tv
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .unwrap_or(20.0) as f32;
        let attention_bias = tv.get("attention_bias").and_then(Value::as_bool).unwrap_or(false);
        let tie_word_embeddings = tv
            .get("tie_word_embeddings")
            .or_else(|| v.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let layer_attn = match tv.get("layer_types").and_then(Value::as_array) {
            Some(arr) => {
                ensure!(arr.len() == num_hidden_layers, "layer_types len mismatch");
                arr.iter()
                    .enumerate()
                    .map(|(i, x)| match x.as_str() {
                        Some("sliding_attention") => Ok(LayerAttnKind::Sliding),
                        Some("full_attention") => Ok(LayerAttnKind::Full),
                        other => bail!("layer {i}: unsupported layer_type {other:?}"),
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            None => (0..num_hidden_layers)
                .map(|i| if i % 4 == 3 { LayerAttnKind::Full } else { LayerAttnKind::Sliding })
                .collect(),
        };

        let bos_token_id = tv
            .get("bos_token_id")
            .or_else(|| v.get("bos_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(200_000) as u32;
        let pad_token_id = tv
            .get("pad_token_id")
            .or_else(|| v.get("pad_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(200_018) as u32;

        let mut eos_set = BTreeSet::new();
        collect_eos_ids(v.get("eos_token_id"), &mut eos_set);
        collect_eos_ids(tv.get("eos_token_id"), &mut eos_set);
        let gen_eos = crate::request_opts::load_eos_token_ids(dir, &[200_001, 200_008]);
        for id in gen_eos {
            eos_set.insert(id);
        }
        if eos_set.is_empty() {
            eos_set.insert(200_001);
            eos_set.insert(200_008);
        }
        let eos_token_ids: Vec<u32> = eos_set.into_iter().collect();

        let image_token_id = v.get("image_token_id").and_then(Value::as_u64).unwrap_or(200_092) as u32;
        let video_token_id = v.get("video_token_id").and_then(Value::as_u64).unwrap_or(200_091) as u32;

        ensure!(head_dim == 128, "muse_glimmer: expected head_dim=128, got {head_dim}");
        ensure!(hidden_size % 128 == 0, "hidden_size {hidden_size} must be 128-aligned");
        ensure!(intermediate_size % 64 == 0, "intermediate_size {intermediate_size} must be 64-aligned");
        ensure!(
            num_attention_heads % num_key_value_heads == 0,
            "Q heads {num_attention_heads} not divisible by KV heads {num_key_value_heads}"
        );

        let vision = if let Some(vv) = v.get("vision_config") {
            let vh = usize_field(vv, "hidden_size")?;
            let vi = usize_field(vv, "intermediate_size")?;
            let vl = usize_field(vv, "num_hidden_layers")?;
            let vn = usize_field(vv, "num_attention_heads")?;
            let vhd = vv.get("head_dim").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(vh / vn);
            let patch_size = vv.get("patch_size").and_then(Value::as_u64).unwrap_or(14) as usize;
            let patch_temporal = vv.get("patch_temporal").and_then(Value::as_u64).unwrap_or(2) as usize;
            let patch_dim = vv.get("patch_dim").and_then(Value::as_u64).unwrap_or(1176) as usize;
            let merge_size = vv.get("merge_size").and_then(Value::as_u64).unwrap_or(2) as usize;
            let max_image_tokens = vv.get("max_image_tokens").and_then(Value::as_u64).unwrap_or(4096) as usize;
            let max_video_frame_tokens = vv.get("max_video_frame_tokens").and_then(Value::as_u64).unwrap_or(256) as usize;
            let position_embedding_size = vv
                .get("position_embedding_size")
                .and_then(Value::as_u64)
                .unwrap_or(1024) as usize;
            let v_rope_theta = vv
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(Value::as_f64)
                .or_else(|| vv.get("rope_theta").and_then(Value::as_f64))
                .unwrap_or(10_000.0);
            let layer_norm_eps = vv.get("layer_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
            let window_size = vv.get("window_size").and_then(Value::as_u64).unwrap_or(32) as usize;
            let use_ij_pos_encoding = vv.get("use_ij_pos_encoding").and_then(Value::as_bool).unwrap_or(false);
            let video_compression_ratio = vv.get("video_compression_ratio").and_then(Value::as_u64).unwrap_or(1) as usize;
            let pf = (video_compression_ratio as f64).sqrt().round() as usize;
            ensure!(
                pf >= 1 && pf * pf == video_compression_ratio,
                "video_compression_ratio={video_compression_ratio} must be a positive square"
            );
            let is_window_layer = match vv.get("layer_types").and_then(Value::as_array) {
                Some(arr) => {
                    ensure!(arr.len() == vl, "vision layer_types len mismatch");
                    arr.iter()
                        .map(|x| Ok(x.as_str() == Some("window_attention")))
                        .collect::<Result<Vec<bool>>>()?
                }
                None => (0..vl).map(|i| i != vl - 1).collect(),
            };
            let projector_hidden_size = v
                .get("projector_hidden_size")
                .and_then(Value::as_u64)
                .unwrap_or(4096) as usize;
            let out_hidden_size = v
                .get("out_hidden_size")
                .and_then(Value::as_u64)
                .unwrap_or(vh as u64 * 4) as usize;

            Some(MuseVisionConfig {
                hidden_size: vh,
                intermediate_size: vi,
                num_hidden_layers: vl,
                num_attention_heads: vn,
                head_dim: vhd,
                patch_size,
                patch_temporal,
                patch_dim,
                merge_size,
                max_image_tokens,
                max_video_frame_tokens,
                position_embedding_size,
                rope_theta: v_rope_theta,
                layer_norm_eps,
                window_size,
                use_ij_pos_encoding,
                video_compression_ratio,
                video_pool_factor: pf,
                is_window_layer,
                projector_hidden_size,
                out_hidden_size,
            })
        } else {
            None
        };

        Ok(Self {
            pack_format,
            text: MuseTextConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                max_position_embeddings,
                rms_norm_eps,
                post_norm_eps,
                rope_theta,
                sliding_window,
                layer_attn,
                qk_scale_factor,
                output_multiplier,
                final_logit_softcapping,
                attention_bias,
                tie_word_embeddings,
                bos_token_id,
                pad_token_id,
                eos_token_ids,
                image_token_id,
                video_token_id,
            },
            vision,
        })
    }
}

pub fn is_muse_glimmer_value(v: &Value) -> bool {
    if v.get("model_type").and_then(Value::as_str) == Some("muse_glimmer") {
        return true;
    }
    if v.pointer("/text_config/model_type").and_then(Value::as_str) == Some("muse_glimmer_text") {
        return true;
    }
    if let Some(archs) = v.get("architectures").and_then(Value::as_array) {
        if archs.iter().any(|a| {
            matches!(
                a.as_str(),
                Some("MuseGlimmerForConditionalGeneration" | "MuseGlimmerTextForCausalLM")
            )
        }) {
            return true;
        }
    }
    false
}

/// DFlash2 draft assistant config parsed from `Muse-Glimmer-1.5-30B[-NVFP4]-assistant/config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseDFlash2Config {
    pub pack_format: PackFormat,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Critical invariant from `loader_dflash_loader.py`: absent fields stay `1.0` and `None`
    /// (NEVER inherit the target's `output_multiplier` / `final_logit_softcapping`).
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
    pub input_embedding_scale: f32,
}

impl MuseDFlash2Config {
    #[inline]
    pub fn tap_concat_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_p = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_p)
            .with_context(|| format!("read {}", cfg_p.display()))?;
        let v: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", cfg_p.display()))?;
        let archs = v.get("architectures").and_then(Value::as_array);
        ensure!(
            archs.is_some_and(|a| a.iter().any(|x| x.as_str() == Some("DFlash2DraftModel"))),
            "{}: expected DFlash2DraftModel architecture",
            cfg_p.display()
        );
        let qm = v.pointer("/quantization_config/quant_method").and_then(Value::as_str);
        let pack_format = if qm == Some("modelopt") || dir.join("hf_quant_config.json").is_file() {
            PackFormat::ModelOptMixed
        } else {
            PackFormat::StockBf16
        };
        let d = v.get("dflash_config").context("missing dflash_config object")?;
        let target_layer_ids: Vec<usize> = d
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .context("missing dflash_config.target_layer_ids")?
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as usize))
            .collect();
        ensure!(!target_layer_ids.is_empty(), "empty target_layer_ids");

        let rope_theta = v
            .pointer("/rope_parameters/rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| v.get("rope_theta").and_then(Value::as_f64))
            .unwrap_or(500_000.0);

        let softcap = d
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .filter(|&x| x > 0.0)
            .map(|x| x as f32);

        Ok(Self {
            pack_format,
            hidden_size: usize_field(&v, "hidden_size")?,
            intermediate_size: usize_field(&v, "intermediate_size")?,
            num_hidden_layers: usize_field(&v, "num_hidden_layers")?,
            num_attention_heads: usize_field(&v, "num_attention_heads")?,
            num_key_value_heads: usize_field(&v, "num_key_value_heads")?,
            head_dim: v.get("head_dim").and_then(Value::as_u64).unwrap_or(128) as usize,
            rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            rope_theta,
            vocab_size: usize_field(&v, "vocab_size")?,
            sliding_window: v.get("sliding_window").and_then(Value::as_u64).unwrap_or(2048) as usize,
            block_size: d.get("block_size").and_then(Value::as_u64).unwrap_or(16) as usize,
            mask_token_id: d.get("mask_token_id").and_then(Value::as_u64).unwrap_or(201_818) as u32,
            target_layer_ids,
            conv_kernel_size: d.get("conv_kernel_size").and_then(Value::as_u64).unwrap_or(2) as usize,
            conv_group_size: d.get("conv_group_size").and_then(Value::as_u64).unwrap_or(16) as usize,
            selector_rank: d.get("selector_rank").and_then(Value::as_u64).unwrap_or(256) as usize,
            selector_top_k: d.get("selector_top_k").and_then(Value::as_u64).unwrap_or(16) as usize,
            output_multiplier: d.get("output_multiplier").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            final_logit_softcapping: softcap,
            input_embedding_scale: d.get("input_embedding_scale").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        })
    }
}

fn usize_field(v: &Value, k: &str) -> Result<usize> {
    v.get(k)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .with_context(|| format!("missing integer config key '{k}'"))
}

fn collect_eos_ids(v: Option<&Value>, set: &mut BTreeSet<u32>) {
    let Some(e) = v else { return };
    if let Some(n) = e.as_u64() {
        set.insert(n as u32);
    } else if let Some(arr) = e.as_array() {
        for x in arr {
            if let Some(n) = x.as_u64() {
                set.insert(n as u32);
            }
        }
    }
}
