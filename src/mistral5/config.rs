//! Typed configuration + block topology of Mistral 5 Nano (NemoChonk-Nano-95B-A7B),
//! parsed from `params.json` and validated against the engine's fixed dimensions.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::Path;

pub const HIDDEN: usize = 3072;
pub const STREAMS: usize = 3;
pub const STREAM_HIDDEN: usize = STREAMS * HIDDEN;
pub const WIDE_RES_MAX_FORGET: f32 = 0.1;

pub const SUBLAYERS: usize = 72;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 262_144;
/// MTP draft lm_head shortlist: Tekken ids 0..65535 hold the specials, raw bytes
/// and the most frequent BPE merges (chonkengine patch 5's lossless shortlist).
/// Draft proposals only come from this range; target verification stays full-vocab.
pub const DRAFT_VOCAB: usize = 65_536;
pub const MAX_POS: usize = 1_048_576;
pub const RMS_EPS: f32 = 1e-5;
pub const INDEXER_NORM_EPS: f32 = 1e-6;
pub const CLAMPED_RELU2_SCALE: f32 = 16.0;

pub const HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// GDP
pub const GDP_LAYERS: usize = 32;
pub const GDP_HEADS: usize = 24;
pub const GDP_QK_HEAD_DIM: usize = 128;
pub const GDP_V_HEAD_DIM: usize = 64;
pub const GDP_HOUSEHOLDER: usize = 3;
pub const GDP_CONV_WIDTH: usize = 4;
pub const GDP_CONV_HISTORY: usize = GDP_CONV_WIDTH - 1;
pub const GDP_Q_DIM: usize = GDP_HEADS * GDP_QK_HEAD_DIM; // 3072
pub const GDP_K_DIM: usize = GDP_HEADS * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM; // 9216
pub const GDP_V_DIM: usize = GDP_HEADS * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM; // 4608
pub const GDP_CONV_CHANNELS: usize = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM; // 16896
pub const GDP_OUT_DIM: usize = GDP_HEADS * GDP_V_HEAD_DIM; // 1536
pub const GDP_QKV_GATE_ROWS: usize = GDP_CONV_CHANNELS + GDP_OUT_DIM; // 18432
pub const GDP_DECAY_BETA_ROWS: usize = GDP_HEADS + GDP_HEADS * GDP_HOUSEHOLDER; // 96

// DSA (sparse MQA, NoPE)
pub const DSA_HEADS: usize = 16;
pub const DSA_KV_HEADS: usize = 1;
pub const DSA_HEAD_DIM: usize = 256;
pub const DSA_ATTN_OUT: usize = DSA_HEADS * DSA_HEAD_DIM; // 4096
pub const DSA_KV_DIM: usize = DSA_KV_HEADS * DSA_HEAD_DIM; // 256
pub const INDEXER_HEADS: usize = 4;
pub const INDEXER_HEAD_DIM: usize = 128;
pub const INDEXER_TOPK: usize = 2048;
pub const INDEXER_KW_ROWS: usize = INDEXER_HEAD_DIM + INDEXER_HEADS; // 132
pub const INDEXER_Q_ROWS: usize = INDEXER_HEADS * INDEXER_HEAD_DIM; // 512

// FFN / MoE
pub const DENSE_FFN_INTER: usize = 12288;
pub const EXPERTS: usize = 512;
pub const TOP_K: usize = 10;
pub const EXPERT_LATENT: usize = 768;
pub const EXPERT_INTER: usize = 4096;
pub const SHARED_INTER: usize = 4096;
pub const ROUTED_SCALE: f32 = 3.16;
/// Routed MoE layers in `BLOCK_SPECS` (ordinals 0..MOE_LAYERS).
pub const MOE_LAYERS: usize = 28;
/// Adaptive routed top-k: keep the shortest prefix of the sorted top-10 whose
/// sigmoid mass covers 90% of the top-10 total, but never fewer than 6.
pub const ADAPTIVE_TOPK_MIN_K: usize = 6;
pub const ADAPTIVE_TOPK_WEIGHT_COVERAGE: f32 = 0.9;
/// MoE layer ordinals that always keep all 10 experts under adaptive top-k
/// (first two and last routed MoE layers, matching the sojufx NVFP4 reference).
/// The MTP draft MoE layer also always keeps all 10.
pub const ADAPTIVE_TOPK_FULL_MOE_LAYERS: [usize; 3] = [0, 1, 27];

/// True if this MoE layer ordinal (0..MOE_LAYERS) must keep the full top-10
/// even when adaptive top-k is enabled.
pub fn moe_layer_keeps_full(ordinal: usize) -> bool {
    ADAPTIVE_TOPK_FULL_MOE_LAYERS.contains(&ordinal)
}

// MTP
pub const MTP_LAYERS: usize = 1;
pub const MTP_DEPTH: usize = 3;

// Vision (Pixtral)
pub const VISION_HIDDEN: usize = 2048;
pub const VISION_INTER: usize = 6144;
pub const VISION_LAYERS: usize = 30;
pub const VISION_HEADS: usize = 16;
pub const VISION_PATCH_SIZE: usize = 14;
pub const VISION_SPATIAL_MERGE: usize = 2;

// Tekken v15 special token ids
pub const TOK_UNK: u32 = 0;
pub const TOK_BOS: u32 = 1;
pub const TOK_EOS: u32 = 2;
pub const TOK_BEGIN_INST: u32 = 3;
pub const TOK_END_INST: u32 = 4;
pub const TOK_BEGIN_TOOLS: u32 = 5;
pub const TOK_END_TOOLS: u32 = 6;
pub const TOK_BEGIN_TOOL_RESULTS: u32 = 7;
pub const TOK_END_TOOL_RESULTS: u32 = 8;
pub const TOK_TOOL_CALLS: u32 = 9;
pub const TOK_IMG: u32 = 10;
pub const TOK_PAD: u32 = 11;
pub const TOK_IMG_BREAK: u32 = 12;
pub const TOK_IMG_END: u32 = 13;
pub const TOK_BEGIN_SYSTEM: u32 = 17;
pub const TOK_END_SYSTEM: u32 = 18;
pub const TOK_ARGS: u32 = 32;
pub const TOK_CALL_ID: u32 = 33;
pub const TOK_BEGIN_THINK: u32 = 34;
pub const TOK_END_THINK: u32 = 35;
pub const TOK_BEGIN_MODEL_SETTINGS: u32 = 36;
pub const TOK_END_MODEL_SETTINGS: u32 = 37;

/// Pixtral vision encoder configuration parsed from `params.json` (`vision_encoder`).
/// Every field is validated against the fixed engine dimensions so a mismatched pack
/// fails loudly instead of silently running the wrong geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub rope_theta: f32,
    pub add_pre_mm_projector_layer_norm: bool,
    pub adapter_bias: bool,
    pub projector_gelu_tanh_approximate: bool,
    pub mm_projector_id: String,
}

impl VisionConfig {
    pub fn from_value(vc: &Value) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            vc.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .with_context(|| format!("params.json: vision_encoder.{k} missing or not an integer"))
        };
        let b = |k: &str| -> Result<bool> {
            vc.get(k)
                .and_then(|x| x.as_bool())
                .with_context(|| format!("params.json: vision_encoder.{k} missing or not a boolean"))
        };
        let eq = |got: usize, want: usize, what: &str| -> Result<()> {
            if got != want {
                bail!("params.json: vision_encoder.{what} is {got}, engine supports {want}");
            }
            Ok(())
        };
        let image_token_id = u("image_token_id")?;
        let image_break_token_id = u("image_break_token_id")?;
        let image_end_token_id = u("image_end_token_id")?;
        eq(image_token_id, TOK_IMG as usize, "image_token_id")?;
        eq(image_break_token_id, TOK_IMG_BREAK as usize, "image_break_token_id")?;
        eq(image_end_token_id, TOK_IMG_END as usize, "image_end_token_id")?;
        let hidden_size = u("hidden_size")?;
        let intermediate_size = u("intermediate_size")?;
        let num_hidden_layers = u("num_hidden_layers")?;
        let num_attention_heads = u("num_attention_heads")?;
        let num_channels = u("num_channels")?;
        let image_size = u("image_size")?;
        let max_image_size = u("max_image_size")?;
        let patch_size = u("patch_size")?;
        let spatial_merge_size = u("spatial_merge_size")?;
        eq(hidden_size, VISION_HIDDEN, "hidden_size")?;
        eq(intermediate_size, VISION_INTER, "intermediate_size")?;
        eq(num_hidden_layers, VISION_LAYERS, "num_hidden_layers")?;
        eq(num_attention_heads, VISION_HEADS, "num_attention_heads")?;
        eq(num_channels, 3, "num_channels")?;
        eq(image_size, 1540, "image_size")?;
        eq(max_image_size, 1540, "max_image_size")?;
        eq(patch_size, VISION_PATCH_SIZE, "patch_size")?;
        eq(spatial_merge_size, VISION_SPATIAL_MERGE, "spatial_merge_size")?;
        let head_dim = hidden_size / num_attention_heads.max(1);
        if head_dim != 128 {
            bail!("params.json: vision_encoder head_dim {head_dim} != 128");
        }
        let rope_theta = vc.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        if (rope_theta - 10000.0).abs() > 1e-3 {
            bail!("params.json: vision_encoder.rope_theta {rope_theta} != 10000");
        }
        let add_pre_mm_projector_layer_norm = b("add_pre_mm_projector_layer_norm")?;
        let adapter_bias = b("adapter_bias")?;
        let projector_gelu_tanh_approximate = b("projector_gelu_tanh_approximate")?;
        if !add_pre_mm_projector_layer_norm {
            bail!("params.json: vision_encoder.add_pre_mm_projector_layer_norm must be true");
        }
        if adapter_bias {
            bail!("params.json: vision_encoder.adapter_bias=true is not supported (no bias tensors)");
        }
        if !projector_gelu_tanh_approximate {
            bail!("params.json: vision_encoder.projector_gelu_tanh_approximate must be true");
        }
        let mm_projector_id = vc
            .get("mm_projector_id")
            .and_then(|x| x.as_str())
            .context("params.json: vision_encoder.mm_projector_id missing")?
            .to_string();
        if mm_projector_id != "patch_merge" {
            bail!("params.json: vision_encoder.mm_projector_id '{mm_projector_id}' != patch_merge");
        }
        Ok(Self {
            image_token_id: image_token_id as u32,
            image_break_token_id: image_break_token_id as u32,
            image_end_token_id: image_end_token_id as u32,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_channels,
            image_size,
            max_image_size,
            patch_size,
            spatial_merge_size,
            rope_theta,
            add_pre_mm_projector_layer_norm,
            adapter_bias,
            projector_gelu_tanh_approximate,
            mm_projector_id,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub is_dsa: bool,
    pub ffn_kind: FfnKind,
    pub gdp_idx: isize,
    pub dsa_idx: isize,
}

const fn build_block_specs() -> [BlockSpec; LAYERS] {
    let pat = HYBRID_PATTERN.as_bytes();
    let mut specs = [BlockSpec {
        block_idx: 0,
        mixer_sublayer: 0,
        ffn_sublayer: None,
        is_dsa: false,
        ffn_kind: FfnKind::None,
        gdp_idx: -1,
        dsa_idx: -1,
    }; LAYERS];
    let mut b: isize = -1;
    let mut gdp: isize = 0;
    let mut dsa: isize = 0;
    let mut sub = 0usize;
    while sub < SUBLAYERS {
        let ch = pat[sub];
        if ch == b'M' || ch == b'*' {
            b += 1;
            let bi = b as usize;
            specs[bi].block_idx = bi;
            specs[bi].mixer_sublayer = sub;
            specs[bi].is_dsa = ch == b'*';
            if ch == b'*' {
                specs[bi].dsa_idx = dsa;
                dsa += 1;
            } else {
                specs[bi].gdp_idx = gdp;
                gdp += 1;
            }
        } else if ch == b'-' {
            let bi = b as usize;
            specs[bi].ffn_sublayer = Some(sub);
            specs[bi].ffn_kind = FfnKind::Dense;
        } else if ch == b'E' {
            let bi = b as usize;
            specs[bi].ffn_sublayer = Some(specs[bi].mixer_sublayer);
            specs[bi].ffn_kind = FfnKind::Moe;
        }
        sub += 1;
    }
    specs
}

pub const BLOCK_SPECS: [BlockSpec; LAYERS] = build_block_specs();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFmt {
    /// OCP MXFP4: `.weight` u8 [N,K/2] + `.weight_scale` UE8M0 block-32 [N,K/32].
    Mxfp4,
    /// NVFP4: `.weight` u8 [N,K/2] + `.weight_scale` F8_E4M3 block-16 [N,K/16] +
    /// `.weight_scale_2` F32 [1] per-matrix multiplier.
    Nvfp4,
}

#[derive(Clone, Debug)]
pub struct Mistral5Config {
    pub expert_fmt: ExpertFmt,
    pub has_mtp: bool,
    pub has_vision: bool,
    /// Parsed + validated `vision_encoder` block (Some iff `has_vision`).
    pub vision: Option<VisionConfig>,
    pub dsa_fp8_kv: bool,
    pub max_positions: usize,
}

impl Mistral5Config {
    pub fn is_dir(dir: &Path) -> bool {
        let Ok(raw) = std::fs::read_to_string(dir.join("params.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        v.get("hybrid_layer_pattern").and_then(|x| x.as_str()) == Some(HYBRID_PATTERN)
            && v.get("dim").and_then(|x| x.as_u64()) == Some(HIDDEN as u64)
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("params.json"))
            .with_context(|| format!("read {}/params.json", dir.display()))?;
        let p: Value = serde_json::from_str(&raw).context("parse params.json")?;
        Self::from_value(&p)
    }

    pub fn from_value(p: &Value) -> Result<Self> {
        let u = |v: &Value, k: &str| -> Result<u64> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .with_context(|| format!("params.json: missing integer `{k}`"))
        };
        let eq = |got: u64, want: usize, what: &str| -> Result<()> {
            if got as usize != want {
                bail!("params.json: {what} is {got}, engine supports {want}");
            }
            Ok(())
        };
        eq(u(p, "dim")?, HIDDEN, "dim")?;
        eq(u(p, "n_layers")?, SUBLAYERS, "n_layers")?;
        eq(u(p, "vocab_size")?, VOCAB, "vocab_size")?;
        eq(u(p, "hidden_dim")?, DENSE_FFN_INTER, "hidden_dim")?;
        let eps = p.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        if (eps - RMS_EPS).abs() > 1e-7 {
            bail!("params.json: norm_eps {eps} != {RMS_EPS}");
        }
        if p.get("hybrid_layer_pattern").and_then(|x| x.as_str()) != Some(HYBRID_PATTERN) {
            bail!("params.json: hybrid_layer_pattern differs from the supported NemoChonk pattern");
        }
        if p.get("tied_embeddings").and_then(|x| x.as_bool()).unwrap_or(false) {
            bail!("params.json: tied_embeddings must be false");
        }
        let wr = p.pointer("/residual/wide_residual").context("residual.wide_residual")?;
        eq(u(wr, "num_residuals")?, STREAMS, "residual.wide_residual.num_residuals")?;

        let gdp = p.get("gdp").context("gdp")?;
        eq(u(gdp, "n_qk_heads")?, GDP_HEADS, "gdp.n_qk_heads")?;
        eq(u(gdp, "n_v_heads")?, GDP_HEADS, "gdp.n_v_heads")?;
        eq(u(gdp, "qk_head_dim")?, GDP_QK_HEAD_DIM, "gdp.qk_head_dim")?;
        eq(u(gdp, "v_head_dim")?, GDP_V_HEAD_DIM, "gdp.v_head_dim")?;
        eq(u(gdp, "conv_kernel_size")?, GDP_CONV_WIDTH, "gdp.conv_kernel_size")?;
        eq(u(gdp, "num_householder")?, GDP_HOUSEHOLDER, "gdp.num_householder")?;

        eq(u(p, "n_heads")?, DSA_HEADS, "n_heads")?;
        eq(u(p, "n_kv_heads")?, DSA_KV_HEADS, "n_kv_heads")?;
        eq(u(p, "head_dim")?, DSA_HEAD_DIM, "head_dim")?;
        let dsa = p.get("dsa").context("dsa")?;
        eq(u(dsa, "topk")?, INDEXER_TOPK, "dsa.topk")?;
        eq(u(dsa, "n_heads")?, INDEXER_HEADS, "dsa.n_heads")?;
        eq(u(dsa, "head_dim")?, INDEXER_HEAD_DIM, "dsa.head_dim")?;
        let dsa_fp8_kv = dsa.get("fp8_kv_cache").and_then(|x| x.as_bool()).unwrap_or(true);

        let moe = p.get("moe").context("moe")?;
        eq(u(moe, "num_experts")?, EXPERTS, "moe.num_experts")?;
        eq(u(moe, "num_experts_per_tok")?, TOP_K, "moe.num_experts_per_tok")?;
        eq(u(moe, "expert_hidden_dim")?, EXPERT_INTER, "moe.expert_hidden_dim")?;
        eq(u(moe, "expert_latent_dim")?, EXPERT_LATENT, "moe.expert_latent_dim")?;
        let nshared = moe.get("num_shared_experts").and_then(|x| x.as_u64()).unwrap_or(1);
        eq(nshared, 1, "moe.num_shared_experts")?;

        let mut expert_fmt = ExpertFmt::Mxfp4;
        let q = p.get("quantization");
        if q.and_then(|x| x.get("routed_experts_qformat")).and_then(|x| x.as_str()) == Some("nvfp4") {
            expert_fmt = ExpertFmt::Nvfp4;
        }
        if let Some(conv) = p.get("converted") {
            if conv.get("PackNvfp4RoutedExperts").and_then(|x| x.as_bool()) == Some(true) {
                expert_fmt = ExpertFmt::Nvfp4;
            }
            if conv.get("PackMxfp4RoutedExperts").and_then(|x| x.as_bool()) == Some(true)
                && !conv.get("PackNvfp4RoutedExperts").and_then(|x| x.as_bool()).unwrap_or(false)
            {
                expert_fmt = ExpertFmt::Mxfp4;
            }
        }

        let has_mtp = p.get("mtp").map(|x| x.is_object()).unwrap_or(false);
        let vision = match p.get("vision_encoder") {
            Some(vc) if vc.is_object() => Some(VisionConfig::from_value(vc)?),
            Some(vc) if !vc.is_null() => bail!("params.json: vision_encoder must be an object"),
            _ => None,
        };
        let has_vision = vision.is_some();
        let max_positions = p
            .get("max_position_embeddings")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(MAX_POS);

        Ok(Self {
            expert_fmt,
            has_mtp,
            has_vision,
            vision,
            dsa_fp8_kv,
            max_positions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn vision_json() -> Value {
        json!({
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        })
    }

    #[test]
    fn vision_config_parses_checkpoint_values_and_rejects_mismatches() {
        let v = VisionConfig::from_value(&vision_json()).unwrap();
        assert_eq!(v.hidden_size, VISION_HIDDEN);
        assert_eq!(v.intermediate_size, VISION_INTER);
        assert_eq!(v.num_hidden_layers, VISION_LAYERS);
        assert_eq!(v.num_attention_heads, VISION_HEADS);
        assert_eq!(v.patch_size, VISION_PATCH_SIZE);
        assert_eq!(v.spatial_merge_size, VISION_SPATIAL_MERGE);
        assert_eq!(v.image_token_id, TOK_IMG);
        assert_eq!(v.image_break_token_id, TOK_IMG_BREAK);
        assert_eq!(v.image_end_token_id, TOK_IMG_END);

        let mut bad = vision_json();
        bad["hidden_size"] = json!(1024);
        assert!(VisionConfig::from_value(&bad).is_err());
        let mut bad = vision_json();
        bad["patch_size"] = json!(16);
        assert!(VisionConfig::from_value(&bad).is_err());
        let mut bad = vision_json();
        bad["adapter_bias"] = json!(true);
        assert!(VisionConfig::from_value(&bad).is_err());
        let mut bad = vision_json();
        bad["mm_projector_id"] = json!("mlp");
        assert!(VisionConfig::from_value(&bad).is_err());
        let mut bad = vision_json();
        bad.as_object_mut().unwrap().remove("rope_theta");
        assert!(VisionConfig::from_value(&bad).is_err());
    }

    #[test]
    fn real_params_json_vision_block_validates() {
        let dir = std::path::Path::new("/home/colin/models/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = Mistral5Config::from_dir(dir).unwrap();
        assert!(cfg.has_vision);
        let v = cfg.vision.expect("vision_encoder parsed");
        assert_eq!(v.hidden_size, 2048);
        assert_eq!(v.intermediate_size, 6144);
        assert_eq!(v.num_hidden_layers, 30);
        assert_eq!(v.num_attention_heads, 16);
        assert_eq!(v.patch_size, 14);
        assert_eq!(v.max_image_size, 1540);
        assert_eq!(v.spatial_merge_size, 2);
        assert_eq!(v.mm_projector_id, "patch_merge");
        assert!(v.add_pre_mm_projector_layer_norm);
        assert!(!v.adapter_bias);
        assert!(v.projector_gelu_tanh_approximate);
    }
}
