//! `hy4::config` — Full configuration, pack format, CLI options, and TP/KV geometry
//! for `tencent/Hy4-flash` (`hy_v4_flash` / `HYV4FlashForConditionalGeneration`) +
//! `VeloQ1-TFP5` + `CHALICE-NVFP4` + external Engram + `DFly2` speculative drafter + ViT.

use crate::opts;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const HY4_VOCAB_SIZE: usize = 120_832;
pub const HY4_HIDDEN_SIZE: usize = 3072;
pub const HY4_NUM_LAYERS: usize = 42;
pub const HY4_HC_MULT: usize = 4;

pub const HY4_BOS_TOKEN_ID: u32 = 120_000;
pub const HY4_MIDDLE_TOKEN_ID: u32 = 120_001;
pub const HY4_PAD_TOKEN_ID: u32 = 120_002;
pub const HY4_EOS_TOKEN_ID: u32 = 120_025;
pub const HY4_MASK_TOKEN_ID: u32 = 120_009;
pub const HY4_THINK_START_ID: u32 = 120_029;
pub const HY4_THINK_END_ID: u32 = 120_030;
pub const HY4_TOOLCALL_START_ID: u32 = 120_033;
pub const HY4_TOOLCALL_END_ID: u32 = 120_034;
pub const HY4_TOOLCALLS_START_ID: u32 = 120_035;
pub const HY4_TOOLCALLS_END_ID: u32 = 120_036;
pub const HY4_TOOLRESP_START_ID: u32 = 120_037;
pub const HY4_TOOLRESP_END_ID: u32 = 120_038;
pub const HY4_REASONING_MODE_ID: u32 = 120_039;
pub const HY4_IMAGE_START_ID: u32 = 120_118;
pub const HY4_IMAGE_END_ID: u32 = 120_119;
pub const HY4_IMAGE_TOKEN_ID: u32 = 120_120;
pub const HY4_IMAGE_NEWLINE_ID: u32 = 120_121;
pub const HY4_VIDEO_START_ID: u32 = 120_122;
pub const HY4_VIDEO_END_ID: u32 = 120_123;
pub const HY4_VIDEO_TOKEN_ID: u32 = 120_124;

/// Maximum concurrent request lanes supported by `hy4` (universal Guard 18 ceiling).
pub const MAX_LANES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttnKind {
    IndexedSparse,
    SlidingWindow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerMlpKind {
    Dense,
    LatentMoe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hy4KvDtype {
    Bf12,
    Fp8,
    Nvfp4,
    Bf16,
}

impl Hy4KvDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "bf12" | "bf16_lossless" => Ok(Self::Bf12),
            "fp8" | "e4m3" => Ok(Self::Fp8),
            "nvfp4" | "fp4" | "e2m1" => Ok(Self::Nvfp4),
            "sealkv" | "seal" | "sealkv-k4v2" | "sealkv-k2v2" => {
                bail!("hy4: --kv-cache '{s}' is not yet implemented for Hy4-flash (use bf12|fp8|nvfp4|bf16)")
            }
            "bf16" | "f16" | "fp16" => Ok(Self::Bf16),
            other => bail!("hy4: unsupported --kv-cache '{other}' (expected bf12|fp8|nvfp4|bf16)"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Bf16 => "bf16",
        }
    }

    /// Bytes stored per 576-element compressed MLA KV slot (`512 latent + 64 rope`, 16B aligned).
    pub const fn slot_bytes(self) -> usize {
        match self {
            Self::Bf12 => 864,   // 576 hi8 + 288 nib4
            Self::Fp8 => 656,    // 512 e4m3 + 128B bf16 rope + f32 scale (+12B pad)
            Self::Nvfp4 => 432,  // 256 e2m1 + 32 e4m3 scales + f32 gs + 12B pad + 128B bf16 rope
            Self::Bf16 => 1152,  // 576 bf16
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDtype {
    Bf12,
    Fp8Attn,
    Fp8All,
    Nvfp4Safe,
}

impl DenseDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "bf12" | "bf16" | "lossless" => Ok(Self::Bf12),
            "fp8" | "fp8-attn" | "fp8_attn" => Ok(Self::Fp8Attn),
            "fp8-all" | "fp8_all" => Ok(Self::Fp8All),
            "nvfp4" | "nvfp4-safe" | "nvfp4_safe" => Ok(Self::Nvfp4Safe),
            other => bail!("hy4: unsupported --dense-dtype '{other}' (expected bf12|fp8-attn|fp8-all|nvfp4-safe)"),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Fp8Attn => "fp8-attn",
            Self::Fp8All => "fp8-all",
            Self::Nvfp4Safe => "nvfp4-safe",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tfq5PrefillMode {
    Fp8,
    Fp4,
    Fp16,
}

impl Tfq5PrefillMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "fp8" => Ok(Self::Fp8),
            "fp4" | "e2m1" | "tfq6" => Ok(Self::Fp4),
            "fp16" | "hmma" => Ok(Self::Fp16),
            other => bail!("hy4: unsupported --tfq5-prefill '{other}' (expected fp8|fp4|fp16)"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp4 => "fp4",
            Self::Fp16 => "fp16",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramRamMode {
    Auto,
    Off,
    On,
}

impl EngramRamMode {
    pub fn from_opts() -> Self {
        crate::opts::lookup("engram-ram")
            .and_then(crate::opts::get)
            .and_then(|s| Self::parse(&s).ok())
            .unwrap_or(Self::Auto)
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "off" | "0" | "false" | "ssd" => Ok(Self::Off),
            "on" | "1" | "true" | "ram" => Ok(Self::On),
            other => bail!("hy4: unsupported --engram-ram '{other}' (expected auto|on|off)"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Hy4EngramCfg {
    pub layer_ids_1based: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub embed_dim_per_ngram: usize,
    pub head_dim: usize,
    pub pad_id: i32,
    pub seed: u64,
    pub lookup_table_size: usize,
    /// Map 0-based layer index -> head vocab sizes per order `[2..=ngram_size][heads_per_ngram]`.
    pub layer_head_vocabs: BTreeMap<usize, Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct Hy4VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub num_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub max_image_size: usize,
    pub position_edge: usize,
    pub out_hidden_size: usize,
    pub rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub interpolate_mode: String,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
}

#[derive(Clone, Debug)]
pub struct Hy4DflyConfig {
    pub num_hidden_layers: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub mtp_fusion: String,
    pub enable_hidden_correction: bool,
    pub enable_confidence_head: bool,
    pub target_index_topk: usize,
    pub target_index_layers: Vec<usize>,
    pub target_kv_layers: Vec<usize>,
    pub attn_causal: bool,
}

#[derive(Clone, Debug)]
pub struct Hy4Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub hc_mult: usize,
    pub hc_magnitude: f32,
    pub hc_eps: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub sparse_num_heads: usize,
    pub swa_num_heads: usize,
    pub sliding_window: usize,
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    pub index_kpool: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub rope_theta_sparse: f64,
    pub rope_theta_swa: f64,
    pub mrope_section: [usize; 3],
    pub layer_attn: Vec<LayerAttnKind>,
    pub layer_mlp: Vec<LayerMlpKind>,
    pub engram: Option<Hy4EngramCfg>,
    pub vision: Option<Hy4VisionConfig>,
    pub dfly: Option<Hy4DflyConfig>,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub image_start_id: u32,
    pub image_end_id: u32,
    pub image_token_id: u32,
    pub image_newline_id: u32,
    pub video_start_id: u32,
    pub video_end_id: u32,
    pub video_token_id: u32,
    pub close_think_token_id: u32,
    pub is_veloq1_tfp5: bool,
    pub chalice_dense: bool,
}

impl Hy4Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", cfg_path.display()))?;
        Self::from_value(&root, Some(dir))
    }

    pub fn from_value(root: &Value, dir: Option<&Path>) -> Result<Self> {
        let tc = root
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(root);
        let gu = |v: &Value, k: &str, d: usize| {
            v.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(d)
        };
        let gf = |v: &Value, k: &str, d: f64| {
            v.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_f64)
                .unwrap_or(d)
        };
        let gb = |v: &Value, k: &str, d: bool| {
            v.get(k)
                .or_else(|| root.get(k))
                .and_then(Value::as_bool)
                .unwrap_or(d)
        };

        let model_type = root
            .get("model_type")
            .or_else(|| tc.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("hy_v4_flash")
            .to_string();
        ensure!(
            model_type == "hy_v4_flash" || model_type == "hy_v4_flash_text",
            "expected model_type 'hy_v4_flash', got '{model_type}'"
        );

        let num_hidden_layers = gu(tc, "num_hidden_layers", HY4_NUM_LAYERS);
        let first_k_dense_replace = gu(tc, "first_k_dense_replace", 1);
        let hidden_size = gu(tc, "hidden_size", HY4_HIDDEN_SIZE);
        let intermediate_size = gu(tc, "intermediate_size", 13_824);
        let moe_hidden_size = tc
            .get("routed_expert_hidden_size")
            .or_else(|| tc.get("moe_hidden_size"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1536);
        let moe_intermediate_size = gu(tc, "moe_intermediate_size", 1536);
        let vocab_size = gu(tc, "vocab_size", HY4_VOCAB_SIZE);
        let max_position_embeddings = gu(tc, "max_position_embeddings", 1_048_576);
        let rms_norm_eps = gf(tc, "rms_norm_eps", 1e-5) as f32;
        let hc_mult = gu(tc, "hc_mult", HY4_HC_MULT);
        ensure!(hc_mult == 4, "hy4 requires hc_mult=4, got {hc_mult}");
        let hc_magnitude = gf(tc, "hc_magnitude", 2.0) as f32;
        let hc_eps = gf(tc, "hc_eps", 1e-6) as f32;

        let q_lora_rank = gu(tc, "q_lora_rank", 1024);
        let kv_lora_rank = gu(tc, "kv_lora_rank", 512);
        let qk_nope_head_dim = gu(tc, "qk_nope_head_dim", 192);
        let qk_rope_head_dim = gu(tc, "qk_rope_head_dim", 64);
        let qk_head_dim = qk_nope_head_dim + qk_rope_head_dim;
        let v_head_dim = gu(tc, "v_head_dim", 256);
        ensure!(
            kv_lora_rank == 512 && qk_nope_head_dim == 192 && qk_rope_head_dim == 64 && v_head_dim == 256,
            "unexpected Hy4 MLA dims kv={kv_lora_rank} nope={qk_nope_head_dim} rope={qk_rope_head_dim} v={v_head_dim}"
        );

        let sparse_num_heads = gu(tc, "num_attention_heads", 32);
        let swa_num_heads = gu(tc, "swa_num_attention_heads", 64);
        let sliding_window = gu(tc, "sliding_window", 512);
        let index_topk = gu(tc, "index_topk", 2048);
        let index_head_dim = gu(tc, "index_head_dim", 128);
        let index_n_heads = gu(tc, "index_n_heads", 16);
        let index_kpool = tc
            .get("compressed_indexer_compress_ratio")
            .or_else(|| tc.get("index_kpool"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(4);

        let n_routed_experts = tc
            .get("n_routed_experts")
            .or_else(|| tc.get("num_local_experts"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(512);
        let n_shared_experts = gu(tc, "n_shared_experts", 1);
        let num_experts_per_tok = gu(tc, "num_experts_per_tok", 16);
        let n_group = gu(tc, "n_group", 1);
        let topk_group = gu(tc, "topk_group", 1);
        let norm_topk_prob = gb(tc, "norm_topk_prob", true);
        let routed_scaling_factor = gf(tc, "routed_scaling_factor", 3.998) as f32;
        let swiglu_limit = gf(tc, "swiglu_limit", 10.0) as f32;

        let rp = tc.get("rope_parameters").filter(|v| v.is_object());
        let rope_theta_sparse = rp
            .and_then(|r| {
                r.get("deepseek_sparse_attention")
                    .or_else(|| r.get("indexed_attention"))
            })
            .and_then(|d| d.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0);
        let rope_theta_swa = rp
            .and_then(|r| r.get("sliding_attention"))
            .and_then(|d| d.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0);
        let mrope_section = rp
            .and_then(|r| {
                r.get("deepseek_sparse_attention")
                    .or_else(|| r.get("indexed_attention"))
                    .or_else(|| r.get("sliding_attention"))
            })
            .and_then(|d| d.get("mrope_section"))
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .map(|a| {
                [
                    a[0].as_u64().unwrap_or(12) as usize,
                    a[1].as_u64().unwrap_or(10) as usize,
                    a[2].as_u64().unwrap_or(10) as usize,
                ]
            })
            .unwrap_or([12, 10, 10]);

        let layer_attn = if let Some(arr) = tc.get("swa_pattern").and_then(Value::as_array) {
            ensure!(arr.len() == num_hidden_layers, "swa_pattern len mismatch");
            arr.iter()
                .map(|x| {
                    if x.as_u64().unwrap_or(0) != 0 {
                        LayerAttnKind::SlidingWindow
                    } else {
                        LayerAttnKind::IndexedSparse
                    }
                })
                .collect()
        } else if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
            ensure!(arr.len() == num_hidden_layers, "layer_types len mismatch");
            arr.iter()
                .map(|x| {
                    if x.as_str() == Some("sliding_attention") {
                        LayerAttnKind::SlidingWindow
                    } else {
                        LayerAttnKind::IndexedSparse
                    }
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|l| {
                    if l < 2 || (l - 1) % 4 == 0 {
                        LayerAttnKind::IndexedSparse
                    } else {
                        LayerAttnKind::SlidingWindow
                    }
                })
                .collect()
        };

        let layer_mlp = if let Some(arr) = tc.get("mlp_layer_types").and_then(Value::as_array) {
            ensure!(arr.len() == num_hidden_layers, "mlp_layer_types len mismatch");
            arr.iter()
                .map(|x| {
                    if x.as_str() == Some("dense") {
                        LayerMlpKind::Dense
                    } else {
                        LayerMlpKind::LatentMoe
                    }
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|l| {
                    if l < first_k_dense_replace {
                        LayerMlpKind::Dense
                    } else {
                        LayerMlpKind::LatentMoe
                    }
                })
                .collect()
        };

        // Engram / PLE config
        let engram = if let Some(arr) = tc
            .get("engram_layer_ids")
            .or_else(|| tc.get("ple_layer_ids"))
            .and_then(Value::as_array)
        {
            let mut layer_ids_1based = Vec::with_capacity(arr.len());
            let mut layer_head_vocabs = BTreeMap::new();
            let ngram_size = tc
                .get("engram_max_ngram_size")
                .or_else(|| tc.get("ngram_size"))
                .and_then(Value::as_u64)
                .unwrap_or(3) as usize;
            let heads_per_ngram = tc
                .get("engram_n_head_per_ngram")
                .or_else(|| tc.get("heads_per_ngram"))
                .and_then(Value::as_u64)
                .unwrap_or(8) as usize;
            let embed_dim_per_ngram = tc
                .get("engram_n_embed_per_ngram")
                .or_else(|| tc.get("ple_embed_dim_per_ngram"))
                .and_then(Value::as_u64)
                .unwrap_or(768) as usize;
            let head_dim = embed_dim_per_ngram / heads_per_ngram.max(1);
            let pad_id = tc
                .get("engram_pad_id")
                .or_else(|| tc.get("ple_pad_id"))
                .and_then(Value::as_u64)
                .unwrap_or(HY4_PAD_TOKEN_ID as u64) as i32;
            let seed = tc
                .get("engram_seed")
                .or_else(|| tc.get("seed"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let lookup_table_size = tc
                .get("engram_lookup_table_size")
                .or_else(|| tc.get("ple_lookup_table_size"))
                .and_then(Value::as_u64)
                .unwrap_or(120_818) as usize;
            let vmap = tc
                .get("engram_layer_head_vocab_sizes")
                .or_else(|| tc.get("ple_layer_head_vocab_sizes"))
                .and_then(Value::as_object);
            for v in arr {
                let lid1 = v.as_u64().context("engram_layer_ids element")? as usize;
                ensure!(lid1 >= 1 && lid1 <= num_hidden_layers, "invalid engram layer {lid1}");
                layer_ids_1based.push(lid1);
                let mut flat_primes = Vec::new();
                if let Some(m) = vmap {
                    if let Some(orders) = m.get(&lid1.to_string()).and_then(Value::as_array) {
                        for ord in orders {
                            if let Some(ps) = ord.as_array() {
                                for p in ps {
                                    flat_primes.push(p.as_u64().unwrap_or(0) as usize);
                                }
                            }
                        }
                    }
                }
                ensure!(
                    flat_primes.len() == (ngram_size - 1) * heads_per_ngram,
                    "layer {lid1} engram primes mismatch: got {}",
                    flat_primes.len()
                );
                layer_head_vocabs.insert(lid1 - 1, flat_primes);
            }
            Some(Hy4EngramCfg {
                layer_ids_1based,
                ngram_size,
                heads_per_ngram,
                embed_dim_per_ngram,
                head_dim,
                pad_id,
                seed,
                lookup_table_size,
                layer_head_vocabs,
            })
        } else {
            None
        };

        // Vision config (+ processor_config normalization overrides)
        let vision = root.get("vision_config").filter(|v| v.is_object()).map(|vc| {
            let hs = gu(vc, "hidden_size", 1152);
            let nah = gu(vc, "num_attention_heads", 16);
            let ps = gu(vc, "patch_size", 16);
            let mis = gu(vc, "max_image_size", 2048);
            let mut image_mean = [0.5f32; 3];
            let mut image_std = [0.5f32; 3];
            let mut min_pixels = 4096usize;
            let mut max_pixels = 4_194_304usize;
            if let Some(d) = dir {
                let pp = d.join("processor_config.json");
                if let Ok(raw_p) = std::fs::read_to_string(&pp) {
                    if let Ok(pv) = serde_json::from_str::<Value>(&raw_p) {
                        let ip = pv.get("image_processor").unwrap_or(&pv);
                        if let Some(m) = ip.get("image_mean").and_then(Value::as_array).filter(|a| a.len() == 3) {
                            for i in 0..3 {
                                image_mean[i] = m[i].as_f64().unwrap_or(0.5) as f32;
                            }
                        }
                        if let Some(s) = ip.get("image_std").and_then(Value::as_array).filter(|a| a.len() == 3) {
                            for i in 0..3 {
                                image_std[i] = s[i].as_f64().unwrap_or(0.5) as f32;
                            }
                        }
                        if let Some(sz) = ip.get("size").and_then(Value::as_object) {
                            if let Some(x) = sz.get("shortest_edge").and_then(Value::as_u64) {
                                min_pixels = x as usize;
                            }
                            if let Some(x) = sz.get("longest_edge").and_then(Value::as_u64) {
                                max_pixels = x as usize;
                            }
                        }
                    }
                }
            }
            Hy4VisionConfig {
                hidden_size: hs,
                intermediate_size: gu(vc, "intermediate_size", 4304),
                num_hidden_layers: gu(vc, "num_hidden_layers", 27),
                num_attention_heads: nah,
                head_dim: hs / nah.max(1),
                num_channels: gu(vc, "num_channels", 3),
                patch_size: ps,
                spatial_merge_size: gu(vc, "spatial_merge_size", 2),
                max_image_size: mis,
                position_edge: mis / ps.max(1),
                out_hidden_size: gu(vc, "out_hidden_size", hidden_size),
                rms_norm_eps: gf(vc, "rms_norm_eps", 1e-5) as f32,
                layer_norm_eps: gf(vc, "layer_norm_eps", 1e-5) as f32,
                interpolate_mode: vc
                    .get("interpolate_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("bilinear")
                    .to_string(),
                image_mean,
                image_std,
                min_pixels,
                max_pixels,
            }
        });

        // DFly2 bundled speculative drafter config
        let dfly = root.get("dfly_block_size").and_then(Value::as_u64).map(|bs| {
            let parse_layers = |k: &str| -> Vec<usize> {
                root.get(k)
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default()
            };
            Hy4DflyConfig {
                num_hidden_layers: gu(root, "dfly_num_hidden_layers", 5),
                block_size: bs as usize,
                mask_token_id: gu(root, "dfly_mask_token_id", HY4_MASK_TOKEN_ID as usize) as u32,
                mtp_fusion: root
                    .get("dfly_mtp_fusion")
                    .and_then(Value::as_str)
                    .unwrap_or("slot0")
                    .to_string(),
                enable_hidden_correction: gb(root, "dfly_enable_hidden_correction", true),
                enable_confidence_head: gb(root, "dfly_enable_confidence_head", true),
                target_index_topk: gu(root, "dfly_target_index_topk", 2048),
                target_index_layers: parse_layers("dfly_target_index_layer"),
                target_kv_layers: parse_layers("dfly_target_kv_layers"),
                attn_causal: gb(root, "dfly_attn_causal", true),
            }
        });

        let qc = root.get("quantization_config").filter(|v| v.is_object());
        let is_veloq1_tfp5 = qc
            .and_then(|q| q.get("quant_method"))
            .and_then(Value::as_str)
            .map(|s| s.contains("tfp5") || s.contains("veloq1"))
            .unwrap_or_else(|| dir.map_or(false, |d| d.join("pw_v5_tables.bin").exists()));
        let chalice_dense = qc
            .and_then(|q| q.get("chalice_dense_nvfp4"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let close_think_token_id = qc
            .and_then(|q| q.get("close_think_token_id"))
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .unwrap_or(HY4_THINK_END_ID);

        let bos_token_id = gu(tc, "bos_token_id", HY4_BOS_TOKEN_ID as usize) as u32;
        let pad_token_id = gu(tc, "pad_token_id", HY4_PAD_TOKEN_ID as usize) as u32;
        let fallback_eos = gu(tc, "eos_token_id", HY4_EOS_TOKEN_ID as usize) as u32;
        let eos_token_ids = if let Some(d) = dir {
            crate::request_opts::load_eos_token_ids(d, &[fallback_eos])
        } else {
            vec![fallback_eos]
        };

        Ok(Self {
            model_type,
            hidden_size,
            intermediate_size,
            moe_hidden_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            hc_mult,
            hc_magnitude,
            hc_eps,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim,
            v_head_dim,
            sparse_num_heads,
            swa_num_heads,
            sliding_window,
            index_topk,
            index_head_dim,
            index_n_heads,
            index_kpool,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            n_group,
            topk_group,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            rope_theta_sparse,
            rope_theta_swa,
            mrope_section,
            layer_attn,
            layer_mlp,
            engram,
            vision,
            dfly,
            bos_token_id,
            pad_token_id,
            eos_token_ids,
            image_start_id: gu(root, "image_start_token_id", HY4_IMAGE_START_ID as usize) as u32,
            image_end_id: gu(root, "image_end_token_id", HY4_IMAGE_END_ID as usize) as u32,
            image_token_id: gu(root, "image_token_id", HY4_IMAGE_TOKEN_ID as usize) as u32,
            image_newline_id: gu(root, "image_newline_token_id", HY4_IMAGE_NEWLINE_ID as usize) as u32,
            video_start_id: gu(root, "video_start_token_id", HY4_VIDEO_START_ID as usize) as u32,
            video_end_id: gu(root, "video_end_token_id", HY4_VIDEO_END_ID as usize) as u32,
            video_token_id: gu(root, "video_token_id", HY4_VIDEO_TOKEN_ID as usize) as u32,
            close_think_token_id,
            is_veloq1_tfp5,
            chalice_dense,
        })
    }

    pub fn load_gen_defaults(&self, dir: &Path) -> (f32, f32, usize) {
        crate::request_opts::load_gen_sampling_defaults(dir, 0.9, 1.0, 0)
    }

    pub fn num_heads_for_layer(&self, layer: usize) -> usize {
        match self.layer_attn[layer] {
            LayerAttnKind::IndexedSparse => self.sparse_num_heads,
            LayerAttnKind::SlidingWindow => self.swa_num_heads,
        }
    }

    pub fn rope_theta_for_layer(&self, layer: usize) -> f64 {
        match self.layer_attn[layer] {
            LayerAttnKind::IndexedSparse => self.rope_theta_sparse,
            LayerAttnKind::SlidingWindow => self.rope_theta_swa,
        }
    }

    pub fn sparse_layer_indices(&self) -> Vec<usize> {
        self.layer_attn
            .iter()
            .enumerate()
            .filter_map(|(i, k)| matches!(k, LayerAttnKind::IndexedSparse).then_some(i))
            .collect()
    }

    pub fn swa_layer_indices(&self) -> Vec<usize> {
        self.layer_attn
            .iter()
            .enumerate()
            .filter_map(|(i, k)| matches!(k, LayerAttnKind::SlidingWindow).then_some(i))
            .collect()
    }
}

pub fn is_hy4_dir(dir: &Path) -> bool {
    let p = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    matches!(
        v.get("model_type").and_then(Value::as_str),
        Some("hy_v4_flash") | Some("hy_v4_flash_text")
    )
}

/// Auto-size the rank-0 Engram CLOCK row cache when `--engram-row-cache-mib` / `--engram-cache-mib`
/// is not explicitly set: keep `2048 MiB` on tight `TP=1` boxes while utilizing up to `16 GiB` of
/// surplus free RAM on `TP >= 2` (or `4 GiB` on roomy `TP=1`) above a conservative UMA reserve.
pub fn resolve_engram_cache_mib(world: usize) -> usize {
    if let Some(v) = crate::opts::lookup("engram-row-cache-mib")
        .and_then(crate::opts::get)
        .or_else(|| crate::opts::lookup("engram-cache-mib").and_then(crate::opts::get))
        .and_then(|s| s.parse::<usize>().ok())
    {
        return v.max(64);
    }
    let reserve_bytes: u64 = if world > 1 { 32u64 << 30 } else { 24u64 << 30 };
    let cap_mib: usize = if world > 1 { 16_384 } else { 4_096 };
    crate::memwatch::mem_available_bytes()
        .map(|avail| {
            let excess_mib = (avail.saturating_sub(reserve_bytes) >> 20) as usize;
            (excess_mib / 4).clamp(2048, cap_mib)
        })
        .unwrap_or(2048)
}

#[derive(Clone, Debug)]
pub struct Hy4Options {
    pub max_seq_len: usize,
    pub dense_dtype: DenseDtype,
    pub tfq5_prefill: Tfq5PrefillMode,
    pub prefill_chunk: usize,
    pub dfly_enabled: bool,
    pub dfly_conf_thresh: f32,
    pub copy_span: bool,
    pub history_drafts: bool,
    pub suffix_draft: bool,
    pub no_cuda_graph: bool,
    pub kv_prefix_cache: bool,
    pub vision_enabled: bool,
    pub vision_embed_cache_mib: usize,
}

impl Hy4Options {
    pub fn from_args(args: &[String], cfg: &Hy4Config) -> Result<Self> {
        let g = |flag: &str| {
            crate::opt_or_arg(args, &format!("--{flag}"))
                .or_else(|| opts::lookup(flag).and_then(opts::get))
        };
        let gb = |flag: &str, def: bool| -> bool {
            match g(flag).map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("1" | "on" | "true" | "yes") => true,
                Some("0" | "off" | "false" | "no") => false,
                _ => def,
            }
        };
        let max_seq_len = g("max-seq-len")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(262_144)
            .clamp(512, cfg.max_position_embeddings);
        if let Some(s) = g("kv-cache") {
            let _ = Hy4KvDtype::parse(&s)?;
        }
        if let Some(s) = g("engram-ram") {
            let _ = EngramRamMode::parse(&s)?;
        }
        let dense_dtype = match g("dense-dtype") {
            Some(s) => DenseDtype::parse(&s)?,
            None => DenseDtype::Bf12,
        };
        let tfq5_prefill = match g("tfq5-prefill") {
            Some(s) => Tfq5PrefillMode::parse(&s)?,
            None => Tfq5PrefillMode::Fp8,
        };
        let prefill_chunk = g("prefill-chunk")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2048)
            .clamp(256, 2048);
        let spec_src = g("spec-source").map(|s| s.to_ascii_lowercase());
        let mtp_opt = g("mtp").map(|s| s.to_ascii_lowercase());
        let dfly_disabled_by_flag = matches!(spec_src.as_deref(), Some("none" | "off"))
            || matches!(mtp_opt.as_deref(), Some("off" | "0" | "false" | "no" | "none"))
            || gb("no-spec", false)
            || gb("no-mtp", false);
        let dfly_enabled = cfg.dfly.is_some() && !dfly_disabled_by_flag;
        let dfly_conf_thresh = g("dfly-conf-thresh")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0);
        let copy_span = gb("copy-span", true);
        let history_drafts = gb("history-drafts", true);
        let suffix_draft = gb("suffix-drafter", true);
        let no_cuda_graph = gb("no-cuda-graph", false);
        let kv_prefix_cache = gb("kv-prefix-cache", true);
        let vision_enabled = cfg.vision.is_some() && !gb("no-vision", false);
        let vision_embed_cache_mib = g("vision-embed-cache-mb")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(512);

        Ok(Self {
            max_seq_len,
            dense_dtype,
            tfq5_prefill,
            prefill_chunk,
            dfly_enabled,
            dfly_conf_thresh,
            copy_span,
            history_drafts,
            suffix_draft,
            no_cuda_graph,
            kv_prefix_cache,
            vision_enabled,
            vision_embed_cache_mib,
        })
    }
}
