//! `muse_glimmer` — Full, equal-citizen SM121a serving engine for Meta's `Muse-Glimmer-1.5-30B`
//! (`model_type: "muse_glimmer"`, `MuseGlimmerForConditionalGeneration`) across BOTH official checkpoints:
//!   1. `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ModelOpt `MIXED_PRECISION` NVFP4 text + W4A4 QAT MLP +
//!      MXFP8/NVFP4/BF16 50-layer Perception Vision/Video Tower)
//!   2. `meta-models/Muse-Glimmer-1.5-30B` (Stock BF16 -> 0-ULP lossless `Bf12B32` `-25%` DRAM or raw `Bf16B32`)
//! and paired `DFlash2DraftModel` speculative assistants (`Muse-Glimmer-1.5-30B-NVFP4-assistant` /
//! `Muse-Glimmer-1.5-30B-assistant`).
//!
//! # Architecture highlights
//! - 52 dense decoder layers (`hidden=6656`, `inter=19968`, `32Q/2KV` GQA `head_dim=128`, `vocab=202048`):
//!   - `tok_norm` weightless RMSNorm on text embeddings + `perception_emb_norm` on vision tokens
//!   - Zero-centered delta layer norms (`w + 1.0`, `1e-5` pre / `1e-8` post), standard final norm (`w + 0.0`)
//!   - 3:1 hybrid attention (`39` sliding `window=2048` HF half-split NeoX RoPE `theta=500000`, `13` full NoPE)
//!   - Gated attention (`sigmoid(gate_proj) * attn_out`), weightless QK RMSNorm + `qk_scale_factor = 3.87`,
//!     output scaling (`0.19611613513818404`) + logit softcap (`20.0`)
//! - 50-layer Perception Encoder (`1536` hidden, `16H`, `head_dim=96`, 2D interleaved RoPE, `32x32` window + full,
//!   `use_ij_pos_encoding`, `video_compression_ratio=4` spatial `2x2` pooling + merge `2x2` -> `4096 -> 6656`)
//! - Native SM121a PDL kernels (`gpu_muse_glimmer.ptx`), Velo-Fabric `TP = 1, 2, 3, 4, 6, 8`, CUDA-Graphed
//!   decode/verify across `T == 0` and `T > 0` (Real-Q Leviathan rejection sampling), `kv_vmm::PlanePool` + `PFXPOOL2`,
//!   and native OpenAI/HuggingFace framing (`to=self`/`commentary`/`user` + `<atem:function_calls>` + universal `reasoning_opts`).

pub mod boot;
pub mod chat;
pub mod config;
pub mod cli;
pub mod cpu;
pub mod dflash2;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod probe;
pub mod serve;
pub mod tp;
pub mod vision;
