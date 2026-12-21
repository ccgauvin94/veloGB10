//! Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) family — architecture, tokenizer, chat
//! encoder, weight loader, GPU forward and OpenAI-compatible server.
//!
//! A separate family tree (like ling32 / kimi31): hybrid 72-sublayer trunk (32 Gated DeltaProduct
//! linear-attention mixers + 8 NoPE sparse MQA/DSA mixers; 28 shortcut latent MoE FFNs + 4 dense
//! squared-ReLU FFNs), 3-stream BF16 wide residual, built-in MTP head, Pixtral vision tower.
//! Target pack: Mistral consolidated `params.json` + `tekken.json` + 4 safetensors shards
//! (official MXFP4 experts or the sojufx NVFP4 repack).

pub mod config;
pub mod tok;
pub mod chat;
pub mod gpu;
pub mod weights;
pub mod model;
pub mod sched;
pub mod serve;
pub mod tp;
pub mod vision;
pub mod tool_calls;
