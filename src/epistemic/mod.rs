//! Native runtime epistemic lookup: real-time mid-thought uncertainty classification and
//! web-evidence injection directly inside `<think>` blocks.
//!
//! Architecture:
//! - [`config`]: `--cognitive-lookup*` CLI configuration (opt-in, default `off` = zero overhead).
//! - [`electra`]: Pure-Rust `ElectraForSequenceClassification` forward pass loaded via
//!   `crate::io::ShardReader` (0 GPU VRAM, Grace big-core `host_pool` parallelism).
//! - [`vitals`]: Fast token-distribution pre-gate (`p1 <= 0.85, H_lb >= 0.45`) and causal
//!   student-input formatting (`prefix_plus_top5`).
//! - [`search`]: Entity-anchored query synthesis via the loaded scheduler, Jaccard dedup,
//!   and async Brave / custom HTTP JSON search retrieval.
//! - [`orchestrator`]: Non-blocking multi-segment `TokEvent` relay supporting both streaming
//!   SSE and non-streaming `/v1/chat/completions`, TP=1..8, 32 concurrent lanes, `T > 0`,
//!   and `--cognitive-max-think` coexistence.

pub mod config;
pub mod electra;
pub mod orchestrator;
pub mod search;
pub mod vitals;

pub use config::{EpistemicConfig, LookupBackend, DEFAULT_HF_CLASSIFIER_REPO};
pub use electra::{ClassifierScores, ElectraClassifier};
pub use orchestrator::{spawn_epistemic_chat_relay, EpistemicRelayArgs, EpistemicRuntime};
