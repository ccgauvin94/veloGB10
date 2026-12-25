//! Zero-hot-path-cost OpenAI-compatible HTTP/SSE serving shell kit.
//!
//! New model families implement [`ServeFamilyAdapter`] (strictly host/control-plane callbacks for
//! prompt formatting, tokenization, tool/reasoning extraction, and worker-channel submission) and
//! mount [`build_router`] or [`serve_http`]. All OpenAI API contract invariants — `reasoning_opts`,
//! `request_opts`, `StopMatcher`, `logprobs` + `return_tokens_as_token_ids`, `--scrub-tool-secrets`
//! withholding, `/health`, `/metrics`, `/v1/models/*id`, `/v1/copy-record`, CORS, 128 MiB body
//! limit, `x-accel-buffering: no`, and `tcp_nodelay(true)` — are inherited automatically with
//! zero GPU hot-path overhead.

pub mod http;

use anyhow::Result;
use serde_json::Value;
use std::sync::Arc;

pub use http::{build_router, serve_http};

/// Canonical OpenAI finish reason emitted by family engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

/// Fully validated, normalized request handed from `serve_kit` to a family's GPU worker.
#[derive(Clone, Debug)]
pub struct PreparedRequest {
    pub prompt_ids: Vec<u32>,
    pub sampling: crate::request_opts::ValidatedSampling,
    pub seed: u64,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub stops: Vec<String>,
    pub logprobs: Option<u8>,
    pub return_tokens_as_token_ids: bool,
    pub schema: Option<Value>,
    pub reasoning: crate::reasoning_opts::ResolvedReasoning,
    pub opaque_payload: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

/// Incremental stream event produced by a family's GPU worker.
#[derive(Clone, Debug)]
pub enum StreamDelta {
    Token {
        id: u32,
        text: String,
        logprob: Option<crate::request_opts::TokenLogprob>,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    },
    Error(String),
}

/// Default model sampling parameters (typically loaded via `request_opts::load_gen_sampling_defaults`).
#[derive(Clone, Copy, Debug)]
pub struct DefaultSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

impl Default for DefaultSampling {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
        }
    }
}

/// Cold-path HTTP/admission adapter implemented by each serving model family.
///
/// None of these methods are ever called inside GPU decode, verify, or prefill loops.
pub trait ServeFamilyAdapter: Send + Sync + 'static {
    fn family_name(&self) -> &'static str;
    fn model_id(&self) -> &str;
    fn owned_by(&self) -> &str {
        "velogb10"
    }
    fn max_model_len(&self) -> usize;
    fn default_max_tokens(&self) -> usize {
        65_536
    }
    fn worker_alive(&self) -> bool;

    fn default_sampling(&self) -> DefaultSampling {
        DefaultSampling::default()
    }

    fn server_reasoning_defaults(&self) -> crate::reasoning_opts::ServerReasoningDefaults {
        crate::reasoning_opts::ServerReasoningDefaults::default()
    }

    fn default_thinking_enabled(&self) -> bool {
        true
    }

    /// Format a validated `/v1/chat/completions` JSON request body into prompt token IDs plus an
    /// optional opaque multimodal payload. `reasoning` has already been resolved through
    /// `crate::reasoning_opts::resolve_request`.
    fn prepare_chat_prompt(
        &self,
        body: &Value,
        reasoning: &crate::reasoning_opts::ResolvedReasoning,
    ) -> Result<(Vec<u32>, Option<Arc<dyn std::any::Any + Send + Sync>>), String>;

    /// Tokenize a `/v1/completions` prompt string into prompt token IDs.
    fn encode_text(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String>;

    /// Decode a single token ID (used for logprobs string rendering).
    fn decode_token(&self, id: u32) -> String;

    /// Split raw generated text into `(optional_reasoning, visible_content)`.
    fn split_reasoning(&self, raw: &str) -> (Option<String>, String) {
        (None, raw.to_string())
    }

    /// Extract OpenAI `tool_calls` array and remaining visible content from non-reasoning text.
    fn extract_tool_calls(&self, visible: &str) -> (String, Vec<Value>) {
        (visible.to_string(), Vec::new())
    }

    /// Render Prometheus `/metrics` text (defaults to `crate::metrics::render(self.worker_alive())`).
    fn render_metrics(&self) -> String {
        crate::metrics::render(self.worker_alive())
    }

    /// Submit a prepared request to the GPU worker and return its token stream receiver.
    fn submit(
        &self,
        req: PreparedRequest,
    ) -> Result<tokio::sync::mpsc::UnboundedReceiver<StreamDelta>, String>;
}
