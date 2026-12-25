//! Forward trait separating `ling32::serve::http` from the GPU engine (also allows stub/unit tests).

use crate::ling32::chat::request::Rendered;
use anyhow::Result;

pub struct Job<'a> {
    pub prompt: &'a [u32],
    pub vision: Option<std::sync::Arc<crate::ling32::vision::serve::VisionReq>>,
    pub max_new: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub think_budget: Option<crate::think_budget::ThinkBudget>,
    pub schema: Option<std::sync::Arc<crate::json_schema::SchemaMask>>,
    /// Exact full-vocab `T = 1.0` logprobs (`Some(top_n)` for `top_n in 0..=20`; `None` = zero overhead).
    pub logprobs: Option<u8>,
    /// Per-emitted-token `TokenLogprob` queue pushed in lockstep before each `emit(tok)` callback.
    pub logprobs_sink: Option<std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<crate::request_opts::TokenLogprob>>>>,
}

impl<'a> Job<'a> {
    pub fn from_rendered(r: &'a Rendered, max_new: usize, temperature: f32, top_p: f32, top_k: usize, seed: Option<u64>) -> Self {
        Self {
            prompt: &r.prompt_ids,
            vision: r.vision.clone(),
            max_new,
            min_tokens: 0,
            ignore_eos: false,
            temperature,
            top_p,
            min_p: 0.0,
            top_k,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed,
            think_budget: None,
            schema: None,
            logprobs: None,
            logprobs_sink: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Stop,
    Length,
    LoopDetected,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub cached_tokens: usize,
}

pub trait Forward: Send + Sync {
    fn name(&self) -> &'static str;
    /// True while the backing engine worker is alive (`/health` returns 503 once false).
    fn alive(&self) -> bool {
        true
    }
    fn vision(&self) -> bool {
        false
    }
    fn generate(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<End>;
    fn generate_stats(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)> {
        let end = self.generate(job, emit)?;
        Ok((end, SpecStats::default()))
    }
}
