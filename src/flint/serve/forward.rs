//! Forward trait separating `flint::serve::http` from the GPU worker (also allows stub/unit tests).

use crate::flint::chat::request::Rendered;
use anyhow::Result;
use std::sync::Arc;

pub struct Job {
    pub prompt: Vec<u32>,
    pub eos: Vec<u32>,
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
    pub enable_thinking: bool,
    pub think_budget: Option<crate::think_budget::ThinkBudget>,
    pub schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub logprobs: Option<u8>,
    pub logprobs_sink: Option<Arc<std::sync::Mutex<std::collections::VecDeque<crate::request_opts::TokenLogprob>>>>,
}

impl Job {
    pub fn from_rendered(
        r: &Rendered,
        eos: Vec<u32>,
        max_new: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        seed: Option<u64>,
    ) -> Self {
        Self {
            prompt: r.prompt_ids.clone(),
            eos,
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
            enable_thinking: r.enable_thinking,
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
    fn alive(&self) -> bool {
        true
    }
    fn run(&self, job: Job, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)>;
}
