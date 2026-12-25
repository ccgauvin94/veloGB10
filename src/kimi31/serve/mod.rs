//! `kimi31::serve` — First-Class Post-Parity OpenAI HTTP/SSE Server for `moonshotai/Kimi-K3.1-Pro`.
//!
//! Full 23-capability Cross-Family Parity (`src/family_caps.rs`, `Family::Kimi31`):
//!   * Shared operational HTTP shell (`crate::server::{apply_common_shell, health_response, model_one_response, models_list_response, metrics_response, model_card, http_listen}`)
//!   * `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/*id`, `/v1/tokenize`, `/v1/detokenize`, `/v1/copy-record`, `/health`, `/metrics`
//!   * Official XTML chat renderer & streaming parser (`reasoning_content`, `content`, `tool_calls`) + `tool_scrub` + `tool_trace`
//!   * Full OpenAI sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition/frequency/presence_penalty` via `sampler::parse_min_p_and_penalties` + GPU full-vocab `k31_apply_penalties_sparse`)
//!   * Streaming-safe `StopMatcher`, `loop_detect`, shared `think_budget::ThinkBudget`, XTML-aware JSON-schema FSM (`json_schema::compile_request_schema_for_vocab` + `SchemaTracker` + GPU `k31_apply_schema_mask`)
//!   * Dedicated worker queue with `kelly_sched` admission & Sarathi chunking, multi-turn KDA+DSA(BF12/BF16)+DSpark `PrefixCache` (PFXPOOL3 cost-weighted + VL-safe + live UMA pressure eviction + `kv_vmm` notices)
//!   * Lossless T>=0 hybrid speculation: `CopySpan` + `CopyRecord` + `suffix_draft` + Inferact `DSpark` gated by `mtp_reprobe::ReProbe`
//!   * Hardware & observability hygiene: `otel` emitter, `cpu_affinity`, `thermal`, `host_wait`, `uma_mem::trim`, `l2_pin`, `stage_cache`, `family_defaults`, `dispatch_assert`, `elastic_pool`.

mod batched;
pub mod output;
pub mod sample;

use self::output::{KimiSchemaGuard, StopMatcher};
use self::sample::{sample_from_candidates, Rng, SampleParams};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::json_schema::{SchemaMask, SchemaStep};
use crate::kimi31::chat::{
    extract_image_urls, parse_assistant_output, render_chat_segments,
    render_chat_segments_with_boundaries_and_images, ChatMessage, ParsedToolCall, RenderOpts,
    StreamDelta, XtmlStreamParser,
};
use crate::kimi31::config::Kimi31Config;
use crate::kimi31::model::prefix::Snap;
use crate::kimi31::model::{graph, DsaKvMode, GpuModel, PrefixCache, SeqState, VisionChunkSplice};
use crate::kimi31::tok::{EncodeSegment, Kimi31Tokenizer, TOK_MEDIA_PAD};
use crate::kimi31::tp::launch::{boot_head, parse_core_view};
use crate::kimi31::tp::Op;
use crate::kimi31::vision::{decode_and_preprocess_images, expand_media_pads, VisionReq};
use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub const DEFAULT_CTX: usize = 131_072;

// Prometheus counters/gauges
static BOOT_INSTANT: OnceLock<Instant> = OnceLock::new();
static SERVING: AtomicU64 = AtomicU64::new(0);
static LANES_CONFIGURED: AtomicU64 = AtomicU64::new(1);
static LANES_REQUESTED: AtomicU64 = AtomicU64::new(1);
static ACTIVE_LANES: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_REQS: AtomicU64 = AtomicU64::new(0);
static REJECTED_429: AtomicU64 = AtomicU64::new(0);
static PREFIX_ON: AtomicU64 = AtomicU64::new(1);
static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);
static PREFIX_PINNED_HITS: AtomicU64 = AtomicU64::new(0);
static PREFIX_PINNED_SLOTS: AtomicU64 = AtomicU64::new(0);
static REQ_TOTAL: AtomicU64 = AtomicU64::new(0);
static REQ_ERRORS: AtomicU64 = AtomicU64::new(0);
static TOKENS_IN: AtomicU64 = AtomicU64::new(0);
static TOKENS_OUT: AtomicU64 = AtomicU64::new(0);
static LAST_DECODE_TPS_X100: AtomicU64 = AtomicU64::new(0);
static LAST_PREFILL_TPS_X100: AtomicU64 = AtomicU64::new(0);
static LOOP_STOPS: AtomicU64 = AtomicU64::new(0);
static COPYSPAN_ROUNDS: AtomicU64 = AtomicU64::new(0);
static COPYSPAN_DRAFTED: AtomicU64 = AtomicU64::new(0);
static COPYSPAN_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static SUFFIX_ROUNDS: AtomicU64 = AtomicU64::new(0);
static SUFFIX_DRAFTED: AtomicU64 = AtomicU64::new(0);
static SUFFIX_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static DSPARK_ROUNDS: AtomicU64 = AtomicU64::new(0);
static DSPARK_DRAFTED: AtomicU64 = AtomicU64::new(0);
static DSPARK_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static GAAD_ROUNDS: AtomicU64 = AtomicU64::new(0);
static GAAD_FORCED: AtomicU64 = AtomicU64::new(0);
static GAAD_DRAFTED: AtomicU64 = AtomicU64::new(0);
static GAAD_ACCEPTED: AtomicU64 = AtomicU64::new(0);

pub fn is_kimi31_pack(dir: &str) -> bool {
    Kimi31Config::is_kimi31_dir(Path::new(dir))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopEnd {
    Eos,
    Length,
    StopSeq,
    LoopDetected,
}

impl StopEnd {
    fn finish_reason(self, has_tool_calls: bool) -> &'static str {
        if has_tool_calls {
            "tool_calls"
        } else if self == StopEnd::Length {
            "length"
        } else {
            "stop"
        }
    }

    fn stop_reason(self) -> Option<&'static str> {
        match self {
            StopEnd::LoopDetected => Some("loop_detected"),
            _ => None,
        }
    }
}

struct GenConfig {
    max_tokens: usize,
    min_tokens: usize,
    ignore_eos: bool,
    sample: SampleParams,
    stop_seqs: Vec<String>,
    enable_thinking: bool,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<SchemaMask>>,
    loop_detect: Option<(usize, usize)>,
    logprobs: Option<u8>,
}

struct GenStats {
    prompt_tokens: usize,
    completion_tokens: usize,
    prefix_hit: usize,
    prefix_hit_pinned: bool,
    end: StopEnd,
    prefill_s: f64,
    decode_s: f64,
    ttft_s: f64,
    copy_rounds: usize,
    copy_drafted: usize,
    copy_accepted: usize,
    spec_rounds: usize,
    spec_drafted: usize,
    spec_accepted: usize,
    dspark_rounds: usize,
    dspark_drafted: usize,
    dspark_accepted: usize,
    gaad_rounds: usize,
    gaad_forced: usize,
    gaad_drafted: usize,
    gaad_accepted: usize,
}

impl GenStats {
    fn spec_log_tag(&self) -> String {
        let mut s = String::new();
        if self.prefix_hit > 0 {
            if self.prefix_hit_pinned {
                s.push_str(&format!(", pfx_hit={}(pin)", self.prefix_hit));
            } else {
                s.push_str(&format!(", pfx_hit={}", self.prefix_hit));
            }
        }
        if self.dspark_rounds > 0 {
            let avg = 1.0 + (self.dspark_accepted as f64 / self.dspark_rounds as f64);
            s.push_str(&format!(
                ", dspark={}/{} ({}r, avg={avg:.2})",
                self.dspark_accepted, self.dspark_drafted, self.dspark_rounds
            ));
        }
        if self.copy_rounds > 0 {
            s.push_str(&format!(
                ", copy={}/{} ({}r)",
                self.copy_accepted, self.copy_drafted, self.copy_rounds
            ));
        }
        if self.spec_rounds > 0 {
            s.push_str(&format!(
                ", suffix={}/{} ({}r)",
                self.spec_accepted, self.spec_drafted, self.spec_rounds
            ));
        }
        if self.gaad_rounds > 0 {
            let gavg = 1.0 + (self.gaad_accepted as f64 / self.gaad_rounds as f64);
            s.push_str(&format!(
                ", gaad={}/{} (forced={}, {}r, avg={gavg:.2})",
                self.gaad_accepted, self.gaad_drafted, self.gaad_forced, self.gaad_rounds
            ));
        }
        s
    }
}

enum EngineEvent {
    Logprob(crate::request_opts::TokenLogprob),
    Piece(String),
    Done(GenStats),
    Err(String),
}

pub(super) fn build_kimi_logprob(
    cands: &[(u32, f32)],
    lse: f64,
    probe_logit: Option<f32>,
    chosen_id: u32,
    top_n: usize,
) -> crate::request_opts::TokenLogprob {
    let swapped: Vec<(f32, u32)> = cands.iter().map(|&(id, v)| (v, id)).collect();
    let chosen_logit = cands
        .iter()
        .find(|&&(id, _)| id == chosen_id)
        .map(|&(_, v)| v)
        .or(probe_logit)
        .unwrap_or(f32::NEG_INFINITY);
    crate::request_opts::build_token_logprob_from_lse(chosen_id, chosen_logit, &swapped, lse, top_n)
}

struct InflightPermit;
impl Drop for InflightPermit {
    fn drop(&mut self) {
        INFLIGHT_REQS.fetch_sub(1, Relaxed);
    }
}

fn try_acquire_inflight(cap: usize) -> Option<InflightPermit> {
    let cap_u64 = cap.max(1) as u64;
    loop {
        let cur = INFLIGHT_REQS.load(Relaxed);
        if cur >= cap_u64 {
            REJECTED_429.fetch_add(1, Relaxed);
            return None;
        }
        if INFLIGHT_REQS
            .compare_exchange_weak(cur, cur + 1, Relaxed, Relaxed)
            .is_ok()
        {
            return Some(InflightPermit);
        }
    }
}

struct PendingJob {
    prompt_ids: Vec<u32>,
    img_digest: u64,
    vision: Option<Arc<VisionReq>>,
    sys_prefix_end: Option<usize>,
    frontier_end: Option<usize>,
    cfg: GenConfig,
    arrival: Instant,
    tx: mpsc::UnboundedSender<EngineEvent>,
    _permit: InflightPermit,
}

/// Prepare `(local_positions, bf16_embs)` for any image tokens overlapping prefill chunk
/// `[chunk_start .. chunk_end)`. Lazily GPU-encodes only uncached overlapping images on Rank 0.
pub(super) fn prepare_chunk_vision(
    model: &GpuModel,
    vision: Option<&VisionReq>,
    encoded_imgs: &mut Vec<Option<Arc<Vec<u16>>>>,
    chunk_start: usize,
    chunk_end: usize,
) -> Result<(Vec<i32>, Vec<u16>)> {
    let Some(vr) = vision else {
        return Ok((Vec::new(), Vec::new()));
    };
    if vr.images.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let overlap = vr.overlapping_images(chunk_start, chunk_end);
    if overlap.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let Some(ref tower) = model.vision else {
        anyhow::bail!("kimi31 vision request received but MoonViT tower is not loaded on rank 0");
    };
    if encoded_imgs.len() < vr.images.len() {
        encoded_imgs.resize(vr.images.len(), None);
    }
    let h = model.cfg.hidden_size;
    let mut positions = Vec::new();
    let mut embs = Vec::new();
    for img_idx in overlap {
        if encoded_imgs[img_idx].is_none() {
            let t0 = Instant::now();
            let emb = tower.encode_image_gpu(&model.dev, model.k, &vr.images[img_idx])?;
            let im = &vr.images[img_idx];
            crate::boot_report::notice(&format!(
                "kimi31 moonvit encoded image[{img_idx}] {}x{} -> {}x{} patches ({} tok) in {:.1}ms",
                im.orig_w,
                im.orig_h,
                im.grid_h,
                im.grid_w,
                im.num_tokens,
                t0.elapsed().as_secs_f64() * 1000.0
            ));
            encoded_imgs[img_idx] = Some(emb);
        }
        let emb_all = encoded_imgs[img_idx].as_ref().unwrap();
        let (span_start, span_len) = vr.spans[img_idx];
        let lo = chunk_start.max(span_start);
        let hi = chunk_end.min(span_start + span_len);
        for tok_pos in lo..hi {
            positions.push((tok_pos - chunk_start) as i32);
            let local_img_tok = tok_pos - span_start;
            embs.extend_from_slice(&emb_all[local_img_tok * h..(local_img_tok + 1) * h]);
        }
    }
    Ok((positions, embs))
}

struct Engine {
    model: GpuModel,
    state: SeqState,
    tok: Kimi31Tokenizer,
    prefill_chunk: usize,
    prefix_on: bool,
    prefix_cache: PrefixCache,
    mtp_on: bool,
    suffix_drafter_on: bool,
    copy_rec: Option<crate::copy_record::CopyRecord>,
    dspark_depth_override: Option<usize>,
    dspark_survival_thresh: f32,
    reprobe_cfg: crate::mtp_reprobe::ReProbeCfg,
    alive: Arc<AtomicBool>,
    vmm_pool: Option<crate::kv_vmm::planes::PlanePool>,
}

struct AppState {
    job_tx: mpsc::UnboundedSender<PendingJob>,
    tok_ro: Arc<Kimi31Tokenizer>,
    model_name: String,
    has_vision: bool,
    max_seq_len: usize,
    tp_world: usize,
    max_inflight: usize,
    created: i64,
    default_max_tokens: Option<usize>,
    default_temp: f32,
    default_top_p: f32,
    default_top_k: usize,
    default_thinking: Option<bool>,
    default_thinking_effort: Option<String>,
    default_loop_detect: Option<(usize, usize)>,
    default_thinking_budget: Option<usize>,
    otel: Option<Arc<crate::otel::OtelSink>>,
    alive: Arc<AtomicBool>,
}

fn kimi_think_markers(tok: &Kimi31Tokenizer) -> Option<crate::think_budget::Markers> {
    let start = tok
        .encode_segments(&[
            EncodeSegment::special("<|open|>"),
            EncodeSegment::plain("think"),
            EncodeSegment::special("<|sep|>"),
        ])
        .ok()?;
    let end = tok
        .encode_segments(&[
            EncodeSegment::special("<|close|>"),
            EncodeSegment::plain("think"),
            EncodeSegment::special("<|sep|>"),
        ])
        .ok()?;
    let force_default = tok
        .encode_segments(&[
            EncodeSegment::special("<|close|>"),
            EncodeSegment::plain("think"),
            EncodeSegment::special("<|sep|>"),
            EncodeSegment::special("<|open|>"),
            EncodeSegment::plain("response"),
            EncodeSegment::special("<|sep|>"),
        ])
        .ok()?;
    if start.is_empty() || end.is_empty() || start == end {
        return None;
    }
    let rcfg = crate::think_budget::reasoning_cfg();
    let start_final = match rcfg.start_str.as_deref() {
        Some(s) => {
            let mut v = Vec::new();
            tok.encode_plain(s, &mut v).ok().filter(|_| !v.is_empty()).map(|_| v).unwrap_or(start)
        }
        None => start,
    };
    let force = match rcfg.end_str.as_deref() {
        Some(s) => {
            let mut v = Vec::new();
            if tok.encode_plain(s, &mut v).is_ok() && v.windows(end.len()).any(|w| w == end.as_slice()) {
                v
            } else {
                force_default
            }
        }
        None => force_default,
    };
    Some(
        crate::think_budget::Markers::new(start_final, end, force).with_cognitive_tokens(|s| {
            let mut v = Vec::new();
            tok.encode_plain(s, &mut v).ok().map(|_| v)
        }),
    )
}

fn build_think_budget(
    tok: &Kimi31Tokenizer,
    budget: Option<usize>,
    prompt_ids: &[u32],
) -> Option<crate::think_budget::ThinkBudget> {
    let b = budget?;
    if let Some(mk) = kimi_think_markers(tok) {
        Some(crate::think_budget::ThinkBudget::new(b, mk, prompt_ids))
    } else {
        crate::think_budget::note_unsupported(Some(b), "Kimi-K3.1");
        None
    }
}

impl Engine {
    fn check_alive(&self) -> bool {
        let ok = self.model.tp.as_ref().map_or(true, |tp| tp.workers_alive());
        self.alive.store(ok, Relaxed);
        ok
    }

    fn trim_prefix_for_uma_pressure(&mut self) -> Result<()> {
        if !self.prefix_on || self.prefix_cache.is_empty() {
            return Ok(());
        }
        let deficit = crate::prefix_pool::uma_pressure_deficit_live();
        if deficit == 0 {
            return Ok(());
        }
        let evicted = self.prefix_cache.evict_for_pressure(deficit);
        PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
        if !evicted.is_empty() {
            if let Some(ref mut tp) = self.model.tp {
                tp.broadcast_op(&Op::EvictPrefix { slots: evicted.clone() })?;
            }
            crate::uma_mem::trim(&self.model.dev);
            crate::boot_report::notice(&format!(
                "kimi31 prefix_cache UMA pressure relief: evicted {} slot(s) ({:.1} MiB deficit)",
                evicted.len(),
                deficit as f64 / (1024.0 * 1024.0)
            ));
        }
        Ok(())
    }

    fn run_step(
        &mut self,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    ) -> Result<Vec<(u32, f32)>> {
        self.run_step_vision(tokens, topk_k, penalties, schema_bits, &[], None)
    }

    fn run_log_softmax_stats(&mut self, rows: usize, probe_ids: &[i32]) -> Result<Vec<(f64, Option<f32>)>> {
        if let Some(ref mut tp) = self.model.tp {
            tp.broadcast_op(&Op::LogSoftmaxStats {
                rows,
                probe_ids: probe_ids.to_vec(),
            })?;
        }
        self.model.gather_log_softmax_stats(rows, probe_ids)
    }

    fn run_step_vision(
        &mut self,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
        vis_positions: &[i32],
        vis_embs: Option<&[u16]>,
    ) -> Result<Vec<(u32, f32)>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::ForwardChunk {
                tokens: tokens.to_vec(),
                topk_k,
                penalties: penalties.cloned(),
                schema_bits: schema_bits.clone(),
                vis_positions: vis_positions.to_vec(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
        let vis = (!vis_positions.is_empty()).then_some(VisionChunkSplice {
            positions: vis_positions,
            embs_bf16: vis_embs,
        });
        let res = self.model.forward_chunk_topk_with_vision(&mut self.state, tokens, topk_k, penalties, sm, vis);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_verify_topk(
        &mut self,
        tokens: &[u32],
        topk_k: usize,
        penalties: Option<&crate::sampler::SparsePenalties>,
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::Verify {
                tokens: tokens.to_vec(),
                topk_k,
                penalties: penalties.cloned(),
                schema_bits: schema_bits.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
        let res = self.model.forward_verify_topk_with(&mut self.state, tokens, topk_k, penalties, sm);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_commit_verify(&mut self, kept: usize, total: usize) -> Result<()> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::CommitVerify { kept, total }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let res = self.model.commit_verify(&mut self.state, kept, total);
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    fn run_dspark_propose(
        &mut self,
        anchor: u32,
        sample: Option<sample::DsparkSampleCfg>,
        token_counts: &HashMap<u32, u32>,
    ) -> Result<crate::kimi31::dspark::DsparkProposal> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::DsparkPropose {
                anchor,
                sample: sample.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        let res = self.model.dspark_propose(&mut self.state, anchor, sample.as_ref(), Some(token_counts));
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    /// K10: Fused `CommitVerify` + next `DsparkPropose` in ONE compact binary TCP frame.
    fn run_commit_and_propose(
        &mut self,
        kept: usize,
        total: usize,
        anchor: u32,
        sample: Option<sample::DsparkSampleCfg>,
        token_counts: &HashMap<u32, u32>,
    ) -> Result<crate::kimi31::dspark::DsparkProposal> {
        if let Some(ref mut tp) = self.model.tp {
            if let Err(e) = tp.broadcast_op(&Op::CommitAndPropose {
                kept,
                total,
                anchor,
                sample: sample.clone(),
            }) {
                self.alive.store(false, Relaxed);
                return Err(e);
            }
        }
        if let Err(e) = self.model.commit_verify(&mut self.state, kept, total) {
            self.alive.store(false, Relaxed);
            return Err(e);
        }
        let res = self.model.dspark_propose(&mut self.state, anchor, sample.as_ref(), Some(token_counts));
        if res.is_err() {
            self.alive.store(false, Relaxed);
        }
        res
    }

    /// Generate tokens step-by-step for one job with full post-parity features:
    ///   * Multi-turn KDA + DSA(BF12/BF16) + DSpark `PrefixCache` restore/save
    ///   * Sarathi-Serve adaptive chunked prefill (`kelly_sched::prefill_chunk_size`)
    ///   * Full-vocab GPU sparse penalties (`sampler::build_sparse_penalties` + `k31_apply_penalties_sparse`)
    ///   * XTML-aware JSON-schema FSM logit masking (`KimiSchemaGuard` + `k31_apply_schema_mask`)
    ///   * Shared `think_budget::ThinkBudget`, `StopMatcher`, `loop_detect`
    ///   * Hybrid lossless T>=0 speculation (`CopySpan` + `CopyRecord` + `suffix_draft` + `DSpark`)
    ///     guarded by `mtp_reprobe::ReProbe`.
    fn generate_job(
        &mut self,
        prompt_ids: &[u32],
        img_digest: u64,
        vision: Option<Arc<VisionReq>>,
        sys_prefix_end: Option<usize>,
        frontier_end: Option<usize>,
        mut cfg: GenConfig,
        tx: &mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<GenStats> {
        let t_start = Instant::now();
        let vocab_size = self.model.cfg.vocab_size;
        let digest_at = |len: usize| -> u64 {
            vision.as_deref().map_or(img_digest, |v| v.digest_up_to(len))
        };

        // 0. Under `--kv-pool lazy`, ensure lane 0 has mapped private pages for the prompt before restore/prefill.
        if let Some(pool) = self.vmm_pool.as_ref().filter(|p| p.is_lazy()) {
            let want = (prompt_ids.len() + 64).min(self.state.max_seq_len);
            let st = self.model.k.stream;
            let need_grow = pool.mapped_rows(0) < pool.extent_rows(want);
            let need_cow = pool.needs_privatize(0, 0).unwrap_or(false);
            if need_grow || need_cow {
                let need = pool.net_pages_needed(0, want, 0).unwrap_or(0);
                if need > pool.free_pages() {
                    anyhow::bail!(
                        "kv-vmm: pool too small for kimi31 prompt of {} tokens (need {need} pages, {} free) — raise --kv-pool-gb",
                        prompt_ids.len(),
                        pool.free_pages()
                    );
                }
                if let Some(ref mut tp) = self.model.tp {
                    tp.broadcast_op(&Op::VmmPrepare {
                        lane: 0,
                        keep: 0,
                        want,
                        victims: Vec::new(),
                    })?;
                }
                pool.privatize_past(0, 0, st)?;
                pool.ensure(0, want)?;
            }
        }

        // 1. Multi-turn KDA + DSA + DSpark PrefixCache lookup/restore or clean reset
        let mut prefix_hit = 0usize;
        let mut prefix_hit_pinned = false;
        if self.prefix_on {
            if let Some((slot, pos, pinned)) = self.prefix_cache.lookup_with_pin_prefix_digest(prompt_ids, &digest_at) {
                if let Some(ref mut tp) = self.model.tp {
                    tp.broadcast_op(&Op::RestorePrefix { slot })?;
                }
                if self.prefix_cache.restore_slot(slot, self.model.k, &mut self.state)? {
                    prefix_hit = pos;
                    prefix_hit_pinned = pinned;
                    PREFIX_HITS.fetch_add(1, Relaxed);
                    crate::metrics::record_prompt_tokens_cached(pos as u64);
                    if pinned {
                        PREFIX_PINNED_HITS.fetch_add(1, Relaxed);
                    }
                    PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
                }
            }
        }
        if prefix_hit == 0 {
            if let Some(ref mut tp) = self.model.tp {
                tp.broadcast_op(&Op::Reset)?;
            }
            self.state.reset(self.model.k)?;
        }

        let topk_k = if cfg.logprobs.is_some() {
            cfg.sample.required_rank_topk().max(64)
        } else {
            cfg.sample.required_rank_topk()
        };
        let gpu_pen_active = cfg.sample.has_penalties();
        let cpu_sample_after_gpu = if gpu_pen_active {
            cfg.sample.without_penalties()
        } else {
            cfg.sample.clone()
        };
        let mut counts: HashMap<u32, u32> = HashMap::new();
        let mut rng = Rng::new(cfg.sample.seed);
        let mut schema_guard = cfg.schema.clone().map(|m| KimiSchemaGuard::new(m, cfg.enable_thinking));
        let mut encoded_imgs: Vec<Option<Arc<Vec<u16>>>> = Vec::new();

        // 2. Prefill uncached prompt tail with Sarathi-Serve chunk sizing
        //    + K6 Shared System Prompt Pinning (2612.00909): if a >=64-tok system/tool
        //    preamble is not yet cached, checkpoint & pin it at `sys_end` before prefilling
        //    the user tail so every subsequent request sharing that preamble hits immediately.
        // Overlap CopySpan prompt n-gram indexing behind GPU prefill for long prompts (>= 8K tok).
        let copy_span_bg = if self.mtp_on && self.suffix_drafter_on && prompt_ids.len() >= 8192 && crate::host_pool::concurrency() > 1 {
            Some(CopySpan::spawn_new(
                prompt_ids.to_vec(),
                CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N),
            ))
        } else {
            None
        };
        let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
        let pf_chunk = crate::kelly_sched::prefill_chunk_size(
            chunk_mode,
            self.prefill_chunk,
            (self.prefill_chunk / 2).max(1),
            0,
        )
        .clamp(1, self.prefill_chunk);

        let mut pf_start = prefix_hit;
        if let Some(sys_end) = sys_prefix_end.filter(|&e| self.prefix_on && e >= 64 && e < prompt_ids.len() && prefix_hit < e) {
            let mut cur = prefix_hit;
            for chunk in prompt_ids[prefix_hit..sys_end].chunks(pf_chunk) {
                let (vp, ve) = prepare_chunk_vision(&self.model, vision.as_deref(), &mut encoded_imgs, cur, cur + chunk.len())?;
                let ve_opt = (!vp.is_empty()).then_some(ve.as_slice());
                let _ = self.run_step_vision(chunk, 1, None, None, &vp, ve_opt)?;
                cur += chunk.len();
            }
            let sys_slice = &prompt_ids[..sys_end];
            let sys_dig = digest_at(sys_end);
            let p_cand = self.prefix_cache.best_parent_prefix_digest(sys_slice, &digest_at, self.state.kv_mode);
            let keep_p = p_cand.map(|(ps, _, _)| ps);
            let (row_start, depth) = p_cand.map_or((0usize, 0usize), |(_, r, d)| (r, d));
            if let Some((slot, cascaded)) = self.prefix_cache.pick_slot_keeping(sys_slice, sys_dig, true, keep_p) {
                if !cascaded.is_empty() {
                    if let Some(ref mut tp) = self.model.tp {
                        tp.broadcast_op(&Op::EvictPrefix { slots: cascaded })?;
                    }
                }
                if let Some(ref mut tp) = self.model.tp {
                    tp.broadcast_op(&Op::SavePrefix { slot, row_start, parent_slot: keep_p })?;
                }
                if let Ok(snap) = Snap::capture_from(
                    &self.model.dev,
                    self.model.k,
                    &self.state,
                    sys_slice.to_vec(),
                    sys_dig,
                    row_start,
                    keep_p,
                    depth,
                ) {
                    self.prefix_cache.store_slot_pinned(slot, snap, true);
                    PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
                }
            }
            pf_start = sys_end;
        }
        // K16 FrontierReplay (2611.26020): checkpoint at the structural XTML `<|close|>message`
        // boundary right before the final user turn whenever >= 256 new tokens precede it, so
        // editing/retrying/branching the final turn hits warm cache (<0.25s TTFT) instead of cold prefill.
        if let Some(f_end) = frontier_end.filter(|&e| {
            self.prefix_on
                && e >= pf_start + 256
                && e <= prompt_ids.len().saturating_sub(4)
        }) {
            let mut cur = pf_start;
            for chunk in prompt_ids[pf_start..f_end].chunks(pf_chunk) {
                let (vp, ve) = prepare_chunk_vision(&self.model, vision.as_deref(), &mut encoded_imgs, cur, cur + chunk.len())?;
                let ve_opt = (!vp.is_empty()).then_some(ve.as_slice());
                let _ = self.run_step_vision(chunk, 1, None, None, &vp, ve_opt)?;
                cur += chunk.len();
            }
            let f_slice = &prompt_ids[..f_end];
            let f_dig = digest_at(f_end);
            let p_cand = self.prefix_cache.best_parent_prefix_digest(f_slice, &digest_at, self.state.kv_mode);
            let keep_p = p_cand.map(|(ps, _, _)| ps);
            let (row_start, depth) = p_cand.map_or((0usize, 0usize), |(_, r, d)| (r, d));
            if let Some((slot, cascaded)) = self.prefix_cache.pick_slot_keeping(f_slice, f_dig, false, keep_p) {
                if !cascaded.is_empty() {
                    if let Some(ref mut tp) = self.model.tp {
                        tp.broadcast_op(&Op::EvictPrefix { slots: cascaded })?;
                    }
                }
                if let Some(ref mut tp) = self.model.tp {
                    tp.broadcast_op(&Op::SavePrefix { slot, row_start, parent_slot: keep_p })?;
                }
                if let Ok(snap) = Snap::capture_from(
                    &self.model.dev,
                    self.model.k,
                    &self.state,
                    f_slice.to_vec(),
                    f_dig,
                    row_start,
                    keep_p,
                    depth,
                ) {
                    self.prefix_cache.store_slot(slot, snap);
                    PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
                }
            }
            pf_start = f_end;
        }

        let tail = &prompt_ids[pf_start..];
        let mut cands = Vec::new();
        let mut gen_toks: Vec<u32> = Vec::new();
        let mut cur = pf_start;
        for (ci, chunk) in tail.chunks(pf_chunk).enumerate() {
            let is_last = (ci + 1) * pf_chunk >= tail.len();
            let k = if is_last { topk_k } else { 1 };
            let sm_pack = if is_last {
                schema_guard
                    .as_ref()
                    .and_then(|g| g.allowed_bitset())
                    .and_then(|bits| crate::json_schema::pack_row_bitsets(&[Some(bits)], vocab_size))
            } else {
                None
            };
            let (vp, ve) = prepare_chunk_vision(&self.model, vision.as_deref(), &mut encoded_imgs, cur, cur + chunk.len())?;
            let ve_opt = (!vp.is_empty()).then_some(ve.as_slice());
            cands = self.run_step_vision(chunk, k, None, sm_pack, &vp, ve_opt)?;
            cur += chunk.len();
        }
        let p_cand = if self.prefix_on && prompt_ids.len() >= 64 && prefix_hit < prompt_ids.len() {
            self.prefix_cache
                .best_parent_prefix_digest(prompt_ids, &digest_at, self.state.kv_mode)
        } else {
            None
        };
        // Release decoded image patches / temp references immediately after prefill finishes
        encoded_imgs.clear();
        drop(vision);

        // Save prompt checkpoint into multi-turn PrefixCache (PFXPOOL2 delta + PFXPOOL3 cost-weighted retention)
        if self.prefix_on && prompt_ids.len() >= 64 && prefix_hit < prompt_ids.len() {
            let keep_p = p_cand.map(|(ps, _, _)| ps);
            let (row_start, depth) = p_cand.map_or((0usize, 0usize), |(_, r, d)| (r, d));
            if let Some((slot, cascaded)) = self.prefix_cache.pick_slot_keeping(prompt_ids, img_digest, false, keep_p) {
                if !cascaded.is_empty() {
                    if let Some(ref mut tp) = self.model.tp {
                        tp.broadcast_op(&Op::EvictPrefix { slots: cascaded })?;
                    }
                }
                if let Some(ref mut tp) = self.model.tp {
                    tp.broadcast_op(&Op::SavePrefix { slot, row_start, parent_slot: keep_p })?;
                }
                if let Ok(snap) = Snap::capture_from(
                    &self.model.dev,
                    self.model.k,
                    &self.state,
                    prompt_ids.to_vec(),
                    img_digest,
                    row_start,
                    keep_p,
                    depth,
                ) {
                    self.prefix_cache.store_slot(slot, snap);
                    PREFIX_PINNED_SLOTS.store(self.prefix_cache.pinned_count() as u64, Relaxed);
                }
            }
        }

        let prefill_s = t_start.elapsed().as_secs_f64();
        let ttft_s = prefill_s;
        let prefilled_toks = prompt_ids.len().saturating_sub(prefix_hit);
        if prefill_s > 1e-6 && prefilled_toks > 0 {
            LAST_PREFILL_TPS_X100.store(((prefilled_toks as f64 / prefill_s) * 100.0) as u64, Relaxed);
        }

        // 3. Decode loop with CopySpan + CopyRecord + SuffixDraft + DSpark + ReProbe + ThinkBudget + SchemaGuard
        let t_dec = Instant::now();
        let mut loop_det = cfg
            .loop_detect
            .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
        let mut stop_matcher = StopMatcher::new(cfg.stop_seqs.clone());
        let mut copy_span = if let Some(bg) = copy_span_bg {
            Some(bg.join())
        } else if self.mtp_on && self.suffix_drafter_on {
            Some(CopySpan::new(
                prompt_ids,
                CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N),
            ))
        } else {
            None
        };
        let mut skeleton_sam = if self.mtp_on && self.suffix_drafter_on {
            let mut sam = crate::kimi31::dspark::SkeletonSam::new(8192, self.model.cfg.vocab_size);
            sam.append_batch(prompt_ids);
            Some(sam)
        } else {
            None
        };
        let mut reprobe = crate::mtp_reprobe::ReProbe::new(&self.reprobe_cfg);
        let mut ema_plain_ms = 0.0f64;
        let mut ema_plain_n = 0usize;
        let mut ema_spec_ms = 0.0f64;
        let mut ema_spec_tok = 0.0f64;
        let mut ema_spec_n = 0usize;

        let raw_first = sample_from_candidates(&cands, &cpu_sample_after_gpu, &HashMap::new(), &mut rng);
        let mut next_tok = crate::think_budget::filter_tok(&mut cfg.think_budget, raw_first);
        let mut next_lp: Option<crate::request_opts::TokenLogprob> = if let Some(top_n) = cfg.logprobs {
            let st = self.run_log_softmax_stats(1, &[next_tok as i32])?;
            Some(build_kimi_logprob(&cands, st[0].0, st[0].1, next_tok, top_n as usize))
        } else {
            None
        };
        let mut generated = 0usize;
        let mut end = StopEnd::Length;
        let mut copy_rounds = 0usize;
        let mut copy_drafted = 0usize;
        let mut copy_accepted = 0usize;
        let mut spec_rounds = 0usize;
        let mut spec_drafted = 0usize;
        let mut spec_accepted = 0usize;
        let mut dspark_rounds = 0usize;
        let mut dspark_drafted = 0usize;
        let mut dspark_accepted = 0usize;
        let mut gaad_rounds = 0usize;
        let mut gaad_forced = 0usize;
        let mut gaad_drafted = 0usize;
        let mut gaad_accepted = 0usize;
        let mut draft_cap: usize = 6;
        let mut curve_k = crate::kimi31::dspark::CurveK::new();

        let mut ctx_tokens = Vec::with_capacity(prompt_ids.len() + cfg.max_tokens.min(4096));
        ctx_tokens.extend_from_slice(prompt_ids);

        let max_room = self.state.max_seq_len.saturating_sub(self.state.seq_len + 1);
        let limit = cfg.max_tokens.min(max_room);

        #[derive(Clone, Copy)]
        enum DraftKind {
            Dspark,
            CopySpan,
            Suffix,
            Gaad,
        }

        // K10: Deferred verify commit — merged into the next `Op::CommitAndPropose` when DSpark drafts next!
        let mut pending_commit: Option<(usize, usize)> = None;

        while generated < limit {
            crate::metrics::kv_publish(std::iter::once((self.state.seq_len, 0)));
            if let Some(pool) = self.vmm_pool.as_ref().filter(|p| p.is_lazy()) {
                let cur_pos = self.state.seq_len;
                let want = (cur_pos + 64).min(self.state.max_seq_len);
                let need_grow = pool.mapped_rows(0) < pool.extent_rows(want);
                let need_cow = pool.needs_privatize(0, cur_pos).unwrap_or(false);
                if need_grow || need_cow {
                    let need = pool.net_pages_needed(0, want, cur_pos).unwrap_or(0);
                    if need > pool.free_pages() {
                        crate::kv_vmm::LENGTH_ENDS.fetch_add(1, Relaxed);
                        end = StopEnd::Length;
                        break;
                    }
                    let st = self.model.k.stream;
                    if let Some(ref mut tp) = self.model.tp {
                        tp.broadcast_op(&Op::VmmPrepare {
                            lane: 0,
                            keep: cur_pos,
                            want,
                            victims: Vec::new(),
                        })?;
                    }
                    pool.privatize_past(0, cur_pos, st)?;
                    pool.ensure(0, want)?;
                }
            }
            if self.tok.is_stop(next_tok)
                && crate::request_opts::eos_stop_allowed(generated, cfg.min_tokens, cfg.ignore_eos)
            {
                end = StopEnd::Eos;
                break;
            }
            if let Some(lp) = next_lp.take() {
                if tx.send(EngineEvent::Logprob(lp)).is_err() {
                    end = StopEnd::Eos;
                    break;
                }
            }
            let piece = self.tok.decode(&[next_tok], false).unwrap_or_default();
            ctx_tokens.push(next_tok);
            gen_toks.push(next_tok);
            generated += 1;
            if gpu_pen_active {
                *counts.entry(next_tok).or_insert(0) += 1;
            }

            let schema_step = schema_guard.as_mut().map(|g| g.step(next_tok, &piece));
            let emit_piece = stop_matcher.push(&piece);
            if !emit_piece.is_empty() && tx.send(EngineEvent::Piece(emit_piece)).is_err() {
                end = StopEnd::Eos;
                break;
            }
            if stop_matcher.stopped {
                end = StopEnd::StopSeq;
                break;
            }
            if matches!(schema_step, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                end = StopEnd::Eos;
                break;
            }
            if let Some(ld) = loop_det.as_mut() {
                if ld.feed(next_tok) {
                    let period = ld.fundamental_period().or_else(|| ld.period()).unwrap_or(0);
                    crate::boot_report::warn(&format!(
                        "kimi31 loop_detected: stopped after {} tokens (period={period})",
                        ld.total()
                    ));
                    LOOP_STOPS.fetch_add(1, Relaxed);
                    end = StopEnd::LoopDetected;
                    break;
                }
            }
            if generated >= limit {
                end = StopEnd::Length;
                break;
            }
            let eff_seq_len = self.state.seq_len - pending_commit.map_or(0, |(k, t)| t - k);
            if eff_seq_len + 1 >= self.state.max_seq_len {
                end = StopEnd::Length;
                break;
            }

            // Speculation gating:
            //   * K7 GaaD (2611.28349): when JSON-schema FSM is armed, runs hybrid
            //     [forced-grammar + lossless schema-filtered DSpark] verification via lockstep
            //     `Op::Verify { schema_bits }` instead of shutting down speculation!
            //   * K8 CurveK (2612.05252) + cost-aware CopySpan arbitrator (2612.00644):
            //     calibrates per-slot empirical acceptance (observed slots only) and arbitrates
            //     zero-cost CopySpan vs DSpark on expected tok/ms.
            let schema_armed = schema_guard.as_ref().is_some_and(|g| g.is_armed());
            let spec_allowed = self.mtp_on
                && cfg.logprobs.is_none()
                && (schema_armed || reprobe.phase != crate::mtp_reprobe::Phase::Off);

            let rem_gen = limit.saturating_sub(generated);
            let rem_seq = self.state.max_seq_len.saturating_sub(eff_seq_len + 1);
            let max_rem_raw = (crate::kimi31::model::state::MAX_VERIFY - 1)
                .min(rem_gen)
                .min(rem_seq.saturating_sub(1));
            let max_rem = crate::think_budget::clamp_drafts(max_rem_raw, cfg.think_budget.as_ref());

            let mut draft_kind = DraftKind::Suffix;
            let mut copy_prop: Option<crate::copy_span::Proposal> = None;
            let mut draft_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::new();
            let mut verify_row_bitsets: Vec<Option<Arc<Vec<u32>>>> = Vec::new();
            let mut dspark_draft_ms = 0.0f64;
            let mut dspark_offered_probs: Vec<f32> = Vec::new();
            let mut gaad_forced_in_round = 0usize;

            let drafts: Vec<u32> = if spec_allowed && schema_armed && max_rem >= 1 {
                // K7: Hybrid [GaaD Forced Grammar + Lossless Schema-Filtered DSpark]
                let mut spec_guard = schema_guard.as_ref().unwrap().clone();
                let mut out_toks: Vec<u32> = Vec::new();
                let mut out_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::new();
                let mut row_bits: Vec<Option<Arc<Vec<u32>>>> = Vec::new();
                let mut schema_done = false;

                // 1. Collect leading forced grammar tokens (|V_valid| == 1 -> p_masked == 1.0 for all T >= 0)
                while out_toks.len() < max_rem {
                    if let Some(ftok) = spec_guard.forced_token() {
                        row_bits.push(spec_guard.allowed_bitset());
                        out_toks.push(ftok);
                        out_dists.push(None);
                        gaad_forced_in_round += 1;
                        if matches!(spec_guard.step(ftok, ""), SchemaStep::Complete | SchemaStep::Invalid) {
                            schema_done = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }

                // 2. If < 4 forced tokens and DSpark is available, extend with lossless schema-filtered DSpark
                if !schema_done && out_toks.len() < 4 && out_toks.len() < max_rem && self.model.dspark.is_some() {
                    let dspark_sample = if !cfg.sample.is_pure_greedy() {
                        Some(sample::DsparkSampleCfg {
                            temperature: cfg.sample.temperature,
                            top_p: cfg.sample.top_p,
                            top_k: cfg.sample.top_k,
                            min_p: cfg.sample.min_p,
                            repetition_penalty: cfg.sample.repetition_penalty,
                            frequency_penalty: cfg.sample.frequency_penalty,
                            presence_penalty: cfg.sample.presence_penalty,
                            seed: rng.next_u64(),
                        })
                    } else {
                        None
                    };
                    let dprop = if let Some((pk, pt)) = pending_commit.take() {
                        self.run_commit_and_propose(pk, pt, next_tok, dspark_sample, &counts)?
                    } else {
                        self.run_dspark_propose(next_tok, dspark_sample, &counts)?
                    };
                    let f = out_toks.len();
                    let chain_ok = (0..f).all(|i| dprop.tokens.get(i).copied() == Some(out_toks[i]));
                    if chain_ok {
                        let d_lim = dprop.tokens.len().min(max_rem);
                        let mut dspark_broken = false;
                        for j in f..d_lim {
                            if let Some(ftok) = spec_guard.forced_token() {
                                row_bits.push(spec_guard.allowed_bitset());
                                out_toks.push(ftok);
                                out_dists.push(None);
                                gaad_forced_in_round += 1;
                                if dprop.tokens[j] != ftok {
                                    dspark_broken = true;
                                }
                                if matches!(spec_guard.step(ftok, ""), SchemaStep::Complete | SchemaStep::Invalid) {
                                    schema_done = true;
                                    break;
                                }
                                continue;
                            }
                            if dspark_broken {
                                break;
                            }
                            if !dprop.draft_dists.is_empty() {
                                let raw_q = &dprop.draft_dists[j];
                                let mut q_filt: Vec<(u32, f32)> = raw_q
                                    .iter()
                                    .copied()
                                    .filter(|&(tok, _)| spec_guard.is_token_allowed(tok))
                                    .collect();
                                let z: f32 = q_filt.iter().map(|x| x.1).sum();
                                if z <= 1e-12 || !z.is_finite() {
                                    break;
                                }
                                for x in q_filt.iter_mut() {
                                    x.1 /= z;
                                }
                                let orig = dprop.tokens[j];
                                let d_tok = if spec_guard.is_token_allowed(orig)
                                    && q_filt.iter().any(|&(id, _)| id == orig)
                                {
                                    orig
                                } else {
                                    dspark_broken = true;
                                    sample::sample_from_dist(&q_filt, &mut rng)
                                };
                                row_bits.push(spec_guard.allowed_bitset());
                                out_toks.push(d_tok);
                                out_dists.push(Some(q_filt));
                                if matches!(spec_guard.step(d_tok, ""), SchemaStep::Complete | SchemaStep::Invalid) {
                                    schema_done = true;
                                    break;
                                }
                            } else {
                                let orig = dprop.tokens[j];
                                if !spec_guard.is_token_allowed(orig) {
                                    break;
                                }
                                row_bits.push(spec_guard.allowed_bitset());
                                out_toks.push(orig);
                                out_dists.push(None);
                                if matches!(spec_guard.step(orig, ""), SchemaStep::Complete | SchemaStep::Invalid) {
                                    schema_done = true;
                                    break;
                                }
                            }
                        }
                        // Drain any trailing consecutive forced tokens after DSpark ends
                        while !schema_done && out_toks.len() < max_rem {
                            if let Some(ftok) = spec_guard.forced_token() {
                                row_bits.push(spec_guard.allowed_bitset());
                                out_toks.push(ftok);
                                out_dists.push(None);
                                gaad_forced_in_round += 1;
                                if matches!(spec_guard.step(ftok, ""), SchemaStep::Complete | SchemaStep::Invalid) {
                                    schema_done = true;
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }

                if !out_toks.is_empty() {
                    // Bonus row mask (row `out_toks.len()`, used if all drafts accept and schema isn't complete)
                    row_bits.push(if schema_done { None } else { spec_guard.allowed_bitset() });
                    draft_kind = DraftKind::Gaad;
                    draft_dists = out_dists;
                    verify_row_bitsets = row_bits;
                }
                out_toks
            } else if spec_allowed && max_rem >= 1 {
                // Tier 1: adaptive CopySpan (cursor-following + CopyRecord) arbitrated by K8 CurveK
                let cs_prop = if let Some(ref mut cs) = copy_span {
                    cs.propose_with(draft_cap.min(max_rem), self.copy_rec.as_mut())
                } else {
                    None
                };
                if let Some(prop) = cs_prop {
                    if self.model.dspark.is_none() || curve_k.prefer_copy_span(&prop) {
                        draft_kind = DraftKind::CopySpan;
                        let toks = prop.tokens.clone();
                        copy_prop = Some(prop);
                        toks
                    } else {
                        // DSpark expected tok/ms beats this CopySpan match
                        let dspark_sample = if !cfg.sample.is_pure_greedy() {
                            Some(sample::DsparkSampleCfg {
                                temperature: cfg.sample.temperature,
                                top_p: cfg.sample.top_p,
                                top_k: cfg.sample.top_k,
                                min_p: cfg.sample.min_p,
                                repetition_penalty: cfg.sample.repetition_penalty,
                                frequency_penalty: cfg.sample.frequency_penalty,
                                presence_penalty: cfg.sample.presence_penalty,
                                seed: rng.next_u64(),
                            })
                        } else {
                            None
                        };
                        let t_ds = Instant::now();
                        let dprop = if let Some((pk, pt)) = pending_commit.take() {
                            self.run_commit_and_propose(pk, pt, next_tok, dspark_sample, &counts)?
                        } else {
                            self.run_dspark_propose(next_tok, dspark_sample, &counts)?
                        };
                        dspark_draft_ms = t_ds.elapsed().as_secs_f64() * 1e3;
                        let max_k = self
                            .dspark_depth_override
                            .unwrap_or(dprop.tokens.len())
                            .min(dprop.tokens.len())
                            .min(max_rem);
                        let k = if self.dspark_depth_override.is_some() {
                            max_k
                        } else {
                            curve_k.choose_dspark_k(&dprop.probs, max_k, self.dspark_survival_thresh)
                        };
                        if k > 0 {
                            draft_kind = DraftKind::Dspark;
                            dspark_offered_probs = dprop.probs[..k].to_vec();
                            if !dprop.draft_dists.is_empty() {
                                draft_dists = dprop.draft_dists.into_iter().take(k).map(Some).collect();
                            }
                            dprop.tokens[..k].to_vec()
                        } else {
                            draft_kind = DraftKind::CopySpan;
                            let toks = prop.tokens.clone();
                            copy_prop = Some(prop);
                            toks
                        }
                    }
                } else if let Some(hit) = skeleton_sam
                    .as_ref()
                    .and_then(|s| s.query(&ctx_tokens))
                    .filter(|h| {
                        let min_len = if self.model.dspark.is_some() { 4 } else { 2 };
                        h.tokens.len() >= min_len && (self.model.dspark.is_none() || h.prob >= 0.70)
                    })
                {
                    // W6: Identifier-agnostic Baker-parameterized Skeleton SAM hit (lossless T >= 0!)
                    let take = hit.tokens.len().min(draft_cap).min(max_rem);
                    draft_kind = DraftKind::Suffix;
                    hit.tokens[..take].to_vec()
                } else if self.model.dspark.is_some() {
                    let dspark_sample = if !cfg.sample.is_pure_greedy() {
                        Some(sample::DsparkSampleCfg {
                            temperature: cfg.sample.temperature,
                            top_p: cfg.sample.top_p,
                            top_k: cfg.sample.top_k,
                            min_p: cfg.sample.min_p,
                            repetition_penalty: cfg.sample.repetition_penalty,
                            frequency_penalty: cfg.sample.frequency_penalty,
                            presence_penalty: cfg.sample.presence_penalty,
                            seed: rng.next_u64(),
                        })
                    } else {
                        None
                    };
                    let t_ds = Instant::now();
                    let dprop = if let Some((pk, pt)) = pending_commit.take() {
                        self.run_commit_and_propose(pk, pt, next_tok, dspark_sample, &counts)?
                    } else {
                        self.run_dspark_propose(next_tok, dspark_sample, &counts)?
                    };
                    dspark_draft_ms = t_ds.elapsed().as_secs_f64() * 1e3;
                    let max_k = self
                        .dspark_depth_override
                        .unwrap_or(dprop.tokens.len())
                        .min(dprop.tokens.len())
                        .min(max_rem);
                    let k = if self.dspark_depth_override.is_some() {
                        max_k
                    } else {
                        curve_k.choose_dspark_k(&dprop.probs, max_k, self.dspark_survival_thresh)
                    };
                    if k > 0 {
                        draft_kind = DraftKind::Dspark;
                        dspark_offered_probs = dprop.probs[..k].to_vec();
                        if !dprop.draft_dists.is_empty() {
                            draft_dists = dprop.draft_dists.into_iter().take(k).map(Some).collect();
                        }
                        dprop.tokens[..k].to_vec()
                    } else if self.suffix_drafter_on && ctx_tokens.len() >= crate::suffix_draft::DEFAULT_MIN_CTX_N {
                        let qs = ctx_tokens.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
                        draft_kind = DraftKind::Suffix;
                        crate::suffix_draft::extend_from_ctx(
                            &ctx_tokens,
                            &ctx_tokens[qs..],
                            crate::suffix_draft::DEFAULT_MIN_CTX_N,
                            draft_cap.min(max_rem),
                        )
                    } else {
                        Vec::new()
                    }
                } else if self.suffix_drafter_on && ctx_tokens.len() >= crate::suffix_draft::DEFAULT_MIN_CTX_N {
                    let qs = ctx_tokens.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
                    draft_kind = DraftKind::Suffix;
                    crate::suffix_draft::extend_from_ctx(
                        &ctx_tokens,
                        &ctx_tokens[qs..],
                        crate::suffix_draft::DEFAULT_MIN_CTX_N,
                        draft_cap.min(max_rem),
                    )
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            if !drafts.is_empty() {
                if let Some((pk, pt)) = pending_commit.take() {
                    self.run_commit_verify(pk, pt)?;
                }
                let t_round = Instant::now();
                let m = 1 + drafts.len();
                let mut verify_tokens = Vec::with_capacity(m);
                verify_tokens.push(next_tok);
                verify_tokens.extend_from_slice(&drafts);

                // Full-vocab incremental GPU penalties across all M verify rows!
                let pen_sp = if gpu_pen_active {
                    crate::sampler::build_sparse_penalties(&[(
                        &gen_toks,
                        &verify_tokens,
                        cfg.sample.repetition_penalty,
                        cfg.sample.frequency_penalty,
                        cfg.sample.presence_penalty,
                    )])
                } else {
                    None
                };
                let sm_pack = if !verify_row_bitsets.is_empty() {
                    crate::json_schema::pack_row_bitsets(&verify_row_bitsets, vocab_size)
                } else {
                    None
                };
                let used_schema_mask = sm_pack.is_some();
                let verify_cands = self.run_verify_topk(&verify_tokens, topk_k, pen_sp.as_ref(), sm_pack)?;
                let mut accepted = 0usize;
                let mut emitted_batch: Vec<u32> = Vec::with_capacity(drafts.len());
                let mut early_stop: Option<StopEnd> = None;
                let mut next_from_verify: Option<u32> = None;

                for j in 0..drafts.len() {
                    let target_dist = sample::candidate_distribution(&verify_cands[j], &cpu_sample_after_gpu, &HashMap::new());
                    let q_dist = draft_dists.get(j).and_then(|o| o.as_deref());
                    match sample::verify_rejection_step(&target_dist, drafts[j], q_dist, &mut rng) {
                        Err(replacement) => {
                            next_from_verify = Some(crate::think_budget::filter_tok(&mut cfg.think_budget, replacement));
                            break;
                        }
                        Ok(d_raw) => {
                            let d_tok = crate::think_budget::filter_tok(&mut cfg.think_budget, d_raw);
                            if d_tok != d_raw {
                                // ThinkBudget forced a close token — commit prefix before it and emit forced token next!
                                next_from_verify = Some(d_tok);
                                break;
                            }
                            if self.tok.is_stop(d_tok)
                                && crate::request_opts::eos_stop_allowed(generated, cfg.min_tokens, cfg.ignore_eos)
                            {
                                next_from_verify = Some(d_tok);
                                break;
                            }
                            accepted = j + 1;
                            emitted_batch.push(d_tok);
                            ctx_tokens.push(d_tok);
                            gen_toks.push(d_tok);
                            generated += 1;
                            if gpu_pen_active {
                                *counts.entry(d_tok).or_insert(0) += 1;
                            }
                            let d_piece = self.tok.decode(&[d_tok], false).unwrap_or_default();
                            let sstep = schema_guard.as_mut().map(|g| g.step(d_tok, &d_piece));
                            let out_p = stop_matcher.push(&d_piece);
                            if !out_p.is_empty() && tx.send(EngineEvent::Piece(out_p)).is_err() {
                                early_stop = Some(StopEnd::Eos);
                                break;
                            }
                            if stop_matcher.stopped {
                                early_stop = Some(StopEnd::StopSeq);
                                break;
                            }
                            if matches!(sstep, Some(SchemaStep::Complete | SchemaStep::Invalid)) {
                                early_stop = Some(StopEnd::Eos);
                                break;
                            }
                            if let Some(ld) = loop_det.as_mut() {
                                if ld.feed(d_tok) {
                                    let period = ld.fundamental_period().or_else(|| ld.period()).unwrap_or(0);
                                    crate::boot_report::warn(&format!(
                                        "kimi31 loop_detected: stopped after {} tokens (period={period})",
                                        ld.total()
                                    ));
                                    LOOP_STOPS.fetch_add(1, Relaxed);
                                    early_stop = Some(StopEnd::LoopDetected);
                                    break;
                                }
                            }
                            if generated >= limit {
                                early_stop = Some(StopEnd::Length);
                                break;
                            }
                            // If schema just armed mid-verify (from an unmasked thinking batch),
                            // stop consuming further unconstrained drafts!
                            if !used_schema_mask && schema_guard.as_ref().is_some_and(|g| g.is_armed()) {
                                break;
                            }
                        }
                    }
                }

                // K10: Defer commit into the next `Op::CommitAndPropose` (flushed automatically if
                // next step isn't DSpark or if generation ends!).
                let kept = accepted + 1;
                let eff_after_commit = self.state.seq_len - (m - kept);
                pending_commit = Some((kept, m));
                let verify_ms = t_round.elapsed().as_secs_f64() * 1e3;
                let round_ms = verify_ms + dspark_draft_ms;
                let emitted_toks = kept as f64;
                if !matches!(draft_kind, DraftKind::Gaad) {
                    crate::mtp_reprobe::blend_cost_ema(
                        &mut ema_spec_ms,
                        &mut ema_spec_tok,
                        &mut ema_spec_n,
                        round_ms,
                        emitted_toks,
                        false,
                        self.reprobe_cfg.probe_window,
                        self.reprobe_cfg.ema_w,
                    );
                    let cost_per_tok = if ema_spec_tok > 0.0 {
                        ema_spec_ms / ema_spec_tok
                    } else {
                        round_ms / emitted_toks.max(1.0)
                    };
                    match reprobe.observe_round(cost_per_tok, ema_plain_ms, &self.reprobe_cfg) {
                        crate::mtp_reprobe::RoundVerdict::Off => {
                            reprobe.went_off(eff_after_commit, false, &self.reprobe_cfg);
                        }
                        crate::mtp_reprobe::RoundVerdict::ProbeFailed => {
                            reprobe.went_off(eff_after_commit, true, &self.reprobe_cfg);
                        }
                        crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => {
                            reprobe.probe_ok(&self.reprobe_cfg);
                        }
                        crate::mtp_reprobe::RoundVerdict::Continue
                        | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
                    }
                }

                // Update CopySpan & SkeletonSam state, CurveK calibrator, and metrics
                if let Some(ref mut sam) = skeleton_sam {
                    sam.append_batch(&emitted_batch);
                }
                if let Some(ref mut cs) = copy_span {
                    match draft_kind {
                        DraftKind::CopySpan => cs.commit(copy_prop.as_ref(), accepted, &emitted_batch),
                        DraftKind::Dspark | DraftKind::Gaad => {
                            cs.note_neural_round(kept);
                            cs.commit(None, 0, &emitted_batch);
                        }
                        DraftKind::Suffix => cs.commit(None, 0, &emitted_batch),
                    }
                }
                match draft_kind {
                    DraftKind::Dspark => {
                        curve_k.observe_dspark(
                            &dspark_offered_probs,
                            drafts.len(),
                            accepted,
                            dspark_draft_ms,
                            verify_ms,
                        );
                        dspark_rounds += 1;
                        dspark_drafted += drafts.len();
                        dspark_accepted += accepted;
                        DSPARK_ROUNDS.fetch_add(1, Relaxed);
                        DSPARK_DRAFTED.fetch_add(drafts.len() as u64, Relaxed);
                        DSPARK_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                    }
                    DraftKind::CopySpan => {
                        curve_k.observe_copy(drafts.len(), accepted, verify_ms);
                        copy_rounds += 1;
                        copy_drafted += drafts.len();
                        copy_accepted += accepted;
                        COPYSPAN_ROUNDS.fetch_add(1, Relaxed);
                        COPYSPAN_DRAFTED.fetch_add(drafts.len() as u64, Relaxed);
                        COPYSPAN_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                    }
                    DraftKind::Suffix => {
                        spec_rounds += 1;
                        spec_drafted += drafts.len();
                        spec_accepted += accepted;
                        SUFFIX_ROUNDS.fetch_add(1, Relaxed);
                        SUFFIX_DRAFTED.fetch_add(drafts.len() as u64, Relaxed);
                        SUFFIX_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                    }
                    DraftKind::Gaad => {
                        gaad_rounds += 1;
                        gaad_forced += gaad_forced_in_round;
                        gaad_drafted += drafts.len();
                        gaad_accepted += accepted;
                        GAAD_ROUNDS.fetch_add(1, Relaxed);
                        GAAD_FORCED.fetch_add(gaad_forced_in_round as u64, Relaxed);
                        GAAD_DRAFTED.fetch_add(drafts.len() as u64, Relaxed);
                        GAAD_ACCEPTED.fetch_add(accepted as u64, Relaxed);
                    }
                }
                if !matches!(draft_kind, DraftKind::Dspark | DraftKind::Gaad) {
                    if accepted == drafts.len() {
                        draft_cap = match draft_cap {
                            0..=4 => 6,
                            5..=6 => 12,
                            _ => 15,
                        };
                    } else if accepted * 2 < drafts.len() {
                        draft_cap = 4;
                    } else if draft_cap > 6 {
                        draft_cap = 6;
                    }
                }

                if let Some(se) = early_stop {
                    end = se;
                    break;
                }
                next_tok = match next_from_verify {
                    Some(t) => t,
                    None => {
                        let bonus_row = &verify_cands[accepted];
                        let raw = if !used_schema_mask
                            && schema_guard.as_ref().is_some_and(|g| g.is_armed())
                        {
                            let g = schema_guard.as_ref().unwrap();
                            let filt: Vec<(u32, f32)> = bonus_row
                                .iter()
                                .copied()
                                .filter(|&(id, _)| g.is_token_allowed(id))
                                .collect();
                            if !filt.is_empty() {
                                sample_from_candidates(&filt, &cpu_sample_after_gpu, &HashMap::new(), &mut rng)
                            } else if let Some(ft) = g.forced_token() {
                                ft
                            } else {
                                sample_from_candidates(bonus_row, &cpu_sample_after_gpu, &HashMap::new(), &mut rng)
                            }
                        } else {
                            sample_from_candidates(bonus_row, &cpu_sample_after_gpu, &HashMap::new(), &mut rng)
                        };
                        crate::think_budget::filter_tok(&mut cfg.think_budget, raw)
                    }
                };
            } else {
                if let Some((pk, pt)) = pending_commit.take() {
                    self.run_commit_verify(pk, pt)?;
                }
                // Plain 1-token CUDA-graphed decode step (also handles GPU sparse penalties + JSON schema mask!)
                let t_plain = Instant::now();
                let pen_sp = if gpu_pen_active {
                    let cur = [next_tok];
                    crate::sampler::build_sparse_penalties(&[(
                        &gen_toks,
                        &cur,
                        cfg.sample.repetition_penalty,
                        cfg.sample.frequency_penalty,
                        cfg.sample.presence_penalty,
                    )])
                } else {
                    None
                };
                let sm_pack = schema_guard
                    .as_ref()
                    .and_then(|g| g.allowed_bitset())
                    .and_then(|bits| crate::json_schema::pack_row_bitsets(&[Some(bits)], vocab_size));
                cands = self.run_step(&[next_tok], topk_k, pen_sp.as_ref(), sm_pack)?;
                let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
                if ema_plain_n == 0 {
                    ema_plain_ms = plain_ms;
                } else {
                    let a = self.reprobe_cfg.ema_w;
                    ema_plain_ms = a * plain_ms + (1.0 - a) * ema_plain_ms;
                }
                ema_plain_n += 1;
                if reprobe.phase == crate::mtp_reprobe::Phase::Off {
                    if let crate::mtp_reprobe::PlainVerdict::ProbeDue =
                        reprobe.observe_plain(plain_ms, &self.reprobe_cfg)
                    {
                        reprobe.armed_for_probe();
                    }
                }
                if let Some(ref mut cs) = copy_span {
                    cs.commit_follow(&[next_tok]);
                }
                if let Some(ref mut sam) = skeleton_sam {
                    sam.append(next_tok);
                }
                let raw = sample_from_candidates(&cands, &cpu_sample_after_gpu, &HashMap::new(), &mut rng);
                next_tok = crate::think_budget::filter_tok(&mut cfg.think_budget, raw);
                if let Some(top_n) = cfg.logprobs {
                    let st = self.run_log_softmax_stats(1, &[next_tok as i32])?;
                    next_lp = Some(build_kimi_logprob(&cands, st[0].0, st[0].1, next_tok, top_n as usize));
                }
            }
        }

        // Flush any deferred speculative commit so KV/KDA/DSpark states stay exact on all ranks!
        if let Some((pk, pt)) = pending_commit.take() {
            self.run_commit_verify(pk, pt)?;
        }

        // Flush any buffered non-matching stop-matcher suffix
        let tail_flushed = stop_matcher.finish();
        if !tail_flushed.is_empty() {
            let _ = tx.send(EngineEvent::Piece(tail_flushed));
        }

        // Feed completed prompt + output into cross-request CopyRecord for future turns
        if let Some(ref mut rec) = self.copy_rec {
            if let Some(ref mut cs) = copy_span {
                cs.flush_record(rec);
            } else if ctx_tokens.len() >= crate::copy_record::KEY_LEN {
                rec.ids.add(&ctx_tokens);
            }
        }

        let decode_s = t_dec.elapsed().as_secs_f64();
        if decode_s > 1e-6 && generated > 1 {
            LAST_DECODE_TPS_X100.store((((generated - 1) as f64 / decode_s) * 100.0) as u64, Relaxed);
        }
        TOKENS_IN.fetch_add(prompt_ids.len() as u64, Relaxed);
        TOKENS_OUT.fetch_add(generated as u64, Relaxed);

        Ok(GenStats {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated,
            prefix_hit,
            prefix_hit_pinned,
            end,
            prefill_s,
            decode_s,
            ttft_s,
            copy_rounds,
            copy_drafted,
            copy_accepted,
            spec_rounds,
            spec_drafted,
            spec_accepted,
            dspark_rounds,
            dspark_drafted,
            dspark_accepted,
            gaad_rounds,
            gaad_forced,
            gaad_drafted,
            gaad_accepted,
        })
    }
}

fn spawn_engine_worker(mut eng: Engine, mut rx: mpsc::UnboundedReceiver<PendingJob>) {
    std::thread::Builder::new()
        .name("kimi31-engine".into())
        .spawn(move || {
            if !crate::cpu_affinity::pin_tp1_launch_core(5) {
                crate::cpu_affinity::pin_worker();
            }
            crate::kv_vmm::note_tp_role();
            let mut queue: Vec<PendingJob> = Vec::new();
            loop {
                crate::metrics::kv_publish(std::iter::once((0, 0)));
                if queue.is_empty() {
                    match rx.blocking_recv() {
                        Some(j) => queue.push(j),
                        None => break,
                    }
                }
                while let Ok(j) = rx.try_recv() {
                    queue.push(j);
                }
                // Live UMA pressure guard before admitting next request
                if let Err(e) = eng.trim_prefix_for_uma_pressure() {
                    crate::boot_report::warn(&format!("kimi31 prefix UMA trim: {e:#}"));
                }
                let sched_pol = crate::kelly_sched::sched_policy();
                let pick = crate::kelly_sched::pick_admission_idx(queue.len(), sched_pol, Instant::now(), |i| {
                    (queue[i].prompt_ids.len() + queue[i].cfg.max_tokens.min(4096), queue[i].arrival)
                })
                .unwrap_or(0);
                let job = queue.remove(pick);
                let res = eng.generate_job(
                    &job.prompt_ids,
                    job.img_digest,
                    job.vision,
                    job.sys_prefix_end,
                    job.frontier_end,
                    job.cfg,
                    &job.tx,
                );
                match res {
                    Ok(stats) => {
                        let _ = job.tx.send(EngineEvent::Done(stats));
                    }
                    Err(e) => {
                        let _ = job.tx.send(EngineEvent::Err(format!("{e:#}")));
                    }
                }
                let _ = eng.check_alive();
            }
            SERVING.store(0, Relaxed);
        })
        .expect("spawn kimi31-engine thread");
}

fn json_resp(status: u16, body: Value) -> Response {
    crate::server::json_response(status, body.to_string())
}

fn err_resp(status: u16, msg: impl Into<String>) -> Response {
    json_resp(
        status,
        json!({
            "error": {
                "message": msg.into(),
                "type": if status == 400 { "invalid_request_error" } else { "server_error" }
            }
        }),
    )
}

fn parse_stop_seqs(v: &Value) -> Result<Vec<String>, String> {
    crate::request_opts::parse_stops(v.get("stop"))
}

/// Normalize thinking / reasoning_effort across OpenAI, OpenRouter, and Kimi XTML spellings
/// via the universal `crate::reasoning_opts` resolver (including numeric `0`, `"0"`, `"none"`, etc.).
fn resolve_thinking_opts(
    v: &Value,
    server_thinking: Option<bool>,
    server_effort: Option<&str>,
) -> Result<(bool, Option<String>, crate::request_opts::BudgetChoice), String> {
    let srv = crate::reasoning_opts::ServerReasoningDefaults {
        effort: server_effort.map(str::to_string),
        thinking: server_thinking,
    };
    let res = crate::reasoning_opts::resolve_request(v, &srv, true)?;
    Ok((
        res.enable_thinking,
        crate::reasoning_opts::EffortLevel::as_kimi31_effort(res.effort, res.enable_thinking)
            .map(str::to_string),
        res.budget_choice,
    ))
}

fn parse_sample_params(v: &Value, def_temp: f32, def_top_p: f32, def_top_k: usize) -> Result<SampleParams, String> {
    let samp = crate::request_opts::parse_sampling(v, def_temp, def_top_p, def_top_k)?;
    crate::request_opts::note_top_k_shortlist(samp.top_k, 64, "Kimi-K3.1");
    Ok(SampleParams {
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        min_p: samp.min_p,
        repetition_penalty: samp.repetition_penalty,
        frequency_penalty: samp.frequency_penalty,
        presence_penalty: samp.presence_penalty,
        seed: samp.seed,
    })
}

fn scrub_tool_calls(calls: Vec<ParsedToolCall>) -> Vec<ParsedToolCall> {
    calls
        .into_iter()
        .map(|mut tc| {
            let trimmed = tc.arguments.trim();
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                tc.arguments = serde_json::to_string(&v).unwrap_or_else(|_| trimmed.to_string());
            }
            tc
        })
        .collect()
}

fn to_shared_tool_calls(calls: &[ParsedToolCall]) -> Vec<crate::tokenizer::ToolCall> {
    calls
        .iter()
        .map(|c| crate::tokenizer::ToolCall {
            id: c.id.clone(),
            kind: "function".to_string(),
            function: crate::tokenizer::FunctionCall {
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            },
        })
        .collect()
}

fn model_card(st: &AppState) -> Value {
    let mut card = crate::server::model_card(&st.model_name, st.created, "velogb10", st.max_seq_len);
    card["tp_world"] = json!(st.tp_world);
    card["vision"] = json!(st.has_vision);
    card
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let alive = SERVING.load(Relaxed) != 0 && st.alive.load(Relaxed);
    crate::server::health_response(alive)
}

fn render_metrics(alive: bool) -> String {
    let mut out = crate::metrics::render(alive);
    let up = BOOT_INSTANT.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
    use std::fmt::Write as _;
    let _ = writeln!(out, "# HELP velogb10_kimi31_serving Whether the Kimi-K3.1 server is ready (1=up, 0=down)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_serving gauge");
    let _ = writeln!(out, "velogb10_kimi31_serving {}", u64::from(alive));
    let _ = writeln!(out, "# HELP velogb10_kimi31_uptime_seconds Kimi-K3.1 server uptime in seconds");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_uptime_seconds gauge");
    let _ = writeln!(out, "velogb10_kimi31_uptime_seconds {up:.1}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_lanes Configured Kimi-K3.1 concurrent decode lanes (--max-batch)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_lanes gauge");
    let _ = writeln!(out, "velogb10_kimi31_lanes {}", LANES_CONFIGURED.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_lanes_requested Requested --max-batch before capping");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_lanes_requested gauge");
    let _ = writeln!(out, "velogb10_kimi31_lanes_requested {}", LANES_REQUESTED.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_active_lanes Live occupied Kimi-K3.1 lanes");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_active_lanes gauge");
    let _ = writeln!(out, "velogb10_kimi31_active_lanes {}", ACTIVE_LANES.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_rejected_429_total Requests rejected with HTTP 429 admission cap");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_rejected_429_total counter");
    let _ = writeln!(out, "velogb10_kimi31_rejected_429_total {}", REJECTED_429.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_prefix_on Kimi-K3.1 multi-turn prefix cache enabled (1=on, 0=off)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_prefix_on gauge");
    let _ = writeln!(out, "velogb10_kimi31_prefix_on {}", PREFIX_ON.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_prefix_hits_total Kimi-K3.1 multi-turn prefix cache hits");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_prefix_hits_total counter");
    let _ = writeln!(out, "velogb10_kimi31_prefix_hits_total {}", PREFIX_HITS.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_prefix_pinned_hits_total Kimi-K3.1 pinned shared-prefix cache hits");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_prefix_pinned_hits_total counter");
    let _ = writeln!(out, "velogb10_kimi31_prefix_pinned_hits_total {}", PREFIX_PINNED_HITS.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_prefix_pinned_slots Kimi-K3.1 live pinned prefix slots");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_prefix_pinned_slots gauge");
    let _ = writeln!(out, "velogb10_kimi31_prefix_pinned_slots {}", PREFIX_PINNED_SLOTS.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_requests_total Total Kimi-K3.1 HTTP inference requests");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_requests_total counter");
    let _ = writeln!(out, "velogb10_kimi31_requests_total {}", REQ_TOTAL.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_request_errors_total Total Kimi-K3.1 failed requests");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_request_errors_total counter");
    let _ = writeln!(out, "velogb10_kimi31_request_errors_total {}", REQ_ERRORS.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_tokens_in_total Prompt tokens processed");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_tokens_in_total counter");
    let _ = writeln!(out, "velogb10_kimi31_tokens_in_total {}", TOKENS_IN.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_tokens_out_total Completion tokens generated");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_tokens_out_total counter");
    let _ = writeln!(out, "velogb10_kimi31_tokens_out_total {}", TOKENS_OUT.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_decode_tok_s Last request decode throughput (tok/s)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_decode_tok_s gauge");
    let _ = writeln!(out, "velogb10_kimi31_decode_tok_s {:.2}", LAST_DECODE_TPS_X100.load(Relaxed) as f64 / 100.0);
    let _ = writeln!(out, "# HELP velogb10_kimi31_prefill_tok_s Last request prefill throughput (tok/s)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_prefill_tok_s gauge");
    let _ = writeln!(out, "velogb10_kimi31_prefill_tok_s {:.2}", LAST_PREFILL_TPS_X100.load(Relaxed) as f64 / 100.0);
    let _ = writeln!(out, "# HELP velogb10_kimi31_loop_stops_total Generations stopped by repetition loop detector");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_loop_stops_total counter");
    let _ = writeln!(out, "velogb10_kimi31_loop_stops_total {}", LOOP_STOPS.load(Relaxed));
    let _ = writeln!(out, "# HELP velogb10_kimi31_graphs_live Live CUDA graph exec handles (cap=64)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_graphs_live gauge");
    let _ = writeln!(out, "velogb10_kimi31_graphs_live {}", graph::graphs_live());
    let _ = writeln!(out, "# HELP velogb10_kimi31_graphs_captured_total CUDA graphs captured");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_graphs_captured_total counter");
    let _ = writeln!(out, "velogb10_kimi31_graphs_captured_total {}", graph::graphs_captured());
    let _ = writeln!(out, "# HELP velogb10_kimi31_graphs_replayed_total CUDA graph replays");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_graphs_replayed_total counter");
    let _ = writeln!(out, "velogb10_kimi31_graphs_replayed_total {}", graph::graphs_replayed());
    let cr = COPYSPAN_ROUNDS.load(Relaxed);
    let cd = COPYSPAN_DRAFTED.load(Relaxed);
    let ca = COPYSPAN_ACCEPTED.load(Relaxed);
    let _ = writeln!(out, "# HELP velogb10_kimi31_copyspan_rounds_total Lossless copy-span verification rounds");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_copyspan_rounds_total counter");
    let _ = writeln!(out, "velogb10_kimi31_copyspan_rounds_total {cr}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_copyspan_drafted_total Copy-span proposed draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_copyspan_drafted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_copyspan_drafted_total {cd}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_copyspan_accepted_total Copy-span accepted draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_copyspan_accepted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_copyspan_accepted_total {ca}");
    let sr = SUFFIX_ROUNDS.load(Relaxed);
    let sd = SUFFIX_DRAFTED.load(Relaxed);
    let sa = SUFFIX_ACCEPTED.load(Relaxed);
    let srate = if sd > 0 { sa as f64 / sd as f64 } else { 0.0 };
    let _ = writeln!(out, "# HELP velogb10_kimi31_suffix_rounds_total Lossless suffix-draft verification rounds");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_suffix_rounds_total counter");
    let _ = writeln!(out, "velogb10_kimi31_suffix_rounds_total {sr}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_suffix_drafted_total Suffix-draft proposed tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_suffix_drafted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_suffix_drafted_total {sd}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_suffix_accepted_total Suffix-draft accepted tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_suffix_accepted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_suffix_accepted_total {sa}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_suffix_accept_rate Suffix-draft rolling acceptance rate");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_suffix_accept_rate gauge");
    let _ = writeln!(out, "velogb10_kimi31_suffix_accept_rate {srate:.4}");
    let dr = DSPARK_ROUNDS.load(Relaxed);
    let dd = DSPARK_DRAFTED.load(Relaxed);
    let da = DSPARK_ACCEPTED.load(Relaxed);
    let drate = if dd > 0 { da as f64 / dd as f64 } else { 0.0 };
    let davg = if dr > 0 { 1.0 + da as f64 / dr as f64 } else { 0.0 };
    let _ = writeln!(out, "# HELP velogb10_kimi31_dspark_rounds_total Lossless DSpark neural verification rounds");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_dspark_rounds_total counter");
    let _ = writeln!(out, "velogb10_kimi31_dspark_rounds_total {dr}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_dspark_drafted_total DSpark proposed draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_dspark_drafted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_dspark_drafted_total {dd}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_dspark_accepted_total DSpark accepted draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_dspark_accepted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_dspark_accepted_total {da}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_dspark_accept_rate DSpark rolling acceptance rate");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_dspark_accept_rate gauge");
    let _ = writeln!(out, "velogb10_kimi31_dspark_accept_rate {drate:.4}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_dspark_avg_accept_len DSpark mean accepted tokens per step (1 + acc/rounds)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_dspark_avg_accept_len gauge");
    let _ = writeln!(out, "velogb10_kimi31_dspark_avg_accept_len {davg:.3}");
    let gr = GAAD_ROUNDS.load(Relaxed);
    let gf = GAAD_FORCED.load(Relaxed);
    let gd = GAAD_DRAFTED.load(Relaxed);
    let ga = GAAD_ACCEPTED.load(Relaxed);
    let gavg = if gr > 0 { 1.0 + ga as f64 / gr as f64 } else { 0.0 };
    let _ = writeln!(out, "# HELP velogb10_kimi31_gaad_rounds_total Lossless GaaD schema verification rounds");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_gaad_rounds_total counter");
    let _ = writeln!(out, "velogb10_kimi31_gaad_rounds_total {gr}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_gaad_forced_total GaaD forced grammar tokens drafted");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_gaad_forced_total counter");
    let _ = writeln!(out, "velogb10_kimi31_gaad_forced_total {gf}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_gaad_drafted_total GaaD total schema draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_gaad_drafted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_gaad_drafted_total {gd}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_gaad_accepted_total GaaD accepted schema draft tokens");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_gaad_accepted_total counter");
    let _ = writeln!(out, "velogb10_kimi31_gaad_accepted_total {ga}");
    let _ = writeln!(out, "# HELP velogb10_kimi31_gaad_avg_accept_len GaaD mean accepted tokens per step (1 + acc/rounds)");
    let _ = writeln!(out, "# TYPE velogb10_kimi31_gaad_avg_accept_len gauge");
    let _ = writeln!(out, "velogb10_kimi31_gaad_avg_accept_len {gavg:.3}");
    out
}

async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let alive = SERVING.load(Relaxed) != 0 && st.alive.load(Relaxed);
    crate::server::metrics_response(render_metrics(alive))
}

async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    crate::server::models_list_response(model_card(&st))
}

async fn get_model(State(st): State<Arc<AppState>>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &st.model_name, model_card(&st))
}

async fn tokenize_ep(State(st): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_resp(400, format!("invalid JSON: {e}")),
    };
    let tok = st.tok_ro.clone();
    let max_len = st.max_seq_len;
    let trunc = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(e) => return err_resp(400, e),
    };
    if let Some(msgs_val) = v.get("messages") {
        let msgs: Vec<ChatMessage> = match serde_json::from_value(msgs_val.clone()) {
            Ok(m) => m,
            Err(e) => return err_resp(400, format!("invalid messages: {e}")),
        };
        let (enable_thinking, thinking_effort, _) = match resolve_thinking_opts(
            &v,
            st.default_thinking,
            st.default_thinking_effort.as_deref(),
        ) {
            Ok(t) => t,
            Err(e) => return err_resp(400, e),
        };
        let tc_act = match crate::request_opts::parse_tool_choice(v.get("tool_choice")) {
            Ok(a) => a,
            Err(e) => return err_resp(400, e),
        };
        let keep_none = crate::request_opts::keep_tools_when_none_enabled();
        let raw_tools = v.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
        let tools = if tc_act.is_none() && !keep_none {
            Vec::new()
        } else if let Some(name) = tc_act.named() {
            let f: Vec<Value> = raw_tools.iter().filter(|t| crate::request_opts::tool_def_name(t) == Some(name)).cloned().collect();
            if f.is_empty() { raw_tools } else { f }
        } else {
            raw_tools
        };
        let tool_choice = match tc_act {
            crate::request_opts::ToolChoiceAction::Auto => None,
            crate::request_opts::ToolChoiceAction::None => Some("none".to_string()),
            crate::request_opts::ToolChoiceAction::Required => Some("required".to_string()),
            crate::request_opts::ToolChoiceAction::Named(n) => Some(n),
        };
        let segs = render_chat_segments(
            &msgs,
            &RenderOpts {
                enable_thinking,
                thinking_effort,
                tools,
                tool_choice,
                ..Default::default()
            },
        );
        match tok.encode_segments(&segs) {
            Ok(mut ids) => {
                if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc, false) {
                    return err_resp(400, e);
                }
                json_resp(200, json!({ "tokens": ids, "count": ids.len(), "max_model_len": max_len }))
            }
            Err(e) => err_resp(400, format!("tokenize: {e:#}")),
        }
    } else if let Some(prompt) = v
        .get("prompt")
        .or_else(|| v.get("text"))
        .and_then(Value::as_str)
    {
        let allow_sp = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(false);
        let seg = if allow_sp {
            EncodeSegment::special(prompt)
        } else {
            EncodeSegment::plain(prompt)
        };
        match tok.encode_segments(&[seg]) {
            Ok(mut ids) => {
                if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc, false) {
                    return err_resp(400, e);
                }
                json_resp(200, json!({ "tokens": ids, "count": ids.len(), "max_model_len": max_len }))
            }
            Err(e) => err_resp(400, format!("tokenize: {e:#}")),
        }
    } else {
        err_resp(400, "provide 'messages' or 'prompt'")
    }
}

async fn detokenize_ep(State(st): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_resp(400, format!("invalid JSON: {e}")),
    };
    let Some(arr) = v.get("tokens").and_then(Value::as_array) else {
        return err_resp(400, "'tokens' array required");
    };
    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
    let skip = v.get("skip_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    match st.tok_ro.decode(&ids, skip) {
        Ok(text) => json_resp(200, json!({ "model": st.model_name, "prompt": text })),
        Err(e) => err_resp(400, format!("detokenize: {e:#}")),
    }
}

fn sse_frame(v: &Value) -> String {
    format!("data: {}\n\n", v)
}

fn session_hdr(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("x-session-id")
        .or_else(|| headers.get("x-request-id"))
        .and_then(|v| v.to_str().ok())
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    REQ_TOTAL.fetch_add(1, Relaxed);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, format!("invalid JSON: {e}"));
        }
    };
    let messages: Vec<ChatMessage> = match v.get("messages").cloned().map(serde_json::from_value) {
        Some(Ok(m)) => m,
        Some(Err(e)) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, format!("invalid messages: {e}"));
        }
        None => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, "'messages' is required");
        }
    };
    if messages.is_empty() {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(400, "'messages' must not be empty");
    }
    for msg in &messages {
        if let Value::Array(arr) = &msg.content {
            for part in arr {
                if let Some(ty) = part.get("type").and_then(Value::as_str) {
                    if !matches!(ty, "text" | "input_text" | "output_text" | "image_url" | "image" | "input_image") {
                        REQ_ERRORS.fetch_add(1, Relaxed);
                        return err_resp(400, format!("content part type '{ty}' is not supported (text and images only)"));
                    }
                }
            }
        }
    }

    if let Err(e) = crate::request_opts::validate_n(&v) {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(400, e);
    }
    let sample = match parse_sample_params(&v, st.default_temp, st.default_top_p, st.default_top_k) {
        Ok(s) => s,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let (enable_thinking, thinking_effort, budget_choice) = match resolve_thinking_opts(
        &v,
        st.default_thinking,
        st.default_thinking_effort.as_deref(),
    ) {
        Ok(t) => t,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let think_budget_cap = budget_choice.resolve(st.default_thinking_budget);

    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_tokens = match crate::request_opts::parse_max_tokens(&v, st.default_max_tokens, false) {
        Ok(m) => m.unwrap_or(usize::MAX),
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let tc_act = match crate::request_opts::parse_tool_choice(v.get("tool_choice")) {
        Ok(a) => a,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let disable_tools = tc_act.is_none();
    let raw_tools = v
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tools = if tc_act.is_none() && !keep_none {
        Vec::new()
    } else if let Some(name) = tc_act.named() {
        let f: Vec<Value> = raw_tools
            .iter()
            .filter(|t| crate::request_opts::tool_def_name(t) == Some(name))
            .cloned()
            .collect();
        if f.is_empty() { raw_tools } else { f }
    } else {
        raw_tools
    };
    let tool_choice = match tc_act {
        crate::request_opts::ToolChoiceAction::Auto => None,
        crate::request_opts::ToolChoiceAction::None => Some("none".to_string()),
        crate::request_opts::ToolChoiceAction::Required => Some("required".to_string()),
        crate::request_opts::ToolChoiceAction::Named(n) => Some(n),
    };
    let max_calls = if v.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        Some(1usize)
    } else {
        None
    };
    let response_format = crate::request_opts::resolve_schema_input(&v);
    let stop_seqs = match parse_stop_seqs(&v) {
        Ok(s) => s,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let model_id = v
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| st.model_name.clone());

    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&v);

    // Compile JSON-schema FSM via cached tiktoken/HF VocabTable
    let vt = st.tok_ro.vocab_table();
    let req_schema = crate::json_schema::compile_request_schema_for_vocab(
        response_format.as_ref(),
        &vt,
        false,
        None,
    );
    let schema_enforced = req_schema.mask.is_some();
    let schema_unenforced = req_schema.unenforced.is_some();

    // Decode & NaViT-preprocess any attached OpenAI `image_url` / `image` inputs off the async executor
    let img_urls = extract_image_urls(&messages);
    let (pre_images, img_specs) = if !img_urls.is_empty() {
        if !st.has_vision {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, "this Kimi-K3.1 model pack does not include MoonViT vision weights");
        }
        match tokio::task::spawn_blocking(move || decode_and_preprocess_images(&img_urls)).await {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => {
                REQ_ERRORS.fetch_add(1, Relaxed);
                return err_resp(400, format!("vision preprocess: {e:#}"));
            }
            Err(e) => {
                REQ_ERRORS.fetch_add(1, Relaxed);
                return err_resp(500, format!("vision decode task failed: {e}"));
            }
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let (segs, sys_seg_end, turn_seg_ends) = render_chat_segments_with_boundaries_and_images(
        &messages,
        &RenderOpts {
            enable_thinking,
            thinking_effort,
            tools,
            tool_choice,
            response_format,
        },
        &img_specs,
    );
    let (mut prompt_ids, mut sys_tok_end, mut turn_tok_ends) =
        match st.tok_ro.encode_segments_with_boundaries(&segs, sys_seg_end, &turn_seg_ends) {
            Ok(triple) => triple,
            Err(e) => {
                REQ_ERRORS.fetch_add(1, Relaxed);
                return err_resp(400, format!("tokenize: {e:#}"));
            }
        };
    let vision = if !pre_images.is_empty() {
        match expand_media_pads(&mut prompt_ids, &mut sys_tok_end, &mut turn_tok_ends, pre_images, TOK_MEDIA_PAD) {
            Ok(vr) => Some(vr),
            Err(e) => {
                REQ_ERRORS.fetch_add(1, Relaxed);
                return err_resp(400, format!("vision expand: {e:#}"));
            }
        }
    } else {
        None
    };
    let truncated_n = match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, vision.is_some()) {
        Ok(d) => d,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    if truncated_n > 0 {
        sys_tok_end = 0;
        turn_tok_ends.clear();
    }
    let sys_prefix_end = (sys_tok_end >= 64 && sys_tok_end < prompt_ids.len()).then_some(sys_tok_end);
    // K16 FrontierReplay: deepest completed prior-turn `<|close|>message` boundary before the final turn
    let frontier_end = if turn_tok_ends.len() >= 2 {
        turn_tok_ends[..turn_tok_ends.len() - 1]
            .iter()
            .rev()
            .copied()
            .find(|&e| e > sys_tok_end && e < prompt_ids.len())
    } else {
        None
    };
    if prompt_ids.is_empty() || prompt_ids.len() >= st.max_seq_len {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(
            400,
            format!("prompt length {} exceeds max_seq_len {}", prompt_ids.len(), st.max_seq_len),
        );
    }

    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let otel_req = st
        .otel
        .as_ref()
        .map(|sink| sink.open_from_json(session_hdr(&headers), &v, &req_id).1);
    let trace_turn = if trace_ctx {
        let rendered_str: String = segs.iter().map(|s| s.text.as_str()).collect();
        crate::tool_trace::capture(
            &rendered_str,
            json!({
                "family": "kimi31",
                "req_id": req_id,
                "model": model_id,
                "prompt_tokens": prompt_ids.len(),
                "thinking": enable_thinking,
            }),
        )
    } else {
        None
    };

    let lp_req = match crate::request_opts::parse_chat_logprobs(&v) {
        Ok(l) => l,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let eff_max_tokens = max_tokens.min(st.max_seq_len.saturating_sub(prompt_ids.len()).max(1));
    let eff_think_cap = crate::think_budget::resolve_request_budget(
        eff_max_tokens,
        think_budget_cap,
        enable_thinking,
    );
    let think_budget = build_think_budget(&st.tok_ro, eff_think_cap, &prompt_ids);
    let img_digest = vision.as_deref().map_or(0, VisionReq::full_digest);
    let gen_cfg = GenConfig {
        max_tokens,
        min_tokens,
        ignore_eos,
        sample,
        stop_seqs,
        enable_thinking,
        think_budget,
        schema: req_schema.mask,
        loop_detect: st.default_loop_detect,
        logprobs,
    };

    let Some(permit) = try_acquire_inflight(st.max_inflight) else {
        let mut r = err_resp(429, "kimi31 server admission queue full; retry shortly");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        return r;
    };
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
    if st
        .job_tx
        .send(PendingJob {
            prompt_ids,
            img_digest,
            vision,
            sys_prefix_end,
            frontier_end,
            cfg: gen_cfg,
            arrival: Instant::now(),
            tx: ev_tx,
            _permit: permit,
        })
        .is_err()
    {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(503, "kimi31 engine worker stopped");
    }

    if !stream {
        let mut raw = String::new();
        let mut stats_opt: Option<GenStats> = None;
        let mut lp_parser = want_lp.then(|| XtmlStreamParser::new(enable_thinking));
        let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                EngineEvent::Logprob(lp) => {
                    if want_lp {
                        if lp.token_id >= crate::kimi31::tok::TOK_BOS {
                            pending_lps.clear();
                        } else {
                            pending_lps.push(lp);
                        }
                    }
                }
                EngineEvent::Piece(p) => {
                    if let Some(ref mut pr) = lp_parser {
                        for d in pr.push(&p) {
                            match d {
                                StreamDelta::Content(_) if !pending_lps.is_empty() => {
                                    content_lps.append(&mut pending_lps);
                                }
                                StreamDelta::Reasoning(_) | StreamDelta::ToolCall { .. } => {
                                    pending_lps.clear();
                                }
                                _ => {}
                            }
                        }
                    }
                    raw.push_str(&p);
                }
                EngineEvent::Done(s) => {
                    if let Some(ref mut pr) = lp_parser {
                        for d in pr.finish() {
                            if matches!(d, StreamDelta::Content(_)) && !pending_lps.is_empty() {
                                content_lps.append(&mut pending_lps);
                            } else if matches!(d, StreamDelta::Reasoning(_) | StreamDelta::ToolCall { .. }) {
                                pending_lps.clear();
                            }
                        }
                    }
                    stats_opt = Some(s);
                    break;
                }
                EngineEvent::Err(e) => {
                    REQ_ERRORS.fetch_add(1, Relaxed);
                    return err_resp(500, e);
                }
            }
        }
        let Some(stats) = stats_opt else {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(500, "generation terminated unexpectedly");
        };
        let dec_tps = if stats.decode_s > 1e-6 && stats.completion_tokens > 1 {
            (stats.completion_tokens - 1) as f64 / stats.decode_s
        } else {
            0.0
        };
        let pf_tps = if stats.prefill_s > 1e-6 {
            stats.prompt_tokens as f64 / stats.prefill_s
        } else {
            0.0
        };
        let spec_tag = stats.spec_log_tag();
        crate::boot_report::notice(&format!(
            "kimi31 {req_id}: prompt={} ({pf_tps:.1} tok/s), gen={} ({dec_tps:.2} tok/s), ttft={:.2}s, end={:?}{spec_tag}",
            stats.prompt_tokens, stats.completion_tokens, stats.ttft_s, stats.end
        ));
        let mut parsed = parse_assistant_output(&raw, enable_thinking);
        if let Some(ref msgs) = scrub_msgs {
            let sc = crate::tool_scrub::Scrubber::new(scrub_mode, msgs);
            if !parsed.reasoning.is_empty() {
                parsed.reasoning = sc.scrub_full(&parsed.reasoning).into_owned();
            }
            if !parsed.content.is_empty() {
                parsed.content = sc.scrub_full(&parsed.content).into_owned();
            }
        }
        if disable_tools {
            parsed.tool_calls.clear();
        } else if let Some(mc) = max_calls {
            parsed.tool_calls.truncate(mc);
        }
        parsed.tool_calls = scrub_tool_calls(parsed.tool_calls);
        let has_tc = !parsed.tool_calls.is_empty();
        let finish = stats.end.finish_reason(has_tc);
        if let Some(ref turn) = trace_turn {
            let tcs = to_shared_tool_calls(&parsed.tool_calls);
            crate::tool_trace::log(turn, &raw, &raw, Some(&parsed.content), &tcs, finish);
        }

        let content_json = if parsed.content.is_empty() && has_tc {
            Value::Null
        } else {
            json!(parsed.content)
        };
        let mut msg = json!({
            "role": "assistant",
            "content": content_json,
        });
        if !parsed.reasoning.is_empty() {
            msg["reasoning_content"] = json!(parsed.reasoning);
        }
        if has_tc {
            let tcs: Vec<Value> = parsed
                .tool_calls
                .into_iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": { "name": tc.name, "arguments": tc.arguments }
                    })
                })
                .collect();
            msg["tool_calls"] = json!(tcs);
        }
        let lp_field = if want_lp {
            crate::request_opts::chat_logprobs_json(&content_lps, |tid| st.tok_ro.token_bytes(tid))
        } else {
            Value::Null
        };
        let mut choice = json!({
            "index": 0,
            "message": msg,
            "logprobs": lp_field,
            "finish_reason": finish
        });
        if let Some(sr) = stats.end.stop_reason() {
            choice["stop_reason"] = json!(sr);
        }
        let payload = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [choice],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": { "cached_tokens": stats.prefix_hit }
            }
        });
        if let Some(ot) = otel_req {
            let s = payload.to_string();
            ot.start(&s);
            ot.end(&s);
        }
        let mut r = json_resp(200, payload);
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    } else {
        let req_id2 = req_id.clone();
        let model_id2 = model_id.clone();
        let tok_lp = st.tok_ro.clone();
        let stream_body = async_stream::stream! {
            let mut ot = otel_req;
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut parser = XtmlStreamParser::new(enable_thinking);
            let mut has_tc = false;
            let mut raw_acc = String::new();
            let mut content_acc = String::new();
            let mut calls_acc: Vec<ParsedToolCall> = Vec::new();
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();

            let role_frame = sse_frame(&json!({
                "id": req_id2,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id2,
                "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": Value::Null }]
            }));
            if let Some(ref o) = ot {
                o.start(crate::otel::sse_json(&role_frame));
            }
            yield Ok::<String, Infallible>(role_frame);

            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::Logprob(lp) => {
                        if want_lp {
                            if lp.token_id >= crate::kimi31::tok::TOK_BOS {
                                pending_lps.clear();
                            } else {
                                pending_lps.push(lp);
                            }
                        }
                    }
                    EngineEvent::Piece(piece) => {
                        if trace_turn.is_some() {
                            raw_acc.push_str(&piece);
                        }
                        let ds = parser.push(&piece);
                        for d in ds {
                            let mut chunk_lp: Option<Value> = None;
                            let delta_obj = match d {
                                StreamDelta::Reasoning(s) => {
                                    pending_lps.clear();
                                    let out_s = match scrubber.as_mut() {
                                        Some(sc) => sc.push_reasoning(&s).into_owned(),
                                        None => s,
                                    };
                                    if out_s.is_empty() { continue; }
                                    json!({ "reasoning_content": out_s })
                                }
                                StreamDelta::Content(s) => {
                                    let out_s = match scrubber.as_mut() {
                                        Some(sc) => sc.push_content(&s).into_owned(),
                                        None => s,
                                    };
                                    if out_s.is_empty() { continue; }
                                    if want_lp && !pending_lps.is_empty() {
                                        let items = std::mem::take(&mut pending_lps);
                                        chunk_lp = Some(crate::request_opts::chat_logprobs_json(&items, |tid| tok_lp.token_bytes(tid)));
                                    }
                                    if trace_turn.is_some() { content_acc.push_str(&out_s); }
                                    json!({ "content": out_s })
                                }
                                StreamDelta::ToolCall { index, call } => {
                                    pending_lps.clear();
                                    if disable_tools || max_calls.is_some_and(|mc| calls_acc.len() >= mc) {
                                        continue;
                                    }
                                    has_tc = true;
                                    let mut calls = scrub_tool_calls(vec![call]);
                                    let tc = calls.remove(0);
                                    let out_idx = calls_acc.len();
                                    calls_acc.push(tc.clone());
                                    let _ = index;
                                    json!({
                                        "tool_calls": [{
                                            "index": out_idx,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": { "name": tc.name, "arguments": tc.arguments }
                                        }]
                                    })
                                }
                            };
                            let mut choice = json!({ "index": 0, "delta": delta_obj, "finish_reason": Value::Null });
                            if let Some(lpv) = chunk_lp {
                                choice["logprobs"] = lpv;
                            }
                            let chunk = sse_frame(&json!({
                                "id": req_id2,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id2,
                                "choices": [choice]
                            }));
                            if let Some(ref o) = ot {
                                o.delta(crate::otel::sse_json(&chunk));
                            }
                            yield Ok::<String, Infallible>(chunk);
                        }
                    }
                    EngineEvent::Done(stats) => {
                        let tail = parser.finish();
                        for d in tail {
                            let mut chunk_lp: Option<Value> = None;
                            let delta_obj = match d {
                                StreamDelta::Reasoning(s) => {
                                    pending_lps.clear();
                                    let out_s = match scrubber.as_mut() {
                                        Some(sc) => sc.finish_reasoning(&s),
                                        None => s,
                                    };
                                    if out_s.is_empty() { continue; }
                                    json!({ "reasoning_content": out_s })
                                }
                                StreamDelta::Content(s) => {
                                    let out_s = match scrubber.as_mut() {
                                        Some(sc) => sc.finish_content(&s),
                                        None => s,
                                    };
                                    if out_s.is_empty() { continue; }
                                    if want_lp && !pending_lps.is_empty() {
                                        let items = std::mem::take(&mut pending_lps);
                                        chunk_lp = Some(crate::request_opts::chat_logprobs_json(&items, |tid| tok_lp.token_bytes(tid)));
                                    }
                                    if trace_turn.is_some() { content_acc.push_str(&out_s); }
                                    json!({ "content": out_s })
                                }
                                StreamDelta::ToolCall { index, call } => {
                                    pending_lps.clear();
                                    if disable_tools || max_calls.is_some_and(|mc| calls_acc.len() >= mc) {
                                        continue;
                                    }
                                    has_tc = true;
                                    let mut calls = scrub_tool_calls(vec![call]);
                                    let tc = calls.remove(0);
                                    let out_idx = calls_acc.len();
                                    calls_acc.push(tc.clone());
                                    let _ = index;
                                    json!({
                                        "tool_calls": [{
                                            "index": out_idx,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": { "name": tc.name, "arguments": tc.arguments }
                                        }]
                                    })
                                }
                            };
                            let mut choice = json!({ "index": 0, "delta": delta_obj, "finish_reason": Value::Null });
                            if let Some(lpv) = chunk_lp {
                                choice["logprobs"] = lpv;
                            }
                            let chunk = sse_frame(&json!({
                                "id": req_id2,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id2,
                                "choices": [choice]
                            }));
                            if let Some(ref o) = ot {
                                o.delta(crate::otel::sse_json(&chunk));
                            }
                            yield Ok::<String, Infallible>(chunk);
                        }
                        // Unconditionally flush buffered scrubber tails even when `parser.finish()` is empty!
                        if let Some(sc) = scrubber.as_mut() {
                            let r_tail = sc.finish_reasoning("");
                            if !r_tail.is_empty() {
                                let chunk = sse_frame(&json!({
                                    "id": req_id2,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id2,
                                    "choices": [{ "index": 0, "delta": { "reasoning_content": r_tail }, "finish_reason": Value::Null }]
                                }));
                                if let Some(ref o) = ot { o.delta(crate::otel::sse_json(&chunk)); }
                                yield Ok::<String, Infallible>(chunk);
                            }
                            let c_tail = sc.finish_content("");
                            if !c_tail.is_empty() {
                                if trace_turn.is_some() { content_acc.push_str(&c_tail); }
                                let chunk = sse_frame(&json!({
                                    "id": req_id2,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id2,
                                    "choices": [{ "index": 0, "delta": { "content": c_tail }, "finish_reason": Value::Null }]
                                }));
                                if let Some(ref o) = ot { o.delta(crate::otel::sse_json(&chunk)); }
                                yield Ok::<String, Infallible>(chunk);
                            }
                        }
                        let dec_tps = if stats.decode_s > 1e-6 && stats.completion_tokens > 1 {
                            (stats.completion_tokens - 1) as f64 / stats.decode_s
                        } else {
                            0.0
                        };
                        let pf_tps = if stats.prefill_s > 1e-6 {
                            stats.prompt_tokens as f64 / stats.prefill_s
                        } else {
                            0.0
                        };
                        let spec_tag = stats.spec_log_tag();
                        crate::boot_report::notice(&format!(
                            "kimi31 {req_id2} (sse): prompt={} ({pf_tps:.1} tok/s), gen={} ({dec_tps:.2} tok/s), ttft={:.2}s, end={:?}{spec_tag}",
                            stats.prompt_tokens, stats.completion_tokens, stats.ttft_s, stats.end
                        ));
                        let finish = stats.end.finish_reason(has_tc);
                        if let Some(ref turn) = trace_turn {
                            let tcs = to_shared_tool_calls(&calls_acc);
                            crate::tool_trace::log(turn, &raw_acc, &raw_acc, Some(&content_acc), &tcs, finish);
                        }
                        let mut choice = json!({
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish
                        });
                        if let Some(sr) = stats.end.stop_reason() {
                            choice["stop_reason"] = json!(sr);
                        }
                        let fin = sse_frame(&json!({
                            "id": req_id2,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id2,
                            "choices": [choice]
                        }));
                        if let Some(o) = ot.take() {
                            o.end(crate::otel::sse_json(&fin));
                        }
                        yield Ok::<String, Infallible>(fin);
                        if include_usage {
                            yield Ok::<String, Infallible>(sse_frame(&json!({
                                "id": req_id2,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id2,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": stats.prompt_tokens,
                                    "completion_tokens": stats.completion_tokens,
                                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": stats.prefix_hit }
                                }
                            })));
                        }
                        yield Ok::<String, Infallible>("data: [DONE]\n\n".to_string());
                        break;
                    }
                    EngineEvent::Err(e) => {
                        REQ_ERRORS.fetch_add(1, Relaxed);
                        yield Ok::<String, Infallible>(sse_frame(&json!({ "error": { "message": e } })));
                        yield Ok::<String, Infallible>("data: [DONE]\n\n".to_string());
                        break;
                    }
                }
            }
        };
        let mut r = Response::new(Body::from_stream(stream_body));
        r.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.headers_mut()
            .insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}

async fn completions_ep(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    REQ_TOTAL.fetch_add(1, Relaxed);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, format!("invalid JSON: {e}"));
        }
    };
    let prompt = match v.get("prompt").and_then(Value::as_str) {
        Some(p) => p.to_string(),
        None => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, "'prompt' string is required");
        }
    };
    if let Err(e) = crate::request_opts::validate_n(&v) {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(400, e);
    }
    let sample = match parse_sample_params(&v, st.default_temp, st.default_top_p, st.default_top_k) {
        Ok(s) => s,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let think_budget_cap = match crate::request_opts::parse_budget_choice(v.get("thinking_token_budget"), "thinking_token_budget", true)
        .and_then(|c| Ok(c.or_else_choice(crate::request_opts::parse_budget_choice(v.get("think_budget"), "think_budget", true)?)))
    {
        Ok(c) => c.resolve(st.default_thinking_budget),
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let echo = v.get("echo").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = match crate::request_opts::parse_max_tokens(&v, st.default_max_tokens.or(Some(256)), false) {
        Ok(m) => m.unwrap_or(usize::MAX),
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let stop_seqs = match parse_stop_seqs(&v) {
        Ok(s) => s,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let model_id = v
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| st.model_name.clone());

    let vt = st.tok_ro.vocab_table();
    let schema_in = crate::request_opts::resolve_schema_input(&v);
    let req_schema = crate::json_schema::compile_request_schema_for_vocab(
        schema_in.as_ref(),
        &vt,
        false,
        None,
    );
    let schema_enforced = req_schema.mask.is_some();
    let schema_unenforced = req_schema.unenforced.is_some();

    let mut prompt_ids = match st.tok_ro.encode_segments(&[EncodeSegment::plain(&prompt)]) {
        Ok(ids) => ids,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, format!("tokenize: {e:#}"));
        }
    };
    let mut prompt = prompt;
    match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        Ok(0) => {}
        Ok(_) => {
            if echo {
                prompt = st.tok_ro.decode(&prompt_ids, false).unwrap_or_default();
            }
        }
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    }
    if prompt_ids.is_empty() || prompt_ids.len() >= st.max_seq_len {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(400, format!("prompt length {} exceeds max_seq_len", prompt_ids.len()));
    }

    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let otel_req = st
        .otel
        .as_ref()
        .map(|sink| sink.open_from_json(session_hdr(&headers), &v, &req_id).1);
    let lp_req = match crate::request_opts::parse_completion_logprobs(&v) {
        Ok(l) => l,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&v) {
        Ok(b) => b,
        Err(e) => {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(400, e);
        }
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let eff_max_tokens = max_tokens.min(st.max_seq_len.saturating_sub(prompt_ids.len()).max(1));
    let eff_think_cap = crate::think_budget::resolve_request_budget(
        eff_max_tokens,
        think_budget_cap,
        true,
    );
    let think_budget = build_think_budget(&st.tok_ro, eff_think_cap, &prompt_ids);
    let gen_cfg = GenConfig {
        max_tokens,
        min_tokens,
        ignore_eos,
        sample,
        stop_seqs,
        enable_thinking: false,
        think_budget,
        schema: req_schema.mask,
        loop_detect: st.default_loop_detect,
        logprobs,
    };

    let Some(permit) = try_acquire_inflight(st.max_inflight) else {
        let mut r = err_resp(429, "kimi31 server admission queue full; retry shortly");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        return r;
    };
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
    if st
        .job_tx
        .send(PendingJob {
            prompt_ids,
            img_digest: 0,
            vision: None,
            sys_prefix_end: None,
            frontier_end: None,
            cfg: gen_cfg,
            arrival: Instant::now(),
            tx: ev_tx,
            _permit: permit,
        })
        .is_err()
    {
        REQ_ERRORS.fetch_add(1, Relaxed);
        return err_resp(503, "kimi31 engine worker stopped");
    }

    if !stream {
        let mut text = if echo { prompt.clone() } else { String::new() };
        let start_char_off = text.chars().count();
        let mut stats_opt: Option<GenStats> = None;
        let mut all_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                EngineEvent::Logprob(lp) => {
                    if want_lp {
                        all_lps.push(lp);
                    }
                }
                EngineEvent::Piece(p) => text.push_str(&p),
                EngineEvent::Done(s) => {
                    stats_opt = Some(s);
                    break;
                }
                EngineEvent::Err(e) => {
                    REQ_ERRORS.fetch_add(1, Relaxed);
                    return err_resp(500, e);
                }
            }
        }
        let Some(stats) = stats_opt else {
            REQ_ERRORS.fetch_add(1, Relaxed);
            return err_resp(500, "completion terminated unexpectedly");
        };
        let lp_field = if want_lp {
            crate::request_opts::completion_logprobs_json_ex(&all_lps, start_char_off, |tid| st.tok_ro.token_bytes(tid), as_token_ids)
        } else {
            Value::Null
        };
        let payload = json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": lp_field,
                "finish_reason": stats.end.finish_reason(false)
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": { "cached_tokens": stats.prefix_hit }
            }
        });
        if let Some(ot) = otel_req {
            let s = payload.to_string();
            ot.start(&s);
            ot.end(&s);
        }
        let mut r = json_resp(200, payload);
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    } else {
        let include_usage = v
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let echo_prefix = if echo && !prompt.is_empty() { Some(prompt) } else { None };
        let tok_lp = st.tok_ro.clone();
        let stream_body = async_stream::stream! {
            let mut ot = otel_req;
            let mut started = false;
            let mut lp_char_off = 0usize;
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            if let Some(ep) = echo_prefix {
                lp_char_off = ep.chars().count();
                let ech = sse_frame(&json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{ "index": 0, "text": ep, "logprobs": Value::Null, "finish_reason": Value::Null }]
                }));
                yield Ok::<String, Infallible>(ech);
            }
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::Logprob(lp) => {
                        if want_lp {
                            pending_lps.push(lp);
                        }
                    }
                    EngineEvent::Piece(piece) => {
                        let lpv = if want_lp && !pending_lps.is_empty() {
                            let items = std::mem::take(&mut pending_lps);
                            let j = crate::request_opts::completion_logprobs_json_ex(&items, lp_char_off, |tid| tok_lp.token_bytes(tid), as_token_ids);
                            lp_char_off += piece.chars().count();
                            j
                        } else {
                            Value::Null
                        };
                        let chunk = sse_frame(&json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{ "index": 0, "text": piece, "logprobs": lpv, "finish_reason": Value::Null }]
                        }));
                        if let Some(ref o) = ot {
                            if !started {
                                o.start(crate::otel::sse_json(&chunk));
                                started = true;
                            } else {
                                o.delta(crate::otel::sse_json(&chunk));
                            }
                        }
                        yield Ok::<String, Infallible>(chunk);
                    }
                    EngineEvent::Done(stats) => {
                        let fin = sse_frame(&json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{ "index": 0, "text": "", "logprobs": Value::Null, "finish_reason": stats.end.finish_reason(false) }]
                        }));
                        if let Some(o) = ot.take() {
                            o.end(crate::otel::sse_json(&fin));
                        }
                        yield Ok::<String, Infallible>(fin);
                        if include_usage {
                            yield Ok::<String, Infallible>(sse_frame(&json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": stats.prompt_tokens,
                                    "completion_tokens": stats.completion_tokens,
                                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": stats.prefix_hit }
                                }
                            })));
                        }
                        yield Ok::<String, Infallible>("data: [DONE]\n\n".to_string());
                        break;
                    }
                    EngineEvent::Err(e) => {
                        REQ_ERRORS.fetch_add(1, Relaxed);
                        yield Ok::<String, Infallible>(sse_frame(&json!({ "error": { "message": e } })));
                        yield Ok::<String, Infallible>("data: [DONE]\n\n".to_string());
                        break;
                    }
                }
            }
        };
        let mut r = Response::new(Body::from_stream(stream_body));
        r.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.headers_mut()
            .insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}

/// Entry point dispatched from `src/cli/serve.rs` when `--model-dir` is a Kimi-K3.1 checkpoint.
pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let _ = BOOT_INSTANT.set(Instant::now());
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("kimi31"));
    let (_sched_pol, _chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::tool_scrub::boot_notice();

    let dir = Path::new(model_dir);
    let port: u16 = crate::arg_value(args, "--port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(9000);
    let tp: usize = crate::parse_tp_world(args).unwrap_or(1);
    let requested_view = parse_core_view(args)?;
    let cfg_max_pos = crate::kimi31::config::Kimi31Config::load(dir, requested_view)
        .map(|c| c.max_position_embeddings)
        .unwrap_or(DEFAULT_CTX);
    let max_seq_len: usize = crate::arg_value(args, "--max-seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CTX)
        .min(cfg_max_pos);
    let lanes_req: usize = crate::arg_value(args, "--max-batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let lanes = lanes_req.clamp(1, crate::kimi31::model::state::MAX_LANES);
    if lanes != lanes_req {
        crate::boot_report::notice(&format!(
            "--max-batch {lanes_req}: kimi31 caps concurrent lanes at {}; serving {lanes}",
            crate::kimi31::model::state::MAX_LANES
        ));
    }
    LANES_REQUESTED.store(lanes_req as u64, Relaxed);
    LANES_CONFIGURED.store(lanes as u64, Relaxed);
    let max_inflight = (lanes * 8).max(16);
    let kv_mode = DsaKvMode::parse(crate::opt_or_arg(args, "--kv-cache").as_deref());
    let prefix_on = !matches!(
        crate::opt_or_arg(args, "--prefix-cache")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    PREFIX_ON.store(u64::from(prefix_on), Relaxed);
    let mtp_on = !matches!(
        crate::opt_or_arg(args, "--mtp")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no" | "none")
    );

    let model_name = crate::server::resolve_model_name(
        crate::arg_value(args, "--model-name"),
        crate::arg_value(args, "--served-model-name"),
        model_dir,
    );
    let default_max_tokens: Option<usize> = crate::arg_value(args, "--max-tokens")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0);
    let (default_temp, default_top_p, default_top_k) =
        crate::request_opts::load_gen_sampling_defaults(dir, 1.0, 0.95, 0);
    let default_thinking: Option<bool> = crate::opt_or_arg(args, "--thinking").and_then(|s| {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => Some(false),
            "on" | "1" | "true" | "yes" => Some(true),
            _ => None,
        }
    });
    let default_thinking_effort: Option<String> = crate::opt_or_arg(args, "--reasoning-effort")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto") && !s.eq_ignore_ascii_case("unset"));
    let default_loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    let suffix_drafter_on = !matches!(
        crate::opt_or_arg(args, "--suffix-drafter")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = !matches!(
        crate::opt_or_arg(args, "--history-drafts")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let dspark_freelong_on = crate::hidraft::enabled()
        && !matches!(
            crate::opt_or_arg(args, "--dspark-freelong")
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("off" | "0" | "false" | "no")
        );
    let dspark_depth_override: Option<usize> = crate::opt_or_arg(args, "--dspark-depth")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| (1..=15).contains(&n));
    let dspark_survival_thresh: f32 = 0.20;
    let default_thinking_budget: Option<usize> = None;

    crate::family_defaults::record_family(
        "kimi31",
        tp,
        vec![
            crate::family_defaults::resolved("max-batch", lanes.to_string()),
            crate::family_defaults::resolved("kv-cache", kv_mode.label()),
            crate::family_defaults::resolved("prefix-cache", if prefix_on { "on" } else { "off" }),
            crate::family_defaults::resolved("mtp", if mtp_on { "auto" } else { "off" }),
        ],
    );

    let st_tok = crate::boot_report::Stage::begin("tokenizer");
    let tok = Kimi31Tokenizer::load(dir)?;
    let tok_ro = Arc::new(Kimi31Tokenizer::load(dir)?);
    st_tok.ok();

    let (mut model, describe) = if tp > 1 {
        let boot = boot_head(args, dir, tp, max_seq_len)?;
        (boot.model, boot.describe)
    } else {
        let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
        crate::thermal::start();
        let mut m = GpuModel::load_rank(dir, &dev, None, requested_view, max_seq_len)?;
        if mtp_on {
            if let Some(dd) = crate::opt_or_arg(args, "--draft-dir").filter(|s| !s.is_empty() && s != "unset") {
                m.attach_dspark(Path::new(&dd))?;
            }
        }
        let desc = format!("TP=1 solo ({})", m.cfg.pack_format.label());
        (m, desc)
    };
    model.dspark_freelong = dspark_freelong_on;
    if let Some(ref mut tp_rank) = model.tp {
        tp_rank.broadcast_op(&Op::SetFreeLong(dspark_freelong_on))?;
    }
    let dspark_on = mtp_on && model.dspark.is_some();
    let (mut states, vmm_pool, lane_stride) = model.alloc_lane_states_on_vmm(lanes, max_seq_len, kv_mode, true)?;
    if let Some(ref mut tp_rank) = model.tp {
        let digest = vmm_pool.as_ref().map_or(0u64, |p| p.boot_digest());
        tp_rank.broadcast_op(&Op::VmmBootAgree { digest })?;
    }
    crate::metrics::kv_pool_init(lanes, max_seq_len);
    {
        if let Some(ref pool) = vmm_pool {
            crate::metrics::kv_pool_add_bytes(0, pool.pool_bytes() as u64);
            crate::metrics::kv_pool_add_bytes(1, 0);
            crate::metrics::kv_pool_add_bytes(2, 0);
        } else {
            let (trunk_b, idx_b) = states.first().map_or((0, 0), |s| s.kv_allocated_bytes());
            crate::metrics::kv_pool_add_bytes(0, trunk_b);
            crate::metrics::kv_pool_add_bytes(1, idx_b);
            crate::metrics::kv_pool_add_bytes(2, 0);
        }
    }
    let prefill_chunk = model.scratch.max_m;
    let copy_rec = if mtp_on && suffix_drafter_on && history_drafts_on {
        let tok_bytes = std::fs::read(dir.join("tiktoken.model")).unwrap_or_default();
        let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, model.cfg.vocab_size as u32);
        Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
    } else {
        None
    };

    // Pin HTTP + engine worker threads to big Cortex-X925 cores after weight load completes
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5], "kimi31")?;
    crate::kv_vmm::bind_notice();

    let alive = Arc::new(AtomicBool::new(true));
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let otel_sink = crate::otel::sink_from_args(args, &model_name, Some(tp.max(1) as u32))?;

    let has_vision = model.vision.is_some();
    let (job_tx, job_rx) = mpsc::unbounded_channel();
    if lanes == 1 {
        let state = states.remove(0);
        spawn_engine_worker(
            Engine {
                model,
                state,
                tok,
                prefill_chunk,
                prefix_on,
                prefix_cache: PrefixCache::new(lanes.max(24)),
                mtp_on,
                suffix_drafter_on,
                copy_rec,
                dspark_depth_override,
                dspark_survival_thresh,
                reprobe_cfg: crate::mtp_reprobe::ReProbeCfg::default(),
                alive: alive.clone(),
                vmm_pool,
            },
            job_rx,
        );
    } else {
        batched::spawn_batched_worker(
            batched::BatchedEngine {
                model,
                states,
                tok,
                prefill_chunk,
                prefix_on,
                prefix_cache: PrefixCache::new(lanes.max(24)),
                mtp_on,
                suffix_drafter_on,
                copy_rec,
                dspark_depth_override,
                dspark_survival_thresh,
                total_kv_slots: max_seq_len,
                lane_stride,
                alive: alive.clone(),
                vmm_pool,
            },
            job_rx,
        );
    }
    SERVING.store(1, Relaxed);

    let spec_label = if !mtp_on {
        "off"
    } else {
        match (dspark_on, suffix_drafter_on) {
            (true, true) => "dspark+copyspan+suffix",
            (true, false) => "dspark",
            (false, true) => "copyspan+suffix",
            (false, false) => "plain",
        }
    };
    let bind_addr = crate::server::http_bind_addr(port)?;
    let url = format!("http://{bind_addr}");
    crate::boot_report::notice(&format!(
        "kimi31 ready: {describe} | lanes={lanes} (shared_kv={max_seq_len}) | kv={} | vision={} | prefix={} | dspark={} | copyspan+suffix={} (history_drafts={})",
        kv_mode.label(),
        if has_vision { "moonvit-v2-gpu" } else { "off" },
        if prefix_on { "on" } else { "off" },
        if dspark_on { "on" } else { "off" },
        if mtp_on && suffix_drafter_on { "on" } else { "off" },
        if mtp_on && suffix_drafter_on && history_drafts_on { "on" } else { "off" },
    ));
    crate::boot_report::serving(&crate::boot_report::ServingLine {
        family: "kimi31",
        model: &model_name,
        tp: tp as u32,
        ctx: max_seq_len,
        batch: lanes,
        kv: kv_mode.label(),
        prefix: if prefix_on { "on" } else { "off" },
        mtp: if dspark_on { "dspark" } else { "none" },
        spec: spec_label,
        port,
        url,
    });

    let app_state = Arc::new(AppState {
        job_tx,
        tok_ro,
        model_name,
        has_vision,
        max_seq_len,
        tp_world: tp,
        max_inflight,
        created,
        default_max_tokens,
        default_temp,
        default_top_p,
        default_top_k,
        default_thinking,
        default_thinking_effort,
        default_loop_detect,
        default_thinking_budget,
        otel: otel_sink.clone(),
        alive,
    });

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let app = crate::server::apply_common_shell(
            Router::new()
                .route("/health", get(health))
                .route("/metrics", get(metrics))
                .route("/v1/models", get(list_models))
                .route("/v1/models/*id", get(get_model))
                .route("/v1/tokenize", post(tokenize_ep))
                .route("/v1/detokenize", post(detokenize_ep))
                .route("/v1/chat/completions", post(chat_completions))
                .route("/v1/completions", post(completions_ep)),
        )
        .with_state(app_state);
        let listener = crate::server::http_listen(port).await;
        axum::serve(listener, app).tcp_nodelay(true).await?;
        Ok::<(), anyhow::Error>(())
    })
}

#[cfg(test)]
mod thinking_opts_tests {
    use super::*;

    #[test]
    fn resolve_thinking_opts_handles_disable_and_effort_aliases() {
        let r = |v: &Value, st: Option<bool>, se: Option<&str>| {
            let (en, eff, _) = resolve_thinking_opts(v, st, se).unwrap();
            (en, eff)
        };
        assert_eq!(r(&json!({}), None, None), (true, None));
        assert_eq!(r(&json!({"reasoning_effort": "none"}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning_effort": "OFF"}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning_effort": 0}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning_effort": "0"}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning": {"effort": 0}}), None, None), (false, None));
        assert_eq!(r(&json!({"thinking": {"type": "disabled"}}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning": {"effort": "none"}}), None, None), (false, None));
        assert_eq!(r(&json!({"reasoning": {"enabled": false}}), None, None), (false, None));
        assert_eq!(r(&json!({"enable_thinking": false}), None, None), (false, None));
        assert_eq!(r(&json!({"thinking": false}), None, None), (false, None));
        assert_eq!(
            r(&json!({"chat_template_kwargs": {"enable_thinking": false}}), None, None),
            (false, None)
        );
        assert_eq!(
            r(&json!({"reasoning_effort": "HIGH"}), None, None),
            (true, Some("high".into()))
        );
        assert_eq!(
            r(&json!({"reasoning_effort": "minimal"}), None, None),
            (true, Some("low".into()))
        );
        assert_eq!(
            r(&json!({"reasoning": {"effort": "xhigh"}}), None, None),
            (true, Some("max".into()))
        );
        assert_eq!(r(&json!({}), Some(false), None), (false, None));
        assert_eq!(r(&json!({}), None, Some("none")), (false, None));
        assert_eq!(
            r(&json!({"enable_thinking": true, "reasoning_effort": "medium"}), Some(false), None),
            (true, Some("medium".into()))
        );
        // Invalid reasoning_effort returns Err (HTTP 400) rather than silently falling back!
        assert!(resolve_thinking_opts(&json!({"reasoning_effort": "bogus"}), None, None).is_err());
    }

    #[test]
    fn metrics_render_includes_prometheus_metadata_and_liveness() {
        let up = render_metrics(true);
        assert!(up.contains("# HELP velogb10_engine_alive"));
        assert!(up.contains("velogb10_engine_alive 1\n"));
        assert!(up.contains("# HELP velogb10_kimi31_serving"));
        assert!(up.contains("velogb10_kimi31_serving 1\n"));
        assert!(up.contains("# TYPE velogb10_kimi31_requests_total counter"));
        let down = render_metrics(false);
        assert!(down.contains("velogb10_engine_alive 0\n"));
        assert!(down.contains("velogb10_kimi31_serving 0\n"));
    }
}
