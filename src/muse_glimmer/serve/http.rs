//! Muse-Glimmer OpenAI HTTP/SSE router: `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
//! `/v1/tokenize`, `/v1/detokenize`, `/health`, `/metrics`.

use super::forward::{End, Forward, Job};
use super::metrics as m;
use super::output::{self as o, Assembler};
use crate::muse_glimmer::chat::request::{self, ApiError, Defaults};
use crate::muse_glimmer::vision::VisionRuntime;
use crate::tokenizer::{QwenTokenizer, ThinkingMode};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::Value;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct Settings {
    pub model_name: String,
    pub model_dir: PathBuf,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub eos_ids: Vec<u32>,
    pub thinking_mode: ThinkingMode,
    pub loop_detect: Option<(usize, usize)>,
    pub reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
}

pub struct App {
    pub settings: Settings,
    pub tok: Arc<QwenTokenizer>,
    pub forward: Arc<dyn Forward>,
    pub vision: Option<Arc<VisionRuntime>>,
    pub created: i64,
    pub otel: Option<Arc<crate::otel::OtelSink>>,
}

pub fn router(app: Arc<App>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(completions))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/health", get(health))
            .route("/metrics", get(metrics)),
    )
    .with_state(app)
}

fn json_resp(status: u16, body: String) -> Response {
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = axum::http::StatusCode::from_u16(status).unwrap_or(axum::http::StatusCode::OK);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn model_json(a: &App) -> Value {
    serde_json::json!({
        "id": a.settings.model_name,
        "object": "model",
        "created": a.created,
        "owned_by": "meta-models",
        "max_model_len": a.settings.max_seq_len,
    })
}

async fn health(State(a): State<Arc<App>>) -> Response {
    crate::server::health_response(a.forward.alive())
}

async fn metrics(State(a): State<Arc<App>>) -> Response {
    let mut r = Response::new(Body::from(m::render_all(a.forward.alive())));
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; version=0.0.4"));
    r
}

async fn models(State(a): State<Arc<App>>) -> Response {
    json_resp(200, serde_json::json!({"object": "list", "data": [model_json(&a)]}).to_string())
}

async fn model_one(State(a): State<Arc<App>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    crate::server::model_one_response(&id, &a.settings.model_name, model_json(&a))
}

fn parse_stops(v: Option<&Value>) -> Result<Vec<String>, ApiError> {
    crate::request_opts::parse_stops(v).map_err(|msg| ApiError::bad(msg).code("invalid_stop"))
}

async fn tokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let add = v.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    if v.get("messages").is_some() {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || {
            let d = Defaults {
                max_seq_len: a2.settings.max_seq_len,
                model_dir: Some(a2.settings.model_dir.clone()),
                thinking_mode: Some(a2.settings.thinking_mode),
                reasoning_defaults: a2.settings.reasoning_defaults.clone(),
            };
            request::render(&v, &d, &a2.tok)
        })
        .await;
        return match res {
            Ok(Ok(r)) => json_resp(
                200,
                serde_json::json!({"tokens": r.prompt_ids, "count": r.prompt_ids.len(), "max_model_len": a.settings.max_seq_len}).to_string(),
            ),
            Ok(Err(e)) => json_resp(e.status, e.json()),
            Err(_) => json_resp(500, ApiError::bad("render panicked").json()),
        };
    }
    let Some(text) = v.get("prompt").and_then(|x| x.as_str()) else {
        return json_resp(400, ApiError::bad("'prompt' or 'messages' required").json());
    };
    match a.tok.encode(text, add) {
        Ok(ids) => json_resp(200, serde_json::json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len}).to_string()),
        Err(e) => json_resp(400, ApiError::bad(format!("tokenizer: {e:#}")).json()),
    }
}

async fn detokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let Some(arr) = v.get("tokens").and_then(|x| x.as_array()) else {
        return json_resp(400, ApiError::bad("'tokens' array required").json());
    };
    let mut ids = Vec::with_capacity(arr.len());
    for t in arr {
        let Some(u) = t.as_u64() else {
            return json_resp(400, ApiError::bad("token id must be integer").json());
        };
        ids.push(u as u32);
    }
    match a.tok.decode(&ids, true) {
        Ok(s) => json_resp(200, serde_json::json!({"prompt": s}).to_string()),
        Err(e) => json_resp(400, ApiError::bad(format!("tokenizer: {e:#}")).json()),
    }
}

fn scrub_deltas(sc: Option<&mut crate::tool_scrub::Scrubber>, ds: Vec<o::Delta>) -> Vec<o::Delta> {
    let Some(sc) = sc else { return ds };
    let mut out = Vec::with_capacity(ds.len() + 2);
    for d in ds {
        match d {
            o::Delta::Reasoning(t) => {
                let s = sc.push_reasoning(&t).into_owned();
                if !s.is_empty() { out.push(o::Delta::Reasoning(s)); }
            }
            o::Delta::Content(t) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
                let s = sc.push_content(&t).into_owned();
                if !s.is_empty() { out.push(o::Delta::Content(s)); }
            }
            o::Delta::Call { index, id, name, arguments } => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
                let c = sc.finish_content("");
                if !c.is_empty() { out.push(o::Delta::Content(c)); }
                let arguments = sc.scrub_full(&arguments).into_owned();
                out.push(o::Delta::Call { index, id, name, arguments });
            }
        }
    }
    out
}

fn scrub_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<o::Delta> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
    let c = sc.finish_content("");
    if !c.is_empty() { out.push(o::Delta::Content(c)); }
    out
}

fn log_tool_trace(turn: Option<&crate::tool_trace::Turn>, raw_bytes: &[u8], raw_deltas: &[o::Delta], finish: &str) {
    let Some(turn) = turn else { return };
    let raw = String::from_utf8_lossy(raw_bytes);
    let after = raw.rsplit_once("to=user<|message|>").map_or(raw.as_ref(), |x| x.1);
    let mut content = String::new();
    let mut calls = Vec::new();
    for d in raw_deltas {
        match d {
            o::Delta::Content(s) => content.push_str(s),
            o::Delta::Call { id, name, arguments, .. } => calls.push(crate::tokenizer::ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::tokenizer::FunctionCall { name: name.clone(), arguments: arguments.clone() },
            }),
            o::Delta::Reasoning(_) => {}
        }
    }
    crate::tool_trace::log(turn, &raw, after, Some(&content), &calls, finish);
}

fn make_muse_think_budget(
    cap: usize,
    enable_thinking: bool,
    tok: &QwenTokenizer,
    prompt_ids: &[u32],
) -> Option<crate::think_budget::ThinkBudget> {
    if cap == 0 || !enable_thinking {
        return None;
    }
    let mk = crate::think_budget::Markers::from_pair(
        |s| tok.encode(s, false).ok(),
        "to=self<|message|>",
        "<|eom|><|start|>assistant to=user<|message|>",
        crate::think_budget::reasoning_cfg(),
    )?;
    crate::metrics::think_budget_applied();
    Some(crate::think_budget::ThinkBudget::new(cap, mk, prompt_ids))
}

async fn chat(State(a): State<Arc<App>>, headers: axum::http::HeaderMap, body: String) -> Response {
    if !a.forward.alive() || !crate::server::engine_ok() {
        return crate::server::engine_unavailable();
    }
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    if let Err(msg) = crate::request_opts::validate_n(&v) {
        return json_resp(400, ApiError::bad(msg).json());
    }
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = v.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
    let samp = match crate::request_opts::parse_sampling(&v, a.settings.temperature, a.settings.top_p, a.settings.top_k) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let (temperature, top_p, top_k, min_p, repetition_penalty, frequency_penalty, presence_penalty, seed) = (
        samp.temperature, samp.top_p, samp.top_k, samp.min_p,
        samp.repetition_penalty, samp.frequency_penalty, samp.presence_penalty, samp.seed,
    );
    crate::request_opts::note_top_k_shortlist(top_k, 64, "Muse-Glimmer-1.5-30B");
    let stops = match parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return json_resp(e.status, e.json()),
    };
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let lp_req = match crate::request_opts::parse_chat_logprobs(&v) {
        Ok(l) => l,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&v);
    let otel_req = if stream {
        a.otel.as_ref().map(|sink| {
            let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
            sink.open_from_json(sid, &v, &req_id).1
        })
    } else {
        None
    };

    let rf_val = crate::request_opts::resolve_schema_input(&v);
    let a_prep = a.clone();
    let prep = tokio::task::spawn_blocking(move || -> Result<(request::Rendered, Vec<u16>, Vec<i32>, String), ApiError> {
        let d = Defaults {
            max_seq_len: a_prep.settings.max_seq_len,
            model_dir: Some(a_prep.settings.model_dir.clone()),
            thinking_mode: Some(a_prep.settings.thinking_mode),
            reasoning_defaults: a_prep.settings.reasoning_defaults.clone(),
        };
        let mut rendered = request::render(&v, &d, &a_prep.tok)?;
        if rendered.media.is_empty() {
            return Ok((rendered, Vec::new(), Vec::new(), String::new()));
        }
        let vrt = a_prep.vision.as_ref().ok_or_else(|| {
            ApiError::bad("multimodal content passed, but this model checkpoint has no vision weights")
                .code("unsupported_media")
        })?;
        let (expanded, vis_embs, vis_rows, vl_key) = vrt
            .expand_and_encode(&rendered, &a_prep.tok)
            .map_err(|e| ApiError::bad(format!("vision encode failed: {e:#}")).code("invalid_media"))?;
        rendered.prompt_ids = expanded;
        Ok((rendered, vis_embs, vis_rows, vl_key))
    })
    .await;
    let (rendered, vis_embs, vis_rows, vl_key) = match prep {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return json_resp(e.status, e.json()),
        Err(_) => return json_resp(500, ApiError::bad("request render/vision panicked").json()),
    };

    let prompt_tokens = rendered.prompt_ids.len();
    if prompt_tokens + 1 > a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad(format!("prompt of {prompt_tokens} tokens exceeds max_seq_len {}", a.settings.max_seq_len))
                .code("context_length_exceeded")
                .json(),
        );
    }
    let room = a.settings.max_seq_len.saturating_sub(prompt_tokens).max(1);
    let max_new = req_max.unwrap_or(room).min(room);
    let think_budget_cap = crate::think_budget::resolve_request_budget(
        max_new,
        rendered.think_budget_choice.resolve(None),
        rendered.enable_thinking,
    );
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let model_name = a.settings.model_name.clone();
    let trace_turn = if trace_ctx {
        crate::tool_trace::capture(
            &rendered.prompt_text,
            serde_json::json!({
                "family": "muse_glimmer", "model": model_name, "stream": stream,
                "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
                "thinking": rendered.enable_thinking, "tools_offered": rendered.tools_offered,
            }),
        )
    } else {
        None
    };

    let req_schema = crate::json_schema::compile_request_schema(rf_val.as_ref(), &a.tok, false, None);
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema_mask = req_schema.mask;

    if !stream {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
            let mut asm = Assembler::with_preamble(
                &a2.tok,
                &rendered.assistant_preamble,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
                stops,
            );
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut raw_bytes = Vec::new();
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut deltas = Vec::new();
            let lp_sink = want_lp.then(|| Arc::new(std::sync::Mutex::new(std::collections::VecDeque::<crate::request_opts::TokenLogprob>::new())));
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut job = Job::from_rendered(&rendered, a2.settings.eos_ids.clone(), max_new, temperature, top_p, top_k, seed);
            job.vis_embs = vis_embs;
            job.vis_rows = vis_rows;
            job.vl_key = vl_key;
            job.min_tokens = min_tokens;
            job.ignore_eos = ignore_eos;
            job.min_p = min_p;
            job.repetition_penalty = repetition_penalty;
            job.frequency_penalty = frequency_penalty;
            job.presence_penalty = presence_penalty;
            job.schema = schema_mask;
            job.logprobs = logprobs;
            job.logprobs_sink = lp_sink.clone();
            if let Some(b) = think_budget_cap {
                if b == 0 {
                    job.enable_thinking = false;
                    crate::metrics::think_budget_applied();
                } else {
                    job.think_budget = make_muse_think_budget(b, job.enable_thinking, &a2.tok, &rendered.prompt_ids);
                }
            }
            let (end, spec) = a2.forward.run(job, &mut |id| {
                let tok_lp = lp_sink.as_ref().and_then(|s| s.lock().ok()?.pop_front());
                if want_lp && !a2.settings.eos_ids.contains(&id) {
                    if let Some(lp) = tok_lp {
                        pending_lps.push(lp);
                    }
                }
                if trace_turn.is_some() {
                    raw_bytes.extend_from_slice(&a2.tok.token_bytes(id, false));
                }
                let ds = asm.push(id);
                for d in &ds {
                    match d {
                        o::Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                            content_lps.append(&mut pending_lps);
                        }
                        o::Delta::Reasoning(_) | o::Delta::Call { .. } => {
                            pending_lps.clear();
                        }
                        _ => {}
                    }
                }
                deltas.extend(ds);
                if asm.stopped() {
                    return false;
                }
                if !a2.settings.eos_ids.contains(&id) {
                    if let Some(d) = loop_det.as_mut() {
                        if d.feed(id) {
                            let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!(
                                "muse_glimmer loop_detected ({req_id}): stopped after {} tokens (period={period})",
                                d.total()
                            ));
                            looped = true;
                            return false;
                        }
                    }
                }
                true
            })?;
            let end = if looped { End::LoopDetected } else if asm.stopped() { End::Stop } else { end };
            let tail = asm.finish();
            for d in &tail {
                if matches!(d, o::Delta::Content(_)) && want_lp && !pending_lps.is_empty() {
                    content_lps.append(&mut pending_lps);
                } else if matches!(d, o::Delta::Reasoning(_) | o::Delta::Call { .. }) {
                    pending_lps.clear();
                }
            }
            deltas.extend(tail);
            log_tool_trace(trace_turn.as_ref(), &raw_bytes, &deltas, o::finish_reason(end, asm.calls()));
            let mut served = scrub_deltas(scrubber.as_mut(), deltas);
            served.extend(scrub_tail(scrubber.as_mut()));
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            let lp_json = want_lp.then(|| crate::request_opts::chat_logprobs_json(&content_lps, |tid| a2.tok.token_bytes(tid, false)));
            Ok(o::chat_json_with_spec_lp(&req_id, created, &model_name, &served, end, prompt_tokens, asm.tokens, spec, lp_json))
        })
        .await;
        match res {
            Ok(Ok(j)) => {
                let mut r = json_resp(200, j.to_string());
                crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
                r
            }
            Ok(Err(e)) => {
                if !a.forward.alive() || !crate::server::engine_ok() || crate::server::sticky_cuda_error(&e) {
                    crate::server::engine_unavailable()
                } else {
                    json_resp(500, ApiError::bad(format!("{e:#}")).json())
                }
            }
            Err(_) => json_resp(500, ApiError::bad("generation panicked").json()),
        }
    } else {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let a2 = a.clone();
        let role = o::role_chunk(&req_id, created, &model_name);
        if let Some(ot) = otel_req.as_ref() {
            ot.start(crate::otel::sse_json(&role));
        }
        let _ = tx.try_send(role);
        tokio::task::spawn_blocking(move || {
            let mut asm = Assembler::with_preamble(
                &a2.tok,
                &rendered.assistant_preamble,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
                stops,
            );
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut raw_bytes = Vec::new();
            let mut trace_deltas = Vec::new();
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let lp_sink = want_lp.then(|| Arc::new(std::sync::Mutex::new(std::collections::VecDeque::<crate::request_opts::TokenLogprob>::new())));
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut job = Job::from_rendered(&rendered, a2.settings.eos_ids.clone(), max_new, temperature, top_p, top_k, seed);
            job.vis_embs = vis_embs;
            job.vis_rows = vis_rows;
            job.vl_key = vl_key;
            job.min_tokens = min_tokens;
            job.ignore_eos = ignore_eos;
            job.min_p = min_p;
            job.repetition_penalty = repetition_penalty;
            job.frequency_penalty = frequency_penalty;
            job.presence_penalty = presence_penalty;
            job.schema = schema_mask;
            job.logprobs = logprobs;
            job.logprobs_sink = lp_sink.clone();
            if let Some(b) = think_budget_cap {
                if b == 0 {
                    job.enable_thinking = false;
                    crate::metrics::think_budget_applied();
                } else {
                    job.think_budget = make_muse_think_budget(b, job.enable_thinking, &a2.tok, &rendered.prompt_ids);
                }
            }
            let (end, spec, err_msg) = match a2.forward.run(job, &mut |id| {
                let tok_lp = lp_sink.as_ref().and_then(|s| s.lock().ok()?.pop_front());
                if want_lp && !a2.settings.eos_ids.contains(&id) {
                    if let Some(lp) = tok_lp {
                        pending_lps.push(lp);
                    }
                }
                if trace_turn.is_some() {
                    raw_bytes.extend_from_slice(&a2.tok.token_bytes(id, false));
                }
                let raw_ds = asm.push(id);
                if trace_turn.is_some() {
                    trace_deltas.extend(raw_ds.iter().cloned());
                }
                for d in scrub_deltas(scrubber.as_mut(), raw_ds) {
                    let chunk_lp = match &d {
                        o::Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                            let items = std::mem::take(&mut pending_lps);
                            Some(crate::request_opts::chat_logprobs_json(&items, |tid| a2.tok.token_bytes(tid, false)))
                        }
                        o::Delta::Reasoning(_) | o::Delta::Call { .. } => {
                            pending_lps.clear();
                            None
                        }
                        _ => None,
                    };
                    let frame = o::delta_chunk_lp(&req_id, created, &model_name, &d, chunk_lp);
                    if let Some(ot) = otel_req.as_ref() {
                        ot.delta(crate::otel::sse_json(&frame));
                    }
                    if tx.blocking_send(frame).is_err() {
                        return false;
                    }
                }
                if asm.stopped() {
                    return false;
                }
                if !a2.settings.eos_ids.contains(&id) {
                    if let Some(d) = loop_det.as_mut() {
                        if d.feed(id) {
                            let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!(
                                "muse_glimmer loop_detected ({req_id}): stopped after {} tokens (period={period})",
                                d.total()
                            ));
                            looped = true;
                            return false;
                        }
                    }
                }
                true
            }) {
                Ok(v) => (v.0, v.1, None),
                Err(e) => {
                    let msg = format!("{e:#}");
                    crate::boot_report::warn(&format!("muse_glimmer stream error ({req_id}): {msg}"));
                    (End::Stop, Default::default(), Some(msg))
                }
            };
            let end = if looped { End::LoopDetected } else if asm.stopped() { End::Stop } else { end };
            let raw_fin = asm.finish();
            if trace_turn.is_some() {
                trace_deltas.extend(raw_fin.iter().cloned());
            }
            let mut fin_ds = scrub_deltas(scrubber.as_mut(), raw_fin);
            fin_ds.extend(scrub_tail(scrubber.as_mut()));
            for d in fin_ds {
                let chunk_lp = match &d {
                    o::Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                        let items = std::mem::take(&mut pending_lps);
                        Some(crate::request_opts::chat_logprobs_json(&items, |tid| a2.tok.token_bytes(tid, false)))
                    }
                    o::Delta::Reasoning(_) | o::Delta::Call { .. } => {
                        pending_lps.clear();
                        None
                    }
                    _ => None,
                };
                let frame = o::delta_chunk_lp(&req_id, created, &model_name, &d, chunk_lp);
                if let Some(ot) = otel_req.as_ref() {
                    ot.delta(crate::otel::sse_json(&frame));
                }
                let _ = tx.blocking_send(frame);
            }
            log_tool_trace(trace_turn.as_ref(), &raw_bytes, &trace_deltas, o::finish_reason(end, asm.calls()));
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            if let Some(msg) = err_msg {
                let _ = tx.blocking_send(format!("data: {}\n\n", crate::server::sse_error_event(&msg)));
            }
            let fin = o::finish_chunk(&req_id, created, &model_name, end, asm.calls());
            if let Some(ot) = otel_req.as_ref() {
                ot.end(crate::otel::sse_json(&fin));
            }
            let _ = tx.blocking_send(fin);
            if include_usage {
                let _ = tx.blocking_send(o::usage_chunk_with_spec(&req_id, created, &model_name, prompt_tokens, asm.tokens, spec));
            }
            let _ = tx.blocking_send(o::DONE.to_string());
        });

        let body_stream = async_stream::stream! {
            while let Some(chunk) = rx.recv().await {
                yield Ok::<_, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.headers_mut().insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}

async fn completions(State(a): State<Arc<App>>, body: String) -> Response {
    if !a.forward.alive() || !crate::server::engine_ok() {
        return crate::server::engine_unavailable();
    }
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    if !v.is_object() {
        return json_resp(400, ApiError::bad("request body must be a JSON object").json());
    }
    if let Err(msg) = crate::request_opts::validate_n(&v) {
        return json_resp(400, ApiError::bad(msg).json());
    }
    let echo = matches!(v.get("echo"), Some(Value::Bool(true)));
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = v.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
    let samp = match crate::request_opts::parse_sampling(&v, a.settings.temperature, a.settings.top_p, a.settings.top_k) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let (temperature, top_p, top_k, min_p, repetition_penalty, frequency_penalty, presence_penalty, seed) = (
        samp.temperature, samp.top_p, samp.top_k, samp.min_p,
        samp.repetition_penalty, samp.frequency_penalty, samp.presence_penalty, samp.seed,
    );
    crate::request_opts::note_top_k_shortlist(top_k, 64, "Muse-Glimmer-1.5-30B");
    let think_budget_cap = match crate::request_opts::parse_budget_choice(v.get("thinking_token_budget"), "thinking_token_budget", true)
        .and_then(|c| Ok(c.or_else_choice(crate::request_opts::parse_budget_choice(v.get("think_budget"), "think_budget", true)?)))
    {
        Ok(c) => c.resolve(None),
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let stops = match parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return json_resp(e.status, e.json()),
    };
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens.or(Some(16)), false) {
        Ok(Some(m)) => m,
        Ok(None) => a.settings.max_seq_len,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let lp_req = match crate::request_opts::parse_completion_logprobs(&v) {
        Ok(l) => l,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let (mut prompt_ids, mut echo_text) = match v.get("prompt") {
        Some(Value::String(s)) => match a.tok.encode(s, true) {
            Ok(ids) => (ids, echo.then(|| s.clone())),
            Err(e) => return json_resp(400, ApiError::bad(format!("tokenizer: {e:#}")).json()),
        },
        Some(Value::Array(items)) => {
            let vocab = a.tok.vocab_size();
            let mut ids = Vec::with_capacity(items.len());
            for it in items {
                match it.as_u64() {
                    Some(id) if (id as usize) < vocab => ids.push(id as u32),
                    _ => return json_resp(400, ApiError::bad(format!("'prompt' ids must be integers in [0, {vocab})")).json()),
                }
            }
            let et = if echo { Some(a.tok.decode(&ids, false).unwrap_or_default()) } else { None };
            (ids, et)
        }
        _ => return json_resp(400, ApiError::bad("'prompt' must be a string or a list of token ids").json()),
    };
    match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        Ok(0) => {}
        Ok(_) => {
            if echo {
                echo_text = Some(a.tok.decode(&prompt_ids, false).unwrap_or_default());
            }
        }
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    }
    if prompt_ids.is_empty() {
        return json_resp(400, ApiError::bad("the prompt is empty").json());
    }
    if prompt_ids.len() + 1 > a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad(format!("prompt of {} tokens exceeds max_seq_len {}", prompt_ids.len(), a.settings.max_seq_len))
                .code("context_length_exceeded")
                .json(),
        );
    }
    let prompt_tokens = prompt_ids.len();
    let max_new = req_max.min(a.settings.max_seq_len.saturating_sub(prompt_tokens).max(1));
    let think_budget_cap = crate::think_budget::resolve_request_budget(max_new, think_budget_cap, true);
    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let model_name = a.settings.model_name.clone();

    let rf_val = crate::request_opts::resolve_schema_input(&v);
    let req_schema = crate::json_schema::compile_request_schema(rf_val.as_ref(), &a.tok, false, None);
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema_mask = req_schema.mask;

    if !stream {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
            let mut dec = a2.tok.stream_decoder();
            let mut matcher = o::StopMatcher::new(stops);
            let mut loop_det = a2.settings.loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut tokens = 0usize;
            let mut full_text = echo_text.unwrap_or_default();
            let start_char_off = full_text.chars().count();
            let lp_sink = want_lp.then(|| Arc::new(std::sync::Mutex::new(std::collections::VecDeque::<crate::request_opts::TokenLogprob>::new())));
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut all_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let think_budget = think_budget_cap.and_then(|b| make_muse_think_budget(b, true, &a2.tok, &prompt_ids));
            let job = Job {
                prompt: prompt_ids,
                vis_embs: Vec::new(),
                vis_rows: Vec::new(),
                vl_key: String::new(),
                assistant_preamble: String::new(),
                prompt_ends_with_user_header: true,
                eos: a2.settings.eos_ids.clone(),
                max_new,
                min_tokens,
                ignore_eos,
                temperature,
                top_p,
                min_p,
                top_k,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
                enable_thinking: true,
                think_budget,
                schema: schema_mask,
                logprobs,
                logprobs_sink: lp_sink.clone(),
            };
            let (end, spec) = a2.forward.run(job, &mut |id| {
                tokens += 1;
                let tok_lp = lp_sink.as_ref().and_then(|s| s.lock().ok()?.pop_front());
                if crate::muse_glimmer::chat::special::is_stop_token(id, &a2.settings.eos_ids)
                    && crate::request_opts::eos_stop_allowed(tokens - 1, min_tokens, ignore_eos)
                {
                    return false;
                }
                if want_lp {
                    if let Some(lp) = tok_lp {
                        pending_lps.push(lp);
                    }
                }
                let piece = dec.push(id);
                let out = matcher.push(&piece);
                if !out.is_empty() {
                    full_text.push_str(&out);
                    if want_lp {
                        all_lps.append(&mut pending_lps);
                    }
                }
                if matcher.stopped {
                    return false;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(id) {
                        looped = true;
                        return false;
                    }
                }
                true
            })?;
            let end = if looped { End::LoopDetected } else if matcher.stopped { End::Stop } else { end };
            let tail = matcher.finish();
            if !tail.is_empty() {
                full_text.push_str(&tail);
                if want_lp {
                    all_lps.append(&mut pending_lps);
                }
            }
            m::add(&m::TOKENS_OUT, tokens as u64);
            let lp_json = want_lp.then(|| crate::request_opts::completion_logprobs_json_ex(&all_lps, start_char_off, |tid| a2.tok.token_bytes(tid, false), as_token_ids));
            Ok(o::text_completion_json_lp(&req_id, created, &model_name, &full_text, end, prompt_tokens, tokens, spec, lp_json))
        })
        .await;
        match res {
            Ok(Ok(j)) => {
                let mut r = json_resp(200, j.to_string());
                crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
                r
            }
            Ok(Err(e)) => {
                if !a.forward.alive() || !crate::server::engine_ok() || crate::server::sticky_cuda_error(&e) {
                    crate::server::engine_unavailable()
                } else {
                    json_resp(500, ApiError::bad(format!("{e:#}")).json())
                }
            }
            Err(_) => json_resp(500, ApiError::bad("generation panicked").json()),
        }
    } else {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let a2 = a.clone();
        tokio::task::spawn_blocking(move || {
            let mut dec = a2.tok.stream_decoder();
            let mut matcher = o::StopMatcher::new(stops);
            let mut loop_det = a2.settings.loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut tokens = 0usize;
            let mut lp_char_off = 0usize;
            if let Some(et) = echo_text {
                lp_char_off = et.chars().count();
                if !et.is_empty() {
                    let _ = tx.blocking_send(o::text_delta_chunk(&req_id, created, &model_name, &et));
                }
            }
            let lp_sink = want_lp.then(|| Arc::new(std::sync::Mutex::new(std::collections::VecDeque::<crate::request_opts::TokenLogprob>::new())));
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let think_budget = think_budget_cap.and_then(|b| make_muse_think_budget(b, true, &a2.tok, &prompt_ids));
            let job = Job {
                prompt: prompt_ids,
                vis_embs: Vec::new(),
                vis_rows: Vec::new(),
                vl_key: String::new(),
                assistant_preamble: String::new(),
                prompt_ends_with_user_header: true,
                eos: a2.settings.eos_ids.clone(),
                max_new,
                min_tokens,
                ignore_eos,
                temperature,
                top_p,
                min_p,
                top_k,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
                enable_thinking: true,
                think_budget,
                schema: schema_mask,
                logprobs,
                logprobs_sink: lp_sink.clone(),
            };
            let (end, spec, err_msg) = match a2.forward.run(job, &mut |id| {
                tokens += 1;
                let tok_lp = lp_sink.as_ref().and_then(|s| s.lock().ok()?.pop_front());
                if crate::muse_glimmer::chat::special::is_stop_token(id, &a2.settings.eos_ids)
                    && crate::request_opts::eos_stop_allowed(tokens - 1, min_tokens, ignore_eos)
                {
                    return false;
                }
                if want_lp {
                    if let Some(lp) = tok_lp {
                        pending_lps.push(lp);
                    }
                }
                let piece = dec.push(id);
                let out = matcher.push(&piece);
                if !out.is_empty() {
                    let lpv = if want_lp && !pending_lps.is_empty() {
                        let items = std::mem::take(&mut pending_lps);
                        let v = crate::request_opts::completion_logprobs_json_ex(&items, lp_char_off, |tid| a2.tok.token_bytes(tid, false), as_token_ids);
                        lp_char_off += out.chars().count();
                        Some(v)
                    } else {
                        None
                    };
                    if tx.blocking_send(o::text_delta_chunk_lp(&req_id, created, &model_name, &out, lpv)).is_err() {
                        return false;
                    }
                }
                if matcher.stopped {
                    return false;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(id) {
                        looped = true;
                        return false;
                    }
                }
                true
            }) {
                Ok(v) => (v.0, v.1, None),
                Err(e) => {
                    let msg = format!("{e:#}");
                    crate::boot_report::warn(&format!("muse_glimmer completions stream error ({req_id}): {msg}"));
                    (End::Stop, Default::default(), Some(msg))
                }
            };
            let end = if looped { End::LoopDetected } else if matcher.stopped { End::Stop } else { end };
            let rem = matcher.finish();
            if !rem.is_empty() {
                let lpv = if want_lp && !pending_lps.is_empty() {
                    let items = std::mem::take(&mut pending_lps);
                    Some(crate::request_opts::completion_logprobs_json_ex(&items, lp_char_off, |tid| a2.tok.token_bytes(tid, false), as_token_ids))
                } else {
                    None
                };
                let _ = tx.blocking_send(o::text_delta_chunk_lp(&req_id, created, &model_name, &rem, lpv));
            }
            m::add(&m::TOKENS_OUT, tokens as u64);
            if let Some(msg) = err_msg {
                let _ = tx.blocking_send(format!("data: {}\n\n", crate::server::sse_error_event(&msg)));
            }
            let _ = tx.blocking_send(o::text_finish_chunk(&req_id, created, &model_name, end));
            if include_usage {
                let _ = tx.blocking_send(o::text_usage_chunk(&req_id, created, &model_name, prompt_tokens, tokens, spec));
            }
            let _ = tx.blocking_send(o::DONE.to_string());
        });

        let body_stream = async_stream::stream! {
            while let Some(chunk) = rx.recv().await {
                yield Ok::<_, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.headers_mut().insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}
