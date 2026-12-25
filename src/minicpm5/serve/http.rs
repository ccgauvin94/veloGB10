//! `minicpm5::serve::http` — Full OpenAI-compatible axum HTTP server for `MiniCPM5-15B-A2.5B`:
//!   - `POST /v1/chat/completions` (streaming SSE + non-streaming, `reasoning_content`, XML `tool_calls`,
//!     `enable_thinking`, full OpenAI sampling params: `temperature`, `top_p`, `top_k`, `min_p`,
//!     `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop`)
//!   - `POST /v1/completions` (streaming + non-streaming + `echo`)
//!   - `GET  /v1/models` and `GET /v1/models/:id`
//!   - `POST /v1/tokenize` and `POST /v1/detokenize`
//!   - `GET  /health` (real worker liveness -> HTTP 503 if dead)
//!   - `GET  /metrics` (`velogb10_minicpm5_*` Prometheus exposition)

use super::engine::{MiniCpm5GenRequest, MiniCpm5ServeWorker, MiniCpm5StreamEvent};
use super::metrics as m;
use crate::minicpm5::chat::{render_chat_prompt, MiniCpm5ChatMessage, MiniCpm5ToolCall};
use crate::minicpm5::cpu::SamplingParams;
use anyhow::{Context, Result};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct AppState {
    worker: MiniCpm5ServeWorker,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
    default_loop_detect: Option<(usize, usize)>,
    reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
    otel: Option<Arc<crate::otel::OtelSink>>,
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn api_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({
        "error": { "message": msg.into(), "type": "invalid_request_error", "code": status.as_u16() }
    }))).into_response()
}

pub fn serve_http(
    worker: MiniCpm5ServeWorker,
    bind_addr: &str,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
    default_loop_detect: Option<(usize, usize)>,
    reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
    otel_sink: Option<Arc<crate::otel::OtelSink>>,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(4)
        .build()
        .context("build minicpm5 tokio runtime")?;

    let otel_bg = otel_sink.clone();
    let state = AppState {
        worker,
        default_temp,
        default_top_p,
        default_max_tokens,
        default_think_budget,
        default_loop_detect,
        reasoning_defaults,
        otel: otel_sink,
    };

    let app = crate::server::apply_common_shell(
        Router::new()
            .route("/health", get(handle_health))
            .route("/metrics", get(handle_metrics))
            .route("/v1/models", get(handle_models))
            .route("/v1/models/*id", get(handle_model_by_id))
            .route("/v1/tokenize", post(handle_tokenize))
            .route("/tokenize", post(handle_tokenize))
            .route("/v1/detokenize", post(handle_detokenize))
            .route("/detokenize", post(handle_detokenize))
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/v1/completions", post(handle_completions)),
    )
    .with_state(state);

    let addr = bind_addr.to_string();
    rt.block_on(async move {
        if let Some(sink) = otel_bg {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        // ST-SERV-006: TCP_NODELAY prevents 40ms Nagle stalls on streaming SSE deltas!
        axum::serve(listener, app).tcp_nodelay(true).await.context("minicpm5 axum serve")
    })
}

async fn handle_health() -> Response {
    crate::server::health_response(m::WORKER_ALIVE.load(Ordering::Relaxed))
}

async fn handle_metrics() -> Response {
    crate::server::metrics_response(m::render_prometheus())
}

fn mc5_model_card(st: &AppState) -> Value {
    crate::server::model_card(
        &st.worker.model_name,
        unix_secs() as i64,
        "openbmb",
        st.worker.max_seq_len,
    )
}

async fn handle_models(State(st): State<AppState>) -> Response {
    crate::server::models_list_response(mc5_model_card(&st))
}

async fn handle_model_by_id(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &st.worker.model_name, mc5_model_card(&st))
}

async fn handle_tokenize(State(st): State<AppState>, body_str: String) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    if let Some(msgs_val) = body.get("messages").and_then(|x| x.as_array()) {
        let mut messages = Vec::with_capacity(msgs_val.len());
        for mv in msgs_val {
            let role = match mv.get("role").and_then(|x| x.as_str()).unwrap_or("user") {
                "developer" => "system".to_string(),
                "function" => "tool".to_string(),
                other => other.to_string(),
            };
            let content = match mv.get("content") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.as_str().or_else(|| p.get("text").and_then(|t| t.as_str())))
                    .collect::<Vec<_>>()
                    .join(""),
                _ => String::new(),
            };
            let reasoning_content = mv
                .get("reasoning_content")
                .or_else(|| mv.get("reasoning"))
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let tool_calls = mv.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            messages.push(MiniCpm5ChatMessage { role, content, reasoning_content, tool_calls });
        }
        let tc_act = match crate::request_opts::parse_tool_choice(body.get("tool_choice")) {
            Ok(a) => a,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
        };
        let keep_none = crate::request_opts::keep_tools_when_none_enabled();
        let raw_tools = body.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        let tools = if tc_act.is_none() && !keep_none {
            Vec::new()
        } else if let Some(name) = tc_act.named() {
            let filt: Vec<Value> = raw_tools.iter().filter(|t| crate::request_opts::tool_def_name(t) == Some(name)).cloned().collect();
            if filt.is_empty() { raw_tools } else { filt }
        } else {
            raw_tools
        };
        if let Some(line) = tc_act.force_line(!tools.is_empty(), keep_none) {
            if let Some(last) = messages.last_mut() {
                if !last.content.is_empty() {
                    last.content.push_str("\n\n");
                }
                last.content.push_str(&line);
            }
        }
        let resolved = match crate::reasoning_opts::resolve_request(&body, &st.reasoning_defaults, true) {
            Ok(r) => r,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
        };
        let prompt = render_chat_prompt(&messages, &tools, resolved.enable_thinking, true);
        return match st.worker.tokenizer.encode(&prompt, false) {
            Ok(mut ids) => {
                if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, false) {
                    return api_err(StatusCode::BAD_REQUEST, e);
                }
                Json(json!({ "tokens": ids, "count": ids.len(), "max_model_len": st.worker.max_seq_len })).into_response()
            }
            Err(e) => api_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
        };
    }
    let text = body.get("prompt").or_else(|| body.get("text")).and_then(|x| x.as_str()).unwrap_or("");
    let add_sp = body.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tokenizer.encode(text, add_sp) {
        Ok(mut ids) => {
            if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, false) {
                return api_err(StatusCode::BAD_REQUEST, e);
            }
            Json(json!({ "tokens": ids, "count": ids.len(), "max_model_len": st.worker.max_seq_len })).into_response()
        }
        Err(e) => api_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn handle_detokenize(State(st): State<AppState>, body_str: String) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let ids: Vec<u32> = body.get("tokens")
        .and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect())
        .unwrap_or_default();
    let skip = body.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tokenizer.decode(&ids, skip) {
        Ok(text) => Json(json!({ "text": text })).into_response(),
        Err(e) => api_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

fn parse_sampling(body: &Value, st: &AppState) -> Result<(SamplingParams, usize, u64, Vec<String>), String> {
    crate::request_opts::validate_n(body)?;
    let samp = crate::request_opts::parse_sampling(body, st.default_temp, st.default_top_p, 0)?;
    let max_tokens = crate::request_opts::parse_max_tokens(body, Some(st.default_max_tokens), false)?
        .unwrap_or(st.worker.max_seq_len)
        .min(st.worker.max_seq_len);
    let seed = samp.seed.unwrap_or_else(crate::request_opts::random_seed);
    let stops = crate::request_opts::parse_stops(body.get("stop"))?;
    Ok((
        SamplingParams {
            temperature: samp.temperature,
            top_p: samp.top_p,
            top_k: samp.top_k,
            min_p: samp.min_p,
            rep_penalty: samp.repetition_penalty,
            freq_penalty: samp.frequency_penalty,
            pres_penalty: samp.presence_penalty,
        },
        max_tokens.max(1),
        seed,
        stops,
    ))
}

fn format_tool_calls_json_from(calls: &[MiniCpm5ToolCall], base_idx: usize) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            json!({
                "index": base_idx + i,
                "id": tc.id,
                "type": "function",
                "function": { "name": tc.name, "arguments": tc.arguments }
            })
        })
        .collect()
}

fn format_tool_calls_json(calls: &[MiniCpm5ToolCall]) -> Vec<Value> {
    format_tool_calls_json_from(calls, 0)
}

fn resolve_loop_detect(body: &Value, st: &AppState) -> Option<(usize, usize)> {
    match body.get("loop_detect").and_then(|x| x.as_bool()) {
        Some(false) => None,
        Some(true) => Some(st.default_loop_detect.unwrap_or((
            crate::loop_detect::DEFAULT_WINDOW,
            crate::loop_detect::DEFAULT_MIN_REPS,
        ))),
        None => st.default_loop_detect,
    }
}

async fn handle_chat_completions(
    State(st): State<AppState>,
    headers: HeaderMap,
    body_str: String,
) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let Some(msgs_val) = body.get("messages").and_then(|x| x.as_array()).filter(|a| !a.is_empty()) else {
        return api_err(StatusCode::BAD_REQUEST, "missing non-empty `messages` array");
    };
    let mut messages = Vec::with_capacity(msgs_val.len());
    for mv in msgs_val {
        let raw_role = mv.get("role").and_then(|x| x.as_str()).unwrap_or("user");
        let role = match raw_role {
            "developer" => "system".to_string(),
            "function" => "tool".to_string(),
            other => other.to_string(),
        };
        let content = match mv.get("content") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut s = String::new();
                for p in parts {
                    if let Some(st_txt) = p.as_str() {
                        s.push_str(st_txt);
                        continue;
                    }
                    let ptype = p.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    if !matches!(ptype, "" | "text" | "input_text" | "output_text") {
                        return api_err(
                            StatusCode::BAD_REQUEST,
                            format!("MiniCPM5 is text-only: unsupported content part type '{ptype}'"),
                        );
                    }
                    if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        s.push_str(t);
                    }
                }
                s
            }
            Some(_) => return api_err(StatusCode::BAD_REQUEST, "invalid message `content` field"),
        };
        let reasoning_content = mv
            .get("reasoning_content")
            .or_else(|| mv.get("reasoning"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        let tool_calls = mv.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        messages.push(MiniCpm5ChatMessage { role, content, reasoning_content, tool_calls });
    }
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&body) {
        Ok(m) => m,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&body) {
        Ok(b) => b,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let tc_act = match crate::request_opts::parse_tool_choice(body.get("tool_choice")) {
        Ok(a) => a,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let raw_tools = body.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
    let tools = if tc_act.is_none() && !keep_none {
        Vec::new()
    } else if let Some(name) = tc_act.named() {
        let filt: Vec<Value> = raw_tools.iter().filter(|t| crate::request_opts::tool_def_name(t) == Some(name)).cloned().collect();
        if filt.is_empty() { raw_tools } else { filt }
    } else {
        raw_tools
    };
    if let Some(line) = tc_act.force_line(!tools.is_empty(), keep_none) {
        if let Some(last) = messages.last_mut() {
            if !last.content.is_empty() {
                last.content.push_str("\n\n");
            }
            last.content.push_str(&line);
        }
    }
    let max_calls = if body.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        Some(1usize)
    } else {
        None
    };
    let resolved = match crate::reasoning_opts::resolve_request(&body, &st.reasoning_defaults, true) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let enable_thinking = resolved.enable_thinking;
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);

    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(body.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&body);

    let schema_in = crate::request_opts::resolve_schema_input(&body);
    let req_schema = if schema_in.is_some() {
        let vt = st.worker.tokenizer.vocab_table();
        crate::json_schema::compile_request_schema_for_vocab(
            schema_in.as_ref(),
            &vt,
            enable_thinking,
            st.worker.tokenizer.special.think_close,
        )
    } else {
        crate::json_schema::RequestSchema::default()
    };
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();

    let prompt = render_chat_prompt(&messages, &tools, enable_thinking, true);
    let turn_trace = if trace_ctx {
        crate::tool_trace::capture(&prompt, json!({ "model": st.worker.model_name }))
    } else {
        None
    };
    // ST-SERV-006: Offload large prompts (>= 16 KiB) to spawn_blocking so tokio never stalls active SSE streams!
    let mut prompt_ids = if prompt.len() >= 16_384 {
        let tok_c = st.worker.tokenizer.clone();
        match tokio::task::spawn_blocking(move || tok_c.encode(&prompt, false)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
            Err(e) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("tokenize task failed: {e}")),
        }
    } else {
        match st.worker.tokenizer.encode(&prompt, false) {
            Ok(ids) => ids,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
        }
    };
    if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        return api_err(StatusCode::BAD_REQUEST, e);
    }

    let (sampling, max_tokens, seed, stop_strings) = match parse_sampling(&body, &st) {
        Ok(x) => x,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let lp_req = match crate::request_opts::parse_chat_logprobs(&body) {
        Ok(l) => l,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let think_budget = crate::think_budget::resolve_request_budget(
        max_tokens,
        resolved.budget_choice.resolve(st.default_think_budget),
        enable_thinking,
    );
    let loop_detect = resolve_loop_detect(&body, &st);
    let req_id = format!("chatcmpl-mc5-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let otel_req = st.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &body, &req_id).1
    });
    let cancelled = Arc::new(AtomicBool::new(false));
    let req = MiniCpm5GenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        max_tokens,
        min_tokens,
        ignore_eos,
        sampling,
        seed,
        stop_strings,
        is_chat: true,
        prompt_started_in_think: enable_thinking,
        think_budget,
        max_calls,
        schema: req_schema.mask,
        loop_detect,
        logprobs,
        cancelled: cancelled.clone(),
    };

    let mut rx = match st.worker.submit(req) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")),
    };
    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        let tok_bg = st.worker.tokenizer.clone();
        let s = async_stream::stream! {
            let _cancel_on_drop = CancelGuard(cancelled);
            let mut scrubber = scrub_msgs
                .as_ref()
                .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
            let mut raw_reasoning = String::new();
            let mut raw_content = String::new();
            let mut raw_calls: Vec<crate::tokenizer::ToolCall> = Vec::new();
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut next_tool_idx = 0usize;
            let mut saw_tool_calls = false;

            let role_chunk_str = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }]
            }).to_string();
            if let Some(ref ot) = otel_req {
                ot.start(&role_chunk_str);
            }
            yield Ok::<Event, Infallible>(Event::default().data(role_chunk_str));

            loop {
                match rx.recv().await {
                    Some(MiniCpm5StreamEvent::Logprob(tlp)) => {
                        if want_lp {
                            pending_lps.push(tlp);
                        }
                    }
                    Some(MiniCpm5StreamEvent::Delta(mut d)) => {
                        if turn_trace.is_some() {
                            raw_reasoning.push_str(&d.reasoning);
                            raw_content.push_str(&d.content);
                            for tc in &d.tool_calls {
                                raw_calls.push(crate::tokenizer::ToolCall {
                                    id: tc.id.clone(),
                                    kind: "function".into(),
                                    function: crate::tokenizer::FunctionCall {
                                        name: tc.name.clone(),
                                        arguments: tc.arguments.clone(),
                                    },
                                });
                            }
                        }
                        let mut delta = serde_json::Map::new();
                        let mut lp_chunk_val: Option<Value> = None;
                        if !d.reasoning.is_empty() {
                            pending_lps.clear();
                            let out = match scrubber.as_mut() {
                                Some(sc) => sc.push_reasoning(&d.reasoning).into_owned(),
                                None => d.reasoning,
                            };
                            if !out.is_empty() {
                                delta.insert("reasoning_content".into(), json!(out));
                            }
                        }
                        if !d.content.is_empty() {
                            if let Some(sc) = scrubber.as_mut() {
                                let r_tail = sc.finish_reasoning("");
                                if !r_tail.is_empty() {
                                    let prev = delta.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
                                    delta.insert("reasoning_content".into(), json!(format!("{prev}{r_tail}")));
                                }
                            }
                            let out = match scrubber.as_mut() {
                                Some(sc) => sc.push_content(&d.content).into_owned(),
                                None => d.content,
                            };
                            if want_lp && !pending_lps.is_empty() {
                                let items = std::mem::take(&mut pending_lps);
                                lp_chunk_val = Some(crate::request_opts::chat_logprobs_json(&items, |id| {
                                    tok_bg.decode_single_token(id).into_bytes()
                                }));
                            }
                            if !out.is_empty() {
                                delta.insert("content".into(), json!(out));
                            }
                        }
                        if !d.tool_calls.is_empty() {
                            pending_lps.clear();
                            if let Some(sc) = scrubber.as_mut() {
                                let r_tail = sc.finish_reasoning("");
                                if !r_tail.is_empty() {
                                    let prev = delta.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
                                    delta.insert("reasoning_content".into(), json!(format!("{prev}{r_tail}")));
                                }
                                let c_tail = sc.finish_content("");
                                if !c_tail.is_empty() {
                                    let prev = delta.get("content").and_then(Value::as_str).unwrap_or("");
                                    delta.insert("content".into(), json!(format!("{prev}{c_tail}")));
                                }
                                for tc in &mut d.tool_calls {
                                    tc.arguments = sc.scrub_full(&tc.arguments).into_owned();
                                }
                            }
                            saw_tool_calls = true;
                            let arr = format_tool_calls_json_from(&d.tool_calls, next_tool_idx);
                            next_tool_idx += d.tool_calls.len();
                            delta.insert("tool_calls".into(), Value::Array(arr));
                        }
                        if !delta.is_empty() {
                            let mut choice = json!({ "index": 0, "delta": Value::Object(delta), "finish_reason": null });
                            if let Some(lpv) = lp_chunk_val {
                                choice["logprobs"] = lpv;
                            }
                            let chunk_str = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [choice]
                            }).to_string();
                            if let Some(ref ot) = otel_req {
                                ot.delta(&chunk_str);
                            }
                            yield Ok::<Event, Infallible>(Event::default().data(chunk_str));
                        }
                    }
                    Some(MiniCpm5StreamEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens }) => {
                        if let Some(sc) = scrubber.as_mut() {
                            let mut tail_delta = serde_json::Map::new();
                            let r_tail = sc.finish_reasoning("");
                            if !r_tail.is_empty() {
                                tail_delta.insert("reasoning_content".into(), json!(r_tail));
                            }
                            let c_tail = sc.finish_content("");
                            if !c_tail.is_empty() {
                                tail_delta.insert("content".into(), json!(c_tail));
                            }
                            if !tail_delta.is_empty() {
                                let t_str = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{ "index": 0, "delta": Value::Object(tail_delta), "finish_reason": null }]
                                }).to_string();
                                if let Some(ref ot) = otel_req {
                                    ot.delta(&t_str);
                                }
                                yield Ok::<Event, Infallible>(Event::default().data(t_str));
                            }
                        }
                        let fin = if saw_tool_calls && finish_reason == "stop" {
                            "tool_calls".to_string()
                        } else {
                            finish_reason
                        };
                        if let Some(ref turn) = turn_trace {
                            let raw_all = if raw_reasoning.is_empty() {
                                raw_content.clone()
                            } else {
                                format!("<think>{raw_reasoning}</think>{raw_content}")
                            };
                            crate::tool_trace::log(
                                turn,
                                &raw_all,
                                &raw_content,
                                Some(&raw_content),
                                &raw_calls,
                                &fin,
                            );
                        }
                        let chunk_str = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": fin }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens }
                            }
                        }).to_string();
                        if let Some(ref ot) = otel_req {
                            ot.end(&chunk_str);
                        }
                        yield Ok::<Event, Infallible>(Event::default().data(chunk_str));
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::Error(msg)) => {
                        yield Ok::<Event, Infallible>(Event::default().data(json!({"error": msg}).to_string()));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::RawText(_)) => {}
                    None => break,
                }
            }
        };
        let mut resp = Sse::new(s).keep_alive(KeepAlive::default()).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                MiniCpm5StreamEvent::Logprob(tlp) => {
                    if want_lp {
                        pending_lps.push(tlp);
                    }
                }
                MiniCpm5StreamEvent::Delta(d) => {
                    if !d.reasoning.is_empty() {
                        pending_lps.clear();
                        reasoning.push_str(&d.reasoning);
                    }
                    if !d.content.is_empty() {
                        content.push_str(&d.content);
                        if want_lp {
                            content_lps.append(&mut pending_lps);
                        }
                    }
                    if !d.tool_calls.is_empty() {
                        pending_lps.clear();
                        tool_calls.extend(d.tool_calls);
                    }
                }
                MiniCpm5StreamEvent::Done { finish_reason: fr, prompt_tokens: pt, cached_tokens: cached, completion_tokens: ct } => {
                    finish_reason = if !tool_calls.is_empty() && fr == "stop" { "tool_calls".into() } else { fr };
                    prompt_tokens = pt;
                    cached_tokens = cached;
                    completion_tokens = ct;
                    break;
                }
                MiniCpm5StreamEvent::Error(msg) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, msg),
                MiniCpm5StreamEvent::RawText(_) => {}
            }
        }
        if let Some(ref turn) = turn_trace {
            let raw_all = if reasoning.is_empty() {
                content.clone()
            } else {
                format!("<think>{reasoning}</think>{content}")
            };
            let trace_calls: Vec<crate::tokenizer::ToolCall> = tool_calls
                .iter()
                .map(|tc| crate::tokenizer::ToolCall {
                    id: tc.id.clone(),
                    kind: "function".into(),
                    function: crate::tokenizer::FunctionCall {
                        name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                    },
                })
                .collect();
            crate::tool_trace::log(
                turn,
                &raw_all,
                &content,
                Some(&content),
                &trace_calls,
                &finish_reason,
            );
        }
        if let Some(ref ms) = scrub_msgs {
            let sc = crate::tool_scrub::Scrubber::new(scrub_mode, ms);
            if !reasoning.is_empty() {
                reasoning = sc.scrub_full(&reasoning).into_owned();
            }
            if !content.is_empty() {
                content = sc.scrub_full(&content).into_owned();
            }
            for tc in &mut tool_calls {
                tc.arguments = sc.scrub_full(&tc.arguments).into_owned();
            }
        }
        let content_val = if content.is_empty() && !tool_calls.is_empty() {
            Value::Null
        } else {
            json!(content)
        };
        let mut msg = json!({ "role": "assistant", "content": content_val });
        if !reasoning.is_empty() { msg["reasoning_content"] = json!(reasoning); }
        if !tool_calls.is_empty() { msg["tool_calls"] = Value::Array(format_tool_calls_json(&tool_calls)); }
        let lp_field = if want_lp {
            crate::request_opts::chat_logprobs_json(&content_lps, |id| {
                st.worker.tokenizer.decode_single_token(id).into_bytes()
            })
        } else {
            Value::Null
        };
        let body_json = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "message": msg, "logprobs": lp_field, "finish_reason": finish_reason }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens }
            }
        });
        if let Some(ref ot) = otel_req {
            ot.end(&body_json.to_string());
        }
        let mut resp = Json(body_json).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    }
}

async fn handle_completions(
    State(st): State<AppState>,
    headers: HeaderMap,
    body_str: String,
) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&body) {
        Ok(m) => m,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&body) {
        Ok(b) => b,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let prompt_raw = body.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let echo = body.get("echo").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut prompt_ids = if prompt_raw.len() >= 16_384 {
        let tok_c = st.worker.tokenizer.clone();
        let p_owned = prompt_raw.to_string();
        match tokio::task::spawn_blocking(move || tok_c.encode(&p_owned, true)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
            Err(e) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("tokenize task failed: {e}")),
        }
    } else {
        match st.worker.tokenizer.encode(prompt_raw, true) {
            Ok(ids) => ids,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
        }
    };
    let prompt_owned = match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        Ok(0) => prompt_raw.to_string(),
        Ok(_) => if echo { st.worker.tokenizer.decode(&prompt_ids, false).unwrap_or_default() } else { String::new() },
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let prompt_str = prompt_owned.as_str();
    let (sampling, max_tokens, seed, stop_strings) = match parse_sampling(&body, &st) {
        Ok(x) => x,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let lp_req = match crate::request_opts::parse_completion_logprobs(&body) {
        Ok(l) => l,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&body) {
        Ok(b) => b,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, e),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let schema_in = crate::request_opts::resolve_schema_input(&body);
    let req_schema = if schema_in.is_some() {
        let vt = st.worker.tokenizer.vocab_table();
        crate::json_schema::compile_request_schema_for_vocab(
            schema_in.as_ref(),
            &vt,
            false,
            None,
        )
    } else {
        crate::json_schema::RequestSchema::default()
    };
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let loop_detect = resolve_loop_detect(&body, &st);
    let req_id = format!("cmpl-mc5-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let otel_req = st.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &body, &req_id).1
    });
    let cancelled = Arc::new(AtomicBool::new(false));
    let req = MiniCpm5GenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        max_tokens,
        min_tokens,
        ignore_eos,
        sampling,
        seed,
        stop_strings,
        is_chat: false,
        prompt_started_in_think: false,
        think_budget: crate::think_budget::resolve_request_budget(max_tokens, None, true),
        max_calls: None,
        schema: req_schema.mask,
        loop_detect,
        logprobs,
        cancelled: cancelled.clone(),
    };
    let mut rx = match st.worker.submit(req) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")),
    };
    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        let echo_prefix = if echo && !prompt_str.is_empty() { Some(prompt_str.to_string()) } else { None };
        let include_usage = body.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
        let tok_bg = st.worker.tokenizer.clone();
        let s = async_stream::stream! {
            let _cancel_on_drop = CancelGuard(cancelled);
            let mut ot_started = false;
            let mut char_offset = echo_prefix.as_deref().map_or(0, |s| s.chars().count());
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            if let Some(ep) = echo_prefix {
                let ech = json!({
                    "id": req_id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{ "index": 0, "text": ep, "logprobs": null, "finish_reason": null }]
                }).to_string();
                if let Some(ref ot) = otel_req {
                    ot.start(&ech);
                    ot_started = true;
                }
                yield Ok::<Event, Infallible>(Event::default().data(ech));
            }
            loop {
                match rx.recv().await {
                    Some(MiniCpm5StreamEvent::Logprob(tlp)) => {
                        if want_lp {
                            pending_lps.push(tlp);
                        }
                    }
                    Some(MiniCpm5StreamEvent::RawText(t)) => {
                        let lp_val = if want_lp && !pending_lps.is_empty() {
                            let items = std::mem::take(&mut pending_lps);
                            crate::request_opts::completion_logprobs_json_ex(&items, char_offset, |id| {
                                tok_bg.decode_single_token(id).into_bytes()
                            }, as_token_ids)
                        } else {
                            Value::Null
                        };
                        char_offset += t.chars().count();
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": t, "logprobs": lp_val, "finish_reason": null }]
                        }).to_string();
                        if let Some(ref ot) = otel_req {
                            if !ot_started {
                                ot.start(&chunk);
                                ot_started = true;
                            } else {
                                ot.delta(&chunk);
                            }
                        }
                        yield Ok::<Event, Infallible>(Event::default().data(chunk));
                    }
                    Some(MiniCpm5StreamEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens }) => {
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }]
                        }).to_string();
                        if let Some(ref ot) = otel_req {
                            ot.end(&chunk);
                        }
                        yield Ok::<Event, Infallible>(Event::default().data(chunk));
                        if include_usage {
                            let uch = json!({
                                "id": req_id, "object": "text_completion", "created": created, "model": model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                                }
                            });
                            yield Ok::<Event, Infallible>(Event::default().data(uch.to_string()));
                        }
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::Error(msg)) => {
                        yield Ok::<Event, Infallible>(Event::default().data(json!({"error": msg}).to_string()));
                        break;
                    }
                    _ => break,
                }
            }
        };
        let mut resp = Sse::new(s).keep_alive(KeepAlive::default()).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let echo_char_off = if echo { prompt_str.chars().count() } else { 0 };
        let mut text = if echo { prompt_str.to_string() } else { String::new() };
        let mut all_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut pt = 0usize;
        let mut cached_toks = 0usize;
        let mut ct = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                MiniCpm5StreamEvent::Logprob(tlp) => {
                    if want_lp {
                        all_lps.push(tlp);
                    }
                }
                MiniCpm5StreamEvent::RawText(t) => text.push_str(&t),
                MiniCpm5StreamEvent::Done { finish_reason: fr, prompt_tokens, cached_tokens, completion_tokens } => {
                    finish_reason = fr; pt = prompt_tokens; cached_toks = cached_tokens; ct = completion_tokens; break;
                }
                MiniCpm5StreamEvent::Error(msg) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, msg),
                _ => {}
            }
        }
        let lp_field = if want_lp {
            crate::request_opts::completion_logprobs_json_ex(&all_lps, echo_char_off, |id| {
                st.worker.tokenizer.decode_single_token(id).into_bytes()
            }, as_token_ids)
        } else {
            Value::Null
        };
        let body_json = json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{ "index": 0, "text": text, "logprobs": lp_field, "finish_reason": finish_reason }],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": { "cached_tokens": cached_toks }
            }
        });
        if let Some(ref ot) = otel_req {
            ot.end(&body_json.to_string());
        }
        let mut resp = Json(body_json).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    }
}

struct CancelGuard(Arc<AtomicBool>);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
