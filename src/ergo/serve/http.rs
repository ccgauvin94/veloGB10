//! `ergo::serve::http` — Full Wave A OpenAI-compatible axum HTTP server for `Amazon-FMR/Ergo`:
//!   - `POST /v1/chat/completions` (streaming SSE + non-streaming, reasoning_content, tool_calls,
//!     `enable_thinking`, `response_format` json_object/json_schema, HTTP 400 on multimodal input)
//!   - `POST /v1/completions` (streaming + non-streaming + `echo` support)
//!   - `GET  /v1/models` and `GET /v1/models/:id`
//!   - `POST /v1/tokenize` and `POST /v1/detokenize`
//!   - `GET  /health` (real worker liveness check -> HTTP 503 if worker died!)
//!   - `GET  /metrics` (full `crate::metrics::render` + `velogb10_ergo_*` Prometheus exposition)

use super::engine::{ErgoGenRequest, ErgoSamplingParams, ErgoServeWorker, ErgoStreamEvent};
use super::metrics as m;
use crate::ergo::chat::{render_chat_prompt, ErgoChatMessage, ErgoToolDef};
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
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

struct SseDropGuard {
    req_id: String,
    cancelled: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    started: Instant,
    chunks_sent: Arc<AtomicU64>,
}

impl Drop for SseDropGuard {
    fn drop(&mut self) {
        if !self.done.load(Ordering::Relaxed) {
            self.cancelled.store(true, Ordering::Relaxed);
            crate::rprintln!(
                "[ergo-req] SSE_DROP id={} chunks_sent={} elapsed={:.2}s (HTTP client closed stream before [DONE])",
                self.req_id,
                self.chunks_sent.load(Ordering::Relaxed),
                self.started.elapsed().as_secs_f64()
            );
        }
    }
}

#[derive(Clone)]
struct AppState {
    worker: ErgoServeWorker,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
    default_loop_detect: Option<(usize, usize)>,
    reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
    otel: Option<Arc<crate::otel::OtelSink>>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn api_err(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": msg.into(),
            "type": "invalid_request_error",
            "code": status.as_u16()
        }
    });
    (status, Json(body)).into_response()
}

/// Start the Ergo axum HTTP server on `bind_addr` (e.g. `0.0.0.0:9000`).
#[allow(clippy::too_many_arguments)]
pub fn serve_http(
    worker: ErgoServeWorker,
    bind_addr: &str,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
    default_loop_detect: Option<(usize, usize)>,
    reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
    otel: Option<Arc<crate::otel::OtelSink>>,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(4)
        .build()
        .context("build ergo tokio runtime")?;

    let state = AppState {
        worker,
        default_temp,
        default_top_p,
        default_max_tokens,
        default_think_budget,
        default_loop_detect,
        reasoning_defaults,
        otel: otel.clone(),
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
        if let Some(sink) = otel {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        axum::serve(listener, app)
            .tcp_nodelay(true)
            .await
            .context("ergo axum serve")
    })
}

async fn handle_health() -> Response {
    crate::server::health_response(m::is_worker_alive())
}

async fn handle_metrics() -> Response {
    crate::server::metrics_response(m::render_full())
}

fn ergo_model_card(st: &AppState) -> Value {
    crate::server::model_card(
        &st.worker.model_name,
        unix_secs() as i64,
        "Amazon-FMR",
        st.worker.max_seq_len,
    )
}

async fn handle_models(State(st): State<AppState>) -> Response {
    crate::server::models_list_response(ergo_model_card(&st))
}

async fn handle_model_by_id(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &st.worker.model_name, ergo_model_card(&st))
}

async fn handle_tokenize(State(st): State<AppState>, body_str: String) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"));
        }
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    if let Some(raw_msgs) = body.get("messages").and_then(|x| x.as_array()) {
        let mut messages = Vec::with_capacity(raw_msgs.len());
        for v in raw_msgs {
            match ErgoChatMessage::from_openai_json(v) {
                Ok(msg) => messages.push(msg),
                Err(e) => {
                    m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                    return api_err(StatusCode::BAD_REQUEST, format!("{e}"));
                }
            }
        }
        let tc_act = match crate::request_opts::parse_tool_choice(body.get("tool_choice")) {
            Ok(a) => a,
            Err(e) => {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                return api_err(StatusCode::BAD_REQUEST, e);
            }
        };
        let keep_none = crate::request_opts::keep_tools_when_none_enabled();
        let mut tools: Vec<ErgoToolDef> = Vec::new();
        if !tc_act.is_none() || keep_none {
            if let Some(tarr) = body.get("tools").and_then(|x| x.as_array()) {
                for tv in tarr {
                    if let Ok(td) = serde_json::from_value::<ErgoToolDef>(tv.clone()) {
                        tools.push(td);
                    }
                }
            }
            if let Some(name) = tc_act.named() {
                let filt: Vec<ErgoToolDef> = tools.iter().filter(|t| t.function.name == name).cloned().collect();
                if !filt.is_empty() {
                    tools = filt;
                }
            }
        }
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
            Err(e) => {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                return api_err(StatusCode::BAD_REQUEST, e);
            }
        };
        return match render_chat_prompt(&st.worker.tok, &messages, &tools, true, resolved.enable_thinking) {
            Ok(mut r) => {
                if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut r.token_ids, trunc_limit, false) {
                    m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                    return api_err(StatusCode::BAD_REQUEST, e);
                }
                Json(json!({
                    "tokens": r.token_ids,
                    "count": r.token_ids.len(),
                    "max_model_len": st.worker.max_seq_len
                }))
                .into_response()
            }
            Err(e) => {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e}"))
            }
        };
    }
    let text = match body.get("prompt").or_else(|| body.get("text")).and_then(|x| x.as_str()) {
        Some(s) => s,
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing 'messages', 'prompt', or 'text'");
        }
    };
    let add_bos = body.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tok.encode(text, add_bos) {
        Ok(mut ids) => {
            if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, false) {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                return api_err(StatusCode::BAD_REQUEST, e);
            }
            Json(json!({
                "tokens": ids,
                "count": ids.len(),
                "max_model_len": st.worker.max_seq_len
            }))
            .into_response()
        }
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e}"))
        }
    }
}

async fn handle_detokenize(State(st): State<AppState>, body_str: String) -> Response {
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"));
        }
    };
    let arr = match body.get("tokens").and_then(|x| x.as_array()) {
        Some(a) => a,
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing 'tokens' array");
        }
    };
    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
    let skip_special = body.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(true);
    match st.worker.tok.decode(&ids, skip_special) {
        Ok(text) => Json(json!({ "prompt": text, "text": text })).into_response(),
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            api_err(StatusCode::BAD_REQUEST, format!("detokenize failed: {e}"))
        }
    }
}

fn parse_sampling(body: &Value, st: &AppState, is_completion: bool) -> Result<ErgoSamplingParams, String> {
    crate::request_opts::validate_n(body)?;
    let stop_strings = crate::request_opts::parse_stops(body.get("stop"))?;
    let max_tokens = crate::request_opts::parse_max_tokens(body, Some(st.default_max_tokens), false)?
        .unwrap_or(st.worker.max_seq_len)
        .min(st.worker.max_seq_len);
    let min_tokens = crate::request_opts::parse_min_tokens(body)?;
    let ignore_eos = crate::request_opts::parse_ignore_eos(body)?;
    let lp_req = if is_completion {
        crate::request_opts::parse_completion_logprobs(body)?
    } else {
        crate::request_opts::parse_chat_logprobs(body)?
    };
    let lp_gated = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let samp = crate::request_opts::parse_sampling(body, st.default_temp, st.default_top_p, 0)?;
    let tb_choice = crate::request_opts::parse_budget_choice(
        body.get("thinking_token_budget").or_else(|| body.get("think_budget")),
        "thinking_token_budget",
        true,
    )?;

    Ok(ErgoSamplingParams {
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        min_p: samp.min_p,
        repetition_penalty: samp.repetition_penalty,
        frequency_penalty: samp.frequency_penalty,
        presence_penalty: samp.presence_penalty,
        max_tokens,
        min_tokens,
        ignore_eos,
        seed: samp.seed.unwrap_or_else(crate::request_opts::random_seed),
        stop_strings,
        logprobs: lp_gated.is_some(),
        top_logprobs: lp_gated.unwrap_or(0) as usize,
        think_budget: tb_choice.resolve(st.default_think_budget),
        loop_detect: match body.get("loop_detect").and_then(|x| x.as_bool()) {
            Some(false) => None,
            Some(true) => Some(st.default_loop_detect.unwrap_or((
                crate::loop_detect::DEFAULT_WINDOW,
                crate::loop_detect::DEFAULT_MIN_REPS,
            ))),
            None => st.default_loop_detect,
        },
        max_calls: if body.get("parallel_tool_calls").and_then(|x| x.as_bool()) == Some(false) {
            Some(1)
        } else {
            None
        },
    })
}

async fn handle_chat_completions(
    State(st): State<AppState>,
    headers: HeaderMap,
    body_str: String,
) -> Response {
    if !m::is_worker_alive() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker unavailable");
    }
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"));
        }
    };
    let raw_msgs = match body.get("messages").and_then(|x| x.as_array()) {
        Some(a) if !a.is_empty() => a,
        _ => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing non-empty 'messages' array");
        }
    };

    let mut messages = Vec::with_capacity(raw_msgs.len());
    for v in raw_msgs {
        match ErgoChatMessage::from_openai_json(v) {
            Ok(msg) => messages.push(msg),
            Err(e) => {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                return api_err(StatusCode::BAD_REQUEST, format!("{e}"));
            }
        }
    }

    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(body.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&body);

    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let tc_act = match crate::request_opts::parse_tool_choice(body.get("tool_choice")) {
        Ok(a) => a,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let mut tools: Vec<ErgoToolDef> = Vec::new();
    if !tc_act.is_none() || keep_none {
        if let Some(tarr) = body.get("tools").and_then(|x| x.as_array()) {
            for tv in tarr {
                if let Ok(td) = serde_json::from_value::<ErgoToolDef>(tv.clone()) {
                    tools.push(td);
                }
            }
        }
        if let Some(name) = tc_act.named() {
            let filt: Vec<ErgoToolDef> = tools.iter().filter(|t| t.function.name == name).cloned().collect();
            if !filt.is_empty() {
                tools = filt;
            }
        }
    }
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
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let enable_thinking = resolved.enable_thinking;

    // Compile token-level JSON Schema FSM mask (deferred until `<ctrl2>` when thinking is active!)
    let schema_in = crate::request_opts::resolve_schema_input(&body);
    let req_schema = if schema_in.is_some() {
        let vt = st.worker.tok.vocab_table();
        crate::json_schema::compile_request_schema_for_vocab(
            schema_in.as_ref(),
            &vt,
            enable_thinking,
            Some(st.worker.tok.ctrl.ctrl2_think_close),
        )
    } else {
        crate::json_schema::RequestSchema::default()
    };
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    if schema_enforced {
        m::REQ_JSON_SCHEMA.fetch_add(1, Ordering::Relaxed);
    }

    let mut rendered = match render_chat_prompt(&st.worker.tok, &messages, &tools, true, enable_thinking) {
        Ok(r) => r,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("template render failed: {e}"));
        }
    };
    if let Err(e) = crate::request_opts::apply_truncate_prompt_tokens(&mut rendered.token_ids, trunc_limit, false) {
        m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
        return api_err(StatusCode::BAD_REQUEST, e);
    }

    let raw_max_toks = body
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| body.get("max_tokens").filter(|v| !v.is_null()))
        .and_then(|x| x.as_u64());
    let mut sampling = match parse_sampling(&body, &st, false) {
        Ok(s) => s,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let want_lp = sampling.logprobs;
    let explicit_tb = crate::request_opts::parse_budget_choice(
        body.get("thinking_token_budget").or_else(|| body.get("think_budget")),
        "thinking_token_budget",
        true,
    );
    if matches!(explicit_tb, Ok(crate::request_opts::BudgetChoice::Unset)) {
        if let Some(b) = resolved.budget {
            sampling.think_budget = Some(b);
        }
    }
    sampling.think_budget = crate::think_budget::resolve_request_budget(
        sampling.max_tokens,
        sampling.think_budget,
        enable_thinking,
    );
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-ergo-{}-{seq}", unix_secs());
    let otel_req = st.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &body, &req_id).1
    });
    let turn_trace = if trace_ctx {
        let prompt_txt = st.worker.tok.decode(&rendered.token_ids, false).unwrap_or_default();
        crate::tool_trace::capture(
            &prompt_txt,
            json!({"id": req_id, "model": st.worker.model_name}),
        )
    } else {
        None
    };
    let pt = rendered.token_ids.len();
    crate::rprintln!(
        "[ergo-req] START id={} stream={} pt={} max_tokens={} (client={:?} def={} cap={}) T={:.2} top_p={:.2} top_k={} min_p={:.3} rep={:.2} freq={:.2} pres={:.2} think_budget={:?} loop_detect={:?} enable_thinking={} tools={} stops={:?}",
        req_id,
        stream,
        pt,
        sampling.max_tokens,
        raw_max_toks,
        st.default_max_tokens,
        st.worker.max_seq_len,
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        sampling.min_p,
        sampling.repetition_penalty,
        sampling.frequency_penalty,
        sampling.presence_penalty,
        sampling.think_budget,
        sampling.loop_detect,
        enable_thinking,
        tools.len(),
        sampling.stop_strings
    );
    let (ev_tx, ev_rx) = mpsc::channel::<ErgoStreamEvent>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let req = ErgoGenRequest {
        req_id: req_id.clone(),
        prompt_ids: rendered.token_ids,
        starts_in_reasoning: rendered.starts_in_reasoning,
        is_raw_completion: false,
        sampling,
        schema: req_schema.mask,
        tx: ev_tx,
        cancelled: cancelled.clone(),
        arrived: started,
    };

    if st.worker.tx.try_send(req).is_err() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker queue full");
    }

    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        m::REQ_STREAMED.fetch_add(1, Ordering::Relaxed);
        let (ax_tx, mut ax_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let done_flag = Arc::new(AtomicBool::new(false));
        let chunks_sent = Arc::new(AtomicU64::new(0));
        let req_id_bg = req_id.clone();
        let done_bg = done_flag.clone();
        let chunks_bg = chunks_sent.clone();
        let cancelled_bg = cancelled.clone();
        let tok_bg = st.worker.tok.clone();
        tokio::task::spawn_blocking(move || {
            let mut scrubber = scrub_msgs
                .as_ref()
                .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
            let mut raw_reasoning = String::new();
            let mut raw_content = String::new();
            let mut raw_calls: Vec<crate::tokenizer::ToolCall> = Vec::new();
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();

            let role_chunk_str = json!({
                "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }]
            })
            .to_string();
            if let Some(ref ot) = otel_req {
                ot.start(&role_chunk_str);
            }
            if ax_tx.send(Ok(Event::default().data(role_chunk_str))).is_err() {
                cancelled_bg.store(true, Ordering::Relaxed);
                return;
            }
            chunks_bg.fetch_add(1, Ordering::Relaxed);

            let send_delta_lp = |delta_json: Value, lp_json: Option<Value>| -> bool {
                let mut choice = json!({ "index": 0, "delta": delta_json, "finish_reason": null });
                if let Some(lpv) = lp_json {
                    choice["logprobs"] = lpv;
                }
                let s = json!({
                    "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [choice]
                })
                .to_string();
                if let Some(ref ot) = otel_req {
                    ot.delta(&s);
                }
                if ax_tx.send(Ok(Event::default().data(s))).is_err() {
                    cancelled_bg.store(true, Ordering::Relaxed);
                    crate::rprintln!(
                        "[ergo-req] SSE_SEND_ERR id={} chunks_sent={} elapsed={:.2}s",
                        req_id_bg,
                        chunks_bg.load(Ordering::Relaxed),
                        started.elapsed().as_secs_f64()
                    );
                    return false;
                }
                chunks_bg.fetch_add(1, Ordering::Relaxed);
                true
            };
            let send_delta = |delta_json: Value| -> bool { send_delta_lp(delta_json, None) };

            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    ErgoStreamEvent::Reasoning(s) => {
                        pending_lps.clear();
                        if turn_trace.is_some() {
                            raw_reasoning.push_str(&s);
                        }
                        let out = match scrubber.as_mut() {
                            Some(sc) => sc.push_reasoning(&s).into_owned(),
                            None => s,
                        };
                        if !out.is_empty() && !send_delta(json!({ "reasoning_content": out })) {
                            break;
                        }
                    }
                    ErgoStreamEvent::Content(s) => {
                        if turn_trace.is_some() {
                            raw_content.push_str(&s);
                        }
                        if let Some(sc) = scrubber.as_mut() {
                            let r_tail = sc.finish_reasoning("");
                            if !r_tail.is_empty() && !send_delta(json!({ "reasoning_content": r_tail })) {
                                break;
                            }
                        }
                        let out = match scrubber.as_mut() {
                            Some(sc) => sc.push_content(&s).into_owned(),
                            None => s,
                        };
                        let lpv = if want_lp && !pending_lps.is_empty() {
                            let items = std::mem::take(&mut pending_lps);
                            Some(crate::request_opts::chat_logprobs_json(&items, |id| tok_bg.decode_token_piece(id).into_bytes()))
                        } else {
                            None
                        };
                        if !out.is_empty() && !send_delta_lp(json!({ "content": out }), lpv) {
                            break;
                        }
                    }
                    ErgoStreamEvent::ToolCall(mut tc) => {
                        pending_lps.clear();
                        if turn_trace.is_some() {
                            raw_calls.push(crate::tokenizer::ToolCall {
                                id: tc.id.clone(),
                                kind: "function".into(),
                                function: crate::tokenizer::FunctionCall {
                                    name: tc.name.clone(),
                                    arguments: tc.arguments.clone(),
                                },
                            });
                        }
                        if let Some(sc) = scrubber.as_mut() {
                            let r_tail = sc.finish_reasoning("");
                            if !r_tail.is_empty() && !send_delta(json!({ "reasoning_content": r_tail })) {
                                break;
                            }
                            let c_tail = sc.finish_content("");
                            if !c_tail.is_empty() && !send_delta(json!({ "content": c_tail })) {
                                break;
                            }
                            tc.arguments = sc.scrub_full(&tc.arguments).into_owned();
                        }
                        let ok = send_delta(json!({
                            "tool_calls": [{
                                "index": tc.index,
                                "id": tc.id,
                                "type": "function",
                                "function": { "name": tc.name, "arguments": tc.arguments }
                            }]
                        }));
                        if !ok {
                            break;
                        }
                    }
                    ErgoStreamEvent::Logprob(tlp) => {
                        if want_lp {
                            pending_lps.push(tlp);
                        }
                        continue;
                    }
                    ErgoStreamEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens } => {
                        if let Some(sc) = scrubber.as_mut() {
                            let r_tail = sc.finish_reasoning("");
                            if !r_tail.is_empty() {
                                let _ = send_delta(json!({ "reasoning_content": r_tail }));
                            }
                            let c_tail = sc.finish_content("");
                            if !c_tail.is_empty() {
                                let _ = send_delta(json!({ "content": c_tail }));
                            }
                        }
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
                                finish_reason,
                            );
                        }
                        let done_chunk_str = json!({
                            "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens }
                            }
                        })
                        .to_string();
                        if let Some(ot) = otel_req {
                            ot.end(&done_chunk_str);
                        }
                        done_bg.store(true, Ordering::Relaxed);
                        let _ = ax_tx.send(Ok(Event::default().data(done_chunk_str)));
                        let _ = ax_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    ErgoStreamEvent::Error(e) => {
                        done_bg.store(true, Ordering::Relaxed);
                        let err_str = json!({"error": e}).to_string();
                        if let Some(ot) = otel_req {
                            ot.end(&err_str);
                        }
                        let _ = ax_tx.send(Ok(Event::default().data(err_str)));
                        break;
                    }
                }
            }
        });
        let guard = SseDropGuard {
            req_id,
            cancelled,
            done: done_flag,
            started,
            chunks_sent,
        };
        let s = async_stream::stream! {
            let _guard = guard;
            while let Some(item) = ax_rx.recv().await {
                yield item;
            }
        };
        let mut resp = Sse::new(s).keep_alive(KeepAlive::default()).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        m::REQ_NONSTREAMED.fetch_add(1, Ordering::Relaxed);
        let res = tokio::task::spawn_blocking(move || {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls = Vec::new();
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut finish_reason = "stop";
            let mut pt = 0usize;
            let mut cached_toks = 0usize;
            let mut ct = 0usize;
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    ErgoStreamEvent::Reasoning(s) => {
                        pending_lps.clear();
                        reasoning.push_str(&s);
                    }
                    ErgoStreamEvent::Content(s) => {
                        content.push_str(&s);
                        if want_lp {
                            content_lps.append(&mut pending_lps);
                        }
                    }
                    ErgoStreamEvent::ToolCall(tc) => {
                        pending_lps.clear();
                        tool_calls.push(tc);
                    }
                    ErgoStreamEvent::Logprob(tlp) => {
                        if want_lp {
                            pending_lps.push(tlp);
                        }
                    }
                    ErgoStreamEvent::Done { finish_reason: fr, prompt_tokens, cached_tokens, completion_tokens } => {
                        finish_reason = fr;
                        pt = prompt_tokens;
                        cached_toks = cached_tokens;
                        ct = completion_tokens;
                        break;
                    }
                    ErgoStreamEvent::Error(e) => return Err(e),
                }
            }
            Ok((reasoning, content, tool_calls, content_lps, finish_reason, pt, cached_toks, ct))
        })
        .await;

        match res {
            Ok(Ok((mut reasoning, mut content, mut tool_calls, content_lps, finish_reason, pt, cached_toks, ct))) => {
                if let Some(ref turn) = turn_trace {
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
                    let raw_all = if reasoning.is_empty() {
                        content.clone()
                    } else {
                        format!("<think>{reasoning}</think>{content}")
                    };
                    crate::tool_trace::log(
                        turn,
                        &raw_all,
                        &content,
                        Some(&content),
                        &trace_calls,
                        finish_reason,
                    );
                }
                if let Some(ref ms) = scrub_msgs {
                    let sc = crate::tool_scrub::Scrubber::new(scrub_mode, ms);
                    reasoning = sc.scrub_full(&reasoning).into_owned();
                    content = sc.scrub_full(&content).into_owned();
                    for tc in &mut tool_calls {
                        tc.arguments = sc.scrub_full(&tc.arguments).into_owned();
                    }
                }
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(
                        tool_calls
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                })
                            })
                            .collect(),
                    );
                }
                let lp_field = if want_lp {
                    crate::request_opts::chat_logprobs_json(&content_lps, |id| {
                        st.worker.tok.decode_token_piece(id).into_bytes()
                    })
                } else {
                    Value::Null
                };
                let body_val = json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "logprobs": lp_field,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": { "cached_tokens": cached_toks }
                    }
                });
                if let Some(ot) = otel_req {
                    let s = body_val.to_string();
                    ot.start(&s);
                    ot.end(&s);
                }
                let mut resp = Json(body_val).into_response();
                crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
                resp
            }
            Ok(Err(e)) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker join: {e}")),
        }
    }
}

async fn handle_completions(State(st): State<AppState>, body_str: String) -> Response {
    if !m::is_worker_alive() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker unavailable");
    }
    let body: Value = match serde_json::from_str(&body_str) {
        Ok(v) => v,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"));
        }
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&body) {
        Ok(t) => t,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let mut prompt_str = match body.get("prompt").and_then(|x| x.as_str()) {
        Some(s) => s.to_string(),
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing string 'prompt'");
        }
    };
    let echo = body.get("echo").and_then(|x| x.as_bool()).unwrap_or(false);
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = body.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut prompt_ids = match st.worker.tok.encode(&prompt_str, st.worker.tok.add_bos_token) {
        Ok(ids) => ids,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("encode prompt failed: {e}"));
        }
    };
    match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        Ok(0) => {}
        Ok(_) => {
            if echo {
                prompt_str = st.worker.tok.decode(&prompt_ids, false).unwrap_or_default();
            }
        }
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    }

    let schema_in = crate::request_opts::resolve_schema_input(&body);
    let req_schema = if schema_in.is_some() {
        let vt = st.worker.tok.vocab_table();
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
    if schema_enforced {
        m::REQ_JSON_SCHEMA.fetch_add(1, Ordering::Relaxed);
    }

    let mut sampling = match parse_sampling(&body, &st, true) {
        Ok(s) => s,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    sampling.think_budget = crate::think_budget::resolve_request_budget(
        sampling.max_tokens,
        sampling.think_budget,
        true,
    );
    let as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&body) {
        Ok(b) => b,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, e);
        }
    };
    let want_lp = sampling.logprobs;
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("cmpl-ergo-{}-{seq}", unix_secs());
    crate::rprintln!(
        "[ergo-req] START id={} raw_completion=true stream={} pt={} max_tokens={} T={:.2} top_p={:.2}",
        req_id,
        stream,
        prompt_ids.len(),
        sampling.max_tokens,
        sampling.temperature,
        sampling.top_p
    );
    let cancelled = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel::<ErgoStreamEvent>();
    let req = ErgoGenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        starts_in_reasoning: false,
        is_raw_completion: true,
        sampling,
        schema: req_schema.mask,
        tx: ev_tx,
        cancelled: cancelled.clone(),
        arrived: Instant::now(),
    };
    if st.worker.tx.try_send(req).is_err() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker queue full");
    }

    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        m::REQ_STREAMED.fetch_add(1, Ordering::Relaxed);
        let (ax_tx, mut ax_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let done_flag = Arc::new(AtomicBool::new(false));
        let chunks_sent = Arc::new(AtomicU64::new(0));
        let req_id_bg = req_id.clone();
        let done_bg = done_flag.clone();
        let chunks_bg = chunks_sent.clone();
        let cancelled_bg = cancelled.clone();
        let echo_prefix = if echo && !prompt_str.is_empty() { Some(prompt_str) } else { None };
        let tok_bg = st.worker.tok.clone();
        tokio::task::spawn_blocking(move || {
            let mut char_offset = echo_prefix.as_deref().map_or(0, |s| s.chars().count());
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            if let Some(ep) = echo_prefix {
                let ech = json!({
                    "id": req_id_bg, "object": "text_completion", "created": created, "model": model,
                    "choices": [{ "index": 0, "text": ep, "logprobs": null, "finish_reason": null }]
                });
                if ax_tx.send(Ok(Event::default().data(ech.to_string()))).is_err() {
                    cancelled_bg.store(true, Ordering::Relaxed);
                    return;
                }
            }
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    ErgoStreamEvent::Logprob(tlp) => {
                        if want_lp {
                            pending_lps.push(tlp);
                        }
                    }
                    ErgoStreamEvent::Content(s) | ErgoStreamEvent::Reasoning(s) => {
                        let lp_val = if want_lp && !pending_lps.is_empty() {
                            let items = std::mem::take(&mut pending_lps);
                            crate::request_opts::completion_logprobs_json_ex(&items, char_offset, |id| {
                                tok_bg.decode_token_piece(id).into_bytes()
                            }, as_token_ids)
                        } else {
                            Value::Null
                        };
                        char_offset += s.chars().count();
                        let chunk = json!({
                            "id": req_id_bg, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": s, "logprobs": lp_val, "finish_reason": null }]
                        });
                        if ax_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            cancelled_bg.store(true, Ordering::Relaxed);
                            break;
                        }
                        chunks_bg.fetch_add(1, Ordering::Relaxed);
                    }
                    ErgoStreamEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens } => {
                        let done_chunk = json!({
                            "id": req_id_bg, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }]
                        });
                        done_bg.store(true, Ordering::Relaxed);
                        let _ = ax_tx.send(Ok(Event::default().data(done_chunk.to_string())));
                        if include_usage {
                            let u_chunk = json!({
                                "id": req_id_bg, "object": "text_completion", "created": created, "model": model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                                }
                            });
                            let _ = ax_tx.send(Ok(Event::default().data(u_chunk.to_string())));
                        }
                        let _ = ax_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    ErgoStreamEvent::Error(e) => {
                        done_bg.store(true, Ordering::Relaxed);
                        let _ = ax_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                        let _ = ax_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    _ => {}
                }
            }
        });
        let guard = SseDropGuard {
            req_id,
            cancelled,
            done: done_flag,
            started: Instant::now(),
            chunks_sent,
        };
        let stream_out = async_stream::stream! {
            let _guard = guard;
            while let Some(item) = ax_rx.recv().await {
                yield item;
            }
        };
        let mut resp = Sse::new(stream_out).keep_alive(KeepAlive::default()).into_response();
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        return resp;
    }

    let echo_char_off = if echo { prompt_str.chars().count() } else { 0 };
    let res = tokio::task::spawn_blocking(move || {
        let mut text = if echo { prompt_str } else { String::new() };
        let mut all_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut fr = "stop";
        let mut pt = 0usize;
        let mut cached_toks = 0usize;
        let mut ct = 0usize;
        while let Ok(ev) = ev_rx.recv() {
            match ev {
                ErgoStreamEvent::Logprob(tlp) => {
                    if want_lp {
                        all_lps.push(tlp);
                    }
                }
                ErgoStreamEvent::Content(s) | ErgoStreamEvent::Reasoning(s) => text.push_str(&s),
                ErgoStreamEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens } => {
                    fr = finish_reason;
                    pt = prompt_tokens;
                    cached_toks = cached_tokens;
                    ct = completion_tokens;
                    break;
                }
                ErgoStreamEvent::Error(e) => return Err(e),
                _ => {}
            }
        }
        Ok((text, all_lps, fr, pt, cached_toks, ct))
    })
    .await;

    match res {
        Ok(Ok((text, all_lps, fr, pt, cached_toks, ct))) => {
            let lp_field = if want_lp {
                crate::request_opts::completion_logprobs_json_ex(&all_lps, echo_char_off, |id| {
                    st.worker.tok.decode_token_piece(id).into_bytes()
                }, as_token_ids)
            } else {
                Value::Null
            };
            let mut resp = Json(json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "logprobs": lp_field,
                    "finish_reason": fr
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "prompt_tokens_details": { "cached_tokens": cached_toks }
                }
            }))
            .into_response();
            crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
            resp
        }
        Ok(Err(e)) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker join: {e}")),
    }
}
