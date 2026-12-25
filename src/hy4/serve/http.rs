//! `hy4::serve::http` — OpenAI-compatible HTTP/SSE router for `HYV4Flash`:
//!   - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/*id`,
//!     `/v1/tokenize`, `/v1/detokenize`, `/v1/copy-record`, `/health`, `/metrics`
//!   - Streaming `<think:opensource>...</think:opensource>` -> `reasoning_content`
//!   - Streaming `<tool_calls:opensource><tool_call:opensource>...` -> `tool_calls`
//!   - Full `request_opts`, `reasoning_opts`, `json_schema`, `think_budget`, `tool_scrub`, `tool_trace`, `otel`

use super::metrics;
use super::{EndReason, Job, WorkerEvent, WorkerHandle};
use crate::hy4::chat::{
    render_chat_request_with_defaults, ApiError, Delta, Hy4OutputAssembler, StopMatcher,
    ToolCatalogue,
};
use crate::hy4::config::{
    Hy4Config, Hy4VisionConfig, HY4_IMAGE_TOKEN_ID, HY4_THINK_END_ID, HY4_VIDEO_TOKEN_ID,
};
use crate::hy4::model::spec::RowSampleCfg;
use crate::hy4::tok::expand_vision_placeholders;
use crate::hy4::vision::{build_vision_position_ids, prepare_request_images};
use crate::tokenizer::QwenTokenizer;
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Clone, Debug)]
pub struct HttpSettings {
    pub model_name: String,
    pub cfg: Hy4Config,
    pub vision_cfg: Option<Hy4VisionConfig>,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub eos_ids: Vec<u32>,
    pub image_token_id: u32,
    pub image_max_tokens: usize,
    pub loop_detect: Option<(usize, usize)>,
    pub default_think_budget: Option<usize>,
    pub reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
}

pub struct AppState {
    pub settings: HttpSettings,
    pub tok: Arc<QwenTokenizer>,
    pub worker: Arc<WorkerHandle>,
    pub created: i64,
    pub otel: Option<Arc<crate::otel::OtelSink>>,
}

pub fn router(app: Arc<AppState>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(text_completions))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/v1/copy-record", post(copy_record_ctrl))
            .route("/health", get(health))
            .route("/metrics", get(metrics_ep)),
    )
    .with_state(app)
}

fn json_resp(status: u16, body: String) -> Response {
    crate::server::json_response(status, body)
}

fn err_resp(e: ApiError) -> Response {
    json_resp(e.status, json!({"error": {"message": e.message, "type": e.code}}).to_string())
}

fn model_json(a: &AppState) -> Value {
    let mut card = crate::server::model_card(&a.settings.model_name, a.created, "velogb10", a.settings.max_seq_len);
    card["architecture"] = json!("hy_v4_flash");
    card["quantization"] = json!(if a.settings.cfg.is_veloq1_tfp5 { "VeloQ1-TFP5" } else { "BF16" });
    card
}

async fn models(State(a): State<Arc<AppState>>) -> Response {
    crate::server::models_list_response(model_json(&a))
}

async fn model_one(State(a): State<Arc<AppState>>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &a.settings.model_name, model_json(&a))
}

async fn health(State(a): State<Arc<AppState>>) -> Response {
    crate::server::health_response(a.worker.alive())
}

async fn metrics_ep(State(a): State<Arc<AppState>>) -> Response {
    crate::server::metrics_response(metrics::render_all(a.worker.alive()))
}

async fn copy_record_ctrl(body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(x) => x,
        Err(e) => return json_resp(400, json!({"error": format!("bad json: {e}")}).to_string()),
    };
    let action = v.get("action").and_then(Value::as_str).unwrap_or("status");
    match action {
        "clear" => match crate::copy_record::request_clear() {
            Ok(()) => json_resp(200, json!({"ok": true, "copy_record": crate::copy_record::state_json()}).to_string()),
            Err(e) => json_resp(409, json!({"ok": false, "error": e}).to_string()),
        },
        _ => json_resp(200, json!({"copy_record": crate::copy_record::state_json()}).to_string()),
    }
}

const OFFLOAD_TOK_BYTES: usize = 64 * 1024;

async fn tokenize(State(a): State<Arc<AppState>>, body: String) -> Response {
    let body_len = body.len();
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_resp(ApiError::bad(format!("invalid JSON body: {e}"))),
    };
    let ids = if v.get("messages").is_some() {
        let res = if body_len >= OFFLOAD_TOK_BYTES {
            let tok = Arc::clone(&a.tok);
            let defs = a.settings.reasoning_defaults.clone();
            match tokio::task::spawn_blocking(move || render_chat_request_with_defaults(&v, &tok, &defs)).await {
                Ok(r) => r,
                Err(e) => return err_resp(ApiError::bad(format!("tokenize worker join failed: {e}"))),
            }
        } else {
            render_chat_request_with_defaults(&v, &a.tok, &a.settings.reasoning_defaults)
        };
        match res {
            Ok(rr) => rr.prompt_ids,
            Err(e) => return err_resp(e),
        }
    } else if let Some(p) = v.get("prompt").and_then(Value::as_str) {
        let res = if p.len() >= OFFLOAD_TOK_BYTES {
            let tok = Arc::clone(&a.tok);
            let ps = p.to_string();
            match tokio::task::spawn_blocking(move || tok.encode(&ps, false)).await {
                Ok(r) => r,
                Err(e) => return err_resp(ApiError::bad(format!("tokenize worker join failed: {e}"))),
            }
        } else {
            a.tok.encode(p, false)
        };
        match res {
            Ok(ids) => ids,
            Err(e) => return err_resp(ApiError::bad(format!("tokenize failed: {e}"))),
        }
    } else {
        return err_resp(ApiError::bad("either 'messages' or 'prompt' is required"));
    };
    json_resp(200, json!({"tokens": ids, "count": ids.len()}).to_string())
}

async fn detokenize(State(a): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_resp(ApiError::bad(format!("invalid JSON body: {e}"))),
    };
    let Some(arr) = v.get("tokens").and_then(Value::as_array) else {
        return err_resp(ApiError::bad("'tokens' integer array is required"));
    };
    let mut ids = Vec::with_capacity(arr.len());
    for x in arr {
        let Some(u) = x.as_u64() else {
            return err_resp(ApiError::bad("all items in 'tokens' must be unsigned integers"));
        };
        ids.push(u as u32);
    }
    let text = a.tok.decode(&ids, false).unwrap_or_default();
    json_resp(200, json!({"prompt": text}).to_string())
}

fn new_id(prefix: &str) -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!("{prefix}-{n:016x}")
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn sse_resp(rx: mpsc::UnboundedReceiver<String>) -> Response {
    let stream = UnboundedReceiverStream::new(rx);
    let body = Body::from_stream(tokio_stream::StreamExt::map(stream, |s| Ok::<_, Infallible>(s)));
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    resp.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut().insert("X-Accel-Buffering", HeaderValue::from_static("no"));
    resp
}

fn apply_scrub(deltas: Vec<Delta>, scrub: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<Delta> {
    let Some(sc) = scrub else { return deltas };
    let mut out = Vec::with_capacity(deltas.len() * 2);
    for d in deltas {
        match d {
            Delta::Reasoning(s) => {
                let s = sc.push_reasoning(&s);
                if !s.is_empty() {
                    out.push(Delta::Reasoning(s.into_owned()));
                }
            }
            Delta::Content(s) => {
                let s = sc.push_content(&s);
                if !s.is_empty() {
                    out.push(Delta::Content(s.into_owned()));
                }
            }
            Delta::Call { index, id, name, arguments } => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() {
                    out.push(Delta::Reasoning(r));
                }
                let c = sc.finish_content("");
                if !c.is_empty() {
                    out.push(Delta::Content(c));
                }
                let arguments = sc.scrub_full(&arguments).into_owned();
                out.push(Delta::Call { index, id, name, arguments });
            }
        }
    }
    out
}

fn scrub_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<Delta> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() {
        out.push(Delta::Reasoning(r));
    }
    let c = sc.finish_content("");
    if !c.is_empty() {
        out.push(Delta::Content(c));
    }
    out
}

fn log_tool_trace(
    turn: Option<&crate::tool_trace::Turn>,
    tok: &QwenTokenizer,
    raw_ids: &[u32],
    raw_deltas: &[Delta],
    finish: &str,
) {
    let Some(turn) = turn else { return };
    let raw = tok.decode(raw_ids, false).unwrap_or_default();
    let after = raw.rsplit_once("</think:opensource>").map_or(raw.as_str(), |x| x.1);
    let mut content = String::new();
    let mut calls = Vec::new();
    for d in raw_deltas {
        match d {
            Delta::Content(s) => content.push_str(s),
            Delta::Call { id, name, arguments, .. } => calls.push(crate::tokenizer::ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::tokenizer::FunctionCall { name: name.clone(), arguments: arguments.clone() },
            }),
            Delta::Reasoning(_) => {}
        }
    }
    crate::tool_trace::log(turn, &raw, after, Some(&content), &calls, finish);
}

fn finish_str(end: EndReason, has_calls: bool) -> &'static str {
    if has_calls && matches!(end, EndReason::Stop) {
        "tool_calls"
    } else {
        match end {
            EndReason::Stop | EndReason::LoopDetected => "stop",
            EndReason::Length => "length",
        }
    }
}

async fn chat_completions(State(a): State<Arc<AppState>>, headers: HeaderMap, body: String) -> Response {
    metrics::add(&metrics::REQUESTS, 1);
    if !a.worker.alive() {
        return err_resp(ApiError {
            status: 503,
            code: "service_unavailable",
            message: "hy4 inference worker has exited".into(),
        });
    }
    let body_len = body.len();
    let v: Value = match serde_json::from_str(&body) {
        Ok(x) => x,
        Err(e) => return err_resp(ApiError::bad(format!("invalid JSON request body: {e}"))),
    };
    if let Err(e) = crate::request_opts::validate_n(&v) {
        return err_resp(ApiError::bad(e));
    }

    // ST-SERV-015: offload large-prompt chat render + tokenization (>= 64 KiB) off Tokio executor!
    let rendered = if body_len >= OFFLOAD_TOK_BYTES {
        let v_cl = v.clone();
        let tok = Arc::clone(&a.tok);
        let defs = a.settings.reasoning_defaults.clone();
        match tokio::task::spawn_blocking(move || render_chat_request_with_defaults(&v_cl, &tok, &defs)).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return err_resp(e),
            Err(e) => return err_resp(ApiError::bad(format!("chat render worker failed: {e}"))),
        }
    } else {
        match render_chat_request_with_defaults(&v, &a.tok, &a.settings.reasoning_defaults) {
            Ok(r) => r,
            Err(e) => return err_resp(e),
        }
    };

    // ST-VIS-011: always offload image decode + Lanczos3 resize onto blocking pool!
    let (images, vl_digest) = if !rendered.image_urls.is_empty() {
        let Some(vcfg) = a.settings.vision_cfg.clone() else {
            return err_resp(ApiError::bad("this checkpoint does not carry a Hy4 vision tower"));
        };
        let urls = rendered.image_urls.clone();
        let max_img_toks = a.settings.image_max_tokens;
        match tokio::task::spawn_blocking(move || prepare_request_images(&urls, &vcfg, max_img_toks)).await {
            Ok(Ok(x)) => x,
            Ok(Err(e)) => return err_resp(ApiError::bad(format!("image preprocessing failed: {e}"))),
            Err(e) => return err_resp(ApiError::bad(format!("image worker failed: {e}"))),
        }
    } else {
        (Vec::new(), 0)
    };

    let counts: Vec<usize> = images.iter().map(|i| i.num_llm_tokens).collect();
    let (prompt_ids, vis_pos_map, pos3_flat) = if !images.is_empty() {
        let (exp_ids, exp_pm) = match expand_vision_placeholders(
            &rendered.prompt_ids,
            &counts,
            HY4_IMAGE_TOKEN_ID,
            HY4_VIDEO_TOKEN_ID,
        ) {
            Ok(x) => x,
            Err(e) => return err_resp(ApiError::bad(format!("vision placeholder expansion failed: {e}"))),
        };
        let thw: Vec<[usize; 3]> = images.iter().map(|i| i.grid_thw).collect();
        let (pos3, vm2) = build_vision_position_ids(&exp_ids, &thw, &a.settings.cfg);
        let pos3_flat: Vec<i32> = pos3.into_iter().flat_map(|p| [p[0] as i32, p[1] as i32, p[2] as i32]).collect();
        let pm = if vm2.len() == exp_pm.len() { vm2 } else { exp_pm };
        (exp_ids, Some(pm), pos3_flat)
    } else {
        (rendered.prompt_ids.clone(), None, Vec::new())
    };

    let n_prompt = prompt_ids.len();
    if n_prompt >= a.settings.max_seq_len {
        return err_resp(ApiError::bad(format!(
            "prompt length {n_prompt} reaches or exceeds max_seq_len {}",
            a.settings.max_seq_len
        )));
    }
    let avail_ctx = a.settings.max_seq_len - n_prompt;
    let parsed_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false) {
        Ok(x) => x,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let max_new = parsed_max.map_or(avail_ctx, |m| m.min(avail_ctx));
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let sampling = match crate::request_opts::parse_sampling(
        &v,
        a.settings.temperature,
        a.settings.top_p,
        a.settings.top_k,
    ) {
        Ok(s) => s,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let stops = match crate::request_opts::parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let logprobs = match crate::request_opts::parse_chat_logprobs(&v) {
        Ok(r) => crate::request_opts::gate_logprobs_with_scrub(r),
        Err(e) => return err_resp(ApiError::bad(e)),
    };

    let req_schema = crate::json_schema::compile_request_schema(
        crate::request_opts::resolve_schema_input(&v).as_ref(),
        &a.tok,
        rendered.enable_thinking,
        Some(HY4_THINK_END_ID),
    );
    let api_think_budget = if rendered.enable_thinking {
        rendered.think_budget.or(a.settings.default_think_budget)
    } else {
        None
    };
    let think_budget = crate::think_budget::resolve_request_budget(
        max_new,
        api_think_budget,
        rendered.enable_thinking,
    );

    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&v);
    let _ = &headers;
    let id = new_id("chatcmpl");
    let otel_req = a.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &v, &id).1
    });

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids,
        images,
        vis_pos_map,
        pos3_flat,
        vl_digest,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg::from(&sampling),
        seed: sampling.seed.unwrap_or_else(crate::request_opts::random_seed),
        eos_ids: a.settings.eos_ids.clone(),
        think_budget,
        schema: req_schema.mask.clone(),
        loop_detect: a.settings.loop_detect,
        logprobs,
        tx: ev_tx,
    };
    if a.worker.submit(job).is_err() {
        return err_resp(ApiError {
            status: 503,
            code: "service_unavailable",
            message: "hy4 worker channel closed".into(),
        });
    }

    let model_name = a.settings.model_name.clone();
    let tok = Arc::clone(&a.tok);
    let eos_ids = a.settings.eos_ids.clone();
    let tools_offered = rendered.tools_offered;
    let max_calls = rendered.max_calls;
    let catalogue = rendered.catalogue;
    let in_thinking = rendered.enable_thinking;
    let turn_trace = trace_ctx
        .then(|| crate::tool_trace::capture(&rendered.prompt_text, json!({"id": id, "model": model_name})))
        .flatten();

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            let mut asm = Hy4OutputAssembler::new(
                in_thinking,
                tools_offered,
                catalogue,
                max_calls,
                eos_ids,
                stops,
            )
            .with_eos_control(min_tokens, ignore_eos);
            let mut scrubber = scrub_msgs
                .as_ref()
                .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
            let mut raw_ids: Vec<u32> = Vec::new();
            let mut trace_deltas: Vec<Delta> = Vec::new();
            let mut lp_items: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut cached_tokens = 0usize;
            let mut n_out = 0usize;
            let mut sent_role = false;
            let mut ot_started = false;
            let mut end_reason = EndReason::Stop;
            let created = now_unix();

            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    WorkerEvent::Admitted(c) => {
                        cached_tokens = c;
                    }
                    WorkerEvent::Logprob(lp) => lp_items.push(lp),
                    WorkerEvent::Token(tid) => {
                        n_out += 1;
                        raw_ids.push(tid);
                        let raw_ds = asm.push_token(&tok, tid);
                        if turn_trace.is_some() {
                            trace_deltas.extend(raw_ds.clone());
                        }
                        let ds = apply_scrub(raw_ds, scrubber.as_mut());
                        for d in ds {
                            let mut delta = json!({});
                            if !sent_role {
                                delta["role"] = json!("assistant");
                                sent_role = true;
                            }
                            match d {
                                Delta::Reasoning(r) => delta["reasoning_content"] = json!(r),
                                Delta::Content(c) => delta["content"] = json!(c),
                                Delta::Call { index, id: cid, name, arguments } => {
                                    delta["tool_calls"] = json!([{
                                        "index": index,
                                        "id": cid,
                                        "type": "function",
                                        "function": { "name": name, "arguments": arguments }
                                    }]);
                                }
                            }
                            let chunk_str = json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                            })
                            .to_string();
                            if let Some(ref ot) = otel_req {
                                if !ot_started {
                                    ot.start(&chunk_str);
                                    ot_started = true;
                                } else {
                                    ot.delta(&chunk_str);
                                }
                            }
                            if sse_tx.send(format!("data: {chunk_str}\n\n")).is_err() {
                                return;
                            }
                        }
                        if asm.stopped() {
                            break;
                        }
                    }
                    WorkerEvent::Done(er) => {
                        end_reason = er;
                        break;
                    }
                    WorkerEvent::Error(e) => {
                        let chunk = json!({"error": {"message": e, "type": "server_error"}});
                        let _ = sse_tx.send(format!("data: {chunk}\n\ndata: [DONE]\n\n"));
                        return;
                    }
                }
            }

            let raw_tail = asm.finish();
            if turn_trace.is_some() {
                trace_deltas.extend(raw_tail.clone());
            }
            let mut tail_ds = apply_scrub(raw_tail, scrubber.as_mut());
            tail_ds.extend(scrub_tail(scrubber.as_mut()));
            for d in tail_ds {
                let mut delta = json!({});
                if !sent_role {
                    delta["role"] = json!("assistant");
                    sent_role = true;
                }
                match d {
                    Delta::Reasoning(r) => delta["reasoning_content"] = json!(r),
                    Delta::Content(c) => delta["content"] = json!(c),
                    Delta::Call { index, id: cid, name, arguments } => {
                        delta["tool_calls"] = json!([{
                            "index": index,
                            "id": cid,
                            "type": "function",
                            "function": { "name": name, "arguments": arguments }
                        }]);
                    }
                }
                let chunk_str = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                })
                .to_string();
                if let Some(ref ot) = otel_req {
                    if !ot_started {
                        ot.start(&chunk_str);
                        ot_started = true;
                    } else {
                        ot.delta(&chunk_str);
                    }
                }
                let _ = sse_tx.send(format!("data: {chunk_str}\n\n"));
            }

            let f_str = finish_str(end_reason, asm.calls_emitted > 0);
            log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &trace_deltas, f_str);
            let mut end_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": f_str}]
            });
            if include_usage {
                end_chunk["usage"] = json!({
                    "prompt_tokens": n_prompt,
                    "completion_tokens": n_out,
                    "total_tokens": n_prompt + n_out,
                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                });
            }
            let end_chunk_str = end_chunk.to_string();
            if let Some(ot) = otel_req {
                if !ot_started {
                    ot.start(&end_chunk_str);
                }
                ot.end(&end_chunk_str);
            }
            let _ = sse_tx.send(format!("data: {end_chunk_str}\n\ndata: [DONE]\n\n"));
        });
        return sse_resp(sse_rx);
    }

    let mut asm = Hy4OutputAssembler::new(
        in_thinking,
        tools_offered,
        catalogue,
        max_calls,
        eos_ids,
        stops,
    )
    .with_eos_control(min_tokens, ignore_eos);
    let mut scrubber = scrub_msgs
        .as_ref()
        .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
    let mut raw_ids: Vec<u32> = Vec::new();
    let mut trace_deltas: Vec<Delta> = Vec::new();
    let mut lp_items: Vec<crate::request_opts::TokenLogprob> = Vec::new();
    let mut cached_tokens = 0usize;
    let mut n_out = 0usize;
    let mut end_reason = EndReason::Stop;
    let mut ds_all: Vec<Delta> = Vec::new();

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            WorkerEvent::Admitted(c) => {
                cached_tokens = c;
            }
            WorkerEvent::Logprob(lp) => lp_items.push(lp),
            WorkerEvent::Token(tid) => {
                n_out += 1;
                raw_ids.push(tid);
                let raw_ds = asm.push_token(&tok, tid);
                if turn_trace.is_some() {
                    trace_deltas.extend(raw_ds.clone());
                }
                ds_all.extend(apply_scrub(raw_ds, scrubber.as_mut()));
                if asm.stopped() {
                    break;
                }
            }
            WorkerEvent::Done(er) => {
                end_reason = er;
                break;
            }
            WorkerEvent::Error(e) => {
                return json_resp(500, json!({"error": {"message": e, "type": "server_error"}}).to_string());
            }
        }
    }
    let raw_tail = asm.finish();
    if turn_trace.is_some() {
        trace_deltas.extend(raw_tail.clone());
    }
    ds_all.extend(apply_scrub(raw_tail, scrubber.as_mut()));
    ds_all.extend(scrub_tail(scrubber.as_mut()));

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for d in ds_all {
        match d {
            Delta::Reasoning(s) => reasoning.push_str(&s),
            Delta::Content(s) => content.push_str(&s),
            Delta::Call { id: cid, name, arguments, .. } => tool_calls.push(json!({
                "id": cid,
                "type": "function",
                "function": { "name": name, "arguments": arguments }
            })),
        }
    }
    let f_str = finish_str(end_reason, !tool_calls.is_empty());
    log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &trace_deltas, f_str);

    let mut msg = json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) }
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = json!(tool_calls);
    }
    let lp_json = if logprobs.is_some() && !lp_items.is_empty() {
        let items: Vec<Value> = lp_items
            .iter()
            .map(|lp| {
                let tb = tok.token_bytes(lp.token_id, false);
                let top_v: Vec<Value> = lp
                    .top
                    .iter()
                    .map(|&(id, pr)| {
                        let b = tok.token_bytes(id, false);
                        json!({"token": String::from_utf8_lossy(&b), "logprob": pr, "bytes": b})
                    })
                    .collect();
                json!({"token": String::from_utf8_lossy(&tb), "logprob": lp.logprob, "bytes": tb, "top_logprobs": top_v})
            })
            .collect();
        json!({"content": items})
    } else {
        Value::Null
    };

    let resp_str = json!({
        "id": id,
        "object": "chat.completion",
        "created": now_unix(),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg,
            "logprobs": lp_json,
            "finish_reason": f_str
        }],
        "usage": {
            "prompt_tokens": n_prompt,
            "completion_tokens": n_out,
            "total_tokens": n_prompt + n_out,
            "prompt_tokens_details": { "cached_tokens": cached_tokens }
        }
    })
    .to_string();
    if let Some(ot) = otel_req {
        ot.start(&resp_str);
        ot.end(&resp_str);
    }
    json_resp(200, resp_str)
}

async fn text_completions(State(a): State<Arc<AppState>>, headers: HeaderMap, body: String) -> Response {
    metrics::add(&metrics::REQUESTS, 1);
    if !a.worker.alive() {
        return err_resp(ApiError {
            status: 503,
            code: "service_unavailable",
            message: "hy4 inference worker has exited".into(),
        });
    }
    let v: Value = match serde_json::from_str(&body) {
        Ok(x) => x,
        Err(e) => return err_resp(ApiError::bad(format!("invalid JSON request body: {e}"))),
    };
    if let Err(e) = crate::request_opts::validate_n(&v) {
        return err_resp(ApiError::bad(e));
    }
    let prompt_str = match v.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) if arr.first().and_then(Value::as_str).is_some() => {
            arr[0].as_str().unwrap().to_string()
        }
        _ => return err_resp(ApiError::bad("'prompt' string is required")),
    };
    let prompt_ids = if prompt_str.len() >= OFFLOAD_TOK_BYTES {
        let tok = Arc::clone(&a.tok);
        let ps = prompt_str.clone();
        match tokio::task::spawn_blocking(move || tok.encode(&ps, false)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return err_resp(ApiError::bad(format!("tokenize failed: {e}"))),
            Err(e) => return err_resp(ApiError::bad(format!("tokenize worker failed: {e}"))),
        }
    } else {
        match a.tok.encode(&prompt_str, false) {
            Ok(ids) => ids,
            Err(e) => return err_resp(ApiError::bad(format!("tokenize failed: {e}"))),
        }
    };
    let n_prompt = prompt_ids.len();
    if n_prompt >= a.settings.max_seq_len {
        return err_resp(ApiError::bad(format!(
            "prompt length {n_prompt} >= max_seq_len {}",
            a.settings.max_seq_len
        )));
    }
    let avail = a.settings.max_seq_len - n_prompt;
    let parsed_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false) {
        Ok(x) => x,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let max_new = parsed_max.map_or(avail, |m| m.min(avail));
    let sampling = match crate::request_opts::parse_sampling(
        &v,
        a.settings.temperature,
        a.settings.top_p,
        a.settings.top_k,
    ) {
        Ok(s) => s,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let stops = match crate::request_opts::parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let logprobs = match crate::request_opts::parse_completion_logprobs(&v) {
        Ok(r) => crate::request_opts::gate_logprobs_with_scrub(r),
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let return_as_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&v) {
        Ok(b) => b,
        Err(e) => return err_resp(ApiError::bad(e)),
    };
    let req_schema = crate::json_schema::compile_request_schema(
        crate::request_opts::resolve_schema_input(&v).as_ref(),
        &a.tok,
        false,
        None,
    );
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let id = new_id("cmpl");
    let otel_req = a.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &v, &id).1
    });

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids,
        images: Vec::new(),
        vis_pos_map: None,
        pos3_flat: Vec::new(),
        vl_digest: 0,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg::from(&sampling),
        seed: sampling.seed.unwrap_or_else(crate::request_opts::random_seed),
        eos_ids: a.settings.eos_ids.clone(),
        think_budget: crate::think_budget::resolve_request_budget(max_new, None, true),
        schema: req_schema.mask.clone(),
        loop_detect: a.settings.loop_detect,
        logprobs,
        tx: ev_tx,
    };
    if a.worker.submit(job).is_err() {
        return err_resp(ApiError {
            status: 503,
            code: "service_unavailable",
            message: "hy4 worker closed".into(),
        });
    }

    let model_name = a.settings.model_name.clone();
    let tok = Arc::clone(&a.tok);

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            let mut sm = StopMatcher::new(stops);
            let mut dec = tok.stream_decoder();
            let mut cached = 0usize;
            let mut n_out = 0usize;
            let mut f = "stop";
            let mut ot_started = false;
            let created = now_unix();
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    WorkerEvent::Admitted(c) => cached = c,
                    WorkerEvent::Token(tid) => {
                        n_out += 1;
                        let s = dec.push(tid);
                        if !s.is_empty() {
                            let piece = sm.push(&s);
                            if !piece.is_empty() {
                                let c_str = json!({
                                    "id": id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"text": piece, "index": 0, "logprobs": Value::Null, "finish_reason": Value::Null}]
                                })
                                .to_string();
                                if let Some(ref ot) = otel_req {
                                    if !ot_started {
                                        ot.start(&c_str);
                                        ot_started = true;
                                    } else {
                                        ot.delta(&c_str);
                                    }
                                }
                                if sse_tx.send(format!("data: {c_str}\n\n")).is_err() {
                                    return;
                                }
                            }
                            if sm.stopped {
                                break;
                            }
                        }
                    }
                    WorkerEvent::Done(er) => {
                        f = finish_str(er, false);
                        break;
                    }
                    WorkerEvent::Logprob(_) => {}
                    WorkerEvent::Error(_) => {
                        let _ = sse_tx.send("data: [DONE]\n\n".into());
                        return;
                    }
                }
            }
            let tail = format!("{}{}", dec.finish(), sm.finish());
            if !tail.is_empty() {
                let c_str = json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"text": tail, "index": 0, "logprobs": Value::Null, "finish_reason": Value::Null}]
                })
                .to_string();
                if let Some(ref ot) = otel_req {
                    if !ot_started {
                        ot.start(&c_str);
                        ot_started = true;
                    } else {
                        ot.delta(&c_str);
                    }
                }
                let _ = sse_tx.send(format!("data: {c_str}\n\n"));
            }
            let end_str = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"text": "", "index": 0, "logprobs": Value::Null, "finish_reason": f}],
                "usage": {
                    "prompt_tokens": n_prompt,
                    "completion_tokens": n_out,
                    "total_tokens": n_prompt + n_out,
                    "prompt_tokens_details": { "cached_tokens": cached }
                }
            })
            .to_string();
            if let Some(ot) = otel_req {
                if !ot_started {
                    ot.start(&end_str);
                }
                ot.end(&end_str);
            }
            let _ = sse_tx.send(format!("data: {end_str}\n\ndata: [DONE]\n\n"));
        });
        return sse_resp(sse_rx);
    }

    let mut sm = StopMatcher::new(stops);
    let mut dec = tok.stream_decoder();
    let mut out_text = String::new();
    let mut lp_items = Vec::new();
    let mut cached = 0usize;
    let mut n_out = 0usize;
    let mut f = "stop";
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            WorkerEvent::Admitted(c) => cached = c,
            WorkerEvent::Logprob(lp) => lp_items.push(lp),
            WorkerEvent::Token(tid) => {
                n_out += 1;
                let s = dec.push(tid);
                if !s.is_empty() {
                    out_text.push_str(&sm.push(&s));
                    if sm.stopped {
                        break;
                    }
                }
            }
            WorkerEvent::Done(er) => {
                f = finish_str(er, false);
                break;
            }
            WorkerEvent::Error(e) => {
                return json_resp(500, json!({"error": {"message": e, "type": "server_error"}}).to_string());
            }
        }
    }
    out_text.push_str(&dec.finish());
    out_text.push_str(&sm.finish());
    let lp_json = if logprobs.is_some() && !lp_items.is_empty() {
        crate::request_opts::completion_logprobs_json_ex(
            &lp_items,
            0,
            |tid| tok.token_bytes(tid, false),
            return_as_ids,
        )
    } else {
        Value::Null
    };
    let resp_str = json!({
        "id": id,
        "object": "text_completion",
        "created": now_unix(),
        "model": model_name,
        "choices": [{"text": out_text, "index": 0, "logprobs": lp_json, "finish_reason": f}],
        "usage": {
            "prompt_tokens": n_prompt,
            "completion_tokens": n_out,
            "total_tokens": n_prompt + n_out,
            "prompt_tokens_details": { "cached_tokens": cached }
        }
    })
    .to_string();
    if let Some(ot) = otel_req {
        ot.start(&resp_str);
        ot.end(&resp_str);
    }
    json_resp(200, resp_str)
}
