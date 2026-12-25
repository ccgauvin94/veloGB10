//! Axum HTTP/SSE handlers backed by [`super::ServeFamilyAdapter`].

use anyhow::{Context, Result};
use axum::{
    extract::{Path as AxumPath, State},
    http::{header, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::{FinishReason, PreparedRequest, ServeFamilyAdapter, StreamDelta};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

struct KitState<A: ServeFamilyAdapter> {
    adapter: Arc<A>,
    created: i64,
}

impl<A: ServeFamilyAdapter> Clone for KitState<A> {
    fn clone(&self) -> Self {
        Self {
            adapter: Arc::clone(&self.adapter),
            created: self.created,
        }
    }
}

fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_secs())
}

fn openai_error(status: StatusCode, msg: impl Into<String>, err_type: &str, code: &str) -> Response {
    crate::server::json_response(
        status.as_u16(),
        json!({
            "error": {
                "message": msg.into(),
                "type": err_type,
                "code": code,
            }
        })
        .to_string(),
    )
}

fn bad_request(msg: impl Into<String>) -> Response {
    openai_error(StatusCode::BAD_REQUEST, msg, "invalid_request_error", "invalid_request")
}

fn unavailable(msg: impl Into<String>) -> Response {
    openai_error(StatusCode::SERVICE_UNAVAILABLE, msg, "server_error", "engine_unavailable")
}

/// Build the complete OpenAI-compatible Axum [`Router`] for any [`ServeFamilyAdapter`].
pub fn build_router<A: ServeFamilyAdapter>(adapter: Arc<A>) -> Router {
    let state = KitState {
        adapter,
        created: unix_secs(),
    };
    let r = Router::new()
        .route("/health", get(handle_health::<A>))
        .route("/metrics", get(handle_metrics::<A>))
        .route("/v1/models", get(handle_models_list::<A>))
        .route("/v1/models/*id", get(handle_model_one::<A>))
        .route("/v1/chat/completions", post(handle_chat::<A>))
        .route("/v1/completions", post(handle_completions::<A>))
        .route("/v1/tokenize", post(handle_tokenize::<A>));
    crate::server::apply_common_shell(r).with_state(state)
}

/// Bind `host:port` with `TCP_NODELAY`, emit the canonical `boot_report::serving` line, and serve
/// until shutdown.
pub async fn serve_http<A: ServeFamilyAdapter>(
    adapter: Arc<A>,
    host: &str,
    port: u16,
    boot_line: crate::boot_report::ServingLine<'_>,
) -> Result<()> {
    let app = build_router(adapter);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    crate::boot_report::serving(&boot_line);
    axum::serve(listener, app)
        .tcp_nodelay(true)
        .await
        .context("axum::serve failed")
}

async fn handle_health<A: ServeFamilyAdapter>(State(st): State<KitState<A>>) -> Response {
    crate::server::health_response(st.adapter.worker_alive())
}

async fn handle_metrics<A: ServeFamilyAdapter>(State(st): State<KitState<A>>) -> Response {
    crate::server::metrics_response(st.adapter.render_metrics())
}

async fn handle_models_list<A: ServeFamilyAdapter>(State(st): State<KitState<A>>) -> Response {
    let card = crate::server::model_card(
        st.adapter.model_id(),
        st.created,
        st.adapter.owned_by(),
        st.adapter.max_model_len(),
    );
    crate::server::models_list_response(card)
}

async fn handle_model_one<A: ServeFamilyAdapter>(
    State(st): State<KitState<A>>,
    AxumPath(req_id): AxumPath<String>,
) -> Response {
    let req_id = req_id.trim_start_matches('/');
    let card = crate::server::model_card(
        st.adapter.model_id(),
        st.created,
        st.adapter.owned_by(),
        st.adapter.max_model_len(),
    );
    crate::server::model_one_response(req_id, st.adapter.model_id(), card)
}

async fn handle_tokenize<A: ServeFamilyAdapter>(
    State(st): State<KitState<A>>,
    Json(body): Json<Value>,
) -> Response {
    let text = match body.get("prompt").or_else(|| body.get("text")).and_then(Value::as_str) {
        Some(s) => s,
        None => return bad_request("missing required string field 'prompt' or 'text'"),
    };
    let add_special = body.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    match st.adapter.encode_text(text, add_special) {
        Ok(tokens) => crate::server::json_response(
            200,
            json!({
                "count": tokens.len(),
                "max_model_len": st.adapter.max_model_len(),
                "tokens": tokens,
            })
            .to_string(),
        ),
        Err(e) => bad_request(e),
    }
}

async fn handle_chat<A: ServeFamilyAdapter>(
    State(st): State<KitState<A>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.adapter.worker_alive() {
        return unavailable("inference worker is not running");
    }
    if let Err(e) = crate::request_opts::validate_n(&body) {
        return bad_request(e);
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let defs = st.adapter.default_sampling();
    let sampling = match crate::request_opts::parse_sampling(&body, defs.temperature, defs.top_p, defs.top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let seed = sampling.seed.unwrap_or_else(crate::request_opts::random_seed);
    let max_tokens = match crate::request_opts::parse_max_tokens(
        &body,
        Some(st.adapter.default_max_tokens()),
        false,
    ) {
        Ok(m) => m.unwrap_or(st.adapter.max_model_len()).min(st.adapter.max_model_len()),
        Err(e) => return bad_request(e),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&body) {
        Ok(m) => m,
        Err(e) => return bad_request(e),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&body) {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let stops = match crate::request_opts::parse_stops(body.get("stop")) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let req_lp = match crate::request_opts::parse_chat_logprobs(&body) {
        Ok(lp) => lp,
        Err(e) => return bad_request(e),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(req_lp);
    let srv_def = st.adapter.server_reasoning_defaults();
    let reasoning = match crate::reasoning_opts::resolve_request(
        &body,
        &srv_def,
        st.adapter.default_thinking_enabled(),
    ) {
        Ok(r) => r,
        Err(e) => return bad_request(e),
    };
    let schema = crate::request_opts::resolve_schema_input(&body);

    let (prompt_ids, opaque_payload) = match st.adapter.prepare_chat_prompt(&body, &reasoning) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let prompt_tokens = prompt_ids.len();

    let prep = PreparedRequest {
        prompt_ids,
        sampling,
        seed,
        max_tokens,
        min_tokens,
        ignore_eos,
        stops: stops.clone(),
        logprobs,
        return_tokens_as_token_ids: false,
        schema,
        reasoning,
        opaque_payload,
    };

    let mut rx = match st.adapter.submit(prep) {
        Ok(rx) => rx,
        Err(e) => return unavailable(e),
    };

    let req_id = next_id("chatcmpl");
    let created = unix_secs();
    let model = st.adapter.model_id().to_string();

    if stream {
        let adapter = Arc::clone(&st.adapter);
        let sse_stream = async_stream::stream! {
            let mut matcher = crate::request_opts::StopMatcher::new(stops);
            let mut comp_toks = 0usize;
            let mut final_prompt = prompt_tokens;
            let mut cached = 0usize;
            let mut finish = FinishReason::Stop;

            let role_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
            });
            yield Ok::<Event, Infallible>(Event::default().data(role_chunk.to_string()));

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamDelta::Token { id: _, text, logprob } => {
                        comp_toks += 1;
                        let emit = matcher.push(&text);
                        if !emit.is_empty() || logprob.is_some() {
                            let lp_val = logprob.map(|lp| {
                                crate::request_opts::chat_logprobs_json(&[lp], |tid| adapter.decode_token(tid).into_bytes())
                            });
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": emit},
                                    "logprobs": lp_val,
                                    "finish_reason": null
                                }]
                            });
                            yield Ok(Event::default().data(chunk.to_string()));
                        }
                        if matcher.stopped {
                            finish = FinishReason::Stop;
                            break;
                        }
                    }
                    StreamDelta::Done { finish_reason, prompt_tokens: pt, completion_tokens: ct, cached_tokens } => {
                        final_prompt = pt;
                        comp_toks = ct;
                        cached = cached_tokens;
                        finish = finish_reason;
                        break;
                    }
                    StreamDelta::Error(msg) => {
                        let err_ev = json!({"error": {"message": msg, "type": "server_error", "code": 500}});
                        yield Ok(Event::default().data(err_ev.to_string()));
                        break;
                    }
                }
            }

            let tail = matcher.finish();
            if !tail.is_empty() {
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                });
                yield Ok(Event::default().data(chunk.to_string()));
            }

            let mut end = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish.as_str()}]
            });
            if include_usage {
                end["usage"] = json!({
                    "prompt_tokens": final_prompt,
                    "completion_tokens": comp_toks,
                    "total_tokens": final_prompt + comp_toks,
                    "prompt_tokens_details": {"cached_tokens": cached}
                });
            }
            yield Ok(Event::default().data(end.to_string()));
            yield Ok(Event::default().data("[DONE]"));
        };
        let mut resp = Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response();
        resp.headers_mut()
            .insert("x-accel-buffering", HeaderValue::from_static("no"));
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return resp;
    }

    // Non-streaming chat completion
    let mut matcher = crate::request_opts::StopMatcher::new(stops);
    let mut raw_out = String::new();
    let mut lp_entries = Vec::new();
    let mut final_prompt = prompt_tokens;
    let mut comp_toks = 0usize;
    let mut cached = 0usize;
    let mut finish = FinishReason::Stop;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamDelta::Token { id: _, text, logprob } => {
                comp_toks += 1;
                raw_out.push_str(&matcher.push(&text));
                if let Some(lp) = logprob {
                    lp_entries.push(lp);
                }
                if matcher.stopped {
                    finish = FinishReason::Stop;
                    break;
                }
            }
            StreamDelta::Done { finish_reason, prompt_tokens: pt, completion_tokens: ct, cached_tokens } => {
                final_prompt = pt;
                comp_toks = ct;
                cached = cached_tokens;
                finish = finish_reason;
                break;
            }
            StreamDelta::Error(msg) => {
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, msg, "server_error", "engine_error");
            }
        }
    }
    raw_out.push_str(&matcher.finish());

    let (reasoning_txt, visible) = st.adapter.split_reasoning(&raw_out);
    let (content, tool_calls) = st.adapter.extract_tool_calls(&visible);
    if !tool_calls.is_empty() && finish == FinishReason::Stop {
        finish = FinishReason::ToolCalls;
    }
    let mut msg = json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(rc) = reasoning_txt {
        if !rc.is_empty() {
            msg["reasoning_content"] = Value::String(rc);
        }
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
    }
    let lp_json = if logprobs.is_some() && !lp_entries.is_empty() {
        Some(crate::request_opts::chat_logprobs_json(&lp_entries, |tid| {
            st.adapter.decode_token(tid).into_bytes()
        }))
    } else {
        None
    };

    crate::server::json_response(
        200,
        json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": msg,
                "logprobs": lp_json,
                "finish_reason": finish.as_str(),
            }],
            "usage": {
                "prompt_tokens": final_prompt,
                "completion_tokens": comp_toks,
                "total_tokens": final_prompt + comp_toks,
                "prompt_tokens_details": {"cached_tokens": cached}
            }
        })
        .to_string(),
    )
}

async fn handle_completions<A: ServeFamilyAdapter>(
    State(st): State<KitState<A>>,
    Json(body): Json<Value>,
) -> Response {
    if !st.adapter.worker_alive() {
        return unavailable("inference worker is not running");
    }
    if let Err(e) = crate::request_opts::validate_n(&body) {
        return bad_request(e);
    }
    let prompt_str = match body.get("prompt").and_then(Value::as_str) {
        Some(s) => s,
        None => return bad_request("missing required string field 'prompt'"),
    };
    let defs = st.adapter.default_sampling();
    let sampling = match crate::request_opts::parse_sampling(&body, defs.temperature, defs.top_p, defs.top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let seed = sampling.seed.unwrap_or_else(crate::request_opts::random_seed);
    let max_tokens = match crate::request_opts::parse_max_tokens(
        &body,
        Some(st.adapter.default_max_tokens()),
        false,
    ) {
        Ok(m) => m.unwrap_or(st.adapter.max_model_len()).min(st.adapter.max_model_len()),
        Err(e) => return bad_request(e),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&body) {
        Ok(m) => m,
        Err(e) => return bad_request(e),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&body) {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let stops = match crate::request_opts::parse_stops(body.get("stop")) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let req_lp = match crate::request_opts::parse_completion_logprobs(&body) {
        Ok(lp) => lp,
        Err(e) => return bad_request(e),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(req_lp);
    let return_tokens_as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&body) {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let prompt_ids = match st.adapter.encode_text(prompt_str, false) {
        Ok(ids) => ids,
        Err(e) => return bad_request(e),
    };
    let prompt_tokens = prompt_ids.len();

    let prep = PreparedRequest {
        prompt_ids,
        sampling,
        seed,
        max_tokens,
        min_tokens,
        ignore_eos,
        stops: stops.clone(),
        logprobs,
        return_tokens_as_token_ids,
        schema: crate::request_opts::resolve_schema_input(&body),
        reasoning: crate::reasoning_opts::ResolvedReasoning {
            enable_thinking: false,
            effort: None,
            budget: None,
            budget_choice: crate::request_opts::BudgetChoice::Unset,
        },
        opaque_payload: None,
    };

    let mut rx = match st.adapter.submit(prep) {
        Ok(rx) => rx,
        Err(e) => return unavailable(e),
    };

    let req_id = next_id("cmpl");
    let created = unix_secs();
    let model = st.adapter.model_id().to_string();

    let mut matcher = crate::request_opts::StopMatcher::new(stops);
    let mut text = String::new();
    let mut lp_entries = Vec::new();
    let mut final_prompt = prompt_tokens;
    let mut comp_toks = 0usize;
    let mut finish = FinishReason::Stop;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamDelta::Token { id: _, text: piece, logprob } => {
                comp_toks += 1;
                text.push_str(&matcher.push(&piece));
                if let Some(lp) = logprob {
                    lp_entries.push(lp);
                }
                if matcher.stopped {
                    finish = FinishReason::Stop;
                    break;
                }
            }
            StreamDelta::Done { finish_reason, prompt_tokens: pt, completion_tokens: ct, cached_tokens: _ } => {
                final_prompt = pt;
                comp_toks = ct;
                finish = finish_reason;
                break;
            }
            StreamDelta::Error(msg) => {
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, msg, "server_error", "engine_error");
            }
        }
    }
    text.push_str(&matcher.finish());

    let lp_json = if logprobs.is_some() && !lp_entries.is_empty() {
        Some(crate::request_opts::completion_logprobs_json_ex(
            &lp_entries,
            0,
            |tid| st.adapter.decode_token(tid).into_bytes(),
            return_tokens_as_token_ids,
        ))
    } else {
        None
    };

    crate::server::json_response(
        200,
        json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": lp_json,
                "finish_reason": finish.as_str(),
            }],
            "usage": {
                "prompt_tokens": final_prompt,
                "completion_tokens": comp_toks,
                "total_tokens": final_prompt + comp_toks,
            }
        })
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    struct MockAdapter;

    impl ServeFamilyAdapter for MockAdapter {
        fn family_name(&self) -> &'static str { "mock" }
        fn model_id(&self) -> &str { "org/mock-model" }
        fn max_model_len(&self) -> usize { 262_144 }
        fn worker_alive(&self) -> bool { true }

        fn prepare_chat_prompt(
            &self,
            _body: &Value,
            reasoning: &crate::reasoning_opts::ResolvedReasoning,
        ) -> Result<(Vec<u32>, Option<Arc<dyn std::any::Any + Send + Sync>>), String> {
            Ok((vec![if reasoning.enable_thinking { 2 } else { 1 }], None))
        }

        fn encode_text(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(text.bytes().map(|b| b as u32).collect())
        }

        fn decode_token(&self, id: u32) -> String {
            match id {
                10 => "hello".into(),
                11 => " STOP_NOW".into(),
                12 => " trailing".into(),
                _ => format!("tok{id}"),
            }
        }

        fn submit(
            &self,
            req: PreparedRequest,
        ) -> Result<tokio::sync::mpsc::UnboundedReceiver<StreamDelta>, String> {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let prompt_len = req.prompt_ids.len();
            let pieces: Vec<(u32, &str)> = if !req.reasoning.enable_thinking {
                vec![(10, "hello"), (11, " STOP_NOW"), (12, " trailing")]
            } else {
                vec![(10, "<think>hmm</think>hello")]
            };
            let max_t = req.max_tokens.min(pieces.len());
            for &(tid, txt) in pieces.iter().take(max_t) {
                let lp = req.logprobs.map(|_| crate::request_opts::TokenLogprob {
                    token_id: tid,
                    logprob: -0.25,
                    top: vec![(tid, -0.25), (99, -1.5)],
                });
                let _ = tx.send(StreamDelta::Token {
                    id: tid,
                    text: txt.to_string(),
                    logprob: lp,
                });
            }
            let _ = tx.send(StreamDelta::Done {
                finish_reason: if max_t < pieces.len() { FinishReason::Length } else { FinishReason::Stop },
                prompt_tokens: prompt_len,
                completion_tokens: max_t,
                cached_tokens: 0,
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn serve_kit_full_openai_contract() {
        let adapter = Arc::new(MockAdapter);
        let _router = build_router(Arc::clone(&adapter));
        let st = KitState { adapter, created: 1700000000 };

        // 1. /health + /v1/models/*id
        let resp = handle_health(State(st.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let resp = handle_model_one(State(st.clone()), AxumPath("/org/mock-model".to_string())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let resp = handle_model_one(State(st.clone()), AxumPath("/missing".to_string())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // 2. Chat with numeric reasoning_effort: 0 + stop sequence + logprobs + null max_completion_tokens
        let body = json!({
            "model": "org/mock-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0,
            "max_completion_tokens": null,
            "stop": ["STOP_NOW"],
            "logprobs": true,
            "top_logprobs": 2,
            "temperature": 0.7
        });
        let resp = handle_chat(State(st.clone()), Json(body)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "hello ");
        assert!(v["choices"][0]["logprobs"]["content"].is_array());

        // 3. Completions with return_tokens_as_token_ids: true
        let cbody = json!({
            "model": "org/mock-model",
            "prompt": "abc",
            "max_tokens": 1,
            "logprobs": 2,
            "return_tokens_as_token_ids": true
        });
        let resp = handle_completions(State(st.clone()), Json(cbody)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let cv: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(cv["choices"][0]["logprobs"]["tokens"][0], "token_id:10");

        // 4. Invalid n=2 -> clean 400
        let bad = json!({"model": "org/mock-model", "messages": [{"role": "user", "content": "hi"}], "n": 2});
        let resp = handle_chat(State(st), Json(bad)).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
}
