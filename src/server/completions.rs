//! `POST /v1/completions`: the `completions` handler. The `CompletionRequest` type lives in `mod.rs`.
//! Siblings: `engine.rs`, `logprobs.rs`, `sse.rs` provide the shared pieces; `mod.rs` has the map.

use super::*;

pub(super) async fn completions(
    State(state): State<AppState>,
    payload: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match payload { Ok(j) => j, Err(e) => return bad_json(e) };
    if let Some(n_val) = req.n.as_ref() {
        let wrap = serde_json::json!({"n": n_val});
        if let Err(msg) = crate::request_opts::validate_n(&wrap) {
            return bad_param(msg);
        }
    }
    if let Some(t) = req.temperature {
        if !t.is_finite() || t < 0.0 {
            return bad_param("'temperature' must be a finite number >= 0".into());
        }
    }
    if let Some(p) = req.top_p {
        if !p.is_finite() || !(p > 0.0 && p <= 1.0) {
            return bad_param("'top_p' must be a finite number in (0, 1]".into());
        }
    }
    if let Err(msg) = validate_penalties(req.repetition_penalty, req.presence_penalty,
                                         req.frequency_penalty, req.min_p) {
        return bad_param(msg);
    }
    if matches!(req.max_tokens, crate::request_opts::BudgetChoice::Cap(0)) {
        return bad_param("'max_tokens' must be at least 1 (or -1 for unlimited)".into());
    }
    let logprobs_req = match completion_logprobs_param(req.logprobs) {
        Ok(n) => n,
        Err(msg) => return bad_param(msg),
    };
    if let Some(pn) = req.prompt_logprobs {
        if pn > MAX_TOP_LOGPROBS {
            return bad_param(format!("prompt_logprobs must be between 0 and {MAX_TOP_LOGPROBS} (got {pn})"));
        }
    }
    let scrub_on = crate::tool_scrub::Mode::from_opt() != crate::tool_scrub::Mode::Off;
    let want_prompt_lp = !req.stream && !scrub_on
        && ((req.echo && logprobs_req.is_some()) || req.prompt_logprobs.is_some());
    let logprobs_n = if want_prompt_lp {
        crate::metrics::logprobs_request("served");
        logprobs_req
    } else {
        logprobs_gate(logprobs_req, &state, req.stream)
    };
    let (mut prompt_tokens, mut echo_text): (Vec<u32>, Option<String>) = match req.prompt.as_ref() {
        Some(serde_json::Value::String(t)) => match encode_off_thread(&state.tokenizer, t, true).await {
            Ok(v) => (v, if req.echo { Some(t.clone()) } else { None }),
            Err(e) => return (StatusCode::BAD_REQUEST, format!("tokenize failed: {e}")).into_response(),
        },
        // ISSUES 129: every element must be an integer in [0, vocab) — no element dropped, none truncated to u32
        // (an out-of-range id used to reach the GPU embedding gather unchecked)
        Some(serde_json::Value::Array(a)) if !a.is_empty() => match prompt_token_ids(a, state.tokenizer.vocab_size()) {
            Ok(v) => {
                let et = if req.echo { Some(state.tokenizer.decode(&v, false).unwrap_or_default()) } else { None };
                (v, et)
            }
            Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
        },
        _ => return (StatusCode::BAD_REQUEST,
                     "prompt must be a string or a non-empty token-id array".to_string()).into_response(),
    };
    match crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_tokens, req.truncate_prompt_tokens, false) {
        Ok(0) => {}
        Ok(dropped) => {
            crate::reprintln!(
                "[req] completions truncate_prompt_tokens: dropped the OLDEST {dropped} of {} prompt tokens (kept the last {})",
                dropped + prompt_tokens.len(),
                prompt_tokens.len()
            );
            if req.echo {
                echo_text = Some(state.tokenizer.decode(&prompt_tokens, false).unwrap_or_default());
            }
        }
        Err(msg) => return bad_param(msg),
    }
    let prompt_len = prompt_tokens.len();
    // WP02: the same context budget as the chat path — the decode headroom is reserved (this cap
    // ignored it and ran 3 rows past the KV window at the end of an uncapped request)
    let room = generation_room(state.max_seq_len, prompt_len, state.decode_headroom);
    if prompt_len + 8 >= state.max_seq_len || room.is_none() {
        return (StatusCode::BAD_REQUEST, format!(
            "prompt {} tokens leaves no room within max_seq_len {}", prompt_len, state.max_seq_len)).into_response();
    }
    let asked_max = match req.max_tokens {
        crate::request_opts::BudgetChoice::Unset => 16usize,
        crate::request_opts::BudgetChoice::Unlimited => usize::MAX,
        crate::request_opts::BudgetChoice::Cap(n) => n,
    };
    let req_max = asked_max.min(room.unwrap_or(0));
    let (d_temp, d_top_p, d_top_k) = state.sampling_defaults.no_think;
    let stops: Vec<String> = req.stop.into_iter().filter(|s| !s.is_empty()).collect();
    let (tx, mut rx, bl) = tok_channel(); // LR-5: `bl` counts consumed events in the loops below
    let request = BatchRequest {
        prompt: prompt_tokens.clone(),
        max_new: req_max,
        temperature: req.temperature.unwrap_or(d_temp),
        top_p: req.top_p.unwrap_or(d_top_p),
        top_k: req.top_k.unwrap_or(d_top_k),
        rep_penalty: req.repetition_penalty.unwrap_or(1.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        min_p: req.min_p.unwrap_or(0.0),
        min_new: req.min_tokens.unwrap_or(0).min(req_max),
        ignore_eos: req.ignore_eos.unwrap_or(false),
        tx,
        seed: req.seed,
        ckpt_at: None,
        domain: crate::batch::Domain::General,
        received_at: std::time::Instant::now(),
        image_embeds: None,
        image_spans: Vec::new(),
        schema: None,
        thinking_budget: crate::think_budget::resolve_request_budget(
            req_max,
            req.thinking_token_budget,
            true,
        ),
        logprobs: logprobs_n,
        prompt_logprobs: want_prompt_lp,
    };
    if admit_gate_busy() { return server_busy(); } // LR-4: --max-waiting
    let (_mn, _ie) = (request.min_new, request.ignore_eos);
    if !engine_ok() || state.scheduler.send(request).is_err() {
        return engine_unavailable(); // WP02
    }
    let mut mt = crate::metrics::Req::start(prompt_len); // /metrics
    crate::reprintln!("[req] completions prompt_tokens={} max_tokens={} min_tokens={} ignore_eos={} stream={}",
              prompt_len, req_max, _mn, _ie, req.stream);
    let model_name = req.model.clone().unwrap_or_else(|| state.model_name.clone());
    let cid = format!("cmpl-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();

    if req.stream {
        let t0 = std::time::Instant::now();
        let include_usage = completions_include_usage(req.stream_options.as_ref()); // item 6
        // LANERES1: the keep-alive frame shape (comment or empty-choices data frame) is decided
        // before the generator below moves cid/created/model_name into the stream.
        let ka_frame = sse_keepalive_frame(&cid, created, &model_name, "text_completion.chunk");
        let stream = async_stream::stream! {
            let mut ntok: usize = 0;
            let mut cached = 0usize; // #8.2: prefix-cache-served prompt tokens (the usage chunk)
            let mut first_tok: Option<std::time::Instant> = None;
            let mut echo_pending = echo_text;
            let mut stream_dec = state.tokenizer.stream_decoder();
            let mut hold_buf = String::new();
            let mut stop_hit = false;
            let lp_on = logprobs_n.is_some();
            let mut pending_lp: TokLp = None;
            let mut stream_lps: Vec<(u32, usize, usize, TokLp)> = Vec::new();
            let mut lp_cursor: usize = 0;
            let mut gen_bytes: usize = 0;
            let mut emitted_bytes: usize = 0;
            let mut char_offset: usize = echo_pending.as_deref().map_or(0, |p| p.chars().count());
            let as_ids = req.return_tokens_as_token_ids;
            let build_cmpl_lp = |a: usize, b: usize, slps: &[(u32, usize, usize, TokLp)], cur: &mut usize, base_char_off: usize| -> Option<serde_json::Value> {
                if !lp_on || b <= a { return None; }
                let mut items = Vec::new();
                while *cur < slps.len() {
                    let (tid, ts, te, ref lp_opt) = slps[*cur];
                    if te <= a && ts < a {
                        *cur += 1;
                        continue;
                    }
                    if ts >= b {
                        break;
                    }
                    if let Some((lp, top)) = lp_opt.as_ref() {
                        items.push(crate::request_opts::TokenLogprob {
                            token_id: tid,
                            logprob: *lp,
                            top: top.clone(),
                        });
                    }
                    *cur += 1;
                }
                if items.is_empty() { return None; }
                Some(crate::request_opts::completion_logprobs_json_ex(&items, base_char_off, |id| state.tokenizer.token_bytes(id, false), as_ids))
            };
            // WP02: closed without a Finish = engine failure; errors are an SSE error event + "stop"
            let mut finish = "error: engine stopped".to_string();
            while let Some(ev) = recv_counted(&mut rx, &bl).await { // LR-5: the one decrement (H0)
                match ev {
                    // v0.7.3 (#8.2): counted for /metrics, and reported in the usage chunk
                    // when the request asked for one (stream_options.include_usage).
                    TokEvent::Admitted { cached_tokens } => {
                        cached = cached_tokens as usize;
                        mt.cached(cached_tokens as u64);
                    }
                    TokEvent::StopInfo { .. } => {} // [gen]-line data; this path prints no [gen] line
                    TokEvent::Logprob { logprob, top } => {
                        if lp_on { pending_lp = Some((logprob, top)); }
                    }
                    TokEvent::PromptLogprobs(_) => {}
                    TokEvent::Tok(t) => {
                        if first_tok.is_none() { first_tok = Some(std::time::Instant::now()); }
                        if let Some(ep) = echo_pending.take() {
                            if !ep.is_empty() {
                                let echunk = serde_json::json!({
                                    "id": cid, "object": "text_completion.chunk", "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "text": ep, "finish_reason": null}],
                                });
                                yield Ok::<_, std::convert::Infallible>(Event::default().data(echunk.to_string()));
                            }
                        }
                        ntok += 1;
                        mt.tok();
                        let piece = stream_dec.push(t);
                        let ts = gen_bytes;
                        gen_bytes += piece.len();
                        let te = gen_bytes;
                        if lp_on {
                            stream_lps.push((t, ts, te, pending_lp.take()));
                        }
                        if stops.is_empty() {
                            if !piece.is_empty() {
                                let mut choice = serde_json::json!({"index": 0, "text": piece, "finish_reason": null});
                                if let Some(lpv) = build_cmpl_lp(emitted_bytes, emitted_bytes + piece.len(), &stream_lps, &mut lp_cursor, char_offset) {
                                    choice["logprobs"] = lpv;
                                }
                                emitted_bytes += piece.len();
                                char_offset += piece.chars().count();
                                let chunk = serde_json::json!({
                                    "id": cid, "object": "text_completion.chunk", "created": created,
                                    "model": model_name,
                                    "choices": [choice],
                                });
                                yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                            }
                        } else {
                            hold_buf.push_str(&piece);
                            if let Some(pos) = stops.iter().filter_map(|s| hold_buf.find(s.as_str())).min() {
                                let emit = hold_buf[..pos].to_string();
                                hold_buf.clear();
                                if !emit.is_empty() {
                                    let mut choice = serde_json::json!({"index": 0, "text": emit, "finish_reason": null});
                                    if let Some(lpv) = build_cmpl_lp(emitted_bytes, emitted_bytes + emit.len(), &stream_lps, &mut lp_cursor, char_offset) {
                                        choice["logprobs"] = lpv;
                                    }
                                    emitted_bytes += emit.len();
                                    char_offset += emit.chars().count();
                                    let chunk = serde_json::json!({
                                        "id": cid, "object": "text_completion.chunk", "created": created,
                                        "model": model_name,
                                        "choices": [choice],
                                    });
                                    yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                                }
                                stop_hit = true;
                                finish = "stop".to_string();
                                break;
                            }
                            let max_hold = stops.iter().map(|s| partial_overlap(&hold_buf, s)).max().unwrap_or(0);
                            let mut cut = hold_buf.len().saturating_sub(max_hold);
                            while cut > 0 && !hold_buf.is_char_boundary(cut) { cut -= 1; }
                            if cut > 0 {
                                let emit: String = hold_buf.drain(..cut).collect();
                                let mut choice = serde_json::json!({"index": 0, "text": emit, "finish_reason": null});
                                if let Some(lpv) = build_cmpl_lp(emitted_bytes, emitted_bytes + emit.len(), &stream_lps, &mut lp_cursor, char_offset) {
                                    choice["logprobs"] = lpv;
                                }
                                emitted_bytes += emit.len();
                                char_offset += emit.chars().count();
                                let chunk = serde_json::json!({
                                    "id": cid, "object": "text_completion.chunk", "created": created,
                                    "model": model_name,
                                    "choices": [choice],
                                });
                                yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                            }
                        }
                    }
                    TokEvent::Finish { reason } => { finish = reason; break; }
                }
            }
            drop(rx);
            if !stop_hit && !finish.starts_with("error") {
                let tail = stream_dec.finish();
                if stops.is_empty() {
                    if !tail.is_empty() {
                        let mut choice = serde_json::json!({"index": 0, "text": tail, "finish_reason": null});
                        if let Some(lpv) = build_cmpl_lp(emitted_bytes, emitted_bytes + tail.len(), &stream_lps, &mut lp_cursor, char_offset) {
                            choice["logprobs"] = lpv;
                        }
                        emitted_bytes += tail.len();
                        char_offset += tail.chars().count();
                        let chunk = serde_json::json!({
                            "id": cid, "object": "text_completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [choice],
                        });
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                    }
                } else {
                    hold_buf.push_str(&tail);
                    let emit = if let Some(pos) = stops.iter().filter_map(|s| hold_buf.find(s.as_str())).min() {
                        finish = "stop".to_string();
                        hold_buf[..pos].to_string()
                    } else {
                        std::mem::take(&mut hold_buf)
                    };
                    if !emit.is_empty() {
                        let mut choice = serde_json::json!({"index": 0, "text": emit, "finish_reason": null});
                        if let Some(lpv) = build_cmpl_lp(emitted_bytes, emitted_bytes + emit.len(), &stream_lps, &mut lp_cursor, char_offset) {
                            choice["logprobs"] = lpv;
                        }
                        emitted_bytes += emit.len();
                        char_offset += emit.chars().count();
                        let chunk = serde_json::json!({
                            "id": cid, "object": "text_completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [choice],
                        });
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
                    }
                }
            }
            if finish.starts_with("error") {
                crate::reprintln!("[req] completions stream ended in an engine error after {ntok} tokens: {finish}");
                yield Ok::<_, std::convert::Infallible>(Event::default().data(sse_error_event(&finish)));
            } else if let Some(ep) = echo_pending.take() {
                if !ep.is_empty() {
                    let echunk = serde_json::json!({
                        "id": cid, "object": "text_completion.chunk", "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": ep, "finish_reason": null}],
                    });
                    yield Ok::<_, std::convert::Infallible>(Event::default().data(echunk.to_string()));
                }
            }
            mt.finish(&finish);
            let fr = if finish == "length" { "length" } else { "stop" };
            let mut chunk = serde_json::json!({
                "id": cid, "object": "text_completion.chunk", "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "", "finish_reason": fr}],
            });
            if let Some(r) = stop_reason_of(&finish) {
                chunk["choices"][0]["stop_reason"] = serde_json::json!(r); // WP08
            }
            yield Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string()));
            if include_usage {
                let u = completions_usage_chunk(&cid, created, &model_name, prompt_len, ntok, cached,
                                                make_timings(t0, first_tok, prompt_len, ntok));
                yield Ok::<_, std::convert::Infallible>(Event::default().data(u.to_string()));
            }
            yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
            let dt = t0.elapsed().as_secs_f32();
            crate::reprintln!("[req] done   completions tok={} ({:.1} tok/s wall) finish={}", ntok, if dt>1e-6 {ntok as f32/dt} else {0.0}, fr);
        };
        // S-B9-REL-BENCHFIX: this stream never sent anything before its first token; it gets the
        // same idle comment frames as the chat stream (queue wait / long prefill).
        return sse_with_keepalive(stream, sse_keepalive(), ka_frame);
    }
    // non-streaming: collect everything, detokenize once, single response.
    let mut toks: Vec<u32> = Vec::with_capacity(req_max);
    let mut lps: Vec<TokLp> = Vec::new();
    let mut pending_lp: TokLp = None;
    let mut prompt_lps: Option<Vec<f32>> = None;
    // WP02: an engine error (or a channel closed without a Finish) is an HTTP error, not 200 "stop"
    let mut finish = "error: engine stopped".to_string();
    let mut stop_reason: Option<String> = None;
    let mut cached = 0usize; // v0.7.3 (#8.2): prefix-cache-served prompt tokens
    let mut stop_hit = false;
    let mut stop_dec = (!stops.is_empty()).then(|| state.tokenizer.stream_decoder());
    let mut stop_acc = String::new();
    while let Some(ev) = recv_counted(&mut rx, &bl).await { // LR-5: the one decrement (H2: this loop never decremented)
        match ev {
            TokEvent::Admitted { cached_tokens } => {
                cached = cached_tokens as usize;
                mt.cached(cached_tokens as u64); // /metrics counter
            }
            TokEvent::StopInfo { .. } => {} // [gen]-line data; this path prints no [gen] line
            TokEvent::Logprob { logprob, top } => { pending_lp = Some((logprob, top)); }
            TokEvent::PromptLogprobs(v) => { prompt_lps = Some(v); }
            TokEvent::Tok(t) => {
                toks.push(t);
                lps.push(pending_lp.take());
                mt.tok();
                if let Some(dec) = stop_dec.as_mut() {
                    stop_acc.push_str(&dec.push(t));
                    if stops.iter().any(|s| stop_acc.contains(s.as_str())) {
                        stop_hit = true;
                        finish = "stop".to_string();
                        break;
                    }
                }
            }
            TokEvent::Finish { reason } => {
                stop_reason = stop_reason_of(&reason); // WP08
                finish = reason;
                break;
            }
        }
    }
    drop(rx);
    if finish.starts_with("error") {
        mt.finish(&finish);
        return (engine_error_status(&finish), Json(serde_json::json!({"error": {
            "message": finish, "type": "server_error", "completion_tokens": toks.len(),
        }}))).into_response();
    }
    mt.finish(&finish);
    let mut finish = if finish == "length" { "length".to_string() } else { "stop".to_string() };
    let mut gen_text = state.tokenizer.decode(&toks, true).unwrap_or_default();
    if !stops.is_empty() {
        if let Some(pos) = stops.iter().filter_map(|s| gen_text.find(s.as_str())).min() {
            gen_text.truncate(pos);
            finish = "stop".to_string();
        } else if stop_hit {
            finish = "stop".to_string();
        }
    }
    let echo_char_off = echo_text.as_deref().map_or(0, |p| p.chars().count());
    let text = match &echo_text {
        Some(p) => format!("{p}{gen_text}"),
        None => gen_text.clone(),
    };
    dump_tokens(&cid, &toks);
    let mut json = serde_json::json!({
        "id": cid, "object": "text_completion", "created": created, "model": model_name,
        "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": null}],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": toks.len(),
                  "total_tokens": prompt_len + toks.len(),
                  "prompt_tokens_details": {"cached_tokens": cached}},
    });
    if let Some(r) = stop_reason {
        json["choices"][0]["stop_reason"] = serde_json::json!(r); // WP08
    }
    if want_prompt_lp && prompt_lps.is_some() {
        if let Some(plps) = prompt_lps.as_ref() {
            // OpenAI echoed `/v1/completions` logprobs: index 0 is null, indices 1..prompt_len are
            // teacher-forced FP64 log P(prompt[i] | prompt[..i]), followed by generated token logprobs.
            if req.echo && logprobs_n.is_some() {
                let as_ids = req.return_tokens_as_token_ids;
                let mut ts: Vec<String> = Vec::with_capacity(prompt_len + toks.len());
                let mut tl: Vec<Option<f32>> = Vec::with_capacity(prompt_len + toks.len());
                let mut tt: Vec<serde_json::Value> = Vec::with_capacity(prompt_len + toks.len());
                let mut to: Vec<usize> = Vec::with_capacity(prompt_len + toks.len());
                let mut char_pos = 0usize;
                for (i, &tid) in prompt_tokens.iter().enumerate() {
                    let s = String::from_utf8_lossy(&state.tokenizer.token_bytes(tid, false)).into_owned();
                    let lbl = if as_ids { format!("token_id:{tid}") } else { s.clone() };
                    to.push(char_pos);
                    char_pos += s.chars().count();
                    if i == 0 {
                        tl.push(None);
                        tt.push(serde_json::Value::Null);
                    } else {
                        let lp = plps.get(i - 1).copied();
                        tl.push(lp);
                        let mut m = serde_json::Map::new();
                        if let Some(v) = lp { m.insert(lbl.clone(), serde_json::json!(v)); }
                        tt.push(serde_json::Value::Object(m));
                    }
                    ts.push(lbl);
                }
                for (i, &tid) in toks.iter().enumerate() {
                    let s = String::from_utf8_lossy(&state.tokenizer.token_bytes(tid, false)).into_owned();
                    let lbl = if as_ids { format!("token_id:{tid}") } else { s.clone() };
                    to.push(char_pos);
                    char_pos += s.chars().count();
                    let lp_opt = lps.get(i).and_then(|o| o.as_ref());
                    tl.push(lp_opt.map(|x| x.0));
                    let mut m = serde_json::Map::new();
                    if let Some((v, top)) = lp_opt {
                        if top.is_empty() {
                            m.insert(lbl.clone(), serde_json::json!(v));
                        } else {
                            for &(alt_id, alt_lp) in top {
                                let k = if as_ids {
                                    format!("token_id:{alt_id}")
                                } else {
                                    String::from_utf8_lossy(&state.tokenizer.token_bytes(alt_id, false)).into_owned()
                                };
                                m.entry(k).or_insert(serde_json::json!(alt_lp));
                            }
                        }
                    }
                    tt.push(serde_json::Value::Object(m));
                    ts.push(lbl);
                }
                json["choices"][0]["logprobs"] = serde_json::json!({
                    "tokens": ts, "token_logprobs": tl, "top_logprobs": tt, "text_offset": to,
                });
            }
            // vLLM-compatible `prompt_logprobs` array when requested directly.
            if req.prompt_logprobs.is_some() {
                let mut plp_arr: Vec<serde_json::Value> = Vec::with_capacity(prompt_len);
                plp_arr.push(serde_json::Value::Null);
                for i in 1..prompt_len {
                    if let Some(&lp) = plps.get(i - 1) {
                        let tid = prompt_tokens[i];
                        let decoded = String::from_utf8_lossy(&state.tokenizer.token_bytes(tid, false)).into_owned();
                        let mut m = serde_json::Map::new();
                        m.insert(tid.to_string(), serde_json::json!({
                            "logprob": lp, "decoded_token": decoded,
                        }));
                        plp_arr.push(serde_json::Value::Object(m));
                    } else {
                        plp_arr.push(serde_json::Value::Null);
                    }
                }
                json["choices"][0]["prompt_logprobs"] = serde_json::Value::Array(plp_arr);
            }
        }
    } else if logprobs_n.is_some() {
        let mut lp_json = completion_logprobs_json_ex(
            &state.tokenizer, &state.stop_ids, &toks, &lps, &gen_text, req.return_tokens_as_token_ids
        ).unwrap_or_else(|| {
            crate::reprintln!("[req] logprobs: the engine sent no entry for some output token(s); returning null");
            serde_json::Value::Null
        });
        if echo_char_off > 0 {
            if let Some(arr) = lp_json.get_mut("text_offset").and_then(|v| v.as_array_mut()) {
                for v in arr.iter_mut() {
                    if let Some(o) = v.as_u64() { *v = serde_json::json!(o + echo_char_off as u64); }
                }
            }
        }
        json["choices"][0]["logprobs"] = lp_json;
    }
    (StatusCode::OK, axum::Json(json)).into_response()
}

