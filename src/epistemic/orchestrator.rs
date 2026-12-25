//! Non-blocking multi-segment `TokEvent` orchestrator for mid-thought epistemic web lookup.
//!
//! Sits cleanly between `AppState::scheduler` and `/v1/chat/completions` (both streaming SSE
//! and non-streaming JSON), so:
//! - Both streaming & non-streaming modes work identically with zero duplicated SSE logic.
//! - While web search runs (~500-900 ms), the paused segment's channel is dropped immediately
//!   so ZERO GPU lanes are blocked across all 32 concurrent lanes and TP=1..8.
//! - Resuming Segment k+1 reuses cached prompt + `<think>` prefix KV via `--prefix-cache`.
//! - When `--cognitive-lookup off` (default), this module is never entered (0 overhead).

use std::sync::Arc;
use std::time::Instant;

use tokio::sync::mpsc::UnboundedReceiver;

use crate::batch::{BatchRequest, TokEvent};
use crate::epistemic::config::{
    EpistemicConfig, CLAUSE_GRACE_TOKS, INITIAL_THINK_WARMUP_TOKS, MIN_MAX_TOKENS_FOR_LOOKUP,
    POST_INJECT_COOLDOWN_TOKS,
};
use crate::epistemic::electra::ElectraClassifier;
use crate::epistemic::search::{
    fetch_web_snippets, format_evidence_block, query_too_similar, synthesize_lookup_query,
    SynthQuery, EVIDENCE_OPEN_PREFIX,
};
use crate::epistemic::vitals::{compute_vitals, format_student_input, passes_pre_gate};
use crate::server::{generation_room, recv_counted, tok_channel, AppState, TokBacklog};

/// Server-wide loaded epistemic lookup runtime (created once at boot on the HTTP head).
pub struct EpistemicRuntime {
    pub cfg: EpistemicConfig,
    pub classifier: Arc<ElectraClassifier>,
}

impl EpistemicRuntime {
    /// Load configuration and classifier once at server boot.
    /// Returns `None` when `--cognitive-lookup off`.
    /// When `--cognitive-lookup` is enabled and configuration or classifier loading fails,
    /// prints a clear `FATAL:` diagnostic and exits gracefully (code 2) instead of silently
    /// serving with epistemic lookup disabled.
    pub fn from_opts() -> Option<Arc<Self>> {
        let cfg = match EpistemicConfig::from_opts() {
            Ok(Some(c)) => c,
            Ok(None) => return None,
            Err(e) => {
                eprintln!("FATAL: [epistemic-lookup] {e}");
                std::process::exit(2);
            }
        };

        let t0 = Instant::now();
        match ElectraClassifier::load(&cfg.classifier_dir) {
            Ok(clf) => {
                let clf = Arc::new(clf);
                // Warm up tokenizer + host_pool once so first live spike has minimal jitter.
                let warm_ms = clf
                    .score_text(
                        "phase: thinking | p1=0.50 m=0.10 H=1.00 | context: warmup | cands: a (0.50) | b (0.40)",
                    )
                    .map(|s| s.latency_ms)
                    .unwrap_or(0.0);
                crate::reprintln!(
                    "[epistemic-lookup] ON: backend={} thresh={:.2} max_lookups={} visible={} classifier={} (loaded in {:.0}ms, warmup {:.1}ms CPU)",
                    cfg.backend_label(),
                    cfg.threshold,
                    cfg.max_lookups,
                    cfg.visible,
                    cfg.classifier_dir.display(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    warm_ms
                );
                Some(Arc::new(Self {
                    cfg,
                    classifier: clf,
                }))
            }
            Err(e) => {
                eprintln!(
                    "FATAL: [epistemic-lookup] failed to load classifier from '{}': {e:#}",
                    cfg.classifier_dir.display()
                );
                std::process::exit(2);
            }
        }
    }
}

/// Request-scoped inputs needed to run the mid-thought epistemic relay.
pub struct EpistemicRelayArgs {
    pub state: AppState,
    pub runtime: Arc<EpistemicRuntime>,
    pub req_tag: String,
    pub user_question: String,
    pub base_prompt: Vec<u32>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub rep_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub min_p: f32,
    pub min_new: usize,
    pub ignore_eos: bool,
    pub seed: Option<u64>,
    pub ckpt_at: Option<usize>,
    pub domain: crate::batch::Domain,
    pub image_embeds: Option<Vec<f32>>,
    pub image_spans: Vec<crate::vision_encoder::ImageSpan>,
    pub thinking_budget: Option<usize>,
    pub client_logprobs: Option<u8>,
    pub think_close_str: &'static str,
    pub think_close_id: Option<u32>,
}

/// Decide whether a chat request is eligible for mid-thought epistemic lookup.
pub fn should_engage(
    state: &AppState,
    thinking_on: bool,
    has_schema: bool,
    max_new: usize,
    user_question: &str,
) -> bool {
    state.epistemic.is_some()
        && state.logprobs_ok
        && thinking_on
        && !has_schema
        && max_new >= MIN_MAX_TOKENS_FOR_LOOKUP
        && !user_question.trim().is_empty()
}

struct TriggeredSpike {
    tok: String,
    p_lookup: f32,
    top3: Vec<(String, f32)>,
    think_at_trigger: usize,
    /// Byte offset inside `think_text` where the strongest flagged subword starts.
    trigger_byte: usize,
    /// Number of consecutive epistemic spikes collapsed into this single lookup window.
    merged_spikes: usize,
    /// When triggered via the anti-self-invocation guard, carries the query the model started writing.
    self_invoked_query: Option<String>,
}

/// True for delimiters that terminate an identifier/flag/version word cleanly.
#[inline]
fn is_word_sep(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            ',' | ';' | ':' | '?' | '!' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`'
        )
}

/// True when `piece` finishes the triggered word (either starts a new word/delimiter or ends at one).
#[inline]
pub(crate) fn reaches_word_boundary(piece: &str) -> bool {
    if piece.is_empty() {
        return false;
    }
    if let Some(first) = piece.chars().next() {
        if is_word_sep(first) || piece == "." || piece.starts_with(". ") || piece.starts_with(".\n")
        {
            return true;
        }
    }
    if let Some(last) = piece.chars().last() {
        if is_word_sep(last) || last == '.' {
            return true;
        }
    }
    false
}

/// Extract the full completed word/identifier (e.g. `Serializable`, `--tls13-ciphers`, `0xFD2FB528`,
/// `RequestBodyLimitLayer`) containing `trigger_byte` inside `think_text`.
pub(crate) fn extract_completed_word(
    think_text: &str,
    trigger_byte: usize,
    fallback_tok: &str,
) -> String {
    if think_text.is_empty()
        || trigger_byte >= think_text.len()
        || !think_text.is_char_boundary(trigger_byte)
    {
        return fallback_tok.trim().to_string();
    }
    let mut anchor = trigger_byte;
    while anchor < think_text.len() {
        let ch = think_text[anchor..].chars().next().unwrap();
        if is_word_sep(ch) {
            anchor += ch.len_utf8();
        } else {
            break;
        }
    }
    if anchor >= think_text.len() {
        return fallback_tok.trim().to_string();
    }
    let mut start = anchor;
    for (idx, ch) in think_text[..anchor].char_indices().rev() {
        if is_word_sep(ch) {
            break;
        }
        start = idx;
    }
    let mut end = anchor;
    for (off, ch) in think_text[anchor..].char_indices() {
        if is_word_sep(ch) {
            break;
        }
        end = anchor + off + ch.len_utf8();
    }
    let span = think_text[start..end]
        .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '?' | '!'));
    if span.is_empty() {
        fallback_tok.trim().to_string()
    } else {
        span.chars().take(64).collect()
    }
}

/// Spawn the asynchronous multi-segment epistemic relay task and return the outer `(rx, bl)`
/// drop-in replacement for direct scheduler submission.
pub fn spawn_epistemic_chat_relay(
    args: EpistemicRelayArgs,
) -> (UnboundedReceiver<TokEvent>, TokBacklog) {
    let (outer_tx, outer_rx, outer_bl) = tok_channel();

    tokio::spawn(async move {
        let EpistemicRelayArgs {
            state,
            runtime,
            req_tag,
            user_question,
            base_prompt,
            max_new,
            temperature,
            top_p,
            top_k,
            rep_penalty,
            presence_penalty,
            frequency_penalty,
            min_p,
            min_new,
            ignore_eos,
            seed,
            ckpt_at,
            domain,
            image_embeds,
            image_spans,
            thinking_budget,
            client_logprobs,
            think_close_str,
            think_close_id,
        } = args;

        let max_lookups = runtime.cfg.max_lookups;
        let max_segs = max_lookups + 3; // allows dedup skips without prematurely capping the final segment

        // Token IDs generated or injected so far (appended to `base_prompt` on resume).
        let mut model_accum_ids: Vec<u32> = Vec::with_capacity(512);
        // Decoded `<think>` text accumulated so far (for classifier context & query synthesis).
        let mut think_text = String::with_capacity(2048);
        let mut stream_dec = state.tokenizer.stream_decoder();

        let mut in_think = true;
        let mut total_emitted_client: usize = 0;
        let mut think_toks_total: usize = 0;
        let mut lookups_done: usize = 0;
        let mut abstains_done: usize = 0;
        let mut seen_queries: Vec<String> = Vec::new();
        let mut admitted_sent = false;
        let mut clf_evals: usize = 0;
        let mut self_invoke_intercepts: usize = 0;

        for seg in 0..max_segs {
            if outer_tx.is_closed() {
                return;
            }
            let mut seg_prompt =
                Vec::with_capacity(base_prompt.len() + model_accum_ids.len());
            seg_prompt.extend_from_slice(&base_prompt);
            seg_prompt.extend_from_slice(&model_accum_ids);

            let Some(ctx_room) =
                generation_room(state.max_seq_len, seg_prompt.len(), state.decode_headroom)
            else {
                let _ = outer_tx.send(TokEvent::Finish {
                    reason: "length".to_string(),
                });
                return;
            };
            let rem_new = max_new.saturating_sub(total_emitted_client).min(ctx_room);
            if rem_new == 0 {
                let _ = outer_tx.send(TokEvent::Finish {
                    reason: "length".to_string(),
                });
                return;
            }

            // NOTE: `ThinkBudget::new` already counts every token in `seg_prompt` after `<think>`,
            // so pass the original `thinking_budget` directly (never double-subtract `think_toks_total`)!
            let rem_think_room = thinking_budget.map(|b| b.saturating_sub(think_toks_total));
            let can_pause_this_seg = in_think
                && lookups_done < max_lookups
                && !(lookups_done == 0 && abstains_done >= 2)
                && seg + 1 < max_segs
                && rem_new > 128
                && rem_think_room.map_or(true, |r| r > 64);

            // Request internal top-5 logprobs ONLY while lookup can still trigger; once exhausted
            // or past </think>, drop to `client_logprobs` for zero extra overhead!
            let seg_logprobs = if can_pause_this_seg {
                Some(client_logprobs.unwrap_or(5).max(5))
            } else {
                client_logprobs
            };

            let seg_seed = seed.map(|s| {
                if seg == 0 {
                    s
                } else {
                    s.wrapping_add((seg as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                }
            });

            let (seg_tx, mut seg_rx, seg_bl) = tok_channel();
            let seg_req = BatchRequest {
                prompt: seg_prompt,
                max_new: rem_new,
                temperature,
                received_at: Instant::now(),
                top_p,
                top_k,
                rep_penalty,
                presence_penalty,
                frequency_penalty,
                min_p,
                min_new: if seg == 0 { min_new } else { 0 },
                ignore_eos,
                tx: seg_tx,
                seed: seg_seed,
                ckpt_at: if seg == 0 { ckpt_at } else { None },
                domain,
                // Vision embeds belong to prompt positions; carry them if present so image prompts work too.
                image_embeds: image_embeds.clone(),
                image_spans: image_spans.clone(),
                schema: None,
                thinking_budget,
                logprobs: seg_logprobs,
                prompt_logprobs: false,
            };

            if !crate::server::engine_ok() || state.scheduler.send(seg_req).is_err() {
                let _ = outer_tx.send(TokEvent::Finish {
                    reason: "error: engine stopped".to_string(),
                });
                return;
            }

            let min_toks_guard = if lookups_done == 0 && seg == 0 {
                INITIAL_THINK_WARMUP_TOKS
            } else {
                POST_INJECT_COOLDOWN_TOKS
            };

            let mut seg_tok_idx: usize = 0;
            let mut pending_lp: Option<(f32, Vec<(u32, f32)>)> = None;
            let mut triggered: Option<TriggeredSpike> = None;
            let mut grace_toks: usize = 0;
            let mut paused_for_lookup = false;
            let mut finished_reason: Option<String> = None;

            while let Some(ev) = recv_counted(&mut seg_rx, &seg_bl).await {
                if outer_tx.is_closed() {
                    drop(seg_rx);
                    return;
                }
                match ev {
                    TokEvent::Admitted { cached_tokens } => {
                        if !admitted_sent {
                            admitted_sent = true;
                            let _ = outer_tx.send(TokEvent::Admitted { cached_tokens });
                        }
                    }
                    TokEvent::Logprob { logprob, top } => {
                        if client_logprobs.is_some() {
                            let _ = outer_tx.send(TokEvent::Logprob {
                                logprob,
                                top: top.clone(),
                            });
                        }
                        pending_lp = Some((logprob, top));
                    }
                    TokEvent::PromptLogprobs(v) => {
                        if seg == 0 {
                            let _ = outer_tx.send(TokEvent::PromptLogprobs(v));
                        }
                    }
                    TokEvent::StopInfo { p, rank, sampled } => {
                        let _ = outer_tx.send(TokEvent::StopInfo { p, rank, sampled });
                    }
                    TokEvent::Tok(t) => {
                        let lp_now = pending_lp.take();
                        seg_tok_idx += 1;
                        let piece = stream_dec.push(t);

                        let hit_close = in_think
                            && (think_close_id == Some(t)
                                || (!think_close_str.is_empty() && piece.contains(think_close_str)));

                        // Anti-self-invocation check (Finding #2): if the model starts imitating
                        // our `[Web evidence for "` syntax inside `<think>` after an earlier
                        // injection, intercept it BEFORE it can fabricate a fake verified snippet!
                        // Never pause on the final segment (`seg + 1 >= max_segs`) or after 2
                        // intercepts so the model always finishes `</think>` and emits its answer.
                        let mut suppress_tok_and_pause = false;
                        if in_think
                            && !hit_close
                            && lookups_done > 0
                            && seg + 1 < max_segs
                            && self_invoke_intercepts < 2
                        {
                            let mut probe_tail = String::with_capacity(64);
                            let tail_s = crate::epistemic::vitals::tail_chars(&think_text, 48);
                            probe_tail.push_str(tail_s);
                            probe_tail.push_str(&piece);
                            if let Some(pos) = probe_tail.find(EVIDENCE_OPEN_PREFIX) {
                                // Check whether the model closed the quote+colon or just started emitting the tag.
                                let after = &probe_tail[pos + EVIDENCE_OPEN_PREFIX.len()..];
                                if !can_pause_this_seg {
                                    // Lookup budget exhausted: interrupt & nudge to continue without forging.
                                    self_invoke_intercepts += 1;
                                    suppress_tok_and_pause = true;
                                } else if let Some(q_end) = after.find("\":") {
                                    let model_q = after[..q_end].trim().to_string();
                                    self_invoke_intercepts += 1;
                                    // Emit this closing `":` token so the model's line terminates cleanly,
                                    // then inject the real verified snippets right underneath!
                                    if outer_tx.send(TokEvent::Tok(t)).is_err() {
                                        drop(seg_rx);
                                        return;
                                    }
                                    model_accum_ids.push(t);
                                    total_emitted_client += 1;
                                    think_toks_total += 1;
                                    let trig_byte = think_text.len();
                                    think_text.push_str(&piece);
                                    triggered = Some(TriggeredSpike {
                                        tok: piece.clone(),
                                        p_lookup: 1.0,
                                        top3: Vec::new(),
                                        think_at_trigger: think_toks_total,
                                        trigger_byte: trig_byte,
                                        merged_spikes: 1,
                                        self_invoked_query: if model_q.len() >= 4 {
                                            Some(model_q)
                                        } else {
                                            None
                                        },
                                    });
                                    paused_for_lookup = true;
                                    break;
                                }
                            }
                        }

                        if suppress_tok_and_pause {
                            // Do NOT emit the forged `[Web evidence ...` token; nudge back cleanly.
                            let nudge = "\n(No more web lookups available; continuing directly with what I already verified.)\n";
                            if let Ok(nudge_ids) = state.tokenizer.encode_literal_no_added(nudge) {
                                for &nid in &nudge_ids {
                                    model_accum_ids.push(nid);
                                    think_toks_total += 1;
                                    if runtime.cfg.visible {
                                        let _ = outer_tx.send(TokEvent::Tok(nid));
                                        total_emitted_client += 1;
                                    }
                                }
                                think_text.push_str(nudge);
                            }
                            crate::reprintln!(
                                "[epistemic-lookup] req={req_tag} seg={seg} blocked self-invoked evidence tag (intercept #{self_invoke_intercepts})"
                            );
                            paused_for_lookup = true;
                            triggered = None;
                            break;
                        }

                        // Forward token cleanly to client and record in model prefix.
                        if outer_tx.send(TokEvent::Tok(t)).is_err() {
                            drop(seg_rx);
                            return;
                        }
                        model_accum_ids.push(t);
                        total_emitted_client += 1;

                        if hit_close {
                            in_think = false;
                            continue;
                        }
                        if !in_think {
                            continue;
                        }

                        think_toks_total += 1;
                        let think_before = think_text.len();
                        think_text.push_str(&piece);

                        // Also detect multi-token `</think>` closing sequence split across chunks.
                        if !think_close_str.is_empty() && think_text.ends_with(think_close_str) {
                            in_think = false;
                            continue;
                        }

                        // Evaluate fast pre-gate + pure-Rust ELECTRA classifier on uncertain spikes.
                        // Even after a trigger latches, keep scoring across the short word-completion
                        // window so consecutive subword spikes collapse into ONE lookup anchored on
                        // the strongest `p_lookup` spike rather than firing duplicate lookups.
                        let just_latched;
                        if can_pause_this_seg && seg_tok_idx >= min_toks_guard {
                            let mut new_latch = false;
                            if let Some((_, ref top)) = lp_now {
                                let tok_ref = &state.tokenizer;
                                let vitals = compute_vitals(top, |id| {
                                    String::from_utf8_lossy(&tok_ref.token_bytes(id, false))
                                        .into_owned()
                                });
                                if passes_pre_gate(&piece, &vitals) {
                                    let input_str = format_student_input(
                                        "thinking",
                                        &think_text[..think_before],
                                        &vitals,
                                    );
                                    let clf = Arc::clone(&runtime.classifier);
                                    clf_evals += 1;
                                    let scored = tokio::task::spawn_blocking(move || {
                                        clf.score_text(&input_str)
                                    })
                                    .await;
                                    if let Ok(Ok(sc)) = scored {
                                        if sc.p_lookup >= runtime.cfg.threshold {
                                            match triggered.as_mut() {
                                                None => {
                                                    triggered = Some(TriggeredSpike {
                                                        tok: piece.clone(),
                                                        p_lookup: sc.p_lookup,
                                                        top3: vitals
                                                            .top5
                                                            .iter()
                                                            .take(3)
                                                            .cloned()
                                                            .collect(),
                                                        think_at_trigger: think_toks_total,
                                                        trigger_byte: think_before,
                                                        merged_spikes: 1,
                                                        self_invoked_query: None,
                                                    });
                                                    new_latch = true;
                                                }
                                                Some(prev) => {
                                                    prev.merged_spikes += 1;
                                                    if sc.p_lookup > prev.p_lookup {
                                                        prev.tok = piece.clone();
                                                        prev.p_lookup = sc.p_lookup;
                                                        prev.top3 = vitals
                                                            .top5
                                                            .iter()
                                                            .take(3)
                                                            .cloned()
                                                            .collect();
                                                        prev.think_at_trigger = think_toks_total;
                                                        prev.trigger_byte = think_before;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            just_latched = new_latch;
                        } else {
                            just_latched = false;
                        }

                        if triggered.is_some() {
                            if !just_latched {
                                grace_toks += 1;
                            }
                            let word_done = if just_latched {
                                piece
                                    .chars()
                                    .last()
                                    .map_or(false, |c| is_word_sep(c) || c == '.')
                            } else {
                                reaches_word_boundary(&piece)
                            };
                            if grace_toks >= CLAUSE_GRACE_TOKS || word_done {
                                paused_for_lookup = true;
                                break;
                            }
                        }
                    }
                    TokEvent::Finish { reason } => {
                        finished_reason = Some(reason);
                        break;
                    }
                }
            }

            // Immediately drop segment receiver -> scheduler cancels GPU lane right away!
            drop(seg_rx);

            if let Some(reason) = finished_reason {
                if lookups_done > 0 || abstains_done > 0 {
                    crate::reprintln!(
                        "[epistemic-lookup] req={req_tag} done lookups={lookups_done} abstains={abstains_done} clf_evals={clf_evals} think_toks={think_toks_total} finish={reason}"
                    );
                }
                let _ = outer_tx.send(TokEvent::Finish { reason });
                return;
            }

            if !paused_for_lookup {
                // Channel closed unexpectedly without Finish -> engine stopped.
                let _ = outer_tx.send(TokEvent::Finish {
                    reason: "error: engine stopped".to_string(),
                });
                return;
            }

            // If we broke out only for anti-self-invocation nudge (triggered == None), resume directly.
            let Some(trig) = triggered else {
                continue;
            };

            // ---- LIVE ASYNC QUERY SYNTHESIS + WEB SEARCH + INJECTION ----
            let continuation_only = trig.self_invoked_query.is_some();
            let focus_span = extract_completed_word(&think_text, trig.trigger_byte, &trig.tok);
            let query = match trig.self_invoked_query {
                Some(q) => q,
                None => match synthesize_lookup_query(
                    &state,
                    &user_question,
                    &think_text,
                    &focus_span,
                    &trig.top3,
                )
                .await
                {
                    SynthQuery::Query(q) => q,
                    SynthQuery::Skip { reason, raw } => {
                        abstains_done += 1;
                        crate::reprintln!(
                            "[epistemic-lookup] req={req_tag} seg={seg} think={} span={:?} (tok={:?}, merged={}) p_lkp={:.3} abstain_skip reason={reason} raw={raw:?}",
                            trig.think_at_trigger,
                            focus_span,
                            trig.tok,
                            trig.merged_spikes,
                            trig.p_lookup,
                        );
                        continue;
                    }
                },
            };

            if !continuation_only && query_too_similar(&query, &seen_queries) {
                crate::reprintln!(
                    "[epistemic-lookup] req={req_tag} seg={seg} think={} span={:?} (tok={:?}, merged={}) p_lkp={:.3} dedup_skip q={:?}",
                    trig.think_at_trigger,
                    focus_span,
                    trig.tok,
                    trig.merged_spikes,
                    trig.p_lookup,
                    query
                );
                continue;
            }
            seen_queries.push(query.clone());

            match fetch_web_snippets(&runtime.cfg, &query).await {
                Ok((results, ms)) => {
                    let block = format_evidence_block(&query, &results, continuation_only);
                    match state.tokenizer.encode_literal_no_added(&block) {
                        Ok(inject_ids) if !inject_ids.is_empty() => {
                            let n_inj = inject_ids.len();
                            for &id in &inject_ids {
                                model_accum_ids.push(id);
                                think_toks_total += 1;
                                if runtime.cfg.visible {
                                    if outer_tx.send(TokEvent::Tok(id)).is_err() {
                                        return;
                                    }
                                    total_emitted_client += 1;
                                }
                            }
                            think_text.push_str(&block);
                            lookups_done += 1;
                            crate::reprintln!(
                                "[epistemic-lookup] req={req_tag} seg={seg} think={} span={:?} (tok={:?}, merged={}) p_lkp={:.3} q={:?} -> {} snippet(s) ({:.0}ms, +{}t injected, visible={})",
                                trig.think_at_trigger,
                                focus_span,
                                trig.tok,
                                trig.merged_spikes,
                                trig.p_lookup,
                                query,
                                results.len().min(3),
                                ms,
                                n_inj,
                                runtime.cfg.visible
                            );
                        }
                        Ok(_) => {}
                        Err(e) => {
                            crate::reprintln!(
                                "[epistemic-lookup] req={req_tag} encode evidence failed: {e:#}"
                            );
                        }
                    }
                }
                Err(e) => {
                    crate::reprintln!(
                        "[epistemic-lookup] req={req_tag} seg={seg} search failed for q={:?}: {e:#} (resuming without injection)",
                        query
                    );
                }
            }
        }

        // Fallback finish if loop exhausted max_segs cleanly
        let _ = outer_tx.send(TokEvent::Finish {
            reason: "length".to_string(),
        });
    });

    (outer_rx, outer_bl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_full_word_from_midword_subword_triggers() {
        let t1 = "PostgreSQL introduced Serializable Snapshot Isolation";
        let b1 = t1.find(" Serializable").unwrap();
        assert_eq!(extract_completed_word(t1, b1, " S"), "Serializable");

        let t2 = "The Zstandard magic number is 0xFD2FB528.";
        let b2 = t2.find("xFD").unwrap();
        assert_eq!(extract_completed_word(t2, b2, "xFD"), "0xFD2FB528");

        let t3 = "Use curl `--tls13-ciphers` for TLS 1.3.";
        let b3 = t3.find("tls").unwrap();
        assert_eq!(extract_completed_word(t3, b3, "tls"), "--tls13-ciphers");

        let t4 = "Middleware struct RequestBodyLimitLayer handles caps";
        let b4 = t4.find("Body").unwrap();
        assert_eq!(extract_completed_word(t4, b4, "Body"), "RequestBodyLimitLayer");

        let t5 = "SQLite 3.37.0 added STRICT tables";
        let b5 = t5.find("37").unwrap();
        assert_eq!(extract_completed_word(t5, b5, "37"), "3.37.0");
    }

    #[test]
    fn word_boundary_detection_handles_subwords_and_delimiters() {
        assert!(!reaches_word_boundary("13"));
        assert!(!reaches_word_boundary("-ciphers"));
        assert!(!reaches_word_boundary("erializable"));
        assert!(reaches_word_boundary(" Snapshot"));
        assert!(reaches_word_boundary("."));
        assert!(reaches_word_boundary(". "));
        assert!(reaches_word_boundary("ciphers,"));
        assert!(reaches_word_boundary(")\n"));
    }
}
