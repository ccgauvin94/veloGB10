//! `nemochonk::chat::template` — Exact Tekken v15 chat, tool-calling, `[MODEL_SETTINGS]`,
//! `[THINK]`/`[/THINK]`, and multimodal `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` prompt renderer.
//!
//! Routes all reasoning effort / thinking toggles through the universal shared module
//! `crate::reasoning_opts`. When thinking is disabled (`reasoning_effort: 0 / "none" / off`)
//! and `tekken.json` omits `"none"` from `model_settings_builder.reasoning_effort.values`
//! (as on `NemoChonk-Nano-95B` and `NemoChonk-Flash-422B` whose enum is `["low", "high", "max"]`),
//! we emit `{"reasoning_effort": "low"}` in `[MODEL_SETTINGS]` AND append an empty closed
//! `[THINK][/THINK]` (`[34, 35]`) assistant prefix so the model produces 0 reasoning tokens.

use super::tekken::{TekkenImageConfig, TekkenTokenizer};
use crate::reasoning_opts::{EffortLevel, ResolvedReasoning};
use anyhow::{bail, Result};
use serde_json::{Map, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

const TOK_REUSE_MAX_ENTRIES: usize = 256;
const TOK_REUSE_MAX_TEXT_BYTES: usize = 256 * 1024;

struct TokReuseLru {
    map: HashMap<(usize, String), Vec<u32>>,
    order: VecDeque<(usize, String)>,
}

fn encode_ordinary_cached(tok: &TekkenTokenizer, text: &str) -> Vec<u32> {
    if text.is_empty()
        || text.len() > TOK_REUSE_MAX_TEXT_BYTES
        || !crate::opts::on(crate::opt!("tok-reuse"))
    {
        return tok.encode_ordinary(text);
    }
    static CACHE: OnceLock<Mutex<TokReuseLru>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        Mutex::new(TokReuseLru {
            map: HashMap::with_capacity(TOK_REUSE_MAX_ENTRIES),
            order: VecDeque::with_capacity(TOK_REUSE_MAX_ENTRIES),
        })
    });
    // Key by tokenizer pointer identity + exact text so different vocab instances never alias.
    let key = (tok as *const TekkenTokenizer as usize, text.to_string());
    if let Ok(g) = cache.lock() {
        if let Some(hit) = g.map.get(&key) {
            return hit.clone();
        }
    }
    let ids = tok.encode_ordinary(text);
    if let Ok(mut g) = cache.lock() {
        if !g.map.contains_key(&key) {
            if g.order.len() >= TOK_REUSE_MAX_ENTRIES {
                if let Some(old) = g.order.pop_front() {
                    g.map.remove(&old);
                }
            }
            g.order.push_back(key.clone());
            g.map.insert(key, ids.clone());
        }
    }
    ids
}

/// Exact Python `json.dumps(val, ensure_ascii=False)` serializer (`", "` and `": "` separators,
/// preserving object key insertion order from `serde_json` `preserve_order`).
pub fn to_python_json(val: &Value) -> String {
    let mut out = String::new();
    if crate::prefix_audit::Mode::canon_enabled() {
        let canon = crate::prefix_audit::canonicalize_json(val);
        write_python_json(&canon, &mut out);
    } else {
        write_python_json(val, &mut out);
    }
    out
}

fn py_float(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    let neg = x.is_sign_negative();
    let abs = x.abs();
    if abs == 0.0 {
        return if neg { "-0.0" } else { "0.0" }.to_string();
    }
    let exp_repr = format!("{:e}", abs);
    let (mant, exp_str) = exp_repr.split_once('e').unwrap_or((&exp_repr, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let unsigned = if exp < -4 || exp >= 16 {
        let mut s = String::new();
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        s.push('e');
        s.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.unsigned_abs();
        if ae < 10 {
            s.push('0');
        }
        use std::fmt::Write as _;
        let _ = write!(s, "{ae}");
        s
    } else if exp >= 0 {
        let int_digits = exp as usize + 1;
        let mut s = String::new();
        if int_digits >= digits.len() {
            s.push_str(&digits);
            for _ in 0..(int_digits - digits.len()) {
                s.push('0');
            }
            s.push_str(".0");
        } else {
            s.push_str(&digits[..int_digits]);
            s.push('.');
            s.push_str(&digits[int_digits..]);
        }
        s
    } else {
        let zeros = (-exp - 1) as usize;
        let mut s = String::from("0.");
        for _ in 0..zeros {
            s.push('0');
        }
        s.push_str(&digits);
        s
    };
    if neg {
        format!("-{unsigned}")
    } else {
        unsigned
    }
}

fn write_python_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    out.push_str(&py_float(f));
                    return;
                }
            }
            out.push_str(&n.to_string());
        }
        Value::String(s) => {
            if let Ok(esc) = serde_json::to_string(s) {
                out.push_str(&esc);
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(esc_k) = serde_json::to_string(k) {
                    out.push_str(&esc_k);
                }
                out.push_str(": ");
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Content chunk inside a user or tool message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkChunk {
    Text(String),
    /// Image with already-computed merged token grid `(width_tokens, height_tokens)` and image index.
    Image {
        image_idx: usize,
        width_tokens: usize,
        height_tokens: usize,
    },
}

/// Tool call recorded in assistant history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Tool definition (`tools` array on an OpenAI chat request).
#[derive(Clone, Debug)]
pub struct NemoChonkToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Normalized chat message for Tekken v15 rendering.
#[derive(Clone, Debug)]
pub enum NemoChonkMessage {
    System(String),
    User(Vec<NemoChonkChunk>),
    Assistant {
        thinking: Option<String>,
        thinking_closed: bool,
        content: String,
        tool_calls: Vec<NemoChonkToolCall>,
        prefix: bool,
    },
    Tool {
        tool_call_id: String,
        chunks: Vec<NemoChonkChunk>,
    },
}

/// Rendered Tekken v15 prompt ready for prefill.
#[derive(Clone, Debug)]
pub struct NemoChonkRenderedPrompt {
    pub tokens: Vec<u32>,
    /// True if thinking was explicitly disabled via `[THINK][/THINK]` prefill or `"none"`.
    pub thinking_disabled: bool,
    /// True if the prompt ends mid-`[THINK]` (e.g. assistant prefix with unclosed thinking).
    pub starts_in_reasoning: bool,
    /// Ordered `(image_idx, token_start, num_img_tokens)` spans for `[IMG]` replacement.
    pub image_spans: Vec<(usize, usize, usize)>,
}

/// Compute Tekken v15 image placeholder grid `(width_tokens, height_tokens)` and resized pixel dims
/// `(new_w, new_h)` for an original `(orig_w, orig_h)` image (exact match to Tekken v15 `image.py`).
pub fn compute_image_grid(
    orig_w: usize,
    orig_h: usize,
    cfg: TekkenImageConfig,
) -> (usize, usize, usize, usize) {
    let orig_w = orig_w.max(1);
    let orig_h = orig_h.max(1);
    let max_sz = cfg.max_image_size as f64;
    let ratio = (orig_h as f64 / max_sz).max(orig_w as f64 / max_sz);
    let (w, h) = if ratio > 1.0 {
        let rw = (orig_w as f64 / ratio).round_ties_even().max(1.0) as usize;
        let rh = (orig_h as f64 / ratio).round_ties_even().max(1.0) as usize;
        (rw, rh)
    } else {
        (orig_w, orig_h)
    };
    let block = cfg.block_size().max(1);
    let width_tokens = (w - 1) / block + 1;
    let height_tokens = (h - 1) / block + 1;
    (width_tokens, height_tokens, width_tokens * block, height_tokens * block)
}

/// Resolve `[MODEL_SETTINGS]` `reasoning_effort` string + whether empty `[THINK][/THINK]` prefill
/// is needed to guarantee 0 reasoning tokens when thinking is disabled.
pub fn resolve_v15_reasoning_setting(
    tok: &TekkenTokenizer,
    resolved: &ResolvedReasoning,
) -> (Option<String>, bool) {
    let spec = &tok.model_settings;
    if !resolved.enable_thinking {
        if spec.supports_effort("none") {
            return (Some("none".to_string()), false);
        }
        // `tekken.json` only exposes `["low", "high", "max"]`: emit `"low"` in `[MODEL_SETTINGS]`
        // and prefill `[THINK][/THINK]` so 0 reasoning tokens are emitted.
        let low = if spec.supports_effort("low") {
            "low".to_string()
        } else {
            spec.reasoning_effort_values
                .first()
                .cloned()
                .unwrap_or_else(|| "low".to_string())
        };
        return (Some(low), true);
    }

    let eff_str = match resolved.effort {
        None => {
            return (
                spec.reasoning_effort_default
                    .clone()
                    .or_else(|| Some("high".to_string())),
                false,
            );
        }
        Some(EffortLevel::None) => {
            if spec.supports_effort("none") {
                "none"
            } else {
                "low"
            }
        }
        Some(EffortLevel::Minimal) => {
            if spec.supports_effort("minimal") {
                "minimal"
            } else {
                "low"
            }
        }
        Some(EffortLevel::Low) => "low",
        Some(EffortLevel::Medium) => {
            if spec.supports_effort("medium") {
                "medium"
            } else {
                "high"
            }
        }
        Some(EffortLevel::High) => "high",
        Some(EffortLevel::XHigh) => {
            if spec.supports_effort("xhigh") {
                "xhigh"
            } else {
                "max"
            }
        }
        Some(EffortLevel::Max) => "max",
    };

    let chosen = if spec.supports_effort(eff_str) {
        eff_str.to_string()
    } else if let Some(def) = &spec.reasoning_effort_default {
        def.clone()
    } else {
        eff_str.to_string()
    };
    (Some(chosen), false)
}

/// Extract the `json_schema` value for `[MODEL_SETTINGS]` from an OpenAI `response_format` JSON object.
pub fn extract_model_settings_schema(response_format: Option<&Value>) -> Option<Value> {
    let rf = response_format?.as_object()?;
    match rf.get("type").and_then(|v| v.as_str()) {
        Some("json_object") => Some(serde_json::json!({ "type": "object" })),
        Some("json_schema") => rf
            .get("json_schema")
            .and_then(|v| v.as_object())
            .and_then(|js| js.get("schema"))
            .cloned(),
        _ => None,
    }
}

/// Render `[AVAILABLE_TOOLS]<tools_json>[/AVAILABLE_TOOLS]` tokens.
fn encode_available_tools(tok: &TekkenTokenizer, tools: &[NemoChonkToolDef], out: &mut Vec<u32>) {
    if tools.is_empty() {
        return;
    }
    let arr: Vec<Value> = tools
        .iter()
        .map(|t| {
            let mut fn_obj = Map::new();
            fn_obj.insert("name".into(), Value::String(t.name.clone()));
            fn_obj.insert("description".into(), Value::String(t.description.clone()));
            fn_obj.insert("parameters".into(), t.parameters.clone());
            let mut outer = Map::new();
            outer.insert("type".into(), Value::String("function".into()));
            outer.insert("function".into(), Value::Object(fn_obj));
            Value::Object(outer)
        })
        .collect();
    let json_str = to_python_json(&Value::Array(arr));
    out.push(tok.special_ids.available_tools);
    out.extend(encode_ordinary_cached(tok, &json_str));
    out.push(tok.special_ids.end_available_tools);
}

/// Render `[MODEL_SETTINGS]<settings_json>[/MODEL_SETTINGS]` tokens.
/// Top-level keys are sorted alphabetically (`"json_schema"` before `"reasoning_effort"`),
/// while inner keys of `json_schema` preserve exact insertion order.
fn encode_model_settings(
    tok: &TekkenTokenizer,
    reasoning_effort: Option<&str>,
    json_schema: Option<&Value>,
    out: &mut Vec<u32>,
) {
    let mut top = Map::new();
    if let Some(sc) = json_schema {
        if tok.model_settings.supports_json_schema {
            top.insert("json_schema".into(), sc.clone());
        }
    }
    if let Some(re) = reasoning_effort {
        top.insert("reasoning_effort".into(), Value::String(re.to_string()));
    }
    if top.is_empty() {
        return;
    }
    let json_str = to_python_json(&Value::Object(top));
    out.push(tok.special_ids.model_settings);
    out.extend(encode_ordinary_cached(tok, &json_str));
    out.push(tok.special_ids.end_model_settings);
}

/// Apply v15 `_maybe_put_image_first` rule: ONLY when `chunks.len() >= 2`, the last chunk is an
/// image, and all preceding chunks are text, move that trailing image to index 0.
fn reorder_chunks_v15(chunks: &[NemoChonkChunk]) -> Vec<NemoChonkChunk> {
    if chunks.len() >= 2 {
        let last_is_img = matches!(chunks.last(), Some(NemoChonkChunk::Image { .. }));
        let prev_all_text = chunks[..chunks.len() - 1]
            .iter()
            .all(|c| matches!(c, NemoChonkChunk::Text(_)));
        if last_is_img && prev_all_text {
            let mut reordered = Vec::with_capacity(chunks.len());
            if let Some(last) = chunks.last() {
                reordered.push(last.clone());
            }
            reordered.extend_from_slice(&chunks[..chunks.len() - 1]);
            return reordered;
        }
    }
    chunks.to_vec()
}

fn encode_chunks_v15(
    tok: &TekkenTokenizer,
    chunks: &[NemoChonkChunk],
    out: &mut Vec<u32>,
    image_spans: &mut Vec<(usize, usize, usize)>,
) {
    let ordered = reorder_chunks_v15(chunks);
    // V15 joins adjacent text chunks with "" (empty string) and skips empty text chunks.
    let mut text_acc = String::new();
    let flush_text = |acc: &mut String, out: &mut Vec<u32>| {
        if !acc.is_empty() {
            out.extend(tok.encode_ordinary(acc));
            acc.clear();
        }
    };
    for ch in ordered {
        match ch {
            NemoChonkChunk::Text(t) => {
                if !t.is_empty() {
                    text_acc.push_str(&t);
                }
            }
            NemoChonkChunk::Image {
                image_idx,
                width_tokens,
                height_tokens,
            } => {
                flush_text(&mut text_acc, out);
                let start = out.len();
                let sp = tok.special_ids;
                let w = width_tokens.max(1);
                let h = height_tokens.max(1);
                for row in 0..h {
                    for _ in 0..w {
                        out.push(sp.img);
                    }
                    if row + 1 < h {
                        out.push(sp.img_break);
                    } else {
                        out.push(sp.img_end);
                    }
                }
                image_spans.push((image_idx, start, w * h));
            }
        }
    }
    flush_text(&mut text_acc, out);
}

fn format_tool_args_v15(raw_args: &str) -> String {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => to_python_json(&val),
        Err(_) => to_python_json(&Value::String(raw_args.to_string())),
    }
}

/// Normalize consecutive user/assistant messages (`"\n\n"` join) and sort consecutive tool messages
/// to match the preceding assistant's `tool_calls` ID order.
fn normalize_messages_v15(messages: &[NemoChonkMessage]) -> Vec<NemoChonkMessage> {
    if messages.is_empty() {
        return vec![NemoChonkMessage::User(vec![NemoChonkChunk::Text(String::new())])];
    }
    let mut merged: Vec<NemoChonkMessage> = Vec::with_capacity(messages.len());
    for msg in messages {
        match (merged.last_mut(), msg) {
            (Some(NemoChonkMessage::User(prev)), NemoChonkMessage::User(next)) => {
                if !prev.is_empty() && !next.is_empty() {
                    prev.push(NemoChonkChunk::Text("\n\n".to_string()));
                }
                prev.extend(next.iter().cloned());
            }
            (
                Some(NemoChonkMessage::Assistant {
                    thinking: p_th,
                    thinking_closed: p_cl,
                    content: p_c,
                    tool_calls: p_tc,
                    prefix: p_pre,
                }),
                NemoChonkMessage::Assistant {
                    thinking: n_th,
                    thinking_closed: n_cl,
                    content: n_c,
                    tool_calls: n_tc,
                    prefix: n_pre,
                },
            ) => {
                if let Some(nt) = n_th {
                    match p_th {
                        Some(pt) if !pt.is_empty() => {
                            pt.push_str("\n\n");
                            pt.push_str(nt);
                        }
                        _ => *p_th = Some(nt.clone()),
                    }
                    *p_cl = *n_cl;
                }
                if !n_c.is_empty() {
                    if !p_c.is_empty() {
                        p_c.push_str("\n\n");
                    }
                    p_c.push_str(n_c);
                }
                p_tc.extend(n_tc.iter().cloned());
                *p_pre = *n_pre;
            }
            _ => merged.push(msg.clone()),
        }
    }

    // Sort consecutive Tool blocks to match the preceding Assistant's `tool_calls` order.
    let mut i = 0usize;
    while i < merged.len() {
        if matches!(merged[i], NemoChonkMessage::Tool { .. }) {
            let start = i;
            while i < merged.len() && matches!(merged[i], NemoChonkMessage::Tool { .. }) {
                i += 1;
            }
            if i - start > 1 && start > 0 {
                if let NemoChonkMessage::Assistant { tool_calls, .. } = &merged[start - 1] {
                    if !tool_calls.is_empty() {
                        let order: HashMap<&str, usize> = tool_calls
                            .iter()
                            .enumerate()
                            .map(|(idx, tc)| (tc.id.as_str(), idx))
                            .collect();
                        let mut slice: Vec<(usize, usize, NemoChonkMessage)> = merged[start..i]
                            .iter()
                            .enumerate()
                            .map(|(orig_pos, m)| {
                                let key = match m {
                                    NemoChonkMessage::Tool { tool_call_id, .. } => order
                                        .get(tool_call_id.as_str())
                                        .copied()
                                        .unwrap_or(usize::MAX),
                                    _ => usize::MAX,
                                };
                                (key, orig_pos, m.clone())
                            })
                            .collect();
                        slice.sort_by_key(|(k, orig, _)| (*k, *orig));
                        for (slot, (_, _, m)) in merged[start..i].iter_mut().zip(slice.into_iter()) {
                            *slot = m;
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    merged
}

/// Render a full Tekken v15 chat conversation into token IDs.
pub fn render_chat_prompt(
    tok: &TekkenTokenizer,
    messages: &[NemoChonkMessage],
    tools: &[NemoChonkToolDef],
    reasoning: &ResolvedReasoning,
    response_format: Option<&Value>,
) -> Result<NemoChonkRenderedPrompt> {
    let norm = normalize_messages_v15(messages);
    let (effort_str, prefill_empty_think) = resolve_v15_reasoning_setting(tok, reasoning);
    let schema_val = extract_model_settings_schema(response_format);

    let first_user_idx = norm
        .iter()
        .position(|m| matches!(m, NemoChonkMessage::User(_)));

    let sp = tok.special_ids;
    let mut tokens = Vec::with_capacity(512);
    let mut image_spans = Vec::new();
    let mut starts_in_reasoning = false;
    let mut ended_with_prefix = false;

    tokens.push(sp.bos);

    let mut emitted_tools_settings = false;
    for (idx, msg) in norm.iter().enumerate() {
        match msg {
            NemoChonkMessage::System(sys) => {
                tokens.push(sp.system_prompt);
                if !sys.is_empty() {
                    tokens.extend(encode_ordinary_cached(tok, sys));
                }
                tokens.push(sp.end_system_prompt);
            }
            NemoChonkMessage::User(chunks) => {
                if Some(idx) == first_user_idx && !emitted_tools_settings {
                    encode_available_tools(tok, tools, &mut tokens);
                    encode_model_settings(
                        tok,
                        effort_str.as_deref(),
                        schema_val.as_ref(),
                        &mut tokens,
                    );
                    emitted_tools_settings = true;
                }
                tokens.push(sp.inst);
                encode_chunks_v15(tok, chunks, &mut tokens, &mut image_spans);
                tokens.push(sp.end_inst);
            }
            NemoChonkMessage::Assistant {
                thinking,
                thinking_closed,
                content,
                tool_calls,
                prefix,
            } => {
                if let Some(th) = thinking {
                    tokens.push(sp.think);
                    if !th.is_empty() {
                        tokens.extend(tok.encode_ordinary(th));
                    }
                    if *thinking_closed {
                        tokens.push(sp.end_think);
                    } else if *prefix && idx + 1 == norm.len() {
                        starts_in_reasoning = true;
                    }
                }
                if !content.is_empty() {
                    let s = if *prefix {
                        content.trim_end_matches(' ')
                    } else {
                        content.as_str()
                    };
                    tokens.extend(tok.encode_ordinary(s));
                }
                for tc in tool_calls {
                    tokens.push(sp.tool_calls);
                    tokens.extend(tok.encode_ordinary(&tc.name));
                    tokens.push(sp.args);
                    let args_str = format_tool_args_v15(&tc.arguments);
                    tokens.extend(tok.encode_ordinary(&args_str));
                }
                if *prefix {
                    ended_with_prefix = idx + 1 == norm.len();
                } else {
                    tokens.push(sp.eos);
                }
            }
            NemoChonkMessage::Tool { chunks, .. } => {
                tokens.push(sp.tool_results);
                encode_chunks_v15(tok, chunks, &mut tokens, &mut image_spans);
                tokens.push(sp.end_tool_results);
            }
        }
    }

    // If conversation had no UserMessage at all (e.g., system-only), still attach tools + settings.
    if !emitted_tools_settings && (!tools.is_empty() || effort_str.is_some() || schema_val.is_some()) {
        encode_available_tools(tok, tools, &mut tokens);
        encode_model_settings(tok, effort_str.as_deref(), schema_val.as_ref(), &mut tokens);
    }

    // Universal reasoning_effort=0 guarantee: when thinking is disabled and `tekken.json` lacks
    // native `"none"`, prefill closed `[THINK][/THINK]` right before generation begins.
    let thinking_disabled = !reasoning.enable_thinking;
    if prefill_empty_think && !ended_with_prefix {
        tokens.push(sp.think);
        tokens.push(sp.end_think);
        starts_in_reasoning = false;
    }

    if tokens.is_empty() {
        bail!("empty Tekken v15 rendered prompt");
    }

    Ok(NemoChonkRenderedPrompt {
        tokens,
        thinking_disabled,
        starts_in_reasoning,
        image_spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_opts::{resolve_request, ServerReasoningDefaults};
    use std::path::Path;

    #[test]
    fn image_grid_matches_v15_vectors() {
        let cfg = TekkenImageConfig::default();
        assert_eq!(compute_image_grid(28, 28, cfg), (1, 1, 28, 28));
        assert_eq!(compute_image_grid(56, 28, cfg), (2, 1, 56, 28));
        assert_eq!(compute_image_grid(100, 50, cfg), (4, 2, 112, 56));
        assert_eq!(compute_image_grid(1920, 1080, cfg), (55, 31, 1540, 868));
        assert_eq!(compute_image_grid(3080, 1540, cfg), (55, 28, 1540, 784));
        assert_eq!(compute_image_grid(1540, 1540, cfg), (55, 55, 1540, 1540));
        assert_eq!(compute_image_grid(4000, 1, cfg), (55, 1, 1540, 28));
    }

    #[test]
    fn live_nano_v15_prompt_vectors_match_byte_for_byte() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").is_file() {
            return;
        }
        let tok = TekkenTokenizer::from_dir(dir).expect("load Nano tekken.json");

        // 1. [MODEL_SETTINGS] vectors (high, low, max, schema+high)
        let mut ms_hi = Vec::new();
        encode_model_settings(&tok, Some("high"), None, &mut ms_hi);
        assert_eq!(
            ms_hi,
            vec![36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37]
        );

        let mut ms_lo = Vec::new();
        encode_model_settings(&tok, Some("low"), None, &mut ms_lo);
        assert_eq!(
            ms_lo,
            vec![36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37]
        );

        let mut ms_max = Vec::new();
        encode_model_settings(&tok, Some("max"), None, &mut ms_max);
        assert_eq!(
            ms_max,
            vec![36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37]
        );

        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "b": {"type": "string"},
                "a": {"type": "integer"}
            }
        });
        let mut ms_sc = Vec::new();
        encode_model_settings(&tok, Some("high"), Some(&schema), &mut ms_sc);
        assert_eq!(
            ms_sc,
            vec![
                36, 3745, 7928, 90526, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557,
                6333, 1098, 1557, 6333, 4999, 1557, 1418, 3711, 10274, 1418, 1097, 1557, 6333,
                4999, 1557, 1418, 37375, 62551, 2424, 1418, 69242, 1322, 7435, 1719, 1449, 1557,
                1418, 34037, 23665, 37
            ]
        );

        // 2. Full multi-turn + tool + thinking conversation exact vector
        let tools = vec![NemoChonkToolDef {
            name: "get_weather".into(),
            description: "Get weather".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }),
        }];
        let msgs = vec![
            NemoChonkMessage::System("You are helpful.".into()),
            NemoChonkMessage::User(vec![NemoChonkChunk::Text("Weather in Paris?".into())]),
            NemoChonkMessage::Assistant {
                thinking: Some("Check Paris weather.".into()),
                thinking_closed: true,
                content: String::new(),
                tool_calls: vec![NemoChonkToolCall {
                    id: "abc123456".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                }],
                prefix: false,
            },
            NemoChonkMessage::Tool {
                tool_call_id: "abc123456".into(),
                chunks: vec![NemoChonkChunk::Text("Sunny 22C".into())],
            },
            NemoChonkMessage::Assistant {
                thinking: None,
                thinking_closed: true,
                content: "It is sunny and 22C in Paris.".into(),
                tool_calls: vec![],
                prefix: false,
            },
            NemoChonkMessage::User(vec![NemoChonkChunk::Text("Thanks!".into())]),
        ];
        let req_hi = serde_json::json!({"reasoning_effort": "high"});
        let r_hi = resolve_request(&req_hi, &ServerReasoningDefaults::default(), true).unwrap();
        let rendered = render_chat_prompt(&tok, &msgs, &tools, &r_hi, None).unwrap();

        let mut expected = vec![1, 17, 8683, 1907, 30469, 1046, 18, 5];
        expected.extend([
            1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418,
            1751, 1095, 45333, 1588, 1418, 8490, 1557, 1418, 4180, 29317, 1588, 1418, 27766, 1557,
            6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999,
            1557, 1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 27348, 6230, 3500, 11686,
        ]);
        expected.push(6);
        expected.extend([36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37]);
        expected.extend([3, 54892, 1320, 13125, 1063, 4]);
        expected.extend([
            34, 8956, 13125, 29317, 1046, 35, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418,
            65852, 23665, 2,
        ]);
        expected.extend([7, 51182, 7167, 1032, 2251, 1067, 8]);
        expected.extend([8088, 1460, 153723, 1413, 1032, 2251, 1067, 1320, 13125, 1046, 2]);
        expected.extend([3, 30839, 1033, 4]);
        assert_eq!(rendered.tokens, expected);
        assert!(!rendered.thinking_disabled);

        // 3. Universal reasoning_effort=0 test: emits "low" in MODEL_SETTINGS + prefill [34, 35]
        let req_zero = serde_json::json!({"reasoning_effort": 0});
        let r_zero = resolve_request(&req_zero, &ServerReasoningDefaults::default(), true).unwrap();
        assert!(!r_zero.enable_thinking);
        assert_eq!(r_zero.effort, Some(EffortLevel::None));
        let rendered0 = render_chat_prompt(
            &tok,
            &[NemoChonkMessage::User(vec![NemoChonkChunk::Text("Hi".into())])],
            &[],
            &r_zero,
            None,
        )
        .unwrap();
        assert!(rendered0.thinking_disabled);
        assert_eq!(&rendered0.tokens[rendered0.tokens.len() - 3..], &[4, 34, 35]);

        // 4. CPython py_float edge cases
        let fl = serde_json::json!({"a": 1.0, "b": 1e-5, "c": 1e16, "d": -0.0});
        assert_eq!(
            to_python_json(&fl),
            r#"{"a": 1.0, "b": 1e-05, "c": 1e+16, "d": -0.0}"#
        );
    }
}
