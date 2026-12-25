//! `hy4::chat` — OpenAI chat template rendering, `reasoning_opts` & `request_opts` integration,
//! multimodal image placeholder extraction, verbatim XML tool-call replay LRU, and streaming
//! `<think:opensource>` / `<tool_calls:opensource>` / `<tool_call:opensource>` parser for `Hy4-flash`.

pub use crate::glm53::chat::{ApiError, Delta, StopMatcher, ToolCatalogue};
use crate::tokenizer::QwenTokenizer;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const HY4_START_TAG: &str = "<｜hy_start:opensource｜>";
pub const HY4_MIDDLE_TAG: &str = "<｜hy_middle:opensource｜>";
pub const HY4_END_TAG: &str = "<｜hy_end:opensource｜>";
pub const HY4_REASONING_MODE_TAG: &str = "<｜reasoning_mode:opensource｜>";
pub const HY4_THINK_OPEN: &str = "<think:opensource>";
pub const HY4_THINK_CLOSE: &str = "</think:opensource>";
pub const HY4_TOOLCALLS_OPEN: &str = "<tool_calls:opensource>";
pub const HY4_TOOLCALLS_CLOSE: &str = "</tool_calls:opensource>";
pub const HY4_TOOLCALL_OPEN: &str = "<tool_call:opensource>";
pub const HY4_TOOLCALL_CLOSE: &str = "</tool_call:opensource>";
pub const HY4_ARG_KEY_OPEN: &str = "<arg_key:opensource>";
pub const HY4_ARG_KEY_CLOSE: &str = "</arg_key:opensource>";
pub const HY4_ARG_VAL_OPEN: &str = "<arg_value:opensource>";
pub const HY4_ARG_VAL_CLOSE: &str = "</arg_value:opensource>";
pub const HY4_IMAGE_PLACEHOLDER: &str =
    "<｜hy_image\u{2581}start:opensource｜><｜hy_image\u{2581}pad:opensource｜><｜hy_image\u{2581}end:opensource｜>";

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);
const VERBATIM_CACHE_CAP: usize = 512;
const TOK_REUSE_MAX_ENTRIES: usize = 16;
const TOK_REUSE_MAX_TOTAL_BYTES: usize = 16 << 20;

#[derive(Clone)]
struct TokReuseEntry {
    text: String,
    ids: Vec<u32>,
    /// Exact `(byte_offset, tok_index)` pairs where `text[byte_offset..]` starts with `HY4_START_TAG`
    /// and `ids[tok_index] == HY4_BOS_TOKEN_ID`.
    seams: Vec<(usize, usize)>,
}

static TOK_REUSE_CACHE: OnceLock<Mutex<VecDeque<TokReuseEntry>>> = OnceLock::new();

fn tok_reuse_cache() -> &'static Mutex<VecDeque<TokReuseEntry>> {
    TOK_REUSE_CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(TOK_REUSE_MAX_ENTRIES)))
}

#[inline]
pub fn tok_reuse_enabled() -> bool {
    crate::opts::lookup("tok-reuse")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true)
}

fn build_hy4_seams(text: &str, ids: &[u32]) -> Vec<(usize, usize)> {
    let tag_bytes: Vec<usize> = text.match_indices(HY4_START_TAG).map(|(p, _)| p).collect();
    if tag_bytes.len() < 2 {
        return Vec::new();
    }
    let bos = crate::hy4::config::HY4_BOS_TOKEN_ID;
    let tok_pos: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == bos).then_some(i))
        .collect();
    if tag_bytes.len() != tok_pos.len() {
        return Vec::new();
    }
    tag_bytes.into_iter().zip(tok_pos).collect()
}

/// Multi-turn prompt tokenization prefix reuse (`ST-PF-023`, `--tok-reuse`):
/// Reuses cached token IDs up to the latest matching `HY4_START_TAG` special-token boundary
/// (100% token-for-token identical to full `tok.encode(&prompt, false)`).
pub fn encode_prompt_with_reuse(tok: &QwenTokenizer, prompt: &str) -> anyhow::Result<Vec<u32>> {
    if !tok_reuse_enabled() || prompt.len() < 1024 {
        return tok.encode(prompt, false);
    }
    let best_match: Option<(usize, Vec<u32>)> = {
        let g = tok_reuse_cache().lock().unwrap();
        let pb = prompt.as_bytes();
        let mut best: Option<(usize, usize, usize)> = None; // (entry_idx, byte_pos, tok_idx)
        for (ei, entry) in g.iter().enumerate() {
            let eb = entry.text.as_bytes();
            let common = pb.iter().zip(eb.iter()).take_while(|(a, b)| a == b).count();
            if common < 256 {
                continue;
            }
            for &(bp, ti) in entry.seams.iter().rev() {
                if bp > 0
                    && bp <= common
                    && prompt.is_char_boundary(bp)
                    && prompt[bp..].starts_with(HY4_START_TAG)
                {
                    if best.map_or(true, |b| bp > b.1) {
                        best = Some((ei, bp, ti));
                    }
                    break;
                }
            }
        }
        best.map(|(ei, bp, ti)| (bp, g[ei].ids[..ti].to_vec()))
    };

    let ids = if let Some((bp, mut prefix_ids)) = best_match {
        let suffix_ids = tok.encode(&prompt[bp..], false)?;
        prefix_ids.extend_from_slice(&suffix_ids);
        prefix_ids
    } else {
        tok.encode(prompt, false)?
    };

    if prompt.len() <= TOK_REUSE_MAX_TOTAL_BYTES / 2 {
        let seams = build_hy4_seams(prompt, &ids);
        if !seams.is_empty() {
            let mut g = tok_reuse_cache().lock().unwrap();
            let mut cur_bytes: usize = g.iter().map(|e| e.text.len()).sum();
            while (g.len() >= TOK_REUSE_MAX_ENTRIES || cur_bytes + prompt.len() > TOK_REUSE_MAX_TOTAL_BYTES)
                && !g.is_empty()
            {
                if let Some(old) = g.pop_front() {
                    cur_bytes = cur_bytes.saturating_sub(old.text.len());
                }
            }
            g.push_back(TokReuseEntry {
                text: prompt.to_string(),
                ids: ids.clone(),
                seams,
            });
        }
    }
    Ok(ids)
}

#[derive(Clone, Debug)]
struct VerbatimXmlEntry {
    call_id: String,
    name: String,
    canon_args: String,
    raw_xml: String,
}

static VERBATIM_TOOL_LRU: OnceLock<Mutex<VecDeque<VerbatimXmlEntry>>> = OnceLock::new();

fn verbatim_cache() -> &'static Mutex<VecDeque<VerbatimXmlEntry>> {
    VERBATIM_TOOL_LRU.get_or_init(|| Mutex::new(VecDeque::with_capacity(VERBATIM_CACHE_CAP)))
}

fn canonicalize_value(v: &Value) -> Value {
    match v {
        Value::Object(mp) => {
            let mut keys: Vec<&String> = mp.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                out.insert(k.clone(), canonicalize_value(&mp[k]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

fn canonical_args_key_from_str(args_json: &str) -> String {
    match serde_json::from_str::<Value>(args_json) {
        Ok(v) => serde_json::to_string(&canonicalize_value(&v)).unwrap_or_else(|_| args_json.to_string()),
        Err(_) => args_json.to_string(),
    }
}

fn canonical_args_key_from_map(mp: &Map<String, Value>) -> String {
    serde_json::to_string(&canonicalize_value(&Value::Object(mp.clone())))
        .unwrap_or_else(|_| "{}".to_string())
}

pub fn record_verbatim_tool_xml(call_id: &str, name: &str, args_json: &str, raw_xml: &str) {
    let mut guard = verbatim_cache().lock().unwrap();
    if guard.len() >= VERBATIM_CACHE_CAP {
        guard.pop_front();
    }
    guard.push_back(VerbatimXmlEntry {
        call_id: call_id.to_string(),
        name: name.to_string(),
        canon_args: canonical_args_key_from_str(args_json),
        raw_xml: raw_xml.to_string(),
    });
}

pub fn lookup_verbatim_tool_xml(call_id: Option<&str>, name: &str, canon_args: &str) -> Option<String> {
    let mut guard = verbatim_cache().lock().unwrap();
    if let Some(cid) = call_id {
        if let Some(pos) = guard.iter().rposition(|e| e.call_id == cid && e.name == name) {
            let entry = guard.remove(pos)?;
            let xml = entry.raw_xml.clone();
            guard.push_back(entry);
            return Some(xml);
        }
    }
    if let Some(pos) = guard
        .iter()
        .rposition(|e| e.name == name && e.canon_args == canon_args)
    {
        let entry = guard.remove(pos)?;
        let xml = entry.raw_xml.clone();
        guard.push_back(entry);
        return Some(xml);
    }
    None
}

#[derive(Clone, Debug)]
pub struct RenderedRequest {
    pub prompt_text: String,
    pub prompt_ids: Vec<u32>,
    pub image_urls: Vec<String>,
    pub enable_thinking: bool,
    pub effort_str: &'static str,
    pub think_budget: Option<usize>,
    pub tools_offered: bool,
    pub catalogue: ToolCatalogue,
    pub max_calls: Option<usize>,
}

fn extract_media_url(item: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(v) = item.get(k) {
            if let Some(s) = v.as_str() {
                return Some(s.to_string());
            }
            if let Some(u) = v.get("url").and_then(Value::as_str) {
                return Some(u.to_string());
            }
        }
    }
    None
}

fn render_visible_content(content: Option<&Value>, image_urls: &mut Vec<String>) -> Result<String, ApiError> {
    let Some(c) = content else {
        return Ok(String::new());
    };
    match c {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                    continue;
                }
                let Some(obj) = item.as_object() else { continue };
                let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match ty {
                    "text" | "input_text" | "output_text" | "" => {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    "image" | "image_url" | "input_image" => {
                        let Some(u) = extract_media_url(obj, &["image_url", "image", "url"]) else {
                            return Err(ApiError::bad("image content part is missing a valid URL"));
                        };
                        image_urls.push(u);
                        out.push_str(HY4_IMAGE_PLACEHOLDER);
                    }
                    "video" | "video_url" | "input_video" | "audio" | "audio_url" | "input_audio" => {
                        return Err(ApiError::bad(format!(
                            "content part type '{ty}' is not supported (text and images only)"
                        )));
                    }
                    other => {
                        return Err(ApiError::bad(format!("content part type '{other}' is not supported")));
                    }
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

fn normalize_messages_for_template(
    msgs: &[Value],
    image_urls: &mut Vec<String>,
) -> Result<Vec<Value>, ApiError> {
    let mut norm = Vec::with_capacity(msgs.len());
    for m in msgs {
        let Some(obj) = m.as_object() else {
            return Err(ApiError::bad("each message must be a JSON object"));
        };
        let mut mo = obj.clone();
        if let Some(c) = obj.get("content") {
            let txt = render_visible_content(Some(c), image_urls)?;
            mo.insert("content".into(), Value::String(txt));
        }
        // Normalize assistant tool_calls arguments so Jinja `items` / string checks work uniformly
        if let Some(Value::Array(tcs)) = obj.get("tool_calls") {
            let mut ntcs = Vec::with_capacity(tcs.len());
            for tc in tcs {
                let mut tco = tc.as_object().cloned().unwrap_or_default();
                if let Some(Value::Object(fn_obj)) = tco.get("function") {
                    let mut nfn = fn_obj.clone();
                    if let Some(Value::String(s)) = nfn.get("arguments") {
                        if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                            nfn.insert("arguments".into(), parsed);
                        }
                    }
                    tco.insert("function".into(), Value::Object(nfn));
                }
                ntcs.push(Value::Object(tco));
            }
            mo.insert("tool_calls".into(), Value::Array(ntcs));
        }
        norm.push(Value::Object(mo));
    }
    Ok(norm)
}

fn fallback_render_prompt(
    norm_msgs: &[Value],
    tools: &[Value],
    effort_str: &str,
    enable_thinking: bool,
    add_generation_prompt: bool,
) -> Result<String, ApiError> {
    let mut out = String::with_capacity(1024);
    let mut start_idx = 0usize;
    let has_leading_sys = norm_msgs
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .map(|r| r == "system" || r == "developer")
        .unwrap_or(false);

    out.push_str(HY4_START_TAG);
    out.push_str("system");
    out.push_str(HY4_MIDDLE_TAG);
    if has_leading_sys {
        if let Some(s) = norm_msgs[0].get("content").and_then(Value::as_str) {
            out.push_str(s);
        }
        start_idx = 1;
    }
    if !tools.is_empty() {
        out.push_str("\n\n# Tools\n\nYou have access to the following tools:\n");
        for t in tools {
            out.push_str(&serde_json::to_string(t).unwrap_or_default());
            out.push('\n');
        }
    }
    out.push_str(HY4_REASONING_MODE_TAG);
    out.push_str("reasoning_effort:");
    out.push_str(effort_str);
    out.push_str(HY4_END_TAG);

    for m in &norm_msgs[start_idx..] {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = m.get("content").and_then(Value::as_str).unwrap_or("");
        match role {
            "user" | "system" | "developer" => {
                out.push_str(HY4_START_TAG);
                out.push_str(if role == "developer" { "system" } else { role });
                out.push_str(HY4_MIDDLE_TAG);
                out.push_str(content);
                out.push_str(HY4_END_TAG);
            }
            "assistant" => {
                out.push_str(HY4_START_TAG);
                out.push_str("assistant");
                out.push_str(HY4_MIDDLE_TAG);
                if let Some(r) = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    out.push_str(HY4_THINK_OPEN);
                    out.push_str(r);
                    out.push_str(HY4_THINK_CLOSE);
                } else {
                    out.push_str(HY4_THINK_OPEN);
                    out.push_str(HY4_THINK_CLOSE);
                }
                out.push_str(content);
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    if !tcs.is_empty() {
                        out.push_str(HY4_TOOLCALLS_OPEN);
                        for tc in tcs {
                            let f = tc.get("function").unwrap_or(tc);
                            let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                            let cid = tc
                                .get("tool_call_id")
                                .or_else(|| tc.get("id"))
                                .and_then(Value::as_str);
                            let args_map = f.get("arguments").and_then(Value::as_object);
                            let canon = args_map
                                .map(canonical_args_key_from_map)
                                .unwrap_or_else(|| "{}".to_string());
                            if let Some(raw_xml) = lookup_verbatim_tool_xml(cid, name, &canon) {
                                out.push_str(&raw_xml);
                            } else {
                                out.push_str(HY4_TOOLCALL_OPEN);
                                out.push_str(
                                    &serde_json::to_string(&json!({
                                        "name": name,
                                        "arguments": f.get("arguments").cloned().unwrap_or(json!({}))
                                    }))
                                    .unwrap_or_default(),
                                );
                                out.push_str(HY4_TOOLCALL_CLOSE);
                            }
                        }
                        out.push_str(HY4_TOOLCALLS_CLOSE);
                    }
                }
                out.push_str(HY4_END_TAG);
            }
            "tool" => {
                out.push_str(HY4_START_TAG);
                out.push_str("tool");
                out.push_str(HY4_MIDDLE_TAG);
                out.push_str("<tool_response:opensource>");
                out.push_str(content);
                out.push_str("</tool_response:opensource>");
                out.push_str(HY4_END_TAG);
            }
            other => {
                return Err(ApiError::bad(format!("unsupported message role '{other}'")));
            }
        }
    }

    if add_generation_prompt {
        out.push_str(HY4_START_TAG);
        out.push_str("assistant");
        out.push_str(HY4_MIDDLE_TAG);
        out.push_str(HY4_THINK_OPEN);
        if !enable_thinking {
            out.push_str(HY4_THINK_CLOSE);
        }
    }
    Ok(out)
}

pub fn render_chat_request(req: &Value, tok: &QwenTokenizer) -> Result<RenderedRequest, ApiError> {
    let defaults = crate::reasoning_opts::ServerReasoningDefaults::default();
    render_chat_request_with_defaults(req, tok, &defaults)
}

pub fn render_chat_request_with_defaults(
    req: &Value,
    tok: &QwenTokenizer,
    defaults: &crate::reasoning_opts::ServerReasoningDefaults,
) -> Result<RenderedRequest, ApiError> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad("'messages' array is required"))?;
    if msgs.is_empty() {
        return Err(ApiError::bad("'messages' must not be empty"));
    }

    let add_generation_prompt = req
        .get("add_generation_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if let Some(ctk) = req.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        if !ctk.is_object() {
            return Err(ApiError::bad("'chat_template_kwargs' must be a JSON object"));
        }
    }

    let resolved = crate::reasoning_opts::resolve_request(req, defaults, true).map_err(ApiError::bad)?;
    let enable_thinking = resolved.enable_thinking;
    let effort_str =
        crate::reasoning_opts::EffortLevel::as_hy4_effort(resolved.effort, enable_thinking);

    let tc_act = crate::request_opts::parse_tool_choice(req.get("tool_choice")).map_err(ApiError::bad)?;
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let all_tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_tools: Vec<Value> = if tc_act.is_none() && !keep_none {
        Vec::new()
    } else if let Some(name) = tc_act.named() {
        let filt: Vec<Value> = all_tools
            .iter()
            .filter(|t| crate::request_opts::tool_def_name(t) == Some(name))
            .cloned()
            .collect();
        if filt.is_empty() { all_tools } else { filt }
    } else {
        all_tools
    };

    let max_calls = if req.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        Some(1)
    } else {
        None
    };
    let prompt_has_tools = !raw_tools.is_empty();
    let tools_offered = prompt_has_tools && !tc_act.is_none();
    let catalogue = if tools_offered {
        ToolCatalogue::from_tools(&raw_tools)
    } else {
        ToolCatalogue::default()
    };
    let tc_force_line = tc_act.force_line(prompt_has_tools, keep_none);

    let mut image_urls = Vec::new();
    let norm_msgs = normalize_messages_for_template(msgs, &mut image_urls)?;

    let mut prompt = if tok.has_chat_template() {
        let tools_val = if raw_tools.is_empty() {
            Value::Array(Vec::new())
        } else {
            let ct = if crate::prefix_audit::Mode::canon_enabled() {
                crate::prefix_audit::canonicalize_tools(&raw_tools)
            } else {
                raw_tools.clone()
            };
            Value::Array(ct)
        };
        let mut ctx = json!({
            "messages": norm_msgs,
            "tools": tools_val,
            "add_generation_prompt": add_generation_prompt,
            "reasoning_effort": effort_str,
            "enable_thinking": enable_thinking,
        });
        if let Some(map) = req.get("chat_template_kwargs").and_then(Value::as_object) {
            for (k, v) in map {
                if !matches!(
                    k.as_str(),
                    "messages" | "tools" | "add_generation_prompt" | "reasoning_effort" | "enable_thinking"
                ) {
                    ctx[k.as_str()] = v.clone();
                }
            }
        }
        tok.render_with_custom_ctx(&ctx)
            .map_err(|e| ApiError::bad(format!("chat template render failed: {e}")))?
    } else {
        fallback_render_prompt(&norm_msgs, &raw_tools, effort_str, enable_thinking, add_generation_prompt)?
    };

    if let Some(ref line) = tc_force_line {
        let gen_marker = format!("{HY4_START_TAG}assistant{HY4_MIDDLE_TAG}");
        if add_generation_prompt {
            if let Some(pos) = prompt.rfind(&gen_marker) {
                prompt.insert_str(pos, &format!("{HY4_START_TAG}user{HY4_MIDDLE_TAG}{line}{HY4_END_TAG}"));
            } else {
                prompt.push_str(line);
            }
        } else {
            prompt.push_str(line);
        }
    }

    let prompt_ids = encode_prompt_with_reuse(tok, &prompt)
        .map_err(|e| ApiError::bad(format!("tokenization failed: {e}")))?;

    Ok(RenderedRequest {
        prompt_text: prompt,
        prompt_ids,
        image_urls,
        enable_thinking,
        effort_str,
        think_budget: resolved.budget,
        tools_offered,
        catalogue,
        max_calls,
    })
}

pub fn partial_overlap(s: &str, marker: &str) -> usize {
    let mut best = 0;
    for (k, _) in marker.char_indices().skip(1) {
        if s.ends_with(&marker[..k]) {
            best = k;
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Thinking,
    Content,
    ToolCall,
}

/// Streaming output assembler supporting `<think:opensource>...</think:opensource>`,
/// `<tool_calls:opensource>`, `<tool_call:opensource>...</tool_call:opensource>` (both XML
/// `<arg_key:opensource>`/`<arg_value:opensource>` and JSON bodies), and stop sequences.
pub struct Hy4OutputAssembler {
    dec: Option<crate::tokenizer::StreamByteDecoder>,
    mode: ParseMode,
    buf: String,
    tools_enabled: bool,
    catalogue: ToolCatalogue,
    max_calls: Option<usize>,
    eos_ids: Vec<u32>,
    stops: StopMatcher,
    pub calls_emitted: usize,
    pub tokens: usize,
    eos_hit: bool,
    min_tokens: usize,
    ignore_eos: bool,
}

impl Hy4OutputAssembler {
    pub fn new(
        in_thinking: bool,
        tools_enabled: bool,
        catalogue: ToolCatalogue,
        max_calls: Option<usize>,
        eos_ids: Vec<u32>,
        stops: Vec<String>,
    ) -> Self {
        Self {
            dec: None,
            mode: if in_thinking { ParseMode::Thinking } else { ParseMode::Content },
            buf: String::new(),
            tools_enabled,
            catalogue,
            max_calls,
            eos_ids,
            stops: StopMatcher::new(stops),
            calls_emitted: 0,
            tokens: 0,
            eos_hit: false,
            min_tokens: 0,
            ignore_eos: false,
        }
    }

    pub fn with_eos_control(mut self, min_tokens: usize, ignore_eos: bool) -> Self {
        self.min_tokens = min_tokens;
        self.ignore_eos = ignore_eos;
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_hit || self.stops.stopped || self.max_calls.map_or(false, |mc| self.calls_emitted >= mc)
    }

    pub fn push_token(&mut self, tok: &QwenTokenizer, id: u32) -> Vec<Delta> {
        if self.eos_ids.contains(&id)
            && crate::request_opts::eos_stop_allowed(self.tokens, self.min_tokens, self.ignore_eos)
        {
            self.eos_hit = true;
            return Vec::new();
        }
        self.tokens += 1;
        let text = self.dec.get_or_insert_with(|| tok.stream_decoder()).push(id);
        if text.is_empty() {
            return Vec::new();
        }
        self.push_str(&text)
    }

    pub fn push_str(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let tail = self.dec.as_mut().map_or_else(String::new, |d| d.finish());
        if !tail.is_empty() {
            self.buf.push_str(&tail);
        }
        let mut out = self.drain(true);
        let st_tail = self.stops.finish();
        if !st_tail.is_empty() {
            out.push(Delta::Content(st_tail));
        }
        out
    }

    fn emit_call(&mut self, inner: &str, raw_xml: &str, out: &mut Vec<Delta>) {
        if self.max_calls.map_or(true, |mc| self.calls_emitted < mc) {
            let (name, arguments) = parse_hy4_tool_body(inner, &self.catalogue);
            if !name.is_empty() {
                let id = format!(
                    "call_{:08x}",
                    CALL_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
                );
                record_verbatim_tool_xml(&id, &name, &arguments, raw_xml);
                let idx = self.calls_emitted;
                self.calls_emitted += 1;
                out.push(Delta::Call { index: idx, id, name, arguments });
            }
        }
    }

    fn drain(&mut self, flush_all: bool) -> Vec<Delta> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                ParseMode::Thinking => {
                    if self.buf.starts_with(HY4_THINK_OPEN) {
                        self.buf.drain(..HY4_THINK_OPEN.len());
                        continue;
                    }
                    if let Some(pos) = self.buf.find(HY4_THINK_CLOSE) {
                        let r: String = self.buf.drain(..pos).collect();
                        self.buf.drain(..HY4_THINK_CLOSE.len());
                        if !r.is_empty() {
                            out.push(Delta::Reasoning(r));
                        }
                        self.mode = ParseMode::Content;
                        continue;
                    }
                    let hold = if flush_all {
                        0
                    } else {
                        partial_overlap(&self.buf, HY4_THINK_CLOSE).max(partial_overlap(&self.buf, HY4_THINK_OPEN))
                    };
                    let cut = self.buf.len().saturating_sub(hold);
                    if cut > 0 {
                        let r: String = self.buf.drain(..cut).collect();
                        out.push(Delta::Reasoning(r));
                    }
                    break;
                }
                ParseMode::Content => {
                    // Strip outer `<tool_calls:opensource>` / `</tool_calls:opensource>` wrapper cleanly
                    for wrap in [HY4_TOOLCALLS_OPEN, HY4_TOOLCALLS_CLOSE] {
                        if let Some(wp) = self.buf.find(wrap) {
                            if wp > 0 {
                                let before: String = self.buf.drain(..wp).collect();
                                let filtered = self.stops.push(&before);
                                if !filtered.is_empty() {
                                    out.push(Delta::Content(filtered));
                                }
                                if self.stops.stopped {
                                    self.buf.clear();
                                    return out;
                                }
                            }
                            self.buf.drain(..wrap.len());
                            continue;
                        }
                    }

                    let think_pos = self.buf.find(HY4_THINK_OPEN);
                    let tool_pos = if self.tools_enabled { self.buf.find(HY4_TOOLCALL_OPEN) } else { None };
                    match (think_pos, tool_pos) {
                        (Some(tp), Some(cp)) if tp < cp => {
                            if tp > 0 {
                                let before: String = self.buf.drain(..tp).collect();
                                let filtered = self.stops.push(&before);
                                if !filtered.is_empty() {
                                    out.push(Delta::Content(filtered));
                                }
                                if self.stops.stopped {
                                    self.buf.clear();
                                    break;
                                }
                            }
                            self.buf.drain(..HY4_THINK_OPEN.len());
                            self.mode = ParseMode::Thinking;
                            continue;
                        }
                        (Some(tp), None) => {
                            if tp > 0 {
                                let before: String = self.buf.drain(..tp).collect();
                                let filtered = self.stops.push(&before);
                                if !filtered.is_empty() {
                                    out.push(Delta::Content(filtered));
                                }
                                if self.stops.stopped {
                                    self.buf.clear();
                                    break;
                                }
                            }
                            self.buf.drain(..HY4_THINK_OPEN.len());
                            self.mode = ParseMode::Thinking;
                            continue;
                        }
                        (_, Some(pos)) => {
                            let before: String = self.buf.drain(..pos).collect();
                            self.buf.drain(..HY4_TOOLCALL_OPEN.len());
                            let filtered = self.stops.push(&before);
                            if !filtered.is_empty() {
                                out.push(Delta::Content(filtered));
                            }
                            if self.stops.stopped {
                                self.buf.clear();
                                break;
                            }
                            self.mode = ParseMode::ToolCall;
                            continue;
                        }
                        (None, None) => {}
                    }
                    let hold = if flush_all {
                        0
                    } else {
                        let mut h = partial_overlap(&self.buf, HY4_THINK_OPEN)
                            .max(partial_overlap(&self.buf, HY4_TOOLCALLS_OPEN))
                            .max(partial_overlap(&self.buf, HY4_TOOLCALLS_CLOSE));
                        if self.tools_enabled {
                            h = h.max(partial_overlap(&self.buf, HY4_TOOLCALL_OPEN));
                        }
                        h
                    };
                    let cut = self.buf.len().saturating_sub(hold);
                    if cut > 0 {
                        let chunk: String = self.buf.drain(..cut).collect();
                        let filtered = self.stops.push(&chunk);
                        if !filtered.is_empty() {
                            out.push(Delta::Content(filtered));
                        }
                    }
                    break;
                }
                ParseMode::ToolCall => {
                    if let Some(end_pos) = self.buf.find(HY4_TOOLCALL_CLOSE) {
                        let inner: String = self.buf.drain(..end_pos).collect();
                        self.buf.drain(..HY4_TOOLCALL_CLOSE.len());
                        let raw_xml = format!("{HY4_TOOLCALL_OPEN}{inner}{HY4_TOOLCALL_CLOSE}");
                        self.emit_call(&inner, &raw_xml, &mut out);
                        self.mode = ParseMode::Content;
                        continue;
                    }
                    if flush_all {
                        let inner = std::mem::take(&mut self.buf);
                        if !inner.trim().is_empty() {
                            let raw_xml = format!("{HY4_TOOLCALL_OPEN}{inner}");
                            self.emit_call(&inner, &raw_xml, &mut out);
                        }
                    }
                    break;
                }
            }
        }
        out
    }
}

/// Parse either JSON `{"name":..., "arguments":...}` OR XML `{fn}<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource>` inside `<tool_call:opensource>`.
pub fn parse_hy4_tool_body(inner: &str, cat: &ToolCatalogue) -> (String, String) {
    let trimmed = inner.trim();
    if trimmed.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            let fn_v = v.get("function").unwrap_or(&v);
            let name = fn_v.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let args = match fn_v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                None => "{}".to_string(),
            };
            if !name.is_empty() {
                return (name, args);
            }
        }
    }
    let (name_part, mut rest) = match trimmed.find(HY4_ARG_KEY_OPEN) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let name = name_part.trim().to_string();
    let mut args = Map::new();
    while let Some(k_pos) = rest.find(HY4_ARG_KEY_OPEN) {
        rest = &rest[k_pos + HY4_ARG_KEY_OPEN.len()..];
        let Some(k_end) = rest.find(HY4_ARG_KEY_CLOSE) else { break };
        let key = rest[..k_end].trim().to_string();
        rest = &rest[k_end + HY4_ARG_KEY_CLOSE.len()..];
        let Some(v_pos) = rest.find(HY4_ARG_VAL_OPEN) else { break };
        rest = &rest[v_pos + HY4_ARG_VAL_OPEN.len()..];
        let (val_raw, after) = match rest.find(HY4_ARG_VAL_CLOSE) {
            Some(v_end) => (&rest[..v_end], &rest[v_end + HY4_ARG_VAL_CLOSE.len()..]),
            None => (rest, ""),
        };
        rest = after;
        let parsed = cat.parse_arg_value(&name, &key, val_raw);
        args.insert(key, parsed);
    }
    let json_args = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
    (name, json_args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hy4_thinking_and_streaming_tool_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "run_sql",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        })];
        let cat = ToolCatalogue::from_tools(&tools);
        let mut asm = Hy4OutputAssembler::new(true, true, cat, None, vec![120025], vec![]);
        let chunks = [
            "Analyzing.<",
            "/think:opensource>Running:<tool_cal",
            "ls:opensource><tool_call:opensource>run_sql<arg_key:opensource>query</arg_key:opensource>",
            "<arg_value:opensource>SELECT 1</arg_value:opensource><arg_key:opensource>limit</arg_key:opensource>",
            "<arg_value:opensource>5</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        ];
        let mut deltas = Vec::new();
        for c in chunks {
            deltas.extend(asm.push_str(c));
        }
        deltas.extend(asm.finish());

        let mut r = String::new();
        let mut content = String::new();
        let mut cname = String::new();
        let mut cargs = String::new();
        for d in deltas {
            match d {
                Delta::Reasoning(x) => r.push_str(&x),
                Delta::Content(x) => content.push_str(&x),
                Delta::Call { name, arguments, .. } => {
                    cname = name;
                    cargs = arguments;
                }
            }
        }
        assert_eq!(r, "Analyzing.");
        assert_eq!(content, "Running:");
        assert_eq!(cname, "run_sql");
        let parsed: Value = serde_json::from_str(&cargs).unwrap();
        assert_eq!(parsed["query"], json!("SELECT 1"));
        assert_eq!(parsed["limit"], json!(5));
    }

    #[test]
    fn real_hy4_jinja_reasoning_effort_zero_no_think_and_high() {
        let dir = std::path::Path::new("/models/doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed");
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = crate::hy4::tok::load_tokenizer(dir).unwrap();
        for zero_req in [
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "0"}),
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}),
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "off"}),
            json!({"messages": [{"role": "user", "content": "hi"}], "thinking": false}),
            json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}),
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning": {"effort": 0}}),
        ] {
            let rr = render_chat_request(&zero_req, &tok).unwrap();
            assert!(!rr.enable_thinking);
            assert_eq!(rr.effort_str, "no_think");
            assert!(rr.prompt_text.contains("reasoning_effort:no_think"), "got: {}", rr.prompt_text);
            assert!(rr.prompt_text.ends_with("<think:opensource></think:opensource>"), "got: {}", rr.prompt_text);
        }

        let hi_req = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"});
        let hi = render_chat_request(&hi_req, &tok).unwrap();
        assert!(hi.enable_thinking);
        assert_eq!(hi.effort_str, "high");
        assert!(hi.prompt_text.contains("reasoning_effort:high"));
        assert!(hi.prompt_text.ends_with("<think:opensource>"));

        let vis_req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "Describe."}
                ]
            }],
            "reasoning_effort": 0
        });
        let vr = render_chat_request(&vis_req, &tok).unwrap();
        assert_eq!(vr.image_urls.len(), 1);
        assert!(vr.prompt_ids.contains(&crate::hy4::config::HY4_IMAGE_START_ID), "missing start id: {:?}", vr.prompt_ids);
        assert!(vr.prompt_ids.contains(&crate::hy4::config::HY4_IMAGE_TOKEN_ID), "missing pad id: {:?}", vr.prompt_ids);
        assert!(vr.prompt_ids.contains(&crate::hy4::config::HY4_IMAGE_END_ID), "missing end id: {:?}", vr.prompt_ids);

        // ST-PF-023: multi-turn prompt tokenization prefix reuse exactness check (> 1 KiB multi-turn)
        let pad_msg = "Explain how tensor parallelism shards attention heads across GPUs cleanly. ".repeat(24);
        let turn1 = json!({
            "messages": [
                {"role": "user", "content": pad_msg},
                {"role": "assistant", "content": "Heads are partitioned evenly across ranks."},
                {"role": "user", "content": "What about MoE experts?"}
            ],
            "reasoning_effort": 0
        });
        let r1 = render_chat_request(&turn1, &tok).unwrap();
        let turn2 = json!({
            "messages": [
                {"role": "user", "content": pad_msg},
                {"role": "assistant", "content": "Heads are partitioned evenly across ranks."},
                {"role": "user", "content": "What about MoE experts?"},
                {"role": "assistant", "content": "Experts are sharded along the intermediate dimension."},
                {"role": "user", "content": "And the final residual?"}
            ],
            "reasoning_effort": 0
        });
        let r2 = render_chat_request(&turn2, &tok).unwrap();
        let exact_r2 = tok.encode(&r2.prompt_text, false).unwrap();
        assert_eq!(r2.prompt_ids, exact_r2, "ST-PF-023 tok-reuse drifted from exact full encode");
        assert!(r2.prompt_ids.len() > r1.prompt_ids.len());
    }
}
