//! `nemochonk::chat::parser` — Token-ID streaming parser for Tekken v15
//! (`[THINK]`/`[/THINK]` reasoning, `[TOOL_CALLS]`/`[ARGS]` parallel tool calls, `</s>` stop).
//!
//! Operates strictly on raw generated token IDs paired with `TekkenStreamDecoder` so split
//! multi-byte UTF-8 sequences never emit replacement characters and literal `"[THINK]"` inside
//! ordinary generated text is never misparsed as a control boundary.

use super::tekken::{TekkenStreamDecoder, TekkenTokenizer};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NemoChonkParsedToolCall {
    pub id: String,
    pub index: usize,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkStreamDelta {
    None,
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
        initial_args: String,
    },
    ToolCallArgsDelta {
        index: usize,
        delta: String,
    },
    Stop {
        finish_reason: &'static str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Content,
    Reasoning,
    ToolName,
    ToolCallIdPre,
    ToolArgs,
    ToolCallIdPost,
    ToolTrailing,
}

/// Recursive key-sorted compact JSON serializer (`nlohmann::json::dump()` parity).
fn sort_json_keys(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::new();
            for (k, v) in entries {
                out.insert(k.clone(), sort_json_keys(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(sort_json_keys).collect())
        }
        other => other.clone(),
    }
}

fn compact_json_sorted(value: &serde_json::Value) -> String {
    let canonical = sort_json_keys(value);
    serde_json::to_string(&canonical).unwrap_or_else(|_| "{}".to_string())
}

fn is_valid_tool_name(name: &str, known: Option<&[String]>) -> bool {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return false;
    }
    known.map_or(true, |k| k.iter().any(|x| x == name))
}

fn find_json_object_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &ch) in bytes.iter().enumerate().skip(pos) {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == b'\\' {
                escaped = true;
            } else if ch == b'"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Generate a Mistral-compatible 9-char alphanumeric call ID matching `^[a-zA-Z0-9]{9}$`.
pub fn generate_call_id() -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut rng = rand::thread_rng();
    let mut out = String::with_capacity(9);
    for _ in 0..9 {
        let idx = rng.gen_range(0..ALPHABET.len());
        out.push(ALPHABET[idx] as char);
    }
    out
}

/// Incremental token-ID streaming parser for Tekken v15 assistant output.
pub struct NemoChonkStreamParser {
    state: State,
    tools_active: bool,
    known_tool_names: Option<Vec<String>>,
    dec: TekkenStreamDecoder,
    cur_tool_name: String,
    cur_tool_id: String,
    cur_tool_args: String,
    cur_tool_started: bool,
    tool_calls: Vec<NemoChonkParsedToolCall>,
    emitted_non_ws_content: bool,
    pub reasoning_tokens: usize,
    pub content_tokens: usize,
}

impl NemoChonkStreamParser {
    pub fn new(starts_in_reasoning: bool) -> Self {
        Self::with_tool_policy(starts_in_reasoning, true, None)
    }

    pub fn with_tool_policy(
        starts_in_reasoning: bool,
        tools_active: bool,
        known_tool_names: Option<Vec<String>>,
    ) -> Self {
        Self {
            state: if starts_in_reasoning {
                State::Reasoning
            } else {
                State::Content
            },
            tools_active,
            known_tool_names,
            dec: TekkenStreamDecoder::new(),
            cur_tool_name: String::new(),
            cur_tool_id: String::new(),
            cur_tool_args: String::new(),
            cur_tool_started: false,
            tool_calls: Vec::new(),
            emitted_non_ws_content: false,
            reasoning_tokens: 0,
            content_tokens: 0,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
            || matches!(
                self.state,
                State::ToolName
                    | State::ToolCallIdPre
                    | State::ToolArgs
                    | State::ToolCallIdPost
                    | State::ToolTrailing
            )
    }

    pub fn finalized_tool_calls(&self) -> &[NemoChonkParsedToolCall] {
        &self.tool_calls
    }

    fn finalize_current_tool(&mut self) {
        if !self.cur_tool_name.is_empty() && self.cur_tool_started {
            let tail = self.dec.flush();
            if !tail.is_empty() && self.state == State::ToolArgs {
                self.cur_tool_args.push_str(&tail);
            } else if !tail.is_empty()
                && matches!(self.state, State::ToolCallIdPre | State::ToolCallIdPost)
            {
                let id_tail: String = tail.chars().take_while(|c| !c.is_whitespace()).collect();
                self.cur_tool_id.push_str(&id_tail);
            }
            let name = std::mem::take(&mut self.cur_tool_name).trim().to_string();
            let raw_args = std::mem::take(&mut self.cur_tool_args);
            let raw_id = std::mem::take(&mut self.cur_tool_id).trim().to_string();
            if is_valid_tool_name(&name, self.known_tool_names.as_deref()) {
                let cleaned = normalize_tool_args(&raw_args);
                let idx = self.tool_calls.len();
                let id = if raw_id.is_empty() {
                    generate_call_id()
                } else {
                    raw_id
                };
                self.tool_calls.push(NemoChonkParsedToolCall {
                    id,
                    index: idx,
                    name,
                    arguments: cleaned,
                });
            }
        }
        self.cur_tool_name.clear();
        self.cur_tool_id.clear();
        self.cur_tool_args.clear();
        self.cur_tool_started = false;
    }

    /// Feed one generated token ID and receive zero or one incremental OpenAI-ready delta.
    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: u32) -> NemoChonkStreamDelta {
        let sp = tok.special_ids;
        if id == sp.eos {
            self.finalize_current_tool();
            let finish_reason = if self.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            };
            return NemoChonkStreamDelta::Stop { finish_reason };
        }

        if id == sp.think {
            let _ = self.dec.flush();
            if self.state == State::Content {
                self.state = State::Reasoning;
            }
            return NemoChonkStreamDelta::None;
        }

        if id == sp.end_think {
            let tail = self.dec.flush();
            if self.state == State::Reasoning {
                self.state = State::Content;
                if !tail.is_empty() {
                    return NemoChonkStreamDelta::Reasoning(tail);
                }
            }
            return NemoChonkStreamDelta::None;
        }

        if self.tools_active && id == sp.tool_calls {
            let _ = self.dec.flush();
            if matches!(
                self.state,
                State::ToolName
                    | State::ToolCallIdPre
                    | State::ToolArgs
                    | State::ToolCallIdPost
                    | State::ToolTrailing
            ) {
                self.finalize_current_tool();
            }
            self.cur_tool_name.clear();
            self.cur_tool_id.clear();
            self.cur_tool_args.clear();
            self.cur_tool_started = false;
            self.state = State::ToolName;
            return NemoChonkStreamDelta::None;
        }

        if self.tools_active && id == sp.call_id {
            let tail = self.dec.flush();
            match self.state {
                State::ToolName => {
                    self.cur_tool_name.push_str(&tail);
                    self.cur_tool_id.clear();
                    self.state = State::ToolCallIdPre;
                }
                State::ToolArgs | State::ToolTrailing => {
                    if !tail.is_empty() && self.state == State::ToolArgs {
                        self.cur_tool_args.push_str(&tail);
                    }
                    self.cur_tool_id.clear();
                    self.state = State::ToolCallIdPost;
                }
                _ => {}
            }
            return NemoChonkStreamDelta::None;
        }

        if self.tools_active && id == sp.args {
            let tail = self.dec.flush();
            match self.state {
                State::ToolName => self.cur_tool_name.push_str(&tail),
                State::ToolCallIdPre => self.cur_tool_id.push_str(&tail),
                _ => return NemoChonkStreamDelta::None,
            }
            let name = self.cur_tool_name.trim().to_string();
            if !is_valid_tool_name(&name, self.known_tool_names.as_deref()) {
                self.cur_tool_name.clear();
                self.cur_tool_id.clear();
                self.cur_tool_args.clear();
                self.cur_tool_started = false;
                self.state = State::Content;
                return NemoChonkStreamDelta::None;
            }
            self.cur_tool_name = name.clone();
            let raw_id = self.cur_tool_id.trim().to_string();
            self.cur_tool_id = if raw_id.is_empty() {
                generate_call_id()
            } else {
                raw_id
            };
            self.cur_tool_started = true;
            let index = self.tool_calls.len();
            self.state = State::ToolArgs;
            return NemoChonkStreamDelta::ToolCallStart {
                index,
                id: self.cur_tool_id.clone(),
                name,
                initial_args: String::new(),
            };
        }

        // Suppress any other special/control token `< num_special_tokens`.
        if tok.is_special(id) {
            return NemoChonkStreamDelta::None;
        }

        let piece = self.dec.push_token(tok, id);
        match self.state {
            State::Reasoning => {
                self.reasoning_tokens += 1;
                if piece.is_empty() {
                    NemoChonkStreamDelta::None
                } else {
                    NemoChonkStreamDelta::Reasoning(piece)
                }
            }
            State::Content => {
                self.content_tokens += 1;
                if !piece.is_empty() {
                    if piece.chars().any(|c| !c.is_whitespace()) {
                        self.emitted_non_ws_content = true;
                    }
                    NemoChonkStreamDelta::Content(piece)
                } else {
                    NemoChonkStreamDelta::None
                }
            }
            State::ToolName => {
                self.content_tokens += 1;
                self.cur_tool_name.push_str(&piece);
                // Fallback if `[ARGS]` token was omitted and model jumped straight into `{...}`.
                if let Some(brace) = self.cur_tool_name.find('{') {
                    let args_start = self.cur_tool_name.split_off(brace);
                    let name = self.cur_tool_name.trim().to_string();
                    if !is_valid_tool_name(&name, self.known_tool_names.as_deref()) {
                        self.cur_tool_name.clear();
                        self.cur_tool_id.clear();
                        self.cur_tool_args.clear();
                        self.cur_tool_started = false;
                        self.state = State::Content;
                        return NemoChonkStreamDelta::None;
                    }
                    self.cur_tool_name = name.clone();
                    self.cur_tool_id = generate_call_id();
                    self.cur_tool_started = true;
                    let emit = match find_json_object_end(&args_start) {
                        Some(end) => {
                            self.cur_tool_args.push_str(&args_start[..end]);
                            self.state = State::ToolTrailing;
                            args_start[..end].to_string()
                        }
                        None => {
                            self.cur_tool_args.push_str(&args_start);
                            self.state = State::ToolArgs;
                            args_start
                        }
                    };
                    let index = self.tool_calls.len();
                    return NemoChonkStreamDelta::ToolCallStart {
                        index,
                        id: self.cur_tool_id.clone(),
                        name,
                        initial_args: emit,
                    };
                }
                NemoChonkStreamDelta::None
            }
            State::ToolCallIdPre => {
                self.content_tokens += 1;
                self.cur_tool_id.push_str(&piece);
                NemoChonkStreamDelta::None
            }
            State::ToolArgs => {
                self.content_tokens += 1;
                if piece.is_empty() {
                    NemoChonkStreamDelta::None
                } else {
                    let prev_len = self.cur_tool_args.len();
                    self.cur_tool_args.push_str(&piece);
                    if let Some(end) = find_json_object_end(&self.cur_tool_args) {
                        let emit = self.cur_tool_args[prev_len..end].to_string();
                        self.cur_tool_args.truncate(end);
                        self.state = State::ToolTrailing;
                        if emit.is_empty() {
                            NemoChonkStreamDelta::None
                        } else {
                            NemoChonkStreamDelta::ToolCallArgsDelta {
                                index: self.tool_calls.len(),
                                delta: emit,
                            }
                        }
                    } else {
                        NemoChonkStreamDelta::ToolCallArgsDelta {
                            index: self.tool_calls.len(),
                            delta: piece,
                        }
                    }
                }
            }
            State::ToolCallIdPost => {
                self.content_tokens += 1;
                for ch in piece.chars() {
                    if !ch.is_whitespace() {
                        self.cur_tool_id.push(ch);
                    } else if !self.cur_tool_id.is_empty() {
                        self.state = State::ToolTrailing;
                        break;
                    }
                }
                NemoChonkStreamDelta::None
            }
            State::ToolTrailing => {
                self.content_tokens += 1;
                NemoChonkStreamDelta::None
            }
        }
    }

    /// Flush final tool call or trailing UTF-8 when stopping due to `max_tokens` or stop sequence.
    pub fn finish(&mut self, hit_length: bool) -> (Option<String>, &'static str) {
        let tail = self.dec.flush();
        if matches!(
            self.state,
            State::ToolName
                | State::ToolCallIdPre
                | State::ToolArgs
                | State::ToolCallIdPost
                | State::ToolTrailing
        ) {
            if !tail.is_empty() && self.state == State::ToolArgs {
                self.cur_tool_args.push_str(&tail);
            }
            self.finalize_current_tool();
            return (
                None,
                if hit_length {
                    "length"
                } else if !self.tool_calls.is_empty() {
                    "tool_calls"
                } else {
                    "stop"
                },
            );
        }
        let reason = if hit_length {
            "length"
        } else if !self.tool_calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        let extra = if tail.is_empty() { None } else { Some(tail) };
        (extra, reason)
    }

    pub fn emitted_non_ws_content(&self) -> bool {
        self.emitted_non_ws_content
    }
}

/// Extract the first complete JSON object if present (`compact_json_sorted`), or fall back
/// to `"{}"` for empty args / trimmed text when malformed.
fn normalize_tool_args(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if let Some(end) = find_json_object_end(trimmed) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&trimmed[..end]) {
            if val.is_object() {
                return compact_json_sorted(&val);
            }
        }
    }
    let mut stream = serde_json::Deserializer::from_str(trimmed).into_iter::<serde_json::Value>();
    if let Some(Ok(val)) = stream.next() {
        if let Ok(s) = serde_json::to_string(&sort_json_keys(&val)) {
            return s;
        }
    }
    // Preserve raw arguments rather than silently dropping malformed tool calls.
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn parser_splits_reasoning_content_and_parallel_tool_calls() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").is_file() {
            return;
        }
        let tok = TekkenTokenizer::from_dir(dir).unwrap();
        let mut ids = vec![tok.special_ids.think];
        ids.extend(tok.encode_ordinary("Plan 🚀"));
        ids.push(tok.special_ids.end_think);
        ids.push(tok.special_ids.tool_calls);
        ids.extend(tok.encode_ordinary("get_weather"));
        ids.push(tok.special_ids.args);
        ids.extend(tok.encode_ordinary(r#"{"city": "Paris"}"#));
        ids.push(tok.special_ids.tool_calls);
        ids.extend(tok.encode_ordinary("get_time"));
        ids.push(tok.special_ids.args);
        ids.extend(tok.encode_ordinary(r#"{"tz": "CET"}"#));
        ids.push(tok.special_ids.eos);

        let mut p = NemoChonkStreamParser::new(false);
        let mut reasoning = String::new();
        let mut starts = 0usize;
        let mut stopped = None;
        for id in ids {
            match p.push_token(&tok, id) {
                NemoChonkStreamDelta::Reasoning(s) => reasoning.push_str(&s),
                NemoChonkStreamDelta::ToolCallStart { .. } => starts += 1,
                NemoChonkStreamDelta::Stop { finish_reason } => stopped = Some(finish_reason),
                _ => {}
            }
        }
        assert_eq!(reasoning, "Plan 🚀");
        assert_eq!(starts, 2);
        assert_eq!(stopped, Some("tool_calls"));
        assert_eq!(p.finalized_tool_calls().len(), 2);
        assert_eq!(p.finalized_tool_calls()[0].name, "get_weather");
        assert_eq!(p.finalized_tool_calls()[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(p.finalized_tool_calls()[0].id.len(), 9);
        assert_eq!(p.finalized_tool_calls()[1].name, "get_time");
    }

    #[test]
    fn parser_handles_call_id_gates_tools_and_sorts_args() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").is_file() {
            return;
        }
        let tok = TekkenTokenizer::from_dir(dir).unwrap();
        let mut ids = vec![tok.special_ids.tool_calls];
        ids.extend(tok.encode_ordinary("get_weather"));
        ids.push(tok.special_ids.call_id);
        ids.extend(tok.encode_ordinary("abc123456"));
        ids.push(tok.special_ids.args);
        ids.extend(tok.encode_ordinary(r#"{"z": 2, "a": 1}"#));
        ids.push(tok.special_ids.tool_calls);
        ids.extend(tok.encode_ordinary("get_time"));
        ids.push(tok.special_ids.args);
        ids.extend(tok.encode_ordinary(r#"{"tz": "UTC"}"#));
        ids.push(tok.special_ids.call_id);
        ids.extend(tok.encode_ordinary("post98765"));
        ids.push(tok.special_ids.eos);

        let mut p = NemoChonkStreamParser::with_tool_policy(
            false,
            true,
            Some(vec!["get_weather".into(), "get_time".into()]),
        );
        for &id in &ids {
            let _ = p.push_token(&tok, id);
        }
        let calls = p.finalized_tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].id, "abc123456");
        assert_eq!(calls[0].arguments, r#"{"a":1,"z":2}"#);
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].id, "post98765");
        assert_eq!(calls[1].arguments, r#"{"tz":"UTC"}"#);

        // When tools_active == false, [TOOL_CALLS] never triggers tool call extraction.
        let mut inactive = NemoChonkStreamParser::with_tool_policy(false, false, None);
        for &id in &ids {
            let _ = inactive.push_token(&tok, id);
        }
        assert!(inactive.finalized_tool_calls().is_empty());

        // Undeclared tool name is rejected rather than emitting an invented tool call.
        let mut wrong = NemoChonkStreamParser::with_tool_policy(
            false,
            true,
            Some(vec!["other_tool".into()]),
        );
        for &id in &ids {
            let _ = wrong.push_token(&tok, id);
        }
        assert!(wrong.finalized_tool_calls().is_empty());
    }
}
