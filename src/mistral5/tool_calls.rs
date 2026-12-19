//! Mistral v15 (Tekken v15) native tool-call output parser and streaming decoder.
//!
//! Wire format (verified against chonkengine's `text/tool_call_parser.cpp` and
//! `tests/test_mistral_frontend.cpp`):
//!
//! ```text
//! prose before calls?
//! [TOOL_CALLS]<name>[ARGS]<json-object>
//! [TOOL_CALLS]<name2>[ARGS]<json-object2>
//! ...
//! ```
//!
//! The reference also tolerates an optional id between the tool name and `[ARGS]`:
//!
//! ```text
//! [TOOL_CALLS]<name>[CALL_ID]<id>[ARGS]<json-object>
//! ```
//!
//! chonkengine strips `[CALL_ID]` and generates a fresh `call_...` id for every
//! parsed call. This module instead preserves the declared id when present, and
//! falls back to a process-unique `call_<n>` id when it is absent. As a lenient
//! extension (the ordering shown in some protocol notes), a `[CALL_ID]` after the
//! JSON object is also accepted:
//!
//! ```text
//! [TOOL_CALLS]<name>[ARGS]<json-object>[CALL_ID]<id>
//! ```
//!
//! Arguments are parsed as JSON and must be a JSON object, then re-serialized as
//! compact JSON with lexicographically sorted object keys (matching
//! `nlohmann::json::parse(...).dump()` in chonkengine's parser).
//!
//! Malformed, truncated, unknown-tool, or trailing-content output falls back to
//! raw text as `content` with no tool calls, matching chonkengine. No operation
//! panics on arbitrary input.

use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

pub const TOOL_CALLS_MARKER: &str = "[TOOL_CALLS]";
pub const ARGS_MARKER: &str = "[ARGS]";
pub const CALL_ID_MARKER: &str = "[CALL_ID]";

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);

/// A structured tool call ready to be placed into an OpenAI `tool_calls` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallOut {
    pub id: String,
    pub name: String,
    /// Compact JSON object text (sorted object keys, no extra whitespace).
    pub arguments: String,
}

/// Result of parsing assistant output text.
///
/// `content` is the prose before the first `[TOOL_CALLS]` marker on a successful
/// parse, or the entire input text on fallback. `reasoning` is reserved for
/// callers that split `[THINK]...[/THINK]` upstream; this text-only parser leaves
/// it as `None`. (The streaming decoder's terminal `content` is only the
/// not-yet-published tail; see [`ToolCallStreamParser`].)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedToolOutput {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCallOut>,
}

/// Optional extra validation hook called with `(tool_name, compact_arguments_json)`.
/// Returning `false` makes the parse fall back to raw content, like any other
/// malformed tool call.
pub type ToolArgumentValidator = fn(&str, &str) -> bool;

/// Options controlling pure and streaming tool-call parsing.
#[derive(Clone, Debug)]
pub struct ToolParseOptions {
    /// When `Some`, the call's name must appear in this list. When `None`, no
    /// declaration check is performed (matching an absent chonkengine contract).
    pub known_tool_names: Option<Vec<String>>,
    /// Maximum allowed tool-name length in bytes; `0` disables the limit.
    /// chonkengine uses 128 by default.
    pub max_tool_name_length: usize,
    /// If `Some(n)`, calls without a `[CALL_ID]` use a local `call_<k>` sequence
    /// starting at `n` instead of the process-wide atomic sequence. Useful for
    /// deterministic tests and reproducible outputs.
    pub local_call_id_start: Option<u64>,
    /// Optional schema/argument validation hook. Executed per parsed call after
    /// JSON parse + compact re-serialization.
    pub validate_arguments: Option<ToolArgumentValidator>,
}

impl Default for ToolParseOptions {
    fn default() -> Self {
        Self {
            known_tool_names: None,
            max_tool_name_length: 128,
            local_call_id_start: None,
            validate_arguments: None,
        }
    }
}

impl ToolParseOptions {
    pub fn with_known_tool_names(mut self, names: Vec<String>) -> Self {
        self.known_tool_names = Some(names);
        self
    }

    pub fn with_local_call_id_start(mut self, start: u64) -> Self {
        self.local_call_id_start = Some(start);
        self
    }

    pub fn with_argument_validator(mut self, validator: ToolArgumentValidator) -> Self {
        self.validate_arguments = Some(validator);
        self
    }
}

/// Extract declared tool names from chonkengine/OpenAI tool definition JSONs.
/// Accepts `{"function":{"name":"..."}}` and top-level `{"name":"..."}` forms;
/// malformed entries are skipped.
pub fn tool_names_from_json(tool_jsons: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    for raw in tool_jsons {
        let Ok(v) = serde_json::from_str::<Value>(raw) else {
            continue;
        };
        let name = match v.get("function") {
            Some(Value::Object(func)) => func.get("name").and_then(Value::as_str).unwrap_or(""),
            _ => v.get("name").and_then(Value::as_str).unwrap_or(""),
        };
        if !name.is_empty() {
            names.push(name.to_string());
        }
    }
    names
}

/// Parse a full decoded assistant text (after `[THINK]` handling) with default
/// options.
pub fn parse_tool_output(text: &str) -> ParsedToolOutput {
    parse_tool_output_with_options(text, &ToolParseOptions::default())
}

/// Parse a full decoded assistant text using explicit options.
pub fn parse_tool_output_with_options(text: &str, options: &ToolParseOptions) -> ParsedToolOutput {
    let Some(first) = text.find(TOOL_CALLS_MARKER) else {
        return ParsedToolOutput {
            content: text.to_string(),
            reasoning: None,
            tool_calls: Vec::new(),
        };
    };
    let prefix = &text[..first];
    let mut ids = IdGen::from_options(options);
    match parse_tool_region(&text[first..], options, &mut ids) {
        Ok(tool_calls) => ParsedToolOutput {
            content: prefix.to_string(),
            reasoning: None,
            tool_calls,
        },
        Err(_) => ParsedToolOutput {
            content: text.to_string(),
            reasoning: None,
            tool_calls: Vec::new(),
        },
    }
}

/// Convenience wrapper that enforces tool names extracted from tool definition JSONs.
/// If no names can be extracted, behaves as unvalidated parsing.
pub fn parse_tool_output_with_tools(text: &str, tool_jsons: &[String]) -> ParsedToolOutput {
    let names = tool_names_from_json(tool_jsons);
    let options = ToolParseOptions {
        known_tool_names: if names.is_empty() { None } else { Some(names) },
        ..ToolParseOptions::default()
    };
    parse_tool_output_with_options(text, &options)
}

/// Incremental decoder for streaming content.
///
/// `push` returns only safe content that cannot be part of a tool marker. It
/// holds back any suffix that is a proper prefix of `[TOOL_CALLS]`, `[ARGS]`, or
/// `[CALL_ID]`. Once `[TOOL_CALLS]` appears, `push` emits the prose prefix before
/// it and buffers the entire tool region; control markers and argument JSON are
/// never leaked into content.
///
/// `finish` returns the terminal [`ParsedToolOutput`]. Its `content` field is
/// only the tail that was **not** previously returned by `push`:
/// - for a valid call region, `content` is empty and `tool_calls` are populated;
/// - for malformed/truncated output, `content` is the raw buffered tool region
///   (so every byte is preserved, without duplicating the already-published
///   prose prefix), and `tool_calls` is empty;
/// - if no marker was seen, the held-back suffix (if any) is returned.
///
/// Therefore `push` outputs concatenated with `finish().content` exactly equal
/// the corresponding `parse_tool_output` content, and the tool calls match.
/// The parser emits final structured calls at `finish` (like chonkengine's
/// `ToolCallOutputDecoder`), not partial argument deltas.
#[derive(Clone, Debug)]
pub struct ToolCallStreamParser {
    options: ToolParseOptions,
    pending: String,
    tool_region: String,
    saw_tool_marker: bool,
    finished: bool,
}

/// Alias matching chonkengine's naming for callers that prefer it.
pub type ToolCallOutputDecoder = ToolCallStreamParser;

impl Default for ToolCallStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallStreamParser {
    pub fn new() -> Self {
        Self::with_options(ToolParseOptions::default())
    }

    pub fn with_options(options: ToolParseOptions) -> Self {
        Self {
            options,
            pending: String::new(),
            tool_region: String::new(),
            saw_tool_marker: false,
            finished: false,
        }
    }

    /// Feed an incremental decoded text chunk; returns safe content to emit.
    pub fn push(&mut self, chunk: &str) -> String {
        if self.finished || chunk.is_empty() {
            return String::new();
        }
        if self.saw_tool_marker {
            self.tool_region.push_str(chunk);
            return String::new();
        }
        self.pending.push_str(chunk);
        if let Some(idx) = self.pending.find(TOOL_CALLS_MARKER) {
            let safe = self.pending[..idx].to_string();
            self.tool_region = self.pending[idx..].to_string();
            self.pending.clear();
            self.saw_tool_marker = true;
            return safe;
        }
        let hold = held_suffix_len(&self.pending);
        let safe_len = self.pending.len() - hold;
        if safe_len == 0 {
            return String::new();
        }
        let out = self.pending[..safe_len].to_string();
        self.pending.drain(..safe_len);
        out
    }

    /// Finish decoding. Returns terminal tool calls and any unpublished content
    /// tail (see the type-level documentation). Calling `finish` twice returns
    /// an empty result.
    pub fn finish(&mut self) -> ParsedToolOutput {
        if self.finished {
            return ParsedToolOutput::default();
        }
        self.finished = true;
        if !self.saw_tool_marker {
            let content = std::mem::take(&mut self.pending);
            return ParsedToolOutput {
                content,
                reasoning: None,
                tool_calls: Vec::new(),
            };
        }
        let region = std::mem::take(&mut self.tool_region);
        let mut ids = IdGen::from_options(&self.options);
        match parse_tool_region(&region, &self.options, &mut ids) {
            Ok(tool_calls) => ParsedToolOutput {
                content: String::new(),
                reasoning: None,
                tool_calls,
            },
            Err(_) => ParsedToolOutput {
                content: region,
                reasoning: None,
                tool_calls: Vec::new(),
            },
        }
    }
}

struct IdGen {
    local_next: Option<u64>,
    used: HashSet<String>,
}

impl IdGen {
    fn from_options(options: &ToolParseOptions) -> Self {
        Self {
            local_next: options.local_call_id_start,
            used: HashSet::new(),
        }
    }

    fn note(&mut self, id: &str) {
        self.used.insert(id.to_string());
    }

    fn next_unique(&mut self) -> String {
        loop {
            let id = if let Some(n) = self.local_next.as_mut() {
                let id = format!("call_{n}");
                *n = n.wrapping_add(1);
                id
            } else {
                format!("call_{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed))
            };
            if self.used.insert(id.clone()) {
                return id;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolParseError {
    Malformed,
    InvalidToolName,
    UndeclaredTool,
    SchemaRejected,
    TrailingContent,
}

fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn skip_ascii_ws(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos < bytes.len() && is_ascii_ws(bytes[pos]) {
        pos += 1;
    }
    pos
}

fn trim_ascii_ws(mut s: &str) -> &str {
    while let Some(&b) = s.as_bytes().first() {
        if is_ascii_ws(b) {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.as_bytes().last() {
        if is_ascii_ws(b) {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Scan a balanced JSON object starting at/after `pos`, respecting strings and
/// escapes (including nested braces). Returns the byte offset just past the
/// closing `}`. Matches chonkengine's `scan_json_object_end`.
fn scan_json_object_end(text: &str, mut pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    while pos < bytes.len() && is_ascii_ws(bytes[pos]) {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for i in pos..bytes.len() {
        let ch = bytes[i];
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

fn sort_json_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = Map::new();
            for (k, v) in entries {
                out.insert(k.clone(), sort_json_keys(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

/// Compact, key-sorted JSON matching chonkengine's `nlohmann::json::parse(...).dump()`.
fn compact_json_sorted(value: &Value) -> String {
    let canonical = sort_json_keys(value);
    serde_json::to_string(&canonical).unwrap_or_else(|_| "{}".to_string())
}

fn parse_tool_region(
    region: &str,
    options: &ToolParseOptions,
    ids: &mut IdGen,
) -> Result<Vec<ToolCallOut>, ToolParseError> {
    let mut calls = Vec::new();
    let mut pos = 0usize;

    loop {
        pos = skip_ascii_ws(region, pos);
        if pos >= region.len() {
            break;
        }
        if !region[pos..].starts_with(TOOL_CALLS_MARKER) {
            return Err(ToolParseError::TrailingContent);
        }
        pos += TOOL_CALLS_MARKER.len();

        let rel_args = region[pos..]
            .find(ARGS_MARKER)
            .ok_or(ToolParseError::Malformed)?;
        let args_marker_pos = pos + rel_args;
        let name_segment = &region[pos..args_marker_pos];
        let (name, pre_id) = match name_segment.find(CALL_ID_MARKER) {
            Some(cid_pos) => {
                let name_part = trim_ascii_ws(&name_segment[..cid_pos]);
                let id_part = trim_ascii_ws(&name_segment[cid_pos + CALL_ID_MARKER.len()..]);
                (
                    name_part,
                    if id_part.is_empty() {
                        None
                    } else {
                        Some(id_part.to_string())
                    },
                )
            }
            None => (trim_ascii_ws(name_segment), None),
        };
        if name.is_empty()
            || (options.max_tool_name_length > 0 && name.len() > options.max_tool_name_length)
        {
            return Err(ToolParseError::InvalidToolName);
        }
        if let Some(known) = &options.known_tool_names {
            if !known.iter().any(|n| n == name) {
                return Err(ToolParseError::UndeclaredTool);
            }
        }

        pos = args_marker_pos + ARGS_MARKER.len();
        let obj_end = scan_json_object_end(region, pos).ok_or(ToolParseError::Malformed)?;
        let raw_json = trim_ascii_ws(&region[pos..obj_end]);
        let parsed: Value =
            serde_json::from_str(raw_json).map_err(|_| ToolParseError::Malformed)?;
        if !parsed.is_object() {
            return Err(ToolParseError::Malformed);
        }
        let compact = compact_json_sorted(&parsed);
        if let Some(validator) = options.validate_arguments {
            if !validator(name, &compact) {
                return Err(ToolParseError::SchemaRejected);
            }
        }
        pos = obj_end;

        // Lenient variant: [CALL_ID]<id> after the JSON object. The id token ends
        // at ASCII whitespace or a new '[' (which may start the next call marker).
        let mut post_id: Option<String> = None;
        let after_ws = skip_ascii_ws(region, pos);
        if region[after_ws..].starts_with(CALL_ID_MARKER) {
            let id_start = after_ws + CALL_ID_MARKER.len();
            let bytes = region.as_bytes();
            let mut id_end = id_start;
            while id_end < bytes.len() && !is_ascii_ws(bytes[id_end]) && bytes[id_end] != b'[' {
                id_end += 1;
            }
            if id_end == id_start {
                return Err(ToolParseError::Malformed);
            }
            let id = region[id_start..id_end].to_string();
            post_id = Some(id);
            pos = id_end;
        }

        let id = match pre_id.or(post_id) {
            Some(id) => {
                ids.note(&id);
                id
            }
            None => ids.next_unique(),
        };
        calls.push(ToolCallOut {
            id,
            name: name.to_string(),
            arguments: compact,
        });
    }

    if calls.is_empty() {
        return Err(ToolParseError::Malformed);
    }
    Ok(calls)
}

/// Longest suffix of `text` that is a non-empty proper prefix of one of the
/// control markers, so the streaming decoder can hold it across chunk boundaries.
fn held_suffix_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut best = 0usize;
    for marker in [TOOL_CALLS_MARKER, ARGS_MARKER, CALL_ID_MARKER] {
        let m = marker.as_bytes();
        let max = bytes.len().min(m.len().saturating_sub(1));
        for len in (1..=max).rev() {
            if &bytes[bytes.len() - len..] == &m[..len] {
                if len > best {
                    best = len;
                }
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(start: u64) -> ToolParseOptions {
        ToolParseOptions::default().with_local_call_id_start(start)
    }

    fn require_field_x(name: &str, args: &str) -> bool {
        name == "checked"
            && serde_json::from_str::<Value>(args)
                .ok()
                .and_then(|v| v.get("x").cloned())
                .is_some()
    }

    #[test]
    fn no_call_passthrough() {
        let text = "Plain assistant answer.\nNo tools here.";
        let out = parse_tool_output(text);
        assert_eq!(out.content, text);
        assert_eq!(out.reasoning, None);
        assert!(out.tool_calls.is_empty());
    }

    #[test]
    fn single_call_default_and_id() {
        let out = parse_tool_output(r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#);
        assert_eq!(out.content, "");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert!(out.tool_calls[0].id.starts_with("call_"));
        assert!(out.tool_calls[0]
            .id
            .strip_prefix("call_")
            .unwrap()
            .parse::<u64>()
            .is_ok());
    }

    #[test]
    fn multiple_calls_compact_sorted_json_and_whitespace_between_calls() {
        let text = concat!(
            "Checking two things.\n",
            "[TOOL_CALLS]get_weather[ARGS]{\"b\": 2, \"a\": \"x\"}\n  ",
            "[TOOL_CALLS]add[ARGS]  {\"y\": 2, \"x\": 1}  \n"
        );
        let out = parse_tool_output_with_options(text, &opts(0));
        assert_eq!(out.content, "Checking two things.\n");
        assert_eq!(out.tool_calls.len(), 2);
        assert_eq!(out.tool_calls[0].id, "call_0");
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments, r#"{"a":"x","b":2}"#);
        assert_eq!(out.tool_calls[1].id, "call_1");
        assert_eq!(out.tool_calls[1].name, "add");
        assert_eq!(out.tool_calls[1].arguments, r#"{"x":1,"y":2}"#);
    }

    #[test]
    fn call_id_variants_and_generated_ids() {
        // Reference ordering: [CALL_ID] between name and [ARGS].
        let out = parse_tool_output(
            r#"Let me check.[TOOL_CALLS]get_weather[CALL_ID]abc123456[ARGS]{"city": "Berlin"}"#,
        );
        assert_eq!(out.content, "Let me check.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "abc123456");
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments, r#"{"city":"Berlin"}"#);

        // Whitespace around the optional [CALL_ID] value is trimmed.
        let out = parse_tool_output("[TOOL_CALLS]get_weather[CALL_ID]  id-with_ws \t[ARGS]{ }");
        assert_eq!(out.tool_calls[0].id, "id-with_ws");
        assert_eq!(out.tool_calls[0].arguments, "{}");

        // Lenient extension: [CALL_ID] after the JSON object.
        let out =
            parse_tool_output(r#"[TOOL_CALLS]get_weather[ARGS]{"city":"Rome"}[CALL_ID]call_post"#);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_post");
        assert_eq!(out.tool_calls[0].arguments, r#"{"city":"Rome"}"#);

        // Parallel mix: declared ids are kept, missing ids use the deterministic
        // local sequence; the local sequence skips an id already used.
        let text = concat!(
            r#"[TOOL_CALLS]a[CALL_ID]id_a[ARGS]{}"#,
            r#"[TOOL_CALLS]b[ARGS]{}"#,
            r#"[TOOL_CALLS]c[ARGS]{}[CALL_ID]id_c"#,
            r#"[TOOL_CALLS]d[ARGS]{}"#,
        );
        let out = parse_tool_output_with_options(text, &opts(5));
        let ids: Vec<&str> = out.tool_calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["id_a", "call_5", "id_c", "call_6"]);

        // An empty pre-args [CALL_ID] falls back to generated id.
        let out = parse_tool_output_with_options("[TOOL_CALLS]a[CALL_ID][ARGS]{}", &opts(9));
        assert_eq!(out.tool_calls[0].id, "call_9");

        // Explicit ID colliding with local counter is not regenerated for that
        // call, but the next generated ID skips it.
        let out = parse_tool_output_with_options(
            r#"[TOOL_CALLS]a[CALL_ID]call_5[ARGS]{}[TOOL_CALLS]b[ARGS]{}"#,
            &opts(5),
        );
        assert_eq!(out.tool_calls[0].id, "call_5");
        assert_eq!(out.tool_calls[1].id, "call_6");
    }

    #[test]
    fn json_arguments_with_nested_braces_quotes_newlines_and_markers() {
        let args = r#"{
  "query": "find {x} and \"quote\" [ARGS] [TOOL_CALLS]",
  "filters": {"tags": ["a", "b\\c"], "nested": {"ok": true, "n": null}},
  "note": "line1\nline2"
}"#;
        let text = format!("[TOOL_CALLS]search[ARGS]{args}");
        let out = parse_tool_output(&text);
        assert_eq!(out.content, "");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "search");
        assert_eq!(
            out.tool_calls[0].arguments,
            r#"{"filters":{"nested":{"n":null,"ok":true},"tags":["a","b\\c"]},"note":"line1\nline2","query":"find {x} and \"quote\" [ARGS] [TOOL_CALLS]"}"#
        );
        // Re-parsed arguments are valid JSON with the expected values.
        let v: Value = serde_json::from_str(&out.tool_calls[0].arguments).unwrap();
        assert_eq!(v["query"], "find {x} and \"quote\" [ARGS] [TOOL_CALLS]");
        assert_eq!(v["filters"]["tags"][1], "b\\c");
        assert_eq!(v["note"], "line1\nline2");
    }

    #[test]
    fn malformed_and_truncated_outputs_fall_back_without_panicking() {
        let cases = [
            // Truncated JSON object.
            r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris""#,
            "Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\":",
            // Missing [ARGS].
            r#"[TOOL_CALLS]get_weather{"city":"Paris"}"#,
            // Invalid JSON.
            r#"[TOOL_CALLS]get_weather[ARGS]{"city": }"#,
            // Non-object JSON.
            r#"[TOOL_CALLS]get_weather[ARGS][1,2,3]"#,
            r#"[TOOL_CALLS]get_weather[ARGS]"text""#,
            // Trailing content after a complete call.
            r#"[TOOL_CALLS]get_weather[ARGS]{}oops"#,
            r#"[TOOL_CALLS]get_weather[ARGS]{} trailing"#,
            // Empty or invalid names.
            r#"[TOOL_CALLS][ARGS]{}"#,
            r#"[TOOL_CALLS]   [ARGS]{}"#,
            // Marker alone / no call body.
            "[TOOL_CALLS]",
            "[TOOL_CALLS]  ",
            // Unterminated string escape / malformed json.
            r#"[TOOL_CALLS]f[ARGS]{"s":"unterminated}"#,
            // Truncated UTF-8-ish payload boundary (still valid UTF-8 str).
            "[TOOL_CALLS]f[ARGS]{\"s\":\"héllo",
        ];
        for case in cases {
            let out = parse_tool_output(case);
            assert_eq!(out.content, case, "fallback must preserve input: {case:?}");
            assert!(
                out.tool_calls.is_empty(),
                "malformed input must not yield calls: {case:?}"
            );
            assert_eq!(out.reasoning, None);
        }
    }

    #[test]
    fn declared_name_length_and_schema_validation() {
        let text = r#"[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"#;

        let with_names = ToolParseOptions::default()
            .with_known_tool_names(vec!["get_weather".into(), "add".into()]);
        let out = parse_tool_output_with_options(text, &with_names);
        assert_eq!(out.tool_calls.len(), 1);

        let unknown = ToolParseOptions::default().with_known_tool_names(vec!["add".into()]);
        let out = parse_tool_output_with_options(text, &unknown);
        assert_eq!(out.content, text);
        assert!(out.tool_calls.is_empty());

        let mut short_name = ToolParseOptions::default();
        short_name.max_tool_name_length = 4;
        let out = parse_tool_output_with_options(text, &short_name);
        assert_eq!(out.content, text);
        assert!(out.tool_calls.is_empty());

        let validated = ToolParseOptions::default().with_argument_validator(require_field_x);
        let ok = parse_tool_output_with_options(r#"[TOOL_CALLS]checked[ARGS]{"x": 1}"#, &validated);
        assert_eq!(ok.tool_calls.len(), 1);
        let rejected =
            parse_tool_output_with_options(r#"[TOOL_CALLS]checked[ARGS]{"y": 1}"#, &validated);
        assert_eq!(rejected.content, r#"[TOOL_CALLS]checked[ARGS]{"y": 1}"#);
        assert!(rejected.tool_calls.is_empty());
    }

    #[test]
    fn tool_names_from_json_extracts_both_forms() {
        let jsons = vec![
            r#"{"type":"function","function":{"name":"get_weather"}}"#.to_string(),
            r#"{"name":"add"}"#.to_string(),
            r#"{"function":"not-an-object","name":"fallback_top"}"#.to_string(),
            r#"not json"#.to_string(),
            r#"{"function":{"parameters":{}}}"#.to_string(),
        ];
        assert_eq!(
            tool_names_from_json(&jsons),
            vec![
                "get_weather".to_string(),
                "add".to_string(),
                "fallback_top".to_string()
            ]
        );
    }

    #[test]
    fn control_markers_in_prose_are_preserved() {
        // No [TOOL_CALLS] trigger: [ARGS]/[CALL_ID] are ordinary prose.
        for text in [
            "Use [ARGS] and [CALL_ID]x when invoking tools.",
            "A bare [TOOL prefix and [CALL_ID] without a call marker.",
            "The marker [TOOL_CALLS] is documented in the prompt.",
            "Trailing partial marker [TOOL_",
            "Trailing partial args marker [AR",
            "Trailing partial call id marker [CALL_",
        ] {
            let out = parse_tool_output(text);
            assert_eq!(out.content, text);
            assert!(out.tool_calls.is_empty());
        }

        // Prose containing [ARGS] before a real call is preserved in content.
        let text = r#"Note [ARGS] in prose, then call [TOOL_CALLS]f[ARGS]{"x":1}"#;
        let out = parse_tool_output_with_options(text, &opts(0));
        assert_eq!(out.content, "Note [ARGS] in prose, then call ");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "f");
    }

    #[test]
    fn streaming_split_at_every_byte_boundary_valid_and_malformed() {
        let opts = opts(3);
        let valid_text = concat!(
            "Checking: ",
            r#"[TOOL_CALLS]get_weather[CALL_ID]id1[ARGS]{"city": "Paris", "meta": {"k": [1, 2, {"s": "a}b\"c"}]}}"#,
            "\n",
            r#"[TOOL_CALLS]add[ARGS]{"x": 1, "y": 2}"#,
            r#"[TOOL_CALLS]done[ARGS]{}[CALL_ID]tail_id"#,
        );
        let baseline = parse_tool_output_with_options(valid_text, &opts);
        assert_eq!(baseline.content, "Checking: ");
        assert_eq!(baseline.tool_calls.len(), 3);

        // Every single split point (valid_text is ASCII, so every byte boundary).
        for split in 0..=valid_text.len() {
            let mut parser = ToolCallStreamParser::with_options(opts.clone());
            let mut streamed = String::new();
            streamed.push_str(&parser.push(&valid_text[..split]));
            streamed.push_str(&parser.push(&valid_text[split..]));
            let fin = parser.finish();
            streamed.push_str(&fin.content);
            assert_eq!(streamed, baseline.content, "split={split}");
            assert_eq!(fin.tool_calls, baseline.tool_calls, "split={split}");
            assert_eq!(fin.reasoning, None);
        }

        // One byte at a time.
        {
            let mut parser = ToolCallStreamParser::with_options(opts.clone());
            let mut streamed = String::new();
            for i in 0..valid_text.len() {
                streamed.push_str(&parser.push(&valid_text[i..i + 1]));
            }
            let fin = parser.finish();
            streamed.push_str(&fin.content);
            assert_eq!(streamed, baseline.content);
            assert_eq!(fin.tool_calls, baseline.tool_calls);
            // Finish is idempotent.
            assert_eq!(parser.finish(), ParsedToolOutput::default());
        }

        // Malformed/truncated split at every boundary: all bytes preserved, no calls.
        let bad_text = r#"Prose [TOOL_CALLS]get_weather[ARGS]{"city": "Paris""#;
        let bad_baseline = parse_tool_output_with_options(bad_text, &opts);
        assert_eq!(bad_baseline.content, bad_text);
        assert!(bad_baseline.tool_calls.is_empty());
        for split in 0..=bad_text.len() {
            let mut parser = ToolCallStreamParser::with_options(opts.clone());
            let mut streamed = parser.push(&bad_text[..split]);
            streamed.push_str(&parser.push(&bad_text[split..]));
            let fin = parser.finish();
            streamed.push_str(&fin.content);
            assert_eq!(streamed, bad_text, "malformed split={split}");
            assert!(fin.tool_calls.is_empty(), "malformed split={split}");
        }

        // No-call text with markers/partials split at every boundary.
        let prose = "Markers [ARGS] [CALL_ID] and partial [TOOL_ plus [TOOL";
        let prose_baseline = parse_tool_output_with_options(prose, &opts);
        assert_eq!(prose_baseline.content, prose);
        for split in 0..=prose.len() {
            let mut parser = ToolCallStreamParser::with_options(opts.clone());
            let mut streamed = parser.push(&prose[..split]);
            streamed.push_str(&parser.push(&prose[split..]));
            let fin = parser.finish();
            streamed.push_str(&fin.content);
            assert_eq!(streamed, prose, "prose split={split}");
            assert!(fin.tool_calls.is_empty(), "prose split={split}");
        }
    }

    #[test]
    fn streaming_holds_back_partial_markers_and_preserves_unicode() {
        let opts = opts(0);

        // Explicitly exercise held partial markers across chunks.
        let mut parser = ToolCallStreamParser::with_options(opts.clone());
        assert_eq!(parser.push("Hello ["), "Hello ");
        assert_eq!(parser.push("TOOL_"), "");
        assert_eq!(parser.push("CALLS"), "");
        assert_eq!(parser.push("]get_weather[AR"), "");
        assert_eq!(parser.push("GS]{}"), "");
        let fin = parser.finish();
        assert_eq!(fin.tool_calls.len(), 1);
        assert_eq!(fin.tool_calls[0].name, "get_weather");
        assert_eq!(fin.tool_calls[0].arguments, "{}");
        assert_eq!(fin.content, "");

        // A partial marker that turns out not to be a marker is flushed.
        let mut parser = ToolCallStreamParser::new();
        let mut out = parser.push("Hello [TOOL_");
        assert_eq!(out, "Hello ");
        out.push_str(&parser.push("nope"));
        assert_eq!(out, "Hello [TOOL_nope");
        let fin = parser.finish();
        assert_eq!(fin.content, "");
        assert!(fin.tool_calls.is_empty());

        // Unicode prose split on char boundaries (and then by codepoint).
        let text = "Préfixe ☃ [TOOL_CALLS]f[CALL_ID]é[ARGS]{\"s\":\"日本語\"}";
        let baseline = parse_tool_output_with_options(text, &opts);
        assert_eq!(baseline.content, "Préfixe ☃ ");
        let mut parser = ToolCallStreamParser::with_options(opts);
        let mut out = String::new();
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            out.push_str(&parser.push(ch.encode_utf8(&mut buf)));
        }
        let fin = parser.finish();
        out.push_str(&fin.content);
        assert_eq!(out, baseline.content);
        assert_eq!(fin.tool_calls, baseline.tool_calls);
        assert_eq!(fin.tool_calls[0].id, "é");
        assert_eq!(fin.tool_calls[0].arguments, r#"{"s":"日本語"}"#);
    }

    #[test]
    fn streaming_all_marker_variants_and_options_apply_on_finish() {
        let options = ToolParseOptions::default()
            .with_known_tool_names(vec!["allowed".into()])
            .with_local_call_id_start(12);
        let mut parser = ToolCallStreamParser::with_options(options);
        let mut content = parser.push("Hi ");
        content.push_str(&parser.push("[TOOL_CALLS]allowed[ARGS]{\"n\": 1}"));
        let fin = parser.finish();
        assert_eq!(content, "Hi ");
        assert_eq!(fin.content, "");
        assert_eq!(fin.tool_calls.len(), 1);
        assert_eq!(fin.tool_calls[0].id, "call_12");
        assert_eq!(fin.tool_calls[0].arguments, r#"{"n":1}"#);
    }
}
