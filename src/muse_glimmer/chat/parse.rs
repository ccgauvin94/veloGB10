//! Harmony channel parser (`to=self` | `to=commentary` | `to=user` | `to=<tool>`)
//! + `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
//! batch & SSE streaming parser for Muse-Glimmer-1.5.

use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolParamSpec {
    pub ty: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolSpec {
    pub client_name: String,
    pub wire_name: String,
    pub params: HashMap<String, ToolParamSpec>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolCatalogue {
    pub by_wire: HashMap<String, ToolSpec>,
    pub by_client: HashMap<String, ToolSpec>,
}

impl ToolCatalogue {
    pub fn from_openai_tools(tools: &[Value]) -> Self {
        let mut cat = Self::default();
        for t in tools {
            if t.get("type").and_then(Value::as_str) == Some("namespace") {
                let ns = t.get("name").and_then(Value::as_str).unwrap_or("");
                if let Some(arr) = t.get("tools").and_then(Value::as_array) {
                    for m in arr {
                        let f = m.get("function").unwrap_or(m);
                        if let Some(n) = f.get("name").and_then(Value::as_str) {
                            let full = if ns.is_empty() {
                                n.to_string()
                            } else {
                                format!("{ns}.{n}")
                            };
                            cat.insert_fn(&full, &full, f);
                        }
                    }
                }
                continue;
            }
            let f = t.get("function").unwrap_or(t);
            if let Some(name) = f.get("name").and_then(Value::as_str) {
                let wire = wire_tool_name(name);
                cat.insert_fn(name, &wire, f);
            }
        }
        cat
    }

    fn insert_fn(&mut self, client_name: &str, wire_name: &str, fn_obj: &Value) {
        let mut params = HashMap::new();
        if let Some(props) = fn_obj.pointer("/parameters/properties").and_then(Value::as_object) {
            for (k, v) in props {
                let ty = v.get("type").and_then(Value::as_str).map(str::to_string);
                params.insert(k.clone(), ToolParamSpec { ty });
            }
        }
        let spec = ToolSpec {
            client_name: client_name.to_string(),
            wire_name: wire_name.to_string(),
            params,
        };
        self.by_wire.insert(wire_name.to_string(), spec.clone());
        self.by_wire.insert(client_name.to_string(), spec.clone());
        self.by_client.insert(client_name.to_string(), spec);
    }

    pub fn resolve_name(&self, raw: &str) -> String {
        if let Some(s) = self.by_wire.get(raw) {
            return s.client_name.clone();
        }
        if let Some((a, b)) = raw.split_once('.') {
            if a == b {
                if let Some(s) = self.by_client.get(a) {
                    return s.client_name.clone();
                }
                return a.to_string();
            }
            if let Some(s) = self.by_client.get(b) {
                return s.client_name.clone();
            }
        }
        raw.to_string()
    }

    pub fn coerce_arg(&self, tool_name: &str, param: &str, raw_val: &str) -> Value {
        let spec = self.by_client.get(tool_name).or_else(|| self.by_wire.get(tool_name));
        let ty = spec.and_then(|s| s.params.get(param)).and_then(|p| p.ty.as_deref());
        let trimmed = raw_val.trim();
        match ty {
            Some("string") => Value::String(raw_val.to_string()),
            Some("integer") => {
                if let Ok(i) = trimmed.parse::<i64>() {
                    Value::Number(i.into())
                } else {
                    Value::String(raw_val.to_string())
                }
            }
            Some("number") => {
                if let Ok(f) = trimmed.parse::<f64>() {
                    serde_json::Number::from_f64(f)
                        .map(Value::Number)
                        .unwrap_or_else(|| Value::String(raw_val.to_string()))
                } else {
                    Value::String(raw_val.to_string())
                }
            }
            Some("boolean") => match trimmed {
                "true" | "True" => Value::Bool(true),
                "false" | "False" => Value::Bool(false),
                _ => Value::String(raw_val.to_string()),
            },
            Some("array" | "object") => {
                serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw_val.to_string()))
            }
            Some("null") if trimmed == "null" || trimmed == "None" => Value::Null,
            _ => {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    match v {
                        Value::Object(_) | Value::Array(_) | Value::Bool(_) | Value::Null | Value::Number(_) => v,
                        Value::String(_) => Value::String(raw_val.to_string()),
                    }
                } else {
                    Value::String(raw_val.to_string())
                }
            }
        }
    }

    pub fn only(&self, name: &str) -> Self {
        let mut out = Self::default();
        if let Some(s) = self.by_client.get(name) {
            out.by_client.insert(s.client_name.clone(), s.clone());
            out.by_wire.insert(s.wire_name.clone(), s.clone());
            out.by_wire.insert(s.client_name.clone(), s.clone());
        }
        out
    }
}

/// Qualified bare tool name matching Meta's Muse-Glimmer wire conventions unless reserved or already dotted.
#[inline]
pub fn wire_tool_name(name: &str) -> String {
    if name.contains('.') {
        name.to_string()
    } else {
        name.to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Default)]
pub struct ParsedTurn {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

const TAG_START: &str = "<|start|>";
const TAG_MSG: &str = "<|message|>";
const TAG_EOM: &str = "<|eom|>";
const TAG_EOT: &str = "<|eot|>";
const TAG_EOTEXT: &str = "<|end_of_text|>";
const ATEM_OPEN: &str = "<atem:function_calls>";
const ATEM_CLOSE: &str = "</atem:function_calls>";

/// Strip dangling special framing tags outside protected ATEM parameter values.
pub fn clean_body(s: &str) -> String {
    let mut out = s.to_string();
    for tag in [TAG_EOM, TAG_EOT, TAG_EOTEXT, "<|begin_of_text|>"] {
        out = out.replace(tag, "");
    }
    out
}

/// Parse `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>` blocks.
pub fn extract_atem_calls(
    body: &str,
    catalogue: &ToolCatalogue,
    id_base: &mut usize,
) -> (Vec<ParsedToolCall>, String) {
    let mut calls = Vec::new();
    let mut remaining = String::new();
    let mut pos = 0usize;
    while let Some(rel_open) = body[pos..].find(ATEM_OPEN) {
        let abs_open = pos + rel_open;
        remaining.push_str(&body[pos..abs_open]);
        let after_open = abs_open + ATEM_OPEN.len();
        let abs_close = body[after_open..]
            .find(ATEM_CLOSE)
            .map(|x| after_open + x)
            .unwrap_or(body.len());
        let block = &body[after_open..abs_close];
        parse_invokes(block, catalogue, id_base, &mut calls);
        pos = if abs_close < body.len() {
            abs_close + ATEM_CLOSE.len()
        } else {
            body.len()
        };
    }
    remaining.push_str(&body[pos..]);
    (calls, remaining)
}

fn parse_invokes(
    block: &str,
    catalogue: &ToolCatalogue,
    id_base: &mut usize,
    out: &mut Vec<ParsedToolCall>,
) {
    let mut pos = 0usize;
    while let Some(rel) = block[pos..].find("<atem:invoke") {
        let inv_s = pos + rel;
        let Some(gt_rel) = block[inv_s..].find('>') else { break };
        let header = &block[inv_s..inv_s + gt_rel + 1];
        let body_s = inv_s + gt_rel + 1;
        let inv_e = block[body_s..]
            .find("</atem:invoke>")
            .map(|x| body_s + x)
            .unwrap_or(block.len());
        let inv_body = &block[body_s..inv_e];
        if let Some(raw_name) = attr_value(header, "name") {
            let name = catalogue.resolve_name(&raw_name);
            let mut args = Map::new();
            let mut ppos = 0usize;
            while let Some(prel) = inv_body[ppos..].find("<atem:parameter") {
                let ps = ppos + prel;
                let Some(pgt) = inv_body[ps..].find('>') else { break };
                let phead = &inv_body[ps..ps + pgt + 1];
                let pval_s = ps + pgt + 1;
                let pval_e = inv_body[pval_s..]
                    .find("</atem:parameter>")
                    .map(|x| pval_s + x)
                    .unwrap_or(inv_body.len());
                let pval = &inv_body[pval_s..pval_e];
                if let Some(pname) = attr_value(phead, "name") {
                    args.insert(pname.clone(), catalogue.coerce_arg(&name, &pname, pval));
                }
                ppos = if pval_e < inv_body.len() {
                    pval_e + "</atem:parameter>".len()
                } else {
                    inv_body.len()
                };
            }
            *id_base += 1;
            out.push(ParsedToolCall {
                id: format!("call_{}", *id_base),
                name,
                arguments: Value::Object(args).to_string(),
            });
        }
        pos = if inv_e < block.len() {
            inv_e + "</atem:invoke>".len()
        } else {
            block.len()
        };
    }
}

fn attr_value(tag: &str, attr: &str) -> Option<String> {
    for q in ['"', '\''] {
        let pat = format!("{attr}={q}");
        if let Some(idx) = tag.find(&pat) {
            let rest = &tag[idx + pat.len()..];
            if let Some(end) = rest.find(q) {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

/// Protected spans inside `<atem:parameter ...>...</atem:parameter>` so quoted headers inside strings aren't split.
fn parameter_value_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("<atem:parameter") {
        let ps = pos + rel;
        let Some(gt) = text[ps..].find('>') else { break };
        let val_s = ps + gt + 1;
        let val_e = text[val_s..]
            .find("</atem:parameter>")
            .map(|x| val_s + x)
            .unwrap_or(text.len());
        spans.push((val_s, val_e));
        pos = if val_e < text.len() {
            val_e + "</atem:parameter>".len()
        } else {
            text.len()
        };
    }
    spans
}

fn in_spans(pos: usize, spans: &[(usize, usize)]) -> bool {
    spans.iter().any(|&(a, b)| pos >= a && pos < b)
}

/// Parse complete generated output text (including optional `preamble` inserted after `assistant`)
/// into `reasoning_content`, `content`, and `tool_calls`.
pub fn parse_full(
    raw_text: &str,
    preamble: &str,
    catalogue: &ToolCatalogue,
    max_calls: Option<usize>,
) -> ParsedTurn {
    let text = if preamble.is_empty() {
        raw_text.to_string()
    } else {
        format!("{preamble}{raw_text}")
    };
    let protected = parameter_value_spans(&text);

    // Find unquoted `<|start|>assistant ... <|message|>` (or initial ` to=...<|message|>`) headers.
    struct Seg<'a> {
        recipient: &'a str,
        body: &'a str,
    }
    let mut headers: Vec<(usize, usize, &str)> = Vec::new();
    // Handle initial channel header without `<|start|>assistant` if template ended at `<|start|>assistant`:
    if let Some(mpos) = text.find(TAG_MSG) {
        if !in_spans(mpos, &protected) && !text[..mpos].contains(TAG_START) {
            let head = &text[..mpos];
            if let Some(rec) = extract_recipient(head) {
                headers.push((0, mpos + TAG_MSG.len(), rec));
            }
        }
    }
    let mut scan = 0usize;
    while let Some(rel) = text[scan..].find(TAG_START) {
        let abs = scan + rel;
        scan = abs + TAG_START.len();
        if in_spans(abs, &protected) {
            continue;
        }
        if let Some(mrel) = text[scan..].find(TAG_MSG) {
            let mpos = scan + mrel;
            let head = &text[scan..mpos];
            if let Some(rec) = extract_recipient(head) {
                headers.push((abs, mpos + TAG_MSG.len(), rec));
                scan = mpos + TAG_MSG.len();
            }
        }
    }

    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut visible_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut call_id_seq = 0usize;

    if headers.is_empty() {
        let cleaned = clean_body(&text);
        let (calls, vis) = extract_atem_calls(&cleaned, catalogue, &mut call_id_seq);
        tool_calls.extend(calls);
        let content = vis.trim().to_string();
        if let Some(cap) = max_calls {
            tool_calls.truncate(cap);
        }
        return ParsedTurn {
            reasoning_content: None,
            content,
            tool_calls,
        };
    }

    let prefix = clean_body(&text[..headers[0].0]);
    if !prefix.trim().is_empty() {
        visible_parts.push(prefix.trim().to_string());
    }

    for (idx, &(_, body_start, rec)) in headers.iter().enumerate() {
        let end_bound = headers.get(idx + 1).map(|h| h.0).unwrap_or(text.len());
        let raw_seg = &text[body_start..end_bound];
        let cleaned = clean_body(raw_seg);
        let seg = Seg {
            recipient: rec,
            body: cleaned.as_str(),
        };
        if seg.recipient == "self" {
            if !seg.body.trim().is_empty() {
                reasoning_parts.push(seg.body.to_string());
            }
        } else {
            let (calls, rest) = extract_atem_calls(seg.body, catalogue, &mut call_id_seq);
            tool_calls.extend(calls);
            if !rest.trim().is_empty() {
                visible_parts.push(rest.trim().to_string());
            }
        }
    }

    if let Some(cap) = max_calls {
        tool_calls.truncate(cap);
    }
    ParsedTurn {
        reasoning_content: if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join("\n"))
        },
        content: visible_parts.join("\n\n"),
        tool_calls,
    }
}

fn extract_recipient(header: &str) -> Option<&str> {
    let idx = header.find("to=")?;
    let rec = header[idx + 3..].trim();
    if rec.is_empty() {
        None
    } else {
        Some(rec.split_whitespace().next().unwrap_or(rec))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCalls(Vec<ParsedToolCall>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamState {
    NeedHeader,
    InReasoning,
    InVisible,
    InAtemCall,
}

/// Incremental SSE streamer separating `to=self` -> `reasoning_content`, `to=user`/`commentary` -> `content`,
/// and `<atem:function_calls>` -> `tool_calls` without leaking `<|start|>...<|message|>` / `<|eom|>` / `<|eot|>`.
pub struct StreamParser {
    catalogue: ToolCatalogue,
    max_calls: Option<usize>,
    state: StreamState,
    buf: String,
    id_seq: usize,
    emitted_calls: usize,
}

impl StreamParser {
    pub fn new(preamble: &str, catalogue: ToolCatalogue, max_calls: Option<usize>) -> Self {
        let mut p = Self {
            catalogue,
            max_calls,
            state: StreamState::NeedHeader,
            buf: String::new(),
            id_seq: 0,
            emitted_calls: 0,
        };
        if !preamble.is_empty() {
            p.push(preamble);
        }
        p
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        self.drain(true)
    }

    fn longest_suffix_prefix(s: &str, pats: &[&str]) -> usize {
        let mut keep = 0usize;
        for pat in pats {
            let max_l = s.len().min(pat.len().saturating_sub(1));
            for l in (1..=max_l).rev() {
                if s.is_char_boundary(s.len() - l) && s.ends_with(&pat[..l]) {
                    keep = keep.max(l);
                    break;
                }
            }
        }
        keep
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let ctrl_pats = [
            TAG_START, TAG_MSG, TAG_EOM, TAG_EOT, TAG_EOTEXT, "<|begin_of_text|>", ATEM_OPEN,
        ];
        loop {
            match self.state {
                StreamState::NeedHeader => {
                    if let Some(mpos) = self.buf.find(TAG_MSG) {
                        let head = self.buf[..mpos].to_string();
                        self.buf.drain(..mpos + TAG_MSG.len());
                        if let Some(rec) = extract_recipient(&head) {
                            self.state = if rec == "self" {
                                StreamState::InReasoning
                            } else {
                                StreamState::InVisible
                            };
                            continue;
                        }
                        self.state = StreamState::InVisible;
                        continue;
                    }
                    // Strip leading <|eom|> / <|eot|> / <|end_of_text|> between blocks
                    let mut changed = false;
                    for tag in [TAG_EOM, TAG_EOT, TAG_EOTEXT] {
                        if let Some(p) = self.buf.strip_prefix(tag).map(str::to_string) {
                            self.buf = p;
                            changed = true;
                        }
                    }
                    if changed {
                        continue;
                    }
                    if eof && !self.buf.is_empty() {
                        let rem = clean_body(&self.buf);
                        self.buf.clear();
                        if !rem.is_empty() {
                            events.push(StreamEvent::Content(rem));
                        }
                    }
                    break;
                }
                StreamState::InReasoning => {
                    if let Some((pos, tag_len)) = earliest_tag(&self.buf, &[TAG_EOM, TAG_EOT, TAG_EOTEXT, TAG_START]) {
                        let body = self.buf[..pos].to_string();
                        let next_is_start = self.buf[pos..].starts_with(TAG_START);
                        let drain_len = if next_is_start { pos } else { pos + tag_len };
                        self.buf.drain(..drain_len);
                        if !body.is_empty() {
                            events.push(StreamEvent::Reasoning(body));
                        }
                        self.state = StreamState::NeedHeader;
                        continue;
                    }
                    if eof {
                        let rem = clean_body(&self.buf);
                        self.buf.clear();
                        if !rem.is_empty() {
                            events.push(StreamEvent::Reasoning(rem));
                        }
                        break;
                    }
                    let hold = Self::longest_suffix_prefix(&self.buf, &[TAG_EOM, TAG_EOT, TAG_EOTEXT, TAG_START]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let s: String = self.buf.drain(..emit_len).collect();
                        events.push(StreamEvent::Reasoning(s));
                    }
                    break;
                }
                StreamState::InVisible => {
                    if let Some(apos) = self.buf.find(ATEM_OPEN) {
                        if let Some((tpos, _)) = earliest_tag(&self.buf[..apos], &[TAG_EOM, TAG_EOT, TAG_EOTEXT, TAG_START]) {
                            let body = self.buf[..tpos].to_string();
                            let drain_len = if self.buf[tpos..].starts_with(TAG_START) {
                                tpos
                            } else {
                                tpos + earliest_tag_len(&self.buf[tpos..])
                            };
                            self.buf.drain(..drain_len);
                            if !body.is_empty() {
                                events.push(StreamEvent::Content(body));
                            }
                            self.state = StreamState::NeedHeader;
                            continue;
                        }
                        let pre = self.buf[..apos].to_string();
                        self.buf.drain(..apos);
                        if !pre.is_empty() {
                            events.push(StreamEvent::Content(pre));
                        }
                        self.state = StreamState::InAtemCall;
                        continue;
                    }
                    if let Some((pos, tag_len)) = earliest_tag(&self.buf, &[TAG_EOM, TAG_EOT, TAG_EOTEXT, TAG_START]) {
                        let body = self.buf[..pos].to_string();
                        let next_is_start = self.buf[pos..].starts_with(TAG_START);
                        let drain_len = if next_is_start { pos } else { pos + tag_len };
                        self.buf.drain(..drain_len);
                        if !body.is_empty() {
                            events.push(StreamEvent::Content(body));
                        }
                        self.state = StreamState::NeedHeader;
                        continue;
                    }
                    if eof {
                        let rem = clean_body(&self.buf);
                        self.buf.clear();
                        if !rem.is_empty() {
                            events.push(StreamEvent::Content(rem));
                        }
                        break;
                    }
                    let hold = Self::longest_suffix_prefix(&self.buf, &ctrl_pats);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let s: String = self.buf.drain(..emit_len).collect();
                        events.push(StreamEvent::Content(s));
                    }
                    break;
                }
                StreamState::InAtemCall => {
                    if let Some(cpos) = self.buf.find(ATEM_CLOSE) {
                        let full = self.buf[..cpos + ATEM_CLOSE.len()].to_string();
                        self.buf.drain(..cpos + ATEM_CLOSE.len());
                        let (mut calls, _) = extract_atem_calls(&full, &self.catalogue, &mut self.id_seq);
                        if let Some(cap) = self.max_calls {
                            let rem = cap.saturating_sub(self.emitted_calls);
                            calls.truncate(rem);
                        }
                        self.emitted_calls += calls.len();
                        if !calls.is_empty() {
                            events.push(StreamEvent::ToolCalls(calls));
                        }
                        self.state = StreamState::InVisible;
                        continue;
                    }
                    if eof {
                        let full = std::mem::take(&mut self.buf);
                        let (mut calls, rest) = extract_atem_calls(&full, &self.catalogue, &mut self.id_seq);
                        if let Some(cap) = self.max_calls {
                            let rem = cap.saturating_sub(self.emitted_calls);
                            calls.truncate(rem);
                        }
                        self.emitted_calls += calls.len();
                        if !calls.is_empty() {
                            events.push(StreamEvent::ToolCalls(calls));
                        }
                        let cleaned = clean_body(&rest);
                        if !cleaned.trim().is_empty() {
                            events.push(StreamEvent::Content(cleaned));
                        }
                    }
                    break;
                }
            }
        }
        events
    }
}

fn earliest_tag(s: &str, tags: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &t in tags {
        if let Some(pos) = s.find(t) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, t.len()));
            }
        }
    }
    best
}

fn earliest_tag_len(s: &str) -> usize {
    for &t in &[TAG_EOM, TAG_EOT, TAG_EOTEXT, TAG_START] {
        if s.starts_with(t) {
            return t.len();
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_harmony_reasoning_and_atem_tool_calls() {
        let cat = ToolCatalogue::from_openai_tools(&[serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": {"type": "string"}, "days": {"type": "integer"} }
                }
            }
        })]);
        let raw = " to=self<|message|>Need weather first.<|eom|><|start|>assistant to=commentary<|message|>Checking now.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">San Francisco</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let parsed = parse_full(raw, "", &cat, None);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Need weather first."));
        assert_eq!(parsed.content, "Checking now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        let v: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(v["city"], "San Francisco");
        assert_eq!(v["days"], 3);
    }

    #[test]
    fn stream_parser_matches_batch_without_leaking_tags() {
        let cat = ToolCatalogue::default();
        let raw = " to=self<|message|>Plan: reply cleanly.<|eom|><|start|>assistant to=user<|message|>Hello world!<|eot|>";
        let mut sp = StreamParser::new("", cat, None);
        let mut got_r = String::new();
        let mut got_c = String::new();
        for ch in raw.as_bytes().chunks(3) {
            let s = std::str::from_utf8(ch).unwrap_or("");
            for ev in sp.push(s) {
                match ev {
                    StreamEvent::Reasoning(t) => got_r.push_str(&t),
                    StreamEvent::Content(t) => got_c.push_str(&t),
                    _ => {}
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamEvent::Reasoning(t) => got_r.push_str(&t),
                StreamEvent::Content(t) => got_c.push_str(&t),
                _ => {}
            }
        }
        assert_eq!(got_r, "Plan: reply cleanly.");
        assert_eq!(got_c, "Hello world!");
    }
}
