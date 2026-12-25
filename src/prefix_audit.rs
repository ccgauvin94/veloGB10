//! Prefix-cache canonicalization and byte/token divergence auditor (`--prefix-audit`).
//!
//! Two responsibilities:
//! 1. **Deterministic JSON & tool canonicalization:** shared recursive key-sorting helpers used
//!    unconditionally by `elastic_pool::extract_prefix_hash`, `glm53::chat`, and `kimi31::chat`,
//!    and across all chat renderers when `--prefix-audit canon` is enabled (preventing unordered
//!    client maps or permuted tool lists from invalidating the KV cache at token 0).
//! 2. **Prefix-divergence auditor (`--prefix-audit warn|canon`):** bounded off-hot-path ring of
//!    recent rendered prompts. When a long prompt (`>= 2048` tokens by default) lands with near-zero
//!    prefix reuse (`< 5%` cached) despite sharing an anchor/tool signature with a recent request,
//!    reports the exact first differing byte and token offset, classifies the root cause, logs a
//!    concise warning, and increments `velogb10_prefix_break_total{reason="..."}`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use serde_json::{Map, Value};

/// Operating mode selected by `--prefix-audit off|warn|canon`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Disabled (default): zero locks, zero allocations, byte-identical chat rendering.
    Off,
    /// Observe near-miss zero-reuse long prompts and emit byte/token divergence diagnostics.
    Warn,
    /// `Warn` plus deterministic sorting of tool lists and nested JSON object keys in chat renderers.
    Canon,
}

impl Mode {
    /// Read the active mode from the CLI option registry.
    pub fn from_opt() -> Self {
        match crate::opts::choice(crate::opt!("prefix-audit")).as_str() {
            "warn" => Self::Warn,
            "canon" => Self::Canon,
            _ => Self::Off,
        }
    }

    #[inline]
    pub fn audit_enabled() -> bool {
        !matches!(Self::from_opt(), Self::Off)
    }

    #[inline]
    pub fn canon_enabled() -> bool {
        matches!(Self::from_opt(), Self::Canon)
    }
}

/// Recursively sort every JSON object's keys in lexicographical order.
/// Arrays preserve element order; scalars are cloned verbatim.
pub fn canonicalize_json(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let sorted: BTreeMap<&String, Value> =
                m.iter().map(|(k, val)| (k, canonicalize_json(val))).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.clone(), val);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Like [`canonicalize_json`], but also strips ephemeral cache-control metadata fields
/// (`"cache_control"`) so client-side cache-breakpoint annotations do not perturb routing hashes.
pub fn canonicalize_json_strip_volatile(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let sorted: BTreeMap<&String, Value> = m
                .iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, val)| (k, canonicalize_json_strip_volatile(val)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.clone(), val);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonicalize_json_strip_volatile).collect()),
        other => other.clone(),
    }
}

/// Deterministic sort key for an OpenAI tool definition (`function.name`, else `name`, else JSON).
pub fn tool_sort_key(tool: &Value) -> String {
    if let Some(n) = tool
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
    {
        return n.to_string();
    }
    if let Some(n) = tool.get("name").and_then(Value::as_str) {
        return n.to_string();
    }
    serde_json::to_string(&canonicalize_json(tool)).unwrap_or_default()
}

/// Recursively sort JSON keys inside each tool definition and sort the tool list stably by name.
pub fn canonicalize_tools(tools: &[Value]) -> Vec<Value> {
    let mut keyed: Vec<(String, Value)> = tools
        .iter()
        .map(|t| {
            let canon = canonicalize_json(t);
            let key = tool_sort_key(&canon);
            (key, canon)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, v)| v).collect()
}

/// Canonicalize a JSON string if it parses as a JSON object; leave non-object / invalid strings as-is.
pub fn canonicalize_json_object_str(raw: &str) -> String {
    match serde_json::from_str::<Value>(raw) {
        Ok(v @ Value::Object(_)) => {
            serde_json::to_string(&canonicalize_json(&v)).unwrap_or_else(|_| raw.to_string())
        }
        _ => raw.to_string(),
    }
}

/// Extract canonical text/content bytes from an OpenAI message `content` JSON value so that
/// `"hello"` and `[{"type":"text","text":"hello","cache_control":{"type":"ephemeral"}}]` hash
/// identically.
pub fn normalize_content_for_hash(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(obj) = part.as_object() {
                    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    if (kind == "text" || kind == "input_text")
                        && obj.get("text").and_then(Value::as_str).is_some()
                    {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                            continue;
                        }
                    }
                }
                let canon = canonicalize_json_strip_volatile(part);
                if let Ok(s) = serde_json::to_string(&canon) {
                    out.push_str(&s);
                }
            }
            out
        }
        other => serde_json::to_string(&canonicalize_json_strip_volatile(other)).unwrap_or_default(),
    }
}

/// FNV-1a 64-bit hash helper.
#[inline]
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Classified root cause of a near-miss prefix-cache break.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakReason {
    ToolChoiceNoneDrop = 0,
    ToolOrder = 1,
    JsonKeyOrder = 2,
    ReasoningToggleFlip = 3,
    VolatilePrefix = 4,
    HistoryShift = 5,
    PrefixMutated = 6,
}

pub const BREAK_REASON_LABELS: [&str; 7] = [
    "tool_choice_none_drop",
    "tool_order",
    "json_key_order",
    "reasoning_toggle_flip",
    "volatile_prefix",
    "history_shift",
    "prefix_mutated",
];

impl BreakReason {
    #[inline]
    pub fn as_str(self) -> &'static str {
        BREAK_REASON_LABELS[self as usize]
    }
}

static BREAK_COUNTS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Render `velogb10_prefix_break_total{reason="..."}` Prometheus counters.
pub fn render_metrics(o: &mut String) {
    o.push_str("# HELP velogb10_prefix_break_total Prefix-cache near-miss divergence events classified by --prefix-audit (warn|canon).\n# TYPE velogb10_prefix_break_total counter\n");
    for (i, label) in BREAK_REASON_LABELS.iter().enumerate() {
        o.push_str(&format!(
            "velogb10_prefix_break_total{{reason=\"{label}\"}} {}\n",
            BREAK_COUNTS[i].load(Ordering::Relaxed)
        ));
    }
}

const AUDIT_RING_CAP: usize = 32;
const AUDIT_HEAD_BYTES: usize = 65_536;
const AUDIT_HEAD_TOKENS: usize = 8_192;
const DEFAULT_MIN_PROMPT_TOKENS: usize = 2_048;

/// Lightweight snapshot of a rendered prompt captured only when `--prefix-audit` is `warn|canon`.
#[derive(Debug, Clone)]
pub struct AuditSnap {
    pub anchor_hash: u64,
    pub first_msg_role: String,
    pub prompt_head: String,
    pub prompt_tokens: Vec<u32>,
    pub prompt_len: usize,
    pub tool_names: Vec<String>,
    pub raw_tools_hash: u64,
    pub canon_tools_hash: u64,
    pub has_tools_rendered: bool,
    pub tool_choice_none: bool,
    pub thinking_on: bool,
}

impl AuditSnap {
    /// Build an audit snapshot from a rendered chat prompt and request metadata.
    pub fn build(
        prompt: &str,
        tokens: &[u32],
        first_msg_role: &str,
        first_msg_text: &str,
        raw_tools: Option<&[Value]>,
        tools_rendered: bool,
        tool_choice_none: bool,
        thinking_on: bool,
    ) -> Self {
        let (tool_names, raw_tools_hash, canon_tools_hash) = match raw_tools {
            Some(ts) if !ts.is_empty() => {
                let names: Vec<String> = ts.iter().map(tool_sort_key).collect();
                let raw_s = serde_json::to_string(ts).unwrap_or_default();
                let canon_ts = canonicalize_tools(ts);
                let canon_s = serde_json::to_string(&canon_ts).unwrap_or_default();
                (names, fnv1a_bytes(raw_s.as_bytes()), fnv1a_bytes(canon_s.as_bytes()))
            }
            _ => (Vec::new(), 0, 0),
        };
        // Anchor hash mirrors the conversation identity (first message role + stable head),
        // deliberately excluding volatile tokens/tool order so near-misses still match their predecessor.
        let head_cap = first_msg_text.len().min(256);
        let mut anchor_buf = Vec::with_capacity(first_msg_role.len() + 1 + head_cap);
        anchor_buf.extend_from_slice(first_msg_role.as_bytes());
        anchor_buf.push(b':');
        anchor_buf.extend_from_slice(&first_msg_text.as_bytes()[..head_cap]);
        let anchor_hash = fnv1a_bytes(&anchor_buf);

        let head_end = floor_char_boundary(prompt, AUDIT_HEAD_BYTES);
        let tok_end = tokens.len().min(AUDIT_HEAD_TOKENS);
        Self {
            anchor_hash,
            first_msg_role: first_msg_role.to_string(),
            prompt_head: prompt[..head_end].to_string(),
            prompt_tokens: tokens[..tok_end].to_vec(),
            prompt_len: tokens.len(),
            tool_names,
            raw_tools_hash,
            canon_tools_hash,
            has_tools_rendered: tools_rendered,
            tool_choice_none,
            thinking_on,
        }
    }
}

#[inline]
fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut i = max_bytes;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Diagnostic result emitted when a long prompt gets a near-miss cache break.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceReport {
    pub reason: BreakReason,
    pub first_diff_byte: usize,
    pub first_diff_token: usize,
    pub prompt_len: usize,
    pub cached_tokens: usize,
    pub hint: &'static str,
}

fn first_diff_byte_idx(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return i;
        }
    }
    n
}

fn first_diff_tok_idx(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return i;
        }
    }
    n
}

fn looks_like_volatile_span(a: &str, b: &str, diff_byte: usize) -> bool {
    // Check if the bytes around `diff_byte` sit inside a timestamp (YYYY-MM-DD / HH:MM:SS) or
    // hex UUID/ID, AND the strings resynchronize within 64 bytes after the volatile span.
    let lo = floor_char_boundary(a, diff_byte.saturating_sub(24));
    let hi_a = floor_char_boundary(a, (diff_byte + 64).min(a.len()));
    let hi_b = floor_char_boundary(b, (diff_byte + 64).min(b.len()));
    let win_a = &a[lo..hi_a];
    let win_b = &b[lo..hi_b];

    let has_ts_or_id = |s: &str| {
        let bytes = s.as_bytes();
        // ISO date / time pattern: 4 digits + '-' + 2 digits, or HH:MM:SS, or 8+ hex chars with '-'
        let iso_date = bytes.windows(7).any(|w| {
            w[0..4].iter().all(u8::is_ascii_digit)
                && w[4] == b'-'
                && w[5..7].iter().all(u8::is_ascii_digit)
        });
        let clock = bytes.windows(8).any(|w| {
            w[0].is_ascii_digit()
                && w[1].is_ascii_digit()
                && w[2] == b':'
                && w[3].is_ascii_digit()
                && w[4].is_ascii_digit()
                && w[5] == b':'
                && w[6].is_ascii_digit()
                && w[7].is_ascii_digit()
        });
        let uuid_like = bytes.windows(14).any(|w| {
            w[0..8].iter().all(u8::is_ascii_hexdigit)
                && w[8] == b'-'
                && w[9..13].iter().all(u8::is_ascii_hexdigit)
                && w[13] == b'-'
        });
        iso_date || clock || uuid_like
    };

    if !(has_ts_or_id(win_a) && has_ts_or_id(win_b)) {
        return false;
    }
    // Check resynchronization: a 16-byte tail shortly after `diff_byte` in `b` appears shortly after in `a`.
    for shift in [8usize, 16, 24, 32, 40, 48] {
        let pos = diff_byte + shift;
        if pos + 16 <= b.len() {
            let needle = &b.as_bytes()[pos..pos + 16];
            let search_end = (diff_byte + 96).min(a.len());
            if diff_byte < search_end
                && a.as_bytes()[diff_byte..search_end]
                    .windows(16)
                    .any(|w| w == needle)
            {
                return true;
            }
        }
    }
    false
}

fn looks_like_history_shift(prev: &str, cur: &str, diff_byte: usize) -> bool {
    // Sliding-window trimming shifts a later chunk of `prev` earlier into `cur` around `diff_byte`.
    if diff_byte + 48 > cur.len() || diff_byte + 96 > prev.len() {
        return false;
    }
    let needle = &cur.as_bytes()[diff_byte..diff_byte + 48];
    let search_lo = (diff_byte + 32).min(prev.len());
    prev.as_bytes()[search_lo..]
        .windows(48)
        .any(|w| w == needle)
}

/// Pure classifier comparing a near-miss admission (`cur`) against a previous prompt (`prev`).
pub fn classify_divergence(
    prev: &AuditSnap,
    cur: &AuditSnap,
    cached_tokens: usize,
    min_prompt_tokens: usize,
) -> Option<DivergenceReport> {
    if cur.prompt_len < min_prompt_tokens {
        return None;
    }
    // Only flag genuine near-misses (< 5% cached).
    if cached_tokens.saturating_mul(20) >= cur.prompt_len {
        return None;
    }
    // Identical rendered prefix means the miss was cache capacity/eviction, not prompt divergence.
    if prev.prompt_head == cur.prompt_head {
        return None;
    }

    let first_diff_byte = first_diff_byte_idx(prev.prompt_head.as_bytes(), cur.prompt_head.as_bytes());
    let first_diff_token = first_diff_tok_idx(&prev.prompt_tokens, &cur.prompt_tokens);

    let (reason, hint) = if prev.has_tools_rendered && !cur.has_tools_rendered && cur.tool_choice_none {
        (
            BreakReason::ToolChoiceNoneDrop,
            "tool_choice=\"none\" stripped tool definitions at token 0; pass --keep-tools-when-tool-choice-none",
        )
    } else if !prev.tool_names.is_empty()
        && prev.tool_names.len() == cur.tool_names.len()
        && prev.tool_names != cur.tool_names
        && {
            let mut a = prev.tool_names.clone();
            let mut b = cur.tool_names.clone();
            a.sort();
            b.sort();
            a == b
        }
    {
        (
            BreakReason::ToolOrder,
            "tool definitions were reordered across turns; pass --prefix-audit canon or stabilize client tool order",
        )
    } else if prev.canon_tools_hash != 0
        && prev.canon_tools_hash == cur.canon_tools_hash
        && prev.raw_tools_hash != cur.raw_tools_hash
    {
        (
            BreakReason::JsonKeyOrder,
            "JSON object keys inside tool schemas changed order across turns; pass --prefix-audit canon",
        )
    } else if looks_like_volatile_span(&prev.prompt_head, &cur.prompt_head, first_diff_byte) {
        (
            BreakReason::VolatilePrefix,
            "volatile timestamp or UUID inside the static prefix invalidated KV reuse; move dynamic metadata after the static prefix",
        )
    } else if prev.thinking_on != cur.thinking_on && first_diff_token + 32 >= prev.prompt_tokens.len().min(cur.prompt_tokens.len()) {
        (
            BreakReason::ReasoningToggleFlip,
            "thinking/reasoning toggle flipped across turns",
        )
    } else if looks_like_history_shift(&prev.prompt_head, &cur.prompt_head, first_diff_byte) {
        (
            BreakReason::HistoryShift,
            "earlier message history shifted or trimmed (sliding window); compact in fixed-turn chunks to preserve KV prefix",
        )
    } else {
        (
            BreakReason::PrefixMutated,
            "rendered prompt diverged early despite matching conversation anchor",
        )
    };

    Some(DivergenceReport {
        reason,
        first_diff_byte,
        first_diff_token,
        prompt_len: cur.prompt_len,
        cached_tokens,
        hint,
    })
}

#[derive(Default)]
struct AuditRing {
    snaps: VecDeque<AuditSnap>,
}

impl AuditRing {
    fn find_candidate(&self, cur: &AuditSnap) -> Option<&AuditSnap> {
        // 1. Exact conversation anchor match (most recent first).
        if let Some(s) = self.snaps.iter().rev().find(|s| s.anchor_hash == cur.anchor_hash) {
            return Some(s);
        }
        // 2. Same tool catalog (catches volatile byte-0 system timestamps or history shifts).
        if cur.canon_tools_hash != 0 {
            if let Some(s) = self
                .snaps
                .iter()
                .rev()
                .find(|s| s.canon_tools_hash == cur.canon_tools_hash)
            {
                return Some(s);
            }
        }
        // 3. tool_choice="none" drop: previous prompt had tools rendered with same first_msg_role.
        if cur.tool_choice_none && !cur.has_tools_rendered {
            if let Some(s) = self
                .snaps
                .iter()
                .rev()
                .find(|s| s.has_tools_rendered && s.first_msg_role == cur.first_msg_role)
            {
                return Some(s);
            }
        }
        None
    }

    fn observe(&mut self, cur: AuditSnap, cached_tokens: usize, min_prompt_tokens: usize) -> Option<DivergenceReport> {
        let report = if cur.prompt_len >= min_prompt_tokens && cached_tokens.saturating_mul(20) < cur.prompt_len {
            self.find_candidate(&cur)
                .and_then(|prev| classify_divergence(prev, &cur, cached_tokens, min_prompt_tokens))
        } else {
            None
        };
        if self.snaps.len() >= AUDIT_RING_CAP {
            self.snaps.pop_front();
        }
        self.snaps.push_back(cur);
        report
    }
}

fn global_ring() -> &'static Mutex<AuditRing> {
    static RING: OnceLock<Mutex<AuditRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(AuditRing::default()))
}

/// Record a newly admitted prompt and emit a warning + Prometheus counter if a near-miss break
/// occurred. Completely inert unless `--prefix-audit` is `warn` or `canon`.
pub fn observe_admission(snap: Option<AuditSnap>, cached_tokens: usize) {
    let Some(cur) = snap else {
        return;
    };
    let report = {
        let Ok(mut guard) = global_ring().lock() else {
            return;
        };
        guard.observe(cur, cached_tokens, DEFAULT_MIN_PROMPT_TOKENS)
    };
    if let Some(rep) = report {
        BREAK_COUNTS[rep.reason as usize].fetch_add(1, Ordering::Relaxed);
        crate::reprintln!(
            "[prefix-audit] break={} prompt_tokens={} cached_tokens={} first_diff_byte={} first_diff_token={} hint=\"{}\"",
            rep.reason.as_str(),
            rep.prompt_len,
            rep.cached_tokens,
            rep.first_diff_byte,
            rep.first_diff_token,
            rep.hint
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonicalize_json_and_tools_stabilize_key_and_tool_order() {
        let tools_a = vec![
            json!({"type":"function","function":{"name":"zeta","parameters":{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"integer"}}}}}),
            json!({"type":"function","function":{"name":"alpha","parameters":{"properties":{"y":{"type":"boolean"},"x":{"type":"number"}},"type":"object"}}}),
        ];
        let tools_b = vec![
            json!({"function":{"parameters":{"type":"object","properties":{"x":{"type":"number"},"y":{"type":"boolean"}}},"name":"alpha"},"type":"function"}),
            json!({"function":{"name":"zeta","parameters":{"properties":{"a":{"type":"integer"},"b":{"type":"string"}},"type":"object"}},"type":"function"}),
        ];
        let ca = serde_json::to_string(&canonicalize_tools(&tools_a)).unwrap();
        let cb = serde_json::to_string(&canonicalize_tools(&tools_b)).unwrap();
        assert_eq!(ca, cb, "canonicalize_tools must neutralize both tool-list and nested JSON key order");
    }

    #[test]
    fn normalize_content_matches_plain_string_and_text_block_array() {
        let plain = json!("You are a systems engineer.");
        let blocks = json!([
            {"type": "text", "text": "You are a systems engineer.", "cache_control": {"type": "ephemeral"}}
        ]);
        assert_eq!(normalize_content_for_hash(&plain), normalize_content_for_hash(&blocks));
    }

    #[test]
    fn auditor_detects_all_major_prefix_break_classes() {
        let t_a = vec![
            json!({"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}}),
            json!({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}),
        ];
        let t_reordered = vec![t_a[1].clone(), t_a[0].clone()];
        let t_key_flipped = vec![
            json!({"type":"function","function":{"name":"read","parameters":{"properties":{"limit":{"type":"integer"},"path":{"type":"string"}},"type":"object"}}}),
            t_a[1].clone(),
        ];

        // 1. tool_choice="none" drop
        let mut ring = AuditRing::default();
        let prev = AuditSnap::build(
            "<|im_start|>system\n# Tools\nread write\nSys<|im_end|>\n<|im_start|>user\nhi",
            &[1, 2, 3, 4, 5, 6],
            "system",
            "Sys",
            Some(&t_a),
            true,
            false,
            true,
        );
        assert!(ring.observe(prev, 0, 4).is_none());
        let cur_none = AuditSnap::build(
            "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nhi",
            &[1, 9, 10, 11, 12, 13],
            "system",
            "Sys",
            Some(&t_a),
            false,
            true,
            true,
        );
        let rep = ring.observe(cur_none, 0, 4).expect("must catch tool_choice=none drop");
        assert_eq!(rep.reason, BreakReason::ToolChoiceNoneDrop);
        assert_eq!(rep.first_diff_token, 1);

        // 2. tool_order permutation
        let mut ring = AuditRing::default();
        let p = AuditSnap::build("tools:[read,write] sys", &[1, 2, 3, 4], "system", "sys", Some(&t_a), true, false, true);
        ring.observe(p, 0, 4);
        let c = AuditSnap::build("tools:[write,read] sys", &[1, 5, 6, 4], "system", "sys", Some(&t_reordered), true, false, true);
        let rep = ring.observe(c, 0, 4).expect("must catch tool order flip");
        assert_eq!(rep.reason, BreakReason::ToolOrder);

        // 3. json_key_order permutation
        let mut ring = AuditRing::default();
        let p = AuditSnap::build("tools:{\"a\":1,\"b\":2} sys", &[1, 2, 3, 4], "system", "sys", Some(&t_a), true, false, true);
        ring.observe(p, 0, 4);
        let c = AuditSnap::build("tools:{\"b\":2,\"a\":1} sys", &[1, 7, 8, 4], "system", "sys", Some(&t_key_flipped), true, false, true);
        let rep = ring.observe(c, 0, 4).expect("must catch json key order flip");
        assert_eq!(rep.reason, BreakReason::JsonKeyOrder);

        // 4. volatile_prefix timestamp
        let mut ring = AuditRing::default();
        let p = AuditSnap::build(
            "Now: 2026-12-17T08:00:01Z. You are a Rust kernel engineer helping debug CUDA PTX.",
            &[1, 2, 3, 4, 5, 6],
            "system",
            "Now: 2026-12-17",
            Some(&t_a),
            true,
            false,
            true,
        );
        ring.observe(p, 0, 4);
        let c = AuditSnap::build(
            "Now: 2026-12-17T08:05:42Z. You are a Rust kernel engineer helping debug CUDA PTX.",
            &[1, 2, 9, 4, 5, 6],
            "system",
            "Now: 2026-12-17",
            Some(&t_a),
            true,
            false,
            true,
        );
        let rep = ring.observe(c, 0, 4).expect("must catch volatile timestamp");
        assert_eq!(rep.reason, BreakReason::VolatilePrefix);

        // 5. history_shift (sliding window trimmed oldest turn)
        let mut ring = AuditRing::default();
        let shared_body = "This is a long preserved conversation turn that stays verbatim after trimming the oldest message.";
        let p = AuditSnap::build(
            &format!("SYS\nOldest dropped user turn one two three four five.\n{shared_body}"),
            &[1, 2, 3, 4, 5, 6],
            "system",
            "SYS",
            None,
            false,
            false,
            true,
        );
        ring.observe(p, 0, 4);
        let c = AuditSnap::build(
            &format!("SYS\n{shared_body}"),
            &[1, 9, 10, 11, 12, 13],
            "system",
            "SYS",
            None,
            false,
            false,
            true,
        );
        let rep = ring.observe(c, 0, 4).expect("must catch sliding-window history shift");
        assert_eq!(rep.reason, BreakReason::HistoryShift);
    }
}
