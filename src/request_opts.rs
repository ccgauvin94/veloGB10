//! Universal, family-agnostic OpenAI HTTP request parameter & model-config defaults parser shared
//! across all 12 serving model families (`/v1/chat/completions`, `/v1/completions`, and boot config).
//!
//! Eliminates hand-rolled `.as_u64()` / `.as_str()` / `null`-shadowing / constant-seed /
//! unvalidated-penalty / scalar-only-`eos_token_id` bugs across families:
//! - `random_seed()` / `parse_seed(body)`: wall-clock + atomic-counter SplitMix64 seed (never a
//!   hardcoded constant like `42` or `0x53474C4D`); exact signed/unsigned integer parsing (never `f64`).
//! - `BudgetChoice`: distinguishes `Unset`, explicit `Unlimited` (`-1`), and `Cap(usize)` so
//!   `-1` properly overrides defaults and `max_completion_tokens: null` never shadows `max_tokens`.
//! - `parse_max_tokens(...)`: `null`-safe `max_completion_tokens > max_tokens`, rejects `0`, `< -1`,
//!   floats, and non-numbers with HTTP `400`.
//! - `parse_temperature` / `parse_top_p` / `parse_top_k` / `parse_sampling`: strict validation
//!   (`temperature >= 0`, `top_p in (0, 1]`, `top_k` with `-1` -> disabled `0`, `min_p in [0, 1]`,
//!   `repetition_penalty > 0`, `frequency_penalty` & `presence_penalty` in `[-2, 2]`).
//! - `parse_stops(v)`: strict string or array-of-strings validation (skips empty strings, 400 on bad types).
//! - `validate_n_and_logit_bias(body)`: accepts `n: 1` / `null` / absent; returns HTTP `400` on `n == 0`
//!   or `n > 1` or invalid types.
//! - `load_eos_token_ids(dir, fallback)` & `load_gen_sampling_defaults(dir, ...)`: unified scalar+array
//!   `eos_token_id` and `generation_config.json` loader across `config.json` (`text_config` + root),
//!   `generation_config.json`, and `tokenizer_config.json`.

use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Non-constant per-request PRNG seed mixing wall-clock nanoseconds with a monotonic atomic counter
/// via SplitMix64. Used whenever an OpenAI request omits `seed` at `temperature > 0`.
pub fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = nanos
        .wrapping_add(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Parse an exact integer `seed` (`u64` or signed `i64` bit-cast to `u64`, never truncated through `f64`).
/// Returns `Ok(None)` when absent or `null`; returns `Err` on floats or non-numbers.
pub fn parse_seed(body: &Value) -> Result<Option<u64>, String> {
    match body.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Ok(Some(u))
            } else if let Some(i) = n.as_i64() {
                Ok(Some(i as u64))
            } else {
                Err("'seed' must be an integer".into())
            }
        }
        Some(_) => Err("'seed' must be an integer".into()),
    }
}

/// Distinguishes omitted fields (`Unset`) from explicit `-1` (`Unlimited`) and concrete caps (`Cap(n)`),
/// so an explicit `-1` overrides lower-precedence aliases or server CLI defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BudgetChoice {
    #[default]
    Unset,
    Unlimited,
    Cap(usize),
}

impl BudgetChoice {
    /// Merge `self` (higher priority) over `fallback` (lower priority).
    pub fn or_else_choice(self, fallback: Self) -> Self {
        match self {
            Self::Unset => fallback,
            other => other,
        }
    }

    /// Resolve to `Option<usize>` where `Unlimited` -> `None` and `Unset` falls back to `default_cap`.
    pub fn resolve(self, default_cap: Option<usize>) -> Option<usize> {
        match self {
            Self::Unset => default_cap,
            Self::Unlimited => None,
            Self::Cap(n) => Some(n),
        }
    }
}

/// Parse a non-negative or `-1` (unlimited) integer budget field.
/// When `allow_zero == false`, `0` returns an HTTP 400 error message (OpenAI `max_tokens` rule).
pub fn parse_budget_choice(
    v: Option<&Value>,
    field: &str,
    allow_zero: bool,
) -> Result<BudgetChoice, String> {
    match v {
        None | Some(Value::Null) => Ok(BudgetChoice::Unset),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                if u == 0 && !allow_zero {
                    return Err(format!("'{field}' must be at least 1 (or -1 for unlimited)"));
                }
                return Ok(BudgetChoice::Cap(u as usize));
            }
            if let Some(i) = n.as_i64() {
                if i == -1 {
                    return Ok(BudgetChoice::Unlimited);
                }
                if i == 0 && !allow_zero {
                    return Err(format!("'{field}' must be at least 1 (or -1 for unlimited)"));
                }
            }
            if allow_zero {
                Err(format!(
                    "'{field}' must be a non-negative integer or -1 for unlimited"
                ))
            } else {
                Err(format!(
                    "'{field}' must be a positive integer or -1 for unlimited"
                ))
            }
        }
        Some(_) => {
            if allow_zero {
                Err(format!(
                    "'{field}' must be a non-negative integer or -1 for unlimited"
                ))
            } else {
                Err(format!(
                    "'{field}' must be a positive integer or -1 for unlimited"
                ))
            }
        }
    }
}

/// Parse `max_completion_tokens` (precedence) over `max_tokens` with full `null`-safety and `-1`
/// sentinel handling. Never lets `"max_completion_tokens": null` shadow `"max_tokens"`.
pub fn parse_max_tokens(
    body: &Value,
    server_default: Option<usize>,
    allow_zero: bool,
) -> Result<Option<usize>, String> {
    let mct = parse_budget_choice(body.get("max_completion_tokens"), "max_completion_tokens", allow_zero)?;
    let mt = parse_budget_choice(body.get("max_tokens"), "max_tokens", allow_zero)?;
    Ok(mct.or_else_choice(mt).resolve(server_default))
}

/// Parse and validate `temperature >= 0.0` (finite).
pub fn parse_temperature(body: &Value, default: f32) -> Result<f32, String> {
    match body.get("temperature") {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            let x = n
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| "'temperature' must be a finite number >= 0".to_string())?;
            if x < 0.0 {
                return Err("'temperature' must be >= 0".into());
            }
            Ok(x as f32)
        }
        Some(_) => Err("'temperature' must be a finite number >= 0".into()),
    }
}

/// Parse and validate `top_p` in `(0.0, 1.0]`.
pub fn parse_top_p(body: &Value, default: f32) -> Result<f32, String> {
    match body.get("top_p") {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            let x = n
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| "'top_p' must be a finite number in (0, 1]".to_string())?;
            if !(x > 0.0 && x <= 1.0) {
                return Err("'top_p' must be in (0, 1]".into());
            }
            Ok(x as f32)
        }
        Some(_) => Err("'top_p' must be a finite number in (0, 1]".into()),
    }
}

/// Parse and validate `top_k`: `-1` or `0` disables top-k (`0`), positive integers pass through,
/// floats / `< -1` / non-numbers return HTTP `400`.
pub fn parse_top_k(body: &Value, default: usize) -> Result<usize, String> {
    match body.get("top_k") {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                return Ok(u as usize);
            }
            if let Some(i) = n.as_i64() {
                if i == -1 {
                    return Ok(0);
                }
                return Err("'top_k' must be >= 0 or -1 to disable".into());
            }
            Err("'top_k' must be an integer (>= 0 or -1 to disable)".into())
        }
        Some(_) => Err("'top_k' must be an integer (>= 0 or -1 to disable)".into()),
    }
}

/// Validated OpenAI sampling parameter bundle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidatedSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
}

/// Parse and validate every OpenAI sampling parameter in one place.
pub fn parse_sampling(
    body: &Value,
    default_temp: f32,
    default_top_p: f32,
    default_top_k: usize,
) -> Result<ValidatedSampling, String> {
    let temperature = parse_temperature(body, default_temp)?;
    let top_p = parse_top_p(body, default_top_p)?;
    let top_k = parse_top_k(body, default_top_k)?;
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) =
        crate::sampler::parse_min_p_and_penalties(body)?;
    let seed = parse_seed(body)?;
    Ok(ValidatedSampling {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        seed,
    })
}

/// Strict OpenAI `stop` parser: `null`/absent -> empty, string -> `[s]` (if non-empty),
/// array of strings -> non-empty strings, any other type or non-string element -> HTTP `400`.
pub fn parse_stops(v: Option<&Value>) -> Result<Vec<String>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] }),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| "'stop' entries must be strings".to_string())?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err("'stop' must be a string or an array of strings".into()),
    }
}

/// Parse optional `response_format` or `guided_json` alias into canonical `response_format` JSON.
pub fn resolve_schema_input(body: &Value) -> Option<Value> {
    if let Some(rf) = body.get("response_format") {
        if !rf.is_null() {
            return Some(rf.clone());
        }
    }
    if let Some(gj) = body.get("guided_json") {
        if !gj.is_null() {
            return Some(serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "guided_json", "schema": gj}
            }));
        }
    }
    None
}

/// Reject unsupported `n != 1` (e.g. `n: 0`, `n: 3`, `n: "2"`) loudly with HTTP `400` rather than
/// silently returning 1 choice. Accepts `n: 1`, `n: null`, or absent `n`.
pub fn validate_n(body: &Value) -> Result<(), String> {
    match body.get("n") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Number(n)) if n.as_u64() == Some(1) => Ok(()),
        Some(Value::Number(n)) => Err(format!(
            "'n' = {n} is not supported (only n = 1 is supported by this server)"
        )),
        Some(_) => Err("'n' must be the integer 1".into()),
    }
}

/// Parse scalar or array `eos_token_id` JSON value into deduplicated `Vec<u32>`.
pub fn parse_eos_value(v: Option<&Value>, out: &mut Vec<u32>) {
    match v {
        Some(Value::Number(n)) => {
            if let Some(id) = n.as_u64().and_then(|x| u32::try_from(x).ok()) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok()) {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Load and union scalar/array `eos_token_id` across `generation_config.json`, `config.json`
/// (`text_config.eos_token_id` and root `eos_token_id`), and `tokenizer_config.json`, falling back
/// to `fallback` ONLY if no valid EOS ID was found in any file.
pub fn load_eos_token_ids(dir: &Path, fallback: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for fname in ["generation_config.json", "config.json", "tokenizer_config.json"] {
        let Ok(txt) = std::fs::read_to_string(dir.join(fname)) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        if let Some(tc) = v.get("text_config") {
            parse_eos_value(tc.get("eos_token_id"), &mut out);
        }
        parse_eos_value(v.get("eos_token_id"), &mut out);
    }
    if out.is_empty() {
        out.extend_from_slice(fallback);
    }
    out
}

/// Load `(temperature, top_p, top_k)` from `generation_config.json` independently (omitting one
/// field never drops the others; respects `do_sample: false` -> `temperature = 0.0`).
pub fn load_gen_sampling_defaults(
    dir: &Path,
    fallback_temp: f32,
    fallback_top_p: f32,
    fallback_top_k: usize,
) -> (f32, f32, usize) {
    let v: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let Some(v) = v else {
        return (fallback_temp, fallback_top_p, fallback_top_k);
    };
    let do_sample = v.get("do_sample").and_then(Value::as_bool);
    let temp = if do_sample == Some(false) {
        0.0
    } else {
        v.get("temperature")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map(|x| x as f32)
            .unwrap_or(fallback_temp)
    };
    let top_p = v
        .get("top_p")
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
        .map(|x| x as f32)
        .unwrap_or(fallback_top_p);
    let top_k = match v.get("top_k") {
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                u as usize
            } else if n.as_i64() == Some(-1) {
                0
            } else {
                fallback_top_k
            }
        }
        _ => fallback_top_k,
    };
    (temp, top_p, top_k)
}

/// UTF-8-safe streaming stop-sequence matcher with prefix-only holdback.
/// Zero buffering overhead when `stops` is empty; when non-empty, emits safe prefix bytes
/// immediately and stops strictly before the earliest matched stop string without leaking it.
#[derive(Debug, Clone)]
pub struct StopMatcher {
    stops: Vec<String>,
    buf: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            buf: String::new(),
            stopped: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> String {
        if self.stopped || piece.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }
        self.buf.push_str(piece);
        if let Some(pos) = self.stops.iter().filter_map(|s| self.buf.find(s.as_str())).min() {
            let out = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            return out;
        }
        let mut hold = 0usize;
        let bytes = self.buf.as_bytes();
        let n = bytes.len();
        for s in &self.stops {
            let sb = s.as_bytes();
            let max_k = n.min(sb.len().saturating_sub(1));
            for k in (1..=max_k).rev() {
                if bytes[n - k..] == sb[..k] {
                    hold = hold.max(k);
                    break;
                }
            }
        }
        let mut cut = n.saturating_sub(hold);
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            self.buf.drain(..cut).collect()
        } else {
            String::new()
        }
    }

    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}

/// Record and log once when a request asks for `top_k > cap` on a top-`cap` GPU shortlist path
/// (0.00 ms per-token overhead: checked once per request at HTTP ingress).
pub fn note_top_k_shortlist(top_k: usize, cap: usize, family: &'static str) {
    if top_k > cap {
        crate::metrics::top_k_capped();
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::reprintln!(
                "[serve] {family}: requested top_k={top_k} exceeds GPU shortlist cap ({cap}); capping shortlist to {cap} (counted in velogb10_top_k_capped_total; printed once per boot)"
            );
        });
    }
}

/// Parse and validate `min_tokens` (0, -1, null, or absent -> `0`; positive integer -> `n`;
/// negative `< -1`, float, or non-number -> HTTP `400`).
pub fn parse_min_tokens(body: &Value) -> Result<usize, String> {
    Ok(parse_budget_choice(body.get("min_tokens"), "min_tokens", true)?
        .resolve(None)
        .unwrap_or(0))
}

/// Parse and validate `ignore_eos` (`null`/absent -> `false`, bool -> value, anything else -> HTTP `400`).
pub fn parse_ignore_eos(body: &Value) -> Result<bool, String> {
    match body.get("ignore_eos") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("'ignore_eos' must be a boolean".into()),
    }
}

/// Canonical EOS stopping guard shared across every serving family:
/// `generated_before` is the count of tokens already emitted BEFORE evaluating the current token.
/// Guarantees `min_tokens` non-EOS tokens are generated before EOS can end the turn (fixes the
/// classic off-by-1 where `min_tokens = 1` stopped immediately on token #1).
#[inline]
pub fn eos_stop_allowed(generated_before: usize, min_tokens: usize, ignore_eos: bool) -> bool {
    !ignore_eos && generated_before >= min_tokens
}

/// Parse and validate `truncate_prompt_tokens` (`null`/absent -> `None`, integer `>= 1` -> `Some(n)`,
/// `0`/negative/float/non-number -> HTTP `400`).
pub fn parse_truncate_prompt_tokens(body: &Value) -> Result<Option<usize>, String> {
    match body.get("truncate_prompt_tokens") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(v @ 1..) => Ok(Some(v as usize)),
            _ => Err("'truncate_prompt_tokens' must be an integer >= 1".into()),
        },
        Some(_) => Err("'truncate_prompt_tokens' must be an integer >= 1".into()),
    }
}

/// Apply left-truncation (`keep the LAST n tokens`) to `prompt_ids`.
/// Refuses with HTTP `400` if truncating would cut a prompt that carries vision/image spans.
/// Returns the number of oldest tokens dropped.
pub fn apply_truncate_prompt_tokens(
    prompt_ids: &mut Vec<u32>,
    limit: Option<usize>,
    has_images: bool,
) -> Result<usize, String> {
    let Some(n) = limit else {
        return Ok(0);
    };
    if n == 0 {
        return Err("'truncate_prompt_tokens' must be an integer >= 1".into());
    }
    if prompt_ids.len() <= n {
        return Ok(0);
    }
    if has_images {
        return Err("'truncate_prompt_tokens' cannot cut a prompt that carries images".into());
    }
    let dropped = prompt_ids.len() - n;
    prompt_ids.drain(..dropped);
    Ok(dropped)
}

/// Canonical OpenAI `tool_choice` directive shared across all 12 serving families.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceAction {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoiceAction {
    /// Prompt-level instruction line to reinforce `tool_choice` when structured tool definitions
    /// are present (matches the shared server's canonical wording).
    pub fn force_line(&self, has_tools: bool, keep_tools_when_none: bool) -> Option<String> {
        match self {
            Self::Auto => None,
            Self::None => {
                if has_tools && keep_tools_when_none {
                    Some("IMPORTANT: Do not call any tools. Answer in plain text only.".into())
                } else {
                    None
                }
            }
            Self::Required => {
                if has_tools {
                    Some(
                        "IMPORTANT: You MUST use one of the provided tools to answer. Do not answer in plain text."
                            .into(),
                    )
                } else {
                    None
                }
            }
            Self::Named(name) => Some(format!(
                "IMPORTANT: You MUST call the function `{name}` with appropriate arguments before answering. Do not answer in plain text."
            )),
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub fn named(&self) -> Option<&str> {
        match self {
            Self::Named(n) => Some(n.as_str()),
            _ => None,
        }
    }
}

/// Strict OpenAI `tool_choice` parser shared across all serving families.
pub fn parse_tool_choice(v: Option<&Value>) -> Result<ToolChoiceAction, String> {
    match v {
        None | Some(Value::Null) => Ok(ToolChoiceAction::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoiceAction::Auto),
            "none" => Ok(ToolChoiceAction::None),
            "required" => Ok(ToolChoiceAction::Required),
            other => Err(format!(
                "'tool_choice' {other:?} must be one of \"auto\", \"none\", \"required\", or a function object"
            )),
        },
        Some(o @ Value::Object(_)) => {
            if let Some(name) = o
                .pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                return Ok(ToolChoiceAction::Named(name.to_string()));
            }
            match o.get("type").and_then(Value::as_str) {
                Some("auto") => Ok(ToolChoiceAction::Auto),
                Some("none") => Ok(ToolChoiceAction::None),
                Some("required" | "any") => Ok(ToolChoiceAction::Required),
                _ => Err(
                    "'tool_choice' object must specify {\"type\": \"function\", \"function\": {\"name\": ...}}"
                        .into(),
                ),
            }
        }
        Some(_) => Err("'tool_choice' must be a string or a function object".into()),
    }
}

/// Whether `--keep-tools-when-tool-choice-none` is enabled in the option store.
pub fn keep_tools_when_none_enabled() -> bool {
    crate::opts::var(crate::opt!("keep-tools-when-tool-choice-none"))
        .map(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

/// Extract the function name from an OpenAI tool definition JSON object.
pub fn tool_def_name(v: &Value) -> Option<&str> {
    v.pointer("/function/name")
        .or_else(|| v.get("name"))
        .and_then(Value::as_str)
}

/// Append a prompt-level `tool_choice` forcing line to the last `ChatMessage`.
pub fn append_force_line_to_chat_messages(messages: &mut [crate::tokenizer::ChatMessage], line: &str) {
    if let Some(last) = messages.last_mut() {
        match &mut last.content {
            Some(c) if !c.is_empty() => {
                c.push_str("\n\n");
                c.push_str(line);
            }
            _ => {
                last.content = Some(line.to_string());
            }
        }
    }
}

/// Append a prompt-level `tool_choice` forcing line to the last raw JSON message object.
pub fn append_force_line_to_json_messages(messages: &mut [Value], line: &str) {
    if let Some(last) = messages.last_mut().and_then(Value::as_object_mut) {
        match last.get_mut("content") {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    s.push_str("\n\n");
                }
                s.push_str(line);
            }
            Some(Value::Array(parts)) => {
                parts.push(serde_json::json!({"type": "text", "text": format!("\n\n{line}")}));
            }
            _ => {
                last.insert("content".into(), Value::String(line.to_string()));
            }
        }
    }
}

/// Maximum alternatives allowed by OpenAI `top_logprobs` (chat) and legacy `logprobs` (completions).
pub const MAX_TOP_LOGPROBS: u32 = 20;

/// Exact per-emitted-token full-vocab `T=1.0` log-probability payload shared across all serving engines.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Parse & validate OpenAI `/v1/chat/completions` `logprobs` (`bool`) + `top_logprobs` (`0..=20`).
pub fn parse_chat_logprobs(body: &Value) -> Result<Option<u8>, String> {
    let lp = match body.get("logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("'logprobs' must be a boolean".into()),
    };
    let top = match body.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(u) if u <= u32::MAX as u64 => Some(u as u32),
            _ => return Err(format!("'top_logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}")),
        },
        Some(_) => return Err(format!("'top_logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}")),
    };
    match (lp, top) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err("top_logprobs requires logprobs to be true".into()),
        (true, Some(n)) if n > MAX_TOP_LOGPROBS => {
            Err(format!("top_logprobs must be between 0 and {MAX_TOP_LOGPROBS} (got {n})"))
        }
        (true, n) => Ok(Some(n.unwrap_or(0) as u8)),
    }
}

/// Parse & validate OpenAI `/v1/completions` `logprobs` (`null` / `false` -> `None`, `true` -> `Some(0)`,
/// integer `0..=20` -> `Some(n)`, out-of-range / invalid type -> HTTP `400`).
pub fn parse_completion_logprobs(body: &Value) -> Result<Option<u8>, String> {
    match body.get("logprobs") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(0)),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(u) if u <= MAX_TOP_LOGPROBS as u64 => Ok(Some(u as u8)),
            Some(u) => Err(format!("logprobs must be between 0 and {MAX_TOP_LOGPROBS} (got {u})")),
            None => Err(format!("logprobs must be an integer between 0 and {MAX_TOP_LOGPROBS}")),
        },
        Some(_) => Err(format!("logprobs must be an integer between 0 and {MAX_TOP_LOGPROBS}")),
    }
}

/// Parse optional `/v1/completions` boolean `return_tokens_as_token_ids` (default `false`).
/// Returns `Err` if explicitly supplied as a non-boolean non-null value.
pub fn parse_return_tokens_as_token_ids(body: &Value) -> Result<bool, String> {
    match body.get("return_tokens_as_token_ids") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("return_tokens_as_token_ids must be a boolean".into()),
    }
}

/// Enforce `--scrub-tool-secrets` withholding for logprobs and update `velogb10_logprobs_requests_total`.
/// Returns `None` when not requested or when withheld (per-token bytes could reconstruct scrubbed text).
pub fn gate_logprobs_with_scrub(req: Option<u8>) -> Option<u8> {
    let n = req?;
    let scrub_on = crate::tool_scrub::Mode::from_opt() != crate::tool_scrub::Mode::Off;
    if scrub_on {
        crate::metrics::logprobs_request("withheld");
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::reprintln!(
                "[serve] logprobs: --scrub-tool-secrets is on, and per-token bytes could rebuild text the scrubber removed: \
                 such requests are served with logprobs null (velogb10_logprobs_requests_total{{disposition=\"withheld\"}}; this line prints once per boot)"
            );
        });
        None
    } else {
        crate::metrics::logprobs_request("served");
        Some(n)
    }
}

/// Exact FP64 reduction of per-TP-rank `(local_max, local_sum_exp)` pairs into global `logsumexp`.
/// Ignores all-masked / non-finite shards (`m <= -1e29 || !m.is_finite()`).
pub fn merge_lse_shards(shards: &[(f32, f32)]) -> f64 {
    let mut gmax = f64::NEG_INFINITY;
    for &(m, s) in shards {
        if m.is_finite() && m > -1.0e29 && s.is_finite() && s > 0.0 && (m as f64) > gmax {
            gmax = m as f64;
        }
    }
    if !gmax.is_finite() {
        return f64::NAN;
    }
    let mut gsum = 0.0f64;
    for &(m, s) in shards {
        if m.is_finite() && m > -1.0e29 && s.is_finite() && s > 0.0 {
            gsum += (s as f64) * ((m as f64) - gmax).exp();
        }
    }
    if !(gsum > 0.0) || !gsum.is_finite() {
        return f64::NAN;
    }
    gmax + gsum.ln()
}

/// Build an exact full-vocab `TokenLogprob` from `(chosen_id, chosen_logit)`, sorted `(logit, id)`
/// top candidates, and exact global `logsumexp` at `T = 1.0`.
pub fn build_token_logprob_from_lse(
    chosen_id: u32,
    chosen_logit: f32,
    cands_desc: &[(f32, u32)],
    global_lse: f64,
    top_n: usize,
) -> TokenLogprob {
    let to_lp = |v: f32| -> f32 {
        if v.is_finite() && v > -1.0e29 && global_lse.is_finite() {
            ((v as f64) - global_lse).min(0.0) as f32
        } else {
            f32::NEG_INFINITY
        }
    };
    let mut top = Vec::with_capacity(top_n);
    if top_n > 0 && global_lse.is_finite() {
        let mut valid: Vec<(f32, u32)> = cands_desc
            .iter()
            .copied()
            .filter(|&(v, _)| v.is_finite() && v > -1.0e29)
            .collect();
        valid.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        valid.dedup_by_key(|x| x.1);
        for (v, id) in valid.into_iter().take(top_n) {
            top.push((id, to_lp(v)));
        }
    }
    TokenLogprob {
        token_id: chosen_id,
        logprob: to_lp(chosen_logit),
        top,
    }
}

/// Exact FP64 2-pass full-vocab `log_softmax` at `T = 1.0` over a full-vocabulary `f32` logits slice
/// (excluding non-finite and schema-masked `<= -1e29` sentinels), returning `chosen_id`'s logprob
/// and the `top_n` highest-probability `(token_id, logprob)` pairs (ties broken by `token_id` asc).
pub fn compute_token_logprob_f32(logits: &[f32], chosen_id: u32, top_n: usize) -> TokenLogprob {
    let mut gmax = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > -1.0e29 && (v as f64) > gmax {
            gmax = v as f64;
        }
    }
    if !gmax.is_finite() {
        return TokenLogprob {
            token_id: chosen_id,
            logprob: f32::NEG_INFINITY,
            top: Vec::new(),
        };
    }
    let mut gsum = 0.0f64;
    for &v in logits {
        if v.is_finite() && v > -1.0e29 {
            gsum += ((v as f64) - gmax).exp();
        }
    }
    let lse = gmax + gsum.ln();
    let chosen_v = logits.get(chosen_id as usize).copied().unwrap_or(f32::NEG_INFINITY);
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(top_n + 1);
    if top_n > 0 {
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() || v <= -1.0e29 {
                continue;
            }
            let id = idx as u32;
            if best.len() < top_n {
                best.push((v, id));
                if best.len() == top_n {
                    best.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.1.cmp(&b.1))
                    });
                }
            } else {
                let last = best[top_n - 1];
                if v > last.0 || (v == last.0 && id < last.1) {
                    let pos = best.partition_point(|&(bv, bid)| bv > v || (bv == v && bid < id));
                    best.insert(pos, (v, id));
                    best.truncate(top_n);
                }
            }
        }
    }
    build_token_logprob_from_lse(chosen_id, chosen_v, &best, lse, top_n)
}

/// Exact FP64 2-pass full-vocab `log_softmax` over a `bf16` logits slice (`half::bf16`).
pub fn compute_token_logprob_bf16(logits: &[half::bf16], chosen_id: u32, top_n: usize) -> TokenLogprob {
    let f32s: Vec<f32> = logits.iter().map(|b| half::bf16::to_f32(*b)).collect();
    compute_token_logprob_f32(&f32s, chosen_id, top_n)
}

/// Format a single OpenAI chat `logprobs.content[]` entry:
/// `{"token": ..., "logprob": ..., "bytes": [...], "top_logprobs": [{"token": ..., "logprob": ..., "bytes": [...]}]}`.
pub fn chat_logprob_entry_json(
    lp: &TokenLogprob,
    token_bytes: impl Fn(u32) -> Vec<u8>,
) -> Value {
    let mk = |b: Vec<u8>, v: f32| -> Value {
        let lp_val = if v.is_finite() { serde_json::json!(v) } else { Value::Null };
        serde_json::json!({
            "token": String::from_utf8_lossy(&b),
            "logprob": lp_val,
            "bytes": b,
        })
    };
    let mut e = mk(token_bytes(lp.token_id), lp.logprob);
    e["top_logprobs"] = Value::Array(
        lp.top
            .iter()
            .map(|&(id, l)| mk(token_bytes(id), l))
            .collect(),
    );
    e
}

/// Format OpenAI chat `choices[0].logprobs` object (`{"content": [...]}`).
pub fn chat_logprobs_json(
    items: &[TokenLogprob],
    token_bytes: impl Fn(u32) -> Vec<u8>,
) -> Value {
    let content: Vec<Value> = items
        .iter()
        .map(|lp| chat_logprob_entry_json(lp, &token_bytes))
        .collect();
    serde_json::json!({ "content": content })
}

/// Format OpenAI legacy `/v1/completions` `choices[0].logprobs` object
/// (`{"tokens": [...], "token_logprobs": [...], "top_logprobs": [{...}], "text_offset": [...]}`).
pub fn completion_logprobs_json(
    items: &[TokenLogprob],
    start_char_offset: usize,
    token_bytes: impl Fn(u32) -> Vec<u8>,
) -> Value {
    completion_logprobs_json_ex(items, start_char_offset, token_bytes, false)
}

/// Companion to `completion_logprobs_json` supporting `as_ids` (`token_id:<id>` labels while
/// computing `text_offset` from the real decoded token text).
pub fn completion_logprobs_json_ex(
    items: &[TokenLogprob],
    start_char_offset: usize,
    token_bytes: impl Fn(u32) -> Vec<u8>,
    as_ids: bool,
) -> Value {
    let mut tokens = Vec::with_capacity(items.len());
    let mut token_logprobs = Vec::with_capacity(items.len());
    let mut top_logprobs = Vec::with_capacity(items.len());
    let mut text_offset = Vec::with_capacity(items.len());
    let mut off = start_char_offset;
    for lp in items {
        let tb = token_bytes(lp.token_id);
        let ts = String::from_utf8_lossy(&tb).into_owned();
        text_offset.push(off);
        off += ts.chars().count();
        tokens.push(if as_ids { format!("token_id:{}", lp.token_id) } else { ts });
        token_logprobs.push(if lp.logprob.is_finite() {
            serde_json::json!(lp.logprob)
        } else {
            Value::Null
        });
        let mut m = serde_json::Map::new();
        for &(id, l) in &lp.top {
            if l.is_finite() {
                let k = if as_ids {
                    format!("token_id:{id}")
                } else {
                    String::from_utf8_lossy(&token_bytes(id)).into_owned()
                };
                m.entry(k).or_insert_with(|| serde_json::json!(l));
            }
        }
        top_logprobs.push(Value::Object(m));
    }
    serde_json::json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn max_tokens_null_safe_and_minus_one_sentinel() {
        // SDK-serialized null max_completion_tokens must NOT shadow max_tokens!
        assert_eq!(
            parse_max_tokens(&json!({"max_completion_tokens": null, "max_tokens": 128}), Some(4096), false).unwrap(),
            Some(128)
        );
        // max_completion_tokens beats max_tokens when both non-null
        assert_eq!(
            parse_max_tokens(&json!({"max_completion_tokens": 64, "max_tokens": 128}), Some(4096), false).unwrap(),
            Some(64)
        );
        // Explicit -1 overrides BOTH max_tokens and server_default
        assert_eq!(
            parse_max_tokens(&json!({"max_completion_tokens": -1, "max_tokens": 128}), Some(4096), false).unwrap(),
            None
        );
        assert_eq!(
            parse_max_tokens(&json!({"max_tokens": -1}), Some(4096), false).unwrap(),
            None
        );
        // 0 rejected when allow_zero == false
        assert!(parse_max_tokens(&json!({"max_tokens": 0}), Some(4096), false).is_err());
        assert!(parse_max_tokens(&json!({"max_tokens": -2}), Some(4096), false).is_err());
        assert!(parse_max_tokens(&json!({"max_tokens": 12.5}), Some(4096), false).is_err());
    }

    #[test]
    fn sampling_validation_handles_top_k_minus_one_and_rejects_bad_ranges() {
        let s = parse_sampling(&json!({"top_k": -1, "temperature": 0.6, "top_p": 0.95}), 1.0, 0.9, 64).unwrap();
        assert_eq!(s.top_k, 0);
        assert!((s.temperature - 0.6).abs() < 1e-6);
        assert!((s.top_p - 0.95).abs() < 1e-6);

        assert!(parse_sampling(&json!({"top_k": -2}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"top_k": 5.5}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"top_p": 0.0}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"top_p": 1.1}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"temperature": -0.1}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"repetition_penalty": 0.0}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"frequency_penalty": 2.5}), 1.0, 0.95, 20).is_err());
        assert!(parse_sampling(&json!({"presence_penalty": -2.5}), 1.0, 0.95, 20).is_err());
    }

    #[test]
    fn seed_random_and_exact_64bit() {
        assert_ne!(random_seed(), random_seed());
        assert_eq!(parse_seed(&json!({"seed": -1})).unwrap(), Some(u64::MAX));
        assert_eq!(parse_seed(&json!({"seed": 9007199254740993u64})).unwrap(), Some(9007199254740993u64));
        assert!(parse_seed(&json!({"seed": 3.14})).is_err());
    }

    #[test]
    fn stops_and_n_validation() {
        assert_eq!(parse_stops(Some(&json!("END"))).unwrap(), vec!["END"]);
        assert_eq!(parse_stops(Some(&json!(["A", "", "B"]))).unwrap(), vec!["A", "B"]);
        assert!(parse_stops(Some(&json!(123))).is_err());
        assert!(parse_stops(Some(&json!([123]))).is_err());

        assert!(validate_n(&json!({})).is_ok());
        assert!(validate_n(&json!({"n": 1})).is_ok());
        assert!(validate_n(&json!({"n": 0})).is_err());
        assert!(validate_n(&json!({"n": 2})).is_err());

        let mut sm = StopMatcher::new(vec!["END".into()]);
        assert_eq!(sm.push("hello E"), "hello ");
        assert!(!sm.stopped);
        assert_eq!(sm.push("ND trailing"), "");
        assert!(sm.stopped);
        assert_eq!(sm.finish(), "");

        let mut sm2 = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(sm2.push("abc ST"), "abc ");
        assert_eq!(sm2.push("ay"), "STay");
        assert!(!sm2.stopped);
    }

    #[test]
    fn eos_value_handles_scalar_and_array() {
        let mut ids = Vec::new();
        parse_eos_value(Some(&json!(151645)), &mut ids);
        parse_eos_value(Some(&json!([151645, 151643])), &mut ids);
        assert_eq!(ids, vec![151645, 151643]);
    }

    #[test]
    fn min_tokens_ignore_eos_truncate_and_tool_choice_contract() {
        // min_tokens & eos_stop_allowed off-by-1 contract
        assert_eq!(parse_min_tokens(&json!({})).unwrap(), 0);
        assert_eq!(parse_min_tokens(&json!({"min_tokens": -1})).unwrap(), 0);
        assert_eq!(parse_min_tokens(&json!({"min_tokens": 5})).unwrap(), 5);
        assert!(parse_min_tokens(&json!({"min_tokens": -2})).is_err());
        assert!(parse_min_tokens(&json!({"min_tokens": 1.5})).is_err());
        assert!(eos_stop_allowed(0, 0, false));
        assert!(!eos_stop_allowed(0, 1, false), "min_tokens=1 must NOT stop on token #1");
        assert!(eos_stop_allowed(1, 1, false), "min_tokens=1 allows stop after 1 non-EOS token");
        assert!(!eos_stop_allowed(100, 0, true), "ignore_eos=true always suppresses EOS stop");

        // ignore_eos
        assert!(!parse_ignore_eos(&json!({})).unwrap());
        assert!(parse_ignore_eos(&json!({"ignore_eos": true})).unwrap());
        assert!(parse_ignore_eos(&json!({"ignore_eos": "yes"})).is_err());

        // truncate_prompt_tokens (VL-safe left-truncation)
        assert_eq!(parse_truncate_prompt_tokens(&json!({})).unwrap(), None);
        assert_eq!(parse_truncate_prompt_tokens(&json!({"truncate_prompt_tokens": 4})).unwrap(), Some(4));
        assert!(parse_truncate_prompt_tokens(&json!({"truncate_prompt_tokens": 0})).is_err());
        assert!(parse_truncate_prompt_tokens(&json!({"truncate_prompt_tokens": -1})).is_err());
        let mut ids = vec![10, 20, 30, 40, 50];
        assert!(apply_truncate_prompt_tokens(&mut ids, Some(3), true).is_err());
        assert_eq!(ids, vec![10, 20, 30, 40, 50]);
        assert_eq!(apply_truncate_prompt_tokens(&mut ids, Some(3), false).unwrap(), 2);
        assert_eq!(ids, vec![30, 40, 50]);

        // tool_choice
        assert_eq!(parse_tool_choice(None).unwrap(), ToolChoiceAction::Auto);
        assert_eq!(parse_tool_choice(Some(&json!("none"))).unwrap(), ToolChoiceAction::None);
        assert_eq!(parse_tool_choice(Some(&json!("required"))).unwrap(), ToolChoiceAction::Required);
        assert_eq!(
            parse_tool_choice(Some(&json!({"type": "function", "function": {"name": "get_weather"}}))).unwrap(),
            ToolChoiceAction::Named("get_weather".into())
        );
        assert!(parse_tool_choice(Some(&json!("bogus"))).is_err());
        assert!(parse_tool_choice(Some(&json!({"type": "function"}))).is_err());
        assert!(ToolChoiceAction::Required.force_line(true, false).is_some());
        assert!(ToolChoiceAction::Named("foo".into()).force_line(true, false).unwrap().contains("`foo`"));
        assert!(ToolChoiceAction::None.force_line(true, true).is_some());
        assert!(ToolChoiceAction::None.force_line(true, false).is_none());
    }

    #[test]
    fn logprobs_parsing_tp_lse_merge_and_formatters_exact() {
        assert_eq!(parse_chat_logprobs(&json!({})).unwrap(), None);
        assert_eq!(parse_chat_logprobs(&json!({"logprobs": true})).unwrap(), Some(0));
        assert_eq!(parse_chat_logprobs(&json!({"logprobs": true, "top_logprobs": 5})).unwrap(), Some(5));
        assert!(parse_chat_logprobs(&json!({"top_logprobs": 5})).is_err());
        assert!(parse_chat_logprobs(&json!({"logprobs": true, "top_logprobs": 21})).is_err());

        assert_eq!(parse_completion_logprobs(&json!({})).unwrap(), None);
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": true})).unwrap(), Some(0));
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": 20})).unwrap(), Some(20));
        assert!(parse_completion_logprobs(&json!({"logprobs": 21})).is_err());

        // Exact FP64 multi-shard LSE merge matches full-slice computation within 1e-6
        let logits = vec![2.5f32, -1.0, 4.0, f32::NEG_INFINITY, 3.25, -1.0e32, 4.0, 0.5];
        let full = compute_token_logprob_f32(&logits, 4, 4);
        assert_eq!(full.top.len(), 4);
        // Ties broken by token_id asc: id 2 and id 6 both have logit 4.0 -> 2 before 6
        assert_eq!(full.top[0].0, 2);
        assert_eq!(full.top[1].0, 6);
        assert_eq!(full.top[2].0, 4);
        assert_eq!(full.top[3].0, 0);
        // Sum of probabilities over all 6 unmasked tokens equals 1.0
        let all6 = compute_token_logprob_f32(&logits, 4, 6);
        let psum: f64 = all6.top.iter().map(|&(_, lp)| (lp as f64).exp()).sum();
        assert!((psum - 1.0).abs() < 1e-6, "psum={psum}");

        // Split across 2 shards + 1 all-masked shard
        let shard_stats = |sl: &[f32]| -> (f32, f32) {
            let m = sl.iter().copied().filter(|v| v.is_finite() && *v > -1e29).fold(f32::NEG_INFINITY, f32::max);
            if !m.is_finite() { return (f32::NEG_INFINITY, 0.0); }
            let s: f64 = sl.iter().copied().filter(|v| v.is_finite() && *v > -1e29).map(|v| ((v - m) as f64).exp()).sum();
            (m, s as f32)
        };
        let lse = merge_lse_shards(&[shard_stats(&logits[..4]), shard_stats(&logits[4..]), (f32::NEG_INFINITY, 0.0)]);
        let from_lse = build_token_logprob_from_lse(4, logits[4], &[(4.0, 6), (4.0, 2), (3.25, 4), (2.5, 0)], lse, 4);
        assert!((full.logprob - from_lse.logprob).abs() < 1e-6);
        for (a, b) in full.top.iter().zip(from_lse.top.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }

        // Formatters
        let cj = chat_logprobs_json(&[full.clone()], |id| format!("t{id}").into_bytes());
        assert_eq!(cj["content"].as_array().unwrap().len(), 1);
        assert_eq!(cj["content"][0]["top_logprobs"].as_array().unwrap().len(), 4);
        let tj = completion_logprobs_json(&[full.clone()], 10, |id| format!("t{id}").into_bytes());
        assert_eq!(tj["text_offset"][0], 10);
        assert_eq!(tj["tokens"][0], "t4");
        let tj_ids = completion_logprobs_json_ex(&[full], 10, |id| format!("t{id}").into_bytes(), true);
        assert_eq!(tj_ids["text_offset"][0], 10);
        assert_eq!(tj_ids["tokens"][0], "token_id:4");
        assert!(tj_ids["top_logprobs"][0].get("token_id:6").is_some());

        assert_eq!(parse_return_tokens_as_token_ids(&serde_json::json!({})), Ok(false));
        assert_eq!(parse_return_tokens_as_token_ids(&serde_json::json!({"return_tokens_as_token_ids": null})), Ok(false));
        assert_eq!(parse_return_tokens_as_token_ids(&serde_json::json!({"return_tokens_as_token_ids": false})), Ok(false));
        assert_eq!(parse_return_tokens_as_token_ids(&serde_json::json!({"return_tokens_as_token_ids": true})), Ok(true));
        assert!(parse_return_tokens_as_token_ids(&serde_json::json!({"return_tokens_as_token_ids": 1})).is_err());
    }

    /// GPU exact-vs-CPU-`f64` parity verification across all 6 new Wave D4 CUDA logprobs kernels:
    ///   1. `nv_log_softmax_top21` (`gpu_naive`, TP=2 shards, f16 + penalty undo + schema mask + ties + out-of-top21 probe)
    ///   2. `glm53_log_softmax_stats_bf16` (`gpu_glm53`, TP=2 shards + all-masked shard + ties + out-of-topK probe)
    ///   3. `k31_log_softmax_stats_bf16` (`gpu_kimi31`, TP=2 shards + all-masked shard + ties + out-of-topK probe)
    ///   4. `g4_log_softmax_stats_f32` (`gpu_gemma4`, TP=2 shards WITH softcap=30.0 AND softcap=0.0 + schema mask)
    ///   5. `ling32_log_softmax_stats_f32` + `ling32_vp_topk64_packed` (`gpu_ling32`, TP=2 shards + all-masked shard + ties)
    ///   6. `d41_log_softmax_top21` (`gpu_dsv41`, TP=2 shards + suppress_eos stop_ids + all-masked shard + ties + out-of-top21 probe)
    #[test]
    fn gpu_all_six_logprobs_kernels_match_cpu_f64_oracle() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        let Ok(dev) = CudaDevice::new(0) else {
            eprintln!("skipping GPU logprobs parity test: no CUDA device");
            return;
        };

        // Shared synthetic vocabulary (V = 1024, split into 2 shards of 512) covering:
        // - exact tie across shards (ids 7 and 520 both share peak value 5.5)
        // - schema-masked -inf / -1e32 entries
        // - an out-of-top-21 probe token (id 913 with low finite logit -3.25)
        let v_tot = 1024usize;
        let vn = 512usize;
        let mut base_f32 = vec![0.0f32; v_tot];
        for i in 0..v_tot {
            if i % 11 == 0 {
                base_f32[i] = f32::NEG_INFINITY;
            } else if i % 17 == 0 {
                base_f32[i] = -1.0e32;
            } else {
                let x = ((i.wrapping_mul(37) ^ (i >> 2)) % 97) as f32;
                base_f32[i] = (x - 48.0) * 0.08;
            }
        }
        base_f32[7] = 5.5;
        base_f32[520] = 5.5;
        base_f32[19] = 4.75;
        base_f32[603] = 4.25;
        base_f32[913] = -3.25; // out-of-top-21 probe
        let probe_id: u32 = 913;
        let top_n: usize = 8;

        // Also build an all-masked 2nd-row variant to verify empty/all-masked shard handling!
        let mut row1_f32 = base_f32.clone();
        for x in &mut row1_f32[vn..] {
            *x = f32::NEG_INFINITY;
        }
        row1_f32[7] = 5.5;
        row1_f32[19] = 4.75;
        let probe_row1: u32 = 19;

        // ---- 1. gpu_naive: nv_log_softmax_top21 (TP=2 shards, f16 + penalty undo) ----
        {
            crate::naive::gpu::load_module(&dev).unwrap();
            let f16_bits: Vec<u16> = base_f32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            let mut counts = vec![0i32; v_tot];
            let mut seen = vec![0u8; v_tot];
            counts[7] = 2; // repeated token penalized
            seen[7] = 1;
            counts[probe_id as usize] = 1; // sampled_tok == probe_id: must undo c -= 1 -> c = 0!
            seen[probe_id as usize] = 1;
            let rep = 1.25f32;
            let pres = 0.4f32;
            let freq = 0.2f32;
            let sp = vec![0.0f32, 1.0, 0.0, 0.0, rep, pres, freq, 0.0];

            // CPU f64 reference matching eval_logit in nv_log_softmax_top21
            let mut ref_logits = vec![f32::NEG_INFINITY; v_tot];
            for g in 0..v_tot {
                let mut l = half::f16::from_bits(f16_bits[g]).to_f32();
                if !l.is_finite() || l <= -1.0e29 {
                    continue;
                }
                let mut c = counts[g];
                if g as u32 == probe_id && c > 0 {
                    c -= 1;
                }
                if rep != 1.0 && (seen[g] != 0 || c > 0) {
                    l = if l > 0.0 { l / rep } else { l * rep };
                }
                if c > 0 {
                    l -= pres + freq * (c as f32);
                }
                if l.is_finite() && l > -1.0e29 {
                    ref_logits[g] = l;
                }
            }
            let cpu_ref = compute_token_logprob_f32(&ref_logits, probe_id, top_n);

            let d_counts = dev.htod_sync_copy(&counts).unwrap();
            let d_seen = dev.htod_sync_copy(&seen).unwrap();
            let d_sp = dev.htod_sync_copy(&sp).unwrap();
            let mut h_all = vec![0.0f32; 48 * 2];
            for rank in 0..2usize {
                let d_log = dev.htod_sync_copy(&f16_bits[rank * vn..(rank + 1) * vn]).unwrap();
                let mut d_xb = dev.alloc_zeros::<f32>(48 * 2).unwrap();
                let f = dev.get_func("gpu_naive", "nv_log_softmax_top21").unwrap();
                unsafe {
                    f.launch(
                        LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (
                            *d_log.device_ptr(),
                            *d_counts.device_ptr(),
                            *d_seen.device_ptr(),
                            *d_sp.device_ptr(),
                            &mut d_xb,
                            vn as i32,
                            (rank * vn) as i32,
                            probe_id as i32,
                            probe_id as i32,
                            top_n as i32,
                            rank as i32,
                            2i32,
                        ),
                    )
                    .unwrap();
                }
                let h = dev.dtoh_sync_copy(&d_xb).unwrap();
                h_all[rank * 48..(rank + 1) * 48].copy_from_slice(&h[rank * 48..(rank + 1) * 48]);
            }
            let mut shards = Vec::new();
            let mut probe_l = f32::NEG_INFINITY;
            let mut cands = Vec::new();
            for r in 0..2 {
                let b = r * 48;
                shards.push((h_all[b], h_all[b + 1]));
                if h_all[b + 3] > 0.5 {
                    probe_l = h_all[b + 2];
                }
                let kf = (h_all[b + 4].round() as usize).min(21);
                for k in 0..kf {
                    cands.push((h_all[b + 6 + 2 * k], h_all[b + 7 + 2 * k].round() as u32));
                }
            }
            let lse = merge_lse_shards(&shards);
            let gpu_lp = build_token_logprob_from_lse(probe_id, probe_l, &cands, lse, top_n);
            assert!(
                (gpu_lp.logprob - cpu_ref.logprob).abs() < 1e-5,
                "naive probe logprob mismatch: gpu={} cpu={}",
                gpu_lp.logprob,
                cpu_ref.logprob
            );
            assert_eq!(gpu_lp.top.len(), cpu_ref.top.len());
            for (g, c) in gpu_lp.top.iter().zip(&cpu_ref.top) {
                assert_eq!(g.0, c.0, "naive top_id mismatch");
                assert!((g.1 - c.1).abs() < 1e-5, "naive top_lp mismatch: gpu={} cpu={}", g.1, c.1);
            }
        }

        // ---- 2. gpu_glm53: glm53_log_softmax_stats_bf16 (2 rows x TP=2 incl. all-masked shard) ----
        {
            let k = crate::glm53::gpu::Glm53Kernels::global(&dev).unwrap();
            let rows_f32 = [&base_f32, &row1_f32];
            let probes = [probe_id as i32, probe_row1 as i32];
            let d_probes = dev.htod_sync_copy(&probes).unwrap();
            let mut h_st = vec![0.0f32; 2 * 2 * 4];
            for rank in 0..2usize {
                let mut bf = Vec::with_capacity(2 * vn);
                for row in &rows_f32 {
                    bf.extend(row[rank * vn..(rank + 1) * vn].iter().map(|&v| half::bf16::from_f32(v).to_bits()));
                }
                let d_log = dev.htod_sync_copy(&bf).unwrap();
                let d_out = dev.alloc_zeros::<f32>(2 * 2 * 4).unwrap();
                let mut a = crate::glm53::gpu::KArgs::new();
                a.v(*d_log.device_ptr())
                    .v(*d_probes.device_ptr())
                    .v(*d_out.device_ptr())
                    .v(2i32)
                    .v(vn as i32)
                    .v((rank * vn) as i32)
                    .v(rank as i32);
                k.launch("glm53_log_softmax_stats_bf16", (2, 1, 1), (256, 1, 1), 0, &mut a).unwrap();
                k.sync().unwrap();
                let h = dev.dtoh_sync_copy(&d_out).unwrap();
                h_st[rank * 8..(rank + 1) * 8].copy_from_slice(&h[rank * 8..(rank + 1) * 8]);
            }
            for (ri, (&row, &pid)) in rows_f32.iter().zip(&probes).enumerate() {
                let bf_full: Vec<half::bf16> = row.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let cpu_ref = compute_token_logprob_bf16(&bf_full, pid as u32, top_n);
                let shards = [(h_st[ri * 4], h_st[ri * 4 + 1]), (h_st[8 + ri * 4], h_st[8 + ri * 4 + 1])];
                let plogit = if h_st[ri * 4 + 3] > 0.5 { h_st[ri * 4 + 2] } else { h_st[8 + ri * 4 + 2] };
                let lse = merge_lse_shards(&shards);
                let gpu_lp = ((plogit as f64) - lse).min(0.0) as f32;
                assert!(
                    (gpu_lp - cpu_ref.logprob).abs() < 1e-5,
                    "glm53 row {ri} mismatch: gpu={gpu_lp} cpu={}",
                    cpu_ref.logprob
                );
            }
        }

        // ---- 3. gpu_kimi31: k31_log_softmax_stats_bf16 (2 rows x TP=2 incl. all-masked shard) ----
        {
            let k = crate::kimi31::gpu::Kimi31Kernels::global(&dev).unwrap();
            let rows_f32 = [&base_f32, &row1_f32];
            let probes = [probe_id as i32, probe_row1 as i32];
            let d_probes = dev.htod_sync_copy(&probes).unwrap();
            let mut h_st = vec![0.0f32; 2 * 2 * 4];
            for rank in 0..2usize {
                let mut bf = Vec::with_capacity(2 * vn);
                for row in &rows_f32 {
                    bf.extend(row[rank * vn..(rank + 1) * vn].iter().map(|&v| half::bf16::from_f32(v).to_bits()));
                }
                let d_log = dev.htod_sync_copy(&bf).unwrap();
                let d_out = dev.alloc_zeros::<f32>(2 * 4).unwrap();
                let mut a = crate::kimi31::gpu::KArgs::new();
                a.v(*d_log.device_ptr())
                    .v(*d_probes.device_ptr())
                    .v(*d_out.device_ptr())
                    .v(2i32)
                    .v(vn as i32)
                    .v((rank * vn) as i32);
                k.launch("k31_log_softmax_stats_bf16", (2, 1, 1), (256, 1, 1), 0, &mut a).unwrap();
                k.sync().unwrap();
                let h = dev.dtoh_sync_copy(&d_out).unwrap();
                h_st[rank * 8..(rank + 1) * 8].copy_from_slice(&h);
            }
            for (ri, (&row, &pid)) in rows_f32.iter().zip(&probes).enumerate() {
                let bf_full: Vec<half::bf16> = row.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let cpu_ref = compute_token_logprob_bf16(&bf_full, pid as u32, top_n);
                let shards = [(h_st[ri * 4], h_st[ri * 4 + 1]), (h_st[8 + ri * 4], h_st[8 + ri * 4 + 1])];
                let plogit = if h_st[ri * 4 + 3] > 0.5 { h_st[ri * 4 + 2] } else { h_st[8 + ri * 4 + 2] };
                let lse = merge_lse_shards(&shards);
                let gpu_lp = ((plogit as f64) - lse).min(0.0) as f32;
                assert!(
                    (gpu_lp - cpu_ref.logprob).abs() < 1e-5,
                    "kimi31 row {ri} mismatch: gpu={gpu_lp} cpu={}",
                    cpu_ref.logprob
                );
            }
        }

        // ---- 4. gpu_gemma4: g4_log_softmax_stats_f32 (TP=2 WITH softcap=30.0 AND softcap=0.0) ----
        {
            let k = crate::gemma4::gpu::G4Kernels::global(&dev).unwrap();
            let probes = [probe_id as i32, probe_row1 as i32];
            let d_probes = dev.htod_sync_copy(&probes).unwrap();
            let rows_f32 = [&base_f32, &row1_f32];
            for softcap in [0.0f32, 30.0f32] {
                let mut h_st = vec![0.0f32; 2 * 2 * 4];
                for rank in 0..2usize {
                    let mut sh = Vec::with_capacity(2 * vn);
                    for row in &rows_f32 {
                        sh.extend_from_slice(&row[rank * vn..(rank + 1) * vn]);
                    }
                    let d_log = dev.htod_sync_copy(&sh).unwrap();
                    let d_out = dev.alloc_zeros::<f32>(2 * 2 * 4).unwrap();
                    let mut a = crate::gemma4::gpu::KArgs::new();
                    a.v(*d_log.device_ptr())
                        .v(*d_probes.device_ptr())
                        .v(*d_out.device_ptr())
                        .v(2i32)
                        .v(vn as i32)
                        .v((rank * vn) as i32)
                        .v(rank as i32)
                        .v(softcap);
                    k.launch("g4_log_softmax_stats_f32", (2, 1, 1), (256, 1, 1), 0, &mut a).unwrap();
                    k.sync().unwrap();
                    let h = dev.dtoh_sync_copy(&d_out).unwrap();
                    h_st[rank * 8..(rank + 1) * 8].copy_from_slice(&h[rank * 8..(rank + 1) * 8]);
                }
                for (ri, (&row, &pid)) in rows_f32.iter().zip(&probes).enumerate() {
                    let capped: Vec<f32> = row
                        .iter()
                        .map(|&v| {
                            if !v.is_finite() || v <= -1.0e29 {
                                f32::NEG_INFINITY
                            } else if softcap > 0.0 {
                                (v / softcap).tanh() * softcap
                            } else {
                                v
                            }
                        })
                        .collect();
                    let cpu_ref = compute_token_logprob_f32(&capped, pid as u32, top_n);
                    let shards = [(h_st[ri * 4], h_st[ri * 4 + 1]), (h_st[8 + ri * 4], h_st[8 + ri * 4 + 1])];
                    let plogit = if h_st[ri * 4 + 3] > 0.5 { h_st[ri * 4 + 2] } else { h_st[8 + ri * 4 + 2] };
                    let lse = merge_lse_shards(&shards);
                    let gpu_lp = ((plogit as f64) - lse).min(0.0) as f32;
                    assert!(
                        (gpu_lp - cpu_ref.logprob).abs() < 1e-5,
                        "gemma4 softcap={softcap} row {ri} mismatch: gpu={gpu_lp} cpu={}",
                        cpu_ref.logprob
                    );
                }
            }
        }

        // ---- 5. gpu_ling32: ling32_log_softmax_stats_f32 + ling32_vp_topk64_packed (TP=2) ----
        {
            let k = crate::ling32::gpu::Ling32Kernels::global(&dev).unwrap();
            let rows_f32 = [&base_f32, &row1_f32];
            let probes = [probe_id as i32, probe_row1 as i32];
            let d_probes = dev.htod_sync_copy(&probes).unwrap();
            let mut h_tk = vec![0u32; 2 * 2 * 128];
            let mut h_st = vec![0.0f32; 2 * 2 * 4];
            for rank in 0..2usize {
                let mut sh = Vec::with_capacity(2 * vn);
                for row in &rows_f32 {
                    sh.extend_from_slice(&row[rank * vn..(rank + 1) * vn]);
                }
                let d_log = dev.htod_sync_copy(&sh).unwrap();
                let d_tk = dev.alloc_zeros::<u32>(2 * 2 * 128).unwrap();
                let mut atk = crate::ling32::gpu::KArgs::new();
                atk.v(*d_log.device_ptr())
                    .v(*d_tk.device_ptr())
                    .v(2i32)
                    .v(vn as i32)
                    .v((rank * vn) as i32)
                    .v(rank as i32);
                k.launch("ling32_vp_topk64_packed", (2, 1, 1), (256, 1, 1), 0, &mut atk).unwrap();
                k.sync().unwrap();
                let h = dev.dtoh_sync_copy(&d_tk).unwrap();
                h_tk[rank * 256..(rank + 1) * 256].copy_from_slice(&h[rank * 256..(rank + 1) * 256]);

                let d_st = dev.alloc_zeros::<f32>(2 * 2 * 4).unwrap();
                let mut ast = crate::ling32::gpu::KArgs::new();
                ast.v(*d_log.device_ptr())
                    .v(*d_probes.device_ptr())
                    .v(*d_st.device_ptr())
                    .v(2i32)
                    .v(vn as i32)
                    .v((rank * vn) as i32)
                    .v(rank as i32);
                k.launch("ling32_log_softmax_stats_f32", (2, 1, 1), (256, 1, 1), 0, &mut ast).unwrap();
                k.sync().unwrap();
                let hs = dev.dtoh_sync_copy(&d_st).unwrap();
                h_st[rank * 8..(rank + 1) * 8].copy_from_slice(&hs[rank * 8..(rank + 1) * 8]);
            }
            for (ri, (&row, &pid)) in rows_f32.iter().zip(&probes).enumerate() {
                let cpu_ref = compute_token_logprob_f32(row, pid as u32, top_n);
                let mut shards = Vec::new();
                let mut plogit = f32::NEG_INFINITY;
                let mut cands = Vec::new();
                for r in 0..2 {
                    let sb = (r * 2 + ri) * 4;
                    shards.push((h_st[sb], h_st[sb + 1]));
                    if h_st[sb + 3] > 0.5 {
                        plogit = h_st[sb + 2];
                    }
                    let tb = (r * 2 + ri) * 128;
                    for j in 0..64 {
                        let v = f32::from_bits(h_tk[tb + j]);
                        let id = h_tk[tb + 64 + j];
                        if id != u32::MAX && v.is_finite() && v > -1.0e29 {
                            cands.push((v, id));
                        }
                    }
                }
                let lse = merge_lse_shards(&shards);
                let gpu_lp = build_token_logprob_from_lse(pid as u32, plogit, &cands, lse, top_n);
                assert!((gpu_lp.logprob - cpu_ref.logprob).abs() < 1e-5, "ling32 row {ri} probe mismatch");
                assert_eq!(gpu_lp.top.len(), cpu_ref.top.len());
                for (g, c) in gpu_lp.top.iter().zip(&cpu_ref.top) {
                    assert_eq!(g.0, c.0, "ling32 row {ri} top_id mismatch");
                    assert!((g.1 - c.1).abs() < 1e-5, "ling32 row {ri} top_lp mismatch");
                }
            }
        }

        // ---- 6. gpu_dsv41: d41_log_softmax_top21 (TP=2 + suppress_eos stop_ids + all-masked shard) ----
        {
            crate::dsv41::gpu::load_module(&dev).unwrap();
            let cs = crate::gpu::fork_blocking_stream(&dev);
            let stop_ids = [7i32, 520, -1, -1]; // mask BOTH tied peak tokens when suppress_eos=1!
            for (label, row, pid, sup) in [
                ("unsuppressed", &base_f32, probe_id, 0i32),
                ("suppressed_eos", &base_f32, probe_id, 1i32),
                ("all_masked_rank1", &row1_f32, probe_row1, 0i32),
            ] {
                let mut ref_row = row.clone();
                if sup != 0 {
                    for &sid in &stop_ids {
                        if sid >= 0 {
                            ref_row[sid as usize] = f32::NEG_INFINITY;
                        }
                    }
                }
                let cpu_ref = compute_token_logprob_f32(&ref_row, pid, top_n);
                let mut shards = Vec::new();
                let mut plogit = f32::NEG_INFINITY;
                let mut cands = Vec::new();
                for rank in 0..2usize {
                    let d_row = dev.htod_sync_copy(&row[rank * vn..(rank + 1) * vn]).unwrap();
                    let d_out = dev.alloc_zeros::<f32>(48).unwrap();
                    let a = crate::dsv41::gpu::dspark::LogprobArgs {
                        row: *d_row.device_ptr(),
                        out: *d_out.device_ptr(),
                        vlocal: vn as i32,
                        v0: (rank * vn) as i32,
                        probe_id: pid as i32,
                        top_n: top_n as i32,
                        suppress_eos: sup,
                        pad: 0,
                        stop_ids,
                    };
                    crate::dsv41::gpu::launch_args("d41_log_softmax_top21", (1, 1, 1), (256, 1, 1), 0, cs.stream as u64, &a).unwrap();
                    dev.synchronize().unwrap();
                    let h = dev.dtoh_sync_copy(&d_out).unwrap();
                    shards.push((h[0], h[1]));
                    if h[3] > 0.5 {
                        plogit = h[2];
                    }
                    let kf = (h[4].to_bits() as i32).clamp(0, 21) as usize;
                    for j in 0..kf {
                        cands.push((h[6 + 2 * j], h[7 + 2 * j].to_bits()));
                    }
                }
                let lse = merge_lse_shards(&shards);
                let gpu_lp = build_token_logprob_from_lse(pid, plogit, &cands, lse, top_n);
                assert!(
                    (gpu_lp.logprob - cpu_ref.logprob).abs() < 1e-5,
                    "dsv41 {label} probe mismatch: gpu={} cpu={}",
                    gpu_lp.logprob,
                    cpu_ref.logprob
                );
                assert_eq!(gpu_lp.top.len(), cpu_ref.top.len(), "dsv41 {label} top len");
                for (g, c) in gpu_lp.top.iter().zip(&cpu_ref.top) {
                    assert_eq!(g.0, c.0, "dsv41 {label} top_id mismatch");
                    assert!((g.1 - c.1).abs() < 1e-5, "dsv41 {label} top_lp mismatch");
                }
            }
        }
    }
}
