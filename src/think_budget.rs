//! THINKBUDGET1: a per-request thinking budget, compatible with vLLM's `thinking_token_budget`.
//!
//! A request may cap how many tokens the model spends inside its reasoning block. When the cap is
//! reached, the server ends the reasoning itself by emitting the model's end-of-thinking marker
//! (`</think>` for the Qwen family) and the model then writes its answer. Opt-in: a request
//! without the field is served exactly as before.
//!
//! The semantics follow vLLM 0.29 (`vllm/v1/sample/thinking_budget_state.py`, `sampling_params.py`):
//! - field `thinking_token_budget`: a non-negative integer, or `-1` = unlimited; anything else is a
//!   400 with vLLM's message;
//! - reasoning tokens are counted from the LAST start marker: tokens after it in the prompt count
//!   (the thinking-on generation prompt `<think>\n` contributes one), then every generated token
//!   until an end marker;
//! - the token that would be reasoning token number `budget + 1` is replaced by the end sequence
//!   (one token per step for a multi-token sequence); so exactly `budget` reasoning tokens precede
//!   the forced end;
//! - a natural end marker before the budget leaves the request alone; a later start marker opens a
//!   new reasoning block with a fresh count;
//! - a prompt that is not inside a reasoning block (thinking off) is never touched.
//! vLLM forces through the logits; the schedulers here force host-side (the speculative depth is
//! clamped at the budget, and the boundary token of a plain step is replaced before the model
//! consumes it), which emits the same token sequence.

/// vLLM's validation message, verbatim.
pub const INVALID: &str = "`thinking_token_budget` must be a non-negative integer or -1 for unlimited.";

/// Deserialize `thinking_token_budget` with vLLM's rule: absent / null / -1 = None (unlimited);
/// an integer >= 0 = Some(n); a bool, a float, a string, or an integer below -1 = error.
pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    use serde::Deserialize;
    let v = Option::<serde_json::Value>::deserialize(d)?;
    parse_value(v.as_ref()).map_err(serde::de::Error::custom)
}

/// The rule behind `deserialize`, on a JSON value (None = field absent or null).
pub fn parse_value(v: Option<&serde_json::Value>) -> Result<Option<usize>, &'static str> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let serde_json::Value::Number(n) = v else { return Err(INVALID) };
    if let Some(u) = n.as_u64() {
        return usize::try_from(u).map(Some).map_err(|_| INVALID);
    }
    match n.as_i64() {
        Some(-1) => Ok(None),
        _ => Err(INVALID), // a float, or an integer below -1
    }
}

/// Minimum effective `max_tokens` required for `--cognitive-max-think` to activate.
/// Requests with smaller `max_tokens` are skipped so short outputs stay completely untouched.
pub const COGNITIVE_MIN_MAX_TOKENS: usize = 500;

/// Soft wrap-up threshold as a percentage of the resolved thinking budget (85%).
pub const COGNITIVE_SOFT_WRAPUP_PCT: usize = 85;

/// Visible first-person wrap-up nudge injected at ~85% of the resolved thinking budget
/// (boundary-deferred to the next clean paragraph/sentence break when `RegimeVocab` is active).
pub const COGNITIVE_SOFT_WRAPUP_NUDGE: &str =
    "\n\nI've spent a lot of reasoning space here — let me finish the key remaining check and wrap up cleanly.\n\n";
pub const COGNITIVE_SOFT_WRAPUP_NUDGE_PARA: &str =
    "I've spent a lot of reasoning space here — let me finish the key remaining check and wrap up cleanly.\n\n";
pub const COGNITIVE_SOFT_WRAPUP_NUDGE_FENCE: &str =
    "\n```\n\nI've spent a lot of reasoning space here — let me finish the key remaining check and wrap up cleanly.\n\n";

/// Maximum tokens `%N` soft wrap-up will defer past 85% to exit a sentence/list/code fence cleanly.
pub const COGNITIVE_SOFT_MAX_DEFER: usize = 384;
const COGNITIVE_SOFT_ALLOW_SENTENCE_AT: usize = 16;
const COGNITIVE_SOFT_ALLOW_LINE_AT: usize = 96;

/// Number of single-token answer steps kept immediately after a forced close so any immediate
/// `<think>` reopen attempt is caught before KV commit and SSE emission across all families.
pub const COGNITIVE_POST_CLOSE_GUARD: usize = 8;

/// Server-wide opt-in cognitive reasoning-length limiter (`--cognitive-max-think <off|%N|N>`).
///
/// Defaults to `Off` (zero interception, zero overhead, existing per-request
/// `thinking_token_budget` left untouched). When active (`Pct` or `Abs`), replaces API
/// thinking-budget parameters with this policy for every request whose effective `max_tokens`
/// is at least `COGNITIVE_MIN_MAX_TOKENS` (500) and whose thinking mode is enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CognitiveMaxThink {
    #[default]
    Off,
    /// Percentage (`1..=95`) of the request's effective `max_tokens`.
    Pct(u8),
    /// Fixed absolute reasoning-token cap (`>= 1`).
    Abs(usize),
}

impl CognitiveMaxThink {
    /// Parse `--cognitive-max-think`: `off` | `%1..=%95` (also accepts `1%..=95%`) | positive integer.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let low = s.to_ascii_lowercase();
        if matches!(low.as_str(), "" | "off" | "false" | "none") {
            return Ok(Self::Off);
        }
        let pct_str = if let Some(rest) = s.strip_prefix('%') {
            Some(rest)
        } else {
            s.strip_suffix('%')
        };
        if let Some(num) = pct_str {
            if num.contains('%') || num.is_empty() {
                return Err(format!(
                    "--cognitive-max-think percentage must be %1..=%95 (got '{raw}')"
                ));
            }
            let p: u8 = num.parse().map_err(|_| {
                format!("--cognitive-max-think percentage must be %1..=%95 (got '{raw}')")
            })?;
            if !(1..=95).contains(&p) {
                return Err(format!(
                    "--cognitive-max-think percentage must be %1..=%95 (got '{raw}')"
                ));
            }
            return Ok(Self::Pct(p));
        }
        let n: usize = s.parse().map_err(|_| {
            format!(
                "--cognitive-max-think must be off, %1..=%95, or a positive integer (got '{raw}')"
            )
        })?;
        if n == 0 {
            return Err(format!(
                "--cognitive-max-think must be off, %1..=%95, or a positive integer >= 1 (got '{raw}')"
            ));
        }
        Ok(Self::Abs(n))
    }

    /// Validate and canonicalize `--cognitive-max-think` at CLI parse time.
    pub fn canonical_text(raw: &str) -> Result<String, String> {
        match Self::parse(raw)? {
            Self::Off => Ok("off".to_string()),
            Self::Pct(p) => Ok(format!("%{p}")),
            Self::Abs(n) => Ok(n.to_string()),
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Read the active process setting from `crate::opts` (`Off` when unset).
    #[inline]
    pub fn from_opts() -> Self {
        match crate::opts::var(crate::opt!("cognitive-max-think")) {
            Ok(raw) => Self::parse(&raw).unwrap_or(Self::Off),
            Err(_) => Self::Off,
        }
    }

    /// Resolve the effective thinking token budget for one request.
    ///
    /// - `Off`: returns `api_budget` untouched (exact legacy behavior, zero disruption).
    /// - `Pct(p)` / `Abs(n)`: ignores `api_budget`; skips completely (`None`) if
    ///   `!thinking_enabled` or `effective_max_tokens < COGNITIVE_MIN_MAX_TOKENS`.
    #[inline]
    pub fn resolve_budget(
        self,
        effective_max_tokens: usize,
        api_budget: Option<usize>,
        thinking_enabled: bool,
    ) -> Option<usize> {
        match self {
            Self::Off => api_budget,
            Self::Pct(p) => {
                if !thinking_enabled || effective_max_tokens < COGNITIVE_MIN_MAX_TOKENS {
                    return None;
                }
                let cap = ((effective_max_tokens as u64) * (p as u64) / 100).max(1) as usize;
                Some(cap)
            }
            Self::Abs(n) => {
                if !thinking_enabled || effective_max_tokens < COGNITIVE_MIN_MAX_TOKENS {
                    return None;
                }
                Some(n)
            }
        }
    }
}

/// Resolve a request's thinking budget using the server's `--cognitive-max-think` and
/// `--cognitive-anti-spin` policies.
/// When both are `off` (default), returns `api_budget` completely untouched.
/// When `--cognitive-anti-spin on` is active and no explicit ceiling applies (and `thinking_enabled`
/// is true with `effective_max_tokens >= ANTI_SPIN_MIN_MAX_TOKENS`), returns
/// `Some(ANTI_SPIN_UNLIMITED_BUDGET)` so the universal `ThinkBudget` loop runs the dual-mode
/// anti-spin monitor without imposing any hard token ceiling.
#[inline]
pub fn resolve_request_budget(
    effective_max_tokens: usize,
    api_budget: Option<usize>,
    thinking_enabled: bool,
) -> Option<usize> {
    let base = CognitiveMaxThink::from_opts().resolve_budget(
        effective_max_tokens,
        api_budget,
        thinking_enabled,
    );
    if base.is_some() {
        return base;
    }
    if crate::anti_spin::AntiSpinMode::from_opts().is_active()
        && thinking_enabled
        && effective_max_tokens >= crate::anti_spin::ANTI_SPIN_MIN_MAX_TOKENS
    {
        crate::anti_spin::log_startup_once();
        return Some(crate::anti_spin::ANTI_SPIN_UNLIMITED_BUDGET);
    }
    None
}

/// `u64` convenience wrapper around `resolve_request_budget`.
#[inline]
pub fn resolve_request_budget_u64(
    effective_max_tokens: usize,
    api_budget: Option<u64>,
    thinking_enabled: bool,
) -> Option<u64> {
    resolve_request_budget(
        effective_max_tokens,
        api_budget.and_then(|v| usize::try_from(v).ok()),
        thinking_enabled,
    )
    .map(|v| v as u64)
}

/// True on standalone servers and TP head ranks; false on `--node` TP workers so multi-node
/// clusters do not emit duplicate `[think-budget]` console lines.
#[inline]
fn should_log_cognitive() -> bool {
    static IS_HEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_HEAD.get_or_init(|| !std::env::args().any(|a| a == "--node"))
}

/// The reasoning markers of a model: the start sequence that opens a reasoning block, the end
/// sequence that closes it naturally, and the sequence the server forces at the budget.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Markers {
    pub start: Vec<u32>,
    pub end: Vec<u32>,
    pub force: Vec<u32>,
    /// Pre-encoded visible wrap-up nudge tokens (populated only when `--cognitive-max-think` is active).
    #[serde(default)]
    pub soft_wrapup: Vec<u32>,
    /// Paragraph-break variant (no leading `\n\n`) used when the preceding token already ended `\n\n`.
    #[serde(default)]
    pub soft_wrapup_para: Vec<u32>,
    /// Fence-closing variant (`\n```\n\n...`) used if a hard deferral cap arrives inside a code block.
    #[serde(default)]
    pub soft_wrapup_fence: Vec<u32>,
    /// Single replacement token (`\n`) substituted when blocking `<think>` reopen after a forced close.
    #[serde(default)]
    pub reopen_replace: Option<u32>,
    /// Pre-encoded dual-mode anti-spin nudges & phrase patterns (populated only when `--cognitive-anti-spin on`).
    #[serde(default)]
    pub anti_spin: crate::anti_spin::AntiSpinTokens,
    /// Precomputed deterministic structural regime LUT (populated when cognitive flags are active).
    #[serde(default)]
    pub regime_vocab: crate::regime::RegimeVocab,
}

/// vLLM's `--reasoning-config` (the keys the thinking budget reads): `reasoning_start_str` and
/// `reasoning_end_str`, both optional; absent = the model's `<think>` / `</think>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReasoningCfg {
    pub start_str: Option<String>,
    pub end_str: Option<String>,
}

impl ReasoningCfg {
    /// Parse the flag's JSON object. Unknown keys are ignored but reported (`notes`), so a vLLM
    /// launch line that also sets `reasoning_parser` still boots.
    pub fn parse(json: &str) -> Result<(Self, Vec<String>), String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| format!("not valid JSON ({e})"))?;
        let obj = v.as_object().ok_or_else(|| "must be a JSON object".to_string())?;
        let mut cfg = Self::default();
        let mut notes = Vec::new();
        for (k, val) in obj {
            let text = || val.as_str().map(str::to_string).ok_or_else(|| format!("`{k}` must be a string"));
            match k.as_str() {
                "reasoning_start_str" => cfg.start_str = Some(text()?).filter(|s| !s.is_empty()),
                "reasoning_end_str" => cfg.end_str = Some(text()?).filter(|s| !s.is_empty()),
                other => notes.push(format!("`{other}` is not used here (the reasoning parser is chosen by the model family)")),
            }
        }
        Ok((cfg, notes))
    }
}

/// THIS server's `--reasoning-config`, parsed once. A value that does not parse falls back to the
/// defaults with one clear line (AGENTS 1b-bis.8): a budgeted request still ends at `</think>`.
pub fn reasoning_cfg() -> &'static ReasoningCfg {
    static CFG: std::sync::OnceLock<ReasoningCfg> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let Ok(raw) = crate::opts::var(crate::opt!("reasoning-config")) else { return ReasoningCfg::default() };
        if raw.trim().is_empty() {
            return ReasoningCfg::default();
        }
        match ReasoningCfg::parse(&raw) {
            Ok((cfg, notes)) => {
                for n in notes {
                    crate::reprintln!("[serve] --reasoning-config: {n}");
                }
                cfg
            }
            Err(e) => {
                crate::reprintln!("[serve] --reasoning-config {e}: using the defaults (<think> / </think>) for thinking_token_budget");
                ReasoningCfg::default()
            }
        }
    })
}

impl Markers {
    /// The markers of a tokenizer whose vocabulary has `<think>` and `</think>` as SINGLE tokens
    /// (the Qwen 3.5 / 3.6 / 3.8 family). `encode` = the tokenizer's encode without special-token
    /// insertion. None = the model has no such markers (the budget cannot apply: a multi-piece
    /// encoding of the literal text would match ordinary prose). `cfg` may override the start
    /// sequence and the forced text; a forced text that does not contain the end marker would never
    /// close the reasoning, so it falls back to the bare marker (said once).
    pub fn from_encoder(encode: impl Fn(&str) -> Option<Vec<u32>>, cfg: &ReasoningCfg) -> Option<Self> {
        let think = encode("<think>")?;
        let end = encode("</think>")?;
        if think.len() != 1 || end.len() != 1 || think == end {
            return None;
        }
        let start = match cfg.start_str.as_deref() {
            Some(s) => encode(s).filter(|v| !v.is_empty()).unwrap_or(think),
            None => think,
        };
        let force = match cfg.end_str.as_deref() {
            Some(s) => match encode(s) {
                Some(v) if v.windows(end.len()).any(|w| w == end.as_slice()) => v,
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::reprintln!("[serve] --reasoning-config: reasoning_end_str does not contain the model's \
</think> marker, so it would never close the reasoning; the budget forces </think> alone"));
                    end.clone()
                }
            },
            None => end.clone(),
        };
        Some(
            Self::new(start, end, force).with_cognitive_tokens(&encode),
        )
    }

    /// Build markers from explicit start, end, and force sequences with cognitive fields empty.
    pub fn new(start: Vec<u32>, end: Vec<u32>, force: Vec<u32>) -> Self {
        Self {
            start,
            end,
            force,
            soft_wrapup: Vec::new(),
            soft_wrapup_para: Vec::new(),
            soft_wrapup_fence: Vec::new(),
            reopen_replace: None,
            anti_spin: crate::anti_spin::AntiSpinTokens::default(),
            regime_vocab: crate::regime::RegimeVocab::default(),
        }
    }

    /// Populate cognitive soft-wrap-up, anti-spin, structural regime LUT, and reopen-replacement
    /// tokens ONLY when `--cognitive-max-think` and/or `--cognitive-anti-spin` is active. Zero work
    /// when both are `off`.
    pub fn with_cognitive_tokens(mut self, encode: impl Fn(&str) -> Option<Vec<u32>>) -> Self {
        let max_think_on = CognitiveMaxThink::from_opts().is_active();
        let anti_spin_on = crate::anti_spin::AntiSpinMode::from_opts().is_active();
        if !max_think_on && !anti_spin_on {
            return self;
        }
        if max_think_on {
            self = self.populate_cognitive_tokens(&encode);
        } else {
            self = self.populate_reopen_replace(&encode);
        }
        if anti_spin_on && !self.anti_spin.is_populated() {
            self.anti_spin =
                crate::anti_spin::AntiSpinTokens::build_cached(&self.start, &self.end, &encode);
        }
        if self.regime_vocab.is_empty() {
            self.regime_vocab = crate::regime::RegimeVocab::from_encoder_cached(
                &self.start,
                &self.end,
                &encode,
            );
        }
        self
    }

    /// Upgrade `regime_vocab` to an exact full-vocabulary byte-level LUT (e.g. from
    /// `QwenTokenizer::vocab_pieces()`). Zero-cost no-op when cognitive flags are off.
    pub fn with_vocab_pieces(
        mut self,
        pieces: impl FnOnce() -> Vec<(u32, Vec<u8>)>,
    ) -> Self {
        let max_think_on = CognitiveMaxThink::from_opts().is_active();
        let anti_spin_on = crate::anti_spin::AntiSpinMode::from_opts().is_active();
        if !max_think_on && !anti_spin_on {
            return self;
        }
        self.regime_vocab = crate::regime::RegimeVocab::from_vocab_pieces_cached(pieces);
        self
    }

    /// Populate only the `\n` reopen-replacement token when absent.
    pub fn populate_reopen_replace(mut self, encode: impl Fn(&str) -> Option<Vec<u32>>) -> Self {
        if self.reopen_replace.is_none() {
            let start_last = self.start.last().copied();
            for cand in ["\n", " ", "."] {
                if let Some(v) = encode(cand) {
                    if let Some(&tok) = v.last() {
                        if Some(tok) != start_last {
                            self.reopen_replace = Some(tok);
                            break;
                        }
                    }
                }
            }
        }
        self
    }

    /// Unconditionally pre-encode the visible soft wrap-up nudge variants and `\n` reopen replacement token.
    pub fn populate_cognitive_tokens(mut self, encode: impl Fn(&str) -> Option<Vec<u32>>) -> Self {
        let safe_enc = |text: &str| -> Vec<u32> {
            let Some(v) = encode(text) else { return Vec::new() };
            let contains_end = !self.end.is_empty()
                && v.windows(self.end.len()).any(|w| w == self.end.as_slice());
            let contains_start = !self.start.is_empty()
                && v.windows(self.start.len()).any(|w| w == self.start.as_slice());
            if !v.is_empty() && !contains_end && !contains_start {
                v
            } else {
                Vec::new()
            }
        };
        if self.soft_wrapup.is_empty() {
            self.soft_wrapup = safe_enc(COGNITIVE_SOFT_WRAPUP_NUDGE);
        }
        if self.soft_wrapup_para.is_empty() {
            self.soft_wrapup_para = safe_enc(COGNITIVE_SOFT_WRAPUP_NUDGE_PARA);
        }
        if self.soft_wrapup_fence.is_empty() {
            self.soft_wrapup_fence = safe_enc(COGNITIVE_SOFT_WRAPUP_NUDGE_FENCE);
        }
        self.populate_reopen_replace(encode)
    }

    /// Build markers from explicit family start/end strings (e.g. Gemma-4's `<|channel>thought\n` /
    /// `<channel|>`), allowing multi-token start sequences while honoring `--reasoning-config`.
    pub fn from_pair(
        encode: impl Fn(&str) -> Option<Vec<u32>>,
        start_default: &str,
        end_default: &str,
        cfg: &ReasoningCfg,
    ) -> Option<Self> {
        let s0 = encode(start_default).filter(|v| !v.is_empty())?;
        let end = encode(end_default).filter(|v| !v.is_empty())?;
        if s0 == end {
            return None;
        }
        let start = match cfg.start_str.as_deref() {
            Some(s) => encode(s).filter(|v| !v.is_empty()).unwrap_or(s0),
            None => s0,
        };
        let force = match cfg.end_str.as_deref() {
            Some(s) => match encode(s) {
                Some(v) if v.windows(end.len()).any(|w| w == end.as_slice()) => v,
                _ => end.clone(),
            },
            None => end.clone(),
        };
        Some(Self::new(start, end, force).with_cognitive_tokens(&encode))
    }
}

/// One request's budget state. Every input is replicated state (the prompt, the emitted tokens,
/// the budget), so every TP rank that applies it at the same emission points reaches the same
/// decisions.
#[derive(Clone, Debug)]
pub struct ThinkBudget {
    budget: usize,
    markers: Markers,
    in_think: bool,
    /// reasoning tokens counted in the current block (prompt-side tokens after the start marker
    /// included)
    count: usize,
    /// Some(i) = forcing the end sequence; `i` = the index of the next forced token
    forcing: Option<usize>,
    /// the last few emitted tokens, for multi-token marker matching
    recent: Vec<u32>,
    /// end sequences forced so far (statistics and the per-request log)
    pub forced: usize,
    /// the reasoning-token count at which the last forced end began (log only)
    pub forced_at: Option<usize>,
    /// True iff created under active `--cognitive-max-think` mode (false when `off`).
    cognitive: bool,
    /// Reasoning-token count at which the visible 85% soft wrap-up nudge fires (`None` if disabled/skipped).
    soft_at: Option<usize>,
    /// True once the soft wrap-up nudge has started for this request.
    soft_sent: bool,
    /// True once boundary hunting for `soft_wrapup` found a clean boundary (injects on next step).
    soft_ready: bool,
    /// Selected soft wrap-up variant (`0` = break `\n\n`, `1` = para, `2` = fence-closing).
    soft_variant: u8,
    /// Boundary kind recorded when `soft_ready` latched (for clean `[think-budget]` logs).
    soft_boundary: crate::regime::BoundaryKind,
    /// Tokens deferred past `soft_at` before latching `soft_ready`.
    soft_defer_toks: usize,
    /// `Some(i)` = currently injecting the active soft wrap-up sequence visibly into `<think>`.
    soft_forcing: Option<usize>,
    /// True once a hard close has been forced in cognitive mode (blocks subsequent `<think>` reopen).
    hard_closed: bool,
    /// Remaining single-token answer steps guarded immediately after a forced close.
    post_close_guard: usize,
    /// Number of soft wrap-up nudges triggered on this request.
    pub soft_nudges: usize,
    /// Number of blocked `<think>` reopen attempts after a forced close.
    pub reopen_blocked: usize,
    /// Deterministic O(1)-per-token structural regime & clean-boundary FSM.
    regime: crate::regime::RegimeTracker,
    /// Optional dual-mode semantic spin-loop detector (`--cognitive-anti-spin on`).
    anti_spin: Option<crate::anti_spin::AntiSpinState>,
}

impl ThinkBudget {
    /// The state at the start of generation: inside a reasoning block iff the prompt's last start
    /// marker comes after its last end marker; the count = the prompt tokens after that start.
    ///
    /// Automatically engages cognitive two-stage mode when `--cognitive-max-think` is active,
    /// and dual-mode spin detection when `--cognitive-anti-spin on` is active.
    pub fn new(budget: usize, markers: Markers, prompt: &[u32]) -> Self {
        Self::new_with_options(
            budget,
            markers,
            prompt,
            CognitiveMaxThink::from_opts().is_active(),
            crate::anti_spin::AntiSpinMode::from_opts().is_active(),
        )
    }

    /// Explicit-mode constructor (`cognitive = false` = exact legacy mode; `true` = 85% visible
    /// soft wrap-up, hard close at 100%, post-close `<think>` reopen blocking, `[think-budget]` logs).
    pub fn new_with_cognitive(budget: usize, markers: Markers, prompt: &[u32], cognitive: bool) -> Self {
        Self::new_with_options(budget, markers, prompt, cognitive, false)
    }

    /// Full explicit-mode constructor controlling both `--cognitive-max-think` and `--cognitive-anti-spin`.
    pub fn new_with_options(
        budget: usize,
        markers: Markers,
        prompt: &[u32],
        cognitive: bool,
        anti_spin_on: bool,
    ) -> Self {
        let last_start = rfind(prompt, &markers.start);
        let last_end = rfind(prompt, &markers.end);
        let (in_think, count, prompt_think_tail) = match (last_start, last_end) {
            (Some(s), e) if e.map_or(true, |e| s > e) => {
                let tail = &prompt[s + markers.start.len()..];
                (true, tail.len(), tail)
            }
            _ => (false, 0, &[][..]),
        };
        let keep = markers.start.len().max(markers.end.len());
        let recent = prompt[prompt.len().saturating_sub(keep)..].to_vec();
        let has_cap = budget < crate::anti_spin::ANTI_SPIN_UNLIMITED_BUDGET;
        let soft_at = if has_cap && cognitive && !markers.soft_wrapup.is_empty() && budget >= 64 {
            let s = ((budget as u64) * (COGNITIVE_SOFT_WRAPUP_PCT as u64) / 100) as usize;
            let headroom = budget.saturating_sub(s);
            let rem_from_prompt = budget.saturating_sub(count);
            if s > 0
                && headroom >= markers.soft_wrapup.len() + 16
                && rem_from_prompt >= markers.soft_wrapup.len() + 8
            {
                Some(s)
            } else {
                None
            }
        } else {
            None
        };
        let mut regime = crate::regime::RegimeTracker::new();
        if !markers.regime_vocab.is_empty() && prompt_think_tail.len() > 1 {
            for &t in prompt_think_tail {
                regime.observe(t, &markers.regime_vocab);
            }
        }
        let anti_spin = if anti_spin_on && markers.anti_spin.is_populated() {
            Some(crate::anti_spin::AntiSpinState::new(
                &markers.anti_spin,
                prompt_think_tail,
                &markers.regime_vocab,
            ))
        } else {
            None
        };
        Self {
            budget,
            markers,
            in_think,
            count,
            forcing: None,
            recent,
            forced: 0,
            forced_at: None,
            cognitive,
            soft_at,
            soft_sent: false,
            soft_ready: false,
            soft_variant: 0,
            soft_boundary: crate::regime::BoundaryKind::None,
            soft_defer_toks: 0,
            soft_forcing: None,
            hard_closed: false,
            post_close_guard: 0,
            soft_nudges: 0,
            reopen_blocked: 0,
            regime,
            anti_spin,
        }
    }

    #[inline]
    pub fn is_unlimited_anti_spin(&self) -> bool {
        self.budget >= crate::anti_spin::ANTI_SPIN_UNLIMITED_BUDGET
    }

    #[inline]
    pub fn anti_spin_interventions(&self) -> usize {
        self.anti_spin.as_ref().map_or(0, |a| a.interventions)
    }

    /// The tokens this request may still emit before the next one must be forced: Some(0) = the
    /// next emitted token is forced or guarded (a speculative round must not run past it); None =
    /// the budget does not constrain the next round (not inside a reasoning block or unlimited idle).
    pub fn room(&self) -> Option<usize> {
        if self.forcing.is_some()
            || self.soft_forcing.is_some()
            || self.anti_spin.as_ref().is_some_and(|a| a.is_injecting())
        {
            Some(0)
        } else if self.in_think {
            let cap_room = if !self.is_unlimited_anti_spin() {
                if self.cognitive && !self.soft_sent {
                    if let Some(s) = self.soft_at {
                        Some(s.saturating_sub(self.count))
                    } else {
                        Some(self.budget.saturating_sub(self.count))
                    }
                } else {
                    Some(self.budget.saturating_sub(self.count))
                }
            } else {
                None
            };
            let spin_room = self.anti_spin.as_ref().and_then(|a| a.room(self.count));
            match (cap_room, spin_room) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        } else if (self.cognitive || self.anti_spin.is_some())
            && self.hard_closed
            && self.post_close_guard > 0
        {
            Some(0)
        } else {
            None
        }
    }

    /// Feed the token the model produced at the next position; returns the token to emit and
    /// whether a hard end marker was forced. Call it for EVERY emitted token, in order.
    pub fn filter(&mut self, t: u32) -> (u32, bool) {
        let block_reopen_mode = self.cognitive || self.anti_spin.is_some();
        if self.forcing.is_none()
            && self.in_think
            && !self.is_unlimited_anti_spin()
            && self.count >= self.budget
        {
            self.soft_forcing = None;
            if let Some(a) = self.anti_spin.as_mut() {
                a.cancel_pending();
            }
            self.forcing = Some(0);
            self.forced_at = Some(self.count);
            if self.cognitive && should_log_cognitive() {
                crate::reprintln!(
                    "[think-budget] hard_close at think={}/{} (forcing {}t end marker; blocking <think> reopen)",
                    self.count,
                    self.budget,
                    self.markers.force.len()
                );
            }
        }
        if let Some(i) = self.forcing {
            let f = self.markers.force[i];
            self.push_recent(f);
            if i + 1 >= self.markers.force.len() {
                self.forcing = None;
                self.in_think = false;
                self.count = 0;
                self.forced += 1;
                if let Some(a) = self.anti_spin.as_mut() {
                    a.cancel_pending();
                }
                if block_reopen_mode {
                    self.hard_closed = true;
                    self.post_close_guard = COGNITIVE_POST_CLOSE_GUARD;
                }
            } else {
                self.forcing = Some(i + 1);
            }
            return (f, true);
        }
        if self.in_think {
            let natural_close = would_end_with(&self.recent, t, &self.markers.end);
            let has_vocab = !self.markers.regime_vocab.is_empty();
            if let Some(a) = self.anti_spin.as_mut() {
                if let Some((tok_opt, force_end_next)) = a.step_inject(
                    self.count,
                    natural_close,
                    &self.markers.anti_spin,
                    &self.regime,
                    has_vocab,
                ) {
                    if let Some(f) = tok_opt {
                        self.push_recent(f);
                        self.count += 1;
                        if force_end_next {
                            self.soft_forcing = None;
                            self.forcing = Some(0);
                            self.forced_at = Some(self.count);
                        }
                        return (f, false);
                    } else if force_end_next {
                        self.soft_forcing = None;
                        self.forcing = Some(0);
                        self.forced_at = Some(self.count);
                        // Emit markers.force[0] immediately on this plain step.
                        let f = self.markers.force[0];
                        self.push_recent(f);
                        if self.markers.force.len() <= 1 {
                            self.forcing = None;
                            self.in_think = false;
                            self.count = 0;
                            self.forced += 1;
                            self.hard_closed = true;
                            self.post_close_guard = COGNITIVE_POST_CLOSE_GUARD;
                        } else {
                            self.forcing = Some(1);
                        }
                        return (f, true);
                    }
                }
            }
        }
        if self.cognitive && !self.is_unlimited_anti_spin() {
            if let Some(i) = self.soft_forcing {
                let (f, seq_len) = {
                    let seq = self.active_soft_seq();
                    (seq[i], seq.len())
                };
                self.push_recent(f);
                self.count += 1;
                if i + 1 >= seq_len {
                    self.soft_forcing = None;
                } else {
                    self.soft_forcing = Some(i + 1);
                }
                return (f, false);
            }
            if self.in_think && !self.soft_sent {
                let natural_close = would_end_with(&self.recent, t, &self.markers.end);
                if !natural_close {
                    if let Some(sat) = self.soft_at {
                        if self.count >= sat && !self.markers.soft_wrapup.is_empty() {
                            let has_vocab = !self.markers.regime_vocab.is_empty();
                            if !has_vocab {
                                self.soft_ready = true;
                                self.soft_variant = 0;
                                self.soft_boundary = crate::regime::BoundaryKind::None;
                                self.soft_defer_toks = 0;
                            } else if !self.soft_ready
                                && self.regime.boundary() == crate::regime::BoundaryKind::Paragraph
                            {
                                self.soft_ready = true;
                                self.soft_variant = if self.regime.last_was_para() { 1 } else { 0 };
                                self.soft_boundary = crate::regime::BoundaryKind::Paragraph;
                                self.soft_defer_toks = self.count.saturating_sub(sat);
                            }
                            if self.soft_ready {
                                self.soft_sent = true;
                                self.soft_ready = false;
                                self.soft_nudges += 1;
                                if let Some(a) = self.anti_spin.as_mut() {
                                    a.cancel_pending();
                                }
                                let (f, len) = {
                                    let seq = self.active_soft_seq();
                                    (seq[0], seq.len())
                                };
                                if should_log_cognitive() {
                                    crate::reprintln!(
                                        "[think-budget] soft_wrapup at think={}/{} (boundary={} defer={}t regime={} +{}t)",
                                        self.count,
                                        self.budget,
                                        self.soft_boundary.label(),
                                        self.soft_defer_toks,
                                        self.regime.regime().label(),
                                        len
                                    );
                                }
                                self.push_recent(f);
                                self.count += 1;
                                self.soft_forcing = if len > 1 { Some(1) } else { None };
                                return (f, false);
                            }
                        }
                    }
                }
            }
        }
        if block_reopen_mode && !self.in_think && self.hard_closed {
            self.post_close_guard = self.post_close_guard.saturating_sub(1);
            if would_end_with(&self.recent, t, &self.markers.start) {
                self.reopen_blocked += 1;
                let rep = self.markers.reopen_replace.unwrap_or(t);
                self.push_recent(rep);
                if should_log_cognitive() {
                    crate::reprintln!(
                        "[think-budget] blocked <think> reopen after forced close (attempt #{})",
                        self.reopen_blocked
                    );
                }
                return (rep, false);
            }
        }
        self.push_recent(t);
        if self.in_think {
            if self.recent.ends_with(&self.markers.end) {
                self.in_think = false; // a natural end: nothing to force
                self.soft_ready = false;
                if let Some(a) = self.anti_spin.as_mut() {
                    a.cancel_pending();
                }
                if !block_reopen_mode {
                    self.count = 0;
                }
            } else {
                self.count += 1;
                let has_vocab = !self.markers.regime_vocab.is_empty();
                if has_vocab {
                    self.regime.observe(t, &self.markers.regime_vocab);
                }
                // Check deferred soft-wrapup boundary hunt after emitting token `t` intact.
                if has_vocab
                    && self.cognitive
                    && !self.is_unlimited_anti_spin()
                    && !self.soft_sent
                    && !self.soft_ready
                {
                    if let Some(sat) = self.soft_at {
                        if self.count >= sat && !self.markers.soft_wrapup.is_empty() {
                            let waited = self.count.saturating_sub(sat);
                            let wrap_len = self
                                .markers
                                .soft_wrapup
                                .len()
                                .max(self.markers.soft_wrapup_fence.len());
                            let max_defer = COGNITIVE_SOFT_MAX_DEFER
                                .min(self.budget.saturating_sub(sat + wrap_len + 64));
                            let bnd = self.regime.boundary();
                            let accepted = match bnd {
                                crate::regime::BoundaryKind::Paragraph => true,
                                crate::regime::BoundaryKind::Sentence => {
                                    waited >= COGNITIVE_SOFT_ALLOW_SENTENCE_AT
                                }
                                crate::regime::BoundaryKind::LineEnd => {
                                    waited >= COGNITIVE_SOFT_ALLOW_LINE_AT
                                }
                                crate::regime::BoundaryKind::FenceLine => waited >= max_defer,
                                crate::regime::BoundaryKind::None => false,
                            };
                            if accepted || waited >= max_defer {
                                self.soft_ready = true;
                                self.soft_boundary = bnd;
                                self.soft_defer_toks = waited;
                                self.soft_variant = if self.regime.in_fence() {
                                    2 // fence-closing wrap-up
                                } else if self.regime.last_was_para() {
                                    1 // paragraph-clean wrap-up (no extra \n\n)
                                } else {
                                    0 // \n\n-prefixed wrap-up
                                };
                            }
                        }
                    }
                }
                if let Some(a) = self.anti_spin.as_mut() {
                    a.observe(
                        t,
                        self.count,
                        &self.markers.anti_spin,
                        &self.regime,
                        has_vocab,
                    );
                }
            }
        } else if self.recent.ends_with(&self.markers.start) {
            if !(block_reopen_mode && self.hard_closed) {
                self.in_think = true; // a new reasoning block
                self.regime.reset();
                self.soft_ready = false;
                if let Some(a) = self.anti_spin.as_mut() {
                    a.reset_block();
                }
                if !block_reopen_mode {
                    self.count = 0;
                }
            }
        }
        (t, false)
    }

    #[inline]
    fn active_soft_seq(&self) -> &[u32] {
        match self.soft_variant {
            1 if !self.markers.soft_wrapup_para.is_empty() => &self.markers.soft_wrapup_para,
            2 if !self.markers.soft_wrapup_fence.is_empty() => &self.markers.soft_wrapup_fence,
            _ => &self.markers.soft_wrapup,
        }
    }

    pub fn is_cognitive(&self) -> bool {
        self.cognitive
    }

    pub fn is_hard_closed(&self) -> bool {
        self.hard_closed
    }

    pub fn think_count(&self) -> usize {
        self.count
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    fn push_recent(&mut self, t: u32) {
        self.recent.push(t);
        let keep = self.markers.start.len().max(self.markers.end.len());
        if self.recent.len() > keep {
            let cut = self.recent.len() - keep;
            self.recent.drain(..cut);
        }
    }
}

/// A serving path that does not enforce the budget: when a request carries one, it is served
/// WITHOUT it — counted (velogb10_thinking_budget_requests_total{disposition="unsupported"}) and
/// said once per boot (AGENTS 1b-bis.8: fall back, say so, never refuse). `path` names the path.
pub fn note_unsupported(budget: Option<usize>, path: &'static str) {
    if budget.is_none() {
        return;
    }
    crate::metrics::think_budget_unsupported();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::reprintln!("[serve] thinking_token_budget is not enforced on the {path} serving path yet: \
requests that send it run without a thinking budget (counted in velogb10_thinking_budget_requests_total; this line prints once per boot)"));
}

/// Clamp a round's emittable token count by the budget's room (None = unconstrained).
pub fn clamp_room(remaining: usize, room: Option<usize>) -> usize {
    room.map_or(remaining, |r| remaining.min(r))
}

/// Clamp a speculative draft count (excluding the 1 bonus token) by an optional ThinkBudget's room:
/// - `room == None`: unconstrained (`draft_cap`).
/// - `room == Some(0)`: returns `0` (run a plain 1-token step so the closing token can be forced without KV rollback).
/// - `room == Some(r)` (`r >= 1`): returns `draft_cap.min(r - 1)` so the round emits at most `r` tokens.
#[inline]
pub fn clamp_drafts(draft_cap: usize, tb: Option<&ThinkBudget>) -> usize {
    match tb.and_then(|b| b.room()) {
        None => draft_cap,
        Some(0) => 0,
        Some(r) => draft_cap.min(r.saturating_sub(1)),
    }
}

/// Filter one emitted token through an optional ThinkBudget and record forced-end metrics.
#[inline]
pub fn filter_tok(tb: &mut Option<ThinkBudget>, tok: u32) -> u32 {
    let Some(b) = tb.as_mut() else { return tok };
    let (out, forced) = b.filter(tok);
    if forced {
        crate::metrics::think_budget_forced();
    }
    out
}

fn rfind(hay: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).rev().find(|&i| &hay[i..i + needle.len()] == needle)
}

#[inline]
fn would_end_with(recent: &[u32], next: u32, needle: &[u32]) -> bool {
    let n = needle.len();
    if n == 0 || needle[n - 1] != next {
        return false;
    }
    if n == 1 {
        return true;
    }
    let need_prev = n - 1;
    recent.len() >= need_prev && &recent[recent.len() - need_prev..] == &needle[..need_prev]
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u32 = 248068; // <think>
    const E: u32 = 248069; // </think>
    const NL: u32 = 198;

    fn qwen() -> Markers {
        Markers::new(vec![S], vec![E], vec![E])
    }

    /// The Qwen3.8 thinking-on generation prompt ends `<think>` `\n`: inside, one token counted.
    fn think_prompt() -> Vec<u32> {
        vec![1, 2, 3, S, NL]
    }

    /// Run generation: the model would emit `model` (index i at step i); returns what is emitted.
    fn run(tb: &mut ThinkBudget, model: &[u32]) -> Vec<u32> {
        model.iter().map(|&t| tb.filter(t).0).collect()
    }

    #[test]
    fn parse_follows_vllm() {
        use serde_json::json;
        assert_eq!(parse_value(None), Ok(None));
        assert_eq!(parse_value(Some(&json!(null))), Ok(None));
        assert_eq!(parse_value(Some(&json!(-1))), Ok(None));
        assert_eq!(parse_value(Some(&json!(0))), Ok(Some(0)));
        assert_eq!(parse_value(Some(&json!(1024))), Ok(Some(1024)));
        for bad in [json!(-2), json!(-100), json!(1.5), json!(2.0), json!(true), json!("5"), json!([1])] {
            assert_eq!(parse_value(Some(&bad)), Err(INVALID), "{bad}");
        }
    }

    #[test]
    fn markers_need_single_tokens() {
        let enc = |s: &str| Some(match s { "<think>" => vec![S], "</think>" => vec![E], _ => vec![] });
        assert_eq!(Markers::from_encoder(enc, &ReasoningCfg::default()), Some(qwen()));
        // a model without the added tokens: the literal text splits into BPE pieces -> no markers
        let pieces = |s: &str| Some(if s.starts_with("</") { vec![27, 14, 26266, 29] } else { vec![27, 26266, 29] });
        assert_eq!(Markers::from_encoder(pieces, &ReasoningCfg::default()), None);
    }

    #[test]
    fn exactly_budget_reasoning_tokens_then_the_forced_end() {
        // budget 4: the prompt's "\n" is reasoning token 1, so 3 generated ones, then </think>
        let mut tb = ThinkBudget::new(4, qwen(), &think_prompt());
        assert_eq!(tb.room(), Some(3));
        let out = run(&mut tb, &[10, 11, 12, 13, 14, 15]);
        assert_eq!(out, vec![10, 11, 12, E, 14, 15], "token 4 of the model's stream is replaced by </think>");
        assert_eq!((tb.forced, tb.forced_at, tb.in_think()), (1, Some(4), false));
        assert_eq!(tb.room(), None, "after the end the answer is unconstrained");
    }

    #[test]
    fn budget_zero_and_one_force_the_first_token() {
        // vLLM: budget - prompt-side count <= 0 -> the first generated token is the end
        for b in [0, 1] {
            let mut tb = ThinkBudget::new(b, qwen(), &think_prompt());
            assert_eq!(tb.room(), Some(0), "budget {b}");
            assert_eq!(run(&mut tb, &[10, 11]), vec![E, 11], "budget {b}");
        }
    }

    #[test]
    fn a_natural_end_before_the_budget_is_left_alone() {
        let mut tb = ThinkBudget::new(100, qwen(), &think_prompt());
        assert_eq!(run(&mut tb, &[10, E, 20, 21]), vec![10, E, 20, 21]);
        assert_eq!((tb.forced, tb.in_think(), tb.room()), (0, false, None));
    }

    #[test]
    fn thinking_off_prompts_are_never_touched() {
        // the thinking-off template: <think>\n\n</think>\n\n
        let mut tb = ThinkBudget::new(0, qwen(), &[1, S, 271, E, 271]);
        assert_eq!(tb.room(), None);
        assert_eq!(run(&mut tb, &[10, 11, 12]), vec![10, 11, 12]);
        // a raw completion prompt with no markers at all
        let mut tb = ThinkBudget::new(0, qwen(), &[1, 2, 3]);
        assert_eq!(run(&mut tb, &[10, 11]), vec![10, 11]);
    }

    #[test]
    fn a_new_block_after_the_end_gets_a_fresh_budget() {
        let mut tb = ThinkBudget::new(2, qwen(), &think_prompt()); // 1 counted in the prompt
        let out = run(&mut tb, &[10, 99, 20, S, 30, 31, 32]);
        assert_eq!(out, vec![10, E, 20, S, 30, 31, E], "second block: 2 reasoning tokens, then forced");
        assert_eq!(tb.forced, 2);
    }

    #[test]
    fn multi_token_end_sequences_are_forced_one_per_step() {
        let m = Markers::new(vec![7, 8], vec![5, 6], vec![5, 6]);
        let mut tb = ThinkBudget::new(2, m, &[1, 7, 8]);
        assert_eq!(tb.room(), Some(2));
        let out: Vec<u32> = [10, 11, 12, 13, 14].iter().map(|&t| tb.filter(t).0).collect();
        assert_eq!(out, vec![10, 11, 5, 6, 14]);
        assert_eq!(tb.room(), None);
        // a natural two-token end
        let mut tb = ThinkBudget::new(50, Markers::new(vec![7, 8], vec![5, 6], vec![5, 6]), &[1, 7, 8]);
        let out: Vec<u32> = [10, 5, 6, 20].iter().map(|&t| tb.filter(t).0).collect();
        assert_eq!((out, tb.forced, tb.in_think()), (vec![10, 5, 6, 20], 0, false));
    }

    #[test]
    fn reasoning_config_follows_vllm() {
        let (c, notes) = ReasoningCfg::parse(r#"{"reasoning_end_str": "\n\nOK, answering now.\n</think>\n\n", "reasoning_parser": "qwen3"}"#).unwrap();
        assert_eq!(c.end_str.as_deref(), Some("\n\nOK, answering now.\n</think>\n\n"));
        assert_eq!((c.start_str, notes.len()), (None, 1), "reasoning_parser is reported, not fatal");
        assert!(ReasoningCfg::parse("[1]").is_err() && ReasoningCfg::parse("{").is_err());
        assert!(ReasoningCfg::parse(r#"{"reasoning_end_str": 5}"#).is_err());
        // a transition phrase is forced token by token, then the reasoning is closed
        let enc = |s: &str| Some(match s { "<think>" => vec![S], "</think>" => vec![E], "Done.</think>" => vec![40, 41, E], "no marker" => vec![40, 41], _ => vec![] });
        let cfg = ReasoningCfg { start_str: None, end_str: Some("Done.</think>".into()) };
        let m = Markers::from_encoder(enc, &cfg).unwrap();
        assert_eq!(m.force, vec![40, 41, E]);
        let mut tb = ThinkBudget::new(3, m, &think_prompt());
        assert_eq!(run(&mut tb, &[10, 11, 12, 13, 14, 15]), vec![10, 11, 40, 41, E, 15]);
        assert_eq!((tb.forced, tb.in_think()), (1, false));
        // a forced text without </think> would never close the reasoning: the bare marker instead
        let cfg = ReasoningCfg { start_str: None, end_str: Some("no marker".into()) };
        assert_eq!(Markers::from_encoder(enc, &cfg).unwrap().force, vec![E]);
    }

    #[test]
    fn room_matches_the_round_clamp() {
        // a scheduler that emits at most room() tokens per round never forces mid-round
        let mut tb = ThinkBudget::new(10, qwen(), &think_prompt());
        let mut emitted = Vec::new();
        let mut step = 0u32;
        while emitted.len() < 14 {
            let room = clamp_room(64, tb.room());
            let width = room.clamp(1, 4); // room 0 -> a plain step of 1
            for j in 0..width {
                let (t, forced) = tb.filter(1000 + step);
                assert!(!forced || j == 0, "a forced token is always the first of its round");
                emitted.push(t);
                step += 1;
            }
        }
        let end_at = emitted.iter().position(|&t| t == E).unwrap();
        assert_eq!(end_at, 9, "1 prompt-side + 9 generated reasoning tokens = the budget of 10");
    }

    #[test]
    fn from_pair_and_clamp_drafts_exact() {
        let enc = |s: &str| match s {
            "<|channel>thought\n" => Some(vec![50, 51, 52]),
            "<channel|>" => Some(vec![53]),
            _ => None,
        };
        let m = Markers::from_pair(enc, "<|channel>thought\n", "<channel|>", &ReasoningCfg::default()).unwrap();
        assert_eq!(m.start, vec![50, 51, 52]);
        assert_eq!(m.end, vec![53]);
        assert_eq!(m.force, vec![53]);

        // Prompt ends right at "<|channel>thought\n": 0 prompt-side reasoning tokens counted.
        let mut tb = Some(ThinkBudget::new(4, m, &[1, 2, 50, 51, 52]));
        assert_eq!(clamp_drafts(15, tb.as_ref()), 3); // 3 drafts + 1 bonus = 4 max
        for i in 0..4u32 {
            assert_eq!(filter_tok(&mut tb, 100 + i), 100 + i);
        }
        assert_eq!(clamp_drafts(15, tb.as_ref()), 0); // budget exhausted -> plain step
        assert_eq!(filter_tok(&mut tb, 999), 53);     // forced <channel|>
        assert_eq!(clamp_drafts(15, tb.as_ref()), 15); // outside think -> unconstrained
    }

    #[test]
    fn cognitive_max_think_parse_and_canonical() {
        assert_eq!(CognitiveMaxThink::parse("off"), Ok(CognitiveMaxThink::Off));
        assert_eq!(CognitiveMaxThink::parse("OFF"), Ok(CognitiveMaxThink::Off));
        assert_eq!(CognitiveMaxThink::parse("none"), Ok(CognitiveMaxThink::Off));
        assert_eq!(CognitiveMaxThink::parse("%75"), Ok(CognitiveMaxThink::Pct(75)));
        assert_eq!(CognitiveMaxThink::parse("75%"), Ok(CognitiveMaxThink::Pct(75)));
        assert_eq!(CognitiveMaxThink::parse("%1"), Ok(CognitiveMaxThink::Pct(1)));
        assert_eq!(CognitiveMaxThink::parse("%95"), Ok(CognitiveMaxThink::Pct(95)));
        assert_eq!(CognitiveMaxThink::parse("10000"), Ok(CognitiveMaxThink::Abs(10000)));
        assert_eq!(CognitiveMaxThink::canonical_text("75%"), Ok("%75".to_string()));
        assert_eq!(CognitiveMaxThink::canonical_text("OFF"), Ok("off".to_string()));
        assert_eq!(CognitiveMaxThink::canonical_text("10000"), Ok("10000".to_string()));
        for bad in ["0", "-10", "%0", "%96", "%100", "%%75", "%75%", "abc", "12.5"] {
            assert!(CognitiveMaxThink::parse(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn cognitive_resolve_budget_precedence_and_500_floor() {
        // Off: exact passthrough of API budget (zero disruption).
        assert_eq!(CognitiveMaxThink::Off.resolve_budget(4096, Some(300), true), Some(300));
        assert_eq!(CognitiveMaxThink::Off.resolve_budget(100, Some(50), true), Some(50));
        assert_eq!(CognitiveMaxThink::Off.resolve_budget(4096, None, true), None);

        // Pct(75): ignores API budget, skips max_tokens < 500 and thinking_enabled == false.
        assert_eq!(CognitiveMaxThink::Pct(75).resolve_budget(499, Some(200), true), None);
        assert_eq!(CognitiveMaxThink::Pct(75).resolve_budget(500, Some(200), true), Some(375));
        assert_eq!(CognitiveMaxThink::Pct(75).resolve_budget(10000, Some(100), true), Some(7500));
        assert_eq!(CognitiveMaxThink::Pct(75).resolve_budget(10000, None, false), None);

        // Abs(10000): ignores API budget, skips max_tokens < 500 and thinking_enabled == false.
        assert_eq!(CognitiveMaxThink::Abs(10000).resolve_budget(499, Some(200), true), None);
        assert_eq!(CognitiveMaxThink::Abs(10000).resolve_budget(500, Some(200), true), Some(10000));
        assert_eq!(CognitiveMaxThink::Abs(10000).resolve_budget(65536, Some(50), true), Some(10000));
        assert_eq!(CognitiveMaxThink::Abs(10000).resolve_budget(65536, None, false), None);
    }

    #[test]
    fn cognitive_two_stage_soft_wrapup_hard_close_and_reopen_block() {
        // Synthetic soft nudge (4 tokens) and newline replacement token 198.
        let mut mk = qwen();
        mk.soft_wrapup = vec![701, 702, 703, 704];
        mk.reopen_replace = Some(NL);

        // Budget = 200 -> soft_at = 170 (headroom 30 >= 4 + 16 = 20). Prompt has 1 token after <think>.
        let mut tb = ThinkBudget::new_with_cognitive(200, mk, &think_prompt(), true);
        assert_eq!(tb.room(), Some(169)); // 169 generated tokens before soft_at (170)

        let mut emitted = Vec::new();
        // Generate 215 steps: model never emits </think>, then attempts <think> twice after forced close.
        for step in 0..215u32 {
            let model_tok = if step == 202 || step == 212 { S } else { 1000 + step };
            let (out, _forced) = tb.filter(model_tok);
            emitted.push(out);
            if step == 168 {
                assert_eq!(tb.room(), Some(0), "at soft_at=170 next step must clamp to 0");
            }
            if step == 172 {
                // Soft wrap-up done (4 tokens emitted at steps 169..=172; count is now 174).
                assert_eq!(tb.room(), Some(26), "full speculation resumes for remaining 15%");
            }
        }
        // Soft wrap-up injected visibly at steps 169..=172:
        assert_eq!(&emitted[169..173], &[701, 702, 703, 704]);
        assert_eq!(tb.soft_nudges, 1);
        // Hard close forced at step 199 (1 prompt + 199 generated = 200 budget):
        assert_eq!(emitted[199], E);
        assert_eq!(tb.forced, 1);
        assert!(tb.is_hard_closed());
        assert!(!tb.in_think());
        // Both <think> reopen attempts (immediate inside post_close_guard AND later) blocked -> NL:
        assert_eq!(emitted[202], NL);
        assert_eq!(emitted[212], NL);
        assert_eq!(tb.reopen_blocked, 2);
        assert!(!tb.in_think());
        // After post_close_guard (8 steps) expires, answer phase is unconstrained:
        assert_eq!(tb.room(), None);
    }

    #[test]
    fn cognitive_natural_close_before_or_after_soft_nudge_never_forces_hard_close() {
        let mut mk = qwen();
        mk.soft_wrapup = vec![701, 702, 703];
        mk.reopen_replace = Some(NL);

        // Case 1: natural close at step 50 (before 85%): no nudge, no hard close.
        let mut tb = ThinkBudget::new_with_cognitive(200, mk.clone(), &think_prompt(), true);
        for s in 0..50u32 {
            assert_eq!(tb.filter(1000 + s), (1000 + s, false));
        }
        assert_eq!(tb.filter(E), (E, false));
        assert_eq!((tb.soft_nudges, tb.forced, tb.is_hard_closed(), tb.in_think()), (0, 0, false, false));

        // Case 2: natural close right ON the 85% token (step 169) skips soft nudge.
        let mut tb2 = ThinkBudget::new_with_cognitive(200, mk.clone(), &think_prompt(), true);
        for s in 0..169u32 {
            assert_eq!(tb2.filter(1000 + s), (1000 + s, false));
        }
        assert_eq!(tb2.filter(E), (E, false));
        assert_eq!((tb2.soft_nudges, tb2.forced, tb2.in_think()), (0, 0, false));

        // Case 3: soft nudge fires at 85%, then model closes naturally at step 180 -> no hard close!
        let mut tb3 = ThinkBudget::new_with_cognitive(200, mk, &think_prompt(), true);
        for s in 0..180u32 {
            let _ = tb3.filter(1000 + s);
        }
        assert_eq!(tb3.soft_nudges, 1);
        assert_eq!(tb3.filter(E), (E, false));
        assert_eq!((tb3.forced, tb3.is_hard_closed(), tb3.in_think()), (0, false, false));
    }

    #[test]
    fn cognitive_tiny_budget_skips_soft_nudge_but_still_hard_closes_and_blocks_reopen() {
        let mut mk = qwen();
        mk.soft_wrapup = vec![701, 702, 703, 704, 705, 706, 707, 708, 709, 710];
        mk.reopen_replace = Some(NL);
        // Budget 100 -> 15% headroom = 15 < 10 + 16 = 26 -> skips soft nudge, clean hard close at 100.
        let mut tb = ThinkBudget::new_with_cognitive(100, mk, &think_prompt(), true);
        let mut out = Vec::new();
        for s in 0..105u32 {
            let t = if s == 101 { S } else { 1000 + s };
            out.push(tb.filter(t).0);
        }
        assert_eq!(tb.soft_nudges, 0);
        assert_eq!(out[99], E);
        assert_eq!(out[101], NL);
        assert_eq!((tb.forced, tb.reopen_blocked), (1, 1));
    }

    #[test]
    fn cognitive_multitoken_reopen_block_and_serde_compat() {
        // Legacy wire JSON without soft_wrapup / reopen_replace deserializes cleanly.
        let legacy: Markers = serde_json::from_str(r#"{"start":[50,51],"end":[53],"force":[53]}"#).unwrap();
        assert!(legacy.soft_wrapup.is_empty());
        assert_eq!(legacy.reopen_replace, None);

        let mut mk = Markers::new(vec![50, 51], vec![53], vec![53]);
        mk.reopen_replace = Some(NL);
        let mut tb = ThinkBudget::new_with_cognitive(3, mk, &[1, 50, 51], true);
        assert_eq!(tb.filter(10), (10, false));
        assert_eq!(tb.filter(11), (11, false));
        assert_eq!(tb.filter(12), (12, false));
        assert_eq!(tb.filter(13), (53, true)); // forced close
        assert!(tb.is_hard_closed());
        // Attempt multi-token start [50, 51] after forced close: 50 passes, 51 is blocked -> NL!
        assert_eq!(tb.filter(50), (50, false));
        assert_eq!(tb.filter(51), (NL, false));
        assert_eq!(tb.reopen_blocked, 1);
        assert!(!tb.in_think());
    }

    #[test]
    fn anti_spin_end_to_end_speculative_round_invariant_and_two_stage_close() {
        let mut mk = qwen();
        mk.reopen_replace = Some(NL);
        mk.anti_spin = crate::anti_spin::AntiSpinTokens {
            micro_pivot: vec![8001, 8002],
            macro_nudge: vec![8101, 8102, 8103],
            macro_close: vec![8201, 8202],
            recheck_patterns: vec![vec![501, 502]],
            hesitation_patterns: vec![vec![601]],
            ..Default::default()
        };
        let mut tb = ThinkBudget::new_with_options(
            crate::anti_spin::ANTI_SPIN_UNLIMITED_BUDGET,
            mk,
            &think_prompt(),
            false,
            true,
        );
        assert!(tb.is_unlimited_anti_spin());
        // Idle during normal thinking: room() == None (full speculative width!).
        assert_eq!(tb.room(), None);

        // Build a synthetic severe verbatim-loop stream:
        // 300-token derivation A, 950 distinct tokens B, then endless verbatim repeats of A!
        // Stage 1 fires soft_commit_nudge; model ignores it and keeps repeating A past 800t cooldown ->
        // Stage 2 fires macro_close + forced </think> + blocks <think> reopen!
        let mut emitted = Vec::new();
        let mut step = 0u32;
        let mut reopen_sent = false;
        while emitted.len() < 3200 {
            let room = clamp_room(64, tb.room());
            let width = room.clamp(1, 8);
            for j in 0..width {
                let raw = if !tb.in_think() && !reopen_sent {
                    reopen_sent = true;
                    S // immediate <think> reopen attempt after forced close
                } else if step < 300 {
                    1000 + step
                } else if step < 1250 {
                    5000 + (step - 300)
                } else {
                    1000 + ((step - 1250) % 300)
                };
                let (out, forced) = tb.filter(raw);
                assert!(
                    !forced || (j == 0 && width == 1),
                    "forced </think> must ALWAYS be sole token of a plain step!"
                );
                if out != raw && out != NL {
                    assert_eq!(
                        width, 1,
                        "anti-spin injected token {out} must ALWAYS run in a 1-token plain step!"
                    );
                }
                emitted.push(out);
                step += 1;
            }
        }
        // Stage 1 macro_nudge [8101, 8102, 8103] appeared visibly:
        assert!(
            emitted.windows(3).any(|w| w == [8101, 8102, 8103]),
            "Stage 1 macro nudge must inject"
        );
        // Stage 2 macro_close [8201, 8202] followed IMMEDIATELY by forced E (</think>):
        assert!(
            emitted.windows(3).any(|w| w == [8201, 8202, E]),
            "Stage 2 close phrase + </think> must inject on severe verbatim loop"
        );
        assert_eq!(tb.anti_spin_interventions(), 2);
        assert_eq!(tb.forced, 1);
        assert!(tb.is_hard_closed());
        assert!(!tb.in_think());
        assert!(tb.reopen_blocked >= 1);
    }

    #[test]
    fn anti_spin_coexists_cleanly_with_cognitive_max_think() {
        let mut mk = qwen();
        mk.soft_wrapup = vec![701, 702];
        mk.reopen_replace = Some(NL);
        mk.anti_spin = crate::anti_spin::AntiSpinTokens {
            micro_pivot: vec![8001, 8002],
            macro_nudge: vec![8101, 8102],
            macro_close: vec![8201, 8202],
            recheck_patterns: vec![vec![501, 502]],
            hesitation_patterns: vec![vec![601]],
            ..Default::default()
        };
        // High budget (5000) + anti-spin active: sustained micro-stutter rescues around tok 230 long before 85% (4250)!
        let mut tb = ThinkBudget::new_with_options(5000, mk, &think_prompt(), true, true);
        assert!(!tb.is_unlimited_anti_spin());
        let mut out = Vec::new();
        for s in 0..320u32 {
            let raw = 20 + (s % 4);
            let _room = clamp_room(64, tb.room());
            out.push(tb.filter(raw).0);
        }
        assert!(
            out.windows(2).any(|w| w == [8001, 8002]),
            "micro pivot must fire before 85% budget"
        );
        assert_eq!(tb.soft_nudges, 0, "85% wrap-up should not fire yet");
        assert_eq!(tb.forced, 0, "hard cap should not fire yet");
    }

    #[test]
    fn cognitive_soft_wrapup_defers_past_code_fence_and_injects_at_clean_boundary() {
        let mut mk = qwen();
        mk.soft_wrapup = vec![701, 702];
        mk.soft_wrapup_para = vec![711, 712];
        mk.soft_wrapup_fence = vec![721, 722, 723];
        mk.reopen_replace = Some(NL);
        mk.regime_vocab = crate::regime::RegimeVocab::from_vocab_pieces(&[
            (10, b"```".to_vec()),
            (11, b"rust".to_vec()),
            (12, b"\n".to_vec()),
            (13, b"\n\n".to_vec()),
        ]);

        // Budget = 1000 -> soft_at = 850. At step 840 open ```rust\n, keep coding across 850..870,
        // then close ```\n\n at steps 870..871 -> wrap-up MUST defer past 850, NOT corrupt the
        // code block, preserve ```\n\n intact, and inject soft_wrapup_para [711, 712] at 872..873!
        let mut tb = ThinkBudget::new_with_cognitive(1000, mk, &think_prompt(), true);
        let mut out = Vec::new();
        for s in 0..890usize {
            let raw = match s {
                840 => 10, // ```
                841 => 11, // rust
                842 => 12, // \n
                870 => 10, // ```
                871 => 13, // \n\n
                _ => 2000 + s as u32,
            };
            let room = clamp_room(64, tb.room());
            let (tok, _) = tb.filter(raw);
            if tok == 711 || tok == 712 {
                assert_eq!(room, 0, "injected soft wrap-up must run in 1-token plain step");
            }
            out.push(tok);
        }
        assert_eq!(out[870], 10, "closing ``` must stay intact");
        assert_eq!(out[871], 13, "paragraph break \\n\\n must stay intact");
        assert_eq!(&out[872..874], &[711, 712], "soft_wrapup_para must fire cleanly right after ```\\n\\n");
        assert_eq!(tb.soft_nudges, 1);
    }
}
