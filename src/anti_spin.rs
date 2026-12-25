//! Pure-Rust dual-mode, regime-aware semantic spin-loop detector (`--cognitive-anti-spin <off|on>`).
//!
//! Operates strictly on emitted `u32` token IDs inside [`crate::think_budget::ThinkBudget`],
//! paired with [`crate::regime::RegimeTracker`] (`~1 ns` flat bitflag lookup per token), making it
//! 100% deterministic and lockstep-identical across every TP rank (`TP=1..8`), pipeline stage,
//! speculative drafter (DWarp, MTP, DFlash, copy-span), and all 32 concurrent lanes across every
//! serving model family — with zero extra VRAM, zero sidecar models, and zero external dependencies.
//!
//! Two complementary spin pathologies are detected inside `<think>` without disrupting healthy
//! deep multi-step reasoning, code drafting, or structured table/JSON analysis:
//!
//! - **Mode A — Micro-spin (local circular stutter):** sustained rolling 140-token lexical 4-gram
//!   collapse (`uniq4 < 0.45`, or `hes >= 7 && uniq4 < 0.72`, or `hes >= 12 && uniq4 < 0.78`)
//!   across `>= 2` consecutive checks (never triggers on novel text with `uniq4 >= 0.78`) ->
//!   injects a visible commit-and-pivot prompt at the next clean boundary; escalates to clean
//!   `</think>` close only if sustained micro-collapse recurs after cooldown.
//!
//! - **Mode B — Macro-spin (compulsive re-verification / long-range verbatim prose echo):** tracks
//!   12-token FNV-1a n-gram echo (`echo12`) comparing the trailing 160 tokens against thinking
//!   strictly earlier than 240 tokens ago, **gated to [`crate::regime::TextRegime::Prose`]** so
//!   legitimate code revisions inside ```` ``` ```` blocks, structured tables/JSON arrays, and
//!   verbatim README/spec quotes never trigger false-positive echo or recheck counts.
//!   - **Never triggers on `echo12 == 0.00`:** genuine prose repetition is required so thorough
//!     zero-repetition reasoning stays 100% untouched.
//!   - **Boundary-deferred, regime-aware soft nudges (Stages 1 & 2):** waits for a clean
//!     paragraph (`\n\n`), sentence (`.!?`), or line-end boundary outside open code fences and
//!     delimiters before injecting — cancelling cleanly if the model is still actively inside a
//!     fenced code block at deferral timeout. Clears rolling re-check/hesitation/streak state on
//!     every intervention so Stage 2 can NEVER auto-fire from stale pre-nudge counts.
//!   - **Destructive `force_close_think`:** reserved strictly for unmistakable sustained
//!     post-nudge loops (`>= 800` tokens cooldown + either sustained micro-collapse OR severe
//!     sustained verbatim prose loop `echo12 >= 0.70` across `>= 4` consecutive checks).
//!
//! Speculative-round safety: when a spin triggers at thinking token `c`, injection is armed at
//! `c + ANTI_SPIN_ARM_DELAY` (32 tokens ahead) rather than mutating the current token mid-round.
//! [`crate::think_budget::ThinkBudget::room`] clamps subsequent speculative rounds cleanly to
//! land at `room() == Some(0)` right before boundary hunting and token substitution — preserving
//! 100% exact KV-cache alignment on every speculative backend and 0% TPS overhead during normal
//! thinking.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Mutex, Once, OnceLock};

use crate::regime::{BoundaryKind, RegimeTracker, RegimeVocab, TextRegime};

/// Sentinel thinking-budget value used when `--cognitive-anti-spin on` is active without an
/// explicit `--cognitive-max-think` or API `thinking_token_budget` cap.
/// Fits comfortably in `u32`, `i64`, `u64`, and `usize` without overflow risk.
pub const ANTI_SPIN_UNLIMITED_BUDGET: usize = 1 << 30;

/// Minimum effective `max_tokens` required for standalone `--cognitive-anti-spin` to activate
/// (leaves tiny short-reply calls completely untouched).
pub const ANTI_SPIN_MIN_MAX_TOKENS: usize = 256;

/// Delay (in thinking tokens) between detecting a spin and beginning boundary hunt / injection.
/// Must be `>=` the largest speculative verification round width (DWarp/MTP/DFlash/copy-span <= 32)
/// so an already-verified speculative round is NEVER mutated mid-round.
pub const ANTI_SPIN_ARM_DELAY: usize = 32;

/// Maximum tokens a soft anti-spin nudge will wait past `arm_at` to find a clean paragraph /
/// sentence / line boundary outside open code fences and delimiters.
pub const ANTI_SPIN_MAX_DEFER_SOFT: usize = 160;

/// Maximum tokens a severe `force_close_think` will wait past `arm_at` for a clean boundary.
pub const ANTI_SPIN_MAX_DEFER_HARD: usize = 48;

/// Tokens waited past `arm_at` before accepting a `Sentence` boundary for soft nudges
/// (gives `Paragraph` priority first so nudges land cleanly between thoughts).
const DEFER_ALLOW_SENTENCE_AT: usize = 12;

/// Tokens waited past `arm_at` before accepting a `LineEnd` boundary outside fences/delimiters.
const DEFER_ALLOW_LINE_AT: usize = 80;

/// Check cadence (in thinking tokens) for rolling micro- and macro-spin evaluation.
pub const CHECK_INTERVAL_TOKS: usize = 48;

/// Rolling window length (tokens) for local micro-spin 4-gram collapse & hesitation density.
pub const MICRO_WINDOW_TOKS: usize = 140;

/// Minimum thinking tokens before micro-spin can fire.
pub const MICRO_MIN_TOKS: usize = 140;

/// Consecutive check hits required for micro-spin (prevents single-window boilerplate false alarms).
pub const MICRO_STREAK_NEEDED: usize = 2;

/// Pure lexical collapse threshold for rolling 140-token unique 4-gram ratio.
pub const MICRO_UNIQ4_HARD: f32 = 0.45;

/// Combined hesitation count + lexical drop threshold for micro-spin (never fires at `uniq4 >= 0.78`).
pub const MICRO_HES_COMBO: usize = 7;
pub const MICRO_UNIQ4_COMBO: f32 = 0.72;
pub const MICRO_HES_HEAVY: usize = 12;
pub const MICRO_UNIQ4_HEAVY: f32 = 0.78;

/// Long-range echo n-gram width in BPE tokens (12 BPE tokens ≈ 8–10 words; cleanly ignores
/// short idioms while catching repeated prose paragraphs/derivations verbatim).
pub const MACRO_ECHO_NGRAM: usize = 12;

/// Minimum prose tokens inside a 12-gram for it to count toward prose `echo12` (when regime
/// vocab is active). Excludes code blocks, structured tables/JSON arrays, and verbatim quotes.
const MACRO_PROSE_NGRAM_MIN: usize = 9;

/// Minimum fraction of prose tokens in the trailing 160-token window for `echo12` evaluation.
const MACRO_TAIL_PROSE_FLOOR: f32 = 0.60;

/// Minimum unique prose 12-grams in the trailing window required to score `echo12`.
const MACRO_TAIL_MIN_NGRAMS: usize = 30;

/// Lag (tokens) separating the "earlier thinking" bank from the trailing evaluation window.
pub const MACRO_ECHO_LAG_TOKS: usize = 240;

/// Trailing window length (tokens) tested for long-range echo against `old_ngrams`.
pub const MACRO_ECHO_TAIL_TOKS: usize = 160;

/// Maximum ring-buffer length retained per active lane (covers lag + tail + n-gram slack).
const RING_CAP: usize = MACRO_ECHO_LAG_TOKS + MACRO_ECHO_TAIL_TOKS + 24;

/// Upper cap on unique historical 12-grams stored per active lane (~512 KiB worst-case ceiling).
const MAX_OLD_NGRAMS: usize = 32_768;

/// Rolling window (tokens) for compulsive re-check phrase counting (never cumulative across a
/// 40K-token trace, and always cleared when an intervention fires).
pub const MACRO_RECHECK_WINDOW_TOKS: usize = 1800;

/// Consecutive 48-token checks required for pure sustained echo triggers (~192 consecutive tokens).
pub const MACRO_ECHO_STREAK_NEEDED: usize = 4;

/// Macro-spin thresholds (calibrated to 0 false force-closes on deep coding/reliability/retrieval
/// traces while rescuing genuine verbatim prose loops & compulsive re-verification spirals).
pub const MACRO_MIN_TOKS: usize = 1200;
pub const MACRO_PURE_RECHECK_MIN_TOKS: usize = 2400;
pub const MACRO_ECHO_SOFT_S1: f32 = 0.42;
pub const MACRO_ECHO_SOFT_S2: f32 = 0.48;
/// Severe sustained verbatim loop threshold required before destructive `force_close_think` fires.
pub const MACRO_ECHO_FORCE_CLOSE: f32 = 0.70;

pub const MACRO_RECHECK_WITH_ECHO: usize = 3;
pub const MACRO_RECHECK_ECHO_FLOOR: f32 = 0.22;
pub const MACRO_RECHECK_BURST: usize = 5;
pub const MACRO_RECHECK_BURST_ECHO_FLOOR: f32 = 0.12;

/// Minimum thinking tokens after any nudge/pivot before another intervention can fire.
pub const POST_NUDGE_COOLDOWN_TOKS: usize = 800;

/// Cooldown tokens between consecutive re-check phrase increments (prevents overlapping variants
/// like `"Let's double check"` + `" double check"` from double-counting the same phrase).
const RECHECK_DEDUP_GAP_TOKS: usize = 16;

/// Cooldown tokens between consecutive hesitation increments.
const HES_DEDUP_GAP_TOKS: usize = 2;

/// Maximum non-destructive soft nudges / pivots before only severe hard-close can fire.
pub const MAX_SOFT_INTERVENTIONS: usize = 2;

/// Natural first-person micro-spin pivot (never uses meta-instruction phrasing or forces early exit).
pub const ANTI_SPIN_MICRO_PIVOT_BODY: &str =
    "Hold on — I'm going in circles here. Let me stop second-guessing, pick the clearest path, and work forward cleanly.\n\n";
pub const ANTI_SPIN_MICRO_PIVOT_TEXT: &str =
    "\n\nHold on — I'm going in circles here. Let me stop second-guessing, pick the clearest path, and work forward cleanly.\n\n";

/// Natural first-person Stage 1/2 prose macro soft nudge: redirects redundant re-checks cleanly
/// onto the next unresolved step WITHOUT telling the model to abort thinking mid-task.
pub const ANTI_SPIN_MACRO_NUDGE_BODY: &str =
    "Hold on — I've already checked that part. Let me keep what I verified and move on to the next unresolved step.\n\n";
pub const ANTI_SPIN_MACRO_NUDGE_TEXT: &str =
    "\n\nHold on — I've already checked that part. Let me keep what I verified and move on to the next unresolved step.\n\n";

/// Natural first-person code/structured-aware soft nudge (selected when landing right after
/// exiting a fenced code block or structured table/list).
pub const ANTI_SPIN_MACRO_NUDGE_CODE_BODY: &str =
    "Okay, I've already worked through that block. Instead of rewriting it again, let me apply it or move on to the next remaining requirement.\n\n";
pub const ANTI_SPIN_MACRO_NUDGE_CODE_TEXT: &str =
    "\n\nOkay, I've already worked through that block. Instead of rewriting it again, let me apply it or move on to the next remaining requirement.\n\n";

/// Concise Stage 3 wrap-up phrase injected immediately before forcing `</think>` on unmistakable
/// sustained post-nudge infinite loops.
pub const ANTI_SPIN_MACRO_CLOSE_BODY: &str =
    "I'm looping on the same point — let me stop here and give my answer now.\n";
pub const ANTI_SPIN_MACRO_CLOSE_TEXT: &str =
    "\n\nI'm looping on the same point — let me stop here and give my answer now.\n";
pub const ANTI_SPIN_MACRO_CLOSE_FENCE_TEXT: &str =
    "\n```\n\nI'm looping on the same point — let me stop here and give my answer now.\n";

/// High-specificity compulsive re-verification phrases (encoded into model token IDs once per boot).
/// Deliberately excludes everyday single-use engineering phrases (`let me verify`, `sanity check`,
/// `another approach`, `let me reconsider`) that occur frequently in healthy deep reasoning.
const MACRO_RECHECK_PHRASES: &[&str] = &[
    " double check",
    " double-check",
    "Double check",
    "Double-check",
    " re-check",
    " re-re-check",
    " recheck",
    "Re-check",
    "Re-re-check",
    " another method",
    " different method",
    " re-verify",
    " let me check again",
    " Let me check again",
    " let's check again",
    " Let's check again",
    " check this again",
    " check that again",
    " check it again",
    " verify this again",
    " verify that again",
    " verify it again",
    " recalculate",
    " recompute",
    " re-derive",
    " start over",
    "Let's double check",
    "Let me double check",
    "Let's double-check",
    "Let me double-check",
    "Let me re-re-check",
    "Let me re-check",
];

/// High-precision hesitation/stutter markers for rolling micro-spin density (always gated by
/// lexical collapse `uniq4 < 0.78`, never firing on novel prose).
const MICRO_HESITATION_PHRASES: &[&str] = &[
    " hmm",
    "Hmm",
    " Hmm",
    " wait",
    "Wait",
    " Wait",
    " hold on",
    "Hold on",
    " oops",
    "Oops",
];

/// Server-wide opt-in anti-spin mode (`--cognitive-anti-spin <off|on>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AntiSpinMode {
    #[default]
    Off,
    On,
}

impl AntiSpinMode {
    #[inline]
    pub fn is_active(self) -> bool {
        matches!(self, Self::On)
    }

    /// Read the active process setting from `crate::opts` (`Off` when unset).
    #[inline]
    pub fn from_opts() -> Self {
        let raw = crate::opts::choice(crate::opt!("cognitive-anti-spin"));
        if raw.trim().eq_ignore_ascii_case("on") {
            Self::On
        } else {
            Self::Off
        }
    }
}

/// True on standalone servers and TP head ranks; false on `--node` TP workers so multi-node
/// clusters do not emit duplicate `[anti-spin]` console lines.
#[inline]
pub fn should_log() -> bool {
    static IS_HEAD: OnceLock<bool> = OnceLock::new();
    *IS_HEAD.get_or_init(|| !std::env::args().any(|a| a == "--node"))
}

/// Emit a single concise startup line on the head rank when `--cognitive-anti-spin on`.
pub fn log_startup_once() {
    if !AntiSpinMode::from_opts().is_active() || !should_log() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        crate::reprintln!(
            "[anti-spin] ON: regime-aware dual-mode spin detector active across all 32 lanes & topologies (prose-gated echo12 + boundary-deferred clean-break nudges; code/table/quote exempt)"
        );
    });
}

/// Pre-encoded model-specific token sequences and pattern tables carried inside
/// [`crate::think_budget::Markers`]. Empty by default (0 overhead when `off`).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AntiSpinTokens {
    #[serde(default)]
    pub micro_pivot: Vec<u32>,
    #[serde(default)]
    pub micro_pivot_para: Vec<u32>,
    #[serde(default)]
    pub macro_nudge: Vec<u32>,
    #[serde(default)]
    pub macro_nudge_para: Vec<u32>,
    #[serde(default)]
    pub macro_nudge_code: Vec<u32>,
    #[serde(default)]
    pub macro_nudge_code_para: Vec<u32>,
    #[serde(default)]
    pub macro_close: Vec<u32>,
    #[serde(default)]
    pub macro_close_para: Vec<u32>,
    #[serde(default)]
    pub macro_close_fence: Vec<u32>,
    #[serde(default)]
    pub recheck_patterns: Vec<Vec<u32>>,
    #[serde(default)]
    pub hesitation_patterns: Vec<Vec<u32>>,
}

impl AntiSpinTokens {
    #[inline]
    pub fn is_populated(&self) -> bool {
        !self.macro_nudge.is_empty() && !self.micro_pivot.is_empty()
    }

    /// Encode all anti-spin nudges and phrase patterns using the model's tokenizer, filtering out
    /// any nudge that accidentally embeds the model's start/end reasoning markers.
    pub fn build(
        start_marker: &[u32],
        end_marker: &[u32],
        encode: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Self {
        let safe_nudge = |text: &str| -> Vec<u32> {
            let Some(v) = encode(text) else { return Vec::new() };
            if v.is_empty() {
                return Vec::new();
            }
            let has_end = !end_marker.is_empty()
                && v.windows(end_marker.len()).any(|w| w == end_marker);
            let has_start = !start_marker.is_empty()
                && v.windows(start_marker.len()).any(|w| w == start_marker);
            if has_end || has_start {
                Vec::new()
            } else {
                v
            }
        };

        let encode_patterns = |phrases: &[&str]| -> Vec<Vec<u32>> {
            let mut out: Vec<Vec<u32>> = Vec::with_capacity(phrases.len());
            for &p in phrases {
                if let Some(ids) = encode(p) {
                    if !ids.is_empty() && ids.len() <= 12 && !out.contains(&ids) {
                        out.push(ids);
                    }
                }
            }
            out
        };

        Self {
            micro_pivot: safe_nudge(ANTI_SPIN_MICRO_PIVOT_TEXT),
            micro_pivot_para: safe_nudge(ANTI_SPIN_MICRO_PIVOT_BODY),
            macro_nudge: safe_nudge(ANTI_SPIN_MACRO_NUDGE_TEXT),
            macro_nudge_para: safe_nudge(ANTI_SPIN_MACRO_NUDGE_BODY),
            macro_nudge_code: safe_nudge(ANTI_SPIN_MACRO_NUDGE_CODE_TEXT),
            macro_nudge_code_para: safe_nudge(ANTI_SPIN_MACRO_NUDGE_CODE_BODY),
            macro_close: safe_nudge(ANTI_SPIN_MACRO_CLOSE_TEXT),
            macro_close_para: safe_nudge(ANTI_SPIN_MACRO_CLOSE_BODY),
            macro_close_fence: safe_nudge(ANTI_SPIN_MACRO_CLOSE_FENCE_TEXT),
            recheck_patterns: encode_patterns(MACRO_RECHECK_PHRASES),
            hesitation_patterns: encode_patterns(MICRO_HESITATION_PHRASES),
        }
    }

    /// Cached wrapper around [`Self::build`] keyed by `(start_marker, end_marker)` so per-request
    /// `Markers::from_encoder` call sites pay only a single boot-time encoding cost (~0.2 ms once).
    pub fn build_cached(
        start_marker: &[u32],
        end_marker: &[u32],
        encode: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Self {
        log_startup_once();
        static CACHE: OnceLock<Mutex<HashMap<(Vec<u32>, Vec<u32>), AntiSpinTokens>>> =
            OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (start_marker.to_vec(), end_marker.to_vec());
        if let Ok(g) = map.lock() {
            if let Some(cached) = g.get(&key) {
                return cached.clone();
            }
        }
        let built = Self::build(start_marker, end_marker, encode);
        if built.is_populated() {
            if let Ok(mut g) = map.lock() {
                g.insert(key, built.clone());
            }
        }
        built
    }
}

/// Action armed or currently being injected by [`AntiSpinState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiSpinAction {
    /// Non-destructive micro-spin pivot (sustained local circular stutter detected).
    MicroPivot,
    /// Non-destructive conditional macro-spin commit nudge (prose or code-aware).
    MacroSoftNudge,
    /// Hard escalation: short wrap-up phrase immediately followed by forced `</think>`
    /// (ONLY fired on unmistakable sustained post-nudge micro-collapse or severe verbatim echo).
    MacroForceClose,
}

impl AntiSpinAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::MicroPivot => "micro_pivot",
            Self::MacroSoftNudge => "soft_commit_nudge",
            Self::MacroForceClose => "force_close_think",
        }
    }
}

/// Which pre-encoded token variant is selected for the active injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NudgeVariant {
    MicroBreak,
    MicroPara,
    MacroProseBreak,
    MacroProsePara,
    MacroCodeBreak,
    MacroCodePara,
    CloseBreak,
    ClosePara,
    CloseFence,
}

/// Snapshot of detector metrics recorded when an anti-spin action arms (for logging & tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct SpinSnapshot {
    pub mode: &'static str,
    pub think_tok: usize,
    pub uniq4: f32,
    pub hes: usize,
    pub echo12: f32,
    pub rechecks: usize,
    pub regime: TextRegime,
}

#[derive(Clone, Copy, Debug)]
struct PendingSpin {
    action: AntiSpinAction,
    arm_at: usize,
    snap: SpinSnapshot,
    /// True once a clean boundary (or deferral timeout) has been reached after `arm_at`; the VERY
    /// NEXT step will begin injecting the nudge sequence (never overwriting the boundary token!).
    ready: bool,
    boundary: BoundaryKind,
    variant: NudgeVariant,
    defer_toks: usize,
    inject_regime: TextRegime,
}

/// Per-request dual-mode, regime-aware anti-spin state embedded inside [`crate::think_budget::ThinkBudget`].
#[derive(Clone, Debug)]
pub struct AntiSpinState {
    ring: VecDeque<u32>,
    /// Parallel prose-regime bit for each token in `ring` (`true` = `TextRegime::Prose` or no vocab).
    ring_prose: VecDeque<bool>,
    old_ngrams: HashSet<u64>,
    recheck_positions: VecDeque<usize>,
    hes_positions: VecDeque<usize>,
    total_seen: usize,
    since_last_action: usize,
    last_recheck_pos: Option<usize>,
    last_hes_pos: Option<usize>,
    micro_streak: usize,
    echo_soft_streak: usize,
    echo_hard_streak: usize,
    soft_interventions: usize,
    hard_closed_by_spin: bool,
    pub interventions: usize,
    pending: Option<PendingSpin>,
    /// `(action, variant, next_token_idx)` while actively injecting a nudge 1 token per step.
    injecting: Option<(AntiSpinAction, NudgeVariant, usize)>,
}

impl AntiSpinState {
    /// Create a fresh per-request anti-spin state. If `prompt_think_tail` contains > 8 tokens
    /// (e.g., resuming a multi-segment `--cognitive-lookup` continuation), seeds `ring`,
    /// `old_ngrams`, and rolling `recheck_positions` from those tokens without arming any trigger.
    pub fn new(
        tokens: &AntiSpinTokens,
        prompt_think_tail: &[u32],
        vocab: &RegimeVocab,
    ) -> Self {
        let mut st = Self {
            ring: VecDeque::with_capacity(RING_CAP),
            ring_prose: VecDeque::with_capacity(RING_CAP),
            old_ngrams: HashSet::new(),
            recheck_positions: VecDeque::new(),
            hes_positions: VecDeque::new(),
            total_seen: 0,
            since_last_action: 0,
            last_recheck_pos: None,
            last_hes_pos: None,
            micro_streak: 0,
            echo_soft_streak: 0,
            echo_hard_streak: 0,
            soft_interventions: 0,
            hard_closed_by_spin: false,
            interventions: 0,
            pending: None,
            injecting: None,
        };
        if prompt_think_tail.len() > 8 {
            let mut tr = RegimeTracker::new();
            let has_vocab = !vocab.is_empty();
            for &t in prompt_think_tail {
                let regime = if has_vocab {
                    tr.observe(t, vocab);
                    tr.regime()
                } else {
                    TextRegime::Prose
                };
                st.push_token_only(t, tokens, regime, has_vocab);
            }
            st.since_last_action = 0;
        }
        st
    }

    /// Reset per-block detection buffers when a brand-new `<think>` block opens naturally.
    pub fn reset_block(&mut self) {
        self.ring.clear();
        self.ring_prose.clear();
        self.old_ngrams.clear();
        self.recheck_positions.clear();
        self.hes_positions.clear();
        self.total_seen = 0;
        self.since_last_action = 0;
        self.last_recheck_pos = None;
        self.last_hes_pos = None;
        self.micro_streak = 0;
        self.echo_soft_streak = 0;
        self.echo_hard_streak = 0;
        self.soft_interventions = 0;
        self.hard_closed_by_spin = false;
        self.pending = None;
        self.injecting = None;
    }

    /// Clear transient rolling counters & streaks after an intervention fires so subsequent
    /// stages can ONLY trigger on genuinely fresh post-nudge repetition.
    fn clear_post_intervention_windows(&mut self) {
        self.recheck_positions.clear();
        self.hes_positions.clear();
        self.last_recheck_pos = None;
        self.last_hes_pos = None;
        self.micro_streak = 0;
        self.echo_soft_streak = 0;
        self.echo_hard_streak = 0;
        self.since_last_action = 0;
    }

    /// Cancel any pending armed injection (e.g. when the model closed `</think>` naturally during
    /// the arming/boundary-hunt window).
    #[inline]
    pub fn cancel_pending(&mut self) {
        self.pending = None;
        self.injecting = None;
    }

    /// Tokens remaining before boundary hunting or active anti-spin injection begins:
    /// - `Some(0)`: actively injecting OR in boundary-hunt / ready state (clamp drafts to 0!).
    /// - `Some(r)`: armed `r` tokens ahead (clamp drafts to land cleanly at `arm_at`).
    /// - `None`: idle / monitoring (0% impact on speculative drafting!).
    #[inline]
    pub fn room(&self, think_count: usize) -> Option<usize> {
        if self.injecting.is_some() {
            Some(0)
        } else if let Some(p) = self.pending {
            if p.ready {
                Some(0)
            } else {
                Some(p.arm_at.saturating_sub(think_count))
            }
        } else {
            None
        }
    }

    #[inline]
    pub fn is_injecting(&self) -> bool {
        self.injecting.is_some()
    }

    /// Advance an active injection by one step, or begin a ready pending injection (unless
    /// `natural_close` is true, in which case the model closed naturally and no intervention is
    /// needed).
    ///
    /// When `has_vocab` is `false` (legacy synthetic tests without a `RegimeVocab`), a pending
    /// action injects immediately once `think_count >= arm_at`. When `has_vocab` is `true`, a
    /// pending action waits for [`Self::check_boundary`] to mark `ready = true` (or accepts an
    /// already-present `Paragraph` boundary right at `arm_at`) so the boundary token itself is
    /// emitted intact and the nudge starts cleanly on the very next plain step!
    pub fn step_inject(
        &mut self,
        think_count: usize,
        natural_close: bool,
        tokens: &AntiSpinTokens,
        regime: &RegimeTracker,
        has_vocab: bool,
    ) -> Option<(Option<u32>, bool)> {
        if let Some((action, variant, idx)) = self.injecting {
            let seq = variant_tokens(variant, tokens);
            if idx < seq.len() {
                let tok = seq[idx];
                if idx + 1 >= seq.len() {
                    self.injecting = None;
                    self.clear_post_intervention_windows();
                    let force_end_next = matches!(action, AntiSpinAction::MacroForceClose);
                    if force_end_next {
                        self.hard_closed_by_spin = true;
                    }
                    return Some((Some(tok), force_end_next));
                } else {
                    self.injecting = Some((action, variant, idx + 1));
                    return Some((Some(tok), false));
                }
            } else {
                self.injecting = None;
                self.clear_post_intervention_windows();
            }
        }

        if let Some(mut p) = self.pending {
            if natural_close {
                self.pending = None;
                return None;
            }
            if think_count >= p.arm_at {
                if !has_vocab && !p.ready {
                    p.ready = true;
                    p.boundary = BoundaryKind::None;
                    p.variant = select_variant(p.action, false, false, false);
                    p.defer_toks = 0;
                    p.inject_regime = TextRegime::Prose;
                } else if has_vocab && !p.ready {
                    // Already sitting cleanly at a paragraph break right when arm_at arrives!
                    if regime.boundary() == BoundaryKind::Paragraph {
                        p.ready = true;
                        p.boundary = BoundaryKind::Paragraph;
                        p.variant = select_variant(
                            p.action,
                            regime.last_was_para(),
                            regime.recently_left_code_or_structured(),
                            false,
                        );
                        p.defer_toks = 0;
                        p.inject_regime = regime.regime();
                    }
                }
                if !p.ready {
                    // Boundary hunt active: let this plain token emit unmodified, then
                    // `observe` -> `check_boundary` will inspect it immediately after!
                    return None;
                }

                self.pending = None;
                self.interventions += 1;
                if matches!(
                    p.action,
                    AntiSpinAction::MicroPivot | AntiSpinAction::MacroSoftNudge
                ) {
                    self.soft_interventions += 1;
                }
                let seq = variant_tokens(p.variant, tokens);
                if should_log() {
                    crate::reprintln!(
                        "[anti-spin] {} at think={} (detected@{} uniq4={:.2} hes={} echo12={:.2} rechecks={} regime={} boundary={} defer={}t -> action={} +{}t)",
                        p.snap.mode,
                        think_count,
                        p.snap.think_tok,
                        p.snap.uniq4,
                        p.snap.hes,
                        p.snap.echo12,
                        p.snap.rechecks,
                        p.inject_regime.label(),
                        p.boundary.label(),
                        p.defer_toks,
                        p.action.label(),
                        seq.len()
                    );
                }
                if seq.is_empty() {
                    self.clear_post_intervention_windows();
                    let force_end_now = matches!(p.action, AntiSpinAction::MacroForceClose);
                    if force_end_now {
                        self.hard_closed_by_spin = true;
                        return Some((None, true));
                    }
                    return None;
                }
                let first = seq[0];
                if seq.len() > 1 {
                    self.injecting = Some((p.action, p.variant, 1));
                    return Some((Some(first), false));
                } else {
                    self.clear_post_intervention_windows();
                    let force_end_next = matches!(p.action, AntiSpinAction::MacroForceClose);
                    if force_end_next {
                        self.hard_closed_by_spin = true;
                    }
                    return Some((Some(first), force_end_next));
                }
            }
        }
        None
    }

    /// Observe one model-generated thinking token (NEVER call for anti-spin's own injected tokens).
    /// Updates rolling buffers, evaluates clean injection boundaries if a pending action is hunting,
    /// and every [`CHECK_INTERVAL_TOKS`] tokens checks micro- and macro-spin triggers.
    pub fn observe(
        &mut self,
        tok: u32,
        think_count_after_tok: usize,
        tokens: &AntiSpinTokens,
        regime: &RegimeTracker,
        has_vocab: bool,
    ) {
        let cur_regime = if has_vocab {
            regime.regime()
        } else {
            TextRegime::Prose
        };
        self.push_token_only(tok, tokens, cur_regime, has_vocab);
        self.since_last_action += 1;

        if self.hard_closed_by_spin || self.injecting.is_some() {
            return;
        }

        // If a pending action has reached arm_at and is hunting for a clean boundary, evaluate
        // the boundary created by the token we just emitted!
        if let Some(mut p) = self.pending {
            if has_vocab && !p.ready && think_count_after_tok >= p.arm_at {
                let waited = think_count_after_tok.saturating_sub(p.arm_at);
                let bnd = regime.boundary();
                let is_hard = matches!(p.action, AntiSpinAction::MacroForceClose);
                let max_defer = if is_hard {
                    ANTI_SPIN_MAX_DEFER_HARD
                } else {
                    ANTI_SPIN_MAX_DEFER_SOFT
                };

                let accepted = if is_hard {
                    matches!(
                        bnd,
                        BoundaryKind::Paragraph | BoundaryKind::Sentence | BoundaryKind::LineEnd
                    )
                } else {
                    match bnd {
                        BoundaryKind::Paragraph => true,
                        BoundaryKind::Sentence => waited >= DEFER_ALLOW_SENTENCE_AT,
                        BoundaryKind::LineEnd => waited >= DEFER_ALLOW_LINE_AT,
                        BoundaryKind::FenceLine | BoundaryKind::None => false,
                    }
                };

                if accepted {
                    p.ready = true;
                    p.boundary = bnd;
                    p.defer_toks = waited;
                    p.inject_regime = cur_regime;
                    p.variant = select_variant(
                        p.action,
                        regime.last_was_para(),
                        regime.recently_left_code_or_structured(),
                        false,
                    );
                    self.pending = Some(p);
                } else if waited >= max_defer {
                    if !is_hard && regime.in_fence() {
                        // Model is actively writing a long fenced code block — cancel the soft
                        // nudge cleanly instead of corrupting the code block mid-function!
                        if should_log() {
                            crate::reprintln!(
                                "[anti-spin] cancelled deferred {} at think={} (still inside {} after {}t)",
                                p.action.label(),
                                think_count_after_tok,
                                cur_regime.label(),
                                waited
                            );
                        }
                        self.pending = None;
                        self.echo_soft_streak = 0;
                        self.micro_streak = 0;
                        self.since_last_action = POST_NUDGE_COOLDOWN_TOKS / 2;
                    } else {
                        p.ready = true;
                        p.boundary = if regime.in_fence() && bnd == BoundaryKind::FenceLine {
                            BoundaryKind::FenceLine
                        } else {
                            BoundaryKind::None
                        };
                        p.defer_toks = waited;
                        p.inject_regime = cur_regime;
                        p.variant = select_variant(
                            p.action,
                            regime.last_was_para(),
                            regime.recently_left_code_or_structured(),
                            is_hard && regime.in_fence(),
                        );
                        self.pending = Some(p);
                    }
                }
            }
            return;
        }

        let min_since = if self.interventions == 0 {
            MICRO_MIN_TOKS
        } else {
            POST_NUDGE_COOLDOWN_TOKS
        };
        if self.since_last_action < min_since || self.since_last_action % CHECK_INTERVAL_TOKS != 0 {
            return;
        }

        let rechecks = self.recheck_positions.len();

        // 1. Evaluate Mode A: Micro-spin (sustained rolling 140-token lexical collapse).
        //    ALWAYS requires real lexical collapse (never fires at uniq4 >= 0.78).
        let uniq4 = self.rolling_uniq4();
        let hes = self.hes_positions.len();
        let is_micro_now = (uniq4 < MICRO_UNIQ4_HARD)
            || (hes >= MICRO_HES_COMBO && uniq4 < MICRO_UNIQ4_COMBO)
            || (hes >= MICRO_HES_HEAVY && uniq4 < MICRO_UNIQ4_HEAVY);

        if is_micro_now {
            self.micro_streak += 1;
        } else {
            self.micro_streak = 0;
        }

        if self.micro_streak >= MICRO_STREAK_NEEDED {
            let action = if self.interventions == 0 {
                AntiSpinAction::MicroPivot
            } else {
                AntiSpinAction::MacroForceClose
            };
            let snap = SpinSnapshot {
                mode: "micro",
                think_tok: think_count_after_tok,
                uniq4,
                hes,
                echo12: 0.0,
                rechecks,
                regime: cur_regime,
            };
            self.arm_pending(action, think_count_after_tok, snap);
            return;
        }

        // 2. Evaluate Mode B: Macro-spin (long-range 12-token verbatim PROSE echo + rolling re-checks).
        //    NEVER triggers on echo12 == 0.00, and pauses cleanly inside code/structured/quote regimes!
        if think_count_after_tok < MACRO_MIN_TOKS {
            return;
        }
        let echo12 = self.long_range_echo12(has_vocab, has_vocab && regime.in_fence());

        // Track sustained severe verbatim loop (echo12 >= 0.70 across 4 consecutive checks = ~192t)
        // for destructive Stage 3 hard-close after at least one soft nudge has already been tried.
        if self.interventions > 0 && echo12 >= MACRO_ECHO_FORCE_CLOSE {
            self.echo_hard_streak += 1;
        } else {
            self.echo_hard_streak = 0;
        }
        if self.echo_hard_streak >= MACRO_ECHO_STREAK_NEEDED {
            let snap = SpinSnapshot {
                mode: "macro",
                think_tok: think_count_after_tok,
                uniq4,
                hes,
                echo12,
                rechecks,
                regime: cur_regime,
            };
            self.arm_pending(AntiSpinAction::MacroForceClose, think_count_after_tok, snap);
            return;
        }

        // Non-destructive soft nudges (at most MAX_SOFT_INTERVENTIONS = 2 per block).
        if self.soft_interventions >= MAX_SOFT_INTERVENTIONS {
            return;
        }
        let soft_echo_thresh = if self.soft_interventions == 0 {
            MACRO_ECHO_SOFT_S1
        } else {
            MACRO_ECHO_SOFT_S2
        };
        if echo12 >= soft_echo_thresh {
            self.echo_soft_streak += 1;
        } else {
            self.echo_soft_streak = 0;
        }

        let is_macro_soft = (self.echo_soft_streak >= MACRO_ECHO_STREAK_NEEDED)
            || (rechecks >= MACRO_RECHECK_WITH_ECHO && echo12 >= MACRO_RECHECK_ECHO_FLOOR)
            || (rechecks >= MACRO_RECHECK_BURST
                && echo12 >= MACRO_RECHECK_BURST_ECHO_FLOOR
                && think_count_after_tok >= MACRO_PURE_RECHECK_MIN_TOKS);

        if is_macro_soft {
            let snap = SpinSnapshot {
                mode: "macro",
                think_tok: think_count_after_tok,
                uniq4,
                hes,
                echo12,
                rechecks,
                regime: cur_regime,
            };
            self.arm_pending(AntiSpinAction::MacroSoftNudge, think_count_after_tok, snap);
        }
    }

    fn arm_pending(&mut self, action: AntiSpinAction, think_count_after_tok: usize, snap: SpinSnapshot) {
        self.pending = Some(PendingSpin {
            action,
            arm_at: think_count_after_tok + ANTI_SPIN_ARM_DELAY,
            snap,
            ready: false,
            boundary: BoundaryKind::None,
            variant: select_variant(action, false, false, false),
            defer_toks: 0,
            inject_regime: snap.regime,
        });
    }

    fn push_token_only(
        &mut self,
        tok: u32,
        tokens: &AntiSpinTokens,
        regime: TextRegime,
        has_vocab: bool,
    ) {
        self.total_seen += 1;
        let is_prose = !has_vocab || regime.is_prose();
        if self.ring.len() == RING_CAP {
            self.ring.pop_front();
            self.ring_prose.pop_front();
        }
        self.ring.push_back(tok);
        self.ring_prose.push_back(is_prose);

        // Retire the 12-gram that just crossed strictly behind `MACRO_ECHO_LAG_TOKS` into `old_ngrams`,
        // skipping code/structured/quoted 12-grams when regime vocab is active.
        if self.ring.len() >= MACRO_ECHO_LAG_TOKS + MACRO_ECHO_NGRAM
            && self.old_ngrams.len() < MAX_OLD_NGRAMS
        {
            let start = self.ring.len() - MACRO_ECHO_LAG_TOKS - MACRO_ECHO_NGRAM;
            let prose_ok = !has_vocab
                || count_true(&self.ring_prose, start, MACRO_ECHO_NGRAM) >= MACRO_PROSE_NGRAM_MIN;
            if prose_ok {
                self.old_ngrams
                    .insert(hash_deque_ngram(&self.ring, start, MACRO_ECHO_NGRAM));
            }
        }

        // Expire hesitation hits outside the trailing 140-token micro window.
        while let Some(&pos) = self.hes_positions.front() {
            if self.total_seen.saturating_sub(pos) > MICRO_WINDOW_TOKS {
                self.hes_positions.pop_front();
            } else {
                break;
            }
        }

        // Expire re-check hits outside the rolling 1,800-token macro window.
        while let Some(&pos) = self.recheck_positions.front() {
            if self.total_seen.saturating_sub(pos) > MACRO_RECHECK_WINDOW_TOKS {
                self.recheck_positions.pop_front();
            } else {
                break;
            }
        }

        // Ignore phrase counters inside code blocks & verbatim spec quotes (e.g. `// double check`).
        let count_phrases = !has_vocab
            || !matches!(
                regime,
                TextRegime::FencedCode(_) | TextRegime::UnfencedCode | TextRegime::QuotedExcerpt
            );
        if !count_phrases {
            return;
        }

        // Check hesitation patterns (with tiny dedup gap).
        if self
            .last_hes_pos
            .map_or(true, |p| self.total_seen.saturating_sub(p) >= HES_DEDUP_GAP_TOKS)
            && ring_ends_with_any(&self.ring, &tokens.hesitation_patterns)
        {
            self.hes_positions.push_back(self.total_seen);
            self.last_hes_pos = Some(self.total_seen);
        }

        // Check macro re-check patterns (with 16-token dedup gap).
        if self
            .last_recheck_pos
            .map_or(true, |p| self.total_seen.saturating_sub(p) >= RECHECK_DEDUP_GAP_TOKS)
            && ring_ends_with_any(&self.ring, &tokens.recheck_patterns)
        {
            self.recheck_positions.push_back(self.total_seen);
            self.last_recheck_pos = Some(self.total_seen);
        }
    }

    /// Unique 4-gram ratio over the trailing `MICRO_WINDOW_TOKS` (140) tokens.
    fn rolling_uniq4(&self) -> f32 {
        let len = self.ring.len();
        if len < MICRO_WINDOW_TOKS {
            return 1.0;
        }
        let start = len - MICRO_WINDOW_TOKS;
        let n_grams = MICRO_WINDOW_TOKS - 3;
        let mut hashes: Vec<u64> = Vec::with_capacity(n_grams);
        for i in start..len - 3 {
            hashes.push(hash_deque_ngram(&self.ring, i, 4));
        }
        hashes.sort_unstable();
        hashes.dedup();
        hashes.len() as f32 / n_grams as f32
    }

    /// Fraction of unique prose 12-token n-grams in the trailing 160 tokens that already appeared
    /// strictly earlier than `MACRO_ECHO_LAG_TOKS` (240) tokens ago.
    fn long_range_echo12(&self, has_vocab: bool, in_fence: bool) -> f32 {
        let len = self.ring.len();
        if self.old_ngrams.is_empty() || len < MACRO_ECHO_TAIL_TOKS || in_fence {
            return 0.0;
        }
        let start = len - MACRO_ECHO_TAIL_TOKS;
        if has_vocab {
            let prose_toks = count_true(&self.ring_prose, start, MACRO_ECHO_TAIL_TOKS);
            if (prose_toks as f32 / MACRO_ECHO_TAIL_TOKS as f32) < MACRO_TAIL_PROSE_FLOOR {
                return 0.0;
            }
        }
        let n_grams = MACRO_ECHO_TAIL_TOKS.saturating_sub(MACRO_ECHO_NGRAM - 1);
        if n_grams == 0 {
            return 0.0;
        }
        let mut tail: Vec<u64> = Vec::with_capacity(n_grams);
        for i in start..=len - MACRO_ECHO_NGRAM {
            if !has_vocab
                || count_true(&self.ring_prose, i, MACRO_ECHO_NGRAM) >= MACRO_PROSE_NGRAM_MIN
            {
                tail.push(hash_deque_ngram(&self.ring, i, MACRO_ECHO_NGRAM));
            }
        }
        tail.sort_unstable();
        tail.dedup();
        if tail.is_empty() || (has_vocab && tail.len() < MACRO_TAIL_MIN_NGRAMS) {
            return 0.0;
        }
        let hits = tail.iter().filter(|h| self.old_ngrams.contains(h)).count();
        hits as f32 / tail.len() as f32
    }
}

#[inline]
fn select_variant(
    action: AntiSpinAction,
    after_para: bool,
    recently_left_code: bool,
    close_fence: bool,
) -> NudgeVariant {
    match action {
        AntiSpinAction::MicroPivot => {
            if after_para {
                NudgeVariant::MicroPara
            } else {
                NudgeVariant::MicroBreak
            }
        }
        AntiSpinAction::MacroSoftNudge => match (recently_left_code, after_para) {
            (true, true) => NudgeVariant::MacroCodePara,
            (true, false) => NudgeVariant::MacroCodeBreak,
            (false, true) => NudgeVariant::MacroProsePara,
            (false, false) => NudgeVariant::MacroProseBreak,
        },
        AntiSpinAction::MacroForceClose => {
            if close_fence {
                NudgeVariant::CloseFence
            } else if after_para {
                NudgeVariant::ClosePara
            } else {
                NudgeVariant::CloseBreak
            }
        }
    }
}

#[inline]
fn variant_tokens(variant: NudgeVariant, tokens: &AntiSpinTokens) -> &[u32] {
    #[inline]
    fn pick<'a>(primary: &'a [u32], fallback: &'a [u32]) -> &'a [u32] {
        if !primary.is_empty() {
            primary
        } else {
            fallback
        }
    }
    match variant {
        NudgeVariant::MicroBreak => &tokens.micro_pivot,
        NudgeVariant::MicroPara => pick(&tokens.micro_pivot_para, &tokens.micro_pivot),
        NudgeVariant::MacroProseBreak => &tokens.macro_nudge,
        NudgeVariant::MacroProsePara => pick(&tokens.macro_nudge_para, &tokens.macro_nudge),
        NudgeVariant::MacroCodeBreak => pick(&tokens.macro_nudge_code, &tokens.macro_nudge),
        NudgeVariant::MacroCodePara => pick(
            &tokens.macro_nudge_code_para,
            pick(&tokens.macro_nudge_code, &tokens.macro_nudge),
        ),
        NudgeVariant::CloseBreak => &tokens.macro_close,
        NudgeVariant::ClosePara => pick(&tokens.macro_close_para, &tokens.macro_close),
        NudgeVariant::CloseFence => pick(&tokens.macro_close_fence, &tokens.macro_close),
    }
}

#[inline]
fn count_true(ring: &VecDeque<bool>, start: usize, len: usize) -> usize {
    let mut n = 0usize;
    for k in 0..len {
        if ring[start + k] {
            n += 1;
        }
    }
    n
}

/// FNV-1a 64-bit hash over `n` consecutive `u32` token IDs in `ring` starting at `start`.
#[inline]
fn hash_deque_ngram(ring: &VecDeque<u32>, start: usize, n: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for k in 0..n {
        let t = ring[start + k] as u64;
        h ^= t;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fast suffix match against a pattern list: rejects on the very first token mismatch (`pat.last()`).
#[inline]
fn ring_ends_with_any(ring: &VecDeque<u32>, patterns: &[Vec<u32>]) -> bool {
    let Some(&last) = ring.back() else {
        return false;
    };
    let rlen = ring.len();
    for pat in patterns {
        let plen = pat.len();
        if plen == 0 || plen > rlen || pat[plen - 1] != last {
            continue;
        }
        let base = rlen - plen;
        let mut ok = true;
        for i in 0..plen - 1 {
            if ring[base + i] != pat[i] {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tokens() -> AntiSpinTokens {
        AntiSpinTokens {
            micro_pivot: vec![9001, 9002, 9003],
            micro_pivot_para: vec![9011, 9012, 9013],
            macro_nudge: vec![9101, 9102, 9103, 9104],
            macro_nudge_para: vec![9111, 9112, 9113, 9114],
            macro_nudge_code: vec![9121, 9122],
            macro_nudge_code_para: vec![9131, 9132],
            macro_close: vec![9201, 9202],
            macro_close_para: vec![9211, 9212],
            macro_close_fence: vec![9221, 9222, 9223],
            recheck_patterns: vec![vec![501, 502], vec![503]],
            hesitation_patterns: vec![vec![601], vec![602]],
        }
    }

    #[test]
    fn micro_spin_requires_sustained_collapse_arms_32_ahead_and_injects_pivot() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        let mut armed_at = None;
        for step in 1..=260usize {
            let t = 10 + (step as u32 % 4);
            st.observe(t, step, &toks, &tr, false);
            if st.room(step).is_some() {
                armed_at = Some(step);
                break;
            }
        }
        let det = armed_at.expect("sustained stutter must arm micro-spin");
        assert!(det >= MICRO_MIN_TOKS + CHECK_INTERVAL_TOKS);
        assert_eq!(st.room(det), Some(ANTI_SPIN_ARM_DELAY));
        for c in det..(det + ANTI_SPIN_ARM_DELAY) {
            assert_eq!(st.step_inject(c, false, &toks, &tr, false), None);
        }
        let fire = det + ANTI_SPIN_ARM_DELAY;
        assert_eq!(st.room(fire), Some(0));
        assert_eq!(st.step_inject(fire, false, &toks, &tr, false), Some((Some(9001), false)));
        assert_eq!(st.step_inject(fire + 1, false, &toks, &tr, false), Some((Some(9002), false)));
        assert_eq!(st.step_inject(fire + 2, false, &toks, &tr, false), Some((Some(9003), false)));
        assert_eq!(st.interventions, 1);
        assert_eq!(st.room(fire + 3), None, "speculation resumes immediately after pivot");
    }

    #[test]
    fn hesitation_words_on_novel_prose_never_trigger_micro_spin() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        for step in 1..=600usize {
            let t = if step % 8 == 0 { 601 } else { 10_000 + step as u32 };
            st.observe(t, step, &toks, &tr, false);
            assert_eq!(st.room(step), None, "novel prose with 'wait' must never trip micro-spin at {step}");
        }
    }

    #[test]
    fn rechecks_with_zero_echo_never_trigger_or_force_close() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        for step in 1..=5000usize {
            let t = if step % 400 == 0 {
                501
            } else if step % 400 == 1 {
                502
            } else {
                50_000 + step as u32
            };
            st.observe(t, step, &toks, &tr, false);
            assert_eq!(st.room(step), None, "zero-echo deep reasoning must never trigger at {step}");
        }
        assert_eq!(st.interventions, 0);
    }

    #[test]
    fn recheck_window_resets_after_stage1_and_never_auto_fires_stage2_on_novel_text() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        let mut seq: Vec<u32> = Vec::new();
        for i in 0..220u32 { seq.push(1000 + i); }
        for i in 0..1000u32 { seq.push(3000 + i); }
        for i in 0..220u32 {
            if i == 20 || i == 80 || i == 140 {
                seq.push(501);
                seq.push(502);
            }
            seq.push(1000 + i);
        }
        let mut s1_at = None;
        for (idx, &t) in seq.iter().enumerate() {
            let c = idx + 1;
            st.observe(t, c, &toks, &tr, false);
            if st.room(c).is_some() {
                s1_at = Some(c);
                break;
            }
        }
        let s1 = s1_at.expect("verbatim echo + rechecks past 1200t must arm Stage 1 soft nudge");
        let fire1 = s1 + ANTI_SPIN_ARM_DELAY;
        for k in 0..4 {
            let (_, force_end) = st.step_inject(fire1 + k, false, &toks, &tr, false).unwrap();
            assert!(!force_end);
        }
        assert_eq!(st.interventions, 1);
        assert!(st.recheck_positions.is_empty(), "rechecks MUST clear after Stage 1!");

        let base = fire1 + 4;
        for d in 1..=3000usize {
            st.observe(100_000 + d as u32, base + d, &toks, &tr, false);
            assert_eq!(st.room(base + d), None, "Stage 2 must NOT auto-fire on novel post-nudge text at +{}", d);
        }
        assert_eq!(st.interventions, 1);
    }

    #[test]
    fn severe_post_nudge_verbatim_loop_triggers_force_close() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        let mut c = 0usize;
        for i in 0..300u32 {
            c += 1;
            st.observe(1000 + i, c, &toks, &tr, false);
        }
        for i in 0..950u32 {
            c += 1;
            st.observe(5000 + i, c, &toks, &tr, false);
        }
        let mut s1 = None;
        for _ in 0..3 {
            for i in 0..300u32 {
                c += 1;
                st.observe(1000 + i, c, &toks, &tr, false);
                if st.room(c).is_some() {
                    s1 = Some(c);
                    break;
                }
            }
            if s1.is_some() {
                break;
            }
        }
        let s1 = s1.expect("sustained verbatim repeat must fire Stage 1");
        let fire1 = s1 + ANTI_SPIN_ARM_DELAY;
        for k in 0..4 {
            assert!(!st.step_inject(fire1 + k, false, &toks, &tr, false).unwrap().1);
        }
        c = fire1 + 4;

        let mut s2 = None;
        for _ in 0..5 {
            for i in 0..300u32 {
                c += 1;
                st.observe(1000 + i, c, &toks, &tr, false);
                if st.room(c).is_some() {
                    s2 = Some(c);
                    break;
                }
            }
            if s2.is_some() {
                break;
            }
        }
        let s2 = s2.expect("severe post-nudge verbatim loop (>=70% echo12) must arm force_close");
        let fire2 = s2 + ANTI_SPIN_ARM_DELAY;
        assert_eq!(st.step_inject(fire2, false, &toks, &tr, false), Some((Some(9201), false)));
        assert_eq!(st.step_inject(fire2 + 1, false, &toks, &tr, false), Some((Some(9202), true)));
    }

    #[test]
    fn natural_close_during_arm_delay_cancels_injection() {
        let toks = synthetic_tokens();
        let empty = RegimeVocab::default();
        let tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &empty);
        for step in 1..=260usize {
            st.observe(10 + (step as u32 % 4), step, &toks, &tr, false);
            if st.room(step).is_some() {
                break;
            }
        }
        assert!(st.pending.is_some());
        assert_eq!(st.step_inject(300, true, &toks, &tr, false), None);
        assert!(st.pending.is_none());
        assert_eq!(st.interventions, 0);
    }

    #[test]
    fn fenced_rust_code_rewrites_never_trigger_echo12_false_positive() {
        let toks = synthetic_tokens();
        let vocab = RegimeVocab::from_vocab_pieces(&[
            (1, b"```".to_vec()),
            (2, b"rust".to_vec()),
            (3, b"\n".to_vec()),
            (4, b"\n\n".to_vec()),
        ]);
        let mut tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &vocab);
        let mut c = 0usize;

        // Open ```rust\n and write a 300-token Rust function draft, then close ```\n\n
        for &t in &[1u32, 2, 3] {
            c += 1; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
        }
        for i in 0..300u32 {
            c += 1; let t = 1000 + i; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
        }
        for &t in &[1u32, 4] {
            c += 1; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
        }

        // 950 novel prose tokens
        for i in 0..950u32 {
            c += 1; let t = 5000 + i; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
        }

        // Open ```rust\n again and rewrite the exact same 300-token function twice!
        // Because both drafts live inside FencedCode(Rust), echo12 MUST stay 0.0 (no C10 bug!).
        for _ in 0..2 {
            for &t in &[1u32, 2, 3] {
                c += 1; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
            }
            for i in 0..300u32 {
                c += 1; let t = 1000 + i; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
                assert_eq!(st.room(c), None, "Rust code rewrite must never trip echo12 at {c}");
            }
            for &t in &[1u32, 4] {
                c += 1; tr.observe(t, &vocab); st.observe(t, c, &toks, &tr, true);
            }
        }
        assert_eq!(st.interventions, 0);
    }

    #[test]
    fn boundary_deferral_waits_for_paragraph_break_and_cancels_inside_long_fence() {
        let toks = synthetic_tokens();
        let vocab = RegimeVocab::from_vocab_pieces(&[
            (1, b"```".to_vec()),
            (2, b"rust".to_vec()),
            (3, b"\n".to_vec()),
            (4, b"\n\n".to_vec()),
            (5, b".".to_vec()),
        ]);

        // Case 1: Armed soft nudge waits through 20 mid-sentence tokens until \n\n (token 4),
        // emits token 4 intact, then injects the `para` variant [9111..=9114] on the NEXT step!
        let mut tr = RegimeTracker::new();
        let mut st = AntiSpinState::new(&toks, &[], &vocab);
        st.arm_pending(
            AntiSpinAction::MacroSoftNudge,
            1500,
            SpinSnapshot { mode: "macro", think_tok: 1500, echo12: 0.55, ..Default::default() },
        );
        let arm_at = 1500 + ANTI_SPIN_ARM_DELAY;
        // Stream 20 ordinary tokens past arm_at -> MUST NOT inject mid-sentence!
        for k in 0..20usize {
            let c = arm_at + k;
            assert_eq!(st.step_inject(c, false, &toks, &tr, true), None);
            let t = 2000 + k as u32;
            tr.observe(t, &vocab);
            st.observe(t, c + 1, &toks, &tr, true);
        }
        // Now emit paragraph break token 4 at c = arm_at + 20:
        let c_para = arm_at + 20;
        assert_eq!(st.step_inject(c_para, false, &toks, &tr, true), None, "must not erase the \\n\\n token!");
        tr.observe(4, &vocab);
        st.observe(4, c_para + 1, &toks, &tr, true);
        // VERY NEXT step injects the `para` variant cleanly!
        assert_eq!(st.step_inject(c_para + 1, false, &toks, &tr, true), Some((Some(9111), false)));
        assert_eq!(st.step_inject(c_para + 2, false, &toks, &tr, true), Some((Some(9112), false)));
        assert_eq!(st.step_inject(c_para + 3, false, &toks, &tr, true), Some((Some(9113), false)));
        assert_eq!(st.step_inject(c_para + 4, false, &toks, &tr, true), Some((Some(9114), false)));
        assert_eq!(st.interventions, 1);

        // Case 2: Armed soft nudge enters a long ```rust block that stays open past MAX_DEFER_SOFT
        // -> MUST cancel cleanly instead of corrupting code!
        let mut tr2 = RegimeTracker::new();
        let mut st2 = AntiSpinState::new(&toks, &[], &vocab);
        st2.arm_pending(
            AntiSpinAction::MacroSoftNudge,
            2000,
            SpinSnapshot { mode: "macro", think_tok: 2000, echo12: 0.55, ..Default::default() },
        );
        let arm2 = 2000 + ANTI_SPIN_ARM_DELAY;
        for &t in &[1u32, 2, 3] {
            tr2.observe(t, &vocab);
        }
        for k in 0..=(ANTI_SPIN_MAX_DEFER_SOFT + 2) {
            let c = arm2 + k;
            assert_eq!(st2.step_inject(c, false, &toks, &tr2, true), None);
            let t = 3000 + k as u32;
            tr2.observe(t, &vocab);
            st2.observe(t, c + 1, &toks, &tr2, true);
        }
        assert!(st2.pending.is_none(), "soft nudge must cancel when still inside open code fence");
        assert_eq!(st2.interventions, 0);
    }
}
