//! Deterministic, O(1)-per-token structural regime & clean-boundary detector for `<think>` streams.
//!
//! Preclassifies every vocabulary token once at boot into a compact `u32` bitflag table (`~1 ns`
//! flat-array lookup per emitted token, zero runtime string decoding, zero allocations on the hot
//! path, 100% lockstep-identical across `TP=1..8` and all speculative drafters).
//!
//! Tracks five concrete reasoning regimes inside `<think>`:
//! - [`TextRegime::Prose`]: normal natural-language reasoning paragraphs.
//! - [`TextRegime::FencedCode`]: inside a markdown ```` ```lang ... ``` ```` block, with
//!   deterministic language detection (`rust`, `python`, `js/ts`, `c/cpp/go/java`, `sh`, `sql`,
//!   `json/yaml/toml/xml/html/csv/diff/md`).
//! - [`TextRegime::UnfencedCode`]: unfenced inline code blocks detected from syntax operator /
//!   brace / indentation density.
//! - [`TextRegime::StructuredData`]: JSON/array literals, markdown tables (`| ... |`), or
//!   enumerated timestamp/receipt/record lists (`- S14: [...]`, `07:30 (58), 08:00 (71)`).
//! - [`TextRegime::QuotedExcerpt`]: multi-token verbatim quotes (`"..."`) of task specs/READMEs.
//!
//! Used by [`crate::anti_spin`] (to avoid false-positive `echo12`/recheck triggers on legitimate
//! code revisions, tables, and spec quotes) and by both [`crate::anti_spin`] and
//! [`crate::think_budget`] (to defer soft nudges until a clean paragraph/sentence/line boundary
//! outside open code fences and open brackets/braces/quotes).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

// ── Per-token structural bitflags (bits 0..22 = flags, bits 24..27 = 4-bit CodeLang) ────────

pub const F_FENCE: u32 = 1 << 0;        // contains "```"
pub const F_NEWLINE: u32 = 1 << 1;      // contains '\n'
pub const F_DOUBLE_NL: u32 = 1 << 2;    // contains "\n\n"
pub const F_ENDS_NL: u32 = 1 << 3;      // ends with '\n'
pub const F_STARTS_NL: u32 = 1 << 4;    // starts with '\n'
pub const F_ENDS_WS: u32 = 1 << 5;      // ends with ASCII whitespace
pub const F_SENT_END: u32 = 1 << 6;     // ends a non-decimal, non-abbrev sentence ('.', '!', '?')
pub const F_INDENT: u32 = 1 << 7;       // starts with "  " or '\t'
pub const F_LIST_LEAD: u32 = 1 << 8;    // starts with list/table/quote lead ("- ", "* ", "| ", "> ")
pub const F_PIPE: u32 = 1 << 9;         // contains '|'
pub const F_SEMI: u32 = 1 << 10;        // contains ';'
pub const F_COLON: u32 = 1 << 11;       // contains ':'
pub const F_QUOTE: u32 = 1 << 12;       // odd number of '"' characters
pub const F_OPEN_BRACE: u32 = 1 << 13;  // net '{' > '}'
pub const F_CLOSE_BRACE: u32 = 1 << 14; // net '}' > '{'
pub const F_OPEN_BRACK: u32 = 1 << 15;  // net '[' > ']'
pub const F_CLOSE_BRACK: u32 = 1 << 16; // net ']' > '['
pub const F_OPEN_PAREN: u32 = 1 << 17;  // net '(' > ')'
pub const F_CLOSE_PAREN: u32 = 1 << 18; // net ')' > '('
pub const F_CODE_OP: u32 = 1 << 19;     // strong programming operator or keyword
pub const F_DIGIT_STRUCT: u32 = 1 << 20;// digit + structural delimiter (timestamps, IDs, dates)
pub const F_ENDS_DIGIT: u32 = 1 << 21;  // ends with an ASCII digit (guards "1." / "3.14" splits)
pub const F_BARE_DOT: u32 = 1 << 22;    // bare "." / ". " token (checked against prev F_ENDS_DIGIT)

const F_LANG_SHIFT: u32 = 24;
const F_LANG_MASK: u32 = 0x0F << F_LANG_SHIFT;

/// Programming / data language identified on a markdown code fence opening (` ```lang `).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum CodeLang {
    #[default]
    Unknown = 0,
    Rust = 1,
    Python = 2,
    JavaScript = 3,
    CStyle = 4,
    Shell = 5,
    Sql = 6,
    DataMarkup = 7,
}

impl CodeLang {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Rust,
            2 => Self::Python,
            3 => Self::JavaScript,
            4 => Self::CStyle,
            5 => Self::Shell,
            6 => Self::Sql,
            7 => Self::DataMarkup,
            _ => Self::Unknown,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Rust => "rust",
            Self::Python => "python",
            Self::JavaScript => "js/ts",
            Self::CStyle => "c/cpp/go/java",
            Self::Shell => "shell",
            Self::Sql => "sql",
            Self::DataMarkup => "data/markup",
        }
    }

    fn parse_tag(tag: &str) -> Self {
        match tag.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Self::Rust,
            "python" | "py" | "python3" => Self::Python,
            "js" | "ts" | "javascript" | "typescript" | "jsx" | "tsx" => Self::JavaScript,
            "c" | "cpp" | "c++" | "cc" | "cxx" | "h" | "hpp" | "go" | "golang" | "java"
            | "cs" | "csharp" | "swift" | "kotlin" | "kt" | "zig" | "cuda" | "cu" => Self::CStyle,
            "sh" | "bash" | "zsh" | "shell" | "console" => Self::Shell,
            "sql" | "sqlite" | "postgres" | "postgresql" | "mysql" => Self::Sql,
            "json" | "jsonl" | "yaml" | "yml" | "toml" | "xml" | "html" | "csv" | "tsv"
            | "diff" | "patch" | "md" | "markdown" | "ini" | "txt" | "text" => Self::DataMarkup,
            _ => Self::Unknown,
        }
    }
}

/// Active structural regime inside a `<think>` reasoning stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextRegime {
    #[default]
    Prose,
    FencedCode(CodeLang),
    UnfencedCode,
    StructuredData,
    QuotedExcerpt,
}

impl TextRegime {
    #[inline]
    pub fn is_prose(self) -> bool {
        matches!(self, Self::Prose)
    }

    #[inline]
    pub fn is_code_or_structured(self) -> bool {
        matches!(
            self,
            Self::FencedCode(_) | Self::UnfencedCode | Self::StructuredData
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::FencedCode(CodeLang::Unknown) => "code:fenced",
            Self::FencedCode(CodeLang::Rust) => "code:rust",
            Self::FencedCode(CodeLang::Python) => "code:python",
            Self::FencedCode(CodeLang::JavaScript) => "code:js",
            Self::FencedCode(CodeLang::CStyle) => "code:c-style",
            Self::FencedCode(CodeLang::Shell) => "code:shell",
            Self::FencedCode(CodeLang::Sql) => "code:sql",
            Self::FencedCode(CodeLang::DataMarkup) => "code:data",
            Self::UnfencedCode => "code:unfenced",
            Self::StructuredData => "structured",
            Self::QuotedExcerpt => "quote",
        }
    }
}

/// Quality of the structural boundary immediately after the most recently emitted token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    /// Not a safe injection point (mid-sentence, mid-expression, open delimiter, or mid-code).
    None,
    /// Clean paragraph break (`\n\n`) or freshly closed code fence (` ```\n `) outside delimiters.
    Paragraph,
    /// Clean end of a prose sentence (`.`, `!`, `?`) outside code fences and open delimiters.
    Sentence,
    /// Clean newline outside code fences and open `{}` / `[]` / quotes (e.g. end of a list item).
    LineEnd,
    /// Clean newline inside an open code fence (emergency fallback for hard budget deadlines).
    FenceLine,
}

impl BoundaryKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "timeout",
            Self::Paragraph => "para",
            Self::Sentence => "sent",
            Self::LineEnd => "line",
            Self::FenceLine => "fence-line",
        }
    }
}

const CODE_OP_PATTERNS: &[&str] = &[
    "->", "=>", "::", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "//", "/*", "*/", "#[",
    "fn ", "def ", "let ", "pub ", "impl ", "struct ", "enum ", "match ", "async ", "await ",
    "return ", "import ", "const ", "assert_eq", "SELECT ", "FROM ", "WHERE ",
];

const ABBREV_SUFFIXES: &[&str] = &[
    "e.g.", "i.e.", "vs.", "etc.", "dr.", "mr.", "mrs.", "ms.", "no.", "fig.", "eq.", "sec.",
    "ref.", "st.", "jr.", "sr.", "approx.", "est.", "min.", "max.",
];

/// Classify one decoded vocabulary token piece into its structural bitflags (`u32`).
pub fn classify_piece_bytes(bytes: &[u8]) -> u32 {
    let Ok(s) = std::str::from_utf8(bytes) else {
        return 0;
    };
    classify_piece_str(s)
}

/// Classify one decoded UTF-8 token piece into its structural bitflags (`u32`).
pub fn classify_piece_str(s: &str) -> u32 {
    if s.is_empty() {
        return 0;
    }
    let mut fl: u32 = 0;

    if s.contains("```") {
        fl |= F_FENCE;
    }
    if s.contains('\n') {
        fl |= F_NEWLINE;
    }
    if s.contains("\n\n") {
        fl |= F_DOUBLE_NL;
    }
    if s.ends_with('\n') {
        fl |= F_ENDS_NL;
    }
    if s.starts_with('\n') {
        fl |= F_STARTS_NL;
    }
    let last_b = s.as_bytes()[s.len() - 1];
    if matches!(last_b, b' ' | b'\t' | b'\n' | b'\r') {
        fl |= F_ENDS_WS;
    }
    if last_b.is_ascii_digit() {
        fl |= F_ENDS_DIGIT;
    }

    // Sentence boundary check: strip trailing whitespace and closing quote/bracket/paren, then
    // check for '.', '!', '?' while excluding "..", decimals ("3."), and common abbreviations.
    let trimmed_ws = s.trim_end_matches(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n'));
    let trimmed_close = trimmed_ws.trim_end_matches(|c: char| matches!(c, '"' | '\'' | ')' | ']'));
    if !trimmed_close.is_empty() && !trimmed_close.ends_with("..") {
        let end_ch = trimmed_close.as_bytes()[trimmed_close.len() - 1];
        if matches!(end_ch, b'.' | b'!' | b'?') {
            let prev_is_digit = trimmed_close.len() >= 2
                && trimmed_close.as_bytes()[trimmed_close.len() - 2].is_ascii_digit();
            let low = trimmed_close.to_ascii_lowercase();
            let is_abbrev = end_ch == b'.' && ABBREV_SUFFIXES.iter().any(|a| low.ends_with(a));
            if !prev_is_digit && !is_abbrev {
                fl |= F_SENT_END;
                if trimmed_close == "." {
                    fl |= F_BARE_DOT;
                }
            }
        }
    }

    if s.starts_with("  ") || s.starts_with('\t') {
        fl |= F_INDENT;
    }
    let lead = s.trim_start_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if lead.starts_with("- ")
        || lead.starts_with("* ")
        || lead.starts_with("| ")
        || lead.starts_with("> ")
        || lead.starts_with("+ ")
    {
        fl |= F_LIST_LEAD;
    }
    if s.contains('|') {
        fl |= F_PIPE;
    }
    if s.contains(';') {
        fl |= F_SEMI;
    }
    if s.contains(':') {
        fl |= F_COLON;
    }

    let mut quotes: u32 = 0;
    let mut brace: i32 = 0;
    let mut brack: i32 = 0;
    let mut paren: i32 = 0;
    let mut has_digit = false;
    let mut has_struct_sep = false;
    for &b in s.as_bytes() {
        match b {
            b'"' => quotes += 1,
            b'{' => brace += 1,
            b'}' => brace -= 1,
            b'[' => brack += 1,
            b']' => brack -= 1,
            b'(' => paren += 1,
            b')' => paren -= 1,
            b'0'..=b'9' => has_digit = true,
            b':' | b'-' | b'/' | b',' | b'=' => has_struct_sep = true,
            _ => {}
        }
    }
    if quotes % 2 == 1 {
        fl |= F_QUOTE;
    }
    if brace > 0 {
        fl |= F_OPEN_BRACE;
    } else if brace < 0 {
        fl |= F_CLOSE_BRACE;
    }
    if brack > 0 {
        fl |= F_OPEN_BRACK;
    } else if brack < 0 {
        fl |= F_CLOSE_BRACK;
    }
    if paren > 0 {
        fl |= F_OPEN_PAREN;
    } else if paren < 0 {
        fl |= F_CLOSE_PAREN;
    }

    if CODE_OP_PATTERNS.iter().any(|p| s.contains(p)) {
        fl |= F_CODE_OP;
    }
    if has_digit && has_struct_sep {
        fl |= F_DIGIT_STRUCT;
    }

    let lang = CodeLang::parse_tag(s);
    if lang != CodeLang::Unknown {
        fl |= (lang as u32) << F_LANG_SHIFT;
    }

    // Only keep standalone F_ENDS_WS if it's pure whitespace or carries another structural bit;
    // keeps sparse serialization tiny (~5K tokens instead of ~15K) while preserving exact space checks.
    if fl == F_ENDS_WS && !s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r')) {
        fl = 0;
    }

    fl
}

/// Precomputed structural token LUT wrapped in `Arc` for `O(1)` cloning per request and `~1 ns`
/// per-token lookups. Serializes compactly as a sparse `Vec<(u32, u32)>` (empty when cognitive
/// features are disabled).
#[derive(Clone, Debug, Default)]
pub struct RegimeVocab {
    inner: Option<Arc<RegimeVocabInner>>,
}

#[derive(Debug)]
struct RegimeVocabInner {
    sparse: Vec<(u32, u32)>,
    lut: Vec<u32>,
}

impl PartialEq for RegimeVocab {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) => a.sparse == b.sparse,
            _ => false,
        }
    }
}

impl Eq for RegimeVocab {}

impl serde::Serialize for RegimeVocab {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        static EMPTY: &[(u32, u32)] = &[];
        let slice = self.inner.as_ref().map_or(EMPTY, |i| i.sparse.as_slice());
        slice.serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for RegimeVocab {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let sparse = <Vec<(u32, u32)> as serde::Deserialize>::deserialize(deserializer)?;
        Ok(Self::from_sparse(sparse))
    }
}

impl RegimeVocab {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_none()
    }

    #[inline]
    pub fn sparse_len(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.sparse.len())
    }

    /// O(1) (~1 ns) bitflag lookup for one token ID.
    #[inline]
    pub fn flags(&self, tok: u32) -> u32 {
        let Some(inner) = self.inner.as_ref() else {
            return 0;
        };
        inner.lut.get(tok as usize).copied().unwrap_or(0)
    }

    pub fn from_sparse(mut sparse: Vec<(u32, u32)>) -> Self {
        sparse.retain(|&(_, fl)| fl != 0);
        if sparse.is_empty() {
            return Self { inner: None };
        }
        sparse.sort_unstable_by_key(|&(id, _)| id);
        sparse.dedup_by(|b, a| {
            if a.0 == b.0 {
                a.1 |= b.1;
                true
            } else {
                false
            }
        });
        let max_id = sparse.last().map_or(0, |&(id, _)| id as usize);
        // Guard against pathological synthetic test IDs (e.g. u32::MAX): cap dense LUT at 2M ids.
        let lut_len = (max_id + 1).min(2_000_000);
        let mut lut = vec![0u32; lut_len];
        for &(id, fl) in &sparse {
            if (id as usize) < lut.len() {
                lut[id as usize] = fl;
            }
        }
        Self {
            inner: Some(Arc::new(RegimeVocabInner { sparse, lut })),
        }
    }

    /// Exact full-vocabulary builder over `(token_id, decoded_bytes)` pairs (e.g. `QwenTokenizer::vocab_pieces()`).
    pub fn from_vocab_pieces(pieces: &[(u32, Vec<u8>)]) -> Self {
        let mut sparse = Vec::with_capacity(8192);
        for (id, bytes) in pieces {
            let fl = classify_piece_bytes(bytes);
            if fl != 0 {
                sparse.push((*id, fl));
            }
        }
        Self::from_sparse(sparse)
    }

    /// Process-wide cached exact vocabulary builder (runs once per process in ~15 ms).
    pub fn from_vocab_pieces_cached(pieces: impl FnOnce() -> Vec<(u32, Vec<u8>)>) -> Self {
        static FULL_CACHE: OnceLock<RegimeVocab> = OnceLock::new();
        FULL_CACHE
            .get_or_init(|| {
                let t0 = std::time::Instant::now();
                let raw = pieces();
                let vocab = Self::from_vocab_pieces(&raw);
                if crate::anti_spin::should_log() {
                    crate::reprintln!(
                        "[regime] full vocabulary structural LUT built: {}/{} classified tokens ({:.1} ms, once per process)",
                        vocab.sparse_len(),
                        raw.len(),
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                vocab
            })
            .clone()
    }

    /// Universal encoder-based fallback builder for any model family that only provides
    /// `encode(&str) -> Option<Vec<u32>>`. Classifies single-token structural probes deterministically.
    pub fn from_encoder(encode: impl Fn(&str) -> Option<Vec<u32>>) -> Self {
        const PROBES: &[&str] = &[
            // Fences & whitespace / paragraph breaks
            "```", " ```", "\n```", "\n\n", "\n\n\n", "\n", " \n", " \n\n", "\t", "  ", "    ",
            " ",
            // Sentence endings
            ".", ". ", ".\n", ".\n\n", "!", "! ", "!\n", "?", "? ", "?\n", ").", "].", "\".",
            "'.", ")\n", "]\n", "}\n",
            // Delimiters & punctuation
            "{", " {", "{\n", "}", " }", "}\n\n", "[", " [", "]", " ]", "(", " (", ")", " )",
            "\"", " \"", "\":", ";", ";\n", ":", ": ", "|", " |", "| ", "- ", " - ", "* ", "> ",
            // Code operators & keywords
            "->", " ->", "=>", " =>", "::", "==", " ==", "!=", " !=", "<=", ">=", "&&", "||",
            "+=", "-=", "//", " //", "/*", "*/", "#[", "fn ", " fn ", "def ", " def ", "let ",
            " let ", "pub ", " pub ", "impl ", "struct ", "enum ", "match ", "async ", "await ",
            "return ", " return ", "import ", "const ", "assert_eq!", "SELECT ", "FROM ",
            "WHERE ",
            // Language tags
            "rust", "rs", "python", "py", "js", "ts", "javascript", "typescript", "c", "cpp",
            "go", "java", "sh", "bash", "shell", "sql", "json", "yaml", "yml", "toml", "xml",
            "html", "csv", "diff", "md", "markdown", "txt", "text",
            // Digits
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ];
        let mut sparse = Vec::with_capacity(PROBES.len());
        for &p in PROBES {
            let fl = classify_piece_str(p);
            if fl == 0 {
                continue;
            }
            if let Some(ids) = encode(p) {
                if ids.len() == 1 {
                    sparse.push((ids[0], fl));
                }
            }
        }
        Self::from_sparse(sparse)
    }

    /// Cached wrapper around [`Self::from_encoder`] keyed by `(start_marker, end_marker)`.
    pub fn from_encoder_cached(
        start_marker: &[u32],
        end_marker: &[u32],
        encode: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Self {
        static CACHE: OnceLock<Mutex<HashMap<(Vec<u32>, Vec<u32>), RegimeVocab>>> = OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (start_marker.to_vec(), end_marker.to_vec());
        if let Ok(g) = map.lock() {
            if let Some(cached) = g.get(&key) {
                return cached.clone();
            }
        }
        let built = Self::from_encoder(encode);
        if !built.is_empty() {
            if let Ok(mut g) = map.lock() {
                g.insert(key, built.clone());
            }
        }
        built
    }
}

/// Rolling window width (in tokens) for unfenced-code / structured-data density detection.
const REGIME_WIN: usize = 32;

/// Compact (~192 B), zero-allocation deterministic FSM tracking active reasoning regime and
/// safe injection boundaries token-by-token inside `<think>`.
#[derive(Clone, Debug)]
pub struct RegimeTracker {
    in_fence: bool,
    fence_lang: CodeLang,
    expect_lang_tag: bool,
    just_closed_fence: bool,
    brace_depth: u16,
    brack_depth: u16,
    paren_depth: u16,
    in_double_quote: bool,
    quote_toks: u16,
    prev_ended_nl: bool,
    prev_ended_digit: bool,
    last_was_para: bool,
    last_was_nl: bool,
    last_was_sent: bool,
    win: [u32; REGIME_WIN],
    win_pos: usize,
    win_len: usize,
    current: TextRegime,
    /// Most recent non-prose regime observed (or `None` if pure prose), used to pick a
    /// code/structured-aware nudge right after closing a code block or table.
    recent_non_prose: Option<TextRegime>,
    recent_non_prose_age: usize,
}

impl Default for RegimeTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl RegimeTracker {
    pub fn new() -> Self {
        Self {
            in_fence: false,
            fence_lang: CodeLang::Unknown,
            expect_lang_tag: false,
            just_closed_fence: false,
            brace_depth: 0,
            brack_depth: 0,
            paren_depth: 0,
            in_double_quote: false,
            quote_toks: 0,
            prev_ended_nl: true, // `<think>\n` begins at start of a fresh line
            prev_ended_digit: false,
            last_was_para: false,
            last_was_nl: true,
            last_was_sent: false,
            win: [0; REGIME_WIN],
            win_pos: 0,
            win_len: 0,
            current: TextRegime::Prose,
            recent_non_prose: None,
            recent_non_prose_age: usize::MAX,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advance the deterministic FSM by one model-emitted token.
    pub fn observe(&mut self, tok: u32, vocab: &RegimeVocab) {
        let fl = vocab.flags(tok);
        self.just_closed_fence = false;

        if fl & F_FENCE != 0 {
            if self.in_fence {
                self.in_fence = false;
                self.expect_lang_tag = false;
                self.just_closed_fence = true;
                self.recent_non_prose = Some(TextRegime::FencedCode(self.fence_lang));
                self.recent_non_prose_age = 0;
                self.fence_lang = CodeLang::Unknown;
            } else {
                self.in_fence = true;
                self.fence_lang = CodeLang::Unknown;
                self.expect_lang_tag = true;
            }
            self.brace_depth = 0;
            self.brack_depth = 0;
            self.paren_depth = 0;
            self.in_double_quote = false;
            self.quote_toks = 0;
            self.last_was_para = false;
            self.last_was_nl = fl & F_ENDS_NL != 0;
            self.last_was_sent = false;
            self.prev_ended_nl = self.last_was_nl;
            self.prev_ended_digit = false;
            self.push_win(fl);
            self.recompute_regime();
            return;
        }

        if self.expect_lang_tag {
            let lang_bits = ((fl & F_LANG_MASK) >> F_LANG_SHIFT) as u8;
            if lang_bits != 0 && self.fence_lang == CodeLang::Unknown {
                self.fence_lang = CodeLang::from_u8(lang_bits);
            }
            if fl & F_NEWLINE != 0 {
                self.expect_lang_tag = false;
            }
        }

        if fl & F_OPEN_BRACE != 0 {
            self.brace_depth = self.brace_depth.saturating_add(1);
        }
        if fl & F_CLOSE_BRACE != 0 {
            self.brace_depth = self.brace_depth.saturating_sub(1);
        }
        if fl & F_OPEN_BRACK != 0 {
            self.brack_depth = self.brack_depth.saturating_add(1);
        }
        if fl & F_CLOSE_BRACK != 0 {
            self.brack_depth = self.brack_depth.saturating_sub(1);
        }
        if fl & F_OPEN_PAREN != 0 {
            self.paren_depth = self.paren_depth.saturating_add(1);
        }
        if fl & F_CLOSE_PAREN != 0 {
            self.paren_depth = self.paren_depth.saturating_sub(1);
        }
        if fl & F_QUOTE != 0 {
            self.in_double_quote = !self.in_double_quote;
            if !self.in_double_quote {
                self.quote_toks = 0;
            }
        } else if self.in_double_quote {
            self.quote_toks = self.quote_toks.saturating_add(1);
        }

        let is_para = (fl & F_DOUBLE_NL != 0) || (self.prev_ended_nl && (fl & F_STARTS_NL != 0));
        if is_para && !self.in_fence {
            // Blank line in prose cleanly resets any stray unmatched delimiters ("1)", typos).
            self.brace_depth = 0;
            self.brack_depth = 0;
            self.paren_depth = 0;
            self.in_double_quote = false;
            self.quote_toks = 0;
        }

        // Guard bare "." immediately following a digit ("1." list item, "3.14" decimal).
        let is_sent = (fl & F_SENT_END != 0) && !((fl & F_BARE_DOT != 0) && self.prev_ended_digit);

        self.last_was_para = is_para;
        self.last_was_nl = fl & F_ENDS_NL != 0;
        self.last_was_sent = is_sent;
        self.prev_ended_nl = self.last_was_nl;
        self.prev_ended_digit = fl & F_ENDS_DIGIT != 0;

        self.push_win(fl);
        self.recompute_regime();
    }

    #[inline]
    fn push_win(&mut self, fl: u32) {
        self.win[self.win_pos] = fl;
        self.win_pos = (self.win_pos + 1) % REGIME_WIN;
        if self.win_len < REGIME_WIN {
            self.win_len += 1;
        }
    }

    fn recompute_regime(&mut self) {
        let mut code_ops = 0usize;
        let mut struct_ops = 0usize;
        let mut indents = 0usize;
        for i in 0..self.win_len {
            let x = self.win[i];
            if x & (F_CODE_OP | F_SEMI | F_OPEN_BRACE | F_CLOSE_BRACE) != 0 {
                code_ops += 1;
            }
            if x & (F_PIPE | F_LIST_LEAD | F_DIGIT_STRUCT | F_COLON | F_OPEN_BRACK | F_CLOSE_BRACK)
                != 0
            {
                struct_ops += 1;
            }
            if x & F_INDENT != 0 {
                indents += 1;
            }
        }
        self.current = if self.in_fence {
            TextRegime::FencedCode(self.fence_lang)
        } else if code_ops >= 4
            || (self.brace_depth > 0 && code_ops >= 2)
            || (indents >= 3 && code_ops >= 2)
        {
            TextRegime::UnfencedCode
        } else if self.brack_depth > 0 || self.brace_depth > 0 || struct_ops >= 6 {
            TextRegime::StructuredData
        } else if self.in_double_quote && self.quote_toks >= 8 {
            TextRegime::QuotedExcerpt
        } else {
            TextRegime::Prose
        };

        if !self.current.is_prose() {
            self.recent_non_prose = Some(self.current);
            self.recent_non_prose_age = 0;
        } else {
            self.recent_non_prose_age = self.recent_non_prose_age.saturating_add(1);
        }
    }

    #[inline]
    pub fn regime(&self) -> TextRegime {
        self.current
    }

    #[inline]
    pub fn in_fence(&self) -> bool {
        self.in_fence
    }

    #[inline]
    pub fn last_was_para(&self) -> bool {
        self.last_was_para
    }

    /// True if a code/structured block was active within the last 24 tokens (used to pick a
    /// block-aware soft nudge right after closing a fence or structured enumeration).
    #[inline]
    pub fn recently_left_code_or_structured(&self) -> bool {
        self.recent_non_prose_age <= 24
            && self
                .recent_non_prose
                .is_some_and(|r| r.is_code_or_structured())
    }

    /// Classify the structural boundary immediately after the most recently emitted token.
    pub fn boundary(&self) -> BoundaryKind {
        if self.in_fence {
            return if self.last_was_nl {
                BoundaryKind::FenceLine
            } else {
                BoundaryKind::None
            };
        }
        let delimiters_clean = self.brace_depth == 0
            && self.brack_depth == 0
            && self.paren_depth == 0
            && !self.in_double_quote;
        if delimiters_clean && (self.last_was_para || (self.just_closed_fence && self.last_was_nl)) {
            return BoundaryKind::Paragraph;
        }
        if delimiters_clean && self.current.is_prose() && self.last_was_sent {
            return BoundaryKind::Sentence;
        }
        if self.brace_depth == 0
            && self.brack_depth == 0
            && !self.in_double_quote
            && self.last_was_nl
        {
            return BoundaryKind::LineEnd;
        }
        BoundaryKind::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab() -> RegimeVocab {
        let pieces: Vec<(u32, Vec<u8>)> = vec![
            (1, b"Hello".to_vec()),
            (2, b" world".to_vec()),
            (3, b".".to_vec()),
            (4, b"\n".to_vec()),
            (5, b"\n\n".to_vec()),
            (6, b"```".to_vec()),
            (7, b"rust".to_vec()),
            (8, b"fn ".to_vec()),
            (9, b"moved(".to_vec()),
            (10, b"x: u64".to_vec()),
            (11, b") -> ".to_vec()),
            (12, b"u64 {".to_vec()),
            (13, b"}".to_vec()),
            (14, b"1".to_vec()),
            (15, b"S14:".to_vec()),
            (16, b" [".to_vec()),
            (17, b"\"H-11\"".to_vec()),
            (18, b"]".to_vec()),
            (19, b" \"".to_vec()),
            (20, b"python".to_vec()),
            (21, b"e.g.".to_vec()),
            (22, b"07:30".to_vec()),
            (23, b"DR-1297".to_vec()),
            (24, b"- ".to_vec()),
        ];
        RegimeVocab::from_vocab_pieces(&pieces)
    }

    #[test]
    fn fenced_code_language_and_boundary_safety() {
        let v = test_vocab();
        let mut tr = RegimeTracker::new();
        // Normal prose sentence -> Sentence boundary, then \n\n -> Paragraph boundary
        tr.observe(1, &v); // "Hello"
        assert_eq!(tr.regime(), TextRegime::Prose);
        assert_eq!(tr.boundary(), BoundaryKind::None);
        tr.observe(2, &v); // " world"
        assert_eq!(tr.boundary(), BoundaryKind::None);
        tr.observe(3, &v); // "."
        assert_eq!(tr.boundary(), BoundaryKind::Sentence);
        tr.observe(5, &v); // "\n\n"
        assert_eq!(tr.boundary(), BoundaryKind::Paragraph);

        // Open ```rust\n -> FencedCode(Rust); never Paragraph/Sentence inside fence!
        tr.observe(6, &v); // "```"
        tr.observe(7, &v); // "rust"
        tr.observe(4, &v); // "\n"
        assert_eq!(tr.regime(), TextRegime::FencedCode(CodeLang::Rust));
        assert!(tr.in_fence());
        assert_eq!(tr.boundary(), BoundaryKind::FenceLine);

        tr.observe(8, &v); // "fn "
        tr.observe(9, &v); // "moved("
        tr.observe(12, &v); // "u64 {"
        assert_eq!(tr.boundary(), BoundaryKind::None);

        // Close ```\n\n -> back to Prose + Paragraph boundary + remembers recently left code!
        tr.observe(6, &v); // "```"
        assert!(!tr.in_fence());
        tr.observe(5, &v); // "\n\n"
        assert_eq!(tr.regime(), TextRegime::Prose);
        assert_eq!(tr.boundary(), BoundaryKind::Paragraph);
        assert!(tr.recently_left_code_or_structured());
    }

    #[test]
    fn structured_json_array_and_digit_dot_never_trigger_mid_structure() {
        let v = test_vocab();
        let mut tr = RegimeTracker::new();
        // "1." must NOT look like a sentence end!
        tr.observe(14, &v); // "1"
        tr.observe(3, &v); // "."
        assert_eq!(tr.boundary(), BoundaryKind::None);

        // "e.g." must NOT look like a sentence end!
        tr.observe(21, &v); // "e.g."
        assert_eq!(tr.boundary(), BoundaryKind::None);

        // "S14: [\"H-11\"" -> StructuredData & unsafe mid-array!
        tr.observe(15, &v); // "S14:"
        tr.observe(16, &v); // " ["
        tr.observe(17, &v); // "\"H-11\"" (even quotes -> still balanced!)
        assert_eq!(tr.regime(), TextRegime::StructuredData);
        assert_eq!(tr.boundary(), BoundaryKind::None);
        tr.observe(4, &v); // "\n" while '[' still open -> still None!
        assert_eq!(tr.boundary(), BoundaryKind::None);
        tr.observe(18, &v); // "]" closes array
        tr.observe(5, &v); // "\n\n" -> clean Paragraph boundary!
        assert_eq!(tr.boundary(), BoundaryKind::Paragraph);
    }

    #[test]
    fn sparse_serde_roundtrip_preserves_exact_lut() {
        let v = test_vocab();
        let json = serde_json::to_string(&v).unwrap();
        let v2: RegimeVocab = serde_json::from_str(&json).unwrap();
        assert_eq!(v, v2);
        for id in 0..30u32 {
            assert_eq!(v.flags(id), v2.flags(id));
        }
        // Empty vocab serializes as "[]" and roundtrips to empty.
        let empty = RegimeVocab::default();
        assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");
        let empty2: RegimeVocab = serde_json::from_str("[]").unwrap();
        assert!(empty2.is_empty());
    }
}
