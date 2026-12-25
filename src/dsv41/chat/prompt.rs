//! Special-token boundary tracking for DeepSeek-V4.1 prompt encoding (1:1 parity with
//! `DeepSeek-V4.1-Flash-1214`'s `encoding/encoding.py` `_Prompt` & `tokenize_prompt`).
//!
//! Template-emitted control markers (including those marked `"special": false` in
//! `tokenizer.json`, such as `<｜User｜>`, `<｜Assistant｜>`, `｜DSML｜`, `<think>`, `</think>`,
//! and synthesized `<｜deepseek_image｜>`) are recorded as explicit UTF-8 byte spans while
//! user text, system prompts, and tool results remain plain text.

/// A rendered prompt string together with sorted, non-overlapping UTF-8 byte spans
/// `(start, end)` of template-emitted control tokens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptBuf {
    pub text: String,
    pub spans: Vec<(usize, usize)>,
}

/// Visual grounding tokens permitted inside assistant text, reasoning, and tool-call argument values
/// (ordered longest-match-first, matching `encoding.py`).
const GROUNDING_TOKENS: &[&str] = &[
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

impl PromptBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { text: String::with_capacity(cap), spans: Vec::new() }
    }

    pub fn plain(s: &str) -> Self {
        Self { text: s.to_string(), spans: Vec::new() }
    }

    pub fn special(s: &str) -> Self {
        let mut b = Self::with_capacity(s.len());
        b.push_special(s);
        b
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn push_plain(&mut self, s: &str) {
        self.text.push_str(s);
    }

    pub fn push_special(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(s);
        let end = self.text.len();
        self.spans.push((start, end));
    }

    pub fn push_buf(&mut self, other: &PromptBuf) {
        let offset = self.text.len();
        self.text.push_str(&other.text);
        self.spans.reserve(other.spans.len());
        for &(s, e) in &other.spans {
            self.spans.push((s + offset, e + offset));
        }
    }

    pub fn join(parts: &[PromptBuf], sep: &str) -> Self {
        let total_len: usize = parts.iter().map(|p| p.text.len()).sum::<usize>()
            + sep.len() * parts.len().saturating_sub(1);
        let total_spans: usize = parts.iter().map(|p| p.spans.len()).sum();
        let mut out = Self {
            text: String::with_capacity(total_len),
            spans: Vec::with_capacity(total_spans),
        };
        for (i, part) in parts.iter().enumerate() {
            if i > 0 && !sep.is_empty() {
                out.push_plain(sep);
            }
            out.push_buf(part);
        }
        out
    }

    /// Scan assistant-authored text (`content`, `reasoning_content`, or tool-call argument values)
    /// and mark ONLY the 8 visual grounding markers as special spans; everything else stays plain.
    pub fn assistant_content(s: &str) -> Self {
        let mut out = Self::with_capacity(s.len());
        let mut rest = s;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize)> = None;
            for &tok in GROUNDING_TOKENS {
                if let Some(pos) = rest.find(tok) {
                    let take = match best {
                        None => true,
                        Some((bp, bl)) => pos < bp || (pos == bp && tok.len() > bl),
                    };
                    if take {
                        best = Some((pos, tok.len()));
                    }
                }
            }
            match best {
                Some((pos, len)) => {
                    if pos > 0 {
                        out.push_plain(&rest[..pos]);
                    }
                    out.push_special(&rest[pos..pos + len]);
                    rest = &rest[pos + len..];
                }
                None => {
                    out.push_plain(rest);
                    break;
                }
            }
        }
        out
    }

    /// Format a template with `{name}` placeholders substituting `PromptBuf` values without
    /// rescanning substituted text (preserving special spans of every substituted value).
    pub fn fmt_named(tmpl: &str, vars: &[(&str, &PromptBuf)]) -> Self {
        let mut out = Self::with_capacity(tmpl.len() + 64);
        let mut rest = tmpl;
        while let Some(b) = rest.find('{') {
            if b > 0 {
                out.push_plain(&rest[..b]);
            }
            match rest[b..].find('}') {
                Some(e) => {
                    let name = &rest[b + 1..b + e];
                    match vars.iter().find(|(n, _)| *n == name) {
                        Some((_, v)) => {
                            out.push_buf(v);
                            rest = &rest[b + e + 1..];
                        }
                        None => {
                            out.push_plain("{");
                            rest = &rest[b + 1..];
                        }
                    }
                }
                None => {
                    out.push_plain("{");
                    rest = &rest[b + 1..];
                }
            }
        }
        if !rest.is_empty() {
            out.push_plain(rest);
        }
        out
    }
}
