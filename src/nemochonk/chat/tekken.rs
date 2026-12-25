//! `nemochonk::chat::tekken` — Native Rust Tekken v15 (`tekken.json`) byte-level BPE
//! tokenizer and streaming UTF-8 decoder.
//!
//! Layout (`tekken.json` v15):
//! - IDs `0..num_special_tokens` (`0..1000`): special/control tokens (`special_tokens[rank]`).
//! - IDs `num_special_tokens..vocab_size` (`1000..262144`): base64-encoded BPE byte pieces
//!   (`vocab[i].rank + 1000`), where `i < 256` maps 1-to-1 to raw single bytes `0x00..=0xFF`.
//! - Ordinary text is encoded strictly via `encode_ordinary` (special token strings inside
//!   ordinary text are never interpreted as control IDs; control IDs are emitted explicitly
//!   by `nemochonk::chat::template`).

use anyhow::{anyhow, ensure, Context, Result};
use base64::Engine as _;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// Named special token IDs in Tekken v15 (`tekken.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TekkenSpecialIds {
    pub unk: u32,
    pub bos: u32,
    pub eos: u32,
    pub inst: u32,
    pub end_inst: u32,
    pub available_tools: u32,
    pub end_available_tools: u32,
    pub tool_results: u32,
    pub end_tool_results: u32,
    pub tool_calls: u32,
    pub img: u32,
    pub pad: u32,
    pub img_break: u32,
    pub img_end: u32,
    pub prefix: u32,
    pub middle: u32,
    pub suffix: u32,
    pub system_prompt: u32,
    pub end_system_prompt: u32,
    pub tool_content: u32,
    pub args: u32,
    pub call_id: u32,
    pub think: u32,
    pub end_think: u32,
    pub model_settings: u32,
    pub end_model_settings: u32,
}

impl Default for TekkenSpecialIds {
    fn default() -> Self {
        Self {
            unk: 0,
            bos: 1,
            eos: 2,
            inst: 3,
            end_inst: 4,
            available_tools: 5,
            end_available_tools: 6,
            tool_results: 7,
            end_tool_results: 8,
            tool_calls: 9,
            img: 10,
            pad: 11,
            img_break: 12,
            img_end: 13,
            prefix: 14,
            middle: 15,
            suffix: 16,
            system_prompt: 17,
            end_system_prompt: 18,
            tool_content: 19,
            args: 32,
            call_id: 33,
            think: 34,
            end_think: 35,
            model_settings: 36,
            end_model_settings: 37,
        }
    }
}

/// Image grid parameters parsed from `tekken.json["image"]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TekkenImageConfig {
    pub image_patch_size: usize,
    pub max_image_size: usize,
    pub spatial_merge_size: usize,
}

impl Default for TekkenImageConfig {
    fn default() -> Self {
        Self {
            image_patch_size: 14,
            max_image_size: 1540,
            spatial_merge_size: 2,
        }
    }
}

impl TekkenImageConfig {
    #[inline]
    pub fn block_size(self) -> usize {
        self.image_patch_size * self.spatial_merge_size
    }
}

/// Model settings capabilities parsed from `tekken.json["model_settings_builder"]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenModelSettingsSpec {
    pub reasoning_effort_values: Vec<String>,
    pub reasoning_effort_default: Option<String>,
    pub reasoning_effort_accepts_none: bool,
    pub supports_json_schema: bool,
}

impl Default for TekkenModelSettingsSpec {
    fn default() -> Self {
        Self {
            reasoning_effort_values: vec!["low".into(), "high".into(), "max".into()],
            reasoning_effort_default: Some("high".into()),
            reasoning_effort_accepts_none: true,
            supports_json_schema: true,
        }
    }
}

impl TekkenModelSettingsSpec {
    pub fn supports_effort(&self, val: &str) -> bool {
        self.reasoning_effort_values.iter().any(|v| v == val)
    }
}

#[derive(Deserialize)]
struct RawTekkenJson {
    config: RawTekkenConfig,
    vocab: Vec<RawVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<RawSpecialEntry>,
    #[serde(default)]
    image: Option<RawImageConfig>,
    #[serde(default)]
    model_settings_builder: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawTekkenConfig {
    #[serde(default = "default_vocab_sz")]
    default_vocab_size: usize,
    #[serde(default = "default_num_special")]
    default_num_special_tokens: usize,
    #[serde(default)]
    version: String,
}

fn default_vocab_sz() -> usize {
    262_144
}
fn default_num_special() -> usize {
    1_000
}

#[derive(Deserialize)]
struct RawVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct RawSpecialEntry {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

#[derive(Deserialize)]
struct RawImageConfig {
    #[serde(default = "default_patch_sz")]
    image_patch_size: usize,
    #[serde(default = "default_max_img_sz")]
    max_image_size: usize,
    #[serde(default = "default_merge_sz")]
    spatial_merge_size: usize,
}

fn default_patch_sz() -> usize {
    14
}
fn default_max_img_sz() -> usize {
    1540
}
fn default_merge_sz() -> usize {
    2
}

#[derive(Clone, Debug)]
pub struct SpecialTokenInfo {
    pub id: u32,
    pub text: String,
    pub is_control: bool,
}

/// Compiled anchored branch regexes reproducing Tekken v15's exact 8-branch pattern
/// (including right-aligned 3-digit lookahead and trailing-whitespace lookahead) without
/// backtracking engines.
struct PreTokRegex {
    word_lower: Regex,
    word_upper: Regex,
    digits: Regex,
    punct: Regex,
    newlines: Regex,
    ws: Regex,
}

fn pretok_regex() -> &'static PreTokRegex {
    static RE: OnceLock<PreTokRegex> = OnceLock::new();
    RE.get_or_init(|| PreTokRegex {
        // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        word_lower: Regex::new(
            r"\A[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        )
        .expect("tekken word_lower regex"),
        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        word_upper: Regex::new(
            r"\A[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        )
        .expect("tekken word_upper regex"),
        // Branches 3+4: contiguous Unicode digits split right-to-left in groups of 3
        digits: Regex::new(r"\A\p{N}+").expect("tekken digits regex"),
        // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        punct: Regex::new(r"\A ?[^\s\p{L}\p{N}]+[\r\n/]*").expect("tekken punct regex"),
        // Branch 6: \s*[\r\n]+
        newlines: Regex::new(r"\A\s*[\r\n]+").expect("tekken newlines regex"),
        // Branches 7+8: \s+(?!\S) | \s+
        ws: Regex::new(r"\A\s+").expect("tekken ws regex"),
    })
}

/// Split `text` into exact Tekken v15 pre-token slices.
pub fn split_tekken_pieces(text: &str) -> Vec<&str> {
    let re = pretok_regex();
    let mut out = Vec::with_capacity((text.len() / 3).max(4));
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let rem = &text[pos..];
        if let Some(m) = re.word_lower.find(rem) {
            out.push(&rem[..m.end()]);
            pos += m.end();
            continue;
        }
        if let Some(m) = re.word_upper.find(rem) {
            out.push(&rem[..m.end()]);
            pos += m.end();
            continue;
        }
        if let Some(m) = re.digits.find(rem) {
            // Exact equivalence to `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`:
            // split the contiguous run of `count` Unicode digit chars right-to-left into groups of 3.
            let run = &rem[..m.end()];
            let char_starts: Vec<usize> = run.char_indices().map(|(i, _)| i).collect();
            let n_chars = char_starts.len();
            let first = match n_chars % 3 {
                0 => 3,
                r => r,
            };
            let mut idx = 0usize;
            while idx < n_chars {
                let step = if idx == 0 { first } else { 3 };
                let end_idx = (idx + step).min(n_chars);
                let b0 = char_starts[idx];
                let b1 = if end_idx < n_chars {
                    char_starts[end_idx]
                } else {
                    run.len()
                };
                out.push(&run[b0..b1]);
                idx = end_idx;
            }
            pos += m.end();
            continue;
        }
        if let Some(m) = re.punct.find(rem) {
            out.push(&rem[..m.end()]);
            pos += m.end();
            continue;
        }
        if let Some(m) = re.newlines.find(rem) {
            out.push(&rem[..m.end()]);
            pos += m.end();
            continue;
        }
        if let Some(m) = re.ws.find(rem) {
            let run = &rem[..m.end()];
            // Branch 7: `\s+(?!\S)` leaves the final single whitespace char if followed by `\S`
            // and the run has >= 2 chars; otherwise Branch 8 `\s+` consumes the whole run.
            if pos + m.end() < len {
                let mut iter = run.char_indices();
                let first_opt = iter.next();
                let last_opt = iter.next_back();
                if let (Some(_), Some((last_b, _))) = (first_opt, last_opt) {
                    out.push(&run[..last_b]);
                    pos += last_b;
                    continue;
                }
            }
            out.push(run);
            pos += m.end();
            continue;
        }
        // Fallback: advance one UTF-8 scalar (should be unreachable because branches cover all chars).
        let ch_len = rem.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push(&rem[..ch_len]);
        pos += ch_len;
    }
    out
}

/// Native Rust Tekken v15 tokenizer.
pub struct TekkenTokenizer {
    pub version: String,
    pub vocab_size: usize,
    pub num_special_tokens: u32,
    pub special_ids: TekkenSpecialIds,
    pub image_cfg: TekkenImageConfig,
    pub model_settings: TekkenModelSettingsSpec,
    specials: Vec<SpecialTokenInfo>,
    /// BPE byte pieces indexed by `rank = id - num_special_tokens`.
    bpe_bytes: Vec<Vec<u8>>,
    /// Exact byte-slice -> BPE rank (`0..inner_vocab_size`).
    ranks: HashMap<Vec<u8>, u32>,
    /// Lazy cached vocabulary byte trie for `crate::json_schema` constrained decoding.
    vocab_cache: OnceLock<std::sync::Arc<crate::json_schema::VocabTable>>,
}

impl TekkenTokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tekken.json");
        ensure!(path.is_file(), "tekken.json not found in {}", model_dir.display());
        Self::from_file(&path)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw_bytes = std::fs::read(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let raw: RawTekkenJson = serde_json::from_slice(&raw_bytes)
            .with_context(|| format!("parsing {}", path.display()))?;

        let vocab_size = raw.config.default_vocab_size;
        let num_special = raw.config.default_num_special_tokens;
        ensure!(
            vocab_size > num_special,
            "invalid tekken.json: vocab_size={vocab_size} <= num_special_tokens={num_special}"
        );
        let inner_vocab = vocab_size - num_special;
        ensure!(
            raw.vocab.len() >= inner_vocab,
            "tekken.json vocab has {} entries, need at least {inner_vocab}",
            raw.vocab.len()
        );

        let mut specials: Vec<SpecialTokenInfo> = (0..num_special)
            .map(|i| SpecialTokenInfo {
                id: i as u32,
                text: format!("<SPECIAL_{i}>"),
                is_control: true,
            })
            .collect();
        for sp in &raw.special_tokens {
            let idx = sp.rank as usize;
            if idx < num_special {
                specials[idx] = SpecialTokenInfo {
                    id: sp.rank,
                    text: sp.token_str.clone(),
                    is_control: sp.is_control,
                };
            }
        }

        let mut special_ids = TekkenSpecialIds::default();
        for sp in &specials {
            match sp.text.as_str() {
                "<unk>" => special_ids.unk = sp.id,
                "<s>" => special_ids.bos = sp.id,
                "</s>" => special_ids.eos = sp.id,
                "[INST]" => special_ids.inst = sp.id,
                "[/INST]" => special_ids.end_inst = sp.id,
                "[AVAILABLE_TOOLS]" => special_ids.available_tools = sp.id,
                "[/AVAILABLE_TOOLS]" => special_ids.end_available_tools = sp.id,
                "[TOOL_RESULTS]" => special_ids.tool_results = sp.id,
                "[/TOOL_RESULTS]" => special_ids.end_tool_results = sp.id,
                "[TOOL_CALLS]" => special_ids.tool_calls = sp.id,
                "[IMG]" => special_ids.img = sp.id,
                "<pad>" => special_ids.pad = sp.id,
                "[IMG_BREAK]" => special_ids.img_break = sp.id,
                "[IMG_END]" => special_ids.img_end = sp.id,
                "[PREFIX]" => special_ids.prefix = sp.id,
                "[MIDDLE]" => special_ids.middle = sp.id,
                "[SUFFIX]" => special_ids.suffix = sp.id,
                "[SYSTEM_PROMPT]" => special_ids.system_prompt = sp.id,
                "[/SYSTEM_PROMPT]" => special_ids.end_system_prompt = sp.id,
                "[TOOL_CONTENT]" => special_ids.tool_content = sp.id,
                "[ARGS]" => special_ids.args = sp.id,
                "[CALL_ID]" => special_ids.call_id = sp.id,
                "[THINK]" => special_ids.think = sp.id,
                "[/THINK]" => special_ids.end_think = sp.id,
                "[MODEL_SETTINGS]" => special_ids.model_settings = sp.id,
                "[/MODEL_SETTINGS]" => special_ids.end_model_settings = sp.id,
                _ => {}
            }
        }

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut bpe_bytes = vec![Vec::new(); inner_vocab];
        let mut ranks = HashMap::with_capacity(inner_vocab + inner_vocab / 4);
        for entry in raw.vocab.iter().take(inner_vocab) {
            let r = entry.rank as usize;
            ensure!(r < inner_vocab, "tekken vocab rank {r} >= inner_vocab {inner_vocab}");
            let bytes = b64
                .decode(entry.token_bytes.as_bytes())
                .with_context(|| format!("base64 decode tekken rank {r}"))?;
            ranks.insert(bytes.clone(), entry.rank);
            bpe_bytes[r] = bytes;
        }

        let image_cfg = match raw.image {
            Some(ic) => TekkenImageConfig {
                image_patch_size: ic.image_patch_size,
                max_image_size: ic.max_image_size,
                spatial_merge_size: ic.spatial_merge_size,
            },
            None => TekkenImageConfig::default(),
        };

        let model_settings = parse_model_settings_spec(raw.model_settings_builder.as_ref());

        Ok(Self {
            version: raw.config.version,
            vocab_size,
            num_special_tokens: num_special as u32,
            special_ids,
            image_cfg,
            model_settings,
            specials,
            bpe_bytes,
            ranks,
            vocab_cache: OnceLock::new(),
        })
    }

    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special_tokens
    }

    #[inline]
    pub fn special_str(&self, id: u32) -> Option<&str> {
        self.specials.get(id as usize).map(|s| s.text.as_str())
    }

    /// Raw byte slice for a regular BPE token (`id >= num_special_tokens`).
    #[inline]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if id < self.num_special_tokens {
            return None;
        }
        self.bpe_bytes
            .get((id - self.num_special_tokens) as usize)
            .map(|v| v.as_slice())
    }

    /// Exact byte-slice representation for `json_schema` vocabulary compilation and logprobs.
    /// Special tokens return their UTF-8 string bytes; BPE tokens return their raw byte piece.
    pub fn piece_bytes_for_vocab(&self, id: u32) -> &[u8] {
        if let Some(b) = self.token_bytes(id) {
            b
        } else if let Some(s) = self.special_str(id) {
            s.as_bytes()
        } else {
            &[]
        }
    }

    /// Exact `encode_ordinary(text)` (never turns literal `"[INST]"` etc. into special IDs).
    /// `ST-PF-029`: For `text.len() >= 16_384`, splits regex pieces once and BPE-encodes chunks
    /// in parallel across `host_pool::parallel_for` (100% bit-identical to sequential).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if text.len() < 16_384 {
            return self.encode_ordinary_seq(text);
        }
        let pieces: Vec<&str> = split_tekken_pieces(text);
        if pieces.len() < 256 {
            return self.encode_ordinary_seq(text);
        }
        let mut per_piece: Vec<Vec<u32>> = vec![Vec::new(); pieces.len()];
        let out_ptr = crate::host_pool::SendMutPtr(per_piece.as_mut_ptr());
        crate::host_pool::parallel_for(pieces.len(), 64, |lo, hi| {
            let out_p = &out_ptr;
            let off = self.num_special_tokens;
            for i in lo..hi {
                let pb = pieces[i].as_bytes();
                let dst = unsafe { &mut *out_p.0.add(i) };
                if let Some(&rank) = self.ranks.get(pb) {
                    dst.push(rank + off);
                } else {
                    self.bpe_encode_piece(pb, dst);
                }
            }
        });
        let total: usize = per_piece.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for mut v in per_piece {
            out.append(&mut v);
        }
        out
    }

    fn encode_ordinary_seq(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 3).max(8));
        let off = self.num_special_tokens;
        for piece in split_tekken_pieces(text) {
            let pb = piece.as_bytes();
            if let Some(&rank) = self.ranks.get(pb) {
                out.push(rank + off);
            } else {
                self.bpe_encode_piece(pb, &mut out);
            }
        }
        out
    }

    /// Standard `tiktoken` minimum-rank leftmost-tie-break byte-pair merge.
    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        if n == 0 {
            return;
        }
        let off = self.num_special_tokens;
        if n == 1 {
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r + off);
            } else {
                out.push(piece[0] as u32 + off);
            }
            return;
        }

        // parts[i] = (byte_start, merge_rank_of_pair_starting_at_i)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(n + 1);
        for i in 0..n {
            let pair_rank = if i + 1 < n {
                self.ranks
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, pair_rank));
        }
        parts.push((n, u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            let num_pairs = parts.len().saturating_sub(2);
            for i in 0..num_pairs {
                let r = parts[i].1;
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge pair at `min_idx`: drop `parts[min_idx + 1]`.
            parts.remove(min_idx + 1);

            // Recompute pair rank at `min_idx` (new span merged with successor).
            if min_idx + 2 < parts.len() {
                let s = parts[min_idx].0;
                let e = parts[min_idx + 2].0;
                parts[min_idx].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            } else {
                parts[min_idx].1 = u32::MAX;
            }
            // Recompute pair rank at `min_idx - 1` (predecessor merged with new span).
            if min_idx > 0 {
                let s = parts[min_idx - 1].0;
                let e = parts[min_idx + 1].0;
                parts[min_idx - 1].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            }
        }

        for i in 0..(parts.len() - 1) {
            let sl = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&r) = self.ranks.get(sl) {
                out.push(r + off);
            } else {
                // Byte fallback (guaranteed present in ranks 0..256).
                for &b in sl {
                    out.push(b as u32 + off);
                }
            }
        }
    }

    /// Decode token IDs into UTF-8. Contiguous runs of regular BPE tokens are concatenated
    /// before UTF-8 decoding so split multi-byte characters reconstruct cleanly.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                if !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&buf));
                    buf.clear();
                }
                if !skip_special_tokens {
                    if let Some(s) = self.special_str(id) {
                        out.push_str(s);
                    }
                }
            } else if let Some(bytes) = self.token_bytes(id) {
                buf.extend_from_slice(bytes);
            } else {
                return Err(anyhow!("token id {id} out of vocab range {}", self.vocab_size));
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        Ok(out)
    }

    /// Single-token piece display for `logprobs` (lossy UTF-8 string of raw token bytes or special text).
    pub fn token_str_lossy(&self, id: u32) -> String {
        if let Some(b) = self.token_bytes(id) {
            String::from_utf8_lossy(b).into_owned()
        } else if let Some(s) = self.special_str(id) {
            s.to_string()
        } else {
            format!("<UNK_{id}>")
        }
    }

    /// Raw bytes for one token ID (used by OpenAI `logprobs` byte arrays).
    pub fn token_raw_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(b) = self.token_bytes(id) {
            b.to_vec()
        } else if let Some(s) = self.special_str(id) {
            s.as_bytes().to_vec()
        } else {
            Vec::new()
        }
    }

    /// Cached `crate::json_schema::VocabTable` for JSON Schema FSM structured outputs.
    pub fn vocab_table(&self) -> std::sync::Arc<crate::json_schema::VocabTable> {
        self.vocab_cache
            .get_or_init(|| {
                let mut pieces = Vec::with_capacity(self.bpe_bytes.len());
                let off = self.num_special_tokens;
                for (r, b) in self.bpe_bytes.iter().enumerate() {
                    pieces.push((off + r as u32, b.clone()));
                }
                std::sync::Arc::new(crate::json_schema::VocabTable::build(pieces))
            })
            .clone()
    }
}

fn parse_model_settings_spec(v: Option<&serde_json::Value>) -> TekkenModelSettingsSpec {
    let Some(obj) = v.and_then(|x| x.as_object()) else {
        return TekkenModelSettingsSpec::default();
    };
    let mut spec = TekkenModelSettingsSpec {
        reasoning_effort_values: Vec::new(),
        reasoning_effort_default: None,
        reasoning_effort_accepts_none: true,
        supports_json_schema: obj.contains_key("json_schema"),
    };
    if let Some(re) = obj.get("reasoning_effort").and_then(|x| x.as_object()) {
        if let Some(arr) = re.get("values").and_then(|x| x.as_array()) {
            spec.reasoning_effort_values = arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
        }
        spec.reasoning_effort_default = re
            .get("default")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        spec.reasoning_effort_accepts_none = re
            .get("accepts_none")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);
    }
    if spec.reasoning_effort_values.is_empty() {
        spec.reasoning_effort_values = vec!["low".into(), "high".into(), "max".into()];
        spec.reasoning_effort_default = Some("high".into());
    }
    spec
}

/// Incremental UTF-8 byte decoder for streaming Tekken BPE tokens without corrupting
/// multi-byte codepoints (emojis, CJK, accented characters) split across token boundaries.
#[derive(Default, Debug, Clone)]
pub struct TekkenStreamDecoder {
    pending: Vec<u8>,
}

impl TekkenStreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push raw bytes from a BPE token and return all newly completed valid UTF-8 text.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let up_to = e.valid_up_to();
                    if up_to > 0 {
                        // Safety: `0..up_to` is guaranteed valid UTF-8 by `Utf8Error::valid_up_to`.
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..up_to]) {
                            out.push_str(prefix);
                        }
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete trailing multi-byte sequence (1..3 bytes): hold for next token.
                            self.pending.drain(..up_to);
                            break;
                        }
                        Some(bad_len) => {
                            // Genuinely invalid byte sequence: replace with U+FFFD and continue.
                            out.push('\u{FFFD}');
                            self.pending.drain(..(up_to + bad_len));
                        }
                    }
                }
            }
        }
        out
    }

    /// Push a Tekken token ID (`id >= num_special_tokens` emits bytes; special IDs flush pending).
    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: u32) -> String {
        if let Some(b) = tok.token_bytes(id) {
            self.push_bytes(b)
        } else {
            self.flush()
        }
    }

    /// Flush any incomplete trailing bytes on turn boundary or EOS.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_tekken_pieces_matches_reference_rules() {
        assert_eq!(
            split_tekken_pieces("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(split_tekken_pieces("1234567"), vec!["1", "234", "567"]);
        assert_eq!(split_tekken_pieces("123456"), vec!["123", "456"]);
        assert_eq!(split_tekken_pieces("12345"), vec!["12", "345"]);
        assert_eq!(
            split_tekken_pieces("   \n\n  foo"),
            vec!["   \n\n", " ", " foo"]
        );
    }

    #[test]
    fn stream_decoder_handles_split_emoji() {
        let mut dec = TekkenStreamDecoder::new();
        assert_eq!(dec.push_bytes(&[0xF0, 0x9F]), "");
        assert!(dec.has_pending());
        assert_eq!(dec.push_bytes(&[0x9A]), "");
        assert_eq!(dec.push_bytes(&[0x80]), "🚀");
        assert!(!dec.has_pending());
        assert_eq!(dec.push_bytes(&[0xF0, 0x9F, 0x94]), "");
        assert_eq!(dec.push_bytes(&[0xA5]), "🔥");
    }

    #[test]
    fn live_nano_tekken_vectors_match_exactly() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").is_file() {
            return;
        }
        let tok = TekkenTokenizer::from_dir(dir).expect("load Nano tekken.json");
        assert_eq!(tok.vocab_size, 262_144);
        assert_eq!(tok.num_special_tokens, 1_000);
        assert_eq!(tok.special_ids.bos, 1);
        assert_eq!(tok.special_ids.eos, 2);
        assert_eq!(tok.special_ids.think, 34);
        assert_eq!(tok.special_ids.end_think, 35);
        assert_eq!(tok.special_ids.model_settings, 36);
        assert_eq!(tok.special_ids.end_model_settings, 37);

        // Verified reference BPE vectors from Tekken v15:
        assert_eq!(tok.encode_ordinary("Hello, world!"), vec![21424, 1044, 7451, 1033]);
        assert_eq!(tok.encode_ordinary("1234567"), vec![1049, 16557, 28299]);
        assert_eq!(tok.encode_ordinary("123456"), vec![9768, 17635]);
        assert_eq!(tok.encode_ordinary("12345"), vec![1690, 20500]);
        assert_eq!(tok.encode_ordinary("   \n\n  foo"), vec![152062, 1032, 54714]);
        assert_eq!(
            tok.encode_ordinary("[INST]Hello[/INST][THINK]"),
            vec![1091, 213975, 1093, 21424, 40002, 213975, 3612, 10339, 46300, 1093]
        );
        assert_eq!(tok.encode_ordinary("🚀🔥"), vec![9895, 1154, 1128, 105736, 1165]);
        assert_eq!(tok.encode_ordinary("日本語テスト"), vec![238579, 247718]);
        assert_eq!(tok.encode_ordinary("café"), vec![2352, 61989]);

        // Round-trip streaming decode on split emoji + CJK:
        let mut sd = TekkenStreamDecoder::new();
        let mut s = String::new();
        for id in tok.encode_ordinary("🚀🔥日本語テスト café") {
            s.push_str(&sd.push_token(&tok, id));
        }
        s.push_str(&sd.flush());
        assert_eq!(s, "🚀🔥日本語テスト café");

        // `ST-PF-029` parallel >= 16 KiB bit-exact equivalence check vs sequential:
        let unit = "Hello, world! 1234567 [INST]foo[/INST] 🚀🔥日本語テスト café fn bar(x: usize) -> usize { x + 1 }\n";
        let big = unit.repeat(300); // > 24 KiB, > 256 pieces
        assert!(big.len() >= 16_384);
        assert_eq!(tok.encode_ordinary(&big), tok.encode_ordinary_seq(&big));
    }
}
