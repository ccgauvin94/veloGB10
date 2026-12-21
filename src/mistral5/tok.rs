//! Tekken v15 (n4-v6) byte-level BPE tokenizer for Mistral 5 Nano (`tekken.json`).
//!
//! Port of the reference tokenizer semantics:
//!   - 1000 special tokens (ids 0..999), 261144 BPE ranks (ids 1000+r) -> vocab 262144
//!   - hand-coded Tekken v15 pre-tokenization scanner over Unicode general categories
//!   - exact tiktoken-style byte-pair merge using the rank table
//!   - greedy longest-match special tokens when `parse_added_tokens` is set

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use std::collections::HashMap;
use std::path::Path;
use unicode_general_category::{get_general_category, GeneralCategory as GC};

pub const TK_UPPER: u8 = 1 << 0;
pub const TK_LOWER: u8 = 1 << 1;
pub const TK_LETTER: u8 = 1 << 2;
pub const TK_NUMBER: u8 = 1 << 3;
pub const TK_SPACE: u8 = 1 << 4;

#[inline]
fn tekken_flags(cp: i32) -> u8 {
    if cp < 0 {
        return 0;
    }
    if cp < 128 {
        let c = cp as u8;
        if c.is_ascii_uppercase() {
            return TK_UPPER | TK_LETTER;
        }
        if c.is_ascii_lowercase() {
            return TK_LOWER | TK_LETTER;
        }
        if c.is_ascii_digit() {
            return TK_NUMBER;
        }
        if c == b' ' || (b'\t' <= c && c <= b'\r') {
            return TK_SPACE;
        }
        return 0;
    }
    if cp == 0x85 {
        return TK_SPACE;
    }
    let Some(ch) = char::from_u32(cp as u32) else {
        return 0;
    };
    match get_general_category(ch) {
        GC::UppercaseLetter | GC::TitlecaseLetter => TK_UPPER | TK_LETTER,
        GC::LowercaseLetter => TK_LOWER | TK_LETTER,
        GC::ModifierLetter | GC::OtherLetter => TK_UPPER | TK_LOWER | TK_LETTER,
        GC::NonspacingMark | GC::SpacingMark | GC::EnclosingMark => TK_UPPER | TK_LOWER,
        GC::DecimalNumber | GC::LetterNumber | GC::OtherNumber => TK_NUMBER,
        GC::SpaceSeparator | GC::LineSeparator | GC::ParagraphSeparator => TK_SPACE,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
struct CpInfo {
    cp: i32,
    off: usize,
    len: usize,
    flag: u8,
}

/// Decode one UTF-8 codepoint at `off`, strict (returns None on invalid sequence).
fn utf8_char_at(bytes: &[u8], off: usize) -> Option<(char, usize)> {
    if off >= bytes.len() {
        return None;
    }
    let b0 = bytes[off];
    if b0 < 0x80 {
        return Some((b0 as char, 1));
    }
    let len = if b0 & 0xE0 == 0xC0 {
        2
    } else if b0 & 0xF0 == 0xE0 {
        3
    } else if b0 & 0xF8 == 0xF0 {
        4
    } else {
        return None;
    };
    if off + len > bytes.len() {
        return None;
    }
    let s = std::str::from_utf8(&bytes[off..off + len]).ok()?;
    let ch = s.chars().next()?;
    Some((ch, ch.len_utf8()))
}

/// Tekken v15 pre-tokenization: returns byte spans [begin, end) of pieces.
pub fn split_tekken_v15(text: &[u8]) -> Vec<(usize, usize)> {
    let mut pieces = Vec::new();
    if text.is_empty() {
        return pieces;
    }
    let mut cps: Vec<CpInfo> = Vec::with_capacity(text.len());
    let mut off = 0usize;
    while off < text.len() {
        let lead = text[off];
        if lead < 0x80 {
            cps.push(CpInfo { cp: lead as i32, off, len: 1, flag: tekken_flags(lead as i32) });
            off += 1;
            continue;
        }
        if let Some((ch, len)) = utf8_char_at(text, off) {
            let cp = ch as i32;
            cps.push(CpInfo { cp, off, len, flag: tekken_flags(cp) });
            off += len;
        } else {
            cps.push(CpInfo { cp: -1, off, len: 1, flag: 0 });
            off += 1;
        }
    }
    let n = cps.len();
    let is_prefix = |idx: usize| -> bool {
        let c = &cps[idx];
        c.cp != '\r' as i32 && c.cp != '\n' as i32 && (c.flag & (TK_LETTER | TK_NUMBER)) == 0
    };
    let is_u = |idx: usize| -> bool { (cps[idx].flag & TK_UPPER) != 0 };
    let is_l = |idx: usize| -> bool { (cps[idx].flag & TK_LOWER) != 0 };
    let is_num = |idx: usize| -> bool { (cps[idx].flag & TK_NUMBER) != 0 };
    let is_ws = |idx: usize| -> bool { (cps[idx].flag & TK_SPACE) != 0 };
    let is_punct_other =
        |idx: usize| -> bool { (cps[idx].flag & (TK_SPACE | TK_LETTER | TK_NUMBER)) == 0 };
    let is_nl = |idx: usize| -> bool {
        cps[idx].cp == '\r' as i32 || cps[idx].cp == '\n' as i32
    };

    let match_u_star_l_plus = |start: usize| -> usize {
        let mut u_end = start;
        while u_end < n && is_u(u_end) {
            u_end += 1;
        }
        let mut j = u_end;
        loop {
            if j < n && is_l(j) {
                let mut end = j + 1;
                while end < n && is_l(end) {
                    end += 1;
                }
                return end;
            }
            if j == start {
                break;
            }
            j -= 1;
        }
        0
    };
    let match_u_plus_l_star = |start: usize| -> usize {
        if start >= n || !is_u(start) {
            return 0;
        }
        let mut end = start + 1;
        while end < n && is_u(end) {
            end += 1;
        }
        while end < n && is_l(end) {
            end += 1;
        }
        end
    };

    pieces.reserve(n / 3 + 4);
    let mut i = 0usize;
    while i < n {
        let mut end = 0usize;
        if is_prefix(i) {
            end = match_u_star_l_plus(i + 1);
        }
        if end == 0 {
            end = match_u_star_l_plus(i);
        }
        if end == 0 {
            if is_prefix(i) {
                end = match_u_plus_l_star(i + 1);
            }
            if end == 0 {
                end = match_u_plus_l_star(i);
            }
        }
        if end == 0 && is_num(i) {
            let mut run_end = i + 1;
            while run_end < n && is_num(run_end) {
                run_end += 1;
            }
            let run_len = run_end - i;
            let take = if run_len % 3 == 0 { 3 } else { run_len % 3 };
            end = i + take;
        }
        if end == 0 {
            let mut p_start = i;
            if cps[i].cp == b' ' as i32 && i + 1 < n && is_punct_other(i + 1) {
                p_start = i + 1;
            }
            if p_start < n && is_punct_other(p_start) {
                end = p_start + 1;
                while end < n && is_punct_other(end) {
                    end += 1;
                }
                while end < n && (is_nl(end) || cps[end].cp == b'/' as i32) {
                    end += 1;
                }
            }
        }
        if end == 0 && is_ws(i) {
            let mut ws_end = i + 1;
            while ws_end < n && is_ws(ws_end) {
                ws_end += 1;
            }
            let mut last_nl: Option<usize> = None;
            for j in (i..ws_end).rev() {
                if is_nl(j) {
                    last_nl = Some(j);
                    break;
                }
            }
            if let Some(j) = last_nl {
                end = j + 1;
            } else if ws_end == n {
                end = ws_end;
            } else if ws_end - i >= 2 {
                end = ws_end - 1;
            } else {
                end = ws_end;
            }
        }
        if end <= i {
            end = i + 1;
        }
        let byte_begin = cps[i].off;
        let byte_end = cps[end - 1].off + cps[end - 1].len;
        pieces.push((byte_begin, byte_end));
        i = end;
    }
    pieces
}

pub struct TekkenTokenizer {
    pub num_special: usize,
    pub vocab_size: usize,
    decoded: Vec<Vec<u8>>,
    special: Vec<bool>,
    control: Vec<bool>,
    rank: HashMap<Vec<u8>, u32>,
    special_by_name: HashMap<String, u32>,
    /// (bytes, id) sorted longest-first, id ascending on equal length.
    special_list: Vec<(Vec<u8>, u32)>,
    special_first: HashMap<u8, Vec<usize>>,
    pub default_stop_ids: Vec<u32>,
    pub valid_efforts: Vec<String>,
    pub default_effort: String,
}

impl TekkenTokenizer {
    pub fn load(dir_or_file: &Path) -> Result<Self> {
        let path = if dir_or_file.is_file() {
            dir_or_file.to_path_buf()
        } else {
            dir_or_file.join("tekken.json")
        };
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(raw).context("parse tekken.json")?;
        let cfg = root.get("config").context("tekken.json: missing config")?;
        let vocab_size = cfg
            .get("default_vocab_size")
            .and_then(|x| x.as_u64())
            .context("tekken.json: default_vocab_size")? as usize;
        let num_special = cfg
            .get("default_num_special_tokens")
            .and_then(|x| x.as_u64())
            .context("tekken.json: default_num_special_tokens")? as usize;
        if vocab_size <= num_special {
            bail!("tekken.json: vocab_size {vocab_size} <= special {num_special}");
        }
        let inner_sz = vocab_size - num_special;
        let mut decoded: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut special = vec![false; vocab_size];
        let mut control = vec![false; vocab_size];
        let mut special_by_name: HashMap<String, u32> = HashMap::new();
        let mut special_list: Vec<(Vec<u8>, u32)> = Vec::new();

        if let Some(arr) = root.get("special_tokens").and_then(|x| x.as_array()) {
            for st in arr {
                let rank = st.get("rank").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if rank >= num_special {
                    bail!("tekken.json: special rank {rank} out of range");
                }
                let tok_str = st
                    .get("token_str")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let is_ctrl = st.get("is_control").and_then(|x| x.as_bool()).unwrap_or(true);
                decoded[rank] = tok_str.as_bytes().to_vec();
                special[rank] = true;
                control[rank] = is_ctrl;
                if !tok_str.is_empty() {
                    special_by_name.insert(tok_str.clone(), rank as u32);
                    special_list.push((tok_str.into_bytes(), rank as u32));
                }
            }
        }
        for i in 0..num_special {
            if !special[i] {
                let filler = format!("<SPECIAL_{i}>");
                decoded[i] = filler.as_bytes().to_vec();
                special[i] = true;
                control[i] = true;
                special_by_name.insert(filler.clone(), i as u32);
                special_list.push((filler.into_bytes(), i as u32));
            }
        }
        // longest-first, id ascending on equal length
        special_list.sort_by(|a, b| {
            b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1))
        });
        let mut special_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (idx, (bytes, _)) in special_list.iter().enumerate() {
            if let Some(&b) = bytes.first() {
                special_first.entry(b).or_default().push(idx);
            }
        }

        let vocab = root
            .get("vocab")
            .and_then(|x| x.as_array())
            .context("tekken.json: vocab array missing")?;
        if vocab.len() < inner_sz {
            bail!("tekken.json: vocab shorter than {inner_sz}");
        }
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut rank: HashMap<Vec<u8>, u32> = HashMap::with_capacity(inner_sz * 2);
        for entry in vocab.iter().take(inner_sz) {
            let r = entry.get("rank").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            if r >= inner_sz {
                bail!("tekken.json: vocab rank {r} out of range");
            }
            let enc = entry
                .get("token_bytes")
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let bytes = b64
                .decode(enc)
                .with_context(|| format!("tekken.json: token rank {r} bad base64"))?;
            rank.insert(bytes.clone(), r as u32);
            decoded[num_special + r] = bytes;
        }

        let mut valid_efforts = vec!["low".to_string(), "high".to_string(), "max".to_string()];
        let mut default_effort = "high".to_string();
        if let Some(re) = root.pointer("/model_settings_builder/reasoning_effort") {
            if let Some(vals) = re.get("values").and_then(|x| x.as_array()) {
                let v: Vec<String> = vals
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect();
                if !v.is_empty() {
                    valid_efforts = v;
                }
            }
            if let Some(d) = re.get("default").and_then(|x| x.as_str()) {
                default_effort = d.to_string();
            }
        }
        let eos = special_by_name.get("</s>").copied().unwrap_or(2);
        Ok(Self {
            num_special,
            vocab_size,
            decoded,
            special,
            control,
            rank,
            special_by_name,
            special_list,
            special_first,
            default_stop_ids: vec![eos],
            valid_efforts,
            default_effort,
        })
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_by_name.get(name).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    fn encode_piece_bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&r) = self.rank.get(piece) {
            out.push(self.num_special as u32 + r);
            return;
        }
        if piece.len() == 1 {
            out.push(self.num_special as u32 + piece[0] as u32);
            return;
        }
        const INF: i32 = i32::MAX;
        #[derive(Clone, Copy)]
        struct Part {
            start: usize,
            rank: i32,
        }
        let len = piece.len();
        let mut parts: Vec<Part> = (0..=len).map(|i| Part { start: i, rank: INF }).collect();
        let get_rank = |parts: &[Part], idx: usize| -> i32 {
            if idx + 2 >= parts.len() {
                return INF;
            }
            let b = parts[idx].start;
            let e = parts[idx + 2].start;
            match self.rank.get(&piece[b..e]) {
                Some(&r) => r as i32,
                None => INF,
            }
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].rank = get_rank(&parts, i);
        }
        while parts.len() > 2 {
            let mut best_rank = INF;
            let mut best_i = 0usize;
            let m = parts.len() - 2;
            for i in 0..m {
                if parts[i].rank < best_rank {
                    best_rank = parts[i].rank;
                    best_i = i;
                }
            }
            if best_rank == INF {
                break;
            }
            parts.remove(best_i + 1);
            parts[best_i].rank = get_rank(&parts, best_i);
            if best_i > 0 {
                parts[best_i - 1].rank = get_rank(&parts, best_i - 1);
            }
        }
        for i in 0..parts.len().saturating_sub(1) {
            let b = parts[i].start;
            let e = parts[i + 1].start;
            match self.rank.get(&piece[b..e]) {
                Some(&r) => out.push(self.num_special as u32 + r),
                None => {
                    for k in b..e {
                        out.push(self.num_special as u32 + piece[k] as u32);
                    }
                }
            }
        }
    }

    fn encode_plain_bytes(&self, text: &[u8], out: &mut Vec<u32>) {
        for (b, e) in split_tekken_v15(text) {
            self.encode_piece_bpe(&text[b..e], out);
        }
    }

    /// Encode UTF-8 text. When `parse_added_tokens` is true, known special-token strings are
    /// recognised and emitted as their ids (greedy longest match).
    pub fn encode(&self, text: &str, parse_added_tokens: bool) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_bytes(text.as_bytes(), parse_added_tokens, &mut out);
        out
    }

    pub fn encode_bytes(&self, text: &[u8], parse_added_tokens: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if !parse_added_tokens {
            self.encode_plain_bytes(text, out);
            return;
        }
        let mut plain_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            let mut matched: Option<(u32, usize)> = None;
            if let Some(cands) = self.special_first.get(&text[pos]) {
                for &idx in cands {
                    let (bytes, id) = &self.special_list[idx];
                    if text[pos..].starts_with(bytes) {
                        matched = Some((*id, bytes.len()));
                        break;
                    }
                }
            }
            if let Some((id, mlen)) = matched {
                if pos > plain_start {
                    self.encode_plain_bytes(&text[plain_start..pos], out);
                }
                out.push(id);
                pos += mlen;
                plain_start = pos;
            } else {
                pos += 1;
            }
        }
        if plain_start < text.len() {
            self.encode_plain_bytes(&text[plain_start..], out);
        }
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            let i = id as usize;
            if i >= self.decoded.len() {
                continue;
            }
            if skip_special && self.special[i] {
                continue;
            }
            out.extend_from_slice(&self.decoded[i]);
        }
        out
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> Option<TekkenTokenizer> {
        for dir in [
            "/home/colin/work/velogb10",
            "/home/colin/velo-src",
            "/mnt/data/model-archive/mistral-5-nano-95b-a7b-preview-mxfp4",
        ] {
            let p = Path::new(dir).join("tekken.json");
            if p.is_file() {
                return Some(TekkenTokenizer::load(Path::new(dir)).unwrap());
            }
        }
        None
    }

    #[test]
    fn pretokenizer_basic() {
        assert_eq!(split_tekken_v15(b"Hello world!"), vec![(0, 5), (5, 11), (11, 12)]);
        assert_eq!(
            split_tekken_v15(b"12345"),
            vec![(0, 2), (2, 5)]
        );
        assert_eq!(
            split_tekken_v15(b"don't stop"),
            vec![(0, 3), (3, 5), (5, 10)]
        );
    }

    #[test]
    fn encode_matches_reference_hello_world() {
        let Some(tok) = load() else { return };
        let ids = tok.encode("Hello world!", true);
        assert_eq!(ids, vec![21424, 7451, 1033]);
        assert_eq!(tok.decode(&ids, false), "Hello world!");
        assert_eq!(tok.special_id("<s>"), Some(1));
        assert_eq!(tok.special_id("[INST]"), Some(3));
        assert_eq!(
            tok.encode("The quick brown fox jumps over 13 lazy dogs.\nSecond line... [INST] not special", false),
            vec![2599, 15327, 47938, 142486, 148678, 2584, 1032, 1990, 58479, 61652, 1452, 17744, 4171, 2104, 1638, 213975, 1093, 1913, 7894]
        );
        assert_eq!(
            tok.encode("def f(x):\n    return x**2 + 0.5  # code", false),
            vec![2884, 1302, 3978, 3620, 1284, 1919, 1875, 1468, 1050, 1677, 1032, 1048, 1046, 1053, 1032, 2391, 4830]
        );
        assert_eq!(
            tok.encode("1234567890 and 2026-12-18", false),
            vec![1049, 16557, 28299, 22756, 1413, 1032, 1050, 11234, 1045, 1690, 1045, 2023]
        );
        assert_eq!(
            tok.encode("Café naïve — Ελληνικά 日本語 🚀", false),
            vec![1067, 27583, 191875, 1651, 3206, 231801, 55244, 72127, 54456, 14809, 1154, 1128]
        );
    }
}
