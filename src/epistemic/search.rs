//! Entity-anchored query synthesis, Jaccard deduplication, and async web-evidence retrieval.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use regex::Regex;
use std::sync::OnceLock;

use crate::batch::{BatchRequest, TokEvent};
use crate::epistemic::config::{EpistemicConfig, LookupBackend};
use crate::epistemic::vitals::tail_chars;
use crate::server::{AppState, tok_channel};
use crate::tokenizer::{ChatMessage, ThinkingMode};

/// Runtime-owned opening delimiter for injected mid-thought web evidence.
/// Also monitored by the orchestrator to block emergent in-context self-invocation.
pub const EVIDENCE_OPEN_PREFIX: &str = "[Web evidence for \"";

/// One cleaned search snippet returned by Brave Search or a custom search endpoint.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub title: String,
    pub domain: String,
    pub snippet: String,
}

/// Extract the most recent user message text from a chat conversation.
pub fn extract_user_question(messages: &[ChatMessage]) -> String {
    for m in messages.iter().rev() {
        if m.role == "user" {
            if let Some(txt) = m.content.as_deref() {
                let t = txt.trim();
                if !t.is_empty() {
                    return t.chars().take(600).collect();
                }
            }
        }
    }
    String::new()
}

/// Extract explicit specification / protocol / CVE / crate anchor identifiers from the user
/// question so early `<think>` spikes cannot drift to adjacent protocols (e.g., TLS RFC 8701
/// instead of HTTP/3 RFC 9114).
pub fn extract_anchor_entities(user_question: &str) -> Vec<String> {
    static SPEC_RE: OnceLock<Regex> = OnceLock::new();
    let re = SPEC_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:RFC\s*\d{3,5}|PEP\s*\d{2,4}|FIPS\s*\d{2,4}|CVE-\d{4}-\d{4,7}|HTTP/\d(?:\.\d)?|TLS\s*1\.\d)\b")
            .expect("valid anchor regex")
    });
    let mut out = Vec::new();
    for m in re.find_iter(user_question) {
        let s = m.as_str().split_whitespace().collect::<Vec<_>>().join(" ");
        if !out.iter().any(|x: &String| x.eq_ignore_ascii_case(&s)) {
            out.push(s);
        }
    }
    out.truncate(4);
    out
}

/// Word-Jaccard similarity check (`>= 0.45`) preventing duplicate lookups for the same sub-fact.
pub fn query_too_similar(q: &str, seen: &[String]) -> bool {
    let w1 = query_word_set(q);
    if w1.is_empty() {
        return true;
    }
    for s in seen {
        let w2 = query_word_set(s);
        if w2.is_empty() {
            continue;
        }
        let inter = w1.intersection(&w2).count();
        let union = w1.union(&w2).count();
        if union > 0 && (inter as f32 / union as f32) >= 0.45 {
            return true;
        }
    }
    false
}

fn query_word_set(s: &str) -> HashSet<String> {
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    let re = WORD_RE.get_or_init(|| Regex::new(r"[a-z0-9._-]+").expect("valid word regex"));
    const STOP: &[&str] = &[
        "the", "for", "and", "in", "of", "to", "what", "is", "exact", "which", "a", "an",
    ];
    let low = s.to_ascii_lowercase();
    re.find_iter(&low)
        .map(|m| m.as_str().to_string())
        .filter(|w| w.len() > 1 && !STOP.contains(&w.as_str()))
        .collect()
}

/// Outcome of `synthesize_lookup_query`: either a clean web search query or a skip reason + preview.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SynthQuery {
    Query(String),
    Skip { reason: &'static str, raw: String },
}

/// Use the already-loaded scheduler (`max_new=32, T=0, no_think`) to turn the exact uncertain
/// `<think>` tail into a sharp 4-9 word entity-anchored search query, or `SynthQuery::Skip`
/// when the model abstains (`NONE`) or emits meta-commentary on a closed/synthetic task.
pub async fn synthesize_lookup_query(
    state: &AppState,
    user_question: &str,
    think_tail: &str,
    flagged_tok: &str,
    top3: &[(String, f32)],
) -> SynthQuery {
    let anchors = extract_anchor_entities(user_question);
    let anchor_hint = if anchors.is_empty() {
        String::new()
    } else {
        format!(
            "\nKey spec/protocol identifiers from the user question (preserve any that apply to this sub-fact): {}\n",
            anchors.join(", ")
        )
    };
    let top3_str = top3
        .iter()
        .map(|(t, p)| format!("{t:?} ({p:.2})"))
        .collect::<Vec<_>>()
        .join(", ");
    let q_prompt = format!(
        "User question: {user_question}{anchor_hint}\n\
         Current internal thought (ending right at an uncertain fact):\n...{}\n\
         Uncertain token: {flagged_tok:?} (competing candidates: [{top3_str}])\n\n\
         Write ONE concise 4-9 word neutral web search query to verify the exact public real-world \
         fact, flag, version, date, RFC, API, formula, or identifier that the thought just hesitated \
         on. If the uncertainty is only about private/local workspace files, fictional/synthetic \
         scenario entities, or internal reasoning logic that cannot be verified on the public web, \
         output ONLY the single word NONE. Do NOT repeat an unverified guess or flag name from the \
         thought, and do NOT drift to an unrelated protocol or version. Output ONLY the raw search \
         query or NONE, no quotes or explanation.",
        tail_chars(think_tail, 320)
    );

    let msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: Some(
                "Output ONLY a concise 4-9 word web search query, or NONE if there is no public real-world fact to verify. No punctuation, quotes, or explanation."
                    .to_string(),
            ),
            images: Vec::new(),
            unsupported_parts: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            layout: Vec::new(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: Some(q_prompt),
            images: Vec::new(),
            unsupported_parts: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            layout: Vec::new(),
        },
    ];

    let ctk = serde_json::json!({ "enable_thinking": false });
    let encoded = state.tokenizer.encode_chat_template(
        &msgs,
        None,
        Some("none"),
        Some(&ctk),
        ThinkingMode::Off,
        true,
    );
    let Ok((_, prompt_ids)) = encoded else {
        return SynthQuery::Skip {
            reason: "encode_err",
            raw: String::new(),
        };
    };

    if crate::server::generation_room(state.max_seq_len, prompt_ids.len(), state.decode_headroom)
        .is_none()
    {
        return SynthQuery::Skip {
            reason: "ctx_full",
            raw: String::new(),
        };
    }

    let (tx, mut rx, bl) = tok_channel();
    let req = BatchRequest {
        prompt: prompt_ids,
        max_new: 32,
        temperature: 0.0,
        received_at: Instant::now(),
        top_p: 1.0,
        top_k: 1,
        rep_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        min_p: 0.0,
        min_new: 0,
        ignore_eos: false,
        tx,
        seed: Some(42),
        ckpt_at: None,
        domain: crate::batch::Domain::General,
        image_embeds: None,
        image_spans: Vec::new(),
        schema: None,
        thinking_budget: None,
        logprobs: None,
        prompt_logprobs: false,
    };

    if state.scheduler.send(req).is_err() {
        return SynthQuery::Skip {
            reason: "sched_closed",
            raw: String::new(),
        };
    }

    let mut out_ids = Vec::with_capacity(32);
    let deadline = tokio::time::timeout(Duration::from_secs(6), async {
        while let Some(ev) = crate::server::recv_counted(&mut rx, &bl).await {
            match ev {
                TokEvent::Tok(t) => out_ids.push(t),
                TokEvent::Finish { .. } => break,
                _ => {}
            }
        }
    })
    .await;
    drop(rx);

    if deadline.is_err() || out_ids.is_empty() {
        return SynthQuery::Skip {
            reason: "synth_timeout",
            raw: String::new(),
        };
    }

    let raw = state.tokenizer.decode_chat(&out_ids);
    let clean = match filter_synthesized_query(&raw) {
        Ok(q) => q,
        Err(reason) => {
            return SynthQuery::Skip {
                reason,
                raw: sanitize_synthesized_query(&raw).chars().take(140).collect(),
            };
        }
    };

    // Single-spec entity anchor guard: if the user question names exactly one RFC/PEP/FIPS/CVE
    // and the synthesizer dropped it while writing a generic query (like GREASE without RFC 9114),
    // prepend the anchor so retrieval cannot drift into another protocol!
    if anchors.len() == 1 {
        let anc = &anchors[0];
        let digits: String = anc.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && !clean.contains(&digits) {
            return SynthQuery::Query(format!("{anc} {clean}"));
        }
    }
    SynthQuery::Query(clean)
}

/// Sanitize and validate a model-synthesized lookup query, rejecting explicit `NONE` abstentions
/// and meta-commentary sentences (e.g. closed/synthetic workspace explanations).
pub fn filter_synthesized_query(raw: &str) -> std::result::Result<String, &'static str> {
    let clean = sanitize_synthesized_query(raw);
    if clean.is_empty() {
        return Err("too_short");
    }

    let low = clean.to_ascii_lowercase();

    // 1. Explicit abstention token (`NONE`, `NO_SEARCH`, `N/A`, or `NONE: ...`).
    const EXACT_ABSTAIN: &[&str] = &[
        "none",
        "no_search",
        "no search",
        "no_lookup",
        "no lookup",
        "n/a",
        "na",
        "skip",
        "null",
    ];
    const PREFIX_ABSTAIN: &[&str] = &[
        "none ",
        "none:",
        "none -",
        "none—",
        "none,",
        "none(",
        "no_search ",
        "no_search:",
        "no search ",
        "no_lookup ",
    ];
    if EXACT_ABSTAIN.contains(&low.as_str())
        || PREFIX_ABSTAIN.iter().any(|p| low.starts_with(p))
    {
        return Err("abstain_none");
    }

    // 2. Meta-sentence / refusal / commentary filter.
    const META_PREFIXES: &[&str] = &[
        "the user",
        "user is asking",
        "user's ",
        "i need to",
        "i should",
        "i cannot",
        "i can't",
        "i don't",
        "there is no",
        "this is not",
        "this is a",
        "this task",
        "this question",
        "this request",
        "the uncertain",
        "the internal",
        "the thought",
        "the prompt",
        "the model",
        "no web search",
        "no search",
        "no lookup",
        "cannot be verified",
        "not a real-world",
        "no real-world",
        "sorry",
        "note:",
        "explanation:",
    ];
    const META_SUBSTRS: &[&str] = &[
        "not a real-world",
        "no real-world",
        "closed synthetic",
        "closed environment",
        "synthetic environment",
        "synthetic scenario",
        "fictional/synthetic",
        "fictional scenario",
        "cannot be verified",
        "can't be verified",
        "web search query",
        "verifiable external fact",
        "internal reasoning step",
        "no fact to verify",
        "nothing to search",
    ];
    if META_PREFIXES.iter().any(|p| low.starts_with(p))
        || META_SUBSTRS.iter().any(|s| low.contains(s))
    {
        return Err("meta_sentence");
    }

    // 3. Multi-sentence or verbose prose (> 14 words or contains a sentence break).
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.len() > 14 || clean.contains(". ") || clean.contains("? ") {
        return Err("too_long_meta");
    }

    // 4. Too short (< 3 chars, or single word without a digit like an RFC/CVE/version).
    if clean.len() < 3 || (words.len() < 2 && !clean.chars().any(|c| c.is_ascii_digit())) {
        return Err("too_short");
    }

    Ok(clean)
}

fn sanitize_synthesized_query(raw: &str) -> String {
    // Strip any stray <think>...</think> if a non-Qwen template ignored enable_thinking=false.
    let body = if let Some(idx) = raw.rfind("</think>") {
        &raw[idx + "</think>".len()..]
    } else {
        raw
    };
    let line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    line.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ';'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Format top-2 retrieved snippets into the concise, runtime-owned mid-thought evidence block.
pub fn format_evidence_block(query: &str, results: &[SearchResult], continuation_only: bool) -> String {
    if results.is_empty() {
        return if continuation_only {
            " no results returned]\nContinuing my reasoning carefully:\n".to_string()
        } else {
            format!(
                "\n\n{EVIDENCE_OPEN_PREFIX}{query}\": no results returned]\n\
                 Continuing my reasoning carefully:\n"
            )
        };
    }
    let mut lines = Vec::with_capacity(results.len().min(3) + 3);
    if !continuation_only {
        lines.push(format!("\n\n{EVIDENCE_OPEN_PREFIX}{query}\":"));
    } else {
        lines.push(String::new());
    }
    for r in results.iter().take(3) {
        lines.push(format!("  - {} ({}): {}", r.title, r.domain, r.snippet));
    }
    lines.push("]".to_string());
    lines.push(
        "Using the verified web evidence above directly, I can now proceed cleanly:\n".to_string(),
    );
    lines.join("\n")
}

/// Execute an async web search via `curl` (zero new Rust TLS/HTTP crate dependencies).
pub async fn fetch_web_snippets(
    cfg: &EpistemicConfig,
    query: &str,
) -> Result<(Vec<SearchResult>, f64)> {
    let t0 = Instant::now();
    let enc_q = url_encode(query);
    let (url, extra_headers): (String, Vec<String>) = match &cfg.backend {
        LookupBackend::Brave { api_key } => (
            format!(
                "https://api.search.brave.com/res/v1/web/search?q={enc_q}&count=3&extra_snippets=true"
            ),
            vec![
                "Accept: application/json".to_string(),
                format!("X-Subscription-Token: {api_key}"),
            ],
        ),
        LookupBackend::Endpoint { url } => {
            let full = if url.contains("{query}") {
                url.replace("{query}", &enc_q)
            } else if url.contains('?') {
                format!("{url}&q={enc_q}")
            } else {
                format!("{url}?q={enc_q}&format=json")
            };
            (full, vec!["Accept: application/json".to_string()])
        }
    };

    let mut last_err = None;
    for attempt in 0..2 {
        let mut cmd = tokio::process::Command::new("curl");
        cmd.arg("-sS")
            .arg("--max-time")
            .arg("8")
            .arg("--compressed")
            .arg("-w")
            .arg("\n%{http_code}");
        for h in &extra_headers {
            cmd.arg("-H").arg(h);
        }
        cmd.arg(&url);

        let out = cmd.output().await.context("spawn curl for epistemic lookup")?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !out.status.success() {
            let err_s = String::from_utf8_lossy(&out.stderr);
            last_err = Some(anyhow!("curl exited {}: {}", out.status, err_s.trim()));
            tokio::time::sleep(Duration::from_millis(400)).await;
            continue;
        }
        let raw = String::from_utf8_lossy(&out.stdout);
        let (body, code_str) = match raw.rsplit_once('\n') {
            Some((b, c)) => (b, c.trim()),
            None => (raw.as_ref(), "000"),
        };
        if code_str == "429" && attempt == 0 {
            tokio::time::sleep(Duration::from_millis(1200)).await;
            continue;
        }
        if code_str != "200" {
            return Err(anyhow!("search endpoint HTTP {code_str}"));
        }
        let parsed = parse_search_json(body)?;
        return Ok((parsed, ms));
    }
    Err(last_err.unwrap_or_else(|| anyhow!("search request failed")))
}

/// Parse either Brave Search JSON (`web.results[]`) or generic/SearXNG JSON (`results[]`).
pub fn parse_search_json(body: &str) -> Result<Vec<SearchResult>> {
    let v: serde_json::Value = serde_json::from_str(body).context("parse search JSON")?;
    let arr = v
        .pointer("/web/results")
        .and_then(|x| x.as_array())
        .or_else(|| v.get("results").and_then(|x| x.as_array()));
    let Some(items) = arr else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len().min(3));
    for item in items.iter().take(3) {
        let title_raw = item.get("title").and_then(|x| x.as_str()).unwrap_or("");
        let url_raw = item.get("url").and_then(|x| x.as_str()).unwrap_or("");
        let mut desc = item
            .get("description")
            .or_else(|| item.get("content"))
            .or_else(|| item.get("snippet"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(extras) = item.get("extra_snippets").and_then(|x| x.as_array()) {
            if let Some(ex) = extras.first().and_then(|x| x.as_str()) {
                if !ex.is_empty() && !desc.contains(ex) {
                    if !desc.is_empty() {
                        desc.push(' ');
                    }
                    desc.push_str(ex);
                }
            }
        }
        let title = clean_snippet(title_raw, 80);
        let snippet = clean_snippet(&desc, 220);
        let domain = extract_domain(url_raw);
        if !title.is_empty() || !snippet.is_empty() {
            out.push(SearchResult {
                title,
                domain,
                snippet,
            });
        }
    }
    Ok(out)
}

fn clean_snippet(raw: &str, max_chars: usize) -> String {
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    let re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("valid html tag regex"));
    let no_tags = re.replace_all(raw, "");
    let unescaped = no_tags
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
        .replace(['¶', '·'], " ");
    let collapsed = unescaped.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(max_chars).collect()
}

fn extract_domain(url: &str) -> String {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    rest.split('/').next().unwrap_or("").to_string()
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_extraction_and_dedup() {
        let q = "In RFC 9114 (HTTP/3), what is the exact formula for GREASE frame types?";
        let anc = extract_anchor_entities(q);
        assert_eq!(anc, vec!["RFC 9114", "HTTP/3"]);

        assert!(query_too_similar(
            "SQLite STRICT tables version introduced",
            &["SQLite STRICT tables introduced version number".to_string()]
        ));
        assert!(!query_too_similar(
            "PostgreSQL version introduced Serializable Snapshot Isolation SSI",
            &["SQLite STRICT tables introduced version number".to_string()]
        ));
    }

    #[test]
    fn filters_none_abstentions_and_meta_sentences() {
        // Explicit abstentions
        assert_eq!(filter_synthesized_query("NONE"), Err("abstain_none"));
        assert_eq!(filter_synthesized_query("none."), Err("abstain_none"));
        assert_eq!(
            filter_synthesized_query("NONE: closed synthetic environment"),
            Err("abstain_none")
        );
        assert_eq!(filter_synthesized_query("NO_SEARCH"), Err("abstain_none"));
        assert_eq!(filter_synthesized_query("N/A"), Err("abstain_none"));

        // Actual meta-sentences observed on closed-environment tasks
        assert_eq!(
            filter_synthesized_query(
                "The user is asking about a closed synthetic environment with specific files to analyze using run_python. This is not a real-world fact that can be verified via web search"
            ),
            Err("meta_sentence")
        );
        assert_eq!(
            filter_synthesized_query(
                "The user's request is about managing a synthetic appointment calendar in a closed environment. There is no real-world fact to verify here — the "
            ),
            Err("meta_sentence")
        );
        assert_eq!(
            filter_synthesized_query(
                "The user's thought process isn't about a verifiable external fact — it's an internal reasoning step about expense report logic."
            ),
            Err("meta_sentence")
        );
        assert_eq!(
            filter_synthesized_query(
                "I need to produce a web search query based on the user's thought"
            ),
            Err("meta_sentence")
        );
        assert_eq!(
            filter_synthesized_query(
                "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
            ),
            Err("too_long_meta")
        );
        assert_eq!(
            filter_synthesized_query("PostgreSQL 9.1 SSI. SQLite 3.37 STRICT"),
            Err("too_long_meta")
        );

        // Legitimate real-world queries must pass cleanly (including technical "synthetic")
        assert_eq!(
            filter_synthesized_query("\"SQLite STRICT tables version introduced\""),
            Ok("SQLite STRICT tables version introduced".to_string())
        );
        assert_eq!(
            filter_synthesized_query("PostgreSQL version introduced Serializable Snapshot Isolation SSI"),
            Ok("PostgreSQL version introduced Serializable Snapshot Isolation SSI".to_string())
        );
        assert_eq!(
            filter_synthesized_query("synthetic data generation PyTorch differential privacy"),
            Ok("synthetic data generation PyTorch differential privacy".to_string())
        );
        assert_eq!(
            filter_synthesized_query("CVE-2024-3094"),
            Ok("CVE-2024-3094".to_string())
        );
    }

    #[test]
    fn parses_brave_and_generic_json() {
        let brave = r#"{"web":{"results":[{"title":"STRICT &amp; Tables","url":"https://www.sqlite.org/stricttables.html","description":"<b>SQLite</b> 3.37.0 ¶ strict typing","extra_snippets":["released 2021-11-27"]}]}}"#;
        let res = parse_search_json(brave).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].title, "STRICT & Tables");
        assert_eq!(res[0].domain, "www.sqlite.org");
        assert!(res[0].snippet.contains("SQLite 3.37.0 strict typing released 2021-11-27"));

        let generic = r#"{"results":[{"title":"Doc","url":"https://docs.rs/tower-http","content":"RequestBodyLimitLayer"}]}"#;
        let res2 = parse_search_json(generic).unwrap();
        assert_eq!(res2.len(), 1);
        assert_eq!(res2[0].domain, "docs.rs");
        assert_eq!(res2[0].snippet, "RequestBodyLimitLayer");
    }
}
