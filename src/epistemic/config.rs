//! Configuration for `--cognitive-lookup*` CLI flags (opt-in, default `off`).

use std::path::{Path, PathBuf};

/// Public Hugging Face repo ID checked in the local HF cache when `--cognitive-classifier-dir` is omitted.
pub const DEFAULT_HF_CLASSIFIER_REPO: &str = "doth4580/velo-epistemic-classifier-electra-13m";

/// Default calibrated `p_lookup` trigger threshold for mid-thought web retrieval.
pub const DEFAULT_LOOKUP_THRESHOLD: f32 = 0.55;

/// Default maximum mid-thought web lookups per request.
pub const DEFAULT_LOOKUP_MAX: usize = 2;

/// Minimum `max_tokens` required before mid-thought lookup engages (avoids perturbing tiny replies).
pub const MIN_MAX_TOKENS_FOR_LOOKUP: usize = 256;

/// Minimum `<think>` tokens before the first epistemic lookup can fire.
pub const INITIAL_THINK_WARMUP_TOKS: usize = 10;

/// Cooldown tokens inside `<think>` after an injected evidence block before another lookup fires.
pub const POST_INJECT_COOLDOWN_TOKS: usize = 45;

/// Max grace tokens allowed after a trigger fires so the model completes the full triggered word
/// (and captures any stronger consecutive subword spike) without drifting into a long wrong guess.
pub const CLAUSE_GRACE_TOKS: usize = 6;

/// Active web/retrieval backend for mid-thought epistemic lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LookupBackend {
    /// Brave Web Search API (`https://api.search.brave.com/res/v1/web/search`), authenticated
    /// via `BRAVE_API_KEY`.
    Brave { api_key: String },
    /// Generic HTTP JSON search/RAG endpoint (supports `{query}` template or appends `?q=...&format=json`).
    Endpoint { url: String },
}

/// Resolved server-wide epistemic lookup configuration.
#[derive(Clone, Debug)]
pub struct EpistemicConfig {
    pub backend: LookupBackend,
    pub classifier_dir: PathBuf,
    pub threshold: f32,
    pub max_lookups: usize,
    pub visible: bool,
}

impl EpistemicConfig {
    /// Resolve configuration from CLI options (`crate::opts`).
    ///
    /// Returns:
    /// - `Ok(None)` when `--cognitive-lookup off` (default — zero boot work, zero runtime overhead).
    /// - `Ok(Some(cfg))` when active and valid.
    /// - `Err(msg)` when active but misconfigured (missing API key / missing classifier / bad threshold).
    pub fn from_opts() -> Result<Option<Self>, String> {
        let mode = crate::opts::choice(crate::opt!("cognitive-lookup"));
        let mode_low = mode.trim().to_ascii_lowercase();
        if mode_low.is_empty() || mode_low == "off" {
            return Ok(None);
        }

        let backend = match mode_low.as_str() {
            "brave" | "on" => {
                let api_key = std::env::var("BRAVE_API_KEY")
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if api_key.is_empty() {
                    return Err(
                        "--cognitive-lookup brave requires the BRAVE_API_KEY environment variable"
                            .to_string(),
                    );
                }
                LookupBackend::Brave { api_key }
            }
            "endpoint" => {
                let url = crate::opts::var(crate::opt!("cognitive-lookup-endpoint"))
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if url.is_empty()
                    || !(url.starts_with("http://") || url.starts_with("https://"))
                {
                    return Err(
                        "--cognitive-lookup endpoint requires --cognitive-lookup-endpoint <http(s)://...>"
                            .to_string(),
                    );
                }
                LookupBackend::Endpoint { url }
            }
            other => {
                return Err(format!(
                    "--cognitive-lookup must be off|brave|endpoint|on (got '{other}')"
                ));
            }
        };

        let raw_dir = crate::opts::var(crate::opt!("cognitive-classifier-dir"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let classifier_dir = resolve_classifier_dir(&raw_dir)?;

        let threshold = match crate::opts::var(crate::opt!("cognitive-lookup-threshold")) {
            Ok(s) if !s.trim().is_empty() => s
                .trim()
                .parse::<f32>()
                .map_err(|_| format!("invalid --cognitive-lookup-threshold '{s}'"))?,
            _ => DEFAULT_LOOKUP_THRESHOLD,
        };
        if !(threshold.is_finite() && threshold > 0.0 && threshold < 1.0) {
            return Err(format!(
                "--cognitive-lookup-threshold must be in (0.0, 1.0) (got {threshold})"
            ));
        }

        let max_lookups = crate::opts::ranged(crate::opt!("cognitive-lookup-max"))
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_LOOKUP_MAX)
            .clamp(1, 8);

        // Default-ON Bool: unset -> true, explicit off/0 -> false (matches opts::tests::exit_on_fatal_default_on).
        let visible = crate::opts::var(crate::opt!("cognitive-lookup-visible"))
            .map_or(true, |v| v != "0");

        Ok(Some(Self {
            backend,
            classifier_dir,
            threshold,
            max_lookups,
            visible,
        }))
    }

    pub fn backend_label(&self) -> &'static str {
        match &self.backend {
            LookupBackend::Brave { .. } => "brave",
            LookupBackend::Endpoint { .. } => "endpoint",
        }
    }
}

/// Required files that make a directory a complete epistemic classifier bundle.
const REQUIRED_CLASSIFIER_FILES: &[&str] = &["model.safetensors", "config.json", "tokenizer.json"];

fn missing_classifier_file(dir: &Path) -> Option<&'static str> {
    REQUIRED_CLASSIFIER_FILES
        .iter()
        .copied()
        .find(|f| !dir.join(f).is_file())
}

/// Resolve the epistemic classifier directory when `--cognitive-lookup` is enabled.
///
/// - When `raw_dir` is provided: accepts either a local directory or a cached Hugging Face repo ID.
/// - When `raw_dir` is omitted (optional): auto-discovers binary-relative release `share/` folders,
///   the local Hugging Face cache for `doth4580/velo-epistemic-classifier-electra-13m`, or the
///   optional shared NAS path.
/// - Returns a clear actionable error if no valid classifier bundle is found so startup exits
///   gracefully before loading model weights.
pub fn resolve_classifier_dir(raw_dir: &str) -> Result<PathBuf, String> {
    let raw = raw_dir.trim();
    if !raw.is_empty() {
        let dir = if crate::hf_cache::looks_like_repo_id(raw) {
            crate::hf_cache::resolve(raw, None).map_err(|e| {
                format!(
                    "--cognitive-classifier-dir '{raw}' could not be resolved from local Hugging Face cache: {e}"
                )
            })?
        } else {
            PathBuf::from(raw)
        };
        if let Some(missing) = missing_classifier_file(&dir) {
            return Err(format!(
                "epistemic classifier missing '{missing}' in '{}' (expected model.safetensors, config.json, tokenizer.json; download with `hf download {DEFAULT_HF_CLASSIFIER_REPO}` or pass --cognitive-classifier-dir <DIR>)",
                dir.display()
            ));
        }
        return Ok(dir);
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if let Some(root) = exe_dir.parent() {
                candidates.push(root.join("share/epistemic-classifier/electra_small_13m_kd"));
                candidates.push(root.join("share/epistemic-classifier"));
            }
            candidates.push(exe_dir.join("share/epistemic-classifier/electra_small_13m_kd"));
            candidates.push(exe_dir.join("share/epistemic-classifier"));
        }
    }
    if let Ok(hf_dir) = crate::hf_cache::resolve(DEFAULT_HF_CLASSIFIER_REPO, None) {
        candidates.push(hf_dir);
    }

    for cand in &candidates {
        if missing_classifier_file(cand).is_none() {
            return Ok(cand.clone());
        }
    }

    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "--cognitive-lookup is enabled, but no epistemic classifier bundle was found (searched: {searched}; HF cache '{DEFAULT_HF_CLASSIFIER_REPO}'). Download it with `hf download {DEFAULT_HF_CLASSIFIER_REPO}` or pass --cognitive-classifier-dir <DIR> (or set --cognitive-lookup off)."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_off() {
        // With no flags set in opts, from_opts() must cleanly return Ok(None).
        let r = EpistemicConfig::from_opts();
        assert!(matches!(r, Ok(None)), "expected Ok(None), got {r:?}");
    }

    #[test]
    fn missing_or_incomplete_explicit_classifier_dir_returns_clear_error() {
        let missing = resolve_classifier_dir("/nonexistent/epistemic/classifier/path");
        let err = missing.expect_err("missing dir must error");
        assert!(err.contains("model.safetensors"), "{err}");
        assert!(err.contains(DEFAULT_HF_CLASSIFIER_REPO), "{err}");

        let tmp = std::env::temp_dir().join(format!(
            "velo_epistemic_cfg_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("model.safetensors"), b"stub").unwrap();
        let err2 = resolve_classifier_dir(tmp.to_str().unwrap())
            .expect_err("incomplete dir must error");
        assert!(err2.contains("config.json"), "{err2}");

        std::fs::write(tmp.join("config.json"), b"{}").unwrap();
        std::fs::write(tmp.join("tokenizer.json"), b"{}").unwrap();
        let ok = resolve_classifier_dir(tmp.to_str().unwrap())
            .expect("complete dir must resolve");
        assert_eq!(ok, tmp);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
