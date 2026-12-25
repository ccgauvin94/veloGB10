//! Token-distribution uncertainty vitals, fast pre-gate, and causal student-input formatter.

/// Pre-gate maximum top-1 probability (`p1 <= 0.85`).
pub const PRE_GATE_MAX_P1: f32 = 0.85;

/// Pre-gate minimum lower-bound entropy in nats (`H_lb >= 0.45`).
pub const PRE_GATE_MIN_H_LB: f32 = 0.45;

/// Computed uncertainty vitals for one decode step from top-K logprobs.
#[derive(Clone, Debug)]
pub struct SpikeVitals {
    /// Sorted descending by probability, normalized pieces (`<= 5` entries).
    pub top5: Vec<(String, f32)>,
    pub p1: f32,
    pub margin: f32,
    pub h_lb: f32,
}

/// Normalize SentencePiece (`▁`) and byte-level BPE (`Ġ`/`Ċ`) markers uniformly.
pub fn normalize_piece(s: &str) -> String {
    s.replace('▁', " ").replace('Ġ', " ").replace('Ċ', "\n")
}

/// Compute `(top5, p1, margin, h_lb)` from `(token_id, logprob)` candidates.
pub fn compute_vitals<F>(top: &[(u32, f32)], decode_tok: F) -> SpikeVitals
where
    F: Fn(u32) -> String,
{
    let mut items: Vec<(String, f32)> = top
        .iter()
        .filter(|(_, lp)| lp.is_finite())
        .map(|&(tid, lp)| {
            let p = lp.exp().clamp(0.0, 1.0);
            (normalize_piece(&decode_tok(tid)), p)
        })
        .collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1));
    items.truncate(5);

    if items.is_empty() {
        return SpikeVitals {
            top5: items,
            p1: 1.0,
            margin: 1.0,
            h_lb: 0.0,
        };
    }

    let p1 = items[0].1;
    let p2 = items.get(1).map_or(0.0, |x| x.1);
    let margin = (p1 - p2).max(0.0);

    let mut sum_p = 0.0f32;
    let mut h_lb = 0.0f32;
    for &(_, p) in &items {
        sum_p += p;
        if p > 1e-12 {
            h_lb -= p * p.ln();
        }
    }
    let rem = (1.0 - sum_p).max(0.0);
    if rem > 1e-12 {
        h_lb -= rem * rem.ln();
    }

    SpikeVitals {
        top5: items,
        p1,
        margin,
        h_lb,
    }
}

/// Ultra-fast `< 200 ns` pre-gate rejecting ~92% of confident / whitespace tokens before
/// invoking the 13.5M classifier.
#[inline]
pub fn passes_pre_gate(chosen_piece: &str, v: &SpikeVitals) -> bool {
    v.top5.len() >= 2
        && v.p1 <= PRE_GATE_MAX_P1
        && v.h_lb >= PRE_GATE_MIN_H_LB
        && !chosen_piece.trim().is_empty()
}

/// Take the last `max_chars` Unicode scalar values of `s`.
pub fn tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    match s.char_indices().nth(total - max_chars) {
        Some((byte_idx, _)) => &s[byte_idx..],
        None => s,
    }
}

/// Format the exact causal `prefix_plus_top5` input string expected by `electra_small_13m_kd`.
pub fn format_student_input(phase: &str, think_prefix: &str, v: &SpikeVitals) -> String {
    let prefix_norm = normalize_piece(tail_chars(think_prefix, 360));
    let prefix = tail_chars(&prefix_norm, 220).replace('\n', "\\n");
    let cands: String = v
        .top5
        .iter()
        .take(5)
        .map(|(t, p)| format!("{} ({:.2})", t.replace('\n', "\\n"), p))
        .collect::<Vec<_>>()
        .join(" | ");
    format!(
        "phase: {phase} | p1={:.2} m={:.2} H={:.2} | context: {prefix} | cands: {cands}",
        v.p1, v.margin, v.h_lb
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vitals_and_pre_gate_match_expected() {
        let top = vec![
            (1u32, 0.55f32.ln()),
            (2u32, 0.43f32.ln()),
            (3u32, 0.01f32.ln()),
        ];
        let v = compute_vitals(&top, |id| match id {
            1 => "tls".into(),
            2 => "tl".into(),
            _ => "c".into(),
        });
        assert!((v.p1 - 0.55).abs() < 1e-4);
        assert!((v.margin - 0.12).abs() < 1e-4);
        assert!(v.h_lb > 0.70 && v.h_lb < 0.85, "h_lb={}", v.h_lb);
        assert!(passes_pre_gate("tls", &v));
        assert!(!passes_pre_gate("   \n", &v));

        let s = format_student_input("thinking", "The curl flag for TLS 1.3 cipher suites is --", &v);
        assert!(s.starts_with("phase: thinking | p1=0.55 m=0.12 H="));
        assert!(s.contains("| cands: tls (0.55) | tl (0.43) | c (0.01)"));
    }

    #[test]
    fn confident_token_rejected_by_pre_gate() {
        let top = vec![(1, 0.96f32.ln()), (2, 0.03f32.ln())];
        let v = compute_vitals(&top, |id| if id == 1 { "the".into() } else { "a".into() });
        assert!(!passes_pre_gate("the", &v));
    }
}
