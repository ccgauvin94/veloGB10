//! `glm53::serve::sample` — Exact single-token & multi-row Leviathan speculative rejection sampler
//! supporting BOTH `temperature == 0` greedy decoding AND full OpenAI `temperature > 0`
//! (`top_p`, `min_p`, `top_k`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`)!

use crate::glm53::drafter::litetree::{philox_gumbel_f32, Glm53SpecTree};
use crate::glm53::model::{Glm53Engine, RowSampleCfg};
use std::collections::HashMap;

/// Simple deterministic SplitMix64 PRNG so head & tests produce reproducible `[0, 1)` uniforms.
#[derive(Clone, Debug)]
pub struct SplitMixRng {
    state: u64,
}

impl SplitMixRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// Build normalized post-`top_k` / post-`min_p` / post-`top_p` distribution over sorted `(logit, id)` candidates.
pub fn build_target_dist(sorted_cands: &[(f32, u32)], cfg: &RowSampleCfg) -> Vec<(u32, f32)> {
    if sorted_cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if cfg.temperature <= 0.0 {
        return vec![(sorted_cands[0].1, 1.0)];
    }
    let mut n = sorted_cands.len();
    if cfg.top_k > 0 && cfg.top_k < n {
        n = cfg.top_k;
    }
    let inv_t = 1.0f32 / cfg.temperature.max(1e-5);
    let max_l = sorted_cands[0].0;
    let mut probs = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for &(l, id) in &sorted_cands[..n] {
        let p = ((l - max_l) * inv_t).exp();
        probs.push((id, p));
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return vec![(sorted_cands[0].1, 1.0)];
    }
    let inv_s = 1.0 / sum;
    for (_, p) in &mut probs {
        *p *= inv_s;
    }
    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let thresh = probs[0].1 * cfg.min_p;
        let keep = probs.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        probs.truncate(keep);
    }
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let norm: f32 = probs.iter().map(|&(_, p)| p).sum();
    if norm <= 0.0 || !norm.is_finite() {
        return vec![(probs[0].0, 1.0)];
    }
    let inv_n = 1.0 / norm;
    for (_, p) in &mut probs {
        *p *= inv_n;
    }
    probs
}

pub fn sample_from_dist(dist: &[(u32, f32)], u: f32) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    dist.last().unwrap().0
}

#[derive(Clone, Debug)]
pub struct VerifyOutcome {
    /// Accepted draft tokens (`0..=draft_tokens.len()`) PLUS the guaranteed bonus/resampled token!
    pub emitted: Vec<u32>,
    /// Number of drafted tokens accepted (`emitted.len() - 1`).
    pub accepted_drafts: usize,
}

#[derive(Clone, Debug)]
pub struct TreeVerifyOutcome {
    /// Strictly increasing accepted topological tree node indices (`accepted_path[0] == 0`, len = `1 + accepted_drafts`).
    pub accepted_path: Vec<usize>,
    /// Emitted tokens along the accepted branch PLUS the terminal bonus/resampled token (`len == accepted_path.len()`).
    pub emitted: Vec<u32>,
    /// Number of drafted tree tokens accepted (`accepted_path.len() - 1`).
    pub accepted_drafts: usize,
}

/// Milestone 1: 100% mathematically lossless Philox4x32-10 Gumbel-Keyed Sample-and-Match verifier
/// for arbitrary branching `Glm53SpecTree` (`T == 0` greedy AND full OpenAI `T > 0` with `top_p`,
/// `top_k`, `min_p`, `repetition/frequency/presence` penalties, and optional per-node JSON/schema masks!).
///
/// Shares the exact same `philox_gumbel_f32(gumbel_seed, verify_start + depth, token_id)` hash as
/// `glm53_litetree_hedge_rows`. Because `abs_pos` strictly increases along every committed path and
/// is never reused on rejection, peeking at `G` in the drafter preserves the exact target joint
/// distribution (`KL = 0.0`).
pub fn verify_tree_gumbel_match_rows(
    mut target_rows: Vec<Vec<(f32, u32)>>,
    tree: &Glm53SpecTree,
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    allowed_masks: Option<&[Option<&[u32]>]>,
    verify_start: u64,
    gumbel_seed: u64,
) -> TreeVerifyOutcome {
    assert!(tree.validate(), "verify_tree_gumbel_match_rows: invalid tree");
    assert_eq!(target_rows.len(), tree.len(), "target_rows len {} != tree len {}", target_rows.len(), tree.len());

    let mut cur = 0usize;
    let mut accepted_path = Vec::with_capacity(tree.len());
    accepted_path.push(0usize);
    let mut emitted = Vec::with_capacity(tree.len());

    loop {
        if let Some(masks) = allowed_masks {
            if let Some(Some(bits)) = masks.get(cur) {
                let filtered: Vec<(f32, u32)> = target_rows[cur]
                    .iter()
                    .copied()
                    .filter(|&(_, id)| {
                        let w = (id as usize) >> 5;
                        w < bits.len() && ((bits[w] >> (id & 31)) & 1) != 0
                    })
                    .collect();
                if !filtered.is_empty() {
                    target_rows[cur] = filtered;
                }
            }
        }
        Glm53Engine::apply_penalties_sparse(&mut target_rows[cur], base_counts, &emitted, cfg);
        let p_dist = build_target_dist(&target_rows[cur], cfg);

        let chosen = if cfg.temperature <= 0.0 {
            p_dist[0].0
        } else {
            let abs_pos = verify_start + tree.depths[cur] as u64;
            let mut best_tok = p_dist[0].0;
            let mut best_score = f64::NEG_INFINITY;
            for &(tok, prob) in &p_dist {
                if prob <= 0.0 {
                    continue;
                }
                let s = (prob as f64).ln() + (philox_gumbel_f32(gumbel_seed, abs_pos, tok) as f64);
                if s > best_score || (s == best_score && tok < best_tok) {
                    best_score = s;
                    best_tok = tok;
                }
            }
            best_tok
        };

        emitted.push(chosen);
        if let Some(child) = tree.find_child(cur, chosen) {
            accepted_path.push(child);
            cur = child;
        } else {
            break;
        }
    }

    let accepted_drafts = accepted_path.len() - 1;
    TreeVerifyOutcome {
        accepted_path,
        emitted,
        accepted_drafts,
    }
}

/// Whether Sun et al. (2024, arXiv:2403.10444) Algorithm 2 Exact Optimal Block Verification
/// (`--spec-verify block`, default ON) is enabled (`--spec-verify token` opts out to sequential Leviathan).
#[inline]
pub fn spec_verify_block_enabled() -> bool {
    crate::opts::get(crate::opt!("spec-verify"))
        .map(|v| v != "token")
        .unwrap_or(true)
}

#[inline]
fn lookup_q(q_slice: &[(u32, f32)], x_draft: u32, id: u32) -> f32 {
    if q_slice.is_empty() {
        if id == x_draft { 1.0 } else { 0.0 }
    } else {
        q_slice
            .iter()
            .find(|&&(qid, _)| qid == id)
            .map(|&(_, q)| q)
            .unwrap_or(0.0)
    }
}

/// Lossless speculative verification across `K = draft_tokens.len()` drafts (`target_rows.len() == K + 1`)
/// for BOTH `temperature == 0` AND `temperature > 0`!
///
/// Dispatches to Wave 5C (`ST-SPEC-033`) Sun et al. (2024) Algorithm 2 Exact Optimal Block Verification
/// by default (`--spec-verify block`), or classic token-by-token Leviathan et al. (2023) when
/// `--spec-verify token` is requested. Both preserve the 100% mathematically exact joint target
/// distribution `P(X_1..X_m) = prod p_s(X_s)` across all `T >= 0`!
pub fn verify_leviathan_rows(
    target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    if cfg.temperature > 0.0 && draft_tokens.len() >= 2 && spec_verify_block_enabled() {
        verify_block_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng)
    } else {
        verify_token_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng)
    }
}

/// Wave 5C (`ST-SPEC-033`): 100% mathematically exact Sun et al. (arXiv:2403.10444, Algorithm 2)
/// Optimal Block Verification! Accepts strictly more tokens/round than sequential Leviathan when
/// `p_s(d_s) / q_s(d_s)` fluctuates across positions, while guaranteeing the exact joint target
/// distribution `prod p_s(X_s)` (including repetition/frequency/presence penalties!).
pub fn verify_block_exact_rows(
    mut target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    let k = draft_tokens.len();
    assert!(target_rows.len() > k, "target_rows {} <= drafts {}", target_rows.len(), k);
    if cfg.temperature <= 0.0 || k == 0 {
        return verify_token_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng);
    }

    // Precompute exact penalized target distributions `p_dists[0..=k]` conditioned on accepting `draft_tokens[0..s]`.
    let mut p_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(k + 1);
    for s in 0..=k {
        Glm53Engine::apply_penalties_sparse(&mut target_rows[s], base_counts, &draft_tokens[..s], cfg);
        p_dists.push(build_target_dist(&target_rows[s], cfg));
    }

    // Sun et al. Algorithm 2 forward pass over i = 1..=k:
    //   p^{(i)} = min(p^{(i-1)} * p_{i-1}(d_{i-1}) / q_{i-1}(d_{i-1}), 1.0)
    //   s_i     = sum_x max(p^{(i)} * p_i(x) - q_i(x), 0)          (for i < k)
    //   t_i     = s_i / (s_i + 1 - p^{(i)})  if i < k else p^{(k)}
    //   if eta_i < t_i -> tau = i, p_tau = p^{(i)}
    let mut tau: usize = 0;
    let mut p_tau: f32 = 1.0;
    let mut p: f32 = 1.0;

    for i in 1..=k {
        let col = i - 1;
        let d = draft_tokens[col];
        let pd = p_dists[col]
            .iter()
            .find(|&&(id, _)| id == d)
            .map(|&(_, v)| v)
            .unwrap_or(0.0);
        let q_slice = draft_q_dists.get(col).map(|v| v.as_slice()).unwrap_or(&[]);
        let qd = lookup_q(q_slice, d, d);
        p = if qd > 0.0 && pd > 0.0 {
            (p * pd / qd).min(1.0)
        } else {
            0.0
        };
        if p <= 0.0 {
            break;
        }
        let threshold = if i < k {
            let nq_slice = draft_q_dists.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            let nd = draft_tokens[i];
            let mut ex = 0.0f32;
            for &(id, np) in &p_dists[i] {
                if np > 0.0 {
                    let qv = lookup_q(nq_slice, nd, id);
                    ex += (p * np - qv).max(0.0);
                }
            }
            let denom = ex + (1.0 - p);
            if ex > 0.0 && denom > 0.0 {
                (ex / denom).min(1.0)
            } else {
                0.0
            }
        } else {
            p
        };
        let eta = rng.next_f32();
        if threshold > 0.0 && eta < threshold {
            tau = i;
            p_tau = p;
        }
    }

    let mut emitted = Vec::with_capacity(tau + 1);
    emitted.extend_from_slice(&draft_tokens[..tau]);

    // Terminal token at column `tau`:
    //   - `tau == k`: draw bonus token from `p_dists[k]`
    //   - `tau < k`:  draw from exact residual `norm(max(p_tau * p_dists[tau](x) - q_tau(x), 0))`
    let chosen = if tau == k {
        sample_from_dist(&p_dists[k], rng.next_f32())
    } else {
        let q_slice = draft_q_dists.get(tau).map(|v| v.as_slice()).unwrap_or(&[]);
        let xd = draft_tokens[tau];
        let mut res = Vec::with_capacity(p_dists[tau].len());
        let mut r_sum = 0.0f32;
        for &(id, pv) in &p_dists[tau] {
            let qv = lookup_q(q_slice, xd, id);
            let diff = (p_tau * pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                r_sum += diff;
            }
        }
        if r_sum > 0.0 && r_sum.is_finite() {
            let inv = 1.0 / r_sum;
            for (_, v) in &mut res {
                *v *= inv;
            }
            sample_from_dist(&res, rng.next_f32())
        } else {
            sample_from_dist(&p_dists[tau], rng.next_f32())
        }
    };
    emitted.push(chosen);
    VerifyOutcome {
        emitted,
        accepted_drafts: tau,
    }
}

/// Classic token-by-token Leviathan et al. (2023) rejection sampling (`--spec-verify token` or `T == 0` / `K == 1`).
pub fn verify_token_exact_rows(
    mut target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    let k = draft_tokens.len();
    assert!(target_rows.len() > k, "target_rows {} <= drafts {}", target_rows.len(), k);
    let mut emitted = Vec::with_capacity(k + 1);

    for s in 0..k {
        Glm53Engine::apply_penalties_sparse(&mut target_rows[s], base_counts, &emitted, cfg);
        let p_dist = build_target_dist(&target_rows[s], cfg);
        let x_draft = draft_tokens[s];

        if cfg.temperature <= 0.0 {
            let argmax_id = p_dist[0].0;
            if argmax_id == x_draft {
                emitted.push(x_draft);
                continue;
            } else {
                emitted.push(argmax_id);
                return VerifyOutcome {
                    emitted,
                    accepted_drafts: s,
                };
            }
        }

        let p_x = p_dist
            .iter()
            .find(|&&(id, _)| id == x_draft)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        let q_x = draft_q_dists
            .get(s)
            .and_then(|qd| qd.iter().find(|&&(id, _)| id == x_draft).map(|&(_, q)| q))
            .unwrap_or(1.0)
            .max(1e-12);

        let accept_prob = (p_x / q_x).min(1.0);
        if p_x > 0.0 && rng.next_f32() < accept_prob {
            emitted.push(x_draft);
            continue;
        }

        let q_slice = draft_q_dists.get(s).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut res = Vec::with_capacity(p_dist.len());
        let mut r_sum = 0.0f32;
        for &(id, pv) in &p_dist {
            let qv = lookup_q(q_slice, x_draft, id);
            let diff = (pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                r_sum += diff;
            }
        }
        let chosen = if r_sum > 0.0 && r_sum.is_finite() {
            let inv = 1.0 / r_sum;
            for (_, v) in &mut res {
                *v *= inv;
            }
            sample_from_dist(&res, rng.next_f32())
        } else {
            sample_from_dist(&p_dist, rng.next_f32())
        };
        emitted.push(chosen);
        return VerifyOutcome {
            emitted,
            accepted_drafts: s,
        };
    }

    Glm53Engine::apply_penalties_sparse(&mut target_rows[k], base_counts, &emitted, cfg);
    let bonus_dist = build_target_dist(&target_rows[k], cfg);
    let bonus = sample_from_dist(&bonus_dist, rng.next_f32());
    emitted.push(bonus);
    VerifyOutcome {
        emitted,
        accepted_drafts: k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leviathan_sampled_verify_matches_exact_target_marginal() {
        let cands = vec![(2.4f32, 10u32), (1.7f32, 20u32), (0.9f32, 30u32)];
        let cfg = RowSampleCfg {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 3,
            min_p: 0.05,
            ..Default::default()
        };
        let p_true = build_target_dist(&cands, &cfg);
        let q_skewed = vec![(10u32, 0.15f32), (20u32, 0.75f32), (30u32, 0.10f32)];
        let mut rng = SplitMixRng::new(42);
        let trials = 40_000usize;
        let mut counts = [0usize; 3];
        for _ in 0..trials {
            let d = sample_from_dist(&q_skewed, rng.next_f32());
            let out = verify_leviathan_rows(
                vec![cands.clone(), cands.clone()],
                &[d],
                std::slice::from_ref(&q_skewed),
                &cfg,
                None,
                &mut rng,
            );
            let first = out.emitted[0];
            let idx = [10u32, 20, 30].iter().position(|&x| x == first).unwrap();
            counts[idx] += 1;
        }
        for (i, &(_, pt)) in p_true.iter().enumerate() {
            let emp = (counts[i] as f32) / (trials as f32);
            assert!(
                (emp - pt).abs() < 0.012,
                "token {i}: empirical {emp:.4} vs true {pt:.4}"
            );
        }
    }

    #[test]
    fn sun_alg2_block_verify_matches_exact_joint_and_beats_token_leviathan() {
        // 2-step sequence over {0, 1, 2} where step 0 under-accepts d0=1 (p<q) and step 1 over-matches (p>q):
        // Sun Alg. 2 MUST match exact 9-cell joint distribution P(X_0=a, X_1=b) == p0(a)*p1(b) AND yield
        // strictly higher mean accepted drafts than sequential token Leviathan!
        let cands0 = vec![(2.0f32, 0u32), (1.3f32, 1u32), (0.6f32, 2u32)];
        let cands1 = vec![(2.2f32, 0u32), (1.4f32, 1u32), (0.5f32, 2u32)];
        let cfg = RowSampleCfg {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            ..Default::default()
        };
        let p0 = build_target_dist(&cands0, &cfg);
        let p1 = build_target_dist(&cands1, &cfg);
        let q0 = vec![(0u32, 0.25f32), (1u32, 0.55f32), (2u32, 0.20f32)];
        let q1 = vec![(0u32, 0.30f32), (1u32, 0.40f32), (2u32, 0.30f32)];

        let trials = 80_000usize;
        let mut rng_b = SplitMixRng::new(1337);
        let mut rng_t = SplitMixRng::new(1337);
        let mut joint_b = [[0usize; 3]; 3];
        let mut acc_b = 0usize;
        let mut acc_t = 0usize;

        for _ in 0..trials {
            let d0 = sample_from_dist(&q0, rng_b.next_f32());
            let d1 = sample_from_dist(&q1, rng_b.next_f32());
            let rows = vec![cands0.clone(), cands1.clone(), cands0.clone()];
            let qds = vec![q0.clone(), q1.clone()];
            let ob = verify_block_exact_rows(rows.clone(), &[d0, d1], &qds, &cfg, None, &mut rng_b);
            acc_b += ob.accepted_drafts;
            let x0 = ob.emitted[0] as usize;
            let x1 = if ob.emitted.len() >= 2 {
                ob.emitted[1] as usize
            } else {
                sample_from_dist(&p1, rng_b.next_f32()) as usize
            };
            joint_b[x0][x1] += 1;

            let ot = verify_token_exact_rows(rows, &[d0, d1], &qds, &cfg, None, &mut rng_t);
            acc_t += ot.accepted_drafts;
        }
        for (a, &(_, pa)) in p0.iter().enumerate() {
            for (b, &(_, pb)) in p1.iter().enumerate() {
                let emp = (joint_b[a][b] as f32) / (trials as f32);
                let truth = pa * pb;
                assert!(
                    (emp - truth).abs() < 0.008,
                    "Sun Alg. 2 joint ({a},{b}): emp={emp:.4} vs truth={truth:.4}"
                );
            }
        }
        let mean_b = (acc_b as f64) / (trials as f64);
        let mean_t = (acc_t as f64) / (trials as f64);
        assert!(
            mean_b > mean_t + 0.03,
            "Sun Alg. 2 mean_acc ({mean_b:.4}) must strictly exceed token Leviathan ({mean_t:.4})"
        );
    }

    #[test]
    fn litetree_gumbel_match_400k_chi2_lossless_with_penalties_and_schema_mask() {
        // 400,000-trial statistical losslessness gate at T=1.0, top_p=0.95, top_k=20, min_p=0.05,
        // repetition_penalty=1.05 + active JSON/schema allowed bitset mask, with Gumbel-hedged
        // dynamic M=8 trees peeking at the exact verifier Gumbel hash!
        let mut base_counts = HashMap::new();
        base_counts.insert(0u32, 2usize);
        base_counts.insert(3u32, 1usize);
        base_counts.insert(7u32, 3usize);

        // 24 candidate tokens; schema mask forbids tokens {2, 5, 9, 13, 17, 21}
        let mut mask_word = 0u32;
        for id in 0u32..24 {
            if !matches!(id, 2 | 5 | 9 | 13 | 17 | 21) {
                mask_word |= 1u32 << id;
            }
        }
        let mask_slice = [mask_word];

        let raw_logits0: Vec<(f32, u32)> = (0u32..24)
            .map(|id| (3.0f32 - 0.16f32 * (id as f32), id))
            .collect();
        let raw_logits1: Vec<(f32, u32)> = (0u32..24)
            .map(|id| (2.8f32 - 0.14f32 * (((id + 5) % 24) as f32), id))
            .collect();

        let cfg = RowSampleCfg {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.05,
            repetition_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };

        // Ground-truth exact masked + penalized target distribution at depth 0
        let mut truth_rows0: Vec<(f32, u32)> = raw_logits0
            .iter()
            .copied()
            .filter(|&(_, id)| ((mask_word >> id) & 1) != 0)
            .collect();
        Glm53Engine::apply_penalties_sparse(&mut truth_rows0, Some(&base_counts), &[], &cfg);
        let p_true0 = build_target_dist(&truth_rows0, &cfg);
        let k_supp = p_true0.len();
        assert!(k_supp >= 5, "expected non-trivial support, got {k_supp}");

        // Skewed drafter prior q0 (intentionally different from p_true0!) + Gumbel-hedged dynamic M=8 tree
        let trials = 400_000usize;
        let mut counts = vec![0usize; k_supp];
        let mut total_acc = 0usize;
        let seed = 0x5010_5EC0_2026_1214u64;

        for t in 0..trials {
            let vstart = (t as u64) * 8;
            // Drafter peeks at the exact Gumbel vector at `vstart` to pick top-3 depth-0 children + depth-1 extensions
            let mut scored: Vec<(f32, u32)> = (0u32..24)
                .map(|id| {
                    let q_lp = -0.25f32 * (((id + 3) % 24) as f32);
                    let g = philox_gumbel_f32(seed, vstart, id);
                    (0.5f32 * q_lp + 0.5f32 * (q_lp + g), id)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));

            let mut tree = Glm53SpecTree::root_only(99);
            let c1 = tree.push_child(0, scored[0].1).unwrap();
            let c2 = tree.push_child(0, scored[1].1).unwrap();
            let c3 = tree.push_child(0, scored[2].1).unwrap();
            let _ = tree.push_child(c1, scored[1].1);
            let _ = tree.push_child(c1, scored[3].1);
            let _ = tree.push_child(c2, scored[0].1);
            let _ = tree.push_child(c3, scored[4].1);
            assert_eq!(tree.len(), 8);
            assert!(tree.has_branch());

            let rows = vec![
                raw_logits0.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
                raw_logits1.clone(),
            ];
            let masks = vec![Some(&mask_slice[..]); 8];
            let out = verify_tree_gumbel_match_rows(
                rows,
                &tree,
                &cfg,
                Some(&base_counts),
                Some(&masks),
                vstart,
                seed,
            );
            total_acc += out.accepted_drafts;
            let tok0 = out.emitted[0];
            assert!(((mask_word >> tok0) & 1) != 0, "schema mask violated by tok0={tok0}");
            let idx = p_true0.iter().position(|&(id, _)| id == tok0).expect("tok0 outside target support");
            counts[idx] += 1;
        }

        let mut chi2 = 0.0f64;
        let mut tvd = 0.0f64;
        for (i, &(_, pt)) in p_true0.iter().enumerate() {
            let exp_c = (pt as f64) * (trials as f64);
            let obs_c = counts[i] as f64;
            chi2 += (obs_c - exp_c).powi(2) / exp_c;
            tvd += 0.5 * ((obs_c / (trials as f64)) - (pt as f64)).abs();
        }
        let df = (k_supp - 1) as f64;
        // Upper 95% chi^2 critical bound (Wilson-Hilferty approximation, conservative check for p-value > 0.05)
        let crit_95 = df * (1.0 - 2.0 / (9.0 * df) + 1.64485 * (2.0 / (9.0 * df)).sqrt()).powi(3);
        assert!(
            tvd < 2e-3,
            "LiteTree Gumbel-match TVD={tvd:.6} >= 2e-3 (chi2={chi2:.2}, df={df})"
        );
        assert!(
            chi2 < crit_95 * 1.15,
            "LiteTree Gumbel-match chi2={chi2:.2} exceeded critical bound {crit_95:.2} (df={df}, TVD={tvd:.6})"
        );
        assert!(total_acc > trials / 3, "expected meaningful tree acceptance, got {total_acc}/{trials}");
    }
}
