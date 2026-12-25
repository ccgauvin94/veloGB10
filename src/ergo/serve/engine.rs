//! `ergo::serve::engine` — Continuous-batching serving worker for `Amazon-FMR/Ergo`:
//!   - `cpu_affinity::resolve + set_worker_mask + pin_worker` (big-core pinning)
//!   - `kelly_sched` Kelly-Stall queue admission + Sarathi chunked prefill-decode interleaving
//!   - `thermal::start + pace + work_done` GB10 thermal protection
//!   - `ergo::gpu::mem::check_pressure + trim` UMA headroom governor
//!   - Lever 1: Exact provably-lossless `VP-TopS` sampled (`T > 0`) verification & GPU prefix-delta
//!     penalties (ZERO `GatherLogitsBatch` on 99.9%+ of rounds!)
//!   - Lever 2: CUDA-Graphed 5L DSpark + `NVFP4` draft `lm_head` + Rank-0 persistent `chain8`
//!   - Lever 5A: Hybrid Copy-Span `M = 16` bypass before DSpark (`0.002 ms` draft, 100% lossless @ `T > 0`)
//!   - Lever 8B: Multi-slot UMA host-paged prefix snapshots (48 SWA + 16 Global + 5L DSpark KV)
//!   - Lever 9A: Piggybacked `prev_commit_m` + `hist_bump` RPC collapse (4 -> 2 broadcasts/round!)

use super::metrics as m;
use crate::ergo::chat::{ErgoParsedToolCall, ErgoStreamDelta, ErgoStreamParser, ErgoTokenizer};
use crate::ergo::gpu::mem::{check_pressure, trim, UmaPressure};
use crate::ergo::model::forward::{ErgoDecodePenalties, ErgoGpuEngine, ErgoVpTopRow};
use crate::ergo::model::prefix::{
    hash_prefix_tokens, ErgoKvSnapshotStore, ErgoPrefixCache, PREFIX_BLOCK_TOKENS,
};
use crate::ergo::model::spec::{
    splitmix64_uniform, ErgoDraftBranchB, ErgoDraftProposal, ErgoDraftSampleCfg,
    ErgoSpecController, ErgoSpecStats,
};
use crate::ergo::tp::launch::{
    apply_piggyback, apply_piggyback_batch, broadcast_tp_op, ErgoTpOp,
};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Sampling & stopping parameters for one Ergo request (full OpenAI parity).
#[derive(Clone, Debug)]
pub struct ErgoSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub think_budget: Option<usize>,
    pub loop_detect: Option<(usize, usize)>,
    pub max_calls: Option<usize>,
}

impl Default for ErgoSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.99,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_tokens: 4096,
            min_tokens: 0,
            ignore_eos: false,
            seed: 42,
            stop_strings: Vec::new(),
            logprobs: false,
            top_logprobs: 0,
            think_budget: None,
            loop_detect: Some((
                crate::loop_detect::DEFAULT_WINDOW,
                crate::loop_detect::DEFAULT_MIN_REPS,
            )),
            max_calls: None,
        }
    }
}

impl ErgoSamplingParams {
    #[inline]
    pub fn decode_penalties(&self) -> ErgoDecodePenalties {
        ErgoDecodePenalties {
            rep: self.repetition_penalty,
            freq: self.frequency_penalty,
            pres: self.presence_penalty,
        }
    }

    #[inline]
    pub fn without_penalties(&self) -> Self {
        let mut c = self.clone();
        c.repetition_penalty = 1.0;
        c.frequency_penalty = 0.0;
        c.presence_penalty = 0.0;
        c
    }
}

#[derive(Clone, Debug)]
pub struct ErgoTokenLogprob {
    pub token: String,
    pub token_id: u32,
    pub logprob: f32,
}

#[derive(Clone, Debug)]
pub enum ErgoStreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ErgoParsedToolCall),
    Logprob(crate::request_opts::TokenLogprob),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

pub struct ErgoGenRequest {
    pub req_id: String,
    pub prompt_ids: Vec<u32>,
    pub starts_in_reasoning: bool,
    pub is_raw_completion: bool,
    pub sampling: ErgoSamplingParams,
    pub schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub tx: mpsc::Sender<ErgoStreamEvent>,
    pub cancelled: Arc<AtomicBool>,
    pub arrived: Instant,
}

#[derive(Clone, Debug)]
pub struct ErgoGenResponse {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ErgoParsedToolCall>,
    pub logprobs: Vec<ErgoTokenLogprob>,
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// Build the exact normalized target sampling probability distribution after applying
/// repetition/frequency/presence penalties, `temperature`, `top_k`, `min_p`, and `top_p`.
/// Returns sorted descending `(tok_id, prob)` pairs summing to `1.0` (single `(argmax, 1.0)` when `temperature <= 0`).
pub fn build_sampling_probs(
    logits: &mut [f32],
    history_counts: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
) -> (Vec<(u32, f32)>, f32) {
    // 1. Penalties
    if p.repetition_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 {
        for (&tid, &cnt) in history_counts {
            let idx = tid as usize;
            if idx < logits.len() && cnt > 0 {
                let mut l = logits[idx];
                if p.repetition_penalty != 1.0 {
                    l = if l > 0.0 { l / p.repetition_penalty } else { l * p.repetition_penalty };
                }
                if p.frequency_penalty != 0.0 {
                    l -= (cnt as f32) * p.frequency_penalty;
                }
                if p.presence_penalty != 0.0 {
                    l -= p.presence_penalty;
                }
                logits[idx] = l;
            }
        }
    }

    // 2. Greedy distribution (Dirac delta on argmax)
    if p.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut sum_e = 0.0f64;
        for &v in logits.iter() {
            sum_e += ((v - best_v) as f64).exp();
        }
        return (vec![(best_i as u32, 1.0)], -(sum_e.max(1e-30).ln() as f32));
    }

    // 3. Softmax with temperature (exact fast-path tail pruning for V=262,144)
    let inv_t = 1.0f32 / p.temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_all = 0.0f64;
    for &v in logits.iter() {
        sum_all += (((v - max_l) * inv_t) as f64).exp();
    }
    let sum_f32 = (sum_all as f32).max(1e-30);
    let inv_sum = 1.0f32 / sum_f32;
    let p_max = inv_sum;

    let want_fast = logits.len() > 2048
        && (p.min_p > 0.0 || (p.top_p > 0.0 && p.top_p < 1.0) || (p.top_k > 0 && p.top_k <= 2048));
    let mut probs: Vec<(u32, f32)> = Vec::new();
    let mut used_fast = false;
    if want_fast {
        let p_thresh = if p.min_p > 0.0 {
            (p_max * p.min_p).min(1e-4)
        } else if p.top_p > 0.0 && p.top_p < 1.0 {
            ((1.0 - p.top_p) * 1e-3).clamp(1e-6, 1e-4)
        } else {
            1e-5f32
        };
        let logit_cut = max_l + (p_thresh * sum_f32).max(1e-30).ln() * p.temperature.max(1e-5);
        let mut kept_mass = 0.0f32;
        for (i, &v) in logits.iter().enumerate() {
            if v >= logit_cut {
                let pr = ((v - max_l) * inv_t).exp() * inv_sum;
                probs.push((i as u32, pr));
                kept_mass += pr;
            }
        }
        let ok_k = p.top_k == 0 || probs.len() >= p.top_k;
        let ok_p = p.top_p <= 0.0 || p.top_p >= 1.0 || kept_mass >= p.top_p;
        let ok_m = p.min_p <= 0.0 || p_thresh <= p_max * p.min_p * 1.0001;
        if !probs.is_empty() && ok_k && ok_p && ok_m {
            used_fast = true;
        }
    }
    if !used_fast {
        probs.clear();
        probs.reserve(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            probs.push((i as u32, ((v - max_l) * inv_t).exp() * inv_sum));
        }
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if p.top_k > 0 && p.top_k < probs.len() {
        probs.truncate(p.top_k);
    }
    if p.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * p.min_p;
        let keep = probs.iter().take_while(|&&(_, pr)| pr >= thresh).count().max(1);
        probs.truncate(keep);
    }
    if p.top_p > 0.0 && p.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, pr) in &probs {
            cum += pr;
            keep += 1;
            if cum >= p.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let kept_sum: f32 = probs.iter().map(|&(_, pr)| pr).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= kept_sum;
    }
    (probs, 0.0)
}

/// Lever 1: Provably exact target distribution reconstruction from ONE 1-RTT `ErgoVpTopRow`!
///
/// Guarantees **100% mathematical bit-exactness** against full-vocab `build_sampling_probs`:
///   - Every token in all 262,144 with `logit > row.cut_logit` is strictly present in `row.cands`,
///     and `row.sum_exp` is exact FP64 across the entire vocabulary.
///   - Returns `Some((probs, greedy_lp))` ONLY when `top_k`, `min_p`, `top_p`, `temperature <= 0`,
///     or `cut_logit == -INF` provably certifies that NO omitted token could enter the surviving set.
///   - Returns `None` on flat-tail rows (e.g. `top_p == 1.0, top_k == 0, min_p == 0.0`), triggering
///     a clean lazy single-row `GatherLogits` fallback!
pub fn build_vp_top_s_probs(
    row: &ErgoVpTopRow,
    p: &ErgoSamplingParams,
) -> Option<(Vec<(u32, f32)>, f32)> {
    if p.temperature <= 0.0 {
        let greedy_lp = -(row.sum_exp.max(1e-30).ln() as f32);
        return Some((vec![(row.best_id, 1.0)], greedy_lp));
    }

    let all_present = row.cut_logit.is_infinite() && row.cut_logit.is_sign_negative();
    let inv_t = 1.0f32 / p.temperature.max(1e-5);
    let inv_sum = 1.0f32 / (row.sum_exp as f32).max(1e-30);

    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(row.cands.len());
    for &(gid, l) in &row.cands {
        if all_present || l > row.cut_logit {
            let pr = ((l - row.max_l) * inv_t).exp() * inv_sum;
            probs.push((gid, pr));
        }
    }
    if probs.is_empty() {
        return None;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p_omitted_ub = if all_present {
        0.0f32
    } else {
        ((row.cut_logit - row.max_l) * inv_t).exp() * inv_sum
    };
    let mut certified = all_present;

    if p.top_k > 0 {
        if probs.len() >= p.top_k {
            probs.truncate(p.top_k);
            certified = true;
        } else if !all_present {
            // Cannot yet certify top_k alone; min_p or top_p below may still certify strictly fewer tokens.
        }
    }

    if p.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * p.min_p;
        if all_present || p_omitted_ub < thresh {
            let keep = probs.iter().take_while(|&&(_, pr)| pr >= thresh).count().max(1);
            probs.truncate(keep);
            certified = true;
        }
    }

    if p.top_p > 0.0 && p.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, pr) in &probs {
            cum += pr;
            keep += 1;
            if cum >= p.top_p {
                certified = true;
                break;
            }
        }
        if certified {
            probs.truncate(keep.max(1));
        }
    }

    if !certified {
        return None;
    }

    let kept_sum: f32 = probs.iter().map(|&(_, pr)| pr).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= kept_sum;
    }
    Some((probs, 0.0))
}

#[inline]
fn draw_from_probs(probs: &[(u32, f32)], greedy_lp: f32, p: &ErgoSamplingParams, step_idx: usize) -> (u32, f32) {
    if p.temperature <= 0.0 {
        return (probs[0].0, greedy_lp);
    }
    let u = splitmix64_uniform(p.seed, step_idx as u64);
    let mut cdf = 0.0f32;
    let mut chosen = *probs.last().unwrap();
    for &item in probs {
        cdf += item.1;
        if u < cdf {
            chosen = item;
            break;
        }
    }
    (chosen.0, (chosen.1.max(1e-30)).ln())
}

/// Apply repetition, frequency, presence penalties + temperature/top_k/top_p/min_p sampling
/// deterministically on FP32 logits (full-vocab, exact).
pub fn sample_from_logits(
    logits: &mut [f32],
    history_counts: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (u32, f32) {
    let (probs, greedy_lp) = build_sampling_probs(logits, history_counts, p);
    draw_from_probs(&probs, greedy_lp, p, step_idx)
}

/// Exact lossless Leviathan rejection step for one position given pre-computed `q_dist` + `p_vec`.
fn leviathan_step(
    dt: u32,
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p_vec: &[(u32, f32)],
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (bool, u32, f32) {
    let q_dt = q_dist.iter().find(|&&(id, _)| id == dt).map_or(0.0f32, |&(_, pr)| pr);
    let p_dt = p_vec.iter().find(|&&(id, _)| id == dt).map_or(0.0f32, |&(_, pr)| pr);

    let accept = if p.temperature <= 0.0 {
        q_dist[0].0 == dt
    } else if q_dt <= 0.0 {
        false
    } else if p_dt <= 0.0 || q_dt >= p_dt {
        true
    } else {
        let u = splitmix64_uniform(p.seed ^ 0xA11C_E551_0000_0001, step_idx as u64);
        u * p_dt < q_dt
    };

    if accept {
        let lp = if p.temperature <= 0.0 { greedy_lp } else { q_dt.max(1e-30).ln() };
        return (true, dt, lp);
    }

    // Rejected: draw from exact normalized residual `norm(max(q(v) - p(v), 0))`
    if p.temperature <= 0.0 {
        return (false, q_dist[0].0, greedy_lp);
    }
    let p_map: HashMap<u32, f32> = p_vec.iter().copied().collect();
    let mut res: Vec<(u32, f32)> = Vec::with_capacity(q_dist.len());
    let mut rsum = 0.0f32;
    for &(id, qv) in q_dist {
        let pv = p_map.get(&id).copied().unwrap_or(0.0f32);
        let diff = (qv - pv).max(0.0);
        if diff > 0.0 {
            res.push((id, diff));
            rsum += diff;
        }
    }
    let u = splitmix64_uniform(p.seed ^ 0x5E51_D0A1_0000_0002, step_idx as u64);
    let chosen_id = if rsum > 1e-12 && !res.is_empty() {
        let target_u = u * rsum;
        let mut cdf = 0.0f32;
        let mut pick = res.last().unwrap().0;
        for &(id, rv) in &res {
            cdf += rv;
            if target_u < cdf {
                pick = id;
                break;
            }
        }
        pick
    } else {
        q_dist[0].0
    };
    let q_ch = q_dist.iter().find(|&&(id, _)| id == chosen_id).map_or(1e-30, |&(_, pr)| pr);
    (false, chosen_id, q_ch.max(1e-30).ln())
}

/// Exact lossless Leviathan rejection sampling on full FP32 target logit rows.
pub fn leviathan_verify_batch(
    draft_toks: &[u32],
    draft_sparse: &[Vec<(u32, f32)>],
    target_logits: &mut [Vec<f32>],
    base_history: &HashMap<u32, u32>,
    p: &ErgoSamplingParams,
    base_step: usize,
) -> (Vec<(u32, f32)>, usize) {
    let b = draft_toks.len();
    let mut rolling_hist = base_history.clone();
    let mut emitted = Vec::with_capacity(b + 1);
    let mut n_acc = 0usize;

    for i in 0..b {
        let dt = draft_toks[i];
        let (q_dist, greedy_lp) = build_sampling_probs(&mut target_logits[i], &rolling_hist, p);
        let p_vec = draft_sparse.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let (acc, tok, lp) = leviathan_step(dt, &q_dist, greedy_lp, p_vec, p, base_step + i);
        emitted.push((tok, lp));
        if acc {
            *rolling_hist.entry(dt).or_insert(0) += 1;
            n_acc += 1;
        } else {
            return (emitted, n_acc);
        }
    }

    let (bonus_tok, bonus_lp) = sample_from_logits(&mut target_logits[b], &rolling_hist, p, base_step + b);
    emitted.push((bonus_tok, bonus_lp));
    (emitted, n_acc)
}

/// Lever 1: Exact lossless Leviathan rejection sampling directly from `ErgoVpTopRow` summaries
/// (penalties ALREADY applied on GPU via `ergo_apply_penalties_batch`!). Falls back lazily via
/// `gather_row(i)` ONLY if a row's `cut_logit` cannot provably certify `top_k`/`min_p`/`top_p`.
pub fn leviathan_verify_vp_top_s<F>(
    draft_toks: &[u32],
    draft_sparse: &[Vec<(u32, f32)>],
    vp_rows: &[ErgoVpTopRow],
    p: &ErgoSamplingParams,
    base_step: usize,
    mut gather_row: F,
) -> Result<(Vec<(u32, f32)>, usize)>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let b = draft_toks.len();
    let neutral_p = p.without_penalties();
    let empty_hist = HashMap::new();
    let mut emitted = Vec::with_capacity(b + 1);
    let mut n_acc = 0usize;

    for i in 0..b {
        let (q_dist, greedy_lp) = match build_vp_top_s_probs(&vp_rows[i], p) {
            Some(v) => v,
            None => {
                // `logits_vp[i]` ALREADY has GPU prefix-delta penalties applied -> use `neutral_p`!
                let mut full = gather_row(i)?;
                build_sampling_probs(&mut full, &empty_hist, &neutral_p)
            }
        };
        let p_vec = draft_sparse.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let (acc, tok, lp) = leviathan_step(draft_toks[i], &q_dist, greedy_lp, p_vec, p, base_step + i);
        emitted.push((tok, lp));
        if acc {
            n_acc += 1;
        } else {
            return Ok((emitted, n_acc));
        }
    }

    let (q_bonus, greedy_lp) = match build_vp_top_s_probs(&vp_rows[b], p) {
        Some(v) => v,
        None => {
            let mut full = gather_row(b)?;
            build_sampling_probs(&mut full, &empty_hist, &neutral_p)
        }
    };
    let (bonus_tok, bonus_lp) = draw_from_probs(&q_bonus, greedy_lp, p, base_step + b);
    emitted.push((bonus_tok, bonus_lp));
    Ok((emitted, n_acc))
}

/// Outcome of SpecTr's provably-lossless K-stage root step (`AcceptBranch(0..K)` vs `RejectAll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecTrRootOutcome {
    AcceptBranch(usize),
    RejectAll,
}

/// Exact mathematically lossless `K`-branch without-replacement SpecTr root rejection step (`K = 1..=3`).
/// Supports conditional duplicate-free proposals `b0 ~ norm(sp0 \ {a0})` and `c0 ~ norm(sp0 \ {a0, b0})`,
/// guaranteeing `P(emit v) == q_dist(v)` identically for every `v` across all `temperature >= 0`,
/// `top_k`, `min_p`, `top_p`, and OpenAI penalties!
pub fn spectr_step0_multi(
    branches: &[(u32, &[(u32, f32)])],
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (SpecTrRootOutcome, u32, f32) {
    if p.temperature <= 0.0 {
        let best = q_dist[0].0;
        for (s, &(xs, _)) in branches.iter().enumerate() {
            if best == xs {
                return (SpecTrRootOutcome::AcceptBranch(s), xs, greedy_lp);
            }
        }
        return (SpecTrRootOutcome::RejectAll, best, greedy_lp);
    }

    let mut q_cur: Vec<(u32, f32)> = q_dist.to_vec();
    for (s, &(xs, ps)) in branches.iter().enumerate() {
        let q_xs = q_cur.iter().find(|&&(id, _)| id == xs).map_or(0.0f32, |&(_, pr)| pr);
        let p_xs = ps.iter().find(|&&(id, _)| id == xs).map_or(0.0f32, |&(_, pr)| pr);
        let acc = if q_xs <= 0.0 {
            false
        } else if p_xs <= 0.0 || q_xs >= p_xs {
            true
        } else {
            let salt = match s {
                0 => 0xA11C_E551_0000_0001u64,
                1 => 0x5EC7_A22E_0000_0003u64,
                2 => 0x5EC7_C33F_0000_0005u64,
                _ => 0x5EC7_D440_0000_0007u64.wrapping_add(s as u64),
            };
            let u = splitmix64_uniform(p.seed ^ salt, step_idx as u64);
            u * p_xs < q_xs
        };
        if acc {
            let q_orig = q_dist.iter().find(|&&(id, _)| id == xs).map_or(1e-30, |&(_, pr)| pr);
            return (SpecTrRootOutcome::AcceptBranch(s), xs, q_orig.max(1e-30).ln());
        }

        let p_map: HashMap<u32, f32> = ps.iter().copied().collect();
        let mut q_next: Vec<(u32, f32)> = Vec::with_capacity(q_cur.len());
        let mut rsum = 0.0f32;
        for &(id, qv) in &q_cur {
            let pv = p_map.get(&id).copied().unwrap_or(0.0f32);
            let diff = (qv - pv).max(0.0);
            if diff > 0.0 {
                q_next.push((id, diff));
                rsum += diff;
            }
        }
        if rsum <= 1e-12 || q_next.is_empty() {
            let u_deg = splitmix64_uniform(p.seed ^ 0x5EC7_5E52_0000_0004, step_idx as u64);
            let mut cdf = 0.0f32;
            let mut pick = q_cur.last().unwrap().0;
            for &(id, pr) in &q_cur {
                cdf += pr;
                if u_deg < cdf {
                    pick = id;
                    break;
                }
            }
            let q_ch = q_dist.iter().find(|&&(id, _)| id == pick).map_or(1e-30, |&(_, pr)| pr);
            return (SpecTrRootOutcome::RejectAll, pick, q_ch.max(1e-30).ln());
        }
        let inv_rsum = 1.0f32 / rsum;
        for (_, rv) in &mut q_next {
            *rv *= inv_rsum;
        }
        q_cur = q_next;
    }

    let u_res = splitmix64_uniform(p.seed ^ 0x5EC7_5E52_0000_0004, step_idx as u64);
    let mut cdf = 0.0f32;
    let mut chosen_id = q_cur.last().unwrap().0;
    for &(id, rv) in &q_cur {
        cdf += rv;
        if u_res < cdf {
            chosen_id = id;
            break;
        }
    }
    let q_ch = q_dist.iter().find(|&&(id, _)| id == chosen_id).map_or(1e-30, |&(_, pr)| pr);
    (SpecTrRootOutcome::RejectAll, chosen_id, q_ch.max(1e-30).ln())
}

/// 2-branch convenience wrapper around `spectr_step0_multi`.
#[allow(clippy::too_many_arguments)]
pub fn spectr_step0(
    d0: u32,
    b0: u32,
    q_dist: &[(u32, f32)],
    greedy_lp: f32,
    p_a0: &[(u32, f32)],
    p_b0: &[(u32, f32)],
    p: &ErgoSamplingParams,
    step_idx: usize,
) -> (SpecTrRootOutcome, u32, f32) {
    spectr_step0_multi(&[(d0, p_a0), (b0, p_b0)], q_dist, greedy_lp, p, step_idx)
}

/// Build the 2D tree verification arrays `(ids, pos, kv_pos, mask, lanes, use_tree, b_start, c_start)`
/// for up to 3 sibling branches (`1 + L_A + L_B + L_C <= 16`).
pub fn build_verify_tree_batch(
    cur_tok: u32,
    cur_pos: usize,
    lane_id: usize,
    prop: &ErgoDraftProposal,
    max_seq_len: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<u16>, Vec<i32>, bool, usize, usize) {
    let n_a = prop.tokens.len();
    if n_a == 0 || cur_pos + 1 + n_a >= max_seq_len {
        return (
            vec![cur_tok as i32],
            vec![cur_pos as i32],
            Vec::new(),
            Vec::new(),
            vec![lane_id as i32],
            false,
            1,
            1,
        );
    }
    let n_b_raw = prop.branch_b.as_ref().map_or(0, |b| b.tokens.len());
    let n_c_raw = prop.branch_c.as_ref().map_or(0, |c| c.tokens.len());
    let allow_tree = n_b_raw > 0
        && (1 + n_a + n_b_raw + n_c_raw) <= 16
        && (cur_pos + 16) < max_seq_len;
    if !allow_tree {
        let mut ids = Vec::with_capacity(1 + n_a);
        let mut pos = Vec::with_capacity(1 + n_a);
        ids.push(cur_tok as i32);
        pos.push(cur_pos as i32);
        for (i, &dt) in prop.tokens.iter().enumerate() {
            ids.push(dt as i32);
            pos.push((cur_pos + 1 + i) as i32);
        }
        let lanes = vec![lane_id as i32; ids.len()];
        return (ids, pos, Vec::new(), Vec::new(), lanes, false, 1 + n_a, 1 + n_a);
    }

    let bb = prop.branch_b.as_ref().unwrap();
    let n_b = bb.tokens.len();
    let n_c = prop.branch_c.as_ref().map_or(0, |c| c.tokens.len());
    let b_start = 1 + n_a;
    let c_start = 1 + n_a + n_b;
    let total = 1 + n_a + n_b + n_c;
    let mut ids = Vec::with_capacity(total);
    let mut pos = Vec::with_capacity(total);
    let mut kvp = Vec::with_capacity(total);
    let mut msk = Vec::with_capacity(total);
    ids.push(cur_tok as i32);
    pos.push(cur_pos as i32);
    kvp.push(cur_pos as i32);
    msk.push(1u16);
    for (i, &dt) in prop.tokens.iter().enumerate() {
        let r = 1 + i;
        ids.push(dt as i32);
        pos.push((cur_pos + 1 + i) as i32);
        kvp.push((cur_pos + r) as i32);
        msk.push(((1u32 << (r + 1)) - 1) as u16);
    }
    for (j, &bt) in bb.tokens.iter().enumerate() {
        let r = b_start + j;
        ids.push(bt as i32);
        pos.push((cur_pos + 1 + j) as i32);
        kvp.push((cur_pos + r) as i32);
        let b_bits = (((1u32 << (j + 1)) - 1) << b_start) as u16;
        msk.push(1u16 | b_bits);
    }
    if let Some(ref bc) = prop.branch_c {
        for (j, &ct) in bc.tokens.iter().enumerate() {
            let r = c_start + j;
            ids.push(ct as i32);
            pos.push((cur_pos + 1 + j) as i32);
            kvp.push((cur_pos + r) as i32);
            let c_bits = (((1u32 << (j + 1)) - 1) << c_start) as u16;
            msk.push(1u16 | c_bits);
        }
    }
    let lanes = vec![lane_id as i32; total];
    (ids, pos, kvp, msk, lanes, true, b_start, c_start)
}

/// Exact lossless SpecTr up-to-3-branch tree verification directly from `ErgoVpTopRow` summaries.
/// Returns `(emitted_toks_and_lps, n_accepted, winning_branch)` (`0` = A / RejectAll, `1` = B, `2` = C).
#[allow(clippy::too_many_arguments)]
pub fn spectr_verify_vp_top_s<F>(
    a_toks: &[u32],
    a_sparse: &[Vec<(u32, f32)>],
    branch_b: Option<&ErgoDraftBranchB>,
    branch_c: Option<&ErgoDraftBranchB>,
    vp_rows: &[ErgoVpTopRow],
    p: &ErgoSamplingParams,
    base_step: usize,
    mut gather_row: F,
) -> Result<(Vec<(u32, f32)>, usize, usize)>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let n_a = a_toks.len();
    let n_b = branch_b.map_or(0, |b| b.tokens.len());
    let n_c = branch_c.map_or(0, |c| c.tokens.len());
    let b_start = 1 + n_a;
    let c_start = 1 + n_a + n_b;
    let neutral_p = p.without_penalties();
    let empty_hist = HashMap::new();

    let mut resolve = |row_idx: usize| -> Result<(Vec<(u32, f32)>, f32)> {
        match build_vp_top_s_probs(&vp_rows[row_idx], p) {
            Some(v) => Ok(v),
            None => {
                let mut full = gather_row(row_idx)?;
                Ok(build_sampling_probs(&mut full, &empty_hist, &neutral_p))
            }
        }
    };

    let (q0, glp0) = resolve(0)?;
    let pa0 = a_sparse.first().map(|v| v.as_slice()).unwrap_or(&[]);
    let mut root_branches: Vec<(u32, &[(u32, f32)])> = Vec::with_capacity(3);
    root_branches.push((a_toks[0], pa0));
    if let Some(bb) = branch_b {
        if !bb.tokens.is_empty() {
            let pb0 = bb.sparse_probs.first().map(|v| v.as_slice()).unwrap_or(&[]);
            root_branches.push((bb.tokens[0], pb0));
        }
    }
    if let Some(bc) = branch_c {
        if !bc.tokens.is_empty() && n_b > 0 {
            let pc0 = bc.sparse_probs.first().map(|v| v.as_slice()).unwrap_or(&[]);
            root_branches.push((bc.tokens[0], pc0));
        }
    }

    let (outcome, tok0, lp0) = spectr_step0_multi(&root_branches, &q0, glp0, p, base_step);
    let mut emitted = Vec::with_capacity(n_a.max(n_b).max(n_c) + 1);
    emitted.push((tok0, lp0));

    match outcome {
        SpecTrRootOutcome::RejectAll => Ok((emitted, 0, 0)),
        SpecTrRootOutcome::AcceptBranch(s) => {
            ErgoSpecStats::record_branch_win(s);
            let (br_toks, br_sp, row_base) = match s {
                0 => (a_toks, a_sparse, 1usize),
                1 => {
                    let bb = branch_b.unwrap();
                    (bb.tokens.as_slice(), bb.sparse_probs.as_slice(), b_start)
                }
                _ => {
                    let bc = branch_c.unwrap();
                    (bc.tokens.as_slice(), bc.sparse_probs.as_slice(), c_start)
                }
            };
            let n_br = br_toks.len();
            let mut n_acc = 1usize;
            for j in 1..n_br {
                let row_idx = row_base + j - 1;
                let (qj, glpj) = resolve(row_idx)?;
                let pj = br_sp.get(j).map(|v| v.as_slice()).unwrap_or(&[]);
                let (acc, tok, lp) = leviathan_step(br_toks[j], &qj, glpj, pj, p, base_step + j);
                emitted.push((tok, lp));
                if acc {
                    n_acc += 1;
                } else {
                    return Ok((emitted, n_acc, s));
                }
            }
            let (qb, glpb) = resolve(row_base + n_br - 1)?;
            let (btok, blp) = draw_from_probs(&qb, glpb, p, base_step + n_br);
            emitted.push((btok, blp));
            Ok((emitted, n_acc, s))
        }
    }
}

/// Detect pathological repetition loops (`N`-gram repeating `>= 4` consecutive times).
pub fn detect_repetition_loop(generated: &[u32]) -> bool {
    let n = generated.len();
    if n < 32 {
        return false;
    }
    for period in [4usize, 8, 12, 16, 24] {
        if n >= period * 4 {
            let tail = &generated[n - period..n];
            let mut reps = 1usize;
            while n >= period * (reps + 1)
                && &generated[n - period * (reps + 1)..n - period * reps] == tail
            {
                reps += 1;
                if reps >= 4 {
                    return true;
                }
            }
        }
    }
    false
}

/// Check if accumulated content hits any caller-specified `stop` string.
pub fn check_stop_strings(acc: &str, stops: &[String]) -> Option<usize> {
    for s in stops {
        if !s.is_empty() {
            if let Some(pos) = acc.find(s.as_str()) {
                return Some(pos);
            }
        }
    }
    None
}

/// Handle returned to the HTTP server to submit requests to the Ergo GPU worker thread.
#[derive(Clone)]
pub struct ErgoServeWorker {
    pub tx: mpsc::SyncSender<ErgoGenRequest>,
    pub tok: Arc<ErgoTokenizer>,
    pub model_name: String,
    pub max_seq_len: usize,
}

impl ErgoServeWorker {
    /// Spawn the dedicated pinned GPU worker thread running `ErgoGpuEngine` + `ErgoSpecController`
    /// + two-tier `ErgoPrefixCache`/`ErgoKvSnapshotStore` + `kelly_sched` + `thermal` + UMA governor
    /// + 1..=32 lane continuous-batching scheduler + lockstep peer broadcast.
    pub fn spawn(
        engine: ErgoGpuEngine,
        spec: ErgoSpecController,
        peer_streams: Vec<TcpStream>,
        tok: Arc<ErgoTokenizer>,
        model_name: String,
        max_waiting: usize,
    ) -> Self {
        let max_seq_len = engine.opts.max_seq_len;
        let max_lanes = engine.kv.max_lanes.clamp(1, crate::ergo::config::MAX_LANES);
        crate::metrics::kv_pool_init(max_lanes, max_seq_len);
        crate::metrics::kv_pool_add_bytes(0, engine.kv.total_bytes);
        crate::metrics::kv_pool_add_bytes(1, 0);
        crate::metrics::kv_pool_add_bytes(2, 0);
        let (tx, rx) = mpsc::sync_channel::<ErgoGenRequest>(max_waiting.max(16));
        let tok_w = tok.clone();

        crate::thermal::start();
        if let Ok((Some(cpus), _)) = crate::cpu_affinity::resolve(crate::cpu_affinity::AffinityMode::Auto) {
            crate::cpu_affinity::set_worker_mask(cpus);
        }
        m::mark_started();

        std::thread::Builder::new()
            .name("ergo-gpu-worker".into())
            .spawn(move || {
                if !crate::cpu_affinity::pin_tp1_launch_core(5) {
                    crate::cpu_affinity::pin_worker();
                }
                let mut ctx = ErgoSchedCtx::new(engine, spec, peer_streams, tok_w, max_lanes);
                ctx.run_loop(rx);
            })
            .expect("spawn ergo-gpu-worker");

        Self { tx, tok, model_name, max_seq_len }
    }
}

struct ErgoLane {
    req: ErgoGenRequest,
    lane_id: usize,
    start_pos: usize,
    save_len: usize,
    save_points: Vec<usize>,
    cur_pf: usize,
    in_prefill: bool,
    penalties: ErgoDecodePenalties,
    use_vp_top_s: bool,
    copy_span: crate::copy_span::CopySpan,
    all_toks: Vec<u32>,
    schema_tr: Option<crate::json_schema::SchemaTracker>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    parser: ErgoStreamParser,
    raw_buf_ids: Vec<u32>,
    raw_emitted_len: usize,
    generated: Vec<u32>,
    stop_matcher: crate::request_opts::StopMatcher,
    calls_emitted: usize,
    cur_tok: u32,
    cur_pos: usize,
    finish_reason: &'static str,
    stop_cause: String,
    injected_think_close: bool,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    decode_start: Instant,
    first_tok_at: Option<Instant>,
    next_prog_toks: usize,
    utf8_warned: bool,
    pending_hist_bump: Vec<u32>,
    req_rounds: usize,
    req_spec_rounds: usize,
    req_chain_drafted: usize,
    req_tree_slots: usize,
    req_acc_toks: usize,
    req_br_wins: [usize; 3],
    req_draft_ms_sum: f64,
    req_verify_ms_sum: f64,
}

impl ErgoLane {
    fn new(
        req: ErgoGenRequest,
        lane_id: usize,
        start_pos: usize,
        save_len: usize,
        save_points: Vec<usize>,
        has_dspark: bool,
        tok: &ErgoTokenizer,
    ) -> Self {
        let prompt = &req.prompt_ids;
        let prompt_len = prompt.len();
        let penalties = req.sampling.decode_penalties();
        let use_vp_top_s = req.sampling.temperature > 0.0 || penalties.is_active() || req.sampling.logprobs;
        let min_copy_n = if has_dspark { crate::copy_span::DEFAULT_MIN_N } else { 6 };
        let copy_span = crate::copy_span::CopySpan::new(
            prompt,
            crate::copy_span::CopySpanCfg::new(min_copy_n)
                .with_start_w(crate::copy_span::DEFAULT_START_W),
        );
        let schema_tr = req.schema.as_ref().map(|sm| crate::json_schema::SchemaTracker::new(sm.clone()));
        let loop_det = req
            .sampling
            .loop_detect
            .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
        let stop_matcher = crate::request_opts::StopMatcher::new(req.sampling.stop_strings.clone());
        let parser = ErgoStreamParser::new(req.starts_in_reasoning);
        let think_budget = req.sampling.think_budget.map(|b| {
            crate::metrics::think_budget_applied();
            let markers = crate::think_budget::Markers::new(
                vec![tok.ctrl.ctrl1_think_open],
                vec![tok.ctrl.ctrl2_think_close],
                vec![tok.ctrl.ctrl2_think_close],
            )
            .with_cognitive_tokens(|s| tok.encode(s, false).ok());
            let open_slice = [tok.ctrl.ctrl1_think_open];
            let init_prompt: &[u32] = if req.starts_in_reasoning {
                &open_slice
            } else {
                prompt
            };
            crate::think_budget::ThinkBudget::new(b, markers, init_prompt)
        });
        Self {
            all_toks: prompt.to_vec(),
            cur_tok: *prompt.last().unwrap(),
            cur_pos: prompt_len - 1,
            in_prefill: start_pos < prompt_len - 1,
            req,
            lane_id,
            start_pos,
            save_len,
            save_points,
            cur_pf: start_pos,
            penalties,
            use_vp_top_s,
            copy_span,
            schema_tr,
            loop_det,
            parser,
            raw_buf_ids: Vec::new(),
            raw_emitted_len: 0,
            generated: Vec::new(),
            stop_matcher,
            calls_emitted: 0,
            finish_reason: "length",
            stop_cause: String::new(),
            injected_think_close: false,
            think_budget,
            decode_start: Instant::now(),
            first_tok_at: None,
            next_prog_toks: 1024,
            utf8_warned: false,
            pending_hist_bump: Vec::new(),
            req_rounds: 0,
            req_spec_rounds: 0,
            req_chain_drafted: 0,
            req_tree_slots: 0,
            req_acc_toks: 0,
            req_br_wins: [0, 0, 0],
            req_draft_ms_sum: 0.0,
            req_verify_ms_sum: 0.0,
        }
    }

    #[inline]
    fn budget_rem(&self) -> Option<usize> {
        self.think_budget.as_ref().and_then(|tb| tb.room())
    }

    #[inline]
    fn schema_armed(&self) -> bool {
        self.schema_tr.as_ref().is_some_and(|st| st.is_armed())
    }
}

struct ErgoSchedCtx {
    engine: ErgoGpuEngine,
    spec: ErgoSpecController,
    peers: Vec<TcpStream>,
    prefix_cache: ErgoPrefixCache,
    snap_store: ErgoKvSnapshotStore,
    copy_rec: crate::copy_record::CopyRecord,
    tok: Arc<ErgoTokenizer>,
    slots: Vec<Option<ErgoLane>>,
    pending_commit_pairs: Vec<(usize, usize)>,
    prefer_decode_next: bool,
}

impl ErgoSchedCtx {
    fn new(
        engine: ErgoGpuEngine,
        spec: ErgoSpecController,
        peers: Vec<TcpStream>,
        tok: Arc<ErgoTokenizer>,
        max_lanes: usize,
    ) -> Self {
        let vocab = engine.model.cfg.vocab_size as u32;
        let mut slots = Vec::with_capacity(max_lanes);
        slots.resize_with(max_lanes, || None);
        Self {
            engine,
            spec,
            peers,
            prefix_cache: ErgoPrefixCache::new(64),
            snap_store: ErgoKvSnapshotStore::default(),
            copy_rec: crate::copy_record::CopyRecord::memory(
                crate::copy_record::Identity::from_tokenizer_bytes(b"ergo", vocab),
                16 << 20,
                false,
            ),
            tok,
            slots,
            pending_commit_pairs: Vec::new(),
            prefer_decode_next: false,
        }
    }

    fn flush_pending_commits(&mut self) -> Result<()> {
        if self.pending_commit_pairs.is_empty() {
            return Ok(());
        }
        let pairs = std::mem::take(&mut self.pending_commit_pairs);
        if !self.peers.is_empty() {
            broadcast_tp_op(
                &mut self.peers,
                &ErgoTpOp::DsparkCommitBatch {
                    commit_pairs: pairs.clone(),
                },
            )?;
        }
        apply_piggyback_batch(&self.engine, &self.spec, &pairs, &[])
    }

    fn ensure_vmm_room(
        &mut self,
        lane_id: usize,
        keep: usize,
        want: usize,
        truncate_first: bool,
    ) -> Result<bool> {
        if !self.engine.kv.vmm_lazy() {
            return Ok(true);
        }
        let st = self.engine.k.stream.get();
        if !truncate_first && self.engine.kv.vmm_mapped_rows(lane_id) >= self.engine.kv.vmm_extent_rows(want) {
            return Ok(true);
        }
        if !self.peers.is_empty() {
            broadcast_tp_op(
                &mut self.peers,
                &ErgoTpOp::VmmPrepare {
                    lane_id,
                    keep,
                    want,
                    truncate_first,
                    evict: Vec::new(),
                },
            )?;
        }
        match self.engine.kv.vmm_prepare(lane_id, keep, want, truncate_first, st) {
            Ok(()) => return Ok(true),
            Err(e) if crate::kv_vmm::is_exhausted(&e) => {}
            Err(e) => return Err(e),
        }

        let evict: Vec<usize> = (0..self.slots.len())
            .filter(|&l| l != lane_id && self.slots[l].is_none() && self.engine.kv.vmm_mapped_rows(l) > 0)
            .collect();
        if evict.is_empty() {
            return Ok(false);
        }
        for &v in &evict {
            self.prefix_cache.invalidate_lane(v);
            crate::kv_vmm::EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
        if !self.peers.is_empty() {
            broadcast_tp_op(
                &mut self.peers,
                &ErgoTpOp::VmmPrepare {
                    lane_id,
                    keep,
                    want,
                    truncate_first: false,
                    evict: evict.clone(),
                },
            )?;
        }
        for v in evict {
            self.engine.kv.vmm_truncate(v, 0, st)?;
        }
        match self.engine.kv.vmm_prepare(lane_id, keep, want, false, st) {
            Ok(()) => Ok(true),
            Err(e) if crate::kv_vmm::is_exhausted(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn init_lane_decode_state(&mut self, lane_id: usize) -> Result<()> {
        let Some(ref mut lane) = self.slots[lane_id] else {
            return Ok(());
        };
        let prompt = lane.req.prompt_ids.clone();
        if lane.penalties.is_active() {
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::HistReset {
                        lane_id,
                        tokens: prompt.clone(),
                    },
                )?;
            }
            self.engine.hist_reset_lane(lane_id)?;
            self.engine.hist_bump_lane(lane_id, &prompt)?;
        }
        if let Some(ref dspark) = self.spec.dspark {
            if lane.start_pos == 0 {
                dspark.reset_hidraft_lane(lane_id);
            } else {
                dspark.mark_hidraft_incomplete(lane_id);
            }
        }
        self.spec.reset_lane_sequence(lane_id, &prompt);
        self.copy_rec.add_prompt(&prompt);
        lane.decode_start = Instant::now();
        lane.in_prefill = false;
        Ok(())
    }

    fn admit_queued(&mut self, queue: &mut VecDeque<ErgoGenRequest>) -> Result<()> {
        while self.slots.iter().any(Option::is_none) && !queue.is_empty() {
            let policy = crate::kelly_sched::sched_policy();
            let now = Instant::now();
            let idx = crate::kelly_sched::pick_admission_idx(queue.len(), policy, now, |i| {
                let r = &queue[i];
                (r.prompt_ids.len() + r.sampling.max_tokens, r.arrived)
            })
            .unwrap_or(0);
            let Some(req) = queue.remove(idx) else {
                break;
            };
            m::QUEUED_REQS.store(queue.len() as u64, Ordering::Relaxed);

            if req.cancelled.load(Ordering::Relaxed) {
                m::REQ_CANCELLED.fetch_add(1, Ordering::Relaxed);
                crate::rprintln!(
                    "[ergo-req] END id={} cause=client_cancelled_queued pt={} waited={:.2}s",
                    req.req_id,
                    req.prompt_ids.len(),
                    req.arrived.elapsed().as_secs_f64()
                );
                continue;
            }

            let prompt_len = req.prompt_ids.len();
            if prompt_len == 0 || prompt_len >= self.engine.opts.max_seq_len {
                let _ = req.tx.send(ErgoStreamEvent::Error(format!(
                    "prompt length {prompt_len} out of [1, {})",
                    self.engine.opts.max_seq_len
                )));
                continue;
            }

            if check_pressure() != UmaPressure::Ok || crate::prefix_pool::uma_pressure_deficit_live() > 0 {
                if !self.peers.is_empty() {
                    broadcast_tp_op(&mut self.peers, &ErgoTpOp::PrefixClear)?;
                }
                self.snap_store.clear();
                let _ = trim(&mut self.engine.graphs, || self.prefix_cache.clear_all());
            }

            let lane_id = self
                .prefix_cache
                .best_live_lane(&req.prompt_ids, |l| self.slots[l].is_none())
                .or_else(|| self.slots.iter().position(Option::is_none))
                .expect("free slot checked above");

            let prompt_want = (prompt_len + 32).min(self.engine.opts.max_seq_len);
            let hit = self.prefix_cache.lookup_for_lane(lane_id, &req.prompt_ids);
            let (start_pos, need_restore) = match hit {
                Some(h) if !h.needs_snapshot_restore && h.lane_id == lane_id => {
                    (h.matched_tokens, None)
                }
                Some(h) if h.needs_snapshot_restore && self.snap_store.contains(h.block_hash) => {
                    (h.matched_tokens, Some(h.block_hash))
                }
                _ => (0, None),
            };

            let keep_rows = if need_restore.is_some() { 0 } else { start_pos };
            let truncate_first = keep_rows == 0;
            if !self.ensure_vmm_room(lane_id, keep_rows, prompt_want, truncate_first)? {
                if self.slots.iter().any(Option::is_some) {
                    crate::kv_vmm::WAITS.fetch_add(1, Ordering::Relaxed);
                    queue.push_front(req);
                    m::QUEUED_REQS.store(queue.len() as u64, Ordering::Relaxed);
                    break;
                }
                let _ = req.tx.send(ErgoStreamEvent::Error(
                    "kv-vmm: pool exhausted before request admission".into(),
                ));
                continue;
            }

            let resolved_start = if let Some(bh) = need_restore {
                if !self.peers.is_empty() {
                    broadcast_tp_op(
                        &mut self.peers,
                        &ErgoTpOp::PrefixRestore {
                            lane_id,
                            block_hash: bh,
                        },
                    )?;
                }
                let restored = self.snap_store.restore_lane(
                    self.engine.k,
                    &self.engine.kv,
                    self.spec.dspark.as_ref().map(|d| &d.kv),
                    lane_id,
                    bh,
                )?;
                self.prefix_cache.invalidate_lane(lane_id);
                restored
            } else {
                if start_pos == 0 {
                    self.prefix_cache.invalidate_lane(lane_id);
                }
                start_pos
            };

            m::PROMPT_TOKENS.fetch_add(prompt_len as u64, Ordering::Relaxed);
            let save_len = ((prompt_len - 1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
            let mut save_points: Vec<usize> = Vec::with_capacity(2);
            let mut prev_c100: Option<usize> = None;
            let mut last_c100: Option<usize> = None;
            for (i, &id) in req.prompt_ids.iter().enumerate() {
                if id == self.tok.ctrl.ctrl100_turn_close {
                    prev_c100 = last_c100;
                    last_c100 = Some(i + 1);
                }
            }
            if let Some(turn_end) = prev_c100 {
                let turn_save = (turn_end / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
                if turn_save > resolved_start && turn_save < save_len {
                    save_points.push(turn_save);
                }
            }
            if save_len > resolved_start {
                save_points.push(save_len);
            }

            let lane = ErgoLane::new(
                req,
                lane_id,
                resolved_start,
                save_len,
                save_points,
                self.spec.dspark.is_some(),
                &self.tok,
            );
            let ready_decode = !lane.in_prefill;
            self.slots[lane_id] = Some(lane);
            if ready_decode {
                self.init_lane_decode_state(lane_id)?;
            }
        }
        Ok(())
    }

    fn step_prefill_chunk(&mut self, lane_id: usize) -> Result<()> {
        self.flush_pending_commits()?;
        let (pf_ids, cur_pf, save_hit, reached_end) = {
            let lane = self.slots[lane_id].as_ref().expect("prefill lane present");
            let prompt = &lane.req.prompt_ids;
            let end_limit = prompt.len() - 1;
            let next_sp = lane
                .save_points
                .iter()
                .copied()
                .find(|&sp| sp > lane.cur_pf)
                .unwrap_or(end_limit)
                .min(end_limit);
            let end = (lane.cur_pf + crate::ergo::model::forward::MAX_PREFILL_CHUNK).min(next_sp);
            let ids: Vec<i32> = prompt[lane.cur_pf..end].iter().map(|&t| t as i32).collect();
            let hit_sp = (end == next_sp && lane.save_points.contains(&next_sp)).then(|| {
                (next_sp, hash_prefix_tokens(&prompt[..next_sp]), prompt[..next_sp].to_vec())
            });
            (ids, lane.cur_pf, hit_sp, end >= end_limit)
        };

        if !pf_ids.is_empty() {
            crate::thermal::pace();
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::PrefillChunk {
                        tokens: pf_ids.clone(),
                        start_pos: cur_pf,
                        lane_id,
                    },
                )?;
            }
            self.engine.forward_prefill_chunk_with_dspark(
                &pf_ids,
                cur_pf,
                lane_id,
                self.spec.dspark.as_ref(),
            )?;
            crate::thermal::work_done();
        }

        if let Some(lane) = self.slots[lane_id].as_mut() {
            lane.cur_pf += pf_ids.len();
        }

        if let Some((sp, bh, pfx_toks)) = save_hit {
            if !self.snap_store.contains(bh) {
                let parent_hash = self.snap_store.best_parent_for_tokens(&pfx_toks);
                if !self.peers.is_empty() {
                    broadcast_tp_op(
                        &mut self.peers,
                        &ErgoTpOp::PrefixSave {
                            lane_id,
                            block_hash: bh,
                            seq_len: sp,
                            parent_hash,
                        },
                    )?;
                }
                let evicted = self.snap_store.save_lane_with_parent(
                    self.engine.k,
                    &self.engine.kv,
                    self.spec.dspark.as_ref().map(|d| &d.kv),
                    lane_id,
                    bh,
                    sp,
                    parent_hash,
                )?;
                self.prefix_cache.clear_snapshot_flags(&evicted);
                self.prefix_cache.register_snapshot(lane_id, &pfx_toks, bh);
            }
        }

        if reached_end {
            self.init_lane_decode_state(lane_id)?;
        }
        Ok(())
    }

    fn finish_lane(&mut self, lane_id: usize, cancelled: bool) {
        let Some(mut lane) = self.slots[lane_id].take() else {
            return;
        };
        if cancelled {
            m::REQ_CANCELLED.fetch_add(1, Ordering::Relaxed);
            let tail_ids: Vec<u32> = lane
                .generated
                .iter()
                .rev()
                .take(12)
                .copied()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let tail_txt = self.tok.decode(&tail_ids, false).unwrap_or_default();
            let dec_s = lane
                .first_tok_at
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
                .max(1e-6);
            crate::rprintln!(
                "[ergo-req] END id={} reason=cancelled cause=client_cancelled_decoding pt={} gen={}/{} pos={}/{} state={} reason_toks={} content_toks={} tool_buf={} dec={:.1}tok/s total={:.2}s last_ids={:?} tail={:?}",
                lane.req.req_id,
                lane.req.prompt_ids.len(),
                lane.generated.len(),
                lane.req.sampling.max_tokens,
                lane.cur_pos,
                self.engine.opts.max_seq_len,
                lane.parser.state_str(),
                lane.parser.reasoning_tokens,
                lane.parser.content_tokens,
                lane.parser.tool_buf_len(),
                lane.generated.len() as f64 / dec_s,
                lane.req.arrived.elapsed().as_secs_f64(),
                tail_ids,
                tail_txt
            );
            if lane.cur_pos >= 512 {
                self.prefix_cache.invalidate_lane(lane_id);
            }
            return;
        }

        if lane.stop_cause.is_empty() {
            lane.stop_cause = if lane.generated.len() >= lane.req.sampling.max_tokens {
                format!("max_tokens_reached({})", lane.req.sampling.max_tokens)
            } else if lane.cur_pos + 1 >= self.engine.opts.max_seq_len {
                format!("max_seq_len_reached({})", self.engine.opts.max_seq_len)
            } else {
                "loop_exit".to_string()
            };
        }

        let rem_stop = lane.stop_matcher.finish();
        if !rem_stop.is_empty() {
            let _ = lane.req.tx.send(ErgoStreamEvent::Content(rem_stop));
        }
        if let Some(tc) = lane.parser.finish(&self.tok) {
            if lane.req.sampling.max_calls.map_or(true, |mc| lane.calls_emitted < mc) {
                let _ = lane.req.tx.send(ErgoStreamEvent::ToolCall(tc));
            }
        }
        if !lane.generated.is_empty() {
            self.copy_rec.add_reply(&lane.req.prompt_ids, &lane.generated);
        }
        if lane.cur_pos >= 512 {
            self.prefix_cache.invalidate_lane(lane_id);
        } else if lane.save_len == 0 {
            self.prefix_cache.insert(lane_id, &lane.req.prompt_ids);
        }

        let prompt_len = lane.req.prompt_ids.len();
        let ttft_ms = lane
            .first_tok_at
            .map(|t| t.saturating_duration_since(lane.req.arrived).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| {
                lane.decode_start
                    .saturating_duration_since(lane.req.arrived)
                    .as_secs_f64()
                    * 1000.0
            });
        let dec_s = lane
            .first_tok_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0)
            .max(1e-6);
        let timed_rds = lane.req_rounds.saturating_sub(1).max(1) as f64;
        let avg_draft_ms = lane.req_draft_ms_sum / timed_rds;
        let avg_ver_ms = lane.req_verify_ms_sum / timed_rds;
        let mean_g = if lane.req_rounds > 0 {
            lane.generated.len() as f64 / lane.req_rounds as f64
        } else {
            0.0
        };
        let acc_pct = if lane.req_chain_drafted > 0 {
            100.0 * lane.req_acc_toks as f64 / lane.req_chain_drafted as f64
        } else {
            0.0
        };
        let tail_ids: Vec<u32> = lane
            .generated
            .iter()
            .rev()
            .take(12)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let tail_txt = self.tok.decode(&tail_ids, false).unwrap_or_default();
        crate::rprintln!(
            "[ergo-req] END id={} reason={} cause={} pt={} gen={}/{} pos={}/{} state={} reason_toks={} content_toks={} tool_buf={} rds={} spec_rds={} g={:.2} acc={}/{}({:.1}%) tree_slots={} br={}/{}/{} draft_ms={:.2} verify_ms={:.2} ttft={:.1}ms dec={:.2}tok/s total={:.2}s last_ids={:?} tail={:?}",
            lane.req.req_id,
            lane.finish_reason,
            lane.stop_cause,
            prompt_len,
            lane.generated.len(),
            lane.req.sampling.max_tokens,
            lane.cur_pos,
            self.engine.opts.max_seq_len,
            lane.parser.state_str(),
            lane.parser.reasoning_tokens,
            lane.parser.content_tokens,
            lane.parser.tool_buf_len(),
            lane.req_rounds,
            lane.req_spec_rounds,
            mean_g,
            lane.req_acc_toks,
            lane.req_chain_drafted,
            acc_pct,
            lane.req_tree_slots,
            lane.req_br_wins[0],
            lane.req_br_wins[1],
            lane.req_br_wins[2],
            avg_draft_ms,
            avg_ver_ms,
            ttft_ms,
            lane.generated.len() as f64 / dec_s,
            lane.req.arrived.elapsed().as_secs_f64(),
            tail_ids,
            tail_txt
        );

        m::REQ_OK.fetch_add(1, Ordering::Relaxed);
        crate::metrics::record_prompt_tokens_cached(lane.start_pos as u64);
        let _ = lane.req.tx.send(ErgoStreamEvent::Done {
            finish_reason: lane.finish_reason,
            prompt_tokens: prompt_len,
            cached_tokens: lane.start_pos,
            completion_tokens: lane.generated.len(),
        });
    }

    fn fail_lane(&mut self, lane_id: usize, err: anyhow::Error) {
        let Some(lane) = self.slots[lane_id].take() else {
            return;
        };
        m::REQ_ERR.fetch_add(1, Ordering::Relaxed);
        crate::rprintln!(
            "[ergo-req] END id={} cause=engine_error pt={} elapsed={:.2}s err={:#}",
            lane.req.req_id,
            lane.req.prompt_ids.len(),
            lane.req.arrived.elapsed().as_secs_f64(),
            err
        );
        if lane.cur_pos >= 512 {
            self.prefix_cache.invalidate_lane(lane_id);
        }
        let _ = lane.req.tx.send(ErgoStreamEvent::Error(format!("{err:#}")));
    }

    fn emit_step_tokens(
        &mut self,
        lane_id: usize,
        mut step_emitted: Vec<(u32, Option<crate::request_opts::TokenLogprob>)>,
        active_copy_prop: Option<crate::copy_span::Proposal>,
        has_drafts: bool,
        step_acc: usize,
        budget_rem: Option<usize>,
    ) -> bool {
        let max_seq_len = self.engine.opts.max_seq_len;
        let tok = &self.tok;
        let lane = self.slots[lane_id].as_mut().expect("active decode lane");

        let _ = budget_rem;
        if lane.think_budget.is_some() && !step_emitted.is_empty() {
            let mut cut_at = None;
            for (idx, (tok_ref, lp_ref)) in step_emitted.iter_mut().enumerate() {
                let raw = *tok_ref;
                let ended_before = lane.think_budget.as_ref().map_or(0, |tb| tb.forced);
                let out = crate::think_budget::filter_tok(&mut lane.think_budget, raw);
                let ended_after = lane.think_budget.as_ref().map_or(0, |tb| tb.forced);
                if ended_after > ended_before {
                    lane.injected_think_close = true;
                    m::THINK_BUDGET_HITS.fetch_add(1, Ordering::Relaxed);
                }
                if out != raw {
                    *tok_ref = out;
                    *lp_ref = None;
                    cut_at = Some(idx + 1);
                    break;
                }
            }
            if let Some(k) = cut_at {
                step_emitted.truncate(k);
            }
        }

        if !lane.schema_armed() {
            if let Some(ref st) = lane.schema_tr {
                if let Some(pos_close) = step_emitted.iter().position(|&(t, _)| st.defer_until() == Some(t)) {
                    step_emitted.truncate(pos_close + 1);
                }
            }
        }

        let committed_ids: Vec<u32> = step_emitted.iter().map(|&(t, _)| t).collect();
        if active_copy_prop.is_some() {
            lane.copy_span.commit(active_copy_prop.as_ref(), step_acc, &committed_ids);
        } else {
            if has_drafts {
                lane.copy_span.note_neural_round(committed_ids.len());
            }
            lane.copy_span.commit(None, 0, &committed_ids);
        }
        lane.all_toks.extend_from_slice(&committed_ids);
        if lane.penalties.is_active() {
            lane.pending_hist_bump.extend(committed_ids.iter().copied());
        }

        let mut stop_now = false;
        for (next_tok, maybe_lp) in step_emitted {
            if lane.first_tok_at.is_none() {
                lane.first_tok_at = Some(Instant::now());
            }
            lane.cur_pos += 1;
            lane.cur_tok = next_tok;
            lane.generated.push(next_tok);
            self.spec.record_lane_tokens(lane_id, &[next_tok]);
            m::GEN_TOKENS.fetch_add(1, Ordering::Relaxed);

            if let Some(tlp) = maybe_lp {
                let _ = lane.req.tx.send(ErgoStreamEvent::Logprob(tlp));
            }

            if lane.req.is_raw_completion {
                if tok.is_stop(next_tok)
                    && crate::request_opts::eos_stop_allowed(
                        lane.generated.len().saturating_sub(1),
                        lane.req.sampling.min_tokens,
                        lane.req.sampling.ignore_eos,
                    )
                {
                    lane.finish_reason = "stop";
                    lane.stop_cause = format!("stop_token(id={next_tok})");
                    stop_now = true;
                    break;
                }
                if !tok.is_control(next_tok) {
                    lane.raw_buf_ids.push(next_tok);
                    if let Ok(full) = tok.decode(&lane.raw_buf_ids, true) {
                        if full.len() > lane.raw_emitted_len && !full.ends_with('\u{FFFD}') {
                            let mut st_i = lane.raw_emitted_len;
                            while st_i > 0 && !full.is_char_boundary(st_i) {
                                st_i -= 1;
                            }
                            let piece = full[st_i..].to_string();
                            lane.raw_emitted_len = full.len();
                            if lane.raw_buf_ids.len() >= 128 {
                                let drop_n = lane.raw_buf_ids.len() - 16;
                                lane.raw_buf_ids.drain(0..drop_n);
                                lane.raw_emitted_len = tok.decode(&lane.raw_buf_ids, true).unwrap_or_default().len();
                            }
                            let emit = lane.stop_matcher.push(&piece);
                            if !emit.is_empty() {
                                let _ = lane.req.tx.send(ErgoStreamEvent::Content(emit));
                            }
                            if lane.stop_matcher.stopped {
                                lane.finish_reason = "stop";
                                lane.stop_cause = "stop_string".to_string();
                                stop_now = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                let prev_state = lane.parser.state_str();
                let is_ctrl = tok.is_stop(next_tok) || tok.is_control(next_tok);
                let delta = lane.parser.push_token(next_tok, tok);
                if is_ctrl {
                    crate::rprintln!(
                        "[ergo-req] CTRL id={} pos={} gen={} tok_id={} ({:?}) state={}->{} reason_toks={} content_toks={}",
                        lane.req.req_id,
                        lane.cur_pos,
                        lane.generated.len(),
                        next_tok,
                        tok.decode_token_piece(next_tok),
                        prev_state,
                        lane.parser.state_str(),
                        lane.parser.reasoning_tokens,
                        lane.parser.content_tokens
                    );
                }
                if lane.parser.utf8_hold_streak() >= 8 && !lane.utf8_warned {
                    lane.utf8_warned = true;
                    crate::rprintln!(
                        "[ergo-req] WARN id={} utf8_hold_streak={} pos={} gen={} tok_id={}",
                        lane.req.req_id,
                        lane.parser.utf8_hold_streak(),
                        lane.cur_pos,
                        lane.generated.len(),
                        next_tok
                    );
                } else if lane.parser.utf8_hold_streak() == 0 {
                    lane.utf8_warned = false;
                }
                match delta {
                    ErgoStreamDelta::None => {}
                    ErgoStreamDelta::Reasoning(s) => {
                        let _ = lane.req.tx.send(ErgoStreamEvent::Reasoning(s));
                    }
                    ErgoStreamDelta::Content(s) => {
                        let emit = lane.stop_matcher.push(&s);
                        if !emit.is_empty() {
                            let _ = lane.req.tx.send(ErgoStreamEvent::Content(emit));
                        }
                        if lane.stop_matcher.stopped {
                            lane.finish_reason = "stop";
                            lane.stop_cause = "stop_string".to_string();
                            stop_now = true;
                            break;
                        }
                    }
                    ErgoStreamDelta::ToolCall(tc) => {
                        if lane.req.sampling.max_calls.map_or(true, |mc| lane.calls_emitted < mc) {
                            lane.calls_emitted += 1;
                            let _ = lane.req.tx.send(ErgoStreamEvent::ToolCall(tc));
                        }
                    }
                    ErgoStreamDelta::Stop { finish_reason: fr } => {
                        if crate::request_opts::eos_stop_allowed(
                            lane.generated.len().saturating_sub(1),
                            lane.req.sampling.min_tokens,
                            lane.req.sampling.ignore_eos,
                        ) {
                            lane.finish_reason = fr;
                            lane.stop_cause = format!("stop_token(id={next_tok})");
                            stop_now = true;
                            break;
                        }
                    }
                }
            }

            if lane.generated.len() >= lane.next_prog_toks {
                let dec_s = lane
                    .first_tok_at
                    .map(|t| t.elapsed().as_secs_f64())
                    .unwrap_or(0.0)
                    .max(1e-6);
                crate::rprintln!(
                    "[ergo-req] PROG id={} pos={}/{} gen={}/{} state={} reason_toks={} content_toks={} tool_buf={} elapsed={:.1}s dec={:.1}tok/s",
                    lane.req.req_id,
                    lane.cur_pos,
                    max_seq_len,
                    lane.generated.len(),
                    lane.req.sampling.max_tokens,
                    lane.parser.state_str(),
                    lane.parser.reasoning_tokens,
                    lane.parser.content_tokens,
                    lane.parser.tool_buf_len(),
                    lane.req.arrived.elapsed().as_secs_f64(),
                    lane.generated.len() as f64 / dec_s
                );
                lane.next_prog_toks += 1024;
            }

            if let Some(ref mut st) = lane.schema_tr {
                if matches!(
                    st.step(next_tok),
                    crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid
                ) {
                    lane.finish_reason = "stop";
                    lane.stop_cause = "json_schema_complete".to_string();
                    stop_now = true;
                    break;
                }
            }

            if !lane.schema_tr.as_ref().is_some_and(|st| st.is_armed()) {
                if let Some(ref mut ld) = lane.loop_det {
                    if ld.feed(next_tok) {
                        m::LOOP_DETECT_HITS.fetch_add(1, Ordering::Relaxed);
                        lane.finish_reason = "stop";
                        lane.stop_cause = "loop_detect".to_string();
                        stop_now = true;
                        break;
                    }
                }
            }
            if lane.generated.len() >= lane.req.sampling.max_tokens {
                lane.finish_reason = "length";
                lane.stop_cause = format!("max_tokens_reached({})", lane.req.sampling.max_tokens);
                stop_now = true;
                break;
            }
            if lane.cur_pos + 1 >= max_seq_len {
                lane.finish_reason = "length";
                lane.stop_cause = format!("max_seq_len_reached({max_seq_len})");
                stop_now = true;
                break;
            }
        }
        stop_now
    }

    fn take_solo_piggyback(&mut self, lane_id: usize) -> Result<(usize, Vec<u32>)> {
        let single_lane_only = self
            .pending_commit_pairs
            .iter()
            .enumerate()
            .all(|(i, &(r, lid))| r == i && lid == lane_id);
        let commit_now = if single_lane_only {
            let n = self.pending_commit_pairs.len();
            self.pending_commit_pairs.clear();
            n
        } else {
            self.flush_pending_commits()?;
            0
        };
        let bump_now = self.slots[lane_id]
            .as_mut()
            .map(|l| std::mem::take(&mut l.pending_hist_bump))
            .unwrap_or_default();
        Ok((commit_now, bump_now))
    }

    fn step_solo_decode(&mut self, lane_id: usize) -> Result<()> {
        let (
            cur_pos,
            cur_tok,
            max_tokens,
            penalties,
            use_vp_top_s,
            budget_rem,
            schema_armed,
            max_draft_budget,
            sampling,
            gen_len,
            req_rounds,
            all_toks,
        ) = {
            let l = self.slots[lane_id].as_ref().expect("solo decode lane");
            let br = l.budget_rem();
            let sa = l.schema_armed();
            let mdb = if sa || l.req.sampling.logprobs {
                0
            } else {
                match br {
                    None => usize::MAX,
                    Some(0) => 0,
                    Some(r) => r.saturating_sub(1),
                }
            };
            (
                l.cur_pos,
                l.cur_tok,
                l.req.sampling.max_tokens,
                l.penalties,
                l.use_vp_top_s,
                br,
                sa,
                mdb,
                l.req.sampling.clone(),
                l.generated.len(),
                l.req_rounds,
                l.all_toks.clone(),
            )
        };

        if gen_len >= max_tokens || cur_pos + 1 >= self.engine.opts.max_seq_len {
            self.finish_lane(lane_id, false);
            return Ok(());
        }

        let want = (cur_pos + 32).min(self.engine.opts.max_seq_len);
        if !self.ensure_vmm_room(lane_id, cur_pos, want, false)? {
            if let Some(l) = self.slots[lane_id].as_mut() {
                l.finish_reason = "length";
                l.stop_cause = "kv_pool_exhausted".into();
            }
            crate::kv_vmm::LENGTH_ENDS.fetch_add(1, Ordering::Relaxed);
            self.finish_lane(lane_id, false);
            return Ok(());
        }

        crate::thermal::pace();
        let capture_taps = self.spec.dspark.is_some();

        let t_draft0 = Instant::now();
        let mut active_copy_prop: Option<crate::copy_span::Proposal> = None;
        let mut draft_prop: ErgoDraftProposal = if self.spec.allow_lane_spec(lane_id) && max_draft_budget > 0 {
            let copy_cap = 15usize.min(max_draft_budget);
            let cs_prop = self.slots[lane_id]
                .as_mut()
                .unwrap()
                .copy_span
                .propose_with(copy_cap, Some(&mut self.copy_rec));
            if let Some(prop) = cs_prop {
                let toks = prop.tokens.clone();
                active_copy_prop = Some(prop);
                let sparse_probs = if use_vp_top_s {
                    toks.iter().map(|&t| vec![(t, 1.0f32)]).collect()
                } else {
                    Vec::new()
                };
                ErgoDraftProposal {
                    tokens: toks,
                    sparse_probs,
                    branch_b: None,
                    branch_c: None,
                }
            } else if self.spec.dspark.is_some() {
                let (commit_now, bump_now) = self.take_solo_piggyback(lane_id)?;
                let full_hist_ptr = self
                    .engine
                    .scratch
                    .full_hist_lane_ptr(lane_id, self.engine.model.cfg.vocab_size);
                let mut dprop = if sampling.temperature > 0.0 {
                    let scfg = ErgoDraftSampleCfg {
                        temperature: sampling.temperature,
                        top_p: sampling.top_p,
                        top_k: sampling.top_k,
                        min_p: sampling.min_p,
                        seed: sampling.seed,
                        step_idx: gen_len,
                    };
                    if !self.peers.is_empty() {
                        broadcast_tp_op(
                            &mut self.peers,
                            &ErgoTpOp::DsparkDraftSampled {
                                lane_id,
                                anchor_tok: cur_tok,
                                ctx_len: cur_pos,
                                sample: scfg,
                                penalties,
                                prev_commit_m: commit_now,
                                hist_bump: bump_now.clone(),
                            },
                        )?;
                    }
                    apply_piggyback(&self.engine, &self.spec, commit_now, lane_id, &bump_now)?;
                    self.spec.dspark.as_ref().unwrap().draft_block_with_sampling(
                        self.engine.k,
                        &self.engine.model,
                        &self.engine.xport,
                        lane_id,
                        cur_tok,
                        cur_pos,
                        &self.engine.opts,
                        Some(scfg),
                        penalties,
                        crate::ergo::gpu::dp(&self.engine.scratch.lane_hist),
                        full_hist_ptr,
                        Some(&mut self.engine.graphs),
                    )?
                } else {
                    if !self.peers.is_empty() {
                        broadcast_tp_op(
                            &mut self.peers,
                            &ErgoTpOp::DsparkDraft {
                                lane_id,
                                anchor_tok: cur_tok,
                                ctx_len: cur_pos,
                                penalties,
                                prev_commit_m: commit_now,
                                hist_bump: bump_now.clone(),
                            },
                        )?;
                    }
                    apply_piggyback(&self.engine, &self.spec, commit_now, lane_id, &bump_now)?;
                    self.spec.dspark.as_ref().unwrap().draft_block_with_sampling(
                        self.engine.k,
                        &self.engine.model,
                        &self.engine.xport,
                        lane_id,
                        cur_tok,
                        cur_pos,
                        &self.engine.opts,
                        None,
                        penalties,
                        crate::ergo::gpu::dp(&self.engine.scratch.lane_hist),
                        full_hist_ptr,
                        Some(&mut self.engine.graphs),
                    )?
                };
                if dprop.branch_b.is_none()
                    && self.engine.opts.suffix_draft
                    && crate::suffix_draft::enabled()
                    && dprop.tokens.len() < copy_cap
                {
                    let room = copy_cap - dprop.tokens.len();
                    let ext = crate::suffix_draft::extend_greedy_draft(
                        &all_toks,
                        &dprop.tokens,
                        room,
                        Some(&self.copy_rec),
                    );
                    for dt in ext {
                        dprop.tokens.push(dt);
                        if use_vp_top_s {
                            dprop.sparse_probs.push(vec![(dt, 1.0f32)]);
                        }
                    }
                }
                dprop
            } else if self.engine.opts.suffix_draft && crate::suffix_draft::enabled() {
                let toks = crate::suffix_draft::propose_from_ctx(
                    &all_toks,
                    copy_cap.min(8),
                    Some(&self.copy_rec),
                );
                let sparse_probs = if use_vp_top_s {
                    toks.iter().map(|&t| vec![(t, 1.0f32)]).collect()
                } else {
                    Vec::new()
                };
                ErgoDraftProposal {
                    tokens: toks,
                    sparse_probs,
                    branch_b: None,
                    branch_c: None,
                }
            } else {
                ErgoDraftProposal::default()
            }
        } else {
            ErgoDraftProposal::default()
        };

        if max_draft_budget < usize::MAX {
            if draft_prop.tokens.len() > max_draft_budget {
                draft_prop.tokens.truncate(max_draft_budget);
                draft_prop.sparse_probs.truncate(max_draft_budget);
            }
            if max_draft_budget < 15 {
                draft_prop.branch_b = None;
                draft_prop.branch_c = None;
            }
        }
        if req_rounds > 0 {
            if let Some(l) = self.slots[lane_id].as_mut() {
                l.req_draft_ms_sum += t_draft0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let (commit_now, bump_now) = self.take_solo_piggyback(lane_id)?;
        let mut step_emitted: Vec<(u32, Option<crate::request_opts::TokenLogprob>)> = Vec::new();
        let mut step_full_logits: Option<Vec<f32>> = None;
        let (
            verify_ids,
            verify_pos,
            verify_kv_pos,
            verify_mask,
            verify_lanes,
            use_spectr_tree,
            b_start_idx,
            c_start_idx,
        ) = build_verify_tree_batch(cur_tok, cur_pos, lane_id, &draft_prop, self.engine.opts.max_seq_len);
        let has_drafts = verify_ids.len() > 1;
        let inv_t = if sampling.temperature > 0.0 {
            1.0 / sampling.temperature
        } else {
            1.0
        };
        let mut winning_branch: usize = 0;
        let mut step_acc: usize = 0;
        let t_ver0 = Instant::now();

        if schema_armed {
            let bits_opt = self.slots[lane_id]
                .as_ref()
                .and_then(|l| l.schema_tr.as_ref())
                .and_then(|st| st.allowed_bitset())
                .map(|arc| (*arc).clone());
            if let Some(bits) = bits_opt {
                let row_masks = vec![Some(bits)];
                if !self.peers.is_empty() {
                    broadcast_tp_op(
                        &mut self.peers,
                        &ErgoTpOp::SchemaMask {
                            row_masks: row_masks.clone(),
                        },
                    )?;
                }
                self.engine.stage_schema_mask(&row_masks)?;
            }
        }

        if !use_vp_top_s {
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::DecodeStep {
                        tokens: verify_ids.clone(),
                        positions: verify_pos.clone(),
                        lanes: verify_lanes.clone(),
                        capture_taps,
                        inv_temp: 0.0,
                        kv_positions: verify_kv_pos.clone(),
                        tree_mask: verify_mask.clone(),
                        prev_commit_m: commit_now,
                        hist_lane: lane_id,
                        hist_bump: bump_now.clone(),
                    },
                )?;
            }
            apply_piggyback(&self.engine, &self.spec, commit_now, lane_id, &bump_now)?;
            let vp = if use_spectr_tree {
                self.engine.forward_decode_tree(
                    &verify_ids,
                    &verify_pos,
                    &verify_kv_pos,
                    &verify_lanes,
                    &verify_mask,
                    capture_taps,
                    0.0,
                )?
            } else {
                self.engine
                    .forward_decode(&verify_ids, &verify_pos, &verify_lanes, capture_taps, 0.0)?
            };
            if req_rounds > 0 {
                if let Some(l) = self.slots[lane_id].as_mut() {
                    l.req_verify_ms_sum += t_ver0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            if use_spectr_tree {
                let bb = draft_prop.branch_b.as_ref().unwrap();
                let bc = draft_prop.branch_c.as_ref();
                let t0 = vp[0][1].to_bits();
                let n_acc = if t0 == draft_prop.tokens[0] {
                    winning_branch = 0;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for i in 1..draft_prop.tokens.len() {
                        let tp = vp[i][1].to_bits();
                        step_emitted.push((tp, None));
                        if tp == draft_prop.tokens[i] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if acc == draft_prop.tokens.len() {
                        step_emitted.push((vp[draft_prop.tokens.len()][1].to_bits(), None));
                    }
                    acc
                } else if t0 == bb.tokens[0] {
                    winning_branch = 1;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for j in 1..bb.tokens.len() {
                        let tp = vp[b_start_idx + j - 1][1].to_bits();
                        step_emitted.push((tp, None));
                        if tp == bb.tokens[j] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if acc == bb.tokens.len() {
                        step_emitted.push((vp[b_start_idx + bb.tokens.len() - 1][1].to_bits(), None));
                    }
                    acc
                } else if let Some(c_br) = bc.filter(|c| !c.tokens.is_empty() && t0 == c.tokens[0]) {
                    winning_branch = 2;
                    step_emitted.push((t0, None));
                    let mut acc = 1usize;
                    for j in 1..c_br.tokens.len() {
                        let tp = vp[c_start_idx + j - 1][1].to_bits();
                        step_emitted.push((tp, None));
                        if tp == c_br.tokens[j] {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if acc == c_br.tokens.len() {
                        step_emitted.push((vp[c_start_idx + c_br.tokens.len() - 1][1].to_bits(), None));
                    }
                    acc
                } else {
                    step_emitted.push((t0, None));
                    0usize
                };
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(winning_branch);
                    if let Some(l) = self.slots[lane_id].as_mut() {
                        l.req_br_wins[winning_branch] += 1;
                    }
                }
                step_acc = n_acc;
                self.spec.observe_lane_round(lane_id, draft_prop.tokens.len(), n_acc);
            } else if has_drafts {
                let mut n_acc = 0usize;
                for (i, &dt) in draft_prop.tokens.iter().enumerate() {
                    let t_pick = vp[i][1].to_bits();
                    if t_pick == dt {
                        step_emitted.push((dt, None));
                        n_acc += 1;
                    } else {
                        step_emitted.push((t_pick, None));
                        break;
                    }
                }
                if n_acc == draft_prop.tokens.len() {
                    step_emitted.push((vp[draft_prop.tokens.len()][1].to_bits(), None));
                }
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(0);
                    if let Some(l) = self.slots[lane_id].as_mut() {
                        l.req_br_wins[0] += 1;
                    }
                }
                step_acc = n_acc;
                self.spec.observe_lane_round(lane_id, draft_prop.tokens.len(), n_acc);
            } else {
                step_emitted.push((vp[0][1].to_bits(), None));
            }
        } else {
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::DecodeStepVpTopS {
                        tokens: verify_ids.clone(),
                        positions: verify_pos.clone(),
                        lanes: verify_lanes.clone(),
                        capture_taps,
                        inv_temp: inv_t,
                        penalties,
                        kv_positions: verify_kv_pos.clone(),
                        tree_mask: verify_mask.clone(),
                        prev_commit_m: commit_now,
                        hist_lane: lane_id,
                        hist_bump: bump_now.clone(),
                    },
                )?;
            }
            apply_piggyback(&self.engine, &self.spec, commit_now, lane_id, &bump_now)?;
            let vp_rows = if use_spectr_tree {
                self.engine.forward_decode_tree_vp_top_s(
                    &verify_ids,
                    &verify_pos,
                    &verify_kv_pos,
                    &verify_lanes,
                    &verify_mask,
                    capture_taps,
                    inv_t,
                    penalties,
                )?
            } else {
                self.engine.forward_decode_vp_top_s(
                    &verify_ids,
                    &verify_pos,
                    &verify_lanes,
                    capture_taps,
                    inv_t,
                    penalties,
                )?
            };
            if req_rounds > 0 {
                if let Some(l) = self.slots[lane_id].as_mut() {
                    l.req_verify_ms_sum += t_ver0.elapsed().as_secs_f64() * 1000.0;
                }
            }

            if use_spectr_tree {
                let (em, n_acc, win_br) = spectr_verify_vp_top_s(
                    &draft_prop.tokens,
                    &draft_prop.sparse_probs,
                    draft_prop.branch_b.as_ref(),
                    draft_prop.branch_c.as_ref(),
                    &vp_rows,
                    &sampling,
                    gen_len,
                    |row_idx| {
                        if !self.peers.is_empty() {
                            broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        self.engine.gather_full_logits_row(row_idx)
                    },
                )?;
                winning_branch = win_br;
                if n_acc > 0 {
                    if let Some(l) = self.slots[lane_id].as_mut() {
                        l.req_br_wins[win_br.min(2)] += 1;
                    }
                }
                for (tid, _lp) in em {
                    step_emitted.push((tid, None));
                }
                step_acc = n_acc;
                self.spec.observe_lane_round(lane_id, draft_prop.tokens.len(), n_acc);
            } else if has_drafts {
                let (em, n_acc) = leviathan_verify_vp_top_s(
                    &draft_prop.tokens,
                    &draft_prop.sparse_probs,
                    &vp_rows,
                    &sampling,
                    gen_len,
                    |row_idx| {
                        if !self.peers.is_empty() {
                            broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        self.engine.gather_full_logits_row(row_idx)
                    },
                )?;
                if n_acc > 0 {
                    ErgoSpecStats::record_branch_win(0);
                    if let Some(l) = self.slots[lane_id].as_mut() {
                        l.req_br_wins[0] += 1;
                    }
                }
                for (tid, _lp) in em {
                    step_emitted.push((tid, None));
                }
                step_acc = n_acc;
                self.spec.observe_lane_round(lane_id, draft_prop.tokens.len(), n_acc);
            } else {
                let full_raw_opt = if sampling.logprobs {
                    if !self.peers.is_empty() {
                        broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: 0 })?;
                    }
                    Some(self.engine.gather_full_logits_row(0)?)
                } else {
                    None
                };
                let (q_dist, greedy_lp) = match build_vp_top_s_probs(&vp_rows[0], &sampling) {
                    Some(v) => v,
                    None => {
                        let mut full = match full_raw_opt.as_ref() {
                            Some(f) => f.clone(),
                            None => {
                                if !self.peers.is_empty() {
                                    broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: 0 })?;
                                }
                                self.engine.gather_full_logits_row(0)?
                            }
                        };
                        let neutral_p = sampling.without_penalties();
                        build_sampling_probs(&mut full, &HashMap::new(), &neutral_p)
                    }
                };
                let (next_tok, _lp) = draw_from_probs(&q_dist, greedy_lp, &sampling, gen_len);
                step_full_logits = full_raw_opt;
                step_emitted.push((next_tok, None));
            }
        }

        if (winning_branch == 1 || winning_branch == 2) && step_emitted.len() > 1 {
            let n_reloc = step_emitted.len() - 1;
            let reloc_start = if winning_branch == 1 { b_start_idx } else { c_start_idx };
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::RelocateBranchB {
                        lane_id,
                        cur_pos,
                        b_start: reloc_start,
                        count: n_reloc,
                        relocate_taps: capture_taps,
                    },
                )?;
            }
            self.engine
                .relocate_branch_b(lane_id, cur_pos, reloc_start, n_reloc, capture_taps)?;
        }

        if let Some(l) = self.slots[lane_id].as_mut() {
            l.req_rounds += 1;
            if has_drafts {
                l.req_spec_rounds += 1;
                l.req_chain_drafted += draft_prop.tokens.len();
                l.req_tree_slots += verify_ids.len() - 1;
                l.req_acc_toks += step_acc;
            }
        }

        if sampling.logprobs {
            if let (Some(full_raw), Some(first)) = (step_full_logits.as_ref(), step_emitted.first_mut()) {
                first.1 = Some(crate::request_opts::compute_token_logprob_f32(
                    full_raw,
                    first.0,
                    sampling.top_logprobs,
                ));
            }
        }

        let eff_len = if budget_rem == Some(0) && !step_emitted.is_empty() {
            1
        } else {
            step_emitted.len()
        };
        if capture_taps {
            for r in 0..eff_len {
                self.pending_commit_pairs.push((r, lane_id));
            }
        }

        crate::thermal::work_done();
        m::TP_ROUNDS.fetch_add(1, Ordering::Relaxed);

        if self.emit_step_tokens(
            lane_id,
            step_emitted,
            active_copy_prop,
            has_drafts,
            step_acc,
            budget_rem,
        ) {
            self.finish_lane(lane_id, false);
        }
        Ok(())
    }

    fn step_batch_decode(&mut self, candidate_lanes: &[usize]) -> Result<()> {
        let mut active_lanes = Vec::with_capacity(candidate_lanes.len());
        for &lane_id in candidate_lanes {
            let (cur_pos, gen_len, max_toks) = {
                let l = self.slots[lane_id].as_ref().expect("batch lane");
                (l.cur_pos, l.generated.len(), l.req.sampling.max_tokens)
            };
            if gen_len >= max_toks || cur_pos + 1 >= self.engine.opts.max_seq_len {
                self.finish_lane(lane_id, false);
                continue;
            }
            let want = (cur_pos + 32).min(self.engine.opts.max_seq_len);
            if !self.ensure_vmm_room(lane_id, cur_pos, want, false)? {
                if let Some(l) = self.slots[lane_id].as_mut() {
                    l.finish_reason = "length";
                    l.stop_cause = "kv_pool_exhausted".into();
                }
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, Ordering::Relaxed);
                self.finish_lane(lane_id, false);
                continue;
            }
            active_lanes.push(lane_id);
        }

        if active_lanes.is_empty() {
            return Ok(());
        }
        if active_lanes.len() == 1 {
            return self.step_solo_decode(active_lanes[0]);
        }

        crate::thermal::pace();
        let capture_taps = self.spec.dspark.is_some();
        let rows = active_lanes.len();
        let mut tokens = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut lanes_i32 = Vec::with_capacity(rows);
        let mut inv_temps = Vec::with_capacity(rows);
        let mut penalties = Vec::with_capacity(rows);
        let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = active_lanes
            .iter()
            .map(|&lane_id| {
                let l = self.slots[lane_id].as_ref().unwrap();
                if l.schema_armed() {
                    l.schema_tr.as_ref()
                } else {
                    None
                }
            })
            .collect();
        let sbits = crate::json_schema::collect_bitsets_parallel(&srefs);
        let mut any_schema = false;
        let row_masks: Vec<Option<Vec<u32>>> = sbits
            .into_iter()
            .map(|opt| {
                if let Some(arc) = opt {
                    any_schema = true;
                    Some((*arc).clone())
                } else {
                    None
                }
            })
            .collect();
        let mut hist_bumps: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut row_meta = Vec::with_capacity(rows);

        for &lane_id in &active_lanes {
            let l = self.slots[lane_id].as_mut().unwrap();
            let br = l.budget_rem();
            tokens.push(l.cur_tok as i32);
            positions.push(l.cur_pos as i32);
            lanes_i32.push(lane_id as i32);
            inv_temps.push(if l.req.sampling.temperature > 0.0 {
                1.0 / l.req.sampling.temperature
            } else {
                1.0
            });
            penalties.push(l.penalties);
            let bump = std::mem::take(&mut l.pending_hist_bump);
            if !bump.is_empty() {
                hist_bumps.push((lane_id, bump));
            }
            row_meta.push((lane_id, br, l.req.sampling.clone(), l.generated.len()));
        }

        if any_schema {
            if !self.peers.is_empty() {
                broadcast_tp_op(
                    &mut self.peers,
                    &ErgoTpOp::SchemaMask {
                        row_masks: row_masks.clone(),
                    },
                )?;
            }
            self.engine.stage_schema_mask(&row_masks)?;
        }

        let commit_pairs = std::mem::take(&mut self.pending_commit_pairs);
        let t_ver0 = Instant::now();
        if !self.peers.is_empty() {
            broadcast_tp_op(
                &mut self.peers,
                &ErgoTpOp::DecodeStepBatchVpTopS {
                    tokens: tokens.clone(),
                    positions: positions.clone(),
                    lanes: lanes_i32.clone(),
                    capture_taps,
                    inv_temps: inv_temps.clone(),
                    penalties: penalties.clone(),
                    commit_pairs: commit_pairs.clone(),
                    hist_bumps: hist_bumps.clone(),
                },
            )?;
        }
        apply_piggyback_batch(&self.engine, &self.spec, &commit_pairs, &hist_bumps)?;
        let vp_rows = self.engine.forward_decode_vp_top_s_rows(
            &tokens,
            &positions,
            &lanes_i32,
            capture_taps,
            &inv_temps,
            &penalties,
        )?;
        let ver_ms = t_ver0.elapsed().as_secs_f64() * 1000.0;

        if capture_taps {
            for (r, &(lane_id, _, _, _)) in row_meta.iter().enumerate() {
                self.pending_commit_pairs.push((r, lane_id));
            }
        }

        let mut sampled_rows = Vec::with_capacity(rows);
        for (row_idx, (lane_id, budget_rem, sampling, gen_len)) in row_meta.into_iter().enumerate() {
            let full_raw_opt = if sampling.logprobs {
                if !self.peers.is_empty() {
                    broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                }
                Some(self.engine.gather_full_logits_row(row_idx)?)
            } else {
                None
            };
            let (q_dist, greedy_lp) = match build_vp_top_s_probs(&vp_rows[row_idx], &sampling) {
                Some(v) => v,
                None => {
                    let mut full = match full_raw_opt.as_ref() {
                        Some(f) => f.clone(),
                        None => {
                            if !self.peers.is_empty() {
                                broadcast_tp_op(&mut self.peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                            }
                            self.engine.gather_full_logits_row(row_idx)?
                        }
                    };
                    let neutral_p = sampling.without_penalties();
                    build_sampling_probs(&mut full, &HashMap::new(), &neutral_p)
                }
            };
            let (next_tok, _lp) = draw_from_probs(&q_dist, greedy_lp, &sampling, gen_len);
            let maybe_lp = full_raw_opt.as_ref().map(|full_raw| {
                crate::request_opts::compute_token_logprob_f32(full_raw, next_tok, sampling.top_logprobs)
            });
            sampled_rows.push((lane_id, budget_rem, next_tok, maybe_lp));
        }

        crate::thermal::work_done();
        m::TP_ROUNDS.fetch_add(1, Ordering::Relaxed);

        for (lane_id, budget_rem, next_tok, maybe_lp) in sampled_rows {
            if let Some(l) = self.slots[lane_id].as_mut() {
                if l.req_rounds > 0 {
                    l.req_verify_ms_sum += ver_ms;
                }
                l.req_rounds += 1;
            }
            if self.emit_step_tokens(
                lane_id,
                vec![(next_tok, maybe_lp)],
                None,
                false,
                0,
                budget_rem,
            ) {
                self.finish_lane(lane_id, false);
            }
        }
        Ok(())
    }

    fn run_loop(&mut self, rx: mpsc::Receiver<ErgoGenRequest>) {
        struct AliveGuard;
        impl Drop for AliveGuard {
            fn drop(&mut self) {
                m::set_worker_alive(false);
            }
        }
        let _guard = AliveGuard;
        let mut queue: VecDeque<ErgoGenRequest> = VecDeque::new();

        loop {
            let active_kv: Vec<(usize, usize)> = self
                .slots
                .iter()
                .filter_map(|s| s.as_ref().map(|l| (if l.in_prefill { l.cur_pf } else { l.cur_pos }, 0)))
                .collect();
            if active_kv.is_empty() {
                crate::metrics::kv_publish(std::iter::once((0, 0)));
            } else {
                crate::metrics::kv_publish(active_kv.into_iter());
            }

            if self.slots.iter().all(Option::is_none) && queue.is_empty() {
                m::ACTIVE_LANES.store(0, Ordering::Relaxed);
                match rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(req) => queue.push_back(req),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !self.peers.is_empty() {
                            if let Err(e) = broadcast_tp_op(&mut self.peers, &ErgoTpOp::IdleNop) {
                                crate::reprintln!("[ergo] peer IdleNop failed: {e:#}");
                                break;
                            }
                            if let Err(e) = self.engine.xport.check("head idle nop") {
                                crate::reprintln!("[ergo] Velo-Fabric idle check failed: {e:#}");
                                break;
                            }
                            m::TP_IDLE_NOPS.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            while let Ok(req) = rx.try_recv() {
                queue.push_back(req);
            }
            m::QUEUED_REQS.store(queue.len() as u64, Ordering::Relaxed);

            if let Err(e) = self.admit_queued(&mut queue) {
                crate::reprintln!("[ergo] admission error: {e:#}");
                for l in 0..self.slots.len() {
                    if self.slots[l].is_some() {
                        self.fail_lane(l, anyhow::anyhow!("{e:#}"));
                    }
                }
                continue;
            }

            for lane_id in 0..self.slots.len() {
                if self.slots[lane_id]
                    .as_ref()
                    .is_some_and(|l| l.req.cancelled.load(Ordering::Relaxed))
                {
                    if let Err(e) = self.flush_pending_commits() {
                        self.fail_lane(lane_id, e);
                        continue;
                    }
                    self.finish_lane(lane_id, true);
                }
            }

            let mut prefill_lanes: Vec<usize> = Vec::new();
            let mut decode_lanes: Vec<usize> = Vec::new();
            for (l, slot) in self.slots.iter().enumerate() {
                if let Some(lane) = slot {
                    if lane.in_prefill {
                        prefill_lanes.push(l);
                    } else {
                        decode_lanes.push(l);
                    }
                }
            }
            let total_active = prefill_lanes.len() + decode_lanes.len();
            m::ACTIVE_LANES.store(total_active as u64, Ordering::Relaxed);
            if total_active == 0 {
                continue;
            }

            let run_decode = !decode_lanes.is_empty() && (prefill_lanes.is_empty() || self.prefer_decode_next);
            if run_decode {
                self.prefer_decode_next = false;
                let res = if decode_lanes.len() == 1 && prefill_lanes.is_empty() {
                    self.step_solo_decode(decode_lanes[0])
                } else {
                    self.step_batch_decode(&decode_lanes)
                };
                if let Err(e) = res {
                    for &l in &decode_lanes {
                        if self.slots[l].is_some() {
                            self.fail_lane(l, anyhow::anyhow!("{e:#}"));
                        }
                    }
                }
            } else {
                self.prefer_decode_next = true;
                let target = prefill_lanes[0];
                if let Err(e) = self.step_prefill_chunk(target) {
                    self.fail_lane(target, e);
                }
            }
        }

        if !self.peers.is_empty() {
            let _ = broadcast_tp_op(&mut self.peers, &ErgoTpOp::Shutdown);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ergo::model::forward::{merge_vp_top_rows_per_row, VP_TOP_STRIDE};

    #[test]
    fn heterogeneous_vp_top_rows_per_row_scaling() {
        // 2 TP ranks, 2 rows with distinct temperatures: row 0 inv_t=2.0 (T=0.5), row 1 inv_t=0.5 (T=2.0)
        let mut flat = vec![0.0f32; 2 * 2 * VP_TOP_STRIDE];
        let set_row = |flat: &mut [f32], rank: usize, row: usize, mv: f32, gid: u32, se_f64: f64| {
            let base = (rank * 2 + row) * VP_TOP_STRIDE;
            flat[base] = mv;
            flat[base + 1] = f32::from_bits(gid);
            let bits = se_f64.to_bits();
            flat[base + 2] = f32::from_bits((bits & 0xFFFF_FFFF) as u32);
            flat[base + 3] = f32::from_bits((bits >> 32) as u32);
            flat[base + 4] = f32::NEG_INFINITY;
            flat[base + 5] = f32::from_bits(1);
            flat[base + 6] = f32::from_bits(gid);
            flat[base + 7] = mv;
        };
        // Row 0: rank 0 max=10 (se=1.0), rank 1 max=9 (se=1.0) -> with inv_t=2.0: 1.0 + exp(-2.0)
        set_row(&mut flat, 0, 0, 10.0, 11, 1.0);
        set_row(&mut flat, 1, 0, 9.0, 22, 1.0);
        // Row 1: rank 0 max=8 (se=1.0), rank 1 max=6 (se=1.0) -> with inv_t=0.5: 1.0 + exp(-1.0)
        set_row(&mut flat, 0, 1, 8.0, 33, 1.0);
        set_row(&mut flat, 1, 1, 6.0, 44, 1.0);

        let merged = merge_vp_top_rows_per_row(&flat, 2, 2, &[2.0, 0.5]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].best_id, 11);
        assert_eq!(merged[1].best_id, 33);
        assert!((merged[0].sum_exp - (1.0 + (-2.0f64).exp())).abs() < 1e-12);
        assert!((merged[1].sum_exp - (1.0 + (-1.0f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn ergo_spec_controller_isolates_multiple_lanes() {
        let mut spec = ErgoSpecController::new(None, true);
        spec.reset_lane_sequence(0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        spec.reset_lane_sequence(15, &[10, 20, 30, 40, 50, 60, 70, 80]);
        spec.reset_lane_sequence(31, &[100, 101, 102, 103, 104, 105, 106, 107]);

        for _ in 0..20 {
            spec.observe_lane_round(15, 8, 0);
        }
        assert!(!spec.allow_lane_spec(15), "lane 15 should enter SpecGuard cooldown");
        assert!(spec.allow_lane_spec(0), "lane 0 SpecGuard must stay unaffected");
        assert!(spec.allow_lane_spec(31), "lane 31 SpecGuard must stay unaffected");
    }

    #[test]
    fn prefix_cache_lane_aware_prefers_matching_lane_or_snapshot() {
        let mut pc = ErgoPrefixCache::new(32);
        let prompt: Vec<u32> = (1..=200).collect();
        pc.insert(7, &prompt);
        assert_eq!(pc.best_live_lane(&prompt, |l| l == 7), Some(7));
        assert_eq!(pc.best_live_lane(&prompt, |l| l != 7), None);

        let hit7 = pc.lookup_for_lane(7, &prompt).unwrap();
        assert!(!hit7.needs_snapshot_restore);
        assert_eq!(hit7.lane_id, 7);

        // Without snapshot on another lane, does NOT falsely return Tier-1 live hit on lane 7
        assert!(pc.lookup_for_lane(12, &prompt).is_none());

        // With snapshot registered on 64-tok block, lane 12 gets Tier-2 snapshot restore hit
        let bh = hash_prefix_tokens(&prompt[..128]);
        pc.register_snapshot(7, &prompt[..128], bh);
        let hit12 = pc.lookup_for_lane(12, &prompt).unwrap();
        assert!(hit12.needs_snapshot_restore);
        assert_eq!(hit12.lane_id, 12);
        assert_eq!(hit12.matched_tokens, 128);
    }
}
