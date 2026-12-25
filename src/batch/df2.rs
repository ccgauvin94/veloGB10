//! DFlash2 lanes: tree step, chain step, sampled and rejection-sampled variants.
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

/// Phase B single-pass conditional beam-search tree runtime configuration (`--df2-ctree*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CTreeMode {
    Off,
    Auto,
    On,
}

fn df2_ctree_cfg() -> (CTreeMode, usize, usize) {
    let mode = match crate::opts::var(crate::opt!("df2-ctree")).as_deref() {
        Ok("off") | Ok("0") | Ok("false") => CTreeMode::Off,
        Ok("on") | Ok("1") | Ok("true") => CTreeMode::On,
        _ => CTreeMode::Auto,
    };
    let nodes_req: usize = crate::opts::var(crate::opt!("df2-ctree-nodes"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let nodes = if nodes_req == 0 {
        0
    } else {
        nodes_req.clamp(4, 32)
    };
    let beam: usize = crate::opts::var(crate::opt!("df2-ctree-beam"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .clamp(1, 8);
    (mode, nodes, beam)
}

/// Per-step DWarp-v1 adaptive verify action (SPMD-identical across all TP ranks).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DwarpAction {
    /// Linear chain verify of width `M` (`1` anchor + `M - 1` drafts).
    Chain(usize),
    /// CUDA-graphed 2-branch Pivot-Tree verify: `[anchor, A1..A_{a_len}, B1..B_{b_len}]`
    /// where `b_len = n - 1 - a_len` (e.g. Tree-6: `n=6, a_len=3`; Tree-8: `n=8, a_len=4`).
    Tree2 { n: usize, a_len: usize },
}

/// Disjoint RNG domains for lossless 2-stage without-replacement Pivot-Tree sampling (`T > 0`).
const RNG_DOM_DF2_TREE_B1: u64 = 0x4446_3254_5245_4231;
const RNG_DOM_DF2_TREE_SELB: u64 = 0x4446_3254_5245_5342;
const RNG_DOM_DF2_TREE_ACCB: u64 = 0x4446_3254_5245_4142;

/// Deterministic SPMD-safe DWarp adaptive verify selector (`--df2-adapt on`, `--df2-tree-adapt on`).
/// Maximizes expected `E[tau(action)] / cost_ms(profile, action, pos)` over:
///   - Chains: `M in {3, 4, 5, 6, 8, 12, 16}` (`B=16`) or `{3, 4, 5, 6, 8}` (`B=8`)
///   - Optional 2-Branch Pivot-Trees (`allow_tree2`): `Tree-6` (`a_len=3, b_len=2`) and `Tree-8` (`a_len=4, b_len=3`)
/// `profile = (fixed_ms, ms_per_exp, attn_8k_ms)` is derived deterministically from `(tp_world,
/// avg_moe_bpw, kv_cache_kind)` so all TP ranks make bit-identical action choices up to 256K ctx.
/// `cal_scale` is the SPMD-identical online calibration multiplier (`a0_real / p0_pred` EMA clamped
/// to `[0.85, 1.03]`), automatically aligning BF16-trained `conf_head` to quantized targets.
pub fn dwarp_pick_action_prof_ex(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
    pass2: bool,
) -> DwarpAction {
    dwarp_pick_action_prof_full(
        conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale, pass2, None, false,
    )
}

/// BudgetSpec (`arXiv:2612.17739`): captured CUDA-graph / MMA-tile verify buckets for DWarp.
pub const DWARP_VERIFY_BUCKETS: &[usize] = &[1, 2, 3, 4, 5, 6, 8, 12, 16];

/// Smallest DWarp CUDA-graph verify bucket `G >= m` (above 16, snaps to 16-row MMA tiles).
#[inline]
pub fn dwarp_ceil_bucket(m: usize) -> usize {
    let m = m.max(1);
    for &b in DWARP_VERIFY_BUCKETS {
        if b >= m {
            return b;
        }
    }
    m.div_ceil(16) * 16
}

/// B-Tier #21 BudgetSpec (`arXiv:2612.17739`): pre-draft concave water-filling planner assigning
/// ragged per-lane draft lengths `L_r in 0..=max_ell` across `p` concurrent lanes (`C=2..=32`)
/// subject to `sum(1 + L_r) <= max_eff_b` and `sum(L_r) <= max_total_m`.
///
/// Low-acceptance lanes (`ema < 0.35`) under tight column budgets get `L_r = 0` (packed sparse skip:
/// 0 MASK columns, 0 LM-head GEMM rows, 0 Markov walk steps), donating their draft columns directly
/// to higher-acceptance peers!
pub fn budgetspec_pre_draft_ragged_l(
    lane_emas: &[f32],
    max_eff_b: usize,
    max_total_m: usize,
    max_ell: usize,
) -> Vec<usize> {
    let p = lane_emas.len();
    let mut ells = vec![0usize; p];
    if p == 0 || max_eff_b <= p || max_total_m == 0 || max_ell == 0 {
        return ells;
    }
    let budget_m = max_total_m.min(max_eff_b - p);
    let tight_budget = budget_m < p * 2;
    let probs: Vec<f32> = lane_emas
        .iter()
        .map(|&ema| {
            let e = ema.clamp(0.0, 12.0);
            if tight_budget && e < 0.35 {
                0.0f32 // sparse skip uncertain lane when column budget is tight
            } else {
                (e / (e + 1.0)).clamp(0.12, 0.92)
            }
        })
        .collect();
    let mut next_marg: Vec<f32> = probs.clone();
    let mut used = 0usize;
    while used < budget_m {
        let mut best_r = None;
        let mut best_val = 0.08f32;
        for r in 0..p {
            if ells[r] < max_ell && next_marg[r] > best_val {
                best_val = next_marg[r];
                best_r = Some(r);
            }
        }
        let Some(r) = best_r else { break; };
        ells[r] += 1;
        next_marg[r] *= probs[r];
        used += 1;
    }
    // Guarantee at least one draft if all lanes were skipped (e.g. cold burst recovery).
    if used == 0 && budget_m > 0 {
        let best_r = (0..p)
            .max_by(|&a, &b| lane_emas[a].total_cmp(&lane_emas[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        ells[best_r] = 1;
    }
    ells
}

/// Exact right-censored geometric E-step for per-lane `BudgetSpec` acceptance EMA (SPMD-identical).
///
/// When a lane accepts ALL `v_drafts` drafts (`nacc == v_drafts`), its true run length is
/// right-censored (`X >= d`), so by the memoryless property of the geometric distribution
/// `E[X | X >= d] = d + E[X]`. Using raw `nacc` instead would pin a temporarily squeezed
/// or newly admitted lane (`v_drafts = 1..2`) near `1.0` even at 100% acceptance, starving
/// it behind earlier waves that warmed up with deeper draft budgets.
#[inline]
pub fn budgetspec_update_lane_ema(old_ema: f32, v_drafts: usize, nacc: usize) -> f32 {
    if v_drafts > 0 {
        let obs = if nacc >= v_drafts {
            (nacc as f32 + old_ema.max(1.5)).min(12.0)
        } else {
            nacc as f32
        };
        (old_ema * 0.70 + obs * 0.30).clamp(0.0, 12.0)
    } else {
        (old_ema + 0.15).min(2.0)
    }
}

/// B-Tier #21 BudgetSpec (`arXiv:2612.17739`): global joint concave water-filling verify allocator
/// across `p` concurrent lanes (`C=2..=32`, lossless at both `T = 0` and `T > 0`).
///
/// Prices every candidate total verify width `M in [p .. min(mv_live, sum(max_m))]` at its REAL
/// executed CUDA-graph bucket `G = dwarp_ceil_bucket(M)`, automatically saturating all free
/// padding columns inside `G(M*)` for the lanes with highest marginal survival probability `S_r[k]`!
#[allow(clippy::too_many_arguments)]
pub fn budgetspec_ragged_verify_alloc(
    conf_probs: &[Option<&[f32]>],
    max_m: &[usize],
    mv_live: usize,
    profile: (f32, f32, f32),
    max_eff_pos: usize,
    cal_scales: &[f32],
    moe_budget_cap: Option<usize>,
    relaxed_accept: bool,
) -> Vec<usize> {
    let p = conf_probs.len();
    debug_assert_eq!(max_m.len(), p);
    let mut base = vec![1usize; p];
    if p == 0 || mv_live <= p {
        return base;
    }
    let cal_hi = if relaxed_accept { 1.35f32 } else { 1.03f32 };
    let cal_0 = cal_scales.first().copied().unwrap_or(1.0).clamp(0.85, cal_hi);
    let cal_at = |j: usize| -> f32 {
        cal_scales.get(j).copied().unwrap_or(cal_0).clamp(0.75, cal_hi)
    };

    // Build exact per-lane concave marginal yield curves `marg[r][k] = prod_{j=0..=k} p_{r,j} * cal_j`.
    let mut margs: Vec<Vec<f32>> = Vec::with_capacity(p);
    let mut total_avail = 0usize;
    for r in 0..p {
        let cap_d = max_m[r].saturating_sub(1);
        total_avail += cap_d;
        let mut v = Vec::with_capacity(cap_d);
        match conf_probs[r] {
            Some(cp) => {
                let mut surv = 1.0f32;
                for j in 0..cap_d {
                    let pj = cp.get(j).copied().unwrap_or(0.0);
                    surv *= (pj * cal_at(j)).clamp(0.0, 1.0);
                    v.push(surv);
                }
            }
            None => {
                // Adapt off: fall back to smooth geometric prior so water-filling stays fair.
                let mut surv = 1.0f32;
                for _ in 0..cap_d {
                    surv *= 0.65;
                    v.push(surv);
                }
            }
        }
        margs.push(v);
    }

    let m_hi = mv_live.min(p + total_avail);
    let (fixed_ms, ms_per_exp, attn_8k_ms) = profile;
    let cost_ms = |m_tot: usize| -> f32 {
        let g = dwarp_ceil_bucket(m_tot);
        let mut e_act = 256.0f32 * (1.0f32 - (248.0f32 / 256.0f32).powi(g as i32));
        if let Some(cap) = moe_budget_cap {
            e_act = e_act.min(cap as f32);
        }
        let col_overhead = if moe_budget_cap.is_some() { 0.35f32 * (g as f32) } else { 0.0f32 };
        let attn = attn_8k_ms * (max_eff_pos as f32 / 8192.0f32).min(32.0f32) * (g as f32 / 8.0f32);
        fixed_ms + e_act * ms_per_exp + col_overhead + attn
    };

    // Concave water-filling trace: `cur_m` grows 1 column at a time by max marginal survival.
    let mut cur = vec![1usize; p];
    let mut e_tau = p as f32;
    let mut best_score = e_tau / cost_ms(p);
    let mut best_alloc = cur.clone();
    let mut cur_m = p;

    while cur_m < m_hi {
        let mut best_r = None;
        let mut best_gain = 0.005f32;
        for r in 0..p {
            let d = cur[r] - 1;
            if d < margs[r].len() {
                let g = margs[r][d];
                if g > best_gain {
                    best_gain = g;
                    best_r = Some(r);
                }
            }
        }
        let Some(r) = best_r else { break; };
        cur[r] += 1;
        cur_m += 1;
        e_tau += best_gain;
        let score = e_tau / cost_ms(cur_m);
        // Flat graph bucket `G(cur_m)`: strictly higher `e_tau` with equal `cost_ms` automatically
        // wins and saturates all free padding columns inside `G(M*)`!
        if score >= best_score {
            best_score = score;
            best_alloc.clone_from(&cur);
        }
    }
    base = best_alloc;
    base
}

pub fn dwarp_pick_action_prof_full(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
    pass2: bool,
    moe_budget_cap: Option<usize>,
    relaxed_accept: bool,
) -> DwarpAction {
    let cals = [cal_scale; 16];
    dwarp_pick_action_prof_budgeted(
        conf_probs,
        block,
        profile,
        pos,
        allow_tree2,
        rem_q,
        max_alt_q,
        &cals,
        pass2,
        moe_budget_cap,
        relaxed_accept,
    )
}

/// BudgetSpec (`arXiv:2612.17739`) DWarp verify selector: prices every candidate width `m` at its
/// real executed CUDA-graph bucket `G = dwarp_ceil_bucket(m)` and applies per-depth calibration
/// `cal_scales[j]` (clamped SPMD-identically) instead of broadcasting slot-0 calibration to all depths.
#[allow(clippy::too_many_arguments)]
pub fn dwarp_pick_action_prof_budgeted(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scales: &[f32],
    pass2: bool,
    moe_budget_cap: Option<usize>,
    relaxed_accept: bool,
) -> DwarpAction {
    let (fixed_ms, ms_per_exp, attn_8k_ms) = profile;
    // On tiered offload with steep per-expert miss cost (`ms_per_exp > 2.5`), allow downshifting
    // to `M=2` (`K=1`) on low-alpha prose over slow NVMe; otherwise candidate set is bit-identical.
    let cands: &[usize] = if ms_per_exp > 2.5 {
        if block >= 16 { &[2, 3, 4, 5, 6, 8, 12, 16] } else { &[2, 3, 4, 5, 6, 8] }
    } else if block >= 16 {
        &[3, 4, 5, 6, 8, 12, 16]
    } else {
        &[3, 4, 5, 6, 8]
    };
    let cal_hi = if relaxed_accept { 1.35f32 } else { 1.03f32 };
    let cal_0 = cal_scales.first().copied().unwrap_or(1.0).clamp(0.85, cal_hi);
    let cal_at = |j: usize| -> f32 {
        cal_scales.get(j).copied().unwrap_or(cal_0).clamp(0.75, cal_hi)
    };
    // Physical 256-expert top-8 MoE active-expert model + true linear KV context scaling up to 256K,
    // priced at the real executed CUDA-graph bucket `G = dwarp_ceil_bucket(m)`:
    //   E_active(G) = 256 * (1 - (248/256)^G)
    // When `--moe-budget` is active, distinct active experts are capped at `moe_budget_cap`,
    // making wider verify blocks (`M=6..8`) dramatically cheaper per token!
    let cost_ms = |m: usize, tree_overhead: f32| -> f32 {
        let g = dwarp_ceil_bucket(m);
        let mut e_act = 256.0f32 * (1.0f32 - (248.0f32 / 256.0f32).powi(g as i32));
        if let Some(cap) = moe_budget_cap {
            e_act = e_act.min(cap as f32);
        }
        let col_overhead = if moe_budget_cap.is_some() { 0.35f32 * (g as f32) } else { 0.0f32 };
        let attn = attn_8k_ms * (pos as f32 / 8192.0f32).min(32.0f32) * (g as f32 / 8.0f32);
        fixed_ms + e_act * ms_per_exp + col_overhead + attn + tree_overhead
    };
    let mut best_act = DwarpAction::Chain(cands[0].min(block).max(2));
    let mut best_score = -1.0f32;
    for &m in cands {
        if m > block { continue; }
        let n_d = (m - 1).min(conf_probs.len());
        let mut surv = 1.0f32;
        let mut e_tau = 1.0f32;
        for (j, &p) in conf_probs.iter().take(n_d).enumerate() {
            surv *= (p * cal_at(j)).clamp(0.0, 1.0);
            e_tau += surv;
        }
        let score = e_tau / cost_ms(m, 0.0);
        if score > best_score {
            best_score = score;
            best_act = DwarpAction::Chain(m);
        }
    }
    if allow_tree2 && !conf_probs.is_empty() && rem_q >= 0.08 && max_alt_q >= 0.08 {
        let p0 = (conf_probs[0] * cal_at(0)).clamp(0.0, 1.0);
        let r2 = (max_alt_q / rem_q.max(1e-6)).clamp(0.0, 1.0);
        let p_b1_cond = (0.75f32 * r2).clamp(0.0, 0.75);
        // Pass-2 runs a real tiny B=4 DWarp forward conditioned on B1+commit_embed (higher cont accuracy
        // at small extra draft latency ~0.5-1.1 ms); Pass-1 reuses Pass-1 hp_f32/out_ids (~0.15 ms).
        let b_cont_disc = if pass2 { 0.96f32 } else { 0.85f32 };
        let tree_oh = if pass2 { (fixed_ms * 0.055f32).clamp(0.45, 1.40) } else { 0.15f32 };
        for &(n, a_len) in &[(6usize, 3usize), (8usize, 4usize)] {
            let b_len = n - 1 - a_len;
            if a_len > conf_probs.len() || n > block { continue; }
            let mut surv_a = 1.0f32;
            let mut e_tau_a = 1.0f32;
            for (j, &p) in conf_probs.iter().take(a_len).enumerate() {
                surv_a *= (p * cal_at(j)).clamp(0.0, 1.0);
                e_tau_a += surv_a;
            }
            let mut surv_b = 1.0f32;
            let mut e_tau_b = 1.0f32;
            for (k, &p) in conf_probs.iter().skip(1).take(b_len.saturating_sub(1)).enumerate() {
                surv_b *= (b_cont_disc * p * cal_at(k + 1)).clamp(0.0, 1.0);
                e_tau_b += surv_b;
            }
            let e_tau = e_tau_a + (1.0f32 - p0) * p_b1_cond * e_tau_b;
            let score = e_tau / cost_ms(n, tree_oh);
            if score > best_score {
                best_score = score;
                best_act = DwarpAction::Tree2 { n, a_len };
            }
        }
    }
    best_act
}

pub fn dwarp_pick_action_prof(
    conf_probs: &[f32],
    block: usize,
    profile: (f32, f32, f32),
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
) -> DwarpAction {
    dwarp_pick_action_prof_ex(conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale, false)
}

/// SPMD-identical Dual-Block `B=8` / `B=16` burst latch update.
/// Promotes `B=8 -> B=16` on strong acceptance (`nacc >= 5`) or high-confidence lookahead;
/// demotes `B=16 -> B=8` immediately once the burst ends (`nacc < 5` and not `M=12/16`).
#[inline]
fn dwarp_next_burst_b16(
    was_b16: bool,
    nacc: usize,
    conf_probs: Option<&[f32]>,
    cal_scale: f32,
    action: DwarpAction,
) -> bool {
    if crate::dflash2::block() < 16 || !crate::dflash2::dwarp_dual_block_enabled() {
        return false;
    }
    if !was_b16 {
        if nacc >= 5 {
            return true;
        }
        if let Some(cp) = conf_probs {
            let cal = cal_scale.clamp(0.85, 1.03);
            if cp.len() >= 7 && cp[0] * cal >= 0.85 && cp[5] * cal >= 0.55 {
                return true;
            }
        }
        false
    } else {
        nacc >= 5 || matches!(action, DwarpAction::Chain(m) if m >= 12)
    }
}

/// Purely pre-draft confidence profile for lossless `T > 0` adaptive verification.
/// `dwarp_conf_head_b` writes `conf_probs[0]` strictly from `committed_tok` + pre-draft hidden state
/// (independent of ALL sampled drafts), whereas `conf_probs[1..]` reads sampled `draft_toks[j - 1]`.
/// Conditioning verify width or `Chain` vs `Tree2` on realized drafts breaks exact Leviathan /
/// Sun Alg. 2 marginal preservation; synthesizing `pre_cp` from `conf_probs[0]` alone restores
/// 100% mathematical losslessness at `T > 0` while keeping full adaptive horizon selection.
#[inline]
pub fn pre_draft_conf_profile(conf_probs: &[f32]) -> Vec<f32> {
    let Some(&p0) = conf_probs.first() else { return Vec::new(); };
    let p0 = p0.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(conf_probs.len());
    let mut decay = 1.0f32;
    for _ in 0..conf_probs.len() {
        out.push((p0 * decay).clamp(0.0, 1.0));
        decay *= 0.96f32;
    }
    out
}

/// Purely pre-draft root probability summary `(p1_max, pre_rem_q, p2_max)` over the level-0
/// proposal distribution `q_0(·)` BEFORE drawing `A1`.
/// Because `q_0(A1) <= p1_max` for EVERY realization of `A1`, requiring `p1_max <= 0.90`
/// mathematically guarantees `rem_q = 1 - q_0(A1) >= 0.10 > 0` for all `A1`, so the `Tree2` vs
/// `Chain` decision is 100% independent of the realized draft token `A1`.
#[inline]
pub fn pre_draft_root_stats(l0_q: &[f32], sel_k: usize) -> (f32, f32, f32) {
    let mut p1 = 0.0f32;
    let mut p2 = 0.0f32;
    let mut sum = 0.0f32;
    for &qk in l0_q.iter().take(sel_k) {
        if qk <= 0.0 || !qk.is_finite() { continue; }
        sum += qk;
        if qk >= p1 {
            p2 = p1;
            p1 = qk;
        } else if qk > p2 {
            p2 = qk;
        }
    }
    let rem = (sum - p1).max(0.0);
    (p1, rem, p2)
}

/// Default-profile (`Asym-TFQ5-3.00bpw` + `k8v4`) wrapper around `dwarp_pick_action_prof`.
pub fn dwarp_pick_action_cal(
    conf_probs: &[f32],
    block: usize,
    tp_world: usize,
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
    cal_scale: f32,
) -> DwarpAction {
    let profile = match tp_world {
        1 => (19.3f32, 0.265f32, 5.2f32),
        2 => (14.0f32, 0.165f32, 3.4f32),
        3 | 4 => (12.6f32, 0.098f32, 2.6f32),
        _ => (10.9f32, 0.088f32, 2.1f32),
    };
    dwarp_pick_action_prof(conf_probs, block, profile, pos, allow_tree2, rem_q, max_alt_q, cal_scale)
}

/// Uncalibrated (`cal_scale = 1.0`) wrapper around `dwarp_pick_action_cal`.
pub fn dwarp_pick_action(
    conf_probs: &[f32],
    block: usize,
    tp_world: usize,
    pos: usize,
    allow_tree2: bool,
    rem_q: f32,
    max_alt_q: f32,
) -> DwarpAction {
    dwarp_pick_action_cal(conf_probs, block, tp_world, pos, allow_tree2, rem_q, max_alt_q, 1.0)
}

/// Chain-only wrapper around `dwarp_pick_action_cal` (used when Pivot-Tree is disabled).
pub fn dwarp_pick_verify_width(conf_probs: &[f32], block: usize, tp_world: usize, pos: usize) -> usize {
    match dwarp_pick_action_cal(conf_probs, block, tp_world, pos, false, 0.0, 0.0, 1.0) {
        DwarpAction::Chain(m) => m,
        DwarpAction::Tree2 { n, .. } => n,
    }
}

/// Build the DWarp-v1 Carry-Over Draft Edit tail according to `--df2-edit off|auto|on`.
fn dwarp_carry_tail_for_step(
    drafts: &[u32],
    nacc: usize,
    bonus: u32,
    cand_tok: Option<&[u32]>,
    cand_q: Option<&[f32]>,
    sel_k: usize,
) -> Vec<u32> {
    if nacc + 1 >= drafts.len() {
        return Vec::new();
    }
    match crate::dflash2::dwarp_edit_mode() {
        crate::dflash2::DwarpEditMode::Off => Vec::new(),
        crate::dflash2::DwarpEditMode::On => drafts[nacc + 1..].to_vec(),
        crate::dflash2::DwarpEditMode::Auto => {
            if let Some(ct) = cand_tok {
                let row0 = nacc * sel_k;
                if row0 + sel_k <= ct.len() {
                    let row = &ct[row0..row0 + sel_k];
                    if let Some(pos) = row.iter().take(4).position(|&t| t == bonus) {
                        let q_ok = cand_q.map_or(true, |cq| cq.get(row0 + pos).copied().unwrap_or(0.0) >= 0.05);
                        if q_ok {
                            return drafts[nacc + 1..].to_vec();
                        }
                    }
                }
            } else if drafts.get(nacc).copied() == Some(bonus) {
                return drafts[nacc + 1..].to_vec();
            }
            Vec::new()
        }
    }
}

/// Process-wide lightweight adaptive-depth histogram + live slot-0 calibration telemetry.
static ADAPT_HIST: [std::sync::atomic::AtomicU64; 17] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static ADAPT_P0_MILLI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_A0_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_T6: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_T8: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B_RESCUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B8: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_B16: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_PASS2: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADAPT_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_adapt_telemetry(
    action: DwarpAction,
    conf_probs: Option<&[f32]>,
    nacc: usize,
    b_rescued: bool,
    cal_scale: f32,
    eff_block: usize,
    used_pass2: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    match action {
        DwarpAction::Chain(m_ver) => {
            if m_ver < ADAPT_HIST.len() {
                ADAPT_HIST[m_ver].fetch_add(1, Relaxed);
            }
        }
        DwarpAction::Tree2 { n: 6, .. } => { ADAPT_T6.fetch_add(1, Relaxed); }
        DwarpAction::Tree2 { .. } => { ADAPT_T8.fetch_add(1, Relaxed); }
    }
    if b_rescued {
        ADAPT_B_RESCUES.fetch_add(1, Relaxed);
    }
    if eff_block >= 16 {
        ADAPT_B16.fetch_add(1, Relaxed);
    } else {
        ADAPT_B8.fetch_add(1, Relaxed);
    }
    if used_pass2 {
        ADAPT_PASS2.fetch_add(1, Relaxed);
    }
    if let Some(cp) = conf_probs {
        if let Some(&p0) = cp.first() {
            ADAPT_P0_MILLI.fetch_add((p0.clamp(0.0, 1.0) * 1000.0) as u64, Relaxed);
        }
    }
    // Track slot-0 Branch-A acceptance calibration (b_rescued implies A1 rejected).
    if nacc > 0 && !b_rescued {
        ADAPT_A0_HITS.fetch_add(1, Relaxed);
    }
    let st = ADAPT_STEPS.fetch_add(1, Relaxed) + 1;
    if st % 50 == 0 {
        let p0_avg = ADAPT_P0_MILLI.load(Relaxed) as f64 / (st as f64 * 1000.0);
        let a0_avg = ADAPT_A0_HITS.load(Relaxed) as f64 / st as f64;
        crate::reprintln!(
            "[df2-adapt] steps={} hist[M3={} M4={} M5={} M6={} M8={} M12={} M16={} T6={} T8={}] B8={} B16={} p2={} b_rescue={} p0_pred={:.3} a0_real={:.3} cal={:.3}",
            st,
            ADAPT_HIST[3].load(Relaxed), ADAPT_HIST[4].load(Relaxed),
            ADAPT_HIST[5].load(Relaxed), ADAPT_HIST[6].load(Relaxed),
            ADAPT_HIST[8].load(Relaxed), ADAPT_HIST[12].load(Relaxed),
            ADAPT_HIST[16].load(Relaxed),
            ADAPT_T6.load(Relaxed), ADAPT_T8.load(Relaxed),
            ADAPT_B8.load(Relaxed), ADAPT_B16.load(Relaxed), ADAPT_PASS2.load(Relaxed),
            ADAPT_B_RESCUES.load(Relaxed),
            p0_avg, a0_avg, cal_scale
        );
    }
}

/// Compute softmax root probabilities over level-0 selector scores (greedy lane) to extract
/// `(q_a1, rem_q, best_alt_tok, max_alt_q)` strictly before running Branch B.
fn greedy_root_alt_stats(a1: u32, ids: &[u32], scores: &[f32]) -> (f32, f32, Option<u32>, f32) {
    let n = ids.len().min(scores.len());
    if n < 2 { return (1.0, 0.0, None, 0.0); }
    let mut mx = f32::NEG_INFINITY;
    for &s in &scores[..n] { if s > mx { mx = s; } }
    if !mx.is_finite() { return (1.0, 0.0, None, 0.0); }
    let mut exps = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for &s in &scores[..n] {
        let e = (s - mx).exp();
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() { return (1.0, 0.0, None, 0.0); }
    let inv = 1.0f32 / sum;
    let mut q_a1 = 0.0f32;
    let mut rem_q = 0.0f32;
    let mut best_alt: Option<u32> = None;
    let mut max_alt_q = 0.0f32;
    for k in 0..n {
        let p = exps[k] * inv;
        let t = ids[k];
        if t == a1 {
            q_a1 += p;
        } else {
            rem_q += p;
            if p > max_alt_q {
                max_alt_q = p;
                best_alt = Some(t);
            }
        }
    }
    (q_a1, rem_q, best_alt, max_alt_q)
}

/// Under `--numerics bitwise` + `--kv-cache sealkv`, SealKV seals a 16-token block once
/// `committed_len` crosses `SEALKV_SINK_CAP + SEALKV_SEAL_LAG + 16*k`. Clamping verify
/// width so `[main_pos .. main_pos + cols)` never straddles that boundary guarantees every
/// verify column observes the exact same `seal_end` as single-token plain decode (`--mtp off`),
/// for both dense and QSA sparse attention at both `T = 0` and seeded `T > 0`.
#[inline]
pub(super) fn sealkv_bitwise_max_cols(main_pos: usize) -> usize {
    let base = crate::gpu::SEALKV_SINK_CAP + crate::gpu::SEALKV_SEAL_LAG;
    let blk = crate::gpu::SEALKV_BLK_TOKENS;
    let first_trigger = base + blk;
    if main_pos < first_trigger {
        first_trigger - main_pos
    } else {
        blk - ((main_pos - base) % blk)
    }
}

impl BatchScheduler {
    /// SPMD-identical live `conf_head` calibration scale (`a0_real / p0_pred` slow EMA, clamped to `[0.85, 1.03]`).
    #[inline]
    pub(super) fn dwarp_cal_scale(&self) -> f32 {
        (self.dwarp_cal_a0 / self.dwarp_cal_p0.max(1e-3)).clamp(0.85, 1.03)
    }

    /// BudgetSpec (`arXiv:2612.17739`): SPMD-identical per-depth calibration multipliers `cal_j`
    /// (`a_j_real / p_j_pred` slow EMA per draft depth `j = 0..16`).
    #[inline]
    pub(super) fn dwarp_cal_scales(&self) -> [f32; 16] {
        let mut out = [1.0f32; 16];
        out[0] = self.dwarp_cal_scale();
        for j in 1..16 {
            out[j] = (self.dwarp_cal_a[j] / self.dwarp_cal_p[j].max(1e-3)).clamp(0.75, 1.03);
        }
        out
    }

    /// SPMD-identical online calibration update + telemetry after a DWarp adaptive verify step.
    #[inline]
    fn dwarp_note_step(&mut self, action: DwarpAction, conf_probs: Option<&[f32]>, nacc: usize,
                       b_rescued: bool, eff_block: usize, used_pass2: bool) {
        if let Some(cp) = conf_probs {
            let max_obs = match action {
                DwarpAction::Chain(m) => m.saturating_sub(1),
                DwarpAction::Tree2 { a_len, .. } => a_len,
            };
            if max_obs >= 1 {
                if let Some(&p0) = cp.first() {
                    let a0_hit = if nacc > 0 && !b_rescued { 1.0f32 } else { 0.0f32 };
                    self.dwarp_cal_p0 = self.dwarp_cal_p0 * 0.996 + p0.clamp(0.0, 1.0);
                    self.dwarp_cal_a0 = self.dwarp_cal_a0 * 0.996 + a0_hit;
                    self.dwarp_cal_p[0] = self.dwarp_cal_p0;
                    self.dwarp_cal_a[0] = self.dwarp_cal_a0;
                }
            }
            if !b_rescued {
                let n_obs = (nacc + 1).min(max_obs).min(cp.len()).min(16);
                for j in 1..n_obs {
                    let hit = if j < nacc { 1.0f32 } else { 0.0f32 };
                    self.dwarp_cal_p[j] = self.dwarp_cal_p[j] * 0.996 + cp[j].clamp(0.0, 1.0);
                    self.dwarp_cal_a[j] = self.dwarp_cal_a[j] * 0.996 + hit;
                }
            }
        }
        self.df2_ema_yield = self.df2_ema_yield * 0.95 + (nacc as f32 + 1.0) * 0.05;
        if let Some(mgr) = self.gpu.moe_tier.as_ref() {
            let drafted = match action {
                DwarpAction::Chain(m) => m.saturating_sub(1),
                DwarpAction::Tree2 { n, .. } => n.saturating_sub(1),
            };
            mgr.observe_spec_round(nacc, drafted);
        }
        let cal = self.dwarp_cal_scale();
        record_adapt_telemetry(action, conf_probs, nacc, b_rescued, cal, eff_block, used_pass2);
    }
    /// One DFlash2 speculative-decoding step for lane `i` (greedy). The round is the DRAFT source
    /// (S4F: trunk taps → fc/hidden_norm → 5-layer block pass → borrowed LM head → top-16 →
    /// selector chain → 7 draft tokens); the verify is the trunk's M=8 chain verify with the
    /// k_verify≡8 constant (the S2F fold). Accept = longest argmax prefix; rejected drafts are
    /// FREE losslessness (the emitted stream is the target's argmax at every position).
    ///
    /// Ring bookkeeping (the S4F round contract): `nprev == lane.pos == main_pos` at entry — the
    /// ring holds the taps of positions 0..main_pos-1; the anchor (last_tok, at position
    /// main_pos-1... see the invariant note) is the block input, NOT a ctx row. The trunk verify
    /// captures the fed span's taps (cols [0,8) of the sink staging, stream-ordered with the
    /// verify); `inject_dev(nacc+1)` then advances the ring by the accepted span, so the invariant
    /// holds at the next step. The drafter's ring KV is drafter-private (never aliases trunk
    /// slots — the probe asserts the pointer ranges).
    ///
    /// Emits the accepted drafts + bonus, advancing the lane by nacc+1. Returns true if finished.
    /// PLAN/25 Phase 1 — the DF2 TREE lane (opt-in `--spec-source dflash2-tree`, greedy v0).
    /// The selector round already computes a top-16 candidate table for each of the 7 levels in
    /// its single block forward; the chain is one walk through it. This lane walks a SECOND
    /// chain (best per-level candidate that the walk did not pick) and verifies BOTH as a
    /// 15-node tree: per-node KV paths (`verify_forward_topo`), per-node target argmax,
    /// longest root-path accept (lossless — every emitted token is a target argmax token).
    /// Commit: GDN checkpoint of the accepted leaf (per-column ckpts written by the topo
    /// verify), the ring staging compacted to the accepted path (`compact_staging`), then the
    /// standing `inject_dev`. The chain lane (`df2_lane_step`) is untouched when this mode is off.
    pub(super) fn df2_tree_step(&mut self, i: usize) -> bool {
        const LEVELS: usize = 7;
        // DF2 block-16 x tree is REFUSED, loudly: the tree verifies `1 + LEVELS + nb` nodes with
        // nb <= LEVELS, i.e. up to 15 columns at block 8. At block 16 the same shape is
        // `1 + 15 + 15 = 31` columns, which exceeds `gpu::MAX_VERIFY = 16` — the verify would fall
        // to the prefill dequant path (silently wrong work) or overrun the checkpoint region.
        // Never truncate branch B silently to make it fit; the combination is unsupported until
        // the checkpoint/verify width is raised deliberately.
        assert_eq!(crate::dflash2::block(), 8,
            "df2 block-16 x dflash2-tree is unsupported: the tree needs up to 31 verify columns              (1 + 15 + 15) but MAX_VERIFY is 16. Refusing rather than truncating branch B. \
             Serve block 16 with --spec-source dflash2 (chain) or use the tree at --df2-block 8.");
        assert_eq!(LEVELS, crate::dflash2::levels(),
            "df2 tree LEVELS {} != live levels {}", LEVELS, crate::dflash2::levels());
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let ckpt = self.mtp_snapshot_slot;   // per-column GDN checkpoint base (MAX_VERIFY slots)
        // /health (the tree rider): the tree step is otherwise invisible to the step ring (the
        // chain lanes' note_step sites do not cover this path), so a tree-served turn showed
        // `mode: none` with zero samples while the NEXT turn's MTP window mislabelled the mode.
        crate::tel::note_step();
        // Lazy arm: schedulers not built through `with_df2` (the lossless probe) still get the
        // WIDE tap sink on the first tree step — it must be on the trunk BEFORE the verify's
        // capture D2Ds run. One Option test per step.
        if self.df2_sink_tree.is_none() {
            let ws = std::sync::Arc::new(
                crate::dflash2::capture::Df2TapSink::new_cols(self.gpu.dev(), crate::gpu::MAX_VERIFY));
            self.gpu.set_df2_capture_tree(ws.clone());
            self.df2_sink_tree = Some(ws);
        }
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();

        // ---- Draft: the S4F round exactly as the chain runs it (graph when captured). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let (drafts, full_out): (Vec<u32>, Option<crate::dflash2::round::Df2RoundOut>) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            if dump_on {
                // Coverage-trace mode keeps the eager FULL round (its op sequence is what the
                // TP node mirrors and the dump parity harness expects).
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                let toks = o.tokens.clone();
                (toks, Some(o))
            } else {
                // Serving path: the CAPTURED graph (the chain lane's round) + one 448 B dtoh for
                // the top-16 candidate table the B branch ranks from — the full round's ~640 KB
                // h_final readback stays out of the serving step.
                let mk_out = |cand: Vec<u32>| crate::dflash2::round::Df2RoundOut {
                    tokens: Vec::new(), candidates: cand, unary: Vec::new(), scores: Vec::new(),
                    h_final: Vec::new(), layer_hiddens: Vec::new(), logits: None, hp: None,
                    stage_ms: None,
                };
                if df2.round_graph.is_some() {
                    let toks = df2.draft_round_graph(committed_tok).expect("df2 draft_round_graph");
                    let cand = df2.candidate_table().expect("df2 candidate_table");
                    (toks, Some(mk_out(cand)))
                } else {
                    let toks = df2.draft_round_dev(committed_tok).expect("df2 draft_round");
                    let cand = df2.candidate_table().expect("df2 candidate_table");
                    (toks, Some(mk_out(cand)))
                }
            }
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Build the tree: chain A + branch B (best per-level alternate by selector q). ----
        // candidate table layout: [level][16] (token, q); the walk's own chain pick per level is
        // `drafts[j]`. Branch B takes, per level, the highest-q candidate that is neither the
        // chain pick at that level nor any B pick so far (dedupe keeps the tree duplicate-free).
        // The candidate table rides out with the FULL round (head-logit rank order per level —
        // the same table the Phase-0 c_k curves measured). Branch B takes, per level, the
        // highest-ranked candidate that is neither the walk's pick at that level nor any B pick
        // so far (dedupe keeps the tree duplicate-free).
        let cand_tok: Vec<u32> = full_out.as_ref()
            .map(|o| o.candidates.clone())
            .expect("df2-tree: the full round must carry the candidate table");
        let mut b_toks: Vec<u32> = Vec::with_capacity(LEVELS);
        for j in 0..LEVELS {
            let row_t = &cand_tok[j * 16..(j + 1) * 16];
            let mut best: Option<u32> = None;
            for c in 0..16 {
                let t = row_t[c];
                if t == drafts[j] || b_toks.contains(&t) { continue; }
                best = Some(t);
                break;
            }
            match best { Some(t) => b_toks.push(t), None => break }
        }
        let nb = b_toks.len();
        let n = 1 + drafts.len() + nb;             // root + A + B
        let mut tokens: Vec<u32> = Vec::with_capacity(n);
        tokens.push(committed_tok);
        tokens.extend_from_slice(&drafts);
        tokens.extend_from_slice(&b_toks);
        let mut parent: Vec<i32> = vec![-1i32; n];
        for c in 1..=drafts.len() { parent[c] = c as i32 - 1; }
        if nb > 0 { parent[1 + drafts.len()] = 0; } // B rooted at the committed token
        for k in 1..nb { parent[1 + drafts.len() + k] = (drafts.len() + k) as i32; }

        // ---- Verify the tree (per-node KV paths + per-node argmax). ----
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let verify_t0 = std::time::Instant::now();
        let use_tree_dfs_ro = self.gpu.gdn_forest_replay_enabled();
        let mut topo = self.gpu.topo_from_parent(&parent, main_pos);
        topo.gdn_ro = use_tree_dfs_ro;
        let (preds, vout) = self.gpu.verify_forward_topo(
            &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos, Some(ckpt),
            penalty, Some(&topo));
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Accept walk: follow the target argmax down the tree (mtp_tree_step rule). ----
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for c in 1..n { children[parent[c] as usize].push(c); }
        let mut path = vec![0usize];
        let mut emitted: Vec<u32> = Vec::new();
        let mut cur = 0usize;
        loop {
            let want = preds[cur];
            emitted.push(want);
            match children[cur].iter().copied().find(|&c| tokens[c] == want) {
                Some(c) => { path.push(c); cur = c; }
                None => break,
            }
        }
        if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
            if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                if pos + 1 < emitted.len() {
                    emitted.truncate(pos + 1);
                    path.truncate(pos + 1);
                }
            }
        }
        let stop_n = df2_stop_emit_len(&emitted, generated, max_new, &eos, min_new, ignore_eos);
        if stop_n >= 1 && stop_n < emitted.len() {
            emitted.truncate(stop_n);
            path.truncate(stop_n);
        }
        let nacc = path.len() - 1;
        let leaf = *path.last().unwrap();

        // ---- Telemetry: did the B branch actually earn its verify width? (greedy v0 has no
        // other visibility -- the serving A/B showed tree = chain tok/s; this one line says
        // whether that is "rescue rate ~ 0, chain never derails" or "tree never engaged".) ----
        self.df2_tree_stat_steps += 1;
        self.df2_tree_stat_nodes += n as u64;
        self.df2_tree_stat_drafts += drafts.len() as u64;   // FIX1 #76: engagement side
        self.df2_tree_stat_accepted += nacc as u64;
        if leaf >= 1 + drafts.len() { self.df2_tree_stat_rescues += 1; }
        if self.df2_tree_stat_steps % 50 == 0 {
            let resc = self.df2_tree_stat_rescues as f64
                / self.df2_tree_stat_steps.max(1) as f64 * 100.0;
            let width = self.df2_tree_stat_nodes as f64 / self.df2_tree_stat_steps.max(1) as f64;
            crate::reprintln!("[df2-tree] steps={} b_rescue={:.1}% avg_nodes={:.1} (chain equivalent {})",
                      self.df2_tree_stat_steps, resc, width, LEVELS + 1);
            // (/health: the tree window now publishes EVERY step at the emit point below —
            // FIX1 #76 — so mode == "dflash2-tree" is live mid-request, not at step 50.)
        }

        // ---- Commit: compact the accepted path's KV into sequential slots [main_pos..). The topo
        // ---- verify writes per-COLUMN slots (main_pos+c); a path that crossed into the B branch
        // ---- leaves accepted tokens at scattered slots, and the next verify reads this span
        // ---- DIRECTLY (dd<0 → slot r) — without the compaction its prefix context is corrupted.
        // ---- Identity short-circuit inside: a pure A-chain accept (the common case) is a no-op.
        {
            let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
        }
        // ---- Commit GDN state (Light-First DFS read-only path journal or fallback mid_s copy).
        if use_tree_dfs_ro {
            self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, ckpt, false);
        } else {
            if leaf != n - 1 { self.gpu.copy_gdn_slot(&self.state, ckpt + leaf, phys); }
            self.record_decode_ring_ckpts_path(phys, main_pos, &path, ckpt);
        }

        // ---- Ring: gather the accepted path's taps (wide tree sink -> ring order), then the
        // ---- standing inject. nacc+1 <= BLOCK always (one branch's depth).
        {
            let wide = self.df2_sink_tree.as_ref()
                .expect("dflash2-tree: wide tap sink not armed");
            let hd_stage = self.gpu.hidraft_stage_ptr();
            let df2 = self.df2.as_mut().unwrap();
            if let Some((sp, ps)) = hd_stage {
                df2.commit_hidraft_page_scores(sp, ps, &path);
            }
            df2.sync_staging_from_wide(wide, &path).expect("df2 sync_staging_from_wide");
            df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
        }
        self.pool.release_bf16(vout, h * n);

        // ---- Emit accepted + bonus (the standing EOS/max_new discipline). ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for k in 0..nacc {
            if generated + new_toks.len() >= max_new { break; }
            new_toks.push(emitted[k]);
            if eos.contains(&emitted[k]) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
        }
        if !hit_eos && generated + new_toks.len() < max_new {
            new_toks.push(emitted[nacc]);
            if eos.contains(&emitted[nacc]) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; }
        }
        let emit_count = new_toks.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &new_toks {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            if !finished {
                lane.last_tok = emitted[nacc];
                lane.pos = main_pos + nacc + 1;
                lane.mtp_pos = main_pos + nacc;
            } else {
                lane.df2_stale = true;
            }
        }
        self.mtp.record_step(drafts.len() as u64, nacc as u64, emit_count as u64);
        // FIX1 #76: the tree's engagement numbers publish EVERY step here (emit_count is the one
        // value not known before the emit loop). Watermark, not %50: a short request must still
        // light up velogb10_spec_*.
        self.df2_tree_stat_emitted += emit_count as u64;
        if self.df2_tree_stat_steps != self.df2_tree_stat_published {
            self.df2_tree_stat_published = self.df2_tree_stat_steps;
            crate::tel::publish_df2_tree(self.df2_tree_stat_steps, self.df2_tree_stat_drafts,
                                         self.df2_tree_stat_accepted, self.df2_tree_stat_emitted,
                                         self.df2_tree_stat_nodes, self.df2_tree_stat_rescues);
        }
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        finished
    }

    pub(super) fn df2_lane_step(&mut self, i: usize) -> bool {
        crate::tel::note_step();   // A.2: per-step interval for the status route (lock-free)
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        // Snapshot lane state into locals (avoids holding &mut self.lanes across GPU calls).
        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        let was_b16: bool = self.lanes[i].as_ref().unwrap().df2_burst_b16;

        // ---- Draft: the S4F round (Dual-Block B=8/B=16 + Conditional edit_proj graphs). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let req_eff_block = if crate::dflash2::block() >= 16
            && crate::dflash2::dwarp_dual_block_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && self.df2.as_ref().is_some_and(|d| d.has_dual_b8())
            && !was_b16
        {
            8
        } else {
            crate::dflash2::block()
        };
        let (drafts, full_out, conf_probs, auto_cands, l0_scores, has_pass2): (
            Vec<u32>,
            Option<crate::dflash2::round::Df2RoundOut>,
            Option<Vec<f32>>,
            Option<Vec<u32>>,
            Option<(Vec<u32>, Vec<f32>)>,
            bool,
        ) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(0.0, 1.0, &carry_tail);
            let (toks, fo) = if dump_on {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                (o.tokens.clone(), Some(o))
            } else if df2.round_graph.is_some() {
                (df2.draft_round_graph_ex(committed_tok, req_eff_block).expect("df2 draft_round_graph"), None)
            } else {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                (df2.draft_round_dev(committed_tok).expect("df2 draft_round"), None)
            };
            let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                df2.dwarp_conf_probs_n(toks.len())
            } else {
                None
            };
            let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto && fo.is_none() {
                df2.candidate_table().ok()
            } else {
                None
            };
            let l0 = if crate::dflash2::dwarp_tree_adapt_enabled() && !dump_on && cp.is_some() {
                df2.level0_scores().ok()
            } else {
                None
            };
            let hp2 = crate::dflash2::dwarp_tree_pass2_enabled() && df2.has_pass2_b4();
            (toks, fo, cp, ac, l0, hp2)
        };
        let eff_block = drafts.len() + 1;
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Adaptive verify action (Chain M or CUDA-graphed 2-branch Pivot-Tree, SPMD-identical). ----
        let (q_a1, rem_q, best_alt_tok, max_alt_q) = match (&l0_scores, drafts.first()) {
            (Some((ids, sc)), Some(&a1)) => greedy_root_alt_stats(a1, ids, sc),
            _ => (1.0, 0.0, None, 0.0),
        };
        let allow_tree2 = crate::dflash2::dwarp_tree_adapt_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && best_alt_tok.is_some()
            && q_a1 <= 0.90
            && rem_q >= 0.08
            && max_alt_q >= 0.08
            && drafts.len() >= 4;
        let cal_scale = self.dwarp_cal_scale();
        let cal_scales = self.dwarp_cal_scales();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let action = match &conf_probs {
            Some(cp) => dwarp_pick_action_prof_budgeted(
                cp, eff_block, cost_prof, eff_pos,
                allow_tree2 && !relax_on, rem_q, max_alt_q, &cal_scales, has_pass2,
                moe_bgt, relax_on,
            ),
            None => DwarpAction::Chain(1 + drafts.len()),
        };
        let action = if crate::numerics::numerics_bitwise() && self.gpu.kv_sealkv() {
            let max_cols = sealkv_bitwise_max_cols(main_pos);
            match action {
                DwarpAction::Chain(m) => DwarpAction::Chain(m.min(max_cols).max(1)),
                DwarpAction::Tree2 { n, a_len } => {
                    let b_len = n - 1 - a_len;
                    if a_len.max(b_len) < max_cols {
                        DwarpAction::Tree2 { n, a_len }
                    } else {
                        DwarpAction::Chain((1 + drafts.len()).min(max_cols).max(1))
                    }
                }
            }
        } else {
            action
        };

        let verify_t0 = std::time::Instant::now();
        let cov_on = self.cov_trace && !has_penalty;

        let (ctree_mode, ctree_nodes_cfg, ctree_beam) = df2_ctree_cfg();
        let ctree_max_n = self.max_verify_live.min(32).min(kv_stride.saturating_sub(main_pos + 2));
        let action_n = match action {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let high_sm = crate::gpu::is_high_sm_gpu();
        let ctree_n_req = if ctree_nodes_cfg > 0 {
            ctree_nodes_cfg.min(ctree_max_n)
        } else if high_sm {
            // Stay <= 12 so `delta_step_tree_dfs_ro` keeps `nslots=2` (34.8 KB SMEM, 2 blocks/SM)
            // and GEMMs stay inside the <= 16 0-ULP bit-identical envelope.
            action_n.clamp(10, 12).min(ctree_max_n)
        } else {
            action_n.clamp(5, eff_block.max(8)).min(ctree_max_n)
        };
        let ctree_sealkv_ok = !(crate::numerics::numerics_bitwise() && self.gpu.kv_sealkv())
            || ctree_n_req <= sealkv_bitwise_max_cols(main_pos);
        let use_ctree = !dump_on
            && !cov_on
            && self.step_dump.is_none()
            && !relax_on
            && ctree_sealkv_ok
            && ctree_n_req >= 4
            && drafts.len() >= 2
            && match ctree_mode {
                CTreeMode::On => true,
                CTreeMode::Auto => high_sm && ctree_n_req >= 6,
                CTreeMode::Off => false,
            };

        let (preds, verify_width, v_drafts, nacc, bonus, accepted_toks, b_rescued, cov_tgt) = if use_ctree {
            let n_req = ctree_n_req;
            let tree = self.df2.as_mut().unwrap()
                .build_ctree_from_pass1(committed_tok, eff_block, n_req, ctree_beam, 0.0, 0, 1.0, 0.0, 0)
                .expect("df2 build_ctree_from_pass1 greedy");
            let n = tree.tokens.len();
            if n > crate::dflash2::block() && self.df2_sink_tree.is_none() {
                let ws = std::sync::Arc::new(crate::dflash2::capture::Df2TapSink::new_cols(
                    self.gpu.dev(), crate::gpu::MAX_VERIFY));
                self.gpu.set_df2_capture_tree(ws.clone());
                self.df2_sink_tree = Some(ws);
            }
            let mut topo = self.gpu.topo_from_parent(&tree.parent, main_pos);
            topo.slot = Some(vec![phys as i32; n]);
            topo.col_pos_start = Some(vec![main_pos as i32; n]);
            topo.gdn_ro = self.gpu.gdn_forest_replay_enabled();
            if !topo.gdn_ro {
                self.gpu.flush_gdn_journal_slots(&mut self.state, &[phys]);
            }
            let penalty = self.make_penalty_ctree(
                i, &tree.tokens, &tree.parent, rep_pen, presence_pen, freq_pen, has_penalty);
            let (dist_packed, dist_n) = self.gpu.verify_forward_ctree_dist(
                &mut self.pool, &tree.tokens, &mut self.state, kv_stride, main_pos,
                Some(snapshot), penalty, &topo, 0.0, 1, 1.0, 0.0,
            );
            let (mut path, mut emitted_t, took_alt) = crate::dflash2::round::verify_ctree_exact(
                &tree, &dist_packed, &dist_n, 0.0, |_, _| 0.0,
            );
            if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                if let Some(pos) = emitted_t.iter().position(|&t| t == dt) {
                    if pos + 1 < emitted_t.len() {
                        emitted_t.truncate(pos + 1);
                        path.truncate(pos + 1);
                    }
                }
            }
            let stop_n = df2_stop_emit_len(&emitted_t, generated, max_new, &eos, min_new, ignore_eos);
            if stop_n >= 1 && stop_n < emitted_t.len() {
                emitted_t.truncate(stop_n);
                path.truncate(stop_n);
            }
            let nacc = path.len() - 1;
            let leaf = *path.last().unwrap();
            let bonus = *emitted_t.last().unwrap();
            let accepted_toks = emitted_t[..nacc].to_vec();
            let preds: Vec<u32> = (0..n).map(|u| (dist_packed[u * 64] & 0xFFFF_FFFF) as u32).collect();
            if conf_probs.is_some() {
                self.dwarp_note_step(DwarpAction::Tree2 { n, a_len: tree.max_depth.min(n - 1) },
                    conf_probs.as_deref(), nacc, took_alt, eff_block, false);
            }
            let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
            if self.gpu.gdn_forest_replay_enabled() {
                self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, snapshot, false);
            } else {
                if leaf != n - 1 {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                }
                self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
            }
            {
                let sink = if n > crate::dflash2::block() {
                    self.df2_sink_tree.as_ref().expect("df2 sink tree")
                } else {
                    self.df2_sink.as_ref().expect("df2 sink")
                };
                let hd_stage = self.gpu.hidraft_stage_ptr();
                let df2 = self.df2.as_mut().unwrap();
                if let Some((sp, ps)) = hd_stage {
                    df2.commit_hidraft_page_scores(sp, ps, &path);
                }
                df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide ctree");
                df2.inject_dev(nacc + 1, None).expect("df2 inject_dev ctree");
            }
            (preds, n, n - 1, nacc, bonus, accepted_toks, took_alt, None)
        } else { match action {
            DwarpAction::Tree2 { n, a_len } => {
                let b_len = n - 1 - a_len;
                let b_cont = b_len - 1;
                let b1 = best_alt_tok.expect("tree2 b1");
                let b_tail = if has_pass2 {
                    self.df2.as_mut().unwrap()
                        .pass2_branch_b_greedy(committed_tok, b1, b_cont)
                        .expect("df2 pass2_branch_b_greedy")
                } else {
                    self.df2.as_mut().unwrap()
                        .walk_branch_b_greedy(b1, b_cont)
                        .expect("df2 walk_branch_b_greedy")
                };
                let mut tokens = Vec::with_capacity(n);
                tokens.push(committed_tok);
                tokens.extend_from_slice(&drafts[..a_len]);
                tokens.push(b1);
                tokens.extend_from_slice(&b_tail[..b_cont]);
                let penalty = self.make_penalty_tree2(
                    i, &drafts[..a_len], b1, &b_tail[..b_cont],
                    rep_pen, presence_pen, freq_pen, has_penalty);
                let (preds, vout) = self.gpu.verify_forward_tree2(
                    &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty, a_len);
                // Exact tree argmax accept walk (100% lossless greedy parity).
                let mut path: Vec<usize> = vec![0];
                let mut emitted_t: Vec<u32> = Vec::with_capacity(a_len.max(b_len) + 1);
                let mut b_resc = false;
                let want0 = preds[0];
                emitted_t.push(want0);
                if want0 == drafts[0] {
                    path.push(1);
                    for j in 1..a_len {
                        let w = preds[j];
                        emitted_t.push(w);
                        if w == drafts[j] { path.push(j + 1); } else { break; }
                    }
                    if path.len() - 1 == a_len { emitted_t.push(preds[a_len]); }
                } else if want0 == b1 {
                    b_resc = true;
                    path.push(1 + a_len);
                    for k in 0..b_cont {
                        let col = 1 + a_len + k;
                        let w = preds[col];
                        emitted_t.push(w);
                        if w == b_tail[k] { path.push(col + 1); } else { break; }
                    }
                    if path.len() - 1 == b_len { emitted_t.push(preds[n - 1]); }
                }
                if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                    if let Some(pos) = emitted_t.iter().position(|&t| t == dt) {
                        if pos + 1 < emitted_t.len() {
                            emitted_t.truncate(pos + 1);
                            path.truncate(pos + 1);
                        }
                    }
                }
                let stop_n = df2_stop_emit_len(&emitted_t, generated, max_new, &eos, min_new, ignore_eos);
                if stop_n >= 1 && stop_n < emitted_t.len() {
                    emitted_t.truncate(stop_n);
                    path.truncate(stop_n);
                }
                let nacc = path.len() - 1;
                let leaf = *path.last().unwrap();
                let bonus = *emitted_t.last().unwrap();
                let accepted_toks = emitted_t[..nacc].to_vec();
                if conf_probs.is_some() {
                    self.dwarp_note_step(action, conf_probs.as_deref(), nacc, b_resc, eff_block, has_pass2);
                }
                // Compact KV on Branch B rescue (identity no-op on Branch A), restore GDN/PLE, sync taps.
                let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
                self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
                if self.gpu.gdn_forest_replay_enabled() {
                    self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, snapshot, false);
                } else {
                    if leaf != n - 1 {
                        self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                    }
                    self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
                }
                {
                    let sink = self.df2_sink.as_ref().expect("df2 sink");
                    let hd_stage = self.gpu.hidraft_stage_ptr();
                    let df2 = self.df2.as_mut().unwrap();
                    if let Some((sp, ps)) = hd_stage {
                        df2.commit_hidraft_page_scores(sp, ps, &path);
                    }
                    df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * n);
                (preds, n, n - 1, nacc, bonus, accepted_toks, b_resc, None)
            }
            DwarpAction::Chain(m_ver) => {
                let use_gdn_ro = !cov_on && self.gpu.gdn_forest_replay_enabled();
                if !use_gdn_ro {
                    self.gpu.flush_gdn_journal_slots(&mut self.state, &[phys]);
                }
                let v_drafts = (m_ver - 1).min(drafts.len());
                let mut verify_input = Vec::with_capacity(1 + v_drafts);
                verify_input.push(committed_tok);
                verify_input.extend_from_slice(&drafts[..v_drafts]);
                let penalty = self.make_penalty_drafts(
                    i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
                // PLAN/25 Phase 0 (cov_on): keep the verify logits and derive preds + the per-column
                // target top-4/p1/top1−top2 margin host-side (the bench_accept readback; the eager core
                // is exactly what the E13 graph captures, so preds are identical to the non-dump path).
                let (preds, vout, cov_tgt, relax_res) = if cov_on {
                    let (logits, vout) = self.gpu.verify_forward_keep_logits(
                        &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                        Some(snapshot));
                    let n = verify_input.len();
                    let vocab = self.gpu.cfg().vocab_size;
                    let lg_f32: Vec<f32> = match logits {
                        crate::gpu::VerifyLogits::B16(lg) => {
                            let v: Vec<half::bf16> = self.gpu.dev().dtoh_sync_copy(&lg).unwrap();
                            self.pool.release_bf16(lg, vocab * n);
                            v.iter().map(|x| x.to_f32()).collect()
                        }
                        crate::gpu::VerifyLogits::F32(lg) => {
                            let v: Vec<f32> = self.gpu.dev().dtoh_sync_copy(&lg).unwrap();
                            self.pool.release(lg, vocab * n);
                            v
                        }
                    };
                    let mut preds = Vec::with_capacity(n);
                    let (mut tids, mut tlog) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
                    let (mut tp1, mut tmar) = (Vec::with_capacity(n), Vec::with_capacity(n));
                    for c in 0..n {
                        let (ids, vals, p1, margin) = crate::dflash2::stepdump::tgt_topk_host(
                            &lg_f32[c * vocab..(c + 1) * vocab], 4);
                        preds.push(ids[0]);
                        tids.extend_from_slice(&ids); tlog.extend_from_slice(&vals);
                        tp1.push(p1); tmar.push(margin);
                    }
                    (preds, vout, Some((tids, tlog, tp1, tmar)), None)
                } else if relax_on {
                    // Phase Q4 opt-in `--spec-profile fast` relaxed greedy accept (`accept_top_k / accept_margin`)
                    // inside the CUDA-graphed `spec_verify_dist_b` + `spec_block_verify_b` path!
                    let seeds = vec![0u32; verify_input.len()];
                    let (vsample, vout) = if use_gdn_ro {
                        self.gpu.verify_forward_sample_rq_dev_ro(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty, &drafts[..v_drafts], 16,
                            0.0f32, 1usize, 1.0f32, 0.0f32, &seeds, None,
                        )
                    } else {
                        self.gpu.verify_forward_sample_rq_dev(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty, &drafts[..v_drafts], 16,
                            0.0f32, 1usize, 1.0f32, 0.0f32, &seeds, None,
                        )
                    };
                    let (na, bn) = vsample.block_result.expect("relax_on requires block_result");
                    (Vec::new(), vout, None, Some((na, bn)))
                } else {
                    let (preds, vout) = if use_gdn_ro {
                        self.gpu.verify_forward_ro(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty)
                    } else {
                        self.gpu.verify_forward(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty)
                    };
                    (preds, vout, None, None)
                };
                // ---- Accept longest prefix (exact argmax by default, or opt-in relaxed greedy). ----
                let (mut nacc, mut bonus) = if let Some((na, bn)) = relax_res {
                    (na, bn)
                } else {
                    let mut na = 0usize;
                    while na < v_drafts && preds[na] == drafts[na] { na += 1; }
                    (na, preds[na])
                };
                if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                    if let Some(pos) = drafts[..nacc].iter().position(|&t| t == dt) {
                        nacc = pos;
                        bonus = dt;
                    }
                }
                {
                    let mut chain_em = Vec::with_capacity(nacc + 1);
                    chain_em.extend_from_slice(&drafts[..nacc]);
                    chain_em.push(bonus);
                    let stop_n = df2_stop_emit_len(&chain_em, generated, max_new, &eos, min_new, ignore_eos);
                    if stop_n >= 1 && stop_n <= nacc {
                        bonus = drafts[stop_n - 1];
                        nacc = stop_n - 1;
                    }
                }
                if conf_probs.is_some() {
                    self.dwarp_note_step(DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false, eff_block, false);
                }
                // ---- Zero-checkpoint read-only GDN commit/defer (or legacy rollback). ----
                self.commit_gdn_chain_step(phys, main_pos, nacc, verify_input.len(), snapshot, use_gdn_ro, false);

                // ---- PLAN/25 Phase 0: the LOGGING-ONLY MTP chain (coverage capture, dump-only). ----
                let mut cov_mtp_sets: Option<(Vec<u32>, Vec<f32>)> = None;
                if cov_on {
                    let (kc, vc, qsa) = self.mtp_slot_ptrs(phys);
                    let cur_ptr = *self.mtp_cur_hidden.as_ref().unwrap().device_ptr();
                    self.gpu.copy_hidden_col(cur_ptr, &self.mtp_h_prev[phys], 0);
                    let mut cur_tok = committed_tok as i32;
                    let mut dpos = main_pos - 1;
                    let mut mids = Vec::with_capacity(7 * 8);
                    let mut mlog = Vec::with_capacity(7 * 8);
                    for _ in 0..7 {
                        let m = self.gpu.mtp_draft_step_qsa(
                            &mut self.pool, self.mtp_cur_hidden.as_ref().unwrap(), cur_tok, dpos,
                            kc, vc, qsa, kv_stride);
                        self.gpu.copy_hidden_col(cur_ptr, &m, 0);
                        self.pool.release_bf16(m, h);
                        cur_tok = self.gpu.argmax_hidden(&mut self.pool, self.mtp_cur_hidden.as_ref().unwrap()) as i32;
                        for (t, v) in self.gpu.topk_hidden_kv(&mut self.pool, self.mtp_cur_hidden.as_ref().unwrap(), 8) {
                            mids.push(t); mlog.push(v);
                        }
                        dpos += 1;
                    }
                    cov_mtp_sets = Some((mids, mlog));
                    let n_rp = nacc + 1;
                    let rp_hidden = self.pool.get_bf16(h * n_rp);
                    let rp_ptr = *rp_hidden.device_ptr();
                    let mut rp_toks: Vec<u32> = Vec::with_capacity(n_rp);
                    self.gpu.copy_hidden_col(rp_ptr, &self.mtp_h_prev[phys], 0);
                    rp_toks.push(committed_tok);
                    self.gpu.copy_hidden_cols(rp_ptr + (h * 2) as u64, &vout, 0, nacc);
                    for k in 1..=nacc { rp_toks.push(drafts[k - 1]); }
                    self.gpu.mtp_reprime_qsa(&mut self.pool, &rp_hidden, &rp_toks, main_pos - 1, kc, vc, qsa, kv_stride);
                    self.pool.release_bf16(rp_hidden, h * n_rp);
                    self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &vout, nacc);
                }
                {
                    let hd_stage = self.gpu.hidraft_stage_ptr();
                    let df2 = self.df2.as_mut().unwrap();
                    if let Some((sp, ps)) = hd_stage {
                        let cols: Vec<usize> = (0..=nacc).collect();
                        df2.commit_hidraft_page_scores(sp, ps, &cols);
                    }
                    df2.sync_staging_from_sink().expect("df2 sync staging");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * verify_input.len());
                (preds, verify_input.len(), v_drafts, nacc, bonus, drafts[..nacc].to_vec(), false, (cov_tgt, cov_mtp_sets).into())
            }
        } };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;
        let (cov_tgt, cov_mtp_sets) = match cov_tgt {
            Some((ct, cm)) => (ct, cm),
            None => (None, None),
        };

        // ---- Emit accepted drafts + bonus, honoring EOS and max_new (the mtp_lane_step rule:
        // ---- the budget check belongs on the drafts too). ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for &d in &accepted_toks {
            if generated + new_toks.len() >= max_new { break; }
            new_toks.push(d);
            if eos.contains(&d) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
        }
        if !hit_eos && generated + new_toks.len() < max_new {
            new_toks.push(bonus);
            if eos.contains(&bonus) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; }
        }
        let emit_count = new_toks.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&accepted_toks);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &new_toks {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            if !finished {
                lane.last_tok = bonus;
                lane.pos = main_pos + nacc + 1;
                let ct_ref = auto_cands.as_deref().or_else(|| full_out.as_ref().map(|o| o.candidates.as_slice()));
                lane.df2_carry_tail = if b_rescued {
                    Vec::new()
                } else {
                    dwarp_carry_tail_for_step(
                        &drafts, nacc, bonus, ct_ref, None, crate::dflash2::selector_top_k())
                };
                lane.df2_burst_b16 = dwarp_next_burst_b16(was_b16, nacc, conf_probs.as_deref(), cal_scale, action);
            } else {
                lane.last_tok = *new_toks.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
                lane.df2_carry_tail.clear();
                lane.df2_burst_b16 = false;
            }
        }

        // ---- S5F3 dump record (dump-only; the staging readback is stream-ordered after the
        // ---- verify's capture D2Ds — the verify synced before returning). ----
        if let Some(d) = self.step_dump.as_mut() {
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_width, &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            // S5F3 deep-copy-clone check: the ROUND's staging vs the SINK's staging (step 0)
            if self.df2_stat_steps == 0 {
                if let Some(df2) = self.df2.as_mut() {
                    if let Ok(rs) = df2.dump_staging() {
                        let sink_f: Vec<f32> = staging.iter().map(|x| x.to_f32()).collect();
                        let mut nd = 0.0f64; let mut dd = 0.0f64;
                        for i in 0..rs.len().min(sink_f.len()) {
                            let a = rs[i] as f64; let b = sink_f[i] as f64;
                            nd += (a - b) * (a - b); dd += b * b;
                        }
                        eprintln!("[df2-dump] STAGING CHECK step0: round-vs-sink relL2 {:.4e} (round[0..4]={:?} sink[0..4]={:?})",
                                 (nd / dd.max(1e-30)).sqrt(), &rs[..4], &sink_f[..4]);
                    }
                }
            }
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: true, realq: false,
                drafts: drafts.clone(), p_draft: Vec::new(),
                resid: preds[..7.min(preds.len())].to_vec(), bonus,
                nacc, emitted: emit_count, q_rows: vec![1.0; crate::dflash2::levels()],
                candidates: full_out.as_ref().map(|o| o.candidates.clone()).unwrap_or_default(),
                cand_q: Vec::new(),
                unary: full_out.as_ref().map(|o| o.unary.clone()).unwrap_or_default(),
                scores: full_out.as_ref().map(|o| o.scores.clone()).unwrap_or_default(),
                top20: Vec::new(), tap_ck: ck,
                hfinal_written: full_out.is_some() && self.df2_stat_steps
                    < crate::dflash2::stepdump::RAW_STEPS as u64,
                // PLAN/25 Phase 0: the target-side coverage readback + the logging-only MTP
                // chain's top-8 per position (the union instrument).
                tgt_ids: cov_tgt.as_ref().map(|(a, ..)| a.clone()).unwrap_or_default(),
                tgt_logit: cov_tgt.as_ref().map(|(_, b, ..)| b.clone()).unwrap_or_default(),
                tgt_p1: cov_tgt.as_ref().map(|(.., c, _)| c.clone()).unwrap_or_default(),
                tgt_margin: cov_tgt.as_ref().map(|(.., e)| e.clone()).unwrap_or_default(),
                mtp_ids: cov_mtp_sets.as_ref().map(|(a, _)| a.clone()).unwrap_or_default(),
                mtp_logit: cov_mtp_sets.as_ref().map(|(_, b)| b.clone()).unwrap_or_default(),
            };
            let hf = full_out.as_ref().map(|o| o.h_final.as_slice());
            d.record_df2(&rec, hf);
            // S5F3 ring rows (first RING_STEPS steps): ctx rows near C + the injected span.
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        // ---- Telemetry (df2-specific; the MTP policy's hazard curve stays MTP-only). ----
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            let step_ms = step_t0.elapsed().as_secs_f32() * 1e3;
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       drafts={:?} preds={:?} round={round_ms:.1}ms verify={verify_ms:.1}ms step={step_ms:.1}ms",
                      &drafts[..drafts.len().min(4)], &preds[..preds.len().min(4)]);
        }
        // DF2_CARRY: the ring now reflects THIS slot's committed prefix up to the lane's frontier
        // (`nprev` = the whole committed sequence: prompt + emitted). Record it so the next request
        // that reuses this slot's prefix can carry the ring. Twin of the DSpark
        // `slot_dspark_len` write in `dspark_lane_step`.
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;
        if self.df2_stat_steps % 50 == 0 {
            let acc = if self.df2_stat_drafts > 0 {
                self.df2_stat_accepted as f64 / self.df2_stat_drafts as f64 * 100.0
            } else { 0.0 };
            eprintln!("[df2] steps={} drafts={} accepted={:.1}% emitted={} tok/step={:.3}",
                      self.df2_stat_steps, self.df2_stat_drafts, acc,
                      self.df2_stat_emitted,
                      self.df2_stat_emitted as f64 / self.df2_stat_steps as f64);
        }
        // FIX1 #76 (B31's lesson, applied to the DF2 chain): publish EVERY step. The old
        // publish-inside-the-%50-guard left velogb10_spec_* at 0 for any request that finished
        // under 50 steps — exactly the owner-posture report (DFlash2 row-9 flags, b==1, ~30
        // steps). A handful of Relaxed stores against a ~70 ms step; the log cadence is unchanged.
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        finished
    }

    /// One DFlash2 speculative step for a SAMPLING lane (temperature > 0): the SAME 7 greedy
    /// drafts from the round, verified with `verify_forward_sample` under qprobs = 1.0 (S3T2 b1 —
    /// the engine's existing sampled-lane pattern; the selector-temperature lever is CLOSED, so no
    /// sampled-selector path is built), accepted by speculative rejection sampling (Leviathan et
    /// al. 2023: accept with prob min(1, p(x)/q(x)) = p(x) since q = 1; else emit the residual).
    /// Distribution-exact by construction; gated by the DFlash2 chi-square probe.
    pub(super) fn df2_lane_step_sample(&mut self, i: usize) -> bool {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let temperature = self.lanes[i].as_ref().unwrap().temperature;
        let top_k = self.lanes[i].as_ref().unwrap().top_k;
        let top_p = self.lanes[i].as_ref().unwrap().top_p;
        let min_p = self.lanes[i].as_ref().unwrap().min_p;
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        // All RNG for this step derives from one key (device column seeds + host accept draws,
        // domain-separated); the lane key advances exactly once per step.
        let step_key = self.lanes[i].as_ref().unwrap().seed;
        if self.cov_trace || !self.gpu.gdn_forest_replay_enabled() {
            self.gpu.flush_gdn_journal_slots(&mut self.state, &[phys]);
        }

        // ---- Draft: the S4F round (same as the greedy lane). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let (drafts, full_out, conf_probs, auto_cands): (Vec<u32>, Option<crate::dflash2::round::Df2RoundOut>, Option<Vec<f32>>, Option<Vec<u32>>) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(temperature, top_p, &carry_tail);
            let (toks, fo) = if dump_on {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                let o = df2.draft_round_full(committed_tok).expect("df2 draft_round_full");
                (o.tokens.clone(), Some(o))
            } else if df2.round_graph.is_some() {
                (df2.draft_round_graph(committed_tok).expect("df2 draft_round_graph"), None)
            } else {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
                (df2.draft_round_dev(committed_tok).expect("df2 draft_round"), None)
            };
            let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                df2.dwarp_conf_probs()
            } else {
                None
            };
            let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto && fo.is_none() {
                df2.candidate_table().ok()
            } else {
                None
            };
            (toks, fo, cp, ac)
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Build verify input (adaptive via conf_head when enabled) + per-column device seeds. ----
        let cal_scales = self.dwarp_cal_scales();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let m_ver = match &conf_probs {
            Some(cp) => match dwarp_pick_action_prof_budgeted(
                cp, crate::dflash2::block(), cost_prof, eff_pos,
                false, 0.0, 0.0, &cal_scales, false, moe_bgt, relax_on,
            ) {
                DwarpAction::Chain(m) => m,
                DwarpAction::Tree2 { n, .. } => n,
            },
            None => 1 + drafts.len(),
        };
        let bitwise = crate::numerics::numerics_bitwise();
        let mut v_drafts = (m_ver - 1).min(drafts.len());
        if bitwise && self.gpu.kv_sealkv() {
            v_drafts = v_drafts.min(sealkv_bitwise_max_cols(main_pos).saturating_sub(1));
        }
        let mut verify_input = Vec::with_capacity(1 + v_drafts);
        verify_input.push(committed_tok);
        verify_input.extend_from_slice(&drafts[..v_drafts]);
        // NUMERICS-BITWISE: row j draws identically to plain decode of token `generated + j`
        // (key advanced j times with RNG_DOM_SAMPLE), and the kernel samples every row from the
        // full p_j (leaf draft u32::MAX): coupled_accept below then emits the plain stream.
        let verify_seeds: Vec<u32> = if bitwise {
            let mut k = step_key;
            (0..verify_input.len()).map(|_| {
                let s = rng_u32(k, RNG_DOM_SAMPLE, 0);
                k = splitmix64(k);
                s
            }).collect()
        } else {
            (0..verify_input.len()).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect()
        };
        let kernel_drafts: Vec<u32> = if bitwise { vec![u32::MAX; v_drafts] } else { drafts[..v_drafts].to_vec() };
        let qprobs: Vec<f32> = vec![1.0; v_drafts];   // greedy draft = point mass (S3T2 b1)

        // ---- Verify with stochastic output (Sun Alg. 2 block verify / opt-in fast, or spec_verify_b). ----
        let use_gdn_ro = !self.cov_trace && self.gpu.gdn_forest_replay_enabled();
        let penalty = self.make_penalty_drafts(i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
        let verify_t0 = std::time::Instant::now();
        let mut t20: Vec<u64> = Vec::new();
        let (vsample, vout) = if use_gdn_ro {
            self.gpu.verify_forward_sample_ro(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &kernel_drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds, None)
        } else {
            self.gpu.verify_forward_sample(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &kernel_drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds,
                if self.cov_trace { Some(&mut t20) } else { None })
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Speculative rejection sampling accept loop (Sun Alg. 2 block verify / opt-in fast, or q = 1 token). ----
        let mut nacc = 0usize;
        let mut emitted: Vec<u32> = Vec::with_capacity(verify_input.len());
        if bitwise {
            // Coupled acceptance: x_j ~ p_j (resid_tok of leaf column); accept draft iff draft == x_j.
            let (e, na) = coupled_accept(&drafts[..v_drafts], &vsample.resid_tok, vsample.bonus_tok);
            emitted = e;
            nacc = na;
        } else if let Some((na, bn)) = vsample.block_result {
            emitted.extend_from_slice(&drafts[..na]);
            emitted.push(bn);
            nacc = na;
        } else {
            let mut rejected = false;
            for j in 0..v_drafts {
                let ru = rng_uniform(step_key, RNG_DOM_ACCEPT, j);
                if ru < vsample.p_of_draft[j] {
                    emitted.push(drafts[j]);
                    nacc += 1;
                } else {
                    emitted.push(vsample.resid_tok[j]);
                    rejected = true;
                    break;
                }
            }
            if !rejected { emitted.push(vsample.bonus_tok); }
        }
        if conf_probs.is_some() {
            self.dwarp_note_step(
                DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false,
                crate::dflash2::block(), false);
        }

        if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
            if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                if pos < nacc {
                    nacc = pos;
                    emitted.truncate(pos + 1);
                }
            }
        }

        // ---- Zero-checkpoint read-only GDN commit/defer (or legacy rollback). ----
        self.commit_gdn_chain_step(phys, main_pos, nacc, verify_input.len(), snapshot, use_gdn_ro, false);
        // ---- Inject the accepted span's taps (same as the greedy lane). ----
        {
            let hd_stage = self.gpu.hidraft_stage_ptr();
            let df2 = self.df2.as_mut().unwrap();
            if let Some((sp, ps)) = hd_stage {
                let cols: Vec<usize> = (0..=nacc).collect();
                df2.commit_hidraft_page_scores(sp, ps, &cols);
            }
            // S5F3 fix: copy the sink's LIVE staging into the round before the inject (the
            // attach-time deep copy never saw the trunk's captures — the draft-parity root
            // cause). The verify synced the capture before returning.
            df2.sync_staging_from_sink().expect("df2 sync staging");
            df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
        }
        self.pool.release_bf16(vout, h * verify_input.len());


        // ---- Emit accepted tokens + replacement/bonus, honoring EOS and max_new. ----
        let mut hit_eos = false;
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        for &t in &emitted {
            to_emit.push(t);
            if eos.contains(&t) && crate::request_opts::eos_stop_allowed(generated + to_emit.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
            if generated + to_emit.len() >= max_new { break; }
        }
        let emit_count = to_emit.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&drafts[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &to_emit {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            // NUMERICS-BITWISE: key advances once per EMITTED token, matching plain decoding.
            lane.seed = if bitwise {
                (0..emit_count).fold(step_key, |k, _| splitmix64(k))
            } else {
                splitmix64(step_key)
            };
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
            let ct_ref = auto_cands.as_deref().or_else(|| full_out.as_ref().map(|o| o.candidates.as_slice()));
            lane.df2_carry_tail = if !finished {
                dwarp_carry_tail_for_step(&drafts, nacc, lane.last_tok, ct_ref, None, crate::dflash2::selector_top_k())
            } else { Vec::new() };
        }

        // ---- S5F3 dump record (dump-only; the staging + t20 readbacks are stream-ordered
        // ---- after the verify — it synced before returning). ----
        if let Some(d) = self.step_dump.as_mut() {
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_input.len(), &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            if self.df2_stat_steps == 0 {
                if let Some(df2) = self.df2.as_mut() {
                    if let Ok(rs) = df2.dump_staging() {
                        let sink_f: Vec<f32> = staging.iter().map(|x| x.to_f32()).collect();
                        let mut nd = 0.0f64; let mut dd = 0.0f64;
                        for i in 0..rs.len().min(sink_f.len()) {
                            let a = rs[i] as f64; let b = sink_f[i] as f64;
                            nd += (a - b) * (a - b); dd += b * b;
                        }
                        eprintln!("[df2-dump] STAGING CHECK step0 (sample lane): round-vs-sink relL2 {:.4e} (round[0..4]={:?} sink[0..4]={:?})",
                                 (nd / dd.max(1e-30)).sqrt(), &rs[..4], &sink_f[..4]);
                    }
                }
            }
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: false, realq: false,
                drafts: drafts.clone(), p_draft: vsample.p_of_draft.clone(),
                resid: vsample.resid_tok.clone(), bonus: vsample.bonus_tok,
                nacc, emitted: emit_count, q_rows: vec![1.0; crate::dflash2::levels()],
                candidates: full_out.as_ref().map(|o| o.candidates.clone()).unwrap_or_default(),
                cand_q: Vec::new(),
                unary: full_out.as_ref().map(|o| o.unary.clone()).unwrap_or_default(),
                scores: full_out.as_ref().map(|o| o.scores.clone()).unwrap_or_default(),
                top20: std::mem::take(&mut t20), tap_ck: ck,
                hfinal_written: full_out.is_some() && self.df2_stat_steps
                    < crate::dflash2::stepdump::RAW_STEPS as u64,
                // PLAN/25 Phase 0 fields: the greedy-lane coverage readback and the logging-only
                // MTP chain don't run on the sampled lanes (the sample lane's distribution-side
                // table is `top20`; the temp-0.7 union uses the per-source marginals).
                tgt_ids: Vec::new(), tgt_logit: Vec::new(), tgt_p1: Vec::new(),
                tgt_margin: Vec::new(), mtp_ids: Vec::new(), mtp_logit: Vec::new(),
            };
            let hf = full_out.as_ref().map(|o| o.h_final.as_slice());
            d.record_df2(&rec, hf);
            // S5F3 ring rows (first RING_STEPS steps): ctx rows near C + the injected span.
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        // DF2_CARRY: bind the ring to this slot's frontier (twin of the greedy lane's write).
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;

        // FIX1 #76 (sampled lanes): the greedy lane's watermark publish, applied here too. The
        // owner-posture request class (sampled + thinking, b==1) rides THIS function — before
        // this, its rounds bumped the df2 stats but never reached /metrics, so a DF2 chain
        // serving every step still read as zero engagement (ISSUES #76's exact case).
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        // P2 Phase A finding: the sampled-greedy lane (temp>0 + Code) had NO [df2-step] line —
        // the step tables silently dropped every code-class step. Same format as the greedy lane.
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       round={round_ms:.1}ms verify={verify_ms:.1}ms step={:.1}ms",
                      step_t0.elapsed().as_secs_f32() * 1e3);
        }
        finished
    }

    /// S5F2 L2 — the REAL-Q DFlash2 lane (--spec-source dflash2-rq): the sampled selector path
    /// (`Df2Round::draft_round_dev_sample` — the SGLang `CandidateSelector.sample_path`
    /// multinomial at the request temperature) verified under the real-q rejection-sampling
    /// criterion `u·q < p` (q = the drawn candidate's selector probability) with the EXACT
    /// relu(p−q) residual (the SGLang `speculative_sampling_classic_kernel` semantics). With a
    /// valid proposal q and the exact residual the emitted distribution is exactly the target p
    /// — the L2 chi-square gate's contract. Distribution-exact by construction; gated by
    /// `--bench-df2-sample-realq`.
    pub(super) fn df2_lane_step_sample_rq(&mut self, i: usize) -> bool {
        self.df2_lane_step_sample_rq_impl(i, false)
    }

    /// Wave D2: `df2_lane_step_sample_rq` with optional `force_tree` for `SpecSource::DFlash2Tree`
    /// at `T > 0` (exact 2-branch without-replacement Pivot-Tree via `verify_forward_sample_rq_tree2_dev`).
    pub(super) fn df2_lane_step_sample_rq_impl(&mut self, i: usize, force_tree: bool) -> bool {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let temperature = self.lanes[i].as_ref().unwrap().temperature;
        let top_k = self.lanes[i].as_ref().unwrap().top_k;
        let top_p = self.lanes[i].as_ref().unwrap().top_p;
        let min_p = self.lanes[i].as_ref().unwrap().min_p;
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let carry_tail: Vec<u32> = self.lanes[i].as_ref().unwrap().df2_carry_tail.clone();
        let was_b16: bool = self.lanes[i].as_ref().unwrap().df2_burst_b16;
        let step_key = self.lanes[i].as_ref().unwrap().seed;

        // ---- Draft: SAMPLED selector path (Dual-Block B=8/B=16 + Conditional edit_proj CUDA graphs). ----
        let step_t0 = std::time::Instant::now();
        let dump_on = self.cov_trace;   // op-sequence gate: must match across TP ranks
        let need_full_cand = dump_on || self.step_dump.is_some();
        let sel_k = crate::dflash2::selector_top_k();
        let req_eff_block = if crate::dflash2::block() >= 16
            && crate::dflash2::dwarp_dual_block_enabled()
            && !need_full_cand
            && self.df2.as_ref().is_some_and(|d| d.has_dual_b8())
            && !was_b16
        {
            8
        } else {
            crate::dflash2::block()
        };
        let sel_seeds: Vec<u32> = (0..crate::dflash2::levels()).map(|j| rng_u32(step_key, RNG_DOM_DF2_SEL, j)).collect();
        let (drafts, q_rows, l0_tok, l0_q, carry_cand_tok, carry_cand_q, carry_cand_k, full_cand, conf_probs, walk_out_ptrs, has_pass2) = {
            let df2 = self.df2.as_mut().unwrap();
            assert_eq!(df2.nprev(), main_pos,
                "df2 ring nprev {} != lane pos {} (ring stale or unprimed)", df2.nprev(), main_pos);
            df2.set_dwarp_cond(temperature, top_p, &carry_tail);
            if df2.round_graph_sample.is_none() {
                df2.refresh_block_pos().expect("df2 refresh_block_pos");
            }
            let ptrs = df2.walk_out_ptrs();
            let hp2 = crate::dflash2::dwarp_tree_pass2_enabled() && df2.has_pass2_b4();
            if !need_full_cand {
                let lean = df2.draft_round_dev_sample_lean_ex(
                    committed_tok, &sel_seeds, temperature, top_k, top_p, min_p, req_eff_block)
                    .expect("df2 sampled draft round lean");
                let cp = if crate::dflash2::dwarp_adapt_enabled() { lean.conf_probs } else { None };
                (lean.tokens, lean.q_rows, lean.l0_tok, lean.l0_q, lean.top4_tok, lean.top4_q, 4usize, None, cp, ptrs, hp2)
            } else {
                let out = df2.draft_round_dev_sample_full(committed_tok, &sel_seeds, temperature, top_k, top_p, min_p)
                    .expect("df2 sampled draft round");
                let cp = if crate::dflash2::dwarp_adapt_enabled() && !dump_on {
                    df2.dwarp_conf_probs()
                } else {
                    None
                };
                let l0t = out.cand_tok[..sel_k.min(out.cand_tok.len())].to_vec();
                let l0q = out.cand_q[..sel_k.min(out.cand_q.len())].to_vec();
                (out.tokens, out.q_rows, l0t, l0q, out.cand_tok.clone(), out.cand_q.clone(), sel_k,
                 Some((out.cand_tok, out.cand_q)), cp, ptrs, hp2)
            }
        };
        let eff_l = drafts.len();
        let eff_block = eff_l + 1;
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Select verify action (Chain M or CUDA-graphed 2-branch Pivot-Tree, SPMD-identical). ----
        // CRITICAL LOSSLESSNESS INVARIANT (T > 0): `action` MUST depend ONLY on pre-draft state
        // `(conf_probs[0], q_0(·))`, NEVER on the realized sampled drafts `(A1, X_2..X_L)` or
        // post-draft `conf_probs[1..]`. Using `pre_draft_root_stats(l0_q)` guarantees `rem_q > 0`
        // for EVERY realization of `A1` whenever `Tree2` is selected, keeping BOTH Sun Alg. 2 block
        // verify (`Chain`) and 2-stage without-replacement rejection sampling (`Tree2`) 100% exact!
        let a1 = drafts[0];
        let q_a1 = q_rows[0];
        let mut rem_q = 0.0f32;
        for k in 0..sel_k.min(l0_tok.len()).min(l0_q.len()) {
            if l0_tok[k] != a1 {
                rem_q += l0_q[k];
            }
        }
        let (pre_p1_max, pre_rem_q, pre_max_alt_q) = pre_draft_root_stats(&l0_q, sel_k);
        let pre_conf_probs = conf_probs.as_deref().map(pre_draft_conf_profile);
        let allow_tree2 = crate::dflash2::dwarp_tree_adapt_enabled()
            && !dump_on
            && self.step_dump.is_none()
            && pre_p1_max <= 0.90
            && pre_rem_q >= 0.08
            && pre_max_alt_q >= 0.08
            && drafts.len() >= 4;
        let cal_scale = self.dwarp_cal_scale();
        let cal_scales = self.dwarp_cal_scales();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
            main_pos.min(self.gpu.qsa_limit())
        } else {
            main_pos
        };
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let moe_bgt = self.gpu.moe_budget_c1();
        let action = if force_tree && !dump_on && self.step_dump.is_none()
            && pre_p1_max <= 0.98 && pre_rem_q >= 0.02 && pre_max_alt_q > 0.0 && drafts.len() >= 4
        {
            let a_len = drafts.len().min(10).max(2);
            let b_len = (15usize.saturating_sub(1 + a_len)).min(4).max(2);
            if 1 + a_len + b_len <= 15 {
                DwarpAction::Tree2 { n: 1 + a_len + b_len, a_len }
            } else {
                DwarpAction::Chain(1 + drafts.len())
            }
        } else {
            match &pre_conf_probs {
                Some(cp) => dwarp_pick_action_prof_budgeted(
                    cp, eff_block, cost_prof, eff_pos,
                    allow_tree2 && !relax_on, pre_rem_q, pre_max_alt_q, &cal_scales, has_pass2,
                    moe_bgt, relax_on,
                ),
                None => DwarpAction::Chain(1 + drafts.len()),
            }
        };

        let verify_t0 = std::time::Instant::now();
        let mut t20: Vec<u64> = Vec::new();
        let eps = 1e-12f32;

        let (ctree_mode, ctree_nodes_cfg, ctree_beam) = df2_ctree_cfg();
        let ctree_max_n = self.max_verify_live.min(32).min(kv_stride.saturating_sub(main_pos + 2));
        let action_n = match action {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        // CRITICAL LOSSLESSNESS INVARIANT (T > 0): `action_n`, `ctree_n_req`, and `use_ctree`
        // depend ONLY on pre-draft state (`pre_conf_probs`, `pre_p1_max`, `pre_rem_q`), NEVER on
        // realized draft tokens!
        let high_sm = crate::gpu::is_high_sm_gpu();
        let ctree_n_req = if ctree_nodes_cfg > 0 {
            ctree_nodes_cfg.min(ctree_max_n)
        } else if high_sm {
            action_n.clamp(10, 12).min(ctree_max_n)
        } else {
            action_n.clamp(5, eff_block.max(8)).min(ctree_max_n)
        };
        let ctree_sealkv_ok = !(crate::numerics::numerics_bitwise() && self.gpu.kv_sealkv())
            || ctree_n_req <= sealkv_bitwise_max_cols(main_pos);
        let use_ctree = !dump_on
            && !self.cov_trace
            && self.step_dump.is_none()
            && !relax_on
            && ctree_sealkv_ok
            && ctree_n_req >= 4
            && drafts.len() >= 2
            && match ctree_mode {
                CTreeMode::On => true,
                CTreeMode::Auto => high_sm && ctree_n_req >= 6,
                CTreeMode::Off => false,
            };

        let (verify_width, v_drafts, nacc, emitted, b_rescued, dump_vsample) = if use_ctree {
            let n_req = ctree_n_req;
            let tree_seed = rng_u32(step_key, RNG_DOM_DF2_TREE_B1, 1);
            let tree = self.df2.as_mut().unwrap()
                .build_ctree_from_pass1(
                    committed_tok, eff_block, n_req, ctree_beam,
                    temperature, top_k, top_p, min_p, tree_seed,
                )
                .expect("df2 build_ctree_from_pass1 sampled");
            let n = tree.tokens.len();
            if n > crate::dflash2::block() && self.df2_sink_tree.is_none() {
                let ws = std::sync::Arc::new(crate::dflash2::capture::Df2TapSink::new_cols(
                    self.gpu.dev(), crate::gpu::MAX_VERIFY));
                self.gpu.set_df2_capture_tree(ws.clone());
                self.df2_sink_tree = Some(ws);
            }
            let mut topo = self.gpu.topo_from_parent(&tree.parent, main_pos);
            topo.slot = Some(vec![phys as i32; n]);
            topo.col_pos_start = Some(vec![main_pos as i32; n]);
            topo.gdn_ro = self.gpu.gdn_forest_replay_enabled();
            if !topo.gdn_ro {
                self.gpu.flush_gdn_journal_slots(&mut self.state, &[phys]);
            }
            let penalty = self.make_penalty_ctree(
                i, &tree.tokens, &tree.parent, rep_pen, presence_pen, freq_pen, has_penalty);
            let (dist_packed, dist_n) = self.gpu.verify_forward_ctree_dist(
                &mut self.pool, &tree.tokens, &mut self.state, kv_stride, main_pos,
                Some(snapshot), penalty, &topo, temperature, top_k, top_p, min_p,
            );
            let (mut path, mut emitted, took_alt) = crate::dflash2::round::verify_ctree_exact(
                &tree, &dist_packed, &dist_n, temperature,
                |depth, ci| {
                    if ci == 99 {
                        rng_uniform(step_key, RNG_DOM_VERIFY, depth)
                    } else {
                        rng_uniform(step_key, RNG_DOM_ACCEPT, depth * 16 + ci)
                    }
                },
            );
            if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                    if pos + 1 < emitted.len() {
                        emitted.truncate(pos + 1);
                        path.truncate(pos + 1);
                    }
                }
            }
            let stop_n = df2_stop_emit_len(&emitted, generated, max_new, &eos, min_new, ignore_eos);
            if stop_n >= 1 && stop_n < emitted.len() {
                emitted.truncate(stop_n);
                path.truncate(stop_n);
            }
            let nacc = path.len() - 1;
            let leaf = *path.last().unwrap();
            if conf_probs.is_some() {
                self.dwarp_note_step(DwarpAction::Tree2 { n, a_len: tree.max_depth.min(n - 1) },
                    conf_probs.as_deref(), nacc, took_alt, eff_block, false);
            }
            let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
            if self.gpu.gdn_forest_replay_enabled() {
                self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, snapshot, false);
            } else {
                if leaf != n - 1 {
                    self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                }
                self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
            }
            {
                let sink = if n > crate::dflash2::block() {
                    self.df2_sink_tree.as_ref().expect("df2 sink tree")
                } else {
                    self.df2_sink.as_ref().expect("df2 sink")
                };
                let hd_stage = self.gpu.hidraft_stage_ptr();
                let df2 = self.df2.as_mut().unwrap();
                if let Some((sp, ps)) = hd_stage {
                    df2.commit_hidraft_page_scores(sp, ps, &path);
                }
                df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide ctree");
                df2.inject_dev(nacc + 1, None).expect("df2 inject_dev ctree");
            }
            (n, n - 1, nacc, emitted, took_alt, None)
        } else { match action {
            DwarpAction::Tree2 { n, a_len } => {
                let b_len = n - 1 - a_len;
                let b_cont = b_len - 1;
                // Draw B1 WITHOUT REPLACEMENT from q^(1)_{A1}(v) = q_0(v) / rem_q (v != A1).
                let u_b1 = rng_uniform(step_key, RNG_DOM_DF2_TREE_B1, 0) * rem_q;
                let mut acc = 0.0f32;
                let mut b1_tok = 0u32;
                let mut b1_q0 = 0.0f32;
                let mut last_valid = None;
                for k in 0..sel_k.min(l0_tok.len()).min(l0_q.len()) {
                    let t = l0_tok[k];
                    let q = l0_q[k];
                    if t == a1 || q <= 0.0 { continue; }
                    last_valid = Some((t, q));
                    acc += q;
                    if u_b1 < acc { b1_tok = t; b1_q0 = q; break; }
                }
                if b1_q0 <= 0.0 {
                    if let Some((t, q)) = last_valid { b1_tok = t; b1_q0 = q; }
                }
                let q1_b1 = (b1_q0 / rem_q.max(eps)).min(1.0);

                // Branch-B continuation: Real Pass-2 tiny B=4 graph (`--df2-tree-pass2 on`) or
                // Pass-1 reuse selector walk (`--df2-tree-pass2 off`), writing into dedicated walk_b_*.
                let b_seeds: Vec<u32> = (0..b_cont).map(|k| rng_u32(step_key, RNG_DOM_DF2_TREE_SELB, k)).collect();
                let (b_toks, b_q_rows, walk_b_ptrs, b_src_off) = {
                    let df2 = self.df2.as_mut().unwrap();
                    if has_pass2 {
                        let (bt, bq) = df2.pass2_branch_b_sample(
                            committed_tok, b1_tok, &b_seeds, temperature, top_k, top_p, min_p)
                            .expect("df2 pass2_branch_b_sample");
                        (bt, bq, df2.walk_b_ptrs(), 2usize)
                    } else {
                        let (bt, bq) = df2.walk_branch_b_sample_lean(
                            b1_tok, &b_seeds, temperature, top_k, top_p, min_p)
                            .expect("df2 walk_branch_b_sample_lean");
                        (bt, bq, df2.walk_b_ptrs(), b_cont)
                    }
                };

                let mut tokens = Vec::with_capacity(n);
                tokens.push(committed_tok);
                tokens.extend_from_slice(&drafts[..a_len]);
                tokens.push(b1_tok);
                tokens.extend_from_slice(&b_toks[..b_cont]);

                let mut col_drafts = vec![-1i32; n];
                for j in 0..a_len { col_drafts[j] = drafts[j] as i32; }
                // col_drafts[a_len] == -1 (Branch-A leaf bonus)
                for k in 0..b_cont { col_drafts[1 + a_len + k] = b_toks[k] as i32; }
                // col_drafts[n - 1] == -1 (Branch-B leaf bonus)

                // Zero-bounce GPU-direct sv_cand pack for both Branch A (0..a_len) and Branch B (1+a_len..n-1).
                self.gpu.pack_sv_cand_from_df2(0, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, a_len, sel_k);
                self.gpu.pack_sv_cand_from_df2(1 + a_len, walk_b_ptrs.0, walk_b_ptrs.1, b_src_off, b_cont, sel_k);

                let verify_seeds: Vec<u32> = (0..n).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
                let penalty = self.make_penalty_tree2(
                    i, &drafts[..a_len], b1_tok, &b_toks[..b_cont],
                    rep_pen, presence_pen, freq_pen, has_penalty);
                let (vtree, vout) = self.gpu.verify_forward_sample_rq_tree2_dev(
                    &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty,
                    a_len, &col_drafts, b1_tok, sel_k,
                    temperature, top_k, top_p, min_p, &verify_seeds);

                // ---- Exact 2-stage without-replacement root + branch Leviathan accept loop. ----
                let mut path: Vec<usize> = vec![0];
                let mut emitted: Vec<u32> = Vec::with_capacity(a_len.max(b_len) + 1);
                let mut b_resc = false;
                let r_a1 = if q_a1 < eps { 0.0 } else { (vtree.p_of_draft[0] / q_a1).min(1.0) };
                if rng_uniform(step_key, RNG_DOM_ACCEPT, 0) < r_a1 {
                    emitted.push(a1);
                    path.push(1);
                    let mut rejected = false;
                    for j in 1..a_len {
                        let q = q_rows[j];
                        let ratio = if q < eps { 0.0 } else { (vtree.p_of_draft[j] / q).min(1.0) };
                        if rng_uniform(step_key, RNG_DOM_ACCEPT, j) < ratio {
                            emitted.push(drafts[j]);
                            path.push(j + 1);
                        } else {
                            emitted.push(vtree.resid_tok[j]);
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected { emitted.push(vtree.resid_tok[a_len]); }
                } else {
                    let r_b1 = if q1_b1 < eps { 0.0 } else { (vtree.p_of_draft[n] / q1_b1).min(1.0) };
                    if rng_uniform(step_key, RNG_DOM_DF2_TREE_ACCB, 0) < r_b1 {
                        b_resc = true;
                        emitted.push(b1_tok);
                        path.push(1 + a_len);
                        let mut rejected = false;
                        for k in 0..b_cont {
                            let col = 1 + a_len + k;
                            let q = b_q_rows[k];
                            let ratio = if q < eps { 0.0 } else { (vtree.p_of_draft[col] / q).min(1.0) };
                            if rng_uniform(step_key, RNG_DOM_DF2_TREE_ACCB, 1 + k) < ratio {
                                emitted.push(b_toks[k]);
                                path.push(col + 1);
                            } else {
                                emitted.push(vtree.resid_tok[col]);
                                rejected = true;
                                break;
                            }
                        }
                        if !rejected { emitted.push(vtree.resid_tok[n - 1]); }
                    } else {
                        emitted.push(vtree.resid_tok[0]);
                    }
                }
                if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                    if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                        if pos + 1 < emitted.len() {
                            emitted.truncate(pos + 1);
                            path.truncate(pos + 1);
                        }
                    }
                }
                let stop_n = df2_stop_emit_len(&emitted, generated, max_new, &eos, min_new, ignore_eos);
                if stop_n >= 1 && stop_n < emitted.len() {
                    emitted.truncate(stop_n);
                    path.truncate(stop_n);
                }
                let nacc = path.len() - 1;
                let leaf = *path.last().unwrap();
                if conf_probs.is_some() {
                    self.dwarp_note_step(action, conf_probs.as_deref(), nacc, b_resc, eff_block, has_pass2);
                }
                // Compact KV on Branch-B rescue (no-op on Branch A), restore GDN/PLE, sync taps.
                let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
                self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
                if self.gpu.gdn_forest_replay_enabled() {
                    self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, snapshot, false);
                } else {
                    if leaf != n - 1 {
                        self.gpu.copy_gdn_slot(&self.state, snapshot + leaf, phys);
                    }
                    self.record_decode_ring_ckpts_path(phys, main_pos, &path, snapshot);
                }
                {
                    let sink = self.df2_sink.as_ref().expect("df2 sink");
                    let hd_stage = self.gpu.hidraft_stage_ptr();
                    let df2 = self.df2.as_mut().unwrap();
                    if let Some((sp, ps)) = hd_stage {
                        df2.commit_hidraft_page_scores(sp, ps, &path);
                    }
                    df2.sync_staging_from_wide(sink, &path).expect("df2 sync_staging_from_wide");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * n);
                (n, n - 1, nacc, emitted, b_resc, None)
            }
            DwarpAction::Chain(m_ver) => {
                let use_gdn_ro = !self.cov_trace && self.gpu.gdn_forest_replay_enabled();
                if !use_gdn_ro {
                    self.gpu.flush_gdn_journal_slots(&mut self.state, &[phys]);
                }
                let v_drafts = (m_ver - 1).min(drafts.len());
                let mut verify_input = Vec::with_capacity(1 + v_drafts);
                verify_input.push(committed_tok);
                verify_input.extend_from_slice(&drafts[..v_drafts]);
                let penalty = self.make_penalty_drafts(
                    i, &drafts[..v_drafts], rep_pen, presence_pen, freq_pen, has_penalty);
                let verify_seeds: Vec<u32> =
                    (0..verify_input.len()).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
                let (vsample, vout) = if !need_full_cand {
                    self.gpu.pack_sv_cand_from_df2(0, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, v_drafts, sel_k);
                    if use_gdn_ro {
                        self.gpu.verify_forward_sample_rq_dev_ro(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty,
                            &drafts[..v_drafts], sel_k,
                            temperature, top_k, top_p, min_p, &verify_seeds, None)
                    } else {
                        self.gpu.verify_forward_sample_rq_dev(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty,
                            &drafts[..v_drafts], sel_k,
                            temperature, top_k, top_p, min_p, &verify_seeds,
                            if self.cov_trace { Some(&mut t20) } else { None })
                    }
                } else {
                    let (cand_tok, cand_q) = full_cand.as_ref().expect("full_cand");
                    if use_gdn_ro {
                        self.gpu.verify_forward_sample_rq_ro(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty,
                            &drafts[..v_drafts], &cand_tok[..v_drafts * sel_k], &cand_q[..v_drafts * sel_k],
                            temperature, top_k, top_p, min_p, &verify_seeds, None)
                    } else {
                        self.gpu.verify_forward_sample_rq(
                            &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                            Some(snapshot), penalty,
                            &drafts[..v_drafts], &cand_tok[..v_drafts * sel_k], &cand_q[..v_drafts * sel_k],
                            temperature, top_k, top_p, min_p, &verify_seeds,
                            if self.cov_trace { Some(&mut t20) } else { None })
                    }
                };
                let (mut nacc, mut emitted) = if let Some((b_nacc, b_term)) = vsample.block_result {
                    let mut em = Vec::with_capacity(b_nacc + 1);
                    em.extend_from_slice(&drafts[..b_nacc]);
                    em.push(b_term);
                    (b_nacc, em)
                } else {
                    let mut nacc = 0usize;
                    let mut emitted: Vec<u32> = Vec::with_capacity(verify_input.len());
                    let mut rejected = false;
                    for j in 0..v_drafts {
                        let q = q_rows[j];
                        let ratio = if q < eps { 0.0 } else { (vsample.p_of_draft[j] / q).min(1.0) };
                        let ru = rng_uniform(step_key, RNG_DOM_ACCEPT, j);
                        if ru < ratio {
                            emitted.push(drafts[j]);
                            nacc += 1;
                        } else {
                            emitted.push(vsample.resid_tok[j]);
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected { emitted.push(vsample.bonus_tok); }
                    (nacc, emitted)
                };
                if let Some(dt) = self.lanes[i].as_ref().unwrap().schema_defer_tok() {
                    if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                        if pos < nacc {
                            nacc = pos;
                            emitted.truncate(pos + 1);
                        }
                    }
                }
                let stop_n = df2_stop_emit_len(&emitted, generated, max_new, &eos, min_new, ignore_eos);
                if stop_n >= 1 && stop_n <= nacc {
                    nacc = stop_n - 1;
                    emitted.truncate(stop_n);
                }
                if conf_probs.is_some() {
                    self.dwarp_note_step(DwarpAction::Chain(verify_input.len()), conf_probs.as_deref(), nacc, false, eff_block, false);
                }
                self.commit_gdn_chain_step(phys, main_pos, nacc, verify_input.len(), snapshot, use_gdn_ro, false);
                {
                    let hd_stage = self.gpu.hidraft_stage_ptr();
                    let df2 = self.df2.as_mut().unwrap();
                    if let Some((sp, ps)) = hd_stage {
                        let cols: Vec<usize> = (0..=nacc).collect();
                        df2.commit_hidraft_page_scores(sp, ps, &cols);
                    }
                    df2.sync_staging_from_sink().expect("df2 sync staging");
                    df2.inject_dev(nacc + 1, None).expect("df2 inject_dev");
                }
                self.pool.release_bf16(vout, h * verify_input.len());
                (verify_input.len(), v_drafts, nacc, emitted, false, Some(vsample))
            }
        } };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Emit accepted tokens + replacement/bonus, honoring EOS and max_new. ----
        let mut hit_eos = false;
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        for &t in &emitted {
            to_emit.push(t);
            if eos.contains(&t) && crate::request_opts::eos_stop_allowed(generated + to_emit.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
            if generated + to_emit.len() >= max_new { break; }
        }
        let emit_count = to_emit.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &to_emit {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            lane.seed = splitmix64(step_key);
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
            lane.df2_carry_tail = if !finished && !b_rescued {
                dwarp_carry_tail_for_step(&drafts, nacc, lane.last_tok, Some(&carry_cand_tok), Some(&carry_cand_q), carry_cand_k)
            } else { Vec::new() };
            lane.df2_burst_b16 = if !finished {
                dwarp_next_burst_b16(was_b16, nacc, conf_probs.as_deref(), cal_scale, action)
            } else {
                false
            };
        }

        // ---- S5F3 dump record (dump-only; staging + t20 readbacks stream-ordered after the
        // ---- verify — it synced before returning). The SAMPLED selector's q_rows + candidate
        // ---- table are the exact SGLang `sample_path` analog. ----
        if let (Some(d), Some(vsample)) = (self.step_dump.as_mut(), dump_vsample) {
            let (cand_tok, cand_q) = full_cand.unwrap_or_default();
            let staging: Vec<half::bf16> = self.df2_sink.as_ref()
                .and_then(|s| self.gpu.dev().dtoh_sync_copy(&s.staging).ok())
                .unwrap_or_default();
            d.record_span(main_pos, verify_width, &staging);
            let ck = crate::dflash2::stepdump::StepDump::tap_checksums(&staging);
            let rec = crate::dflash2::stepdump::Df2StepRec {
                step: self.df2_stat_steps, pos: main_pos, committed: committed_tok, greedy: false, realq: true,
                drafts: drafts.clone(), p_draft: vsample.p_of_draft.clone(),
                resid: vsample.resid_tok.clone(), bonus: vsample.bonus_tok,
                nacc, emitted: emit_count, q_rows,
                candidates: cand_tok, cand_q, unary: Vec::new(), scores: Vec::new(),
                top20: std::mem::take(&mut t20), tap_ck: ck, hfinal_written: false,
                // PLAN/25 Phase 0 fields (see the greedy-lane record): not captured on rq lanes.
                tgt_ids: Vec::new(), tgt_logit: Vec::new(), tgt_p1: Vec::new(),
                tgt_margin: Vec::new(), mtp_ids: Vec::new(), mtp_logit: Vec::new(),
            };
            d.record_df2(&rec, None);
            // S5F3 ring rows (first RING_STEPS steps).
            if self.df2_stat_steps < crate::dflash2::stepdump::RING_STEPS as u64 {
                let df2 = self.df2.as_mut().unwrap();
                let lo = main_pos.saturating_sub(2);
                let mut rk = Vec::new();
                let mut rv = Vec::new();
                for li in 0..crate::dflash2::n_layers() {
                    if let Ok((k, v)) = df2.dump_ring_rows(li, lo, main_pos + 8) {
                        rk.push(k); rv.push(v);
                    }
                }
                if rk.len() == crate::dflash2::n_layers() { d.record_ring_rows(self.df2_stat_steps, &rk, &rv); }
            }
        }

        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        // DF2_CARRY: bind the ring to this slot's frontier (twin of the greedy lane's write).
        if let Some(d) = self.df2.as_mut() { d.note_ring(phys); }
        self.df2_stat_steps += 1;
        self.df2_stat_drafts += v_drafts as u64;
        self.df2_stat_accepted += nacc as u64;
        self.df2_stat_emitted += emit_count as u64;

        // FIX1 #76 (sampled lanes): the greedy lane's watermark publish, applied here too. The
        // owner-posture request class (sampled + thinking, b==1) rides THIS function — before
        // this, its rounds bumped the df2 stats but never reached /metrics, so a DF2 chain
        // serving every step still read as zero engagement (ISSUES #76's exact case).
        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(self.df2_stat_steps, self.df2_stat_drafts,
                                    self.df2_stat_accepted, self.df2_stat_emitted);
        }
        if crate::opts::var(crate::opt!("df2-step-log")).is_ok() {
            eprintln!("[df2-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       round={round_ms:.1}ms verify={verify_ms:.1}ms step={:.1}ms",
                      step_t0.elapsed().as_secs_f32() * 1e3);
        }
        finished
    }

    /// Wave 3 (#3) + Cadence (`c = 2..=8`): Concurrent Multi-Lane Packed DWarp across TP=1..8 for
    /// BOTH `T > 0` (exact Leviathan real-q rejection sampling) and `T == 0` (exact greedy),
    /// including mixed-temperature batches!
    ///
    /// For `p = 2..=4`: `m_cap = min(8, MAX_VERIFY / p)` (`b=2->8, b=3->5, b=4->4`).
    /// For `p = 5..=8` (Cadence): delay-budgeted column allocation uses the full `MAX_VERIFY = 16`
    /// budget (`b=5->[4,3,3,3,3]`, `b=6->[3,3,3,3,2,2]`, `b=7->[3,3,2,2,2,2,2]`, `b=8->[2×8]`)
    /// with dynamic low-confidence (`p0*cal < 0.22`) fallback to `m_l = 1` (`v_drafts = 0`) so
    /// unused columns redistribute to higher-confidence lanes in the same verify batch.
    pub(super) fn df2_packed_step(&mut self, lane_idxs: &[usize]) -> Vec<(usize, bool)> {
        crate::tel::note_step();
        let step_t0 = std::time::Instant::now();
        let p = lane_idxs.len();
        assert!(p >= 2 && p <= 32, "df2_packed_step expects 2..=32 lanes, got {p}");
        let mv_live = self.max_verify_live;
        let m_cap_base = (mv_live / p).min(8);
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;
        let sel_k = crate::dflash2::selector_top_k();
        let cost_prof = self.gpu.dwarp_cost_profile();
        let cal_scale = self.dwarp_cal_scale();
        let cal_scales = self.dwarp_cal_scales();
        let (has_dual_b8, has_packed_b4, df2_stream, batched_b_lane, ragged_cap) = {
            let d = self.df2.as_ref().unwrap();
            (d.has_dual_b8(), d.has_packed_b4(), d.stream_raw(), d.packed_b_lane_for(p, mv_live), d.packed_ragged_cap(p, mv_live))
        };
        let use_batched_packed = ragged_cap.is_some() || batched_b_lane.is_some();
        let req_eff_block = if (m_cap_base <= 4 || p >= 5) && has_packed_b4 {
            4
        } else if crate::dflash2::block() >= 16 && has_dual_b8 {
            8
        } else {
            crate::dflash2::block()
        };

        struct PL {
            i: usize,
            phys: usize,
            committed: u32,
            main_pos: usize,
            generated: usize,
            max_new: usize,
            ignore_eos: bool,
            min_new: usize,
            greedy: bool,
            temperature: f32,
            top_k: usize,
            top_p: f32,
            min_p: f32,
            rep_pen: f32,
            presence_pen: f32,
            freq_pen: f32,
            step_key: u64,
            start: usize,
            n: usize,
            v_drafts: usize,
            eff_block: usize,
            drafts: Vec<u32>,
            q_rows: Vec<f32>,
            conf_probs: Option<Vec<f32>>,
            carry_cand_tok: Option<Vec<u32>>,
            carry_cand_q: Option<Vec<f32>>,
            carry_cand_k: usize,
        }

        // ---- Stage A: BudgetSpec ragged packed sparse multi-lane DWarp-v2 draft (1x drafter,
        //      1x sparse lm_head over sum(L_r), 0 B ring swaps) or legacy serial fallback ----
        let mut ls: Vec<PL> = Vec::with_capacity(p);
        let mut global = 0usize;
        if use_batched_packed {
            let lane_emas: Vec<f32> = lane_idxs
                .iter()
                .map(|&i| self.lanes[i].as_ref().unwrap().df2_lane_ema)
                .collect();
            let lane_ells: Vec<usize> = if let Some((max_eff_b, max_total_m)) = ragged_cap {
                let max_ell = 7usize.min(crate::dflash2::levels()).min(max_total_m);
                budgetspec_pre_draft_ragged_l(&lane_emas, max_eff_b, max_total_m, max_ell)
            } else {
                let b_lane = batched_b_lane.unwrap();
                vec![b_lane - 1; p]
            };
            struct PreLane {
                i: usize, phys: usize, committed: u32, main_pos: usize, generated: usize,
                max_new: usize, ignore_eos: bool, min_new: usize, greedy: bool,
                temperature: f32, top_k: usize, top_p: f32, min_p: f32,
                rep_pen: f32, presence_pen: f32, freq_pen: f32, step_key: u64,
                sel_seeds: Vec<u32>, carry_tail: Vec<u32>, ell_l: usize,
            }
            let pre: Vec<PreLane> = lane_idxs.iter().enumerate().map(|(ord, &i)| {
                let l = self.lanes[i].as_ref().unwrap();
                let ell_l = lane_ells[ord];
                let sel_seeds: Vec<u32> = (0..ell_l)
                    .map(|j| rng_u32(l.seed, RNG_DOM_DF2_SEL, j)).collect();
                PreLane {
                    i, phys: l.phys, committed: l.last_tok, main_pos: l.pos,
                    generated: l.generated, max_new: l.max_new, ignore_eos: l.ignore_eos,
                    min_new: l.min_new, greedy: l.greedy, temperature: l.temperature,
                    top_k: l.top_k, top_p: l.top_p, min_p: l.min_p,
                    rep_pen: l.rep_penalty, presence_pen: l.presence_penalty,
                    freq_pen: l.frequency_penalty, step_key: l.seed,
                    sel_seeds, carry_tail: l.df2_carry_tail.clone(), ell_l,
                }
            }).collect();
            let batch_in: Vec<crate::dflash2::round::PackedDraftLaneIn<'_>> = pre.iter().map(|pl| {
                crate::dflash2::round::PackedDraftLaneIn {
                    phys: pl.phys,
                    main_pos: pl.main_pos,
                    anchor: pl.committed,
                    greedy: pl.greedy,
                    temperature: pl.temperature,
                    top_k: pl.top_k,
                    top_p: pl.top_p,
                    min_p: pl.min_p,
                    sel_seeds: &pl.sel_seeds,
                    carry_tail: &pl.carry_tail,
                }
            }).collect();
            self.gpu.record_df2_pack_and_wait_on(df2_stream);
            let (batch_out, walk_out_ptrs) = {
                let df2 = self.df2.as_mut().unwrap();
                let out = df2.draft_round_packed_ragged(&batch_in, &lane_ells)
                    .expect("df2_packed_step draft_round_packed_ragged");
                (out, df2.walk_out_ptrs())
            };
            let adapt_on = crate::dflash2::dwarp_adapt_enabled();
            let max_eff_pos = pre.iter().map(|pl| {
                if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
                    pl.main_pos.min(self.gpu.qsa_limit())
                } else {
                    pl.main_pos
                }
            }).max().unwrap_or(0);
            let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
            let bgt_total = self.gpu.moe_budget_for_lanes(p);
            let moe_bgt_opt = if bgt_total > 0 { Some(bgt_total) } else { None };
            let max_m_per_lane: Vec<usize> = pre.iter().map(|pl| {
                let raw = 1 + pl.ell_l;
                if crate::numerics::numerics_bitwise() && self.gpu.kv_sealkv() {
                    raw.min(sealkv_bitwise_max_cols(pl.main_pos)).max(1)
                } else {
                    raw
                }
            }).collect();
            let pre_confs: Vec<Option<Vec<f32>>> = pre.iter().zip(batch_out.iter()).map(|(pl, out)| {
                if adapt_on && !out.conf_probs.is_empty() {
                    if pl.greedy {
                        Some(out.conf_probs.clone())
                    } else {
                        Some(pre_draft_conf_profile(&out.conf_probs))
                    }
                } else {
                    None
                }
            }).collect();
            let conf_refs: Vec<Option<&[f32]>> = pre_confs.iter().map(|c| c.as_deref()).collect();
            let alloc_m = budgetspec_ragged_verify_alloc(
                &conf_refs, &max_m_per_lane, mv_live, cost_prof, max_eff_pos,
                &cal_scales, moe_bgt_opt, relax_on,
            );
            for (lane_ord, (pl, out)) in pre.into_iter().zip(batch_out.into_iter()).enumerate() {
                let conf_probs = if adapt_on && !out.conf_probs.is_empty() { Some(out.conf_probs) } else { None };
                let m_l = alloc_m[lane_ord].min(max_m_per_lane[lane_ord]).max(1);
                let v_drafts = m_l - 1;
                if !pl.greedy && v_drafts > 0 {
                    self.gpu.pack_sv_cand_from_df2(
                        global, walk_out_ptrs.0, walk_out_ptrs.1, out.cand_elem_off, v_drafts, sel_k,
                    );
                }
                let (carry_cand_tok, carry_cand_q, carry_cand_k) = if !pl.greedy && v_drafts > 0 {
                    (Some(out.top4_tok), Some(out.top4_q), 4usize)
                } else if v_drafts > 0 && crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto {
                    (Some(out.top4_tok), None, 4usize)
                } else {
                    (None, None, 4usize)
                };
                ls.push(PL {
                    i: pl.i, phys: pl.phys, committed: pl.committed, main_pos: pl.main_pos,
                    generated: pl.generated, max_new: pl.max_new, ignore_eos: pl.ignore_eos,
                    min_new: pl.min_new, greedy: pl.greedy, temperature: pl.temperature,
                    top_k: pl.top_k, top_p: pl.top_p, min_p: pl.min_p,
                    rep_pen: pl.rep_pen, presence_pen: pl.presence_pen, freq_pen: pl.freq_pen,
                    step_key: pl.step_key, start: global, n: m_l, v_drafts, eff_block: pl.ell_l + 1,
                    drafts: out.tokens, q_rows: if pl.greedy { Vec::new() } else { out.q_rows },
                    conf_probs, carry_cand_tok, carry_cand_q, carry_cand_k,
                });
                global += m_l;
            }
        } else {
        for (lane_ord, &i) in lane_idxs.iter().enumerate() {
            let rem_after = p - 1 - lane_ord;
            let m_cap = if p <= 4 {
                m_cap_base
            } else {
                // Cadence dynamic delay-budgeted cap: distribute the full MAX_VERIFY=16 budget
                // across all `p` lanes while reserving at least 2 cols for each remaining lane.
                let avail = mv_live.saturating_sub(global + rem_after * 2);
                let fair = (mv_live - global).div_ceil(p - lane_ord);
                avail.min(fair.max(2)).min(4).max(1)
            };
            let (phys, committed, main_pos, generated, max_new, ignore_eos, min_new, greedy,
                 temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen, step_key, carry_tail) = {
                let l = self.lanes[i].as_ref().unwrap();
                (l.phys, l.last_tok, l.pos, l.generated, l.max_new, l.ignore_eos, l.min_new, l.greedy,
                 l.temperature, l.top_k, l.top_p, l.min_p, l.rep_penalty, l.presence_penalty,
                 l.frequency_penalty, l.seed, l.df2_carry_tail.clone())
            };
            let (drafts, q_rows, conf_probs, carry_cand_tok, carry_cand_q, carry_cand_k, walk_out_ptrs) = {
                let df2 = self.df2.as_mut().unwrap();
                self.gpu.record_df2_pack_and_wait_on(df2.stream_raw());
                df2.flush_pending_slot(phys).expect("df2_packed_step flush_pending_slot");
                df2.activate_slot_ring_ex(phys, main_pos, false);
                assert_eq!(df2.nprev(), main_pos,
                    "df2_packed_step: ring nprev {} != lane {i} (phys {phys}) pos {main_pos}",
                    df2.nprev());
                df2.set_dwarp_cond(
                    if greedy { 0.0 } else { temperature },
                    if greedy { 1.0 } else { top_p },
                    &carry_tail,
                );
                let ptrs = df2.walk_out_ptrs();
                if greedy {
                    let toks = if df2.round_graph.is_some() {
                        df2.draft_round_graph_ex(committed, req_eff_block).expect("df2 packed greedy graph")
                    } else {
                        df2.refresh_block_pos().expect("df2 refresh_block_pos");
                        df2.draft_round_dev(committed).expect("df2 packed greedy dev")
                    };
                    let cp = if crate::dflash2::dwarp_adapt_enabled() {
                        df2.dwarp_conf_probs_n(toks.len())
                    } else {
                        None
                    };
                    let ac = if crate::dflash2::dwarp_edit_mode() == crate::dflash2::DwarpEditMode::Auto {
                        df2.candidate_table().ok()
                    } else {
                        None
                    };
                    (toks, Vec::new(), cp, ac, None, sel_k, ptrs)
                } else {
                    if df2.round_graph_sample.is_none() {
                        df2.refresh_block_pos().expect("df2 refresh_block_pos");
                    }
                    let sel_seeds: Vec<u32> = (0..crate::dflash2::levels())
                        .map(|j| rng_u32(step_key, RNG_DOM_DF2_SEL, j)).collect();
                    let lean = df2.draft_round_dev_sample_lean_ex(
                        committed, &sel_seeds, temperature, top_k, top_p, min_p, req_eff_block)
                        .expect("df2 packed sample lean");
                    let cp = if crate::dflash2::dwarp_adapt_enabled() { lean.conf_probs } else { None };
                    (lean.tokens, lean.q_rows, cp, Some(lean.top4_tok), Some(lean.top4_q), 4usize, ptrs)
                }
            };
            let eff_l = drafts.len();
            let eff_block = eff_l + 1;
            let m_l = if p >= 5
                && conf_probs.as_ref().and_then(|cp| cp.first()).map_or(false, |&p0| p0 * cal_scale < 0.22)
            {
                // Cadence low-confidence prune: skip drafting on very uncertain lanes at c=5..8
                // so their verify column flows to higher-confidence peers (100% lossless!).
                1usize
            } else {
                let eff_pos = if self.gpu.cfg().is_q4() && self.gpu.cfg().indexer_budget > 0 {
                    main_pos.min(self.gpu.qsa_limit())
                } else {
                    main_pos
                };
                let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
                let bgt_total = self.gpu.moe_budget_for_lanes(p);
                let lane_bgt = if bgt_total > 0 { Some((bgt_total / p.max(1)).max(8)) } else { None };
                match &conf_probs {
                    Some(cp) => {
                        let pre_cp;
                        let cp_use: &[f32] = if greedy {
                            cp.as_slice()
                        } else {
                            pre_cp = pre_draft_conf_profile(cp);
                            &pre_cp
                        };
                        match dwarp_pick_action_prof_budgeted(
                            cp_use, m_cap, cost_prof, eff_pos, false, 0.0, 0.0, &cal_scales, false,
                            lane_bgt, relax_on,
                        ) {
                            DwarpAction::Chain(m) => m.min(m_cap),
                            DwarpAction::Tree2 { n, .. } => n.min(m_cap),
                        }
                    }
                    None => m_cap,
                }.min(1 + eff_l).max(if p >= 5 && m_cap == 1 { 1 } else { 2 })
            };
            let m_l = if crate::numerics::numerics_bitwise() && self.gpu.kv_sealkv() {
                m_l.min(sealkv_bitwise_max_cols(main_pos)).max(1)
            } else {
                m_l
            };
            let v_drafts = m_l - 1;
            if !greedy && v_drafts > 0 {
                self.gpu.pack_sv_cand_from_df2(global, walk_out_ptrs.0, walk_out_ptrs.1, eff_l, v_drafts, sel_k);
                // Wave 4A: GPU-only cross-stream event dependency (zero host CPU stall!) ensures
                // `pack_df2_cand_b` on `gpu.stream` finishes reading `df2.walk_out_*` before the
                // next lane overwrites them on `df2.stream`.
                self.gpu.record_df2_pack_and_wait_on(df2_stream);
            }
            ls.push(PL {
                i, phys, committed, main_pos, generated, max_new, ignore_eos, min_new, greedy,
                temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen, step_key,
                start: global, n: m_l, v_drafts, eff_block, drafts, q_rows, conf_probs,
                carry_cand_tok, carry_cand_q, carry_cand_k,
            });
            global += m_l;
        }
        }
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;
        let ntot = global;
        assert!(ntot <= mv_live, "df2_packed_step ntot {ntot} > max_verify_live {mv_live}");

        // ---- Stage B: ONE packed multi-lane forest verify (mixed T>0 + T=0, TP=1..8) ----
        let mv = crate::gpu::MAX_VERIFY;
        let ck = self.gpu.cfg().conv_kernel;
        let mut tokens: Vec<u32> = Vec::with_capacity(ntot);
        let mut parent = vec![-1i32; ntot];
        let mut slotv = vec![0i32; ntot];
        let mut rope = vec![0i32; ntot];
        let mut kv_pos = vec![0i32; ntot];
        let mut cps = vec![0i32; ntot];
        let mut path = vec![0u8; ntot * mv];
        let mut winsrc = vec![0i32; ntot * ck];
        let mut col_drafts = vec![-1i32; ntot];
        let mut temps = vec![0.0f32; ntot];
        let mut top_ks = vec![1usize; ntot];
        let mut top_ps = vec![1.0f32; ntot];
        let mut min_ps = vec![0.0f32; ntot];
        let mut seeds = vec![0u32; ntot];
        for l in &ls {
            tokens.push(l.committed);
            tokens.extend_from_slice(&l.drafts[..l.v_drafts]);
            for r in 0..l.n {
                let c = l.start + r;
                parent[c] = if r == 0 { -1 } else { (c - 1) as i32 };
                slotv[c] = l.phys as i32;
                rope[c] = (l.main_pos + r) as i32;
                kv_pos[c] = (l.main_pos + r) as i32;
                cps[c] = l.main_pos as i32;
                for dd in 0..=r { path[c * mv + dd] = dd as u8; }
                for j in 0..ck {
                    let wd = r as i32 - (ck as i32 - 1) + j as i32;
                    winsrc[c * ck + j] = if wd < 0 { wd } else { l.start as i32 + wd };
                }
                col_drafts[c] = if r < l.v_drafts { l.drafts[r] as i32 } else { -1 };
                temps[c] = if l.greedy { 0.0 } else { l.temperature };
                top_ks[c] = if l.greedy { 1 } else { l.top_k };
                top_ps[c] = if l.greedy { 1.0 } else { l.top_p };
                min_ps[c] = if l.greedy { 0.0 } else { l.min_p };
                seeds[c] = rng_u32(l.step_key, RNG_DOM_VERIFY, r);
            }
        }
        // Zero-checkpoint read-only GDN forest verify (both uniform AND ragged BudgetSpec forests!):
        // eliminates `0.9..3.8 GiB/round` of `mid_s` checkpoint writes AND `gdn_rollback_b`, and
        // lets `s_state` omit the `n_ckpt` verify band so 32 GiB GPUs unlock `max_verify_live = 64`!
        let use_gdn_forest_ro = self.gpu.gdn_forest_replay_enabled();
        let topo = crate::gpu::TreeTopo {
            rope, kv_pos, parent, path, winsrc,
            slot: Some(slotv), col_pos_start: Some(cps), gdn_ro: use_gdn_forest_ro,
        };
        if !use_gdn_forest_ro {
            let phys_slots: Vec<usize> = ls.iter().map(|l| l.phys).collect();
            self.gpu.flush_gdn_journal_slots(&mut self.state, &phys_slots);
        }
        let pos_start_max = ls.iter().map(|l| l.main_pos).max().unwrap();
        let ls_pen: Vec<(usize, usize, f32, f32, f32, usize)> =
            ls.iter().map(|l| (l.start, l.n, l.rep_pen, l.presence_pen, l.freq_pen, l.i)).collect();
        let penalty = self.make_forest_penalty(&ls_pen, &tokens);

        let verify_t0 = std::time::Instant::now();
        let (blk_res, p_of_draft, resid_tok) = if self.gpu.spec_verify_block_enabled() {
            let l_starts: Vec<usize> = ls.iter().map(|l| l.start).collect();
            let l_lens: Vec<usize>   = ls.iter().map(|l| l.n).collect();
            let l_seeds: Vec<u32>    = ls.iter().map(|l| rng_u32(l.step_key, RNG_DOM_ACCEPT, 0)).collect();
            let br = self.gpu.verify_forward_forest_sample_rq_dev_block(
                &mut self.pool, &tokens, &mut self.state, kv_stride, pos_start_max, Some(snapshot),
                penalty, &topo, &col_drafts, sel_k, &temps, &top_ks, &top_ps, &min_ps, &seeds,
                &l_starts, &l_lens, &l_seeds,
            );
            (Some(br), Vec::new(), Vec::new())
        } else {
            let (p_v, r_v) = self.gpu.verify_forward_forest_sample_rq_dev(
                &mut self.pool, &tokens, &mut self.state, kv_stride, pos_start_max, Some(snapshot),
                penalty, &topo, &col_drafts, sel_k, &temps, &top_ks, &top_ps, &min_ps, &seeds,
            );
            (None, p_v, r_v)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        let wide_sink = if ntot <= crate::dflash2::block() {
            self.df2_sink.clone().expect("df2_packed_step df2_sink")
        } else {
            self.df2_sink_tree.clone().expect("df2_packed_step df2_sink_tree")
        };

        // ---- Stage C: per-lane exact accept + zero-checkpoint GDN/PLE commit + reverse-order ring inject ----
        // Resolve every lane's `(nacc, to_emit, finished)` first so we batch ALL lanes' GDN journal
        // appends/flushes into ONE `commit_or_append_gdn_forest` + ONE `copy_gdn_conv_slots_batch`.
        let eos = self.eos.clone();
        let eps = 1e-12f32;
        let mut lane_outcomes: Vec<(usize, Vec<u32>, Vec<u32>, bool)> = Vec::with_capacity(p);
        for (l_idx, l) in ls.iter().enumerate() {
            let (nacc, emitted) = if let Some(ref br) = blk_res {
                let (b_nacc, b_term) = br[l_idx];
                let mut em = Vec::with_capacity(b_nacc + 1);
                em.extend_from_slice(&l.drafts[..b_nacc]);
                em.push(b_term);
                (b_nacc, em)
            } else if l.greedy {
                let mut nacc = 0usize;
                while nacc < l.v_drafts && resid_tok[l.start + nacc] == l.drafts[nacc] { nacc += 1; }
                let mut em = Vec::with_capacity(nacc + 1);
                em.extend_from_slice(&l.drafts[..nacc]);
                em.push(resid_tok[l.start + nacc]);
                (nacc, em)
            } else {
                let mut nacc = 0usize;
                let mut em = Vec::with_capacity(l.n);
                let mut rejected = false;
                for j in 0..l.v_drafts {
                    let q = l.q_rows[j];
                    let ratio = if q < eps { 0.0 } else { (p_of_draft[l.start + j] / q).min(1.0) };
                    if rng_uniform(l.step_key, RNG_DOM_ACCEPT, j) < ratio {
                        em.push(l.drafts[j]);
                        nacc += 1;
                    } else {
                        em.push(resid_tok[l.start + j]);
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    em.push(resid_tok[l.start + l.v_drafts]);
                }
                (nacc, em)
            };
            let (nacc, emitted) = {
                let mut nacc = nacc;
                let mut emitted = emitted;
                if let Some(dt) = self.lanes[l.i].as_ref().unwrap().schema_defer_tok() {
                    if let Some(pos) = emitted.iter().position(|&t| t == dt) {
                        if pos < nacc {
                            nacc = pos;
                            emitted.truncate(pos + 1);
                        }
                    }
                }
                (nacc, emitted)
            };
            let mut hit_eos = false;
            let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
            for &t in &emitted {
                if l.generated + to_emit.len() >= l.max_new { break; }
                to_emit.push(t);
                if eos.contains(&t) && crate::request_opts::eos_stop_allowed(l.generated + to_emit.len() - 1, l.min_new, l.ignore_eos) {
                    hit_eos = true;
                    break;
                }
            }
            let finished = hit_eos || l.generated + to_emit.len() >= l.max_new;
            let nacc = if !to_emit.is_empty() && to_emit.len() <= nacc {
                to_emit.len() - 1
            } else {
                nacc
            };
            lane_outcomes.push((nacc, emitted, to_emit, finished));
        }
        if use_gdn_forest_ro {
            let mut gdn_commits: Vec<(usize, usize, usize, i32, bool)> = Vec::with_capacity(p);
            let mut conv_pairs: Vec<(usize, usize)> = Vec::with_capacity(p);
            let mut mid_ring_updates: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut end_ring_updates: Vec<(usize, usize)> = Vec::new();
            for (l_idx, l) in ls.iter().enumerate() {
                let (nacc, _, _, finished) = &lane_outcomes[l_idx];
                let nacc = *nacc;
                let mut ckpt_packed: i32 = -1;
                let mut force_flush = *finished;
                if self.prefix_cache && !crate::numerics::numerics_bitwise() {
                    let new_len = l.main_pos + nacc + 1;
                    let first_ring = ((l.main_pos / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
                    if first_ring <= new_len {
                        force_flush = true;
                        if first_ring < new_len {
                            let k = first_ring - l.main_pos - 1;
                            let j = super::admission::pick_ring_slot_idx(first_ring, &self.slot_ring_len[l.phys], &mut self.ring_cursor[l.phys]);
                            let dst_slot = self.ring_ckpt_slot + l.phys * self.ring_ckpt_k + j;
                            ckpt_packed = ((k as i32) << 16) | (dst_slot as i32 & 0xFFFF);
                            mid_ring_updates.push((l.phys, j, first_ring, snapshot + l.start + k));
                        } else {
                            end_ring_updates.push((l.phys, first_ring));
                        }
                    }
                }
                gdn_commits.push((l.phys, l.start, nacc + 1, ckpt_packed, force_flush));
                if nacc + 1 != l.n {
                    conv_pairs.push((snapshot + l.start + nacc, l.phys));
                }
            }
            self.gpu.commit_or_append_gdn_forest(&mut self.state, &gdn_commits);
            for &(phys, j, first_ring, src_conv) in &mid_ring_updates {
                let dst_slot = self.ring_ckpt_slot + phys * self.ring_ckpt_k + j;
                conv_pairs.push((src_conv, dst_slot));
                self.slot_ring_len[phys][j] = first_ring;
            }
            if !conv_pairs.is_empty() {
                self.gpu.copy_gdn_conv_slots_batch(&self.state, &conv_pairs);
            }
            for &(phys, first_ring) in &end_ring_updates {
                self.record_ring_ckpt(phys, phys, first_ring);
            }
        }
        let mut results: Vec<(usize, bool)> = Vec::with_capacity(p);
        let mut total_emitted_step = 0usize;
        let mut batched_inj: Vec<crate::dflash2::round::PackedInjectLane> = if use_batched_packed {
            Vec::with_capacity(p)
        } else {
            Vec::new()
        };
        for (l_idx, l) in ls.iter().enumerate().rev() {
            let (nacc, emitted, to_emit, finished) = {
                let o = &lane_outcomes[l_idx];
                (o.0, o.1.as_slice(), o.2.as_slice(), o.3)
            };

            if l.conf_probs.is_some() && l.v_drafts > 0 {
                self.dwarp_note_step(
                    DwarpAction::Chain(l.n), l.conf_probs.as_deref(), nacc, false, l.eff_block, false,
                );
            }
            if !use_gdn_forest_ro && nacc + 1 != l.n {
                self.gpu.copy_gdn_slot(&self.state, snapshot + l.start + nacc, l.phys);
            } else if nacc + 1 == l.n && l.start + nacc != ntot - 1 {
                self.gpu.ple_copy_slot(&self.state, snapshot + l.start + nacc, l.phys);
            }
            if !use_gdn_forest_ro {
                self.record_decode_ring_ckpts(l.phys, l.main_pos, nacc, snapshot + l.start);
            }

            if use_batched_packed {
                batched_inj.push(crate::dflash2::round::PackedInjectLane {
                    phys: l.phys,
                    main_pos: l.main_pos,
                    tap_cols: (l.start..l.start + nacc + 1).collect(),
                });
            } else {
                let tap_path: Vec<usize> = (l.start..l.start + nacc + 1).collect();
                let hd_stage = self.gpu.hidraft_stage_ptr();
                let df2 = self.df2.as_mut().unwrap();
                df2.activate_slot_ring_ex(l.phys, l.main_pos, false);
                if let Some((sp, ps)) = hd_stage {
                    df2.commit_hidraft_page_scores(sp, ps, &tap_path);
                }
                df2.sync_staging_from_wide(&wide_sink, &tap_path)
                    .expect("df2_packed_step sync_staging_from_wide");
                df2.inject_dev(nacc + 1, None).expect("df2_packed_step inject_dev");
                df2.note_ring(l.phys);
            }

            let emit_count = to_emit.len();
            total_emitted_step += emit_count;

            {
                let cache = &mut self.slot_cache[l.phys];
                cache.push(l.committed);
                cache.extend_from_slice(&emitted[..nacc]);
            }
            {
                let lane = self.lanes[l.i].as_mut().unwrap();
                for &t in to_emit {
                    let _ = lane.tx.send(TokEvent::Tok(t));
                    lane.hist_push(t);
                    lane.hist_trim();
                }
                lane.generated += emit_count;
                if !l.greedy { lane.seed = splitmix64(l.step_key); }
                lane.last_tok = *to_emit.last().unwrap_or(&l.committed);
                lane.pos = if !finished { l.main_pos + nacc + 1 } else { l.main_pos + emit_count };
                lane.df2_carry_tail = if !finished {
                    dwarp_carry_tail_for_step(
                        &l.drafts, nacc, lane.last_tok,
                        l.carry_cand_tok.as_deref(), l.carry_cand_q.as_deref(), l.carry_cand_k,
                    )
                } else {
                    Vec::new()
                };
                lane.df2_burst_b16 = false;
                // B-Tier #21 BudgetSpec: SPMD-identical right-censored geometric EM update
                // (prevents squeezed/late-admitted lanes from starving at 100% accept!).
                lane.df2_lane_ema = budgetspec_update_lane_ema(lane.df2_lane_ema, l.v_drafts, nacc);
            }
            crate::metrics::df2_round();
            self.df2_stat_steps += 1;
            self.df2_stat_drafts += l.v_drafts as u64;
            self.df2_stat_accepted += nacc as u64;
            self.df2_stat_emitted += emit_count as u64;
            self.rec_step(SpecStepRec {
                greedy: l.greedy, pos: l.main_pos as u32, drafts: l.v_drafts as u32,
                nacc: nacc as u32, emitted: emit_count as u32,
                round_ms: round_ms / p as f32, verify_ms: verify_ms / p as f32,
                step_ms: step_t0.elapsed().as_secs_f32() * 1e3 / p as f32,
            });
            results.push((l.i, finished));
        }

        if use_batched_packed && !batched_inj.is_empty() {
            let df2 = self.df2.as_mut().unwrap();
            df2.inject_packed_batch(&wide_sink, &batched_inj)
                .expect("df2_packed_step inject_packed_batch");
        }

        if self.df2_stat_steps != self.df2_stat_published {
            self.df2_stat_published = self.df2_stat_steps;
            crate::tel::publish_df2(
                self.df2_stat_steps, self.df2_stat_drafts,
                self.df2_stat_accepted, self.df2_stat_emitted,
            );
        }
        static PACKED_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PACKED_COLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PACKED_EMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::sync::atomic::Ordering::Relaxed;
        let ps = PACKED_STEPS.fetch_add(1, Relaxed) + 1;
        let pc = PACKED_COLS.fetch_add(ntot as u64, Relaxed) + ntot as u64;
        let pe = PACKED_EMIT.fetch_add(total_emitted_step as u64, Relaxed) + total_emitted_step as u64;
        if ps % 50 == 0 {
            crate::reprintln!(
                "[df2-packed] steps={ps} lanes={p} avg_cols={:.1} avg_tok_per_verify={:.2}",
                pc as f64 / ps as f64, pe as f64 / ps as f64,
            );
        }
        // Cadence break-even monitor (p >= 5): SPMD-identical EWMA of emitted tokens per lane.
        // Plain batched decode emits 1.0 tok/lane; packed DWarp at p >= 5 adds `p` cheap B=4 draft
        // rounds (~5–6% of verify each -> break-even ~1.0 + 0.055 * p). If sustained yield falls
        // below break-even, cool down for 64 steps on plain batched decode then re-probe.
        if p >= 5 {
            let y_lane = total_emitted_step as f32 / p as f32;
            self.cadence_ema_yield = self.cadence_ema_yield * 0.90 + y_lane * 0.10;
            let break_even = if use_batched_packed { 1.15 } else { 1.0 + 0.055 * p as f32 };
            if self.cadence_ema_yield < break_even {
                self.cadence_cooldown = 64;
                self.cadence_ema_yield = break_even + 0.35; // optimistic reset for next re-probe
            }
        }
        results
    }
}

#[cfg(test)]
mod dwarp_adapt_tests {
    use super::*;

    #[test]
    fn dwarp_pick_action_regimes() {
        // 1. Flat low-confidence prose: shrinks to M=3 on TP=1 (does NOT pick Tree2).
        let low = [0.42f32; 15];
        assert_eq!(dwarp_pick_action(&low, 16, 1, 1024, true, 0.70, 0.12), DwarpAction::Chain(3));
        // 2. Clean 2-way fork on TP=8 (A1=0.50, B1=0.38, rem=0.50 -> r2=0.76): picks Tree2!
        let fork = [0.50f32, 0.65, 0.60, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20];
        let act_tp8 = dwarp_pick_action(&fork, 16, 8, 1024, true, 0.50, 0.38);
        assert!(matches!(act_tp8, DwarpAction::Tree2 { n: 6 | 8, .. }), "expected Tree2 on TP=8 fork, got {act_tp8:?}");
        // 3. Moderate streak: picks M=8 on TP=1.
        let med = [0.82f32; 15];
        assert_eq!(dwarp_pick_action(&med, 16, 1, 1024, true, 0.10, 0.08), DwarpAction::Chain(8));
        // 4. High-confidence code/math/copy streak: expands to M=12 or M=16.
        let high = [0.97f32; 15];
        let act_hi = dwarp_pick_action(&high, 16, 1, 1024, true, 0.05, 0.03);
        assert!(matches!(act_hi, DwarpAction::Chain(12 | 16)), "expected M=12/16 on high conf, got {act_hi:?}");
        // 5. Quantized-target online calibration (e.g. DWarp-v2 BF16 conf_head on Asym-TFQ5-3.00bpw):
        //    cal_scale = 0.90 lowers effective p0 from 0.72 -> 0.65, unlocking Tree-6 on crisp forks!
        let bf16_over = [0.72f32, 0.72, 0.65, 0.55, 0.45, 0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20];
        let act_cal = dwarp_pick_action_cal(&bf16_over, 16, 8, 1024, true, 0.40, 0.30, 0.90);
        assert!(matches!(act_cal, DwarpAction::Tree2 { n: 6 | 8, .. }), "expected calibrated Tree2, got {act_cal:?}");
    }

    #[test]
    fn tree2_root_leviathan_distribution_exact() {
        // Exact mirror of GPU `spec_verify_from_sorted_cands` (is_tree2=1, j=0) + host 2-stage
        // without-replacement accept loop across 4 challenging (p0, q0) pairs (including mismatched
        // supports and skewed forks). Verifies emitted root token matches exact target p0 (chi^2 pass).
        let cases: &[(&str, [f32; 6], [f32; 6])] = &[
            ("fork_aligned",   [0.45, 0.35, 0.10, 0.05, 0.03, 0.02], [0.40, 0.38, 0.12, 0.05, 0.03, 0.02]),
            ("fork_reversed",  [0.25, 0.55, 0.10, 0.05, 0.03, 0.02], [0.50, 0.25, 0.10, 0.08, 0.04, 0.03]),
            ("heavy_mismatch", [0.10, 0.15, 0.40, 0.20, 0.10, 0.05], [0.55, 0.25, 0.05, 0.05, 0.05, 0.05]),
            ("zero_q_tail",    [0.30, 0.25, 0.20, 0.15, 0.06, 0.04], [0.45, 0.35, 0.20, 0.00, 0.00, 0.00]),
        ];
        const TRIALS: usize = 300_000;
        let mut rng_state = 0xD2A7_2026_1234_5678u64;
        let mut next_u = || -> f32 {
            rng_state = splitmix64(rng_state);
            ((rng_state >> 40) as u32) as f32 * (1.0f32 / 16777216.0)
        };
        for &(name, p0, q0) in cases {
            let mut counts = [0u64; 6];
            let mut b_rescues = 0u64;
            for _ in 0..TRIALS {
                // Stage 1 draw A1 ~ q0
                let u0 = next_u();
                let mut acc = 0.0f32;
                let mut a1 = 5usize;
                for v in 0..6 { acc += q0[v]; if u0 < acc { a1 = v; break; } }
                let q_a1 = q0[a1];
                let rem_q: f32 = (0..6).filter(|&v| v != a1).map(|v| q0[v]).sum();

                // Stage 2 draw B1 ~ q^(1)_{A1} without replacement
                let u_b1 = next_u() * rem_q;
                let mut acc_b = 0.0f32;
                let mut b1 = (a1 + 1) % 6;
                for v in 0..6 {
                    if v == a1 || q0[v] <= 0.0 { continue; }
                    acc_b += q0[v];
                    if u_b1 < acc_b { b1 = v; break; }
                }
                let q1_b1 = q0[b1] / rem_q.max(1e-12);

                // Device-side Stage-1 residual p1 = norm(max(0, p0 - q0)) & Stage-2 residual r2 = norm(max(0, p1 - q1))
                let mut r1 = [0.0f32; 6];
                let mut z1 = 0.0f32;
                for v in 0..6 { r1[v] = (p0[v] - q0[v]).max(0.0); z1 += r1[v]; }
                let mut p1_b1 = 0.0f32;
                let mut r2 = [0.0f32; 6];
                let mut z2 = 0.0f32;
                if z1 > 1e-30 {
                    let inv_z1 = 1.0 / z1;
                    let inv_rem = 1.0 / rem_q.max(1e-12);
                    for v in 0..6 {
                        let p1v = r1[v] * inv_z1;
                        if v == b1 { p1_b1 = p1v; }
                        let q1v = if v != a1 { q0[v] * inv_rem } else { 0.0 };
                        r2[v] = (p1v - q1v).max(0.0);
                        z2 += r2[v];
                    }
                }
                // Host 2-stage accept loop
                let r_a1 = (p0[a1] / q_a1.max(1e-12)).min(1.0);
                let out = if next_u() < r_a1 {
                    a1
                } else {
                    let r_b1 = (p1_b1 / q1_b1.max(1e-12)).min(1.0);
                    if next_u() < r_b1 {
                        b_rescues += 1;
                        b1
                    } else {
                        let ur = next_u() * z2;
                        let mut ac = 0.0f32;
                        let mut ch = 5usize;
                        for v in 0..6 { ac += r2[v]; if ur < ac { ch = v; break; } }
                        ch
                    }
                };
                counts[out] += 1;
            }
            let mut chi2 = 0.0f64;
            let mut tvd = 0.0f64;
            for v in 0..6 {
                let exp = TRIALS as f64 * p0[v] as f64;
                let obs = counts[v] as f64;
                chi2 += (obs - exp) * (obs - exp) / exp;
                tvd += 0.5 * (obs / TRIALS as f64 - p0[v] as f64).abs();
            }
            // df=5: critical chi2 at p=0.001 is 20.52. Exact distribution gives chi2 ~ 5.
            assert!(
                chi2 < 20.5 && tvd < 0.004,
                "Tree2 2-stage Leviathan FAILED on {name}: chi2={chi2:.2} tvd={tvd:.5} b_rescues={b_rescues} counts={counts:?}"
            );
        }
    }

    #[test]
    fn dwarp_pick_action_prof_supports_m5_bpw_and_long_ctx() {
        // Confidence profile peaking around 4-5 tokens should select M=5 cleanly.
        let mid_conf = [0.95, 0.90, 0.82, 0.72, 0.15, 0.10, 0.05];
        let act = dwarp_pick_action_prof(&mid_conf, 8, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0);
        assert_eq!(act, DwarpAction::Chain(5), "expected M=5 for 4-draft plateau, got {act:?}");

        // Heavier MoE quant (4.00bpw) should pick <= M of lighter quant (2.33bpw) on borderline curves.
        let border = [0.90, 0.85, 0.75, 0.68, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05];
        let m_light = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088 * 0.777, 2.1), 4096, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let m_heavy = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088 * 1.333, 2.1), 4096, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        assert!(m_heavy <= m_light, "4.00bpw ({m_heavy}) should not exceed 2.33bpw ({m_light})");

        // Long context (128K vs 8K) must tighten M rather than saturating at 32K.
        let m_short = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088, 2.1), 8192, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let m_128k = match dwarp_pick_action_prof(&border, 16, (10.9, 0.088, 2.1), 131072, false, 0.0, 0.0, 1.0) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        assert!(m_128k <= m_short, "128K ctx ({m_128k}) should tighten verify width vs 8K ({m_short})");
    }

    #[test]
    fn dwarp_pass2_and_dual_block_latch() {
        // Real Pass-2 (b_cont_disc=0.96, ~0.6ms overhead on TP=8) still triggers Tree2 on clean forks.
        let fork = [0.50f32, 0.72, 0.65, 0.55, 0.45, 0.40, 0.35];
        let act_p2 = dwarp_pick_action_prof_ex(&fork, 8, (10.9, 0.088, 2.1), 1024, true, 0.50, 0.38, 1.0, true);
        assert!(matches!(act_p2, DwarpAction::Tree2 { n: 6 | 8, .. }),
            "expected Tree2 with Pass-2 on TP=8 fork, got {act_p2:?}");
        // Dual-block B=8 path never emits Chain(12) or Chain(16).
        let hi8 = [0.97f32; 7];
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 8, (10.9, 0.088, 2.1), 1024, true, 0.03, 0.02, 1.0, true),
            DwarpAction::Chain(8),
        );
        // Packed concurrent DWarp caps: b=3 -> m_cap=5, b=4 -> m_cap=4.
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 5, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0, false),
            DwarpAction::Chain(5),
        );
        assert_eq!(
            dwarp_pick_action_prof_ex(&hi8, 4, (10.9, 0.088, 2.1), 1024, false, 0.0, 0.0, 1.0, false),
            DwarpAction::Chain(4),
        );
    }

    #[test]
    fn budgetspec_dwarp_per_depth_cal_and_graph_bucket_snapping() {
        assert_eq!(dwarp_ceil_bucket(1), 1);
        assert_eq!(dwarp_ceil_bucket(7), 8);
        assert_eq!(dwarp_ceil_bucket(9), 12);
        assert_eq!(dwarp_ceil_bucket(13), 16);
        assert_eq!(dwarp_ceil_bucket(17), 32);

        // Heterogenous depth calibration: slot 0 well-calibrated (`1.0`), deeper slots overconfident
        // (`0.75`). Per-depth BudgetSpec calibration tightens verify width vs flat `cal_0 = 1.0`.
        let conf = [0.92, 0.86, 0.80, 0.74, 0.68, 0.62, 0.58];
        let flat = [1.0f32; 16];
        let mut decay = [0.75f32; 16];
        decay[0] = 1.0;
        let m_flat = match dwarp_pick_action_prof_budgeted(
            &conf, 8, (10.9, 0.088, 2.1), 4096, false, 0.0, 0.0, &flat, false, None, false,
        ) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        let m_decay = match dwarp_pick_action_prof_budgeted(
            &conf, 8, (10.9, 0.088, 2.1), 4096, false, 0.0, 0.0, &decay, false, None, false,
        ) {
            DwarpAction::Chain(m) => m,
            DwarpAction::Tree2 { n, .. } => n,
        };
        assert!(
            m_decay < m_flat,
            "per-depth calibration decay should tighten verify width: flat={m_flat} decay={m_decay}"
        );
    }

    #[test]
    fn budgetspec_ragged_packed_sparse_draft_and_verify_tests() {
        // 1. Pre-draft ragged planner shifts draft columns from uncertain lanes to confident lanes
        //    and sparsely skips (`L_r = 0`) ultra-low-EMA lanes under tight column budgets (`C=6`, `B=16`).
        let emas = [5.2f32, 4.8, 1.5, 0.9, 0.2, 0.1];
        let ells = budgetspec_pre_draft_ragged_l(&emas, 16, 10, 7);
        assert_eq!(ells.iter().sum::<usize>(), 10);
        assert_eq!(ells[4], 0, "low-EMA lane 4 must be sparsely skipped under tight budget");
        assert_eq!(ells[5], 0, "low-EMA lane 5 must be sparsely skipped under tight budget");
        assert!(ells[0] >= 4 && ells[1] >= 4, "confident lanes must absorb donated draft budget: {ells:?}");

        // 2. Global joint verify allocator saturates free padding inside active CUDA-graph bucket `G = 16`
        //    and shifts columns raggedly to high-survival lanes instead of clamping uniformly!
        let hi = [0.95f32, 0.92, 0.90, 0.88, 0.85];
        let lo = [0.18f32, 0.12, 0.10, 0.08, 0.05];
        let confs: [Option<&[f32]>; 4] = [Some(&hi), Some(&hi), Some(&lo), Some(&lo)];
        let max_m = [6usize, 6, 6, 6];
        let cals = [1.0f32; 16];
        let alloc = budgetspec_ragged_verify_alloc(
            &confs, &max_m, 16, (10.9, 0.088, 2.1), 4096, &cals, None, false,
        );
        let tot: usize = alloc.iter().sum();
        assert_eq!(tot, 16, "BudgetSpec must saturate free padding inside G=16 bucket: {alloc:?}");
        assert_eq!(alloc[0], 6, "high-confidence lane 0 should get full m=6: {alloc:?}");
        assert_eq!(alloc[1], 6, "high-confidence lane 1 should get full m=6: {alloc:?}");
        assert!(alloc[2] <= 3 && alloc[3] <= 3, "low-confidence lanes yield columns to peers: {alloc:?}");

        // 3. C=12 ragged sparse packing inside B=16: high-EMA lanes get drafts while low-EMA lanes skip!
        let emas12 = [4.5f32, 4.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        let ells12 = budgetspec_pre_draft_ragged_l(&emas12, 16, 4, 7);
        assert_eq!(ells12.iter().sum::<usize>(), 4);
        assert_eq!(ells12[0], 2);
        assert_eq!(ells12[1], 2);
        assert!(ells12[2..].iter().all(|&e| e == 0));
    }

    #[test]
    fn budgetspec_ema_right_censored_no_starvation() {
        // 1. A temporarily squeezed or late-admitted lane (`v_drafts = 1`) accepting 100%
        //    must rapidly recover past 3.0 instead of staying pinned at 1.0!
        let mut ema = 1.0f32;
        for _ in 0..8 {
            ema = budgetspec_update_lane_ema(ema, 1, 1);
        }
        assert!(ema > 3.0, "100%-accepting v_drafts=1 lane starved at ema={ema}");

        // 2. Unbiased fixed point for a p=0.80 geometric lane (true E[X] = 4.0) given d=4:
        //    E[obs] = 0.8^4 * (4 + 4) + sum_{k=0..3} 0.8^k * 0.2 * k ≈ 4.0.
        let p = 0.80f32;
        let mut e_obs = 0.0f32;
        let mut surv = 1.0f32;
        for k in 0..4usize {
            let prob = surv * (1.0 - p);
            e_obs += prob * (k as f32);
            surv *= p;
        }
        e_obs += surv * (4.0 + 4.0);
        assert!((e_obs - 4.0).abs() < 0.05, "geometric E-step biased: E[obs]={e_obs}");

        // 3. Genuinely low-acceptance lane (0/2 rejects) drops cleanly below 1.0 to donate columns.
        let mut lo = 3.0f32;
        for _ in 0..5 {
            lo = budgetspec_update_lane_ema(lo, 2, 0);
        }
        assert!(lo < 0.8, "low-acceptance lane failed to decay: lo={lo}");
    }

    #[test]
    fn dwarp_high_sm_profile_selects_m12_m16_code_and_nimble_prose() {
        // High-SM discrete Blackwell (170-SM RTX 5090 @ 4.00 bpw): fixed=7.0 ms, ms_per_exp=0.032, attn=0.18.
        let rtx5090_prof = (7.0f32, 0.032f32, 0.18f32);
        let cals = [1.0f32; 16];
        // Pure code high acceptance (`p0 = 0.95` pre-draft decay -> `M=12`; sustained `0.97` -> `M=16`).
        let code95 = pre_draft_conf_profile(&[0.95f32; 15]);
        let code_sust = [0.97f32; 15];
        let act95 = dwarp_pick_action_prof_budgeted(
            &code95, 16, rtx5090_prof, 1024, false, 0.0, 0.0, &cals, true, None, false,
        );
        let act16 = dwarp_pick_action_prof_budgeted(
            &code_sust, 16, rtx5090_prof, 1024, false, 0.0, 0.0, &cals, true, None, false,
        );
        assert_eq!(act95, DwarpAction::Chain(12), "RTX 5090 p0=0.95 code should select M=12, got {act95:?}");
        assert_eq!(act16, DwarpAction::Chain(16), "RTX 5090 sustained 0.97 code should select M=16, got {act16:?}");
        // Low-acceptance prose stays nimble (`M <= 6` or `Tree2`), never wasting `M=12/16`.
        let prose50 = pre_draft_conf_profile(&[0.50f32; 15]);
        let act50 = dwarp_pick_action_prof_budgeted(
            &prose50, 16, rtx5090_prof, 1024, true, 0.50, 0.35, &cals, true, None, false,
        );
        match act50 {
            DwarpAction::Chain(m) => assert!(m <= 6, "prose should stay nimble, got Chain({m})"),
            DwarpAction::Tree2 { n, .. } => assert!(n <= 8),
        }
        // Concurrent c=16 with high-SM profile saturates full `mv_live = 64` bucket cleanly.
        let hi4 = [0.85f32, 0.78, 0.72];
        let confs16: Vec<Option<&[f32]>> = vec![Some(&hi4); 16];
        let max_m16 = vec![4usize; 16];
        let alloc16 = budgetspec_ragged_verify_alloc(
            &confs16, &max_m16, 64, rtx5090_prof, 2048, &cals, None, false,
        );
        assert_eq!(alloc16.iter().sum::<usize>(), 64, "c=16 high-SM should saturate M=64: {alloc16:?}");
    }

    /// Live GB10 GPU verification of all 7 B-Tier #21 `_ragged_b` kernels in `gpu_kernels.cu`:
    /// 1. 0-ULP bit-exact parity of `_ragged_b` vs `_packed_b` on uniform `(p=4, b_lane=4)`.
    /// 2. Live execution of ragged sparse `[L = 3, 2, 0, 1]` (lane 2 sparsely skipped at `L_2 = 0`!)
    ///    at BOTH `T == 0` (greedy) and `T > 0` (sampled Real-Q Leviathan walk, mixed batch!).
    #[test]
    fn live_gb10_ragged_packed_kernels_bit_exact_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "dwarp_block_in_packed_b", "dwarp_block_in_ragged_b",
            "conv2_dynamic_packed_b", "conv2_dynamic_ragged_b",
            "dwarp_pack_mask_cols_b", "dwarp_pack_mask_cols_ragged_b",
            "df2_sel_walk64_packed_b", "df2_sel_walk64_ragged_b",
        ];
        let _ = dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_KERNELS), "ragged_dwarp_test_mod", &fnames);
        let f = |n: &str| dev.get_func("ragged_dwarp_test_mod", n).unwrap();

        let (p, b_lane, h, rank) = (4usize, 4usize, 256usize, 256usize);
        let ell = b_lane - 1;
        let eff_b = p * b_lane;
        let total_m = p * ell;

        let mut rng = 0x2612_1773_9001_BEEFu64;
        let mut nf = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) * 2.0 - 1.0
        };

        // 1. Uniform 0-ULP parity: block_in + pack_mask + sel_walk64 (mixed T=0 & T=0.8 lanes!)
        let h_in: Vec<bf16> = (0..eff_b * h).map(|_| bf16::from_f32(nf())).collect();
        let slot_pos: Vec<bf16> = (0..b_lane * h).map(|_| bf16::from_f32(nf() * 0.2)).collect();
        let samp_h: Vec<bf16> = (0..p * h).map(|_| bf16::from_f32(nf() * 0.2)).collect();
        let h_a = dev.htod_sync_copy(&h_in).unwrap();
        let h_b = dev.htod_sync_copy(&h_in).unwrap();
        let sp_d = dev.htod_sync_copy(&slot_pos).unwrap();
        let sh_d = dev.htod_sync_copy(&samp_h).unwrap();
        let mut col_ls = Vec::with_capacity(eff_b);
        let mut mask_src = Vec::with_capacity(total_m);
        let mut lane_mp = Vec::with_capacity(p);
        for l in 0..p {
            lane_mp.push(((l * ell) as i32) << 16 | (ell as i32));
            for sub in 0..b_lane {
                col_ls.push(((l as i32) << 16) | (sub as i32));
                if sub >= 1 { mask_src.push((l * b_lane + sub) as i32); }
            }
        }
        let col_ls_d = dev.htod_sync_copy(&col_ls).unwrap();
        let mask_src_d = dev.htod_sync_copy(&mask_src).unwrap();
        let lane_mp_d = dev.htod_sync_copy(&lane_mp).unwrap();
        let m_a = dev.alloc_zeros::<bf16>(total_m * h).unwrap();
        let m_b = dev.alloc_zeros::<bf16>(total_m * h).unwrap();

        unsafe {
            let g_bh = ((eff_b * h).div_ceil(256) as u32, 1, 1);
            f("dwarp_block_in_packed_b").launch(
                LaunchConfig { grid_dim: g_bh, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*h_a.device_ptr() as u64, 0u64, 0u64, 0u64, *sp_d.device_ptr() as u64,
                 *sh_d.device_ptr() as u64, 0u64, 0u64, h as i32, eff_b as i32, b_lane as i32),
            ).unwrap();
            f("dwarp_block_in_ragged_b").launch(
                LaunchConfig { grid_dim: g_bh, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*h_b.device_ptr() as u64, 0u64, 0u64, 0u64, *sp_d.device_ptr() as u64,
                 *sh_d.device_ptr() as u64, 0u64, 0u64, *col_ls_d.device_ptr() as u64, h as i32, eff_b as i32),
            ).unwrap();
            let g_mh = ((total_m * h).div_ceil(256) as u32, 1, 1);
            f("dwarp_pack_mask_cols_b").launch(
                LaunchConfig { grid_dim: g_mh, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*m_a.device_ptr() as u64, *h_a.device_ptr() as u64, h as i32, p as i32, b_lane as i32),
            ).unwrap();
            f("dwarp_pack_mask_cols_ragged_b").launch(
                LaunchConfig { grid_dim: g_mh, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*m_b.device_ptr() as u64, *h_b.device_ptr() as u64, *mask_src_d.device_ptr() as u64, h as i32, total_m as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(dev.dtoh_sync_copy(&h_a).unwrap(), dev.dtoh_sync_copy(&h_b).unwrap(), "block_in ragged != packed");
        assert_eq!(dev.dtoh_sync_copy(&m_a).unwrap(), dev.dtoh_sync_copy(&m_b).unwrap(), "pack_mask ragged != packed");

        // 2. Mixed T=0 / T=0.8 Markov walk parity + ragged sparse `[3, 2, 0, 1]` execution!
        let vocab = 128usize;
        let hp_h: Vec<f32> = (0..total_m * rank).map(|_| nf() * 0.4).collect();
        let cand_h: Vec<u32> = (0..total_m * 64).map(|k| (k % vocab) as u32).collect();
        let unary_h: Vec<f32> = (0..total_m * 64).map(|_| nf() * 2.0).collect();
        let pcb_h: Vec<bf16> = (0..vocab * rank).map(|_| bf16::from_f32(nf() * 0.25)).collect();
        let scb_h: Vec<bf16> = (0..vocab * rank).map(|_| bf16::from_f32(nf() * 0.25)).collect();
        let anchors_h = vec![3u32, 11, 29, 47];
        let hp_d = dev.htod_sync_copy(&hp_h).unwrap();
        let cand_d = dev.htod_sync_copy(&cand_h).unwrap();
        let unary_d = dev.htod_sync_copy(&unary_h).unwrap();
        let pcb_d = dev.htod_sync_copy(&pcb_h).unwrap();
        let scb_d = dev.htod_sync_copy(&scb_h).unwrap();
        let anc_d = dev.htod_sync_copy(&anchors_h).unwrap();

        // Uniform walk parity (lanes 0,2 greedy T=0; lanes 1,3 sampled T=0.8 top_p=0.9)
        let ss_u = ell + 4;
        let mut seeds_u = vec![0u32; p * ss_u];
        let ss_r = 12usize;
        let mut seeds_r = vec![0u32; p * ss_r];
        for l in 0..p {
            let sampled = (l & 1) == 1;
            let tbits = if sampled { 0.8f32.to_bits() } else { 0.0f32.to_bits() };
            let tk = if sampled { 64u32 } else { 1u32 };
            let tp = if sampled { 0.9f32.to_bits() } else { 1.0f32.to_bits() };
            let mp = 0.0f32.to_bits();
            for j in 0..ell {
                let s = 0x12345678u32.wrapping_add(((l * 17 + j) as u32).wrapping_mul(2654435761u32));
                seeds_u[l * ss_u + j] = s;
                seeds_r[l * ss_r + j] = s;
            }
            seeds_u[l * ss_u + ell..l * ss_u + ell + 4].copy_from_slice(&[tbits, tk, tp, mp]);
            seeds_r[l * ss_r + 8..l * ss_r + 12].copy_from_slice(&[tbits, tk, tp, mp]);
        }
        let su_d = dev.htod_sync_copy(&seeds_u).unwrap();
        let sr_d = dev.htod_sync_copy(&seeds_r).unwrap();
        let ot_a = dev.alloc_zeros::<u32>(total_m + total_m * 64).unwrap();
        let oq_a = dev.alloc_zeros::<f32>(total_m + total_m * 64).unwrap();
        let ot_b = dev.alloc_zeros::<u32>(total_m + total_m * 64).unwrap();
        let oq_b = dev.alloc_zeros::<f32>(total_m + total_m * 64).unwrap();
        unsafe {
            f("df2_sel_walk64_packed_b").launch(
                LaunchConfig { grid_dim: (p as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ot_a.device_ptr() as u64, *oq_a.device_ptr() as u64, *hp_d.device_ptr() as u64,
                 *cand_d.device_ptr() as u64, *unary_d.device_ptr() as u64, *pcb_d.device_ptr() as u64,
                 *scb_d.device_ptr() as u64, *anc_d.device_ptr() as u64, *su_d.device_ptr() as u64,
                 (((rank << 16) | (ell << 8) | ss_u) as i32), total_m as i32),
            ).unwrap();
            f("df2_sel_walk64_ragged_b").launch(
                LaunchConfig { grid_dim: (p as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ot_b.device_ptr() as u64, *oq_b.device_ptr() as u64, *hp_d.device_ptr() as u64,
                 *cand_d.device_ptr() as u64, *unary_d.device_ptr() as u64, *pcb_d.device_ptr() as u64,
                 *scb_d.device_ptr() as u64, *anc_d.device_ptr() as u64, *sr_d.device_ptr() as u64,
                 *lane_mp_d.device_ptr() as u64, (((rank << 16) | ss_r) as i32), total_m as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(dev.dtoh_sync_copy(&ot_a).unwrap(), dev.dtoh_sync_copy(&ot_b).unwrap(), "walk64 ragged tok != packed");
        assert_eq!(dev.dtoh_sync_copy(&oq_a).unwrap(), dev.dtoh_sync_copy(&oq_b).unwrap(), "walk64 ragged q != packed");

        // Ragged sparse `[3, 2, 0, 1]` (total_m = 6, lane 2 skipped with ell = 0!)
        let rag_m = 6usize;
        let rag_mp = vec![(0i32 << 16) | 3, (3i32 << 16) | 2, (5i32 << 16) | 0, (5i32 << 16) | 1];
        let rag_mp_d = dev.htod_sync_copy(&rag_mp).unwrap();
        let ot_r = dev.alloc_zeros::<u32>(rag_m + rag_m * 64).unwrap();
        let oq_r = dev.alloc_zeros::<f32>(rag_m + rag_m * 64).unwrap();
        unsafe {
            f("df2_sel_walk64_ragged_b").launch(
                LaunchConfig { grid_dim: (p as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*ot_r.device_ptr() as u64, *oq_r.device_ptr() as u64, *hp_d.device_ptr() as u64,
                 *cand_d.device_ptr() as u64, *unary_d.device_ptr() as u64, *pcb_d.device_ptr() as u64,
                 *scb_d.device_ptr() as u64, *anc_d.device_ptr() as u64, *sr_d.device_ptr() as u64,
                 *rag_mp_d.device_ptr() as u64, (((rank << 16) | ss_r) as i32), rag_m as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let oq_rh = dev.dtoh_sync_copy(&oq_r).unwrap();
        for m in 0..rag_m {
            assert!(oq_rh[m] > 0.0 && oq_rh[m] <= 1.0001, "invalid q at m={m}: {}", oq_rh[m]);
            let row_sum: f32 = oq_rh[rag_m + m * 64..rag_m + (m + 1) * 64].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-4, "Real-Q dist sum != 1 at m={m}: {row_sum}");
        }
        eprintln!("BUDGETSPEC_RAGGED_PACKED_OK: 0-ULP uniform parity + sparse [3,2,0,1] T=0/T=0.8 Real-Q PASS!");
    }

    #[test]
    fn pre_draft_conf_and_root_stats_are_draft_independent() {
        // `pre_draft_conf_profile` MUST depend ONLY on `cp[0]` (pre-draft) and ignore `cp[1..]`.
        let cp_a = [0.78f32, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let cp_b = [0.78f32, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06];
        assert_eq!(pre_draft_conf_profile(&cp_a), pre_draft_conf_profile(&cp_b));
        assert_eq!(pre_draft_conf_profile(&cp_a).len(), cp_a.len());
        assert!((pre_draft_conf_profile(&cp_a)[0] - 0.78).abs() < 1e-6);

        // `pre_draft_root_stats` MUST be permutation-invariant (independent of which `A1` is drawn).
        let q1 = [0.55f32, 0.30, 0.10, 0.05];
        let q2 = [0.10f32, 0.55, 0.05, 0.30];
        let (p1_a, rem_a, p2_a) = pre_draft_root_stats(&q1, 4);
        let (p1_b, rem_b, p2_b) = pre_draft_root_stats(&q2, 4);
        assert!((p1_a - 0.55).abs() < 1e-6 && (p1_a - p1_b).abs() < 1e-6);
        assert!((rem_a - 0.45).abs() < 1e-6 && (rem_a - rem_b).abs() < 1e-6);
        assert!((p2_a - 0.30).abs() < 1e-6 && (p2_a - p2_b).abs() < 1e-6);
        // Whenever `p1_max <= 0.90`, `rem_q = sum_{t != a1} q(t) >= 0.10 > 0` for EVERY `a1`.
        assert!(p1_a <= 0.90);
        for &qa in &q1 {
            let rem_for_a = q1.iter().sum::<f32>() - qa;
            assert!(rem_for_a >= 0.10 - 1e-6);
        }
    }
}

/// Number of tokens in `emitted` before EOS or `max_new` stops generation so KV/GDN/`slot_cache`
/// commit matches plain decode (`slot_cache[phys].len() == lane.pos`) without ghost tokens past EOS.
#[inline]
fn df2_stop_emit_len(
    emitted: &[u32],
    generated: usize,
    max_new: usize,
    eos: &[u32],
    min_new: usize,
    ignore_eos: bool,
) -> usize {
    let mut n = 0usize;
    for &t in emitted {
        if generated + n >= max_new { break; }
        n += 1;
        if eos.contains(&t) && crate::request_opts::eos_stop_allowed(generated + n - 1, min_new, ignore_eos) {
            break;
        }
    }
    n
}

/// NUMERICS-BITWISE coupled acceptance: `xs[j]` is the target's own draw for row j (a leaf column),
/// `bonus` the draw for the row after the last draft. Emits accepted drafts then the first
/// disagreeing draw (or the bonus): emitted tokens equal `xs[0..]`, independent of the drafts.
pub(crate) fn coupled_accept(drafts: &[u32], xs: &[u32], bonus: u32) -> (Vec<u32>, usize) {
    let mut out = Vec::with_capacity(drafts.len() + 1);
    for (j, &d) in drafts.iter().enumerate() {
        let x = xs[j];
        out.push(x);
        if x != d {
            return (out, j);
        }
    }
    out.push(bonus);
    (out, drafts.len())
}

#[cfg(test)]
mod coupled_accept_tests {
    use super::coupled_accept;

    #[test]
    fn emitted_stream_does_not_depend_on_drafts() {
        let xs = [5u32, 6, 7, 8];
        assert_eq!(coupled_accept(&[5, 6, 7], &xs[..3], 8), (vec![5, 6, 7, 8], 3));
        assert_eq!(coupled_accept(&[5, 9, 7], &xs[..3], 8), (vec![5, 6], 1));
        assert_eq!(coupled_accept(&[1, 2, 3], &xs[..3], 8), (vec![5], 0));
        assert_eq!(coupled_accept(&[], &[], 5), (vec![5], 0));
        for d in [[5u32, 6, 7], [5, 6, 0], [0, 0, 0]] {
            let (e, _) = coupled_accept(&d, &xs[..3], 8);
            assert_eq!(&e[..], &xs[..e.len()]);
        }
    }
}
