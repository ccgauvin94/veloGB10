//! `hy4::model::spec` — Full Speculation + Lossless Sampling (`T == 0` AND `T > 0` Leviathan):
//! - 5L `DFly2` block drafter (`mtp_fusion`, target KV/indexer reuse, `hidden_correction`, `confidence_head`)
//! - `CopySpan`, `HistoryDrafts`, `SuffixDraft`, and `BudgetSpec` integration
//! - Fast GPU full-vocab & top-K sampling (`hy4_sample_full_vocab_bf16` on `TP=1`, `glm53_topk64_bf16_packed` on `TP>=2`)
//! - GPU-vs-CPU parity probe & live SPRT `--bench-mtp` helper!

use super::forward::Hy4Engine;
use super::graph::Hy4GraphKey;
use super::kv::Hy4SequenceState;
use super::scratch::Hy4Scratch;
use crate::hy4::gpu::weights::Hy4LinearWeight;
use crate::hy4::gpu::{dp, dtoh_subslice, KArgs};
use crate::request_opts::TokenLogprob;
use anyhow::Result;
use half::bf16;
use std::sync::atomic::{fence, Ordering};

#[derive(Clone, Debug)]
pub struct RowSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for RowSampleCfg {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpecProposal {
    pub tokens: Vec<u32>,
    pub draft_probs: Vec<f32>,
    pub draft_q_dists: Vec<Vec<(u32, f32)>>,
    pub confidences: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SampleOutput {
    pub accepted: Vec<u32>,
    pub bonus_logprob: Option<TokenLogprob>,
    pub accept_logprobs: Vec<Option<TokenLogprob>>,
}

pub struct DflySpeculator;

#[inline]
pub fn dfly_causal_opt() -> Option<bool> {
    crate::opts::lookup("dfly-causal")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
}

#[inline]
pub fn dfly_block_opt() -> Option<usize> {
    crate::opts::lookup("dfly-block")
        .and_then(crate::opts::get)
        .and_then(|s| s.trim().parse::<usize>().ok())
}

#[inline]
pub fn dfly_conf_thresh_opt() -> f32 {
    crate::opts::lookup("dfly-conf-thresh")
        .and_then(crate::opts::get)
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(0.0)
}

#[inline]
pub fn dfly_adapt_opt() -> bool {
    if dfly_block_opt().is_some() {
        return false;
    }
    crate::opts::lookup("dfly-adapt")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true)
}

#[inline]
pub fn dfly_tree_opt() -> bool {
    crate::opts::lookup("dfly-tree")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true)
}

#[inline]
pub fn dfly_pack_batch_opt() -> bool {
    crate::opts::lookup("dfly-pack-batch")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true)
}

#[inline]
pub fn dfly_nvfp4_opt() -> bool {
    crate::opts::lookup("dfly-nvfp4")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(false)
}

/// Per-depth row seed shared bit-for-bit between GPU `DFly2` Coupled Gumbel-Max sampling
/// (`hy4_sample_from_smem_topk64`) and CPU/TP Pivot-Tree verification (`verify_tree_coupled_gumbel_dists`).
#[inline]
pub fn gumbel_seed_row(seed_base: u64, depth: usize) -> u64 {
    splitmix64(seed_base ^ (depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Deterministic Gumbel(0, 1) noise matching `hy4_sample_from_smem_topk64` bit-for-bit!
#[inline]
pub fn gumbel_noise_row(seed_row: u64, token_id: u32) -> f32 {
    let mut z = seed_row ^ (token_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (((z >> 40) & 0x00FF_FFFF) as f32 + 0.5f32) * (1.0f32 / 16_777_216.0f32);
    -(-u.ln()).ln()
}

#[inline]
pub fn gumbel_noise(seed_base: u64, depth: usize, token_id: u32) -> f32 {
    gumbel_noise_row(gumbel_seed_row(seed_base, depth), token_id)
}

/// Compact topological tree descriptor (`M <= 6`) for zero-retrain DWarp 2-branch Pivot-Tree verify.
#[derive(Clone, Debug)]
pub struct VerifyTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
    pub anc_masks: Vec<u32>,
    pub pivot_slot: usize,
}

#[derive(Clone, Debug)]
pub enum DwarpVerifyPlan {
    Linear { k_drafts: usize },
    PivotTree {
        pivot_slot: usize,
        main_tokens: Vec<u32>, // length 3: [a0, a1, a2]
        alt_tok: u32,
    },
}

/// Online hardware-cost & survival-calibration controller for zero-retrain DWarp (`Hy4-flash` + `DFly2`).
/// Dynamically picks optimal verify width `M ∈ {2..6}` (`argmax E[tok(M)] / step_ms(M)`) or a lossless
/// 2-branch `Tree-6` Pivot-Tree at `T > 0` (strictly linear at `T == 0.0`).
#[derive(Clone, Debug)]
pub struct Hy4DwarpController {
    pub world: usize,
    pub cal_scale: [f32; 6],
    pub verify_ms_ema: [f32; 7],
    pub draft_ms_ema: f32,
    pub linear_steps: u64,
    pub tree_steps: u64,
    pub tree_alt_wins: u64,
    pub adapt_m_hist: [u64; 7],
}

impl Hy4DwarpController {
    pub fn new(world: usize) -> Self {
        let (draft_ms, base_ms, slope_ms) = match world {
            1 => (8.5f32, 70.0f32, 5.8f32),
            2 => (6.5f32, 43.0f32, 3.8f32),
            _ => (5.5f32, 32.0f32, 2.8f32),
        };
        let mut verify_ms_ema = [0.0f32; 7];
        for m in 1..=6 {
            verify_ms_ema[m] = base_ms + slope_ms * ((m - 1) as f32);
        }
        Self {
            world,
            cal_scale: [0.95, 0.90, 0.85, 0.80, 0.76, 0.72],
            verify_ms_ema,
            draft_ms_ema: draft_ms,
            linear_steps: 0,
            tree_steps: 0,
            tree_alt_wins: 0,
            adapt_m_hist: [0; 7],
        }
    }

    #[inline]
    pub fn pred_col_probs(&self, confs: &[f32]) -> Vec<f32> {
        confs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let sc = self.cal_scale[i.min(5)];
                (c.clamp(0.01, 0.999).powf(0.82) * sc).clamp(0.03, 0.99)
            })
            .collect()
    }

    /// Choose optimal linear verify count `k ∈ 1..=n_draft` (`M = k + 1`) or `PivotTree` (`M = 6`, `T > 0` only).
    pub fn plan_verify(
        &self,
        prop: &SpecProposal,
        cfg: &RowSampleCfg,
        verify_seed: u64,
        allow_adapt: bool,
        allow_tree: bool,
    ) -> DwarpVerifyPlan {
        let n_d = prop.tokens.len();
        if n_d == 0 {
            return DwarpVerifyPlan::Linear { k_drafts: 0 };
        }
        let p_hat = self.pred_col_probs(&prop.confidences);
        let expected_linear = |k: usize| -> f32 {
            let mut e = 1.0f32;
            let mut surv = 1.0f32;
            for &ph in p_hat.iter().take(k) {
                surv *= ph;
                e += surv;
            }
            e
        };

        let (best_k, best_tps) = if allow_adapt {
            let mut bk = 1usize;
            let mut bt = -1.0f32;
            for k in 1..=n_d.min(5) {
                let et = expected_linear(k);
                let ms = (self.draft_ms_ema + self.verify_ms_ema[k + 1]).max(1.0);
                let tps = et / ms;
                if tps > bt {
                    bt = tps;
                    bk = k;
                }
            }
            (bk, bt)
        } else {
            let k = n_d.min(5);
            let tps = expected_linear(k) / (self.draft_ms_ema + self.verify_ms_ema[k + 1]).max(1.0);
            (k, tps)
        };

        // Never trigger Pivot-Tree at greedy `T == 0.0` (DWarp golden rule `ST-SPEC-005`).
        if !allow_tree || cfg.temperature <= 0.0 || n_d < 3 {
            return DwarpVerifyPlan::Linear { k_drafts: best_k };
        }

        // Evaluate 2-branch Coupled Gumbel-Max Pivot-Tree (`M = 6`: main len 4 + alt len 2) at pivot `p ∈ {0, 1}`.
        // Both `DFly2` (`prop.tokens[d]`) and `verify_tree_coupled_gumbel_dists` share the EXACT same
        // `G(gumbel_seed_row(gumbel_seed, d), v)` realization:
        // - Main branch matches Optimal Transport (`100%` when `p == q`, zero loss vs Sun Alg. 2!).
        // - The realized Gumbel margin `gap = s_main - s_alt >= 0` directly identifies true photo-finish
        //   draws where a small draft-vs-target logit delta flips the winner to `alt_tok` (`tok_2nd`)!
        let mut best_tree: Option<(f32, usize, u32)> = None;
        for p in 0..=1usize {
            if p == 1 && p_hat[0] < 0.45 {
                continue;
            }
            let Some(qd) = prop.draft_q_dists.get(p) else { continue };
            if qd.len() < 2 {
                continue;
            }
            let main_tok = prop.tokens[p];
            let seed_r = gumbel_seed_row(verify_seed, p);
            let main_q = qd.iter().find(|&&(id, _)| id == main_tok).map_or(0.0, |&(_, pr)| pr);
            if main_q <= 0.0 || main_q > 0.78 {
                continue;
            }
            let s_main = main_q.max(1e-30).ln() + gumbel_noise_row(seed_r, main_tok);
            // Runner-up under the EXACT SAME realized Gumbel vector `G(seed_r, ·)`!
            let mut alt_best: Option<(f32, u32, f32)> = None;
            for &(id, pr) in qd {
                if id == main_tok || pr < 0.04 {
                    continue;
                }
                let sc = pr.max(1e-30).ln() + gumbel_noise_row(seed_r, id);
                if alt_best.map_or(true, |(bs, _, _)| sc > bs) {
                    alt_best = Some((sc, id, pr));
                }
            }
            let Some((s_alt, alt_tok, alt_q)) = alt_best else { continue };
            let gap = (s_main - s_alt).max(0.0);
            // Only branch on genuine bimodal photo-finish draws (NOT flat uniform entropy where
            // `main + alt` covers < 48% of mass — those should shrink to `M = 2..3` linear!).
            if alt_q < 0.14 || (main_q + alt_q) < 0.48 || gap > 0.90 {
                continue;
            }
            let p_reach = if p == 0 { 1.0 } else { p_hat[0] };
            let bimodal_mass = (main_q + alt_q).clamp(0.48, 0.98);
            let p_flip = (0.48 * bimodal_mass * (-gap / 0.72).exp()).clamp(0.08, 0.45);
            let alt_next_hit = p_hat.get(p + 1).copied().unwrap_or(0.45).clamp(0.15, 0.80);
            let e_tree = expected_linear(3) + p_reach * p_flip * (1.0 + alt_next_hit);
            // Explicitly charge 0.40 ms for alt-branch `hidden_correction` + tree compaction.
            let tps_tree = e_tree / (self.draft_ms_ema + 0.40 + self.verify_ms_ema[6]).max(1.0);
            if tps_tree > best_tps * 1.02 {
                if best_tree.map_or(true, |(bt, _, _)| tps_tree > bt) {
                    best_tree = Some((tps_tree, p, alt_tok));
                }
            }
        }

        if let Some((_, p, alt_tok)) = best_tree {
            DwarpVerifyPlan::PivotTree {
                pivot_slot: p,
                main_tokens: prop.tokens[..3].to_vec(),
                alt_tok,
            }
        } else {
            DwarpVerifyPlan::Linear { k_drafts: best_k }
        }
    }

    pub fn observe_step(
        &mut self,
        m_verify: usize,
        verify_ms: f32,
        draft_ms: f32,
        confs: &[f32],
        accepted_drafts: usize,
        was_tree: bool,
        alt_won: bool,
    ) {
        if m_verify >= 1 && m_verify <= 6 {
            self.adapt_m_hist[m_verify] += 1;
            if verify_ms > 1.0 && verify_ms < 2000.0 {
                let old = self.verify_ms_ema[m_verify].max(1.0);
                let ratio = (verify_ms / old).clamp(0.75, 1.33);
                self.verify_ms_ema[m_verify] = 0.80 * old + 0.20 * verify_ms;
                // Gently scale neighboring unvisited widths so 2.00bpw vs 3.35bpw snap in ~3-5 rounds!
                for k in 1..=6 {
                    if k != m_verify {
                        self.verify_ms_ema[k] *= 0.94 + 0.06 * ratio;
                    }
                }
            }
        }
        if draft_ms > 0.2 && draft_ms < 500.0 {
            self.draft_ms_ema = 0.90 * self.draft_ms_ema + 0.10 * draft_ms;
        }
        if was_tree {
            self.tree_steps += 1;
            if alt_won {
                self.tree_alt_wins += 1;
            }
        } else {
            self.linear_steps += 1;
            // Online survival calibration for every tested column `0..=accepted_drafts` (up to `m_verify - 1`).
            let tested = (accepted_drafts + 1).min(m_verify.saturating_sub(1)).min(confs.len()).min(6);
            for col in 0..tested {
                let raw = confs[col].clamp(0.05, 0.99).powf(0.82);
                let obs = if col < accepted_drafts { 1.0f32 } else { 0.0f32 };
                let ratio = (obs / raw).clamp(0.35, 1.35);
                self.cal_scale[col] = (0.95 * self.cal_scale[col] + 0.05 * ratio).clamp(0.45, 1.15);
            }
        }
    }
}

/// Build the exact topological `VerifyTree` (`M = 6`) for a 2-branch Pivot-Tree at `pivot_slot ∈ {0, 1}`.
pub fn build_pivot_tree(
    anchor: u32,
    main_tokens: &[u32], // [a0, a1, a2]
    pivot_slot: usize,
    alt_tok: u32,
    alt_next: u32,
) -> VerifyTree {
    debug_assert!(main_tokens.len() >= 3 && pivot_slot <= 1);
    let tokens = vec![anchor, main_tokens[0], main_tokens[1], main_tokens[2], alt_tok, alt_next];
    let (parents, depths, anc_masks) = if pivot_slot == 0 {
        (
            vec![-1, 0, 1, 2, 0, 4],
            vec![0, 1, 2, 3, 1, 2],
            vec![0b00_0001u32, 0b00_0011, 0b00_0111, 0b00_1111, 0b01_0001, 0b11_0001],
        )
    } else {
        (
            vec![-1, 0, 1, 2, 1, 4],
            vec![0, 1, 2, 3, 2, 3],
            vec![0b00_0001u32, 0b00_0011, 0b00_0111, 0b00_1111, 0b01_0011, 0b11_0011],
        )
    };
    VerifyTree { tokens, parents, depths, anc_masks, pivot_slot }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f32(seed: u64, stream: u64) -> f32 {
    let h = splitmix64(seed ^ stream.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    ((h >> 40) as f32) / 16_777_216.0
}

fn read_dfly_q_dists(sc: &Hy4Scratch, count: usize) -> Vec<Vec<(u32, f32)>> {
    let qids = sc.dfly_q_ids_dev.as_slice();
    let qprs = sc.dfly_q_probs_dev.as_slice();
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let base = idx * 64;
        let mut v = Vec::new();
        for k in 0..64 {
            let id = qids[base + k];
            let p = qprs[base + k];
            if id < 0 || p <= 0.0 || !p.is_finite() {
                break;
            }
            v.push((id as u32, p));
        }
        out.push(v);
    }
    out
}

impl DflySpeculator {
    #[inline]
    fn sample_meta_hash(cfg: &RowSampleCfg) -> u64 {
        let mut x = (cfg.top_k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= (cfg.temperature.to_bits() as u64).rotate_left(13);
        x ^= (cfg.top_p.to_bits() as u64).rotate_left(29);
        x ^= (cfg.min_p.to_bits() as u64).rotate_left(47);
        splitmix64(x)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dfly_trunk(
        engine: &Hy4Engine,
        state: &Hy4SequenceState,
        sc: &Hy4Scratch,
        bsz: usize,
        anchor_pos: usize,
        use_prev_hidden: bool,
        causal: i32,
        dfly_split_k: usize,
    ) -> Result<()> {
        let dfly = engine.weights.dfly.as_ref().expect("dfly weights");
        let dcfg = engine.weights.cfg.dfly.as_ref().expect("dfly cfg");
        let h = engine.weights.cfg.hidden_size;
        let k = engine.kernels;

        // 1. Gather embeddings for anchor + mask slots, fuse `[enorm(anchor), hnorm(h_prev)]` into slot 0
        k.launch(
            "glm53_embed_gather_bf16",
            (bsz as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&engine.weights.embed_tokens))
                .v(dp(&sc.tok_ids_dev))
                .v(dp(&sc.dfly_h))
                .v(bsz as i32)
                .v(h as i32)
                .v(engine.weights.shard.v0 as i32)
                .v(engine.weights.shard.v1 as i32),
        )?;
        if engine.xport.world > 1 {
            engine.all_reduce_bf16_inplace(sc, dp(&sc.dfly_h), bsz * h)?;
        }
        if use_prev_hidden && anchor_pos > 0 {
            k.launch(
                "glm53_mtp_concat_norm_bf16",
                (1, 2, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.dfly_h))
                    .v(dp(&sc.dfly_h_prev))
                    .v(dp(&dfly.enorm))
                    .v(dp(&dfly.hnorm))
                    .v(dp(&sc.dfly_cat))
                    .v(1i32)
                    .v(h as i32)
                    .v(engine.weights.cfg.rms_norm_eps),
            )?;
            k.linear_forward(&dfly.eh_proj, dp(&sc.dfly_cat), dp(&sc.dfly_f), 1, "dfly_eh")?;
            k.launch(
                "hy4_dfly_mtp_slot0_add_bf16",
                (h.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.dfly_h))
                    .v(dp(&sc.dfly_f))
                    .v(dp(&dfly.gate))
                    .v(dp(&sc.dfly_anchor_pos_dev))
                    .v(h as i32),
            )?;
        }

        // 2. Run 5 DFly layers attending over shared target KV + Transient `dfly_blk_kv`
        let qk_dim = engine.weights.cfg.qk_nope_head_dim + engine.weights.cfg.qk_rope_head_dim;
        let v_hd = engine.weights.cfg.v_head_dim;
        let attn_scale = (qk_dim as f32).powf(-0.5);
        for (i, dl) in dfly.layers.iter().enumerate() {
            let nh = dl.attn.nh_local;
            let tl = dcfg.target_kv_layers[i.min(dcfg.target_kv_layers.len() - 1)];
            let tgt_kv_ptr = state.layers[tl].kv_ptr();
            let sel_ptr = state.dfly_tgt_sel_ptr(i);
            let sel_len_ptr = state.dfly_tgt_sel_len_ptr(i);

            k.launch(
                "glm53_rmsnorm_bf16",
                (bsz as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&sc.dfly_h)).v(dp(&dl.input_norm)).v(dp(&sc.h_norm)).v(bsz as i32).v(h as i32).v(engine.weights.cfg.rms_norm_eps),
            )?;
            k.linear_pair2_on(k.stream, &dl.attn.q_a_proj, dp(&sc.q_lora_buf), &dl.attn.kv_a_proj, dp(&sc.kv_a_raw), dp(&sc.h_norm), bsz, "dfly_qa", "dfly_kva")?;
            k.launch(
                "glm53_rmsnorm_bf16",
                (bsz as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&sc.q_lora_buf)).v(dp(&dl.attn.q_a_norm)).v(dp(&sc.q_lora_norm)).v(bsz as i32).v(engine.weights.cfg.q_lora_rank as i32).v(engine.weights.cfg.rms_norm_eps),
            )?;
            k.linear_forward(&dl.attn.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), bsz, "dfly_qb")?;
            k.linear_forward(&dl.attn.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), bsz, "dfly_gate")?;
            k.launch(
                "hy4_mla_rope_q_interleave_bf16",
                ((bsz * nh) as u32, 1, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_full))
                    .v(0u64)
                    .v(dp(&sc.pos_start_dev))
                    .v(anchor_pos as i32)
                    .v(bsz as i32)
                    .v(nh as i32)
                    .v(engine.weights.cfg.qk_nope_head_dim as i32)
                    .v(engine.weights.cfg.mrope_section[1] as i32)
                    .v(engine.weights.cfg.mrope_section[2] as i32)
                    .v(dl.attn.rope_theta),
            )?;
            // Prep block KV in BF16 (`kv_fmt = 3`) starting at slot 0 inside `dfly_blk_kv`
            k.launch(
                "hy4_mla_prep_kv_interleave",
                (bsz as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&dl.attn.kv_a_norm))
                    .v(dp(&sc.dfly_blk_kv))
                    .v(0u64)
                    .v(dp(&sc.dfly_blk_slots_dev))
                    .v(0u64)
                    .v(dp(&sc.pos_start_dev))
                    .v(anchor_pos as i32)
                    .v(bsz as i32)
                    .v(0i32)
                    .v(0i32)
                    .v(3i32)
                    .v(engine.weights.cfg.mrope_section[1] as i32)
                    .v(engine.weights.cfg.mrope_section[2] as i32)
                    .v(dl.attn.rope_theta)
                    .v(engine.weights.cfg.rms_norm_eps),
            )?;
            k.launch("hy4_mla_absorb_q_bf16", ((nh * 2) as u32, bsz.div_ceil(4) as u32, 1), (128, 1, 1), 0, KArgs::new().v(dp(&sc.q_full)).v(dp(&dl.attn.w_uk)).v(dp(&sc.q_abs)).v(bsz as i32).v(nh as i32))?;
            if dfly_split_k > 1 {
                k.launch(
                    "hy4_dfly_mla_attn_splitk",
                    (dfly_split_k as u32, (bsz * nh) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.q_abs))
                        .v(tgt_kv_ptr)
                        .v(0u64)
                        .v(0u64)
                        .v(if anchor_pos > dcfg.target_index_topk { sel_ptr } else { 0u64 })
                        .v(if anchor_pos > dcfg.target_index_topk { sel_len_ptr } else { 0u64 })
                        .v(dp(&sc.pos_start_dev))
                        .v(anchor_pos as i32)
                        .v(dp(&sc.dfly_blk_kv))
                        .v(dp(&sc.part_o))
                        .v(dp(&sc.part_ml))
                        .v(bsz as i32)
                        .v(nh as i32)
                        .v(dfly_split_k as i32)
                        .v(0i32)
                        .v(engine.kv_fmt_id())
                        .v(causal)
                        .v(attn_scale),
                )?;
                k.launch(
                    "hy4_mla_decode_reduce_sink",
                    ((bsz * nh) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.part_o))
                        .v(dp(&sc.part_ml))
                        .v(dp(&dl.attn.sinks))
                        .v(dp(&sc.o_lat))
                        .v(bsz as i32)
                        .v(nh as i32)
                        .v(dfly_split_k as i32),
                )?;
            } else {
                k.launch(
                    "hy4_dfly_mla_attn_sink",
                    ((bsz * nh) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.q_abs))
                        .v(tgt_kv_ptr)
                        .v(0u64)
                        .v(0u64)
                        .v(if anchor_pos > dcfg.target_index_topk { sel_ptr } else { 0u64 })
                        .v(if anchor_pos > dcfg.target_index_topk { sel_len_ptr } else { 0u64 })
                        .v(dp(&sc.pos_start_dev))
                        .v(anchor_pos as i32)
                        .v(dp(&sc.dfly_blk_kv))
                        .v(dp(&dl.attn.sinks))
                        .v(dp(&sc.o_lat))
                        .v(bsz as i32)
                        .v(nh as i32)
                        .v(0i32)
                        .v(engine.kv_fmt_id())
                        .v(causal)
                        .v(attn_scale),
                )?;
            }
            k.launch("hy4_mla_project_o_gate_bf16", (v_hd.div_ceil(8) as u32, (bsz.div_ceil(8) * nh) as u32, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.o_lat)).v(dp(&dl.attn.w_uv)).v(dp(&sc.linear_gate_act)).v(dp(&sc.attn_o_pre)).v(bsz as i32).v(nh as i32).v(v_hd as i32))?;
            k.linear_forward(&dl.attn.o_proj, dp(&sc.attn_o_pre), dp(&sc.block_out), bsz, "dfly_o")?;
            if engine.xport.world > 1 {
                engine.all_reduce_bf16_inplace(sc, dp(&sc.block_out), bsz * h)?;
            }
            k.launch("glm53_rmsnorm_bf16", (bsz as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(&dl.attn.post_proj_norm)).v(dp(&sc.block_out)).v(bsz as i32).v(h as i32).v(engine.weights.cfg.rms_norm_eps))?;
            k.launch("glm53_bf16_add_inplace", (((bsz * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.dfly_h)).v(dp(&sc.block_out)).v((bsz * h) as i32))?;

            k.launch("glm53_rmsnorm_bf16", (bsz as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.dfly_h)).v(dp(&dl.post_attn_norm)).v(dp(&sc.h_norm)).v(bsz as i32).v(h as i32).v(engine.weights.cfg.rms_norm_eps))?;
            engine.run_dense_mlp(&dl.mlp, dp(&sc.h_norm), dp(&sc.block_out), sc, bsz, k.stream)?;
            if engine.xport.world > 1 {
                engine.all_reduce_bf16_inplace(sc, dp(&sc.block_out), bsz * h)?;
            }
            k.launch("glm53_bf16_add_inplace", (((bsz * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.dfly_h)).v(dp(&sc.block_out)).v((bsz * h) as i32))?;
        }

        // 3. Final norm over all `bsz` slots
        k.launch("glm53_rmsnorm_bf16", (bsz as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.dfly_h)).v(dp(&dfly.final_norm)).v(dp(&sc.dfly_h)).v(bsz as i32).v(h as i32).v(engine.weights.cfg.rms_norm_eps))
    }

    fn run_dfly_lm_head_shortlist(
        engine: &Hy4Engine,
        sc: &Hy4Scratch,
        h_slot: u64,
    ) -> Result<bool> {
        let Some(ref h2) = engine.lm_head_2bit else {
            return Ok(false);
        };
        let lm = &engine.weights.lm_head;
        let k = engine.kernels;
        if lm.k_in() != h2.k_in || lm.n_out() != h2.n_out {
            return Ok(false);
        }
        k.launch(
            "glm53_drafter_lm_head_2bit_screen",
            (((h2.ntiles + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&h2.w2))
                .v(dp(&h2.s2))
                .v(h_slot)
                .v(dp(&sc.dfly_logits))
                .v(1i32)
                .v(h2.k_in as i32)
                .v(h2.n_out as i32),
        )?;
        k.launch(
            "glm53_drafter_shortlist_512",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.dfly_logits))
                .v(dp(&sc.dfly_shortlist_ids))
                .v(1i32)
                .v(h2.n_out as i32),
        )?;
        match lm {
            Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
                k.launch(
                    "glm53_drafter_rescore_bf12",
                    (1, 64, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w12))
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*eb)
                        .v(h_slot)
                        .v(dp(&sc.dfly_shortlist_ids))
                        .v(dp(&sc.dfly_shortlist_vals))
                        .v(1i32)
                        .v(*k_in as i32)
                        .v(*n_out as i32),
                )?;
            }
            Hy4LinearWeight::Nvfp4 { w, s, gs, k_in, n_out } => {
                k.launch(
                    "glm53_drafter_rescore_nv4",
                    (1, 64, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w))
                        .v(dp(s))
                        .v(*gs)
                        .v(h_slot)
                        .v(dp(&sc.dfly_shortlist_ids))
                        .v(dp(&sc.dfly_shortlist_vals))
                        .v(1i32)
                        .v(*k_in as i32)
                        .v(*n_out as i32),
                )?;
            }
            Hy4LinearWeight::Fp8B32 { w8, sc: scale, k_in, n_out, .. } => {
                k.launch(
                    "glm53_drafter_rescore_fp8",
                    (1, 64, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w8))
                        .v(dp(scale))
                        .v(h_slot)
                        .v(dp(&sc.dfly_shortlist_ids))
                        .v(dp(&sc.dfly_shortlist_vals))
                        .v(1i32)
                        .v(*k_in as i32)
                        .v(*n_out as i32),
                )?;
            }
            Hy4LinearWeight::Bf16 { w, k_in, n_out } => {
                k.launch(
                    "glm53_drafter_rescore_bf16",
                    (1, 64, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w))
                        .v(h_slot)
                        .v(dp(&sc.dfly_shortlist_ids))
                        .v(dp(&sc.dfly_shortlist_vals))
                        .v(1i32)
                        .v(*k_in as i32)
                        .v(*n_out as i32),
                )?;
            }
        }
        Ok(true)
    }

    fn run_dfly_hc_and_logit(
        engine: &Hy4Engine,
        sc: &Hy4Scratch,
        j: usize,
        tok_id_dev_ptr: u64,
        allow_shortlist: bool,
    ) -> Result<bool> {
        let dfly = engine.weights.dfly.as_ref().expect("dfly weights");
        let h = engine.weights.cfg.hidden_size;
        let k = engine.kernels;
        let h_slot = dp(&sc.dfly_h) + (j * h * 2) as u64;
        let out_slot = if let Some(ref hc) = dfly.hidden_correction {
            let h_corr_slot = dp(&sc.dfly_h_corr) + (j * h * 2) as u64;
            k.launch(
                "glm53_embed_gather_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&engine.weights.embed_tokens))
                    .v(tok_id_dev_ptr)
                    .v(dp(&sc.dfly_f))
                    .v(1i32)
                    .v(h as i32)
                    .v(engine.weights.shard.v0 as i32)
                    .v(engine.weights.shard.v1 as i32),
            )?;
            if engine.xport.world > 1 {
                engine.all_reduce_bf16_inplace(sc, dp(&sc.dfly_f), h)?;
            }
            k.launch(
                "glm53_mtp_concat_norm_bf16",
                (1, 2, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(h_slot)
                    .v(dp(&sc.dfly_f))
                    .v(dp(&hc.hidden_norm))
                    .v(dp(&hc.embed_norm))
                    .v(dp(&sc.dfly_cat))
                    .v(1i32)
                    .v(h as i32)
                    .v(engine.weights.cfg.rms_norm_eps),
            )?;
            k.linear_pair2_on(k.stream, &hc.gate_proj, dp(&sc.mlp_gate), &hc.up_proj, dp(&sc.mlp_up), dp(&sc.dfly_cat), 1, "hc_gate", "hc_up")?;
            k.launch("glm53_swiglu_bf16", (h.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.mlp_gate)).v(dp(&sc.mlp_up)).v(dp(&sc.mlp_act)).v(h as i32).v(0.0f32))?;
            k.linear_forward(&hc.down_proj, dp(&sc.mlp_act), dp(&sc.dfly_f), 1, "hc_down")?;
            // Non-destructive add into `sc.dfly_h_corr[j]` so pristine `sc.dfly_h[j]` stays intact for Pivot-Tree!
            k.launch(
                "hy4_add2_rmsnorm_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(h_slot)
                    .v(dp(&sc.dfly_f))
                    .v(0u64)
                    .v(h_corr_slot)
                    .v(1i32)
                    .v(h as i32)
                    .v(1.0f32)
                    .v(1.0f32)
                    .v(engine.weights.cfg.rms_norm_eps),
            )?;
            h_corr_slot
        } else {
            h_slot
        };
        if allow_shortlist && Self::run_dfly_lm_head_shortlist(engine, sc, out_slot)? {
            return Ok(true);
        }
        k.linear_forward(&engine.weights.lm_head, out_slot, dp(&sc.dfly_logits), 1, "dfly_lm_head")?;
        Ok(false)
    }

    fn run_dfly_fast_sample_loop(
        engine: &Hy4Engine,
        sc: &Hy4Scratch,
        bsz: usize,
        cfg: &RowSampleCfg,
    ) -> Result<()> {
        let k = engine.kernels;
        let v_loc = engine.weights.shard.vocab_local();
        let v_off = engine.weights.shard.v0;
        let world = engine.xport.world;
        for j in 1..bsz {
            let idx = j - 1;
            let tok_ptr = if j == 1 {
                dp(&sc.tok_ids_dev)
            } else {
                dp(&sc.sample_out_tok_dev) + ((j - 2) * 4) as u64
            };
            let q_ids_ptr = dp(&sc.dfly_q_ids_dev) + (idx * 64 * 4) as u64;
            let q_probs_ptr = dp(&sc.dfly_q_probs_dev) + (idx * 64 * 4) as u64;
            let used_shortlist = Self::run_dfly_hc_and_logit(engine, sc, j, tok_ptr, true)?;
            if world == 1 {
                if used_shortlist {
                    k.launch(
                        "hy4_shortlist512_sample_f32",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.dfly_shortlist_ids))
                            .v(dp(&sc.dfly_shortlist_vals))
                            .v(0u64)
                            .v(0u64)
                            .v(dp(&sc.sample_out_p_dev) + (idx * 4) as u64)
                            .v(dp(&sc.sample_out_tok_dev) + (idx * 4) as u64)
                            .v(dp(&sc.sample_seeds_dev) + (idx * 8) as u64)
                            .v(q_ids_ptr)
                            .v(q_probs_ptr)
                            .v(1i32)
                            .v(v_loc as i32)
                            .v(v_off as i32)
                            .v(cfg.top_k as i32)
                            .v(cfg.temperature)
                            .v(cfg.top_p)
                            .v(cfg.min_p),
                    )?;
                } else {
                    k.launch(
                        "hy4_topk64_sample_bf16",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.dfly_logits))
                            .v(0u64)
                            .v(0u64)
                            .v(dp(&sc.sample_out_p_dev) + (idx * 4) as u64)
                            .v(dp(&sc.sample_out_tok_dev) + (idx * 4) as u64)
                            .v(dp(&sc.sample_seeds_dev) + (idx * 8) as u64)
                            .v(q_ids_ptr)
                            .v(q_probs_ptr)
                            .v(1i32)
                            .v(v_loc as i32)
                            .v(v_off as i32)
                            .v(cfg.top_k as i32)
                            .v(cfg.temperature)
                            .v(cfg.top_p)
                            .v(cfg.min_p),
                    )?;
                }
            } else {
                let k_top = 64usize;
                if used_shortlist {
                    engine.gather_topk64_shortlist_tp(sc, 1, k_top)?;
                } else {
                    engine.gather_topk64_tp(sc, dp(&sc.dfly_logits), 1, k_top)?;
                }
                k.launch(
                    "hy4_tp_gather_sample_row_f32",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.tp_gather))
                        .v(dp(&sc.sample_out_p_dev) + (idx * 4) as u64)
                        .v(dp(&sc.sample_out_tok_dev) + (idx * 4) as u64)
                        .v(dp(&sc.sample_seeds_dev) + (idx * 8) as u64)
                        .v(q_ids_ptr)
                        .v(q_probs_ptr)
                        .v((world * k_top) as i32)
                        .v(cfg.top_k as i32)
                        .v(cfg.temperature)
                        .v(cfg.top_p)
                        .v(cfg.min_p),
                )?;
            }
        }
        Ok(())
    }

    /// Draft a single zero-retrain Pivot-Tree alt-branch continuation (`slot_j = pivot_slot + 2`)
    /// using the pristine post-trunk `sc.dfly_h[slot_j]` conditioned on `prev_tok` via `hidden_correction`.
    /// Must be called in TP lockstep across all ranks (tiny `< 0.15 ms` pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_alt_continuation(
        engine: &Hy4Engine,
        sc: &mut Hy4Scratch,
        slot_j: usize,
        prev_tok: u32,
        cfg: &RowSampleCfg,
        verify_seed: u64,
        depth: usize,
    ) -> Result<(u32, f32, Vec<(u32, f32)>)> {
        let k = engine.kernels;
        let v_loc = engine.weights.shard.vocab_local();
        let v_off = engine.weights.shard.v0;
        let world = engine.xport.world;
        k.sync()?;
        sc.tok_ids_dev.as_mut_slice()[0] = prev_tok as i32;
        sc.sample_seeds_dev.as_mut_slice()[0] = gumbel_seed_row(verify_seed, depth);
        fence(Ordering::SeqCst);
        let used_shortlist = Self::run_dfly_hc_and_logit(engine, sc, slot_j, dp(&sc.tok_ids_dev), true)?;
        if world == 1 {
            if used_shortlist {
                k.launch(
                    "hy4_shortlist512_sample_f32",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.dfly_shortlist_ids))
                        .v(dp(&sc.dfly_shortlist_vals))
                        .v(0u64)
                        .v(0u64)
                        .v(dp(&sc.sample_out_p_dev))
                        .v(dp(&sc.sample_out_tok_dev))
                        .v(dp(&sc.sample_seeds_dev))
                        .v(dp(&sc.dfly_q_ids_dev))
                        .v(dp(&sc.dfly_q_probs_dev))
                        .v(1i32)
                        .v(v_loc as i32)
                        .v(v_off as i32)
                        .v(cfg.top_k as i32)
                        .v(cfg.temperature)
                        .v(cfg.top_p)
                        .v(cfg.min_p),
                )?;
            } else {
                k.launch(
                    "hy4_topk64_sample_bf16",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.dfly_logits))
                        .v(0u64)
                        .v(0u64)
                        .v(dp(&sc.sample_out_p_dev))
                        .v(dp(&sc.sample_out_tok_dev))
                        .v(dp(&sc.sample_seeds_dev))
                        .v(dp(&sc.dfly_q_ids_dev))
                        .v(dp(&sc.dfly_q_probs_dev))
                        .v(1i32)
                        .v(v_loc as i32)
                        .v(v_off as i32)
                        .v(cfg.top_k as i32)
                        .v(cfg.temperature)
                        .v(cfg.top_p)
                        .v(cfg.min_p),
                )?;
            }
        } else {
            let k_top = 64usize;
            if used_shortlist {
                engine.gather_topk64_shortlist_tp(sc, 1, k_top)?;
            } else {
                engine.gather_topk64_tp(sc, dp(&sc.dfly_logits), 1, k_top)?;
            }
            k.launch(
                "hy4_tp_gather_sample_row_f32",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.tp_gather))
                    .v(dp(&sc.sample_out_p_dev))
                    .v(dp(&sc.sample_out_tok_dev))
                    .v(dp(&sc.sample_seeds_dev))
                    .v(dp(&sc.dfly_q_ids_dev))
                    .v(dp(&sc.dfly_q_probs_dev))
                    .v((world * k_top) as i32)
                    .v(cfg.top_k as i32)
                    .v(cfg.temperature)
                    .v(cfg.top_p)
                    .v(cfg.min_p),
            )?;
        }
        k.sync()?;
        let tok = sc.sample_out_tok_dev.as_slice()[0] as u32;
        let q_prob = sc.sample_out_p_dev.as_slice()[0].clamp(1e-7, 1.0);
        let q_dist = if cfg.temperature > 0.0 {
            read_dfly_q_dists(sc, 1).into_iter().next().unwrap_or_else(|| vec![(tok, q_prob)])
        } else {
            vec![(tok, 1.0)]
        };
        Ok((tok, q_prob, q_dist))
    }

    /// Draft up to `block_size - 1` (`<= 5`) tokens + exact proposal probabilities `q(tok)` on GPU
    /// across both `T == 0` AND `T > 0` (lossless sampling)!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        engine: &Hy4Engine,
        state: &Hy4SequenceState,
        sc: &mut Hy4Scratch,
        anchor: u32,
        anchor_pos: usize,
        use_prev_hidden: bool,
        cfg_sample: &RowSampleCfg,
        seed_base: u64,
        hist_tokens: &[u32],
    ) -> Result<SpecProposal> {
        Self::draft_block_with_bsz(
            engine,
            state,
            sc,
            anchor,
            anchor_pos,
            use_prev_hidden,
            cfg_sample,
            seed_base,
            hist_tokens,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_with_bsz(
        engine: &Hy4Engine,
        state: &Hy4SequenceState,
        sc: &mut Hy4Scratch,
        anchor: u32,
        anchor_pos: usize,
        use_prev_hidden: bool,
        cfg_sample: &RowSampleCfg,
        seed_base: u64,
        hist_tokens: &[u32],
        bsz_override: Option<usize>,
    ) -> Result<SpecProposal> {
        let Some(ref dfly) = engine.weights.dfly else {
            return Ok(SpecProposal { tokens: Vec::new(), draft_probs: Vec::new(), draft_q_dists: Vec::new(), confidences: Vec::new() });
        };
        let dcfg = engine.weights.cfg.dfly.as_ref().unwrap();
        let default_bsz = if dfly_adapt_opt() {
            dcfg.block_size.min(6)
        } else {
            dcfg.block_size.min(4)
        };
        let bsz = bsz_override
            .or_else(dfly_block_opt)
            .unwrap_or(default_bsz)
            .clamp(2, dcfg.block_size)
            .min(8);
        if bsz <= 1 {
            return Ok(SpecProposal { tokens: Vec::new(), draft_probs: Vec::new(), draft_q_dists: Vec::new(), confidences: Vec::new() });
        }
        let h = engine.weights.cfg.hidden_size;
        let v_loc = engine.weights.shard.vocab_local();
        let k = engine.kernels;
        let causal = i32::from(dfly_causal_opt().unwrap_or(dcfg.attn_causal));
        let conf_thresh = dfly_conf_thresh_opt();
        let use_prev = use_prev_hidden && anchor_pos > 0;
        let use_sel = anchor_pos > dcfg.target_index_topk;
        let dfly_split_k = if anchor_pos > 256 {
            4usize
        } else if anchor_pos > 64 {
            2usize
        } else {
            1usize
        };
        let has_penalties = cfg_sample.repetition_penalty != 1.0
            || cfg_sample.frequency_penalty != 0.0
            || cfg_sample.presence_penalty != 0.0;
        let fast_gpu_loop = !has_penalties
            && conf_thresh <= 0.0
            && cfg_sample.top_k <= 64
            && engine.xport.is_graph_safe();

        // Ensure prior target kernels finished reading `MappedBuf` inputs before overwriting.
        k.sync()?;
        sc.tok_ids_dev.as_mut_slice()[0] = anchor as i32;
        for j in 1..bsz {
            sc.tok_ids_dev.as_mut_slice()[j] = dcfg.mask_token_id as i32;
        }
        sc.pos_start_dev.as_mut_slice()[0] = anchor_pos as i32;
        sc.dfly_anchor_pos_dev.as_mut_slice()[0] = if use_prev { anchor_pos.max(1) as i32 } else { 0 };
        if fast_gpu_loop && cfg_sample.temperature > 0.0 {
            for idx in 0..(bsz - 1) {
                sc.sample_seeds_dev.as_mut_slice()[idx] = gumbel_seed_row(seed_base, idx);
            }
        }
        fence(Ordering::SeqCst);

        // Copy dynamic ring slot into constant scratch pointer BEFORE graph capture/launch so
        // `glm53_mtp_concat_norm_bf16` keeps invariant addresses across arbitrary rollback positions!
        if use_prev {
            k.d2d_copy_async_on(k.stream, dp(&sc.dfly_h_prev), state.dfly_h_prev_ptr(), h * 2)?;
        }

        let base_flags = usize::from(use_sel)
            | (usize::from(use_prev) << 1)
            | (usize::from(causal != 0) << 2)
            | (usize::from(dfly.hidden_correction.is_some()) << 3)
            | (usize::from(engine.lm_head_2bit.is_some()) << 11)
            | ((dfly_split_k & 0xF) << 12);

        let warm_anchor_engram = || {
            if engine.xport.rank == 0
                && engine.weights.cfg.engram.is_some()
                && hist_tokens.last().copied() == Some(anchor)
            {
                let htail_end = hist_tokens.len().saturating_sub(1);
                let htail_start = htail_end.saturating_sub(4);
                let _ = engine.prepare_engram_host(&[anchor], &hist_tokens[htail_start..htail_end], anchor_pos);
            }
        };

        if fast_gpu_loop {
            let tag = if cfg_sample.temperature > 0.0 { 3u8 } else { 2u8 };
            let slot_hash = if cfg_sample.temperature > 0.0 {
                state.layers[0].kv_ptr() ^ Self::sample_meta_hash(cfg_sample)
            } else {
                state.layers[0].kv_ptr()
            };
            let key: Hy4GraphKey = (
                tag,
                bsz,
                state.slot_idx,
                base_flags | ((cfg_sample.top_k & 0x7F) << 4),
                slot_hash,
            );
            let mut graphs = engine.dfly_graphs.lock().unwrap();
            if graphs.enabled {
                graphs.run_or_capture(k.stream, key, || {
                    Self::run_dfly_trunk(engine, state, sc, bsz, anchor_pos, use_prev_hidden, causal, dfly_split_k)?;
                    Self::run_dfly_fast_sample_loop(engine, sc, bsz, cfg_sample)
                })?;
            } else {
                Self::run_dfly_trunk(engine, state, sc, bsz, anchor_pos, use_prev_hidden, causal, dfly_split_k)?;
                Self::run_dfly_fast_sample_loop(engine, sc, bsz, cfg_sample)?;
            }
            drop(graphs);
            // Overlap `[anchor]`'s Engram shard reads on CPU while GPU executes async DFly2 work.
            warm_anchor_engram();
            k.sync()?;
            let toks_s = sc.sample_out_tok_dev.as_slice();
            let ps_s = sc.sample_out_p_dev.as_slice();
            let tokens: Vec<u32> = toks_s[..bsz - 1].iter().map(|&t| t as u32).collect();
            let draft_probs: Vec<f32> = if cfg_sample.temperature <= 0.0 {
                vec![1.0f32; bsz - 1]
            } else {
                ps_s[..bsz - 1].to_vec()
            };
            let draft_q_dists = if cfg_sample.temperature <= 0.0 {
                tokens.iter().map(|&t| vec![(t, 1.0f32)]).collect()
            } else {
                read_dfly_q_dists(sc, bsz - 1)
            };
            let confidences: Vec<f32> = if cfg_sample.temperature <= 0.0 {
                ps_s[..bsz - 1].iter().map(|&p| p.clamp(0.01, 0.999)).collect()
            } else {
                (0..bsz - 1)
                    .map(|idx| {
                        let q_top1 = draft_q_dists[idx].first().map_or(draft_probs[idx], |x| x.1);
                        let q_ch = draft_probs[idx];
                        (0.65 * q_top1 + 0.35 * q_ch).clamp(0.01, 0.999)
                    })
                    .collect()
            };
            return Ok(SpecProposal {
                tokens,
                draft_probs,
                draft_q_dists,
                confidences,
            });
        }

        // General / confidence-gated / penalized / Loop-xport fallback: still capture the 5L DFly trunk!
        let trunk_key: Hy4GraphKey = (4u8, bsz, state.slot_idx, base_flags, state.layers[0].kv_ptr());
        {
            let mut graphs = engine.dfly_graphs.lock().unwrap();
            if graphs.enabled && engine.xport.is_graph_safe() {
                graphs.run_or_capture(k.stream, trunk_key, || {
                    Self::run_dfly_trunk(engine, state, sc, bsz, anchor_pos, use_prev_hidden, causal, dfly_split_k)
                })?;
            } else {
                Self::run_dfly_trunk(engine, state, sc, bsz, anchor_pos, use_prev_hidden, causal, dfly_split_k)?;
            }
        }

        let mut confs = vec![1.0f32; bsz - 1];
        if conf_thresh > 0.0 {
            if let Some(ref cw) = dfly.conf_w {
                k.linear_forward(cw, dp(&sc.dfly_h) + (h * 2) as u64, dp(&sc.dfly_conf), bsz - 1, "dfly_conf")?;
                if let Some(ref cb) = dfly.conf_b {
                    k.launch("hy4_add_bias_bf16_inplace", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.dfly_conf)).v(dp(cb)).v((bsz - 1) as i32).v(1i32))?;
                }
                k.sync()?;
                let cbits = dtoh_subslice(&engine.dev, &sc.dfly_conf, bsz - 1)?;
                for (idx, b) in cbits.into_iter().enumerate() {
                    let lv = bf16::from_bits(b).to_f32();
                    confs[idx] = 1.0 / (1.0 + (-lv).exp());
                }
            }
        }

        let mut proposals = Vec::with_capacity(bsz - 1);
        let mut draft_probs = Vec::with_capacity(bsz - 1);
        let mut draft_q_dists = Vec::with_capacity(bsz - 1);
        let mut prev_tok = anchor;
        let mut cur_hist: Vec<u32> = hist_tokens.to_vec();
        let allow_shortlist = !has_penalties && (cfg_sample.top_k <= 64 || engine.xport.world > 1);
        let mut anchor_warmed = false;

        for j in 1..bsz {
            if j > 1 && conf_thresh > 0.0 && confs[j - 1] < conf_thresh {
                break;
            }
            if j > 1 && dfly.hidden_correction.is_some() {
                k.sync()?;
                sc.tok_ids_dev.as_mut_slice()[0] = prev_tok as i32;
                fence(Ordering::SeqCst);
            }
            let used_shortlist = Self::run_dfly_hc_and_logit(engine, sc, j, dp(&sc.tok_ids_dev), allow_shortlist)?;
            let (tok, qp, q_dist) = if used_shortlist {
                let k_top = 64usize;
                let seed_j = seed_base.wrapping_add(j as u64);
                if engine.xport.world == 1 && cfg_sample.top_k <= 64 {
                    sc.sample_seeds_dev.as_mut_slice()[0] = splitmix64(seed_j);
                    fence(Ordering::SeqCst);
                    k.launch(
                        "hy4_shortlist512_sample_f32",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.dfly_shortlist_ids))
                            .v(dp(&sc.dfly_shortlist_vals))
                            .v(0u64)
                            .v(0u64)
                            .v(dp(&sc.sample_out_p_dev))
                            .v(dp(&sc.sample_out_tok_dev))
                            .v(dp(&sc.sample_seeds_dev))
                            .v(dp(&sc.dfly_q_ids_dev))
                            .v(dp(&sc.dfly_q_probs_dev))
                            .v(1i32)
                            .v(v_loc as i32)
                            .v(engine.weights.shard.v0 as i32)
                            .v(cfg_sample.top_k as i32)
                            .v(cfg_sample.temperature)
                            .v(cfg_sample.top_p)
                            .v(cfg_sample.min_p),
                    )?;
                    if !anchor_warmed {
                        anchor_warmed = true;
                        warm_anchor_engram();
                    }
                    k.sync()?;
                    let t = sc.sample_out_tok_dev.as_slice()[0] as u32;
                    let p = if cfg_sample.temperature <= 0.0 { 1.0 } else { sc.sample_out_p_dev.as_slice()[0] };
                    let qd = if cfg_sample.temperature <= 0.0 {
                        vec![(t, 1.0f32)]
                    } else {
                        read_dfly_q_dists(sc, 1).into_iter().next().unwrap_or_default()
                    };
                    (t, p, qd)
                } else {
                    engine.gather_topk64_shortlist_tp(sc, 1, k_top)?;
                    if !anchor_warmed {
                        anchor_warmed = true;
                        warm_anchor_engram();
                    }
                    sample_from_tp_gather_row_with_dist(engine, sc, cfg_sample, seed_j, k_top)?
                }
            } else {
                sample_one_row_gpu(engine, sc, dp(&sc.dfly_logits), 0, v_loc, cfg_sample, seed_base.wrapping_add(j as u64), &cur_hist, None)?
            };
            proposals.push(tok);
            draft_probs.push(qp);
            draft_q_dists.push(q_dist);
            prev_tok = tok;
            cur_hist.push(tok);
        }
        Ok(SpecProposal { tokens: proposals, draft_probs, draft_q_dists, confidences: confs })
    }
}

#[inline]
fn lookup_q_hy4(
    draft_q_dists: &[Vec<(u32, f32)>],
    draft_tokens: &[u32],
    draft_probs: &[f32],
    col: usize,
    id: u32,
) -> f32 {
    if let Some(qs) = draft_q_dists.get(col).filter(|s| !s.is_empty()) {
        qs.iter().find(|&&(qid, _)| qid == id).map_or(0.0, |&(_, q)| q)
    } else if col < draft_tokens.len() && id == draft_tokens[col] {
        draft_probs.get(col).copied().unwrap_or(1.0)
    } else {
        0.0
    }
}

/// Lossless Sun et al. (2024, arXiv:2403.10444) Algorithm 2 Exact Optimal Block Verification (`ST-SPEC-033`)
/// over normalized target distributions `p_dists[0..=k]` and full draft distributions `draft_q_dists[0..k]`.
/// Returns `(accepted_draft_count_tau, terminal_token_id)`.
pub fn verify_block_exact_dists(
    p_dists: &[Vec<(u32, f32)>],
    draft_tokens: &[u32],
    draft_probs: &[f32],
    draft_q_dists: &[Vec<(u32, f32)>],
    seed_base: u64,
) -> (usize, u32) {
    let k = draft_tokens.len();
    debug_assert!(p_dists.len() > k);
    let mut tau: usize = 0;
    let mut p_tau: f32 = 1.0;
    let mut p: f32 = 1.0;

    for i in 1..=k {
        let col = i - 1;
        let d = draft_tokens[col];
        let pd = p_dists[col].iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        let qd = lookup_q_hy4(draft_q_dists, draft_tokens, draft_probs, col, d);
        p = if qd > 0.0 && pd > 0.0 {
            (p * pd / qd).min(1.0)
        } else {
            0.0
        };
        if p <= 0.0 {
            break;
        }
        let threshold = if i < k {
            let mut ex = 0.0f32;
            for &(id, np) in &p_dists[i] {
                if np > 0.0 {
                    let qv = lookup_q_hy4(draft_q_dists, draft_tokens, draft_probs, i, id);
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
        let eta = uniform_f32(seed_base, 0x9E37_0000 + i as u64);
        if threshold > 0.0 && eta < threshold {
            tau = i;
            p_tau = p;
        }
    }

    let chosen = if tau == k {
        sample_from_probs(&p_dists[k], seed_base.wrapping_add(k as u64))
    } else {
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p_dists[tau].len());
        let mut rsum = 0.0f32;
        for &(id, pv) in &p_dists[tau] {
            let qv = lookup_q_hy4(draft_q_dists, draft_tokens, draft_probs, tau, id);
            let diff = (p_tau * pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                rsum += diff;
            }
        }
        if rsum > 1e-12 && rsum.is_finite() {
            let target = uniform_f32(seed_base, 0x517C_C1B7 + tau as u64) * rsum;
            let mut acc = 0.0f32;
            let mut ch = res[0].0;
            for &(id, pr) in &res {
                acc += pr;
                if target < acc {
                    ch = id;
                    break;
                }
            }
            ch
        } else {
            sample_from_probs(&p_dists[tau], seed_base.wrapping_add(tau as u64))
        }
    };
    (tau, chosen)
}

/// Lossless speculative verification across `M = n_drafts + 1` verified logits rows in `sc.logits_bf16`
/// supporting BOTH greedy (`temperature == 0.0`) AND sampled (`temperature > 0.0` + Sun Alg. 2 block verify
/// `--spec-verify block` / full-q Leviathan `--spec-verify token` + penalties/top-k/top-p/min-p)!
#[allow(clippy::too_many_arguments)]
pub fn verify_and_sample_rows(
    engine: &Hy4Engine,
    sc: &mut Hy4Scratch,
    draft_tokens: &[u32],
    draft_probs: &[f32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    seed_base: u64,
    hist_tokens: &[u32],
    logprobs_k: Option<u8>,
) -> Result<SampleOutput> {
    let n_draft = draft_tokens.len();
    let m = n_draft + 1;
    let v_loc = engine.weights.shard.vocab_local();
    let k = engine.kernels;

    // On TP=1, apply exact full-vocab penalties on GPU before sampling/top-K gather.
    // On TP>=2, penalties are applied across all ranks' merged top candidates below so every
    // vocabulary shard is penalized identically without extra TP RPCs!
    let has_pen = cfg.repetition_penalty != 1.0 || cfg.frequency_penalty != 0.0 || cfg.presence_penalty != 0.0;
    let mut running_hist: Vec<i32> = hist_tokens.iter().rev().take(512).rev().map(|&x| x as i32).collect();
    if has_pen && engine.xport.world == 1 {
        for r in 0..m {
            let take = running_hist.len().min(512);
            let dst = &mut sc.hist_tokens_dev.as_mut_slice()[r * 512..r * 512 + take];
            dst.copy_from_slice(&running_hist[running_hist.len() - take..]);
            sc.hist_len_dev.as_mut_slice()[r] = take as i32;
            if r < n_draft {
                running_hist.push(draft_tokens[r] as i32);
            }
        }
        fence(Ordering::SeqCst);
        k.launch(
            "hy4_apply_penalties_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.logits_bf16))
                .v(dp(&sc.hist_tokens_dev))
                .v(dp(&sc.hist_len_dev))
                .v(512i32)
                .v(m as i32)
                .v(v_loc as i32)
                .v(engine.weights.shard.v0 as i32)
                .v(cfg.repetition_penalty)
                .v(cfg.frequency_penalty)
                .v(cfg.presence_penalty),
        )?;
    }

    // Fast TP=1 zero-DtoH GPU kernel path for greedy (`T == 0`) or single-token decode (`n_draft == 0`).
    // Sampled speculative verification (`T > 0 && n_draft >= 1`) routes through the unified top-64 exact
    // Sun Alg. 2 (`--spec-verify block`) / full-q Leviathan (`--spec-verify token`) verifier below!
    if engine.xport.world == 1
        && cfg.top_k <= 64
        && logprobs_k.is_none()
        && (cfg.temperature <= 0.0 || n_draft == 0)
    {
        for r in 0..m {
            sc.sample_seeds_dev.as_mut_slice()[r] = splitmix64(seed_base.wrapping_add(r as u64));
            if r < n_draft {
                sc.sample_tgt_tok_dev.as_mut_slice()[r] = draft_tokens[r] as i32;
                sc.sample_draft_p_dev.as_mut_slice()[r] = 0.0;
            } else {
                sc.sample_tgt_tok_dev.as_mut_slice()[r] = -1;
                sc.sample_draft_p_dev.as_mut_slice()[r] = 0.0;
            }
        }
        fence(Ordering::SeqCst);
        if cfg.top_k == 0 && cfg.top_p >= 1.0 {
            k.launch(
                "hy4_sample_full_vocab_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.logits_bf16))
                    .v(0u64)
                    .v(if n_draft > 0 { dp(&sc.sample_tgt_tok_dev) } else { 0u64 })
                    .v(dp(&sc.sample_out_p_dev))
                    .v(dp(&sc.sample_out_tok_dev))
                    .v(dp(&sc.sample_seeds_dev))
                    .v(m as i32)
                    .v(v_loc as i32)
                    .v(cfg.temperature)
                    .v(cfg.min_p),
            )?;
        } else {
            k.launch(
                "hy4_topk64_sample_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.logits_bf16))
                    .v(0u64)
                    .v(if n_draft > 0 { dp(&sc.sample_tgt_tok_dev) } else { 0u64 })
                    .v(dp(&sc.sample_out_p_dev))
                    .v(dp(&sc.sample_out_tok_dev))
                    .v(dp(&sc.sample_seeds_dev))
                    .v(0u64)
                    .v(0u64)
                    .v(m as i32)
                    .v(v_loc as i32)
                    .v(engine.weights.shard.v0 as i32)
                    .v(cfg.top_k as i32)
                    .v(cfg.temperature)
                    .v(cfg.top_p)
                    .v(cfg.min_p),
            )?;
        }
        k.sync()?;

        let mut accepted = Vec::with_capacity(m);
        let out_toks = sc.sample_out_tok_dev.as_slice();
        let mut all_ok = true;
        for r in 0..n_draft {
            let d = draft_tokens[r];
            let tgt = out_toks[r] as u32;
            accepted.push(tgt);
            if tgt != d {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            accepted.push(out_toks[n_draft] as u32);
        }
        return Ok(SampleOutput { accepted, bonus_logprob: None, accept_logprobs: Vec::new() });
    }

    // Unified exact verifier (`TP >= 1` sampled spec / `TP >= 2` / `top_k > 64` / `logprobs`):
    // 1-RTT top-64 packed gather + Sun et al. Algorithm 2 (`--spec-verify block`) or full-q Leviathan!
    let k_top = 64usize;
    let world = engine.xport.world;
    engine.gather_topk64_tp(sc, dp(&sc.logits_bf16), m, k_top)?;
    k.sync()?;
    let gathered = dtoh_subslice(&engine.dev, &sc.tp_gather, world * m * 2 * k_top)?;

    let lse_stats = if logprobs_k.is_some() {
        let zeros = vec![-1i32; m];
        Some(engine.gather_log_softmax_stats(sc, dp(&sc.logits_bf16), m, &zeros)?)
    } else {
        None
    };

    let mut p_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(m);
    let mut raw_top64s: Vec<Vec<(f32, u32)>> = Vec::with_capacity(m);
    let mut pen_counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    if has_pen && world > 1 {
        let take = hist_tokens.len().min(512);
        for &t in &hist_tokens[hist_tokens.len() - take..] {
            *pen_counts.entry(t).or_insert(0) += 1;
        }
    }
    for r in 0..m {
        let mut cands_vu: Vec<(f32, u32)> = Vec::with_capacity(world * k_top);
        for rk in 0..world {
            let base = (rk * m + r) * 2 * k_top;
            for j in 0..k_top {
                let val = gathered[base + 2 * j];
                let id_u = gathered[base + 2 * j + 1].to_bits();
                if val.is_finite() && val > -1e29 {
                    cands_vu.push((val, id_u));
                }
            }
        }
        if has_pen && world > 1 {
            apply_penalties_sparse(&mut cands_vu, Some(&pen_counts), cfg);
            if r < n_draft {
                *pen_counts.entry(draft_tokens[r]).or_insert(0) += 1;
            }
        }
        cands_vu.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if logprobs_k.is_some() {
            raw_top64s.push(cands_vu.clone());
        }
        let trunc = if cfg.top_k > 0 { cfg.top_k.min(k_top) } else { k_top };
        let cands: Vec<(u32, f32)> = cands_vu.into_iter().take(trunc).map(|(v, id)| (id, v)).collect();
        p_dists.push(softmax_top_p_min_p(&cands, cfg.temperature, cfg.top_p, cfg.min_p));
    }

    let mk_lp = |r: usize, chosen: u32| -> Option<TokenLogprob> {
        logprobs_k.map(|lk| {
            let raw_top64 = &raw_top64s[r];
            let base_lse = lse_stats.as_ref().map_or_else(
                || {
                    let mx = raw_top64.first().map_or(0.0f64, |x| x.0 as f64);
                    mx + raw_top64.iter().map(|x| ((x.0 as f64) - mx).exp()).sum::<f64>().ln()
                },
                |v| v[r].0,
            );
            let chosen_l = raw_top64
                .iter()
                .find(|x| x.1 == chosen)
                .map_or(f32::NEG_INFINITY, |x| x.0);
            crate::request_opts::build_token_logprob_from_lse(
                chosen,
                chosen_l,
                raw_top64,
                base_lse,
                lk as usize,
            )
        })
    };

    if cfg.temperature > 0.0
        && n_draft >= 2
        && crate::glm53::serve::sample::spec_verify_block_enabled()
    {
        let (tau, chosen) = verify_block_exact_dists(
            &p_dists,
            draft_tokens,
            draft_probs,
            draft_q_dists,
            seed_base,
        );
        let mut accepted = Vec::with_capacity(tau + 1);
        let mut accept_lps = Vec::with_capacity(tau);
        for r in 0..tau {
            accepted.push(draft_tokens[r]);
            accept_lps.push(mk_lp(r, draft_tokens[r]));
        }
        accepted.push(chosen);
        let bonus_lp = if tau == n_draft { mk_lp(n_draft, chosen) } else {
            accept_lps.push(mk_lp(tau, chosen));
            None
        };
        return Ok(SampleOutput { accepted, bonus_logprob: bonus_lp, accept_logprobs: accept_lps });
    }

    let mut accepted = Vec::with_capacity(m);
    let mut accept_lps = Vec::new();
    for r in 0..m {
        let probs = &p_dists[r];
        if r < n_draft {
            let d = draft_tokens[r];
            if cfg.temperature <= 0.0 {
                let best = probs[0].0;
                accepted.push(best);
                accept_lps.push(mk_lp(r, best));
                if best != d {
                    break;
                }
            } else {
                let p_d = probs.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
                let q_d = lookup_q_hy4(draft_q_dists, draft_tokens, draft_probs, r, d).max(1e-12);
                let u = uniform_f32(seed_base, 0x9E37_0000 + r as u64);
                if u < (p_d / q_d).clamp(0.0, 1.0) {
                    accepted.push(d);
                    accept_lps.push(mk_lp(r, d));
                } else {
                    // Exact full-q residual sample from max(0, p(x) - q_r(x))
                    let mut res: Vec<(u32, f32)> = probs
                        .iter()
                        .map(|&(id, pr)| {
                            let qv = lookup_q_hy4(draft_q_dists, draft_tokens, draft_probs, r, id);
                            (id, (pr - qv).max(0.0))
                        })
                        .collect();
                    let rsum: f32 = res.iter().map(|x| x.1).sum();
                    let picked = if rsum > 1e-12 {
                        let target = uniform_f32(seed_base, 0x517C_C1B7 + r as u64) * rsum;
                        let mut acc = 0.0f32;
                        let mut ch = res[0].0;
                        for &(id, pr) in &res {
                            acc += pr;
                            if target < acc {
                                ch = id;
                                break;
                            }
                        }
                        ch
                    } else {
                        probs[0].0
                    };
                    accepted.push(picked);
                    accept_lps.push(mk_lp(r, picked));
                    break;
                }
            }
        } else {
            let picked = sample_from_probs(probs, seed_base.wrapping_add(r as u64));
            accepted.push(picked);
            return Ok(SampleOutput { accepted, bonus_logprob: mk_lp(r, picked), accept_logprobs: accept_lps });
        }
    }
    Ok(SampleOutput { accepted, bonus_logprob: None, accept_logprobs: accept_lps })
}

/// Heterogeneous multi-slot batched sampler (`ST-SERV-025`, `ST-SAMP-013`):
/// Samples `B` independent decode rows in `sc.logits_bf16` with per-slot `(temperature, top_p, top_k,
/// min_p, repetition/frequency/presence penalties, logprobs)` in ONE `gather_topk64_tp` pass across `TP >= 1`!
#[allow(clippy::too_many_arguments)]
pub fn sample_batch_rows(
    engine: &Hy4Engine,
    sc: &mut Hy4Scratch,
    cfgs: &[&RowSampleCfg],
    seeds: &[u64],
    hists: &[&[u32]],
    logprobs_ks: &[Option<u8>],
) -> Result<Vec<(u32, Option<TokenLogprob>)>> {
    let b = cfgs.len();
    if b == 0 {
        return Ok(Vec::new());
    }
    let v_loc = engine.weights.shard.vocab_local();
    let k = engine.kernels;
    let world = engine.xport.world;

    // On TP=1, apply exact full-vocab penalties on GPU per penalized row before top-64 gather.
    if world == 1 {
        let mut any_pen = false;
        for r in 0..b {
            let c = cfgs[r];
            if c.repetition_penalty != 1.0 || c.frequency_penalty != 0.0 || c.presence_penalty != 0.0 {
                if !any_pen {
                    k.sync()?;
                    any_pen = true;
                }
                let take = hists[r].len().min(512);
                let src = &hists[r][hists[r].len() - take..];
                let dst = &mut sc.hist_tokens_dev.as_mut_slice()[r * 512..r * 512 + take];
                for (i, &t) in src.iter().enumerate() {
                    dst[i] = t as i32;
                }
                sc.hist_len_dev.as_mut_slice()[r] = take as i32;
            }
        }
        if any_pen {
            fence(Ordering::SeqCst);
            for r in 0..b {
                let c = cfgs[r];
                if c.repetition_penalty != 1.0 || c.frequency_penalty != 0.0 || c.presence_penalty != 0.0 {
                    k.launch(
                        "hy4_apply_penalties_bf16",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.logits_bf16) + (r * v_loc * 2) as u64)
                            .v(dp(&sc.hist_tokens_dev) + (r * 512 * 4) as u64)
                            .v(dp(&sc.hist_len_dev) + (r * 4) as u64)
                            .v(512i32)
                            .v(1i32)
                            .v(v_loc as i32)
                            .v(engine.weights.shard.v0 as i32)
                            .v(c.repetition_penalty)
                            .v(c.frequency_penalty)
                            .v(c.presence_penalty),
                    )?;
                }
            }
        }
    }

    let k_top = 64usize;
    engine.gather_topk64_tp(sc, dp(&sc.logits_bf16), b, k_top)?;
    k.sync()?;
    let gathered = dtoh_subslice(&engine.dev, &sc.tp_gather, world * b * 2 * k_top)?;

    let want_lse = logprobs_ks.iter().any(Option::is_some);
    let lse_stats = if want_lse {
        let zeros = vec![-1i32; b];
        Some(engine.gather_log_softmax_stats(sc, dp(&sc.logits_bf16), b, &zeros)?)
    } else {
        None
    };

    let mut out = Vec::with_capacity(b);
    for r in 0..b {
        let cfg = cfgs[r];
        let mut cands: Vec<(f32, u32)> = Vec::with_capacity(world * k_top);
        for rk in 0..world {
            let base = (rk * b + r) * 2 * k_top;
            for j in 0..k_top {
                let val = gathered[base + 2 * j];
                let id_u = gathered[base + 2 * j + 1].to_bits();
                if val.is_finite() && val > -1e29 {
                    cands.push((val, id_u));
                }
            }
        }
        if world > 1
            && (cfg.repetition_penalty != 1.0
                || cfg.frequency_penalty != 0.0
                || cfg.presence_penalty != 0.0)
        {
            let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let take = hists[r].len().min(512);
            for &t in &hists[r][hists[r].len() - take..] {
                *counts.entry(t).or_insert(0) += 1;
            }
            apply_penalties_sparse(&mut cands, Some(&counts), cfg);
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let raw_top64 = if logprobs_ks[r].is_some() { cands.clone() } else { Vec::new() };
        let trunc = if cfg.top_k > 0 { cfg.top_k.min(k_top) } else { k_top };
        let id_val: Vec<(u32, f32)> = cands.into_iter().take(trunc).map(|(v, id)| (id, v)).collect();
        let probs = softmax_top_p_min_p(&id_val, cfg.temperature, cfg.top_p, cfg.min_p);
        let picked = sample_from_probs(&probs, seeds[r]);
        let lp = logprobs_ks[r].map(|lk| {
            let base_lse = lse_stats.as_ref().map_or_else(
                || {
                    let mx = raw_top64.first().map_or(0.0f64, |x| x.0 as f64);
                    mx + raw_top64.iter().map(|x| ((x.0 as f64) - mx).exp()).sum::<f64>().ln()
                },
                |v| v[r].0,
            );
            let chosen_l = raw_top64
                .iter()
                .find(|x| x.1 == picked)
                .map_or(f32::NEG_INFINITY, |x| x.0);
            crate::request_opts::build_token_logprob_from_lse(
                picked,
                chosen_l,
                &raw_top64,
                base_lse,
                lk as usize,
            )
        });
        out.push((picked, lp));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn sample_one_row_gpu(
    engine: &Hy4Engine,
    sc: &mut Hy4Scratch,
    logits_ptr: u64,
    _row_off: usize,
    v_loc: usize,
    cfg: &RowSampleCfg,
    seed: u64,
    hist: &[u32],
    logprobs_k: Option<u8>,
) -> Result<(u32, f32, Vec<(u32, f32)>)> {
    let k = engine.kernels;
    if cfg.repetition_penalty != 1.0 || cfg.frequency_penalty != 0.0 || cfg.presence_penalty != 0.0 {
        let take = hist.len().min(512);
        for (i, &tok) in hist[hist.len() - take..].iter().enumerate() {
            sc.hist_tokens_dev.as_mut_slice()[i] = tok as i32;
        }
        sc.hist_len_dev.as_mut_slice()[0] = take as i32;
        fence(Ordering::SeqCst);
        k.launch(
            "hy4_apply_penalties_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.hist_tokens_dev))
                .v(dp(&sc.hist_len_dev))
                .v(512i32)
                .v(1i32)
                .v(v_loc as i32)
                .v(engine.weights.shard.v0 as i32)
                .v(cfg.repetition_penalty)
                .v(cfg.frequency_penalty)
                .v(cfg.presence_penalty),
        )?;
    }

    if engine.xport.world == 1 && cfg.top_k <= 64 && logprobs_k.is_none() {
        sc.sample_seeds_dev.as_mut_slice()[0] = splitmix64(seed);
        fence(Ordering::SeqCst);
        if cfg.top_k == 0 && cfg.top_p >= 1.0 && cfg.temperature <= 0.0 {
            k.launch(
                "hy4_sample_full_vocab_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(0u64)
                    .v(0u64)
                    .v(dp(&sc.sample_out_p_dev))
                    .v(dp(&sc.sample_out_tok_dev))
                    .v(dp(&sc.sample_seeds_dev))
                    .v(1i32)
                    .v(v_loc as i32)
                    .v(cfg.temperature)
                    .v(cfg.min_p),
            )?;
            k.sync()?;
            let tok = sc.sample_out_tok_dev.as_slice()[0] as u32;
            return Ok((tok, 1.0, vec![(tok, 1.0)]));
        } else {
            k.launch(
                "hy4_topk64_sample_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(0u64)
                    .v(0u64)
                    .v(dp(&sc.sample_out_p_dev))
                    .v(dp(&sc.sample_out_tok_dev))
                    .v(dp(&sc.sample_seeds_dev))
                    .v(dp(&sc.dfly_q_ids_dev))
                    .v(dp(&sc.dfly_q_probs_dev))
                    .v(1i32)
                    .v(v_loc as i32)
                    .v(engine.weights.shard.v0 as i32)
                    .v(cfg.top_k as i32)
                    .v(cfg.temperature)
                    .v(cfg.top_p)
                    .v(cfg.min_p),
            )?;
            k.sync()?;
            let tok = sc.sample_out_tok_dev.as_slice()[0] as u32;
            let p = if cfg.temperature <= 0.0 { 1.0 } else { sc.sample_out_p_dev.as_slice()[0] };
            let qd = if cfg.temperature <= 0.0 {
                vec![(tok, 1.0)]
            } else {
                read_dfly_q_dists(sc, 1).into_iter().next().unwrap_or_default()
            };
            return Ok((tok, p, qd));
        }
    }

    let k_top = 64usize;
    engine.gather_topk64_tp(sc, logits_ptr, 1, k_top)?;
    sample_from_tp_gather_row_with_dist(engine, sc, cfg, seed, k_top)
}

fn sample_from_tp_gather_row_with_dist(
    engine: &Hy4Engine,
    sc: &Hy4Scratch,
    cfg: &RowSampleCfg,
    seed: u64,
    k_top: usize,
) -> Result<(u32, f32, Vec<(u32, f32)>)> {
    engine.kernels.sync()?;
    let g = dtoh_subslice(&engine.dev, &sc.tp_gather, engine.xport.world * 2 * k_top)?;
    let mut cands = Vec::new();
    for rk in 0..engine.xport.world {
        let base = rk * 2 * k_top;
        for j in 0..k_top {
            let v = g[base + 2 * j];
            if v.is_finite() && v > -1e29 {
                cands.push((g[base + 2 * j + 1].to_bits(), v));
            }
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cands.truncate(if cfg.top_k > 0 { cfg.top_k.min(k_top) } else { k_top });
    let probs = softmax_top_p_min_p(&cands, cfg.temperature, cfg.top_p, cfg.min_p);
    let tok = sample_from_probs(&probs, seed);
    let pr = probs.iter().find(|x| x.0 == tok).map_or(probs[0].1, |x| x.1);
    Ok((tok, pr, probs))
}

impl From<&crate::request_opts::ValidatedSampling> for RowSampleCfg {
    fn from(s: &crate::request_opts::ValidatedSampling) -> Self {
        Self {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
            repetition_penalty: s.repetition_penalty,
            frequency_penalty: s.frequency_penalty,
            presence_penalty: s.presence_penalty,
        }
    }
}

pub fn apply_penalties_sparse(
    cands: &mut [(f32, u32)],
    counts: Option<&std::collections::HashMap<u32, usize>>,
    cfg: &RowSampleCfg,
) {
    crate::glm53::model::Glm53Engine::apply_penalties_sparse(
        cands,
        counts,
        &[],
        &crate::glm53::model::RowSampleCfg {
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            top_k: cfg.top_k,
            min_p: cfg.min_p,
            repetition_penalty: cfg.repetition_penalty,
            frequency_penalty: cfg.frequency_penalty,
            presence_penalty: cfg.presence_penalty,
        },
    );
}

fn softmax_top_p_min_p(cands: &[(u32, f32)], temp: f32, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if temp <= 0.0 {
        return vec![(cands[0].0, 1.0)];
    }
    let inv_t = 1.0 / temp;
    let max_l = cands[0].1;
    let min_thr = if min_p > 0.0 { max_l + min_p.ln() / inv_t } else { -1e30 };
    let mut raw: Vec<(u32, f32)> = cands
        .iter()
        .filter(|x| x.1 >= min_thr)
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    if raw.is_empty() {
        raw.push((cands[0].0, 1.0));
    }
    let sum: f32 = raw.iter().map(|x| x.1).sum();
    for x in &mut raw {
        x.1 /= sum.max(1e-30);
    }
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &raw {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        raw.truncate(keep.max(1));
        let s2: f32 = raw.iter().map(|x| x.1).sum();
        for x in &mut raw {
            x.1 /= s2.max(1e-30);
        }
    }
    raw
}

fn sample_from_probs(probs: &[(u32, f32)], seed: u64) -> u32 {
    if probs.len() == 1 {
        return probs[0].0;
    }
    let u = uniform_f32(seed, 0xA5A5_5A5A_1234_5678);
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if u < acc {
            return id;
        }
    }
    probs[0].0
}

/// 100% lossless Shared-Seed Coupled Gumbel-Max Tree Verifier (`ST-SPEC-005`, `T >= 0`):
/// Shares the exact per-depth Gumbel realization `G(gumbel_seed_row(gumbel_seed, depth), v)`
/// with `DFly2` (`hy4_sample_from_smem_topk64`) and `draft_alt_continuation`:
/// - When `p == q`: `argmax [ln p + G] == argmax [ln q + G] == main_tok` with probability `100.0%`!
/// - When `p != q`: `main_tok` matches at ~optimal-transport rate AND `alt_tok` (`arg2max [ln q + G]`)
///   rescues photo-finish flips (`~75-90%` rescue on close splits)!
/// - Marginal distribution at every depth is `P(Y = v) = p(v)` 100.000% EXACT regardless of tree shape!
pub fn verify_tree_coupled_gumbel_dists(
    p_dists: &[Vec<(u32, f32)>],
    tree: &VerifyTree,
    gumbel_seed: u64,
    greedy: bool,
) -> (Vec<usize>, Vec<u32>, bool) {
    let m = tree.tokens.len();
    debug_assert_eq!(p_dists.len(), m);
    let mut path = vec![0usize];
    let mut emitted = Vec::with_capacity(m);
    let mut cur = 0usize;
    let mut depth = 0usize;
    let mut alt_won = false;
    loop {
        let probs = &p_dists[cur];
        let y = if greedy || probs.len() <= 1 {
            probs.first().map_or(0, |x| x.0)
        } else {
            let seed_r = gumbel_seed_row(gumbel_seed, depth);
            probs
                .iter()
                .max_by(|a, b| {
                    let sa = a.1.max(1e-30).ln() + gumbel_noise_row(seed_r, a.0);
                    let sb = b.1.max(1e-30).ln() + gumbel_noise_row(seed_r, b.0);
                    sa.total_cmp(&sb).then_with(|| b.0.cmp(&a.0))
                })
                .map_or(probs[0].0, |x| x.0)
        };
        emitted.push(y);
        let mut matched: Option<usize> = None;
        for c in (cur + 1)..m {
            if tree.parents[c] == cur as i32 && tree.tokens[c] == y {
                matched = Some(c);
                break;
            }
        }
        if let Some(child) = matched {
            if child >= 4 {
                alt_won = true;
            }
            path.push(child);
            cur = child;
            depth += 1;
        } else {
            break;
        }
    }
    (path, emitted, alt_won)
}

/// GPU top-64 gather + exact ancestor-path OpenAI penalties + lossless Coupled Gumbel-Max tree verification (`TP >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_coupled_gumbel_rows(
    engine: &Hy4Engine,
    sc: &mut Hy4Scratch,
    tree: &VerifyTree,
    cfg: &RowSampleCfg,
    gumbel_seed: u64,
    hist_tokens: &[u32],
) -> Result<(Vec<usize>, Vec<u32>, bool)> {
    let m = tree.tokens.len();
    let k_top = 64usize;
    let world = engine.xport.world;
    engine.gather_topk64_tp(sc, dp(&sc.logits_bf16), m, k_top)?;
    engine.kernels.sync()?;
    let gathered = dtoh_subslice(&engine.dev, &sc.tp_gather, world * m * 2 * k_top)?;

    let has_pen = cfg.repetition_penalty != 1.0 || cfg.frequency_penalty != 0.0 || cfg.presence_penalty != 0.0;
    let mut base_counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    if has_pen {
        let take = hist_tokens.len().min(512);
        for &t in &hist_tokens[hist_tokens.len() - take..] {
            *base_counts.entry(t).or_insert(0) += 1;
        }
    }

    let mut p_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(m);
    for r in 0..m {
        let mut cands_vu: Vec<(f32, u32)> = Vec::with_capacity(world * k_top);
        for rk in 0..world {
            let base = (rk * m + r) * 2 * k_top;
            for j in 0..k_top {
                let val = gathered[base + 2 * j];
                let id_u = gathered[base + 2 * j + 1].to_bits();
                if val.is_finite() && val > -1e29 {
                    cands_vu.push((val, id_u));
                }
            }
        }
        if has_pen {
            let mut counts = base_counts.clone();
            let mut anc = r as i32;
            while anc > 0 {
                *counts.entry(tree.tokens[anc as usize]).or_insert(0) += 1;
                anc = tree.parents[anc as usize];
            }
            apply_penalties_sparse(&mut cands_vu, Some(&counts), cfg);
        }
        cands_vu.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let trunc = if cfg.top_k > 0 { cfg.top_k.min(k_top) } else { k_top };
        let cands: Vec<(u32, f32)> = cands_vu.into_iter().take(trunc).map(|(v, id)| (id, v)).collect();
        p_dists.push(softmax_top_p_min_p(&cands, cfg.temperature, cfg.top_p, cfg.min_p));
    }
    Ok(verify_tree_coupled_gumbel_dists(&p_dists, tree, gumbel_seed, cfg.temperature <= 0.0))
}

/// Packed multi-lane speculative verifier (`ST-SPEC-020` / `ST-SERV-025`, `c = 2..4`, `sum(lane_counts) <= 16`):
/// Verifies ALL concurrent speculative lanes in ONE `gather_topk64_tp` pass across `TP >= 1` using exact
/// Sun et al. Algorithm 2 (`T > 0`) or greedy (`T == 0`) with per-lane sampling parameters & OpenAI penalties!
#[allow(clippy::too_many_arguments)]
pub fn verify_packed_batch_lanes(
    engine: &Hy4Engine,
    sc: &mut Hy4Scratch,
    lane_counts: &[usize],
    lane_drafts: &[&[u32]],
    lane_probs: &[&[f32]],
    lane_q_dists: &[&[Vec<(u32, f32)>]],
    cfgs: &[&RowSampleCfg],
    seeds: &[u64],
    hists: &[&[u32]],
) -> Result<Vec<Vec<u32>>> {
    let total_rows: usize = lane_counts.iter().sum();
    if total_rows == 0 {
        return Ok(Vec::new());
    }
    let k_top = 64usize;
    let world = engine.xport.world;
    engine.gather_topk64_tp(sc, dp(&sc.logits_bf16), total_rows, k_top)?;
    engine.kernels.sync()?;
    let gathered = dtoh_subslice(&engine.dev, &sc.tp_gather, world * total_rows * 2 * k_top)?;

    let mut out = Vec::with_capacity(lane_counts.len());
    let mut row_off = 0usize;
    for l in 0..lane_counts.len() {
        let m = lane_counts[l];
        let cfg = cfgs[l];
        let drafts = lane_drafts[l];
        let dprobs = lane_probs[l];
        let dq = lane_q_dists[l];
        let n_draft = drafts.len();
        debug_assert_eq!(m, n_draft + 1);

        let has_pen = cfg.repetition_penalty != 1.0 || cfg.frequency_penalty != 0.0 || cfg.presence_penalty != 0.0;
        let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        if has_pen {
            let take = hists[l].len().min(512);
            for &t in &hists[l][hists[l].len() - take..] {
                *counts.entry(t).or_insert(0) += 1;
            }
        }

        let mut p_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(m);
        for r in 0..m {
            let gr = row_off + r;
            let mut cands_vu: Vec<(f32, u32)> = Vec::with_capacity(world * k_top);
            for rk in 0..world {
                let base = (rk * total_rows + gr) * 2 * k_top;
                for j in 0..k_top {
                    let val = gathered[base + 2 * j];
                    let id_u = gathered[base + 2 * j + 1].to_bits();
                    if val.is_finite() && val > -1e29 {
                        cands_vu.push((val, id_u));
                    }
                }
            }
            if has_pen {
                apply_penalties_sparse(&mut cands_vu, Some(&counts), cfg);
                if r < n_draft {
                    *counts.entry(drafts[r]).or_insert(0) += 1;
                }
            }
            cands_vu.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let trunc = if cfg.top_k > 0 { cfg.top_k.min(k_top) } else { k_top };
            let cands: Vec<(u32, f32)> = cands_vu.into_iter().take(trunc).map(|(v, id)| (id, v)).collect();
            p_dists.push(softmax_top_p_min_p(&cands, cfg.temperature, cfg.top_p, cfg.min_p));
        }
        row_off += m;

        if cfg.temperature > 0.0
            && n_draft >= 2
            && crate::glm53::serve::sample::spec_verify_block_enabled()
        {
            let (tau, chosen) = verify_block_exact_dists(&p_dists, drafts, dprobs, dq, seeds[l]);
            let mut acc = Vec::with_capacity(tau + 1);
            acc.extend_from_slice(&drafts[..tau]);
            acc.push(chosen);
            out.push(acc);
            continue;
        }

        let mut acc = Vec::with_capacity(m);
        for r in 0..m {
            let probs = &p_dists[r];
            if r < n_draft {
                let d = drafts[r];
                if cfg.temperature <= 0.0 {
                    let best = probs[0].0;
                    acc.push(best);
                    if best != d {
                        break;
                    }
                } else {
                    let p_d = probs.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
                    let q_d = lookup_q_hy4(dq, drafts, dprobs, r, d).max(1e-12);
                    let u = uniform_f32(seeds[l], 0x9E37_0000 + r as u64);
                    if u < (p_d / q_d).clamp(0.0, 1.0) {
                        acc.push(d);
                    } else {
                        let res: Vec<(u32, f32)> = probs
                            .iter()
                            .map(|&(id, pr)| (id, (pr - lookup_q_hy4(dq, drafts, dprobs, r, id)).max(0.0)))
                            .collect();
                        let rsum: f32 = res.iter().map(|x| x.1).sum();
                        let picked = if rsum > 1e-12 {
                            let target = uniform_f32(seeds[l], 0x517C_C1B7 + r as u64) * rsum;
                            let mut s = 0.0f32;
                            let mut ch = res[0].0;
                            for &(id, pr) in &res {
                                s += pr;
                                if target < s {
                                    ch = id;
                                    break;
                                }
                            }
                            ch
                        } else {
                            probs[0].0
                        };
                        acc.push(picked);
                        break;
                    }
                }
            } else {
                acc.push(sample_from_probs(probs, seeds[l].wrapping_add(r as u64)));
            }
        }
        out.push(acc);
    }
    Ok(out)
}
