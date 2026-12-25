//! DFlash and DSpark lanes: `install_dflash_lane`, `dflash_prime`, the DFlash and DSpark lane steps (greedy and sampled).
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DflashBlockMode {
    Auto,
    Fixed(usize),
}

pub(crate) fn parse_dflash_block_mode(raw: &str) -> DflashBlockMode {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("auto") {
        DflashBlockMode::Auto
    } else if let Ok(v) = s.parse::<usize>() {
        DflashBlockMode::Fixed(v.clamp(2, crate::dflash::MAX_BLOCK))
    } else {
        DflashBlockMode::Auto
    }
}

pub(crate) fn dflash_block_mode() -> DflashBlockMode {
    static MODE: std::sync::OnceLock<DflashBlockMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = crate::opts::get(crate::opt!("dflash-block")).unwrap_or_else(|| "auto".to_string());
        parse_dflash_block_mode(&raw)
    })
}

/// Initial verify width for a new request on a DFlash v1 drafter (`auto` starts at 8 on block=16
/// artifacts so prose avoids wasted 16-col verify overhead on step 0 while keeping fast burst up to 16).
#[inline]
pub(crate) fn dflash_init_eff_block(mode: DflashBlockMode, trained_block: usize, max_verify_live: usize) -> usize {
    let cap = trained_block.min(max_verify_live).max(2);
    match mode {
        DflashBlockMode::Fixed(n) => n.clamp(2, cap),
        DflashBlockMode::Auto => if cap >= 12 { 8 } else { cap },
    }
}

/// Choose this step's verify width (`4`, `8`, or `16` in `auto` mode -> at most 3 warm CUDA verify graphs).
#[inline]
pub(crate) fn dflash_choose_eff_block(mode: DflashBlockMode, trained_block: usize, max_verify_live: usize, cur_eff: usize) -> usize {
    let cap = trained_block.min(max_verify_live).max(2);
    match mode {
        DflashBlockMode::Fixed(n) => n.clamp(2, cap),
        DflashBlockMode::Auto => cur_eff.clamp(2, cap),
    }
}

/// Update EMA acceptance and compute next verify width with hysteresis across `{4, 8, 16}`.
pub(crate) fn dflash_update_eff_block(
    mode: DflashBlockMode,
    trained_block: usize,
    max_verify_live: usize,
    cur_eff: usize,
    ema_nacc: &mut f32,
    nacc: usize,
) -> usize {
    *ema_nacc = 0.65 * (*ema_nacc) + 0.35 * (nacc as f32);
    let cap = trained_block.min(max_verify_live).max(2);
    match mode {
        DflashBlockMode::Fixed(n) => n.clamp(2, cap),
        DflashBlockMode::Auto => {
            if cur_eff <= 4 {
                if nacc >= 3 && *ema_nacc >= 2.2 && cap >= 8 { 8 } else { 4.min(cap) }
            } else if cur_eff <= 8 {
                if *ema_nacc >= 5.2 && cap >= 16 {
                    16.min(cap)
                } else if *ema_nacc < 1.8 {
                    4.min(cap)
                } else {
                    8.min(cap)
                }
            } else if *ema_nacc < 4.0 {
                8.min(cap)
            } else {
                cap
            }
        }
    }
}

impl BatchScheduler {
    /// P14 — install the DFlash v1 lane. Loads the artifact (NVFP4-MMA + fused gate_up by default,
    /// or exact BF16 under `--dflash-bf16` / `--dflash-debug`), allocates the lane's ctx feature and
    /// arms the trunk's wide capture surface.
    pub fn install_dflash_lane(&mut self, dir: &str) -> anyhow::Result<()> {
        use crate::dflash::{DflashDrafter, DflashKv};
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let stride = self.kv_stride;
        let bf16_exact = crate::opts::var(crate::opt!("dflash-bf16")).is_ok()
            || crate::opts::var(crate::opt!("dflash-debug")).is_ok();
        let draf = DflashDrafter::load_from_dir_ex(
            std::path::Path::new(dir),
            stride + 16,
            Some(self.gpu.dev().clone()),
            !bf16_exact,
        )?;
        let (nctx, block, mask) = (draf.nctx, draf.block, draf.mask_token_id);
        let kv = DflashKv::new(&draf, stride + crate::dflash::MAX_BLOCK);
        let pool = crate::gpu::Pool::new(draf.dev.clone());
        let feat = self.gpu.dev().alloc_zeros::<half::bf16>(nctx * h * stride)?;
        self.gpu.arm_dflash_wide(dir, stride)?;
        let mode = dflash_block_mode();
        let eff_block = dflash_init_eff_block(mode, block, self.max_verify_live);
        eprintln!("[dflash] v1 lane installed: {} layers ({}), block {block} (verify={mode:?}, init={eff_block}), \
                   {nctx} taps, mask {mask}, ctx stride {stride}",
                  draf.layers.len(), if draf.is_nvfp4() { "NVFP4-MMA" } else { "BF16" });
        self.dflash = Some(DflashLane {
            draf, kv, pool, feat, nctx, block, mask, row0: 0, ncols: 0,
            owner_slot: None, kv_valid: 0, feat_valid: 0, eff_block, ema_nacc: 3.0,
        });
        Ok(())
    }

    /// P14 + Wave 4 — prime the v1 lane's ctx feature from prompt prefill (cold `reuse == 0` OR
    /// carried linear prefix `reuse > 0`). On prefix carry, `DflashKv` rows `[0..keep_kv)` and
    /// `feat` rows `[keep_kv..reuse)` are preserved without recomputation, and only `[reuse..plen)`
    /// are copied from the trunk's wide capture surface.
    pub(super) fn dflash_prime_suffix(&mut self, phys: usize, reuse: usize, plen: usize) {
        let mode = dflash_block_mode();
        let mv_live = self.max_verify_live;
        if let Some(d) = self.dflash.as_mut() {
            let suffix = plen.saturating_sub(reuse);
            if suffix > 0 {
                self.gpu.dflash_feat_copy_at(&d.feat, reuse, reuse, suffix);
            }
            let keep_kv = if reuse > 0 && d.owner_slot == Some(phys) && reuse <= d.feat_valid {
                reuse.min(d.kv_valid)
            } else {
                0
            };
            d.owner_slot = Some(phys);
            d.kv_valid = keep_kv;
            d.feat_valid = plen;
            d.row0 = keep_kv;
            d.ncols = plen - keep_kv;
            d.eff_block = dflash_init_eff_block(mode, d.block, mv_live);
            d.ema_nacc = 3.0;
        }
    }

    /// True iff `self.dflash`'s linear ctx frontier matches `(phys, pos)` exactly (mirror of
    /// `df2_ring_at` / `dspark_ring_at`: protects against stale lane panic after a `b >= 2` burst).
    pub(super) fn dflash_frontier_at(&self, phys: usize, pos: usize) -> bool {
        self.dflash.as_ref().is_some_and(|d| {
            d.owner_slot == Some(phys) && d.row0 + d.ncols == pos
        })
    }

    /// Invalidate carried DFlash v1 state when a non-DFlash request mutates `phys`.
    pub(super) fn dflash_invalidate_slot(&mut self, phys: usize) {
        if let Some(d) = self.dflash.as_mut() {
            if d.owner_slot == Some(phys) {
                d.owner_slot = None;
                d.kv_valid = 0;
                d.feat_valid = 0;
                d.row0 = 0;
                d.ncols = 0;
            }
        }
    }

    /// P14 — one DFlash v1 lane step: draft a `block` from the target's hidden states, verify
    /// `[committed, drafts...]` with the trunk, accept the longest agreeing prefix plus the trunk's
    /// own bonus, then hand the verified span's taps to the next step's ctx append.
    ///
    /// Every emitted token is a trunk argmax (`verify_forward`'s preds are the plain-decode argmax
    /// per column — invariant 4), so the emitted chain is plain greedy BY CONSTRUCTION: the MTP
    /// chain's losslessness argument, with a block-wide verify instead of a chain.
    pub(super) fn dflash_lane_step(&mut self, i: usize) -> bool {
        crate::tel::note_step();
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;
        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        let (ignore_eos, min_new, defer_tok) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.ignore_eos, l.min_new, l.schema_defer_tok())
        };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();

        let step_t0 = std::time::Instant::now();
        let mode = dflash_block_mode();
        let mv_live = self.max_verify_live;
        let (block, eff_block) = {
            let d = self.dflash.as_ref().unwrap();
            (d.block, dflash_choose_eff_block(mode, d.block, mv_live, d.eff_block))
        };
        // ---- 1. draft: append the pending ctx span, run full-block forward, then draft head on
        // `eff_block` columns (`eff_block - 1` proposals) with GPU-only event ordering. ----
        let drafts: Vec<u32> = {
            let d = self.dflash.as_mut().unwrap();
            assert_eq!(d.row0 + d.ncols, main_pos,
                "dflash ctx frontier {} != lane pos {main_pos} (unprimed or stale lane)",
                d.row0 + d.ncols);
            let mut bt = Vec::with_capacity(block);
            bt.push(committed_tok);
            bt.extend(std::iter::repeat(d.mask).take(block - 1));
            let DflashLane { draf, kv, pool, feat, nctx, row0, ncols, kv_valid, .. } = d;
            let out = self.gpu.dflash_draft_n(draf, kv, pool, feat, *nctx, h, *row0, *ncols, *row0, &bt, eff_block);
            *kv_valid = main_pos;
            out
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;
        // ---- 2. verify [committed, drafts...] at [main_pos, main_pos + eff_block) ----
        let mut verify_input = Vec::with_capacity(eff_block);
        verify_input.push(committed_tok);
        verify_input.extend(drafts.iter().copied());
        assert_eq!(verify_input.len(), eff_block, "dflash verify width != eff_block");
        assert!(eff_block <= mv_live && eff_block <= crate::gpu::MAX_VERIFY,
                "dflash eff_block {eff_block} exceeds verify cap {mv_live}");
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let use_gdn_ro = self.gpu.gdn_forest_replay_enabled();
        let verify_t0 = std::time::Instant::now();
        let (preds, vout) = if use_gdn_ro {
            self.gpu.verify_forward_ro(&mut self.pool, &verify_input, &mut self.state,
                                       phys, kv_stride, main_pos, Some(snapshot), penalty)
        } else {
            self.gpu.verify_forward(&mut self.pool, &verify_input, &mut self.state,
                                    phys, kv_stride, main_pos, Some(snapshot), penalty)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;
        // ---- 3. accept the longest agreeing prefix; the bonus is the trunk's own argmax ----
        let mut nacc = 0usize;
        while nacc < drafts.len() && preds[nacc] == drafts[nacc] { nacc += 1; }
        let mut bonus = preds[nacc];
        // Wave D2: if a deferred schema's arm token (`</think>`) appeared in accepted drafts,
        // truncate right at that token so no unmasked post-`</think>` tokens escape!
        if let Some(dt) = defer_tok {
            if let Some(pos) = drafts[..nacc].iter().position(|&t| t == dt) {
                nacc = pos;
                bonus = dt;
            }
        }
        self.commit_gdn_chain_step(phys, main_pos, nacc, eff_block, snapshot, use_gdn_ro, false);
        // ---- 4. the verified span's taps are the next ctx append ----
        {
            let d = self.dflash.as_ref().unwrap();
            self.gpu.dflash_tap_to_feature(&d.feat, main_pos, nacc + 1);
        }
        {
            let d = self.dflash.as_mut().unwrap();
            d.row0 = main_pos;
            d.ncols = nacc + 1;
            d.feat_valid = main_pos + nacc + 1;
            d.eff_block = dflash_update_eff_block(mode, d.block, mv_live, eff_block, &mut d.ema_nacc, nacc);
        }
        // ---- 5. emit (the mtp/df2 rule: EOS + max_new on the drafts too) ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for &d in drafts.iter().take(nacc) {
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
            cache.extend_from_slice(&drafts[..nacc]);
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
            } else {
                lane.last_tok = *new_toks.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
            }
        }
        self.pool.release_bf16(vout, h * eff_block);
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        if crate::opts::var(crate::opt!("dflash-step-log")).is_ok() {
            // Field layout mirrors the DF2 line so `accept_gate.py dflash` can reuse its parser:
            // pos / nacc / emitted / committed / round / verify / step. `preds` rides along for the
            // same reason the DF2 line carries it — the FIRST thing to check when acceptance
            // disappoints is the drafts-vs-preds pattern (an off-by-one indexing error shows up as
            // `drafts[j] == preds[j-1]` and looks exactly like "the drafter is weak").
            eprintln!("[dflash-step] pos={main_pos} nacc={nacc} emitted={emit_count} \
                       committed={committed_tok} drafts={:?} preds={:?} round={round_ms:.1}ms \
                       verify={verify_ms:.1}ms step={:.1}ms",
                      &drafts[..drafts.len().min(6)], &preds[..preds.len().min(6)],
                      step_t0.elapsed().as_secs_f32() * 1e3);
        }
        // ---- P14 telemetry: the block lane was INVISIBLE at /health (HANDOFF 2026-09-12 made
        // per-window decode telemetry a standing requirement, and `accept_gate.py` a mandatory gate
        // for any draft-path diff). Cumulative since boot, exactly like the `[mtp]`/`[df2]` meters.
        // accept@k here is COLUMN-indexed: n[k] counts the steps that reached column k, a[k] the
        // steps where column k matched the trunk's argmax (k = 0..block-2 = the 15 proposals).
        self.dflash_stat_steps += 1;
        self.dflash_stat_drafts += drafts.len() as u64;
        self.dflash_stat_accepted += nacc as u64;
        self.dflash_stat_emitted += emit_count as u64;
        for k in 0..drafts.len().min(crate::dflash::MAX_BLOCK) {
            if nacc >= k { self.dflash_acc_n[k] += 1; }
            if nacc > k { self.dflash_acc_a[k] += 1; }
        }
        // Published EVERY step (not every 50 like MTP/DF2): the block lane commits up to 16
        // tokens per step, so a short probe request is ~6-16 steps — a 50-step window would leave
        // /health mute exactly when an operator looks at it. The log meter below prints at a
        // 10-step cadence, which for a 16-token block is the same lines-per-token as MTP's 50.
        // Stack array, not a Vec: this is a decode-step hot path and tel.rs's contract is
        // "zero hot-path structure change, no lock, no allocation".
        let mut acc_pairs = [(0u64, 0u64); crate::dflash::MAX_BLOCK];
        for k in 0..drafts.len().min(crate::dflash::MAX_BLOCK) {
            acc_pairs[k] = (self.dflash_acc_a[k], self.dflash_acc_n[k]);
        }
        crate::tel::publish_dflash(
            self.dflash_stat_steps, self.dflash_stat_drafts, self.dflash_stat_accepted,
            self.dflash_stat_emitted, eff_block, &acc_pairs[..drafts.len()]);
        if self.dflash_stat_steps % 10 == 0 {
            let acc = if self.dflash_stat_drafts > 0 {
                self.dflash_stat_accepted as f64 / self.dflash_stat_drafts as f64 * 100.0
            } else { 0.0 };
            let yield_tok = self.dflash_stat_emitted as f64 / self.dflash_stat_steps as f64;
            let mut ak = String::new();
            for k in 0..drafts.len() {
                let n = self.dflash_acc_n[k];
                if n > 0 {
                    ak.push_str(&format!(" @{}:{:.0}%", k + 1,
                        self.dflash_acc_a[k] as f64 / n as f64 * 100.0));
                }
            }
            eprintln!("[dflash] steps={} block={eff_block}/{block} drafts={} accepted={acc:.1}% emitted={} \
                       yield={yield_tok:.2} tok/step accept@k[{ak} ]",
                      self.dflash_stat_steps, self.dflash_stat_drafts, self.dflash_stat_emitted);
        }
        finished
    }

    /// Wave D2 + Wave 4: one DFlash v1 speculative step for a SAMPLING (`T > 0`) lane.
    /// Greedy block drafts = point-mass proposals (`q = 1.0`), verified with `verify_forward_sample`
    /// under exact Leviathan / Sun Alg. 2 block verification — distribution-exact (`KL = 0`).
    pub(super) fn dflash_lane_step_sample(&mut self, i: usize) -> bool {
        crate::tel::note_step();
        let h = self.gpu.mtp_hidden_width();
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;
        let (phys, committed_tok, main_pos, generated, max_new, ignore_eos, min_new, defer_tok,
             temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen, has_penalty, step_key) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.phys, l.last_tok, l.pos, l.generated, l.max_new, l.ignore_eos, l.min_new, l.schema_defer_tok(),
             l.temperature, l.top_k, l.top_p, l.min_p, l.rep_penalty, l.presence_penalty,
             l.frequency_penalty, l.has_penalty(), l.seed)
        };
        let eos = self.eos.clone();

        let step_t0 = std::time::Instant::now();
        let mode = dflash_block_mode();
        let mv_live = self.max_verify_live;
        let (block, eff_block) = {
            let d = self.dflash.as_ref().unwrap();
            (d.block, dflash_choose_eff_block(mode, d.block, mv_live, d.eff_block))
        };
        let drafts: Vec<u32> = {
            let d = self.dflash.as_mut().unwrap();
            assert_eq!(d.row0 + d.ncols, main_pos,
                "dflash ctx frontier {} != lane pos {main_pos} (unprimed or stale lane)",
                d.row0 + d.ncols);
            let mut bt = Vec::with_capacity(block);
            bt.push(committed_tok);
            bt.extend(std::iter::repeat(d.mask).take(block - 1));
            let DflashLane { draf, kv, pool, feat, nctx, row0, ncols, kv_valid, .. } = d;
            let out = self.gpu.dflash_draft_n(draf, kv, pool, feat, *nctx, h, *row0, *ncols, *row0, &bt, eff_block);
            *kv_valid = main_pos;
            out
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        let mut verify_input = Vec::with_capacity(eff_block);
        verify_input.push(committed_tok);
        verify_input.extend(drafts.iter().copied());
        assert_eq!(verify_input.len(), eff_block, "dflash verify width != eff_block");
        assert!(eff_block <= mv_live && eff_block <= crate::gpu::MAX_VERIFY,
                "dflash eff_block {eff_block} exceeds verify cap {mv_live}");
        let verify_seeds: Vec<u32> =
            (0..eff_block).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
        let qprobs: Vec<f32> = vec![1.0; drafts.len()];
        let penalty = self.make_penalty_drafts(i, &drafts, rep_pen, presence_pen, freq_pen, has_penalty);
        let use_gdn_ro = self.gpu.gdn_forest_replay_enabled();
        let verify_t0 = std::time::Instant::now();
        let (vsample, vout) = if use_gdn_ro {
            self.gpu.verify_forward_sample_ro(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds, None)
        } else {
            self.gpu.verify_forward_sample(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds, None)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        let mut nacc = 0usize;
        let mut emitted: Vec<u32> = Vec::with_capacity(eff_block);
        if let Some((na, bn)) = vsample.block_result {
            emitted.extend_from_slice(&drafts[..na]);
            emitted.push(bn);
            nacc = na;
        } else {
            let mut rejected = false;
            for j in 0..drafts.len() {
                if rng_uniform(step_key, RNG_DOM_ACCEPT, j) < vsample.p_of_draft[j] {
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
        if let Some(dt) = defer_tok {
            if let Some(pos) = drafts[..nacc].iter().position(|&t| t == dt) {
                nacc = pos;
                emitted.truncate(pos + 1);
            }
        }
        self.commit_gdn_chain_step(phys, main_pos, nacc, eff_block, snapshot, use_gdn_ro, false);
        {
            let d = self.dflash.as_ref().unwrap();
            self.gpu.dflash_tap_to_feature(&d.feat, main_pos, nacc + 1);
        }
        {
            let d = self.dflash.as_mut().unwrap();
            d.row0 = main_pos;
            d.ncols = nacc + 1;
            d.feat_valid = main_pos + nacc + 1;
            d.eff_block = dflash_update_eff_block(mode, d.block, mv_live, eff_block, &mut d.ema_nacc, nacc);
        }

        let mut hit_eos = false;
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        for &t in &emitted {
            if generated + to_emit.len() >= max_new { break; }
            to_emit.push(t);
            if eos.contains(&t) && crate::request_opts::eos_stop_allowed(generated + to_emit.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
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
            lane.seed = splitmix64(step_key);
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
        }
        self.pool.release_bf16(vout, h * eff_block);
        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        self.dflash_stat_steps += 1;
        self.dflash_stat_drafts += drafts.len() as u64;
        self.dflash_stat_accepted += nacc as u64;
        self.dflash_stat_emitted += emit_count as u64;
        for k in 0..drafts.len().min(crate::dflash::MAX_BLOCK) {
            if nacc >= k { self.dflash_acc_n[k] += 1; }
            if nacc > k { self.dflash_acc_a[k] += 1; }
        }
        let mut acc_pairs = [(0u64, 0u64); crate::dflash::MAX_BLOCK];
        for k in 0..drafts.len().min(crate::dflash::MAX_BLOCK) {
            acc_pairs[k] = (self.dflash_acc_a[k], self.dflash_acc_n[k]);
        }
        crate::tel::publish_dflash(
            self.dflash_stat_steps, self.dflash_stat_drafts, self.dflash_stat_accepted,
            self.dflash_stat_emitted, eff_block, &acc_pairs[..drafts.len()]);
        finished
    }

    /// WI1: one DSpark speculative step for a GREEDY lane — the df2_lane_step shape with the
    /// DSpark round in the draft seat. Draft (7 tokens), verify width 8 on the trunk, longest
    /// prefix accept + bonus, GDN rollback on partial reject, tap inject of the accepted span.
    /// The DF2 dump/coverage instruments are DF2-only (this lane keeps the plain path + the
    /// shared SpecStepRec telemetry); the confidence head is diagnostics-only in v1 (adaptive
    /// k_verify OFF — the recipe default).
    pub(super) fn dspark_lane_step(&mut self, i: usize) -> bool {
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
        let (ignore_eos, min_new, defer_tok) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.ignore_eos, l.min_new, l.schema_defer_tok())
        };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();

        // ---- Draft: the DSpark round (eager; graphs follow the DF2 pattern once oracle-proven).
        let step_t0 = std::time::Instant::now();
        static DUMP_REQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dump_steps: u64 = crate::opts::var(crate::opt!("dspark-dump-steps")).ok()
            .and_then(|v| v.parse().ok()).unwrap_or(6);
        if self.dspark_stat_steps < dump_steps {
            if let Ok(dir) = crate::opts::var(crate::opt!("dspark-dump-step0")) {
                let rseq = if self.dspark_stat_steps == 0 {
                    DUMP_REQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                } else { DUMP_REQ.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(1) };
                let sdir = format!("{dir}/r{rseq}/step{}", self.dspark_stat_steps);
                let _ = std::fs::create_dir_all(&sdir);
                // step0 only: the DRAFT's own inputs — the wide prime sink's taps + plen
                if self.dspark_stat_steps == 0 {
                    let rdir = format!("{dir}/r{rseq}");
                    // the exact prompt token ids (for the offline ground-truth prefill compare)
                    let ids: Vec<u32> = self.slot_cache[phys].iter().take(main_pos).copied().collect();
                    let mut ib = Vec::with_capacity(ids.len() * 4);
                    for t in &ids { ib.extend_from_slice(&t.to_le_bytes()); }
                    let _ = std::fs::write(format!("{rdir}/prompt.bin"), &ib);
                    eprintln!("[dspark] step0 dump: prime sink present={}", self.dspark_prime.is_some());
                    if let Some(ps) = &self.dspark_prime {
                        let _ = std::fs::create_dir_all(&dir);
                        let taps: Vec<half::bf16> = self.gpu.dev().dtoh_sync_copy(&ps.taps).unwrap_or_default();
                        let cols = taps.len() / crate::dspark::TAP_CONCAT_DIM;
                        eprintln!("[dspark] step0: taps readback {} elems ({} cols)", taps.len(), cols);
                        // only the LIVE columns [0..main_pos) — the rest is stale/zero padding
                        let live = main_pos.min(cols);
                        let mut tb = Vec::with_capacity(live * crate::dspark::TAP_CONCAT_DIM * 2);
                        for t in &taps[..live * crate::dspark::TAP_CONCAT_DIM] {
                            tb.extend_from_slice(&t.to_le_bytes());
                        }
                        let _ = std::fs::write(format!("{dir}/r{rseq}/taps_wide.bin"), &tb);
                        let _ = std::fs::write(format!("{dir}/r{rseq}/plen.txt"),
                                               format!("{} {}", main_pos, live));
                    }
                }
                // every dumped step: nothing pre-draft (the logits buffer is only valid AFTER
                // the draft; the post-verify block below dumps it with the staging)
            }
        }
        let drafts: Vec<u32> = {
            let ds = self.dspark.as_mut().unwrap();
            assert_eq!(ds.nprev(), main_pos,
                "dspark ring nprev {} != lane pos {} (ring stale or unprimed)", ds.nprev(), main_pos);
            ds.draft_round_dev(committed_tok).expect("dspark draft_round")
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Verify [committed_tok, drafts...] (M=8 buckets) on the trunk at main_pos.. ----
        let mut verify_input = vec![committed_tok];
        verify_input.extend(drafts.iter().copied());
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let verify_t0 = std::time::Instant::now();
        let relax_on = self.gpu.spec_relax_packed().0 != 0 && self.gpu.spec_verify_block_enabled();
        let use_gdn_ro = self.gpu.gdn_forest_replay_enabled();
        let (preds, mut nacc, mut bonus, vout) = if relax_on {
            let qprobs = vec![1.0f32; drafts.len()];
            let seeds = vec![0u32; verify_input.len()];
            let (vsample, vout) = if use_gdn_ro {
                self.gpu.verify_forward_sample_ro(
                    &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty, &drafts, &qprobs,
                    0.0f32, 1usize, 1.0f32, 0.0f32, &seeds, None)
            } else {
                self.gpu.verify_forward_sample(
                    &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                    Some(snapshot), penalty, &drafts, &qprobs,
                    0.0f32, 1usize, 1.0f32, 0.0f32, &seeds, None)
            };
            let (na, bn) = vsample.block_result.expect("dspark relax_on requires block_result");
            (Vec::new(), na, bn, vout)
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
            let mut na = 0usize;
            while na < drafts.len() && preds[na] == drafts[na] { na += 1; }
            let bn = preds[na];
            (preds, na, bn, vout)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;
        if let Some(dt) = defer_tok {
            if let Some(pos) = drafts[..nacc].iter().position(|&t| t == dt) {
                nacc = pos;
                bonus = dt;
            }
        }

        // ---- Zero-checkpoint read-only GDN commit/defer (or legacy rollback). ----
        self.commit_gdn_chain_step(phys, main_pos, nacc, 8, snapshot, use_gdn_ro, false);

        // ---- Inject the accepted span's taps into the DSpark ring (the S5F3 live-staging copy
        // ---- then the inject; nprev = main_pos+nacc+1). ----
        {
            let ds = self.dspark.as_mut().unwrap();
            ds.sync_staging_from_sink().expect("dspark sync staging");
            ds.inject_dev(nacc + 1).expect("dspark inject_dev");
        }
        self.pool.release_bf16(vout, h * 8);

        // ---- Emit accepted drafts + bonus (the mtp/df2 lane rule: budget check on drafts too). --
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for &d in drafts.iter().take(nacc) {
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
            cache.extend_from_slice(&drafts[..nacc]);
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
            } else {
                lane.last_tok = *new_toks.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
            }
        }

        // ---- Telemetry (the df2 shape; own counters so the [dspark] step log stands alone). ----
        self.rec_step(SpecStepRec {
            greedy: true, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        if crate::opts::var(crate::opt!("dspark-step-log")).is_ok() {
            let step_ms = step_t0.elapsed().as_secs_f32() * 1e3;
            eprintln!("[dspark-step] pos={main_pos} nacc={nacc} emitted={emit_count} committed={committed_tok} \
                       drafts={:?} preds={:?} round={round_ms:.1}ms verify={verify_ms:.1}ms step={step_ms:.1}ms",
                      &drafts[..drafts.len().min(4)], &preds[..preds.len().min(4)]);
        }
        // --dspark-dump-step0: for the FIRST N dspark steps (--dspark-dump-steps, default
        // 6), dump the staging taps (the round's own [8, 25600] bf16 staging = the ctx-extension
        // the next draft saw), the anchor, the drafts and the trunk preds — the offline
        // oracle-vs-trunk comparison's raw material, and the per-step reconstruction basis.
        if self.dspark_stat_steps < dump_steps {
            if let Ok(dir) = crate::opts::var(crate::opt!("dspark-dump-step0")) {
                let rseq = DUMP_REQ.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(1);
                let sdir = format!("{dir}/r{rseq}/step{}", self.dspark_stat_steps);
                let ds = self.dspark.as_mut().unwrap();
                let _ = std::fs::create_dir_all(&sdir);
                let taps: Vec<half::bf16> = ds.dump_staging().unwrap_or_default();
                let mut tb = Vec::with_capacity(taps.len() * 2);
                for t in &taps { tb.extend_from_slice(&t.to_le_bytes()); }
                let _ = std::fs::write(format!("{sdir}/staging.bin"), &tb);
                let mut meta = String::new();
                meta.push_str(&format!("anchor {committed_tok}\n"));
                meta.push_str(&format!("drafts {drafts:?}\n"));
                meta.push_str(&format!("preds {preds:?}\n"));
                meta.push_str(&format!("nacc {nacc}\n"));
                meta.push_str(&format!("nprev {}\n", ds.nprev()));
                let _ = std::fs::write(format!("{sdir}/meta.txt"), &meta);
                // THIS step's draft logits ([7, VOCAB] f32, token-major) — the chain-formula
                // analysis runs on them offline (variants vs the trunk's preds).
                if let Ok(lg) = ds.dump_logits() {
                    let mut lb = Vec::with_capacity(lg.len() * 4);
                    for v in &lg { lb.extend_from_slice(&v.to_le_bytes()); }
                    let _ = std::fs::write(format!("{sdir}/logits.bin"), &lb);
                }
                eprintln!("[dspark] step{} dump written (anchor {committed_tok})", self.dspark_stat_steps);
            }
        }
        self.dspark_stat_steps += 1;
        self.dspark_stat_drafts += drafts.len() as u64;
        self.dspark_stat_accepted += nacc as u64;
        self.dspark_stat_emitted += emit_count as u64;
        if self.dspark_stat_steps % 50 == 0 {
            let acc = if self.dspark_stat_drafts > 0 {
                self.dspark_stat_accepted as f64 / self.dspark_stat_drafts as f64 * 100.0
            } else { 0.0 };
            eprintln!("[dspark] steps={} drafts={} accepted={:.1}% emitted={} tok/step={:.3}",
                      self.dspark_stat_steps, self.dspark_stat_drafts, acc,
                      self.dspark_stat_emitted,
                      self.dspark_stat_emitted as f64 / self.dspark_stat_steps.max(1) as f64);
        }
        // FIX1 #76: same watermark contract as the DF2 chain — publish every step, log every 50.
        // Before this the dspark lane accumulated stats that fed only its dump dirs: /metrics and
        // /health never saw a dspark round.
        if self.dspark_stat_steps != self.dspark_stat_published {
            self.dspark_stat_published = self.dspark_stat_steps;
            crate::tel::publish_dspark(self.dspark_stat_steps, self.dspark_stat_drafts,
                                       self.dspark_stat_accepted, self.dspark_stat_emitted);
        }
        // A6: the round's ring rows are valid through the lane's whole committed sequence —
        // record it so a follow-up request reusing this slot's prefix can carry the ring.
        // The identity claim is bound HERE (after the round ran for `phys`), which is what makes
        // it true; `slot_dspark_len` alone is only the length half of the guard
        // (PLAN/DSPARK_RING_IDENTITY_SPEC.md §3.2).
        self.slot_dspark_len[phys] = self.slot_cache[phys].len();
        if let Some(d) = self.dspark.as_mut() { d.note_ring(phys); }
        if self.dspark_stat_steps % 50 == 0 {
            let acc = if self.dspark_stat_drafts > 0 {
                self.dspark_stat_accepted as f64 / self.dspark_stat_drafts as f64 * 100.0
            } else { 0.0 };
            eprintln!("[dspark] steps={} drafts={} accepted={:.1}% emitted={} tok/step={:.3}",
                      self.dspark_stat_steps, self.dspark_stat_drafts, acc,
                      self.dspark_stat_emitted,
                      self.dspark_stat_emitted as f64 / self.dspark_stat_steps as f64);
        }
        finished
    }

    /// WI1: one DSpark speculative step for a SAMPLING lane — the same 7 greedy drafts,
    /// verified with `verify_forward_sample` under qprobs = 1.0 (the df2_lane_step_sample
    /// pattern; greedy drafts = a point-mass proposal, so rejection sampling reduces to the
    /// greedy accept + the residual replacement, distribution-exact by construction).
    pub(super) fn dspark_lane_step_sample(&mut self, i: usize) -> bool {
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
        let (ignore_eos, min_new, defer_tok) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.ignore_eos, l.min_new, l.schema_defer_tok())
        };
        let temperature = self.lanes[i].as_ref().unwrap().temperature;
        let top_k = self.lanes[i].as_ref().unwrap().top_k;
        let top_p = self.lanes[i].as_ref().unwrap().top_p;
        let min_p = self.lanes[i].as_ref().unwrap().min_p;
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();
        let step_key = self.lanes[i].as_ref().unwrap().seed;

        // ---- Draft (same as the greedy lane). ----
        let step_t0 = std::time::Instant::now();
        let drafts: Vec<u32> = {
            let ds = self.dspark.as_mut().unwrap();
            assert_eq!(ds.nprev(), main_pos,
                "dspark ring nprev {} != lane pos {} (ring stale or unprimed)", ds.nprev(), main_pos);
            ds.draft_round_dev(committed_tok).expect("dspark draft_round")
        };
        let round_ms = step_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Verify with stochastic output. ----
        let mut verify_input = vec![committed_tok];
        verify_input.extend(drafts.iter().copied());
        let verify_seeds: Vec<u32> =
            (0..crate::dflash2::block()).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
        let qprobs: Vec<f32> = vec![1.0; crate::dflash2::levels()];
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let use_gdn_ro = self.gpu.gdn_forest_replay_enabled();
        let verify_t0 = std::time::Instant::now();
        let (vsample, vout) = if use_gdn_ro {
            self.gpu.verify_forward_sample_ro(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds, None)
        } else {
            self.gpu.verify_forward_sample(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
                &drafts, &qprobs, temperature, top_k, top_p, min_p, &verify_seeds, None)
        };
        let verify_ms = verify_t0.elapsed().as_secs_f32() * 1e3;

        // ---- Rejection-sampling accept loop (Sun Alg. 2 block verify / opt-in fast, or q = 1 token). ----
        let mut nacc = 0usize;
        let mut emitted: Vec<u32> = Vec::with_capacity(8);
        if let Some((na, bn)) = vsample.block_result {
            emitted.extend_from_slice(&drafts[..na]);
            emitted.push(bn);
            nacc = na;
        } else {
            let mut rejected = false;
            for j in 0..drafts.len() {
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
        if let Some(dt) = defer_tok {
            if let Some(pos) = drafts[..nacc].iter().position(|&t| t == dt) {
                nacc = pos;
                emitted.truncate(pos + 1);
            }
        }

        // ---- Zero-checkpoint read-only GDN commit/defer (or legacy rollback) + tap inject. ----
        self.commit_gdn_chain_step(phys, main_pos, nacc, 8, snapshot, use_gdn_ro, false);
        {
            let ds = self.dspark.as_mut().unwrap();
            ds.sync_staging_from_sink().expect("dspark sync staging");
            ds.inject_dev(nacc + 1).expect("dspark inject_dev");
        }
        self.pool.release_bf16(vout, h * 8);

        // ---- Emit. ----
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
            lane.seed = splitmix64(step_key);
            if !finished {
                let last = *to_emit.last().unwrap_or(&committed_tok);
                lane.last_tok = last;
                lane.pos = main_pos + nacc + 1;
            } else {
                lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
            }
        }

        self.rec_step(SpecStepRec {
            greedy: false, pos: main_pos as u32, drafts: drafts.len() as u32, nacc: nacc as u32,
            emitted: emit_count as u32, round_ms, verify_ms,
            step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
        });
        self.dspark_stat_steps += 1;
        self.dspark_stat_drafts += drafts.len() as u64;
        self.dspark_stat_accepted += nacc as u64;
        self.dspark_stat_emitted += emit_count as u64;
        if self.dspark_stat_steps % 50 == 0 {
            let acc = if self.dspark_stat_drafts > 0 {
                self.dspark_stat_accepted as f64 / self.dspark_stat_drafts as f64 * 100.0
            } else { 0.0 };
            eprintln!("[dspark] steps={} drafts={} accepted={:.1}% emitted={} tok/step={:.3}",
                      self.dspark_stat_steps, self.dspark_stat_drafts, acc,
                      self.dspark_stat_emitted,
                      self.dspark_stat_emitted as f64 / self.dspark_stat_steps.max(1) as f64);
        }
        // FIX1 #76: same watermark contract as the DF2 chain — publish every step, log every 50.
        // Before this the dspark lane accumulated stats that fed only its dump dirs: /metrics and
        // /health never saw a dspark round.
        if self.dspark_stat_steps != self.dspark_stat_published {
            self.dspark_stat_published = self.dspark_stat_steps;
            crate::tel::publish_dspark(self.dspark_stat_steps, self.dspark_stat_drafts,
                                       self.dspark_stat_accepted, self.dspark_stat_emitted);
        }
        finished
    }
}

#[cfg(test)]
mod dflash_adaptive_tests {
    use super::*;

    #[test]
    fn parse_dflash_block_modes() {
        assert_eq!(parse_dflash_block_mode("auto"), DflashBlockMode::Auto);
        assert_eq!(parse_dflash_block_mode("AUTO"), DflashBlockMode::Auto);
        assert_eq!(parse_dflash_block_mode("4"), DflashBlockMode::Fixed(4));
        assert_eq!(parse_dflash_block_mode("8"), DflashBlockMode::Fixed(8));
        assert_eq!(parse_dflash_block_mode("16"), DflashBlockMode::Fixed(16));
        assert_eq!(parse_dflash_block_mode("1"), DflashBlockMode::Fixed(2));
        assert_eq!(parse_dflash_block_mode("99"), DflashBlockMode::Fixed(crate::dflash::MAX_BLOCK));
        assert_eq!(parse_dflash_block_mode("invalid"), DflashBlockMode::Auto);
    }

    #[test]
    fn dflash_auto_hysteresis_transitions() {
        assert_eq!(dflash_init_eff_block(DflashBlockMode::Auto, 16, 64), 8);
        assert_eq!(dflash_init_eff_block(DflashBlockMode::Auto, 8, 64), 8);
        assert_eq!(dflash_init_eff_block(DflashBlockMode::Fixed(16), 16, 64), 16);

        // Low acceptance drops 8 -> 4 cleanly
        let mut ema = 3.0f32;
        let mut cur = 8usize;
        for _ in 0..4 {
            cur = dflash_update_eff_block(DflashBlockMode::Auto, 16, 64, cur, &mut ema, 1);
        }
        assert_eq!(cur, 4, "low prose acceptance must step down to 4 (ema={ema})");

        // Strong burst acceptance climbs 4 -> 8 -> 16 cleanly
        for _ in 0..4 {
            cur = dflash_update_eff_block(DflashBlockMode::Auto, 16, 64, cur, &mut ema, 3);
        }
        assert_eq!(cur, 8, "high acceptance at b=4 must step up to 8 (ema={ema})");
        for _ in 0..6 {
            cur = dflash_update_eff_block(DflashBlockMode::Auto, 16, 64, cur, &mut ema, 7);
        }
        assert_eq!(cur, 16, "sustained high acceptance at b=8 must step up to 16 (ema={ema})");

        // Fixed mode never drifts regardless of acceptance
        let mut ema_f = 0.0f32;
        assert_eq!(dflash_update_eff_block(DflashBlockMode::Fixed(8), 16, 64, 8, &mut ema_f, 0), 8);
    }
}
