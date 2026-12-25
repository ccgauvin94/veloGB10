//! The serving loops: the head's one-at-a-time loop (`serve_one`), the lane loop (`serve_lanes`) and the node's
//! lockstep loop (`node_lanes`). Head-authoritative sampling: the node never diverges on a tie or RNG detail.
//! Siblings: `head.rs` brings the cluster up around these; `engine.rs` has what they call; `mod.rs` has the map.

use super::*;

// ---------------------------------------------------------------------------------------------
// Sampling (CPU, the head): the OpenAI request knobs over the f32 logits row.
// ---------------------------------------------------------------------------------------------

pub(super) fn argmax(l: &[f32]) -> usize { l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 }

fn seed_of(req: &BatchRequest) -> u64 {
    match req.seed {
        Some(s) => s,
        // no client seed: a fresh random one (RandomState is seeded from the OS); the node receives it in Admit
        None => { use std::hash::{BuildHasher, Hasher}; std::collections::hash_map::RandomState::new().build_hasher().finish() }
    }
}

/// Deterministic host-side Copy-Span + CopyRecord + Grace-CPU `suffix_draft` proposer,
/// mirrored identically on Naive head & TP nodes (zero extra RDMA/TCP traffic, 100% lossless
/// on both `T == 0` and `T > 0` via Naive's exact one-hot Leviathan verifier).
pub(super) struct NaiveHostDraft {
    pub(super) copy: Option<crate::copy_span::CopySpan>,
    pub(super) ctx: Vec<u32>,
    pub(super) pending_prop: Option<crate::copy_span::Proposal>,
}

impl NaiveHostDraft {
    pub(super) fn new(prompt: &[u32], first_tok: u32, copy_on: bool, copy_rec: Option<&mut crate::copy_record::CopyRecord>) -> Self {
        let p_keep = 32_768usize.min(prompt.len());
        let mut ctx = Vec::with_capacity(p_keep + 1);
        ctx.extend_from_slice(&prompt[prompt.len() - p_keep..]);
        ctx.push(first_tok);
        let copy = if copy_on {
            if let Some(rec) = copy_rec {
                rec.add_prompt(prompt);
            }
            let mut full = Vec::with_capacity(prompt.len() + 1);
            full.extend_from_slice(prompt);
            full.push(first_tok);
            Some(crate::copy_span::CopySpan::new(&full, crate::copy_span::CopySpanCfg::default()))
        } else {
            None
        };
        Self { copy, ctx, pending_prop: None }
    }

    pub(super) fn propose(
        &mut self,
        max_w: usize,
        mut copy_rec: Option<&mut crate::copy_record::CopyRecord>,
        suffix_on: bool,
    ) -> Option<Vec<u32>> {
        self.pending_prop = None;
        if max_w == 0 {
            return None;
        }
        if let Some(cs) = self.copy.as_mut() {
            if let Some(p) = cs.propose_with(max_w, copy_rec.as_deref_mut()) {
                let toks = p.tokens.clone();
                self.pending_prop = Some(p);
                return Some(toks);
            }
        }
        if suffix_on && max_w >= 2 {
            let ext = crate::suffix_draft::propose_from_ctx(&self.ctx, max_w, copy_rec.as_deref());
            if ext.len() >= 2 {
                return Some(ext);
            }
        }
        None
    }

    pub(super) fn extend_neural(
        &self,
        drafts: &mut [u32],
        k: usize,
        cap: usize,
        copy_rec: Option<&crate::copy_record::CopyRecord>,
        suffix_on: bool,
    ) -> usize {
        if !suffix_on || k == 0 || k >= cap || cap > drafts.len() {
            return k;
        }
        let ext = crate::suffix_draft::extend_greedy_draft(&self.ctx, &drafts[..k], cap - k, copy_rec);
        let n_add = ext.len().min(cap - k);
        if n_add > 0 {
            drafts[k..k + n_add].copy_from_slice(&ext[..n_add]);
        }
        k + n_add
    }

    pub(super) fn commit(&mut self, accepted: usize, emitted: &[u32], is_neural: bool) {
        let prop = self.pending_prop.take();
        if let Some(cs) = self.copy.as_mut() {
            if is_neural {
                cs.commit(None, 0, emitted);
                cs.note_neural_round(emitted.len());
            } else {
                cs.commit(prop.as_ref(), accepted, emitted);
            }
        }
        self.ctx.extend_from_slice(emitted);
        if self.ctx.len() > 40_960 {
            let drop_n = self.ctx.len() - 32_768;
            self.ctx.drain(..drop_n);
        }
    }

    pub(super) fn finish(&mut self, prompt: &[u32], gen: &[u32], copy_rec: Option<&mut crate::copy_record::CopyRecord>) {
        if let Some(rec) = copy_rec {
            if let Some(cs) = self.copy.as_mut() {
                cs.flush_record(rec);
            }
            rec.add_reply(prompt, gen);
        }
    }
}

pub(super) fn init_copy_record(vocab: u32) -> Option<crate::copy_record::CopyRecord> {
    if !crate::opts::on(crate::opt!("copy-span")) || !crate::opts::on(crate::opt!("copy-span-record")) {
        return None;
    }
    let ident = crate::copy_record::Identity { digest: *b"naive-n05-session-copy-rec-v1.00", vocab };
    Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
}

// ---------------------------------------------------------------------------------------------
// The head
// ---------------------------------------------------------------------------------------------

/// Run one request on the head: ship Admit, prefill, then sample / ship / stream token by token.
pub(super) fn serve_one(
    eng: &mut Engine,
    req: BatchRequest,
    stop_ids: &[u32],
    loop_detect: Option<(usize, usize)>,
    think_markers: Option<&crate::think_budget::Markers>,
    nodes: &mut [std::net::TcpStream],
) -> Result<()> {
    let tb_wire = match (req.thinking_budget, think_markers) {
        (Some(b), Some(m)) => { crate::metrics::think_budget_applied(); Some((b, m.clone())) }
        (Some(b), None) => { crate::think_budget::note_unsupported(Some(b), "Naive"); None }
        (None, _) => None,
    };
    let mut loop_det = loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let mut loop_cancel = false;
    let t0 = std::time::Instant::now();
    let prompt = req.prompt.clone();
    let room = eng.max_pos.saturating_sub(prompt.len());
    if prompt.is_empty() || room == 0 {
        let _ = req.tx.send(TokEvent::Finish { reason: "length".into() });
        bail!("prompt of {} tokens leaves no room in the context ({})", prompt.len(), eng.max_pos);
    }
    let max_new = req.max_new.min(room);
    let seed = seed_of(&req);
    let drop_ids = eng.evict_prefix_under_pressure();
    if !drop_ids.is_empty() {
        for n in nodes.iter_mut() { crate::cluster::send_json(n, &Ctl::PoolDrop { ids: drop_ids.clone() })?; }
    }
    let (reuse, snap) = eng.prefix_plan(0, &prompt, req.ckpt_at, true);
    if eng.model.vmm_pool.as_ref().is_some_and(|p| p.is_lazy()) {
        let want = (prompt.len() + 256).min(eng.max_pos);
        let need = eng.model.vmm_pool.as_ref().unwrap().net_pages_needed(0, want, 0).unwrap_or(0);
        let free_p = eng.model.vmm_pool.as_ref().unwrap().free_pages();
        if need > free_p {
            let _ = req.tx.send(TokEvent::Finish { reason: "length".into() });
            bail!("kv-vmm: pool too small for naive prompt of {} tokens (need {need} pages, {free_p} free) — raise --kv-pool-gb", prompt.len());
        }
        for n in nodes.iter_mut() {
            crate::cluster::send_json(n, &Ctl::VmmPrepare { slot: 0, keep: 0, want, victims: Vec::new() })?;
        }
        eng.vmm_prepare_local(0, 0, want, &[])?;
    }
    let schema_wire = req.schema.as_ref().and_then(|s| s.source_rf().cloned().map(|rf| (rf, s.defer_until())));
    for n in nodes.iter_mut() { crate::cluster::send_json(n, &Ctl::Admit { prompt: prompt.clone(), max_new, seed, sp: sample_params(&req), min_new: req.min_new, ignore_eos: req.ignore_eos, reuse, snap, think_budget: tb_wire.clone(), schema: schema_wire.clone(), logprobs: req.logprobs })?; }
    let _ = req.tx.send(TokEvent::Admitted { cached_tokens: reuse as u32 });
    let mut tb = tb_wire.map(|(b, m)| crate::think_budget::ThinkBudget::new(b, m, &prompt));
    let mut schema = req.schema.clone().map(crate::json_schema::SchemaTracker::new);
    eng.begin_request(&sample_params(&req), seed, &prompt)?;
    let row = eng.prefill_resume(0, &prompt, reuse, snap, true)?.context("head prefill without logits")?;
    eng.dec.set_vmask_row(&eng.model, 0, schema.as_ref().and_then(|s| s.allowed_bitset()).as_deref().map(|v| v.as_slice()))?;
    let (t_raw, mut cancel) = eng.dec.sample_row(&eng.model, row)?;
    let mut t = crate::think_budget::filter_tok(&mut tb, t_raw);
    let mut cur_lp = match req.logprobs {
        Some(top_n) => Some(eng.dec.compute_row_logprob(&eng.model, row, 0, t_raw, t, top_n)?),
        None => None,
    };
    let ttft = t0.elapsed();
    let mut generated: Vec<u32> = Vec::new();
    let mut pos = prompt.len();
    crate::metrics::kv_publish(std::iter::once((pos, 0)));
    let mut reason = "length";
    let td = std::time::Instant::now();
    let mut step_secs = 0f64;
    if eng.ver.is_some() {
        // S8: speculative rounds. `t` is the first sampled token (position `pos`, not yet in the caches).
        let mut rounds = 0usize; let mut accepted = 0usize;
        // the first sampled token (the first anchor) is emitted once, here; every round then emits only its
        // committed tokens (the bonus becomes the next anchor and is never emitted twice)
        let mut stop0 = false;
        {
            let is_stop = stop_ids.contains(&t) && !req.ignore_eos && generated.len() + 1 > req.min_new;
            if is_stop { reason = "stop"; stop0 = true; }
            else {
                // a dead socket is NOT a stop on this rank alone (the node cannot see it): record the reason,
                // keep the bookkeeping identical, and let the exchanged cancel flag stop every rank together
                if let Some(lp) = cur_lp.take() {
                    let _ = req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
                }
                if req.tx.send(TokEvent::Tok(t)).is_err() { reason = "cancelled"; }
                generated.push(t);
                if let Some(st) = schema.as_mut() {
                    match st.step(t) {
                        crate::json_schema::SchemaStep::Continue => {}
                        crate::json_schema::SchemaStep::Complete => { reason = "stop"; stop0 = true; }
                        crate::json_schema::SchemaStep::Invalid => { reason = "error: json-schema constrained decoding reached a state with no valid continuation"; stop0 = true; }
                    }
                }
                if let Some(det) = loop_det.as_mut() {
                    if !schema.as_ref().is_some_and(|s| s.is_armed()) && det.feed(t) {
                        let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!("naive loop_detected: stopped after {} tokens (period={period})", det.total()));
                        reason = "loop_detected";
                        loop_cancel = true;
                    }
                }
                if generated.len() >= max_new { stop0 = true; }
            }
            for n in nodes.iter_mut() { crate::cluster::send_json(n, &Ctl::Round { toks: vec![t], stop: stop0 })?; }
            if !stop0 { eng.note_commit_all(&[t], false)?; }
        }
        let mut guard = SpecGuard::with_every(eng.guard.0, eng.guard.1, eng.guard.2);
        let copy_on = crate::opts::on(crate::opt!("copy-span"));
        let suffix_on = crate::suffix_draft::enabled();
        let mut copy_rec = init_copy_record(eng.model.cfg.vocab_size as u32);
        let mut host_draft = NaiveHostDraft::new(&prompt, t, copy_on, copy_rec.as_mut());
        let mut plain_steps = 0usize;
        let mut width_sum = 0usize;
        // confidence calibration: per 0.2-wide confidence bucket, (verified, accepted) and (skipped) counts,
        // printed on the request line so `--spec-conf` can be set from data
        let (mut hv, mut ha, mut hs) = ([0usize; 5], [0usize; 5], [0usize; 5]);
        'rounds: while !stop0 {
            crate::thermal::pace();
            if !eng.vmm_ensure_solo(pos, (pos + eng.block + 64).min(eng.max_pos))? {
                reason = "length";
                break 'rounds;
            }
            let ts = std::time::Instant::now();
            let mut from_plain = false;
            let mut used_neural = false;
            let tb_spec_cap = if schema.is_some() || req.logprobs.is_some() { 0 } else { crate::think_budget::clamp_drafts(eng.block - 1, tb.as_ref()) };
            let (mut committed, a, c) = if guard.speculate() && tb_spec_cap > 0 {
                if let Some(hd) = host_draft.propose(tb_spec_cap, copy_rec.as_mut(), suffix_on) {
                    let k = hd.len().min(tb_spec_cap);
                    let mut padded = vec![0u32; eng.block - 1];
                    padded[..k].copy_from_slice(&hd[..k]);
                    let saved_oh = eng.draft_onehot;
                    eng.draft_onehot = true;
                    let r = eng.spec_round(Some((&padded, k)), t, pos);
                    eng.draft_onehot = saved_oh;
                    let r = r?;
                    guard.observe(r.1);
                    rounds += 1; accepted += r.1; width_sum += k;
                    r
                } else {
                    used_neural = true;
                    let (mut drafts, conf) = eng.draft(t, pos)?;
                    let mut k = eng.pick_width(&conf).min(tb_spec_cap);
                    if eng.draft_onehot {
                        k = host_draft.extend_neural(&mut drafts, k, tb_spec_cap, copy_rec.as_ref(), suffix_on);
                    }
                    let r = eng.spec_round(Some((&drafts, k)), t, pos)?;
                    guard.observe(r.1);
                    rounds += 1; accepted += r.1; width_sum += k;
                    for (i, &c) in conf.iter().enumerate().take(eng.block - 1) {
                        let b = ((c.clamp(0.0, 0.999)) * 5.0) as usize;
                        if i < k { hv[b] += 1; if i < r.1 { ha[b] += 1; } } else { hs[b] += 1; }
                    }
                    if k == 0 { from_plain = true; }
                    r
                }
            } else {
                // a plain step (the guard says speculation does not pay right now); same bookkeeping shape
                eng.dec.set_vmask_row(&eng.model, 0, schema.as_ref().and_then(|s| s.allowed_bitset()).as_deref().map(|v| v.as_slice()))?;
                let (nt, c) = eng.plain_step_spec(t, pos)?;
                plain_steps += 1; from_plain = true;
                (vec![nt], 0, c)
            };
            let raw_first = committed[0];
            if tb.is_some() {
                for tok in &mut committed { *tok = crate::think_budget::filter_tok(&mut tb, *tok); }
            }
            let mut step_lp = match req.logprobs {
                Some(top_n) => Some(eng.step_row_logprob(1, 0, 0, raw_first, committed[0], top_n)?),
                None => None,
            };
            host_draft.commit(a, &committed, used_neural);
            step_secs += ts.elapsed().as_secs_f64();
            let toks_out: Vec<u32> = committed.clone();
            let mut stop = false;
            let mut emitted = Vec::new();
            for &tok in &toks_out {
                let is_stop = stop_ids.contains(&tok) && !req.ignore_eos && generated.len() + 1 > req.min_new;
                if is_stop { reason = "stop"; stop = true; break; }
                // same rule as the plain loop: a dead socket only sets the reason; the stop that ships to the
                // nodes must be the pure function every rank computes (2026-10-18 TP=4 cancel abort:
                // `node [..]/false, head [..]/true` -- identical tokens, the head stopped one round early)
                if let Some(lp) = step_lp.take() {
                    let _ = req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
                }
                if req.tx.send(TokEvent::Tok(tok)).is_err() { reason = "cancelled"; }
                generated.push(tok); emitted.push(tok);
                if let Some(st) = schema.as_mut() {
                    match st.step(tok) {
                        crate::json_schema::SchemaStep::Continue => {}
                        crate::json_schema::SchemaStep::Complete => { reason = "stop"; stop = true; break; }
                        crate::json_schema::SchemaStep::Invalid => { reason = "error: json-schema constrained decoding reached a state with no valid continuation"; stop = true; break; }
                    }
                }
                if let Some(det) = loop_det.as_mut() {
                    if !schema.as_ref().is_some_and(|s| s.is_armed()) && det.feed(tok) {
                        let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!("naive loop_detected: stopped after {} tokens (period={period})", det.total()));
                        reason = "loop_detected";
                        loop_cancel = true;
                    }
                }
                if generated.len() >= max_new { stop = true; break; }
            }
            if c || cancel { stop = true; }
            for n in nodes.iter_mut() { crate::cluster::send_json(n, &Ctl::Round { toks: toks_out.clone(), stop })?; }
            eng.note_commit_all(&emitted, from_plain)?;
            if stop { break 'rounds; }
            // the next anchor: the bonus sample (last committed), at position pos + a + 1
            pos += a + 1;
            crate::metrics::kv_publish(std::iter::once((pos, 0)));
            t = *committed.last().unwrap();
            cancel = c;
            eng.set_cancel_all(req.tx.is_closed() || loop_cancel)?;
            if pos + eng.block > eng.max_pos { reason = "length"; break 'rounds; }
        }
        eng.dec.set_vmask_row(&eng.model, 0, None)?;
        host_draft.finish(&prompt, &generated, copy_rec.as_mut());
        let cached = eng.pfx.first().and_then(|p| p.toks.as_ref()).map_or(0, |t| t.len());
        crate::metrics::kv_publish(std::iter::once((0, cached)));
        let _ = req.tx.send(TokEvent::Finish { reason: reason.into() });
        let dt = td.elapsed().as_secs_f64();
        println!("[naive-serve] req: prompt {} tok ({reuse} reused), ttft {:.2} s ({:.0} tok/s prefill), {} generated in {dt:.2} s ({:.1} tok/s; {rounds} spec rounds ({:.2} accepted/round, {:.2} verified/round of {}) + {plain_steps} plain steps, {:.1} ms per round/step, draft {:.1} ms/round {}, sampler {}; sampled {}, residual fallbacks {} (no list {})), finish {reason}",
                 prompt.len(), ttft.as_secs_f64(), (prompt.len() - reuse) as f64 / ttft.as_secs_f64().max(1e-9), generated.len(),
                 generated.len() as f64 / dt.max(1e-9), accepted as f64 / rounds.max(1) as f64, width_sum as f64 / rounds.max(1) as f64, eng.block - 1,
                 step_secs / (rounds + plain_steps).max(1) as f64 * 1e3, eng.draft_secs / rounds.max(1) as f64 * 1e3, if eng.sharded { "sharded" } else { "head-only" }, if eng.batched { "batched" } else { "rows" }, eng.sp_cur.temperature > 0.0, eng.smp_fallbacks, eng.smp_nolist);
        println!("[naive-serve] conf: verified(acc/n) by bucket .0 .2 .4 .6 .8: {} | skipped: {:?}",
                 (0..5).map(|b| format!("{}/{}", ha[b], hv[b])).collect::<Vec<_>>().join(" "), hs);
        return Ok(());
    }
    for i in 0..max_new {
        // the stop decision is a pure function of (token, i, pos, the exchanged cancel flag): every rank
        // computes the same one; the head's Tok message is a lagging lockstep check on the node
        let is_stop = stop_ids.contains(&t) && !req.ignore_eos && generated.len() + 1 > req.min_new;
        let schema_step = if !is_stop {
            schema.as_mut().map(|st| st.step(t))
        } else { None };
        let schema_done = matches!(schema_step, Some(crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid));
        let last = is_stop || schema_done || i + 1 == max_new || pos + 1 >= eng.max_pos || cancel;
        for n in nodes.iter_mut() { crate::cluster::send_json(n, &Ctl::Tok { t, stop: last })?; }
        if is_stop { reason = "stop"; break; }
        if let Some(lp) = cur_lp.take() {
            let _ = req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
        }
        if req.tx.send(TokEvent::Tok(t)).is_err() { reason = "cancelled"; }
        else {
            generated.push(t);
            if matches!(schema_step, Some(crate::json_schema::SchemaStep::Complete)) { reason = "stop"; }
            else if matches!(schema_step, Some(crate::json_schema::SchemaStep::Invalid)) { reason = "error: json-schema constrained decoding reached a state with no valid continuation"; }
            if let Some(det) = loop_det.as_mut() {
                if !schema.as_ref().is_some_and(|s| s.is_armed()) && det.feed(t) {
                    let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                    crate::boot_report::warn(&format!("naive loop_detected: stopped after {} tokens (period={period})", det.total()));
                    reason = "loop_detected";
                    loop_cancel = true;
                }
            }
        }
        if last { break; }
        if !eng.vmm_ensure_solo(pos, (pos + 64).min(eng.max_pos))? {
            reason = "length";
            break;
        }
        // the client's departure is seen by the NEXT step's exchange (one step late, on every rank)
        eng.dec.set_cancel(&eng.model, req.tx.is_closed() || loop_cancel)?;
        eng.dec.set_vmask_row(&eng.model, 0, schema.as_ref().and_then(|s| s.allowed_bitset()).as_deref().map(|v| v.as_slice()))?;
        let ts = std::time::Instant::now();
        crate::thermal::pace();
        let (t_raw, c_next) = eng.decode_step(t, pos)?;
        t = crate::think_budget::filter_tok(&mut tb, t_raw);
        cur_lp = match req.logprobs {
            Some(top_n) => Some(eng.step_row_logprob(1, 0, 0, t_raw, t, top_n)?),
            None => None,
        };
        cancel = c_next;
        crate::thermal::work_done();
        step_secs += ts.elapsed().as_secs_f64();
        pos += 1;
        crate::metrics::kv_publish(std::iter::once((pos, 0)));
    }
    eng.dec.set_vmask_row(&eng.model, 0, None)?;
    let cached = eng.pfx.first().and_then(|p| p.toks.as_ref()).map_or(0, |t| t.len());
    crate::metrics::kv_publish(std::iter::once((0, cached)));
    let _ = req.tx.send(TokEvent::Finish { reason: reason.into() });
    let dt = td.elapsed().as_secs_f64();
    println!("[naive-serve] req: prompt {} tok ({reuse} reused), ttft {:.2} s ({:.0} tok/s prefill), {} generated in {dt:.2} s ({:.1} tok/s; step {:.1} ms of {:.1} ms per token), finish {reason}",
             prompt.len(), ttft.as_secs_f64(), (prompt.len() - reuse) as f64 / ttft.as_secs_f64().max(1e-9), generated.len(),
             generated.len() as f64 / dt.max(1e-9), step_secs / generated.len().max(1) as f64 * 1e3, dt / generated.len().max(1) as f64 * 1e3);
    Ok(())
}

/// G1: one active request on the head.
struct HLane { req: BatchRequest, slot: usize, pos: usize, t: u32, gen: usize, max_new: usize, owner: bool, t0: std::time::Instant,
               ttft: f64, prompt_len: usize, steps: usize, rounds: usize, accepted: usize, reason: &'static str, last: Vec<u32>,
               spec: LaneSpec, guard: SpecGuard, loop_det: Option<crate::loop_detect::LoopDetector>,
               tb: Option<crate::think_budget::ThinkBudget>, schema: Option<crate::json_schema::SchemaTracker>,
               host_draft: NaiveHostDraft, prompt: Vec<u32>, gen_toks: Vec<u32> }

/// G1: a lane's own speculation state (admission order id, sampler knobs, seed, its accept-draw round counter); loaded
/// into the engine when the lane speculates alone. Every rank keeps the same, in the same order.
#[derive(Clone, Copy)]
struct LaneSpec { id: u64, sp: SampleParams, seed: u64, smp_round: u64 }

/// G1: lane 0 is about to run a speculative round or a drafter-fed plain step alone: its context into the drafter, its
/// speculation state into the engine (only when another request held it).
fn lane_spec_load(eng: &mut Engine, ls: &LaneSpec) -> Result<()> {
    eng.ctx_make_live(0)?;
    if eng.spec_id != ls.id {
        eng.sp_cur = ls.sp; eng.seed_cur = ls.seed; eng.smp_round = ls.smp_round;
        eng.smp_fallbacks = 0; eng.smp_nolist = 0; eng.draft_secs = 0.0; eng.node_drafts = None;
        eng.spec_id = ls.id;
    }
    Ok(())
}

/// Execute multi-lane plain decode in `<= MAX_ROWS (16)` micro-batches so `nv_idx_score_wide` and `M=16`
/// HMMA kernels never receive `m > 16`, while computing per-chunk schema masks, think budgets, and logprobs
/// before the next micro-batch reuses the shared `Ws` / logits buffer.
#[allow(clippy::too_many_arguments)]
fn step_multilane_chunked(
    eng: &mut Engine,
    ids: &[u32],
    pos: &[usize],
    slots: &[usize],
    owner: Option<usize>,
    smasks: &[Option<Arc<Vec<u32>>>],
    tbs: &mut [Option<crate::think_budget::ThinkBudget>],
    lps: &[Option<u8>],
) -> Result<(Vec<u32>, Vec<Option<crate::request_opts::TokenLogprob>>)> {
    let m_all = ids.len();
    let mut out_toks = Vec::with_capacity(m_all);
    let mut out_lps = Vec::with_capacity(m_all);
    for base in (0..m_all).step_by(MAX_ROWS) {
        let end = (base + MAX_ROWS).min(m_all);
        let m = end - base;
        let chunk_owner = owner.and_then(|o| (o >= base && o < end).then_some(o - base));
        eng.set_schema_masks_at(base, &smasks[base..end])?;
        let toks = eng.step_lanes_chunk(base, &ids[base..end], &pos[base..end], &slots[base..end], chunk_owner)?;
        for (j, t_raw) in toks.into_iter().enumerate() {
            let t = crate::think_budget::filter_tok(&mut tbs[base + j], t_raw);
            let lp = match lps[base + j] {
                Some(top_n) => Some(eng.step_row_logprob_at(base, m, j, j, t_raw, t, top_n)?),
                None => None,
            };
            out_toks.push(t);
            out_lps.push(lp);
        }
    }
    Ok((out_toks, out_lps))
}

fn step_head_multilane(eng: &mut Engine, act: &mut [HLane]) -> Result<Vec<(Vec<u32>, usize, Option<crate::request_opts::TokenLogprob>)>> {
    let ids: Vec<u32> = act.iter().map(|l| l.t).collect();
    let pos: Vec<usize> = act.iter().map(|l| l.pos).collect();
    let slots: Vec<usize> = act.iter().map(|l| l.slot).collect();
    let owner = act.iter().position(|l| l.owner);
    let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = act.iter().map(|l| l.schema.as_ref()).collect();
let smasks = crate::json_schema::collect_bitsets_parallel(&srefs);
    let lps: Vec<Option<u8>> = act.iter().map(|l| l.req.logprobs).collect();
    let mut tbs: Vec<Option<crate::think_budget::ThinkBudget>> = act.iter_mut().map(|l| l.tb.take()).collect();
    let res = step_multilane_chunked(eng, &ids, &pos, &slots, owner, &smasks, &mut tbs, &lps);
    for (l, tb) in act.iter_mut().zip(tbs) { l.tb = tb; }
    let (toks, out_lps) = res?;
    Ok(toks.into_iter().zip(out_lps).map(|(t, lp)| (vec![t], 0, lp)).collect())
}

/// G1: the head's multi-request loop. Up to N requests are active at once; between steps the head
/// admits waiting requests (prefill into a free KV slot, first token), and every step serves every active request:
/// one row each in a multi-request step, or — when ONE request is active and it owns the drafter context — the
/// speculative round of the single-stream path. The nodes are pure followers (`node_lanes`): the head ships every
/// decision (finishes, admissions, the step kind) before the step, so no rank decides anything on its own.
fn naive_pick_vmm_victims(
    pool: &crate::kv_vmm::planes::PlanePool,
    free: &[usize],
    slot_last_used: &[u64],
    exclude_a: usize,
    exclude_b: Option<usize>,
    need_pages: usize,
) -> Result<Option<Vec<usize>>> {
    let free_now = pool.free_pages();
    if free_now >= need_pages {
        return Ok(Some(Vec::new()));
    }
    let floor = pool.floor_extent();
    let mut cands: Vec<(u64, usize)> = free
        .iter()
        .copied()
        .filter(|&s| {
            s != exclude_a
                && exclude_b != Some(s)
                && (pool.high_water_rows(s) > floor || pool.mapped_rows(s) > floor)
        })
        .map(|s| (slot_last_used.get(s).copied().unwrap_or(0), s))
        .collect();
    cands.sort_unstable();
    let mut victims = Vec::new();
    for (_, s) in cands {
        victims.push(s);
        if free_now + pool.victims_pages_freed(&victims)? >= need_pages {
            return Ok(Some(victims));
        }
    }
    Ok(None)
}

pub(super) fn serve_lanes(
    eng: &mut Engine,
    srx: &mut tokio::sync::mpsc::UnboundedReceiver<BatchRequest>,
    stop_ids: &[u32],
    loop_detect: Option<(usize, usize)>,
    think_markers: Option<&crate::think_budget::Markers>,
    nodes: &mut [std::net::TcpStream],
) -> Result<bool> {
    let n_l = eng.lanes;
    let mut act: Vec<HLane> = Vec::new();
    let mut pending: std::collections::VecDeque<BatchRequest> = std::collections::VecDeque::new();
    let mut free: Vec<usize> = (0..n_l).rev().collect();
    let mut slot_last_used: Vec<u64> = vec![0u64; n_l];
    let mut vmm_clock: u64 = 0;
    let mut fin: Vec<usize> = Vec::new();
    let mut next_id = 0u64;
    let copy_on = crate::opts::on(crate::opt!("copy-span"));
    let suffix_on = crate::suffix_draft::enabled();
    let mut copy_rec = init_copy_record(eng.model.cfg.vocab_size as u32);
    let send_all = |nodes: &mut [std::net::TcpStream], c: &Ctl| -> Result<()> { for n in nodes.iter_mut() { crate::cluster::send_json(n, c)?; } Ok(()) };
    let finish = |l: HLane| {
        let _ = l.req.tx.send(TokEvent::Finish { reason: l.reason.into() });
        let dt = l.t0.elapsed().as_secs_f64() - l.ttft;
        println!("[naive-serve] req (lane): prompt {} tok, ttft {:.2} s, {} generated in {dt:.2} s ({:.1} tok/s; {} steps, {} spec rounds ({:.2} accepted/round)), finish {}",
                 l.prompt_len, l.ttft, l.gen, l.gen as f64 / dt.max(1e-9), l.steps, l.rounds, l.accepted as f64 / l.rounds.max(1) as f64, l.reason);
    };
    loop {
        // 1. the finishes of the previous step, descending (swap-remove compaction; the sampler state follows)
        fin.sort_unstable(); fin.dedup(); fin.reverse();
        let mut fin_now = fin.clone();
        for &j in &fin_now {
            let last = act.len() - 1;
            if j != last { eng.copy_lane(last, j)?; }
            let mut l = act.swap_remove(j);
            l.host_draft.finish(&l.prompt, &l.gen_toks, copy_rec.as_mut());
            vmm_clock += 1;
            slot_last_used[l.slot] = vmm_clock;
            free.push(l.slot);
            finish(l);
        }
        fin.clear();
        {
            let mut slot_used = vec![0usize; n_l];
            for l in &act { if l.slot < n_l { slot_used[l.slot] = l.pos; } }
            crate::metrics::kv_publish((0..n_l).map(|s| {
                let u = slot_used[s];
                let c = if u > 0 { 0 } else { eng.pfx.get(s).and_then(|p| p.toks.as_ref()).map_or(0, |t| t.len()) };
                (u, c)
            }));
        }
        // 2. admissions (blocking only when idle; Kelly-Stall priority ordering across queued requests)
        if act.is_empty() && pending.is_empty() {
            match srx.blocking_recv() {
                Some(r) => pending.push_back(r),
                None => { send_all(nodes, &Ctl::LIter { fin: fin_now.clone(), admits: vec![] })?; return Ok(false); }
            }
        }
        while let Ok(r) = srx.try_recv() { pending.push_back(r); }
        let drop_ids = eng.evict_prefix_under_pressure();
        if !drop_ids.is_empty() {
            send_all(nodes, &Ctl::PoolDrop { ids: drop_ids })?;
        }
        let now = std::time::Instant::now();
        let sched_pol = crate::kelly_sched::sched_policy();
        let eff_chunk = crate::kelly_sched::prefill_chunk_size(
            crate::kelly_sched::chunked_prefill_mode(),
            eng.chunk,
            eng.chunk,
            act.len(),
        );
        let mut admits = Vec::new();
        let mut new_lanes = Vec::new();
        let vmm_lazy = eng.model.vmm_pool.as_ref().is_some_and(|p| p.is_lazy());
        while act.len() + new_lanes.len() < n_l {
            let pick = crate::kelly_sched::pick_admission_idx(
                pending.len(),
                sched_pol,
                now,
                |i| (pending[i].prompt.len(), pending[i].received_at),
            );
            let Some(pick_idx) = pick else { break };
            let plen = pending[pick_idx].prompt.len();
            let room = eng.max_pos.saturating_sub(plen);
            if plen == 0 || room < 2 {
                let r = pending.remove(pick_idx).unwrap();
                let _ = r.tx.send(TokEvent::Finish { reason: "length".into() });
                println!("[naive-serve] req refused before admission: prompt {} tokens leaves no room in the context ({})", plen, eng.max_pos);
                continue;
            }
            let lane = act.len() + new_lanes.len();
            let owner = act.is_empty() && new_lanes.is_empty() && eng.ver.is_some();
            ensure!(!free.is_empty(), "no free KV slot");
            let feed_dr = owner || eng.per_lane_ctx();
            let (fi, mut reuse, mut snap) = eng.prefix_pick(&free, &pending[pick_idx].prompt, pending[pick_idx].ckpt_at, feed_dr);
            let slot = free[fi];
            if vmm_lazy {
                let want = (plen + 256).min(eng.max_pos);
                let mut forked = false;
                // Check active-lane or warm-idle zero-copy `/btw` fork when `reuse == 0` (free slot didn't directly hold prefix)
                // or when another slot `src != slot` holds a strictly longer live prefix snapshot!
                if eng.pfx_on() {
                    let need_dr = feed_dr && eng.spec.is_some();
                    let p_ref = &pending[pick_idx].prompt;
                    let best_src = (0..n_l)
                        .filter(|&s| s != slot)
                        .filter_map(|s| {
                            let ps = eng.pfx.get(s)?;
                            if need_dr && !ps.dr_ok { return None; }
                            let t = ps.toks.as_ref()?;
                            let c = t.len();
                            if c > reuse && p_ref.len() > c && p_ref[..c] == t[..] {
                                Some((c, s))
                            } else {
                                None
                            }
                        })
                        .max_by_key(|&(c, _)| c);
                    if let Some((c, src)) = best_src {
                        let need = eng.model.vmm_pool.as_ref().unwrap().fork_pages_needed(src, slot, c, want)?;
                        if let Some(victims) = naive_pick_vmm_victims(
                            eng.model.vmm_pool.as_ref().unwrap(),
                            &free,
                            &slot_last_used,
                            slot,
                            Some(src),
                            need,
                        )? {
                            send_all(nodes, &Ctl::VmmFork { src, dst: slot, reuse: c, want, victims: victims.clone() })?;
                            eng.vmm_fork_local(src, slot, c, want, &victims)?;
                            reuse = c;
                            let (_, new_snap) = plan_prefix(Some(&p_ref[..c]), p_ref, pending[pick_idx].ckpt_at, eng.chunk, eng.model.cfg.sliding_window);
                            snap = new_snap;
                            forked = true;
                        }
                    }
                }
                if !forked {
                    let keep = if reuse > 0 && eng.pfx_on() && eng.pfx[slot].toks.as_ref().is_some_and(|t| t.len() == reuse) {
                        reuse
                    } else {
                        0
                    };
                    let need = eng.model.vmm_pool.as_ref().unwrap().net_pages_needed(slot, want, keep)?;
                    match naive_pick_vmm_victims(
                        eng.model.vmm_pool.as_ref().unwrap(),
                        &free,
                        &slot_last_used,
                        slot,
                        None,
                        need,
                    )? {
                        Some(victims) => {
                            send_all(nodes, &Ctl::VmmPrepare { slot, keep, want, victims: victims.clone() })?;
                            eng.vmm_prepare_local(slot, keep, want, &victims)?;
                        }
                        None => {
                            if !act.is_empty() || !new_lanes.is_empty() {
                                break;
                            }
                            let r = pending.remove(pick_idx).unwrap();
                            let free_p = eng.model.vmm_pool.as_ref().unwrap().free_pages();
                            let _ = r.tx.send(TokEvent::Finish { reason: "length".into() });
                            crate::rprintln!("[naive-serve] kv-vmm: pool too small for prompt of {plen} tokens (need {need} pages, {free_p} free) — raise --kv-pool-gb");
                            continue;
                        }
                    }
                }
            }
            let r = pending.remove(pick_idx).unwrap();
            let slot = free.remove(fi);
            vmm_clock += 1;
            slot_last_used[slot] = vmm_clock;
            let prompt = r.prompt.clone();
            let max_new = r.max_new.min(room - 1);
            let seed = seed_of(&r);
            let tb_wire = match (r.thinking_budget, think_markers) {
                (Some(b), Some(m)) => { crate::metrics::think_budget_applied(); Some((b, m.clone())) }
                (Some(b), None) => { crate::think_budget::note_unsupported(Some(b), "Naive"); None }
                (None, _) => None,
            };
            let schema_wire = r.schema.as_ref().and_then(|s| s.source_rf().cloned().map(|rf| (rf, s.defer_until())));
            admits.push(LAdmit { lane, slot, prompt: prompt.clone(), max_new, seed, sp: sample_params(&r), owner, reuse, snap, chunk: eff_chunk, think_budget: tb_wire, schema: schema_wire, logprobs: r.logprobs });
            new_lanes.push((r, slot, max_new, owner, prompt.len()));
        }
        // Under `--kv-pool lazy`, ensure every active decoding lane has mapped private headroom before stepping!
        if vmm_lazy && !act.is_empty() {
            let mut exhausted: Vec<usize> = Vec::new();
            for j in 0..act.len() {
                let s = act[j].slot;
                let cur_pos = act[j].pos;
                let want = (cur_pos + eng.block + 64).min(eng.max_pos);
                let (need_grow, need_cow, need_pages) = {
                    let pool = eng.model.vmm_pool.as_ref().unwrap();
                    let ng = pool.mapped_rows(s) < pool.extent_rows(want);
                    let nc = pool.needs_privatize(s, cur_pos).unwrap_or(false);
                    let np = if ng || nc {
                        pool.net_pages_needed(s, want, cur_pos)
                            .unwrap_or(0)
                            .max(pool.cow_pages_needed(s, cur_pos).unwrap_or(0))
                    } else {
                        0
                    };
                    (ng, nc, np)
                };
                if need_grow || need_cow {
                    match naive_pick_vmm_victims(
                        eng.model.vmm_pool.as_ref().unwrap(),
                        &free,
                        &slot_last_used,
                        s,
                        None,
                        need_pages,
                    )? {
                        Some(victims) => {
                            send_all(nodes, &Ctl::VmmPrepare { slot: s, keep: cur_pos, want, victims: victims.clone() })?;
                            eng.vmm_prepare_local(s, cur_pos, want, &victims)?;
                        }
                        None => exhausted.push(j),
                    }
                }
            }
            if !exhausted.is_empty() {
                exhausted.sort_unstable();
                exhausted.reverse();
                for j in exhausted {
                    let last = act.len() - 1;
                    if j != last { eng.copy_lane(last, j)?; }
                    let mut l = act.swap_remove(j);
                    l.reason = "length";
                    crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    l.host_draft.finish(&l.prompt, &l.gen_toks, copy_rec.as_mut());
                    vmm_clock += 1;
                    slot_last_used[l.slot] = vmm_clock;
                    free.push(l.slot);
                    finish(l);
                    fin_now.push(j);
                }
                if act.is_empty() && admits.is_empty() {
                    send_all(nodes, &Ctl::LIter { fin: fin_now, admits: vec![] })?;
                    send_all(nodes, &Ctl::LStep { drop: vec![], kind: 255, check: vec![] })?;
                    continue;
                }
            }
        }
        if fin_now.is_empty() && admits.is_empty() && !act.is_empty() {
            crate::thermal::pace();
            // Wave 1A: steady-state fast path — coalesce `LIter { [], [] } + LStep { [], kind, check }`
            // into ONE TCP message (`Ctl::LQuick`), halving control-plane syscalls/RTT per round.
            let solo_spec = act.len() == 1 && (act[0].owner || eng.per_lane_ctx()) && eng.ver.is_some();
            let tb_spec_cap = if solo_spec && act[0].schema.is_none() && act[0].req.logprobs.is_none() { crate::think_budget::clamp_drafts(eng.block - 1, act[0].tb.as_ref()) } else { 0 };
            let kind: u8 = if solo_spec { if act[0].guard.speculate() && tb_spec_cap > 0 { 1 } else { 2 } } else { 0 };
            let check: Vec<Vec<u32>> = act.iter().map(|l| l.last.clone()).collect();
            send_all(nodes, &Ctl::LQuick { kind, check })?;
            let mut used_neural = false;
            let outs: Vec<(Vec<u32>, usize, Option<crate::request_opts::TokenLogprob>)> = match kind {
                1 => {
                    let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                    eng.set_slot_all(slot)?;
                    lane_spec_load(eng, &act[0].spec)?;
                    let (committed, a, _) = if let Some(hd) = act[0].host_draft.propose(tb_spec_cap, copy_rec.as_mut(), suffix_on) {
                        let k = hd.len().min(tb_spec_cap);
                        let mut padded = vec![0u32; eng.block - 1];
                        padded[..k].copy_from_slice(&hd[..k]);
                        let saved_oh = eng.draft_onehot;
                        eng.draft_onehot = true;
                        let r = eng.spec_round(Some((&padded, k)), t, pos);
                        eng.draft_onehot = saved_oh;
                        r?
                    } else {
                        used_neural = true;
                        let (mut drafts, conf) = eng.draft(t, pos)?;
                        let mut k = eng.pick_width(&conf).min(tb_spec_cap);
                        if eng.draft_onehot {
                            k = act[0].host_draft.extend_neural(&mut drafts, k, tb_spec_cap, copy_rec.as_ref(), suffix_on);
                        }
                        eng.spec_round(Some((&drafts, k)), t, pos)?
                    };
                    act[0].guard.observe(a);
                    act[0].spec.smp_round = eng.smp_round;
                    act[0].rounds += 1; act[0].accepted += a;
                    if !eng.last_round_plain() { eng.dec.note_commit_lane(&eng.model, &committed, 0)?; }
                    vec![(committed, a, None)]
                }
                2 => {
                    let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                    eng.set_slot_all(slot)?;
                    lane_spec_load(eng, &act[0].spec)?;
                    eng.set_schema_masks(&[act[0].schema.as_ref().and_then(|s| s.allowed_bitset())])?;
                    let (nt, _) = eng.plain_step_spec(t, pos)?;
                    vec![(vec![nt], 0, None)]
                }
                _ => step_head_multilane(eng, &mut act)?,
            };
            // deliver + stop rules (shared with non-quick path)
            let m_act = act.len();
            let pre_chunked = kind == 0;
            for (j, (mut toks, a, pre_lp)) in outs.into_iter().enumerate() {
                let raw_first = toks[0];
                let l = &mut act[j];
                if !pre_chunked && l.tb.is_some() {
                    for tok in &mut toks { *tok = crate::think_budget::filter_tok(&mut l.tb, *tok); }
                }
                let mut step_lp = if pre_chunked {
                    pre_lp
                } else {
                    match l.req.logprobs {
                        Some(top_n) => Some(eng.step_row_logprob(m_act, j, j, raw_first, toks[0], top_n)?),
                        None => None,
                    }
                };
                l.host_draft.commit(a, &toks, kind == 1 && used_neural);
                l.gen_toks.extend_from_slice(&toks);
                l.steps += 1;
                let mut done = false;
                for &tok in &toks {
                    let is_stop = stop_ids.contains(&tok) && !l.req.ignore_eos && l.gen + 1 > l.req.min_new;
                    if is_stop { l.reason = "stop"; done = true; break; }
                    if let Some(lp) = step_lp.take() {
                        let _ = l.req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
                    }
                    if l.req.tx.send(TokEvent::Tok(tok)).is_err() { l.reason = "cancelled"; done = true; break; }
                    l.gen += 1;
                    if let Some(st) = l.schema.as_mut() {
                        match st.step(tok) {
                            crate::json_schema::SchemaStep::Continue => {}
                            crate::json_schema::SchemaStep::Complete => { l.reason = "stop"; done = true; break; }
                            crate::json_schema::SchemaStep::Invalid => { l.reason = "error: json-schema constrained decoding reached a state with no valid continuation"; done = true; break; }
                        }
                    }
                    if let Some(det) = l.loop_det.as_mut() {
                        if !l.schema.as_ref().is_some_and(|s| s.is_armed()) && det.feed(tok) {
                            let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!("naive lane loop_detected: stopped after {} tokens (period={period})", det.total()));
                            l.reason = "loop_detected";
                            done = true;
                            break;
                        }
                    }
                    if l.gen >= l.max_new { l.reason = "length"; done = true; break; }
                }
                l.pos += a + 1;
                l.t = *toks.last().unwrap();
                l.last = toks;
                if l.req.tx.is_closed() { l.reason = "cancelled"; done = true; }
                if l.pos + eng.block + 1 > eng.max_pos { l.reason = "length"; done = true; }
                if done { fin.push(j); }
            }
            continue;
        }
        send_all(nodes, &Ctl::LIter { fin: fin_now, admits: admits.clone() })?;
        // 3. prefill every admitted request into its slot, sample its first token
        let mut drop: Vec<usize> = Vec::new();
        for (a, (r, slot, max_new, owner, plen)) in admits.iter().zip(new_lanes) {
            let t0 = std::time::Instant::now();
            let _ = r.tx.send(TokEvent::Admitted { cached_tokens: a.reuse as u32 });
            eng.dec.begin_request_lane(&eng.model, &a.sp, a.seed, &a.prompt, a.lane)?;
            eng.set_slot_all(slot)?;
            // per-lane contexts: every request's prompt feeds ITS context (else only the owner's feeds the one context)
            if eng.per_lane_ctx() { eng.ctx_make_live(a.lane)?; }
            let saved_chunk = eng.chunk;
            if a.chunk > 0 && a.chunk < eng.chunk { eng.chunk = a.chunk; }
            let row = eng.prefill_resume(slot, &a.prompt, a.reuse, a.snap, owner || eng.per_lane_ctx());
            eng.chunk = saved_chunk;
            let row = row?.context("prefill without logits")?;
            let mut schema = r.schema.clone().map(crate::json_schema::SchemaTracker::new);
            eng.dec.set_vmask_row(&eng.model, 0, schema.as_ref().and_then(|s| s.allowed_bitset()).as_deref().map(|v| v.as_slice()))?;
            let (t_raw, _) = eng.dec.sample_row_lane(&eng.model, row, a.lane)?;
            eng.dec.set_vmask_row(&eng.model, 0, None)?;
            let mut tb = a.think_budget.as_ref().map(|(b, m)| crate::think_budget::ThinkBudget::new(*b, m.clone(), &a.prompt));
            let t = crate::think_budget::filter_tok(&mut tb, t_raw);
            let mut lp0 = match a.logprobs {
                Some(top_n) => Some(eng.dec.compute_row_logprob(&eng.model, row, a.lane, t_raw, t, top_n)?),
                None => None,
            };
            let spec = LaneSpec { id: next_id, sp: a.sp, seed: a.seed, smp_round: 0 };
            next_id += 1;
            let host_draft = NaiveHostDraft::new(&a.prompt, t, copy_on, copy_rec.as_mut());
            let mut l = HLane { req: r, slot, pos: plen, t, gen: 0, max_new, owner, t0, ttft: t0.elapsed().as_secs_f64(), prompt_len: plen,
                                steps: 0, rounds: 0, accepted: 0, reason: "length", last: vec![t],
                                spec, guard: SpecGuard::with_every(eng.guard.0, eng.guard.1, eng.guard.2),
                                loop_det: loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r)),
                                tb, schema, host_draft, prompt: a.prompt.clone(), gen_toks: vec![t] };
            let is_stop = stop_ids.contains(&t) && !l.req.ignore_eos && l.req.min_new == 0;
            if is_stop { l.reason = "stop"; drop.push(a.lane); }
            else {
                if let Some(lp) = lp0.take() {
                    let _ = l.req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
                }
                if l.req.tx.send(TokEvent::Tok(t)).is_err() { l.reason = "cancelled"; drop.push(a.lane); }
                l.gen = 1;
                if let Some(st) = l.schema.as_mut() {
                    match st.step(t) {
                        crate::json_schema::SchemaStep::Continue => {}
                        crate::json_schema::SchemaStep::Complete => { l.reason = "stop"; if !drop.contains(&a.lane) { drop.push(a.lane); } }
                        crate::json_schema::SchemaStep::Invalid => { l.reason = "error: json-schema constrained decoding reached a state with no valid continuation"; if !drop.contains(&a.lane) { drop.push(a.lane); } }
                    }
                }
                if l.gen >= l.max_new && !drop.contains(&a.lane) { drop.push(a.lane); }
            }
            act.push(l);
        }
        drop.sort_unstable(); drop.reverse();
        for &j in &drop {
            let last = act.len() - 1;
            if j != last { eng.copy_lane(last, j)?; }
            let l = act.swap_remove(j);
            free.push(l.slot);
            finish(l);
        }
        if act.is_empty() { send_all(nodes, &Ctl::LStep { drop, kind: 255, check: vec![] })?; continue; }
        // 4. the step
        // a request alone speculates: any lane with per-lane contexts, only the owner of the one shared context without
        let solo_spec = act.len() == 1 && (act[0].owner || eng.per_lane_ctx()) && eng.ver.is_some();
        let tb_spec_cap = if solo_spec && act[0].schema.is_none() && act[0].req.logprobs.is_none() { crate::think_budget::clamp_drafts(eng.block - 1, act[0].tb.as_ref()) } else { 0 };
        let kind: u8 = if solo_spec { if act[0].guard.speculate() && tb_spec_cap > 0 { 1 } else { 2 } } else { 0 };
        let check: Vec<Vec<u32>> = act.iter().map(|l| l.last.clone()).collect();
        send_all(nodes, &Ctl::LStep { drop, kind, check })?;
        let mut used_neural = false;
        let outs: Vec<(Vec<u32>, usize, Option<crate::request_opts::TokenLogprob>)> = match kind {
            1 => {
                let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                eng.set_slot_all(slot)?;
                lane_spec_load(eng, &act[0].spec)?;
                let (committed, a, _) = if let Some(hd) = act[0].host_draft.propose(tb_spec_cap, copy_rec.as_mut(), suffix_on) {
                    let k = hd.len().min(tb_spec_cap);
                    let mut padded = vec![0u32; eng.block - 1];
                    padded[..k].copy_from_slice(&hd[..k]);
                    let saved_oh = eng.draft_onehot;
                    eng.draft_onehot = true;
                    let r = eng.spec_round(Some((&padded, k)), t, pos);
                    eng.draft_onehot = saved_oh;
                    r?
                } else {
                    used_neural = true;
                    let (mut drafts, conf) = eng.draft(t, pos)?;
                    let mut k = eng.pick_width(&conf).min(tb_spec_cap);
                    if eng.draft_onehot {
                        k = act[0].host_draft.extend_neural(&mut drafts, k, tb_spec_cap, copy_rec.as_ref(), suffix_on);
                    }
                    eng.spec_round(Some((&drafts, k)), t, pos)?
                };
                act[0].guard.observe(a);
                act[0].spec.smp_round = eng.smp_round;
                act[0].rounds += 1; act[0].accepted += a;
                if !eng.last_round_plain() { eng.dec.note_commit_lane(&eng.model, &committed, 0)?; }
                vec![(committed, a, None)]
            }
            2 => {
                let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                eng.set_slot_all(slot)?;
                lane_spec_load(eng, &act[0].spec)?;
                eng.set_schema_masks(&[act[0].schema.as_ref().and_then(|s| s.allowed_bitset())])?;
                let (nt, _) = eng.plain_step_spec(t, pos)?;
                vec![(vec![nt], 0, None)]
            }
            _ => step_head_multilane(eng, &mut act)?,
        };
        // 5. deliver, stop rules (the head decides; the nodes learn the finishes at the next iteration)
        let m_act = act.len();
        let pre_chunked = kind == 0;
        for (j, (mut toks, a, pre_lp)) in outs.into_iter().enumerate() {
            let raw_first = toks[0];
            let l = &mut act[j];
            if !pre_chunked && l.tb.is_some() {
                for tok in &mut toks { *tok = crate::think_budget::filter_tok(&mut l.tb, *tok); }
            }
            let mut step_lp = if pre_chunked {
                pre_lp
            } else {
                match l.req.logprobs {
                    Some(top_n) => Some(eng.step_row_logprob(m_act, j, j, raw_first, toks[0], top_n)?),
                    None => None,
                }
            };
            l.host_draft.commit(a, &toks, kind == 1 && used_neural);
            l.gen_toks.extend_from_slice(&toks);
            l.steps += 1;
            let mut done = false;
            for &tok in &toks {
                let is_stop = stop_ids.contains(&tok) && !l.req.ignore_eos && l.gen + 1 > l.req.min_new;
                if is_stop { l.reason = "stop"; done = true; break; }
                if let Some(lp) = step_lp.take() {
                    let _ = l.req.tx.send(TokEvent::Logprob { logprob: lp.logprob, top: lp.top });
                }
                if l.req.tx.send(TokEvent::Tok(tok)).is_err() { l.reason = "cancelled"; done = true; break; }
                l.gen += 1;
                if let Some(st) = l.schema.as_mut() {
                    match st.step(tok) {
                        crate::json_schema::SchemaStep::Continue => {}
                        crate::json_schema::SchemaStep::Complete => { l.reason = "stop"; done = true; break; }
                        crate::json_schema::SchemaStep::Invalid => { l.reason = "error: json-schema constrained decoding reached a state with no valid continuation"; done = true; break; }
                    }
                }
                if let Some(det) = l.loop_det.as_mut() {
                    if !l.schema.as_ref().is_some_and(|s| s.is_armed()) && det.feed(tok) {
                        let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!("naive lane loop_detected: stopped after {} tokens (period={period})", det.total()));
                        l.reason = "loop_detected";
                        done = true;
                        break;
                    }
                }
                if l.gen >= l.max_new { l.reason = "length"; done = true; break; }
            }
            l.pos += a + 1;
            l.t = *toks.last().unwrap();
            l.last = toks;
            if l.req.tx.is_closed() { l.reason = "cancelled"; done = true; }
            if l.pos + eng.block + 1 > eng.max_pos { l.reason = "length"; done = true; }
            if done { fin.push(j); }
        }
    }
}

/// G1: the node's follower of `serve_lanes`: the same admissions, compactions and steps, in the head's order.
pub(super) fn node_lanes(eng: &mut Engine, stream: &mut std::net::TcpStream, tok: &QwenTokenizer, first: Ctl) -> Result<()> {
    struct NLane {
        slot: usize,
        pos: usize,
        t: u32,
        owner: bool,
        last: Vec<u32>,
        spec: LaneSpec,
        tb: Option<crate::think_budget::ThinkBudget>,
        schema: Option<crate::json_schema::SchemaTracker>,
        host_draft: NaiveHostDraft,
        prompt: Vec<u32>,
        gen_toks: Vec<u32>,
        logprobs: Option<u8>,
    }
    let mut act: Vec<NLane> = Vec::new();
    let mut next_id = 0u64;
    let copy_on = crate::opts::on(crate::opt!("copy-span"));
    let suffix_on = crate::suffix_draft::enabled();
    let mut copy_rec = init_copy_record(eng.model.cfg.vocab_size as u32);
    let mut guard_obs: Vec<usize> = Vec::new(); let _ = &mut guard_obs;
    let mut msg = Some(first);
    loop {
        let m = match msg.take() { Some(m) => m, None => crate::cluster::recv_json::<Ctl>(stream).context("control stream (head gone?)")? };
        let (drop, kind, check) = match m {
            Ctl::PoolDrop { ids } => { eng.drop_pool_ids(&ids); continue; }
            Ctl::VmmPrepare { slot, keep, want, victims } => {
                eng.vmm_prepare_local(slot, keep, want, &victims)?;
                continue;
            }
            Ctl::VmmFork { src, dst, reuse, want, victims } => {
                eng.vmm_fork_local(src, dst, reuse, want, &victims)?;
                continue;
            }
            Ctl::LQuick { kind, check } => (Vec::new(), kind, check),
            Ctl::LIter { fin, admits } => {
                for &j in &fin {
                    let last = act.len() - 1;
                    if j != last { eng.copy_lane(last, j)?; }
                    let mut l = act.swap_remove(j);
                    l.host_draft.finish(&l.prompt, &l.gen_toks, copy_rec.as_mut());
                }
                if admits.is_empty() && act.is_empty() && !fin.is_empty() {
                    // the head's request channel closed after these finishes (its last LIter); keep following
                }
                for a in &admits {
                    ensure!(a.lane == act.len(), "lanes: admitted lane {} but {} active", a.lane, act.len());
                    eng.dec.begin_request_lane(&eng.model, &a.sp, a.seed, &a.prompt, a.lane)?;
                    eng.set_slot_all(a.slot)?;
                    if eng.per_lane_ctx() { eng.ctx_make_live(a.lane)?; }
                    let saved_chunk = eng.chunk;
                    if a.chunk > 0 && a.chunk < eng.chunk { eng.chunk = a.chunk; }
                    let row = eng.prefill_resume(a.slot, &a.prompt, a.reuse, a.snap, a.owner || eng.per_lane_ctx());
                    eng.chunk = saved_chunk;
                    let row = row?.context("node prefill without logits")?;
                    let mut schema = crate::json_schema::rebuild_tp_tracker(a.schema.as_ref(), tok);
                    eng.dec.set_vmask_row(&eng.model, 0, schema.as_ref().and_then(|s| s.allowed_bitset()).as_deref().map(|v| v.as_slice()))?;
                    let (t_raw, _) = eng.dec.sample_row_lane(&eng.model, row, a.lane)?;
                    eng.dec.set_vmask_row(&eng.model, 0, None)?;
                    let mut tb = a.think_budget.as_ref().map(|(b, m)| crate::think_budget::ThinkBudget::new(*b, m.clone(), &a.prompt));
                    let t = crate::think_budget::filter_tok(&mut tb, t_raw);
                    if let Some(top_n) = a.logprobs {
                        let _ = eng.dec.compute_row_logprob(&eng.model, row, a.lane, t_raw, t, top_n)?;
                    }
                    if let Some(st) = schema.as_mut() { let _ = st.step(t); }
                    let spec = LaneSpec { id: next_id, sp: a.sp, seed: a.seed, smp_round: 0 };
                    next_id += 1;
                    let host_draft = NaiveHostDraft::new(&a.prompt, t, copy_on, copy_rec.as_mut());
                    act.push(NLane {
                        slot: a.slot,
                        pos: a.prompt.len(),
                        t,
                        owner: a.owner,
                        last: vec![t],
                        spec,
                        tb,
                        schema,
                        host_draft,
                        prompt: a.prompt.clone(),
                        gen_toks: vec![t],
                        logprobs: a.logprobs,
                    });
                }
                match crate::cluster::recv_json::<Ctl>(stream)? {
                    Ctl::LStep { drop, kind, check } => (drop, kind, check),
                    Ctl::Shutdown => return Ok(()),
                    other => bail!("lanes: unexpected {other:?} before a step"),
                }
            }
            Ctl::Shutdown => return Ok(()),
            other => bail!("lanes: unexpected {other:?}"),
        };
        for &j in &drop { let last = act.len() - 1; if j != last { eng.copy_lane(last, j)?; } act.swap_remove(j); }
        if kind == 255 { continue; }
        crate::thermal::pace();
        ensure!(check.len() == act.len(), "NAIVE TP LOCKSTEP BROKEN (lanes): head {} lanes, node {}", check.len(), act.len());
        for (j, c) in check.iter().enumerate() {
            ensure!(*c == act[j].last, "NAIVE TP LOCKSTEP BROKEN (lane {j}): node {:?}, head {c:?}", act[j].last);
        }
        let mut used_neural = false;
        let outs: Vec<(Vec<u32>, usize)> = match kind {
            1 => {
                let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                eng.set_slot_all(slot)?;
                lane_spec_load(eng, &act[0].spec)?;
                let tb_spec_cap = crate::think_budget::clamp_drafts(eng.block - 1, act[0].tb.as_ref());
                let (committed, a, _) = if let Some(hd) = act[0].host_draft.propose(tb_spec_cap, copy_rec.as_mut(), suffix_on) {
                    let k = hd.len().min(tb_spec_cap);
                    let mut padded = vec![0u32; eng.block - 1];
                    padded[..k].copy_from_slice(&hd[..k]);
                    let saved_oh = eng.draft_onehot;
                    eng.draft_onehot = true;
                    if eng.sharded { eng.node_drafts = Some((padded, k)); }
                    let r = eng.spec_round(None, t, pos);
                    eng.draft_onehot = saved_oh;
                    r?
                } else {
                    used_neural = true;
                    if eng.sharded {
                        let (mut d, cf) = eng.draft(t, pos)?;
                        let mut k = eng.pick_width(&cf).min(tb_spec_cap);
                        if eng.draft_onehot {
                            k = act[0].host_draft.extend_neural(&mut d, k, tb_spec_cap, copy_rec.as_ref(), suffix_on);
                        }
                        eng.node_drafts = Some((d, k));
                    }
                    eng.spec_round(None, t, pos)?
                };
                act[0].spec.smp_round = eng.smp_round;
                if !eng.last_round_plain() { eng.dec.note_commit_lane(&eng.model, &committed, 0)?; }
                vec![(committed, a)]
            }
            2 => {
                let (t, pos, slot) = (act[0].t, act[0].pos, act[0].slot);
                eng.set_slot_all(slot)?;
                lane_spec_load(eng, &act[0].spec)?;
                eng.set_schema_masks(&[act[0].schema.as_ref().and_then(|s| s.allowed_bitset())])?;
                let (nt, _) = eng.plain_step_spec(t, pos)?;
                vec![(vec![nt], 0)]
            }
            _ => {
                let ids: Vec<u32> = act.iter().map(|l| l.t).collect();
                let pos: Vec<usize> = act.iter().map(|l| l.pos).collect();
                let slots: Vec<usize> = act.iter().map(|l| l.slot).collect();
                let owner = act.iter().position(|l| l.owner);
                let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = act.iter().map(|l| l.schema.as_ref()).collect();
let smasks = crate::json_schema::collect_bitsets_parallel(&srefs);
                let lps: Vec<Option<u8>> = act.iter().map(|l| l.logprobs).collect();
                let mut tbs: Vec<Option<crate::think_budget::ThinkBudget>> = act.iter_mut().map(|l| l.tb.take()).collect();
                let res = step_multilane_chunked(eng, &ids, &pos, &slots, owner, &smasks, &mut tbs, &lps);
                for (l, tb) in act.iter_mut().zip(tbs) { l.tb = tb; }
                let (toks, _) = res?;
                toks.into_iter().map(|t| (vec![t], 0)).collect()
            }
        };
        let m_act = act.len();
        let pre_chunked = kind == 0;
        for (j, (mut toks, a)) in outs.into_iter().enumerate() {
            let raw_first = toks[0];
            if !pre_chunked && act[j].tb.is_some() {
                for tok in &mut toks { *tok = crate::think_budget::filter_tok(&mut act[j].tb, *tok); }
            }
            if !pre_chunked {
                if let Some(top_n) = act[j].logprobs {
                    let _ = eng.step_row_logprob(m_act, j, j, raw_first, toks[0], top_n)?;
                }
            }
            act[j].host_draft.commit(a, &toks, kind == 1 && used_neural);
            act[j].gen_toks.extend_from_slice(&toks);
            if let Some(st) = act[j].schema.as_mut() {
                for &tok in &toks { let _ = st.step(tok); }
            }
            act[j].pos += a + 1;
            act[j].t = *toks.last().unwrap();
            act[j].last = toks;
        }
    }
}

