//! `glm53::serve::sched` — Wave 7B-2 Continuous Multi-Slot Batching & Sarathi Interleaved Scheduler
//! for GLM-5.3 and GLM-5.3-Flash (`--max-batch 1..=8`, `T == 0` AND `T > 0` lossless Leviathan verify!).
//!
//! Architecture:
//!   - Lazy on-demand `Glm53SequenceState` + `DrafterKvSlot` pool (`slot 0` at boot -> 0 extra RAM at `C=1`!).
//!   - Prefix pool lookup runs lazily at `cur_prefill == 0` so concurrent shared-prompt bursts share slot 0's
//!     `len(P) - 1` on-device prefix checkpoint (`~2 ms DtoD` instead of N-way cold prefill!).
//!   - Sarathi chunked prefill: `MAX_M = 4096` when solo, `512`-token chunks interleaved with active decode
//!     batches so running streams never stall behind incoming long prompts.
//!   - `B == 1`: calls exact Wave 7A CUDA-graphed `forward_decode_or_verify` fast path (zero `C=1` regression!).
//!   - `B >= 2`: calls `forward_decode_batch` + `rollback_batch` packing `B` active slots (`M_tot <= 16`)
//!     into ONE target forward pass across all dense + MoE + `lm_head` weights, with concurrency-adaptive
//!     draft budgets (`B=2: K<=7`, `B=3: K<=4`, `B=4: K<=3`, `B=5..8: CPU drafters only up to K<=1..2`)!

use super::metrics;
use super::sample::{
    build_target_dist, sample_from_dist, verify_leviathan_rows, verify_tree_gumbel_match_rows,
    SplitMixRng,
};
use super::{
    choose_adaptive_draft_k, glm53_verify_cost_gb, hash_prefix_tokens, propose_periodic_int_draft,
    AsciiIntTable, EndReason, Job, NeuralDrafterSwitcher, WorkerEvent, PREFIX_CACHE_MAX_ENTRIES,
    PREFIX_CACHE_MAX_TOKENS,
};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::glm53::config::{LayerAttnKind, GLM53_THINK_END_ID, GLM53_THINK_START_ID};
use crate::glm53::drafter::litetree::{
    Glm53SpecTree, LiteTreeLogger, LiteTreeMode, LiteTreeStepCapture, LITETREE_DEFAULT_BUDGET,
};
use crate::glm53::drafter::{
    DrafterKvSlot, DrafterKvSnapshot, DrafterSampleCfg, DrafterWorkspace, Glm53Drafter,
    DRAFTER_MAX_INJECT,
};
use crate::glm53::gpu::weights::DenseDtype;
use crate::glm53::gpu::{dp, MAX_VERIFY_GLM53};
use crate::glm53::model::scratch::{Glm53Scratch, ATTN_SUB_M, MAX_M};
use crate::glm53::model::state::{Glm53SequenceState, KvMode, KvSnapshot};
use crate::glm53::model::{BatchRollbackItem, BatchSlotStep, Glm53Engine, TapRequest};
use crate::glm53::tp::{TpCoordinator, TpOp};
use crate::glm53::vision::tower::Glm53VisionTower;
use anyhow::{Context, Result};
use cudarc::driver::CudaSlice;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use tokio::sync::mpsc;

pub(super) struct WorkerCtx<'a> {
    pub engine: &'a mut Glm53Engine,
    pub sc: &'a mut Glm53Scratch,
    pub slots: &'a mut Vec<Glm53SequenceState>,
    pub vmm_pool: Option<&'a crate::kv_vmm::planes::PlanePool>,
    pub drafter_bundle: &'a mut Option<(Glm53Drafter, DrafterWorkspace, Vec<DrafterKvSlot>)>,
    pub tp_coord: &'a mut Option<TpCoordinator>,
    pub vision_tower: &'a mut Option<Glm53VisionTower>,
    pub model_dir: &'a Path,
    pub tok: &'a crate::tokenizer::QwenTokenizer,
    pub int_tbl: &'a AsciiIntTable,
    pub prefix_pool: &'a mut crate::prefix_pool::Pool<(u64, u64, KvSnapshot, Option<DrafterKvSnapshot>)>,
    pub copy_rec: &'a mut Option<crate::copy_record::CopyRecord>,
    pub reprobe_cfg: &'a crate::mtp_reprobe::ReProbeCfg,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub prefix_on: bool,
    pub mtp_on: bool,
    pub mtp_depth: usize,
    pub graphs_on: bool,
    pub dense_dtype: DenseDtype,
    pub copy_on: bool,
    pub copy_prefill_on: bool,
    pub copy_prefill_max_rows: usize,
    pub suffix_on: bool,
    pub litetree_mode: LiteTreeMode,
    pub litetree_logger: &'a mut Option<LiteTreeLogger>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReqPhase {
    Prefill,
    Decode,
}

struct ActiveReq {
    slot_idx: usize,
    job: Job,
    vis_emb: Option<CudaSlice<u16>>,
    phase: ReqPhase,
    prefill_started: bool,
    p0: usize,
    cur_prefill: usize,
    bulk_end: usize,
    split_last_tok: bool,
    rng: SplitMixRng,
    token_counts: HashMap<u32, usize>,
    tb: Option<crate::think_budget::ThinkBudget>,
    schema_tr: Option<crate::json_schema::SchemaTracker>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    reprobe: crate::mtp_reprobe::ReProbe,
    copy_span: Option<CopySpan>,
    pending_copy: Option<crate::host_pool::BgTask<CopySpan>>,
    full_ctx: Vec<u32>,
    prev_raw_tokens: Vec<u32>,
    cur_tok: u32,
    generated: usize,
    ema_draft_cal: f32,
    ema_draft_cal_j: [f32; 16],
    ema_round_tok: f32,
    ema_round_ms: f32,
    switcher: NeuralDrafterSwitcher,
    state_synced_for_prefix: bool,
}

impl ActiveReq {
    fn emit_tok(&mut self, tok_id: u32) -> Option<EndReason> {
        self.emit_tok_lp(tok_id, None)
    }

    fn emit_tok_lp(&mut self, tok_id: u32, lp: Option<crate::request_opts::TokenLogprob>) -> Option<EndReason> {
        self.generated += 1;
        metrics::add(&metrics::TOKENS_OUT, 1);
        *self.token_counts.entry(tok_id).or_insert(0) += 1;
        self.full_ctx.push(tok_id);
        let mut schema_done = false;
        if let Some(st) = self.schema_tr.as_mut() {
            if matches!(
                st.step(tok_id),
                crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid
            ) {
                schema_done = true;
            }
        }
        if let Some(tlp) = lp {
            let _ = self.job.tx.send(WorkerEvent::Logprob(tlp));
        }
        let _ = self.job.tx.send(WorkerEvent::Token(tok_id));
        if (self.job.eos_ids.contains(&tok_id)
            && crate::request_opts::eos_stop_allowed(
                self.generated - 1,
                self.job.min_tokens,
                self.job.ignore_eos,
            ))
            || schema_done
        {
            return Some(EndReason::Stop);
        }
        if self.generated >= self.job.max_new_tokens {
            return Some(EndReason::Length);
        }
        if let Some(ld) = self.loop_det.as_mut() {
            if ld.feed(tok_id) {
                return Some(EndReason::LoopDetected);
            }
        }
        None
    }
}

struct DraftPlan {
    draft_toks: Vec<u32>,
    draft_qdists: Vec<Vec<(u32, f32)>>,
    draft_q_sel_probs: Vec<f32>,
    tree: Option<Glm53SpecTree>,
    litetree_capture: Option<LiteTreeStepCapture>,
    used_copy_span: bool,
    used_mtp_round: bool,
    copy_prop: Option<crate::copy_span::Proposal>,
}

impl DraftPlan {
    fn empty() -> Self {
        Self {
            draft_toks: Vec::new(),
            draft_qdists: Vec::new(),
            draft_q_sel_probs: Vec::new(),
            tree: None,
            litetree_capture: None,
            used_copy_span: false,
            used_mtp_round: false,
            copy_prop: None,
        }
    }
}

fn save_prefix_checkpoint(ctx: &mut WorkerCtx<'_>, slot_idx: usize, toks: &[u32], vl_digest: u64) {
    if !ctx.prefix_pool.on() || toks.len() < 64 || toks.len() > PREFIX_CACHE_MAX_TOKENS {
        return;
    }
    if ctx.slots[slot_idx].seq_len != toks.len() || ctx.prefix_pool.contains(toks) {
        return;
    }
    if ctx.engine.flush_kda_journal(&mut ctx.slots[slot_idx], ctx.sc).is_err() {
        return;
    }
    let key = hash_prefix_tokens(toks) ^ vl_digest;
    // PFXPOOL2: share leading positional MLA + indexer rows from the deepest compatible cached prefix
    // (aligned to 4 rows when kpool4 is active) while keeping full leaf KDA + drafter state.
    let parent_cand: Option<(u64, usize)> = ctx
        .prefix_pool
        .best_parent_by_prefix(toks, crate::prefix_pool::PFXPOOL2_MAX_DEPTH, |&(_, dig, ref ps, _)| {
            dig == vl_digest && ps.kv_mode == ctx.kv_mode
        })
        .and_then(|(pi, plen)| {
            let aligned = if ctx.slots[slot_idx].mla_has_kpool4 {
                (plen / 4) * 4
            } else {
                plen
            };
            (aligned >= 64 && aligned < toks.len()).then(|| (ctx.prefix_pool.get(pi).unwrap().id, aligned))
        });
    let row_start = parent_cand.map_or(0, |(_, r)| r);
    let keep_parent = parent_cand.map(|(pid, _)| pid);
    if let Ok(snap) = ctx.slots[slot_idx].save_snapshot_from(&ctx.engine.dev, ctx.engine.kernels, row_start) {
        let dsnap = match ctx.drafter_bundle.as_ref() {
            Some((_, _, dslots)) if dslots[slot_idx].ctx_len == ctx.slots[slot_idx].seq_len => {
                dslots[slot_idx]
                    .save_snapshot(&ctx.engine.dev, ctx.engine.kernels)
                    .ok()
            }
            _ => None,
        };
        let sbytes = (snap.byte_cost + dsnap.as_ref().map_or(0, |d| d.byte_cost)) as u64;
        if let Some(evicted) = ctx.prefix_pool.make_room_keeping(sbytes, toks.len(), keep_parent) {
            let mut ev_keys: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
            let mut extra_evicted = Vec::new();
            while ctx.prefix_pool.len() >= PREFIX_CACHE_MAX_ENTRIES {
                let popped = ctx.prefix_pool.pop_lru_keeping(keep_parent);
                if popped.is_empty() {
                    break;
                }
                ev_keys.extend(popped.iter().map(|e| e.buf.0));
                extra_evicted.extend(popped);
            }
            if !ev_keys.is_empty() {
                let _ = ctx.engine.kernels.sync();
            }
            drop(evicted);
            drop(extra_evicted);
            if let Some(c) = ctx.tp_coord.as_mut() {
                for ek in ev_keys {
                    let _ = c.broadcast(&TpOp::EvictPrefix { key: ek });
                }
                let _ = c.broadcast(&TpOp::SavePrefix { slot_idx, key, row_start });
            }
            let _ = ctx.prefix_pool.insert_marked(
                toks.to_vec(),
                sbytes,
                (key, vl_digest, snap, dsnap),
                Vec::new(),
                parent_cand,
                vec![(toks.len(), key)],
            );
        }
    }
}

fn evict_prefix_if_pressure(ctx: &mut WorkerCtx<'_>) {
    if ctx.prefix_pool.is_empty() {
        return;
    }
    let deficit = crate::prefix_pool::uma_pressure_deficit_live();
    if deficit > 0 {
        let evicted = ctx.prefix_pool.evict_for_pressure(deficit);
        if !evicted.is_empty() {
            let _ = ctx.engine.kernels.sync();
            for e in &evicted {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    let _ = c.broadcast(&TpOp::EvictPrefix { key: e.buf.0 });
                }
            }
            drop(evicted);
            crate::uma_mem::trim(&ctx.engine.dev);
        }
    }
}

fn ensure_slot_allocated(ctx: &mut WorkerCtx<'_>, slot_idx: usize) -> Result<bool> {
    if slot_idx < ctx.slots.len() {
        return Ok(true);
    }
    let kv_bytes = Glm53SequenceState::estimate_slot_bytes(
        &ctx.engine.weights.cfg,
        &ctx.engine.weights.shard,
        ctx.max_seq_len,
        ctx.kv_mode,
        ctx.mtp_on,
    );
    let draft_bytes = ctx.drafter_bundle.as_ref().map_or(0, |(d, _, _)| {
        DrafterKvSlot::estimate_slot_bytes(&d.weights, ctx.max_seq_len, slot_idx)
    });
    let est_slot_bytes = kv_bytes.saturating_add(draft_bytes);
    evict_prefix_if_pressure(ctx);
    let avail = crate::memwatch::mem_available_bytes();
    let floor = crate::memwatch::watchdog_floor_bytes();
    let need = floor
        .saturating_add(crate::prefix_pool::UMA_PRESSURE_MARGIN_BYTES)
        .saturating_add(est_slot_bytes);
    if let Some(av) = avail {
        if av < need {
            // Try evicting prefix cache to make room for an active concurrent slot
            if !ctx.prefix_pool.is_empty() {
                let evicted = ctx.prefix_pool.evict_for_pressure(need - av);
                if !evicted.is_empty() {
                    let _ = ctx.engine.kernels.sync();
                    for e in &evicted {
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            let _ = c.broadcast(&TpOp::EvictPrefix { key: e.buf.0 });
                        }
                    }
                    drop(evicted);
                    crate::uma_mem::trim(&ctx.engine.dev);
                }
            }
            if crate::memwatch::mem_available_bytes().unwrap_or(0) < need {
                return Ok(false);
            }
        }
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::EnsureSlot { slot_idx })?;
    }
    while ctx.slots.len() <= slot_idx {
        let st = Glm53SequenceState::alloc(
            &ctx.engine.dev,
            &ctx.engine.weights.cfg,
            &ctx.engine.weights.shard,
            ctx.max_seq_len,
            ctx.kv_mode,
            ctx.mtp_on,
        )?;
        let (trunk_b, idx_b, draft_b) = st.kv_allocated_bytes();
        crate::metrics::kv_pool_add_bytes(0, trunk_b);
        crate::metrics::kv_pool_add_bytes(1, idx_b);
        crate::metrics::kv_pool_add_bytes(2, draft_b);
        ctx.slots.push(st);
    }
    if let Some((d, _, dslots)) = ctx.drafter_bundle.as_mut() {
        while dslots.len() <= slot_idx {
            let si = dslots.len();
            dslots.push(DrafterKvSlot::alloc_with_hidraft_slot(&ctx.engine.dev, &d.weights, ctx.max_seq_len, si)?);
        }
    }
    Ok(true)
}

fn admit_job(ctx: &mut WorkerCtx<'_>, slot_idx: usize, job: Job) -> Result<ActiveReq> {
    let vis_emb = if !job.images.is_empty() {
        if ctx.vision_tower.is_none() {
            let vcfg = ctx
                .engine
                .weights
                .cfg
                .vision
                .as_ref()
                .context("vision requested on non-VL GLM-5.3 pack")?;
            *ctx.vision_tower = Some(Glm53VisionTower::load_from_dir(
                &ctx.engine.dev,
                ctx.model_dir,
                vcfg,
            )?);
        }
        Some(ctx.vision_tower.as_ref().unwrap().encode_images(&job.images)?)
    } else {
        None
    };

    let rng = SplitMixRng::new(job.seed);
    // OpenAI `frequency_penalty` / `presence_penalty` count generated output tokens only (matching
    // `crate::sampler::build_sparse_penalties` and avoiding hashing 256K prompt tokens per request).
    let token_counts: HashMap<u32, usize> = HashMap::new();
    let tb = job.think_budget.map(|b| {
        crate::metrics::think_budget_applied();
        let markers = crate::think_budget::Markers::new(
            vec![GLM53_THINK_START_ID],
            vec![GLM53_THINK_END_ID],
            vec![GLM53_THINK_END_ID],
        )
        .with_cognitive_tokens(|s| ctx.tok.encode(s, false).ok());
        crate::think_budget::ThinkBudget::new(b, markers, &job.prompt_ids)
    });
    let schema_tr = job.schema.clone().map(crate::json_schema::SchemaTracker::new);
    let loop_det = job
        .loop_detect
        .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let reprobe = crate::mtp_reprobe::ReProbe::new(ctx.reprobe_cfg);
    if let Some(rec) = ctx.copy_rec.as_mut() {
        rec.add_prompt(&job.prompt_ids);
    }
    let full_ctx = job.prompt_ids.clone();
    let (copy_span, pending_copy) = if ctx.copy_on {
        let cfg = CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N)
            .with_start_w(6)
            .with_yield_gate(15)
            .with_yield_ratio(280);
        CopySpan::start_admit(&job.prompt_ids, cfg)
    } else {
        (None, None)
    };
    let world_f = ctx.engine.weights.shard.world as f32;
    Ok(ActiveReq {
        slot_idx,
        job,
        vis_emb,
        phase: ReqPhase::Prefill,
        prefill_started: false,
        p0: 0,
        cur_prefill: 0,
        bulk_end: 0,
        split_last_tok: false,
        rng,
        token_counts,
        tb,
        schema_tr,
        loop_det,
        reprobe,
        copy_span,
        pending_copy,
        full_ctx,
        prev_raw_tokens: Vec::new(),
        cur_tok: 0,
        generated: 0,
        ema_draft_cal: 0.72,
        ema_draft_cal_j: [0.72; 16],
        ema_round_tok: 3.5,
        ema_round_ms: 45.0 / world_f,
        switcher: NeuralDrafterSwitcher::new(),
        state_synced_for_prefix: true,
    })
}

fn finalize_req(ctx: &mut WorkerCtx<'_>, req: ActiveReq, end: Option<EndReason>) {
    if let Some(reason) = end {
        let _ = req.job.tx.send(WorkerEvent::Done(reason));
    }
    let prompt_len = req.job.prompt_ids.len();
    let seq_len = ctx.slots[req.slot_idx].seq_len;
    if ctx.prefix_on
        && req.generated >= 8
        && req.state_synced_for_prefix
        && seq_len > prompt_len
        && seq_len + 1 == req.full_ctx.len()
    {
        save_prefix_checkpoint(ctx, req.slot_idx, &req.full_ctx[..seq_len], req.job.vl_digest);
    }
    if let Some(rec) = ctx.copy_rec.as_mut() {
        if req.full_ctx.len() > prompt_len {
            rec.add_reply(&req.job.prompt_ids, &req.full_ctx[prompt_len..]);
        }
    }
}

fn glm53_pick_vmm_victims(
    pool: &crate::kv_vmm::planes::PlanePool,
    slot_busy: &[bool],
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
    let mut cands: Vec<(u64, usize)> = (0..slot_busy.len())
        .filter(|&s| {
            !slot_busy[s]
                && s != exclude_a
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

/// Advance one Sarathi prefill chunk for `req`. Returns `Ok(Some(EndReason))` if the request finished on
/// its first sampled token, or `Ok(None)` if it remains active (either still in `Prefill` or promoted to `Decode`).
#[allow(clippy::too_many_arguments)]
fn step_prefill(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    has_active_decoders: bool,
    slot_busy: &[bool],
    slot_toks: &mut [(Vec<u32>, u64)],
    slot_last_used: &[u64],
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let prompt_len = req.job.prompt_ids.len();

    // Lazy start: reset slot & probe prefix_pool / VMM active-lane fork RIGHT before running the
    // first prefill chunk so concurrent shared-prompt bursts inherit slot 0's freshly saved prefix!
    if !req.prefill_started {
        req.prefill_started = true;
        let vmm_lazy = ctx.vmm_pool.is_some_and(|p| p.is_lazy());
        let want_rows = (prompt_len + 32).min(ctx.max_seq_len);
        let n_kda = ctx.slots[slot_idx].n_kda;

        let mut p0 = 0usize;
        let mut forked_via_vmm = false;

        let pool_match = if ctx.prefix_on && prompt_len >= 64 {
            let max_match = prompt_len - 1;
            ctx.prefix_pool
                .lookup_matching(&req.job.prompt_ids, max_match, |&(_, dig, _, _)| {
                    dig == req.job.vl_digest
                })
        } else {
            None
        };

        if vmm_lazy {
            let pool = ctx.vmm_pool.unwrap();
            let st = ctx.engine.kernels.stream;
            // Candidate active-lane (or warm-idle) zero-copy `/btw` fork source:
            //   - Hybrid KDA+MLA (`n_kda > 0`): requires matching `pool_match` KDA checkpoint + a
            //     resident slot `src != slot_idx` whose committed MLA prefix covers `0..plen`.
            //   - Pure MLA (`n_kda == 0`): any resident slot `src != slot_idx` with LCP >= 64!
            let fork_cand: Option<(usize, usize, Option<(usize, u64)>)> = if n_kda > 0 {
                if let Some((pidx, plen)) = pool_match {
                    let key = ctx.prefix_pool.get(pidx).unwrap().buf.0;
                    let src_opt = (0..slot_toks.len()).find(|&s| {
                        s != slot_idx
                            && slot_toks[s].1 == req.job.vl_digest
                            && slot_toks[s].0.len() >= plen
                            && slot_toks[s].0[..plen] == req.job.prompt_ids[..plen]
                    });
                    src_opt.map(|s| (s, plen, Some((pidx, key))))
                } else {
                    None
                }
            } else if ctx.prefix_on && prompt_len >= 65 {
                let pool_best = pool_match.map_or(0, |(_, l)| l);
                let max_usable = prompt_len - 1;
                let mut best: Option<(usize, usize)> = None;
                for s in 0..slot_toks.len() {
                    if s == slot_idx || slot_toks[s].1 != req.job.vl_digest {
                        continue;
                    }
                    let lcp = slot_toks[s]
                        .0
                        .iter()
                        .zip(&req.job.prompt_ids)
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(max_usable);
                    if lcp >= 64 && lcp >= pool_best && best.map_or(true, |b| lcp > b.1) {
                        best = Some((s, lcp));
                    }
                }
                best.map(|(s, lcp)| (s, lcp, None))
            } else {
                None
            };

            if let Some((src, reuse, kda_ref)) = fork_cand {
                let need = pool.fork_pages_needed(src, slot_idx, reuse, want_rows)?;
                if let Some(victims) =
                    glm53_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, Some(src), need)?
                {
                    for &v in &victims {
                        slot_toks[v].0.clear();
                    }
                    let kda_snap_key = kda_ref.map(|(_, k)| k);
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::VmmFork {
                            src,
                            dst: slot_idx,
                            reuse,
                            want: want_rows,
                            victims: victims.clone(),
                            kda_snap_key,
                        })?;
                    }
                    for &v in &victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let plan = pool.alias_fork(src, slot_idx, reuse, st)?;
                    if let Err(e) = pool.ensure(slot_idx, want_rows) {
                        pool.alias_rollback(slot_idx, &plan, st);
                        return Err(e);
                    }
                    pool.copy_fork_tail(&plan, st)?;
                    pool.note_fork();
                    if let Some((pidx, _)) = kda_ref {
                        ctx.prefix_pool.touch(pidx);
                        let (_, _, snap, dsnap) = &ctx.prefix_pool.get(pidx).unwrap().buf;
                        ctx.slots[slot_idx].restore_kda_only(&ctx.engine.dev, ctx.engine.kernels, snap)?;
                        if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                            if let Some(ds) = dsnap {
                                dslots[slot_idx].restore_snapshot(&ctx.engine.dev, ctx.engine.kernels, ds)?;
                            } else {
                                dslots[slot_idx].ctx_len = reuse;
                            }
                        }
                    } else {
                        ctx.slots[slot_idx].seq_len = reuse;
                        ctx.slots[slot_idx].mtp_seq_len = 0;
                        ctx.slots[slot_idx].kda_j_len = 0;
                        if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                            dslots[slot_idx].ctx_len = reuse;
                        }
                    }
                    crate::drprintln!(
                        "[kv-vmm] active-lane fork (glm53): slot {src} -> {slot_idx}, reuse {reuse} of {prompt_len} tokens, \
                         {} pages aliased, {:.1} MiB tail copied",
                        plan.shared_pages(),
                        plan.copy_bytes() as f64 / (1024.0 * 1024.0)
                    );
                    p0 = reuse;
                    metrics::add(&metrics::PREFIX_HITS, 1);
                    forked_via_vmm = true;
                }
            }

            if !forked_via_vmm {
                let need = pool.net_pages_needed(slot_idx, want_rows, 0)?;
                let victims = glm53_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, None, need)?
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "kv-vmm: pool exhausted for glm53 prompt of {prompt_len} tokens (need {need} pages, {} free) — raise --kv-pool-gb",
                            pool.free_pages()
                        )
                    })?;
                for &v in &victims {
                    slot_toks[v].0.clear();
                }
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::VmmPrepare {
                        slot_idx,
                        keep: 0,
                        want: want_rows,
                        victims: victims.clone(),
                    })?;
                }
                for &v in &victims {
                    pool.truncate(v, 0, st)?;
                    crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                pool.privatize_past(slot_idx, 0, st)?;
                pool.ensure(slot_idx, want_rows)?;
            }
        }

        if !forked_via_vmm {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Reset { slot_idx })?;
            }
            ctx.slots[slot_idx].reset(ctx.engine.kernels, &ctx.engine.weights.shard)?;
            if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                dslots[slot_idx].reset();
            }
            if let Some((idx, plen)) = pool_match {
                ctx.prefix_pool.touch(idx);
                let mut raw_parts = ctx
                    .prefix_pool
                    .row_parts(idx, plen)
                    .unwrap_or_else(|| vec![(idx, 0, plen)]);
                raw_parts.reverse();
                let tp_parts: Vec<(u64, usize, usize)> = raw_parts
                    .iter()
                    .map(|&(pi, lo, hi)| (ctx.prefix_pool.get(pi).unwrap().buf.0, lo, hi))
                    .collect();
                let key = ctx.prefix_pool.get(idx).unwrap().buf.0;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::RestorePrefix {
                        slot_idx,
                        key,
                        parts: tp_parts,
                    })?;
                }
                for &(pi, lo, hi) in &raw_parts {
                    let (_, _, psnap, _) = &ctx.prefix_pool.get(pi).unwrap().buf;
                    ctx.slots[slot_idx].restore_mla_rows(&ctx.engine.dev, ctx.engine.kernels, psnap, lo, hi)?;
                }
                let (_, _, snap, dsnap) = &ctx.prefix_pool.get(idx).unwrap().buf;
                ctx.slots[slot_idx].restore_kda_only(&ctx.engine.dev, ctx.engine.kernels, snap)?;
                if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                    if let Some(ds) = dsnap {
                        dslots[slot_idx].restore_snapshot(&ctx.engine.dev, ctx.engine.kernels, ds)?;
                    } else {
                        dslots[slot_idx].ctx_len = plen;
                    }
                }
                p0 = plen;
                metrics::add(&metrics::PREFIX_HITS, 1);
            }
        }
        req.p0 = p0;
        req.cur_prefill = p0;
        crate::metrics::record_prompt_tokens_cached(p0 as u64);
        let _ = req.job.tx.send(WorkerEvent::Admitted(p0));
        req.split_last_tok = prompt_len >= 2
            && (p0 == prompt_len - 1
                || (ctx.prefix_on
                    && ctx.prefix_pool.on()
                    && prompt_len >= 64
                    && (prompt_len - 1) <= PREFIX_CACHE_MAX_TOKENS));
        req.bulk_end = if req.split_last_tok {
            prompt_len - 1
        } else {
            prompt_len
        };
    }

    let has_shared_indexer = ctx
        .engine
        .weights
        .cfg
        .attn_kinds
        .iter()
        .any(|k| matches!(k, LayerAttnKind::Mla { full_indexer: false, .. }));
    let chunk_cap = if has_shared_indexer { ATTN_SUB_M } else { MAX_M };
    let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
    let base_cap = crate::kelly_sched::prefill_chunk_size(chunk_mode, chunk_cap, chunk_cap / 2, 0)
        .min(chunk_cap)
        .max(1);
    let sarathi_cap = if has_active_decoders {
        base_cap.min(ATTN_SUB_M)
    } else {
        base_cap
    };
    let keep_start = ctx.drafter_bundle.as_ref().map_or(prompt_len, |(d, _, dslots)| {
        if dslots.get(slot_idx).map_or(false, |s| s.arch_cap > 0) {
            0
        } else {
            prompt_len.saturating_sub(d.weights.cfg.sliding_window)
        }
    });

    if req.cur_prefill < req.bulk_end {
        crate::thermal::pace();
        let cur = req.cur_prefill;
        let rem = req.bulk_end - cur;
        let step = rem.min(sarathi_cap);
        let is_last = !req.split_last_tok && (cur + step == prompt_len);
        let sub_ids = &req.job.prompt_ids[cur..cur + step];
        let sub_pm = req.job.vis_pos_map.as_ref().map(|pm| pm[cur..cur + step].to_vec());
        let want_taps = ctx.drafter_bundle.is_some() && cur + step > keep_start;

        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::PrefillChunk {
                slot_idx,
                tok_ids: sub_ids.to_vec(),
                vis_pos_map: sub_pm.clone(),
                compute_last_logits: is_last,
                want_taps,
            })?;
        }
        let taps_req = if want_taps {
            ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                layer_ids: &d.weights.cfg.tap_layer_ids,
                dst_ptr: dp(&dw.taps_bf16),
            })
        } else {
            None
        };
        ctx.engine.prefill_chunk(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            sub_ids,
            req.vis_emb.as_ref(),
            sub_pm.as_deref(),
            is_last,
            taps_req,
        )?;
        if want_taps {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                let skip_rows = keep_start.saturating_sub(cur);
                let inj_m = step - skip_rows;
                let inj_pos = cur + skip_rows;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterInject {
                        slot_idx,
                        pos_start: inj_pos,
                        tap_row_off: skip_rows,
                        m: inj_m,
                    })?;
                }
                d.inject_ctx_slice(dw, &mut dslots[slot_idx], &ctx.engine.xport, inj_pos, skip_rows, inj_m)?;
            }
        }
        req.cur_prefill += step;

        // If more bulk prefill chunks remain, yield now so active decode slots get a Sarathi decode turn!
        if req.cur_prefill < req.bulk_end {
            // Ensure stream sync before an interleaved decode slot mutates MappedBufs
            if has_active_decoders {
                ctx.engine.kernels.sync()?;
            }
            return Ok(None);
        }
    }

    // Save `prompt_len - 1` on-device checkpoint before final 1-token step!
    if req.split_last_tok && ctx.prefix_on && req.p0 < req.bulk_end {
        save_prefix_checkpoint(
            ctx,
            slot_idx,
            &req.job.prompt_ids[..req.bulk_end],
            req.job.vl_digest,
        );
    }

    if req.split_last_tok {
        crate::thermal::pace();
        let last_idx = prompt_len - 1;
        let last_tok = req.job.prompt_ids[last_idx];
        let want_taps = ctx.drafter_bundle.is_some();
        if req.vis_emb.is_none() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DecodeOrVerify {
                    slot_idx,
                    tok_ids: vec![last_tok],
                    record_snap: false,
                    use_graph: ctx.graphs_on,
                    want_taps,
                    prev_raw_tokens: Vec::new(),
                })?;
            }
            let taps_req = if want_taps {
                ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                    layer_ids: &d.weights.cfg.tap_layer_ids,
                    dst_ptr: dp(&dw.taps_bf16),
                })
            } else {
                None
            };
            // Sync before writing `MappedBuf` if a previous bulk prefill chunk ran async
            if req.p0 < req.bulk_end {
                ctx.engine.kernels.sync()?;
            }
            let replayed = ctx.engine.forward_decode_or_verify(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                &[last_tok],
                false,
                ctx.graphs_on,
                taps_req,
            )?;
            if replayed {
                metrics::add(&metrics::GRAPH_REPLAYS, 1);
            }
        } else {
            let sub_pm = req.job.vis_pos_map.as_ref().map(|pm| vec![pm[last_idx]]);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PrefillChunk {
                    slot_idx,
                    tok_ids: vec![last_tok],
                    vis_pos_map: sub_pm.clone(),
                    compute_last_logits: true,
                    want_taps,
                })?;
            }
            let taps_req = if want_taps {
                ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                    layer_ids: &d.weights.cfg.tap_layer_ids,
                    dst_ptr: dp(&dw.taps_bf16),
                })
            } else {
                None
            };
            ctx.engine.prefill_chunk(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                &[last_tok],
                req.vis_emb.as_ref(),
                sub_pm.as_deref(),
                true,
                taps_req,
            )?;
        }
        if want_taps {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterInject {
                        slot_idx,
                        pos_start: last_idx,
                        tap_row_off: 0,
                        m: 1,
                    })?;
                }
                if last_idx + 1 > dslots[slot_idx].hd_committed_pos {
                    d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &[0], last_idx + 1)?;
                }
                d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, last_idx, 1)?;
            }
        }
    }

    // Sample & emit first token BEFORE optional prefix save / MTP warmup (`ST-SERV-018`)!
    if let Some(st) = req.schema_tr.as_ref() {
        let masks = vec![st.allowed_bitset().map(|a| (*a).clone())];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::SchemaMask {
                is_mtp: false,
                rows: 1,
                row_masks: masks.clone(),
            })?;
        }
        ctx.engine
            .apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_local), 1, &masks)?;
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::GatherTopk {
            is_mtp: false,
            rows: 1,
        })?;
    }
    let mut rows0 = ctx
        .engine
        .gather_topk64_rows(ctx.sc, dp(&ctx.sc.logits_local), 1)?;
    let pre_pen0 = if req.job.logprobs.is_some() { rows0[0].clone() } else { Vec::new() };
    Glm53Engine::apply_penalties_sparse(&mut rows0[0], Some(&req.token_counts), &[], &req.job.sample);
    let dist0 = build_target_dist(&rows0[0], &req.job.sample);
    let raw_first = sample_from_dist(&dist0, req.rng.next_f32());
    req.prev_raw_tokens = vec![raw_first];
    req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_first);
    let first_lp = if let Some(top_n) = req.job.logprobs {
        let probe = vec![req.cur_tok as i32];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                is_mtp: false,
                rows: 1,
                probe_ids: probe.clone(),
            })?;
        }
        let st = ctx
            .engine
            .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), 1, &probe)?;
        Some(Glm53Engine::build_exact_logprob(
            st[0].0,
            st[0].1,
            &pre_pen0,
            &rows0[0],
            Some(&req.token_counts),
            &req.job.sample,
            req.cur_tok,
            top_n as usize,
        ))
    } else {
        None
    };
    if let Some(bg) = req.pending_copy.take() {
        req.copy_span = Some(bg.join());
    }
    if let Some(cs) = req.copy_span.as_mut() {
        cs.commit_follow(&[req.cur_tok]);
    }
    let first_end = req.emit_tok_lp(req.cur_tok, first_lp);

    if ctx.prefix_on && !req.split_last_tok && req.p0 < prompt_len {
        save_prefix_checkpoint(ctx, slot_idx, &req.job.prompt_ids, req.job.vl_digest);
    }
    if let Some(end) = first_end {
        return Ok(Some(end));
    }

    if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
        let prev_h_ptr = dp(&ctx.sc.h_prev);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::MtpForward {
                slot_idx,
                pos_start: prompt_len - 1,
                next_tokens: vec![req.cur_tok],
                reuse_last_dsa_sel: false,
            })?;
        }
        let _ = ctx.engine.forward_mtp(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            prompt_len - 1,
            &[req.cur_tok],
            prev_h_ptr,
            false,
        );
    }

    req.phase = ReqPhase::Decode;
    Ok(None)
}

/// Build a lossless speculative draft plan for `req` (capped at `k_budget`, with `allow_neural` enabling
/// GPU drafters DFlash2/DSpark/MTP when `B <= 4` and CPU-only drafters when `B >= 5`).
fn build_draft_plan(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    k_budget: usize,
    allow_neural: bool,
    allow_mtp: bool,
    allow_tree: bool,
) -> Result<DraftPlan> {
    let mut plan = DraftPlan::empty();
    let slot_idx = req.slot_idx;
    let state = &ctx.slots[slot_idx];
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    let max_draft_room = crate::think_budget::clamp_drafts(
        rem_new
            .saturating_sub(1)
            .min(k_budget)
            .min(state.max_seq_len.saturating_sub(state.seq_len + 1)),
        req.tb.as_ref(),
    );
    let can_spec = max_draft_room >= 1
        && req.job.logprobs.is_none()
        && req.schema_tr.as_ref().map_or(true, |st| !st.is_armed())
        && req.reprobe.phase != crate::mtp_reprobe::Phase::Off;
    if !can_spec {
        return Ok(plan);
    }

    let vocab_sz = ctx.engine.weights.cfg.vocab_size;

    // Priority 1: Live Copy-Span cursor OR yield-gated verbatim match
    if let Some(cs) = req.copy_span.as_mut() {
        let cap_w = if ctx.copy_prefill_on {
            crate::copy_prefill::offered_len(
                1,
                ctx.copy_prefill_max_rows,
                k_budget,
                cs.cursor_left(),
                max_draft_room,
            )
            .max(max_draft_room.min(12))
        } else {
            max_draft_room.min(12)
        };
        let prop_opt = cs
            .propose_span(cap_w.min(max_draft_room))
            .or_else(|| cs.propose_with(cap_w.min(max_draft_room), ctx.copy_rec.as_mut()));
        if let Some(p) = prop_opt {
            let valid_len = p.tokens.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
            if valid_len > 0 {
                plan.draft_toks = p.tokens[..valid_len].to_vec();
                plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                plan.copy_prop = Some(p);
                plan.used_copy_span = true;
            }
        }
    }

    // Priority 2: Periodic Constant-Stride ASCII Integer Drafter
    if plan.draft_toks.is_empty() && ctx.copy_on {
        if let Some(int_drafts) =
            propose_periodic_int_draft(&req.full_ctx, ctx.int_tbl, ctx.tok, vocab_sz, max_draft_room)
        {
            plan.draft_toks = int_drafts;
            plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            plan.used_copy_span = true;
        }
    }

    if allow_neural {
        let ext_ready = ctx
            .drafter_bundle
            .as_ref()
            .map_or(false, |(_, _, dslots)| dslots[slot_idx].ctx_len == ctx.slots[slot_idx].seq_len);
        let mtp_ready = allow_mtp
            && ctx.mtp_on
            && ctx.engine.weights.mtp.is_some()
            && ctx.slots[slot_idx].mtp_seq_len == ctx.slots[slot_idx].seq_len;
        let try_mtp_first = req.switcher.choose_mtp(ext_ready && mtp_ready);

        // Priority 3: External DFlash2 / DSpark drafter (`T == 0` AND `T > 0`!) + Milestone 1 `LiteTree` M<=8
        if plan.draft_toks.is_empty() && ext_ready && !try_mtp_first {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                let lt_mode = if allow_tree { ctx.litetree_mode } else { LiteTreeMode::Off };
                let tree_budget = if allow_tree && lt_mode != LiteTreeMode::Off {
                    (max_draft_room + 1).min(LITETREE_DEFAULT_BUDGET)
                } else {
                    0
                };
                let capture_log = allow_tree && ctx.litetree_logger.is_some();
                let need_top20 = (d.litetree.is_some() && lt_mode != LiteTreeMode::Off && tree_budget >= 3)
                    || capture_log;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterPropose {
                        slot_idx,
                        anchor_token: req.cur_tok,
                        need_top20,
                    })?;
                }
                let dcfg = DrafterSampleCfg {
                    temperature: req.job.sample.temperature,
                    top_p: req.job.sample.top_p,
                    top_k: req.job.sample.top_k,
                    min_p: req.job.sample.min_p,
                    repetition_penalty: req.job.sample.repetition_penalty,
                    frequency_penalty: req.job.sample.frequency_penalty,
                    presence_penalty: req.job.sample.presence_penalty,
                    conf_threshold: 0.35,
                };
                let n_u = d.cfg().num_draft_tokens();
                let u_vec: Vec<f32> = (0..n_u).map(|_| req.rng.next_f32()).collect();
                let prop = d.propose_ex(
                    dw,
                    &dslots[slot_idx],
                    &ctx.engine.weights,
                    &ctx.engine.xport,
                    req.cur_tok,
                    &dcfg,
                    Some(&req.token_counts),
                    &u_vec,
                    lt_mode,
                    ctx.slots[slot_idx].seq_len as u64,
                    req.job.seed,
                    tree_budget,
                    capture_log,
                )?;
                plan.litetree_capture = prop.litetree_capture;
                if let Some(mut tb) = prop.tree_build {
                    let raw_m = tb.tree.len();
                    if raw_m >= 3 && tb.tree.tokens.iter().all(|&t| (t as usize) < vocab_sz) && tb.tree.validate() {
                        // Dynamically select roofline-optimal tree budget `m_tree ∈ {4, 5, 6, 8}` (matching the 4
                        // CUDA graph sizes used by adaptive linear!) and compare apples-to-apples against the best
                        // adaptive linear chain across `m_chain ∈ {4, 5, 6, 8}`: high-entropy steps shrink to fast
                        // M=4/5 branching trees (saving 1.6-2.8 ms MoE bandwidth) while medium-entropy steps keep M=8!
                        let world = ctx.engine.weights.shard.world;
                        let n_exp = ctx.engine.weights.cfg.n_routed_experts;
                        let topk_e = ctx.engine.weights.cfg.num_experts_per_tok;
                        let mut best_tree_m = raw_m;
                        let mut best_tree_tps = -1.0f32;
                        let mut best_chain_tps = -1.0f32;
                        for &m_cand in &[4usize, 5, 6, 8] {
                            let m_use = m_cand.min(raw_m);
                            let cost = glm53_verify_cost_gb(world, ctx.dense_dtype, n_exp, topk_e, m_use);
                            let t_tps = tb.tree_cum_al[m_use - 1] / cost;
                            if t_tps > best_tree_tps {
                                best_tree_tps = t_tps;
                                best_tree_m = m_use;
                            }
                            let c_tps = tb.chain_cum_al[m_use - 1] / cost;
                            if c_tps > best_chain_tps {
                                best_chain_tps = c_tps;
                            }
                        }
                        if lt_mode == LiteTreeMode::Auto && best_tree_m < raw_m {
                            tb.tree.truncate(best_tree_m);
                        }
                        let use_tree = tb.tree.has_branch()
                            && (lt_mode == LiteTreeMode::On
                                || best_tree_tps > best_chain_tps * (1.0 + tb.branch_min_gain));
                        if use_tree {
                            plan.tree = Some(tb.tree);
                        }
                    }
                }
                if plan.tree.is_none() {
                    let lambda = req.ema_round_tok / req.ema_round_ms.max(1.0);
                    let u_mod = req.rng.next_f32();
                    let (take, q_probs) = choose_adaptive_draft_k(
                        ctx.engine.weights.shard.world,
                        ctx.dense_dtype,
                        ctx.engine.weights.cfg.n_routed_experts,
                        ctx.engine.weights.cfg.num_experts_per_tok,
                        &prop.tokens,
                        &prop.q_dists,
                        max_draft_room,
                        req.ema_draft_cal,
                        &req.ema_draft_cal_j,
                        lambda,
                        u_mod,
                    );
                    let valid_take = prop.tokens[..take]
                        .iter()
                        .take_while(|&&t| (t as usize) < vocab_sz)
                        .count();
                    plan.draft_toks = prop.tokens[..valid_take].to_vec();
                    plan.draft_qdists = prop.q_dists[..valid_take].to_vec();
                    plan.draft_q_sel_probs = q_probs[..valid_take].to_vec();
                    if ctx.suffix_on && valid_take == take && plan.draft_toks.len() < max_draft_room {
                        let ext = crate::suffix_draft::extend_greedy_draft(
                            &req.full_ctx,
                            &plan.draft_toks,
                            (max_draft_room - plan.draft_toks.len()).min(8),
                            ctx.copy_rec.as_ref(),
                        );
                        for et in ext {
                            if (et as usize) >= vocab_sz {
                                break;
                            }
                            plan.draft_toks.push(et);
                            plan.draft_qdists.push(vec![(et, 1.0)]);
                        }
                    }
                }
            }
        }

        // Priority 4: Bundled NextN MTP (solo path)
        if plan.draft_toks.is_empty() && plan.tree.is_none() && mtp_ready {
            plan.used_mtp_round = true;
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::GatherTopk {
                    is_mtp: true,
                    rows: 1,
                })?;
            }
            let mut m_rows = ctx
                .engine
                .gather_topk64_rows(ctx.sc, dp(&ctx.sc.mtp_logits_local), 1)?;
            Glm53Engine::apply_penalties_sparse(&mut m_rows[0], Some(&req.token_counts), &[], &req.job.sample);
            let q0 = build_target_dist(&m_rows[0], &req.job.sample);
            let d0 = sample_from_dist(&q0, req.rng.next_f32());
            if (d0 as usize) < vocab_sz {
                plan.draft_toks.push(d0);
                plan.draft_qdists.push(q0);
            }
            for step in 1..ctx.mtp_depth.min(max_draft_room) {
                if plan.draft_toks.is_empty() {
                    break;
                }
                let pos_s = ctx.slots[slot_idx].seq_len + step - 1;
                let prev_d = *plan.draft_toks.last().unwrap();
                let prev_h = dp(&ctx.sc.h_prev);
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::MtpForward {
                        slot_idx,
                        pos_start: pos_s,
                        next_tokens: vec![prev_d],
                        reuse_last_dsa_sel: false,
                    })?;
                    c.broadcast(&TpOp::GatherTopk {
                        is_mtp: true,
                        rows: 1,
                    })?;
                }
                ctx.engine
                    .forward_mtp(&mut ctx.slots[slot_idx], ctx.sc, pos_s, &[prev_d], prev_h, false)?;
                let mut mr = ctx
                    .engine
                    .gather_topk64_rows(ctx.sc, dp(&ctx.sc.mtp_logits_local), 1)?;
                Glm53Engine::apply_penalties_sparse(
                    &mut mr[0],
                    Some(&req.token_counts),
                    &plan.draft_toks,
                    &req.job.sample,
                );
                let qs = build_target_dist(&mr[0], &req.job.sample);
                let ds = sample_from_dist(&qs, req.rng.next_f32());
                if (ds as usize) >= vocab_sz {
                    break;
                }
                plan.draft_toks.push(ds);
                plan.draft_qdists.push(qs);
            }
            if ctx.suffix_on && plan.draft_toks.len() < max_draft_room {
                let ext = crate::suffix_draft::extend_greedy_draft(
                    &req.full_ctx,
                    &plan.draft_toks,
                    max_draft_room - plan.draft_toks.len(),
                    ctx.copy_rec.as_ref(),
                );
                for et in ext {
                    if (et as usize) >= vocab_sz {
                        break;
                    }
                    plan.draft_toks.push(et);
                    plan.draft_qdists.push(vec![(et, 1.0)]);
                }
            }
        }
    }

    // Priority 5: Zero-cost standalone `suffix_draft` fallback
    if plan.draft_toks.is_empty() && plan.tree.is_none() && ctx.suffix_on {
        let s_drafts = crate::suffix_draft::propose_from_ctx(
            &req.full_ctx,
            max_draft_room.min(6),
            ctx.copy_rec.as_ref(),
        );
        let valid_len = s_drafts.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
        if valid_len > 0 {
            plan.draft_toks = s_drafts[..valid_len].to_vec();
            plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            plan.used_copy_span = true;
        }
    }

    Ok(plan)
}

/// Exact Wave 7A CUDA-graphed `C == 1` single-slot decode / speculative verify step (0 overhead!).
fn step_decode_single(ctx: &mut WorkerCtx<'_>, req: &mut ActiveReq) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq_len {
        return Ok(Some(EndReason::Length));
    }

    let plan = build_draft_plan(ctx, req, MAX_VERIFY_GLM53 - 1, true, true, true)?;
    let verify_start = ctx.slots[slot_idx].seq_len;
    let want_taps = ctx.drafter_bundle.is_some();

    // Milestone 1: Branching `LiteTree` (`M <= 8`) CUDA-graphed `Tree-KDA` / `Tree-DSA` verify path!
    if let Some(tree) = plan.tree.as_ref() {
        let verify_m = tree.len();
        let k_drafts = verify_m.saturating_sub(1);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::TreeVerify {
                slot_idx,
                tokens: tree.tokens.clone(),
                parents: tree.parents.clone(),
                depths: tree.depths.clone(),
                anc_masks: tree.anc_masks.clone(),
                use_graph: ctx.graphs_on,
                want_taps,
                prev_raw_tokens: req.prev_raw_tokens.clone(),
            })?;
        }
        let taps_req = if want_taps {
            ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                layer_ids: &d.weights.cfg.tap_layer_ids,
                dst_ptr: dp(&dw.taps_bf16),
            })
        } else {
            None
        };
        let t_step = std::time::Instant::now();
        let replayed = ctx.engine.forward_tree_verify(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            tree,
            ctx.graphs_on,
            taps_req,
        )?;
        if replayed {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::GatherTopk {
                is_mtp: false,
                rows: verify_m,
            })?;
        }
        let target_rows = ctx
            .engine
            .gather_topk64_rows(ctx.sc, dp(&ctx.sc.logits_local), verify_m)?;
        if let (Some(lg), Some(cap)) = (ctx.litetree_logger.as_mut(), plan.litetree_capture.as_ref()) {
            let _ = lg.log_step(
                cap,
                verify_start as u64,
                req.job.sample.temperature,
                req.job.sample.top_p,
                &tree.tokens,
                &tree.parents,
                &target_rows,
            );
        }
        let outcome = verify_tree_gumbel_match_rows(
            target_rows,
            tree,
            &req.job.sample,
            Some(&req.token_counts),
            None,
            verify_start as u64,
            req.job.seed,
        );
        let acc = outcome.accepted_drafts;
        let kept = outcome.accepted_path.len();

        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
        metrics::add(&metrics::LITETREE_ROUNDS, 1);
        metrics::add(&metrics::LITETREE_NODES, k_drafts as u64);
        metrics::add(&metrics::LITETREE_ACCEPTED, acc as u64);
        let round_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 500.0);
        req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
        req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * round_ms;

        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::CommitTreePath {
                slot_idx,
                verify_start,
                accepted_path: outcome.accepted_path.clone(),
                compact_taps: want_taps,
            })?;
        }
        let taps_compact = ctx.drafter_bundle.as_ref().map(|(d, dw, _)| {
            (
                dp(&dw.taps_bf16),
                d.weights.cfg.tap_layer_ids.len() * d.weights.cfg.hidden_size,
            )
        });
        ctx.engine.commit_tree_path(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            verify_start,
            &outcome.accepted_path,
            taps_compact,
        )?;

        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            d.commit_hidraft_page_scores(
                dw,
                &mut dslots[slot_idx],
                ctx.sc,
                &outcome.accepted_path,
                verify_start + outcome.accepted_path.len(),
            )?;
            let inj_m = kept.min(DRAFTER_MAX_INJECT);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DrafterInject {
                    slot_idx,
                    pos_start: verify_start,
                    tap_row_off: 0,
                    m: inj_m,
                })?;
            }
            d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, inj_m)?;
        }

        req.prev_raw_tokens = outcome.emitted.clone();
        let mut finished = None;
        let mut committed_tokens = Vec::with_capacity(outcome.emitted.len());
        for (ei, raw_t) in outcome.emitted.into_iter().enumerate() {
            let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
            if ei < acc && tok_out != raw_t {
                req.state_synced_for_prefix = false;
            }
            committed_tokens.push(tok_out);
            req.cur_tok = tok_out;
            if let Some(end) = req.emit_tok(tok_out) {
                if ei + 1 < kept {
                    req.state_synced_for_prefix = false;
                }
                finished = Some(end);
                break;
            }
        }
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&committed_tokens);
            cs.note_neural_round(committed_tokens.len());
        }
        if let Some(end) = finished {
            return Ok(Some(end));
        }
        if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
            let prev_h = dp(&ctx.sc.h_prev);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MtpForward {
                    slot_idx,
                    pos_start: verify_start,
                    next_tokens: committed_tokens.clone(),
                    reuse_last_dsa_sel: false,
                })?;
            }
            ctx.engine.forward_mtp(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                verify_start,
                &committed_tokens,
                prev_h,
                false,
            )?;
        }
        return Ok(None);
    }

    let k_drafts = plan.draft_toks.len();
    let verify_m = 1 + k_drafts;
    let mut verify_in = Vec::with_capacity(verify_m);
    verify_in.push(req.cur_tok);
    verify_in.extend_from_slice(&plan.draft_toks);
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::DecodeOrVerify {
            slot_idx,
            tok_ids: verify_in.clone(),
            record_snap: k_drafts > 0,
            use_graph: ctx.graphs_on,
            want_taps,
            prev_raw_tokens: req.prev_raw_tokens.clone(),
        })?;
    }
    let taps_req = if want_taps {
        ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
            layer_ids: &d.weights.cfg.tap_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
        })
    } else {
        None
    };
    let t_step = std::time::Instant::now();
    let replayed = ctx.engine.forward_decode_or_verify(
        &mut ctx.slots[slot_idx],
        ctx.sc,
        &verify_in,
        k_drafts > 0,
        ctx.graphs_on,
        taps_req,
    )?;
    if replayed {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    if verify_m == 1 {
        if let Some(st) = req.schema_tr.as_ref() {
            let masks = vec![st.allowed_bitset().map(|a| (*a).clone())];
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::SchemaMask {
                    is_mtp: false,
                    rows: 1,
                    row_masks: masks.clone(),
                })?;
            }
            ctx.engine
                .apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_local), 1, &masks)?;
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::GatherTopk {
                is_mtp: false,
                rows: 1,
            })?;
        }
        let mut r1 = ctx
            .engine
            .gather_topk64_rows(ctx.sc, dp(&ctx.sc.logits_local), 1)?;
        let pre_pen1 = if req.job.logprobs.is_some() { r1[0].clone() } else { Vec::new() };
        Glm53Engine::apply_penalties_sparse(&mut r1[0], Some(&req.token_counts), &[], &req.job.sample);
        let dist = build_target_dist(&r1[0], &req.job.sample);
        let raw_t = sample_from_dist(&dist, req.rng.next_f32());
        req.prev_raw_tokens = vec![raw_t];
        req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        let tok_lp = if let Some(top_n) = req.job.logprobs {
            let probe = vec![req.cur_tok as i32];
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::LogSoftmaxStats {
                    is_mtp: false,
                    rows: 1,
                    probe_ids: probe.clone(),
                })?;
            }
            let st = ctx
                .engine
                .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), 1, &probe)?;
            Some(Glm53Engine::build_exact_logprob(
                st[0].0,
                st[0].1,
                &pre_pen1,
                &r1[0],
                Some(&req.token_counts),
                &req.job.sample,
                req.cur_tok,
                top_n as usize,
            ))
        } else {
            None
        };

        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DrafterInject {
                    slot_idx,
                    pos_start: verify_start,
                    tap_row_off: 0,
                    m: 1,
                })?;
            }
            if verify_start + 1 > dslots[slot_idx].hd_committed_pos {
                d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &[0], verify_start + 1)?;
            }
            d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, 1)?;
        }
        if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
            let prev_h = dp(&ctx.sc.h_prev);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MtpForward {
                    slot_idx,
                    pos_start: verify_start,
                    next_tokens: vec![req.cur_tok],
                    reuse_last_dsa_sel: true,
                })?;
            }
            ctx.engine.forward_mtp(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                verify_start,
                &[req.cur_tok],
                prev_h,
                true,
            )?;
        }
        let plain_ms = t_step.elapsed().as_secs_f64() * 1e3;
        if req.reprobe.phase == crate::mtp_reprobe::Phase::Off
            && req.reprobe.observe_plain(plain_ms, ctx.reprobe_cfg)
                == crate::mtp_reprobe::PlainVerdict::ProbeDue
        {
            req.reprobe.armed_for_probe();
        }
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&[req.cur_tok]);
        }
        return Ok(req.emit_tok_lp(req.cur_tok, tok_lp));
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::GatherTopk {
            is_mtp: false,
            rows: verify_m,
        })?;
    }
    let target_rows = ctx
        .engine
        .gather_topk64_rows(ctx.sc, dp(&ctx.sc.logits_local), verify_m)?;
    if let (Some(lg), Some(cap)) = (ctx.litetree_logger.as_mut(), plan.litetree_capture.as_ref()) {
        let lin_pars: Vec<i32> = (0..verify_m).map(|i| i as i32 - 1).collect();
        let _ = lg.log_step(
            cap,
            verify_start as u64,
            req.job.sample.temperature,
            req.job.sample.top_p,
            &verify_in,
            &lin_pars,
            &target_rows,
        );
    }
    let outcome = verify_leviathan_rows(
        target_rows,
        &plan.draft_toks,
        &plan.draft_qdists,
        &req.job.sample,
        Some(&req.token_counts),
        &mut req.rng,
    );
    let acc = outcome.accepted_drafts;
    let kept = acc + 1;

    if plan.used_copy_span {
        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
        metrics::add(&metrics::COPYSPAN_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::COPYSPAN_ACCEPTED, acc as u64);
    } else {
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
        let round_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 500.0);
        req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
        req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * round_ms;
        req.switcher.observe(plan.used_mtp_round, kept, 1.25, 1.0);
        if !plan.draft_q_sel_probs.is_empty() {
            let mut pred_acc = 0.0f32;
            let mut surv = 1.0f32;
            for &qp in &plan.draft_q_sel_probs {
                surv *= qp;
                pred_acc += surv;
            }
            let obs_ratio = ((acc as f32) / pred_acc.max(0.25)).clamp(0.25, 1.35);
            req.ema_draft_cal = 0.85 * req.ema_draft_cal + 0.15 * obs_ratio;
            let n_obs = (acc + 1).min(plan.draft_q_sel_probs.len()).min(16);
            for j in 0..n_obs {
                let hit = if j < acc { 1.0f32 } else { 0.0f32 };
                let rj = (hit / plan.draft_q_sel_probs[j].max(0.10)).clamp(0.25, 1.35);
                req.ema_draft_cal_j[j] = 0.85 * req.ema_draft_cal_j[j] + 0.15 * rj;
            }
        }
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::Rollback {
            slot_idx,
            verify_start,
            verify_m,
            accepted_drafts: acc,
        })?;
    }
    ctx.engine
        .rollback_after_verify(&mut ctx.slots[slot_idx], ctx.sc, verify_start, verify_m, acc)?;

    if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
        let lin_cols: Vec<usize> = (0..=acc).collect();
        d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &lin_cols, verify_start + acc + 1)?;
        let inj_m = kept.min(DRAFTER_MAX_INJECT);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::DrafterInject {
                slot_idx,
                pos_start: verify_start,
                tap_row_off: 0,
                m: inj_m,
            })?;
        }
        d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, inj_m)?;
    }

    req.prev_raw_tokens = outcome.emitted.clone();
    let mut finished = None;
    let mut committed_tokens = Vec::with_capacity(outcome.emitted.len());
    for (ei, raw_t) in outcome.emitted.into_iter().enumerate() {
        let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        if ei < acc && tok_out != raw_t {
            req.state_synced_for_prefix = false;
        }
        committed_tokens.push(tok_out);
        req.cur_tok = tok_out;
        if let Some(end) = req.emit_tok(tok_out) {
            if ei + 1 < kept {
                req.state_synced_for_prefix = false;
            }
            finished = Some(end);
            break;
        }
    }
    if let Some(cs) = req.copy_span.as_mut() {
        if plan.copy_prop.is_some() {
            cs.commit(plan.copy_prop.as_ref(), acc, &committed_tokens);
        } else {
            cs.commit_follow(&committed_tokens);
            if !plan.used_copy_span {
                cs.note_neural_round(committed_tokens.len());
            }
        }
    }
    if let Some(end) = finished {
        return Ok(Some(end));
    }

    if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
        let prev_h = dp(&ctx.sc.h_prev);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::MtpForward {
                slot_idx,
                pos_start: verify_start,
                next_tokens: committed_tokens.clone(),
                reuse_last_dsa_sel: kept == verify_m,
            })?;
        }
        ctx.engine.forward_mtp(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            verify_start,
            &committed_tokens,
            prev_h,
            kept == verify_m,
        )?;
    }
    Ok(None)
}

/// Wave 7B-2: Packed Multi-Slot Batch Decode + Speculative Verify (`B = 2..=8`, `sum(1 + K_s) <= 16`)!
#[inline]
pub(super) fn batch_k_cap(b_cnt: usize, batch_spec_on: bool) -> usize {
    if !batch_spec_on || b_cnt == 0 {
        0
    } else {
        match b_cnt {
            2 => 3,
            3 => 2,
            4 => 2,
            _ => (16usize / b_cnt).saturating_sub(1),
        }
    }
}

/// Returns `Vec<(active_vec_idx, EndReason)>` for every slot that reached completion in this step.
fn step_decode_batch(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    dec_indices: &[usize],
) -> Result<Vec<(usize, EndReason)>> {
    let b_cnt = dec_indices.len();
    let mut finished_out: Vec<(usize, EndReason)> = Vec::new();
    let batch_spec_on = crate::opts::lookup("glm53-batch-spec")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true);
    let neural_max_b: usize = crate::opts::lookup("glm53-batch-neural-max-b")
        .and_then(crate::opts::get)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    // MoE-aware concurrency draft budget: keeps total active rows `M_tot <= 8..10` on 288-expert MoE
    // so unique routed experts don't saturate DRAM bandwidth (`B=2: K<=3, B=3: K<=2, B>=4: CPU drafters only`)!
    let k_cap = batch_k_cap(b_cnt, batch_spec_on);
    let allow_neural = batch_spec_on && b_cnt <= neural_max_b && k_cap >= 2;
    let want_taps = ctx.drafter_bundle.is_some();

    let mut live_indices: Vec<usize> = Vec::with_capacity(b_cnt);
    let mut plans: Vec<DraftPlan> = Vec::with_capacity(b_cnt);
    let mut steps: Vec<BatchSlotStep> = Vec::with_capacity(b_cnt);
    let mut verify_starts: Vec<usize> = Vec::with_capacity(b_cnt);

    for &ai in dec_indices {
        let req = &mut active[ai];
        let slot_idx = req.slot_idx;
        let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
        if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq_len {
            finished_out.push((ai, EndReason::Length));
            continue;
        }
        let plan = build_draft_plan(ctx, req, k_cap, allow_neural, false, false)?;
        let k_drafts = plan.draft_toks.len();
        let mut v_in = Vec::with_capacity(1 + k_drafts);
        v_in.push(req.cur_tok);
        v_in.extend_from_slice(&plan.draft_toks);
        verify_starts.push(ctx.slots[slot_idx].seq_len);
        steps.push(BatchSlotStep {
            slot_idx,
            tok_ids: v_in,
            record_snap: k_drafts > 0,
        });
        plans.push(plan);
        live_indices.push(ai);
    }

    if steps.is_empty() {
        return Ok(finished_out);
    }

    let m_tot: usize = steps.iter().map(|s| s.tok_ids.len()).sum();
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::DecodeBatch {
            steps: steps.clone(),
            want_taps,
        })?;
    }
    let taps_req = if want_taps {
        ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
            layer_ids: &d.weights.cfg.tap_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
        })
    } else {
        None
    };

    let t_step = std::time::Instant::now();
    let (row_ranges, replayed) = ctx
        .engine
        .forward_decode_batch(ctx.slots, ctx.sc, &steps, taps_req)?;
    if replayed {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    // Optional JSON Schema FSM bitmasking for any slot with an armed schema tracker (`r_s == 1`)
    let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = live_indices
        .iter()
        .enumerate()
        .map(|(bi, &ai)| {
            if row_ranges[bi].1 == 1 {
                active[ai].schema_tr.as_ref()
            } else {
                None
            }
        })
        .collect();
    let sbits = crate::json_schema::collect_bitsets_parallel(&srefs);
    let mut any_schema = false;
    let mut row_masks: Vec<Option<Vec<u32>>> = vec![None; m_tot];
    for (bi, bits_opt) in sbits.into_iter().enumerate() {
        if let Some(bits) = bits_opt {
            row_masks[row_ranges[bi].0] = Some((*bits).clone());
            any_schema = true;
        }
    }
    if any_schema {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::SchemaMask {
                is_mtp: false,
                rows: m_tot,
                row_masks: row_masks.clone(),
            })?;
        }
        ctx.engine
            .apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_local), m_tot, &row_masks)?;
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::GatherTopk {
            is_mtp: false,
            rows: m_tot,
        })?;
    }
    let mut all_rows = ctx
        .engine
        .gather_topk64_rows(ctx.sc, dp(&ctx.sc.logits_local), m_tot)?;
    let step_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 1000.0);

    let mut rollback_items: Vec<BatchRollbackItem> = Vec::new();
    let mut inject_jobs: Vec<(usize, usize, usize, usize)> = Vec::new(); // (slot_idx, verify_start, row_off, kept)
    // Pre-sample any `verify_m == 1` slots that requested `logprobs` so we do ONE batched GPU stats pass across `m_tot` rows.
    let any_batch_lp = live_indices
        .iter()
        .enumerate()
        .any(|(bi, &ai)| row_ranges[bi].1 == 1 && active[ai].job.logprobs.is_some());
    let mut batch_lp_pre: Vec<Option<(u32, Vec<(f32, u32)>, Vec<(f32, u32)>, usize)>> =
        vec![None; live_indices.len()];
    let mut batch_lse_stats: Option<Vec<(f64, Option<f32>)>> = None;
    if any_batch_lp {
        let mut probe_ids = vec![-1i32; m_tot];
        for (bi, &ai) in live_indices.iter().enumerate() {
            let (row_off, verify_m) = row_ranges[bi];
            if verify_m == 1 {
                if let Some(top_n) = active[ai].job.logprobs {
                    let req = &mut active[ai];
                    let pre_pen = all_rows[row_off].clone();
                    let mut r0 = std::mem::take(&mut all_rows[row_off]);
                    Glm53Engine::apply_penalties_sparse(&mut r0, Some(&req.token_counts), &[], &req.job.sample);
                    let dist = build_target_dist(&r0, &req.job.sample);
                    let raw_t = sample_from_dist(&dist, req.rng.next_f32());
                    req.prev_raw_tokens = vec![raw_t];
                    let ft = crate::think_budget::filter_tok(&mut req.tb, raw_t);
                    probe_ids[row_off] = ft as i32;
                    batch_lp_pre[bi] = Some((ft, pre_pen, r0, top_n as usize));
                }
            }
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                is_mtp: false,
                rows: m_tot,
                probe_ids: probe_ids.clone(),
            })?;
        }
        batch_lse_stats = Some(ctx.engine.gather_log_softmax_stats(
            ctx.sc,
            dp(&ctx.sc.logits_local),
            m_tot,
            &probe_ids,
        )?);
    }

    for (bi, &ai) in live_indices.iter().enumerate() {
        let req = &mut active[ai];
        let slot_idx = req.slot_idx;
        let (row_off, verify_m) = row_ranges[bi];
        let verify_start = verify_starts[bi];
        let plan = &plans[bi];
        let k_drafts = plan.draft_toks.len();

        if verify_m == 1 {
            let tok_lp = if let Some((ft, pre_pen, r0, top_n)) = batch_lp_pre[bi].take() {
                req.cur_tok = ft;
                let (base_lse, probe_v) = batch_lse_stats.as_ref().unwrap()[row_off];
                Some(Glm53Engine::build_exact_logprob(
                    base_lse,
                    probe_v,
                    &pre_pen,
                    &r0,
                    Some(&req.token_counts),
                    &req.job.sample,
                    ft,
                    top_n,
                ))
            } else {
                let mut r0 = std::mem::take(&mut all_rows[row_off]);
                Glm53Engine::apply_penalties_sparse(&mut r0, Some(&req.token_counts), &[], &req.job.sample);
                let dist = build_target_dist(&r0, &req.job.sample);
                let raw_t = sample_from_dist(&dist, req.rng.next_f32());
                req.prev_raw_tokens = vec![raw_t];
                req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_t);
                None
            };
            if want_taps {
                inject_jobs.push((slot_idx, verify_start, row_off, 1));
            }
            if let Some(cs) = req.copy_span.as_mut() {
                cs.commit_follow(&[req.cur_tok]);
            }
            if let Some(end) = req.emit_tok_lp(req.cur_tok, tok_lp) {
                finished_out.push((ai, end));
            }
        } else {
            let mut target_rows = Vec::with_capacity(verify_m);
            for j in 0..verify_m {
                target_rows.push(std::mem::take(&mut all_rows[row_off + j]));
            }
            let outcome = verify_leviathan_rows(
                target_rows,
                &plan.draft_toks,
                &plan.draft_qdists,
                &req.job.sample,
                Some(&req.token_counts),
                &mut req.rng,
            );
            let acc = outcome.accepted_drafts;
            let kept = acc + 1;

            if plan.used_copy_span {
                metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
                metrics::add(&metrics::COPYSPAN_DRAFTED, k_drafts as u64);
                metrics::add(&metrics::COPYSPAN_ACCEPTED, acc as u64);
            } else {
                metrics::add(&metrics::SPEC_ROUNDS, 1);
                metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
                metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
                req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
                req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * (step_ms / (live_indices.len() as f32));
                if !plan.draft_q_sel_probs.is_empty() {
                    let mut pred_acc = 0.0f32;
                    let mut surv = 1.0f32;
                    for &qp in &plan.draft_q_sel_probs {
                        surv *= qp;
                        pred_acc += surv;
                    }
                    let obs_ratio = ((acc as f32) / pred_acc.max(0.25)).clamp(0.25, 1.35);
                    req.ema_draft_cal = 0.85 * req.ema_draft_cal + 0.15 * obs_ratio;
                    let n_obs = (acc + 1).min(plan.draft_q_sel_probs.len()).min(16);
                    for j in 0..n_obs {
                        let hit = if j < acc { 1.0f32 } else { 0.0f32 };
                        let rj = (hit / plan.draft_q_sel_probs[j].max(0.10)).clamp(0.25, 1.35);
                        req.ema_draft_cal_j[j] = 0.85 * req.ema_draft_cal_j[j] + 0.15 * rj;
                    }
                }
            }

            rollback_items.push(BatchRollbackItem {
                slot_idx,
                row_off,
                verify_start,
                verify_m,
                accepted_drafts: acc,
                had_snap: true,
            });
            if want_taps {
                inject_jobs.push((slot_idx, verify_start, row_off, kept.min(DRAFTER_MAX_INJECT)));
            }

            req.prev_raw_tokens = outcome.emitted.clone();
            let mut committed_tokens = Vec::with_capacity(outcome.emitted.len());
            let mut ended = None;
            for (ei, raw_t) in outcome.emitted.into_iter().enumerate() {
                let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
                if ei < acc && tok_out != raw_t {
                    req.state_synced_for_prefix = false;
                }
                committed_tokens.push(tok_out);
                req.cur_tok = tok_out;
                if let Some(end) = req.emit_tok(tok_out) {
                    if ei + 1 < kept {
                        req.state_synced_for_prefix = false;
                    }
                    ended = Some(end);
                    break;
                }
            }
            if let Some(cs) = req.copy_span.as_mut() {
                if plan.copy_prop.is_some() {
                    cs.commit(plan.copy_prop.as_ref(), acc, &committed_tokens);
                } else {
                    cs.commit_follow(&committed_tokens);
                    if !plan.used_copy_span {
                        cs.note_neural_round(committed_tokens.len());
                    }
                }
            }
            if let Some(end) = ended {
                finished_out.push((ai, end));
            }
        }
    }

    if !rollback_items.is_empty() {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::RollbackBatch {
                items: rollback_items.clone(),
            })?;
        }
        ctx.engine.rollback_batch(ctx.slots, ctx.sc, &rollback_items)?;
    }

    if !inject_jobs.is_empty() {
        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            for (slot_idx, verify_start, row_off, inj_m) in inject_jobs {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterInject {
                        slot_idx,
                        pos_start: verify_start,
                        tap_row_off: row_off,
                        m: inj_m,
                    })?;
                }
                d.inject_ctx_slice(
                    dw,
                    &mut dslots[slot_idx],
                    &ctx.engine.xport,
                    verify_start,
                    row_off,
                    inj_m,
                )?;
            }
        }
    }

    Ok(finished_out)
}

/// Fail-fast TP cluster watchdog for `glm53`: if any Velo-Fabric RDMA context has aborted OR
/// any TP worker control socket has disconnected (`Broken pipe` / `EOF`), fail every in-flight
/// & queued request immediately, mark `SERVING = 0`, and return `true` so the GPU worker exits
/// cleanly (flipping `/health` to `dead` and shutting down surviving TP peers).
fn fail_all_on_xport_abort(
    ctx: &mut WorkerCtx<'_>,
    active: &mut Vec<ActiveReq>,
    pending: &mut VecDeque<(Job, std::time::Instant)>,
    slot_busy: &mut [bool],
    slot_toks: &mut [(Vec<u32>, u64)],
) -> bool {
    let ab = ctx.engine.xport.abort_code();
    let dead_peer = ctx.tp_coord.as_mut().and_then(|c| c.check_peers_alive());
    if ab == 0 && dead_peer.is_none() {
        return false;
    }
    let msg = if ab != 0 {
        format!(
            "glm53 TP rank {}: FATAL Velo-Fabric transport abort (code {ab:#x}) — failing all requests and shutting down worker",
            ctx.engine.xport.rank
        )
    } else {
        format!(
            "glm53 TP rank {}: FATAL TP peer rank {} disconnected — failing all requests and shutting down worker",
            ctx.engine.xport.rank,
            dead_peer.unwrap_or(0)
        )
    };
    crate::boot_report::error(&msg);
    metrics::set(&metrics::SERVING, 0);
    for req in active.drain(..) {
        let sid = req.slot_idx;
        if sid < slot_busy.len() {
            slot_busy[sid] = false;
        }
        if sid < slot_toks.len() {
            slot_toks[sid].0.clear();
        }
        let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
        finalize_req(ctx, req, None);
    }
    while let Some((job, _)) = pending.pop_front() {
        let _ = job.tx.send(WorkerEvent::Error(msg.clone()));
    }
    true
}

pub(super) fn run_continuous_scheduler(ctx: &mut WorkerCtx<'_>, job_rx: &mut mpsc::UnboundedReceiver<Job>) {
    let mut pending: VecDeque<(Job, std::time::Instant)> = VecDeque::new();
    let mut active: Vec<ActiveReq> = Vec::new();
    let mut slot_busy: Vec<bool> = vec![false; ctx.max_batch];
    let mut slot_toks: Vec<(Vec<u32>, u64)> = (0..ctx.max_batch).map(|_| (Vec::new(), 0u64)).collect();
    let mut slot_last_used: Vec<u64> = vec![0u64; ctx.max_batch];
    let mut vmm_clock: u64 = 0;

    'sched: loop {
        if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
            break;
        }
        crate::metrics::kv_publish((0..ctx.max_batch).map(|s| {
            let u = if slot_busy[s] { ctx.slots.get(s).map_or(0, |st| st.seq_len) } else { 0 };
            (u, 0)
        }));
        if active.is_empty() && pending.is_empty() {
            let mut last_probe = std::time::Instant::now();
            loop {
                match job_rx.try_recv() {
                    Ok(j) => {
                        pending.push_back((j, std::time::Instant::now()));
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => break 'sched,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        if last_probe.elapsed() >= std::time::Duration::from_millis(250) {
                            last_probe = std::time::Instant::now();
                            if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                                break 'sched;
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                }
            }
        }
        while let Ok(j) = job_rx.try_recv() {
            pending.push_back((j, std::time::Instant::now()));
        }

        // Drop disconnected clients from `pending` and `active` immediately
        pending.retain(|(j, _)| !j.tx.is_closed());
        let mut dropped_i = active.len();
        while dropped_i > 0 {
            dropped_i -= 1;
            if active[dropped_i].job.tx.is_closed() {
                let req = active.remove(dropped_i);
                let sid = req.slot_idx;
                slot_busy[sid] = false;
                vmm_clock += 1;
                slot_last_used[sid] = vmm_clock;
                let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                finalize_req(ctx, req, None);
            }
        }

        crate::thermal::pace();
        evict_prefix_if_pressure(ctx);

        // 1. Kelly-Stall Admission into free slots up to `ctx.max_batch`
        while !pending.is_empty() && active.len() < ctx.max_batch {
            let pol = crate::kelly_sched::sched_policy();
            let now = std::time::Instant::now();
            let pick = crate::kelly_sched::pick_admission_idx(pending.len(), pol, now, |idx| {
                let (jb, arrived) = &pending[idx];
                (jb.prompt_ids.len() + jb.max_new_tokens, *arrived)
            })
            .unwrap_or(0);
            if pending[pick].0.tx.is_closed() {
                pending.remove(pick);
                continue;
            }
            // Pick oldest-LRU idle slot (preserving warm-idle slots that share a prefix with `pending[pick]`).
            let mut free_slot = match (0..ctx.max_batch)
                .filter(|&s| !slot_busy[s])
                .min_by_key(|&s| slot_last_used[s])
            {
                Some(s) => s,
                None => break,
            };
            match ensure_slot_allocated(ctx, free_slot) {
                Ok(true) => {}
                Ok(false) => {
                    // UMA headroom too tight to grow another new slot: fall back to the oldest
                    // already-allocated idle slot instead of starving pending requests in a spin loop!
                    match (0..ctx.slots.len())
                        .filter(|&s| !slot_busy[s])
                        .min_by_key(|&s| slot_last_used[s])
                    {
                        Some(reuse_slot) => free_slot = reuse_slot,
                        None => break,
                    }
                }
                Err(e) => {
                    crate::boot_report::warn(&format!("glm53 ensure_slot_allocated failed: {e:#}"));
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break 'sched;
                    }
                    match (0..ctx.slots.len())
                        .filter(|&s| !slot_busy[s])
                        .min_by_key(|&s| slot_last_used[s])
                    {
                        Some(reuse_slot) => free_slot = reuse_slot,
                        None => break,
                    }
                }
            }
            let (job, _) = pending.remove(pick).unwrap();
            match admit_job(ctx, free_slot, job) {
                Ok(req) => {
                    slot_busy[free_slot] = true;
                    vmm_clock += 1;
                    slot_last_used[free_slot] = vmm_clock;
                    slot_toks[free_slot].0.clear();
                    active.push(req);
                }
                Err(e) => {
                    crate::boot_report::error(&format!("glm53 admit_job error: {e:#}"));
                    continue;
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // 2. Sarathi-Interleaved Prefill: advance ONE prefill chunk (or finish prefill -> first token)
        let has_decoders = active.iter().any(|r| r.phase == ReqPhase::Decode);
        if let Some(pi) = active.iter().position(|r| r.phase == ReqPhase::Prefill) {
            let sid = active[pi].slot_idx;
            match step_prefill(ctx, &mut active[pi], has_decoders, &slot_busy, &mut slot_toks, &slot_last_used) {
                Ok(Some(end)) => {
                    let req = active.remove(pi);
                    slot_busy[sid] = false;
                    vmm_clock += 1;
                    slot_last_used[sid] = vmm_clock;
                    let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                    slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                    finalize_req(ctx, req, Some(end));
                }
                Ok(None) => {
                    let sl = ctx.slots[sid].seq_len.min(active[pi].full_ctx.len());
                    slot_toks[sid] = (active[pi].full_ctx[..sl].to_vec(), active[pi].job.vl_digest);
                }
                Err(e) => {
                    let msg = format!("glm53 prefill error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(pi);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
            // If no slots are in Decode yet, continue prefilling right away without empty decode dispatch
            if !active.iter().any(|r| r.phase == ReqPhase::Decode) {
                continue;
            }
        }

        // 2b. Under `--kv-pool lazy`, ensure every decoding slot has private mapped headroom!
        if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
            let mut exhausted: Vec<usize> = Vec::new();
            let st = ctx.engine.kernels.stream;
            for (ai, r) in active.iter().enumerate() {
                if r.phase != ReqPhase::Decode {
                    continue;
                }
                let sid = r.slot_idx;
                let cur_len = ctx.slots[sid].seq_len;
                let headroom = if ctx.copy_prefill_on { ctx.copy_prefill_max_rows.max(32) } else { 32 };
                let want = (cur_len + headroom).min(ctx.max_seq_len);
                let need_grow = pool.mapped_rows(sid) < pool.extent_rows(want);
                let need_cow = pool.needs_privatize(sid, cur_len).unwrap_or(false);
                if need_grow || need_cow {
                    let need_pages = pool
                        .net_pages_needed(sid, want, cur_len)
                        .unwrap_or(0)
                        .max(pool.cow_pages_needed(sid, cur_len).unwrap_or(0));
                    match glm53_pick_vmm_victims(pool, &slot_busy, &slot_last_used, sid, None, need_pages) {
                        Ok(Some(victims)) => {
                            for &v in &victims {
                                slot_toks[v].0.clear();
                            }
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                let _ = c.broadcast(&TpOp::VmmPrepare {
                                    slot_idx: sid,
                                    keep: cur_len,
                                    want,
                                    victims: victims.clone(),
                                });
                            }
                            let mut ok = true;
                            for &v in &victims {
                                if pool.truncate(v, 0, st).is_err() { ok = false; break; }
                                crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            if ok && (pool.privatize_past(sid, cur_len, st).is_err() || pool.ensure(sid, want).is_err()) {
                                ok = false;
                            }
                            if !ok {
                                exhausted.push(ai);
                            }
                        }
                        _ => exhausted.push(ai),
                    }
                }
            }
            for &ai in exhausted.iter().rev() {
                let req = active.remove(ai);
                let sid = req.slot_idx;
                slot_busy[sid] = false;
                vmm_clock += 1;
                slot_last_used[sid] = vmm_clock;
                let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                finalize_req(ctx, req, Some(EndReason::Length));
            }
        }

        // 3. Decode Step across ALL active Decode slots (`B == 1`: CUDA-graphed; `B >= 2`: packed multi-slot batch!)
        let dec_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.phase == ReqPhase::Decode).then_some(i))
            .collect();
        if dec_indices.is_empty() {
            continue;
        }

        if dec_indices.len() == 1 {
            let ai = dec_indices[0];
            let sid = active[ai].slot_idx;
            match step_decode_single(ctx, &mut active[ai]) {
                Ok(Some(end)) => {
                    let req = active.remove(ai);
                    slot_busy[sid] = false;
                    vmm_clock += 1;
                    slot_last_used[sid] = vmm_clock;
                    let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                    slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                    finalize_req(ctx, req, Some(end));
                }
                Ok(None) => {}
                Err(e) => {
                    let msg = format!("glm53 decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(ai);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
        } else {
            match step_decode_batch(ctx, &mut active, &dec_indices) {
                Ok(mut done_list) => {
                    // Remove in reverse index order so indices remain valid!
                    done_list.sort_by(|a, b| b.0.cmp(&a.0));
                    for (ai, end) in done_list {
                        let req = active.remove(ai);
                        let sid = req.slot_idx;
                        slot_busy[sid] = false;
                        vmm_clock += 1;
                        slot_last_used[sid] = vmm_clock;
                        let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                        slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                        finalize_req(ctx, req, Some(end));
                    }
                }
                Err(e) => {
                    let msg = format!("glm53 batch decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let mut rev = dec_indices;
                    rev.sort_by(|a, b| b.cmp(a));
                    for ai in rev {
                        let req = active.remove(ai);
                        let sid = req.slot_idx;
                        slot_busy[sid] = false;
                        slot_toks[sid].0.clear();
                        let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
                        finalize_req(ctx, req, None);
                    }
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::batch_k_cap;
    use crate::glm53::gpu::{MAX_TREE_GLM53, MAX_VERIFY_GLM53};

    #[test]
    fn glm53_32_lane_verify_tree_and_batch_k_caps() {
        assert_eq!(MAX_VERIFY_GLM53, 32);
        assert_eq!(MAX_TREE_GLM53, 16);
        assert_eq!(batch_k_cap(2, true), 3);
        assert_eq!(batch_k_cap(4, true), 2);
        for b in 9..=32 {
            assert_eq!(batch_k_cap(b, true), 0, "b={b} must stay plain batched <= MAX_VERIFY_GLM53");
            assert!(b * (1 + batch_k_cap(b, true)) <= MAX_VERIFY_GLM53);
        }
    }
}
