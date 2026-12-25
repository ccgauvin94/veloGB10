//! Continuous-batching GPU execution worker for Meta `Muse-Glimmer-1.5-30B`:
//! - Multimodal Vision/Video splice chunks across Sarathi-Serve prefill (`MAX_CHUNK = 1024`)
//! - Multimodal-aware `PFXPOOL2` prefix caching (`vl_hash` + SWA ring safety) + `/btw` zero-copy VMM fork
//! - 3-tier speculation across BOTH `T == 0` AND `T > 0`:
//!   1. `CopySpan` Tier 2 `COPYPF` (`64..=256` tokens)
//!   2. `MuseDFlash2` block-diffusion drafter (`block = 16`, Real-Q Leviathan rejection sampling)
//!   3. `CopySpan` Tier 1 + `SuffixDraft` + `CopyRecord`
//! - `MuseSchemaGuard` FSM handling Harmony `to=self` reasoning -> `to=user` JSON Schema adherence
//! - CUDA-Graphed single-lane & batched (`B = 2..=32`) decode across BOTH `T == 0` AND `T > 0`.

use super::prefix::{PrefixCache, Snap};
use super::{GpuModel, Lane, Work, MAX_CHUNK, MAX_COPYPF, MAX_VERIFY};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::muse_glimmer::chat::special::{is_stop_token, MuseSchemaGuard, TOK_EOM, TOK_MESSAGE, TOK_START};
use crate::muse_glimmer::config::PackFormat;
use crate::muse_glimmer::dflash2::{Df2Lane, Df2Work, MuseDFlash2, DF2_RING_CAP, MAX_DF2_LANES};
use crate::muse_glimmer::gpu::MuseKernels;
use crate::muse_glimmer::serve::forward::{End, Forward, Job, SpecStats};
use crate::muse_glimmer::serve::metrics as m;
use crate::muse_glimmer::tp::Op;
use crate::tokenizer::QwenTokenizer;
use anyhow::Result;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};

enum WorkerMsg {
    Token(u32),
    Logprob(crate::request_opts::TokenLogprob),
    Done(SpecStats),
    Err(anyhow::Error),
}

struct WorkItem {
    prompt: Vec<u32>,
    vis_embs: Vec<u16>,
    vis_rows: Vec<i32>,
    vl_key: String,
    prompt_ends_with_user_header: bool,
    eos: Vec<u32>,
    max_new: usize,
    min_tokens: usize,
    ignore_eos: bool,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: u64,
    enable_thinking: bool,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<crate::json_schema::SchemaMask>>,
    logprobs: Option<u8>,
    arrived: std::time::Instant,
    tx: mpsc::Sender<WorkerMsg>,
    logprobs_sink: Option<Arc<std::sync::Mutex<VecDeque<crate::request_opts::TokenLogprob>>>>,
}

enum SlotPhase {
    Prefill { at: usize },
    Decode { tok: u32, copypf_rung: usize },
}

struct ActiveSlot {
    item: WorkItem,
    phase: SlotPhase,
    gen: usize,
    stats: SpecStats,
    copy_span: Option<CopySpan>,
    pending_copy: Option<crate::host_pool::BgTask<CopySpan>>,
    reprobe: crate::mtp_reprobe::ReProbe,
    spec_ema_ms: f64,
    spec_ema_tok: f64,
    spec_ema_n: usize,
    plain_ema_ms: f64,
    df2_acc_num: f64,
    df2_acc_den: f64,
    gen_toks: Vec<u32>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema_guard: Option<MuseSchemaGuard>,
    header_guard_active: bool,
}

const TOK_TO_ID: u32 = 328;
const TOK_EQ_ID: u32 = 41;
const TOK_SELF_ID: u32 = 2_540;
const TOK_EQ_SELF_ID: u32 = 19_669;

#[inline]
fn push_header_ban(hg: bool, tok: u32, row: i32, out: &mut Vec<(i32, u32)>) {
    if !hg {
        return;
    }
    if tok == TOK_TO_ID {
        out.push((row, TOK_EQ_SELF_ID));
    } else if tok == TOK_EQ_ID {
        out.push((row, TOK_SELF_ID));
    }
}

impl ActiveSlot {
    fn update_header_guard_flag(enable_thinking: bool, active: &mut bool, t: u32) {
        if enable_thinking {
            return;
        }
        if t == crate::muse_glimmer::chat::special::TOK_MESSAGE {
            *active = false;
        } else if t == crate::muse_glimmer::chat::special::TOK_EOM
            || t == crate::muse_glimmer::chat::special::TOK_START
        {
            *active = true;
        }
    }

    fn update_header_guard(&mut self, t: u32) {
        Self::update_header_guard_flag(self.item.enable_thinking, &mut self.header_guard_active, t);
    }
}

/// Measured SM121a target+draft round latency (`ms`) parameterized over total verified rows `m_tot`.
fn df2_step_cost_ms(m_tot: usize, stock_bf12: bool) -> f64 {
    let anchors: &[(f64, f64)] = if stock_bf12 {
        // Weight-BW bound across M=1..32 (~196..200 ms target + ~9 ms DF2 draft).
        &[(1.0, 205.0), (16.0, 207.5), (32.0, 209.5)]
    } else {
        // Empirically profiled NVFP4 W4A16 MMA tile steps (M=8/16/24/32) + ~9 ms DF2 draft.
        &[
            (1.0, 75.1),
            (4.0, 76.6),
            (8.0, 77.5),
            (12.0, 80.9),
            (16.0, 81.6),
            (24.0, 88.4),
            (32.0, 95.7),
        ]
    };
    let m = (m_tot.max(1)) as f64;
    for pair in anchors.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        if m <= x1 {
            let t = ((m - x0) / (x1 - x0)).clamp(0.0, 1.0);
            return y0 + t * (y1 - y0);
        }
    }
    anchors.last().unwrap().1
}

/// Censored-geometric optimal draft width `w` maximizing `yield(w, alpha) / step_cost_ms(lanes * (w + 1))`.
fn select_df2_cap_for_batch(
    acc_num: f64,
    acc_den: f64,
    max_cap: usize,
    lanes: usize,
    stock_bf12: bool,
) -> usize {
    if max_cap <= 1 {
        return max_cap;
    }
    if acc_den < 1e-6 {
        return max_cap;
    }
    let alpha = (acc_num / acc_den).clamp(0.05, 0.96);
    let min_w = 3usize.min(max_cap);
    let b = lanes.max(1);
    let mut cands = [0usize; 16];
    let mut n_cands = 0usize;
    if b <= 2 {
        for w in [3usize, 7, 11, 15] {
            cands[n_cands] = w.min(max_cap);
            n_cands += 1;
        }
    } else if b == 3 {
        for w in [3usize, 5, 7, 9] {
            cands[n_cands] = w.min(max_cap);
            n_cands += 1;
        }
    } else if b == 4 {
        for w in [3usize, 5, 7] {
            cands[n_cands] = w.min(max_cap);
            n_cands += 1;
        }
    } else {
        for w in min_w..=max_cap {
            cands[n_cands] = w;
            n_cands += 1;
        }
    }
    let mut best_w = min_w;
    let mut best_score = f64::NEG_INFINITY;
    for &raw_w in &cands[..n_cands] {
        let w = raw_w.max(min_w).min(max_cap);
        let yld = (1.0 - alpha.powi((w + 1) as i32)) / (1.0 - alpha);
        let cost = df2_step_cost_ms(b * (w + 1), stock_bf12);
        let score = yld / cost;
        if score > best_score {
            best_score = score;
            best_w = w;
        }
    }
    best_w
}

/// Solo (`lanes = 1`) wrapper over [`select_df2_cap_for_batch`].
fn select_df2_cap(acc_num: f64, acc_den: f64, max_cap: usize, stock_bf12: bool) -> usize {
    select_df2_cap_for_batch(acc_num, acc_den, max_cap, 1, stock_bf12)
}

fn flush_slot_copy_rec(slot: &mut ActiveSlot, copy_rec: Option<&mut crate::copy_record::CopyRecord>) {
    if let Some(rec) = copy_rec {
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.flush_record(rec);
        }
        rec.add_reply(&slot.item.prompt, &slot.gen_toks);
    }
}

fn build_ctx_tail(prompt: &[u32], gen_toks: &[u32], cur_tok: u32) -> Vec<u32> {
    let g_len = gen_toks.len();
    let p_keep = 32_768usize.saturating_sub(g_len).min(prompt.len());
    let p_start = prompt.len() - p_keep;
    let mut ctx_tail = Vec::with_capacity(p_keep + g_len + 1);
    ctx_tail.extend_from_slice(&prompt[p_start..]);
    ctx_tail.extend_from_slice(gen_toks);
    if ctx_tail.last().copied() != Some(cur_tok) {
        ctx_tail.push(cur_tok);
    }
    ctx_tail
}

fn chunk_vis_splice(embs: &[u16], rows: &[i32], hidden: usize, at: usize, end: usize) -> Option<(Vec<u16>, Vec<i32>)> {
    if rows.is_empty() || hidden == 0 {
        return None;
    }
    let mut out_e = Vec::new();
    let mut out_r = Vec::new();
    for (idx, &gr) in rows.iter().enumerate() {
        let u = gr.max(0) as usize;
        if u >= at && u < end {
            out_r.push((u - at) as i32);
            out_e.extend_from_slice(&embs[idx * hidden..(idx + 1) * hidden]);
        }
    }
    if out_r.is_empty() {
        None
    } else {
        Some((out_e, out_r))
    }
}

pub struct GpuForward {
    tx: mpsc::Sender<WorkItem>,
    alive: Arc<std::sync::atomic::AtomicBool>,
}

struct AliveGuard(Arc<std::sync::atomic::AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl GpuForward {
    #[allow(clippy::too_many_arguments)]
    pub fn start_model_with_opts(
        mut model: GpuModel,
        df2: Option<MuseDFlash2>,
        tok: Arc<QwenTokenizer>,
        model_dir: &Path,
        lanes: usize,
        max_seq_len: usize,
        prefix_on: bool,
        spec_on: bool,
        copy_span_on: bool,
        copy_prefill_on: bool,
        suffix_drafter_on: bool,
        history_drafts_on: bool,
    ) -> Result<Self> {
        crate::copy_prefill::set_max_rows(MAX_COPYPF);
        crate::copy_prefill::set_state(if copy_prefill_on && copy_span_on {
            crate::copy_prefill::State::On
        } else if copy_prefill_on {
            crate::copy_prefill::State::OffNoCopySpan
        } else {
            crate::copy_prefill::State::NotAsked
        });

        let (tx, rx) = mpsc::channel::<WorkItem>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let alive = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let alive_w = Arc::clone(&alive);
        let alive_fatal = Arc::clone(&alive);
        let exit_on_fatal = crate::opts::var(crate::opt!("exit-on-fatal")).map_or(true, |v| v != "0");
        let copy_rec = if (copy_span_on || suffix_drafter_on) && history_drafts_on {
            let tok_bytes = std::fs::read(model_dir.join("tokenizer.json")).unwrap_or_default();
            let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, model.cfg.text.vocab_size as u32);
            Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
        } else {
            None
        };
        let df2_present = df2.is_some();

        std::thread::Builder::new()
            .name("muse-gpu-worker".into())
            .spawn(move || {
                let _guard = AliveGuard(Arc::clone(&alive_w));
                let _ = model.dev.bind_to_thread();
                crate::cpu_affinity::ensure_worker_mask(&[5]);
                let mut rtx = Some(ready_tx);
                if let Err(e) = worker_loop(
                    &mut model,
                    df2.as_ref(),
                    &tok,
                    lanes.max(1),
                    max_seq_len,
                    prefix_on,
                    spec_on,
                    copy_span_on,
                    copy_prefill_on && copy_span_on,
                    suffix_drafter_on,
                    copy_rec,
                    &mut rtx,
                    rx,
                ) {
                    if let Some(tx) = rtx.take() {
                        let _ = tx.send(Err(anyhow::anyhow!("{e:#}")));
                    } else {
                        alive_fatal.store(false, Ordering::Release);
                        let why = format!("{e:#}");
                        crate::server::set_engine_dead(&why);
                        crate::boot_report::warn(&format!("muse_glimmer gpu worker stopped: {why}"));
                        if exit_on_fatal {
                            eprintln!("[muse-glimmer] FATAL: {why} — exit 70 (--exit-on-fatal)");
                            std::thread::sleep(std::time::Duration::from_millis(300));
                            crate::logq::flush_and_exit(std::time::Duration::from_millis(300), 70);
                        }
                    }
                }
            })?;

        let _ = df2_present;
        ready_rx.recv().map_err(|_| anyhow::anyhow!("muse_glimmer gpu worker died during init"))??;
        Ok(Self { tx, alive })
    }
}

impl Forward for GpuForward {
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    fn run(&self, job: Job, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)> {
        let (tok_tx, tok_rx) = mpsc::channel::<WorkerMsg>();
        let seed = job.seed.unwrap_or(0x9E37_79B9_7F4A_7C15);
        let lp_sink = job.logprobs_sink.clone();
        self.tx
            .send(WorkItem {
                prompt: job.prompt,
                vis_embs: job.vis_embs,
                vis_rows: job.vis_rows,
                vl_key: job.vl_key,
                prompt_ends_with_user_header: job.prompt_ends_with_user_header,
                eos: job.eos,
                max_new: job.max_new.max(1),
                min_tokens: job.min_tokens,
                ignore_eos: job.ignore_eos,
                temperature: job.temperature,
                top_p: job.top_p,
                min_p: job.min_p,
                top_k: job.top_k,
                repetition_penalty: job.repetition_penalty,
                frequency_penalty: job.frequency_penalty,
                presence_penalty: job.presence_penalty,
                seed,
                enable_thinking: job.enable_thinking,
                think_budget: job.think_budget,
                schema: job.schema,
                logprobs: job.logprobs,
                arrived: std::time::Instant::now(),
                tx: tok_tx,
                logprobs_sink: lp_sink.clone(),
            })
            .map_err(|_| anyhow::anyhow!("muse_glimmer gpu worker exited"))?;

        let mut emitted = 0usize;
        for msg in tok_rx {
            match msg {
                WorkerMsg::Logprob(lp) => {
                    if let Some(ref s) = lp_sink {
                        if let Ok(mut q) = s.lock() {
                            q.push_back(lp);
                        }
                    }
                }
                WorkerMsg::Token(t) => {
                    emitted += 1;
                    if !on_token(t) {
                        return Ok((End::Stop, SpecStats::default()));
                    }
                }
                WorkerMsg::Done(st) => {
                    let end = if emitted >= job.max_new { End::Length } else { End::Stop };
                    return Ok((end, st));
                }
                WorkerMsg::Err(e) => return Err(e),
            }
        }
        Err(anyhow::anyhow!("muse_glimmer gpu worker channel dropped mid-request"))
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_to_lane(
    g: &mut GpuModel,
    df2: Option<&MuseDFlash2>,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    prefix_cache: &mut Option<PrefixCache>,
    forked_reuse: Option<usize>,
    copy_span_on: bool,
    copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    reprobe_cfg: &crate::mtp_reprobe::ReProbeCfg,
    item: WorkItem,
) -> Result<ActiveSlot> {
    let cs_max_w = 15usize;
    let (copy_span, pending_copy) = if copy_span_on {
        CopySpan::start_admit(
            &item.prompt,
            CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N)
                .with_start_w(8)
                .with_yield_gate(cs_max_w),
        )
    } else {
        (None, None)
    };
    if let Some(rec) = copy_rec {
        rec.add_prompt(&item.prompt);
    }

    let mut df2_lane = df2_lane;
    let mut start_pos = forked_reuse.unwrap_or(0);
    if forked_reuse.is_some() {
        m::add(&m::PREFIX_HITS, 1);
    } else if let Some(pc) = prefix_cache.as_mut() {
        if let Some((slot, pos)) = pc.lookup(&item.prompt, &item.vl_key) {
            if let (Some(entry), Some(parts)) = (pc.get(slot), pc.row_parts(slot, pos)) {
                if let Some(leaf) = entry.snap.as_ref() {
                    let df2_ready = df2.is_none() || leaf.df2.is_some();
                    if df2_ready {
                        if let Some(tp) = g.tp.as_mut() {
                            tp.broadcast(&Op::SnapRestore { lane: lane_idx, slot, pos, parts: parts.clone() })?;
                        }
                        let chain: Vec<(&Snap, usize, usize)> = parts
                            .iter()
                            .filter_map(|&(pslot, lo, hi)| pc.get(pslot).and_then(|e| e.snap.as_ref()).map(|s| (s, lo, hi)))
                            .collect();
                        g.snap_restore_chain(lane, &chain, leaf, pos)?;
                        if let (Some(d), Some(dl), Some(ds)) = (df2, df2_lane.as_deref_mut(), leaf.df2.as_ref()) {
                            d.snap_restore(dl, ds, pos)?;
                        }
                        start_pos = pos;
                        m::add(&m::PREFIX_HITS, 1);
                    }
                }
            }
        }
    }
    if start_pos == 0 {
        lane.pos = 0;
        g.reset_lane(lane)?;
        if let Some(dl) = df2_lane {
            dl.pos = 0;
            if let Some(ref mut hd) = dl.hidraft {
                hd.reset_lane(0);
            }
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2Reset { lane: lane_idx })?;
            }
        }
    }

    let think_budget = item.think_budget.clone();
    let schema_guard = item.schema.clone().map(|mask| {
        MuseSchemaGuard::new(mask, g.cfg.text.vocab_size, item.enable_thinking, item.prompt_ends_with_user_header)
    });
    let header_guard_active = !item.enable_thinking && !item.prompt_ends_with_user_header;
    crate::metrics::record_prompt_tokens_cached(start_pos as u64);

    Ok(ActiveSlot {
        item,
        phase: SlotPhase::Prefill { at: start_pos },
        gen: 0,
        stats: SpecStats { cached_tokens: start_pos, ..Default::default() },
        copy_span,
        pending_copy,
        reprobe: crate::mtp_reprobe::ReProbe::new(reprobe_cfg),
        spec_ema_ms: 0.0,
        spec_ema_tok: 0.0,
        spec_ema_n: 0,
        plain_ema_ms: 0.0,
        df2_acc_num: 0.0,
        df2_acc_den: 0.0,
        gen_toks: Vec::new(),
        think_budget,
        schema_guard,
        header_guard_active,
    })
}

#[allow(clippy::too_many_arguments)]
fn step_prefill(
    g: &mut GpuModel,
    ws: &mut Work,
    df2: Option<&MuseDFlash2>,
    dfw: &mut Option<Df2Work>,
    tok_ref: &QwenTokenizer,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    slot: &mut ActiveSlot,
    prefix_cache: &mut Option<PrefixCache>,
    max_seq_len: usize,
    chunk_sz: usize,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Prefill { at } = slot.phase else { return Ok(false) };
    let mut df2_lane = df2_lane;
    let plen = slot.item.prompt.len();
    let exact_hit = at >= plen;
    if exact_hit {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::LogitsFromLastHidden { lane: lane_idx })?;
        }
        g.logits_from_last_hidden(ws, lane)?;
    } else {
        let end = (at + chunk_sz.clamp(1, MAX_CHUNK)).min(plen);
        let is_last = end == plen;
        let has_hidraft = df2_lane.as_deref().is_some_and(|dl| dl.hidraft.is_some());
        let record_taps = df2.is_some() && (has_hidraft || plen.saturating_sub(end) < DF2_RING_CAP);
        let chunk_ids = slot.item.prompt[at..end].to_vec();
        let vis_chunk = chunk_vis_splice(&slot.item.vis_embs, &slot.item.vis_rows, g.cfg.text.hidden_size, at, end);
        let k = MuseKernels::global(&g.dev)?;
        crate::thermal::pace_pass(false, || k.sync())?;
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Forward {
                lane: lane_idx,
                p0: at,
                ids: chunk_ids.clone(),
                need_logits: is_last,
                vis_splice: vis_chunk.clone(),
                record_taps,
            })?;
        }
        lane.pos = at;
        let vis_ref = vis_chunk.as_ref().map(|(e, r)| (e.as_slice(), r.as_slice()));
        g.forward_tokens_with_vision_opts(ws, lane, &chunk_ids, vis_ref, is_last, false, record_taps)?;
        if record_taps {
            if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: chunk_ids.len(), p0: at })?;
                }
                d.commit_ctx(ws, dw, dl, chunk_ids.len(), at)?;
            }
        }
        if !is_last {
            slot.phase = SlotPhase::Prefill { at: end };
            return Ok(false);
        }
    }

    if let Some(&last_tok) = slot.item.prompt.last() {
        let mut pairs = Vec::new();
        push_header_ban(slot.header_guard_active, last_tok, 0, &mut pairs);
        if !pairs.is_empty() {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::BanTokens(pairs.clone()))?;
            }
            g.ban_tokens_rows(ws, &pairs)?;
        }
    }

    if let Some(sg) = slot.schema_guard.as_ref() {
        if let Some((words, flags, nw)) = sg.pack_single_row() {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
            }
            g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
        }
    }

    if let Some(tp) = g.tp.as_mut() {
        tp.broadcast(&Op::Sample {
            temperature: slot.item.temperature,
            top_p: slot.item.top_p,
            min_p: slot.item.min_p,
            top_k: slot.item.top_k,
            seed: slot.item.seed,
            pos0: plen,
            prev_check: prev_tokens.clone(),
        })?;
    }
    let tok_raw = g.sample_last_row(
        ws,
        slot.item.temperature,
        slot.item.top_p,
        slot.item.min_p,
        slot.item.top_k,
        slot.item.seed,
        plen,
    )?;
    *prev_tokens = vec![tok_raw];
    let tok = crate::think_budget::filter_tok(&mut slot.think_budget, tok_raw);
    slot.update_header_guard(tok);
    let lp_opt = if let Some(top_n) = slot.item.logprobs {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::CollectLogprob { row: 0, chosen: tok, top_n: top_n as usize })?;
        }
        Some(g.collect_logprob_row(ws, 0, tok, top_n as usize)?)
    } else {
        None
    };
    if let Some(sg) = slot.schema_guard.as_mut() {
        sg.step(tok, tok_ref);
    }
    slot.gen_toks.push(tok);
    if let Some(bg) = slot.pending_copy.take() {
        slot.copy_span = Some(bg.join());
    }
    if let Some(cs) = slot.copy_span.as_mut() {
        cs.commit(None, 0, &[tok]);
    }
    let client_gone = if let Some(lp) = lp_opt {
        slot.item.tx.send(WorkerMsg::Logprob(lp)).is_err() || slot.item.tx.send(WorkerMsg::Token(tok)).is_err()
    } else {
        slot.item.tx.send(WorkerMsg::Token(tok)).is_err()
    };

    if !exact_hit && plen < max_seq_len {
        if let Some(pc) = prefix_cache.as_mut() {
            if let Ok((cache_slot, row_start, keep_parent, _victim)) = pc.plan_save(&slot.item.prompt, &slot.item.vl_key) {
                let k = MuseKernels::global(&g.dev)?;
                match Snap::capture_from(&g.dev, k, lane, plen, row_start, keep_parent) {
                    Ok(mut sn) => {
                        let df2_ok = if let (Some(d), Some(dl)) = (df2, df2_lane.as_deref()) {
                            match d.new_snap().and_then(|mut ds| {
                                d.snap_save(dl, &mut ds)?;
                                Ok(ds)
                            }) {
                                Ok(ds) => {
                                    sn.df2 = Some(ds);
                                    true
                                }
                                Err(e) => {
                                    crate::boot_report::warn(&format!("muse_glimmer prefix df2 snap skipped: {e:#}"));
                                    false
                                }
                            }
                        } else {
                            true
                        };
                        if df2_ok {
                            if let Some(tp) = g.tp.as_mut() {
                                tp.broadcast(&Op::SnapSave {
                                    lane: lane_idx,
                                    slot: cache_slot,
                                    pos: plen,
                                    row_start,
                                    parent_slot: keep_parent,
                                })?;
                            }
                            pc.insert(cache_slot, slot.item.prompt.clone(), &slot.item.vl_key, Some(sn));
                        }
                    }
                    Err(e) => {
                        crate::boot_report::warn(&format!("muse_glimmer prefix snap skipped: {e:#}"));
                    }
                }
            }
        }
    }

    slot.gen += 1;
    if client_gone
        || (is_stop_token(tok, eos) && crate::request_opts::eos_stop_allowed(slot.gen - 1, slot.item.min_tokens, slot.item.ignore_eos))
        || slot.gen >= slot.item.max_new
        || lane.pos + 1 >= max_seq_len
    {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    slot.phase = SlotPhase::Decode { tok, copypf_rung: 0 };
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn step_single_decode(
    g: &mut GpuModel,
    ws: &mut Work,
    df2: Option<&MuseDFlash2>,
    dfw: &mut Option<Df2Work>,
    tok_ref: &QwenTokenizer,
    lane_idx: usize,
    lane: &mut Lane,
    df2_lane: Option<&mut Df2Lane>,
    slot: &mut ActiveSlot,
    max_seq_len: usize,
    spec_on: bool,
    copy_prefill_on: bool,
    suffix_drafter_on: bool,
    reprobe_cfg: &crate::mtp_reprobe::ReProbeCfg,
    mut copy_rec: Option<&mut crate::copy_record::CopyRecord>,
    eos: &[u32],
    prev_tokens: &mut Vec<u32>,
) -> Result<bool> {
    let SlotPhase::Decode { tok, copypf_rung } = &mut slot.phase else { return Ok(false) };
    let mut df2_lane = df2_lane;
    let cur_tok = *tok;
    let p0 = lane.pos;
    let rem_new = slot.item.max_new.saturating_sub(slot.gen);
    let rem_ctx = max_seq_len.saturating_sub(p0 + 2);
    let spec_allowed = spec_on
        && slot.item.logprobs.is_none()
        && slot.reprobe.phase != crate::mtp_reprobe::Phase::Off
        && !slot.reprobe.confirm_pending;
    let spec_cap = if !spec_allowed {
        0
    } else {
        let mut cap = crate::think_budget::clamp_drafts(
            rem_new.saturating_sub(1).min(rem_ctx),
            slot.think_budget.as_ref(),
        );
        if let Some(tb) = slot.think_budget.as_ref() {
            if tb.room().is_none() {
                cap = cap.min(tb.budget());
            }
        }
        cap
    };
    let pen_active = crate::sampler::penalties_active(
        slot.item.repetition_penalty,
        slot.item.frequency_penalty,
        slot.item.presence_penalty,
    );
    let cs_max_w = 15usize;

    // 1. Copy-Span Tier 2 COPYPF (16..=255 tokens)
    if copy_prefill_on && slot.schema_guard.is_none() && spec_cap >= crate::copy_prefill::CPV_MIN_N {
        if let Some(cs) = slot.copy_span.as_mut() {
            let src_left = cs.cursor_left();
            if src_left >= crate::copy_prefill::CPV_MIN_N {
                let top_cap = crate::copy_prefill::schedule_top(MAX_COPYPF, MAX_COPYPF);
                let offer_n = crate::copy_prefill::offered_len(
                    *copypf_rung,
                    top_cap,
                    MAX_COPYPF,
                    src_left,
                    spec_cap,
                );
                if offer_n >= crate::copy_prefill::CPV_MIN_N {
                    if let Some(prop) = cs.propose_with(offer_n, copy_rec.as_deref_mut()) {
                        if prop.tokens.len() >= crate::copy_prefill::CPV_MIN_N {
                            let mut v_ids = Vec::with_capacity(1 + prop.tokens.len());
                            v_ids.push(cur_tok);
                            v_ids.extend_from_slice(&prop.tokens);
                            let pen = if pen_active {
                                crate::sampler::build_sparse_penalties(&[(
                                    &slot.gen_toks,
                                    &v_ids,
                                    slot.item.repetition_penalty,
                                    slot.item.frequency_penalty,
                                    slot.item.presence_penalty,
                                )])
                            } else {
                                None
                            };
                            if let Some(tp) = g.tp.as_mut() {
                                crate::copy_prefill::count_tp_lockstep();
                                tp.broadcast(&Op::CopyPfVerifyAndCommit {
                                    lane: lane_idx,
                                    p0,
                                    ids: v_ids.clone(),
                                    temperature: slot.item.temperature,
                                    top_p: slot.item.top_p,
                                    min_p: slot.item.min_p,
                                    top_k: slot.item.top_k,
                                    seed: slot.item.seed,
                                    pos0: p0 + 1,
                                    rem_new,
                                    pen: pen.clone(),
                                })?;
                            }
                            let out = g.copypf_verify_and_commit(
                                ws,
                                lane,
                                p0,
                                &v_ids,
                                slot.item.temperature,
                                slot.item.top_p,
                                slot.item.min_p,
                                slot.item.top_k,
                                slot.item.seed,
                                p0 + 1,
                                rem_new,
                                pen.as_ref(),
                            )?;
                            let kept_rows = lane.pos.saturating_sub(p0);
                            if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
                                if let Some(tp) = g.tp.as_mut() {
                                    tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: kept_rows, p0 })?;
                                }
                                d.commit_ctx(ws, dw, dl, kept_rows, p0)?;
                            }
                            let mut client_gone = false;
                            for &t_out in &out.emitted {
                                if slot.item.tx.send(WorkerMsg::Token(t_out)).is_err() {
                                    client_gone = true;
                                    break;
                                }
                                slot.gen += 1;
                            }
                            slot.stats.rounds += 1;
                            slot.stats.drafted += out.drafted;
                            slot.stats.accepted += out.accepted;
                            m::add(&m::COPYPF_ROUNDS, 1);
                            m::add(&m::COPYPF_DRAFTED, out.drafted as u64);
                            m::add(&m::COPYPF_ACCEPTED, out.accepted as u64);
                            *copypf_rung = crate::copy_prefill::next_rung(*copypf_rung, out.accepted == out.drafted);
                            for &t in &out.emitted {
                                let _ = crate::think_budget::filter_tok(&mut slot.think_budget, t);
                                ActiveSlot::update_header_guard_flag(slot.item.enable_thinking, &mut slot.header_guard_active, t);
                            }
                            slot.gen_toks.extend_from_slice(&out.emitted);
                            if let Some(cs_mut) = slot.copy_span.as_mut() {
                                cs_mut.commit(Some(&prop), out.accepted, &out.emitted);
                            }
                            *tok = out.bonus;
                            let eos_done = out.emitted.last().is_some_and(|&t| is_stop_token(t, eos))
                                && crate::request_opts::eos_stop_allowed(slot.gen.saturating_sub(1), slot.item.min_tokens, slot.item.ignore_eos);
                            if client_gone || eos_done || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
                                let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
                                return Ok(true);
                            }
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }

    // 2. Speculative Drafting + VerifyAndCommit (CUDA-Graphed at T==0 & T>0!)
    let t_round = std::time::Instant::now();
    let cs_prop = if spec_cap >= 1 {
        slot.copy_span.as_mut().and_then(|cs| cs.propose_with(cs_max_w.min(spec_cap), copy_rec.as_deref_mut()))
    } else {
        None
    };

    let mut used_df2 = false;
    let mut df2_captured = false;
    let mut df2_q_cands: Option<Vec<Vec<(u32, f32)>>> = None;

    let use_cs = match (&cs_prop, df2) {
        (Some(prop), Some(d)) => prop.tokens.len() >= (d.block - 1).min(spec_cap),
        (Some(_), None) => true,
        (None, _) => false,
    };

    let drafts: Vec<u32> = if use_cs {
        let prop = cs_prop.as_ref().unwrap();
        let cap = prop.tokens.len().min(cs_max_w).min(spec_cap);
        prop.tokens[..cap].to_vec()
    } else if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
        if spec_cap >= 1 {
            *copypf_rung = 0;
            let stock_bf12 = g.cfg.pack_format == PackFormat::StockBf16;
            let cap = select_df2_cap(
                slot.df2_acc_num,
                slot.df2_acc_den,
                spec_cap.min(d.block - 1),
                stock_bf12,
            );
            let eff_temp = if slot.item.top_k == 1 || slot.item.top_p <= 1e-5 {
                0.0
            } else {
                slot.item.temperature
            };
            let df2_schema_row0 = slot
                .schema_guard
                .as_ref()
                .and_then(|sg| sg.current_bitset())
                .map(|bs| bs.to_vec());
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2Draft {
                    lane: lane_idx,
                    anchor: cur_tok,
                    p0,
                    cap,
                    temperature: eff_temp,
                    top_p: slot.item.top_p,
                    seed: slot.item.seed,
                    schema_row0: df2_schema_row0.clone(),
                })?;
            }
            let dr = d.draft_opts(
                g,
                ws,
                dw,
                dl,
                cur_tok,
                p0,
                cap,
                eff_temp,
                slot.item.top_p,
                slot.item.seed,
                df2_schema_row0.as_deref(),
            )?;
            used_df2 = true;
            df2_captured = dr.captured_graph;
            df2_q_cands = Some(dr.q_cands);
            dr.toks
        } else {
            Vec::new()
        }
    } else if suffix_drafter_on && spec_cap >= 1 {
        *copypf_rung = 0;
        let max_ext = 8usize.min(spec_cap);
        let ctx_tail = build_ctx_tail(&slot.item.prompt, &slot.gen_toks, cur_tok);
        let q_start = ctx_tail.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
        let mut ext = crate::suffix_draft::extend_from_ctx(
            &ctx_tail,
            &ctx_tail[q_start..],
            crate::suffix_draft::DEFAULT_MIN_CTX_N,
            max_ext,
        );
        if ext.is_empty() {
            if let Some(rec) = copy_rec.as_deref() {
                let mt = rec.ids.longest(&ctx_tail[q_start..]);
                if mt.len >= crate::copy_record::KEY_LEN {
                    ext = rec.ids.copy(mt.at, max_ext);
                }
            }
        }
        ext
    } else {
        *copypf_rung = 0;
        Vec::new()
    };

    if !drafts.is_empty() {
        let mut v_ids = Vec::with_capacity(1 + drafts.len());
        v_ids.push(cur_tok);
        v_ids.extend_from_slice(&drafts);
        let pen = if pen_active {
            crate::sampler::build_sparse_penalties(&[(
                &slot.gen_toks,
                &v_ids,
                slot.item.repetition_penalty,
                slot.item.frequency_penalty,
                slot.item.presence_penalty,
            )])
        } else {
            None
        };
        let schema_mask = slot
            .schema_guard
            .as_ref()
            .and_then(|sg| sg.build_verify_rows(&drafts, Some(tok_ref)))
            .map(|(w, f, nw)| (w, nw, f));
        let mut ban_pairs = Vec::new();
        if !slot.item.enable_thinking {
            let mut hg = slot.header_guard_active;
            for (r, &t_r) in v_ids.iter().enumerate() {
                if t_r == TOK_MESSAGE {
                    hg = false;
                } else if t_r == TOK_EOM || t_r == TOK_START {
                    hg = true;
                }
                push_header_ban(hg, t_r, r as i32, &mut ban_pairs);
            }
        }

        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::VerifyAndCommit {
                lane: lane_idx,
                p0,
                ids: v_ids.clone(),
                q_cands: df2_q_cands.clone(),
                temperature: slot.item.temperature,
                top_p: slot.item.top_p,
                min_p: slot.item.min_p,
                top_k: slot.item.top_k,
                seed: slot.item.seed,
                pos0: p0 + 1,
                rem_new,
                pen: pen.clone(),
                schema_mask: schema_mask.clone(),
                ban_pairs: ban_pairs.clone(),
            })?;
        }
        let out = g.verify_and_commit_opts(
            ws,
            lane,
            p0,
            &v_ids,
            df2_q_cands.as_deref(),
            slot.item.temperature,
            slot.item.top_p,
            slot.item.min_p,
            slot.item.top_k,
            slot.item.seed,
            p0 + 1,
            rem_new,
            pen.as_ref(),
            schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
            &ban_pairs,
        )?;
        for &t_em in &out.emitted {
            ActiveSlot::update_header_guard_flag(slot.item.enable_thinking, &mut slot.header_guard_active, t_em);
        }
        let kept_rows = lane.pos.saturating_sub(p0);
        if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: kept_rows, p0 })?;
            }
            d.commit_ctx(ws, dw, dl, kept_rows, p0)?;
        }

        let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        let captured = df2_captured || out.captured_graph;
        let win = (1.0 / reprobe_cfg.ema_w.max(1e-6)).round() as usize;
        crate::mtp_reprobe::blend_cost_ema(
            &mut slot.spec_ema_ms,
            &mut slot.spec_ema_tok,
            &mut slot.spec_ema_n,
            round_ms,
            out.emitted.len().max(1) as f64,
            captured,
            win,
            reprobe_cfg.ema_w,
        );
        if slot.spec_ema_n > 0 {
            let cost = slot.spec_ema_ms / slot.spec_ema_tok.max(1e-6);
            match slot.reprobe.observe_round(cost, slot.plain_ema_ms, reprobe_cfg) {
                crate::mtp_reprobe::RoundVerdict::Off => slot.reprobe.went_off(0, false, reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::ProbeFailed => slot.reprobe.went_off(0, true, reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => slot.reprobe.probe_ok(reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::Continue | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
            }
        }

        let mut client_gone = false;
        let mut actual_emitted = 0usize;
        for &t_out in &out.emitted {
            let t_f = crate::think_budget::filter_tok(&mut slot.think_budget, t_out);
            if let Some(sg) = slot.schema_guard.as_mut() {
                sg.step(t_f, tok_ref);
            }
            if slot.item.tx.send(WorkerMsg::Token(t_f)).is_err() {
                client_gone = true;
                break;
            }
            slot.gen += 1;
            actual_emitted += 1;
        }
        slot.stats.rounds += 1;
        slot.stats.drafted += out.drafted;
        slot.stats.accepted += out.accepted;
        if used_df2 {
            let obs_num = out.accepted as f64;
            let obs_den = (out.accepted + usize::from(out.accepted < out.drafted)) as f64;
            if slot.df2_acc_den <= 1e-9 {
                slot.df2_acc_num = obs_num;
                slot.df2_acc_den = obs_den.max(1e-6);
            } else {
                slot.df2_acc_num = 0.75 * slot.df2_acc_num + 0.25 * obs_num;
                slot.df2_acc_den = 0.75 * slot.df2_acc_den + 0.25 * obs_den;
            }
            m::add(&m::DFLASH2_ROUNDS, 1);
            m::add(&m::DFLASH2_DRAFTED, out.drafted as u64);
            m::add(&m::DFLASH2_ACCEPTED, out.accepted as u64);
            m::add(&m::DFLASH2_EMITTED, actual_emitted.max(1) as u64);
            if !captured {
                crate::tel::note_step_ms(round_ms as f32);
            }
            crate::tel::publish_df2(
                m::DFLASH2_ROUNDS.load(Ordering::Relaxed),
                m::DFLASH2_DRAFTED.load(Ordering::Relaxed),
                m::DFLASH2_ACCEPTED.load(Ordering::Relaxed),
                m::DFLASH2_EMITTED.load(Ordering::Relaxed),
            );
        } else {
            m::add(&m::COPYSPAN_ROUNDS, 1);
            m::add(&m::COPYSPAN_DRAFTED, out.drafted as u64);
            m::add(&m::COPYSPAN_ACCEPTED, out.accepted as u64);
        }
        if use_cs && out.accepted >= cs_max_w {
            *copypf_rung = (*copypf_rung).max(1);
        } else if out.accepted < out.drafted {
            *copypf_rung = 0;
        }
        slot.gen_toks.extend_from_slice(&out.emitted);
        if let Some(cs) = slot.copy_span.as_mut() {
            cs.commit(if use_cs { cs_prop.as_ref() } else { None }, out.accepted, &out.emitted);
        }
        *tok = out.bonus;
        let eos_done = out.emitted.last().is_some_and(|&t| is_stop_token(t, eos))
            && crate::request_opts::eos_stop_allowed(slot.gen.saturating_sub(1), slot.item.min_tokens, slot.item.ignore_eos);
        if client_gone || eos_done || slot.gen >= slot.item.max_new || lane.pos + 1 >= max_seq_len {
            let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
            return Ok(true);
        }
        return Ok(false);
    }

    // 3. CUDA-Graphed M=1 single-token decode across T==0 & T>0
    let t_plain = std::time::Instant::now();
    let pen = if pen_active {
        crate::sampler::build_sparse_penalties(&[(
            &slot.gen_toks,
            &[cur_tok],
            slot.item.repetition_penalty,
            slot.item.frequency_penalty,
            slot.item.presence_penalty,
        )])
    } else {
        None
    };
    if let Some(tp) = g.tp.as_mut() {
        tp.broadcast(&Op::Forward {
            lane: lane_idx,
            p0,
            ids: vec![cur_tok],
            need_logits: true,
            vis_splice: None,
            record_taps: df2.is_some(),
        })?;
    }
    g.forward_tokens_with_vision_opts(ws, lane, &[cur_tok], None, true, false, df2.is_some())?;
    if let (Some(d), Some(dw), Some(dl)) = (df2, dfw.as_mut(), df2_lane.as_deref_mut()) {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::Df2CommitCtx { lane: lane_idx, rows: 1, p0 })?;
        }
        d.commit_ctx(ws, dw, dl, 1, p0)?;
    }
    if let Some(sp) = pen {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::ApplyPenalties(sp.clone()))?;
        }
        g.apply_penalties_sparse(ws, &sp)?;
    }
    let mut single_ban = Vec::new();
    push_header_ban(slot.header_guard_active, cur_tok, 0, &mut single_ban);
    if !single_ban.is_empty() {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::BanTokens(single_ban.clone()))?;
        }
        g.ban_tokens_rows(ws, &single_ban)?;
    }
    if let Some(sg) = slot.schema_guard.as_ref() {
        if let Some((words, flags, nw)) = sg.pack_single_row() {
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ApplySchemaMask { rows: 1, words: words.clone(), nw, flags: flags.clone() })?;
            }
            g.apply_schema_mask(ws, 1, &words, nw, &flags)?;
        }
    }
    if let Some(tp) = g.tp.as_mut() {
        tp.broadcast(&Op::Sample {
            temperature: slot.item.temperature,
            top_p: slot.item.top_p,
            min_p: slot.item.min_p,
            top_k: slot.item.top_k,
            seed: slot.item.seed,
            pos0: p0 + 1,
            prev_check: prev_tokens.clone(),
        })?;
    }
    let next_raw = g.sample_last_row(
        ws,
        slot.item.temperature,
        slot.item.top_p,
        slot.item.min_p,
        slot.item.top_k,
        slot.item.seed,
        p0 + 1,
    )?;
    *prev_tokens = vec![next_raw];
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1000.0;
    slot.plain_ema_ms = if slot.plain_ema_ms <= 0.0 {
        plain_ms
    } else {
        0.875 * slot.plain_ema_ms + 0.125 * plain_ms
    };
    if slot.reprobe.confirm_pending {
        slot.reprobe.confirm_sample(plain_ms);
        if slot.spec_ema_n > 0 {
            let cost = slot.spec_ema_ms / slot.spec_ema_tok.max(1e-6);
            if matches!(slot.reprobe.observe_round(cost, slot.plain_ema_ms, reprobe_cfg), crate::mtp_reprobe::RoundVerdict::Off) {
                slot.reprobe.went_off(0, false, reprobe_cfg);
            }
        }
    } else if matches!(slot.reprobe.observe_plain(plain_ms, reprobe_cfg), crate::mtp_reprobe::PlainVerdict::ProbeDue) {
        slot.spec_ema_ms = 0.0;
        slot.spec_ema_tok = 0.0;
        slot.spec_ema_n = 0;
        slot.reprobe.armed_for_probe();
    }

    let next_tok = crate::think_budget::filter_tok(&mut slot.think_budget, next_raw);
    ActiveSlot::update_header_guard_flag(slot.item.enable_thinking, &mut slot.header_guard_active, next_tok);
    let lp_opt = if let Some(top_n) = slot.item.logprobs {
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::CollectLogprob { row: 0, chosen: next_tok, top_n: top_n as usize })?;
        }
        Some(g.collect_logprob_row(ws, 0, next_tok, top_n as usize)?)
    } else {
        None
    };
    if let Some(sg) = slot.schema_guard.as_mut() {
        sg.step(next_tok, tok_ref);
    }
    slot.gen_toks.push(next_tok);
    if let Some(cs) = slot.copy_span.as_mut() {
        cs.commit(None, 0, &[next_tok]);
    }
    let client_gone = if let Some(lp) = lp_opt {
        slot.item.tx.send(WorkerMsg::Logprob(lp)).is_err() || slot.item.tx.send(WorkerMsg::Token(next_tok)).is_err()
    } else {
        slot.item.tx.send(WorkerMsg::Token(next_tok)).is_err()
    };
    slot.gen += 1;
    *tok = next_tok;
    if client_gone
        || (is_stop_token(next_tok, eos) && crate::request_opts::eos_stop_allowed(slot.gen - 1, slot.item.min_tokens, slot.item.ignore_eos))
        || slot.gen >= slot.item.max_new
        || lane.pos + 1 >= max_seq_len
    {
        let _ = slot.item.tx.send(WorkerMsg::Done(slot.stats));
        return Ok(true);
    }
    Ok(false)
}

fn is_fatal_worker_err(g: &GpuModel, e: &anyhow::Error) -> bool {
    crate::server::sticky_cuda_error(e) || g.tp.is_some()
}

fn abort_pending_and_slots(slots: &mut [Option<ActiveSlot>], pending: &mut VecDeque<WorkItem>, reason: &str) {
    let msg = format!("error: engine stopped (fatal GPU error: {reason})");
    for s in slots.iter_mut() {
        if let Some(slot) = s.take() {
            let _ = slot.item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{msg}")));
        }
    }
    while let Some(item) = pending.pop_front() {
        let _ = item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{msg}")));
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    g: &mut GpuModel,
    df2: Option<&MuseDFlash2>,
    tok_ref: &QwenTokenizer,
    n_lanes: usize,
    max_seq_len: usize,
    prefix_on: bool,
    spec_on: bool,
    copy_span_on: bool,
    copy_prefill_on: bool,
    suffix_drafter_on: bool,
    mut copy_rec: Option<crate::copy_record::CopyRecord>,
    ready_tx: &mut Option<mpsc::SyncSender<Result<()>>>,
    rx: mpsc::Receiver<WorkItem>,
) -> Result<()> {
    let _ = crate::net::pin_thread(5);
    if g.tp.is_some() {
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(g.kv_heads_uniform());
    }
    let boot_bytes = g.boot_lanes_bytes(n_lanes, max_seq_len, true)
        + df2.map_or(0, |d| d.estimate_lanes_bytes(n_lanes, max_seq_len));
    crate::memwatch::check_boot_kv_fit(
        "muse_glimmer",
        n_lanes,
        max_seq_len,
        boot_bytes,
        crate::memwatch::default_boot_headroom_bytes(g.tp.is_none()),
    )?;
    let mut ws = g.new_work(MAX_CHUNK)?;
    let mut lanes = g.new_lanes_vmm(n_lanes, max_seq_len, true)?;
    let slab = Arc::clone(&lanes[0].slab);
    if let Some(tp) = g.tp.as_mut() {
        let digest = slab.vmm_boot_digest();
        tp.broadcast(&Op::VmmBootAgree { digest })?;
        if slab.vmm_pool.is_some() {
            crate::rprintln!(
                "[kv-vmm] MuseGlimmer TP={} boot agreement OK (mode={}, digest={digest:#018x})",
                g.rank.world,
                if slab.vmm_lazy() { "lazy" } else { "full" }
            );
        }
    }
    crate::metrics::kv_pool_init(n_lanes, max_seq_len);
    crate::metrics::kv_pool_add_bytes(0, slab.kv_bytes());
    crate::metrics::kv_pool_add_bytes(1, 0);
    crate::metrics::kv_pool_add_bytes(2, 0);

    const MUSE_FORK_MIN_REUSE: usize = 4096;
    let muse_idle_victims = |slab: &crate::muse_glimmer::model::KvSlab, slots: &[Option<ActiveSlot>], keep: &[usize]| -> Vec<usize> {
        let Some(pool) = slab.vmm_pool.as_ref().filter(|p| p.is_lazy()) else { return Vec::new() };
        let floor = pool.floor_extent();
        let mut v: Vec<(usize, usize)> = (0..n_lanes)
            .filter(|l| slots[*l].is_none() && !keep.contains(l))
            .map(|l| (pool.high_water_rows(l), l))
            .filter(|&(hw, _)| hw > floor)
            .collect();
        v.sort();
        v.into_iter().map(|(_, l)| l).collect()
    };
    let muse_vmm_prepare = |g: &mut GpuModel, slab: &crate::muse_glimmer::model::KvSlab, slots: &[Option<ActiveSlot>],
                            lane: usize, keep_rows: usize, want_rows: usize, keep: &[usize]| -> Result<bool> {
        let Some(pool) = slab.vmm_pool.as_ref().filter(|p| p.is_lazy()) else { return Ok(true) };
        let need_ext = pool.extent_rows(want_rows);
        let priv_needed = pool.needs_privatize(lane, keep_rows)?;
        if !priv_needed && need_ext <= pool.mapped_rows(lane) {
            return Ok(true);
        }
        let net_need = pool.net_pages_needed(lane, want_rows, keep_rows)?;
        let cow_need = pool.cow_pages_needed(lane, keep_rows)?;
        let need = net_need.max(cow_need);
        let free = pool.free_pages();
        let mut evict = Vec::new();
        if free < need {
            for v in muse_idle_victims(slab, slots, keep) {
                evict.push(v);
                if free.saturating_add(pool.victims_pages_freed(&evict)?) >= need {
                    break;
                }
            }
            if free.saturating_add(pool.victims_pages_freed(&evict)?) < need {
                return Ok(false);
            }
        }
        let st = MuseKernels::global(&g.dev)?.stream.get();
        if let Some(tp) = g.tp.as_mut() {
            tp.broadcast(&Op::VmmPrepare { lane, keep_rows, want_rows, evict: evict.clone() })?;
        }
        for v in evict {
            pool.truncate(v, 0, st)?;
            crate::kv_vmm::EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
        pool.privatize_past(lane, keep_rows, st)?;
        if want_rows > 0 {
            pool.ensure(lane, want_rows)?;
        }
        Ok(true)
    };

    let mut dfw = df2.map(|d| d.new_work(g)).transpose()?;
    let mut df2_lanes = df2.map(|d| d.new_lanes_with_ctx(n_lanes, max_seq_len)).transpose()?;
    if df2_lanes.as_ref().is_some_and(|dls| dls.iter().any(|l| l.hidraft.is_some())) {
        g.ensure_hidraft(&mut ws, n_lanes, max_seq_len)?;
    }

    if g.can_graph() {
        let _ = g.precapture_graphs(&ws, &lanes)?;
    }

    let mut slots: Vec<Option<ActiveSlot>> = (0..n_lanes).map(|_| None).collect();
    let mut pending: VecDeque<WorkItem> = VecDeque::new();
    let mut prefix_cache = if prefix_on { Some(PrefixCache::new(n_lanes.max(16))) } else { None };
    let reprobe_cfg = crate::mtp_reprobe::ReProbeCfg::default();
    let eos = g.cfg.text.eos_token_ids.clone();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let mut closed = false;

    if let Some(rtx) = ready_tx.take() {
        let _ = rtx.send(Ok(()));
    }

    let loop_res: Result<()> = (|| {
        loop {
        crate::metrics::kv_publish((0..n_lanes).map(|i| {
            let u = if slots[i].is_some() { lanes[i].pos } else { 0 };
            (u, 0)
        }));
        let any_active = slots.iter().any(Option::is_some) || !pending.is_empty();
        if !any_active {
            if closed {
                break;
            }
            match rx.recv() {
                Ok(item) => pending.push_back(item),
                Err(_) => break,
            }
        }
        while !closed {
            match rx.try_recv() {
                Ok(item) => pending.push_back(item),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => { closed = true; break; }
            }
        }
        crate::thermal::pace();

        if let Some(pc) = prefix_cache.as_mut().filter(|p| !p.is_empty()) {
            let deficit = crate::prefix_pool::uma_pressure_deficit_live();
            if deficit > 0 {
                let ev = pc.evict_for_deficit(deficit);
                if !ev.is_empty() {
                    if let Some(tp) = g.tp.as_mut() {
                        let _ = tp.broadcast(&Op::SnapEvict { slots: ev });
                    }
                    crate::uma_mem::trim(&g.dev);
                }
            }
        }

        let sched_pol = crate::kelly_sched::sched_policy();
        let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
        let now = std::time::Instant::now();
        for lid in 0..n_lanes {
            if slots[lid].is_none() {
                if let Some(pick) = crate::kelly_sched::pick_admission_idx(
                    pending.len(),
                    sched_pol,
                    now,
                    |i| (pending[i].prompt.len(), pending[i].arrived),
                ) {
                    if let Some(item) = pending.remove(pick) {
                        let plen = item.prompt.len().max(1);
                        let end = item.prompt.len().saturating_sub(1);
                        let mut forked_reuse: Option<usize> = None;
                        if prefix_on && item.vl_key.is_empty() && slab.vmm_lazy() && end >= MUSE_FORK_MIN_REUSE {
                            let pool_best = prefix_cache.as_mut().and_then(|pc| pc.lookup(&item.prompt, "")).map_or(0, |(_, p)| p);
                            let swa_headroom = crate::muse_glimmer::model::SWA_RING_CAP.saturating_sub(513);
                            let mut best: Option<(usize, usize)> = None;
                            for src in 0..n_lanes {
                                if src == lid { continue; }
                                let Some(s) = slots[src].as_ref() else { continue };
                                if !s.item.vl_key.is_empty() || !matches!(s.phase, SlotPhase::Decode { .. }) { continue; }
                                let lim = s.item.prompt.len().min(end);
                                let lcp = item.prompt[..lim].iter().zip(&s.item.prompt[..lim]).take_while(|(a, b)| a == b).count();
                                if lcp < MUSE_FORK_MIN_REUSE || lcp < pool_best { continue; }
                                if lanes[src].pos < lcp || lanes[src].pos.saturating_sub(lcp) >= swa_headroom {
                                    continue;
                                }
                                let df2_ok = df2.as_ref().zip(df2_lanes.as_ref()).map_or(true, |(d, dls)| {
                                    let dh = DF2_RING_CAP.saturating_sub(d.cfg.sliding_window);
                                    dls[src].pos >= lcp && dls[src].pos.saturating_sub(lcp) < dh
                                });
                                if !df2_ok { continue; }
                                if best.map_or(true, |(br, _)| lcp > br) {
                                    best = Some((lcp, src));
                                }
                            }
                            if let Some((reuse, src)) = best {
                                let pool = slab.vmm_pool.as_ref().unwrap();
                                let need = pool.fork_pages_needed(src, lid, reuse, plen)?;
                                let free = pool.free_pages();
                                let mut evict = Vec::new();
                                let fits = if free >= need {
                                    true
                                } else {
                                    for v in muse_idle_victims(&slab, &slots, &[lid, src]) {
                                        evict.push(v);
                                        if free.saturating_add(pool.victims_pages_freed(&evict)?) >= need {
                                            break;
                                        }
                                    }
                                    free.saturating_add(pool.victims_pages_freed(&evict)?) >= need
                                };
                                if !fits {
                                    if slots.iter().any(Option::is_some) {
                                        crate::kv_vmm::WAITS.fetch_add(1, Ordering::Relaxed);
                                        pending.push_front(item);
                                        break;
                                    }
                                } else {
                                    let st = MuseKernels::global(&g.dev)?.stream.get();
                                    let copy_df2 = df2.is_some();
                                    if let Some(tp) = g.tp.as_mut() {
                                        tp.broadcast(&Op::VmmFork {
                                            src, dst: lid, reuse, want_rows: plen, evict: evict.clone(), copy_df2,
                                        })?;
                                    }
                                    for v in evict {
                                        pool.truncate(v, 0, st)?;
                                        crate::kv_vmm::EVICTIONS.fetch_add(1, Ordering::Relaxed);
                                    }
                                    let _ = slab.vmm_fork_from(&g.dev, src, lid, reuse, plen)?;
                                    lanes[lid].pos = reuse;
                                    if let (Some(d), Some(dls)) = (df2, df2_lanes.as_mut()) {
                                        let (src_ref, dst_mut) = if src < lid {
                                            let (a, b) = dls.split_at_mut(lid);
                                            (&a[src], &mut b[0])
                                        } else {
                                            let (a, b) = dls.split_at_mut(src);
                                            (&b[0], &mut a[lid])
                                        };
                                        d.copy_lane(src_ref, dst_mut, reuse)?;
                                    }
                                    if let Some(ref trk) = ws.hidraft {
                                        trk.copy_lane_means(st, src, lid)?;
                                    }
                                    pool.note_fork();
                                    forked_reuse = Some(reuse);
                                }
                            }
                        }
                        if forked_reuse.is_none() && slab.vmm_lazy() {
                            match muse_vmm_prepare(g, &slab, &slots, lid, 0, plen, &[lid]) {
                                Ok(true) => {}
                                Ok(false) if slots.iter().any(Option::is_some) => {
                                    crate::kv_vmm::WAITS.fetch_add(1, Ordering::Relaxed);
                                    pending.push_front(item);
                                    break;
                                }
                                Ok(false) => {
                                    let _ = item.tx.send(WorkerMsg::Err(anyhow::anyhow!("kv-vmm: pool exhausted ({plen} tokens)")));
                                    continue;
                                }
                                Err(e) => {
                                    let fatal = is_fatal_worker_err(g, &e);
                                    let _ = item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{e:#}")));
                                    if fatal {
                                        return Err(e);
                                    }
                                    continue;
                                }
                            }
                        }
                        let err_tx = item.tx.clone();
                        match admit_to_lane(
                            g,
                            df2,
                            lid,
                            &mut lanes[lid],
                            df2_lanes.as_mut().map(|v| &mut v[lid]),
                            &mut prefix_cache,
                            forked_reuse,
                            copy_span_on,
                            copy_rec.as_mut(),
                            &reprobe_cfg,
                            item,
                        ) {
                            Ok(act) => slots[lid] = Some(act),
                            Err(e) => {
                                crate::boot_report::warn(&format!("muse_glimmer lane {lid} admit failed: {e:#}"));
                                let fatal = is_fatal_worker_err(g, &e);
                                let _ = err_tx.send(WorkerMsg::Err(anyhow::anyhow!("{e:#}")));
                                if fatal {
                                    return Err(e);
                                }
                            }
                        }
                    }
                }
            }
        }

        let decode_active = slots
            .iter()
            .filter(|s| matches!(s.as_ref().map(|x| &x.phase), Some(SlotPhase::Decode { .. })))
            .count();
        let chunk_sz = crate::kelly_sched::prefill_chunk_size(chunk_mode, MAX_CHUNK, 512, decode_active);
        let pf_cands: Vec<(usize, usize, f64)> = (0..n_lanes)
            .filter_map(|lid| match slots[lid].as_ref() {
                Some(s) => match s.phase {
                    SlotPhase::Prefill { at } => Some((
                        lid,
                        s.item.prompt.len().saturating_sub(at),
                        now.saturating_duration_since(s.item.arrived).as_secs_f64(),
                    )),
                    SlotPhase::Decode { .. } => None,
                },
                None => None,
            })
            .collect();
        if let Some(lid) = crate::kelly_sched::pick_prefill_lane(&pf_cands, sched_pol) {
            let mut slot = slots[lid].take().unwrap();
            match step_prefill(
                g,
                &mut ws,
                df2,
                &mut dfw,
                tok_ref,
                lid,
                &mut lanes[lid],
                df2_lanes.as_mut().map(|v| &mut v[lid]),
                &mut slot,
                &mut prefix_cache,
                max_seq_len,
                chunk_sz,
                &eos,
                &mut prev_tokens,
            ) {
                Ok(true) => flush_slot_copy_rec(&mut slot, copy_rec.as_mut()),
                Ok(false) => slots[lid] = Some(slot),
                Err(e) => {
                    let fatal = is_fatal_worker_err(g, &e);
                    let _ = slot.item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{e:#}")));
                    if fatal {
                        return Err(e);
                    }
                }
            }
        }

        crate::metrics::kv_publish((0..n_lanes).map(|i| {
            let u = if slots[i].is_some() { lanes[i].pos } else { 0 };
            (u, 0)
        }));
        let mut dec_lids: Vec<usize> = (0..n_lanes)
            .filter(|&lid| matches!(slots[lid].as_ref().map(|s| &s.phase), Some(SlotPhase::Decode { .. })))
            .collect();
        if slab.vmm_lazy() && !dec_lids.is_empty() {
            let headroom = if dec_lids.len() == 1 { 256 } else { 32 };
            let mut keep_lids = Vec::with_capacity(dec_lids.len());
            for &lid in &dec_lids {
                let want = (lanes[lid].pos + headroom).min(max_seq_len);
                match muse_vmm_prepare(g, &slab, &slots, lid, lanes[lid].pos, want, &dec_lids) {
                    Ok(true) => keep_lids.push(lid),
                    Ok(false) => {
                        if let Some(mut s) = slots[lid].take() {
                            crate::kv_vmm::LENGTH_ENDS.fetch_add(1, Ordering::Relaxed);
                            let _ = s.item.tx.send(WorkerMsg::Done(s.stats));
                            flush_slot_copy_rec(&mut s, copy_rec.as_mut());
                        }
                    }
                    Err(e) => {
                        let fatal = is_fatal_worker_err(g, &e);
                        if let Some(s) = slots[lid].take() {
                            let _ = s.item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{e:#}")));
                        }
                        if fatal {
                            return Err(e);
                        }
                    }
                }
            }
            dec_lids = keep_lids;
        }

        if dec_lids.len() == 1 {
            let lid = dec_lids[0];
            let mut slot = slots[lid].take().unwrap();
            match step_single_decode(
                g,
                &mut ws,
                df2,
                &mut dfw,
                tok_ref,
                lid,
                &mut lanes[lid],
                df2_lanes.as_mut().map(|v| &mut v[lid]),
                &mut slot,
                max_seq_len,
                spec_on,
                copy_prefill_on,
                suffix_drafter_on,
                &reprobe_cfg,
                copy_rec.as_mut(),
                &eos,
                &mut prev_tokens,
            ) {
                Ok(true) => flush_slot_copy_rec(&mut slot, copy_rec.as_mut()),
                Ok(false) => slots[lid] = Some(slot),
                Err(e) => {
                    let fatal = is_fatal_worker_err(g, &e);
                    let _ = slot.item.tx.send(WorkerMsg::Err(anyhow::anyhow!("{e:#}")));
                    if fatal {
                        return Err(e);
                    }
                }
            }
        } else if dec_lids.len() >= 2 {
            let b = dec_lids.len().min(MAX_VERIFY);
            let batch_lids = &dec_lids[..b];
            let any_lp = batch_lids.iter().any(|&lid| slots[lid].as_ref().unwrap().item.logprobs.is_some());
            let stock_bf12 = g.cfg.pack_format == PackFormat::StockBf16;
            let max_w_batch = (MAX_VERIFY / b).saturating_sub(1).min(df2.map_or(0, |d| d.block - 1));
            let min_rem_headroom = batch_lids
                .iter()
                .map(|&lid| {
                    let s = slots[lid].as_ref().unwrap();
                    let kv_h = (max_seq_len - 1).saturating_sub(lanes[lid].pos);
                    let tok_h = s.item.max_new.saturating_sub(s.gen);
                    kv_h.min(tok_h)
                })
                .min()
                .unwrap_or(0);
            let all_want_spec = batch_lids.iter().all(|&lid| {
                let s = slots[lid].as_ref().unwrap();
                s.reprobe.phase != crate::mtp_reprobe::Phase::Off
            });
            let packed_w = if spec_on && !any_lp && b <= MAX_DF2_LANES && max_w_batch >= 3 && min_rem_headroom >= 4 && all_want_spec {
                let cap_lim = max_w_batch.min(min_rem_headroom - 1);
                let (acc_num, acc_den) = batch_lids.iter().fold((0.0f64, 0.0f64), |(an, ad), &lid| {
                    let s = slots[lid].as_ref().unwrap();
                    (an + s.df2_acc_num, ad + s.df2_acc_den)
                });
                select_df2_cap_for_batch(acc_num, acc_den, cap_lim, b, stock_bf12).max(3)
            } else {
                0usize
            };

            if packed_w >= 3 {
                if let (Some(d), Some(dw), Some(dls)) = (df2, dfw.as_mut(), df2_lanes.as_mut()) {
                    let t_round = std::time::Instant::now();
                    let r_per_lane = packed_w + 1;
                    let m_tot = b * r_per_lane;
                    let mut anchors = Vec::with_capacity(b);
                    let mut p0s = Vec::with_capacity(b);
                    let mut eff_temps = Vec::with_capacity(b);
                    let mut temps = Vec::with_capacity(b);
                    let mut top_ps = Vec::with_capacity(b);
                    let mut min_ps = Vec::with_capacity(b);
                    let mut top_ks = Vec::with_capacity(b);
                    let mut seeds = Vec::with_capacity(b);
                    let mut pos0s = Vec::with_capacity(b);
                    let mut rem_news = Vec::with_capacity(b);
                    for &lid in batch_lids {
                        let s = slots[lid].as_ref().unwrap();
                        let SlotPhase::Decode { tok, .. } = s.phase else { unreachable!() };
                        let p0 = lanes[lid].pos;
                        anchors.push(tok);
                        p0s.push(p0);
                        temps.push(s.item.temperature);
                        eff_temps.push(if s.item.top_k == 1 || s.item.top_p <= 1e-5 { 0.0 } else { s.item.temperature });
                        top_ps.push(s.item.top_p);
                        min_ps.push(s.item.min_p);
                        top_ks.push(s.item.top_k);
                        seeds.push(s.item.seed);
                        pos0s.push(p0 + 1);
                        rem_news.push(s.item.max_new.saturating_sub(s.gen));
                    }

                    let schema_nw = dw.schema_nw;
                    let has_any_schema = batch_lids.iter().any(|&lid| {
                        slots[lid]
                            .as_ref()
                            .unwrap()
                            .schema_guard
                            .as_ref()
                            .and_then(|sg| sg.current_bitset())
                            .is_some()
                    });
                    let schema_rows = if has_any_schema {
                        let mut flat = vec![u32::MAX; b * schema_nw];
                        for (i, &lid) in batch_lids.iter().enumerate() {
                            if let Some(bs) = slots[lid]
                                .as_ref()
                                .unwrap()
                                .schema_guard
                                .as_ref()
                                .and_then(|sg| sg.current_bitset())
                            {
                                flat[i * schema_nw..(i + 1) * schema_nw].copy_from_slice(&bs[..schema_nw]);
                            }
                        }
                        Some((flat, schema_nw))
                    } else {
                        None
                    };

                    if let Some(tp) = g.tp.as_mut() {
                        tp.broadcast(&Op::Df2DraftBatched {
                            lanes: batch_lids.to_vec(),
                            anchors: anchors.clone(),
                            p0s: p0s.clone(),
                            blk_len: r_per_lane,
                            cap: packed_w,
                            temps: eff_temps.clone(),
                            top_ps: top_ps.clone(),
                            seeds: seeds.clone(),
                            schema_rows: schema_rows.clone(),
                        })?;
                    }
                    let drs = d.draft_batched(
                        g,
                        &ws,
                        dw,
                        dls,
                        batch_lids,
                        &anchors,
                        &p0s,
                        r_per_lane,
                        packed_w,
                        &eff_temps,
                        &top_ps,
                        &seeds,
                        schema_rows.as_ref().map(|(v, nw)| (v.as_slice(), *nw)),
                    )?;

                    let mut v_ids = Vec::with_capacity(m_tot);
                    let mut q_cands = Vec::with_capacity(b);
                    let mut ban_pairs = Vec::new();
                    let mut row_bitsets: Vec<Option<Arc<Vec<u32>>>> = Vec::with_capacity(m_tot);
                    for (i, &lid) in batch_lids.iter().enumerate() {
                        let s = slots[lid].as_ref().unwrap();
                        let row0 = i * r_per_lane;
                        v_ids.push(anchors[i]);
                        v_ids.extend_from_slice(&drs[i].toks);
                        if !s.item.enable_thinking {
                            let mut hg = s.header_guard_active;
                            for r in 0..r_per_lane {
                                let t_r = v_ids[row0 + r];
                                if t_r == TOK_MESSAGE {
                                    hg = false;
                                } else if t_r == TOK_EOM || t_r == TOK_START {
                                    hg = true;
                                }
                                push_header_ban(hg, t_r, (row0 + r) as i32, &mut ban_pairs);
                            }
                        }
                        if let Some(ref sg) = s.schema_guard {
                            let mut sim = sg.clone();
                            row_bitsets.push(sim.current_bitset());
                            for &dt in &drs[i].toks {
                                sim.step(dt, tok_ref);
                                row_bitsets.push(sim.current_bitset());
                            }
                        } else {
                            for _ in 0..r_per_lane {
                                row_bitsets.push(None);
                            }
                        }
                        let q_opt = if eff_temps[i] > 1e-5 { Some(drs[i].q_cands.clone()) } else { None };
                        q_cands.push(q_opt);
                    }
                    let pen_specs: Vec<(&[u32], &[u32], f32, f32, f32)> = batch_lids
                        .iter()
                        .enumerate()
                        .map(|(i, &lid)| {
                            let s = slots[lid].as_ref().unwrap();
                            let r0 = i * r_per_lane;
                            (
                                s.gen_toks.as_slice(),
                                &v_ids[r0..r0 + r_per_lane],
                                s.item.repetition_penalty,
                                s.item.frequency_penalty,
                                s.item.presence_penalty,
                            )
                        })
                        .collect();
                    let pen = crate::sampler::build_sparse_penalties(&pen_specs);
                    let schema_mask = crate::json_schema::pack_row_bitsets(&row_bitsets, g.cfg.text.vocab_size)
                        .map(|(w, f, nw)| (w, nw, f));

                    if let Some(tp) = g.tp.as_mut() {
                        tp.broadcast(&Op::VerifyBatchedPackedAndCommit {
                            lanes: batch_lids.to_vec(),
                            p0s: p0s.clone(),
                            ids: v_ids.clone(),
                            r_per_lane,
                            q_cands: q_cands.clone(),
                            temps: temps.clone(),
                            top_ps: top_ps.clone(),
                            min_ps: min_ps.clone(),
                            top_ks: top_ks.clone(),
                            seeds: seeds.clone(),
                            pos0s: pos0s.clone(),
                            rem_news: rem_news.clone(),
                            pen: pen.clone(),
                            schema_mask: schema_mask.clone(),
                            ban_pairs: ban_pairs.clone(),
                        })?;
                    }
                    let (outs, verify_captured) = g.verify_batched_packed_and_commit(
                        &mut ws,
                        &mut lanes,
                        batch_lids,
                        &p0s,
                        &v_ids,
                        r_per_lane,
                        &q_cands,
                        &temps,
                        &top_ps,
                        &min_ps,
                        &top_ks,
                        &seeds,
                        &pos0s,
                        &rem_news,
                        pen.as_ref(),
                        schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
                        &ban_pairs,
                    )?;

                    let mut slices = Vec::with_capacity(b);
                    for (i, &lid) in batch_lids.iter().enumerate() {
                        let kept = lanes[lid].pos.saturating_sub(p0s[i]).max(1);
                        slices.push((lid, i * r_per_lane, kept, p0s[i]));
                    }
                    if let Some(tp) = g.tp.as_mut() {
                        tp.broadcast(&Op::Df2CommitCtxSlices { slices: slices.clone() })?;
                    }
                    d.commit_ctx_batched_slices(&ws, dw, dls, &slices)?;

                    let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
                    let captured = verify_captured || drs.iter().any(|x| x.captured_graph);
                    let mut tot_drafted = 0u64;
                    let mut tot_accepted = 0u64;
                    let mut tot_emitted = 0u64;

                    for (i, &lid) in batch_lids.iter().enumerate() {
                        let mut s = slots[lid].take().unwrap();
                        let out = &outs[i];
                        for &t_em in &out.emitted {
                            s.update_header_guard(t_em);
                        }
                        let mut client_gone = false;
                        let mut actual_emitted = 0usize;
                        for &t_out in &out.emitted {
                            let t_f = crate::think_budget::filter_tok(&mut s.think_budget, t_out);
                            if let Some(sg) = s.schema_guard.as_mut() {
                                sg.step(t_f, tok_ref);
                            }
                            if s.item.tx.send(WorkerMsg::Token(t_f)).is_err() {
                                client_gone = true;
                                break;
                            }
                            s.gen += 1;
                            actual_emitted += 1;
                        }
                        s.stats.rounds += 1;
                        s.stats.drafted += out.drafted;
                        s.stats.accepted += out.accepted;
                        let obs_num = out.accepted as f64;
                        let obs_den = (out.accepted + usize::from(out.accepted < out.drafted)) as f64;
                        if s.df2_acc_den <= 1e-9 {
                            s.df2_acc_num = obs_num;
                            s.df2_acc_den = obs_den.max(1e-6);
                        } else {
                            s.df2_acc_num = 0.75 * s.df2_acc_num + 0.25 * obs_num;
                            s.df2_acc_den = 0.75 * s.df2_acc_den + 0.25 * obs_den;
                        }
                        tot_drafted += out.drafted as u64;
                        tot_accepted += out.accepted as u64;
                        tot_emitted += actual_emitted.max(1) as u64;
                        s.gen_toks.extend_from_slice(&out.emitted);
                        if let Some(cs) = s.copy_span.as_mut() {
                            cs.commit(None, out.accepted, &out.emitted);
                        }
                        if let SlotPhase::Decode { tok, copypf_rung } = &mut s.phase {
                            *tok = out.bonus;
                            *copypf_rung = 0;
                        }
                        let eos_done = out.emitted.last().is_some_and(|&t| is_stop_token(t, &eos))
                            && crate::request_opts::eos_stop_allowed(s.gen.saturating_sub(1), s.item.min_tokens, s.item.ignore_eos);
                        if client_gone || eos_done || s.gen >= s.item.max_new || lanes[lid].pos + 1 >= max_seq_len {
                            let _ = s.item.tx.send(WorkerMsg::Done(s.stats));
                            flush_slot_copy_rec(&mut s, copy_rec.as_mut());
                        } else {
                            slots[lid] = Some(s);
                        }
                    }
                    m::add(&m::DFLASH2_ROUNDS, b as u64);
                    m::add(&m::DFLASH2_DRAFTED, tot_drafted);
                    m::add(&m::DFLASH2_ACCEPTED, tot_accepted);
                    m::add(&m::DFLASH2_EMITTED, tot_emitted);
                    if !captured {
                        crate::tel::note_step_ms(round_ms as f32);
                    }
                    crate::tel::publish_df2(
                        m::DFLASH2_ROUNDS.load(Ordering::Relaxed),
                        m::DFLASH2_DRAFTED.load(Ordering::Relaxed),
                        m::DFLASH2_ACCEPTED.load(Ordering::Relaxed),
                        m::DFLASH2_EMITTED.load(Ordering::Relaxed),
                    );
                    continue;
                }
            }

            let mut p0s = Vec::with_capacity(b);
            let mut ids = Vec::with_capacity(b);
            let mut temps = Vec::with_capacity(b);
            let mut top_ps = Vec::with_capacity(b);
            let mut min_ps = Vec::with_capacity(b);
            let mut top_ks = Vec::with_capacity(b);
            let mut seeds = Vec::with_capacity(b);
            let mut pen_specs: Vec<(&[u32], [u32; 1], f32, f32, f32)> = Vec::with_capacity(b);
            let mut row_bitsets = Vec::with_capacity(b);

            for &lid in batch_lids {
                let s = slots[lid].as_ref().unwrap();
                let SlotPhase::Decode { tok, .. } = s.phase else { unreachable!() };
                p0s.push(lanes[lid].pos);
                ids.push(tok);
                temps.push(s.item.temperature);
                top_ps.push(s.item.top_p);
                min_ps.push(s.item.min_p);
                top_ks.push(s.item.top_k);
                seeds.push(s.item.seed);
                pen_specs.push((
                    &s.gen_toks,
                    [tok],
                    s.item.repetition_penalty,
                    s.item.frequency_penalty,
                    s.item.presence_penalty,
                ));
                row_bitsets.push(s.schema_guard.as_ref().and_then(|sg| sg.current_bitset()));
            }
            let pen_refs: Vec<(&[u32], &[u32], f32, f32, f32)> = pen_specs
                .iter()
                .map(|(gt, tk, rp, fp, pp)| (*gt, tk.as_slice(), *rp, *fp, *pp))
                .collect();
            let pen = crate::sampler::build_sparse_penalties(&pen_refs);
            let schema_mask = crate::json_schema::pack_row_bitsets(&row_bitsets, g.cfg.text.vocab_size)
                .map(|(w, f, nw)| (w, nw, f));

            let mut ban_pairs = Vec::new();
            for (r, &lid) in batch_lids.iter().enumerate() {
                let s = slots[lid].as_ref().unwrap();
                let SlotPhase::Decode { tok, .. } = s.phase else { unreachable!() };
                push_header_ban(s.header_guard_active, tok, r as i32, &mut ban_pairs);
            }
            if let Some(tp) = g.tp.as_mut() {
                tp.broadcast(&Op::ForwardBatched {
                    lanes: batch_lids.to_vec(),
                    p0s: p0s.clone(),
                    ids: ids.clone(),
                    temps: temps.clone(),
                    top_ps: top_ps.clone(),
                    min_ps: min_ps.clone(),
                    top_ks: top_ks.clone(),
                    seeds: seeds.clone(),
                    pen: pen.clone(),
                    schema_mask: schema_mask.clone(),
                    ban_pairs: ban_pairs.clone(),
                })?;
            }
            let next_toks = g.forward_lanes_batched_opts(
                &mut ws,
                &mut lanes,
                batch_lids,
                &ids,
                &temps,
                &top_ps,
                &min_ps,
                &top_ks,
                &seeds,
                pen.as_ref(),
                schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
                &ban_pairs,
            )?;

            if let (Some(d), Some(dw), Some(dls)) = (df2, dfw.as_mut(), df2_lanes.as_mut()) {
                let slices: Vec<(usize, usize, usize, usize)> = batch_lids
                    .iter()
                    .zip(&p0s)
                    .enumerate()
                    .map(|(r, (&lid, &p0))| (lid, r, 1, p0))
                    .collect();
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::Df2CommitCtxBatched { lanes: batch_lids.to_vec(), p0s: p0s.clone() })?;
                }
                d.commit_ctx_batched_slices(&ws, dw, dls, &slices)?;
            }

            let any_lp = batch_lids.iter().any(|&lid| slots[lid].as_ref().unwrap().item.logprobs.is_some());
            let batch_full_logits: Option<Vec<f32>> = if any_lp {
                if let Some(tp) = g.tp.as_mut() {
                    tp.broadcast(&Op::GatherFullLogits { m: b })?;
                }
                Some(g.gather_full_logits_rows(&ws, b)?)
            } else {
                None
            };
            let v_tot = g.cfg.text.vocab_size;

            for (r, &lid) in batch_lids.iter().enumerate() {
                let mut s = slots[lid].take().unwrap();
                let next_tok = crate::think_budget::filter_tok(&mut s.think_budget, next_toks[r]);
                s.update_header_guard(next_tok);
                let lp_opt = s.item.logprobs.and_then(|top_n| {
                    batch_full_logits.as_ref().map(|fl| {
                        crate::request_opts::compute_token_logprob_f32(&fl[r * v_tot..(r + 1) * v_tot], next_tok, top_n as usize)
                    })
                });
                if let Some(sg) = s.schema_guard.as_mut() {
                    sg.step(next_tok, tok_ref);
                }
                s.gen_toks.push(next_tok);
                if let Some(cs) = s.copy_span.as_mut() {
                    cs.commit(None, 0, &[next_tok]);
                }
                let client_gone = if let Some(lp) = lp_opt {
                    s.item.tx.send(WorkerMsg::Logprob(lp)).is_err() || s.item.tx.send(WorkerMsg::Token(next_tok)).is_err()
                } else {
                    s.item.tx.send(WorkerMsg::Token(next_tok)).is_err()
                };
                s.gen += 1;
                if let SlotPhase::Decode { tok, .. } = &mut s.phase {
                    *tok = next_tok;
                }
                if client_gone
                    || (is_stop_token(next_tok, &eos) && crate::request_opts::eos_stop_allowed(s.gen - 1, s.item.min_tokens, s.item.ignore_eos))
                    || s.gen >= s.item.max_new
                    || lanes[lid].pos + 1 >= max_seq_len
                {
                    let _ = s.item.tx.send(WorkerMsg::Done(s.stats));
                    flush_slot_copy_rec(&mut s, copy_rec.as_mut());
                    } else {
                        slots[lid] = Some(s);
                    }
                }
            }
        }
        #[allow(unreachable_code)]
        Ok(())
    })();

    if let Err(e) = loop_res {
        let msg = format!("{e:#}");
        abort_pending_and_slots(&mut slots, &mut pending, &msg);
        while let Ok(item) = rx.try_recv() {
            let _ = item.tx.send(WorkerMsg::Err(anyhow::anyhow!("error: engine stopped (fatal GPU error: {msg})")));
        }
        return Err(e);
    }

    if let Some(tp) = g.tp.as_mut() {
        let _ = tp.broadcast(&Op::Shutdown);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{abort_pending_and_slots, select_df2_cap, select_df2_cap_for_batch, WorkerMsg};
    use std::collections::VecDeque;
    use std::sync::mpsc;

    #[test]
    fn df2_cap_selector_scales_with_acceptance() {
        assert_eq!(select_df2_cap(0.25, 1.0, 15, false), 3);
        assert_eq!(select_df2_cap(0.45, 1.0, 15, false), 7);
        assert_eq!(select_df2_cap(0.70, 1.0, 15, false), 15);
        assert_eq!(select_df2_cap(0.92, 1.0, 6, false), 6);
        assert_eq!(select_df2_cap_for_batch(0.68, 1.0, 7, 4, false), 5);
        assert_eq!(select_df2_cap_for_batch(0.75, 1.0, 7, 4, false), 7);
        assert_eq!(select_df2_cap_for_batch(0.80, 1.0, 7, 4, false), 7);
        assert_eq!(select_df2_cap_for_batch(0.55, 1.0, 7, 4, true), 7);
        assert_eq!(select_df2_cap_for_batch(0.80, 1.0, 5, 5, false), 5);
        assert_eq!(select_df2_cap_for_batch(0.80, 1.0, 4, 6, false), 4);
    }

    #[test]
    fn sticky_cuda_errors_trigger_worker_abort_not_retry() {
        assert!(crate::server::sticky_cuda_error(&anyhow::anyhow!(
            "sync: DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")"
        )));
        assert!(crate::server::sticky_cuda_error(&anyhow::anyhow!(
            "cuGraphLaunch: CUDA_ERROR_LAUNCH_FAILED"
        )));
        assert!(!crate::server::sticky_cuda_error(&anyhow::anyhow!(
            "kv-vmm: pool exhausted (need 26 pages, 0 free)"
        )));

        let (tx, rx) = mpsc::channel();
        let item = super::WorkItem {
            prompt: vec![1, 2, 3],
            vis_embs: vec![],
            vis_rows: vec![],
            vl_key: String::new(),
            prompt_ends_with_user_header: true,
            eos: vec![],
            max_new: 8,
            min_tokens: 0,
            ignore_eos: false,
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 64,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 1,
            enable_thinking: true,
            think_budget: None,
            schema: None,
            logprobs: None,
            arrived: std::time::Instant::now(),
            tx,
            logprobs_sink: None,
        };
        let mut slots = vec![None];
        let mut pending = VecDeque::from([item]);
        let prev = crate::server::ENGINE_STATE.load(std::sync::atomic::Ordering::Acquire);
        abort_pending_and_slots(&mut slots, &mut pending, "CUDA_ERROR_ILLEGAL_ADDRESS");
        crate::server::ENGINE_STATE.store(prev, std::sync::atomic::Ordering::Release);
        assert!(pending.is_empty());
        match rx.try_recv() {
            Ok(WorkerMsg::Err(e)) => assert!(e.to_string().contains("CUDA_ERROR_ILLEGAL_ADDRESS")),
            other => panic!("expected WorkerMsg::Err, got {}", match other { Ok(_) => "other msg", Err(_) => "closed" }),
        }
    }
}
