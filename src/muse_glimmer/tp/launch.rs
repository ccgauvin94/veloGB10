//! Head / node bring-up for a `MuseGlimmer` Velo-Fabric TP session (`--tp 2|3|4|6|8`).

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::gpu::weights::StockWeightMode;
use crate::muse_glimmer::gpu::MuseKernels;
use crate::muse_glimmer::model::{GpuModel, KvMode, Lane};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "muse-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else { return Ok(None) };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        v.push(if p.contains(':') {
            p.parse().with_context(|| format!("--nodes {p}"))?
        } else {
            std::net::SocketAddr::new(p.parse().with_context(|| format!("--nodes {p}"))?, 29500)
        });
    }
    Ok(Some(v))
}

pub struct HeadBoot {
    pub model: GpuModel,
    pub world: usize,
    pub describe: String,
}

pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    stock_mode: StockWeightMode,
    kv_mode: KvMode,
    tap_layers: Vec<usize>,
    stage_cache: bool,
) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8), "muse_glimmer TP: --tp 2, 3, 4, 6, or 8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    if let Ok(su) = crate::muse_glimmer::serve::setup(args, &dir_abs.to_string_lossy()) {
        if let Some(dd) = su.draft_dir {
            let dd_abs = std::fs::canonicalize(&dd)
                .with_context(|| format!("--draft-dir {}", dd.display()))?;
            tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
        }
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "muse_glimmer TP={world}: shipping per-rank shards of {} via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "muse_glimmer TP={world}: {} node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
    let _ = MuseKernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx)?;
    watch.disarm(&streams);

    let cfg = MuseGlimmerConfig::load(&dir_abs)?;
    let rank = Rank::new(0, world, &cfg)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut model = GpuModel::load(&dir_abs, dev.clone(), rank, stock_mode, kv_mode, None, tap_layers, None, stage_cache)?;
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    model.set_tp(Some(TpRank::new(&dev, x, Some(streams))?));
    Ok(HeadBoot { model, world, describe })
}

pub fn run_node(
    tpc: &crate::tp::TpConfig,
    dir: &Path,
    head_ip: std::net::IpAddr,
    mut stream: std::net::TcpStream,
) -> Result<()> {
    crate::net::set_head_liveness(&stream);
    let fail = |s: &mut std::net::TcpStream, e: anyhow::Error| -> anyhow::Error {
        crate::cluster::node_report_failure(s, &format!("{e:#}"));
        e
    };
    let Some(j) = tpc.exl3_mode.strip_prefix(SERVE_PREFIX) else {
        return Err(fail(&mut stream, anyhow::anyhow!("muse node: unknown program '{}'", tpc.exl3_mode)));
    };
    let mut argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    if !tpc.df2_draft_dir.is_empty() {
        let mut replaced = false;
        let mut idx = 0;
        while idx < argv.len() {
            if argv[idx] == "--draft-dir" && idx + 1 < argv.len() {
                argv[idx + 1] = tpc.df2_draft_dir.clone();
                replaced = true;
                idx += 2;
            } else if argv[idx].starts_with("--draft-dir=") {
                argv[idx] = format!("--draft-dir={}", tpc.df2_draft_dir);
                replaced = true;
                idx += 1;
            } else {
                idx += 1;
            }
        }
        if !replaced {
            argv.push("--draft-dir".into());
            argv.push(tpc.df2_draft_dir.clone());
        }
    }
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::muse_glimmer::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = MuseKernels::global(&dev) {
        return Err(fail(&mut stream, e.context("muse node PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("muse node RDMA bring-up failed"))),
    };
    let init = (|| -> Result<(GpuModel, crate::muse_glimmer::model::Work, Vec<Lane>, Option<(crate::muse_glimmer::dflash2::MuseDFlash2, crate::muse_glimmer::dflash2::Df2Work, Vec<crate::muse_glimmer::dflash2::Df2Lane>)>)> {
        let x = Xport::attach(&dev, ctx)?;
        let cfg = MuseGlimmerConfig::load(dir)?;
        let rank = Rank::new(x.rank, x.world, &cfg)?;
        crate::boot_report::notice(&format!("muse-node: {}; pack {}", rank.describe(), dir.display()));
        let mut g = GpuModel::load(dir, dev.clone(), rank, su.stock_mode, su.kv_mode, None, Vec::new(), None, su.stage_cache)?;
        g.set_tp(Some(TpRank::new(&dev, x, None)?));
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(g.kv_heads_uniform());
        let df2_loaded = if let Some(dd) = su.draft_dir.as_deref() {
            ensure!(dd.exists(), "muse-node: --draft-dir {} missing on node", dd.display());
            let df2 = crate::muse_glimmer::dflash2::MuseDFlash2::load(dd, &g, su.df2_weight_mode)?;
            g.tap_layers = df2.cfg.target_layer_ids.clone();
            Some(df2)
        } else {
            None
        };
        let boot_bytes = g.boot_lanes_bytes(su.lanes, su.settings.max_seq_len, true)
            + df2_loaded.as_ref().map_or(0, |d| d.estimate_lanes_bytes(su.lanes, su.settings.max_seq_len));
        crate::memwatch::check_boot_kv_fit(
            "muse-node",
            su.lanes,
            su.settings.max_seq_len,
            boot_bytes,
            crate::memwatch::default_boot_headroom_bytes(false),
        )?;
        let df2_state = if let Some(df2) = df2_loaded {
            let dfw = df2.new_work(&g)?;
            let dfl = df2.new_lanes_with_ctx(su.lanes, su.settings.max_seq_len)?;
            Some((df2, dfw, dfl))
        } else {
            None
        };
        let mut ws = g.new_work(crate::muse_glimmer::model::MAX_CHUNK)?;
        if df2_state.as_ref().is_some_and(|(_, _, dfl)| dfl.iter().any(|l| l.hidraft.is_some())) {
            g.ensure_hidraft(&mut ws, su.lanes, su.settings.max_seq_len)?;
        }
        let lanes = g.new_lanes_vmm(su.lanes, su.settings.max_seq_len, true)?;
        Ok((g, ws, lanes, df2_state))
    })();
    let (g, mut ws, mut lanes, mut df2_state) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::boot_report::notice(&format!(
        "muse-node rank {}: Ready ({} lanes x {} ctx, kv={}) — replaying head",
        g.rank.rank,
        su.lanes,
        su.settings.max_seq_len,
        g.kv_mode.label()
    ));
    node_loop(&g, &mut ws, &mut lanes, &mut df2_state, &mut stream)
}

fn node_loop(
    g: &GpuModel,
    ws: &mut crate::muse_glimmer::model::Work,
    lanes: &mut [Lane],
    df2_state: &mut Option<(crate::muse_glimmer::dflash2::MuseDFlash2, crate::muse_glimmer::dflash2::Df2Work, Vec<crate::muse_glimmer::dflash2::Df2Lane>)>,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    crate::kv_vmm::note_tp_role();
    crate::thermal::start();
    crate::cpu_affinity::ensure_worker_mask(&[5]);
    let _ = crate::net::pin_thread(5);
    let mut snaps: Vec<Option<crate::muse_glimmer::model::prefix::Snap>> = (0..lanes.len().max(16)).map(|_| None).collect();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let k = MuseKernels::global(&g.dev)?;
    let tp = g.tp.as_ref().context("muse node missing TpRank")?;
    loop {
        let op: Op = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("control stream from head closed")),
        };
        crate::thermal::pace();
        match op {
            Op::Forward { lane, p0, ids, need_logits, vis_splice, record_taps } => {
                lanes[lane].pos = p0;
                if p0 == 0 {
                    g.reset_lane(&mut lanes[lane])?;
                }
                let vis_ref = vis_splice.as_ref().map(|(e, r)| (e.as_slice(), r.as_slice()));
                g.forward_tokens_with_vision_opts(ws, &mut lanes[lane], &ids, vis_ref, need_logits, false, record_taps)?;
            }
            Op::ForwardBatched { lanes: lids, p0s, ids, temps, top_ps, min_ps, top_ks, seeds, pen, schema_mask, ban_pairs } => {
                for (&lid, &p0) in lids.iter().zip(&p0s) {
                    lanes[lid].pos = p0;
                }
                let _ = g.forward_lanes_batched_opts(
                    ws,
                    lanes,
                    &lids,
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
            }
            Op::VerifyAndCommit { lane, p0, ids, q_cands, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen, schema_mask, ban_pairs } => {
                let _ = g.verify_and_commit_opts(
                    ws,
                    &mut lanes[lane],
                    p0,
                    &ids,
                    q_cands.as_deref(),
                    temperature,
                    top_p,
                    min_p,
                    top_k,
                    seed,
                    pos0,
                    rem_new,
                    pen.as_ref(),
                    schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
                    &ban_pairs,
                )?;
            }
            Op::VerifyBatchedPackedAndCommit {
                lanes: lids,
                p0s,
                ids,
                r_per_lane,
                q_cands,
                temps,
                top_ps,
                min_ps,
                top_ks,
                seeds,
                pos0s,
                rem_news,
                pen,
                schema_mask,
                ban_pairs,
            } => {
                let _ = g.verify_batched_packed_and_commit(
                    ws,
                    lanes,
                    &lids,
                    &p0s,
                    &ids,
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
            }
            Op::Df2CommitCtx { lane, rows, p0 } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    df2.commit_ctx(ws, dfw, &mut dfl[lane], rows, p0)?;
                }
            }
            Op::Df2CommitCtxBatched { lanes: lids, p0s } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    let slices: Vec<(usize, usize, usize, usize)> = lids
                        .iter()
                        .zip(&p0s)
                        .enumerate()
                        .map(|(r, (&lid, &p0))| (lid, r, 1, p0))
                        .collect();
                    df2.commit_ctx_batched_slices(ws, dfw, dfl, &slices)?;
                }
            }
            Op::Df2CommitCtxSlices { slices } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    df2.commit_ctx_batched_slices(ws, dfw, dfl, &slices)?;
                }
            }
            Op::Df2Draft { lane, anchor, p0, cap, temperature, top_p, seed, schema_row0 } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    let _ = df2.draft_opts(
                        g,
                        ws,
                        dfw,
                        &mut dfl[lane],
                        anchor,
                        p0,
                        cap,
                        temperature,
                        top_p,
                        seed,
                        schema_row0.as_deref(),
                    )?;
                }
            }
            Op::Df2DraftBatched { lanes: lids, anchors, p0s, blk_len, cap, temps, top_ps, seeds, schema_rows } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    let sr = schema_rows.as_ref().map(|(v, nw)| (v.as_slice(), *nw));
                    let _ = df2.draft_batched(
                        g, ws, dfw, dfl, &lids, &anchors, &p0s, blk_len, cap, &temps, &top_ps, &seeds, sr,
                    )?;
                }
            }
            Op::Df2Reset { lane } => {
                if let Some((_, _, dfl)) = df2_state.as_mut() {
                    dfl[lane].pos = 0;
                    if let Some(ref mut hd) = dfl[lane].hidraft {
                        hd.reset_lane(0);
                    }
                }
            }
            Op::CopyPfVerifyAndCommit { lane, p0, ids, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen } => {
                let _ = g.copypf_verify_and_commit(
                    ws,
                    &mut lanes[lane],
                    p0,
                    &ids,
                    temperature,
                    top_p,
                    min_p,
                    top_k,
                    seed,
                    pos0,
                    rem_new,
                    pen.as_ref(),
                )?;
            }
            Op::ApplyPenalties(sp) => {
                g.apply_penalties_sparse(ws, &sp)?;
            }
            Op::BanTokens(pairs) => {
                g.ban_tokens_rows(ws, &pairs)?;
            }
            Op::ApplySchemaMask { rows, words, nw, flags } => {
                g.apply_schema_mask(ws, rows, &words, nw, &flags)?;
            }
            Op::CollectLogprob { row, chosen, top_n } => {
                let _ = g.collect_logprob_row(ws, row, chosen, top_n)?;
            }
            Op::Sample { temperature, top_p, min_p, top_k, seed, pos0, prev_check } => {
                ensure!(
                    prev_check == prev_tokens,
                    "MUSE TP LOCKSTEP BROKEN: head={prev_check:?} vs rank {}={prev_tokens:?}",
                    g.rank.rank
                );
                let tok = g.sample_last_row(ws, temperature, top_p, min_p, top_k, seed, pos0)?;
                prev_tokens = vec![tok];
            }
            Op::SnapSave { lane, slot, pos, row_start, parent_slot } => {
                lanes[lane].pos = pos;
                if slot >= snaps.len() {
                    snaps.resize_with(slot + 1, || None);
                }
                let mut sn = crate::muse_glimmer::model::prefix::Snap::capture_from(&g.dev, k, &lanes[lane], pos, row_start, parent_slot)?;
                if let Some((df2, _, dfl)) = df2_state.as_mut() {
                    dfl[lane].pos = pos;
                    let mut ds = df2.new_snap()?;
                    df2.snap_save(&dfl[lane], &mut ds)?;
                    sn.df2 = Some(ds);
                }
                snaps[slot] = Some(sn);
            }
            Op::SnapRestore { lane, slot, pos, parts } => {
                let leaf = snaps.get(slot).and_then(|x| x.as_ref()).context("prefix restore before save on node")?;
                if parts.is_empty() {
                    leaf.restore(k, &mut lanes[lane], pos)?;
                } else {
                    let mut chain: Vec<(&crate::muse_glimmer::model::prefix::Snap, usize, usize)> = Vec::with_capacity(parts.len());
                    for &(pslot, lo, hi) in &parts {
                        let ps = snaps.get(pslot).and_then(|x| x.as_ref()).context("prefix ancestor missing on node")?;
                        chain.push((ps, lo, hi));
                    }
                    g.snap_restore_chain(&mut lanes[lane], &chain, leaf, pos)?;
                }
                if let (Some((df2, _, dfl)), Some(ds)) = (df2_state.as_mut(), leaf.df2.as_ref()) {
                    df2.snap_restore(&mut dfl[lane], ds, pos)?;
                }
            }
            Op::SnapEvict { slots } => {
                let mut dropped = false;
                for slot in slots {
                    if let Some(entry) = snaps.get_mut(slot) {
                        if entry.take().is_some() {
                            dropped = true;
                        }
                    }
                }
                if dropped {
                    crate::uma_mem::trim(&g.dev);
                }
            }
            Op::LogitsFromLastHidden { lane } => {
                g.logits_from_last_hidden(ws, &lanes[lane])?;
            }
            Op::GatherFullLogits { m } => {
                let _ = g.gather_full_logits_rows(ws, m)?;
            }
            Op::VmmBootAgree { digest } => {
                let mine = lanes.first().map_or(0, |l| l.slab.vmm_boot_digest());
                ensure!(
                    mine == digest,
                    "MUSE TP KV-VMM BOOT MISMATCH: head digest={digest:#018x}, rank {} digest={mine:#018x}",
                    g.rank.rank
                );
            }
            Op::VmmPrepare { lane, keep_rows, want_rows, evict } => {
                if let Some(pool) = lanes.first().and_then(|l| l.slab.vmm_pool.as_ref()) {
                    let st = k.stream.get();
                    for v in evict {
                        pool.truncate(v, 0, st)?;
                    }
                    pool.privatize_past(lane, keep_rows, st)?;
                    if want_rows > 0 {
                        pool.ensure(lane, want_rows)?;
                    }
                }
            }
            Op::VmmFork { src, dst, reuse, want_rows, evict, copy_df2 } => {
                let slab = std::sync::Arc::clone(&lanes[dst].slab);
                if let Some(pool) = slab.vmm_pool.as_ref() {
                    let st = k.stream.get();
                    for v in evict {
                        pool.truncate(v, 0, st)?;
                    }
                }
                let _ = slab.vmm_fork_from(&g.dev, src, dst, reuse, want_rows)?;
                lanes[dst].pos = reuse;
                if copy_df2 {
                    if let Some((df2, _, dfl)) = df2_state.as_mut() {
                        let (src_ref, dst_mut) = if src < dst {
                            let (a, b) = dfl.split_at_mut(dst);
                            (&a[src], &mut b[0])
                        } else {
                            let (a, b) = dfl.split_at_mut(src);
                            (&b[0], &mut a[dst])
                        };
                        df2.copy_lane(src_ref, dst_mut, reuse)?;
                    }
                    if let Some(ref trk) = ws.hidraft {
                        trk.copy_lane_means(k.stream.get(), src, dst)?;
                    }
                }
            }
            Op::Shutdown => return Ok(()),
        }
        tp.x.check("muse node loop")?;
    }
}
