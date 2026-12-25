//! Head / node bring-up for a Ling-3.2 Velo-Fabric TP session (`--tp 2|3|4|6|8`).
//!
//! Head: `--server --model-dir <pack> --tp 2|3|4|6|8 [--nodes ip[:port],..]` (ships per-rank shards
//! automatically via `ShardFormat::Ling32` content-addressed blob cache!).
//! Peer nodes: plain zero-config `--node --port 29500`.

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::ling32::config::Ling32Config;
use crate::ling32::model::{GpuModel, Lane};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "ling32-serve:";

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

/// Head bring-up: ship per-rank shards, establish Velo-Fabric RDMA link, load rank 0, wait for peer Ready.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8), "ling32 TP: --tp 2, 3, 4, 6, or 8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "ling32 TP={world}: shipping per-rank shards of {} via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "ling32 TP={world}: {} node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
    // Preload PTX modules BEFORE RDMA TCP handshake so cold JIT never stalls QPs.
    let _ = crate::ling32::gpu::Ling32Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx)?;
    watch.disarm(&streams);

    let cfg = Ling32Config::load(&dir_abs)?;
    let rank = Rank::new(0, world, &cfg)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut model = GpuModel::load_rank(&dir_abs, &dev, Some(rank))?;
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    model.tp = Some(TpRank::new(&dev, x, Some(streams))?);
    Ok(HeadBoot { model, world, describe })
}

/// Zero-config node entry (dispatched by `src/cli/tp_cluster.rs` when `tpc.exl3_mode` starts with `ling32-`).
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
        return Err(fail(&mut stream, anyhow::anyhow!("ling32 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::ling32::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = crate::ling32::gpu::Ling32Kernels::global(&dev) {
        return Err(fail(&mut stream, e.context("ling32 node PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("ling32 node RDMA bring-up failed"))),
    };
    let init = (|| -> Result<(GpuModel, crate::ling32::model::Work, Vec<Lane>, Option<crate::kv_vmm::planes::PlanePool>)> {
        let x = Xport::attach(&dev, ctx)?;
        let cfg = Ling32Config::load(dir)?;
        let rank = Rank::new(x.rank, x.world, &cfg)?;
        crate::boot_report::notice(&format!("ling32-node: {}; pack {}", rank.describe(), dir.display()));
        let mut g = GpuModel::load_rank(dir, &dev, Some(rank))?;
        g.kv_mode = su.kv_mode;
        g.kv_parallel = su.kv_parallel;
        g.sparse_kv_mode = su.sparse_kv_mode;
        g.hydragen_attn = su.hydragen_attn;
        g.mtp_enabled = g.w.mtp.is_some() && su.mtp_depth > 0;
        g.tp = Some(TpRank::new(&dev, x, None)?);
        g.resolve_helix(su.settings.max_seq_len);
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
        let ws = g.new_work(su.settings.max_seq_len)?;
        let (lanes, vmm_pool) = g.new_serve_lanes(su.lanes, su.settings.max_seq_len, true)?;
        Ok((g, ws, lanes, vmm_pool))
    })();
    let (g, mut ws, mut lanes, vmm_pool) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::boot_report::notice(&format!(
        "ling32-node rank {}: Ready ({} lanes x {} ctx, kv={}, kv-parallel={}) — replaying head",
        g.rank.rank,
        su.lanes,
        su.settings.max_seq_len,
        g.kv_mode.label(),
        if g.helix_on() { "helix" } else { "heads" }
    ));
    let res = node_loop(&g, &mut ws, &mut lanes, vmm_pool.as_ref(), &mut stream);
    drop(lanes);
    drop(vmm_pool);
    res
}

fn node_loop(
    g: &GpuModel,
    ws: &mut crate::ling32::model::Work,
    lanes: &mut [Lane],
    vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    // Pin worker loop to Cluster 0 Cortex-X925 (core 5): fast launch latency, completely off hot Cluster 1
    // X925 (cores 15..19, zone0 thermal sensor) and off A725 RDMA proxies (cores 3, 4, 13, 14).
    crate::kv_vmm::note_tp_role();
    crate::thermal::start();
    crate::cpu_affinity::ensure_worker_mask(&[5]);
    let _ = crate::net::pin_thread(5);
    let mut snaps: Vec<Option<crate::ling32::model::prefix::Snap>> = (0..lanes.len().max(4)).map(|_| None).collect();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let tp = g.tp.as_ref().context("ling32 node missing TpRank")?;
    loop {
        let op: Op = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("control stream from head closed")),
        };
        crate::thermal::pace();
        match op {
            Op::Forward { lane, p0, ids, pos_3d, img, need_logits, lazy_greedy } => {
                lanes[lane].pos = p0;
                if p0 == 0 {
                    g.reset_lane(&mut lanes[lane])?;
                }
                g.forward_tokens(ws, &mut lanes[lane], &ids, &pos_3d, &img, need_logits, false, lazy_greedy)?;
            }
            Op::ForwardBatched { lanes: lids, p0s, ids, pos_3d, temps, top_ps, min_ps, top_ks, seeds, shared_prefix, pen, no_lazy } => {
                for (&lid, &p0) in lids.iter().zip(&p0s) {
                    lanes[lid].pos = p0;
                }
                let _ = g.forward_lanes_batched_hydragen(ws, lanes, &lids, &ids, &pos_3d, &temps, &top_ps, &min_ps, &top_ks, &seeds, shared_prefix, pen.as_ref(), no_lazy)?;
            }
            Op::Verify { lane, p0, ids, pos_3d, temperature, top_p, min_p, top_k, seed, pos0 } => {
                lanes[lane].pos = p0;
                g.forward_tokens(ws, &mut lanes[lane], &ids, &pos_3d, &[], true, true, temperature <= 1e-5)?;
                let _ = g.sample_rows_filtered(ws, ids.len(), temperature, top_p, min_p, top_k, seed, pos0)?;
            }
            Op::SpecCommit { lane, p0, accepted, kept_ids, kept_pos_3d } => {
                g.commit_spec_rollback(ws, &mut lanes[lane], p0, accepted, &kept_ids, &kept_pos_3d)?;
            }
            Op::CopyPfVerify { lane, p0, ids, pos_3d, temperature, top_p, min_p, top_k, seed, pos0 } => {
                lanes[lane].pos = p0;
                let _ = g.forward_copypf_verify(ws, &mut lanes[lane], &ids, &pos_3d, temperature, top_p, min_p, top_k, seed, pos0)?;
            }
            Op::CopyPfCommit { lane, p0, m, accepted, last_pos_3d, rem_ids, rem_pos_3d } => {
                g.commit_copypf_rollback(ws, &mut lanes[lane], p0, m, accepted, last_pos_3d, &rem_ids, &rem_pos_3d)?;
            }
            Op::MtpDraft { lane, p0, anchor, steps, pos_3d, temperature, top_p, min_p, top_k, seed } => {
                let _ = g.mtp_draft_steps(ws, &mut lanes[lane], p0, anchor, steps, pos_3d, temperature, top_p, min_p, top_k, seed)?;
            }
            Op::MtpRound { lane, p0, anchor, max_steps, pos_3d, temperature, top_p, min_p, top_k, seed, rem_new } => {
                let _ = g.mtp_round_fused(
                    ws, &mut lanes[lane], p0, anchor, max_steps, pos_3d,
                    temperature, top_p, min_p, top_k, seed, rem_new,
                )?;
            }
            Op::MtpDraftDds { lane, p0, anchor, max_steps, pos_3d, temperature, top_p, min_p, top_k, seed } => {
                let _ = g.mtp_draft_dds(
                    ws, &mut lanes[lane], p0, anchor, max_steps, pos_3d,
                    temperature, top_p, min_p, top_k, seed,
                )?;
            }
            Op::VerifyAndCommit { lane, p0, ids, pos_3d, temperature, top_p, min_p, top_k, seed, pos0, rem_new, mtp_confs, pen } => {
                let _ = g.verify_and_commit(
                    ws, &mut lanes[lane], p0, &ids, &pos_3d,
                    temperature, top_p, min_p, top_k, seed, pos0, rem_new, &mtp_confs, pen.as_ref(),
                )?;
            }
            Op::ApplyPenalties(sp) => {
                g.apply_penalties_sparse(ws, &sp)?;
            }
            Op::ApplySchemaMask { rows, words, nw, flags } => {
                g.apply_schema_mask(ws, rows, &words, nw, &flags)?;
            }
            Op::Sample { temperature, top_p, min_p, top_k, seed, pos0, prev_check } => {
                ensure!(
                    prev_check == prev_tokens,
                    "LING32 TP LOCKSTEP BROKEN: head={prev_check:?} vs rank {}={prev_tokens:?}",
                    g.rank.rank
                );
                let tok = g.sample_last_row(ws, temperature, top_p, min_p, top_k, seed, pos0)?;
                prev_tokens = vec![tok];
            }
            Op::LogSoftmaxTop64 { rows, probe_ids } => {
                let _ = g.gather_log_softmax_and_top64(ws, rows, &probe_ids)?;
            }
            Op::SnapSave { lane, slot, pos, row_start, parent_slot } => {
                lanes[lane].pos = pos;
                if slot >= snaps.len() {
                    snaps.resize_with(slot + 1, || None);
                }
                snaps[slot] = Some(crate::ling32::model::prefix::Snap::alloc_delta(&g.dev, &lanes[lane], row_start)?);
                let depth = parent_slot
                    .and_then(|p| snaps.get(p).and_then(|x| x.as_ref()).map(|sn| sn.depth + 1))
                    .unwrap_or(0);
                g.snap_save_from(&lanes[lane], snaps[slot].as_mut().unwrap(), row_start, parent_slot, depth)?;
            }
            Op::SnapRestore { lane, slot, pos, parts } => {
                let leaf = snaps.get(slot).and_then(|x| x.as_ref()).context("prefix restore before save on node")?;
                if parts.is_empty() {
                    g.snap_restore(&mut lanes[lane], leaf, pos)?;
                } else {
                    let mut chain: Vec<(&crate::ling32::model::prefix::Snap, usize, usize)> = Vec::with_capacity(parts.len());
                    for &(pslot, lo, hi) in &parts {
                        let ps = snaps.get(pslot).and_then(|x| x.as_ref()).context("prefix ancestor missing on node")?;
                        chain.push((ps, lo, hi));
                    }
                    g.snap_restore_chain(&mut lanes[lane], &chain, leaf, pos)?;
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
            Op::VmmBootAgree { digest } => {
                let local = vmm_pool.map_or(0, |p| p.boot_digest());
                ensure!(
                    local == digest,
                    "FATAL: ling32 TP --kv-pool boot mismatch on rank {}: local=0x{local:016x} head=0x{digest:016x}",
                    g.rank.rank
                );
            }
            Op::VmmPrepare { lane, keep, want, victims } => {
                if let Some(pool) = vmm_pool {
                    if pool.is_lazy() {
                        let st = g.k.stream.get();
                        for v in victims {
                            pool.truncate(v, 0, st)?;
                            crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        pool.privatize_past(lane, keep, st)?;
                        pool.ensure(lane, want)?;
                    }
                }
            }
            Op::VmmFork { src, dst, snap_slot, reuse, want, victims } => {
                if let Some(pool) = vmm_pool {
                    let st = g.k.stream.get();
                    for v in victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let plan = pool.alias_fork(src, dst, reuse, st)?;
                    if let Err(e) = pool.ensure(dst, want) {
                        pool.alias_rollback(dst, &plan, st);
                        return Err(e);
                    }
                    pool.copy_fork_tail(&plan, st)?;
                    pool.note_fork();
                }
                let s = snaps.get(snap_slot).and_then(|x| x.as_ref()).context("vmm fork snapshot missing on node")?;
                g.snap_restore_kda_only(&mut lanes[dst], s, reuse)?;
            }
            Op::Shutdown => return Ok(()),
        }
        tp.x.check("ling32 node loop")?;
    }
}
