//! `kimi31::tp::launch` — Head (`.18`) and zero-config worker (`.11`–`.17`) bring-up for Kimi-K3.1-Pro TP=2/4/8.

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::kimi31::config::{CoreView, Kimi31Config, KimiBf16PackMode, KimiHeadDtype};
use crate::kimi31::gpu::Kimi31Kernels;
use crate::kimi31::model::GpuModel;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "kimi31-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else {
        return Ok(None);
    };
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

pub fn parse_core_view(args: &[String]) -> Result<Option<CoreView>> {
    match crate::arg_value(args, "--kimi-core-view") {
        Some(s) => Ok(Some(CoreView::from_str_opt(s)?)),
        None => Ok(None),
    }
}

pub struct HeadBoot {
    pub model: GpuModel,
    pub world: usize,
    pub describe: String,
}

/// Head bring-up (typically executed on `.18`): ships per-rank shards (`ShardFormat::Kimi31`),
/// attaches Velo-Fabric RDMA (`TpBranch::Kimi31`, `row_bytes = 28 KiB`), loads rank 0, waits for peer Ready.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize, max_seq_len: usize) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 4 | 8), "kimi31 TP: --tp 2, 4, or 8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let requested_view = parse_core_view(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(5),
    );

    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    let mtp_off = matches!(
        crate::opt_or_arg(args, "--mtp")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no" | "none")
    );
    let draft_abs = if !mtp_off {
        if let Some(dd) = crate::opt_or_arg(args, "--draft-dir").filter(|s| !s.is_empty() && s != "unset") {
            let p = std::fs::canonicalize(&dd).with_context(|| format!("--draft-dir {dd}"))?;
            tpc.spec_source = "dspark".into();
            tpc.df2_draft_dir = p.to_string_lossy().to_string();
            Some(p)
        } else {
            None
        }
    } else {
        None
    };
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "kimi31 TP={world}: shipping per-rank shards of {} via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "kimi31 TP={world}: {} worker node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
    let _ = Kimi31Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let cfg = Kimi31Config::load(&dir_abs, requested_view)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx, cfg.hidden_size)?;
    watch.disarm(&streams);

    let bf16_pack = KimiBf16PackMode::from_args(args)?;
    let head_dtype = KimiHeadDtype::from_args(args)?;
    let rank = Rank::new(0, world, &cfg)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut model = GpuModel::load_rank_with_modes(
        &dir_abs,
        &dev,
        Some(rank),
        requested_view,
        max_seq_len,
        bf16_pack,
        head_dtype,
    )?;
    if let Some(ref dd) = draft_abs {
        model.attach_dspark(dd)?;
    }
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
        let _ = s.set_nodelay(true);
    }
    crate::thermal::start();
    model.tp = Some(TpRank::new(&dev, x, Some(streams))?);
    Ok(HeadBoot { model, world, describe })
}

/// Zero-config worker entry (dispatched by `src/cli/tp_cluster.rs` when `tpc.exl3_mode` starts with `kimi31-`).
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
        return Err(fail(&mut stream, anyhow::anyhow!("kimi31 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let max_seq_len: usize = crate::arg_value(&argv, "--max-seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(crate::kimi31::serve::DEFAULT_CTX);
    let lanes: usize = crate::arg_value(&argv, "--max-batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1usize)
        .clamp(1, crate::kimi31::model::state::MAX_LANES);
    let kv_mode = crate::kimi31::model::DsaKvMode::parse(
        crate::opt_or_arg(&argv, "--kv-cache").as_deref(),
    );
    crate::cpu_affinity::ensure_worker_mask(&[5]);
    crate::kv_vmm::note_tp_role();
    crate::kv_vmm::note_tp_shards(true);

    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = Kimi31Kernels::global(&dev) {
        return Err(fail(&mut stream, e));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let cfg = match Kimi31Config::load(dir, None) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let x = match Xport::attach(&dev, ctx, cfg.hidden_size) {
        Ok(x) => x,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let rank = match Rank::new(tpc.node_rank as usize, tpc.world as usize, &cfg) {
        Ok(r) => r,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let bf16_pack = match KimiBf16PackMode::from_args(&argv) {
        Ok(m) => m,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let head_dtype = match KimiHeadDtype::from_args(&argv) {
        Ok(m) => m,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let mut model = match GpuModel::load_rank_with_modes(dir, &dev, Some(rank), None, max_seq_len, bf16_pack, head_dtype) {
        Ok(m) => m,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if !tpc.df2_draft_dir.is_empty() {
        if let Err(e) = model.attach_dspark(Path::new(&tpc.df2_draft_dir)) {
            return Err(fail(&mut stream, e));
        }
    }
    model.tp = Some(match TpRank::new(&dev, x, None) {
        Ok(t) => t,
        Err(e) => return Err(fail(&mut stream, e)),
    });
    let (mut states, vmm_pool, _lane_stride) = match model.alloc_lane_states_on_vmm(lanes, max_seq_len, kv_mode, true) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let mut prefix_cache = crate::kimi31::model::PrefixCache::new(24);
    crate::thermal::start();
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::boot_report::notice(&format!(
        "kimi31-node rank {}: Ready (ctx={max_seq_len}, lanes={lanes}, kv={}) — replaying head",
        model.weights.rank.rank,
        kv_mode.label()
    ));

    // Lockstep worker loop
    loop {
        match TpRank::recv_op(&mut stream)? {
            Op::Reset => states[0].reset(model.k)?,
            Op::ForwardChunk { tokens, topk_k, penalties, schema_bits, vis_positions } => {
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let vis = (!vis_positions.is_empty()).then_some(crate::kimi31::model::VisionChunkSplice {
                    positions: &vis_positions,
                    embs_bf16: None, // Non-zero ranks zero these rows before Layer-0 embed AllReduce
                });
                let _ = model.forward_chunk_topk_with_vision(&mut states[0], &tokens, topk_k, penalties.as_ref(), sm, vis)?;
            }
            Op::Verify { tokens, topk_k, penalties, schema_bits } => {
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let _ = model.forward_verify_topk_with(&mut states[0], &tokens, topk_k, penalties.as_ref(), sm)?;
            }
            Op::CommitVerify { kept, total } => {
                model.commit_verify(&mut states[0], kept, total)?;
            }
            Op::DsparkPropose { anchor, sample } => {
                let _ = model.dspark_propose(&mut states[0], anchor, sample.as_ref(), None)?;
            }
            Op::CommitAndPropose { kept, total, anchor, sample } => {
                model.commit_verify(&mut states[0], kept, total)?;
                let _ = model.dspark_propose(&mut states[0], anchor, sample.as_ref(), None)?;
            }
            Op::SavePrefix { slot, row_start, parent_slot } => {
                if states[0].seq_len > 0 {
                    let depth = parent_slot
                        .and_then(|p| prefix_cache.get(p).map(|sn| sn.depth + 1))
                        .unwrap_or(0);
                    let snap = crate::kimi31::model::prefix::Snap::capture_from(
                        &model.dev,
                        model.k,
                        &states[0],
                        Vec::new(),
                        0,
                        row_start,
                        parent_slot,
                        depth,
                    )?;
                    prefix_cache.store_slot(slot, snap);
                }
            }
            Op::RestorePrefix { slot } => {
                let _ = prefix_cache.restore_slot(slot, model.k, &mut states[0])?;
            }
            Op::EvictPrefix { slots } => {
                prefix_cache.drop_slots(&slots);
                crate::uma_mem::trim(&model.dev);
            }
            Op::SetFreeLong(on) => {
                model.dspark_freelong = on;
            }
            Op::ResetLane { lane, kv_base, max_seq_len: lane_cap } => {
                ensure!(lane < states.len(), "kimi31 node ResetLane {lane} >= {}", states.len());
                states[lane].set_kv_slab(kv_base, lane_cap);
                states[lane].reset(model.k)?;
            }
            Op::ForwardChunkLane { lane, tokens, topk_k, penalties, schema_bits, vis_positions } => {
                ensure!(lane < states.len(), "kimi31 node ForwardChunkLane {lane} >= {}", states.len());
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let vis = (!vis_positions.is_empty()).then_some(crate::kimi31::model::VisionChunkSplice {
                    positions: &vis_positions,
                    embs_bf16: None,
                });
                let _ = model.forward_chunk_topk_with_vision(&mut states[lane], &tokens, topk_k, penalties.as_ref(), sm, vis)?;
            }
            Op::VerifyPacked { lanes: lane_toks, topk_k, penalties, schema_bits } => {
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let mut idxs: Vec<usize> = Vec::with_capacity(lane_toks.len());
                let mut toks_refs: Vec<&[u32]> = Vec::with_capacity(lane_toks.len());
                for (l, t) in &lane_toks {
                    ensure!(*l < states.len(), "kimi31 node VerifyPacked lane {l} >= {}", states.len());
                    ensure!(!idxs.contains(l), "kimi31 node VerifyPacked duplicate lane {l}");
                    idxs.push(*l);
                    toks_refs.push(t.as_slice());
                }
                let mut ptrs: Vec<*mut crate::kimi31::model::SeqState> = idxs
                    .iter()
                    .map(|&l| &mut states[l] as *mut crate::kimi31::model::SeqState)
                    .collect();
                let mut mut_refs: Vec<&mut crate::kimi31::model::SeqState> = ptrs
                    .iter_mut()
                    .map(|p| unsafe { &mut **p })
                    .collect();
                let _ = model.forward_packed_verify_topk_with(
                    &mut mut_refs,
                    &toks_refs,
                    topk_k,
                    penalties.as_ref(),
                    sm,
                )?;
            }
            Op::CommitAndProposePacked { ops } => {
                for &(l, _, _, _) in &ops {
                    ensure!(l < states.len(), "kimi31 node CommitAndProposePacked lane {l} >= {}", states.len());
                }
                let empty = std::collections::HashMap::new();
                let _ = model.commit_and_propose_packed(&mut states, &ops, &empty)?;
            }
            Op::SavePrefixLane { lane, slot, row_start, parent_slot } => {
                ensure!(lane < states.len(), "kimi31 node SavePrefixLane {lane} >= {}", states.len());
                if states[lane].seq_len > 0 {
                    let depth = parent_slot
                        .and_then(|p| prefix_cache.get(p).map(|sn| sn.depth + 1))
                        .unwrap_or(0);
                    let snap = crate::kimi31::model::prefix::Snap::capture_from(
                        &model.dev,
                        model.k,
                        &states[lane],
                        Vec::new(),
                        0,
                        row_start,
                        parent_slot,
                        depth,
                    )?;
                    prefix_cache.store_slot(slot, snap);
                }
            }
            Op::RestorePrefixLane { lane, slot } => {
                ensure!(lane < states.len(), "kimi31 node RestorePrefixLane {lane} >= {}", states.len());
                let _ = prefix_cache.restore_slot(slot, model.k, &mut states[lane])?;
            }
            Op::DsparkProposeLane { lane, anchor, sample } => {
                ensure!(lane < states.len(), "kimi31 node DsparkProposeLane {lane} >= {}", states.len());
                let _ = model.dspark_propose(&mut states[lane], anchor, sample.as_ref(), None)?;
            }
            Op::TreeVerifyLane { lane, tokens, parents, depths, anc_masks, topk_k, penalties, schema_bits } => {
                ensure!(lane < states.len(), "kimi31 node TreeVerifyLane {lane} >= {}", states.len());
                let draft_probs = vec![1.0f32; tokens.len()];
                let tree = crate::kimi31::dspark::SpecTree {
                    tokens,
                    parents,
                    depths,
                    anc_masks,
                    draft_probs,
                };
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let _ = model.forward_tree_topk_with(&mut states[lane], &tree, topk_k, penalties.as_ref(), sm)?;
            }
            Op::CommitTreeAndProposeLane { lane, base_pos, accepted_path, prop } => {
                ensure!(lane < states.len(), "kimi31 node CommitTreeAndProposeLane {lane} >= {}", states.len());
                model.commit_tree_path(&mut states[lane], base_pos, &accepted_path)?;
                if let Some((anchor, sample)) = prop {
                    let _ = model.dspark_propose(&mut states[lane], anchor, sample.as_ref(), None)?;
                }
            }
            Op::LogSoftmaxStats { rows, probe_ids } => {
                let _ = model.gather_log_softmax_stats(rows, &probe_ids)?;
            }
            Op::VmmBootAgree { digest } => {
                let local = vmm_pool.as_ref().map_or(0u64, |p| p.boot_digest());
                ensure!(
                    local == digest,
                    "kimi31-node rank {}: kv-vmm boot digest mismatch (local {local:#x} != head {digest:#x})",
                    model.weights.rank.rank
                );
            }
            Op::VmmPrepare { lane, keep, want, victims } => {
                if let Some(pool) = vmm_pool.as_ref().filter(|p| p.is_lazy()) {
                    let st = model.k.stream;
                    for &v in &victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    pool.privatize_past(lane, keep, st)?;
                    pool.ensure(lane, want)?;
                }
            }
            Op::VmmFork { src, dst, snap_slot, reuse, want, victims } => {
                ensure!(src < states.len() && dst < states.len(), "kimi31 node VmmFork src={src} dst={dst}");
                if let Some(pool) = vmm_pool.as_ref().filter(|p| p.is_lazy()) {
                    let st = model.k.stream;
                    for &v in &victims {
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
                let src_base = states[src].kv_base;
                let dst_base = states[dst].kv_base;
                for d in states[dst].dsa.iter() {
                    d.copy_sidecars(model.k, src_base, dst_base, reuse)?;
                }
                let _ = prefix_cache.restore_kda_and_dspark_chain(snap_slot, model.k, &mut states[dst])?;
            }
            Op::Shutdown => break,
        }
        if let Some(ref tp) = model.tp {
            tp.xport.check_healthy()?;
        }
    }
    drop(states);
    drop(vmm_pool);
    Ok(())
}
