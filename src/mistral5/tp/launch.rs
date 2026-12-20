//! Mistral 5 Nano TP head/node bring-up (Velo-Fabric RDMA, world 2).

use super::shard::TpGeom;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::mistral5::config::HIDDEN;
use crate::mistral5::model::Mistral5Model;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "mistral5-serve:";
const DEFAULT_CTX: usize = 32768;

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

pub struct HeadBoot {
    pub model: Mistral5Model,
    pub world: usize,
    pub describe: String,
}

/// Head bring-up: sync node (control stream + pack), bring up RDMA, load rank-0 shard,
/// wait for node Ready.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize, max_seq: usize) -> Result<HeadBoot> {
    ensure!(world == 2, "mistral5 TP currently supports world 2 only (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir)
        .with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(5),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!(
        "{SERVE_PREFIX}{}",
        serde_json::to_string(args).context("argv json")?
    );
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "mistral5 TP={world}: syncing pack from {} to node via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "mistral5 TP={world}: node synced in {:.1} s: {}",
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx, HIDDEN)?;
    watch.disarm(&streams);
    let geom = TpGeom::new(0, world)?;
    let describe = format!("{}; {}", geom.describe(), x.describe);
    let mut model = Mistral5Model::load(&dir_abs, max_seq, geom)?;
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
        let _ = s.set_nodelay(true);
    }
    model.tp = Some(TpRank::new(x, true, streams)?);
    crate::thermal::start();
    Ok(HeadBoot { model, world, describe })
}

/// Zero-config node entry (dispatched by `src/cli/tp_cluster.rs` for `mistral5-`).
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
        return Err(fail(&mut stream, anyhow::anyhow!("mistral5 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let max_seq: usize = crate::arg_value(&argv, "--max-seq-len")
        .or_else(|| crate::arg_value(&argv, "--max-context"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CTX);
    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("mistral5 node RDMA bring-up"))),
    };
    let x = match Xport::attach(&dev, ctx, HIDDEN) {
        Ok(x) => x,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let geom = match TpGeom::new(tpc.node_rank as usize, tpc.world as usize) {
        Ok(g) => g,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::boot_report::notice(&format!(
        "mistral5-node rank {}: {} — loading shard from {}",
        geom.rank,
        geom.describe(),
        dir.display()
    ));
    let mut model = match Mistral5Model::load(dir, max_seq, geom) {
        Ok(m) => m,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    model.tp = Some(match TpRank::new(x, false, Vec::new()) {
        Ok(t) => t,
        Err(e) => return Err(fail(&mut stream, e)),
    });
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::thermal::start();
    crate::boot_report::notice(&format!("mistral5-node rank {}: Ready", geom.rank));
    loop {
        match TpRank::recv_op(&mut stream) {
            Ok(Op::Reset) => {
                if let Err(e) = model.reset() {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::Forward { tokens, want_logits, prefix_len, images }) => {
                // For a non-zero head-announced prefix the model resolves the
                // exact length from this rank's memory/disk cache and invokes
                // this callback with the accepted length (announced or 0)
                // *before* restoring/forwarding. The head waits for this ack
                // and falls back to a full prefill on 0, so rank-local disk
                // divergence can never desync the forward schedule. `images`
                // carries the head's Pixtral span metadata (empty for text).
                let res = model.process_tokens_tp_node_acked(
                    &tokens,
                    want_logits,
                    prefix_len,
                    &images,
                    &mut |accepted| TpRank::send_op(&mut stream, &Op::PrefixAck { prefix_len: accepted }),
                );
                if let Err(e) = res {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::Verify { tokens, pos0 }) => {
                if let Err(e) = model.tp_node_verify(&tokens, pos0) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::Commit { acc, k, pos0 }) => {
                if let Err(e) = model.tp_node_commit(acc, k, pos0) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::Draft { .. }) => {
                if let Err(e) = model.tp_node_draft() {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::SlotForward { slot, tokens, want_logits, prefix_len, images }) => {
                // Same TP2 prefix handshake as Op::Forward: for a non-zero
                // head-announced prefix the model resolves that exact length
                // from this rank's memory/disk cache and sends Op::PrefixAck
                // (announced or 0) *before* restoring/forwarding, so the head
                // can fall back to a full prefill in lockstep on mismatch.
                // `images` carries the head's Pixtral span metadata (empty for
                // text-only); the node joins the lockstep embedding broadcast
                // inside the slot prefill executor.
                let res = model.slot_prefill_tp_node_acked(
                    slot as usize,
                    &tokens,
                    want_logits,
                    prefix_len,
                    &images,
                    &mut |accepted| TpRank::send_op(&mut stream, &Op::PrefixAck { prefix_len: accepted }),
                );
                if let Err(e) = res {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::SlotReset { slot }) => {
                if let Err(e) = model.reset_slot(slot as usize) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::FreeSlot { slot }) => {
                if let Err(e) = model.free_slot(slot as usize) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::BatchDecode { steps }) => {
                if let Err(e) = model.tp_node_batch_decode(&steps) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::SlotWarm { slot, tokens }) => {
                if let Err(e) = model.slot_warm_prompt(slot as usize, &tokens) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::SlotVerify { plain, mtp }) => {
                if let Err(e) = model.tp_node_slot_verify(&plain, &mtp) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::SlotCommit { commits }) => {
                if let Err(e) = model.tp_node_slot_commit(&commits) {
                    return Err(fail(&mut stream, e));
                }
            }
            Ok(Op::PrefixAck { .. }) => {
                return Err(fail(
                    &mut stream,
                    anyhow::anyhow!("mistral5 node received unexpected Op::PrefixAck from head"),
                ));
            }
            Ok(Op::Shutdown) => return Ok(()),
            Err(e) => return Err(fail(&mut stream, e)),
        }
    }
}
