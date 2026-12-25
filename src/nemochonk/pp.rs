//! `nemochonk::pp` — Lossless Two-Box Pipeline Prefill (`PP-2`, `--pp-head` / `--pp-node`, `ST-PF-021`)
//! for NemoChonk (`Nano-95B` & `Flash-422B`): splits `blocks[0..split]` on stage 0 (head) and
//! `blocks[split..n_layers]` on stage 1 (`--pp-node`), overlapping wide-residual (`[m, 3, D]` BF16)
//! TCP transfers with pipelined chunk execution.

use crate::nemochonk::config::{NemoChonkConfig, NemoChonkDenseDtype, NemoChonkKvDtype, NemoChonkMtpPrec};
use crate::nemochonk::gpu::weights::NemoChonkModelDev;
use crate::nemochonk::gpu::{dp, NemoChonkKernels};
use crate::nemochonk::model::scratch::NemoChonkScratch;
use crate::nemochonk::model::state::NemoChonkState;
use crate::nemochonk::model::{argmax_vocab_parallel, forward_trunk_block_range, forward_trunk_tokens};
use crate::nemochonk::tp::shard::{NemoChonkMoeLayout, NemoChonkShard};
use crate::nemochonk::tp::xport::NemoChonkXport;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaDevice, DevicePtr, DeviceSlice};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::Instant;

const PP_PORT: u16 = 29712;
const PP_MAGIC: u32 = 0x4E43_5050; // "NCPP"

/// True when `dir` is a NemoChonk model directory (`params.json` with `"gdp"` + `"hybrid_layer_pattern"`).
pub fn is_nemochonk_dir(dir: &Path) -> bool {
    let p = dir.join("params.json");
    let Ok(s) = std::fs::read_to_string(p) else {
        return false;
    };
    s.contains("\"gdp\"") && s.contains("\"hybrid_layer_pattern\"")
}

fn send_chunk(
    s: &mut TcpStream,
    pos0: u32,
    n: u32,
    last: u32,
    payload_bf16: &[u16],
) -> Result<()> {
    let hdr = [PP_MAGIC, pos0, n, last];
    let mut hdr_b = [0u8; 16];
    for i in 0..4 {
        hdr_b[i * 4..(i + 1) * 4].copy_from_slice(&hdr[i].to_le_bytes());
    }
    s.write_all(&hdr_b)?;
    let pay_b = unsafe {
        std::slice::from_raw_parts(payload_bf16.as_ptr() as *const u8, payload_bf16.len() * 2)
    };
    s.write_all(pay_b)?;
    Ok(())
}

fn read_u16_exact(s: &mut TcpStream, dst: &mut [u16]) -> Result<()> {
    let pay_b = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 2) };
    s.read_exact(pay_b)?;
    Ok(())
}

/// Stage-1 `--pp-node` worker for NemoChonk (`blocks[split..n_layers]` + final norm + LM head).
/// Connects to the head listening on `--pp-head-ip`.
pub fn pp_node(model_dir: &str) -> Result<()> {
    let head_ip = crate::opts::var(crate::opt!("pp-head-ip"))
        .ok()
        .filter(|s| s != "unset" && !s.is_empty())
        .context("PP-2 --pp-node requires --pp-head-ip <head-ip>")?;
    let mut sock_opt = None;
    for attempt in 1..=90 {
        match TcpStream::connect((head_ip.as_str(), PP_PORT)) {
            Ok(s) => {
                sock_opt = Some(s);
                break;
            }
            Err(e) => {
                if attempt % 10 == 1 {
                    eprintln!("[nemochonk-pp-node] dial {head_ip}:{PP_PORT} attempt {attempt}/90: {e}");
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        }
    }
    let mut sock = sock_opt.context("nemochonk pp-node: head unreachable after 90 attempts")?;
    let _ = sock.set_nodelay(true);
    eprintln!("[nemochonk-pp-node] connected head {head_ip}:{PP_PORT}");
    let dir = Path::new(model_dir);
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let shard = NemoChonkShard::build_with_mirror(&cfg, 1, 0, NemoChonkMoeLayout::InnerTp, false)?;
    let model = NemoChonkModelDev::load_staged_with_mtp_prec(
        &dev,
        dir,
        &cfg,
        &shard,
        NemoChonkDenseDtype::Bf12,
        NemoChonkMtpPrec::Bf12,
        false,
    )?;
    let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
    let k = NemoChonkKernels::load(&dev)?;

    let mut cfg_b = [0u8; 16];
    sock.read_exact(&mut cfg_b)?;
    let max_seq = u32::from_le_bytes(cfg_b[0..4].try_into().unwrap()) as usize;
    let split = u32::from_le_bytes(cfg_b[4..8].try_into().unwrap()) as usize;
    let dim = cfg.dim;

    let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq)?;
    let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false)?;
    let mut host_rw = vec![0u16; sc.max_m * 3 * dim];

    loop {
        let mut hdr_b = [0u8; 16];
        if sock.read_exact(&mut hdr_b).is_err() {
            break;
        }
        let magic = u32::from_le_bytes(hdr_b[0..4].try_into().unwrap());
        if magic == 0xFFFF_FFFF {
            break;
        }
        ensure!(magic == PP_MAGIC, "pp-node bad magic {magic:#x}");
        let pos0 = u32::from_le_bytes(hdr_b[4..8].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(hdr_b[8..12].try_into().unwrap()) as usize;
        let last = u32::from_le_bytes(hdr_b[12..16].try_into().unwrap()) != 0;
        if pos0 == 0 {
            state.reset(&k)?;
        }
        let elems = n * 3 * dim;
        read_u16_exact(&mut sock, &mut host_rw[..elems])?;
        k.ptx.htod_async(&host_rw[..elems], dp(&sc.r_wide))?;
        state.seq_len = pos0;
        forward_trunk_block_range(
            &k,
            &model,
            &xport,
            &mut state,
            &mut sc,
            n,
            pos0,
            split,
            model.blocks.len(),
            last,
            last,
        )?;
        state.seq_len = pos0 + n;
        if last {
            let res = argmax_vocab_parallel(&k, &model, &xport, &mut sc, 1)?;
            let tok = res[0].0;
            sock.write_all(&tok.to_le_bytes())?;
        }
    }
    Ok(())
}

/// Stage-0 `--pp-bench-prefill` driver for NemoChonk (`blocks[0..split]` on head -> connected stage 1).
pub fn pp_bench_head(
    model_dir: &str,
    seq_len: usize,
    reps: usize,
    split_arg: usize,
    verify: bool,
    chunks_in: &[usize],
) -> Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", PP_PORT)).with_context(|| format!("bind pp head {PP_PORT}"))?;
    eprintln!("[nemochonk-pp-head] listening on 0.0.0.0:{PP_PORT}...");
    let (mut sock, addr) = listener.accept().context("pp head accept")?;
    let _ = sock.set_nodelay(true);
    eprintln!("[nemochonk-pp-head] connected peer {addr}");

    let dir = Path::new(model_dir);
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let shard = NemoChonkShard::build_with_mirror(&cfg, 1, 0, NemoChonkMoeLayout::InnerTp, false)?;
    let model = NemoChonkModelDev::load_staged_with_mtp_prec(
        &dev,
        dir,
        &cfg,
        &shard,
        NemoChonkDenseDtype::Bf12,
        NemoChonkMtpPrec::Bf12,
        false,
    )?;
    let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
    let k = NemoChonkKernels::load(&dev)?;

    let split = if split_arg == 0 {
        model.blocks.len() / 2
    } else {
        split_arg.min(model.blocks.len().saturating_sub(1)).max(1)
    };

    let max_seq = seq_len.next_multiple_of(512).max(2048);
    let mut cfg_b = [0u8; 16];
    cfg_b[0..4].copy_from_slice(&(max_seq as u32).to_le_bytes());
    cfg_b[4..8].copy_from_slice(&(split as u32).to_le_bytes());
    sock.write_all(&cfg_b)?;

    let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq)?;
    let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false)?;
    let prompt: Vec<i32> = (0..seq_len).map(|i| ((i * 131 + 17) % 30000 + 100) as i32).collect();
    let dim = cfg.dim;
    let mut host_rw = vec![0u16; sc.max_m * 3 * dim];
    let chunks = if chunks_in.is_empty() {
        vec![sc.max_m]
    } else {
        chunks_in.to_vec()
    };

    for &chunk_req in &chunks {
        let chunk = chunk_req.clamp(16, sc.max_m);
        let mut best_ms = f64::INFINITY;
        for rep in 0..reps {
            state.reset(&k)?;
            k.sync()?;
            let t0 = Instant::now();
            let mut off = 0usize;
            while off < prompt.len() {
                let n = (prompt.len() - off).min(chunk);
                let last = off + n == prompt.len();
                k.ptx.htod_async(&prompt[off..off + n], dp(&sc.tok_ids))?;
                k.embed_gather_bf16(
                    model.tok_embeddings.device_ptr_u64(),
                    dp(&sc.tok_ids),
                    dp(&sc.r_wide),
                    n,
                    dim,
                    cfg.vocab_size,
                    3,
                )?;
                state.seq_len = off;
                forward_trunk_block_range(
                    &k,
                    &model,
                    &xport,
                    &mut state,
                    &mut sc,
                    n,
                    off,
                    0,
                    split,
                    false,
                    false,
                )?;
                k.sync()?;
                let elems = n * 3 * dim;
                let bytes_u16 = unsafe {
                    cudarc::driver::result::memcpy_dtoh_sync(
                        std::slice::from_raw_parts_mut(
                            host_rw.as_mut_ptr() as *mut u8,
                            elems * 2,
                        ),
                        *sc.r_wide.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    )
                };
                bytes_u16.context("pp r_wide dtoh")?;
                send_chunk(&mut sock, off as u32, n as u32, last as u32, &host_rw[..elems])?;
                off += n;
            }
            let mut tok_b = [0u8; 4];
            sock.read_exact(&mut tok_b)?;
            let pp_tok = u32::from_le_bytes(tok_b);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            best_ms = best_ms.min(ms);
            eprintln!(
                "[nemochonk-pp-head] chunk={chunk} rep={rep} TTFT={ms:.1}ms ({:.0} tok/s) tok={pp_tok}",
                seq_len as f64 / ms * 1e3
            );
            if verify {
                state.reset(&k)?;
                forward_trunk_tokens(&k, &model, &xport, &mut state, &mut sc, &prompt, false, false, None, 0, None)?;
                let mono = argmax_vocab_parallel(&k, &model, &xport, &mut sc, 1)?[0].0;
                ensure!(mono == pp_tok, "PP-2 verify mismatch: mono={mono} pp={pp_tok}");
                eprintln!("[nemochonk-pp-head] verify MATCH tok={pp_tok}");
            }
        }
        eprintln!(
            "[nemochonk-pp-head] SUMMARY chunk={chunk}: best={best_ms:.1}ms ({:.0} tok/s)",
            seq_len as f64 / best_ms * 1e3
        );
    }
    let _ = sock.write_all(&0xFFFF_FFFFu32.to_le_bytes());
    let _ = sc.r_wide.len();
    Ok(())
}
