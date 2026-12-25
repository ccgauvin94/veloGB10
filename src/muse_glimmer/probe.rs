//! Standalone CPU-vs-GPU and batch-invariance parity probes for `MuseGlimmer` (`NVFP4` & `BF16`).

use crate::muse_glimmer::cpu::CpuModel;
use crate::muse_glimmer::gpu::weights::StockWeightMode;
use crate::muse_glimmer::model::{GpuModel, KvMode};
use crate::muse_glimmer::tp::shard::Rank;
use anyhow::Result;
use cudarc::driver::CudaDevice;
use std::path::Path;

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (fx, fy) = (x as f64, y as f64);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn probe_cpu_gpu_parity(
    dir: &Path,
    prompt_tokens: &[u32],
    layers: Option<usize>,
    stock_mode: StockWeightMode,
    kv_mode: KvMode,
) -> Result<()> {
    let dev = CudaDevice::new(0)?;
    let gm = GpuModel::load(dir, dev, Rank::solo(&crate::muse_glimmer::config::MuseGlimmerConfig::load(dir)?), stock_mode, kv_mode, None, vec![], layers, false)?;
    let mut ws = gm.new_work(prompt_tokens.len().max(16))?;
    let mut lanes = gm.new_lanes_vmm(1, 2048, false)?;
    gm.forward_tokens(&mut ws, &mut lanes[0], prompt_tokens, true, true)?;
    let gpu_logits = gm.read_last_logits_host(&ws, prompt_tokens.len())?;

    let cpu = CpuModel::load(dir, layers)?;
    let cpu_logits = cpu.forward_ids(prompt_tokens, 0);

    let v = gm.cfg.text.vocab_size;
    let m = prompt_tokens.len();
    for r in 0..m {
        let c = &cpu_logits[r * v..(r + 1) * v];
        let g = &gpu_logits[r * v..(r + 1) * v];
        let cos = cosine(c, g);
        let mad = max_abs_diff(c, g);
        let top_c = c.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        let top_g = g.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        eprintln!(
            "[muse-probe] row {r}: cos={cos:.6} max_abs={mad:.4e} cpu_top={}({:.3}) gpu_top={}({:.3})",
            top_c.0, top_c.1, top_g.0, top_g.1
        );
    }
    Ok(())
}

/// Standalone chunked prefill microbenchmark (`--bench-prefill --model-dir <d> [--seq-len N] [--reps R]`).
pub fn bench_prefill(args: &[String]) -> Result<()> {
    let dir_s = crate::arg_value(args, "--model-dir").ok_or_else(|| anyhow::anyhow!("--bench-prefill requires --model-dir"))?;
    let seq_len: usize = crate::arg_value(args, "--seq-len").and_then(|s| s.parse().ok()).unwrap_or(8192);
    let reps: usize = crate::arg_value(args, "--reps").and_then(|s| s.parse().ok()).unwrap_or(3);
    let stock_mode = StockWeightMode::parse(crate::arg_value(args, "--muse-stock-weights"))?;
    let kv_mode = KvMode::parse(crate::arg_value(args, "--kv-cache"))?;
    let dev = CudaDevice::new(0)?;
    let cfg = crate::muse_glimmer::config::MuseGlimmerConfig::load(Path::new(dir_s))?;
    let gm = GpuModel::load(Path::new(dir_s), dev, Rank::solo(&cfg), stock_mode, kv_mode, None, vec![], None, false)?;
    let max_ctx = (seq_len + 256).max(4096);
    let mut ws = gm.new_work(crate::muse_glimmer::model::MAX_CHUNK)?;
    let mut lanes = gm.new_lanes_vmm(1, max_ctx, false)?;
    let prompt: Vec<u32> = (0..seq_len).map(|i| ((i * 2654435761usize) % 30000 + 5) as u32).collect();

    let chunk_sz = crate::muse_glimmer::model::MAX_CHUNK;
    let run_chunked = |lanes: &mut [crate::muse_glimmer::model::Lane], ws: &mut crate::muse_glimmer::model::Work, want_logits: bool| -> Result<()> {
        let n_chunks = prompt.len().div_ceil(chunk_sz);
        for (ci, ch) in prompt.chunks(chunk_sz).enumerate() {
            gm.forward_tokens(ws, &mut lanes[0], ch, want_logits && ci + 1 == n_chunks, false)?;
        }
        Ok(())
    };

    // Warmup
    lanes[0].pos = 0;
    gm.reset_lane(&mut lanes[0])?;
    run_chunked(&mut lanes, &mut ws, false)?;
    crate::muse_glimmer::gpu::MuseKernels::global(&gm.dev)?.sync()?;

    let mut best_ms = f64::INFINITY;
    for r in 0..reps {
        lanes[0].pos = 0;
        gm.reset_lane(&mut lanes[0])?;
        let t0 = std::time::Instant::now();
        run_chunked(&mut lanes, &mut ws, r + 1 == reps)?;
        crate::muse_glimmer::gpu::MuseKernels::global(&gm.dev)?.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        best_ms = best_ms.min(ms);
        eprintln!(
            "[muse-bench-prefill] rep {}/{}: N={} {:.1} ms ({:.0} tok/s)",
            r + 1, reps, seq_len, ms, seq_len as f64 * 1e3 / ms
        );
    }
    println!("prefill N={seq_len}  {best_ms:.1} ms  ({:.0} tok/s)", seq_len as f64 * 1e3 / best_ms);
    Ok(())
}
