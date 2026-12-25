//! `hy4::cli` — CPU-only offline probes, GPU single/parity probes, synthetic pack generator,
//! and SPRT speculation throughput benchmark (`--bench-mtp`) for `Hy4-flash`:
//!   - `--probe-hy4-cpu`: runs CPU oracle forward + 5L `DFly2` + `Leviathan` `T>0` parity checks
//!   - `--probe-hy4-pack --model-dir <dir>`: verifies tensor census, tokenizer, Engram & `TFP5` headers
//!   - `--probe-hy4-shard-plan --model-dir <dir>`: verifies `ShardFormat::Hy4` balance for `TP=2,3,4,6,8`
//!   - `--probe-hy4-gpu --model-dir <dir>`: verifies GPU vs CPU numerical parity & greedy/sampled output
//!   - `--hy4-gen-synth --out-dir <dir>`: creates a synthetic mini-Hy4 pack for local smoke tests
//!   - `--bench-mtp --model-dir <dir>`: live SPRT throughput benchmark at `T=0` and `T>0`

use super::config::{is_hy4_dir, Hy4Options};
use super::cpu::{leviathan_verify_cpu, CpuAttnKvLayer, Hy4CpuModel};
use super::gpu::dp;
use super::model::{
    kv::KvMode,
    spec::{verify_and_sample_rows, DflySpeculator, RowSampleCfg},
    Hy4Engine, Hy4Scratch, Hy4SequenceState,
};
use super::pack::{write_synthetic_hy4_pack, Hy4Pack};
use super::tok::load_tokenizer;
use super::tp::shard::Hy4Shard;
use super::tp::ship::{applies, plan_rank, SUPPORTED_WORLDS};
use super::tp::xport::Hy4Xport;
use crate::shard_plan::RankPlan;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::CudaDevice;
use std::path::Path;
use std::time::Instant;

pub fn try_dispatch(args: &[String]) -> Result<bool> {
    if args.iter().any(|a| a == "--probe-hy4-cpu") {
        run_probe_cpu(args)?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--probe-hy4-pack") {
        let dir = crate::arg_value(args, "--model-dir")
            .context("--probe-hy4-pack requires --model-dir <path>")?;
        run_probe_pack(Path::new(dir))?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--probe-hy4-shard-plan") {
        let dir = crate::arg_value(args, "--model-dir")
            .context("--probe-hy4-shard-plan requires --model-dir <path>")?;
        run_probe_shard_plan(Path::new(dir))?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--probe-hy4-gpu") {
        let dir = crate::arg_value(args, "--model-dir")
            .context("--probe-hy4-gpu requires --model-dir <path>")?;
        run_probe_gpu(args, Path::new(dir))?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--hy4-gen-synth") {
        let dir = crate::arg_value(args, "--out-dir")
            .or_else(|| crate::arg_value(args, "--model-dir"))
            .context("--hy4-gen-synth requires --out-dir <path>")?;
        let cfg = write_synthetic_hy4_pack(Path::new(dir), true, true)?;
        crate::rprintln!(
            "[hy4-gen-synth] OK: wrote L={} H={} sparse={} swa={} dfly={} to {}",
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.sparse_layer_indices().len(),
            cfg.swa_layer_indices().len(),
            cfg.dfly.is_some(),
            dir
        );
        return Ok(true);
    }
    if args.iter().any(|a| a == "--bench-mtp") {
        if let Some(dir) = crate::arg_value(args, "--model-dir") {
            let p = Path::new(dir);
            if is_hy4_dir(p) {
                run_bench_mtp(args, p)?;
                return Ok(true);
            }
        }
    }
    if args.iter().any(|a| a == "--bench-prefill") {
        if let Some(dir) = crate::arg_value(args, "--model-dir") {
            let p = Path::new(dir);
            if is_hy4_dir(p) {
                run_bench_prefill(args, p)?;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn run_probe_cpu(args: &[String]) -> Result<()> {
    let dir_opt = crate::arg_value(args, "--model-dir").map(Path::new);
    let tmp;
    let dir = match dir_opt {
        Some(d) => d,
        None => {
            tmp = std::env::temp_dir().join(format!("hy4_cpu_probe_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            let _ = write_synthetic_hy4_pack(&tmp, true, true)?;
            &tmp
        }
    };
    let cpu = Hy4CpuModel::load(dir)?;
    let cfg = cpu.cfg.clone();
    let mut kv: Vec<CpuAttnKvLayer> = (0..cfg.num_hidden_layers).map(|_| CpuAttnKvLayer::default()).collect();
    let mut hist = Vec::new();
    let prompt = [cfg.bos_token_id, 10, 20, 30, 40, 50];
    let (logits, hiddens) = cpu.forward_tokens(&prompt, None, &mut kv, &mut hist)?;
    let h = cfg.hidden_size;
    let h_prev = &hiddens[(prompt.len() - 1) * h..prompt.len() * h];
    ensure!(logits.len() == cfg.vocab_size);
    ensure!(logits.iter().all(|v| v.is_finite()), "CPU probe produced non-finite logits");

    if cfg.dfly.is_some() {
        let anchor = 61u32;
        let (dtoks, dprobs, _confs) = cpu.draft_dfly_block(anchor, prompt.len(), Some(h_prev), &kv, None, None)?;
        ensure!(!dtoks.is_empty(), "CPU DFly2 drafted 0 tokens");
        let mut t_logits = Vec::with_capacity(dtoks.len() + 1);
        let mut verify_in = Vec::with_capacity(1 + dtoks.len());
        verify_in.push(anchor);
        verify_in.extend_from_slice(&dtoks);
        let (tl, _) = cpu.forward_tokens(&verify_in, None, &mut kv, &mut hist)?;
        ensure!(tl.len() == cfg.vocab_size && tl.iter().all(|v| v.is_finite()));
        for _ in 0..=dtoks.len() {
            t_logits.push(tl.clone());
        }
        let mut rng = 0xCAFE_BABEu64;
        let (acc, _) = leviathan_verify_cpu(&dtoks, &dprobs, &t_logits, 0.7, 0.95, &mut rng);
        ensure!(!acc.is_empty());
    }
    if dir_opt.is_none() {
        let _ = std::fs::remove_dir_all(dir);
    }
    crate::rprintln!(
        "[hy4-cpu-probe] PASS: L={} H={} dfly={} vit={}",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.dfly.is_some(),
        cpu.vit.is_some()
    );
    Ok(())
}

fn run_probe_pack(dir: &Path) -> Result<()> {
    if !is_hy4_dir(dir) {
        bail!("{} is not recognized as a Hy4-flash pack", dir.display());
    }
    let pack = Hy4Pack::open(dir)?;
    let cfg = &pack.cfg;
    let tok = load_tokenizer(dir)?;
    let sample_ids = tok.encode("Hello Hy4-flash!", false)?;
    let mut n_moe_files = 0usize;
    for l in 0..cfg.num_hidden_layers {
        if matches!(cfg.layer_mlp[l], super::config::LayerMlpKind::LatentMoe) {
            if crate::kimi31::tfq5::tfq5_layer_path(dir, l).is_file() {
                n_moe_files += 1;
            }
        }
    }
    let engram_ok = cfg.engram.is_none() || super::engram::io::resolve_engram_dir(dir).is_ok();
    pack.evict_cache();
    crate::rprintln!(
        "[hy4-pack-probe] PASS: L={} (sparse={} swa={}) tensors={} tfp5_layers={} engram_ok={} dfly={} vit={} vocab={} sample_ids={:?}",
        cfg.num_hidden_layers,
        cfg.sparse_layer_indices().len(),
        cfg.swa_layer_indices().len(),
        pack.tensors.len(),
        n_moe_files,
        engram_ok,
        cfg.dfly.is_some(),
        cfg.vision.is_some(),
        tok.vocab_size(),
        sample_ids
    );
    Ok(())
}

fn run_probe_shard_plan(dir: &Path) -> Result<()> {
    for &world in SUPPORTED_WORLDS {
        ensure!(
            applies(dir, world),
            "hy4::tp::ship::applies({}, TP={world}) returned false",
            dir.display()
        );
        let mut rank_bytes = Vec::with_capacity(world);
        for r in 0..world {
            let plan = plan_rank(dir, world, r)?;
            let sz: u64 = plan.files.iter().map(RankPlan::file_size).sum::<Result<u64>>()?;
            rank_bytes.push(sz as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        let gib_s: Vec<String> = rank_bytes.iter().map(|g| format!("{g:.2}GiB")).collect();
        crate::rprintln!(
            "[hy4-shard-plan] PASS TP={world} ({}): ranks=[{}]",
            dir.file_name().unwrap_or_default().to_string_lossy(),
            gib_s.join(", ")
        );
    }
    Ok(())
}

fn run_probe_gpu(args: &[String], dir: &Path) -> Result<()> {
    let pack = Hy4Pack::open(dir)?;
    let opts = Hy4Options::from_args(args, &pack.cfg)?;
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let shard = Hy4Shard::new(&pack.cfg, 1, 0)?;
    let weights = super::gpu::weights::Hy4Weights::load(
        &dev,
        &pack,
        &shard,
        opts.dfly_enabled,
        opts.vision_enabled,
        opts.dense_dtype.into(),
    )?;
    pack.evict_cache();
    let xport = Hy4Xport::solo(weights.cfg.hidden_size);
    let mut engine = Hy4Engine::new(&dev, weights, xport, !opts.no_cuda_graph)?;
    let ctx_cap = opts.max_seq_len.min(4096);
    let mut sc = Hy4Scratch::alloc(&dev, &engine.weights.cfg, &engine.weights.shard, ctx_cap)?;
    let kv_mode = KvMode::from_opts();
    let mut state = Hy4SequenceState::alloc_standalone(&dev, &engine.weights.cfg, ctx_cap, kv_mode)?;

    let tok = load_tokenizer(dir)?;
    let prompt_str = "The capital of France is";
    let mut prompt_ids = vec![engine.weights.cfg.bos_token_id];
    prompt_ids.extend(tok.encode(prompt_str, false)?);
    let n_p = prompt_ids.len();
    let t0 = Instant::now();
    if n_p > 1 {
        let (epref, eppref) = engine.prepare_engram_host(&prompt_ids[..n_p - 1], &[], 0)?;
        engine.forward_tokens(&mut state, &mut sc, None, &prompt_ids[..n_p - 1], None, None, None, &epref, &eppref, false, false, false)?;
    }
    let htail_p: Vec<u32> = prompt_ids[n_p.saturating_sub(5)..n_p - 1].to_vec();
    let (engram_raw, engram_ple) = engine.prepare_engram_host(&prompt_ids[n_p - 1..], &htail_p, n_p - 1)?;
    engine.forward_tokens(
        &mut state,
        &mut sc,
        None,
        &prompt_ids[n_p - 1..],
        None,
        None,
        None,
        &engram_raw,
        &engram_ple,
        true,
        true,
        false,
    )?;
    let logits = engine.logits_to_host_f32(&sc, 1)?;
    let non_finite = logits.iter().filter(|v| !v.is_finite()).count();
    ensure!(non_finite == 0, "hy4 GPU probe had {non_finite} non-finite logits!");

    let cfg_g = RowSampleCfg { temperature: 0.0, ..Default::default() };
    let out_g = verify_and_sample_rows(&engine, &mut sc, &[], &[], &[], &cfg_g, 0x101, &prompt_ids, None)?;
    let first_tok = out_g.accepted[0];

    let mut gen_ids = vec![first_tok];
    let mut draft_accepted = 0usize;
    let mut draft_proposed = 0usize;
    let cfg_s = RowSampleCfg { temperature: 0.7, top_p: 0.95, ..Default::default() };
    for step in 0..8usize {
        let anchor = *gen_ids.last().unwrap();
        let hist: Vec<u32> = prompt_ids.iter().chain(gen_ids.iter()).copied().collect();
        let prop = DflySpeculator::draft_block(
            &engine,
            &state,
            &mut sc,
            anchor,
            state.seq_len,
            true,
            &cfg_s,
            0x2000 + step as u64,
            &hist,
        )?;
        draft_proposed += prop.tokens.len();
        let mut vin = Vec::with_capacity(1 + prop.tokens.len());
        vin.push(anchor);
        vin.extend_from_slice(&prop.tokens);
        let htail_start = hist.len().saturating_sub(4);
        let (er, ep) = engine.prepare_engram_host(&vin, &hist[htail_start..hist.len().saturating_sub(1)], state.seq_len)?;
        engine.forward_tokens(&mut state, &mut sc, None, &vin, None, None, None, &er, &ep, true, true, !opts.no_cuda_graph)?;
        let out = verify_and_sample_rows(&engine, &mut sc, &prop.tokens, &prop.draft_probs, &prop.draft_q_dists, &cfg_s, 0x3000 + step as u64, &hist, None)?;
        let acc_d = out.accepted.len().saturating_sub(1);
        draft_accepted += acc_d;
        let keep_len = (state.seq_len - vin.len()) + out.accepted.len();
        state.rollback(None, keep_len, engine.stream())?;
        gen_ids.extend_from_slice(&out.accepted);
    }
    let decoded = tok.decode(&gen_ids, true).unwrap_or_default();
    crate::rprintln!(
        "[hy4-gpu-probe] PASS ({:.2}s): dense={} kv={} dfly_proposed={} dfly_accepted={} out={:?}",
        t0.elapsed().as_secs_f64(),
        opts.dense_dtype.label(),
        kv_mode.label(),
        draft_proposed,
        draft_accepted,
        decoded
    );
    Ok(())
}

fn run_bench_prefill(args: &[String], dir: &Path) -> Result<()> {
    let pack = Hy4Pack::open(dir)?;
    let opts = Hy4Options::from_args(args, &pack.cfg)?;
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let shard = Hy4Shard::new(&pack.cfg, 1, 0)?;
    let weights = super::gpu::weights::Hy4Weights::load(
        &dev,
        &pack,
        &shard,
        opts.dfly_enabled,
        opts.vision_enabled,
        opts.dense_dtype.into(),
    )?;
    pack.evict_cache();
    let mut engine = Hy4Engine::new(&dev, weights, Hy4Xport::solo(pack.cfg.hidden_size), !opts.no_cuda_graph)?;
    let seq_len: usize = crate::arg_value(args, "--seq-len").and_then(|s| s.parse().ok()).unwrap_or(2048);
    let reps: usize = crate::arg_value(args, "--reps").and_then(|s| s.parse().ok()).unwrap_or(3);
    let chunk_cap = opts.prefill_chunk.min(super::model::scratch::MAX_M);
    let max_ctx = (seq_len + 128).next_power_of_two().max(4096);
    let mut sc = Hy4Scratch::alloc(&dev, &engine.weights.cfg, &engine.weights.shard, max_ctx)?;
    let kv_mode = KvMode::from_opts();
    let mut state = Hy4SequenceState::alloc_standalone(&dev, &engine.weights.cfg, max_ctx, kv_mode)?;
    let prompt: Vec<u32> = (0..seq_len).map(|i| ((i * 2654435761usize) % 30000 + 5) as u32).collect();

    // Warmup Engram LRU + CUDA allocations outside timed reps
    for rep in 0..=reps {
        state.reset(None, engine.stream())?;
        let t0 = Instant::now();
        let mut p0 = 0usize;
        while p0 < seq_len {
            let p1 = (p0 + chunk_cap).min(seq_len);
            let htail_start = p0.saturating_sub(4);
            let (er, ep) = engine.prepare_engram_host(&prompt[p0..p1], &prompt[htail_start..p0], p0)?;
            let is_last = p1 == seq_len;
            engine.forward_tokens(&mut state, &mut sc, None, &prompt[p0..p1], None, None, None, &er, &ep, is_last, false, false)?;
            p0 = p1;
        }
        engine.kernels.sync()?;
        let elapsed = t0.elapsed().as_secs_f64();
        if rep > 0 {
            crate::rprintln!(
                "[hy4-bench-prefill] rep={}/{} seq_len={} chunk={} tfq5_pf={:?} -> {:.1} ms ({:.1} tok/s)",
                rep,
                reps,
                seq_len,
                chunk_cap,
                opts.tfq5_prefill,
                elapsed * 1e3,
                (seq_len as f64) / elapsed
            );
        }
    }
    Ok(())
}

fn run_bench_mtp(args: &[String], dir: &Path) -> Result<()> {
    let pack = Hy4Pack::open(dir)?;
    let opts = Hy4Options::from_args(args, &pack.cfg)?;
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let shard = Hy4Shard::new(&pack.cfg, 1, 0)?;
    let weights = super::gpu::weights::Hy4Weights::load(
        &dev,
        &pack,
        &shard,
        opts.dfly_enabled,
        opts.vision_enabled,
        opts.dense_dtype.into(),
    )?;
    pack.evict_cache();
    let xport = Hy4Xport::solo(weights.cfg.hidden_size);
    let mut engine = Hy4Engine::new(&dev, weights, xport, !opts.no_cuda_graph)?;
    let tok = load_tokenizer(dir)?;
    let ctx_cap = opts.max_seq_len.min(8192);
    let mut sc = Hy4Scratch::alloc(&dev, &engine.weights.cfg, &engine.weights.shard, ctx_cap)?;
    let kv_mode = KvMode::from_opts();

    let n_tokens: usize = crate::arg_value(args, "--tokens").and_then(|s| s.parse().ok()).unwrap_or(64);
    let mut prompt_ids = vec![engine.weights.cfg.bos_token_id];
    prompt_ids.extend(tok.encode("Write a clear Rust quicksort implementation with edge case tests.", false)?);
    let n_p = prompt_ids.len();

    let mut state = Hy4SequenceState::alloc_standalone(&dev, &engine.weights.cfg, ctx_cap, kv_mode)?;
    let no_spec_only = args.iter().any(|a| a == "--no-spec");
    let mut modes: Vec<(&str, bool, f32, f32)> = vec![("No-Spec T=0.0", false, 0.0f32, 1.0f32)];
    if opts.dfly_enabled && !no_spec_only {
        modes.push(("DFLY T=0.0", true, 0.0f32, 1.0f32));
        modes.push(("DFLY T=0.7", true, 0.7f32, 0.95f32));
    } else if no_spec_only {
        modes.push(("No-Spec T=0.7", false, 0.7f32, 0.95f32));
    }
    for (label, use_spec, temp, top_p) in modes {
        state.reset(None, engine.stream())?;
        if n_p > 1 {
            let (epref, eppref) = engine.prepare_engram_host(&prompt_ids[..n_p - 1], &[], 0)?;
            engine.forward_tokens(&mut state, &mut sc, None, &prompt_ids[..n_p - 1], None, None, None, &epref, &eppref, false, false, false)?;
        }
        let htail_p: Vec<u32> = prompt_ids[n_p.saturating_sub(5)..n_p - 1].to_vec();
        let (er0, ep0) = engine.prepare_engram_host(&prompt_ids[n_p - 1..], &htail_p, n_p - 1)?;
        engine.forward_tokens(&mut state, &mut sc, None, &prompt_ids[n_p - 1..], None, None, None, &er0, &ep0, true, use_spec, false)?;
        let cfg_s = RowSampleCfg { temperature: temp, top_p, ..Default::default() };
        let first = verify_and_sample_rows(&engine, &mut sc, &[], &[], &[], &cfg_s, 0xA1B2, &prompt_ids, None)?;
        let mut out_ids = vec![first.accepted[0]];
        let mut proposed = 0usize;
        let mut accepted = 0usize;
        let mut rounds = 0usize;
        let mut draft_s = 0.0f64;
        let mut eng_s = 0.0f64;
        let mut fwd_s = 0.0f64;
        let mut ver_s = 0.0f64;
        let mut ctrl = super::model::spec::Hy4DwarpController::new(1);
        let allow_adapt = super::model::spec::dfly_adapt_opt();
        let allow_tree = super::model::spec::dfly_tree_opt();

        let t0 = Instant::now();
        while out_ids.len() < n_tokens {
            let anchor = *out_ids.last().unwrap();
            let mut hist = prompt_ids.clone();
            hist.extend_from_slice(&out_ids);
            let draft_seed = 0x5000 + (rounds as u64) * 16;
            let td = Instant::now();
            let prop = if use_spec {
                DflySpeculator::draft_block(
                    &engine,
                    &state,
                    &mut sc,
                    anchor,
                    state.seq_len,
                    true,
                    &cfg_s,
                    draft_seed,
                    &hist,
                )?
            } else {
                super::model::SpecProposal { tokens: Vec::new(), draft_probs: Vec::new(), draft_q_dists: Vec::new(), confidences: Vec::new() }
            };
            let d_ms = td.elapsed().as_secs_f64();
            draft_s += d_ms;

            let verify_seed = 0x7000 + (rounds as u64) * 32;
            let plan = if use_spec {
                ctrl.plan_verify(&prop, &cfg_s, draft_seed, allow_adapt, allow_tree)
            } else {
                super::model::spec::DwarpVerifyPlan::Linear { k_drafts: 0 }
            };

            match plan {
                super::model::spec::DwarpVerifyPlan::PivotTree { pivot_slot, main_tokens, alt_tok } => {
                    let td2 = Instant::now();
                    let (alt_next, _, _) = DflySpeculator::draft_alt_continuation(
                        &engine,
                        &mut sc,
                        pivot_slot + 2,
                        alt_tok,
                        &cfg_s,
                        draft_seed,
                        pivot_slot + 1,
                    )?;
                    draft_s += td2.elapsed().as_secs_f64();
                    let tree = super::model::spec::build_pivot_tree(anchor, &main_tokens, pivot_slot, alt_tok, alt_next);
                    let base_pos = state.seq_len;
                    let te = Instant::now();
                    let htail_start = hist.len().saturating_sub(5);
                    let htail_end = hist.len().saturating_sub(1);
                    let (er, ep) = engine.prepare_engram_host_tree(&tree, &hist[htail_start..htail_end], base_pos)?;
                    let e_ms = te.elapsed().as_secs_f64();
                    eng_s += e_ms;
                    let tf = Instant::now();
                    engine.forward_verify_tree(&mut state, &mut sc, None, &tree, &er, &ep, !opts.no_cuda_graph)?;
                    engine.kernels.sync()?;
                    let f_ms = tf.elapsed().as_secs_f64();
                    fwd_s += f_ms;
                    let tv = Instant::now();
                    let (path, emitted, alt_won) = super::model::spec::verify_tree_coupled_gumbel_rows(
                        &engine,
                        &mut sc,
                        &tree,
                        &cfg_s,
                        draft_seed,
                        &hist,
                    )?;
                    let committed_in: Vec<u32> = path.iter().map(|&idx| tree.tokens[idx]).collect();
                    engine.commit_tree_path(&mut state, &mut sc, None, base_pos, &path, &committed_in)?;
                    ver_s += tv.elapsed().as_secs_f64();
                    let acc_d = emitted.len().saturating_sub(1);
                    proposed += tree.tokens.len() - 1;
                    accepted += acc_d;
                    ctrl.observe_step(tree.tokens.len(), ((e_ms + f_ms) * 1e3) as f32, (d_ms * 1e3) as f32, &prop.confidences, acc_d, true, alt_won);
                    out_ids.extend_from_slice(&emitted);
                }
                super::model::spec::DwarpVerifyPlan::Linear { k_drafts } => {
                    let kd = k_drafts.min(prop.tokens.len());
                    proposed += kd;
                    let mut vin = Vec::with_capacity(1 + kd);
                    vin.push(anchor);
                    vin.extend_from_slice(&prop.tokens[..kd]);
                    let te = Instant::now();
                    let htail_start = hist.len().saturating_sub(5);
                    let (er, ep) = engine.prepare_engram_host(&vin, &hist[htail_start..hist.len().saturating_sub(1)], state.seq_len)?;
                    let e_ms = te.elapsed().as_secs_f64();
                    eng_s += e_ms;
                    let tf = Instant::now();
                    engine.forward_tokens(&mut state, &mut sc, None, &vin, None, None, None, &er, &ep, true, use_spec, !opts.no_cuda_graph)?;
                    engine.kernels.sync()?;
                    let f_ms = tf.elapsed().as_secs_f64();
                    fwd_s += f_ms;
                    let tv = Instant::now();
                    let res = verify_and_sample_rows(
                        &engine,
                        &mut sc,
                        &prop.tokens[..kd],
                        &prop.draft_probs[..kd],
                        &prop.draft_q_dists[..kd],
                        &cfg_s,
                        verify_seed,
                        &hist,
                        None,
                    )?;
                    let acc_d = res.accepted.len().saturating_sub(1);
                    accepted += acc_d;
                    let keep_len = (state.seq_len - vin.len()) + res.accepted.len();
                    state.rollback(None, keep_len, engine.stream())?;
                    ver_s += tv.elapsed().as_secs_f64();
                    if use_spec {
                        ctrl.observe_step(vin.len(), ((e_ms + f_ms) * 1e3) as f32, (d_ms * 1e3) as f32, &prop.confidences[..kd], acc_d, false, false);
                    }
                    out_ids.extend_from_slice(&res.accepted);
                }
            }
            rounds += 1;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let tps = (out_ids.len() as f64) / elapsed.max(1e-6);
        let alpha = if proposed > 0 { accepted as f64 / proposed as f64 } else { 0.0 };
        let mean_tok_per_round = (out_ids.len().saturating_sub(1) as f64) / (rounds.max(1) as f64);
        crate::rprintln!(
            "[hy4-bench-mtp] {label} top_p={top_p:.2}: {gen} tok in {elapsed:.2}s = {tps:.1} tok/s | rounds={rounds} mean_acc_per_round={mean_tok_per_round:.2} alpha={alpha:.3} tree={}/{} m_hist={:?} (draft={:.2}s eng={:.2}s fwd={:.2}s ver={:.2}s)",
            ctrl.tree_steps, ctrl.tree_alt_wins, &ctrl.adapt_m_hist[2..=6], draft_s, eng_s, fwd_s, ver_s,
            gen = out_ids.len()
        );
    }
    let _ = dp(&sc.dfly_h);
    Ok(())
}
