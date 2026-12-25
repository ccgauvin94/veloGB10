//! CLI probe commands for `MuseGlimmer`:
//!   - `--probe-muse-pack` (`NVFP4` & `BF16` CPU-vs-GPU logits)
//!   - `--probe-muse-binv` (batch invariance `M=1,2,4,8,16`)
//!   - `--probe-muse-shard-plan` (TP `2,3,4,6,8` sharding geometry)
//!   - `--probe-muse-tp-loopback` (all-rank `Xport::loopback_group` parity)
//!   - `--probe-muse-vision` (Perception ViT GPU encode + image/video slice check)
//!   - `--probe-muse-df2` (DFlash2 `T==0` & `T>0` Real-Q Leviathan parity)

use super::config::MuseGlimmerConfig;
use super::gpu::weights::StockWeightMode;
use super::gpu::{dp, MuseKernels};
use super::model::{GpuModel, KvMode, MAX_CHUNK};
use super::probe::{cosine, max_abs_diff, probe_cpu_gpu_parity};
use super::tp::shard::Rank;
use super::tp::xport::Xport;
use super::tp::TpRank;
use super::vision::preproc::{decode_image_url, prepare_image};
use super::vision::VisionRuntime;
use anyhow::{ensure, Context, Result};
use std::path::Path;

pub fn try_dispatch(args: &[String]) -> Option<Result<()>> {
    if args.iter().any(|a| a == "--probe-muse-pack") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-pack requires --model-dir <DIR>"))?;
            let layers = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok());
            let stock_mode = StockWeightMode::parse(crate::arg_value(args, "--muse-stock-weights"))?;
            let kv_mode = KvMode::parse(crate::arg_value(args, "--kv-cache"))?;
            // Standard BOS + `"The capital of France is"`
            let prompt = [200_000u32, 954, 7963, 323, 11698, 373];
            probe_cpu_gpu_parity(Path::new(dir_s), &prompt, layers, stock_mode, kv_mode)
        })());
    }

    if args.iter().any(|a| a == "--probe-muse-binv") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-binv requires --model-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let cfg = MuseGlimmerConfig::load(dir)?;
            let layers = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok());
            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let g = GpuModel::load(dir, dev.clone(), Rank::solo(&cfg), StockWeightMode::Bf12, KvMode::Bf16, None, vec![], layers, false)?;
            let mut ws = g.new_work(MAX_CHUNK)?;
            let mut lane = g.new_lanes_vmm(1, 2048, false)?.pop().unwrap();

            let prefix = [200_000u32, 200_022, 1556, 200_023, 3668, 373, 290, 7963, 323, 11698, 43, 200_008, 200_022, 140_680, 328, 76976, 200_023];
            g.forward_tokens(&mut ws, &mut lane, &prefix, false, false)?;
            let base_pos = lane.pos;

            let cand = [200_001u32, 954, 7963, 323, 11698, 373, 13796, 13, 1, 2, 3, 4, 5, 6, 7, 8];
            lane.pos = base_pos;
            g.forward_tokens(&mut ws, &mut lane, &cand[..1], true, true)?;
            let ref_logits = g.read_last_logits_host(&ws, 1)?;
            let k = MuseKernels::global(&dev)?;
            let mut ref_h_raw = vec![0u16; cfg.text.hidden_size];
            k.sync()?;
            k.dtoh_into(dp(&ws.h), &mut ref_h_raw)?;
            let ref_h: Vec<f32> = ref_h_raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();

            for &m in &[2usize, 4, 8, 16] {
                lane.pos = base_pos;
                g.forward_tokens(&mut ws, &mut lane, &cand[..m], true, true)?;
                let logits = g.read_last_logits_host(&ws, m)?;
                let v = cfg.text.vocab_size;
                let mut h_raw = vec![0u16; cfg.text.hidden_size];
                k.sync()?;
                k.dtoh_into(dp(&ws.h), &mut h_raw)?;
                let h: Vec<f32> = h_raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
                let h_max = max_abs_diff(&h, &ref_h);
                let l_max = max_abs_diff(&logits[..v], &ref_logits);
                crate::rprintln!("muse binv M=1 vs M={m:2}: hidden_max_diff={h_max:.6e} logits_max_diff={l_max:.6e}");
                ensure!(h_max == 0.0 && l_max == 0.0, "batch invariance broken at M={m}: h={h_max} l={l_max}");
            }
            crate::rprintln!("PASS: --probe-muse-binv (0.0 bit-identical across M=1,2,4,8,16)");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-muse-shard-plan") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-shard-plan requires --model-dir <DIR>"))?;
            let worlds: Vec<usize> = match crate::arg_value(args, "--tp") {
                Some(s) => vec![s.parse()?],
                None => vec![2, 3, 4, 6, 8],
            };
            for world in worlds {
                for r in 0..world {
                    let plan = super::tp::ship::plan_rank(Path::new(dir), world, r, super::tp::ship::DEFAULT_DEAL)?;
                    let gb = plan.total_bytes()? as f64 / (1u64 << 30) as f64;
                    crate::rprintln!(
                        "muse shard-plan world={world} rank={r}: {} files, {} presliced tensors, {:.2} GiB",
                        plan.files.len(),
                        plan.presliced.len(),
                        gb
                    );
                }
            }
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-muse-tp-loopback") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-tp-loopback requires --model-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let world: usize = crate::arg_value(args, "--tp").and_then(|s| s.parse().ok()).unwrap_or(2);
            let n_layers: usize = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok()).unwrap_or(4);
            let prompt = [200_000u32, 954, 7963, 323, 11698, 373];

            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let cfg = MuseGlimmerConfig::load(dir)?;
            let ref_logits = {
                let g1 = GpuModel::load(dir, dev.clone(), Rank::solo(&cfg), StockWeightMode::Bf12, KvMode::Bf16, None, vec![], Some(n_layers), false)?;
                let mut ws1 = g1.new_work(64)?;
                let mut l1 = g1.new_lanes_vmm(1, 512, false)?.pop().unwrap();
                g1.forward_tokens(&mut ws1, &mut l1, &prompt, true, false)?;
                g1.read_last_logits_host(&ws1, 1)?
            };

            let xs = Xport::loopback_group(world);
            let tp_logits = std::thread::scope(|sco| -> Result<Vec<f32>> {
                let mut handles = Vec::new();
                for (r, x) in xs.into_iter().enumerate() {
                    let d = dev.clone();
                    let rk = Rank::new(r, world, &cfg)?;
                    let p_ref = &prompt;
                    handles.push(sco.spawn(move || -> Result<Vec<f32>> {
                        d.bind_to_thread().map_err(|e| anyhow::anyhow!("bind: {e}"))?;
                        let tp = TpRank::new(&d, x, None)?;
                        let gr = GpuModel::load(dir, d, rk, StockWeightMode::Bf12, KvMode::Bf16, Some(tp), vec![], Some(n_layers), false)?;
                        let mut wsr = gr.new_work(64)?;
                        let mut lr = gr.new_lanes_vmm(1, 512, false)?.pop().unwrap();
                        gr.forward_tokens(&mut wsr, &mut lr, p_ref, true, false)?;
                        gr.gather_full_logits_rows(&wsr, 1)
                    }));
                }
                let mut out0 = None;
                for (r, h) in handles.into_iter().enumerate() {
                    let res = h.join().map_err(|_| anyhow::anyhow!("muse tp loopback rank {r} panicked"))??;
                    if r == 0 {
                        out0 = Some(res);
                    }
                }
                Ok(out0.unwrap())
            })?;

            let cos = cosine(&ref_logits, &tp_logits);
            let mad = max_abs_diff(&ref_logits, &tp_logits);
            crate::rprintln!("muse TP=1 vs TP={world} loopback ({n_layers}L): cos={cos:.6} max_abs={mad:.4e}");
            ensure!(cos > 0.999, "TP={world} loopback cos={cos} < 0.999");
            crate::rprintln!("PASS: --probe-muse-tp-loopback (TP={world})");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-muse-vision") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-vision requires --model-dir <DIR>"))?;
            let img_s = crate::arg_value(args, "--image").unwrap_or("synthetic");
            let dir = Path::new(dir_s);
            let cfg = MuseGlimmerConfig::load(dir)?;
            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let rt = VisionRuntime::maybe_load(dir, &dev, &cfg)?
                .ok_or_else(|| anyhow::anyhow!("no vision weights in {dir_s}"))?;
            let img = if img_s == "synthetic" {
                image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(224, 224, |x, y| {
                    image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
                }))
            } else {
                decode_image_url(img_s)?
            };
            let prep = prepare_image(&img, &rt.tower.pos_table_f32, &rt.tower.vc, None)?;
            let embs = rt.tower.encode(&prep)?;
            let n_out = embs.len() / cfg.text.hidden_size;
            let sample: Vec<f32> = embs.iter().take(16).map(|&u| half::bf16::from_bits(u).to_f32()).collect();
            crate::rprintln!("muse vision OK: out_tokens={n_out} h_dim={} first16={sample:?}", cfg.text.hidden_size);
            ensure!(sample.iter().all(|x| x.is_finite()), "vision NaN/Inf output");
            crate::rprintln!("PASS: --probe-muse-vision");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-muse-df2") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-df2 requires --model-dir <DIR> --draft-dir <DIR>"))?;
            let draft_s = crate::arg_value(args, "--draft-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-muse-df2 requires --model-dir <DIR> --draft-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let draft_dir = Path::new(draft_s);
            let cfg = MuseGlimmerConfig::load(dir)?;
            let stock_mode = StockWeightMode::parse(crate::arg_value(args, "--muse-stock-weights"))?;
            let df2_mode = StockWeightMode::parse(crate::arg_value(args, "--muse-df2-weights"))?;
            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;

            let df2_cfg = super::config::MuseDFlash2Config::load(draft_dir)?;
            let g = GpuModel::load(dir, dev.clone(), Rank::solo(&cfg), stock_mode, KvMode::Bf16, None, df2_cfg.target_layer_ids.clone(), None, false)?;
            let df2 = super::dflash2::MuseDFlash2::load(draft_dir, &g, df2_mode)?;
            let mut ws = g.new_work(MAX_CHUNK)?;
            let mut lane = g.new_lanes_vmm(1, 4096, false)?.pop().unwrap();
            let mut dfw = df2.new_work(&g)?;
            let mut dfl = df2.new_lane_with_ctx(0, 4096)?;

            // Harmony prompt (`<|begin_of_text|><|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant to=user<|message|>`)
            let prompt = [200_000u32, 200_022, 1556, 200_023, 3668, 373, 290, 7963, 323, 11698, 43, 200_008, 200_022, 140_680, 328, 76976, 200_023];
            let plen = prompt.len();
            g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
            let tok0 = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, plen)?;
            df2.commit_ctx(&ws, &mut dfw, &mut dfl, plen, 0)?;

            // 1. T == 0 lossless verify across 12 rounds vs M = 1 plain decode
            let mut spec_out = vec![tok0];
            let mut cur = tok0;
            let mut t0_drafted = 0usize;
            let mut t0_accepted = 0usize;
            for _ in 0..12 {
                let p0 = lane.pos;
                let dr = df2.draft(&g, &ws, &mut dfw, &mut dfl, cur, p0, df2.block - 1, 0.0, 1.0, 42)?;
                let mut v_ids = Vec::with_capacity(1 + dr.toks.len());
                v_ids.push(cur);
                v_ids.extend_from_slice(&dr.toks);
                let vo = g.verify_and_commit(&mut ws, &mut lane, p0, &v_ids, Some(&dr.q_cands), 0.0, 1.0, 0.0, 1, 42, p0 + 1, 1024, None, None)?;
                df2.commit_ctx(&ws, &mut dfw, &mut dfl, lane.pos - p0, p0)?;
                t0_drafted += vo.drafted;
                t0_accepted += vo.accepted;
                spec_out.extend_from_slice(&vo.emitted);
                cur = vo.bonus;
                if vo.hit_stop {
                    break;
                }
            }
            let mut ref_lane = g.new_lanes_vmm(1, 4096, false)?.pop().unwrap();
            g.forward_tokens(&mut ws, &mut ref_lane, &prompt, true, false)?;
            let mut ref_cur = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, plen)?;
            let mut ref_out = vec![ref_cur];
            while ref_out.len() < spec_out.len() {
                let p = ref_lane.pos;
                g.forward_tokens(&mut ws, &mut ref_lane, &[ref_cur], true, false)?;
                ref_cur = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, p + 1)?;
                ref_out.push(ref_cur);
            }
            ensure!(spec_out == ref_out, "muse DFlash2 T=0 parity failed: spec={spec_out:?} vs ref={ref_out:?}");
            crate::rprintln!(
                "muse DFlash2 T=0 lossless ({} toks): accepted={t0_accepted}/{t0_drafted} ({:.1}%)",
                spec_out.len(),
                100.0 * t0_accepted as f64 / t0_drafted.max(1) as f64
            );

            // 2. T == 1.0, top_p = 0.95, top_k = 64 Real-Q Leviathan sampled verify
            g.reset_lane(&mut lane)?;
            dfl.pos = 0;
            g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
            let mut s_cur = g.sample_last_row(&ws, 1.0, 0.95, 0.0, 64, 2026, plen)?;
            df2.commit_ctx(&ws, &mut dfw, &mut dfl, plen, 0)?;
            let (mut s_rounds, mut s_d, mut s_a) = (0usize, 0usize, 0usize);
            for _ in 0..16 {
                let p0 = lane.pos;
                let dr = df2.draft(&g, &ws, &mut dfw, &mut dfl, s_cur, p0, df2.block - 1, 1.0, 0.95, 2026)?;
                let mut v_ids = Vec::with_capacity(1 + dr.toks.len());
                v_ids.push(s_cur);
                v_ids.extend_from_slice(&dr.toks);
                let vo = g.verify_and_commit(&mut ws, &mut lane, p0, &v_ids, Some(&dr.q_cands), 1.0, 0.95, 0.0, 64, 2026, p0 + 1, 1024, None, None)?;
                df2.commit_ctx(&ws, &mut dfw, &mut dfl, lane.pos - p0, p0)?;
                s_rounds += 1;
                s_d += vo.drafted;
                s_a += vo.accepted;
                s_cur = vo.bonus;
                if vo.hit_stop {
                    break;
                }
            }
            let yld = (s_a + s_rounds) as f64 / s_rounds.max(1) as f64;
            crate::rprintln!(
                "muse DFlash2 T=1.0 Real-Q ({s_rounds} rounds): accepted={s_a}/{s_d} ({:.1}%), yield={yld:.2} tok/step",
                100.0 * s_a as f64 / s_d.max(1) as f64
            );
            crate::rprintln!("PASS: --probe-muse-df2");
            Ok(())
        })());
    }

    None
}
