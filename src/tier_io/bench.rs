//! Phase 1 exit-gate CLI benchmark & real `.tffp5` bit-exact verifier (`--probe-tier-io`).
//!
//! Runs:
//! 1. **Ring A solo baseline** (random 4 KiB `O_DIRECT` + `IOSQE_FIXED_FILE` + `READ_FIXED` reads):
//!    reports IOPS and `p50 / p95 / p99 / max` latency in microseconds.
//! 2. **Ring B solo saturation** (2–4 MiB `.tffp5`-sized contiguous `O_DIRECT` reads):
//!    reports sustained bandwidth (`GB/s`) and `mincore` page-cache residency (`0` pages = pure
//!    `O_DIRECT`, zero OS page-cache pollution).
//! 3. **Dual-QoS Concurrent Interference Gate** (Ring B streaming continuously WHILE Ring A fires
//!    concurrent random 4 KiB Engram/PLE reads): reports simultaneous Ring B `GB/s`, Ring A
//!    `p50 / p95 / p99 / max µs`, Ring B adaptive yield count, and `mincore` page-cache check.
//! 4. **`SlackTier` allocation summary** for 1-layer PLE, 2-layer Engram, and 4-layer Engram models.
//! 5. **Optional Real-Pack `.tffp5` Verification (`--model-dir <pack>`)**: indexes unmodified
//!    `moe_L*.tffp5` via [`Tfp5ExpertExtentTable`], streams experts via Ring B `O_DIRECT`, and
//!    verifies exact `XXH64` of every matrix (`gate`/`up`/`down` or `up`/`down`).

use super::qos::{DualQosConfig, DualQosEngine, SmallReadReq};
use super::slack::{
    specs_four_layer_engram, specs_two_layer_engram, EngramTableSpec, SlackTierConfig,
    SlackTierPlan,
};
use super::tfp5_stream::Tfp5ExpertExtentTable;
use super::uring::AlignedBuf;
use super::{count_resident_pages, TierIoOpts};
use anyhow::{ensure, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct ProbeTierIoArgs {
    pub work_dir: PathBuf,
    pub file_mb: usize,
    pub duration_sec: u64,
    pub model_dir: Option<PathBuf>,
    pub sample_experts: usize,
}

impl Default for ProbeTierIoArgs {
    fn default() -> Self {
        Self {
            work_dir: std::env::temp_dir(),
            file_mb: 512,
            duration_sec: 3,
            model_dir: None,
            sample_experts: 16,
        }
    }
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() as f64 - 1.0) * pct / 100.0).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}

fn create_test_file(path: &Path, size_bytes: usize, seed: u64) -> Result<()> {
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    let chunk_len = 4 << 20;
    let mut chunk = vec![0u8; chunk_len];
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut written = 0usize;
    while written < size_bytes {
        let take = (size_bytes - written).min(chunk_len);
        for word in chunk[..take].chunks_exact_mut(8) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            word.copy_from_slice(&s.to_le_bytes());
        }
        f.write_all(&chunk[..take])?;
        written += take;
    }
    f.sync_all()?;
    // Evict all newly written pages from OS page cache so O_DIRECT mincore starts cleanly at 0!
    crate::cluster::evict_file_cache(&f, 0, size_bytes as i64);
    Ok(())
}

/// Run the full Phase 1 `--probe-tier-io` exit-gate suite.
pub fn run_probe(args: &ProbeTierIoArgs) -> Result<()> {
    let opts = TierIoOpts::from_opts();
    let cfg = DualQosConfig {
        bulk_inflight_bytes: opts.bulk_inflight_bytes,
        bulk_chunk_bytes: opts.bulk_chunk_bytes,
        ..Default::default()
    };

    let run_dir = args
        .work_dir
        .join(format!("velo_tier_io_probe_{}", std::process::id()));
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("mkdir {}", run_dir.display()))?;

    let small_path = run_dir.join("engram_ring_a.bin");
    let bulk_path = run_dir.join("experts_ring_b.bin");
    let small_bytes = (args.file_mb.min(256).max(32)) << 20;
    let bulk_bytes = (args.file_mb.max(64)) << 20;

    println!(
        "=== VeloEngine Phase 1 Tier-IO Probe (dir={}, small={} MiB, bulk={} MiB, dur={}s, inflight_cap={} MiB, chunk={} KiB) ===",
        run_dir.display(),
        small_bytes >> 20,
        bulk_bytes >> 20,
        args.duration_sec,
        cfg.bulk_inflight_bytes >> 20,
        cfg.bulk_chunk_bytes >> 10
    );

    let res = (|| -> Result<()> {
        let t_prep = Instant::now();
        create_test_file(&small_path, small_bytes, 0xA11A_BEEF)?;
        create_test_file(&bulk_path, bulk_bytes, 0xB22B_CAFE)?;
        println!(
            "[prep] wrote & evicted {} MiB test corpus in {:.2}s",
            (small_bytes + bulk_bytes) >> 20,
            t_prep.elapsed().as_secs_f64()
        );

        let engine = Arc::new(DualQosEngine::open(&[&small_path, &bulk_path], cfg.clone())?);
        let m0 = engine.metrics();
        println!(
            "[init] O_DIRECT={} (small={}, bulk={}), RingA fixed_files={} fixed_bufs={}, RingB fixed_files={}",
            engine.all_o_direct(),
            engine.file_info(0).unwrap().o_direct,
            engine.file_info(1).unwrap().o_direct,
            m0.ring_a_fixed_files_used,
            m0.ring_a_fixed_buf_used,
            m0.ring_b_fixed_files_used,
        );
        if let Ok(prof) = engine.calibrate_profile(1) {
            println!(
                "[auto-cal] detected={} (seq={:.2} GB/s, rand p50={:.1} us p99={:.1} us) -> recommended inflight={} MiB / yield={} KiB, chunk={} / {} KiB",
                prof.tier_label,
                prof.seq_gbs,
                prof.rand_p50_us,
                prof.rand_p99_us,
                prof.recommended_bulk_inflight_bytes >> 20,
                prof.recommended_yield_inflight_bytes >> 10,
                prof.recommended_bulk_chunk_bytes >> 10,
                prof.recommended_yield_chunk_bytes >> 10,
            );
        }

        // 1. Ring A solo baseline (random 4 KiB batches of 16 reads = 1 decode token's Engram/PLE).
        let (solo_a_iops, solo_a_lat) = bench_ring_a_only(&engine, small_bytes, Duration::from_secs(args.duration_sec.max(1)))?;
        println!(
            "[1/4 Ring A Solo (16x 4KiB random batches)] {:.0} IOPS | batch p50={:.1} us p95={:.1} us p99={:.1} us max={:.1} us",
            solo_a_iops,
            percentile_us(&solo_a_lat, 50.0),
            percentile_us(&solo_a_lat, 95.0),
            percentile_us(&solo_a_lat, 99.0),
            percentile_us(&solo_a_lat, 100.0),
        );

        // 2. Ring B solo saturation (4 MiB expert-sized reads, 4 concurrent submissions to fill cap).
        let (solo_b_gbs, solo_b_reads) = bench_ring_b_only(&engine, bulk_bytes, 4 << 20, Duration::from_secs(args.duration_sec.max(1)))?;
        let bulk_fd = engine.raw_fd(1).unwrap();
        let (res_pages_b, tot_pages_b) = count_resident_pages(bulk_fd, bulk_bytes).unwrap_or((0, 0));
        println!(
            "[2/4 Ring B Solo (4 MiB bulk stream)] {:.2} GB/s ({} reads) | mincore resident={}/{} pages ({:.2}%)",
            solo_b_gbs,
            solo_b_reads,
            res_pages_b,
            tot_pages_b,
            if tot_pages_b > 0 { 100.0 * res_pages_b as f64 / tot_pages_b as f64 } else { 0.0 }
        );

        // 3. Dual-QoS Concurrent Interference Gate: Ring B saturates while Ring A measures 4 KiB tail.
        let (conc_b_gbs, conc_a_iops, conc_a_lat) =
            bench_dual_qos_concurrent(&engine, small_bytes, bulk_bytes, 4 << 20, Duration::from_secs(args.duration_sec.max(2)))?;
        let small_fd = engine.raw_fd(0).unwrap();
        let (res_pages_a, tot_pages_a) = count_resident_pages(small_fd, small_bytes).unwrap_or((0, 0));
        let (res_pages_b2, tot_pages_b2) = count_resident_pages(bulk_fd, bulk_bytes).unwrap_or((0, 0));
        let snap = engine.metrics();
        println!(
            "[3/4 Dual-QoS Concurrent (Ring B bulk + Ring A 4KiB)] RingB={:.2} GB/s | RingA={:.0} IOPS, p50={:.1} us p95={:.1} us p99={:.1} us max={:.1} us | yields={} | mincore A={}/{}, B={}/{}",
            conc_b_gbs,
            conc_a_iops,
            percentile_us(&conc_a_lat, 50.0),
            percentile_us(&conc_a_lat, 95.0),
            percentile_us(&conc_a_lat, 99.0),
            percentile_us(&conc_a_lat, 100.0),
            snap.ring_b_yield_throttles,
            res_pages_a,
            tot_pages_a,
            res_pages_b2,
            tot_pages_b2,
        );
        ensure!(
            snap.ring_a_errors == 0 && snap.ring_b_errors == 0,
            "Dual-QoS probe recorded I/O errors (A={}, B={})",
            snap.ring_a_errors,
            snap.ring_b_errors
        );

        // 4. SlackTier budget plans calibrated to our live measured Ring A p99!
        let measured_p99_us = percentile_us(&conc_a_lat, 99.0).max(50.0);
        println!("[4/4 SlackTier Plans (calibrated to measured Ring A p99 = {measured_p99_us:.1} us)]:");
        let hy4_plan = SlackTierPlan::build(
            &vec![0.35; 42],
            &specs_four_layer_engram(30u64 << 30, 192, 16),
            &SlackTierConfig {
                total_ram_budget_bytes: 4u64 << 30,
                nvme_p99_us: measured_p99_us,
                ..Default::default()
            },
        );
        println!("  4-layer Engram (4 GiB budget): {}", hy4_plan.summary_line());
        let d41_plan = SlackTierPlan::build(
            &vec![0.45; 40],
            &specs_two_layer_engram(100u64 << 30, 264, 16),
            &SlackTierConfig {
                total_ram_budget_bytes: 2u64 << 30,
                nvme_p99_us: measured_p99_us,
                ..Default::default()
            },
        );
        println!("  2-layer Engram (2 GiB budget): {}", d41_plan.summary_line());
        let ple_plan = SlackTierPlan::build(
            &vec![0.22; 40],
            &[EngramTableSpec {
                id: "L0_ple".into(),
                layer_idx: 0,
                total_bytes: 28u64 << 30,
                row_bytes: 96,
                reads_per_tok: 16,
            }],
            &SlackTierConfig {
                total_ram_budget_bytes: 32u64 << 30,
                nvme_p99_us: measured_p99_us,
                ..Default::default()
            },
        );
        println!("  1-layer L0 PLE (32 GiB budget): {}", ple_plan.summary_line());

        // 5. Optional real .tffp5 zero-repack verification against --model-dir.
        if let Some(mdir) = &args.model_dir {
            verify_real_tfp5_dir(mdir, &opts, args.sample_experts)?;
        }

        Ok(())
    })();

    // Always clean up temporary probe files!
    let _ = std::fs::remove_dir_all(&run_dir);
    res
}

fn bench_ring_a_only(
    engine: &DualQosEngine,
    file_bytes: usize,
    dur: Duration,
) -> Result<(f64, Vec<u64>)> {
    let mut dsts = vec![vec![0u8; 256]; 16];
    let mut lats = Vec::with_capacity(4096);
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    let max_off = (file_bytes - 4096) as u64;
    let t0 = Instant::now();
    let mut total_reads = 0u64;
    while t0.elapsed() < dur {
        let mut reqs = Vec::with_capacity(16);
        for dst in &mut dsts {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let off = (rng % max_off) & !63;
            reqs.push(SmallReadReq {
                file_idx: 0,
                offset: off,
                len: 256,
                dst: dst.as_mut_ptr(),
            });
        }
        let bt0 = Instant::now();
        let done = unsafe { engine.read_small_batch(reqs) }?;
        lats.push(bt0.elapsed().as_nanos() as u64);
        total_reads += done.count as u64;
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    lats.sort_unstable();
    Ok((total_reads as f64 / dt, lats))
}

fn bench_ring_b_only(
    engine: &DualQosEngine,
    file_bytes: usize,
    chunk_bytes: usize,
    dur: Duration,
) -> Result<(f64, u64)> {
    let n_bufs = 4usize;
    let mut bufs: Vec<AlignedBuf> = (0..n_bufs).map(|_| AlignedBuf::new(chunk_bytes)).collect();
    let slots = file_bytes / chunk_bytes;
    let mut idx = 0usize;
    let t0 = Instant::now();
    let mut total_bytes = 0u64;
    let mut total_reads = 0u64;
    while t0.elapsed() < dur {
        let mut handles = Vec::with_capacity(n_bufs);
        for b in &mut bufs {
            let off = ((idx % slots) * chunk_bytes) as u64;
            idx += 1;
            handles.push(unsafe { engine.submit_bulk_raw(1, off, chunk_bytes, b.as_mut_ptr()) }?);
        }
        for h in handles {
            let d = h.wait()?;
            total_bytes += d.bytes_read;
            total_reads += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    Ok((total_bytes as f64 / 1e9 / dt, total_reads))
}

fn bench_dual_qos_concurrent(
    engine: &Arc<DualQosEngine>,
    small_bytes: usize,
    bulk_bytes: usize,
    chunk_bytes: usize,
    dur: Duration,
) -> Result<(f64, f64, Vec<u64>)> {
    let stop = Arc::new(AtomicBool::new(false));
    let bulk_bytes_done = Arc::new(AtomicU64::new(0));

    let eng_b = Arc::clone(engine);
    let stop_b = Arc::clone(&stop);
    let bytes_b = Arc::clone(&bulk_bytes_done);
    let t_start = Instant::now();

    let thr_b = std::thread::spawn(move || -> Result<()> {
        let mut bufs: Vec<AlignedBuf> = (0..4).map(|_| AlignedBuf::new(chunk_bytes)).collect();
        let slots = bulk_bytes / chunk_bytes;
        let mut idx = 0usize;
        while !stop_b.load(Ordering::Acquire) {
            let mut hs = Vec::with_capacity(4);
            for b in &mut bufs {
                let off = ((idx % slots) * chunk_bytes) as u64;
                idx += 1;
                hs.push(unsafe { eng_b.submit_bulk_raw(1, off, chunk_bytes, b.as_mut_ptr()) }?);
            }
            for h in hs {
                let d = h.wait()?;
                bytes_b.fetch_add(d.bytes_read, Ordering::Relaxed);
            }
        }
        Ok(())
    });

    // Give Ring B 50 ms head start to saturate NVMe queue before Ring A begins sampling.
    std::thread::sleep(Duration::from_millis(50));

    // Measure individual single-read 4 KiB Ring A latency under full Ring B load!
    let mut dst = vec![0u8; 256];
    let mut lats = Vec::with_capacity(8192);
    let mut rng = 0xFEED_FACE_1234_5678u64;
    let max_off = (small_bytes - 4096) as u64;
    let a_t0 = Instant::now();
    let mut a_reads = 0u64;
    while a_t0.elapsed() < dur {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let off = (rng % max_off) & !63;
        let req = SmallReadReq {
            file_idx: 0,
            offset: off,
            len: 256,
            dst: dst.as_mut_ptr(),
        };
        let rt0 = Instant::now();
        let d = unsafe { engine.read_small_batch(vec![req]) }?;
        lats.push(rt0.elapsed().as_nanos() as u64);
        a_reads += d.count as u64;
    }
    let a_dt = a_t0.elapsed().as_secs_f64().max(1e-6);

    stop.store(true, Ordering::Release);
    thr_b.join().expect("Ring B bench thread panicked")?;
    let total_dt = t_start.elapsed().as_secs_f64().max(1e-6);
    let b_gbs = bulk_bytes_done.load(Ordering::Relaxed) as f64 / 1e9 / total_dt;
    lats.sort_unstable();
    Ok((b_gbs, a_reads as f64 / a_dt, lats))
}

fn verify_real_tfp5_dir(model_dir: &Path, opts: &TierIoOpts, sample_experts: usize) -> Result<()> {
    println!(
        "=== Real-Pack Zero-Repack TFP5 Verification ({}) ===",
        model_dir.display()
    );
    let t0 = Instant::now();
    let table = Tfp5ExpertExtentTable::open_dir(model_dir, &opts.nvme_dirs, Some(4))?;
    let meta_pct = if table.total_disk_bytes > 0 {
        100.0 * table.total_pinned_meta_bytes as f64 / table.total_disk_bytes as f64
    } else {
        0.0
    };
    println!(
        "[tfp5] indexed {} layer(s) in {:.1} ms | layout={:?} experts/layer={} | max_aligned_expert={:.2} MiB | pinned_meta={:.2} MiB / {:.2} GiB ({:.2}%) | devices={}",
        table.layers.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
        table.layers[0].layout,
        table.layers[0].num_experts,
        table.max_expert_aligned_bytes as f64 / (1024.0 * 1024.0),
        table.total_pinned_meta_bytes as f64 / (1024.0 * 1024.0),
        table.total_disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        meta_pct,
        table.device_distribution.len(),
    );

    let cfg = DualQosConfig {
        bulk_inflight_bytes: opts.bulk_inflight_bytes,
        bulk_chunk_bytes: opts.bulk_chunk_bytes,
        ..Default::default()
    };
    let engine = table.open_qos_engine(cfg)?;
    let mut buf = AlignedBuf::new(table.max_expert_aligned_bytes);

    let n_test = sample_experts.min(table.layers[0].num_experts).max(1);
    let mut total_bytes = 0u64;
    let mut total_ns = 0u64;
    for i in 0..n_test {
        let e = (i * 13) % table.layers[0].num_experts;
        let rep = table.stream_expert_verified(&engine, 0, e, &mut buf, true)?;
        total_bytes += rep.io_done.bytes_read;
        total_ns += rep.io_done.elapsed_ns;
    }
    let avg_ms = (total_ns as f64 / n_test as f64) / 1e6;
    let eff_gbs = (total_bytes as f64 / 1e9) / ((total_ns as f64) / 1e9).max(1e-9);
    let _ = File::open(&table.layers[0].path).map(|f| {
        let (r, t) = count_resident_pages(f.as_raw_fd(), (table.layers[0].file_bytes as usize).min(256 << 20)).unwrap_or((0, 0));
        println!("[tfp5] O_DIRECT={} | sampled {n_test} experts: 100% XXH64 PASS | avg={avg_ms:.2} ms/expert ({eff_gbs:.2} GB/s) | mincore sample={r}/{t} pages", engine.all_o_direct());
    });
    Ok(())
}
