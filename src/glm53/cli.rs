//! `glm53::cli` — CPU-only offline verification probes (`--probe-glm53-cpu`,
//! `--probe-glm53-pack`, `--probe-glm53-shard-plan`) safe to run with `CUDA_VISIBLE_DEVICES=""`
//! while all GPUs are busy!

use super::config::{CoreView, Glm53Config};
use super::pack::Glm53Pack;
use super::tok::load_tokenizer;
use super::tp::ship::{applies, plan_rank};
use crate::shard_plan::RankPlan;
use anyhow::{bail, Context, Result};
use std::path::Path;

pub fn try_dispatch(args: &[String]) -> Result<bool> {
    if args.iter().any(|a| a == "--probe-glm53-cpu") {
        run_probe_cpu()?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--probe-glm53-pack") {
        let dir = crate::arg_value(args, "--model-dir")
            .context("--probe-glm53-pack requires --model-dir <path>")?;
        let view = CoreView::parse(crate::arg_value(args, "--glm53-core-view"))?;
        run_probe_pack(Path::new(dir), view)?;
        return Ok(true);
    }
    if args.iter().any(|a| a == "--probe-glm53-shard-plan") {
        let dir = crate::arg_value(args, "--model-dir")
            .context("--probe-glm53-shard-plan requires --model-dir <path>")?;
        run_probe_shard_plan(Path::new(dir))?;
        return Ok(true);
    }
    Ok(false)
}

fn run_probe_cpu() -> Result<()> {
    let summary = super::cpu::run_cpu_oracle_suite()?;
    crate::rprintln!("[glm53-cpu-probe] PASS: {summary}");
    Ok(())
}

fn run_probe_pack(dir: &Path, view: Option<CoreView>) -> Result<()> {
    if !Glm53Config::is_glm53_dir(dir) {
        bail!("{} is not recognized as a GLM-5.3 / GLM-5.3-Flash pack", dir.display());
    }
    let pack = Glm53Pack::open(dir, view)?;
    let census = pack.verify_and_census()?;
    let tok = load_tokenizer(dir)?;
    let sample_ids = tok.encode("Hello GLM-5.3!", false)?;
    pack.evict_cache();
    crate::rprintln!(
        "[glm53-pack-probe] PASS: {census}; tokenizer vocab={} sample_ids={sample_ids:?}",
        tok.vocab_size()
    );
    Ok(())
}

fn run_probe_shard_plan(dir: &Path) -> Result<()> {
    for &world in &[2usize, 4, 8] {
        anyhow::ensure!(
            applies(dir, world),
            "glm53::tp::ship::applies({}, TP={world}) returned false",
            dir.display()
        );
        let mut rank_bytes = Vec::with_capacity(world);
        for r in 0..world {
            let plan = plan_rank(dir, world, r)?;
            let sz: u64 = plan
                .files
                .iter()
                .map(RankPlan::file_size)
                .sum::<Result<u64>>()?;
            rank_bytes.push(sz as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        let gib_s: Vec<String> = rank_bytes.iter().map(|g| format!("{g:.2}GiB")).collect();
        crate::rprintln!(
            "[glm53-shard-plan] PASS TP={world} ({}): ranks=[{}]",
            dir.file_name().unwrap_or_default().to_string_lossy(),
            gib_s.join(", ")
        );
    }
    Ok(())
}
