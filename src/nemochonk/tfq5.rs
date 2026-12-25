//! `nemochonk::tfq5` — `VeloQ1` 2-matrix clamped-`ReLU²` `TFP5` v5 / `PWV5` v5 reader for
//! NemoChonk (`moe_L{ckpt_idx:02}.tffp5` + `moe_mtp.tffp5` + `pw_v5_tables.bin`).
//!
//! Reuses the binary container specification and `ParallelTfq5Reader` (`pread` + `XXH64` +
//! `POSIX_FADV_DONTNEED`) directly from `crate::ergo::tfq5` and `crate::tfq5::parallel`.

pub use crate::ergo::tfq5::{
    f16_to_f32, f32_to_e4m3_fn, f32_to_f16_rne, fwht128_f32, tfq5_gemv_f32, xxh64, PwV5Header,
    Tfp5Header, Tfp5TensorMeta, Tfq5Tables, INV_SQRT128, PWV5_LUT_SHIFT, PWV5_LUT_SIZE,
    PWV5_MAGIC, PWV5_MUL_CONST, PWV5_SEED_INIT, PWV5_VERSION, TFP5_ALIGN,
    TFP5_FLAG_PER_ROWBLK_RATE, TFP5_MAGIC, TFP5_VERSION, TFQ5_BLOCK,
};
pub use crate::tfq5::parallel::ParallelTfq5Reader;

use anyhow::{ensure, Result};
use std::path::{Path, PathBuf};

/// Expected `.tffp5` path for a trunk MoE block at checkpoint index `ckpt_idx`.
pub fn tfp5_layer_path(dir: &Path, ckpt_idx: usize) -> PathBuf {
    dir.join(format!("moe_L{ckpt_idx:02}.tffp5"))
}

/// Expected `.tffp5` path for the bundled 1-layer MoE MTP module.
pub fn tfp5_mtp_path(dir: &Path) -> PathBuf {
    dir.join("moe_mtp.tffp5")
}

/// Load and `XXH64`-verify shared `pw_v5_tables.bin` from `dir`.
pub fn load_pwv5_tables(dir: &Path) -> Result<Tfq5Tables> {
    let p = dir.join("pw_v5_tables.bin");
    ensure!(p.is_file(), "missing {}", p.display());
    Tfq5Tables::load(&p)
}
