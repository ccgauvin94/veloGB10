//! Neutral cross-family tiered storage & Dual-QoS `O_DIRECT` + `io_uring` I/O engine (Phase 1).
//!
//! Unifies all low-latency Engram/PLE row reads and bulk `.tffp5` expert streaming onto a single
//! zero-dependency Linux `io_uring` substrate shared across all VeloEngine model families:
//! - [`uring`]: raw `io_uring` ring with `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`),
//!   `IORING_REGISTER_BUFFERS` (`IORING_OP_READ_FIXED`), `IOPRIO` class tags, and 4 KiB / 2 MiB
//!   THP `AlignedBuf`.
//! - [`qos`]: strict Dual-QoS scheduler separating **Ring A** (`QoS::LatencyCritical`, small
//!   `512 B–64 KiB` Engram/PLE lookups) from **Ring B** (`QoS::BulkBandwidth`, `1.5–12 MiB`
//!   `.tffp5` expert streaming) with per-NVMe (`st_dev`) in-flight byte caps and adaptive Ring-A
//!   yielding so bulk streaming never starves Engram/PLE tail latency.
//! - [`slack`]: `SlackTier` deadline-driven Host-RAM budget allocator using per-layer forward slack
//!   $\text{Slack}(L_i) = \sum_{\ell < L_i} \hat{T}_\ell$ to concentrate RAM on deadline-critical
//!   early layers (`L0/L1`) while streaming deep layers (`L11/L14/L21/L31`) latency-hidden from NVMe.
//! - [`tfp5_stream`]: zero-repack `Tfp5ExpertExtentTable` mapping unmodified `VeloQ1`/`VeloQ2`
//!   `moe_L*.tffp5` checkpoints (3-matrix SwiGLU and 2-matrix layouts) into 4 KiB-aligned
//!   single-read `O_DIRECT` expert extents with multi-NVMe directory striping and `XXH64` checks.
//! - [`bench`]: Phase 1 exit-gate synthetic Dual-QoS NVMe probe and live `.tffp5` bit-exact verifier
//!   (`--probe-tier-io`).

pub mod bench;
pub mod qos;
pub mod slack;
pub mod tfp5_stream;
pub mod uring;

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Alignment unit for Linux `O_DIRECT` block I/O.
pub const DIRECT_ALIGN: usize = 4096;

/// Neutral CLI/environment configuration resolved from `crate::opts`.
#[derive(Clone, Debug)]
pub struct TierIoOpts {
    /// Additional local NVMe directories for multi-NVMe layer striping (`--tier-nvme-dirs`).
    pub nvme_dirs: Vec<PathBuf>,
    /// Per-NVMe device bulk in-flight ceiling on Ring B in bytes (`--tier-bulk-inflight-mib`).
    pub bulk_inflight_bytes: usize,
    /// Ring B sub-read chunk size in bytes (`--tier-bulk-chunk-kib`).
    pub bulk_chunk_bytes: usize,
    /// Optional explicit Host-RAM budget for `SlackTier` Engram/PLE tables (`--engram-ram-gb`).
    /// `None` = `auto`.
    pub engram_ram_bytes: Option<u64>,
}

impl Default for TierIoOpts {
    fn default() -> Self {
        Self {
            nvme_dirs: Vec::new(),
            bulk_inflight_bytes: 4 << 20,
            bulk_chunk_bytes: 256 << 10,
            engram_ram_bytes: None,
        }
    }
}

impl TierIoOpts {
    /// Parse neutral tiered-I/O options from the engine options registry (`crate::opts`).
    pub fn from_opts() -> Self {
        let mut out = Self::default();
        if let Ok(raw) = crate::opts::var(crate::opt!("tier-nvme-dirs")) {
            out.nvme_dirs = parse_nvme_dirs(&raw);
        }
        if let Ok(raw) = crate::opts::var(crate::opt!("tier-bulk-inflight-mib")) {
            if let Ok(mib) = raw.trim().parse::<usize>() {
                out.bulk_inflight_bytes = mib.clamp(1, 512) << 20;
            }
        }
        if let Ok(raw) = crate::opts::var(crate::opt!("tier-bulk-chunk-kib")) {
            if let Ok(kib) = raw.trim().parse::<usize>() {
                let bytes = kib.clamp(64, 16384) << 10;
                out.bulk_chunk_bytes = (bytes / DIRECT_ALIGN).max(1) * DIRECT_ALIGN;
            }
        }
        if let Ok(raw) = crate::opts::var(crate::opt!("engram-ram-gb")) {
            let s = raw.trim();
            if !s.is_empty() && !s.eq_ignore_ascii_case("auto") {
                if let Ok(gb) = s.parse::<f64>() {
                    if gb.is_finite() && gb >= 0.0 {
                        out.engram_ram_bytes = Some((gb * (1024.0 * 1024.0 * 1024.0)) as u64);
                    }
                }
            }
        }
        out
    }
}

/// Parse a comma- or colon-separated list of NVMe directories, deduplicating and skipping empty entries.
pub fn parse_nvme_dirs(raw: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for part in raw.split([',', ':']) {
        let trimmed = part.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unset") {
            continue;
        }
        let p = PathBuf::from(trimmed);
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

/// Resolve the backing block device identifier (`st_dev`) for `path` so Ring B enforces per-NVMe
/// in-flight byte budgets independently across striped NVMe drives.
pub fn backing_device_id(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.dev()).unwrap_or(0)
}

/// Round `n` up to a multiple of `align` (power of two).
#[inline]
pub const fn align_up_u64(n: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (n + align - 1) & !(align - 1)
}

/// Round `n` down to a multiple of `align` (power of two).
#[inline]
pub const fn align_down_u64(n: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    n & !(align - 1)
}

/// Current Linux OS page-cache + buffers size in bytes from `/proc/meminfo` (`Cached` + `Buffers`).
pub fn os_page_cache_bytes() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut cached_kib = None;
    let mut buffers_kib = None;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("Cached:") {
            cached_kib = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("Buffers:") {
            buffers_kib = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok());
        }
    }
    Some((cached_kib.unwrap_or(0) + buffers_kib.unwrap_or(0)) * 1024)
}

/// Count how many 4 KiB pages of `file` (over `[0, len)`) are currently resident in the Linux OS
/// page cache via `mmap` + `mincore`. Used to prove `O_DIRECT` causes zero page-cache growth.
pub fn count_resident_pages(fd: i32, len: usize) -> std::io::Result<(usize, usize)> {
    if len == 0 {
        return Ok((0, 0));
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let total_pages = len.div_ceil(page);
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    let mut vec = vec![0u8; total_pages];
    let rc = unsafe { libc::mincore(ptr, len, vec.as_mut_ptr()) };
    let err = if rc != 0 {
        Some(std::io::Error::last_os_error())
    } else {
        None
    };
    unsafe {
        libc::munmap(ptr, len);
    }
    if let Some(e) = err {
        return Err(e);
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    Ok((resident, total_pages))
}
