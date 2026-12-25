//! Dual-QoS `O_DIRECT` + `io_uring` storage scheduler (`Ring A` Latency-Critical + `Ring B` Bulk).
//!
//! Architecture:
//! - **Ring A (`QoS::LatencyCritical`)**: Dedicated `io_uring` thread with registered fixed files
//!   (`IORING_REGISTER_FILES` / `IOSQE_FIXED_FILE`) and a registered fixed staging slab
//!   (`IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED`, default `128 × 8 KiB = 1 MiB`) for tiny
//!   `512 B–64 KiB` random Engram/PLE row reads. Tracks an atomic `ring_a_active` counter so Ring B
//!   yields NVMe controller queue depth whenever Ring A has work in flight.
//! - **Ring B (`QoS::BulkBandwidth`)**: Dedicated `io_uring` thread with registered fixed files
//!   for contiguous `1.5–12 MiB` `.tffp5` expert weight streaming straight into caller-owned
//!   4 KiB-aligned buffers (`0` extra copies!). Enforces a strict **per-backing-device (`st_dev`)**
//!   in-flight byte cap (`bulk_inflight_bytes`, default `16 MiB`) and slices bulk transfers into
//!   `bulk_chunk_bytes` sub-reads (adapting down when `ring_a_active > 0`) so NVMe controller
//!   queues never starve Ring A's latency-critical Engram/PLE reads.

use super::uring::{ioprio_value, AlignedBuf, Ring, IOPRIO_CLASS_BE, IOPRIO_CLASS_RT};
use super::{align_down_u64, align_up_u64, backing_device_id, DIRECT_ALIGN};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const RING_A_SLOTS: usize = 128;
/// Each Ring-A fixed slot is 8 KiB (covers any <= 4 KiB unaligned Engram/PLE row crossing 1 page).
const RING_A_SLOT_BYTES: usize = 8192;
const RING_B_ENTRIES: u32 = 128;
const MAX_RETRIES: u32 = 5;
const PARK_AFTER: Duration = Duration::from_millis(50);
/// Keep Ring B in low-queue-depth yield mode for 2 ms after Ring A activity so consecutive
/// Ring-A Engram/PLE batches inside a decode step never collide with a refilled bulk NVMe queue.
const RING_A_HYSTERESIS_NS: u64 = 2_000_000;

/// Hardware-calibrated NVMe performance profile measured via [`DualQosEngine::calibrate_profile`].
/// Allows `DualQosEngine` and `SlackTier` to adapt automatically across PCIe Gen5 (`~8–14 GB/s`,
/// `< 250 µs` p99), PCIe Gen4 (`~3.5–8 GB/s`, `350–800 µs` p99), RAID-0 arrays, and slower SSDs.
#[derive(Clone, Copy, Debug)]
pub struct DeviceIoProfile {
    pub seq_gbs: f64,
    pub rand_p50_us: f64,
    pub rand_p99_us: f64,
    pub tier_label: &'static str,
    pub recommended_bulk_inflight_bytes: usize,
    pub recommended_yield_inflight_bytes: usize,
    pub recommended_bulk_chunk_bytes: usize,
    pub recommended_yield_chunk_bytes: usize,
}

impl DeviceIoProfile {
    /// Derive optimal Ring-B QoS parameters from measured sequential throughput and Ring-A 4 KiB
    /// random-read `p99` latency (calibrated against live Gen5 MP700 MICRO & 4 TB Gen4 Samsung runs).
    pub fn from_measured(seq_gbs: f64, rand_p50_us: f64, rand_p99_us: f64) -> Self {
        if seq_gbs >= 10.0 && rand_p99_us <= 300.0 {
            Self {
                seq_gbs,
                rand_p50_us,
                rand_p99_us,
                tier_label: "Gen5-Fast/RAID",
                recommended_bulk_inflight_bytes: 8 << 20,
                recommended_yield_inflight_bytes: 1 << 20,
                recommended_bulk_chunk_bytes: 512 << 10,
                recommended_yield_chunk_bytes: 256 << 10,
            }
        } else if seq_gbs >= 6.0 && rand_p99_us <= 350.0 {
            Self {
                seq_gbs,
                rand_p50_us,
                rand_p99_us,
                tier_label: "Gen5-x4",
                recommended_bulk_inflight_bytes: 4 << 20,
                recommended_yield_inflight_bytes: 512 << 10,
                recommended_bulk_chunk_bytes: 256 << 10,
                recommended_yield_chunk_bytes: 128 << 10,
            }
        } else if seq_gbs >= 3.0 {
            // PCIe Gen4 NVMe (e.g. 4 TB Samsung MZALC4T0): high sequential (~6-8 GB/s) but higher
            // random-4KiB tail (400-800 us); keep 4 MiB idle / 1 MiB yield so concurrent bulk stays
            // brisk (~3-5 GB/s) without over-throttling Ring B under bursty Engram reads.
            Self {
                seq_gbs,
                rand_p50_us,
                rand_p99_us,
                tier_label: "Gen4-NVMe",
                recommended_bulk_inflight_bytes: 4 << 20,
                recommended_yield_inflight_bytes: 1 << 20,
                recommended_bulk_chunk_bytes: 256 << 10,
                recommended_yield_chunk_bytes: 128 << 10,
            }
        } else {
            // Slower Gen3 / SATA / NAS backing store: cap in-flight tightly to avoid multi-ms HoL.
            Self {
                seq_gbs,
                rand_p50_us,
                rand_p99_us,
                tier_label: "Gen3/Slow-Storage",
                recommended_bulk_inflight_bytes: 2 << 20,
                recommended_yield_inflight_bytes: 256 << 10,
                recommended_bulk_chunk_bytes: 128 << 10,
                recommended_yield_chunk_bytes: 64 << 10,
            }
        }
    }

    /// Build a calibrated [`DualQosConfig`] matching this measured storage device.
    pub fn to_qos_config(&self) -> DualQosConfig {
        DualQosConfig {
            bulk_inflight_bytes: self.recommended_bulk_inflight_bytes,
            bulk_yield_inflight_bytes: self.recommended_yield_inflight_bytes,
            bulk_chunk_bytes: self.recommended_bulk_chunk_bytes,
            bulk_yield_chunk_bytes: self.recommended_yield_chunk_bytes,
            ..Default::default()
        }
    }
}

/// Configuration for [`DualQosEngine`].
#[derive(Clone, Debug)]
pub struct DualQosConfig {
    /// Per-NVMe-device in-flight bulk byte ceiling on Ring B when Ring A is idle.
    pub bulk_inflight_bytes: usize,
    /// Per-NVMe-device in-flight bulk byte ceiling on Ring B while Ring A has active reads.
    pub bulk_yield_inflight_bytes: usize,
    /// Sub-read chunk size for Ring B bulk reads (must be 4 KiB aligned).
    pub bulk_chunk_bytes: usize,
    /// Sub-read chunk size for Ring B while Ring A is active (smaller chunks reduce NVMe HoL).
    pub bulk_yield_chunk_bytes: usize,
    /// Try `O_DIRECT` when opening files (recommended `true`; transparently falls back if fs refuses).
    pub try_o_direct: bool,
    /// Try `IOPRIO_CLASS_RT` / `IOPRIO_CLASS_BE` SQE hints (auto-degrades to `0` on `EPERM`).
    pub use_ioprio: bool,
}

impl Default for DualQosConfig {
    fn default() -> Self {
        Self {
            bulk_inflight_bytes: 4 << 20,
            bulk_yield_inflight_bytes: 512 << 10,
            bulk_chunk_bytes: 256 << 10,
            bulk_yield_chunk_bytes: 128 << 10,
            try_o_direct: true,
            use_ioprio: true,
        }
    }
}

/// Metadata for a file registered on [`DualQosEngine`].
#[derive(Debug)]
pub struct RegisteredFileInfo {
    pub file_idx: usize,
    pub path: PathBuf,
    pub dev_id: u64,
    pub file_len: u64,
    pub o_direct: bool,
}

struct OpenedFile {
    _file: File,
    fd: i32,
    path: PathBuf,
    dev_id: u64,
    file_len: u64,
    o_direct: bool,
}

/// One small random read routed through Ring A (`QoS::LatencyCritical`).
#[derive(Clone, Copy, Debug)]
pub struct SmallReadReq {
    /// Index returned by [`DualQosEngine::open`].
    pub file_idx: usize,
    /// Exact byte offset inside the file (need not be 4 KiB aligned).
    pub offset: u64,
    /// Exact payload length in bytes (`1..=4096`).
    pub len: usize,
    /// Destination host buffer pointer (must stay valid until the batch completes).
    pub dst: *mut u8,
}
unsafe impl Send for SmallReadReq {}

/// Completion report for a Ring A batch.
#[derive(Clone, Debug)]
pub struct SmallBatchDone {
    pub count: usize,
    pub bytes_read: u64,
    pub elapsed_ns: u64,
    pub max_item_ns: u64,
}

/// Handle to an asynchronously submitted Ring A batch.
pub struct SmallBatchHandle {
    rx: mpsc::Receiver<Result<SmallBatchDone>>,
}

impl SmallBatchHandle {
    pub fn wait(self) -> Result<SmallBatchDone> {
        self.rx
            .recv()
            .map_err(|_| anyhow!("tier_io Ring A worker stopped before completing batch"))?
    }
}

/// Completion report for a Ring B bulk aligned read.
#[derive(Clone, Debug)]
pub struct BulkReadDone {
    pub bytes_read: u64,
    pub elapsed_ns: u64,
    pub chunks: usize,
}

/// Handle to an asynchronously submitted Ring B bulk read.
pub struct BulkReadHandle {
    rx: mpsc::Receiver<Result<BulkReadDone>>,
}

impl BulkReadHandle {
    pub fn wait(self) -> Result<BulkReadDone> {
        self.rx
            .recv()
            .map_err(|_| anyhow!("tier_io Ring B worker stopped before completing bulk read"))?
    }

    /// Non-blocking completion probe used by `moe_tier` async lookahead prefetch to overlap
    /// NVMe reads and PCIe H2D transfers with attention while staying responsive to `req_seq`.
    #[inline]
    pub fn try_wait(&self) -> Option<Result<BulkReadDone>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow!("tier_io Ring B worker stopped before completing bulk read")))
            }
        }
    }
}

/// Live atomic telemetry counters across Ring A and Ring B.
#[derive(Default)]
pub struct QosMetrics {
    pub ring_a_reads: AtomicU64,
    pub ring_a_bytes: AtomicU64,
    pub ring_a_errors: AtomicU64,
    pub ring_a_max_ns: AtomicU64,
    pub ring_a_fixed_buf_used: AtomicBool,
    pub ring_a_fixed_files_used: AtomicBool,
    pub ring_b_reads: AtomicU64,
    pub ring_b_chunks: AtomicU64,
    pub ring_b_bytes: AtomicU64,
    pub ring_b_errors: AtomicU64,
    pub ring_b_max_ns: AtomicU64,
    pub ring_b_yield_throttles: AtomicU64,
    pub ring_b_fixed_files_used: AtomicBool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QosMetricsSnapshot {
    pub ring_a_reads: u64,
    pub ring_a_bytes: u64,
    pub ring_a_errors: u64,
    pub ring_a_max_ns: u64,
    pub ring_a_fixed_buf_used: bool,
    pub ring_a_fixed_files_used: bool,
    pub ring_b_reads: u64,
    pub ring_b_chunks: u64,
    pub ring_b_bytes: u64,
    pub ring_b_errors: u64,
    pub ring_b_max_ns: u64,
    pub ring_b_yield_throttles: u64,
    pub ring_b_fixed_files_used: bool,
}

impl QosMetrics {
    pub fn snapshot(&self) -> QosMetricsSnapshot {
        QosMetricsSnapshot {
            ring_a_reads: self.ring_a_reads.load(Ordering::Relaxed),
            ring_a_bytes: self.ring_a_bytes.load(Ordering::Relaxed),
            ring_a_errors: self.ring_a_errors.load(Ordering::Relaxed),
            ring_a_max_ns: self.ring_a_max_ns.load(Ordering::Relaxed),
            ring_a_fixed_buf_used: self.ring_a_fixed_buf_used.load(Ordering::Relaxed),
            ring_a_fixed_files_used: self.ring_a_fixed_files_used.load(Ordering::Relaxed),
            ring_b_reads: self.ring_b_reads.load(Ordering::Relaxed),
            ring_b_chunks: self.ring_b_chunks.load(Ordering::Relaxed),
            ring_b_bytes: self.ring_b_bytes.load(Ordering::Relaxed),
            ring_b_errors: self.ring_b_errors.load(Ordering::Relaxed),
            ring_b_max_ns: self.ring_b_max_ns.load(Ordering::Relaxed),
            ring_b_yield_throttles: self.ring_b_yield_throttles.load(Ordering::Relaxed),
            ring_b_fixed_files_used: self.ring_b_fixed_files_used.load(Ordering::Relaxed),
        }
    }
}

struct RingABatchMsg {
    reqs: Vec<SmallReadReq>,
    reply: mpsc::Sender<Result<SmallBatchDone>>,
    submitted_at: Instant,
}

struct RingBMsg {
    file_idx: usize,
    aligned_off: u64,
    aligned_len: usize,
    dst: *mut u8,
    reply: mpsc::Sender<Result<BulkReadDone>>,
    submitted_at: Instant,
}
unsafe impl Send for RingBMsg {}

struct SharedQueue<T> {
    mu: Mutex<VecDeque<T>>,
    cv: Condvar,
    has: AtomicBool,
}

impl<T> SharedQueue<T> {
    fn new() -> Self {
        Self {
            mu: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            has: AtomicBool::new(false),
        }
    }

    fn push(&self, item: T) {
        let mut g = self.mu.lock().unwrap();
        g.push_back(item);
        self.has.store(true, Ordering::Release);
        self.cv.notify_one();
    }

    fn wake(&self) {
        let _g = self.mu.lock().unwrap();
        self.cv.notify_all();
    }
}

struct FileDesc {
    fd: i32,
    dev_id: u64,
    file_len: u64,
}

/// Dual-QoS `O_DIRECT` + `io_uring` engine shared across Ring A (latency-critical Engram/PLE)
/// and Ring B (bounded bulk `.tffp5` expert streaming).
pub struct DualQosEngine {
    files: Vec<OpenedFile>,
    epoch: Instant,
    stop: Arc<AtomicBool>,
    ring_a_active: Arc<AtomicUsize>,
    ring_a_last_ns: Arc<AtomicU64>,
    ring_a_q: Arc<SharedQueue<RingABatchMsg>>,
    ring_b_q: Arc<SharedQueue<RingBMsg>>,
    metrics: Arc<QosMetrics>,
    ring_a_thr: Option<JoinHandle<()>>,
    ring_b_thr: Option<JoinHandle<()>>,
}

impl DualQosEngine {
    /// Open `paths` (preferring `O_DIRECT`) and start the Ring A and Ring B `io_uring` workers.
    pub fn open<P: AsRef<Path>>(paths: &[P], cfg: DualQosConfig) -> Result<Self> {
        ensure!(!paths.is_empty(), "DualQosEngine requires at least one file");
        ensure!(
            cfg.bulk_chunk_bytes >= DIRECT_ALIGN && cfg.bulk_chunk_bytes % DIRECT_ALIGN == 0,
            "bulk_chunk_bytes ({}) must be a non-zero multiple of {DIRECT_ALIGN}",
            cfg.bulk_chunk_bytes
        );

        let mut files = Vec::with_capacity(paths.len());
        let mut descs = Vec::with_capacity(paths.len());
        for p in paths {
            let path = p.as_ref().to_path_buf();
            let (file, o_direct) = if cfg.try_o_direct {
                match OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path)
                {
                    Ok(f) => (f, true),
                    Err(_) => (
                        File::open(&path)
                            .with_context(|| format!("tier_io: open {}", path.display()))?,
                        false,
                    ),
                }
            } else {
                (
                    File::open(&path)
                        .with_context(|| format!("tier_io: open {}", path.display()))?,
                    false,
                )
            };
            let file_len = file
                .metadata()
                .with_context(|| format!("tier_io: stat {}", path.display()))?
                .len();
            let dev_id = backing_device_id(&path);
            let fd = file.as_raw_fd();
            descs.push(FileDesc {
                fd,
                dev_id,
                file_len,
            });
            files.push(OpenedFile {
                _file: file,
                fd,
                path,
                dev_id,
                file_len,
                o_direct,
            });
        }

        let epoch = Instant::now();
        let descs = Arc::new(descs);
        let stop = Arc::new(AtomicBool::new(false));
        let ring_a_active = Arc::new(AtomicUsize::new(0));
        let ring_a_last_ns = Arc::new(AtomicU64::new(0));
        let ring_a_q = Arc::new(SharedQueue::new());
        let ring_b_q = Arc::new(SharedQueue::new());
        let metrics = Arc::new(QosMetrics::default());

        let (ra_tx, ra_rx) = mpsc::channel();
        let ra_thr = {
            let descs = Arc::clone(&descs);
            let stop = Arc::clone(&stop);
            let active = Arc::clone(&ring_a_active);
            let last_ns = Arc::clone(&ring_a_last_ns);
            let q = Arc::clone(&ring_a_q);
            let m = Arc::clone(&metrics);
            let use_ioprio = cfg.use_ioprio;
            std::thread::Builder::new()
                .name("tier-io-ring-a".into())
                .spawn(move || ring_a_worker(descs, epoch, stop, active, last_ns, q, m, use_ioprio, ra_tx))
                .context("spawn tier-io-ring-a")?
        };
        ra_rx
            .recv()
            .map_err(|_| anyhow!("tier-io-ring-a failed before init"))??;

        let (rb_tx, rb_rx) = mpsc::channel();
        let rb_thr = {
            let descs = Arc::clone(&descs);
            let stop = Arc::clone(&stop);
            let active = Arc::clone(&ring_a_active);
            let last_ns = Arc::clone(&ring_a_last_ns);
            let q = Arc::clone(&ring_b_q);
            let m = Arc::clone(&metrics);
            let cfg_b = cfg.clone();
            std::thread::Builder::new()
                .name("tier-io-ring-b".into())
                .spawn(move || ring_b_worker(descs, epoch, stop, active, last_ns, q, m, cfg_b, rb_tx))
                .context("spawn tier-io-ring-b")?
        };
        rb_rx
            .recv()
            .map_err(|_| anyhow!("tier-io-ring-b failed before init"))??;

        Ok(Self {
            files,
            epoch,
            stop,
            ring_a_active,
            ring_a_last_ns,
            ring_a_q,
            ring_b_q,
            metrics,
            ring_a_thr: Some(ra_thr),
            ring_b_thr: Some(rb_thr),
        })
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn file_info(&self, idx: usize) -> Option<RegisteredFileInfo> {
        self.files.get(idx).map(|f| RegisteredFileInfo {
            file_idx: idx,
            path: f.path.clone(),
            dev_id: f.dev_id,
            file_len: f.file_len,
            o_direct: f.o_direct,
        })
    }

    pub fn all_o_direct(&self) -> bool {
        self.files.iter().all(|f| f.o_direct)
    }

    pub fn raw_fd(&self, idx: usize) -> Option<i32> {
        self.files.get(idx).map(|f| f.fd)
    }

    pub fn metrics(&self) -> QosMetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Run a fast (~10–30 ms) boot micro-probe on registered file `file_idx` (32 random 4 KiB
    /// Ring-A reads + 4 × 1 MiB Ring-B bulk reads) to measure live Gen4/Gen5 NVMe speed and
    /// tail latency for automatic [`DualQosConfig`] and `SlackTier` calibration.
    pub fn calibrate_profile(&self, file_idx: usize) -> Result<DeviceIoProfile> {
        let info = self
            .file_info(file_idx)
            .with_context(|| format!("calibrate_profile: invalid file_idx {file_idx}"))?;
        ensure!(
            info.file_len >= (4 << 20),
            "calibrate_profile requires a >= 4 MiB file (got {} B)",
            info.file_len
        );

        // 1. Sample 8 × 2 MiB (= 16 MiB) concurrent Ring-B bulk reads FIRST (before Ring A sets
        //    its 2 ms hysteresis window!) to measure unthrottled peak sequential NVMe GB/s.
        let chunk = 2usize << 20;
        let n_chunks = ((info.file_len as usize) / chunk).clamp(1, 8);
        let mut bufs: Vec<AlignedBuf> = (0..n_chunks).map(|_| AlignedBuf::new(chunk)).collect();
        let slots = (info.file_len as usize) / chunk;
        let t_seq = Instant::now();
        let mut hs = Vec::with_capacity(n_chunks);
        for (i, b) in bufs.iter_mut().enumerate() {
            let off = ((i % slots.max(1)) * chunk) as u64;
            hs.push(unsafe { self.submit_bulk_raw(file_idx, off, chunk, b.as_mut_ptr()) }?);
        }
        let mut tot_bytes = 0u64;
        for h in hs {
            tot_bytes += h.wait()?.bytes_read;
        }
        let seq_gbs = (tot_bytes as f64 / 1e9) / t_seq.elapsed().as_secs_f64().max(1e-6);

        // 2. Sample 32 random 4 KiB Ring-A reads to measure real p50 / p99 random latency.
        let mut dst = vec![0u8; 256];
        let mut lats_ns = Vec::with_capacity(32);
        let max_off = info.file_len - 4096;
        let mut rng = 0x517C_C1B7_2722_0A95u64 ^ info.dev_id;
        for _ in 0..32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let off = (rng % max_off) & !63;
            let t0 = Instant::now();
            let _ = unsafe {
                self.read_small_batch(vec![SmallReadReq {
                    file_idx,
                    offset: off,
                    len: 256,
                    dst: dst.as_mut_ptr(),
                }])
            }?;
            lats_ns.push(t0.elapsed().as_nanos() as u64);
        }
        lats_ns.sort_unstable();
        let p50_us = lats_ns[lats_ns.len() / 2] as f64 / 1000.0;
        let p99_us = lats_ns[(lats_ns.len() * 99 / 100).min(lats_ns.len() - 1)] as f64 / 1000.0;

        Ok(DeviceIoProfile::from_measured(seq_gbs, p50_us, p99_us))
    }

    /// Submit a latency-critical small random-read batch on **Ring A** (`QoS::LatencyCritical`).
    ///
    /// # Safety
    /// Every `req.dst` pointer must remain valid and uniquely writable for `req.len` bytes until
    /// the returned [`SmallBatchHandle::wait`] completes.
    pub unsafe fn submit_small_batch(&self, reqs: Vec<SmallReadReq>) -> Result<SmallBatchHandle> {
        for r in &reqs {
            ensure!(
                r.file_idx < self.files.len(),
                "Ring A file_idx {} out of range ({})",
                r.file_idx,
                self.files.len()
            );
            ensure!(
                r.len > 0 && r.len <= DIRECT_ALIGN,
                "Ring A small read len {} must be in 1..={DIRECT_ALIGN}",
                r.len
            );
            let flen = self.files[r.file_idx].file_len;
            ensure!(
                r.offset.saturating_add(r.len as u64) <= flen,
                "Ring A read [{}, {}) exceeds file length {}",
                r.offset,
                r.offset.saturating_add(r.len as u64),
                flen
            );
        }
        let (tx, rx) = mpsc::channel();
        if reqs.is_empty() {
            let _ = tx.send(Ok(SmallBatchDone {
                count: 0,
                bytes_read: 0,
                elapsed_ns: 0,
                max_item_ns: 0,
            }));
            return Ok(SmallBatchHandle { rx });
        }
        let now_ns = self.epoch.elapsed().as_nanos().max(1) as u64;
        self.ring_a_last_ns.store(now_ns, Ordering::Release);
        self.ring_a_active.fetch_add(reqs.len(), Ordering::SeqCst);
        self.ring_a_q.push(RingABatchMsg {
            reqs,
            reply: tx,
            submitted_at: Instant::now(),
        });
        Ok(SmallBatchHandle { rx })
    }

    /// Synchronous convenience wrapper over [`DualQosEngine::submit_small_batch`].
    ///
    /// # Safety
    /// Same pointer-validity requirements as `submit_small_batch`.
    pub unsafe fn read_small_batch(&self, reqs: Vec<SmallReadReq>) -> Result<SmallBatchDone> {
        self.submit_small_batch(reqs)?.wait()
    }

    /// Submit a bulk 4 KiB-aligned read on **Ring B** (`QoS::BulkBandwidth`) straight into `dst`.
    ///
    /// # Safety
    /// `dst` must be 4 KiB-aligned (`(dst as usize) % 4096 == 0`) and remain valid for
    /// `aligned_len` bytes until [`BulkReadHandle::wait`] completes.
    pub unsafe fn submit_bulk_raw(
        &self,
        file_idx: usize,
        aligned_off: u64,
        aligned_len: usize,
        dst: *mut u8,
    ) -> Result<BulkReadHandle> {
        ensure!(
            file_idx < self.files.len(),
            "Ring B file_idx {file_idx} out of range ({})",
            self.files.len()
        );
        ensure!(
            aligned_off % DIRECT_ALIGN as u64 == 0,
            "Ring B offset {aligned_off} must be {DIRECT_ALIGN}-aligned"
        );
        ensure!(
            aligned_len > 0 && aligned_len % DIRECT_ALIGN == 0,
            "Ring B len {aligned_len} must be a non-zero multiple of {DIRECT_ALIGN}"
        );
        ensure!(
            (dst as usize) % DIRECT_ALIGN == 0,
            "Ring B dst pointer must be {DIRECT_ALIGN}-aligned"
        );
        let (tx, rx) = mpsc::channel();
        self.ring_b_q.push(RingBMsg {
            file_idx,
            aligned_off,
            aligned_len,
            dst,
            reply: tx,
            submitted_at: Instant::now(),
        });
        Ok(BulkReadHandle { rx })
    }

    /// Blocking convenience wrapper that reads `aligned_len` bytes from `file_idx` at `aligned_off`
    /// straight into `dst` (`AlignedBuf`, `dst.len >= aligned_len`).
    pub fn read_bulk_into(
        &self,
        file_idx: usize,
        aligned_off: u64,
        aligned_len: usize,
        dst: &mut AlignedBuf,
    ) -> Result<BulkReadDone> {
        ensure!(
            dst.len >= aligned_len,
            "Ring B AlignedBuf too small ({} < {})",
            dst.len,
            aligned_len
        );
        unsafe { self.submit_bulk_raw(file_idx, aligned_off, aligned_len, dst.as_mut_ptr()) }?
            .wait()
    }
}

impl Drop for DualQosEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.ring_a_q.wake();
        self.ring_b_q.wake();
        if let Some(h) = self.ring_a_thr.take() {
            let _ = h.join();
        }
        if let Some(h) = self.ring_b_thr.take() {
            let _ = h.join();
        }
        // Keep `files` alive until both worker threads have exited and unregistered them!
        let _ = &self.files;
    }
}

#[allow(clippy::too_many_arguments)]
fn ring_a_worker(
    descs: Arc<Vec<FileDesc>>,
    epoch: Instant,
    stop: Arc<AtomicBool>,
    ring_a_active: Arc<AtomicUsize>,
    ring_a_last_ns: Arc<AtomicU64>,
    q: Arc<SharedQueue<RingABatchMsg>>,
    metrics: Arc<QosMetrics>,
    use_ioprio: bool,
    ready: mpsc::Sender<Result<()>>,
) {
    crate::cpu_affinity::pin_worker();
    let mut ring = match Ring::new(RING_A_SLOTS as u32) {
        Ok(r) => Some(r),
        Err(_) => None,
    };
    let mut stage = AlignedBuf::new(RING_A_SLOTS * RING_A_SLOT_BYTES);
    let stage_ptr = stage.as_mut_ptr();

    let mut fixed_files = false;
    let mut fixed_bufs = false;
    if let Some(r) = ring.as_mut() {
        let fds: Vec<i32> = descs.iter().map(|d| d.fd).collect();
        if r.register_files(&fds).is_ok() {
            fixed_files = true;
        }
        let iov = [stage.as_iovec()];
        if unsafe { r.register_buffers(&iov) }.is_ok() {
            fixed_bufs = true;
        }
    }
    metrics
        .ring_a_fixed_files_used
        .store(fixed_files, Ordering::Relaxed);
    metrics
        .ring_a_fixed_buf_used
        .store(fixed_bufs, Ordering::Relaxed);

    let mut cur_ioprio = if use_ioprio {
        ioprio_value(IOPRIO_CLASS_RT, 0)
    } else {
        0u16
    };

    let _ = ready.send(Ok(()));
    drop(ready);

    let mut last_work = Instant::now();
    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        let maybe_msg = if q.has.load(Ordering::Acquire) {
            let mut g = q.mu.lock().unwrap();
            let m = g.pop_front();
            if g.is_empty() {
                q.has.store(false, Ordering::Release);
            }
            m
        } else {
            None
        };

        let Some(msg) = maybe_msg else {
            if last_work.elapsed() < PARK_AFTER {
                std::hint::spin_loop();
                continue;
            }
            let mut g = q.mu.lock().unwrap();
            while g.is_empty() && !stop.load(Ordering::Acquire) {
                let (ng, _) = q.cv.wait_timeout(g, Duration::from_millis(20)).unwrap();
                g = ng;
            }
            continue;
        };
        last_work = Instant::now();

        let count = msg.reqs.len();
        let res = match ring.as_mut() {
            Some(r) => exec_ring_a_batch(
                r,
                &descs,
                stage_ptr,
                fixed_files,
                fixed_bufs,
                &mut cur_ioprio,
                &msg.reqs,
                &metrics,
            ),
            None => exec_ring_a_pread_fallback(&descs, &msg.reqs, &metrics),
        };
        ring_a_last_ns.store(epoch.elapsed().as_nanos().max(1) as u64, Ordering::Release);
        ring_a_active.fetch_sub(count, Ordering::SeqCst);
        let elapsed_ns = msg.submitted_at.elapsed().as_nanos() as u64;
        let out = res.map(|(bytes_read, max_item_ns)| SmallBatchDone {
            count,
            bytes_read,
            elapsed_ns,
            max_item_ns,
        });
        let _ = msg.reply.send(out);
    }
    drop(ring);
    drop(stage);
}

#[allow(clippy::too_many_arguments)]
fn exec_ring_a_batch(
    ring: &mut Ring,
    descs: &[FileDesc],
    stage_ptr: *mut u8,
    fixed_files: bool,
    fixed_bufs: bool,
    cur_ioprio: &mut u16,
    reqs: &[SmallReadReq],
    metrics: &QosMetrics,
) -> Result<(u64, u64)> {
    struct SlotState {
        req_idx: usize,
        intra: usize,
        aligned_off: u64,
        aligned_len: usize,
        retries: u32,
        sqe_ioprio: u16,
        started: Instant,
    }

    let mut free: Vec<usize> = (0..RING_A_SLOTS).rev().collect();
    let mut inflight: Vec<Option<SlotState>> = (0..RING_A_SLOTS).map(|_| None).collect();
    let mut pending: VecDeque<(usize, u32)> = (0..reqs.len()).map(|i| (i, 0u32)).collect();
    let mut outstanding = 0usize;
    let mut total_bytes = 0u64;
    let mut max_item_ns = 0u64;
    let mut first_err: Option<anyhow::Error> = None;

    while !pending.is_empty() || outstanding > 0 {
        let mut pushed = 0usize;
        while !pending.is_empty() && !free.is_empty() && first_err.is_none() {
            let (req_idx, retries) = pending.pop_front().unwrap();
            let req = reqs[req_idx];
            let desc = &descs[req.file_idx];
            let aligned_off = align_down_u64(req.offset, DIRECT_ALIGN as u64);
            let intra = (req.offset - aligned_off) as usize;
            let end = req.offset + req.len as u64;
            let aligned_end = align_up_u64(end, DIRECT_ALIGN as u64);
            // Clamp to file_len only for non-O_DIRECT; for O_DIRECT Linux accepts aligned_len at EOF
            // and returns the actual bytes up to EOF.
            let aligned_len = (aligned_end - aligned_off) as usize;
            debug_assert!(aligned_len <= RING_A_SLOT_BYTES);

            let slot = free.pop().unwrap();
            let buf = unsafe { stage_ptr.add(slot * RING_A_SLOT_BYTES) };
            let fd_arg = if fixed_files {
                req.file_idx as i32
            } else {
                desc.fd
            };
            let ok = if fixed_bufs {
                ring.push_read_fixed(
                    fd_arg,
                    buf,
                    aligned_len as u32,
                    aligned_off,
                    0,
                    slot as u64,
                    fixed_files,
                    *cur_ioprio,
                )
            } else {
                ring.push_read_ex(
                    fd_arg,
                    buf,
                    aligned_len as u32,
                    aligned_off,
                    slot as u64,
                    fixed_files,
                    *cur_ioprio,
                )
            };
            if !ok {
                free.push(slot);
                pending.push_front((req_idx, retries));
                break;
            }
            inflight[slot] = Some(SlotState {
                req_idx,
                intra,
                aligned_off,
                aligned_len,
                retries,
                sqe_ioprio: *cur_ioprio,
                started: Instant::now(),
            });
            pushed += 1;
        }

        if pushed > 0 {
            outstanding += pushed;
            ring.submit_and_wait(if pending.is_empty() { 1 } else { 0 })
                .context("Ring A io_uring submit")?;
        } else if outstanding > 0 {
            ring.submit_and_wait(1).context("Ring A io_uring wait")?;
        }

        while let Some((ud, res)) = ring.pop() {
            let slot = ud as usize;
            let Some(st) = inflight[slot].take() else {
                continue;
            };
            outstanding -= 1;
            free.push(slot);
            let req = reqs[st.req_idx];
            let need = st.intra + req.len;
            if res >= need as i32 {
                let item_ns = st.started.elapsed().as_nanos() as u64;
                max_item_ns = max_item_ns.max(item_ns);
                metrics.ring_a_max_ns.fetch_max(item_ns, Ordering::Relaxed);
                metrics.ring_a_reads.fetch_add(1, Ordering::Relaxed);
                metrics
                    .ring_a_bytes
                    .fetch_add(st.aligned_len as u64, Ordering::Relaxed);
                total_bytes += st.aligned_len as u64;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        stage_ptr.add(slot * RING_A_SLOT_BYTES + st.intra),
                        req.dst,
                        req.len,
                    );
                }
            } else if (res == -libc::EPERM || res == -libc::EINVAL) && st.sqe_ioprio != 0 {
                // Unprivileged kernel rejected IOPRIO_CLASS_RT: transparently degrade to 0 and retry
                // every in-flight SQE that was submitted with the rejected ioprio.
                *cur_ioprio = 0;
                pending.push_front((st.req_idx, st.retries));
            } else if (res == -libc::EINTR || res == -libc::EAGAIN) && st.retries < MAX_RETRIES {
                pending.push_front((st.req_idx, st.retries + 1));
            } else {
                metrics.ring_a_errors.fetch_add(1, Ordering::Relaxed);
                if first_err.is_none() {
                    first_err = Some(anyhow!(
                        "Ring A read failed on file_idx={} off={} len={}: res={} (need >= {})",
                        req.file_idx,
                        st.aligned_off,
                        st.aligned_len,
                        res,
                        need
                    ));
                }
            }
        }
    }

    if let Some(e) = first_err {
        return Err(e);
    }
    Ok((total_bytes, max_item_ns))
}

fn exec_ring_a_pread_fallback(
    descs: &[FileDesc],
    reqs: &[SmallReadReq],
    metrics: &QosMetrics,
) -> Result<(u64, u64)> {
    let mut stage = AlignedBuf::new(RING_A_SLOT_BYTES);
    let mut total_bytes = 0u64;
    let mut max_item_ns = 0u64;
    for req in reqs {
        let t0 = Instant::now();
        let desc = &descs[req.file_idx];
        let aligned_off = align_down_u64(req.offset, DIRECT_ALIGN as u64);
        let intra = (req.offset - aligned_off) as usize;
        let aligned_len = (align_up_u64(req.offset + req.len as u64, DIRECT_ALIGN as u64)
            - aligned_off) as usize;
        let rc = unsafe {
            libc::pread(
                desc.fd,
                stage.as_mut_ptr() as *mut libc::c_void,
                aligned_len,
                aligned_off as libc::off_t,
            )
        };
        if rc < (intra + req.len) as isize {
            metrics.ring_a_errors.fetch_add(1, Ordering::Relaxed);
            bail!(
                "Ring A pread fallback failed on file_idx={} off={}: rc={rc} errno={}",
                req.file_idx,
                aligned_off,
                std::io::Error::last_os_error()
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(stage.as_ptr().add(intra), req.dst, req.len);
        }
        let item_ns = t0.elapsed().as_nanos() as u64;
        max_item_ns = max_item_ns.max(item_ns);
        metrics.ring_a_reads.fetch_add(1, Ordering::Relaxed);
        metrics
            .ring_a_bytes
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
        metrics.ring_a_max_ns.fetch_max(item_ns, Ordering::Relaxed);
        total_bytes += aligned_len as u64;
    }
    Ok((total_bytes, max_item_ns))
}

#[allow(clippy::too_many_arguments)]
fn ring_b_worker(
    descs: Arc<Vec<FileDesc>>,
    epoch: Instant,
    stop: Arc<AtomicBool>,
    ring_a_active: Arc<AtomicUsize>,
    ring_a_last_ns: Arc<AtomicU64>,
    q: Arc<SharedQueue<RingBMsg>>,
    metrics: Arc<QosMetrics>,
    cfg: DualQosConfig,
    ready: mpsc::Sender<Result<()>>,
) {
    crate::cpu_affinity::pin_worker();
    let mut ring = Ring::new(RING_B_ENTRIES).ok();
    let mut fixed_files = false;
    if let Some(r) = ring.as_mut() {
        let fds: Vec<i32> = descs.iter().map(|d| d.fd).collect();
        if r.register_files(&fds).is_ok() {
            fixed_files = true;
        }
    }
    metrics
        .ring_b_fixed_files_used
        .store(fixed_files, Ordering::Relaxed);

    let mut cur_ioprio = if cfg.use_ioprio {
        ioprio_value(IOPRIO_CLASS_BE, 7)
    } else {
        0u16
    };

    let _ = ready.send(Ok(()));
    drop(ready);

    struct ActiveJob {
        msg: RingBMsg,
        dev_id: u64,
        next_pos: usize,
        inflight_chunks: usize,
        completed_bytes: u64,
        total_chunks: usize,
        err: Option<anyhow::Error>,
    }

    struct InFlightChunk {
        job_id: u64,
        file_idx: usize,
        dev_id: u64,
        off: u64,
        len: usize,
        dst: *mut u8,
        retries: u32,
        sqe_ioprio: u16,
    }

    let mut next_job_id = 1u64;
    let mut jobs: HashMap<u64, ActiveJob> = HashMap::new();
    let mut job_order: VecDeque<u64> = VecDeque::new();
    let mut dev_inflight: HashMap<u64, usize> = HashMap::new();
    let cap = ring.as_ref().map_or(1, |r| r.entries() as usize);
    let mut free_slots: Vec<usize> = (0..cap).rev().collect();
    let mut inflight: Vec<Option<InFlightChunk>> = (0..cap).map(|_| None).collect();
    let mut retries_q: VecDeque<InFlightChunk> = VecDeque::new();
    let mut outstanding = 0usize;
    let mut last_work = Instant::now();

    loop {
        let stopping = stop.load(Ordering::Acquire);
        if stopping && outstanding == 0 && jobs.is_empty() {
            break;
        }

        // Drain incoming bulk requests.
        if !stopping && q.has.load(Ordering::Acquire) {
            let mut g = q.mu.lock().unwrap();
            while let Some(msg) = g.pop_front() {
                let dev_id = descs[msg.file_idx].dev_id;
                let jid = next_job_id;
                next_job_id += 1;
                jobs.insert(
                    jid,
                    ActiveJob {
                        msg,
                        dev_id,
                        next_pos: 0,
                        inflight_chunks: 0,
                        completed_bytes: 0,
                        total_chunks: 0,
                        err: None,
                    },
                );
                job_order.push_back(jid);
            }
            q.has.store(false, Ordering::Release);
            last_work = Instant::now();
        }

        if ring.is_none() {
            // Synchronous fallback when io_uring is unavailable in sandboxed environments.
            while let Some(jid) = job_order.pop_front() {
                if let Some(job) = jobs.remove(&jid) {
                    let desc = &descs[job.msg.file_idx];
                    let res = exec_ring_b_pread_fallback(desc, &job.msg, &cfg, &metrics);
                    let _ = job.msg.reply.send(res);
                }
            }
            if stopping {
                break;
            }
            let mut g = q.mu.lock().unwrap();
            while g.is_empty() && !stop.load(Ordering::Acquire) {
                let (ng, _) = q.cv.wait_timeout(g, Duration::from_millis(20)).unwrap();
                g = ng;
            }
            continue;
        }

        let r = ring.as_mut().unwrap();
        let now_ns = epoch.elapsed().as_nanos() as u64;
        let last_a = ring_a_last_ns.load(Ordering::Acquire);
        let a_recent = last_a > 0 && now_ns.saturating_sub(last_a) < RING_A_HYSTERESIS_NS;
        let a_busy = ring_a_active.load(Ordering::Acquire) > 0 || a_recent;
        let per_dev_cap = if a_busy {
            cfg.bulk_yield_inflight_bytes.min(cfg.bulk_inflight_bytes)
        } else {
            cfg.bulk_inflight_bytes
        };
        let chunk_sz = if a_busy {
            cfg.bulk_yield_chunk_bytes.min(cfg.bulk_chunk_bytes)
        } else {
            cfg.bulk_chunk_bytes
        };

        let mut pushed = 0usize;

        // 1. Re-submit any retried chunks first.
        while let Some(ch) = retries_q.front() {
            if free_slots.is_empty() {
                break;
            }
            let cur_dev = *dev_inflight.get(&ch.dev_id).unwrap_or(&0);
            if cur_dev > 0 && cur_dev + ch.len > per_dev_cap {
                if a_busy {
                    metrics
                        .ring_b_yield_throttles
                        .fetch_add(1, Ordering::Relaxed);
                }
                break;
            }
            let mut ch = retries_q.pop_front().unwrap();
            let slot = free_slots.pop().unwrap();
            let fd_arg = if fixed_files {
                ch.file_idx as i32
            } else {
                descs[ch.file_idx].fd
            };
            ch.sqe_ioprio = cur_ioprio;
            if !r.push_read_ex(
                fd_arg,
                ch.dst,
                ch.len as u32,
                ch.off,
                slot as u64,
                fixed_files,
                cur_ioprio,
            ) {
                free_slots.push(slot);
                retries_q.push_front(ch);
                break;
            }
            *dev_inflight.entry(ch.dev_id).or_insert(0) += ch.len;
            inflight[slot] = Some(ch);
            pushed += 1;
        }

        // 2. Schedule new sub-read chunks round-robin across active bulk jobs, respecting per-device byte caps.
        let mut scanned = 0usize;
        let n_order = job_order.len();
        while scanned < n_order && !free_slots.is_empty() {
            let Some(jid) = job_order.pop_front() else {
                break;
            };
            scanned += 1;
            let Some(job) = jobs.get_mut(&jid) else {
                continue;
            };
            if job.err.is_some() || job.next_pos >= job.msg.aligned_len {
                continue;
            }
            let rem = job.msg.aligned_len - job.next_pos;
            let take = rem.min(chunk_sz);
            let cur_dev = *dev_inflight.get(&job.dev_id).unwrap_or(&0);
            // Always allow at least 1 chunk in flight per device so we never livelock.
            if cur_dev > 0 && cur_dev + take > per_dev_cap {
                if a_busy {
                    metrics
                        .ring_b_yield_throttles
                        .fetch_add(1, Ordering::Relaxed);
                }
                job_order.push_back(jid);
                continue;
            }

            let slot = free_slots.pop().unwrap();
            let off = job.msg.aligned_off + job.next_pos as u64;
            let dst = unsafe { job.msg.dst.add(job.next_pos) };
            let fd_arg = if fixed_files {
                job.msg.file_idx as i32
            } else {
                descs[job.msg.file_idx].fd
            };
            if !r.push_read_ex(
                fd_arg,
                dst,
                take as u32,
                off,
                slot as u64,
                fixed_files,
                cur_ioprio,
            ) {
                free_slots.push(slot);
                job_order.push_front(jid);
                break;
            }
            job.next_pos += take;
            job.inflight_chunks += 1;
            job.total_chunks += 1;
            *dev_inflight.entry(job.dev_id).or_insert(0) += take;
            inflight[slot] = Some(InFlightChunk {
                job_id: jid,
                file_idx: job.msg.file_idx,
                dev_id: job.dev_id,
                off,
                len: take,
                dst,
                retries: 0,
                sqe_ioprio: cur_ioprio,
            });
            pushed += 1;
            if job.next_pos < job.msg.aligned_len {
                job_order.push_back(jid);
                // Allow continuing to fill this device's queue if slots & budget remain.
                scanned = 0;
            }
        }

        if pushed > 0 {
            outstanding += pushed;
            last_work = Instant::now();
            if let Err(e) = r.submit_and_wait(0) {
                crate::reprintln!("[tier_io] Ring B submit failed: {e}");
            }
        } else if outstanding > 0 {
            let _ = r.flush_events();
        }

        let mut reaped = 0usize;
        while let Some((ud, res)) = r.pop() {
            reaped += 1;
            let slot = ud as usize;
            let Some(ch) = inflight[slot].take() else {
                continue;
            };
            outstanding -= 1;
            free_slots.push(slot);
            if let Some(d) = dev_inflight.get_mut(&ch.dev_id) {
                *d = d.saturating_sub(ch.len);
            }

            if (res == -libc::EPERM || res == -libc::EINVAL) && ch.sqe_ioprio != 0 {
                cur_ioprio = 0;
                retries_q.push_front(ch);
                continue;
            }
            if (res == -libc::EINTR || res == -libc::EAGAIN) && ch.retries < MAX_RETRIES {
                let mut ch2 = ch;
                ch2.retries += 1;
                retries_q.push_front(ch2);
                continue;
            }

            let finished_jid = if let Some(job) = jobs.get_mut(&ch.job_id) {
                job.inflight_chunks = job.inflight_chunks.saturating_sub(1);
                let file_len = descs[ch.file_idx].file_len;
                let expected_min = if ch.off < file_len {
                    (file_len - ch.off).min(ch.len as u64) as i32
                } else {
                    0
                };
                if res >= expected_min && res > 0 {
                    job.completed_bytes += res as u64;
                    metrics.ring_b_chunks.fetch_add(1, Ordering::Relaxed);
                    metrics
                        .ring_b_bytes
                        .fetch_add(res as u64, Ordering::Relaxed);
                } else {
                    metrics.ring_b_errors.fetch_add(1, Ordering::Relaxed);
                    if job.err.is_none() {
                        job.err = Some(anyhow!(
                            "Ring B chunk read failed on file_idx={} off={} len={}: res={} (exp >= {})",
                            ch.file_idx,
                            ch.off,
                            ch.len,
                            res,
                            expected_min
                        ));
                    }
                }
                if job.inflight_chunks == 0
                    && (job.next_pos >= job.msg.aligned_len || job.err.is_some())
                {
                    Some(ch.job_id)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(jid) = finished_jid {
                if let Some(job) = jobs.remove(&jid) {
                    let elapsed_ns = job.msg.submitted_at.elapsed().as_nanos() as u64;
                    metrics.ring_b_reads.fetch_add(1, Ordering::Relaxed);
                    metrics
                        .ring_b_max_ns
                        .fetch_max(elapsed_ns, Ordering::Relaxed);
                    let out = match job.err {
                        Some(e) => Err(e),
                        None => Ok(BulkReadDone {
                            bytes_read: job.completed_bytes,
                            elapsed_ns,
                            chunks: job.total_chunks,
                        }),
                    };
                    let _ = job.msg.reply.send(out);
                }
            }
        }

        if reaped > 0 {
            last_work = Instant::now();
        } else if outstanding > 0 {
            let _ = r.submit_and_wait(1);
        } else if jobs.is_empty() && !q.has.load(Ordering::Acquire) {
            if last_work.elapsed() < PARK_AFTER {
                std::hint::spin_loop();
            } else {
                let mut g = q.mu.lock().unwrap();
                while g.is_empty() && !stop.load(Ordering::Acquire) {
                    let (ng, _) = q.cv.wait_timeout(g, Duration::from_millis(20)).unwrap();
                    g = ng;
                }
            }
        }
    }
    drop(ring);
}

fn exec_ring_b_pread_fallback(
    desc: &FileDesc,
    msg: &RingBMsg,
    cfg: &DualQosConfig,
    metrics: &QosMetrics,
) -> Result<BulkReadDone> {
    let mut pos = 0usize;
    let mut chunks = 0usize;
    let mut total = 0u64;
    while pos < msg.aligned_len {
        let take = (msg.aligned_len - pos).min(cfg.bulk_chunk_bytes);
        let rc = unsafe {
            libc::pread(
                desc.fd,
                msg.dst.add(pos) as *mut libc::c_void,
                take,
                (msg.aligned_off + pos as u64) as libc::off_t,
            )
        };
        if rc <= 0 {
            metrics.ring_b_errors.fetch_add(1, Ordering::Relaxed);
            bail!(
                "Ring B pread fallback failed off={} len={}: rc={rc} errno={}",
                msg.aligned_off + pos as u64,
                take,
                std::io::Error::last_os_error()
            );
        }
        total += rc as u64;
        chunks += 1;
        metrics.ring_b_chunks.fetch_add(1, Ordering::Relaxed);
        metrics.ring_b_bytes.fetch_add(rc as u64, Ordering::Relaxed);
        pos += take;
    }
    let elapsed_ns = msg.submitted_at.elapsed().as_nanos() as u64;
    metrics.ring_b_reads.fetch_add(1, Ordering::Relaxed);
    metrics
        .ring_b_max_ns
        .fetch_max(elapsed_ns, Ordering::Relaxed);
    Ok(BulkReadDone {
        bytes_read: total,
        elapsed_ns,
        chunks,
    })
}

/// Helper to read an exact range directly using `FileExt` (used only in tests/verification).
pub fn pread_exact_slice(file: &File, off: u64, dst: &mut [u8]) -> Result<()> {
    file.read_exact_at(dst, off)
        .with_context(|| format!("pread off={off} len={}", dst.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn dual_qos_concurrent_small_and_bulk_exact() {
        let dir = std::env::temp_dir().join(format!("tier_io_qos_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let small_path = dir.join("engram_small.bin");
        let bulk_path = dir.join("experts_bulk.bin");

        let small_data: Vec<u8> = (0..(1 << 20)).map(|i| ((i * 131 + 7) & 0xFF) as u8).collect();
        let bulk_data: Vec<u8> = (0..(4 << 20)).map(|i| ((i * 73 + 29) & 0xFF) as u8).collect();
        {
            let mut f = File::create(&small_path).unwrap();
            f.write_all(&small_data).unwrap();
            f.sync_all().unwrap();
            let mut f2 = File::create(&bulk_path).unwrap();
            f2.write_all(&bulk_data).unwrap();
            f2.sync_all().unwrap();
        }

        let engine = DualQosEngine::open(&[&small_path, &bulk_path], DualQosConfig::default()).unwrap();
        let mut bulk_buf = AlignedBuf::new(2 << 20);
        let h_bulk = unsafe { engine.submit_bulk_raw(1, 1 << 20, 2 << 20, bulk_buf.as_mut_ptr()) }.unwrap();

        // Issue concurrent unaligned small reads on Ring A while Ring B streams 2 MiB.
        let mut small_outs = vec![vec![0u8; 192]; 32];
        let mut reqs = Vec::with_capacity(32);
        let mut offs = Vec::with_capacity(32);
        for (i, dst) in small_outs.iter_mut().enumerate() {
            let off = ((i * 13_337 + 17) % ((1 << 20) - 256)) as u64;
            offs.push(off);
            reqs.push(SmallReadReq {
                file_idx: 0,
                offset: off,
                len: 192,
                dst: dst.as_mut_ptr(),
            });
        }
        let ra_done = unsafe { engine.read_small_batch(reqs) }.unwrap();
        let rb_done = h_bulk.wait().unwrap();

        assert_eq!(ra_done.count, 32);
        assert_eq!(rb_done.bytes_read, (2 << 20) as u64);
        assert_eq!(bulk_buf.as_slice(), &bulk_data[(1 << 20)..(3 << 20)]);
        for (i, out) in small_outs.iter().enumerate() {
            let off = offs[i] as usize;
            assert_eq!(out.as_slice(), &small_data[off..off + 192]);
        }

        let snap = engine.metrics();
        assert_eq!(snap.ring_a_reads, 32);
        assert_eq!(snap.ring_b_reads, 1);
        assert_eq!(snap.ring_a_errors, 0);
        assert_eq!(snap.ring_b_errors, 0);

        let prof = engine.calibrate_profile(1).unwrap();
        assert!(prof.seq_gbs > 0.0 && prof.rand_p99_us >= prof.rand_p50_us);
        assert_eq!(DeviceIoProfile::from_measured(12.0, 70.0, 180.0).tier_label, "Gen5-Fast/RAID");
        assert_eq!(DeviceIoProfile::from_measured(8.1, 85.0, 210.0).tier_label, "Gen5-x4");
        assert_eq!(DeviceIoProfile::from_measured(7.9, 92.0, 620.0).tier_label, "Gen4-NVMe");
        assert_eq!(DeviceIoProfile::from_measured(1.5, 400.0, 1200.0).tier_label, "Gen3/Slow-Storage");

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
