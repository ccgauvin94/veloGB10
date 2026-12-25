//! Shared parallel direct-`pread` + in-place `XXH64` verification reader for `TFP5` / `TFQ5`
//! weight packs.
//!
//! Honors `--load-workers N` via [`crate::load_pf::tfq5_io_workers`] (`--load-workers 1` runs
//! strictly serially; higher counts partition spans across scoped worker threads) and applies
//! `POSIX_FADV_DONTNEED` after reading to prevent unified-memory page-cache pressure.

use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::xxh64;

const CHUNK_BYTES: usize = 16 << 20;

/// One contiguous byte range inside a `TFP5` file with optional `XXH64` integrity digest.
#[derive(Clone, Debug)]
pub struct TensorSpan {
    pub name: String,
    pub byte_off: u64,
    pub byte_len: usize,
    pub expected_xxh64: Option<u64>,
}

/// Reusable parallel `pread` + `XXH64` reader for a single open `TFP5` file.
pub struct ParallelTfq5Reader {
    file: File,
    workers: usize,
}

impl ParallelTfq5Reader {
    /// Open `path` using the resolved `--load-workers` count (clamped to `1..=8`).
    pub fn open(path: &Path) -> Result<Self> {
        let workers = crate::load_pf::tfq5_io_workers(8);
        Self::open_with_workers(path, workers)
    }

    /// Open `path` with an explicit worker count (`>= 1`).
    pub fn open_with_workers(path: &Path, workers: usize) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Ok(Self {
            file,
            workers: workers.max(1),
        })
    }

    #[inline]
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Advise the kernel to drop page-cache pages for `[off, off + len)` after direct staging.
    #[cfg(target_os = "linux")]
    pub fn evict_page_cache(&self, off: u64, len: usize) {
        if len == 0 {
            return;
        }
        unsafe {
            libc::posix_fadvise(
                self.file.as_raw_fd(),
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn evict_page_cache(&self, _off: u64, _len: usize) {}

    /// Read a byte span directly via chunked `pread`, verify its optional `XXH64`, and evict
    /// page-cache pages.
    pub fn read_span_verified(&self, span: &TensorSpan) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; span.byte_len];
        let mut pos = 0usize;
        while pos < buf.len() {
            let take = (buf.len() - pos).min(CHUNK_BYTES);
            self.file
                .read_exact_at(&mut buf[pos..pos + take], span.byte_off + pos as u64)
                .with_context(|| format!("pread {} @ +{}", span.name, span.byte_off + pos as u64))?;
            pos += take;
        }
        if let Some(want) = span.expected_xxh64 {
            let got = xxh64(&buf, 0);
            ensure!(
                got == want,
                "{}: XXH64 mismatch (got {got:#018x}, expected {want:#018x})",
                span.name
            );
        }
        self.evict_page_cache(span.byte_off, span.byte_len);
        Ok(buf)
    }

    /// Read all `spans` in parallel across `self.workers` threads, verifying each tensor's `XXH64`
    /// in-place on the worker thread and returning buffers in exact input order.
    pub fn read_all_verified(&self, spans: &[TensorSpan]) -> Result<Vec<Vec<u8>>> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let n_workers = self.workers.min(spans.len());
        if n_workers <= 1 {
            let mut out = Vec::with_capacity(spans.len());
            for sp in spans {
                out.push(self.read_span_verified(sp)?);
            }
            return Ok(out);
        }

        let next_idx = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
            (0..spans.len()).map(|_| std::sync::Mutex::new(None)).collect();

        let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..n_workers {
                sc.spawn(|| loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= spans.len() {
                        break;
                    }
                    match self.read_span_verified(&spans[idx]) {
                        Ok(buf) => {
                            *slots[idx].lock().unwrap() = Some(buf);
                        }
                        Err(e) => {
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        let mut out = Vec::with_capacity(spans.len());
        for s in slots {
            out.push(s.into_inner().unwrap().expect("worker filled span slot"));
        }
        Ok(out)
    }

    /// Zero-staging direct `pread` into a caller-owned `u32` buffer + in-place `XXH64` verification.
    pub fn read_u32_into_verified(
        &self,
        name: &str,
        byte_off: u64,
        dst: &mut [u32],
        expected_xxh64: Option<u64>,
    ) -> Result<()> {
        crate::load_pf::pread_u32_into(&self.file, byte_off, dst, CHUNK_BYTES)
            .with_context(|| format!("pread_u32 {name} @ +{byte_off}"))?;
        let bytes: &[u8] = bytemuck::cast_slice(dst);
        if let Some(want) = expected_xxh64 {
            let got = xxh64(bytes, 0);
            ensure!(
                got == want,
                "{name}: XXH64 mismatch (got {got:#018x}, expected {want:#018x})"
            );
        }
        self.evict_page_cache(byte_off, bytes.len());
        Ok(())
    }

    /// Zero-staging direct `pread` into a caller-owned `u16` buffer + in-place `XXH64` verification.
    pub fn read_u16_into_verified(
        &self,
        name: &str,
        byte_off: u64,
        dst: &mut [u16],
        expected_xxh64: Option<u64>,
    ) -> Result<()> {
        crate::load_pf::pread_u16_into(&self.file, byte_off, dst, CHUNK_BYTES)
            .with_context(|| format!("pread_u16 {name} @ +{byte_off}"))?;
        let bytes: &[u8] = bytemuck::cast_slice(dst);
        if let Some(want) = expected_xxh64 {
            let got = xxh64(bytes, 0);
            ensure!(
                got == want,
                "{name}: XXH64 mismatch (got {got:#018x}, expected {want:#018x})"
            );
        }
        self.evict_page_cache(byte_off, bytes.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parallel_tfq5_reader_serial_vs_parallel_and_corruption_detect() {
        let mut path = std::env::temp_dir();
        path.push(format!("tfq5_parallel_test_{}.bin", std::process::id()));

        let mut payload = Vec::new();
        let mut spans = Vec::new();
        for i in 0..12usize {
            let len = (i + 1) * 256;
            let off = payload.len() as u64;
            let chunk: Vec<u8> = (0..len)
                .map(|j| ((i * 73 + j * 19 + (j >> 3)) & 0xFF) as u8)
                .collect();
            let h = xxh64(&chunk, 0);
            payload.extend_from_slice(&chunk);
            spans.push(TensorSpan {
                name: format!("e{i:03}.gate"),
                byte_off: off,
                byte_len: len,
                expected_xxh64: Some(h),
            });
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        let r1 = ParallelTfq5Reader::open_with_workers(&path, 1).unwrap();
        let r8 = ParallelTfq5Reader::open_with_workers(&path, 8).unwrap();
        let out1 = r1.read_all_verified(&spans).unwrap();
        let out8 = r8.read_all_verified(&spans).unwrap();
        assert_eq!(out1, out8, "serial and 8-worker reads must be byte-identical");

        // Zero-staging u32 direct read check on span 3 (1024 B = 256 u32s)
        let mut words = vec![0u32; spans[3].byte_len / 4];
        r8.read_u32_into_verified("e003.gate", spans[3].byte_off, &mut words, spans[3].expected_xxh64)
            .unwrap();
        assert_eq!(bytemuck::cast_slice::<u32, u8>(&words), out1[3].as_slice());

        // Corruption detection check
        let mut bad_spans = spans.clone();
        bad_spans[5].expected_xxh64 = Some(bad_spans[5].expected_xxh64.unwrap() ^ 1);
        let err = r8.read_all_verified(&bad_spans).unwrap_err();
        assert!(err.to_string().contains("XXH64 mismatch"), "unexpected error: {err}");

        let _ = std::fs::remove_file(&path);
    }
}
