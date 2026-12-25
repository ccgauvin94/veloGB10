//! `hy4::engram::io` — Zero-conversion `O_DIRECT` + `io_uring` + CLOCK RAM cache + optional
//! RAM/TP-sharded Engram reader directly over `engram_source/model-0000{1..4}-of-00148.safetensors`.
//!
//! Avoids 127 GiB duplicate disk packs: each layer's `[total_rows, 96]` BF16 embedding sits in one
//! contiguous safetensors body (`row_bytes = head_dim * 2 = 192`).
//! - When `EngramRamMode::On` (or `Auto` on TP>=4 with sufficient free RAM for local heads), loads
//!   only the rank's owned/all rows into THP-advised host memory (~0 us lookup latency).
//! - Otherwise (e.g., TP=1/2 on 128 GB GB10), opens each shard `O_DIRECT` with an asynchronous
//!   `io_uring` pool + pinned CLOCK RAM cache (`--engram-row-cache-mib`, default 2 GiB) + async
//!   `warm_ahead` prefetch for prefill chunks and speculative drafts.

use crate::hy4::config::{EngramRamMode, Hy4Config};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const PAGE_ALIGN: usize = 4096;
const STAGE_BUF_BYTES: usize = 8192; // 192B row never crosses >1 4KiB page boundary
const EMPTY_KEY: u64 = u64::MAX;

#[inline]
pub fn engram_shard_file(layer0: usize) -> Result<&'static str> {
    match layer0 {
        1 => Ok("model-00004-of-00148.safetensors"),
        11 => Ok("model-00003-of-00148.safetensors"),
        21 => Ok("model-00002-of-00148.safetensors"),
        31 => Ok("model-00001-of-00148.safetensors"),
        _ => bail!("hy4: unexpected Engram layer index {layer0}"),
    }
}

pub const DEFAULT_HF_ENGRAM_REPO: &str = "tencent/Hy4-flash";

pub fn resolve_engram_dir(model_dir: &Path) -> Result<PathBuf> {
    if let Some(raw) = crate::opts::lookup("engram-dir").and_then(crate::opts::get) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let dir = if !Path::new(trimmed).exists() && crate::hf_cache::looks_like_repo_id(trimmed) {
                crate::hf_cache::resolve(trimmed, None)
                    .map_err(|e| anyhow::anyhow!("hy4: --engram-dir '{trimmed}' could not be resolved: {e}"))?
            } else {
                PathBuf::from(trimmed)
            };
            ensure!(
                dir.join("model-00004-of-00148.safetensors").exists(),
                "hy4: --engram-dir '{}' is missing model-00001..00004-of-00148.safetensors",
                dir.display()
            );
            return Ok(dir);
        }
    }
    let link = model_dir.join("engram_source");
    if link.join("model-00004-of-00148.safetensors").exists() || link.exists() {
        return Ok(link);
    }
    if model_dir.join("model-00004-of-00148.safetensors").exists() {
        return Ok(model_dir.to_path_buf());
    }
    if let Ok(hf_dir) = crate::hf_cache::resolve(DEFAULT_HF_ENGRAM_REPO, None) {
        if hf_dir.join("model-00004-of-00148.safetensors").exists() {
            return Ok(hf_dir);
        }
    }
    bail!(
        "hy4: external Engram shards missing for {} (expected model-00001..00004-of-00148.safetensors in --engram-dir <DIR>, {}/engram_source, or local Hugging Face cache for '{}'; download them with: hf download {} --include \"model-0000[1-4]-of-00148.safetensors\")",
        model_dir.display(),
        model_dir.display(),
        DEFAULT_HF_ENGRAM_REPO,
        DEFAULT_HF_ENGRAM_REPO
    );
}

#[derive(Debug)]
struct EngramLayerSource {
    layer0: usize,
    path: PathBuf,
    data_start: u64,
    total_rows: u64,
    head_dim: usize,
    row_bytes: usize,
    o_direct_file: Option<File>,
    buffered_file: File,
    ram_table: Option<Vec<u16>>,
}

struct ClockRowCache {
    n_slots: usize,
    row_bytes: usize,
    data: Vec<u8>,
    slot_key: Vec<u64>,
    clock: Vec<u8>,
    hand: usize,
    free: Vec<u32>,
    tab_key: Vec<u64>,
    tab_slot: Vec<u32>,
    mask: usize,
    shift: u32,
    pub hits: u64,
    pub misses: u64,
}

impl ClockRowCache {
    fn new(cache_mib: usize, row_bytes: usize) -> Self {
        let target_bytes = (cache_mib.max(64)) << 20;
        let n_slots = (target_bytes / row_bytes).clamp(4096, 16_000_000);
        let cap = (2 * n_slots).next_power_of_two().max(16);
        let mut data = vec![0u8; n_slots * row_bytes];
        crate::kimi31::tfq5::advise_hugepage_slice(&mut data);
        Self {
            n_slots,
            row_bytes,
            data,
            slot_key: vec![EMPTY_KEY; n_slots],
            clock: vec![0u8; n_slots],
            hand: 0,
            free: (0..n_slots as u32).rev().collect(),
            tab_key: vec![EMPTY_KEY; cap],
            tab_slot: vec![0; cap],
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn hash_pos(&self, key: u64) -> usize {
        ((key.wrapping_mul(11400714819323198485u64)) >> self.shift) as usize
    }

    fn find(&self, key: u64) -> Option<u32> {
        let mut pos = self.hash_pos(key);
        loop {
            let k = self.tab_key[pos];
            if k == key {
                return Some(self.tab_slot[pos]);
            }
            if k == EMPTY_KEY {
                return None;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    fn insert(&mut self, key: u64, slot: u32) {
        let mut pos = self.hash_pos(key);
        while self.tab_key[pos] != EMPTY_KEY {
            pos = (pos + 1) & self.mask;
        }
        self.tab_key[pos] = key;
        self.tab_slot[pos] = slot;
    }

    fn remove(&mut self, key: u64) {
        let mut pos = self.hash_pos(key);
        loop {
            let k = self.tab_key[pos];
            if k == key {
                break;
            }
            if k == EMPTY_KEY {
                return;
            }
            pos = (pos + 1) & self.mask;
        }
        loop {
            let mut next = (pos + 1) & self.mask;
            let mut found = None;
            while self.tab_key[next] != EMPTY_KEY {
                let nat = self.hash_pos(self.tab_key[next]);
                let shifted = if pos <= next {
                    nat <= pos || nat > next
                } else {
                    nat <= pos && nat > next
                };
                if shifted {
                    found = Some(next);
                    break;
                }
                next = (next + 1) & self.mask;
            }
            match found {
                Some(idx) => {
                    self.tab_key[pos] = self.tab_key[idx];
                    self.tab_slot[pos] = self.tab_slot[idx];
                    pos = idx;
                }
                None => {
                    self.tab_key[pos] = EMPTY_KEY;
                    self.tab_slot[pos] = 0;
                    return;
                }
            }
        }
    }

    fn get_row(&mut self, key: u64) -> Option<&[u8]> {
        if let Some(slot) = self.find(key) {
            self.hits += 1;
            self.clock[slot as usize] = 1;
            let off = slot as usize * self.row_bytes;
            return Some(&self.data[off..off + self.row_bytes]);
        }
        None
    }

    fn put_row(&mut self, key: u64, src: &[u8]) {
        if let Some(slot) = self.find(key) {
            let off = slot as usize * self.row_bytes;
            self.data[off..off + self.row_bytes].copy_from_slice(src);
            self.clock[slot as usize] = 1;
            return;
        }
        self.misses += 1;
        let slot = if let Some(s) = self.free.pop() {
            s as usize
        } else {
            loop {
                let s = self.hand;
                self.hand += 1;
                if self.hand == self.n_slots {
                    self.hand = 0;
                }
                if self.clock[s] != 0 {
                    self.clock[s] = 0;
                } else {
                    let old_key = self.slot_key[s];
                    if old_key != EMPTY_KEY {
                        self.remove(old_key);
                    }
                    break s;
                }
            }
        };
        self.slot_key[slot] = key;
        self.clock[slot] = 1;
        self.insert(key, slot as u32);
        let off = slot * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(src);
    }
}

struct DirectBatchReader {
    ring: crate::tier_io::uring::Ring,
    stage: crate::tier_io::uring::AlignedBuf,
    depth: usize,
    fixed_files: bool,
    fixed_bufs: bool,
    layer_to_file_idx: HashMap<usize, i32>,
}

impl DirectBatchReader {
    fn new(depth: usize, o_direct_fds: &[(usize, i32)]) -> Result<Self> {
        let mut ring =
            crate::tier_io::uring::Ring::new(depth.next_power_of_two().max(64) as u32)
                .context("hy4 engram io_uring setup")?;
        let stage = crate::tier_io::uring::AlignedBuf::new(depth * STAGE_BUF_BYTES);
        let mut layer_to_file_idx = HashMap::new();
        let fds: Vec<i32> = o_direct_fds
            .iter()
            .enumerate()
            .map(|(idx, &(l0, fd))| {
                layer_to_file_idx.insert(l0, idx as i32);
                fd
            })
            .collect();
        let fixed_files = !fds.is_empty() && ring.register_files(&fds).is_ok();
        let iov = [stage.as_iovec()];
        let fixed_bufs = unsafe { ring.register_buffers(&iov) }.is_ok();
        Ok(Self {
            ring,
            stage,
            depth,
            fixed_files,
            fixed_bufs,
            layer_to_file_idx,
        })
    }
}

/// Complete host-side Engram table runtime for all 4 external layers `{1, 11, 21, 31}`.
pub struct Hy4EngramRuntime {
    layers: HashMap<usize, EngramLayerSource>,
    layer_idx_map: HashMap<usize, u32>,
    cache: Mutex<ClockRowCache>,
    reader: Mutex<Option<DirectBatchReader>>,
    head_dim: usize,
    row_bytes: usize,
}

impl Hy4EngramRuntime {
    pub fn open(
        model_dir: &Path,
        cfg: &Hy4Config,
        ram_mode: EngramRamMode,
        cache_mib: usize,
    ) -> Result<Option<Self>> {
        let Some(ecfg) = &cfg.engram else {
            return Ok(None);
        };
        let eng_dir = resolve_engram_dir(model_dir)?;
        let head_dim = ecfg.head_dim;
        let row_bytes = head_dim * 2;
        let mut layers = HashMap::new();
        let mut layer_idx_map = HashMap::new();
        let mut total_disk_bytes = 0u64;

        for (ord, &lid1) in ecfg.layer_ids_1based.iter().enumerate() {
            let l0 = lid1 - 1;
            layer_idx_map.insert(l0, ord as u32);
            let shard_name = engram_shard_file(l0)?;
            let path = eng_dir.join(shard_name);
            ensure!(path.exists(), "missing engram shard {}", path.display());
            let f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact_at(&mut len_buf, 0)?;
            let hlen = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hlen];
            f.read_exact_at(&mut hdr_bytes, 8)?;
            let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
            let tname = format!("model.layers.{l0}.engram_layer.multi_head_embedding.embedding.weight");
            let meta = hdr.get(&tname).with_context(|| format!("missing {tname} in {}", path.display()))?;
            let shape = meta["shape"].as_array().context("shape array")?;
            let rows = shape[0].as_u64().unwrap_or(0);
            let dim = shape[1].as_u64().unwrap_or(0) as usize;
            ensure!(dim == head_dim, "engram dim mismatch {dim} != {head_dim}");
            let offs = meta["data_offsets"].as_array().context("data_offsets")?;
            let data_start = 8u64 + hlen as u64 + offs[0].as_u64().unwrap_or(0);
            total_disk_bytes += rows * row_bytes as u64;

            let o_direct_file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(&path)
                .ok();
            layers.insert(
                l0,
                EngramLayerSource {
                    layer0: l0,
                    path,
                    data_start,
                    total_rows: rows,
                    head_dim,
                    row_bytes,
                    o_direct_file,
                    buffered_file: f,
                    ram_table: None,
                },
            );
        }

        // Only pin whole external Engram tables in host RAM if explicitly requested AND RAM fits safely,
        // or use SlackTier when `--engram-ram-gb` specifies a bounded Host-RAM budget (prioritizing L1).
        let tier_opts = crate::tier_io::TierIoOpts::from_opts();
        let load_all_ram = match ram_mode {
            EngramRamMode::On => true,
            EngramRamMode::Off => false,
            EngramRamMode::Auto => {
                if let Some(avail) = crate::memwatch::mem_available_bytes() {
                    // Require > 20 GiB free AFTER loading all 119 GiB external shards (never true on 128 GB UMA)
                    avail > total_disk_bytes + (20u64 << 30)
                } else {
                    false
                }
            }
        };

        let mut pinned_layers: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut eff_cache_mib = cache_mib;
        if load_all_ram {
            for &l0 in layers.keys() {
                pinned_layers.insert(l0);
            }
        } else if let Some(ram_budget) = tier_opts.engram_ram_bytes {
            let mut specs: Vec<crate::tier_io::slack::EngramTableSpec> = layers
                .values()
                .map(|src| crate::tier_io::slack::EngramTableSpec {
                    id: format!("L{}_engram", src.layer0),
                    layer_idx: src.layer0,
                    total_bytes: src.total_rows * src.row_bytes as u64,
                    row_bytes: src.row_bytes,
                    reads_per_tok: (ecfg.ngram_size.saturating_sub(1)).max(1) * ecfg.heads_per_ngram.max(1),
                })
                .collect();
            specs.sort_by_key(|s| s.layer_idx);
            let layer_ms = vec![0.35f64; cfg.num_hidden_layers.max(42)];
            let plan = crate::tier_io::slack::SlackTierPlan::build(
                &layer_ms,
                &specs,
                &crate::tier_io::slack::SlackTierConfig {
                    total_ram_budget_bytes: ram_budget,
                    ..Default::default()
                },
            );
            crate::rprintln!("[hy4/engram] {}", plan.summary_line());
            let mut streaming_cache_bytes = 0u64;
            for t in &plan.tables {
                if t.class == crate::tier_io::slack::SlackClass::ResidentPin {
                    pinned_layers.insert(t.layer_idx);
                } else {
                    streaming_cache_bytes = streaming_cache_bytes.saturating_add(t.assigned_ram_bytes);
                }
            }
            if streaming_cache_bytes > 0 {
                eff_cache_mib = ((streaming_cache_bytes >> 20) as usize).max(64);
            }
        }

        if !pinned_layers.is_empty() {
            let pin_bytes: u64 = layers
                .values()
                .filter(|s| pinned_layers.contains(&s.layer0))
                .map(|s| s.total_rows * s.row_bytes as u64)
                .sum();
            crate::rprintln!(
                "[hy4/engram] preloading {:.2} GiB across {} layer(s) into Host RAM",
                (pin_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                pinned_layers.len()
            );
            for src in layers.values_mut() {
                if !pinned_layers.contains(&src.layer0) {
                    continue;
                }
                let nbytes = src.total_rows as usize * src.row_bytes;
                let mut raw = vec![0u16; src.total_rows as usize * src.head_dim];
                let bytes_mut = unsafe {
                    std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, nbytes)
                };
                let mut pos = 0usize;
                while pos < nbytes {
                    let take = (nbytes - pos).min(16 << 20);
                    src.buffered_file
                        .read_exact_at(&mut bytes_mut[pos..pos + take], src.data_start + pos as u64)?;
                    pos += take;
                }
                crate::cluster::evict_file_cache(
                    &src.buffered_file,
                    0,
                    (src.data_start + nbytes as u64) as i64,
                );
                crate::kimi31::tfq5::advise_hugepage_slice(&raw);
                src.ram_table = Some(raw);
            }
        }

        let any_streaming = layers.values().any(|s| s.ram_table.is_none());
        let reader = if !any_streaming {
            None
        } else {
            let mut o_direct_fds: Vec<(usize, i32)> = layers
                .values()
                .filter(|s| s.ram_table.is_none())
                .filter_map(|s| s.o_direct_file.as_ref().map(|f| (s.layer0, f.as_raw_fd())))
                .collect();
            o_direct_fds.sort_by_key(|&(l0, _)| l0);
            let r = DirectBatchReader::new(256, &o_direct_fds)?;
            crate::rprintln!(
                "[hy4/engram] streaming {:.2} GiB via tier_io io_uring O_DIRECT (fixed_files={}, read_fixed={}) + {} MiB CLOCK cache",
                (layers.values().filter(|s| s.ram_table.is_none()).map(|s| s.total_rows * s.row_bytes as u64).sum::<u64>() as f64)
                    / (1024.0 * 1024.0 * 1024.0),
                r.fixed_files,
                r.fixed_bufs,
                eff_cache_mib
            );
            Some(r)
        };

        Ok(Some(Self {
            layers,
            layer_idx_map,
            cache: Mutex::new(ClockRowCache::new(if !any_streaming { 1 } else { eff_cache_mib }, row_bytes)),
            reader: Mutex::new(reader),
            head_dim,
            row_bytes,
        }))
    }

    /// Fetch `[n_rows, head_dim]` BF16 rows (as u16 bits) for layer `layer0` given row indices `row_ids`.
    pub fn fetch_rows_bf16(&self, layer0: usize, row_ids: &[u32]) -> Result<Vec<u16>> {
        Ok(self.fetch_rows_bf16_multi(&[(layer0, row_ids)])?.into_iter().next().unwrap_or_default())
    }

    /// Batched multi-layer fetch across `{1, 11, 21, 31}`: holds the CLOCK cache lock once,
    /// deduplicates repeated misses across tokens/orders, and submits all `O_DIRECT` `io_uring`
    /// reads across all shards in one synchronized queue batch (up to 4x fewer NFS/NVMe RTTs).
    pub fn fetch_rows_bf16_multi(&self, reqs: &[(usize, &[u32])]) -> Result<Vec<Vec<u16>>> {
        let hd = self.head_dim;
        let rb = self.row_bytes;
        let mut outputs: Vec<Vec<u16>> = Vec::with_capacity(reqs.len());
        if reqs.is_empty() {
            return Ok(outputs);
        }

        // Fast-path RAM tables or empty slices, collecting source lookups once.
        let mut srcs: Vec<&EngramLayerSource> = Vec::with_capacity(reqs.len());
        let mut all_ram = true;
        for &(layer0, row_ids) in reqs {
            let src = self
                .layers
                .get(&layer0)
                .with_context(|| format!("missing engram layer {layer0}"))?;
            srcs.push(src);
            outputs.push(vec![0u16; row_ids.len() * hd]);
            if src.ram_table.is_none() {
                all_ram = false;
            }
        }
        if all_ram {
            for (req_i, &(_, row_ids)) in reqs.iter().enumerate() {
                let src = srcs[req_i];
                let ram = src.ram_table.as_ref().unwrap();
                let out = &mut outputs[req_i];
                for (i, &rid) in row_ids.iter().enumerate() {
                    ensure!((rid as u64) < src.total_rows, "engram row oob {rid}");
                    let r = rid as usize;
                    out[i * hd..(i + 1) * hd].copy_from_slice(&ram[r * hd..(r + 1) * hd]);
                }
            }
            return Ok(outputs);
        }

        struct UniqueMiss<'a> {
            src: &'a EngramLayerSource,
            rid: u32,
            key: u64,
        }
        let mut unique_misses: Vec<UniqueMiss<'_>> = Vec::new();
        let mut miss_key_to_uidx: HashMap<u64, usize> = HashMap::new();
        let mut miss_targets: Vec<(usize, usize, usize)> = Vec::new(); // (req_i, row_i, unique_idx)

        {
            let mut cache = self.cache.lock().unwrap();
            for (req_i, &(layer0, row_ids)) in reqs.iter().enumerate() {
                let src = srcs[req_i];
                if let Some(ram) = &src.ram_table {
                    let out = &mut outputs[req_i];
                    for (i, &rid) in row_ids.iter().enumerate() {
                        ensure!((rid as u64) < src.total_rows, "engram row oob {rid}");
                        let r = rid as usize;
                        out[i * hd..(i + 1) * hd].copy_from_slice(&ram[r * hd..(r + 1) * hd]);
                    }
                    continue;
                }
                let ltag = *self.layer_idx_map.get(&layer0).unwrap_or(&0) as u64;
                let out = &mut outputs[req_i];
                for (i, &rid) in row_ids.iter().enumerate() {
                    ensure!((rid as u64) < src.total_rows, "engram row oob {rid}");
                    let key = (ltag << 40) | (rid as u64);
                    if let Some(bytes) = cache.get_row(key) {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(out[i * hd..(i + 1) * hd].as_mut_ptr() as *mut u8, rb)
                        };
                        dst.copy_from_slice(bytes);
                    } else {
                        let uidx = if let Some(&u) = miss_key_to_uidx.get(&key) {
                            u
                        } else {
                            let u = unique_misses.len();
                            unique_misses.push(UniqueMiss { src, rid, key });
                            miss_key_to_uidx.insert(key, u);
                            u
                        };
                        miss_targets.push((req_i, i, uidx));
                    }
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(outputs);
        }

        let mut fetched_bytes: Vec<u8> = vec![0u8; unique_misses.len() * rb];
        {
            let mut reader_guard = self.reader.lock().unwrap();
            let reader = reader_guard.as_mut().expect("engram reader missing");
            let cap = reader.depth;
            let stage_ptr = reader.stage.as_mut_ptr();
            let fixed_files = reader.fixed_files;
            let fixed_bufs = reader.fixed_bufs;
            let mut pos = 0usize;
            while pos < unique_misses.len() {
                let take = (unique_misses.len() - pos).min(cap);
                let mut metas: Vec<(usize, u64)> = Vec::with_capacity(take);
                let mut direct_count = 0u32;
                for j in 0..take {
                    let m = &unique_misses[pos + j];
                    let abs_off = m.src.data_start + (m.rid as u64) * (rb as u64);
                    let aligned_off = abs_off & !((PAGE_ALIGN as u64) - 1);
                    let in_page = (abs_off - aligned_off) as usize;
                    let read_len = ((in_page + rb) + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
                    metas.push((in_page, abs_off));
                    let slot_ptr = unsafe { stage_ptr.add(j * STAGE_BUF_BYTES) };
                    if let Some(ref df) = m.src.o_direct_file {
                        let (fd_arg, use_fixed_fd) = if fixed_files {
                            match reader.layer_to_file_idx.get(&m.src.layer0) {
                                Some(&idx) => (idx, true),
                                None => (df.as_raw_fd(), false),
                            }
                        } else {
                            (df.as_raw_fd(), false)
                        };
                        let pushed = if fixed_bufs {
                            reader.ring.push_read_fixed(
                                fd_arg,
                                slot_ptr,
                                read_len as u32,
                                aligned_off,
                                0,
                                j as u64,
                                use_fixed_fd,
                                0,
                            )
                        } else {
                            reader.ring.push_read_ex(
                                fd_arg,
                                slot_ptr,
                                read_len as u32,
                                aligned_off,
                                j as u64,
                                use_fixed_fd,
                                0,
                            )
                        };
                        ensure!(pushed, "engram io_uring SQ full at j={j}/{take}");
                        direct_count += 1;
                    } else {
                        let dst_buf = unsafe {
                            std::slice::from_raw_parts_mut(slot_ptr.add(in_page), rb)
                        };
                        m.src.buffered_file.read_exact_at(dst_buf, abs_off)?;
                    }
                }
                if direct_count > 0 {
                    reader.ring.submit_and_wait(direct_count)?;
                    let mut got = 0u32;
                    while got < direct_count {
                        if let Some((ud, res)) = reader.ring.pop() {
                            let j = ud as usize;
                            let (in_p, abs_off) = metas[j];
                            if res < 0 || (res as usize) < in_p + rb {
                                let dst_buf = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        stage_ptr.add(j * STAGE_BUF_BYTES + in_p),
                                        rb,
                                    )
                                };
                                unique_misses[pos + j]
                                    .src
                                    .buffered_file
                                    .read_exact_at(dst_buf, abs_off)?;
                            }
                            got += 1;
                        } else {
                            reader.ring.submit_and_wait(direct_count - got)?;
                        }
                    }
                }
                for j in 0..take {
                    let in_p = metas[j].0;
                    let dst = &mut fetched_bytes[(pos + j) * rb..(pos + j + 1) * rb];
                    let src_slice = unsafe {
                        std::slice::from_raw_parts(stage_ptr.add(j * STAGE_BUF_BYTES + in_p), rb)
                    };
                    dst.copy_from_slice(src_slice);
                }
                pos += take;
            }
        }

        for (req_i, row_i, uidx) in miss_targets {
            let out = &mut outputs[req_i];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(out[row_i * hd..(row_i + 1) * hd].as_mut_ptr() as *mut u8, rb)
            };
            dst.copy_from_slice(&fetched_bytes[uidx * rb..(uidx + 1) * rb]);
        }

        let mut cache = self.cache.lock().unwrap();
        for (uidx, um) in unique_misses.iter().enumerate() {
            cache.put_row(um.key, &fetched_bytes[uidx * rb..(uidx + 1) * rb]);
        }
        Ok(outputs)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        let g = self.cache.lock().unwrap();
        (g.hits, g.misses)
    }

    /// Reference helper for tests: read `row_ids` into float32 directly.
    pub fn fetch_rows_f32(&self, layer0: usize, row_ids: &[u32]) -> Result<Vec<f32>> {
        let bits = self.fetch_rows_bf16(layer0, row_ids)?;
        Ok(bits.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect())
    }
}
