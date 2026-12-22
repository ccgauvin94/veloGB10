//! Token-prefix cache for Mistral 5: pure key/hash/LRU/disk-format logic.
//!
//! The model layer (`model.rs`) captures/restores the GPU-side sequence state
//! (KV slices, hidden_hist prefix, last prompt hidden row, GDP rec/conv state)
//! as a [`PrefixEntry`]; this module owns matching, bounded in-memory LRU
//! bookkeeping and optional on-disk persistence under
//! `~/.cache/velogb10/mistral5_prefix/`.
//!
//! Enabled by default for TP1 and TP2 (memory + optional disk on both). Each
//! rank has its own disk store and its model tag includes rank/world, so the
//! two ranks' disk files never collide; however their LRU contents and file
//! mtimes may legitimately diverge (restarts, stale directory, per-rank disk
//! eviction). Under TP2 the head therefore picks a longest matching prefix
//! from its own memory/disk cache, ships `prefix_len` in `Op::SlotForward`,
//! and — when non-zero — waits for the node's `Op::PrefixAck`. The node resolves
//! the exact announced length from its own memory or disk and replies with
//! the accepted length (announced) or 0 (missing/corrupt/ineligible). The
//! head restores only when the node accepted the same length (the node then
//! restores its local entry and both forward the suffix in lockstep);
//! otherwise the head discards its candidate and both ranks forward the full
//! prompt. A disk disagreement can only downgrade to a full prefill, never
//! hang or produce mismatched state.
//!
//! Option-registry flags (the former `MISTRAL5_PREFIX_*` environment names are refused at startup):
//! - `--mistral5-prefix-cache on|off`     disable prefix caching entirely (default on; TP1 + TP2)
//! - `--mistral5-prefix-disk on|off`      keep entries in host memory only when off (default on)
//! - `--mistral5-prefix-dir <dir>`        override disk directory (default `$HOME/.cache/velogb10/mistral5_prefix`)
//! - `--mistral5-prefix-mem-mb <N>`       host-memory LRU budget in MiB (default 512)
//! - `--mistral5-prefix-max-entries <N>`  max entries in memory LRU (default 8)
//! - `--mistral5-prefix-disk-mb <N>`      disk budget in MiB (default 1024)
//! - `--mistral5-prefix-min-tokens <N>`   minimum cached prefix length (default 64)
//! - `--mistral5-prefix-snap-stride <N>`  also snapshot at chunk boundaries whose
//!   absolute prefix length is a multiple of N (default 0 = prompt end only)
//! - `--mistral5-prefix-log on|off`       debug logging
//!
//! Disk snapshot format (little-endian), file name
//! `m5p_<tag:016x>_<len>_<h1:016x>_<h2:016x>.bin`:
//!
//! ```text
//! offset  size  field
//! 0       8     magic = b"M5PRFX03"
//! 8       4     version = 3
//! 12      8     tag (model/rank/shape/pack fingerprint)
//! 20      8     prefix_len (tokens)
//! 28      4     n_layers (trunk DSA layers, 8)
//! 32      4     flags (bit0 = has hidden_hist)
//! 36      4     hidden_bytes_per_tok (HIDDEN * 2 = 6144)
//! 40      8     gdp_rec_bytes
//! 48      8     gdp_conv_bytes
//! 56      8     tokens_len (== prefix_len)
//! 64      ...   tokens: u32 LE * prefix_len
//!         ...   per layer: kc[len*256], vc[len*256], ks[len*8], vs[len*8],
//!               idx_k[len*128], idx_ks[len*4]
//!         ...   hidden_hist[len*hidden_bytes_per_tok] (only if has hidden)
//!         ...   last_hidden[hidden_bytes_per_tok] (final prompt-prefix row)
//!         ...   gdp_rec[gdp_rec_bytes]
//!         ...   gdp_conv[gdp_conv_bytes]
//! end-8   8     checksum: FNV-1a 64 over every preceding byte
//! ```
//!
//! MTP KV is intentionally not stored: it is not populated by prefill (only
//! `slot_warm_prompt` warms it), and `slot_warm_prompt` recomputes every pair
//! from the slot's restored `hidden_hist` rows after prefill. Per-slot GDP
//! verify checkpoints (`mtp_rec_ckpt`/`mtp_conv_ckpt`) are scratch for a single
//! verify round and are likewise not part of a snapshot.
//!
//! The disk reader trusts nothing from the filename/header: the expected file
//! length is validated against metadata and the filename length before any
//! payload allocation, header fields must agree with the live model dims, and
//! corrupt/oversized files are removed and skipped.
//!
//! The continuous-batching `SeqSlot` engine is the only runtime path and owns
//! this cache. Snapshots restored into/from slots use the slot's own buffers;
//! the serialized state is the deterministic contiguous-forward state laid out
//! per slot, so entries are interchangeable across slots under the model tag.

use crate::mistral5::config::{DSA_KV_DIM, HIDDEN, INDEXER_HEAD_DIM, MAX_POS};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

// Per-token byte strides of one DSA KV layer (must match model.rs allocations).
pub const KC_PER_TOK: usize = DSA_KV_DIM; // e4m3 [256]
pub const VC_PER_TOK: usize = DSA_KV_DIM; // e4m3 [256]
pub const KS_PER_TOK: usize = 2 * 4; // f32 [2]
pub const VS_PER_TOK: usize = 2 * 4; // f32 [2]
pub const IDX_K_PER_TOK: usize = INDEXER_HEAD_DIM; // e4m3 [128]
pub const IDX_KS_PER_TOK: usize = 4; // f32
pub const LAYER_BYTES_PER_TOK: usize =
    KC_PER_TOK + VC_PER_TOK + KS_PER_TOK + VS_PER_TOK + IDX_K_PER_TOK + IDX_KS_PER_TOK;
pub const HIDDEN_PER_TOK: usize = HIDDEN * 2;
pub const LAST_HIDDEN_BYTES: usize = HIDDEN_PER_TOK;

pub const MAGIC: &[u8; 8] = b"M5PRFX03";
pub const FORMAT_VERSION: u32 = 3;
pub const HEADER_LEN: usize = 64;
// Match the model's maximum supported position count; anything larger is
// rejected before any per-layer allocation.
const MAX_PREFIX_LEN_SANITY: usize = MAX_POS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixDims {
    pub n_layers: usize,
    pub has_hidden: bool,
    pub hidden_per_tok: usize,
    pub gdp_rec_bytes: usize,
    pub gdp_conv_bytes: usize,
}

impl PrefixDims {
    pub fn new(n_layers: usize, has_hidden: bool, gdp_rec_bytes: usize, gdp_conv_bytes: usize) -> Self {
        Self { n_layers, has_hidden, hidden_per_tok: HIDDEN_PER_TOK, gdp_rec_bytes, gdp_conv_bytes }
    }

    pub fn hidden_bytes(&self, prefix_len: usize) -> usize {
        if self.has_hidden {
            prefix_len.saturating_mul(self.hidden_per_tok)
        } else {
            0
        }
    }

    pub fn entry_bytes(&self, prefix_len: usize) -> usize {
        prefix_len
            .saturating_mul(4)
            .saturating_add(
                prefix_len
                    .saturating_mul(LAYER_BYTES_PER_TOK)
                    .saturating_mul(self.n_layers),
            )
            .saturating_add(self.hidden_bytes(prefix_len))
            .saturating_add(LAST_HIDDEN_BYTES)
            .saturating_add(self.gdp_rec_bytes)
            .saturating_add(self.gdp_conv_bytes)
    }

    pub fn checked_entry_bytes(&self, prefix_len: usize) -> Option<usize> {
        let tok_bytes = prefix_len.checked_mul(4)?;
        let layer_bytes = prefix_len
            .checked_mul(LAYER_BYTES_PER_TOK)?
            .checked_mul(self.n_layers)?;
        let hidden = if self.has_hidden {
            prefix_len.checked_mul(self.hidden_per_tok)?
        } else {
            0
        };
        tok_bytes
            .checked_add(layer_bytes)?
            .checked_add(hidden)?
            .checked_add(LAST_HIDDEN_BYTES)?
            .checked_add(self.gdp_rec_bytes)?
            .checked_add(self.gdp_conv_bytes)
    }

    pub fn file_bytes(&self, prefix_len: usize) -> usize {
        HEADER_LEN
            .saturating_add(self.entry_bytes(prefix_len))
            .saturating_add(8)
    }

    pub fn checked_file_bytes(&self, prefix_len: usize) -> Option<usize> {
        HEADER_LEN
            .checked_add(self.checked_entry_bytes(prefix_len)?)?
            .checked_add(8)
    }
}

#[derive(Clone, Debug)]
pub struct CacheConfig {
    pub enabled: bool,
    pub disk_enabled: bool,
    pub log: bool,
    pub mem_limit_bytes: usize,
    pub max_entries: usize,
    pub disk_limit_bytes: usize,
    pub disk_dir: Option<PathBuf>,
    pub min_tokens: usize,
    pub snap_stride: usize,
}

fn env_flag(name: &str, default: bool) -> bool {
    crate::mistral5::opt_bool(name, default)
}

fn env_usize(name: &str, default: usize) -> usize {
    crate::mistral5::opt_usize(name, default)
}

/// Resolve (cache enabled, disk enabled) from the requested flags. TP2 uses
/// the same policy as TP1: each rank persists to its own rank-tagged disk
/// store and the `Op::PrefixAck` handshake (see `agree_on_announced`) keeps
/// lockstep when the two ranks' memory/disk state diverges.
pub fn cache_policy(requested: bool, disk_requested: bool, is_tp: bool) -> (bool, bool) {
    let _ = is_tp;
    (requested, disk_requested)
}

/// Result of matching the TP node's `Op::PrefixAck` reply against the prefix
/// length the head announced in `Op::SlotForward`. A node may accept the exact
/// announced length or reject it (`0`, requesting a full prefill); any other
/// value is a protocol violation and fails loudly before either rank restores
/// or forwards.
pub fn agree_on_announced(planned_len: usize, node_reply: usize) -> Result<usize, String> {
    if planned_len == 0 {
        return if node_reply == 0 {
            Ok(0)
        } else {
            Err(format!("TP node acked prefix_len={node_reply} but head announced 0"))
        };
    }
    if node_reply == planned_len {
        Ok(planned_len)
    } else if node_reply == 0 {
        Ok(0)
    } else {
        Err(format!(
            "TP node acked prefix_len={node_reply} for head-announced prefix_len={planned_len} \
             (expected {planned_len} or 0)"
        ))
    }
}

impl CacheConfig {
    pub fn from_env(is_tp: bool) -> Self {
        let requested = env_flag("MISTRAL5_PREFIX_CACHE", true);
        let disk_requested = env_flag("MISTRAL5_PREFIX_DISK", true);
        let (enabled, disk_enabled) = cache_policy(requested, disk_requested, is_tp);
        let log = env_flag("MISTRAL5_PREFIX_LOG", false);
        let mem_limit_bytes = env_usize("MISTRAL5_PREFIX_MEM_MB", 512).saturating_mul(1024 * 1024);
        let max_entries = env_usize("MISTRAL5_PREFIX_MAX_ENTRIES", 8);
        let disk_limit_bytes = env_usize("MISTRAL5_PREFIX_DISK_MB", 1024).saturating_mul(1024 * 1024);
        let min_tokens = env_usize("MISTRAL5_PREFIX_MIN_TOKENS", 64).max(1);
        let snap_stride = env_usize("MISTRAL5_PREFIX_SNAP_STRIDE", 0);
        let disk_dir = if let Ok(dir) = crate::mistral5::opt_var("MISTRAL5_PREFIX_DIR") {
            if dir.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(dir))
            }
        } else if let Some(home) = std::env::var_os("HOME") {
            Some(PathBuf::from(home).join(".cache/velogb10/mistral5_prefix"))
        } else {
            None
        };
        if is_tp && requested && log {
            if disk_enabled {
                eprintln!(
                    "[mistral5-prefix] TP mode: memory + rank-local disk cache enabled; \
                     head-announced prefixes are verified by node disk/memory via Op::PrefixAck \
                     (disagreement falls back to full prefill)"
                );
            } else {
                eprintln!(
                    "[mistral5-prefix] TP mode: memory cache enabled; disk off \
                     (MISTRAL5_PREFIX_DISK=0); head-announced prefixes still verified via Op::PrefixAck"
                );
            }
        }
        Self {
            enabled,
            disk_enabled,
            log,
            mem_limit_bytes,
            max_entries,
            disk_limit_bytes,
            disk_dir,
            min_tokens,
            snap_stride,
        }
    }

    pub fn memory_only(max_entries: usize, mem_limit_bytes: usize, min_tokens: usize) -> Self {
        Self {
            enabled: true,
            disk_enabled: false,
            log: false,
            mem_limit_bytes,
            max_entries,
            disk_limit_bytes: 0,
            disk_dir: None,
            min_tokens,
            snap_stride: 0,
        }
    }
}

/// One DSA KV layer prefix slice.
#[derive(Clone, Debug, Default)]
pub struct LayerData {
    pub kc: Vec<u8>,
    pub vc: Vec<u8>,
    pub ks: Vec<u8>,
    pub vs: Vec<u8>,
    pub idx_k: Vec<u8>,
    pub idx_ks: Vec<u8>,
}

impl LayerData {
    pub fn byte_len(&self) -> usize {
        self.kc
            .len()
            .saturating_add(self.vc.len())
            .saturating_add(self.ks.len())
            .saturating_add(self.vs.len())
            .saturating_add(self.idx_k.len())
            .saturating_add(self.idx_ks.len())
    }

    pub fn is_valid_for(&self, prefix_len: usize) -> bool {
        let Some(kc) = prefix_len.checked_mul(KC_PER_TOK) else { return false };
        let Some(vc) = prefix_len.checked_mul(VC_PER_TOK) else { return false };
        let Some(ks) = prefix_len.checked_mul(KS_PER_TOK) else { return false };
        let Some(vs) = prefix_len.checked_mul(VS_PER_TOK) else { return false };
        let Some(idx_k) = prefix_len.checked_mul(IDX_K_PER_TOK) else { return false };
        let Some(idx_ks) = prefix_len.checked_mul(IDX_KS_PER_TOK) else { return false };
        self.kc.len() == kc
            && self.vc.len() == vc
            && self.ks.len() == ks
            && self.vs.len() == vs
            && self.idx_k.len() == idx_k
            && self.idx_ks.len() == idx_ks
    }
}

/// Host-side snapshot of all sequence-dependent state after `prefix_len` tokens.
#[derive(Clone, Debug)]
pub struct PrefixEntry {
    pub prefix_len: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerData>,
    pub hidden_hist: Vec<u8>,
    /// Final hidden row (bf16 [HIDDEN]) after `prefix_len - 1`; required for
    /// exact-length hits even when MTP (and thus `hidden_hist`) is disabled.
    pub last_hidden: Vec<u8>,
    pub gdp_rec: Vec<u8>,
    pub gdp_conv: Vec<u8>,
}

impl PrefixEntry {
    pub fn byte_len(&self) -> usize {
        let layers = self
            .layers
            .iter()
            .fold(0usize, |acc, l| acc.saturating_add(l.byte_len()));
        self.tokens
            .len()
            .saturating_mul(4)
            .saturating_add(layers)
            .saturating_add(self.hidden_hist.len())
            .saturating_add(self.last_hidden.len())
            .saturating_add(self.gdp_rec.len())
            .saturating_add(self.gdp_conv.len())
    }

    pub fn is_valid_for(&self, dims: &PrefixDims) -> bool {
        let n = self.prefix_len;
        n > 0
            && n <= MAX_PREFIX_LEN_SANITY
            && self.tokens.len() == n
            && self.layers.len() == dims.n_layers
            && self.layers.iter().all(|l| l.is_valid_for(n))
            && self.hidden_hist.len() == dims.hidden_bytes(n)
            && self.last_hidden.len() == LAST_HIDDEN_BYTES
            && self.gdp_rec.len() == dims.gdp_rec_bytes
            && self.gdp_conv.len() == dims.gdp_conv_bytes
    }
}

/// How a cached prefix of `prefix_len` tokens applies to a request of
/// `tokens_len` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixHitKind {
    /// `prefix_len == tokens_len`: all state (KV, GDP, hidden rows) can be
    /// restored and no forward compute is needed.
    Exact,
    /// `prefix_len < tokens_len`: restore state and forward only the suffix.
    Suffix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixHit {
    pub prefix_len: usize,
    pub kind: PrefixHitKind,
}

/// Classify a cached prefix length against the incoming request length.
/// Cached prefixes longer than the request are never partially reused.
pub fn classify_hit(tokens_len: usize, prefix_len: usize) -> Option<PrefixHit> {
    if prefix_len == 0 || prefix_len > tokens_len {
        return None;
    }
    Some(PrefixHit {
        prefix_len,
        kind: if prefix_len == tokens_len {
            PrefixHitKind::Exact
        } else {
            PrefixHitKind::Suffix
        },
    })
}

/// Shared head/node eligibility rule: only fresh (post-reset), cache-enabled
/// requests of at least `min_tokens` may consult or populate the prefix cache.
/// Image prompts are eligible: their cache tag mixes in the ordered image
/// content digest (see [`effective_tag`]), so a snapshot can only match a
/// prompt carrying identical images. Keeping this in one function ensures
/// both TP ranks make the same lookup/LRU-bump decision.
pub fn eligible_for_cache(
    fresh: bool,
    enabled: bool,
    tokens_len: usize,
    min_tokens: usize,
) -> bool {
    fresh && enabled && tokens_len >= min_tokens
}

/// Validate the node's local cache lookup against the prefix length announced
/// by the TP head. Returns an error on any divergence so a desync fails loudly
/// instead of silently forwarding mismatched state or deadlocking.
#[allow(dead_code)]
pub fn verify_announced_hit(
    announced: usize,
    local: Option<&PrefixEntry>,
    tokens_len: usize,
) -> Result<Option<PrefixHit>, String> {
    if announced == 0 {
        if let Some(e) = local {
            return Err(format!(
                "head announced no prefix but node matched cached len={} for request len={tokens_len}",
                e.prefix_len
            ));
        }
        return Ok(None);
    }
    let hit = classify_hit(tokens_len, announced)
        .ok_or_else(|| format!("announced prefix_len {announced} invalid for request len={tokens_len}"))?;
    match local {
        Some(e) if e.prefix_len == announced => Ok(Some(hit)),
        Some(e) => Err(format!(
            "node cache matched len={} but head announced prefix_len={announced}",
            e.prefix_len
        )),
        None => Err(format!(
            "node cache missing entry for announced prefix_len={announced} request_len={tokens_len}"
        )),
    }
}

// ---------------------------------------------------------------------------
// Hashing helpers
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

pub fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Deterministic 128-bit-ish token prefix hash (two independent 64-bit hashes).
pub fn hash_tokens(tokens: &[u32]) -> (u64, u64) {
    let mut h1 = FNV_OFFSET;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    for &t in tokens {
        h1 = fnv1a_update(h1, &t.to_le_bytes());
        h2 ^= t as u64;
        h2 = h2.wrapping_mul(FNV_PRIME);
        h2 ^= h2 >> 29;
    }
    (h1, h2)
}

/// Fingerprint of the model/rank/shape AND the pack files under `dir`, so
/// swapping packs in place (even with the same directory path) invalidates
/// cached snapshots. Uses stable FNV-1a rather than `DefaultHasher`.
pub fn model_tag(
    dir: &Path,
    rank: usize,
    world: usize,
    gdp_state_floats: usize,
    gdp_conv_elems: usize,
    has_mtp: bool,
) -> u64 {
    let mut h = fnv1a_update(FNV_OFFSET, b"mistral5-prefix-tag-v2");
    h = fnv1a_update(h, dir.to_string_lossy().as_bytes());
    h = mix_u64(h, rank as u64);
    h = mix_u64(h, world as u64);
    h = mix_u64(h, gdp_state_floats as u64);
    h = mix_u64(h, gdp_conv_elems as u64);
    h = mix_u64(h, has_mtp as u64);
    h = mix_u64(h, HIDDEN as u64);
    h = mix_u64(h, MAX_POS as u64);
    h = mix_u64(h, pack_fingerprint(dir));
    h
}

fn mix_u64(h: u64, v: u64) -> u64 {
    fnv1a_update(h, &v.to_le_bytes())
}

/// Content identity of the images in a prompt: order-preserving hash over
/// `(grid_h, grid_w, content_hash)` triples. Returns 0 for text-only prompts.
pub fn media_digest(images: &[(usize, usize, u64)]) -> u64 {
    if images.is_empty() {
        return 0;
    }
    let mut h = fnv1a_update(FNV_OFFSET, b"mistral5-media-digest-v1");
    h = mix_u64(h, images.len() as u64);
    for &(grid_h, grid_w, content_hash) in images {
        h = mix_u64(h, grid_h as u64);
        h = mix_u64(h, grid_w as u64);
        h = mix_u64(h, content_hash);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Effective cache tag for a request: text-only prompts keep the base model
/// tag (existing snapshots stay valid); prompts carrying images mix their
/// ordered content digest into the tag, so a snapshot is only ever matched by
/// a request whose images are byte-identical. Placeholder token ids alone are
/// shared by every image of the same grid, which is why the tag must carry
/// the content identity.
pub fn effective_tag(base_tag: u64, media_digest: u64) -> u64 {
    if media_digest == 0 {
        return base_tag;
    }
    let mut h = fnv1a_update(FNV_OFFSET, b"mistral5-media-tag-v1");
    h = mix_u64(h, base_tag);
    h = mix_u64(h, media_digest);
    h
}

fn read_up_to_lossy(f: &mut File, buf: &mut [u8]) -> usize {
    let mut done = 0usize;
    while done < buf.len() {
        match f.read(&mut buf[done..]) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    done
}

/// Hash the identity (name, size, mtime/ctime/inode) and a bounded content
/// sample of the pack files that define the model weights/tokenizer.
fn pack_fingerprint(dir: &Path) -> u64 {
    let mut h = fnv1a_update(FNV_OFFSET, b"mistral5-pack-v2");
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    match std::fs::read_dir(dir) {
        Ok(rd) => {
            for ent in rd.flatten() {
                let name = ent.file_name();
                let Some(name) = name.to_str() else { continue };
                let relevant = name == "params.json"
                    || name == "config.json"
                    || name == "tekken.json"
                    || name == "consolidated.safetensors.index.json"
                    || name.ends_with(".safetensors");
                if relevant {
                    files.push((name.to_string(), ent.path()));
                }
            }
        }
        Err(_) => {
            h = fnv1a_update(h, b"readdir-error");
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    h = mix_u64(h, files.len() as u64);
    for (name, path) in files {
        h = fnv1a_update(h, name.as_bytes());
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(_) => {
                h = fnv1a_update(h, b"stat-error");
                continue;
            }
        };
        if !meta.file_type().is_file() {
            h = fnv1a_update(h, b"not-file");
            continue;
        }
        let len = meta.len();
        h = mix_u64(h, len);
        match meta.modified() {
            Ok(mtime) => match mtime.duration_since(UNIX_EPOCH) {
                Ok(d) => {
                    h = mix_u64(h, d.as_secs());
                    h = mix_u64(h, d.subsec_nanos() as u64);
                }
                Err(_) => {
                    h = mix_u64(h, u64::MAX);
                }
            },
            Err(_) => {
                h = mix_u64(h, u64::MAX - 1);
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            h = mix_u64(h, meta.ino());
            h = mix_u64(h, meta.dev());
            h = mix_u64(h, meta.ctime() as u64);
            h = mix_u64(h, meta.ctime_nsec() as u64);
        }
        let mut f = match File::open(&path) {
            Ok(f) => f,
            Err(_) => {
                h = fnv1a_update(h, b"open-error");
                continue;
            }
        };
        if len <= 65_536 {
            let mut buf = [0u8; 65_536];
            let want = len as usize;
            let got = read_up_to_lossy(&mut f, &mut buf[..want]);
            h = fnv1a_update(h, &buf[..got]);
            h = mix_u64(h, got as u64);
        } else {
            let mut buf = [0u8; 8192];
            let got = read_up_to_lossy(&mut f, &mut buf);
            h = fnv1a_update(h, &buf[..got]);
            if f.seek(SeekFrom::Start(len - 8192)).is_ok() {
                let got = read_up_to_lossy(&mut f, &mut buf);
                h = fnv1a_update(h, &buf[..got]);
            } else {
                h = fnv1a_update(h, b"seek-error");
            }
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Disk snapshot encoding / decoding
// ---------------------------------------------------------------------------

fn put_u32(buf: &mut [u8], off: &mut usize, v: u32) {
    buf[*off..*off + 4].copy_from_slice(&v.to_le_bytes());
    *off += 4;
}
fn put_u64(buf: &mut [u8], off: &mut usize, v: u64) {
    buf[*off..*off + 8].copy_from_slice(&v.to_le_bytes());
    *off += 8;
}
fn get_u32(buf: &[u8], off: &mut usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[*off..*off + 4]);
    *off += 4;
    u32::from_le_bytes(b)
}
fn get_u64(buf: &[u8], off: &mut usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*off..*off + 8]);
    *off += 8;
    u64::from_le_bytes(b)
}

fn encode_header(tag: u64, entry: &PrefixEntry, dims: &PrefixDims) -> [u8; HEADER_LEN] {
    let mut hdr = [0u8; HEADER_LEN];
    hdr[..8].copy_from_slice(MAGIC);
    let mut off = 8usize;
    put_u32(&mut hdr, &mut off, FORMAT_VERSION);
    put_u64(&mut hdr, &mut off, tag);
    put_u64(&mut hdr, &mut off, entry.prefix_len as u64);
    put_u32(&mut hdr, &mut off, dims.n_layers as u32);
    let flags: u32 = if dims.has_hidden { 1 } else { 0 };
    put_u32(&mut hdr, &mut off, flags);
    put_u32(&mut hdr, &mut off, dims.hidden_per_tok as u32);
    put_u64(&mut hdr, &mut off, dims.gdp_rec_bytes as u64);
    put_u64(&mut hdr, &mut off, dims.gdp_conv_bytes as u64);
    put_u64(&mut hdr, &mut off, entry.tokens.len() as u64);
    debug_assert_eq!(off, HEADER_LEN);
    hdr
}

struct HashingWriter<W: Write> {
    inner: W,
    hash: u64,
}
impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, hash: FNV_OFFSET }
    }
    fn write_all_hashed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.hash = fnv1a_update(self.hash, bytes);
        self.inner.write_all(bytes)
    }
    fn write_payload(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.write_all_hashed(bytes)
    }
    fn finish(mut self) -> std::io::Result<()> {
        let sum = self.hash.to_le_bytes();
        self.inner.write_all(&sum)?;
        self.inner.flush()
    }
}

/// Stream a snapshot to any writer (used for disk files and round-trip tests).
pub fn write_entry_to<W: Write>(
    w: &mut W,
    tag: u64,
    entry: &PrefixEntry,
    dims: &PrefixDims,
) -> std::io::Result<()> {
    if !entry.is_valid_for(dims) || dims.checked_file_bytes(entry.prefix_len).is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing to write invalid prefix entry",
        ));
    }
    let hdr = encode_header(tag, entry, dims);
    let mut hw = HashingWriter::new(w);
    hw.write_all_hashed(&hdr)?;
    let tok_len = entry
        .tokens
        .len()
        .checked_mul(4)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "token byte overflow"))?;
    let mut tok_bytes = Vec::new();
    tok_bytes
        .try_reserve_exact(tok_len)
        .map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("token buffer alloc: {e}"),
            )
        })?;
    for &t in &entry.tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    hw.write_payload(&tok_bytes)?;
    for layer in &entry.layers {
        hw.write_payload(&layer.kc)?;
        hw.write_payload(&layer.vc)?;
        hw.write_payload(&layer.ks)?;
        hw.write_payload(&layer.vs)?;
        hw.write_payload(&layer.idx_k)?;
        hw.write_payload(&layer.idx_ks)?;
    }
    hw.write_payload(&entry.hidden_hist)?;
    hw.write_payload(&entry.last_hidden)?;
    hw.write_payload(&entry.gdp_rec)?;
    hw.write_payload(&entry.gdp_conv)?;
    hw.finish()
}

struct HashingReader<R: Read> {
    inner: R,
    hash: u64,
}
impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, hash: FNV_OFFSET }
    }
    fn read_exact_hashed(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.inner.read_exact(buf).map_err(|e| format!("io: {e}"))?;
        self.hash = fnv1a_update(self.hash, buf);
        Ok(())
    }
    fn read_vec_hashed(&mut self, len: usize) -> Result<Vec<u8>, String> {
        let mut v = Vec::new();
        v.try_reserve_exact(len)
            .map_err(|e| format!("alloc {len} bytes: {e}"))?;
        v.resize(len, 0);
        if len > 0 {
            self.read_exact_hashed(&mut v)?;
        }
        Ok(v)
    }
}

fn ck_len(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("length overflow for {what}: {a} * {b}"))
}

/// Parse and validate a snapshot from a reader. `expected_len` is the
/// filename token length (or other trusted expected value); the header must
/// match it and `dims` before any payload allocation. Returns `Err(reason)`
/// for corrupt/truncated/version/shape/checksum mismatches.
pub fn read_entry_from<R: Read>(
    r: &mut R,
    expected_tag: u64,
    expected_len: usize,
    dims: &PrefixDims,
) -> Result<PrefixEntry, String> {
    if expected_len == 0 || expected_len > MAX_PREFIX_LEN_SANITY {
        return Err(format!("bad expected prefix_len {expected_len}"));
    }
    if dims.n_layers == 0 || dims.n_layers > 64 {
        return Err(format!("bad dims n_layers {}", dims.n_layers));
    }
    if dims.hidden_per_tok != HIDDEN_PER_TOK {
        return Err(format!("bad dims hidden_per_tok {}", dims.hidden_per_tok));
    }
    if dims.checked_file_bytes(expected_len).is_none() {
        return Err(format!("expected file size overflow len={expected_len}"));
    }
    let mut hr = HashingReader::new(r);
    let mut hdr = [0u8; HEADER_LEN];
    hr.read_exact_hashed(&mut hdr)?;
    if &hdr[..8] != MAGIC {
        return Err("bad magic".into());
    }
    let mut off = 8usize;
    let version = get_u32(&hdr, &mut off);
    if version != FORMAT_VERSION {
        return Err(format!("unsupported version {version}"));
    }
    let tag = get_u64(&hdr, &mut off);
    if tag != expected_tag {
        return Err(format!("tag mismatch {tag:016x} != {expected_tag:016x}"));
    }
    let prefix_len = usize::try_from(get_u64(&hdr, &mut off))
        .map_err(|_| "prefix_len does not fit usize".to_string())?;
    let n_layers = get_u32(&hdr, &mut off) as usize;
    let flags = get_u32(&hdr, &mut off);
    let hidden_per_tok = get_u32(&hdr, &mut off) as usize;
    let gdp_rec_bytes = usize::try_from(get_u64(&hdr, &mut off))
        .map_err(|_| "gdp_rec_bytes does not fit usize".to_string())?;
    let gdp_conv_bytes = usize::try_from(get_u64(&hdr, &mut off))
        .map_err(|_| "gdp_conv_bytes does not fit usize".to_string())?;
    let tokens_len = usize::try_from(get_u64(&hdr, &mut off))
        .map_err(|_| "tokens_len does not fit usize".to_string())?;
    if prefix_len != expected_len {
        return Err(format!("prefix_len {prefix_len} != filename len {expected_len}"));
    }
    if prefix_len == 0 || prefix_len > MAX_PREFIX_LEN_SANITY {
        return Err(format!("bad prefix_len {prefix_len}"));
    }
    if tokens_len != prefix_len {
        return Err(format!("tokens_len {tokens_len} != prefix_len {prefix_len}"));
    }
    if flags & !1 != 0 {
        return Err(format!("bad flags {flags:#x}"));
    }
    if n_layers != dims.n_layers {
        return Err(format!("layer count {n_layers} != {}", dims.n_layers));
    }
    let has_hidden = (flags & 1) != 0;
    if has_hidden != dims.has_hidden {
        return Err(format!("hidden flag {has_hidden} != {}", dims.has_hidden));
    }
    if hidden_per_tok != dims.hidden_per_tok {
        return Err(format!("hidden_per_tok {hidden_per_tok} != {}", dims.hidden_per_tok));
    }
    if gdp_rec_bytes != dims.gdp_rec_bytes || gdp_conv_bytes != dims.gdp_conv_bytes {
        return Err(format!(
            "gdp sizes ({gdp_rec_bytes},{gdp_conv_bytes}) != ({},{})",
            dims.gdp_rec_bytes, dims.gdp_conv_bytes
        ));
    }
    let tok_len = ck_len(prefix_len, 4, "tokens")?;
    let tok_raw = hr.read_vec_hashed(tok_len)?;
    let mut tokens = Vec::new();
    tokens
        .try_reserve_exact(prefix_len)
        .map_err(|e| format!("alloc {prefix_len} tokens: {e}"))?;
    for chunk in tok_raw.chunks_exact(4) {
        let mut b = [0u8; 4];
        b.copy_from_slice(chunk);
        tokens.push(u32::from_le_bytes(b));
    }
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(dims.n_layers)
        .map_err(|e| format!("alloc {} layers: {e}", dims.n_layers))?;
    for _ in 0..dims.n_layers {
        let layer = LayerData {
            kc: hr.read_vec_hashed(ck_len(prefix_len, KC_PER_TOK, "kc")?)?,
            vc: hr.read_vec_hashed(ck_len(prefix_len, VC_PER_TOK, "vc")?)?,
            ks: hr.read_vec_hashed(ck_len(prefix_len, KS_PER_TOK, "ks")?)?,
            vs: hr.read_vec_hashed(ck_len(prefix_len, VS_PER_TOK, "vs")?)?,
            idx_k: hr.read_vec_hashed(ck_len(prefix_len, IDX_K_PER_TOK, "idx_k")?)?,
            idx_ks: hr.read_vec_hashed(ck_len(prefix_len, IDX_KS_PER_TOK, "idx_ks")?)?,
        };
        layers.push(layer);
    }
    let hidden_len = if dims.has_hidden {
        ck_len(prefix_len, dims.hidden_per_tok, "hidden_hist")?
    } else {
        0
    };
    let hidden_hist = hr.read_vec_hashed(hidden_len)?;
    let last_hidden = hr.read_vec_hashed(LAST_HIDDEN_BYTES)?;
    let gdp_rec = hr.read_vec_hashed(dims.gdp_rec_bytes)?;
    let gdp_conv = hr.read_vec_hashed(dims.gdp_conv_bytes)?;
    let mut sum_bytes = [0u8; 8];
    hr.inner.read_exact(&mut sum_bytes).map_err(|e| format!("checksum read: {e}"))?;
    let want = u64::from_le_bytes(sum_bytes);
    if want != hr.hash {
        return Err(format!("checksum mismatch {want:016x} != {:016x}", hr.hash));
    }
    // Reject trailing bytes (exact file length was validated by the caller).
    let mut extra = [0u8; 1];
    loop {
        match hr.inner.read(&mut extra) {
            Ok(0) => break,
            Ok(_) => return Err("trailing bytes after checksum".into()),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("trailing read: {e}")),
        }
    }
    let entry = PrefixEntry {
        prefix_len,
        tokens,
        layers,
        hidden_hist,
        last_hidden,
        gdp_rec,
        gdp_conv,
    };
    if !entry.is_valid_for(dims) {
        return Err("entry shape invalid".into());
    }
    Ok(entry)
}

// ---------------------------------------------------------------------------
// Disk store helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct DiskStore {
    dir: PathBuf,
    limit_bytes: usize,
}

fn file_name_for(tag: u64, entry: &PrefixEntry) -> String {
    let (h1, h2) = hash_tokens(&entry.tokens);
    format!("m5p_{:016x}_{}_{:016x}_{:016x}.bin", tag, entry.prefix_len, h1, h2)
}

fn parse_file_name(name: &str) -> Option<(u64, usize, u64, u64)> {
    let rest = name.strip_prefix("m5p_")?.strip_suffix(".bin")?;
    let mut it = rest.split('_');
    let tag = u64::from_str_radix(it.next()?, 16).ok()?;
    let len = it.next()?.parse::<usize>().ok()?;
    let h1 = u64::from_str_radix(it.next()?, 16).ok()?;
    let h2 = u64::from_str_radix(it.next()?, 16).ok()?;
    if it.next().is_some() {
        return None;
    }
    Some((tag, len, h1, h2))
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn disk_write(disk: &DiskStore, dims: &PrefixDims, tag: u64, entry: &PrefixEntry) -> Result<PathBuf, String> {
    std::fs::create_dir_all(&disk.dir).map_err(|e| format!("mkdir {}: {e}", disk.dir.display()))?;
    let name = file_name_for(tag, entry);
    let path = disk.dir.join(&name);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = disk.dir.join(format!(".{}.{}.{}.tmp", name, std::process::id(), seq));
    let write_res: Result<(), String> = (|| {
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| format!("open {}: {e}", tmp.display()))?;
        let mut w = BufWriter::new(f);
        write_entry_to(&mut w, tag, entry, dims)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        w.flush().map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        w.get_ref()
            .sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        // Never remove an existing destination here: a failed rename must not
        // destroy a previously valid snapshot. Temp file is always cleaned.
        return Err(format!("rename {} -> {}: {e}", tmp.display(), path.display()));
    }
    Ok(path)
}

fn disk_evict(disk: &DiskStore, keep: Option<&Path>) {
    let Ok(rd) = std::fs::read_dir(&disk.dir) else { return };
    let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total = 0u64;
    for ent in rd.flatten() {
        let path = ent.path();
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("m5p_") || !name.ends_with(".bin") {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
        if !meta.file_type().is_file() {
            continue;
        }
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        total = total.saturating_add(meta.len());
        files.push((path, meta.len(), modified));
    }
    if total <= disk.limit_bytes as u64 {
        return;
    }
    files.sort_by_key(|(_, _, t)| *t);
    for (path, len, _) in files {
        if total <= disk.limit_bytes as u64 {
            break;
        }
        if let Some(k) = keep {
            if k == path {
                continue;
            }
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

/// Find the longest valid on-disk entry with `len > min_len` matching the
/// incoming token prefix (equal length allowed, for exact prompt hits).
/// Corrupt files are removed and skipped.
fn disk_lookup(
    disk: &DiskStore,
    dims: &PrefixDims,
    cfg: &CacheConfig,
    tokens: &[u32],
    tag: u64,
    max_len: usize,
    min_len: usize,
) -> Option<Arc<PrefixEntry>> {
    let rd = match std::fs::read_dir(&disk.dir) {
        Ok(rd) => rd,
        Err(e) => {
            if cfg.log {
                eprintln!("[mistral5-prefix] disk scan {}: {e}", disk.dir.display());
            }
            return None;
        }
    };
    let mut cands: Vec<(usize, u64, u64, PathBuf)> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some((ftag, len, h1, h2)) = parse_file_name(&name.to_string_lossy()) else { continue };
        if ftag != tag
            || len == 0
            || len > MAX_PREFIX_LEN_SANITY
            || len < cfg.min_tokens
            || len > max_len
            || len <= min_len
        {
            continue;
        }
        match ent.file_type() {
            Ok(ft) if !ft.is_file() => continue,
            _ => {}
        }
        cands.push((len, h1, h2, ent.path()));
    }
    cands.sort_by(|a, b| b.0.cmp(&a.0));
    for (len, h1, h2, path) in cands {
        if len > tokens.len() {
            continue;
        }
        let (ih1, ih2) = hash_tokens(&tokens[..len]);
        if ih1 != h1 || ih2 != h2 {
            continue;
        }
        let Some(want) = dims.checked_file_bytes(len) else {
            if cfg.log {
                eprintln!(
                    "[mistral5-prefix] disk entry {} size overflow len={len}; removing",
                    path.display()
                );
            }
            let _ = std::fs::remove_file(&path);
            continue;
        };
        if want > cfg.disk_limit_bytes {
            if cfg.log {
                eprintln!(
                    "[mistral5-prefix] disk entry {} bytes={} > disk limit {}; skipping",
                    path.display(),
                    want,
                    cfg.disk_limit_bytes
                );
            }
            continue;
        }
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                if cfg.log {
                    eprintln!("[mistral5-prefix] stat {}: {e}", path.display());
                }
                continue;
            }
        };
        if !meta.file_type().is_file() {
            continue;
        }
        if meta.len() != want as u64 {
            if cfg.log {
                eprintln!(
                    "[mistral5-prefix] disk entry {} size {} != expected {}; removing",
                    path.display(),
                    meta.len(),
                    want
                );
            }
            let _ = std::fs::remove_file(&path);
            continue;
        }
        let mut f = match File::open(&path) {
            Ok(f) => f,
            Err(e) => {
                if cfg.log {
                    eprintln!("[mistral5-prefix] open {}: {e}", path.display());
                }
                continue;
            }
        };
        // Re-check the opened handle's metadata to close the stat/open race
        // and guarantee exact bytes before any payload allocation.
        match f.metadata() {
            Ok(fmeta) if fmeta.file_type().is_file() && fmeta.len() == want as u64 => {}
            Ok(fmeta) => {
                if cfg.log {
                    eprintln!(
                        "[mistral5-prefix] disk entry {} handle size/type changed (size {} != {}); removing",
                        path.display(),
                        fmeta.len(),
                        want
                    );
                }
                drop(f);
                let _ = std::fs::remove_file(&path);
                continue;
            }
            Err(e) => {
                if cfg.log {
                    eprintln!("[mistral5-prefix] fstat {}: {e}", path.display());
                }
                continue;
            }
        }
        match read_entry_from(&mut f, tag, len, dims) {
            Ok(entry) => {
                if entry.prefix_len == len && entry.tokens.as_slice() == &tokens[..len] {
                    return Some(Arc::new(entry));
                }
                if cfg.log {
                    eprintln!("[mistral5-prefix] disk entry {} token mismatch; removing", path.display());
                }
                let _ = std::fs::remove_file(&path);
            }
            Err(e) => {
                if cfg.log {
                    eprintln!("[mistral5-prefix] corrupt disk entry {}: {e}; removing", path.display());
                }
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// In-memory LRU + disk cache
// ---------------------------------------------------------------------------

struct MemSlot {
    tag: u64,
    entry: Arc<PrefixEntry>,
    last_used: u64,
}

enum DiskJob {
    Write { tag: u64, entry: Arc<PrefixEntry>, done: Option<std::sync::mpsc::SyncSender<()>> },
    Flush(std::sync::mpsc::SyncSender<()>),
}

pub struct PrefixCache {
    cfg: CacheConfig,
    dims: PrefixDims,
    entries: Vec<MemSlot>,
    total_bytes: usize,
    tick: u64,
    disk: Option<DiskStore>,
    disk_tx: Option<std::sync::mpsc::Sender<DiskJob>>,
    disk_worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.disk_tx.take();
        if let Some(h) = self.disk_worker.take() {
            let _ = h.join();
        }
    }
}

impl PrefixCache {
    pub fn new(cfg: CacheConfig, dims: PrefixDims) -> Self {
        let disk = if cfg.enabled && cfg.disk_enabled {
            if let Some(dir) = &cfg.disk_dir {
                match std::fs::create_dir_all(dir) {
                    Ok(()) => Some(DiskStore { dir: dir.clone(), limit_bytes: cfg.disk_limit_bytes }),
                    Err(e) => {
                        if cfg.log {
                            eprintln!(
                                "[mistral5-prefix] disk disabled: cannot create {}: {e}",
                                dir.display()
                            );
                        }
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        if cfg.log && cfg.enabled {
            eprintln!(
                "[mistral5-prefix] enabled: mem={} MiB max_entries={} disk={} disk_dir={:?} min_tokens={} snap_stride={}",
                cfg.mem_limit_bytes / (1024 * 1024),
                cfg.max_entries,
                if disk.is_some() { format!("{} MiB", cfg.disk_limit_bytes / (1024 * 1024)) } else { "off".into() },
                cfg.disk_dir,
                cfg.min_tokens,
                cfg.snap_stride
            );
        }
        let (disk_tx, disk_worker) = if let Some(disk_w) = disk.clone() {
            let dims_w = dims;
            let log_w = cfg.log;
            let (tx, rx) = std::sync::mpsc::channel::<DiskJob>();
            let handle = std::thread::Builder::new()
                .name("mistral5-prefix-disk".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        match job {
                            DiskJob::Write { tag, entry, done } => {
                                let bytes = entry.byte_len();
                                if bytes <= disk_w.limit_bytes as usize {
                                    match disk_write(&disk_w, &dims_w, tag, &entry) {
                                        Ok(path) => {
                                            disk_evict(&disk_w, Some(&path));
                                            if log_w {
                                                eprintln!(
                                                    "[mistral5-prefix] disk write len={} bytes={} -> {}",
                                                    entry.prefix_len, bytes, path.display()
                                                );
                                            }
                                        }
                                        Err(e) => {
                                            if log_w {
                                                eprintln!("[mistral5-prefix] disk write failed: {e}");
                                            }
                                        }
                                    }
                                } else if log_w {
                                    eprintln!(
                                        "[mistral5-prefix] skip disk write len={} bytes={} > limit {}",
                                        entry.prefix_len, bytes, disk_w.limit_bytes
                                    );
                                }
                                if let Some(d) = done { let _ = d.send(()); }
                            }
                            DiskJob::Flush(done) => { let _ = done.send(()); }
                        }
                    }
                })
                .ok();
            if handle.is_some() {
                (Some(tx), handle)
            } else {
                if cfg.log {
                    eprintln!("[mistral5-prefix] disk worker unavailable; falling back to synchronous writes");
                }
                (None, None)
            }
        } else {
            (None, None)
        };
        if disk_tx.is_none() && disk.is_some() && cfg.log {
            eprintln!("[mistral5-prefix] disk thread failed to spawn; disk writes disabled");
        }
        Self {
            cfg,
            dims,
            entries: Vec::new(),
            total_bytes: 0,
            tick: 0,
            disk: if disk_tx.is_some() { disk } else { None },
            disk_tx,
            disk_worker,
        }
    }

    /// Wait until every queued disk write has completed.
    pub fn flush_disk(&self) {
        if let Some(tx) = &self.disk_tx {
            let (dtx, drx) = std::sync::mpsc::sync_channel(1);
            if tx.send(DiskJob::Flush(dtx)).is_ok() {
                let _ = drx.recv();
            }
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }
    pub fn log_enabled(&self) -> bool {
        self.cfg.log
    }
    pub fn min_tokens(&self) -> usize {
        self.cfg.min_tokens
    }
    pub fn snap_stride(&self) -> usize {
        self.cfg.snap_stride
    }
    pub fn dims(&self) -> PrefixDims {
        self.dims
    }
    pub fn memory_entries(&self) -> usize {
        self.entries.len()
    }
    pub fn memory_bytes(&self) -> usize {
        self.total_bytes
    }

    /// True if a snapshot of `bytes` would be stored either in memory or on disk.
    pub fn accepts_bytes(&self, bytes: usize) -> bool {
        if !self.cfg.enabled {
            return false;
        }
        let mem_ok = self.cfg.max_entries > 0 && bytes <= self.cfg.mem_limit_bytes;
        let disk_ok = self.disk.is_some() && bytes <= self.cfg.disk_limit_bytes;
        mem_ok || disk_ok
    }

    /// Longest cached exact token prefix `<= tokens.len()`. An equal-length
    /// entry is an exact prompt hit (callers restore it and skip all forward
    /// compute); a shorter one restores state and forwards the suffix. Entries
    /// longer than `tokens` are ignored rather than partially reused.
    pub fn lookup_longest(&mut self, tokens: &[u32], tag: u64) -> Option<Arc<PrefixEntry>> {
        if !self.cfg.enabled {
            return None;
        }
        let max_len = tokens.len();
        if max_len < self.cfg.min_tokens {
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, slot) in self.entries.iter().enumerate() {
            if slot.tag != tag {
                continue;
            }
            let l = slot.entry.prefix_len;
            if l < self.cfg.min_tokens || l > max_len || l <= best_len {
                continue;
            }
            if slot.entry.tokens.as_slice() == &tokens[..l] {
                best_idx = Some(i);
                best_len = l;
            }
        }
        if let Some(i) = best_idx {
            self.entries[i].last_used = tick;
            let entry = self.entries[i].entry.clone();
            if self.cfg.log {
                let kind = if best_len == tokens.len() { "exact" } else { "suffix" };
                eprintln!(
                    "[mistral5-prefix] memory hit ({kind}) len={} request={} tokens",
                    best_len,
                    tokens.len()
                );
            }
            return Some(entry);
        }
        let disk_hit = if let Some(disk) = &self.disk {
            disk_lookup(disk, &self.dims, &self.cfg, tokens, tag, max_len, best_len)
        } else {
            None
        };
        if let Some(entry) = disk_hit {
            if self.cfg.log {
                let kind = if entry.prefix_len == tokens.len() { "exact" } else { "suffix" };
                eprintln!(
                    "[mistral5-prefix] disk hit ({kind}) len={} request={} tokens",
                    entry.prefix_len,
                    tokens.len()
                );
            }
            self.insert_memory(entry.clone(), tag);
            return Some(entry);
        }
        None
    }

    /// Node-side resolution for the exact prefix length announced by the TP
    /// head: looks in memory first, then falls back to this rank's disk store
    /// for exactly `announced` tokens. Returns `None` (never an error) when
    /// the entry is missing/corrupt/ineligible so the node can reply
    /// `Op::PrefixAck { prefix_len: 0 }` and both ranks fall back to a full
    /// prefill in lockstep. A hit bumps the LRU tick and (for a disk hit) loads
    /// the entry into memory so the subsequent restore path is identical to a
    /// memory hit.
    pub fn resolve_announced(
        &mut self,
        tokens: &[u32],
        tag: u64,
        announced: usize,
    ) -> Option<Arc<PrefixEntry>> {
        if !self.cfg.enabled {
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        if announced == 0 {
            return None;
        }
        if announced > tokens.len() || announced > MAX_PREFIX_LEN_SANITY {
            if self.cfg.log {
                eprintln!(
                    "[mistral5-prefix] node reject announced len={announced} > request len={} (or sanity bound)",
                    tokens.len()
                );
            }
            return None;
        }
        let found_idx = self
            .entries
            .iter()
            .enumerate()
            .find(|(_, slot)| {
                slot.tag == tag
                    && slot.entry.prefix_len == announced
                    && slot.entry.tokens.as_slice() == &tokens[..announced]
            })
            .map(|(i, _)| i);
        if let Some(i) = found_idx {
            let entry = self.entries[i].entry.clone();
            self.entries[i].last_used = tick;
            if self.cfg.log {
                let kind = if announced == tokens.len() { "exact" } else { "suffix" };
                eprintln!(
                    "[mistral5-prefix] node memory hit ({kind}) len={announced} request={} tokens",
                    tokens.len()
                );
            }
            return Some(entry);
        }
        let disk_entry = if let Some(disk) = &self.disk {
            if announced >= self.cfg.min_tokens {
                // Exact length only: max_len=announced, min_len=announced-1.
                disk_lookup(
                    disk,
                    &self.dims,
                    &self.cfg,
                    tokens,
                    tag,
                    announced,
                    announced.saturating_sub(1),
                )
            } else {
                None
            }
        } else {
            None
        };
        if let Some(entry) = disk_entry {
            if self.cfg.log {
                let kind = if announced == tokens.len() { "exact" } else { "suffix" };
                eprintln!(
                    "[mistral5-prefix] node disk hit ({kind}) len={announced} request={} tokens",
                    tokens.len()
                );
            }
            self.insert_memory(entry.clone(), tag);
            return Some(entry);
        }
        if self.cfg.log {
            eprintln!(
                "[mistral5-prefix] node has no local memory/disk entry for announced len={announced} \
                 request={} tokens (memory_entries={}, disk={})",
                tokens.len(),
                self.entries.len(),
                self.disk.is_some()
            );
        }
        None
    }

    /// Strict node-side resolution for the exact prefix length announced by the
    /// TP head: fetches exactly `announced` (or none for 0) from memory/disk
    /// and returns a hard error when unavailable. The serving path uses
    /// [`Self::resolve_announced`] plus `Op::PrefixAck` instead so a missing
    /// entry downgrades to a full prefill; this strict form remains available
    /// for callers/tests that want a desync to fail loudly.
    #[allow(dead_code)]
    pub fn touch_announced(
        &mut self,
        tokens: &[u32],
        tag: u64,
        announced: usize,
    ) -> Result<Option<Arc<PrefixEntry>>, String> {
        if !self.cfg.enabled {
            return Err("prefix cache disabled on node".into());
        }
        if announced == 0 {
            self.tick += 1;
            return Ok(None);
        }
        if announced > tokens.len() || announced > MAX_PREFIX_LEN_SANITY {
            return Err(format!(
                "announced prefix_len {announced} exceeds request len {}",
                tokens.len()
            ));
        }
        let memory_entries = self.entries.len();
        let entry = self.resolve_announced(tokens, tag, announced).ok_or_else(|| {
            format!(
                "node cache missing announced prefix_len={announced} (request_len={}, memory_entries={})",
                tokens.len(),
                memory_entries
            )
        })?;
        let hit = verify_announced_hit(announced, Some(entry.as_ref()), tokens.len())?;
        debug_assert!(hit.is_some());
        Ok(Some(entry))
    }

    /// Drop a head-side candidate that the TP node rejected: removes the
    /// matching in-memory slot and this rank's matching disk file so a
    /// one-sided/stale snapshot is not proposed again (which could mask a
    /// shorter prefix present on both ranks). Returns true if either the
    /// memory slot or disk file was removed.
    pub fn forget_candidate(&mut self, tag: u64, entry: &PrefixEntry) -> bool {
        let mut removed = false;
        if let Some(pos) = self.entries.iter().position(|s| {
            s.tag == tag
                && s.entry.prefix_len == entry.prefix_len
                && s.entry.tokens == entry.tokens
        }) {
            let old = self.entries.remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.entry.byte_len());
            removed = true;
        }
        if let Some(disk) = &self.disk {
            // Make sure an async write queued before the rejection cannot
            // re-create the file after we remove it.
            self.flush_disk();
            let path = disk.dir.join(file_name_for(tag, entry));
            match std::fs::remove_file(&path) {
                Ok(()) => {
                    removed = true;
                    if self.cfg.log {
                        eprintln!(
                            "[mistral5-prefix] removed rejected candidate len={} from disk {}",
                            entry.prefix_len,
                            path.display()
                        );
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    if self.cfg.log {
                        eprintln!(
                            "[mistral5-prefix] failed to remove rejected candidate {}: {e}",
                            path.display()
                        );
                    }
                }
            }
        }
        removed
    }

    /// Store a snapshot in the memory LRU and optionally on disk.
    pub fn insert(&mut self, entry: Arc<PrefixEntry>, tag: u64) {
        if !self.cfg.enabled {
            return;
        }
        // Live UMA pressure (shared prefix_pool policy): skip new snapshots rather than grow
        // host memory / disk while other tenants need the unified-memory budget.
        if crate::prefix_pool::uma_pressure_deficit_live() > 0 {
            if self.cfg.log {
                eprintln!(
                    "[mistral5-prefix] skip store len={} under UMA pressure deficit",
                    entry.prefix_len
                );
            }
            return;
        }
        if !entry.is_valid_for(&self.dims) {
            if self.cfg.log {
                eprintln!("[mistral5-prefix] refusing invalid snapshot len={}", entry.prefix_len);
            }
            return;
        }
        let bytes = entry.byte_len();
        self.insert_memory(entry.clone(), tag);
        if let (Some(tx), Some(_disk)) = (&self.disk_tx, &self.disk) {
            if bytes <= self.cfg.disk_limit_bytes {
                let _ = tx.send(DiskJob::Write { tag, entry, done: None });
            } else if self.cfg.log {
                eprintln!(
                    "[mistral5-prefix] skip disk write len={} bytes={} > limit {}",
                    entry.prefix_len, bytes, self.cfg.disk_limit_bytes
                );
            }
        }
    }

    fn insert_memory(&mut self, entry: Arc<PrefixEntry>, tag: u64) {
        let bytes = entry.byte_len();
        if self.cfg.max_entries == 0 || bytes > self.cfg.mem_limit_bytes {
            if self.cfg.log {
                eprintln!(
                    "[mistral5-prefix] skip memory store len={} bytes={} (limit {} entries/{} B)",
                    entry.prefix_len, bytes, self.cfg.max_entries, self.cfg.mem_limit_bytes
                );
            }
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        if let Some(pos) = self.entries.iter().position(|s| {
            s.tag == tag
                && s.entry.prefix_len == entry.prefix_len
                && s.entry.tokens == entry.tokens
        }) {
            let old = self.entries.remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.entry.byte_len());
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.cfg.max_entries
                || self.total_bytes.saturating_add(bytes) > self.cfg.mem_limit_bytes)
        {
            let mut lru = 0usize;
            for i in 1..self.entries.len() {
                if self.entries[i].last_used < self.entries[lru].last_used {
                    lru = i;
                }
            }
            let old = self.entries.remove(lru);
            self.total_bytes = self.total_bytes.saturating_sub(old.entry.byte_len());
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push(MemSlot { tag, entry, last_used: tick });
    }
}

// ---------------------------------------------------------------------------
// Unit tests for pure matching / LRU / disk format logic
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(prefix_len: usize, tokens: &[u32], dims: &PrefixDims) -> PrefixEntry {
        let layer = LayerData {
            kc: vec![1u8; prefix_len * KC_PER_TOK],
            vc: vec![2u8; prefix_len * VC_PER_TOK],
            ks: vec![3u8; prefix_len * KS_PER_TOK],
            vs: vec![4u8; prefix_len * VS_PER_TOK],
            idx_k: vec![5u8; prefix_len * IDX_K_PER_TOK],
            idx_ks: vec![6u8; prefix_len * IDX_KS_PER_TOK],
        };
        PrefixEntry {
            prefix_len,
            tokens: tokens.to_vec(),
            layers: vec![layer; dims.n_layers],
            hidden_hist: vec![7u8; dims.hidden_bytes(prefix_len)],
            last_hidden: vec![10u8; LAST_HIDDEN_BYTES],
            gdp_rec: vec![8u8; dims.gdp_rec_bytes],
            gdp_conv: vec![9u8; dims.gdp_conv_bytes],
        }
    }

    fn small_dims(n_layers: usize) -> PrefixDims {
        PrefixDims::new(n_layers, true, 16, 8)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "m5_prefix_test_{name}_{pid}_{seq}_{nanos}"
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn disk_cfg(dir: &Path, max_entries: usize) -> CacheConfig {
        CacheConfig {
            enabled: true,
            disk_enabled: true,
            log: false,
            mem_limit_bytes: 16 * 1024 * 1024,
            max_entries,
            disk_limit_bytes: 64 * 1024 * 1024,
            disk_dir: Some(dir.to_path_buf()),
            min_tokens: 4,
            snap_stride: 0,
        }
    }

    fn disk_files(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        let n = e.file_name();
                        let n = n.to_string_lossy();
                        n.starts_with("m5p_") && n.ends_with(".bin")
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    /// Simulate the TP2 head/node prefix handshake against two independent
    /// PrefixCache stores (rank-local tags and disk directories).
    /// Returns `(accepted_len, head_forgot_candidate)`.
    fn tp_handshake(
        head: &mut PrefixCache,
        node: &mut PrefixCache,
        tokens: &[u32],
        head_tag: u64,
        node_tag: u64,
    ) -> (usize, bool) {
        let planned = head.lookup_longest(tokens, head_tag);
        let planned_len = planned.as_ref().map(|e| e.prefix_len).unwrap_or(0);
        if planned_len == 0 {
            // Head announces 0: no ack round trip, node ignores local state.
            return (0, false);
        }
        let reply = node
            .resolve_announced(tokens, node_tag, planned_len)
            .map(|e| e.prefix_len)
            .unwrap_or(0);
        let accepted = agree_on_announced(planned_len, reply).unwrap();
        if accepted == 0 {
            let removed = planned
                .map(|e| head.forget_candidate(head_tag, &e))
                .unwrap_or(false);
            (0, removed)
        } else {
            (accepted, false)
        }
    }

    #[test]
    fn longest_prefix_match_and_lru_eviction() {
        let dims = small_dims(2);
        let cfg = CacheConfig::memory_only(2, 1 << 20, 4);
        let mut cache = PrefixCache::new(cfg, dims);
        let toks_a: Vec<u32> = (0..10).collect();
        let toks_b: Vec<u32> = (100..112).collect();
        let e_a6 = Arc::new(make_entry(6, &toks_a[..6], &dims));
        let e_a8 = Arc::new(make_entry(8, &toks_a[..8], &dims));
        let e_b9 = Arc::new(make_entry(9, &toks_b[..9], &dims));
        cache.insert(e_a6, 42);
        cache.insert(e_a8, 42);
        let hit = cache.lookup_longest(&toks_a, 42).unwrap();
        assert_eq!(hit.prefix_len, 8);
        // Equal-length cached prefix is an exact hit, not skipped.
        let exact = cache.lookup_longest(&toks_a[..8], 42).unwrap();
        assert_eq!(exact.prefix_len, 8);
        // Cached entries longer than the request are not partially reused.
        assert!(cache.lookup_longest(&toks_a[..5], 42).is_none());
        // Wrong tag misses.
        assert!(cache.lookup_longest(&toks_a, 7).is_none());
        // Evicts least recently used (a6 was least recent after a8's exact hit).
        cache.insert(e_b9, 42);
        assert_eq!(cache.memory_entries(), 2);
        let hit_b = cache.lookup_longest(&toks_b, 42).unwrap();
        assert_eq!(hit_b.prefix_len, 9);
        let hit_a = cache.lookup_longest(&toks_a, 42).unwrap();
        assert_eq!(hit_a.prefix_len, 8);
    }

    #[test]
    fn cache_decision_helpers_cover_exact_suffix_and_tp_announcements() {
        assert_eq!(
            classify_hit(10, 10),
            Some(PrefixHit { prefix_len: 10, kind: PrefixHitKind::Exact })
        );
        assert_eq!(
            classify_hit(10, 7),
            Some(PrefixHit { prefix_len: 7, kind: PrefixHitKind::Suffix })
        );
        assert!(classify_hit(10, 0).is_none());
        assert!(classify_hit(10, 11).is_none());

        assert!(eligible_for_cache(true, true, 64, 64));
        assert!(!eligible_for_cache(true, true, 63, 64));
        assert!(!eligible_for_cache(false, true, 128, 64));
        assert!(!eligible_for_cache(true, false, 128, 64));

        // Media prompts stay eligible; their cache tag carries the image
        // content digest so text-only and image snapshots never cross-match.
        let base = 0x1111_2222_3333_4444u64;
        let d0 = media_digest(&[]);
        assert_eq!(d0, 0);
        assert_eq!(effective_tag(base, d0), base);
        let d1 = media_digest(&[(4, 6, 0xaa)]);
        let d2 = media_digest(&[(4, 6, 0xbb)]);
        let d3 = media_digest(&[(6, 4, 0xaa)]);
        assert_ne!(d1, 0);
        assert_ne!(d1, d2);
        assert_ne!(d1, d3);
        let t1 = effective_tag(base, d1);
        assert_ne!(t1, base);
        assert_ne!(t1, effective_tag(base, d2));
        assert_eq!(t1, effective_tag(base, d1));

        let dims = small_dims(1);
        let toks: Vec<u32> = (0..8).collect();
        let entry = make_entry(8, &toks, &dims);
        let hit = verify_announced_hit(8, Some(&entry), 8).unwrap();
        assert_eq!(hit.unwrap().kind, PrefixHitKind::Exact);
        let hit = verify_announced_hit(8, Some(&entry), 12).unwrap();
        assert_eq!(hit.unwrap().kind, PrefixHitKind::Suffix);
        assert!(verify_announced_hit(8, None, 8).is_err());
        assert!(verify_announced_hit(6, Some(&entry), 8).is_err());
        assert!(verify_announced_hit(0, Some(&entry), 8).is_err());
        assert!(verify_announced_hit(0, None, 8).unwrap().is_none());

        // Node-side announced fetch returns only the exact announced length
        // and errors clearly when its local memory entry is absent.
        let cfg = CacheConfig::memory_only(4, 1 << 20, 4);
        let mut cache = PrefixCache::new(cfg, dims);
        cache.insert(Arc::new(entry), 99);
        let got = cache.touch_announced(&toks, 99, 8).unwrap().unwrap();
        assert_eq!(got.prefix_len, 8);
        assert!(cache.touch_announced(&toks, 99, 4).is_err());
        assert!(cache.touch_announced(&toks, 99, 9).is_err());
        assert!(cache.touch_announced(&toks, 99, 0).unwrap().is_none());
        assert!(cache.touch_announced(&toks, 100, 8).is_err());

        // TP2 uses the same policy as TP1: disk persistence is enabled on
        // both ranks (rank-local tags + Op::PrefixAck handshake keep lockstep).
        assert_eq!(cache_policy(true, true, false), (true, true));
        assert_eq!(cache_policy(true, true, true), (true, true));
        assert_eq!(cache_policy(true, false, true), (true, false));
        assert_eq!(cache_policy(false, true, false), (false, true));
        assert_eq!(cache_policy(false, true, true), (false, true));

        // Handshake agreement rule: accept the exact announced len or a 0
        // rejection (full-prefill fallback); anything else is a protocol error.
        assert_eq!(agree_on_announced(8, 8).unwrap(), 8);
        assert_eq!(agree_on_announced(8, 0).unwrap(), 0);
        assert_eq!(agree_on_announced(0, 0).unwrap(), 0);
        assert!(agree_on_announced(8, 4).is_err());
        assert!(agree_on_announced(8, 9).is_err());
        assert!(agree_on_announced(0, 8).is_err());
    }

    #[test]
    fn memory_budget_counts_last_hidden_row() {
        let dims = small_dims(1);
        let toks: Vec<u32> = (0..4).collect();
        let entry = make_entry(4, &toks, &dims);
        let bytes = entry.byte_len();
        assert_eq!(bytes, dims.entry_bytes(4));
        assert_eq!(bytes, dims.checked_entry_bytes(4).unwrap());
        assert!(bytes >= LAST_HIDDEN_BYTES);
        // Missing/short last_hidden invalidates the snapshot.
        let mut bad = entry.clone();
        bad.last_hidden.clear();
        assert!(!bad.is_valid_for(&dims));
        // A budget just below the entry size must reject it before capture.
        let cfg = CacheConfig::memory_only(4, bytes - 1, 1);
        let cache = PrefixCache::new(cfg, dims);
        assert!(!cache.accepts_bytes(bytes));
        let cfg = CacheConfig::memory_only(4, bytes, 1);
        let cache = PrefixCache::new(cfg, dims);
        assert!(cache.accepts_bytes(bytes));
    }

    #[test]
    fn disk_roundtrip_and_corruption_detection() {
        let dims = small_dims(2);
        let toks: Vec<u32> = (0..12).collect();
        let entry = make_entry(12, &toks, &dims);
        assert!(entry.is_valid_for(&dims));
        assert_eq!(entry.byte_len(), dims.entry_bytes(12));
        let tag = 0x1234_5678_9abc_def0u64;
        let mut buf = Vec::new();
        write_entry_to(&mut buf, tag, &entry, &dims).unwrap();
        assert_eq!(buf.len(), dims.file_bytes(12));
        let got = read_entry_from(&mut std::io::Cursor::new(buf.as_slice()), tag, 12, &dims).unwrap();
        assert_eq!(got.prefix_len, 12);
        assert_eq!(got.tokens, toks);
        assert_eq!(got.layers[0].kc, entry.layers[0].kc);
        assert_eq!(got.last_hidden, entry.last_hidden);
        assert_eq!(got.gdp_conv, entry.gdp_conv);
        // Wrong tag rejected.
        assert!(read_entry_from(&mut std::io::Cursor::new(buf.as_slice()), tag ^ 1, 12, &dims).is_err());
        // Wrong expected filename length rejected.
        assert!(read_entry_from(&mut std::io::Cursor::new(buf.as_slice()), tag, 11, &dims).is_err());
        // Flip one payload byte -> checksum mismatch.
        let mut bad = buf.clone();
        bad[HEADER_LEN + 5] ^= 0xff;
        assert!(read_entry_from(&mut std::io::Cursor::new(bad.as_slice()), tag, 12, &dims).is_err());
        // Bad magic rejected.
        let mut bad2 = buf.clone();
        bad2[0] = b'X';
        assert!(read_entry_from(&mut std::io::Cursor::new(bad2.as_slice()), tag, 12, &dims).is_err());
        // Trailing bytes rejected.
        let mut trailing = buf.clone();
        trailing.push(0);
        assert!(read_entry_from(&mut std::io::Cursor::new(trailing.as_slice()), tag, 12, &dims).is_err());
    }

    #[test]
    fn hidden_disabled_roundtrip() {
        let dims = PrefixDims::new(2, false, 16, 8);
        let toks: Vec<u32> = (0..8).collect();
        let entry = make_entry(8, &toks, &dims);
        assert!(entry.is_valid_for(&dims));
        assert!(entry.hidden_hist.is_empty());
        let tag = 0xfeed_face_cafe_beefu64;
        let mut buf = Vec::new();
        write_entry_to(&mut buf, tag, &entry, &dims).unwrap();
        assert_eq!(buf.len(), dims.file_bytes(8));
        let got = read_entry_from(&mut std::io::Cursor::new(buf.as_slice()), tag, 8, &dims).unwrap();
        assert_eq!(got.prefix_len, 8);
        assert!(got.hidden_hist.is_empty());
        assert_eq!(got.last_hidden, entry.last_hidden);
        assert_eq!(got.gdp_rec, entry.gdp_rec);
    }

    #[test]
    fn filename_roundtrip() {
        let entry = make_entry(5, &[1, 2, 3, 4, 5], &small_dims(1));
        let name = file_name_for(0xabc, &entry);
        let (tag, len, h1, h2) = parse_file_name(&name).unwrap();
        assert_eq!(tag, 0xabc);
        assert_eq!(len, 5);
        let (eh1, eh2) = hash_tokens(&entry.tokens);
        assert_eq!((h1, h2), (eh1, eh2));
        assert!(parse_file_name("junk.bin").is_none());
    }

    #[test]
    fn model_tag_includes_rank_and_world() {
        let dir = TempDir::new("tag");
        let r0 = model_tag(dir.path(), 0, 2, 100, 200, true);
        let r1 = model_tag(dir.path(), 1, 2, 100, 200, true);
        let w1 = model_tag(dir.path(), 0, 1, 100, 200, true);
        assert_ne!(r0, r1, "TP ranks must have distinct disk tags");
        assert_ne!(r0, w1, "TP world/topology must change the tag");
        assert_eq!(r0, model_tag(dir.path(), 0, 2, 100, 200, true));
    }

    #[test]
    fn tp2_disk_roundtrip_survives_restart_and_respects_disk_off() {
        let dims = small_dims(2);
        let head_dir = TempDir::new("tp2_head");
        let node_dir = TempDir::new("tp2_node");
        let head_tag = model_tag(head_dir.path(), 0, 2, 100, 200, true);
        let node_tag = model_tag(node_dir.path(), 1, 2, 100, 200, true);
        assert_ne!(head_tag, node_tag);
        let tokens: Vec<u32> = (10..22).collect();
        let entry = Arc::new(make_entry(12, &tokens, &dims));

        {
            let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 4), dims);
            let mut node = PrefixCache::new(disk_cfg(node_dir.path(), 4), dims);
            head.insert(entry.clone(), head_tag);
            node.insert(entry.clone(), node_tag);
            head.flush_disk();
            node.flush_disk();
            assert_eq!(disk_files(head_dir.path()), 1);
            assert_eq!(disk_files(node_dir.path()), 1);
            // Rank tags isolate files: head's cache never sees node's file.
            assert!(head.lookup_longest(&tokens, node_tag).is_none());
        }

        // Simulated restart: fresh caches (memory empty) still restore from
        // each rank's own disk and agree through the handshake.
        let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 4), dims);
        let mut node = PrefixCache::new(disk_cfg(node_dir.path(), 4), dims);
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        assert_eq!(accepted, 12);
        assert!(!forgot);
        assert_eq!(head.memory_entries(), 1);
        assert_eq!(node.memory_entries(), 1);
        // Both ranks resolved the same content.
        let h = head.lookup_longest(&tokens, head_tag).unwrap();
        let n = node.touch_announced(&tokens, node_tag, 12).unwrap().unwrap();
        assert_eq!(h.tokens, n.tokens);
        assert_eq!(h.layers[0].kc, n.layers[0].kc);
        assert_eq!(h.last_hidden, n.last_hidden);

        // MISTRAL5_PREFIX_DISK=0 semantics: memory-only caches ignore files.
        let mut head_mem = PrefixCache::new(CacheConfig::memory_only(4, 1 << 20, 4), dims);
        let mut node_mem = PrefixCache::new(CacheConfig::memory_only(4, 1 << 20, 4), dims);
        assert!(head_mem.lookup_longest(&tokens, head_tag).is_none());
        assert!(node_mem.resolve_announced(&tokens, node_tag, 12).is_none());
        assert!(node_mem.touch_announced(&tokens, node_tag, 12).is_err());
    }

    #[test]
    fn tp2_desync_node_missing_disk_entry_falls_back_not_hangs() {
        let dims = small_dims(1);
        let head_dir = TempDir::new("desync_head");
        let node_dir = TempDir::new("desync_node");
        let head_tag = 0x1001u64;
        let node_tag = 0x1002u64;
        let tokens: Vec<u32> = (0..16).collect();
        let entry = Arc::new(make_entry(16, &tokens, &dims));

        // Head has the entry on disk; node's disk directory is empty (e.g.
        // stale/missing dir, or node evicted by its own mtime/budget LRU).
        {
            let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 4), dims);
            head.insert(entry.clone(), head_tag);
        }
        assert_eq!(disk_files(head_dir.path()), 1);
        assert_eq!(disk_files(node_dir.path()), 0);

        let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 4), dims);
        let mut node = PrefixCache::new(disk_cfg(node_dir.path(), 4), dims);
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        // Node rejects; head discards memory+disk candidate and both ranks
        // proceed with prefix_len=0 (full prefill) instead of erroring.
        assert_eq!(accepted, 0);
        assert!(forgot);
        assert_eq!(head.memory_entries(), 0);
        assert_eq!(node.memory_entries(), 0);
        assert_eq!(disk_files(head_dir.path()), 0, "rejected candidate removed from head disk");
        // A subsequent request no longer proposes the stale candidate.
        assert!(head.lookup_longest(&tokens, head_tag).is_none());

        // Reverse direction: node has a disk entry the head does not. Head
        // announces 0 and never probes; node's local reward cannot desync.
        let head2_dir = TempDir::new("rev_head");
        let node2_dir = TempDir::new("rev_node");
        {
            let mut node = PrefixCache::new(disk_cfg(node2_dir.path(), 4), dims);
            node.insert(entry.clone(), node_tag);
        }
        let mut head = PrefixCache::new(disk_cfg(head2_dir.path(), 4), dims);
        let mut node = PrefixCache::new(disk_cfg(node2_dir.path(), 4), dims);
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        assert_eq!(accepted, 0);
        assert!(!forgot);
        assert_eq!(head.memory_entries(), 0);
        assert_eq!(disk_files(head2_dir.path()), 0);

        // Corrupt node file is treated as a miss/removal (never restored).
        let head3_dir = TempDir::new("corrupt_head");
        let node3_dir = TempDir::new("corrupt_node");
        {
            let mut head = PrefixCache::new(disk_cfg(head3_dir.path(), 4), dims);
            let mut node = PrefixCache::new(disk_cfg(node3_dir.path(), 4), dims);
            head.insert(entry.clone(), head_tag);
            node.insert(entry.clone(), node_tag);
        }
        for ent in std::fs::read_dir(node3_dir.path()).unwrap().flatten() {
            let path = ent.path();
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[HEADER_LEN + 3] ^= 0xff;
            std::fs::write(&path, bytes).unwrap();
        }
        let mut head = PrefixCache::new(disk_cfg(head3_dir.path(), 4), dims);
        let mut node = PrefixCache::new(disk_cfg(node3_dir.path(), 4), dims);
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        assert_eq!(accepted, 0);
        assert!(forgot);
        assert_eq!(disk_files(node3_dir.path()), 0, "corrupt node entry removed");
        assert_eq!(disk_files(head3_dir.path()), 0);
    }

    #[test]
    fn tp2_rejected_longer_candidate_unblocks_shorter_shared_prefix() {
        let dims = small_dims(1);
        let head_dir = TempDir::new("short_head");
        let node_dir = TempDir::new("short_node");
        let head_tag = 0x2001u64;
        let node_tag = 0x2002u64;
        let tokens: Vec<u32> = (0..16).collect();
        let long = Arc::new(make_entry(16, &tokens, &dims));
        let short = Arc::new(make_entry(8, &tokens[..8], &dims));

        // Head has stale long + valid short; node only has short.
        {
            let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 8), dims);
            let mut node = PrefixCache::new(disk_cfg(node_dir.path(), 8), dims);
            head.insert(long.clone(), head_tag);
            head.insert(short.clone(), head_tag);
            node.insert(short.clone(), node_tag);
        }

        let mut head = PrefixCache::new(disk_cfg(head_dir.path(), 8), dims);
        let mut node = PrefixCache::new(disk_cfg(node_dir.path(), 8), dims);
        // First request proposes len=16; node rejects and head forgets it.
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        assert_eq!(accepted, 0);
        assert!(forgot);
        // Second request proposes the shared shorter len=8 and succeeds.
        let (accepted, forgot) = tp_handshake(&mut head, &mut node, &tokens, head_tag, node_tag);
        assert_eq!(accepted, 8);
        assert!(!forgot);
        assert_eq!(head.memory_entries(), 1);
        assert_eq!(node.memory_entries(), 1);
    }

    #[test]
    fn tp2_disagreeing_ack_is_protocol_error() {
        // A node may only echo the announced length or reply 0. Any other
        // value fails loudly before either rank restores or forwards.
        assert!(agree_on_announced(16, 8).is_err());
        assert!(agree_on_announced(16, 17).is_err());
        assert_eq!(agree_on_announced(16, 16).unwrap(), 16);
        assert_eq!(agree_on_announced(16, 0).unwrap(), 0);
    }
}
