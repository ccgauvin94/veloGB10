//! Mistral 5 Nano model runtime: weight/workspace layout, eager TP=1 forward (prefill chunks +
//! decode steps), KV/GDP state, and sampling helpers.
//!
//! Sequence-sized buffers (KV caches, `hidden_hist`) start at
//! `min(max_seq, MISTRAL5_INIT_SEQ or 2048)` tokens and grow geometrically on
//! demand up to `max_seq` via `ensure_seq_capacity`. A token-prefix cache
//! (`prefix_cache.rs`) snapshots the post-prefill sequence state in host
//! memory (and optionally on disk, on TP1 and both TP2 ranks) and restores the
//! longest matching prefix before forwarding only the suffix. An exact-length
//! prompt hit restores KV/GDP/hidden state and last-row hidden, recomputes only
//! lm_head on the head, and skips all prefill compute. Under TP2 the head
//! announces `prefix_len` in `Op::Forward`; when non-zero the node resolves
//! that exact length from its own memory/disk cache and replies
//! `Op::PrefixAck { prefix_len: announced | 0 }` before either rank restores
//! or forwards. The head restores/announces only the length the node accepted,
//! so a rank-local disk/LRU disagreement downgrades to a full prefill on both
//! ranks instead of hanging or diverging.

use super::config::*;
use super::tp::shard::TpGeom;
use super::gpu::{DevBuf, Gpu};
use super::vision::{self, ImageInput, ImageMeta};
use super::weights::*;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

#[path = "prefix_cache.rs"]
mod prefix_cache;

/// Debug/validation switch: force cuBLAS instead of the custom BF16 small-T GEMV
/// for selected call sites. Bit 0 = gate, bit 1 = GDP decay beta, bit 2 = all
/// `linear_bf16` sites. Default 0 (custom kernel everywhere). Read once per process.
fn prefill_tc_min() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("MISTRAL5_PREFILL_TC_MIN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

fn bf16_cublas_mask() -> u32 {
    use std::sync::OnceLock;
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| {
        std::env::var("MISTRAL5_BF16_CUBLAS_MASK")
            .ok()
            .and_then(|s| {
                let t = s.trim();
                u32::from_str_radix(t.trim_start_matches("0x"), 16).ok()
            })
            .unwrap_or(0)
    })
}

pub const MAX_CHUNK: usize = 4096;

/// Default initial sequence capacity when `MISTRAL5_INIT_SEQ` is unset.
/// Buffers grow on demand up to `max_seq` (see `ensure_seq_capacity`).
const DEFAULT_INIT_SEQ: usize = 2048;

fn initial_seq_capacity(max_seq: usize) -> usize {
    let cap = match std::env::var("MISTRAL5_INIT_SEQ")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        Some(v) if v > 0 => v,
        _ => DEFAULT_INIT_SEQ,
    };
    // max_seq is sanitized to >= 1 by the caller; keep at least one token slot.
    cap.min(max_seq.max(1)).max(1)
}

/// Checked byte size for a per-token-strided sequence buffer.
fn checked_seq_bytes(cap: usize, per_tok: usize, what: &str) -> Result<usize> {
    cap.checked_mul(per_tok).ok_or_else(|| {
        anyhow!("sequence buffer size overflow for {what}: {cap} tokens x {per_tok} bytes")
    })
}

/// Image placeholder tokens must never hit the text-only prefix cache:
/// restoring/saving hidden state keyed only by token ids could collide with a
/// different image occupying the same placeholder span. Media requests keep the
/// exact pre-vision text path for everything else.
fn has_image_tokens(tokens: &[u32]) -> bool {
    tokens
        .iter()
        .any(|&t| matches!(t, TOK_IMG | TOK_IMG_BREAK | TOK_IMG_END))
}

/// Grow a `DevBuf` to at least `new_bytes`, preserving its existing contents.
/// Old storage is freed only after the copy has been synchronized on the stream.
fn grow_buf(gpu: &Gpu, buf: &mut DevBuf, new_bytes: usize, name: &str) -> Result<()> {
    if buf.ptr != 0 && buf.bytes >= new_bytes {
        return Ok(());
    }
    let old_bytes = if buf.ptr != 0 { buf.bytes } else { 0 };
    let new = gpu.alloc_named(new_bytes, name)?;
    if old_bytes > 0 {
        let copy_bytes = old_bytes.min(new.bytes);
        gpu.d2d_copy(new.ptr, buf.ptr, copy_bytes)?;
        // Ensure the async copy has completed before dropping the old allocation.
        gpu.sync()?;
    }
    let old = std::mem::replace(buf, new);
    drop(old);
    Ok(())
}

fn grow_kv_layer(gpu: &Gpu, layer: &mut KvLayer, cap: usize, prefix: &str) -> Result<()> {
    let kc = checked_seq_bytes(cap, prefix_cache::KC_PER_TOK, "kv_kc")?;
    let vc = checked_seq_bytes(cap, prefix_cache::VC_PER_TOK, "kv_vc")?;
    let ks = checked_seq_bytes(cap, prefix_cache::KS_PER_TOK, "kv_ks")?;
    let vs = checked_seq_bytes(cap, prefix_cache::VS_PER_TOK, "kv_vs")?;
    let idx_k = checked_seq_bytes(cap, prefix_cache::IDX_K_PER_TOK, "kv_idx_k")?;
    let idx_ks = checked_seq_bytes(cap, prefix_cache::IDX_KS_PER_TOK, "kv_idx_ks")?;
    grow_buf(gpu, &mut layer.kc, kc, &format!("{prefix}_kc"))?;
    grow_buf(gpu, &mut layer.vc, vc, &format!("{prefix}_vc"))?;
    grow_buf(gpu, &mut layer.ks, ks, &format!("{prefix}_ks"))?;
    grow_buf(gpu, &mut layer.vs, vs, &format!("{prefix}_vs"))?;
    grow_buf(gpu, &mut layer.idx_k, idx_k, &format!("{prefix}_idxk"))?;
    grow_buf(gpu, &mut layer.idx_ks, idx_ks, &format!("{prefix}_idxks"))?;
    Ok(())
}

pub struct KvLayer {
    pub kc: DevBuf,    // [seq_cap][256] e4m3
    pub vc: DevBuf,    // [seq_cap][256] e4m3
    pub ks: DevBuf,    // [seq_cap][2] f32
    pub vs: DevBuf,    // [seq_cap][2] f32
    pub idx_k: DevBuf, // [seq_cap][128] e4m3
    pub idx_ks: DevBuf,// [seq_cap] f32
}

struct Ws {
    tokens: DevBuf,           // i32 [MAX_CHUNK]
    x_res: DevBuf,            // bf16 [MAX_CHUNK][3][3072]
    norm_a: DevBuf,           // bf16 [MAX_CHUNK][3072]
    norm_b: DevBuf,           // bf16 [MAX_CHUNK][3072]
    out_a: DevBuf,            // bf16 [MAX_CHUNK][3072]
    hidden: DevBuf,           // bf16 [MAX_CHUNK][3072]
    lin_f32: DevBuf,          // f32 [MAX_CHUNK * 18432]
    gdp_qkv_gate: DevBuf,     // bf16 [MAX_CHUNK][18432]
    gdp_decay_beta: DevBuf,   // f32 [MAX_CHUNK][96]
    gdp_g: DevBuf,            // f32 [MAX_CHUNK][24]
    gdp_beta: DevBuf,         // f32 [MAX_CHUNK][72]
    gdp_conv_out: DevBuf,     // bf16 [MAX_CHUNK][16896]
    gdp_core: DevBuf,         // bf16 [MAX_CHUNK][1536]
    gdp_normed: DevBuf,       // bf16 [MAX_CHUNK][1536]
    dsa_qkv: DevBuf,          // bf16 [MAX_CHUNK][4608]
    idx_kw: DevBuf,           // bf16 [MAX_CHUNK][132]
    idx_q_in: DevBuf,         // bf16 [MAX_CHUNK][3072]
    idx_q: DevBuf,            // bf16 [MAX_CHUNK][512]
    idx_q_fp8: DevBuf,        // u8 [MAX_CHUNK][512]
    idx_weff: DevBuf,         // f32 [MAX_CHUNK][4]
    dsa_attn_out: DevBuf,     // bf16 [MAX_CHUNK][4096]
    router_logits: DevBuf,    // f32 [MAX_CHUNK][512]
    h_lat: DevBuf,            // bf16 [MAX_CHUNK][768]
    moe_act: DevBuf,          // bf16 [MAX_CHUNK*10][4096]
    moe_ytmp: DevBuf,         // f32 [MAX_CHUNK*10][768]
    moe_idx: DevBuf,          // i32 [MAX_CHUNK*10]
    moe_wts: DevBuf,          // f32 [MAX_CHUNK*10]
    y_lat: DevBuf,            // bf16 [MAX_CHUNK][768]
    y_lat_norm: DevBuf,       // bf16 [MAX_CHUNK][768]
    ffn_h: DevBuf,            // bf16 [MAX_CHUNK][12288]
    selected: DevBuf,         // i32 [MAX_CHUNK][2048]
    counts: DevBuf,           // i32 [MAX_CHUNK]
    logits: DevBuf,           // f32 [VOCAB]
    mtp_in: DevBuf,           // bf16 [MAX_CHUNK][2*HIDDEN]
    mtp_res: DevBuf,          // bf16 [MAX_CHUNK][HIDDEN]
    logits_all: DevBuf,       // f32 [4][VOCAB]
    argmax_ids: DevBuf,       // i32 [16]
    moe_active_e: DevBuf,     // i32 [512]
    moe_active_start: DevBuf, // i32 [512]
    moe_active_cnt: DevBuf,   // i32 [512]
    moe_flat_pairs: DevBuf,   // i32 [MAX_CHUNK*10]
    draft_probs: DevBuf,      // f32 [4][VOCAB] MTP draft proposal distributions
    moe_q: DevBuf,            // u8 activation quant codes for MoE TC prefill
    moe_qs: DevBuf,           // u8 activation quant scales (block-32 ue8m0)
    moe_hq: DevBuf,           // u8 latent quant codes [MAX_CHUNK][768]
    moe_hs: DevBuf,           // u8 latent quant scales [MAX_CHUNK][24]
    moe_tile_e: DevBuf,       // i32 expert id per TC route tile
    moe_tile_start: DevBuf,   // i32 first flat_pairs index per TC tile
    moe_tile_cnt: DevBuf,     // i32 route count per TC tile (1..64)
    vision_pos: DevBuf,       // i32 [MAX_CHUNK] chunk-local image token positions
}

/// Chunk-local image embedding splice: `positions[i]` is a position inside the
/// chunk whose `[IMG]` embedding is `embeds_ptr + i * HIDDEN * 2`.
struct VisionChunk {
    embeds_ptr: u64,
    positions: Vec<i32>,
}

/// Where the MTP step reads its trunk hidden state from. Resolved to a device
/// pointer only after `ensure_seq_capacity` so growth can never leave a stale
/// `hidden_hist` pointer.
enum MtpHiddenRef {
    Hist(usize),
    WsHidden,
}

pub struct Mistral5Model {
    pub cfg: Mistral5Config,
    pub gpu: Gpu,
    pub geom: TpGeom,
    pub tp: Option<super::tp::TpRank>,
    pub weights: Weights,
    /// Pixtral vision tower: present on TP1 and on the TP2 head (rank 0) only.
    vision: Option<super::vision::tower::VisionTower>,
    /// BF16 projected image embeddings for the current media prompt:
    /// contiguous `[total_image_tokens, HIDDEN]`. Under TP2 the head fills it and
    /// the node receives the identical contents via a lockstep BF16 all-reduce.
    vision_embeds: DevBuf,
    pub max_seq: usize,
    pub cur_pos: usize,
    pub tok: std::sync::Arc<super::tok::TekkenTokenizer>,
    /// Current logical capacity (tokens) of all sequence-sized buffers.
    seq_cap: usize,
    kv: Vec<KvLayer>,
    mtp_kv: Option<KvLayer>,
    hidden_hist: DevBuf, // bf16 [seq_cap][HIDDEN]
    /// Last processed token's final hidden row (bf16 [HIDDEN]). Captured in
    /// prefix snapshots so an exact-length hit can run lm_head without
    /// re-running the prompt even when `hidden_hist` is disabled (MTP off).
    last_hidden: DevBuf,
    gdp_rec: DevBuf,  // f32 [32][24][64][128]
    gdp_conv: DevBuf, // bf16 [32][3][16896]
    gdp_rec_ckpt: Option<DevBuf>,  // f32 [32][4][196608]
    gdp_conv_ckpt: Option<DevBuf>, // bf16 [32][4][3*16896]
    ws: Ws,
    prefix_cache: prefix_cache::PrefixCache,
    prefix_tag: u64,
    /// Serving path may defer the post-prefill prefix snapshot until after
    /// the first token has been emitted, keeping the capture off TTFT.
    defer_snapshot: bool,
    pending_snapshot_len: Option<usize>,
    /// Reusable pre-touched host staging buffer for prefix-snapshot capture.
    snapshot_stage: Vec<u8>,
    /// Smoothed measured prefill ms/token, used only for hit/saved-ms logging.
    prefill_ms_per_tok: f64,
}

impl Mistral5Model {
    pub fn load(dir: &Path, max_seq: usize, geom: TpGeom) -> Result<Self> {
        let cfg = Mistral5Config::from_dir(dir)?;
        let tok = std::sync::Arc::new(super::tok::TekkenTokenizer::load(dir)?);
        let gpu = Gpu::new().context("init CUDA/GPU module")?;
        eprintln!("[mistral5] loading weights from {} ({}) ...", dir.display(), geom.describe());
        let t0 = std::time::Instant::now();
        let mut weights = load_weights(dir, &gpu, &cfg, &geom)?;
        let vision = weights.vision.take().map(super::vision::tower::VisionTower::new);
        eprintln!("[mistral5] weights loaded in {:.1}s", t0.elapsed().as_secs_f64());
        let max_seq = max_seq.min(cfg.max_positions.max(1)).max(1);
        let seq_cap = initial_seq_capacity(max_seq);

        let mut kv = Vec::with_capacity(8);
        // count dsa layers from spec (8)
        let dsa_count = BLOCK_SPECS.iter().filter(|s| s.is_dsa).count();
        ensure!(dsa_count == 8, "expected 8 DSA layers, spec has {dsa_count}");
        let kc_bytes = checked_seq_bytes(seq_cap, prefix_cache::KC_PER_TOK, "kv_kc")?;
        let vc_bytes = checked_seq_bytes(seq_cap, prefix_cache::VC_PER_TOK, "kv_vc")?;
        let ks_bytes = checked_seq_bytes(seq_cap, prefix_cache::KS_PER_TOK, "kv_ks")?;
        let vs_bytes = checked_seq_bytes(seq_cap, prefix_cache::VS_PER_TOK, "kv_vs")?;
        let idx_k_bytes = checked_seq_bytes(seq_cap, prefix_cache::IDX_K_PER_TOK, "kv_idx_k")?;
        let idx_ks_bytes = checked_seq_bytes(seq_cap, prefix_cache::IDX_KS_PER_TOK, "kv_idx_ks")?;
        for _ in 0..dsa_count {
            kv.push(KvLayer {
                kc: gpu.alloc_named(kc_bytes, "kv_kc")?,
                vc: gpu.alloc_named(vc_bytes, "kv_vc")?,
                ks: gpu.alloc_named(ks_bytes, "kv_ks")?,
                vs: gpu.alloc_named(vs_bytes, "kv_vs")?,
                idx_k: gpu.alloc_named(idx_k_bytes, "kv_idxk")?,
                idx_ks: gpu.alloc_named(idx_ks_bytes, "kv_idxks")?,
            });
        }
        let mtp_on = weights.mtp.is_some();
        let mtp_kv = if mtp_on {
            Some(KvLayer {
                kc: gpu.alloc_named(kc_bytes, "mtp_kc")?,
                vc: gpu.alloc_named(vc_bytes, "mtp_vc")?,
                ks: gpu.alloc_named(ks_bytes, "mtp_ks")?,
                vs: gpu.alloc_named(vs_bytes, "mtp_vs")?,
                idx_k: gpu.alloc_named(idx_k_bytes, "mtp_idxk")?,
                idx_ks: gpu.alloc_named(idx_ks_bytes, "mtp_idxks")?,
            })
        } else {
            None
        };
        let hidden_hist = if mtp_on {
            gpu.alloc_named(
                checked_seq_bytes(seq_cap, HIDDEN * 2, "hidden_hist")?,
                "hidden_hist",
            )?
        } else {
            DevBuf::empty()
        };
        let last_hidden = gpu.alloc_named(HIDDEN * 2, "last_hidden")?;
        let rec_state_bytes = geom.gdp_state_floats() * 4;
        let conv_state_bytes = geom.gdp_conv_elems() * 2;
        // GDP verify/rollback checkpoints are needed by any TP node (the node
        // must be able to roll back GDP state on Commit) and by MTP speculative
        // decode on TP1. Allocate them whenever either path can request ckpt.
        let want_gdp_ckpt = geom.is_tp() || mtp_on;
        let gdp_rec_ckpt = if want_gdp_ckpt {
            Some(gpu.alloc_named(GDP_LAYERS * 4 * rec_state_bytes, "gdp_rec_ckpt")?)
        } else {
            None
        };
        let gdp_conv_ckpt = if want_gdp_ckpt {
            Some(gpu.alloc_named(GDP_LAYERS * 4 * conv_state_bytes, "gdp_conv_ckpt")?)
        } else {
            None
        };
        let gdp_rec = gpu.alloc_zeroed(GDP_LAYERS * rec_state_bytes, "gdp_rec")?;
        let gdp_conv = gpu.alloc_zeroed(GDP_LAYERS * conv_state_bytes, "gdp_conv")?;

        let mt = MAX_CHUNK;
        let expert_inter = geom.expert_inter();
        let tc_tile_cap = (MAX_CHUNK * TOP_K).div_ceil(64) + EXPERTS + 2;
        let ws = Ws {
            tokens: gpu.alloc_named(mt * 4, "tokens")?,
            x_res: gpu.alloc_named(mt * STREAM_HIDDEN * 2, "x_res")?,
            norm_a: gpu.alloc_named(mt * HIDDEN * 2, "norm_a")?,
            norm_b: gpu.alloc_named(mt * HIDDEN * 2, "norm_b")?,
            out_a: gpu.alloc_named(mt * HIDDEN * 2, "out_a")?,
            hidden: gpu.alloc_named(mt * HIDDEN * 2, "hidden")?,
            lin_f32: gpu.alloc_named(mt * 18432 * 4, "lin_f32")?,
            gdp_qkv_gate: gpu.alloc_named(mt * GDP_QKV_GATE_ROWS * 2, "gdp_qkv_gate")?,
            gdp_decay_beta: gpu.alloc_named(mt * 96 * 4, "gdp_decay_beta")?,
            gdp_g: gpu.alloc_named(mt * 24 * 4, "gdp_g")?,
            gdp_beta: gpu.alloc_named(mt * 72 * 4, "gdp_beta")?,
            gdp_conv_out: gpu.alloc_named(mt * 16896 * 2, "gdp_conv_out")?,
            gdp_core: gpu.alloc_named(mt * 1536 * 2, "gdp_core")?,
            gdp_normed: gpu.alloc_named(mt * 1536 * 2, "gdp_normed")?,
            dsa_qkv: gpu.alloc_named(mt * 4608 * 2, "dsa_qkv")?,
            idx_kw: gpu.alloc_named(mt * 132 * 2, "idx_kw")?,
            idx_q_in: gpu.alloc_named(mt * HIDDEN * 2, "idx_q_in")?,
            idx_q: gpu.alloc_named(mt * 512 * 2, "idx_q")?,
            idx_q_fp8: gpu.alloc_named(mt * 512, "idx_q_fp8")?,
            idx_weff: gpu.alloc_named(mt * 4 * 4, "idx_weff")?,
            dsa_attn_out: gpu.alloc_named(mt * 4096 * 2, "dsa_attn_out")?,
            router_logits: gpu.alloc_named(mt * 512 * 4, "router_logits")?,
            h_lat: gpu.alloc_named(mt * 768 * 2, "h_lat")?,
            moe_act: gpu.alloc_named(mt * 10 * 4096 * 2, "moe_act")?,
            moe_ytmp: gpu.alloc_named(mt * 10 * 768 * 4, "moe_ytmp")?,
            moe_idx: gpu.alloc_named(mt * 10 * 4, "moe_idx")?,
            moe_wts: gpu.alloc_named(mt * 10 * 4, "moe_wts")?,
            y_lat: gpu.alloc_named(mt * 768 * 2, "y_lat")?,
            y_lat_norm: gpu.alloc_named(mt * 768 * 2, "y_lat_norm")?,
            ffn_h: gpu.alloc_named(mt * DENSE_FFN_INTER * 2, "ffn_h")?,
            selected: gpu.alloc_named(mt * 2048 * 4, "selected")?,
            counts: gpu.alloc_named(mt * 4, "counts")?,
            logits: gpu.alloc_named(VOCAB * 4, "logits")?,
            mtp_in: gpu.alloc_named(mt * 2 * HIDDEN * 2, "mtp_in")?,
            mtp_res: gpu.alloc_named(mt * HIDDEN * 2, "mtp_res")?,
            logits_all: gpu.alloc_named(4 * VOCAB * 4, "logits_all")?,
            argmax_ids: gpu.alloc_named(16 * 4, "argmax_ids")?,
            moe_active_e: gpu.alloc_named(EXPERTS * 4, "moe_active_e")?,
            moe_active_start: gpu.alloc_named(EXPERTS * 4, "moe_active_start")?,
            moe_active_cnt: gpu.alloc_named(EXPERTS * 4, "moe_active_cnt")?,
            moe_flat_pairs: gpu.alloc_named(MAX_CHUNK * TOP_K * 4, "moe_flat_pairs")?,
            draft_probs: gpu.alloc_named(4 * VOCAB * 4, "draft_probs")?,
            moe_q: gpu.alloc_named(MAX_CHUNK * TOP_K * expert_inter, "moe_q")?,
            moe_qs: gpu.alloc_named(MAX_CHUNK * TOP_K * (expert_inter / 32), "moe_qs")?,
            moe_hq: gpu.alloc_named(MAX_CHUNK * 768, "moe_hq")?,
            moe_hs: gpu.alloc_named(MAX_CHUNK * 24, "moe_hs")?,
            moe_tile_e: gpu.alloc_named(tc_tile_cap * 4, "moe_tile_e")?,
            moe_tile_start: gpu.alloc_named(tc_tile_cap * 4, "moe_tile_start")?,
            moe_tile_cnt: gpu.alloc_named(tc_tile_cap * 4, "moe_tile_cnt")?,
            vision_pos: gpu.alloc_named(MAX_CHUNK * 4, "vision_pos")?,
        };
        let gdp_rec_bytes = GDP_LAYERS * geom.gdp_state_floats() * 4;
        let gdp_conv_bytes = GDP_LAYERS * geom.gdp_conv_elems() * 2;
        let prefix_cfg = prefix_cache::CacheConfig::from_env(geom.is_tp());
        let prefix_dims = prefix_cache::PrefixDims::new(dsa_count, mtp_on, gdp_rec_bytes, gdp_conv_bytes);
        let prefix_cache = prefix_cache::PrefixCache::new(prefix_cfg, prefix_dims);
        let prefix_tag = prefix_cache::model_tag(
            &std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()),
            geom.rank,
            geom.world,
            geom.gdp_state_floats(),
            geom.gdp_conv_elems(),
            mtp_on,
        );
        Ok(Self {
            cfg,
            gpu,
            geom,
            tp: None,
            weights,
            vision,
            vision_embeds: DevBuf::empty(),
            max_seq,
            cur_pos: 0,
            tok,
            seq_cap,
            kv,
            mtp_kv,
            hidden_hist,
            last_hidden,
            gdp_rec,
            gdp_conv,
            gdp_rec_ckpt,
            gdp_conv_ckpt,
            ws,
            prefix_cache,
            prefix_tag,
            defer_snapshot: false,
            pending_snapshot_len: None,
            snapshot_stage: Vec::new(),
            prefill_ms_per_tok: 0.0,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        // Local reset first so we never tell the node to reset after a local
        // GPU failure; on TP the node resets only when it receives Op::Reset.
        // Prefix-cache entries are sequence-independent snapshots keyed by
        // tokens/tag and intentionally persist across requests; GDP state and
        // cur_pos are always zeroed here even after an exact-hit restore.
        self.gpu.memset_zero(&self.gdp_rec)?;
        self.gpu.memset_zero(&self.gdp_conv)?;
        self.cur_pos = 0;
        self.pending_snapshot_len = None;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::Reset)?;
            }
        }
        Ok(())
    }

    /// Defer (or restore) the post-prefill prefix snapshot in the serving path.
    pub fn set_defer_snapshot(&mut self, defer: bool) {
        self.defer_snapshot = defer;
    }

    /// Run a snapshot deferred by `set_defer_snapshot(true)` once the caller
    /// has already emitted the first token. Safe no-op when nothing is pending.
    pub fn finish_deferred_snapshot(&mut self, tokens: &[u32]) -> Result<()> {
        let Some(plen) = self.pending_snapshot_len.take() else {
            return Ok(());
        };
        if plen != tokens.len() || self.cur_pos != tokens.len() {
            return Ok(());
        }
        if has_image_tokens(tokens) {
            return Ok(());
        }
        self.maybe_snapshot_prefix(tokens, plen);
        Ok(())
    }

    /// Ensure all sequence-sized buffers hold at least `need` tokens.
    /// Grows geometrically up to `max_seq`, copying existing device data.
    /// Growth is purely local and deterministic given `need`; TP ranks call
    /// forward with the same token/position schedule so both allocate alike.
    fn ensure_seq_capacity(&mut self, need: usize) -> Result<()> {
        ensure!(
            need <= self.max_seq,
            "sequence length {need} exceeds max_seq {}",
            self.max_seq
        );
        if need <= self.seq_cap {
            return Ok(());
        }
        let mut new_cap = self.seq_cap.max(1);
        while new_cap < need {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(self.max_seq).max(need);
        if new_cap <= self.seq_cap {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let gpu = &self.gpu;
        for layer in self.kv.iter_mut() {
            grow_kv_layer(gpu, layer, new_cap, "kv")?;
        }
        if let Some(mtp) = self.mtp_kv.as_mut() {
            grow_kv_layer(gpu, mtp, new_cap, "mtp")?;
        }
        if !self.hidden_hist.is_empty() {
            let hidden_bytes = checked_seq_bytes(new_cap, HIDDEN * 2, "hidden_hist")?;
            grow_buf(gpu, &mut self.hidden_hist, hidden_bytes, "hidden_hist")?;
        }
        if self.prefix_cache.log_enabled() {
            eprintln!(
                "[mistral5] grew seq buffers {} -> {} tokens in {:.1}ms",
                self.seq_cap,
                new_cap,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        self.seq_cap = new_cap;
        Ok(())
    }

    /// Current logical capacity of sequence-sized buffers (tokens).
    pub fn seq_capacity(&self) -> usize {
        self.seq_cap
    }

    /// Capture all sequence-dependent state after `prefix_len` tokens.
    /// Caller must ensure GPU work is synchronized and `prefix_len <= seq_cap`.
    /// All device buffers are copied asynchronously into one pre-touched
    /// staging buffer (one sync), then split into owned Vectors with CPU
    /// memcpy; this avoids ~100 ms of page-fault overhead from issuing dozens
    /// of synchronous D2H copies into freshly allocated host memory.
    fn capture_prefix_entry(&mut self, tokens: &[u32], prefix_len: usize) -> Result<prefix_cache::PrefixEntry> {
        ensure!(
            prefix_len > 0 && prefix_len <= tokens.len() && prefix_len <= self.seq_cap,
            "capture prefix len {prefix_len} outside capacity {} / tokens {}",
            self.seq_cap,
            tokens.len()
        );
        let rec_bytes = GDP_LAYERS * self.geom.gdp_state_floats() * 4;
        let conv_bytes = GDP_LAYERS * self.geom.gdp_conv_elems() * 2;
        let layer_lens = [
            checked_seq_bytes(prefix_len, prefix_cache::KC_PER_TOK, "kc")?,
            checked_seq_bytes(prefix_len, prefix_cache::VC_PER_TOK, "vc")?,
            checked_seq_bytes(prefix_len, prefix_cache::KS_PER_TOK, "ks")?,
            checked_seq_bytes(prefix_len, prefix_cache::VS_PER_TOK, "vs")?,
            checked_seq_bytes(prefix_len, prefix_cache::IDX_K_PER_TOK, "idx_k")?,
            checked_seq_bytes(prefix_len, prefix_cache::IDX_KS_PER_TOK, "idx_ks")?,
        ];
        let layer_bytes: usize = layer_lens.iter().sum();
        let hidden_bytes = if self.mtp_kv.is_some() {
            ensure!(!self.hidden_hist.is_empty(), "hidden_hist missing with MTP enabled");
            checked_seq_bytes(prefix_len, HIDDEN * 2, "hidden_hist")?
        } else {
            0
        };
        let last_bytes = HIDDEN * 2;
        let total = self.kv.len()
            .checked_mul(layer_bytes)
            .and_then(|x| x.checked_add(hidden_bytes))
            .and_then(|x| x.checked_add(last_bytes))
            .and_then(|x| x.checked_add(rec_bytes))
            .and_then(|x| x.checked_add(conv_bytes))
            .ok_or_else(|| anyhow!("prefix snapshot staging size overflow"))?;
        if self.snapshot_stage.len() < total {
            self.snapshot_stage.resize(total, 0);
        }
        // Queue every device->host copy into disjoint staging slices.
        let mut specs: Vec<(u64, usize, usize)> = Vec::with_capacity(self.kv.len() * 6 + 4);
        let mut off = 0usize;
        for layer in &self.kv {
            specs.push((layer.kc.ptr, off, layer_lens[0])); off += layer_lens[0];
            specs.push((layer.vc.ptr, off, layer_lens[1])); off += layer_lens[1];
            specs.push((layer.ks.ptr, off, layer_lens[2])); off += layer_lens[2];
            specs.push((layer.vs.ptr, off, layer_lens[3])); off += layer_lens[3];
            specs.push((layer.idx_k.ptr, off, layer_lens[4])); off += layer_lens[4];
            specs.push((layer.idx_ks.ptr, off, layer_lens[5])); off += layer_lens[5];
        }
        if hidden_bytes > 0 {
            specs.push((self.hidden_hist.ptr, off, hidden_bytes)); off += hidden_bytes;
        }
        specs.push((self.last_hidden.ptr, off, last_bytes)); off += last_bytes;
        specs.push((self.gdp_rec.ptr, off, rec_bytes)); off += rec_bytes;
        specs.push((self.gdp_conv.ptr, off, conv_bytes)); off += conv_bytes;
        ensure!(off == total, "prefix snapshot layout mismatch {off} != {total}");
        for (ptr, off, len) in &specs {
            self.gpu.dtoh_async_at(*ptr, &mut self.snapshot_stage[*off..*off + *len])?;
        }
        self.gpu.sync()?;
        let stage = &self.snapshot_stage;
        let mut pos = 0usize;
        let take = |pos: &mut usize, len: usize| -> Vec<u8> {
            let v = stage[*pos..*pos + len].to_vec();
            *pos += len;
            v
        };
        let mut layers = Vec::with_capacity(self.kv.len());
        for _ in 0..self.kv.len() {
            let kc = take(&mut pos, layer_lens[0]);
            let vc = take(&mut pos, layer_lens[1]);
            let ks = take(&mut pos, layer_lens[2]);
            let vs = take(&mut pos, layer_lens[3]);
            let idx_k = take(&mut pos, layer_lens[4]);
            let idx_ks = take(&mut pos, layer_lens[5]);
            layers.push(prefix_cache::LayerData { kc, vc, ks, vs, idx_k, idx_ks });
        }
        let hidden_hist = take(&mut pos, hidden_bytes);
        let last_hidden = take(&mut pos, last_bytes);
        let gdp_rec = take(&mut pos, rec_bytes);
        let gdp_conv = take(&mut pos, conv_bytes);
        ensure!(pos == total, "prefix snapshot staging split mismatch {pos} != {total}");
        let src_tokens = tokens
            .get(..prefix_len)
            .ok_or_else(|| anyhow!("prefix_len {prefix_len} exceeds token slice {}", tokens.len()))?;
        let mut toks = Vec::new();
        toks.try_reserve_exact(prefix_len)
            .map_err(|e| anyhow!("prefix snapshot token alloc failed: {e}"))?;
        toks.extend_from_slice(src_tokens);
        Ok(prefix_cache::PrefixEntry {
            prefix_len,
            tokens: toks,
            layers,
            hidden_hist,
            last_hidden,
            gdp_rec,
            gdp_conv,
        })
    }

    fn try_restore_prefix(&mut self, entry: &prefix_cache::PrefixEntry) -> Result<bool> {
        let n = entry.prefix_len;
        let rec_bytes = GDP_LAYERS * self.geom.gdp_state_floats() * 4;
        let conv_bytes = GDP_LAYERS * self.geom.gdp_conv_elems() * 2;
        let has_hidden = self.mtp_kv.is_some();
        let dims = prefix_cache::PrefixDims::new(self.kv.len(), has_hidden, rec_bytes, conv_bytes);
        if !entry.is_valid_for(&dims) || n > self.max_seq {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] snapshot shape mismatch len={} (max_seq={}, seq_cap={}); falling back",
                    n, self.max_seq, self.seq_cap
                );
            }
            return Ok(false);
        }
        // Ensure all sequence buffers can hold the restored prefix before any copy.
        self.ensure_seq_capacity(n)?;
        if n > self.seq_cap {
            return Ok(false);
        }
        for (i, layer) in self.kv.iter().enumerate() {
            let s = entry
                .layers
                .get(i)
                .ok_or_else(|| anyhow!("restored snapshot missing layer {i}"))?;
            self.gpu.htod(layer.kc.ptr, &s.kc)?;
            self.gpu.htod(layer.vc.ptr, &s.vc)?;
            self.gpu.htod(layer.ks.ptr, &s.ks)?;
            self.gpu.htod(layer.vs.ptr, &s.vs)?;
            self.gpu.htod(layer.idx_k.ptr, &s.idx_k)?;
            self.gpu.htod(layer.idx_ks.ptr, &s.idx_ks)?;
        }
        if has_hidden {
            self.gpu.htod(self.hidden_hist.ptr, &entry.hidden_hist)?;
        }
        // Restore the prefix's final hidden row into its dedicated buffer and
        // into ws.hidden row 0 (exact-hit lm_head input; suffix forward
        // overwrites ws.hidden when it runs).
        self.gpu.htod(self.last_hidden.ptr, &entry.last_hidden)?;
        self.gpu.htod(self.ws.hidden.ptr, &entry.last_hidden)?;
        self.gpu.htod(self.gdp_rec.ptr, &entry.gdp_rec)?;
        self.gpu.htod(self.gdp_conv.ptr, &entry.gdp_conv)?;
        self.cur_pos = n;
        // Complete the H2D restores before returning (also makes restore_ms
        // and subsequent default-stream ops such as reset safe).
        self.gpu.sync()?;
        Ok(true)
    }

    /// Best-effort snapshot: any capture/write error is logged (when enabled)
    /// and never fails generation or mutates model state.
    fn maybe_snapshot_prefix(&mut self, tokens: &[u32], prefix_len: usize) {
        if let Err(e) = self.try_maybe_snapshot_prefix(tokens, prefix_len) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] snapshot len={} failed (ignored): {e:#}",
                    prefix_len
                );
            }
        }
    }

    fn try_maybe_snapshot_prefix(&mut self, tokens: &[u32], prefix_len: usize) -> Result<()> {
        // TP2 ranks snapshot in lockstep too (both persist to their own
        // rank-tagged disk store when disk is enabled). They always run the
        // same forward schedule because the head only restores a prefix the
        // node acknowledged via Op::PrefixAck, so both capture/write alike.
        if !self.prefix_cache.enabled() {
            return Ok(());
        }
        if prefix_len == 0
            || prefix_len > tokens.len()
            || prefix_len < self.prefix_cache.min_tokens()
            || prefix_len > self.max_seq
            || prefix_len > self.seq_cap
        {
            return Ok(());
        }
        let prefix_tokens = &tokens[..prefix_len];
        if has_image_tokens(prefix_tokens) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] skip snapshot len={} (contains image tokens)",
                    prefix_len
                );
            }
            return Ok(());
        }
        let bytes = match self.prefix_cache.dims().checked_entry_bytes(prefix_len) {
            Some(b) => b,
            None => {
                if self.prefix_cache.log_enabled() {
                    eprintln!(
                        "[mistral5-prefix] skip snapshot len={} (byte size overflow)",
                        prefix_len
                    );
                }
                return Ok(());
            }
        };
        if !self.prefix_cache.accepts_bytes(bytes) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] skip snapshot len={} bytes={} (over memory/disk limits)",
                    prefix_len, bytes
                );
            }
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        // Snapshot must observe completed forward state.
        self.gpu.sync()?;
        let t_sync = t0.elapsed();
        let t_cap = std::time::Instant::now();
        let entry = self.capture_prefix_entry(tokens, prefix_len)?;
        let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
        let dims = self.prefix_cache.dims();
        if !entry.is_valid_for(&dims) {
            bail!(
                "captured prefix snapshot len={} failed shape validation (bytes={})",
                entry.prefix_len,
                entry.byte_len()
            );
        }
        let bytes = entry.byte_len();
        let n_layers = entry.layers.len();
        let t_ins = std::time::Instant::now();
        self.prefix_cache.insert(Arc::new(entry), self.prefix_tag);
        let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
        if self.prefix_cache.log_enabled() {
            eprintln!(
                "[mistral5-prefix] captured len={} bytes={} layers={} in {:.1}ms (sync={:.1} cap={:.1} ins={:.1}; mem entries={} bytes={})",
                prefix_len,
                bytes,
                n_layers,
                t0.elapsed().as_secs_f64() * 1000.0,
                t_sync.as_secs_f64() * 1000.0,
                cap_ms,
                ins_ms,
                self.prefix_cache.memory_entries(),
                self.prefix_cache.memory_bytes()
            );
        }
        Ok(())
    }

    fn tp_check_abort(&self) -> Result<()> {
        if let Some(tp) = &self.tp {
            let code = tp.x.abort_code();
            if code != 0 {
                bail!(
                    "mistral5 TP transport aborted (rank {} of world {}, abort_code={code:#x})",
                    tp.rank(),
                    tp.world()
                );
            }
        }
        Ok(())
    }

    fn tp_allreduce_bf16(&self, ptr: u64, n: usize) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.all_reduce_bf16(self.gpu.stream, ptr, n)?;
            self.tp_check_abort()?;
        }
        Ok(())
    }

    fn tp_allreduce_y_lat(&self, t: usize) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.all_reduce_bf16(self.gpu.stream, self.ws.y_lat.ptr, t * EXPERT_LATENT)?;
            self.tp_check_abort()?;
        }
        Ok(())
    }

    fn matmul_f32(&self, w: &MatW, x: u64, t: usize, out_f32: u64) -> Result<()> {
        if t <= 8 {
            if let Some(q) = &w.nv4 {
                return self.gpu.nvfp4_gemv(
                    q.codes_ptr(),
                    q.scales_ptr(),
                    q.s2_ptr(),
                    x,
                    out_f32,
                    q.n,
                    q.k,
                    t,
                    q.n,
                    0,
                    0,
                    -1,
                );
            }
            if let Some(q) = &w.mx8 {
                return self.gpu.mxfp8_gemv(
                    q.codes_ptr(),
                    q.scales_ptr(),
                    x,
                    out_f32,
                    q.n,
                    q.k,
                    t,
                    q.n,
                    0,
                    0,
                    -1,
                );
            }
        }
        self.gpu.gemm_f32(w.ptr(), w.bf16.n, w.bf16.k, x, t, out_f32)
    }

    /// Trunk lm_head. Under TP2 the vocabulary rows are split across ranks: each rank
    /// computes its half with a strided MXFP8 GEMV into the full-logits buffer (other half
    /// zeroed), then an exact FP32 all-reduce combines both halves on both ranks.
    fn lm_head_forward(&self, x: u64, t: usize, out: u64, row_stride: usize) -> Result<()> {
        if !self.geom.is_tp() {
            return self.matmul_f32(&self.weights.lm_head, x, t, out);
        }
        if !crate::mistral5::weights::lm_shard_enabled() {
            if let Some(tp) = &self.tp {
                if !tp.is_head {
                    return Ok(());
                }
            }
            return self.matmul_f32(&self.weights.lm_head, x, t, out);
        }
        ensure!(self.geom.world == 2, "lm_head TP-only path assumes world 2");
        ensure!(t <= 8, "lm_head_forward t={t} > 8");
        let half = VOCAB / 2;
        let w = &self.weights.lm_head;
        ensure!(
            w.bf16.n == half && w.bf16.k == HIDDEN,
            "lm_head local shape {}x{} != expected {half}x{HIDDEN}",
            w.bf16.n,
            w.bf16.k
        );
        self.gpu.memset_zero_async(out, t * row_stride * 4)?;
        let off = self.geom.rank * half;
        if let Some(q) = &w.mx8 {
            self.gpu.mxfp8_gemv(
                q.codes_ptr(),
                q.scales_ptr(),
                x,
                out,
                q.n,
                q.k,
                t,
                row_stride,
                off,
                0,
                -1,
            )?;
        } else {
            bail!("lm_head_forward: lm_head has no MXFP8 copy");
        }
        if let Some(tp) = &self.tp {
            tp.all_reduce_f32(self.gpu.stream, out, t * row_stride)?;
            self.tp_check_abort()?;
        }
        Ok(())
    }

    fn linear(&self, w: &MatW, x: u64, t: usize, out: u64, mode: i32) -> Result<()> {
        if t > 8 && t >= prefill_tc_min() {
            if let Some(q) = &w.mx8 {
                if q.n % 128 == 0 && q.k % 128 == 0 {
                    self.gpu.act_quant_mxf8(
                        x,
                        self.ws.moe_q.ptr,
                        self.ws.moe_qs.ptr,
                        t,
                        q.k,
                    )?;
                    return self.gpu.mxf8_gemm_tc(
                        self.ws.moe_q.ptr,
                        self.ws.moe_qs.ptr,
                        q.codes_ptr(),
                        q.scales_ptr(),
                        out,
                        t,
                        q.n,
                        q.k,
                        q.n,
                        mode,
                    );
                }
            }
        }
        if t <= 8 {
            if let Some(q) = &w.nv4 {
                return self.gpu.nvfp4_gemv(
                    q.codes_ptr(),
                    q.scales_ptr(),
                    q.s2_ptr(),
                    x,
                    out,
                    q.n,
                    q.k,
                    t,
                    q.n,
                    0,
                    out,
                    mode,
                );
            }
            if let Some(q) = &w.mx8 {
                return self.gpu.mxfp8_gemv(
                    q.codes_ptr(),
                    q.scales_ptr(),
                    x,
                    out,
                    q.n,
                    q.k,
                    t,
                    q.n,
                    0,
                    out,
                    mode,
                );
            }
        }
        self.matmul_f32(w, x, t, self.ws.lin_f32.ptr)?;
        self.gpu.epilogue(self.ws.lin_f32.ptr, out, t * w.n(), mode)
    }

    fn linear_f32_bf16(&self, w: &MatBf16, x: u64, t: usize, out: u64) -> Result<()> {
        self.bf16_matmul_out_bit(w, x, t, out, 2)
    }

    fn bf16_matmul_out_bit(&self, w: &MatBf16, x: u64, t: usize, out: u64, bit: u32) -> Result<()> {
        let mask = bf16_cublas_mask();
        if t <= 8 && w.k % 8 == 0 && (mask & bit) == 0 {
            return self.gpu.bf16_gemv(w.ptr(), x, out, w.n, w.k, t, 0, -1);
        }
        if t > 8 && t >= prefill_tc_min() && w.k % 64 == 0 && (mask & bit) == 0 {
            return self.gpu.bf16_gemm_tc(x, w.ptr(), out, t, w.n, w.k, w.n, 3);
        }
        self.gpu.gemm_f32(w.ptr(), w.n, w.k, x, t, out)
    }

    fn bf16_matmul_out(&self, w: &MatBf16, x: u64, t: usize, out: u64) -> Result<()> {
        self.bf16_matmul_out_bit(w, x, t, out, 1)
    }

    fn linear_bf16(&self, w: &MatBf16, x: u64, t: usize, out: u64, mode: i32) -> Result<()> {
        let mask = bf16_cublas_mask();
        if t <= 8 && w.k % 8 == 0 && (mask & 4) == 0 {
            return self.gpu.bf16_gemv(w.ptr(), x, out, w.n, w.k, t, out, mode);
        }
        if t > 8 && t >= prefill_tc_min() && w.k % 64 == 0 && (mask & 4) == 0 {
            return self.gpu.bf16_gemm_tc(x, w.ptr(), out, t, w.n, w.k, w.n, mode);
        }
        self.gpu.gemm_f32(w.ptr(), w.n, w.k, x, t, self.ws.lin_f32.ptr)?;
        self.gpu.epilogue(self.ws.lin_f32.ptr, out, t * w.n, mode)
    }

    fn read_block_entry(&self, b: usize, t: usize) -> Result<()> {
        let blk = &self.weights.blocks[b];
        self.gpu.wr_read(
            self.ws.x_res.ptr,
            t,
            blk.attn_conn.read_logit.ptr(),
            blk.attn_norm.ptr(),
            self.ws.norm_a.ptr,
        )?;
        if let FfnW::Moe(m) = &blk.ffn {
            self.gpu.wr_read(
                self.ws.x_res.ptr,
                t,
                m.shortcut_read_logit.ptr(),
                m.shortcut_norm.ptr(),
                self.ws.norm_b.ptr,
            )?;
        }
        Ok(())
    }

    fn read_final(&self, t: usize) -> Result<()> {
        self.gpu.wr_read(
            self.ws.x_res.ptr,
            t,
            self.weights.readout_logit.ptr(),
            self.weights.final_norm.ptr(),
            self.ws.hidden.ptr,
        )
    }

    /// Norm consumers that follow a residual write: (read_logit, norm_w, out)
    /// for the next block's attention + optional MoE shortcut, or the final readout.
    fn next_norm_targets(&self, b: usize) -> (Option<(u64, u64, u64)>, Option<(u64, u64, u64)>) {
        let ws = &self.ws;
        if b + 1 < LAYERS {
            let nb = &self.weights.blocks[b + 1];
            let a = Some((
                nb.attn_conn.read_logit.ptr(),
                nb.attn_norm.ptr(),
                ws.norm_a.ptr,
            ));
            let bb = if let FfnW::Moe(m) = &nb.ffn {
                Some((
                    m.shortcut_read_logit.ptr(),
                    m.shortcut_norm.ptr(),
                    ws.norm_b.ptr,
                ))
            } else {
                None
            };
            (a, bb)
        } else {
            (
                Some((
                    self.weights.readout_logit.ptr(),
                    self.weights.final_norm.ptr(),
                    ws.hidden.ptr,
                )),
                None,
            )
        }
    }

    fn fused_write_norm(
        &self,
        write_logit: u64,
        retention_logit: u64,
        t: usize,
        a: Option<(u64, u64, u64)>,
        b: Option<(u64, u64, u64)>,
    ) -> Result<()> {
        let (ra, wa, oa) = a.unwrap_or((0, 0, 0));
        let (rb, wb, ob) = b.unwrap_or((0, 0, 0));
        self.gpu.wr_write_norm(
            self.ws.x_res.ptr,
            self.ws.out_a.ptr,
            0,
            t,
            write_logit,
            retention_logit,
            ra,
            wa,
            oa,
            rb,
            wb,
            ob,
        )
    }

    fn run_gdp(&self, gi: usize, w: &GdpW, pos0: usize, t: usize, ckpt: bool) -> Result<()> {
        let ws = &self.ws;
        let geom = &self.geom;
        let h_local = geom.gdp_h();
        let c_local = geom.gdp_c();
        let ld_local = geom.gdp_total_rows();
        self.linear(&w.wqkv_gate, ws.norm_a.ptr, t, ws.gdp_qkv_gate.ptr, 0)?;
        self.linear_f32_bf16(&w.w_decay_beta, ws.norm_a.ptr, t, ws.gdp_decay_beta.ptr)?;
        self.gpu.gdp_gating(
            ws.gdp_decay_beta.ptr,
            w.a_log.ptr(),
            w.dt_bias.ptr(),
            ws.gdp_g.ptr,
            ws.gdp_beta.ptr,
            t,
            h_local,
        )?;
        let rec_state_bytes = geom.gdp_state_floats() * 4;
        let conv_state_bytes = geom.gdp_conv_elems() * 2;
        let rec_layer = self.gdp_rec.ptr + (gi * rec_state_bytes) as u64;
        let conv_layer = self.gdp_conv.ptr + (gi * conv_state_bytes) as u64;
        let (rec_ckpt, conv_ckpt) = if ckpt {
            let rc = self
                .gdp_rec_ckpt
                .as_ref()
                .ok_or_else(|| anyhow!("GDP ckpt requested but gdp_rec_ckpt is not allocated"))?;
            let cc = self
                .gdp_conv_ckpt
                .as_ref()
                .ok_or_else(|| anyhow!("GDP ckpt requested but gdp_conv_ckpt is not allocated"))?;
            (
                rc.ptr + (gi * 4 * rec_state_bytes) as u64,
                cc.ptr + (gi * 4 * conv_state_bytes) as u64,
            )
        } else {
            (0, 0)
        };
        self.gpu.gdp_conv(
            ws.gdp_qkv_gate.ptr,
            w.conv.ptr(),
            conv_layer,
            ws.gdp_conv_out.ptr,
            t,
            conv_ckpt,
            c_local,
            ld_local,
        )?;
        self.gpu.gdp_recurrent(
            ws.gdp_conv_out.ptr,
            ws.gdp_g.ptr,
            ws.gdp_beta.ptr,
            rec_layer,
            ws.gdp_core.ptr,
            t,
            rec_ckpt,
            h_local,
            c_local,
        )?;
        self.gpu.gdp_out_norm(
            ws.gdp_core.ptr,
            ws.gdp_qkv_gate.ptr,
            w.o_norm.ptr(),
            ws.gdp_normed.ptr,
            t,
            h_local,
            c_local,
            ld_local,
        )?;
        self.linear(&w.wo, ws.gdp_normed.ptr, t, ws.out_a.ptr, 0)?;
        self.tp_allreduce_bf16(ws.out_a.ptr, t * HIDDEN)?;
        let _ = pos0;
        Ok(())
    }

    fn run_dsa(&self, di: usize, w: &DsaW, pos0: usize, t: usize) -> Result<()> {
        let g = self.geom;
        self.run_dsa_kv(
            &self.kv[di],
            w,
            pos0,
            t,
            g.dsa_q_heads(),
            g.dsa_qdim(),
            g.dsa_qkv_rows(),
            g.dsa_qdim(),
            g.is_tp(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dsa_kv(
        &self,
        kv: &KvLayer,
        w: &DsaW,
        pos0: usize,
        t: usize,
        q_heads: usize,
        qdim: usize,
        qkv_rows: usize,
        out_stride: usize,
        do_ar: bool,
    ) -> Result<()> {
        let ws = &self.ws;
        self.linear(&w.qkv, ws.norm_a.ptr, t, ws.dsa_qkv.ptr, 0)?;
        self.gpu.dsa_kv_append(ws.dsa_qkv.ptr, kv.kc.ptr, kv.vc.ptr, kv.ks.ptr, kv.vs.ptr, pos0, t, qdim)?;
        self.linear_bf16(&w.idx_kw, ws.norm_a.ptr, t, ws.idx_kw.ptr, 0)?;

        let any_sparse = pos0 + t > 2048;
        if any_sparse {
            self.gpu.dsa_ln3072(
                ws.norm_a.ptr,
                w.idx_q_norm_w.ptr(),
                w.idx_q_norm_b.ptr(),
                ws.idx_q_in.ptr,
                t,
            )?;
            self.linear(&w.idx_wq_b, ws.idx_q_in.ptr, t, ws.idx_q.ptr, 0)?;
            self.gpu.dsa_indexer_prepare(
                ws.idx_q.ptr,
                ws.idx_kw.ptr,
                w.idx_k_norm_w.ptr(),
                w.idx_k_norm_b.ptr(),
                pos0,
                t,
                kv.idx_k.ptr,
                kv.idx_ks.ptr,
                ws.idx_q_fp8.ptr,
                ws.idx_weff.ptr,
            )?;
            // Fused score + top-2048 selection for every token in one launch.
            // For tokens with pos0 + local_t < 2048 the kernel zeroes the row
            // and stores count 0, matching dense attention's skip behavior.
            self.gpu.dsa_indexer_select(
                ws.idx_q_fp8.ptr,
                ws.idx_weff.ptr,
                kv.idx_k.ptr,
                kv.idx_ks.ptr,
                ws.selected.ptr,
                ws.counts.ptr,
                pos0,
                t,
            )?;
        } else {
            self.gpu.dsa_indexer_prepare(
                0,
                ws.idx_kw.ptr,
                w.idx_k_norm_w.ptr(),
                w.idx_k_norm_b.ptr(),
                pos0,
                t,
                kv.idx_k.ptr,
                kv.idx_ks.ptr,
                0,
                0,
            )?;
        }
        // Dense prefix (positions < 2048) goes through the f16 tensor-core
        // kernel; sparse positions (which need per-token selected key lists)
        // fall back to the scalar kernel tail.
        let use_tc = t >= prefill_tc_min() && (q_heads == 8 || q_heads == 16);
        let dense_cap = if use_tc && pos0 < 2048 {
            (2048 - pos0).min(t)
        } else {
            0
        };
        if dense_cap > 0 {
            self.gpu.dsa_attention_tc(
                kv.kc.ptr,
                kv.vc.ptr,
                kv.ks.ptr,
                kv.vs.ptr,
                ws.dsa_qkv.ptr,
                ws.dsa_attn_out.ptr,
                pos0,
                dense_cap,
                q_heads,
                qkv_rows,
                out_stride,
            )?;
        }
        let tail_start = dense_cap;
        if tail_start < t {
            let tt = t - tail_start;
            let qkv_tail = ws.dsa_qkv.ptr + (tail_start * qkv_rows * 2) as u64;
            let sel_tail = ws.selected.ptr + (tail_start * INDEXER_TOPK * 4) as u64;
            let cnt_tail = ws.counts.ptr + (tail_start * 4) as u64;
            let out_tail = ws.dsa_attn_out.ptr + (tail_start * out_stride * 2) as u64;
            if use_tc {
                self.gpu.dsa_attention_tc_sparse(
                    kv.kc.ptr,
                    kv.vc.ptr,
                    kv.ks.ptr,
                    kv.vs.ptr,
                    qkv_tail,
                    sel_tail,
                    cnt_tail,
                    out_tail,
                    pos0 + tail_start,
                    tt,
                    q_heads,
                    qkv_rows,
                    out_stride,
                )?;
            } else {
                self.gpu.dsa_attention(
                    kv.kc.ptr,
                    kv.vc.ptr,
                    kv.ks.ptr,
                    kv.vs.ptr,
                    qkv_tail,
                    sel_tail,
                    cnt_tail,
                    out_tail,
                    pos0 + tail_start,
                    tt,
                    q_heads,
                    qkv_rows,
                    out_stride,
                )?;
            }
        }
        self.linear(&w.wo, ws.dsa_attn_out.ptr, t, ws.out_a.ptr, 0)?;
        if do_ar {
            self.tp_allreduce_bf16(ws.out_a.ptr, t * HIDDEN)?;
        }
        Ok(())
    }

    fn run_moe_routed_partial(&self, m: &MoeW, t: usize, inter_local: usize, k_local: usize, do_ar: bool) -> Result<()> {
        let ws = &self.ws;
        self.bf16_matmul_out(&m.gate, ws.norm_b.ptr, t, ws.router_logits.ptr)?;
        self.linear_bf16(&m.down_proj, ws.norm_b.ptr, t, ws.h_lat.ptr, 0)?;
        self.gpu.route_top10(
            ws.router_logits.ptr,
            m.router_biases.ptr(),
            ws.moe_idx.ptr,
            ws.moe_wts.ptr,
            t,
        )?;
        let pairs = t * TOP_K;
        let mx4 = m.experts.mx4;
        if t > 8 {
            // Grouped expert path: read routing to host, bucket pairs by expert and
            // reuse each expert's weights across up to 8 pairs per load.
            let mut idx_host = vec![0i32; pairs];
            self.gpu.dtoh_at::<i32>(ws.moe_idx.ptr, &mut idx_host)?;
            let mut counts = vec![0usize; EXPERTS];
            for &e in &idx_host {
                let ei = e as usize;
                if ei < EXPERTS {
                    counts[ei] += 1;
                }
            }
            let mut starts = vec![0i32; EXPERTS];
            let mut total = 0i32;
            for e in 0..EXPERTS {
                starts[e] = total;
                total += counts[e] as i32;
            }
            let mut cursor: Vec<usize> = starts.iter().map(|&x| x as usize).collect();
            let mut flat = vec![0i32; pairs];
            for (p, &e) in idx_host.iter().enumerate() {
                let ei = e as usize;
                if ei < EXPERTS {
                    flat[cursor[ei]] = p as i32;
                    cursor[ei] += 1;
                }
            }
            let mut act_e = Vec::new();
            let mut act_s = Vec::new();
            let mut act_c = Vec::new();
            for e in 0..EXPERTS {
                if counts[e] > 0 {
                    act_e.push(e as i32);
                    act_s.push(starts[e]);
                    act_c.push(counts[e] as i32);
                }
            }
            let num_active = act_e.len();
            self.gpu.htod_i32(ws.moe_active_e.ptr, &act_e)?;
            self.gpu.htod_i32(ws.moe_active_start.ptr, &act_s)?;
            self.gpu.htod_i32(ws.moe_active_cnt.ptr, &act_c)?;
            self.gpu.htod_i32(ws.moe_flat_pairs.ptr, &flat)?;
            let use_tc = mx4
                && t >= prefill_tc_min()
                && inter_local % 128 == 0
                && k_local % 128 == 0
                && inter_local == k_local;
            if use_tc {
                let mut te: Vec<i32> = Vec::new();
                let mut ts: Vec<i32> = Vec::new();
                let mut tc: Vec<i32> = Vec::new();
                for e in 0..EXPERTS {
                    let c = counts[e];
                    let mut q = 0usize;
                    while q < c {
                        let n = (c - q).min(64);
                        te.push(e as i32);
                        ts.push(starts[e] + q as i32);
                        tc.push(n as i32);
                        q += n;
                    }
                }
                let ntiles = te.len();
                let cap = (MAX_CHUNK * TOP_K).div_ceil(64) + EXPERTS + 2;
                if ntiles > 0 && ntiles <= cap {
                    self.gpu.htod_i32(ws.moe_tile_e.ptr, &te)?;
                    self.gpu.htod_i32(ws.moe_tile_start.ptr, &ts)?;
                    self.gpu.htod_i32(ws.moe_tile_cnt.ptr, &tc)?;
                    self.gpu.act_quant_mxf8(ws.h_lat.ptr, ws.moe_hq.ptr, ws.moe_hs.ptr, t, 768)?;
                    self.gpu.moe_up_grouped_tc_q(
                        ws.moe_hq.ptr,
                        ws.moe_hs.ptr,
                        m.experts.w1.ptr,
                        m.experts.w1_scale.ptr,
                        ws.moe_q.ptr,
                        ws.moe_qs.ptr,
                        ws.moe_flat_pairs.ptr,
                        ws.moe_tile_e.ptr,
                        ws.moe_tile_start.ptr,
                        ws.moe_tile_cnt.ptr,
                        ntiles,
                        inter_local,
                    )?;
                    self.gpu.moe_down_grouped_tc(
                        ws.moe_q.ptr,
                        ws.moe_qs.ptr,
                        m.experts.w2.ptr,
                        m.experts.w2_scale.ptr,
                        ws.moe_wts.ptr,
                        ws.moe_ytmp.ptr,
                        ws.moe_flat_pairs.ptr,
                        ws.moe_tile_e.ptr,
                        ws.moe_tile_start.ptr,
                        ws.moe_tile_cnt.ptr,
                        ntiles,
                        k_local,
                    )?;
                } else {
                    anyhow::bail!("moe tc tile list overflow: {ntiles} > {cap}");
                }
            } else {
                self.gpu.moe_up_grouped(
                    mx4,
                    ws.h_lat.ptr,
                    m.experts.w1.ptr,
                    m.experts.w1_scale.ptr,
                    m.experts.w1_s2.ptr,
                    ws.moe_act.ptr,
                    ws.moe_active_e.ptr,
                    ws.moe_active_start.ptr,
                    ws.moe_active_cnt.ptr,
                    ws.moe_flat_pairs.ptr,
                    num_active,
                    inter_local,
                )?;
                self.gpu.moe_down_grouped(
                    mx4,
                    ws.moe_act.ptr,
                    ws.moe_wts.ptr,
                    m.experts.w2.ptr,
                    m.experts.w2_scale.ptr,
                    m.experts.w2_s2.ptr,
                    ws.moe_ytmp.ptr,
                    ws.moe_active_e.ptr,
                    ws.moe_active_start.ptr,
                    ws.moe_active_cnt.ptr,
                    ws.moe_flat_pairs.ptr,
                    num_active,
                    k_local,
                )?;
            }
        } else {
            self.gpu.moe_up(
                mx4,
                ws.h_lat.ptr,
                ws.moe_idx.ptr,
                m.experts.w1.ptr,
                m.experts.w1_scale.ptr,
                m.experts.w1_s2.ptr,
                ws.moe_act.ptr,
                pairs,
                inter_local,
            )?;
            self.gpu.moe_down(
                mx4,
                ws.moe_act.ptr,
                ws.moe_idx.ptr,
                ws.moe_wts.ptr,
                m.experts.w2.ptr,
                m.experts.w2_scale.ptr,
                m.experts.w2_s2.ptr,
                ws.moe_ytmp.ptr,
                pairs,
                k_local,
            )?;
        }
        self.gpu.moe_combine(ws.moe_ytmp.ptr, ws.y_lat.ptr, t)?;
        let _ = do_ar;
        Ok(())
    }

    fn forward_chunk(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<()> {
        self.forward_chunk_ex(tokens, pos0, if want_logits { 1 } else { 0 }, false, None)
    }

    fn forward_chunk_ex(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        logits_rows: u8,
        ckpt: bool,
        vision: Option<&VisionChunk>,
    ) -> Result<()> {
        let t = tokens.len();
        ensure!(t > 0 && t <= MAX_CHUNK, "chunk size {t} outside 1..={MAX_CHUNK}");
        let end = pos0
            .checked_add(t)
            .ok_or_else(|| anyhow!("chunk position overflow pos0={pos0} t={t}"))?;
        ensure!(end <= self.max_seq, "position {end} exceeds max_seq {}", self.max_seq);
        self.ensure_seq_capacity(end)?;
        let ws = &self.ws;
        // Upload tokens as i32 (on stream)
        let tok_i32: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        self.gpu.htod_i32(ws.tokens.ptr, &tok_i32)?;
        self.gpu.embed_gather(self.weights.embed.ptr(), ws.tokens.ptr, ws.x_res.ptr, t)?;
        // Pixtral image tokens: overwrite the text-token embeddings for `[IMG]` positions in
        // this chunk with the projected vision embeddings (all 3 wide-residual streams).
        if let Some(vc) = vision {
            if !vc.positions.is_empty() {
                self.gpu.htod_i32(ws.vision_pos.ptr, &vc.positions)?;
                self.gpu.vis_scatter_embed(
                    vc.embeds_ptr,
                    ws.vision_pos.ptr,
                    ws.x_res.ptr,
                    vc.positions.len(),
                )?;
            }
        }

        // Initial read for block 0.
        self.read_block_entry(0, t)?;

        for b in 0..LAYERS {
            let blk = &self.weights.blocks[b];
            match &blk.mixer {
                MixerW::Gdp(g) => self.run_gdp(blk.spec.gdp_idx as usize, g, pos0, t, ckpt)?,
                MixerW::Dsa(d) => self.run_dsa(blk.spec.dsa_idx as usize, d, pos0, t)?,
            }
            // Shortcut MoE routed partial reads norm_b (pre-mixer shortcut read).
            // For large TP prefill launch it on the alternate stream and join only
            // after the main-stream shared expert, overlapping MoE experts with
            // the attention all-reduce, write+norm and shared-expert GEMMs.
            let mut moe_job: Option<(bool, Result<()>)> = None;
            if let FfnW::Moe(m) = &blk.ffn {
                let ein = self.geom.expert_inter();
                let overlap = self.geom.is_tp()
                    && t >= prefill_tc_min()
                    && m.experts.mx4
                    && ein % 128 == 0;
                if overlap {
                    self.gpu.set_alt_stream(true);
                }
                let res = self.run_moe_routed_partial(m, t, ein, ein, false);
                moe_job = Some((overlap, res));
            }
            match &blk.ffn {
                FfnW::None => {
                    let (n1, n2) = self.next_norm_targets(b);
                    self.fused_write_norm(
                        blk.attn_conn.write_logit.ptr(),
                        blk.attn_conn.retention_logit.ptr(),
                        t,
                        n1,
                        n2,
                    )?;
                    continue;
                }
                FfnW::Dense(d) => {
                    let ffn_t = Some((
                        blk.ffn_conn.read_logit.ptr(),
                        blk.ffn_norm.ptr(),
                        ws.norm_a.ptr,
                    ));
                    self.fused_write_norm(
                        blk.attn_conn.write_logit.ptr(),
                        blk.attn_conn.retention_logit.ptr(),
                        t,
                        ffn_t,
                        None,
                    )?;
                    self.linear(&d.w1, ws.norm_a.ptr, t, ws.ffn_h.ptr, 1)?;
                    self.linear(&d.w2, ws.ffn_h.ptr, t, ws.out_a.ptr, 0)?;
                    self.tp_allreduce_bf16(ws.out_a.ptr, t * HIDDEN)?;
                }
                FfnW::Moe(m) => {
                    let ffn_t = Some((
                        blk.ffn_conn.read_logit.ptr(),
                        blk.ffn_norm.ptr(),
                        ws.norm_a.ptr,
                    ));
                    self.fused_write_norm(
                        blk.attn_conn.write_logit.ptr(),
                        blk.attn_conn.retention_logit.ptr(),
                        t,
                        ffn_t,
                        None,
                    )?;
                    // Shared expert runs on the main stream while routed MoE
                    // experts (if overlapped) finish on the alternate stream.
                    self.linear(&m.shared_w1, ws.norm_a.ptr, t, ws.ffn_h.ptr, 1)?;
                    self.linear(&m.shared_w2, ws.ffn_h.ptr, t, ws.out_a.ptr, 0)?;
                    if let Some((overlap, res)) = moe_job.take() {
                        if overlap {
                            self.gpu.join_alt_to_main()?;
                        }
                        res?;
                        if self.geom.is_tp() {
                            self.tp_allreduce_y_lat(t)?;
                        }
                    }
                    // Routed latent path -> up_proj added to out_a
                    self.gpu.latent_rmsnorm(ws.y_lat.ptr, m.latent_norm.ptr(), ws.y_lat_norm.ptr, t)?;
                    if !self.geom.is_tp() || self.geom.rank == 0 {
                        self.linear_bf16(&m.up_proj, ws.y_lat_norm.ptr, t, ws.out_a.ptr, 2)?;
                    }
                    self.tp_allreduce_bf16(ws.out_a.ptr, t * HIDDEN)?;
                }
            }
            let (n1, n2) = self.next_norm_targets(b);
            self.fused_write_norm(
                blk.ffn_conn.write_logit.ptr(),
                blk.ffn_conn.retention_logit.ptr(),
                t,
                n1,
                n2,
            )?;
        }

        if t > 0 {
            let last_row = ws.hidden.ptr + ((t - 1) * HIDDEN * 2) as u64;
            self.gpu
                .d2d_copy(self.last_hidden.ptr, last_row, HIDDEN * 2)?;
        }
        if self.mtp_kv.is_some() && t > 0 {
            self.gpu.d2d_copy(
                self.hidden_hist.ptr + (pos0 * HIDDEN * 2) as u64,
                ws.hidden.ptr,
                t * HIDDEN * 2,
            )?;
        }
        if logits_rows == 1 {
            let last_row = ws.hidden.ptr + ((t - 1) * HIDDEN * 2) as u64;
            self.lm_head_forward(last_row, 1, ws.logits.ptr, VOCAB)?;
        } else if logits_rows == 2 {
            self.lm_head_forward(ws.hidden.ptr, t, ws.logits_all.ptr, VOCAB)?;
            self.gpu.argmax_rows(ws.logits_all.ptr, ws.argmax_ids.ptr, t)?;
        } else if logits_rows == 3 {
            self.lm_head_forward(ws.hidden.ptr, t, ws.logits_all.ptr, VOCAB)?;
        }
        Ok(())
    }

    /// Process tokens from the current position (chunked) and optionally compute last-row logits.
    /// Head/TP1 entry point: decides any prefix-cache hit locally, announces
    /// `prefix_len` to the TP node, then restores/forwards identically on both
    /// ranks.
    pub fn process_tokens(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<()> {
        self.process_tokens_inner(tokens, want_last_logits, None, None, None, None)
    }

    /// Head/TP1 entry point for a prompt that may carry Pixtral images. Each
    /// `ImageInput` carries its processed patches + token span metadata.
    pub fn process_tokens_with_images(
        &mut self,
        tokens: &[u32],
        images: &[ImageInput],
        want_last_logits: bool,
    ) -> Result<()> {
        self.process_tokens_inner(tokens, want_last_logits, None, None, Some(images), None)
    }

    /// Node-side entry point for `Op::Forward { prefix_len }`: resolves the
    /// head's announced prefix length from its local memory/disk cache,
    /// restores the same state, and forwards the same suffix in lockstep.
    /// Without an ack callback, a missing entry is a hard error; the serving
    /// loop uses [`Self::process_tokens_tp_node_acked`] so it can reply
    /// `Op::PrefixAck { prefix_len: 0 }` and fall back to a full prefill.
    pub fn process_tokens_tp_node(
        &mut self,
        tokens: &[u32],
        want_last_logits: bool,
        announced_prefix_len: usize,
    ) -> Result<()> {
        self.process_tokens_inner(
            tokens,
            want_last_logits,
            Some(announced_prefix_len),
            None,
            None,
            Some(&[]),
        )
    }

    /// Node-side entry point used by the TP serving loop: resolves the
    /// announced prefix (memory or disk), invokes `prefix_ack(accepted_len)`
    /// when `announced_prefix_len > 0` (accepted is the announced length or
    /// 0 to request a head-side full-prefill fallback), then restores and
    /// forwards in lockstep using only the accepted length. `images` carries
    /// the head's image span metadata (empty for text-only requests).
    pub fn process_tokens_tp_node_acked(
        &mut self,
        tokens: &[u32],
        want_last_logits: bool,
        announced_prefix_len: usize,
        images: &[ImageMeta],
        prefix_ack: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        self.process_tokens_inner(
            tokens,
            want_last_logits,
            Some(announced_prefix_len),
            Some(prefix_ack),
            None,
            Some(images),
        )
    }

    /// Node-side entry point for `Op::Forward { prefix_len, images }` without a
    /// prefix-ack callback: receives the image span metadata from the head,
    /// zeroes its embedding buffer, and joins the lockstep BF16 embedding
    /// broadcast before forwarding in lockstep.
    pub fn process_tokens_tp_node_with_images(
        &mut self,
        tokens: &[u32],
        want_last_logits: bool,
        announced_prefix_len: usize,
        images: &[ImageMeta],
    ) -> Result<()> {
        self.process_tokens_inner(
            tokens,
            want_last_logits,
            Some(announced_prefix_len),
            None,
            None,
            Some(images),
        )
    }

    /// Validate image spans against the prompt tokens and return the global
    /// prompt positions of every `[IMG]` token in embedding-row order.
    fn validate_image_prompt(tokens: &[u32], metas: &[ImageMeta]) -> Result<Vec<usize>> {
        if metas.len() > vision::MAX_IMAGES_PER_REQUEST {
            bail!(
                "too many images in one request: {} > {}",
                metas.len(),
                vision::MAX_IMAGES_PER_REQUEST
            );
        }
        let mut positions = Vec::new();
        let mut last_end = 0usize;
        let mut total_patches = 0usize;
        for (i, m) in metas.iter().enumerate() {
            m.validate().map_err(|e| anyhow!("image[{i}] metadata: {e}"))?;
            if m.token_offset < last_end {
                bail!(
                    "image[{i}] span starts at {} before previous image end {last_end}",
                    m.token_offset
                );
            }
            vision::validate_image_placeholders(
                tokens,
                m.token_offset,
                m.token_count,
                m.grid_h,
                m.grid_w,
            )
            .map_err(|e| anyhow!("image[{i}]: {e}"))?;
            let span = m.placeholder_span();
            last_end = m
                .token_offset
                .checked_add(span)
                .ok_or_else(|| anyhow!("image[{i}] token span overflow"))?;
            total_patches = total_patches
                .checked_add(m.grid_h * m.grid_w)
                .ok_or_else(|| anyhow!("image patch count overflow"))?;
            if total_patches > vision::MAX_TOTAL_PATCHES {
                bail!(
                    "request carries {total_patches} image patches, exceeding the limit {}",
                    vision::MAX_TOTAL_PATCHES
                );
            }
            positions.extend(vision::image_token_positions(
                m.token_offset,
                m.grid_h,
                m.grid_w,
            ));
        }
        Ok(positions)
    }

    /// Encode every image on the head/TP1 into `self.vision_embeds` (contiguous
    /// `[total_rows, HIDDEN]` BF16). Runs BEFORE `Op::Forward` is broadcast so a
    /// preprocessing/vision failure leaves the TP2 node idle instead of spinning
    /// in the embedding broadcast.
    fn encode_vision_for_prompt(
        &mut self,
        metas: &[ImageMeta],
        images: Option<&[ImageInput]>,
    ) -> Result<()> {
        let total_rows: usize = metas.iter().map(|m| m.token_count).sum();
        let bytes = total_rows
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| anyhow!("vision embedding buffer overflow ({total_rows} rows)"))?;
        grow_buf(&self.gpu, &mut self.vision_embeds, bytes, "vision_embeds")?;
        let vision = self
            .vision
            .as_mut()
            .ok_or_else(|| anyhow!("image input requires the Pixtral vision tower (params.json has no vision_encoder)"))?;
        let imgs = images.ok_or_else(|| anyhow!("head/TP1 image prompt is missing image patches"))?;
        ensure!(
            imgs.len() == metas.len(),
            "image input count {} != metadata count {}",
            imgs.len(),
            metas.len()
        );
        let mut row = 0usize;
        for (i, (im, meta)) in imgs.iter().zip(metas.iter()).enumerate() {
            im.validate().map_err(|e| anyhow!("image[{i}] patches: {e}"))?;
            ensure!(
                im.meta == *meta,
                "image[{i}] metadata mismatch between patches and prompt"
            );
            let out_ptr = self.vision_embeds.ptr + (row * HIDDEN * 2) as u64;
            vision
                .encode_image(&self.gpu, &im.patches, meta.grid_h, meta.grid_w, out_ptr)
                .with_context(|| format!("vision encode image[{i}]"))?;
            row += meta.token_count;
        }
        Ok(())
    }

    /// Lockstep embedding broadcast for TP2. The node zeroes its buffer and
    /// joins the head's in-place BF16 all-reduce, yielding the exact head
    /// embeddings on both ranks (emb + 0 = emb). No-op on TP1.
    fn join_vision_broadcast(&mut self, total_rows: usize) -> Result<()> {
        let bytes = total_rows
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| anyhow!("vision embedding buffer overflow ({total_rows} rows)"))?;
        grow_buf(&self.gpu, &mut self.vision_embeds, bytes, "vision_embeds")?;
        let is_node = self.tp.as_ref().map(|t| !t.is_head).unwrap_or(false);
        if is_node {
            self.gpu
                .memset_zero_async(self.vision_embeds.ptr, bytes)?;
        }
        if let Some(tp) = &self.tp {
            if tp.world() > 1 {
                tp.all_reduce_bf16(self.gpu.stream, self.vision_embeds.ptr, total_rows * HIDDEN)?;
                self.tp_check_abort()?;
            }
        }
        Ok(())
    }

    fn process_tokens_inner(
        &mut self,
        tokens: &[u32],
        want_last_logits: bool,
        announced_prefix: Option<usize>,
        mut prefix_ack: Option<&mut dyn FnMut(usize) -> Result<()>>,
        images: Option<&[ImageInput]>,
        image_metas: Option<&[ImageMeta]>,
    ) -> Result<()> {
        ensure!(!tokens.is_empty(), "tokens must not be empty");
        let pipe_log = std::env::var("MISTRAL5_PIPE_LOG").ok().as_deref() == Some("1");
        let t_enter = std::time::Instant::now();
        let mut t_ready_prefill = t_enter;
        let is_node = self.tp.as_ref().map(|t| !t.is_head).unwrap_or(false);
        if is_node && announced_prefix.is_none() {
            bail!("mistral5 TP node process_tokens requires an announced prefix_len");
        }
        if !is_node && announced_prefix.is_some() {
            bail!("head/TP1 process_tokens does not accept an announced prefix_len");
        }
        let metas: Vec<ImageMeta> = match (images, image_metas) {
            (Some(imgs), None) => {
                for (i, im) in imgs.iter().enumerate() {
                    im.validate().map_err(|e| anyhow!("image[{i}] patches: {e}"))?;
                }
                imgs.iter().map(|im| im.meta.clone()).collect()
            }
            (None, Some(ms)) => ms.to_vec(),
            (Some(_), Some(_)) => bail!("image inputs and image metadata both supplied"),
            (None, None) => Vec::new(),
        };
        let image_positions = Self::validate_image_prompt(tokens, &metas)?;
        let need = self
            .cur_pos
            .checked_add(tokens.len())
            .ok_or_else(|| anyhow!("sequence length overflow at cur_pos={}", self.cur_pos))?;
        // Ensure sequence-sized buffers cover the whole incoming call before
        // broadcasting to the node (so a local allocation failure cannot leave
        // the node committed to a forward the head never runs) or doing any
        // prefix restore / chunk forward. The node grows itself on receipt.
        self.ensure_seq_capacity(need)?;
        let fresh = self.cur_pos == 0;
        if !metas.is_empty() && !fresh {
            bail!(
                "image prompt requires a fresh sequence (cur_pos={}, reset the model first)",
                self.cur_pos
            );
        }
        let has_media = has_image_tokens(tokens) || !metas.is_empty();
        let cache_ok = prefix_cache::eligible_for_cache(
            fresh,
            has_media,
            self.prefix_cache.enabled(),
            tokens.len(),
            self.prefix_cache.min_tokens(),
        );
        // Head/TP1 runs the Pixtral tower BEFORE announcing Op::Forward: any
        // vision failure returns to the client while the TP2 node stays idle.
        if !is_node && !metas.is_empty() {
            self.encode_vision_for_prompt(&metas, images)?;
        }
        let mut planned_entry: Option<Arc<prefix_cache::PrefixEntry>> = None;
        let mut planned_len = 0usize;
        if !is_node {
            if cache_ok {
                let tag = self.prefix_tag;
                if let Some(entry) = self.prefix_cache.lookup_longest(tokens, tag) {
                    planned_len = entry.prefix_len;
                    planned_entry = Some(entry);
                }
            }
            let is_tp_head = self.tp.as_ref().map(|t| t.is_head).unwrap_or(false);
            if is_tp_head {
                let op = super::tp::Op::Forward {
                    tokens: tokens.to_vec(),
                    want_logits: want_last_logits,
                    prefix_len: planned_len,
                    images: metas.clone(),
                };
                if planned_len > 0 {
                    // TP2 prefix handshake: the node resolves the exact
                    // announced length from its own memory/disk cache and
                    // replies with the accepted length (announced or 0)
                    // before either rank restores/forwards.
                    let node_reply = self
                        .tp
                        .as_ref()
                        .expect("is_tp_head")
                        .broadcast_op_await_prefix_ack(&op)?;
                    let accepted = prefix_cache::agree_on_announced(planned_len, node_reply)
                        .map_err(|e| anyhow!("mistral5 TP prefix handshake: {e}"))?;
                    if accepted != planned_len {
                        let rejected_len = planned_len;
                        if let Some(entry) = planned_entry.take() {
                            let removed =
                                self.prefix_cache.forget_candidate(self.prefix_tag, &entry);
                            if self.prefix_cache.log_enabled() {
                                eprintln!(
                                    "[mistral5-prefix] TP node rejected announced prefix_len={rejected_len} \
                                     (request_len={}); head discarded local candidate \
                                     (removed={removed}) and both ranks fall back to full prefill",
                                    tokens.len()
                                );
                            }
                        }
                        planned_len = 0;
                    }
                } else {
                    self.tp
                        .as_ref()
                        .expect("is_tp_head")
                        .broadcast_op(&op)?;
                }
            }
        } else {
            let announced = announced_prefix.expect("checked above");
            let mut accepted = 0usize;
            if announced > 0 {
                if cache_ok {
                    let tag = self.prefix_tag;
                    if let Some(entry) = self.prefix_cache.resolve_announced(tokens, tag, announced) {
                        planned_entry = Some(entry);
                        planned_len = announced;
                        accepted = announced;
                    }
                } else if self.prefix_cache.log_enabled() {
                    eprintln!(
                        "[mistral5-prefix] TP node: head announced prefix_len={announced} for an \
                         ineligible or locally-disabled request (fresh={fresh}, media={has_media}, \
                         cache_enabled={}, len={}, min_tokens={}); replying 0",
                        self.prefix_cache.enabled(),
                        tokens.len(),
                        self.prefix_cache.min_tokens()
                    );
                }
                if let Some(ack) = prefix_ack.as_mut() {
                    ack(accepted)?;
                }
            } else if cache_ok {
                let tag = self.prefix_tag;
                let _ = self.prefix_cache.resolve_announced(tokens, tag, 0);
            }
        }
        let mut start = 0usize;
        let mut exact_hit = false;
        if let Some(entry) = planned_entry {
            let hit = prefix_cache::classify_hit(tokens.len(), planned_len).ok_or_else(|| {
                anyhow!(
                    "invalid cached prefix len={planned_len} for request len={}",
                    tokens.len()
                )
            })?;
            let t0 = std::time::Instant::now();
            let restored = self.try_restore_prefix(&entry)?;
            if !restored {
                if self.geom.is_tp() {
                    bail!(
                        "mistral5 TP prefix restore rejected cached entry len={planned_len} \
                         (request_len={}, seq_cap={}, max_seq={})",
                        tokens.len(),
                        self.seq_cap,
                        self.max_seq
                    );
                }
                self.cur_pos = 0;
                self.gpu.memset_zero(&self.gdp_rec)?;
                self.gpu.memset_zero(&self.gdp_conv)?;
            } else {
                match hit.kind {
                    prefix_cache::PrefixHitKind::Exact => {
                        start = tokens.len();
                        exact_hit = true;
                    }
                    prefix_cache::PrefixHitKind::Suffix => {
                        start = hit.prefix_len;
                    }
                }
                if self.prefix_cache.log_enabled() {
                    let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let saved_ms = hit.prefix_len as f64 * self.prefill_ms_per_tok;
                    let kind = if exact_hit { "exact" } else { "suffix" };
                    eprintln!(
                        "[mistral5-prefix] hit ({kind}) prefix_len={} request_len={} suffix_len={} restore_ms={:.1} saved_ms_est={:.1}",
                        hit.prefix_len,
                        tokens.len(),
                        tokens.len() - hit.prefix_len,
                        restore_ms,
                        saved_ms
                    );
                }
            }
        }
        if exact_hit {
            // try_restore_prefix placed last_hidden into ws.hidden row 0 and
            // set cur_pos == tokens.len(). Under TP2 BOTH ranks must compute their
            // vocabulary half and join the lm_head all-reduce (the node ignores its copy).
            if want_last_logits {
                self.lm_head_forward(self.ws.hidden.ptr, 1, self.ws.logits.ptr, VOCAB)?;
            }
            return Ok(());
        }
        // Vision: head already encoded; both TP ranks now join the lockstep
        // embedding broadcast once per prompt before forwarding any chunk.
        if !metas.is_empty() {
            let total_rows: usize = metas.iter().map(|m| m.token_count).sum();
            self.join_vision_broadcast(total_rows)?;
        }
        let snapshot_from_zero = fresh;
        let min_tokens = self.prefix_cache.min_tokens();
        let snap_stride = self.prefix_cache.snap_stride();
        let forward_started = std::time::Instant::now();
        let mut off = start;
        let mut img_cursor = 0usize;
        while off < tokens.len() {
            let n = (tokens.len() - off).min(MAX_CHUNK);
            let last = off + n == tokens.len();
            let pos0 = self.cur_pos;
            let mut vision_chunk: Option<VisionChunk> = None;
            if !metas.is_empty() {
                let chunk_start = off;
                let chunk_end = off + n;
                while img_cursor < image_positions.len() && image_positions[img_cursor] < chunk_start {
                    img_cursor += 1;
                }
                let first_row = img_cursor;
                let mut positions = Vec::new();
                while img_cursor < image_positions.len() && image_positions[img_cursor] < chunk_end {
                    positions.push((image_positions[img_cursor] - chunk_start) as i32);
                    img_cursor += 1;
                }
                if !positions.is_empty() {
                    vision_chunk = Some(VisionChunk {
                        embeds_ptr: self.vision_embeds.ptr + (first_row * HIDDEN * 2) as u64,
                        positions,
                    });
                }
            }
            self.forward_chunk_ex(
                &tokens[off..off + n],
                pos0,
                if want_last_logits && last { 1 } else { 0 },
                false,
                vision_chunk.as_ref(),
            )?;
            self.gpu.sync()?;
            self.cur_pos += n;
            off += n;
            // Optional intermediate snapshots at chunk boundaries (state is synced).
            if snapshot_from_zero
                && !has_media
                && !last
                && !self.defer_snapshot
                && self.prefix_cache.enabled()
                && snap_stride > 0
                && self.cur_pos % snap_stride == 0
                && self.cur_pos >= min_tokens
            {
                let plen = self.cur_pos;
                self.maybe_snapshot_prefix(&tokens[..plen], plen);
            }
        }
        let forwarded = tokens.len().saturating_sub(start);
        if forwarded > 0 {
            let ms_per_tok = forward_started.elapsed().as_secs_f64() * 1000.0 / forwarded as f64;
            if self.prefill_ms_per_tok <= 0.0 {
                self.prefill_ms_per_tok = ms_per_tok;
            } else {
                self.prefill_ms_per_tok = 0.7 * self.prefill_ms_per_tok + 0.3 * ms_per_tok;
            }
        }
        t_ready_prefill = std::time::Instant::now();
        // Snapshot the full prompt once the request's prefill finishes.
        if snapshot_from_zero
            && !has_media
            && self.prefix_cache.enabled()
            && tokens.len() >= min_tokens
        {
            if self.defer_snapshot {
                self.pending_snapshot_len = Some(tokens.len());
            } else {
                self.maybe_snapshot_prefix(tokens, tokens.len());
            }
        }
        if pipe_log {
            let now = std::time::Instant::now();
            eprintln!(
                "[pipe] prefill={:.1}ms snapshot={:.1}ms total={:.1}ms tokens={}",
                (t_ready_prefill - t_enter).as_secs_f64() * 1000.0,
                (now - t_ready_prefill).as_secs_f64() * 1000.0,
                (now - t_enter).as_secs_f64() * 1000.0,
                tokens.len()
            );
        }
        Ok(())
    }

    pub fn read_logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; VOCAB];
        self.gpu.dtoh(&self.ws.logits, &mut out)?;
        Ok(out)
    }

    pub fn read_logits_all(&self, rows: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows * VOCAB];
        self.gpu.dtoh_at::<f32>(self.ws.logits_all.ptr, &mut out)?;
        Ok(out)
    }

    /// In-place softmax (temperature + min_p) of `rows` verify logits rows in one launch.
    pub fn logits_softmax_rows(&self, rows: usize, inv_temp: f32, min_p: f32) -> Result<()> {
        ensure!(rows > 0 && rows <= 4, "logits rows {rows} out of range");
        self.gpu
            .softmax_minp(self.ws.logits_all.ptr, self.ws.logits_all.ptr, rows, VOCAB, inv_temp, min_p)
    }

    /// Gather p_i[draft_i] (target row probabilities) and q_i[draft_i] (draft row
    /// probabilities) for i in 0..k with one kernel + one D2H sync.
    pub fn gather_pq(&self, k: usize, drafts: &[u32]) -> Result<Vec<f32>> {
        ensure!(k > 0 && k <= 3 && drafts.len() >= k, "gather_pq k={k}");
        let toks: Vec<i32> = drafts[..k].iter().map(|&t| t as i32).collect();
        self.gpu.htod_i32(self.ws.moe_idx.ptr, &toks)?;
        self.gpu.gather_pq(
            self.ws.logits_all.ptr,
            self.ws.draft_probs.ptr,
            self.ws.moe_idx.ptr,
            k,
            VOCAB,
            self.ws.argmax_ids.ptr,
        )?;
        let mut out = vec![0f32; 2 * k];
        self.gpu.dtoh_at::<f32>(self.ws.argmax_ids.ptr, &mut out)?;
        Ok(out)
    }

    pub fn logits_row_prob(&self, row: usize, tok: u32) -> Result<f32> {
        ensure!(row < 4 && (tok as usize) < VOCAB, "logits_row_prob out of range");
        let p = self.ws.logits_all.ptr + (row * VOCAB * 4 + tok as usize * 4) as u64;
        let mut v = [0f32; 1];
        self.gpu.dtoh_at::<f32>(p, &mut v)?;
        Ok(v[0])
    }

    fn sample_prob_vec(&self, p: u64, q: u64, residual: bool, u: f32) -> Result<u32> {
        const CHUNK: usize = 1024;
        let nblocks = VOCAB.div_ceil(CHUNK);
        let partials = self.ws.moe_ytmp.ptr;
        let rflag = i32::from(residual);
        self.gpu.sample_part(p, q, rflag, VOCAB, CHUNK, partials)?;
        self.gpu.sample_finish(
            p,
            q,
            rflag,
            VOCAB,
            CHUNK,
            partials,
            nblocks,
            u,
            self.ws.argmax_ids.ptr,
        )?;
        let mut id = [0i32; 1];
        self.gpu.dtoh_at::<i32>(self.ws.argmax_ids.ptr, &mut id)?;
        Ok(id[0] as u32)
    }

    pub fn logits_row_sample(&self, row: usize, u: f32) -> Result<u32> {
        ensure!(row < 4, "logits row {row} out of range");
        let p = self.ws.logits_all.ptr + (row * VOCAB * 4) as u64;
        self.sample_prob_vec(p, 0, false, u)
    }

    pub fn residual_sample_rows(&self, p_row: usize, q_row: usize, u: f32) -> Result<u32> {
        ensure!(p_row < 4 && q_row < 4, "residual rows out of range");
        let p = self.ws.logits_all.ptr + (p_row * VOCAB * 4) as u64;
        let q = self.ws.draft_probs.ptr + (q_row * VOCAB * 4) as u64;
        self.sample_prob_vec(p, q, true, u)
    }

    pub fn draft_softmax_and_sample(
        &self,
        step: usize,
        inv_temp: f32,
        min_p: f32,
        u: f32,
    ) -> Result<u32> {
        ensure!(step < 4, "draft step {step} out of range");
        let logits = self.ws.logits_all.ptr;
        let probs = self.ws.draft_probs.ptr + (step * VOCAB * 4) as u64;
        self.gpu.softmax_minp(logits, probs, 1, VOCAB, inv_temp, min_p)?;
        self.sample_prob_vec(probs, 0, false, u)
    }

    pub fn draft_prob(&self, step: usize, tok: u32) -> Result<f32> {
        ensure!(step < 4 && (tok as usize) < VOCAB, "draft_prob out of range");
        let p = self.ws.draft_probs.ptr + (step * VOCAB * 4 + tok as usize * 4) as u64;
        let mut v = [0f32; 1];
        self.gpu.dtoh_at::<f32>(p, &mut v)?;
        Ok(v[0])
    }

    pub fn draft_sample(&self, step: usize, u: f32) -> Result<u32> {
        ensure!(step < 4, "draft step {step} out of range");
        let p = self.ws.draft_probs.ptr + (step * VOCAB * 4) as u64;
        self.sample_prob_vec(p, 0, false, u)
    }

    /// Node-side verify forward (matches head's spec_verify_greedy forward exactly).
    pub fn tp_node_verify(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        self.forward_chunk_ex(tokens, pos0, 2, true, None)
    }

    /// Node-side commit of a verify round: rollback GDP + cur_pos to the accepted prefix.
    pub fn tp_node_commit(&mut self, acc: usize, k: usize, pos0: usize) -> Result<()> {
        ensure!(k <= 3, "commit width {} exceeds 3 drafts", k);
        ensure!(acc <= k, "commit acc {acc} > k {k}");
        let step = acc
            .checked_add(1)
            .ok_or_else(|| anyhow!("commit acc overflow acc={acc}"))?;
        let end = pos0
            .checked_add(step)
            .ok_or_else(|| anyhow!("commit position overflow pos0={pos0} acc={acc}"))?;
        ensure!(end <= self.max_seq, "commit pos {end} exceeds max_seq {}", self.max_seq);
        if acc < k {
            self.restore_gdp_ckpt(acc)?;
        }
        self.cur_pos = end;
        Ok(())
    }

    pub fn mtp_available(&self) -> bool {
        self.weights.mtp.is_some() && self.mtp_kv.is_some()
    }

    fn hidden_hist_ptr(&self, tok_off: usize, t: usize) -> Result<u64> {
        ensure!(!self.hidden_hist.is_empty(), "hidden_hist missing with MTP enabled");
        let rows_end = tok_off
            .checked_add(t)
            .ok_or_else(|| anyhow!("hidden_hist range overflow off={tok_off} t={t}"))?;
        ensure!(
            rows_end <= self.seq_cap,
            "hidden_hist range {tok_off}..{rows_end} exceeds seq_cap {}",
            self.seq_cap
        );
        let off = tok_off
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| anyhow!("hidden_hist byte offset overflow off={tok_off}"))?;
        Ok(self.hidden_hist.ptr + off as u64)
    }

    fn mtp_cache_only(&mut self, tokens: &[u32], hidden_hist_off: usize, pos0: usize) -> Result<()> {
        let t = tokens.len();
        ensure!(t > 0 && t <= MAX_CHUNK, "mtp cache_only chunk {t}");
        let end = pos0
            .checked_add(t)
            .ok_or_else(|| anyhow!("mtp position overflow pos0={pos0} t={t}"))?;
        ensure!(end <= self.max_seq, "mtp pos {end} exceeds max_seq {}", self.max_seq);
        self.ensure_seq_capacity(end)?;
        let hidden_ptr = self.hidden_hist_ptr(hidden_hist_off, t)?;
        let mtp = self.weights.mtp.as_ref().ok_or_else(|| anyhow!("mtp weights missing"))?;
        let kv = self.mtp_kv.as_ref().ok_or_else(|| anyhow!("mtp kv missing"))?;
        let tok_i32: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        self.gpu.htod_i32(self.ws.tokens.ptr, &tok_i32)?;
        self.gpu.mtp_prepare_batch(
            self.weights.embed.ptr(),
            self.ws.tokens.ptr,
            hidden_ptr,
            mtp.norm_e.ptr(),
            mtp.norm_h.ptr(),
            self.ws.mtp_in.ptr,
            t,
        )?;
        self.linear(&mtp.mtp_linear, self.ws.mtp_in.ptr, t, self.ws.mtp_res.ptr, 0)?;
        self.gpu.mtp_rms_norm(self.ws.mtp_res.ptr, mtp.attn_norm.ptr(), self.ws.norm_a.ptr, t)?;
        self.linear(&mtp.dsa.qkv, self.ws.norm_a.ptr, t, self.ws.dsa_qkv.ptr, 0)?;
        self.gpu.dsa_kv_append(
            self.ws.dsa_qkv.ptr,
            kv.kc.ptr,
            kv.vc.ptr,
            kv.ks.ptr,
            kv.vs.ptr,
            pos0,
            t,
            DSA_ATTN_OUT,
        )?;
        self.linear_bf16(&mtp.dsa.idx_kw, self.ws.norm_a.ptr, t, self.ws.idx_kw.ptr, 0)?;
        self.gpu.dsa_indexer_prepare(
            0,
            self.ws.idx_kw.ptr,
            mtp.dsa.idx_k_norm_w.ptr(),
            mtp.dsa.idx_k_norm_b.ptr(),
            pos0,
            t,
            kv.idx_k.ptr,
            kv.idx_ks.ptr,
            0,
            0,
        )?;
        Ok(())
    }

    fn mtp_full_step_prep(&mut self, token: u32, hidden: MtpHiddenRef, pos: usize) -> Result<()> {
        ensure!(pos < self.max_seq, "mtp pos {pos} >= max_seq {}", self.max_seq);
        self.ensure_seq_capacity(pos + 1)?;
        let hidden_ptr = match hidden {
            MtpHiddenRef::Hist(tok_off) => self.hidden_hist_ptr(tok_off, 1)?,
            MtpHiddenRef::WsHidden => self.ws.hidden.ptr,
        };
        let mtp = self.weights.mtp.as_ref().ok_or_else(|| anyhow!("mtp weights missing"))?;
        let kv = self.mtp_kv.as_ref().ok_or_else(|| anyhow!("mtp kv missing"))?;
        let ws = &self.ws;
        self.gpu.mtp_prepare_one(
            self.weights.embed.ptr(),
            token as i32,
            hidden_ptr,
            mtp.norm_e.ptr(),
            mtp.norm_h.ptr(),
            ws.mtp_in.ptr,
        )?;
        self.linear(&mtp.mtp_linear, ws.mtp_in.ptr, 1, ws.mtp_res.ptr, 0)?;
        self.gpu.mtp_rms_norm(ws.mtp_res.ptr, mtp.attn_norm.ptr(), ws.norm_a.ptr, 1)?;
        self.gpu.mtp_rms_norm(
            ws.mtp_res.ptr,
            mtp.moe.shortcut_norm.ptr(),
            ws.norm_b.ptr,
            1,
        )?;
        self.run_dsa_kv(kv, &mtp.dsa, pos, 1, DSA_HEADS, DSA_ATTN_OUT, DSA_ATTN_OUT + 2 * DSA_KV_DIM, DSA_ATTN_OUT, false)?;
        self.run_moe_routed_partial(&mtp.moe, 1, EXPERT_INTER, EXPERT_INTER, false)?;
        self.gpu.mtp_add_rms_norm(
            ws.mtp_res.ptr,
            ws.out_a.ptr,
            mtp.ffn_norm.ptr(),
            ws.norm_a.ptr,
            1,
        )?;
        self.linear(&mtp.moe.shared_w1, ws.norm_a.ptr, 1, ws.ffn_h.ptr, 1)?;
        self.linear(&mtp.moe.shared_w2, ws.ffn_h.ptr, 1, ws.out_a.ptr, 0)?;
        self.gpu.latent_rmsnorm(ws.y_lat.ptr, mtp.moe.latent_norm.ptr(), ws.y_lat_norm.ptr, 1)?;
        self.linear_bf16(&mtp.moe.up_proj, ws.y_lat_norm.ptr, 1, ws.out_a.ptr, 2)?;
        self.gpu.mtp_add_rms_norm(
            ws.mtp_res.ptr,
            ws.out_a.ptr,
            mtp.final_norm.ptr(),
            ws.hidden.ptr,
            1,
        )?;
        Ok(())
    }

    /// Compute the MTP draft lm_head logits for the hidden row in `ws.hidden`.
    /// Under TP2 the draft vocab is sharded exactly like the trunk lm_head: both
    /// ranks exchange the 6 KiB hidden row, compute their local NVFP4 half, and
    /// FP32-all-reduce the 1 MiB logits row. The node runs `tp_node_draft`.
    fn draft_lm_head_head(&mut self, step: usize) -> Result<()> {
        let ws = &self.ws;
        if self.geom.is_tp() {
            let half = VOCAB / 2;
            let tp = self
                .tp
                .as_ref()
                .ok_or_else(|| anyhow!("draft_lm_head_head: TP geometry without TpRank"))?;
            ensure!(tp.is_head, "draft_lm_head_head called on a node");
            self.gpu.d2d_copy(ws.out_a.ptr, ws.hidden.ptr, HIDDEN * 2)?;
            tp.broadcast_op(&super::tp::Op::Draft { step })?;
            tp.all_reduce_bf16(self.gpu.stream, ws.out_a.ptr, HIDDEN)?;
            self.tp_check_abort()?;
            self.gpu.memset_zero_async(ws.logits_all.ptr, VOCAB * 4)?;
            let q = self
                .weights
                .lm_head_draft
                .as_ref()
                .ok_or_else(|| anyhow!("draft_lm_head_head: lm_head_draft missing"))?;
            ensure!(
                q.n == half && q.k == HIDDEN,
                "draft_lm_head_head: local draft shape {}x{} != expected {half}x{HIDDEN}",
                q.n,
                q.k
            );
            let off = self.geom.rank * half;
            self.gpu.nvfp4_gemv(
                q.codes_ptr(),
                q.scales_ptr(),
                q.s2_ptr(),
                ws.out_a.ptr,
                ws.logits_all.ptr,
                q.n,
                q.k,
                1,
                VOCAB,
                off,
                0,
                -1,
            )?;
            tp.all_reduce_f32(self.gpu.stream, ws.logits_all.ptr, VOCAB)?;
            self.tp_check_abort()?;
            Ok(())
        } else {
            if let Some(q) = &self.weights.lm_head_draft {
                let n = q.n;
                self.gpu.nvfp4_gemv(
                    q.codes_ptr(),
                    q.scales_ptr(),
                    q.s2_ptr(),
                    ws.hidden.ptr,
                    ws.logits_all.ptr,
                    q.n,
                    q.k,
                    1,
                    n,
                    0,
                    0,
                    -1,
                )
            } else {
                self.matmul_f32(&self.weights.lm_head, ws.hidden.ptr, 1, ws.logits_all.ptr)
            }
        }
    }

    /// Node side of the draft step: mirror `draft_lm_head_head`'s collectives.
    pub fn tp_node_draft(&mut self) -> Result<()> {
        ensure!(self.geom.is_tp(), "tp_node_draft requires TP geometry");
        let half = VOCAB / 2;
        let tp = self
            .tp
            .as_ref()
            .ok_or_else(|| anyhow!("tp_node_draft: TpRank missing"))?;
        ensure!(!tp.is_head, "tp_node_draft called on the head");
        let ws = &self.ws;
        self.gpu.memset_zero_async(ws.out_a.ptr, HIDDEN * 2)?;
        tp.all_reduce_bf16(self.gpu.stream, ws.out_a.ptr, HIDDEN)?;
        self.tp_check_abort()?;
        self.gpu.memset_zero_async(ws.logits_all.ptr, VOCAB * 4)?;
        let q = self
            .weights
            .lm_head_draft
            .as_ref()
            .ok_or_else(|| anyhow!("tp_node_draft: lm_head_draft missing"))?;
        ensure!(
            q.n == half && q.k == HIDDEN,
            "tp_node_draft: local draft shape {}x{} != expected {half}x{HIDDEN}",
            q.n,
            q.k
        );
        let off = self.geom.rank * half;
        self.gpu.nvfp4_gemv(
            q.codes_ptr(),
            q.scales_ptr(),
            q.s2_ptr(),
            ws.out_a.ptr,
            ws.logits_all.ptr,
            q.n,
            q.k,
            1,
            VOCAB,
            off,
            0,
            -1,
        )?;
        tp.all_reduce_f32(self.gpu.stream, ws.logits_all.ptr, VOCAB)?;
        self.tp_check_abort()?;
        Ok(())
    }

    fn mtp_full_step(&mut self, token: u32, hidden: MtpHiddenRef, pos: usize) -> Result<u32> {
        self.mtp_full_step_prep(token, hidden, pos)?;
        self.draft_lm_head_head(0)?;
        let ws = &self.ws;
        self.gpu.argmax_rows(ws.logits_all.ptr, ws.argmax_ids.ptr, 1)?;
        let mut id = [0i32; 1];
        self.gpu.dtoh_at::<i32>(ws.argmax_ids.ptr, &mut id)?;
        Ok(id[0] as u32)
    }

    /// Warm the MTP layer's KV cache for prompt pairs (p = 0 .. L-2):
    /// pair p = (trunk hidden h_p, next token x_{p+1}).
    pub fn spec_warm_prompt(&mut self, prompt: &[u32]) -> Result<()> {
        if !self.mtp_available() {
            return Ok(());
        }
        let l = prompt.len();
        if l <= 1 {
            return Ok(());
        }
        ensure!(
            l <= self.max_seq,
            "spec_warm_prompt len {l} exceeds max_seq {}",
            self.max_seq
        );
        // Grow before every mtp_cache_only call; hidden_hist pointers are
        // recomputed inside mtp_cache_only after its ensure_seq_capacity.
        self.ensure_seq_capacity(l)?;
        let total = l - 1;
        let mut p0 = 0usize;
        while p0 < total {
            let n = (total - p0).min(MAX_CHUNK);
            self.mtp_cache_only(&prompt[p0 + 1..p0 + 1 + n], p0, p0)?;
            p0 += n;
        }
        Ok(())
    }

    /// Commit `commit_toks` (pairs starting at MTP index `mtp_start_pos`) into the MTP KV
    /// cache and then draft up to `depth` tokens autoregressively through the MTP layer.
    pub fn mtp_commit_and_draft(
        &mut self,
        mtp_start_pos: usize,
        commit_toks: &[u32],
        depth: usize,
    ) -> Result<Vec<u32>> {
        if !self.mtp_available() || depth == 0 {
            return Ok(Vec::new());
        }
        let cnt = commit_toks.len();
        ensure!(cnt >= 1, "empty commit_toks");
        let p = mtp_start_pos
            .checked_add(cnt - 1)
            .ok_or_else(|| anyhow!("mtp position overflow start={mtp_start_pos} cnt={cnt}"))?;
        ensure!(p < self.max_seq, "mtp pos {p} >= max_seq {}", self.max_seq);
        // Grow all sequence buffers up front; mtp_cache_only / mtp_full_step
        // also resolve hidden_hist pointers only after their own ensure.
        let need = p.saturating_add(depth).min(self.max_seq);
        self.ensure_seq_capacity(need)?;
        if cnt > 1 {
            self.mtp_cache_only(&commit_toks[..cnt - 1], mtp_start_pos, mtp_start_pos)?;
        }
        let d0 = self.mtp_full_step(commit_toks[cnt - 1], MtpHiddenRef::Hist(p), p)?;
        let mut drafts = vec![d0];
        for d in 1..depth {
            let Some(pos) = p.checked_add(d) else { break };
            if pos >= self.max_seq {
                break;
            }
            let out = self.mtp_full_step(drafts[d - 1], MtpHiddenRef::WsHidden, pos)?;
            drafts.push(out);
        }
        Ok(drafts)
    }

    /// Stochastic-draft variant of [`Self::mtp_commit_and_draft`]: each draft step's
    /// logits are softmaxed on GPU into `draft_probs[step]` and sampled on GPU.
    pub fn mtp_commit_and_draft_sampled_gpu(
        &mut self,
        mtp_start_pos: usize,
        commit_toks: &[u32],
        depth: usize,
        inv_temp: f32,
        min_p: f32,
        rng: &mut Rng,
    ) -> Result<Vec<u32>> {
        if !self.mtp_available() || depth == 0 {
            return Ok(Vec::new());
        }
        let cnt = commit_toks.len();
        ensure!(cnt >= 1, "empty commit_toks");
        let p = mtp_start_pos
            .checked_add(cnt - 1)
            .ok_or_else(|| anyhow!("mtp position overflow start={mtp_start_pos} cnt={cnt}"))?;
        ensure!(p < self.max_seq, "mtp pos {p} >= max_seq {}", self.max_seq);
        let need = p.saturating_add(depth).min(self.max_seq);
        self.ensure_seq_capacity(need)?;
        if cnt > 1 {
            self.mtp_cache_only(&commit_toks[..cnt - 1], mtp_start_pos, mtp_start_pos)?;
        }
        let mut drafts = Vec::with_capacity(depth);
        for d in 0..depth {
            if d == 0 {
                self.mtp_full_step_prep(commit_toks[cnt - 1], MtpHiddenRef::Hist(p), p)?;
            } else {
                let Some(pos) = p.checked_add(d) else { break };
                if pos >= self.max_seq {
                    break;
                }
                let prev = *drafts.last().unwrap();
                self.mtp_full_step_prep(prev, MtpHiddenRef::WsHidden, pos)?;
            }
            self.draft_lm_head_head(d)?;
            let u = rng.next_f32();
            let tok = self.draft_softmax_and_sample(d, inv_temp, min_p, u)?;
            drafts.push(tok);
        }
        Ok(drafts)
    }

    fn restore_gdp_ckpt(&self, t: usize) -> Result<()> {
        ensure!(t < 4, "GDP checkpoint slot {t} out of range 0..4");
        let rc = self
            .gdp_rec_ckpt
            .as_ref()
            .ok_or_else(|| anyhow!("GDP rollback requested at slot {t} but gdp_rec_ckpt is not allocated"))?;
        let cc = self
            .gdp_conv_ckpt
            .as_ref()
            .ok_or_else(|| anyhow!("GDP rollback requested at slot {t} but gdp_conv_ckpt is not allocated"))?;
        let rec_elems = self.geom.gdp_state_floats();
        let conv_elems = self.geom.gdp_conv_elems();
        for layer in 0..GDP_LAYERS {
            let rec_dst = self.gdp_rec.ptr + (layer * rec_elems * 4) as u64;
            let rec_src = rc.ptr + ((layer * 4 + t) * rec_elems * 4) as u64;
            self.gpu.d2d_copy(rec_dst, rec_src, rec_elems * 4)?;
            let conv_dst = self.gdp_conv.ptr + (layer * conv_elems * 2) as u64;
            let conv_src = cc.ptr + ((layer * 4 + t) * conv_elems * 2) as u64;
            self.gpu.d2d_copy(conv_dst, conv_src, conv_elems * 2)?;
        }
        Ok(())
    }

    /// Verify `anchor` + greedy `drafts` at trunk position `pos0`. Returns
    /// (accepted_draft_count, licensed_tokens = accepted drafts + bonus).
    /// Rolls the GDP state (and cur_pos) back to the accepted prefix.
    pub fn spec_verify_greedy(
        &mut self,
        anchor: u32,
        drafts: &[u32],
        pos0: usize,
    ) -> Result<(usize, Vec<u32>)> {
        let k = drafts.len();
        ensure!(1 + k <= 4, "spec width {} exceeds 4", 1 + k);
        let end = pos0
            .checked_add(1 + k)
            .ok_or_else(|| anyhow!("spec verify position overflow pos0={pos0} k={k}"))?;
        ensure!(end <= self.max_seq, "spec verify pos {end} exceeds max_seq {}", self.max_seq);
        self.ensure_seq_capacity(end)?;
        let mut toks = Vec::with_capacity(1 + k);
        toks.push(anchor);
        toks.extend_from_slice(drafts);
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::Verify { tokens: toks.clone(), pos0 })?;
            }
        }
        self.forward_chunk_ex(&toks, pos0, 2, true, None)?;
        let mut preds = vec![0i32; 1 + k];
        self.gpu.dtoh_at::<i32>(self.ws.argmax_ids.ptr, &mut preds)?;
        let mut acc = 0usize;
        while acc < k && preds[acc] as u32 == drafts[acc] {
            acc += 1;
        }
        let bonus = preds[acc] as u32;
        let mut licensed = Vec::with_capacity(acc + 1);
        licensed.extend_from_slice(&drafts[..acc]);
        licensed.push(bonus);
        // Apply the head's local rollback before telling the node to commit so
        // a missing checkpoint fails without leaving the node committed.
        if acc < k {
            self.restore_gdp_ckpt(acc)?;
        }
        self.cur_pos = pos0 + 1 + acc;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::Commit { acc, k, pos0 })?;
            }
        }
        Ok((acc, licensed))
    }

    /// Stochastic TP verify forward: runs the same trunk verify pass as
    /// `spec_verify_greedy` but returns the full f32 logits rows `[0..=k]`
    /// (row `i` is the target distribution after `anchor + drafts[..i]`).
    /// The caller decides acceptance/residual sampling on the host and then
    /// calls [`Self::spec_commit`] with the accepted draft count.
    pub fn spec_verify_forward(
        &mut self,
        anchor: u32,
        drafts: &[u32],
        pos0: usize,
    ) -> Result<()> {
        let k = drafts.len();
        ensure!(1 + k <= 4, "spec width {} exceeds 4", 1 + k);
        let end = pos0
            .checked_add(1 + k)
            .ok_or_else(|| anyhow!("spec verify position overflow pos0={pos0} k={k}"))?;
        ensure!(end <= self.max_seq, "spec verify pos {end} exceeds max_seq {}", self.max_seq);
        self.ensure_seq_capacity(end)?;
        let mut toks = Vec::with_capacity(1 + k);
        toks.push(anchor);
        toks.extend_from_slice(drafts);
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::Verify { tokens: toks.clone(), pos0 })?;
            }
        }
        self.forward_chunk_ex(&toks, pos0, 3, true, None)?;
        Ok(())
    }

    /// Commit a stochastic verify round: roll back GDP + cur_pos to the accepted
    /// draft prefix and broadcast `Commit` to the TP node.
    pub fn spec_commit(&mut self, acc: usize, k: usize, pos0: usize) -> Result<()> {
        ensure!(k <= 3, "commit width {} exceeds 3 drafts", k);
        ensure!(acc <= k, "commit acc {acc} > k {k}");
        if acc < k {
            self.restore_gdp_ckpt(acc)?;
        }
        self.cur_pos = pos0
            .checked_add(1)
            .and_then(|v| v.checked_add(acc))
            .ok_or_else(|| anyhow!("commit position overflow pos0={pos0} acc={acc}"))?;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::Commit { acc, k, pos0 })?;
            }
        }
        Ok(())
    }
}

/// Reference top-2048 selection (parity oracle; runtime now uses the fused
/// `dsa_indexer_select` kernel in `gpu.rs`).
#[allow(dead_code)]
fn topk_2048(scores: &[f32]) -> Vec<u32> {
    let mut keyed: Vec<(u64, u32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let fs = if s == 0.0 { 0.0f32 } else { s };
            let bits = fs.to_bits();
            let ordered = if bits & 0x8000_0000 != 0 { !bits } else { bits ^ 0x8000_0000 };
            let key = ((ordered as u64) << 32) | ((0xffff_ffffu32 - i as u32) as u64);
            (key, i as u32)
        })
        .collect();
    keyed.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    keyed.truncate(INDEXER_TOPK);
    keyed.into_iter().map(|(_, i)| i).collect()
}

/// Reference MoE routing: score = sigmoid(logit); rank by score + bias (ties lower expert);
/// weights = score_selected * (3.16 / sum(scores)).
#[allow(dead_code)]
fn route_top10(logits: &[f32], biases: &[f32]) -> ([usize; TOP_K], [f32; TOP_K]) {
    let mut sc = [0f32; EXPERTS];
    let mut keyed: Vec<(f32, usize)> = Vec::with_capacity(EXPERTS);
    for e in 0..EXPERTS {
        let s = 1.0f32 / (1.0f32 + (-logits[e]).exp());
        sc[e] = s;
        keyed.push((s + biases[e], e));
    }
    keyed.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut ids = [0usize; TOP_K];
    let mut wts = [0f32; TOP_K];
    let mut sum = 0f32;
    for k in 0..TOP_K {
        ids[k] = keyed[k].1;
        sum += sc[ids[k]];
    }
    let inv = if sum > 0.0 { ROUTED_SCALE / sum } else { 0.0 };
    for k in 0..TOP_K {
        wts[k] = sc[ids[k]] * inv;
    }
    (ids, wts)
}

// -----------------------------------------------------------------------------
// Sampling (host-side over logits)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

pub struct Rng {
    state: u64,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15) | 1 }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = z;
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Sample one token from logits. Applies penalties (optional), temperature, top-k, top-p, min-p.
pub fn sample_token(
    logits: &[f32],
    params: &SamplingParams,
    prompt_tokens: &[u32],
    generated: &[u32],
    rng: &mut Rng,
) -> u32 {
    let mut l = logits.to_vec();
    if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
        // Count generated + prompt token occurrences (OpenAI applies to all seen tokens).
        let mut counts = std::collections::HashMap::<u32, u32>::new();
        for &t in prompt_tokens.iter().chain(generated.iter()) {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (tok, cnt) in counts {
            let idx = tok as usize;
            if idx < l.len() {
                l[idx] -= params.presence_penalty + params.frequency_penalty * cnt as f32;
            }
        }
    }
    if params.temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..l.len() {
            if l[i] > l[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let temp = params.temperature;
    for v in l.iter_mut() {
        *v /= temp;
    }
    // Softmax probabilities
    let mut mx = f32::NEG_INFINITY;
    for &v in &l {
        if v > mx {
            mx = v;
        }
    }
    let mut norm = 0.0f64;
    let mut probs: Vec<f32> = l.iter().map(|&v| {
        let p = (v - mx) as f64;
        let e = if p < -745.0 { 0.0 } else { p.exp() };
        norm += e;
        e as f32
    }).collect();
    if norm <= 0.0 {
        return 0;
    }
    let inv = 1.0 / norm as f32;
    for p in probs.iter_mut() {
        *p *= inv;
    }
    // min_p
    if params.min_p > 0.0 {
        let mut pmax = 0.0f32;
        for &p in &probs {
            if p > pmax {
                pmax = p;
            }
        }
        let thresh = params.min_p * pmax;
        for p in probs.iter_mut() {
            if *p < thresh {
                *p = 0.0;
            }
        }
    }
    // Build candidate list sorted desc by probability
    let mut cand: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0)
        .map(|(i, &p)| (i as u32, p))
        .collect();
    cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    if params.top_k > 0 && cand.len() > params.top_k {
        cand.truncate(params.top_k);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cand {
            keep += 1;
            cum += p;
            if cum >= params.top_p {
                break;
            }
        }
        cand.truncate(keep.max(1));
    }
    let sum: f64 = cand.iter().map(|&(_, p)| p as f64).sum();
    if sum <= 0.0 {
        return cand.first().map(|x| x.0).unwrap_or(0);
    }
    let r = rng.next_f32() as f64 * sum;
    let mut acc = 0.0f64;
    for (tok, p) in cand {
        acc += p as f64;
        if r <= acc {
            return tok;
        }
    }
    // fallback: argmax
    let mut best = 0usize;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best as u32
}
