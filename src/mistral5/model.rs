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
//!
//! The continuous-batching slot engine shares the same cache and entry format
//! (`Op::SlotForward { prefix_len }` + `Op::PrefixAck` handshake): a slot's
//! prefill restores/captures its own KV, GDP, `hidden_hist`, `last_hidden` and
//! `cur_pos`, and post-hit MTP warm/draft recomputes MTP KV from the restored
//! `hidden_hist` exactly like the single-sequence path. Slot and single-path
//! entries are interchangeable under the same model tag because both use the
//! same deterministic contiguous forward state layout. Pixtral vision works in
//! both paths: the head/TP1 runs the vision tower before announcing a forward,
//! TP2 broadcasts the projected embeddings in lockstep, and media prompts never
//! hit or populate the text-only prefix cache.

use super::config::*;
use super::tp::shard::TpGeom;
use super::gpu::{DevBuf, Gpu};
use super::vision::{self, ImageInput, ImageMeta};
use super::weights::*;
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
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

/// Maximum number of independent per-sequence state slots for batched decode.
/// Small-T linear/MoE kernels support T <= 8 rows per launch; MTP verify packs
/// up to 4 rows per slot (anchor + 3 drafts), so batched verify extends the
/// small-T kernels and `ws.logits_all` to `MAX_SLOT_ROWS`.
pub const MAX_BATCH_SLOTS: usize = 8;
/// Maximum number of active sequences packed into one plain batched decode forward.
pub const MAX_BATCH_DECODE: usize = 8;
/// Maximum rows in one MTP verify group (anchor + up to 3 drafts).
pub const MAX_MTP_GROUP_ROWS: usize = 4;
/// Maximum packed rows in one slot-engine forward (all slots verifying at width 4).
pub const MAX_SLOT_ROWS: usize = MAX_BATCH_SLOTS * MAX_MTP_GROUP_ROWS; // 32
/// Maximum rows held by the per-slot stochastic draft-probability workspace.
pub const MAX_DRAFT_ROWS: usize = MAX_BATCH_SLOTS * MAX_MTP_GROUP_ROWS; // 32

/// One packed decode work item for [`Mistral5Model::decode_batch`] /
/// `Op::BatchDecode`: advance `slot` by one `token`, returning that slot's
/// next-token logits. `reset` zeroes the slot's GDP state and rewinds its
/// position to 0 before forwarding the token (used when starting a sequence
/// without a `prefill_slot` call).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchStep {
    pub slot: u32,
    pub token: u32,
    #[serde(default)]
    pub reset: bool,
}

impl BatchStep {
    pub fn new(slot: usize, token: u32) -> Self {
        Self { slot: slot as u32, token, reset: false }
    }
    pub fn reset(slot: usize, token: u32) -> Self {
        Self { slot: slot as u32, token, reset: true }
    }
}

/// One MTP verify group for a slot: process `anchor` at `pos0` plus the draft
/// guesses at `pos0+1..`, zeroing/using that slot's per-slot hidden history and
/// GDP checkpoints. Broadcast by the TP2 head via `Op::SlotVerify`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SlotMtpVerify {
    pub slot: u32,
    pub anchor: u32,
    pub drafts: Vec<u32>,
    pub pos0: usize,
}

impl SlotMtpVerify {
    pub fn rows(&self) -> usize {
        1 + self.drafts.len()
    }
}

/// One MTP verify commit decision: keep `acc` drafts out of `k`, rolling the
/// slot's GDP state back to checkpoint `acc` and advancing `cur_pos` to
/// `pos0 + 1 + acc`. Broadcast by the TP2 head via `Op::SlotCommit`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SlotCommit {
    pub slot: u32,
    pub acc: usize,
    pub k: usize,
    pub pos0: usize,
}

/// Row layout returned by [`Mistral5Model::slot_verify_round`]: `plain_rows[i]`
/// is the logits row for `plain[i]`; `mtp_rows[i]` is `(start, len)` for
/// `mtp[i]` (anchor + drafts, len `1 + k`).
#[derive(Clone, Debug, Default)]
pub struct SlotRoundLayout {
    pub plain_rows: Vec<usize>,
    pub mtp_rows: Vec<(usize, usize)>,
    pub total_rows: usize,
}

/// Device pointers of one per-DSA-layer KV/indexer cache buffer set.
#[derive(Clone, Copy, Debug, Default)]
struct KvPtrs {
    kc: u64,
    vc: u64,
    ks: u64,
    vs: u64,
    idx_k: u64,
    idx_ks: u64,
}

/// Device pointers identifying the recurrent state (KV caches + GDP state) of
/// one token row in a packed forward. Owned by value so the packed forward
/// core can be `&self` while slot buffers live inside `self.slots`.
#[derive(Clone, Copy, Debug)]
struct RowState {
    /// Absolute token position of this row's input token.
    pos: usize,
    gdp_rec: u64,
    gdp_conv: u64,
    kv: [KvPtrs; 8],
    /// Optional per-row GDP checkpoint destinations for a verify group
    /// (`ckpt_rec`/`ckpt_conv` are layer-0 buffers laid out `[GDP_LAYERS][4]`
    /// state bytes; `ckpt_idx` is this row's verify-row index, 0..=3).
    ckpt_rec: u64,
    ckpt_conv: u64,
    ckpt_idx: usize,
    /// Optional destination for this row's final hidden vector (slot MTP
    /// hidden history update), 0 = none.
    hidden_dst: u64,
}

impl RowState {
    fn base(pos: usize, gdp_rec: u64, gdp_conv: u64, kv: [KvPtrs; 8]) -> Self {
        Self {
            pos,
            gdp_rec,
            gdp_conv,
            kv,
            ckpt_rec: 0,
            ckpt_conv: 0,
            ckpt_idx: 0,
            hidden_dst: 0,
        }
    }
}

/// State layout for a packed forward pass.
enum FwdState {
    /// One contiguous sequence `pos0..pos0+t` sharing a single state slot
    /// (the existing single-sequence path and slot prefill).
    Contig(RowState),
    /// Independent per-row slots/positions (batched decode, one token/slot,
    /// or a packed verify round with slot groups).
    Rows(Vec<RowState>),
}

struct PlannedPlainRow {
    slot: usize,
    base: usize,
    reset: bool,
    token: u32,
}

struct PlannedMtpGroup {
    slot: usize,
    pos0: usize,
    anchor: u32,
    drafts: Vec<u32>,
    ckpt_rec: u64,
    ckpt_conv: u64,
}

struct SlotRoundPlan {
    plain: Vec<PlannedPlainRow>,
    mtp: Vec<PlannedMtpGroup>,
    layout: SlotRoundLayout,
}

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

impl KvLayer {
    fn empty() -> Self {
        Self {
            kc: DevBuf::empty(),
            vc: DevBuf::empty(),
            ks: DevBuf::empty(),
            vs: DevBuf::empty(),
            idx_k: DevBuf::empty(),
            idx_ks: DevBuf::empty(),
        }
    }
    fn ptrs(&self) -> KvPtrs {
        KvPtrs {
            kc: self.kc.ptr,
            vc: self.vc.ptr,
            ks: self.ks.ptr,
            vs: self.vs.ptr,
            idx_k: self.idx_k.ptr,
            idx_ks: self.idx_ks.ptr,
        }
    }
}

/// Independent per-sequence decode state for the concurrency MVP. Created by
/// [`Mistral5Model::alloc_slot`]; GPU buffers are allocated lazily on first
/// use (prefill/decode) at the same initial capacity as the main sequence
/// buffers and grow geometrically up to `max_seq`.
///
/// A slot owns the 8 DSA KV/indexer caches, GDP recurrent/conv state, its
/// own `cur_pos`, per-slot MTP state (`mtp_kv`, `hidden_hist`, lazy GDP verify
/// checkpoints) and its own `last_hidden` row. Prefix-cache capture/restore
/// works on these slot buffers via the shared [`PrefixCache`] (media prompts
/// are never cached). Pixtral vision embeddings are model-level scratch reused
/// per request and scattered during that slot's prefill chunks.
pub struct SeqSlot {
    pub id: usize,
    pub cur_pos: usize,
    cap: usize,
    kv: Vec<KvLayer>,
    gdp_rec: DevBuf,  // f32 [GDP_LAYERS][gdp_state_floats]
    gdp_conv: DevBuf, // bf16 [GDP_LAYERS][gdp_conv_elems]
    /// Final hidden row (bf16 [HIDDEN]) of the slot's last processed token,
    /// updated during slot prefill and restored from prefix snapshots so an
    /// exact-length prefix hit can run lm_head without forwarding.
    last_hidden: DevBuf,
    /// Per-slot MTP layer KV cache (single MTP layer, grown with slot cap).
    mtp_kv: KvLayer,
    /// Per-slot trunk hidden history [cap][HIDDEN] bf16 (MTP draft input and
    /// pair cache warm). Grown with slot capacity; copied during slot prefill
    /// and verify rounds.
    hidden_hist: DevBuf,
    /// Per-slot GDP verify checkpoints ([GDP_LAYERS][4] states), allocated
    /// lazily on the first MTP verify/warm for this slot on both TP ranks.
    mtp_rec_ckpt: Option<DevBuf>,
    mtp_conv_ckpt: Option<DevBuf>,
    /// Set once the MTP prompt KV cache has been warmed for the current sequence.
    mtp_warmed: bool,
}

impl SeqSlot {
    fn new(id: usize, dsa_layers: usize) -> Self {
        let mut kv = Vec::with_capacity(dsa_layers);
        for _ in 0..dsa_layers {
            kv.push(KvLayer::empty());
        }
        Self {
            id,
            cur_pos: 0,
            cap: 0,
            kv,
            gdp_rec: DevBuf::empty(),
            gdp_conv: DevBuf::empty(),
            last_hidden: DevBuf::empty(),
            mtp_kv: KvLayer::empty(),
            hidden_hist: DevBuf::empty(),
            mtp_rec_ckpt: None,
            mtp_conv_ckpt: None,
            mtp_warmed: false,
        }
    }
    fn is_allocated(&self) -> bool {
        self.cap > 0
    }
    fn kv_ptrs(&self) -> [KvPtrs; 8] {
        let mut out = [KvPtrs::default(); 8];
        for (i, l) in self.kv.iter().take(8).enumerate() {
            out[i] = l.ptrs();
        }
        out
    }
    fn state_ptr(&self, pos: usize) -> RowState {
        RowState::base(pos, self.gdp_rec.ptr, self.gdp_conv.ptr, self.kv_ptrs())
    }
}

/// Pure batch-packing plan: validates `steps` against per-slot current
/// positions (`slot_pos[slot]`, `None` = unoccupied/new slot) and returns one
/// `(slot, base_pos, reset)` per step in input order. `base_pos` is the input
/// token's absolute position after applying `reset`.
///
/// Rules: 1..=MAX_BATCH_DECODE steps; slot id < MAX_BATCH_SLOTS; slots unique
/// within a batch; `base_pos + 1 <= max_seq`.
fn plan_batch_steps(
    steps: &[BatchStep],
    slot_pos: &[Option<usize>],
    max_seq: usize,
) -> Result<Vec<(usize, usize, bool)>> {
    ensure!(!steps.is_empty(), "batch decode requires at least one step");
    ensure!(
        steps.len() <= MAX_BATCH_DECODE,
        "batch decode steps {} exceeds max {MAX_BATCH_DECODE}",
        steps.len()
    );
    let mut seen = [false; MAX_BATCH_SLOTS];
    let mut plan = Vec::with_capacity(steps.len());
    for (i, st) in steps.iter().enumerate() {
        let slot = st.slot as usize;
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "batch step {i}: slot {} out of range 0..{MAX_BATCH_SLOTS}",
            st.slot
        );
        ensure!(!seen[slot], "batch step {i}: duplicate slot {slot} in one batch");
        seen[slot] = true;
        ensure!(
            (st.token as usize) < VOCAB,
            "batch step {i}: token {} out of vocab {VOCAB}",
            st.token
        );
        let base = if st.reset {
            0
        } else {
            slot_pos.get(slot).and_then(|p| *p).unwrap_or(0)
        };
        let end = base
            .checked_add(1)
            .ok_or_else(|| anyhow!("batch step {i}: position overflow at slot {slot}"))?;
        ensure!(
            end <= max_seq,
            "batch step {i}: slot {slot} position {base} exceeds max_seq {max_seq}"
        );
        plan.push((slot, base, st.reset));
    }
    Ok(plan)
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
    logits_all: DevBuf,       // f32 [MAX_BATCH_DECODE][VOCAB]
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

/// Slice the sorted global `[IMG]` prompt positions for one forward chunk.
/// Advances `img_cursor` past this chunk's positions and returns the embedding
/// row of the first image token in the chunk plus the chunk-local positions
/// relative to `chunk_start` (None when the chunk contains no `[IMG]` tokens).
fn image_chunk_positions(
    image_positions: &[usize],
    chunk_start: usize,
    chunk_len: usize,
    img_cursor: &mut usize,
) -> Option<(usize, Vec<i32>)> {
    let chunk_end = chunk_start.saturating_add(chunk_len);
    while *img_cursor < image_positions.len() && image_positions[*img_cursor] < chunk_start {
        *img_cursor += 1;
    }
    let first_row = *img_cursor;
    let mut positions = Vec::new();
    while *img_cursor < image_positions.len() && image_positions[*img_cursor] < chunk_end {
        positions.push((image_positions[*img_cursor] - chunk_start) as i32);
        *img_cursor += 1;
    }
    if positions.is_empty() {
        None
    } else {
        Some((first_row, positions))
    }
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
    /// Per-sequence decode slots for batched decode (`MAX_BATCH_SLOTS`,
    /// lazily allocated GPU state). Independent of the single-sequence
    /// `kv`/`gdp_*`/`cur_pos` fields above, which remain the live path.
    slots: Vec<Option<SeqSlot>>,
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
    /// True while `forward_core` runs a packed per-slot row batch (`FwdState::Rows`),
    /// allowing linear layers to use the 32-row small-GEMM kernels for packed verify.
    /// The contiguous single-sequence/prefill path keeps its original T<=8 gate.
    row_batch_ext: std::sync::atomic::AtomicBool,
}

/// Source pointers for one sequence state snapshot (single-sequence buffers or
/// a [`SeqSlot`]'s per-slot buffers; both share the same [`PrefixEntry`] layout).
struct PrefixSnapshotSrc<'a> {
    kv: &'a [KvLayer],
    hidden_hist: &'a DevBuf,
    last_hidden: &'a DevBuf,
    gdp_rec: &'a DevBuf,
    gdp_conv: &'a DevBuf,
    cap: usize,
    has_hidden: bool,
}

/// Capture all sequence-dependent state after `prefix_len` tokens. Caller must
/// ensure GPU work is synchronized and `prefix_len <= src.cap`. All device
/// buffers are copied asynchronously into one pre-touched staging buffer (one
/// sync), then split into owned Vectors with CPU memcpy; this avoids ~100 ms of
/// page-fault overhead from issuing dozens of synchronous D2H copies into
/// freshly allocated host memory.
fn capture_prefix_snapshot(
    gpu: &Gpu,
    geom: &TpGeom,
    src: &PrefixSnapshotSrc,
    tokens: &[u32],
    prefix_len: usize,
    stage: &mut Vec<u8>,
) -> Result<prefix_cache::PrefixEntry> {
    ensure!(
        prefix_len > 0 && prefix_len <= tokens.len() && prefix_len <= src.cap,
        "capture prefix len {prefix_len} outside capacity {} / tokens {}",
        src.cap,
        tokens.len()
    );
    let rec_bytes = GDP_LAYERS * geom.gdp_state_floats() * 4;
    let conv_bytes = GDP_LAYERS * geom.gdp_conv_elems() * 2;
    let layer_lens = [
        checked_seq_bytes(prefix_len, prefix_cache::KC_PER_TOK, "kc")?,
        checked_seq_bytes(prefix_len, prefix_cache::VC_PER_TOK, "vc")?,
        checked_seq_bytes(prefix_len, prefix_cache::KS_PER_TOK, "ks")?,
        checked_seq_bytes(prefix_len, prefix_cache::VS_PER_TOK, "vs")?,
        checked_seq_bytes(prefix_len, prefix_cache::IDX_K_PER_TOK, "idx_k")?,
        checked_seq_bytes(prefix_len, prefix_cache::IDX_KS_PER_TOK, "idx_ks")?,
    ];
    let layer_bytes: usize = layer_lens.iter().sum();
    let hidden_bytes = if src.has_hidden {
        ensure!(!src.hidden_hist.is_empty(), "hidden_hist missing with MTP enabled");
        checked_seq_bytes(prefix_len, HIDDEN * 2, "hidden_hist")?
    } else {
        0
    };
    let last_bytes = HIDDEN * 2;
    ensure!(!src.last_hidden.is_empty(), "last_hidden missing for snapshot capture");
    let total = src
        .kv
        .len()
        .checked_mul(layer_bytes)
        .and_then(|x| x.checked_add(hidden_bytes))
        .and_then(|x| x.checked_add(last_bytes))
        .and_then(|x| x.checked_add(rec_bytes))
        .and_then(|x| x.checked_add(conv_bytes))
        .ok_or_else(|| anyhow!("prefix snapshot staging size overflow"))?;
    if stage.len() < total {
        stage.resize(total, 0);
    }
    // Queue every device->host copy into disjoint staging slices.
    let mut specs: Vec<(u64, usize, usize)> = Vec::with_capacity(src.kv.len() * 6 + 4);
    let mut off = 0usize;
    for layer in src.kv {
        specs.push((layer.kc.ptr, off, layer_lens[0])); off += layer_lens[0];
        specs.push((layer.vc.ptr, off, layer_lens[1])); off += layer_lens[1];
        specs.push((layer.ks.ptr, off, layer_lens[2])); off += layer_lens[2];
        specs.push((layer.vs.ptr, off, layer_lens[3])); off += layer_lens[3];
        specs.push((layer.idx_k.ptr, off, layer_lens[4])); off += layer_lens[4];
        specs.push((layer.idx_ks.ptr, off, layer_lens[5])); off += layer_lens[5];
    }
    if hidden_bytes > 0 {
        specs.push((src.hidden_hist.ptr, off, hidden_bytes)); off += hidden_bytes;
    }
    specs.push((src.last_hidden.ptr, off, last_bytes)); off += last_bytes;
    specs.push((src.gdp_rec.ptr, off, rec_bytes)); off += rec_bytes;
    specs.push((src.gdp_conv.ptr, off, conv_bytes)); off += conv_bytes;
    ensure!(off == total, "prefix snapshot layout mismatch {off} != {total}");
    for (ptr, off, len) in &specs {
        gpu.dtoh_async_at(*ptr, &mut stage[*off..*off + *len])?;
    }
    gpu.sync()?;
    let mut pos = 0usize;
    let take = |pos: &mut usize, len: usize| -> Vec<u8> {
        let v = stage[*pos..*pos + len].to_vec();
        *pos += len;
        v
    };
    let mut layers = Vec::with_capacity(src.kv.len());
    for _ in 0..src.kv.len() {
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

/// Validate and restore a prefix snapshot into one set of sequence buffers
/// (single-sequence or a [`SeqSlot`]). Returns `Ok(false)` without copying
/// anything when the entry shape/length is not valid for these buffers.
/// Restores KV slices, hidden_hist (when MTP is on), last_hidden (dedicated
/// buffer + `ws.hidden` row 0 for exact-hit lm_head) and GDP rec/conv state;
/// callers set `cur_pos = entry.prefix_len` and sync after completion.
#[allow(clippy::too_many_arguments)]
fn restore_prefix_snapshot(
    gpu: &Gpu,
    dims: &prefix_cache::PrefixDims,
    max_seq: usize,
    cap: usize,
    entry: &prefix_cache::PrefixEntry,
    kv: &[KvLayer],
    hidden_hist: &DevBuf,
    has_hidden: bool,
    last_hidden: &DevBuf,
    ws_hidden_ptr: u64,
    gdp_rec: &DevBuf,
    gdp_conv: &DevBuf,
    log_enabled: bool,
) -> Result<bool> {
    let n = entry.prefix_len;
    if !entry.is_valid_for(dims) || n > max_seq || n > cap || entry.layers.len() != kv.len() {
        if log_enabled {
            eprintln!(
                "[mistral5-prefix] snapshot shape mismatch len={} (max_seq={}, cap={}); falling back",
                n, max_seq, cap
            );
        }
        return Ok(false);
    }
    if has_hidden && hidden_hist.is_empty() {
        if log_enabled {
            eprintln!(
                "[mistral5-prefix] snapshot restore len={} needs hidden_hist but buffer is empty; falling back",
                n
            );
        }
        return Ok(false);
    }
    if last_hidden.is_empty() {
        if log_enabled {
            eprintln!(
                "[mistral5-prefix] snapshot restore len={} missing last_hidden buffer; falling back",
                n
            );
        }
        return Ok(false);
    }
    for (i, layer) in kv.iter().enumerate() {
        let s = entry
            .layers
            .get(i)
            .ok_or_else(|| anyhow!("restored snapshot missing layer {i}"))?;
        gpu.htod(layer.kc.ptr, &s.kc)?;
        gpu.htod(layer.vc.ptr, &s.vc)?;
        gpu.htod(layer.ks.ptr, &s.ks)?;
        gpu.htod(layer.vs.ptr, &s.vs)?;
        gpu.htod(layer.idx_k.ptr, &s.idx_k)?;
        gpu.htod(layer.idx_ks.ptr, &s.idx_ks)?;
    }
    if has_hidden {
        gpu.htod(hidden_hist.ptr, &entry.hidden_hist)?;
    }
    // Restore the prefix's final hidden row into its dedicated buffer and into
    // ws.hidden row 0 (exact-hit lm_head input; suffix forward overwrites
    // ws.hidden when it runs).
    gpu.htod(last_hidden.ptr, &entry.last_hidden)?;
    gpu.htod(ws_hidden_ptr, &entry.last_hidden)?;
    gpu.htod(gdp_rec.ptr, &entry.gdp_rec)?;
    gpu.htod(gdp_conv.ptr, &entry.gdp_conv)?;
    // Complete the H2D restores before returning (also makes restore_ms and
    // subsequent default-stream ops such as reset safe).
    gpu.sync()?;
    Ok(true)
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
            logits_all: gpu.alloc_named(MAX_SLOT_ROWS * VOCAB * 4, "logits_all")?,
            argmax_ids: gpu.alloc_named(MAX_SLOT_ROWS * 4, "argmax_ids")?,
            moe_active_e: gpu.alloc_named(EXPERTS * 4, "moe_active_e")?,
            moe_active_start: gpu.alloc_named(EXPERTS * 4, "moe_active_start")?,
            moe_active_cnt: gpu.alloc_named(EXPERTS * 4, "moe_active_cnt")?,
            moe_flat_pairs: gpu.alloc_named(MAX_CHUNK * TOP_K * 4, "moe_flat_pairs")?,
            draft_probs: gpu.alloc_named(MAX_DRAFT_ROWS * VOCAB * 4, "draft_probs")?,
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
            slots: (0..MAX_BATCH_SLOTS).map(|_| None).collect(),
            prefix_cache,
            prefix_tag,
            defer_snapshot: false,
            pending_snapshot_len: None,
            snapshot_stage: Vec::new(),
            prefill_ms_per_tok: 0.0,
            row_batch_ext: std::sync::atomic::AtomicBool::new(false),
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

    // ---------------------------------------------------------------------
    // Per-sequence state slots + batched decode (concurrency MVP)
    // ---------------------------------------------------------------------
    //
    // Slot state is completely independent of the single-sequence
    // `kv`/`gdp_*`/`cur_pos` fields (which remain the live path and are not
    // touched by slot APIs). `reset()` above does NOT clear slots: the slot
    // owner (`alloc_slot`/`free_slot`/`reset_slot`/`prefill_slot`) manages
    // their lifecycle so single-sequence resets cannot clobber active batches.
    //
    // Prefix cache snapshots/restores slot state through the shared cache
    // (same entry format/tag as the single-sequence path because both run the
    // same deterministic contiguous forward). Text slots carry per-sequence
    // MTP state (MTP KV cache, hidden history, lazy GDP verify checkpoints)
    // for the speculative decode path. Pixtral image prompts are prefilled like
    // the single-sequence path (per-request vision encode + chunked scatter);
    // their `hidden_hist` is stored in the slot for MTP warm/draft, and media
    // prompts never consult or populate the text-only prefix cache.

    /// Allocate the lowest-numbered free slot id (buffers are allocated
    /// lazily on first use). Occupancy is tracked by the model; `free_slot`
    /// releases both occupancy and GPU buffers.
    pub fn alloc_slot(&mut self) -> Result<usize> {
        let idx = self.slots.iter().position(|s| s.is_none());
        let idx = idx.ok_or_else(|| anyhow!("no free batch slots (max {MAX_BATCH_SLOTS})"))?;
        let dsa_layers = self.kv.len();
        self.slots[idx] = Some(SeqSlot::new(idx, dsa_layers));
        Ok(idx)
    }

    /// Release a slot and its GPU buffers. Under TP2 the head broadcasts
    /// `Op::FreeSlot` so the node frees the matching slot state.
    pub fn free_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::FreeSlot { slot: slot as u32 })?;
            }
        }
        self.slots[slot] = None;
        Ok(())
    }

    /// True if the slot is currently occupied/reserved.
    pub fn slot_occupied(&self, slot: usize) -> bool {
        slot < MAX_BATCH_SLOTS && self.slots[slot].is_some()
    }

    /// Current token position of an occupied slot (0 for unallocated slots).
    pub fn slot_pos(&self, slot: usize) -> Result<usize> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        Ok(self.slots[slot].as_ref().map(|s| s.cur_pos).unwrap_or(0))
    }

    /// Current logical capacity (tokens) of an allocated slot (0 if its GPU
    /// buffers have not been allocated yet).
    pub fn slot_capacity(&self, slot: usize) -> usize {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.cap)
            .unwrap_or(0)
    }

    /// Zero a slot's GDP state and rewind `cur_pos` to 0 (KV contents beyond
    /// the new position are ignored). Under TP2 the head broadcasts
    /// `Op::SlotReset`.
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::SlotReset { slot: slot as u32 })?;
            }
        }
        self.slot_reset_local(slot)
    }

    fn slot_reset_local(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        let gpu = &self.gpu;
        if let Some(s) = self.slots[slot].as_mut() {
            if s.is_allocated() {
                gpu.memset_zero(&s.gdp_rec)?;
                gpu.memset_zero(&s.gdp_conv)?;
            }
            s.cur_pos = 0;
            s.mtp_warmed = false;
        }
        Ok(())
    }

    /// Allocate or grow a slot's KV buffers up to at least `need` tokens.
    /// Deterministic given (slot, need, max_seq) so TP2 ranks grow alike.
    fn ensure_slot_capacity(&mut self, slot: usize, need: usize) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        ensure!(
            need > 0 && need <= self.max_seq,
            "slot {slot} length {need} outside 1..=max_seq {}",
            self.max_seq
        );
        if self.slots[slot].is_none() {
            let dsa_layers = self.kv.len();
            self.slots[slot] = Some(SeqSlot::new(slot, dsa_layers));
        }
        let cur_cap = self.slots[slot].as_ref().map(|s| s.cap).unwrap_or(0);
        if cur_cap >= need {
            return Ok(());
        }
        let mut new_cap = if cur_cap == 0 {
            initial_seq_capacity(self.max_seq)
        } else {
            cur_cap
        };
        while new_cap < need {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(self.max_seq).max(need);
        let rec_bytes = GDP_LAYERS * self.geom.gdp_state_floats() * 4;
        let conv_bytes = GDP_LAYERS * self.geom.gdp_conv_elems() * 2;
        let mtp_avail = self.mtp_available();
        let gpu = &self.gpu;
        let s = self.slots[slot].as_mut().expect("slot created above");
        for layer in s.kv.iter_mut() {
            grow_kv_layer(gpu, layer, new_cap, "slot_kv")?;
        }
        if s.gdp_rec.is_empty() {
            s.gdp_rec = gpu.alloc_zeroed(rec_bytes, &format!("slot{slot}_gdp_rec"))?;
        }
        if s.gdp_conv.is_empty() {
            s.gdp_conv = gpu.alloc_zeroed(conv_bytes, &format!("slot{slot}_gdp_conv"))?;
        }
        if s.last_hidden.is_empty() {
            s.last_hidden =
                gpu.alloc_named(HIDDEN * 2, &format!("slot{slot}_last_hidden"))?;
        }
        if mtp_avail {
            grow_kv_layer(gpu, &mut s.mtp_kv, new_cap, &format!("slot{slot}_mtp"))?;
            let hidden_bytes = checked_seq_bytes(new_cap, HIDDEN * 2, "slot_hidden_hist")?;
            grow_buf(
                gpu,
                &mut s.hidden_hist,
                hidden_bytes,
                &format!("slot{slot}_hidden_hist"),
            )?;
        }
        s.cap = new_cap;
        Ok(())
    }

    /// Lazily allocate the per-slot GDP verify checkpoints (`[GDP_LAYERS][4]`
    /// state slices, matching the single-sequence ckpt layout). Called on both
    /// TP ranks when a slot enters the MTP verify path; deterministic and
    /// idempotent.
    fn ensure_slot_mtp_ckpt(&mut self, slot: usize) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        let rec_layer = self.geom.gdp_state_floats() * 4;
        let conv_layer = self.geom.gdp_conv_elems() * 2;
        let rec_bytes = GDP_LAYERS * 4 * rec_layer;
        let conv_bytes = GDP_LAYERS * 4 * conv_layer;
        let s = self
            .slots
            .get_mut(slot)
            .and_then(|x| x.as_mut())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        if s.mtp_rec_ckpt.is_none() {
            s.mtp_rec_ckpt = Some(self.gpu.alloc_named(rec_bytes, &format!("slot{slot}_mtp_rec_ckpt"))?);
        }
        if s.mtp_conv_ckpt.is_none() {
            s.mtp_conv_ckpt = Some(self.gpu.alloc_named(conv_bytes, &format!("slot{slot}_mtp_conv_ckpt"))?);
        }
        Ok(())
    }

    fn slot_contig_state(&self, slot: usize, pos0: usize) -> Result<RowState> {
        let s = self
            .slots
            .get(slot)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        let mut st = s.state_ptr(pos0);
        if !s.hidden_hist.is_empty() {
            st.hidden_dst = s.hidden_hist.ptr
                + (pos0 as u64)
                    .checked_mul((HIDDEN * 2) as u64)
                    .ok_or_else(|| anyhow!("slot hidden_hist offset overflow pos={pos0}"))?;
        }
        Ok(st)
    }

    fn validate_slot_prefill(
        &self,
        slot: usize,
        tokens: &[u32],
        metas: &[ImageMeta],
    ) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        ensure!(!tokens.is_empty(), "slot prefill tokens must not be empty");
        ensure!(
            tokens.len() <= self.max_seq,
            "slot prefill length {} exceeds max_seq {}",
            tokens.len(),
            self.max_seq
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "slot prefill token id out of vocab {VOCAB}"
        );
        ensure!(
            !(has_image_tokens(tokens) && metas.is_empty()),
            "slot prefill prompt contains image placeholder tokens but no image metadata"
        );
        Ok(())
    }

    /// Prefill a text-only prompt into `slot`. See
    /// [`Self::prefill_slot_with_images`] for the shared implementation.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32], want_logits: bool) -> Result<()> {
        self.prefill_slot_with_images(slot, tokens, &[], want_logits)
    }

    /// Prefill a prompt into `slot` (resets the slot first) and optionally
    /// compute last-token logits into `ws.logits` (read via `read_logits`).
    /// Serialized per prompt. `images` carries the preprocessed Pixtral patches
    /// on the head/TP1 (empty for text-only prompts; `ImageMeta` travels in
    /// `Op::SlotForward` to the node).
    ///
    /// Head/TP1 consults the shared prefix cache (longest eligible memory/disk
    /// prefix; media prompts are never eligible), restores it, forwards only
    /// the suffix and captures a full-prompt snapshot afterwards; an
    /// exact-length hit restores state/last hidden and runs only lm_head (like
    /// the single path). Image prompts run the vision tower into the shared
    /// `vision_embeds` buffer *before* announcing the op (so an encode failure
    /// leaves the TP node idle), then both ranks join the lockstep embedding
    /// broadcast and scatter embeddings per chunk. Under TP2 the head
    /// broadcasts `Op::SlotForward { prefix_len, images }`; when non-zero it
    /// waits for the node's `Op::PrefixAck` (announced | 0) before either rank
    /// restores/forwards, falling back to a full prefill in lockstep on
    /// rejection. MTP KV is not snapshotted: subsequent `slot_warm_prompt`
    /// recomputes it from the restored per-slot `hidden_hist` (which is also
    /// populated during image prompt prefill). Snapshots are captured
    /// synchronously after prefill (correctness first; same as the
    /// non-deferred single path).
    pub fn prefill_slot_with_images(
        &mut self,
        slot: usize,
        tokens: &[u32],
        images: &[ImageInput],
        want_logits: bool,
    ) -> Result<()> {
        let metas: Vec<ImageMeta> = images.iter().map(|im| im.meta.clone()).collect();
        for (i, im) in images.iter().enumerate() {
            im.validate().map_err(|e| anyhow!("image[{i}] patches: {e}"))?;
        }
        self.validate_slot_prefill(slot, tokens, &metas)?;
        // Validate image spans/placeholders before allocation, encoding, or the
        // TP2 broadcast (mirrors `process_tokens_inner`).
        let _ = Self::validate_image_prompt(tokens, &metas)?;
        // Allocate/grow on the head before broadcasting so a local allocation
        // failure never leaves the node waiting for a forward.
        self.ensure_slot_capacity(slot, tokens.len())?;
        if let Some(tp) = &self.tp {
            ensure!(
                tp.is_head,
                "mistral5 TP node prefill_slot requires Op::SlotForward handling"
            );
        }
        let is_tp_head = self.tp.as_ref().map(|t| t.is_head).unwrap_or(false);
        let has_media = has_image_tokens(tokens) || !metas.is_empty();
        // Head/TP1 runs the Pixtral tower BEFORE announcing Op::SlotForward so
        // a vision failure returns to the client while the TP2 node stays idle.
        if !metas.is_empty() {
            self.encode_vision_for_prompt(&metas, Some(images))?;
        }
        let cache_ok = prefix_cache::eligible_for_cache(
            true,
            has_media,
            self.prefix_cache.enabled(),
            tokens.len(),
            self.prefix_cache.min_tokens(),
        );
        let mut planned_entry: Option<Arc<prefix_cache::PrefixEntry>> = None;
        let mut planned_len = 0usize;
        if cache_ok {
            let tag = self.prefix_tag;
            if let Some(entry) = self.prefix_cache.lookup_longest(tokens, tag) {
                planned_len = entry.prefix_len;
                planned_entry = Some(entry);
            }
        }
        if is_tp_head {
            let op = super::tp::Op::SlotForward {
                slot: slot as u32,
                tokens: tokens.to_vec(),
                want_logits,
                prefix_len: planned_len,
                images: metas.clone(),
            };
            if planned_len > 0 {
                // TP2 prefix handshake: the node resolves the exact announced
                // length from its own memory/disk cache and replies with the
                // accepted length (announced or 0) before either rank
                // restores/forwards.
                let node_reply = self
                    .tp
                    .as_ref()
                    .expect("is_tp_head")
                    .broadcast_op_await_prefix_ack(&op)?;
                let accepted = prefix_cache::agree_on_announced(planned_len, node_reply)
                    .map_err(|e| anyhow!("mistral5 TP slot prefix handshake: {e}"))?;
                if accepted != planned_len {
                    let rejected_len = planned_len;
                    if let Some(entry) = planned_entry.take() {
                        let removed =
                            self.prefix_cache.forget_candidate(self.prefix_tag, &entry);
                        if self.prefix_cache.log_enabled() {
                            eprintln!(
                                "[mistral5-prefix] TP node rejected announced slot prefix_len={rejected_len} \
                                 (slot={slot}, request_len={}); head discarded local candidate \
                                 (removed={removed}) and both ranks fall back to full prefill",
                                tokens.len()
                            );
                        }
                    }
                }
            } else {
                self.tp
                    .as_ref()
                    .expect("is_tp_head")
                    .broadcast_op(&op)?;
            }
        }
        self.slot_prefill_exec(slot, tokens, want_logits, planned_entry, &metas)
    }

    /// Node-side entry point used by the TP serving loop for
    /// `Op::SlotForward { prefix_len, images }`: resolves the announced prefix
    /// length from this rank's memory/disk cache, invokes `prefix_ack(accepted)`
    /// when the head announced a non-zero prefix (before restoring/forwarding),
    /// and then restores/forwards using only the accepted length. Missing,
    /// corrupt or ineligible entries ack 0 so both ranks fall back to a full
    /// prefill in lockstep. `images` carries the head's image span metadata
    /// (empty for text-only requests); the node joins the lockstep embedding
    /// broadcast inside the executor before forwarding image chunks.
    pub fn slot_prefill_tp_node_acked(
        &mut self,
        slot: usize,
        tokens: &[u32],
        want_logits: bool,
        announced_prefix_len: usize,
        images: &[ImageMeta],
        prefix_ack: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        self.validate_slot_prefill(slot, tokens, images)?;
        let _ = Self::validate_image_prompt(tokens, images)?;
        self.ensure_slot_capacity(slot, tokens.len())?;
        let has_media = has_image_tokens(tokens) || !images.is_empty();
        let cache_ok = prefix_cache::eligible_for_cache(
            true,
            has_media,
            self.prefix_cache.enabled(),
            tokens.len(),
            self.prefix_cache.min_tokens(),
        );
        let mut planned_entry: Option<Arc<prefix_cache::PrefixEntry>> = None;
        let mut accepted = 0usize;
        if announced_prefix_len > 0 {
            if cache_ok {
                let tag = self.prefix_tag;
                if let Some(entry) = self.prefix_cache.resolve_announced(
                    tokens,
                    tag,
                    announced_prefix_len,
                ) {
                    let dims = self.prefix_cache.dims();
                    if entry.prefix_len == announced_prefix_len
                        && entry.is_valid_for(&dims)
                        && announced_prefix_len <= self.max_seq
                    {
                        planned_entry = Some(entry);
                        accepted = announced_prefix_len;
                    }
                }
            } else if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] TP node: head announced slot prefix_len={announced_prefix_len} \
                     for an ineligible or locally-disabled request (slot={slot}, media={has_media}, \
                     cache_enabled={}, len={}, min_tokens={}); replying 0",
                    self.prefix_cache.enabled(),
                    tokens.len(),
                    self.prefix_cache.min_tokens()
                );
            }
            prefix_ack(accepted)?;
        } else if cache_ok {
            let tag = self.prefix_tag;
            let _ = self.prefix_cache.resolve_announced(tokens, tag, 0);
        }
        self.slot_prefill_exec(slot, tokens, want_logits, planned_entry, images)
    }

    /// Shared head/node/TP1 slot prefill executor. `planned` is the prefix
    /// entry both ranks agreed on (None = full prefill; always None for media
    /// prompts). `metas` are the image spans (empty for text-only); on the head
    /// `vision_embeds` was already populated before the op broadcast, and the
    /// node receives the identical rows from the lockstep embedding
    /// broadcast. Always resets the slot first so a fallback never leaks prior
    /// request state.
    fn slot_prefill_exec(
        &mut self,
        slot: usize,
        tokens: &[u32],
        want_logits: bool,
        planned: Option<Arc<prefix_cache::PrefixEntry>>,
        metas: &[ImageMeta],
    ) -> Result<()> {
        self.validate_slot_prefill(slot, tokens, metas)?;
        let image_positions = Self::validate_image_prompt(tokens, metas)?;
        ensure!(
            planned.is_none() || metas.is_empty(),
            "slot prefill media prompt must not restore a text prefix cache entry"
        );
        self.ensure_slot_capacity(slot, tokens.len())?;
        self.slot_reset_local(slot)?;
        let mut start = 0usize;
        let mut exact_hit = false;
        if let Some(entry) = planned {
            let planned_len = entry.prefix_len;
            let hit = prefix_cache::classify_hit(tokens.len(), planned_len).ok_or_else(|| {
                anyhow!(
                    "invalid cached slot prefix len={planned_len} for request len={}",
                    tokens.len()
                )
            })?;
            let t0 = std::time::Instant::now();
            let restored = self.try_restore_slot_prefix(slot, &entry)?;
            if !restored {
                if self.geom.is_tp() {
                    bail!(
                        "mistral5 TP slot prefix restore rejected cached entry len={planned_len} \
                         (slot={slot}, request_len={}, max_seq={})",
                        tokens.len(),
                        self.max_seq
                    );
                }
                self.slot_reset_local(slot)?;
                start = 0;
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
                        "[mistral5-prefix] slot hit ({kind}) slot={slot} prefix_len={} request_len={} suffix_len={} restore_ms={:.1} saved_ms_est={:.1}",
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
            // restore placed the cached last hidden row into ws.hidden and set
            // slot.cur_pos == tokens.len(). Under TP2 BOTH ranks must join the
            // lm_head collective (the node ignores its logits copy).
            if want_logits {
                self.lm_head_forward(self.ws.hidden.ptr, 1, self.ws.logits.ptr, VOCAB)?;
                self.gpu.sync()?;
            }
            return Ok(());
        }
        let min_tokens = self.prefix_cache.min_tokens();
        let snap_stride = self.prefix_cache.snap_stride();
        let has_media = has_image_tokens(tokens) || !metas.is_empty();
        // Vision: head already encoded before announcing the op; both TP ranks
        // join the lockstep embedding broadcast once per prompt before
        // forwarding any chunk (mirrors `process_tokens_inner`).
        if !metas.is_empty() {
            let total_rows: usize = metas.iter().map(|m| m.token_count).sum();
            self.join_vision_broadcast(total_rows)?;
        }
        let forward_started = std::time::Instant::now();
        let mut off = start;
        let mut img_cursor = 0usize;
        while off < tokens.len() {
            let n = (tokens.len() - off).min(MAX_CHUNK);
            let last = off + n == tokens.len();
            let pos0 = self.slots[slot].as_ref().map(|s| s.cur_pos).unwrap_or(0);
            let mut vision_chunk: Option<VisionChunk> = None;
            if !metas.is_empty() {
                if let Some((first_row, positions)) =
                    image_chunk_positions(&image_positions, off, n, &mut img_cursor)
                {
                    vision_chunk = Some(VisionChunk {
                        embeds_ptr: self.vision_embeds.ptr + (first_row * HIDDEN * 2) as u64,
                        positions,
                    });
                }
            }
            let state = FwdState::Contig(self.slot_contig_state(slot, pos0)?);
            self.forward_core(
                &tokens[off..off + n],
                if want_logits && last { 1 } else { 0 },
                false,
                vision_chunk.as_ref(),
                &state,
                None,
            )?;
            // Persist the chunk's final hidden row for the slot for prefix
            // capture and exact-hit parity with single-path `last_hidden`.
            let last_row = self.ws.hidden.ptr + ((n - 1) * HIDDEN * 2) as u64;
            {
                let gpu = &self.gpu;
                let s = self
                    .slots
                    .get_mut(slot)
                    .and_then(|x| x.as_mut())
                    .ok_or_else(|| anyhow!("slot {slot} disappeared during prefill"))?;
                gpu.d2d_copy(s.last_hidden.ptr, last_row, HIDDEN * 2)?;
                s.cur_pos = pos0 + n;
            }
            self.gpu.sync()?;
            off += n;
            if !has_media
                && !last
                && self.prefix_cache.enabled()
                && snap_stride > 0
                && off % snap_stride == 0
                && off >= min_tokens
            {
                self.maybe_snapshot_slot_prefix(slot, tokens, off);
            }
        }
        let forwarded = tokens.len().saturating_sub(start);
        if forwarded > 0 {
            let ms_per_tok =
                forward_started.elapsed().as_secs_f64() * 1000.0 / forwarded as f64;
            if self.prefill_ms_per_tok <= 0.0 {
                self.prefill_ms_per_tok = ms_per_tok;
            } else {
                self.prefill_ms_per_tok = 0.7 * self.prefill_ms_per_tok + 0.3 * ms_per_tok;
            }
        }
        if !exact_hit
            && !has_media
            && self.prefix_cache.enabled()
            && tokens.len() >= min_tokens
        {
            self.maybe_snapshot_slot_prefix(slot, tokens, tokens.len());
        }
        Ok(())
    }

    fn slot_positions_snapshot(&self) -> Vec<Option<usize>> {
        self.slots
            .iter()
            .map(|s| s.as_ref().map(|x| x.cur_pos))
            .collect()
    }

    /// Validate a batched decode schedule against current slot positions and
    /// pre-allocate/grow all touched slot buffers (without applying resets or
    /// advancing positions). Idempotent; safe to call on both TP ranks.
    fn batch_prepare_capacity(&mut self, steps: &[BatchStep]) -> Result<Vec<(usize, usize, bool)>> {
        let positions = self.slot_positions_snapshot();
        let plan = plan_batch_steps(steps, &positions, self.max_seq)?;
        for &(slot, base, _) in &plan {
            self.ensure_slot_capacity(slot, base + 1)?;
        }
        Ok(plan)
    }

    /// Core batched decode forward: packs one token per step into a single
    /// `forward_core` pass (shared weight GEMMs/MoE/wide-residual across B
    /// rows; per-row slot KV/GDP launches), leaves the B logits rows in
    /// `ws.logits_all`, and advances each touched slot's `cur_pos`.
    fn batch_decode_local(&mut self, steps: &[BatchStep]) -> Result<()> {
        let plan = self.batch_prepare_capacity(steps)?;
        for &(slot, _base, reset) in &plan {
            if reset {
                self.slot_reset_local(slot)?;
            }
        }
        let mut rows = Vec::with_capacity(plan.len());
        for &(slot, base, _) in &plan {
            let s = self
                .slots
                .get(slot)
                .and_then(|x| x.as_ref())
                .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
            ensure!(
                s.cur_pos == base,
                "slot {slot} position changed during batch prep ({} != {base})",
                s.cur_pos
            );
            rows.push(s.state_ptr(base));
        }
        let tokens: Vec<u32> = steps.iter().map(|s| s.token).collect();
        let state = FwdState::Rows(rows);
        self.forward_core(&tokens, 3, false, None, &state, None)?;
        for &(slot, base, _) in &plan {
            if let Some(s) = self.slots[slot].as_mut() {
                s.cur_pos = base + 1;
            }
        }
        Ok(())
    }

    fn plan_slot_round(
        &mut self,
        plain: &[BatchStep],
        mtp: &[SlotMtpVerify],
    ) -> Result<SlotRoundPlan> {
        let mut seen = [false; MAX_BATCH_SLOTS];
        let positions = self.slot_positions_snapshot();
        let batch_plan = if plain.is_empty() {
            Vec::new()
        } else {
            plan_batch_steps(plain, &positions, self.max_seq)?
        };
        let mut plain_rows = Vec::with_capacity(batch_plan.len());
        for (i, &(slot, base, reset)) in batch_plan.iter().enumerate() {
            ensure!(!seen[slot], "slot round: duplicate slot {slot} across plain/mtp");
            seen[slot] = true;
            ensure!(
                (plain[i].token as usize) < VOCAB,
                "slot round: token {} out of vocab {VOCAB}",
                plain[i].token
            );
            self.ensure_slot_capacity(slot, base + 1)?;
            if !reset {
                let s = self.slots[slot]
                    .as_ref()
                    .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
                ensure!(
                    s.cur_pos == base,
                    "slot {slot} position changed during slot round prep ({} != {base})",
                    s.cur_pos
                );
            }
            plain_rows.push(PlannedPlainRow {
                slot,
                base,
                reset,
                token: plain[i].token,
            });
        }
        let mut mtp_groups = Vec::with_capacity(mtp.len());
        let mut mtp_row_layout = Vec::with_capacity(mtp.len());
        let mut total_rows = plain_rows.len();
        for (gi, g) in mtp.iter().enumerate() {
            let slot = g.slot as usize;
            ensure!(
                slot < MAX_BATCH_SLOTS,
                "slot round mtp[{gi}]: slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
            );
            ensure!(
                !seen[slot],
                "slot round mtp[{gi}]: duplicate slot {slot} across plain/mtp"
            );
            seen[slot] = true;
            let k = g.drafts.len();
            ensure!(
                1 + k <= MAX_MTP_GROUP_ROWS,
                "slot round mtp[{gi}]: verify width {} exceeds {MAX_MTP_GROUP_ROWS}",
                1 + k
            );
            ensure!(
                (g.anchor as usize) < VOCAB && g.drafts.iter().all(|&t| (t as usize) < VOCAB),
                "slot round mtp[{gi}]: token id out of vocab {VOCAB}"
            );
            ensure!(
                g.pos0 < self.max_seq,
                "slot round mtp[{gi}]: pos0 {} >= max_seq {}",
                g.pos0,
                self.max_seq
            );
            let end = g
                .pos0
                .checked_add(1 + k)
                .ok_or_else(|| anyhow!("slot round mtp[{gi}]: position overflow"))?;
            ensure!(
                end <= self.max_seq,
                "slot round mtp[{gi}]: verify end {end} exceeds max_seq {}",
                self.max_seq
            );
            self.ensure_slot_capacity(slot, end)?;
            self.ensure_slot_mtp_ckpt(slot)?;
            let (ckpt_rec, ckpt_conv, cur_pos) = {
                let s = self.slots[slot]
                    .as_ref()
                    .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
                ensure!(
                    !s.hidden_hist.is_empty(),
                    "slot {slot} hidden_hist missing for MTP verify"
                );
                ensure!(
                    s.cur_pos == g.pos0,
                    "slot round mtp[{gi}]: slot {slot} cur_pos {} != verify pos0 {}",
                    s.cur_pos,
                    g.pos0
                );
                (
                    s.mtp_rec_ckpt
                        .as_ref()
                        .ok_or_else(|| anyhow!("slot {slot} mtp_rec_ckpt missing"))?
                        .ptr,
                    s.mtp_conv_ckpt
                        .as_ref()
                        .ok_or_else(|| anyhow!("slot {slot} mtp_conv_ckpt missing"))?
                        .ptr,
                    s.cur_pos,
                )
            };
            let _ = cur_pos;
            let len = 1 + k;
            ensure!(
                total_rows + len <= MAX_SLOT_ROWS,
                "slot round rows {} exceeds max {MAX_SLOT_ROWS}",
                total_rows + len
            );
            mtp_row_layout.push((total_rows, len));
            total_rows += len;
            mtp_groups.push(PlannedMtpGroup {
                slot,
                pos0: g.pos0,
                anchor: g.anchor,
                drafts: g.drafts.clone(),
                ckpt_rec,
                ckpt_conv,
            });
        }
        ensure!(
            total_rows > 0,
            "slot round requires at least one plain step or MTP verify group"
        );
        let layout = SlotRoundLayout {
            plain_rows: (0..plain_rows.len()).collect(),
            mtp_rows: mtp_row_layout,
            total_rows,
        };
        Ok(SlotRoundPlan {
            plain: plain_rows,
            mtp: mtp_groups,
            layout,
        })
    }

    fn execute_slot_round(&mut self, plan: SlotRoundPlan) -> Result<SlotRoundLayout> {
        for p in &plan.plain {
            if p.reset {
                self.slot_reset_local(p.slot)?;
            }
        }
        let mut rows = Vec::with_capacity(plan.layout.total_rows);
        let mut tokens = Vec::with_capacity(plan.layout.total_rows);
        for p in &plan.plain {
            let s = self
                .slots
                .get(p.slot)
                .and_then(|x| x.as_ref())
                .ok_or_else(|| anyhow!("slot {} is not allocated", p.slot))?;
            ensure!(
                s.cur_pos == p.base,
                "slot {} position changed during slot round ({} != {})",
                p.slot,
                s.cur_pos,
                p.base
            );
            rows.push(s.state_ptr(p.base));
            tokens.push(p.token);
        }
        for g in &plan.mtp {
            let s = self
                .slots
                .get(g.slot)
                .and_then(|x| x.as_ref())
                .ok_or_else(|| anyhow!("slot {} is not allocated", g.slot))?;
            ensure!(
                !s.hidden_hist.is_empty(),
                "slot {} hidden_hist missing",
                g.slot
            );
            let len = 1 + g.drafts.len();
            for i in 0..len {
                let tok = if i == 0 { g.anchor } else { g.drafts[i - 1] };
                let pos = g.pos0 + i;
                let mut st = s.state_ptr(pos);
                st.ckpt_rec = g.ckpt_rec;
                st.ckpt_conv = g.ckpt_conv;
                st.ckpt_idx = i;
                st.hidden_dst = s.hidden_hist.ptr
                    + (pos as u64)
                        .checked_mul((HIDDEN * 2) as u64)
                        .ok_or_else(|| anyhow!("slot hidden_hist offset overflow pos={pos}"))?;
                rows.push(st);
                tokens.push(tok);
            }
        }
        ensure!(
            rows.len() == plan.layout.total_rows && !rows.is_empty(),
            "slot round row layout mismatch"
        );
        self.forward_core(
            &tokens,
            3,
            false,
            None,
            &FwdState::Rows(rows),
            None,
        )?;
        for p in &plan.plain {
            if let Some(s) = self.slots[p.slot].as_mut() {
                ensure!(
                    s.cur_pos == p.base,
                    "slot {} position changed before advance",
                    p.slot
                );
                s.cur_pos = p.base + 1;
            }
        }
        Ok(plan.layout)
    }

    /// One packed slot-engine round: plain decode steps (one token per slot)
    /// and/or MTP verify groups (anchor + 0..=3 drafts per slot), sharing all
    /// linear/MoE/wide-residual work across every row. Under TP2 the head
    /// broadcasts `Op::SlotVerify` and both ranks execute the identical row
    /// schedule; MTP slots are committed separately with [`Self::slot_commit`].
    pub fn slot_verify_round(
        &mut self,
        plain: &[BatchStep],
        mtp: &[SlotMtpVerify],
    ) -> Result<SlotRoundLayout> {
        let plan = self.plan_slot_round(plain, mtp)?;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::SlotVerify {
                    plain: plain.to_vec(),
                    mtp: mtp.to_vec(),
                })?;
            }
        }
        self.execute_slot_round(plan)
    }

    /// Node-side handler for `Op::SlotVerify`: runs the identical packed slot
    /// round (including lm_head all-reduce chunks) without broadcasting.
    pub fn tp_node_slot_verify(
        &mut self,
        plain: &[BatchStep],
        mtp: &[SlotMtpVerify],
    ) -> Result<()> {
        let plan = self.plan_slot_round(plain, mtp)?;
        self.execute_slot_round(plan)?;
        Ok(())
    }

    fn slot_restore_gdp_ckpt(&self, slot: usize, acc: usize) -> Result<()> {
        ensure!(acc < 4, "slot GDP checkpoint index {acc} out of range 0..4");
        let s = self
            .slots
            .get(slot)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        let rc = s
            .mtp_rec_ckpt
            .as_ref()
            .ok_or_else(|| anyhow!("slot {slot} GDP rollback requested without mtp_rec_ckpt"))?;
        let cc = s
            .mtp_conv_ckpt
            .as_ref()
            .ok_or_else(|| anyhow!("slot {slot} GDP rollback requested without mtp_conv_ckpt"))?;
        let rec_elems = self.geom.gdp_state_floats();
        let conv_elems = self.geom.gdp_conv_elems();
        for layer in 0..GDP_LAYERS {
            let rec_dst = s.gdp_rec.ptr + (layer * rec_elems * 4) as u64;
            let rec_src = rc.ptr + ((layer * 4 + acc) * rec_elems * 4) as u64;
            self.gpu.d2d_copy(rec_dst, rec_src, rec_elems * 4)?;
            let conv_dst = s.gdp_conv.ptr + (layer * conv_elems * 2) as u64;
            let conv_src = cc.ptr + ((layer * 4 + acc) * conv_elems * 2) as u64;
            self.gpu.d2d_copy(conv_dst, conv_src, conv_elems * 2)?;
        }
        Ok(())
    }

    fn slot_commit_local(&mut self, commits: &[SlotCommit]) -> Result<()> {
        let mut seen = [false; MAX_BATCH_SLOTS];
        for (i, c) in commits.iter().enumerate() {
            let slot = c.slot as usize;
            ensure!(
                slot < MAX_BATCH_SLOTS,
                "slot commit[{i}]: slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
            );
            ensure!(
                !seen[slot],
                "slot commit[{i}]: duplicate slot {slot} in one commit"
            );
            seen[slot] = true;
            ensure!(c.k < 4, "slot commit[{i}]: k={} exceeds 3 drafts", c.k);
            ensure!(
                c.acc <= c.k,
                "slot commit[{i}]: acc {} > k {}",
                c.acc,
                c.k
            );
            ensure!(
                c.pos0 < self.max_seq,
                "slot commit[{i}]: pos0 {} >= max_seq {}",
                c.pos0,
                self.max_seq
            );
            let end = c.pos0 + 1 + c.acc;
            ensure!(
                end <= self.max_seq,
                "slot commit[{i}]: end {end} exceeds max_seq {}",
                self.max_seq
            );
            let s = self.slots[slot]
                .as_ref()
                .ok_or_else(|| anyhow!("slot commit[{i}]: slot {slot} is not allocated"))?;
            ensure!(
                s.cur_pos == c.pos0,
                "slot commit[{i}]: slot {slot} cur_pos {} != pos0 {}",
                s.cur_pos,
                c.pos0
            );
            if c.acc < c.k {
                ensure!(
                    s.mtp_rec_ckpt.is_some() && s.mtp_conv_ckpt.is_some(),
                    "slot commit[{i}]: slot {slot} rollback requested without GDP checkpoints"
                );
            }
        }
        for c in commits {
            let slot = c.slot as usize;
            if c.acc < c.k {
                self.slot_restore_gdp_ckpt(slot, c.acc)?;
            }
            if let Some(s) = self.slots[slot].as_mut() {
                s.cur_pos = c.pos0 + 1 + c.acc;
            }
        }
        Ok(())
    }

    /// Apply per-slot MTP verify accept decisions (rollback GDP checkpoint
    /// `acc`, set `cur_pos = pos0 + 1 + acc`). The head applies locally then
    /// broadcasts `Op::SlotCommit` so the node performs the identical commits.
    pub fn slot_commit(&mut self, commits: &[SlotCommit]) -> Result<()> {
        self.slot_commit_local(commits)?;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::SlotCommit {
                    commits: commits.to_vec(),
                })?;
            }
        }
        Ok(())
    }

    /// Node-side handler for `Op::SlotCommit`.
    pub fn tp_node_slot_commit(&mut self, commits: &[SlotCommit]) -> Result<()> {
        self.slot_commit_local(commits)
    }

    /// Batched decode leaving the per-step logits rows in `ws.logits_all`
    /// (rows `0..steps.len()`, row-major `VOCAB` f32) for GPU sampling or
    /// `read_logits_all` / `logits_softmax_rows`. Under TP2 the head
    /// broadcasts `Op::BatchDecode` and both ranks join all layer collectives.
    pub fn decode_batch_logits(&mut self, steps: &[BatchStep]) -> Result<()> {
        self.batch_prepare_capacity(steps)?;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::BatchDecode { steps: steps.to_vec() })?;
            }
        }
        self.batch_decode_local(steps)
    }

    /// Node-side handler for `Op::BatchDecode`: runs the identical packed
    /// forward (including lm_head all-reduce) without broadcasting or D2H.
    pub fn tp_node_batch_decode(&mut self, steps: &[BatchStep]) -> Result<()> {
        self.batch_decode_local(steps)
    }

    /// Batched decode returning one f32 logits row per step (in step order).
    pub fn decode_batch(&mut self, steps: &[BatchStep]) -> Result<Vec<Vec<f32>>> {
        self.decode_batch_logits(steps)?;
        let flat = self.read_logits_all(steps.len())?;
        Ok(flat.chunks_exact(VOCAB).map(|r| r.to_vec()).collect())
    }

    /// Batched decode returning greedy argmax token per step (GPU argmax +
    /// one small D2H). Equivalent to `argmax(decode_batch(..)[i])`.
    pub fn decode_batch_argmax(&mut self, steps: &[BatchStep]) -> Result<Vec<u32>> {
        self.decode_batch_logits(steps)?;
        let t = steps.len();
        self.gpu
            .argmax_rows(self.ws.logits_all.ptr, self.ws.argmax_ids.ptr, t)?;
        let mut ids = vec![0i32; t];
        self.gpu.dtoh_at::<i32>(self.ws.argmax_ids.ptr, &mut ids)?;
        Ok(ids.into_iter().map(|v| v as u32).collect())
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

    fn capture_prefix_entry(&mut self, tokens: &[u32], prefix_len: usize) -> Result<prefix_cache::PrefixEntry> {
        let has_hidden = self.mtp_kv.is_some();
        let src = PrefixSnapshotSrc {
            kv: &self.kv,
            hidden_hist: &self.hidden_hist,
            last_hidden: &self.last_hidden,
            gdp_rec: &self.gdp_rec,
            gdp_conv: &self.gdp_conv,
            cap: self.seq_cap,
            has_hidden,
        };
        capture_prefix_snapshot(
            &self.gpu,
            &self.geom,
            &src,
            tokens,
            prefix_len,
            &mut self.snapshot_stage,
        )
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
        let log_enabled = self.prefix_cache.log_enabled();
        let gpu = &self.gpu;
        let ok = restore_prefix_snapshot(
            gpu,
            &dims,
            self.max_seq,
            self.seq_cap,
            entry,
            &self.kv,
            &self.hidden_hist,
            has_hidden,
            &self.last_hidden,
            self.ws.hidden.ptr,
            &self.gdp_rec,
            &self.gdp_conv,
            log_enabled,
        )?;
        if ok {
            self.cur_pos = n;
        }
        Ok(ok)
    }

    /// Per-slot [`Self::capture_prefix_entry`]: snapshots the slot's own KV
    /// layers, GDP state, `hidden_hist` and `last_hidden` rather than the
    /// single-sequence buffers (slot `cur_pos` is implicit in the caller).
    fn capture_slot_prefix_entry(
        &mut self,
        slot: usize,
        tokens: &[u32],
        prefix_len: usize,
    ) -> Result<prefix_cache::PrefixEntry> {
        self.ensure_slot_capacity(slot, prefix_len)?;
        let has_hidden = self.mtp_available();
        let gpu = &self.gpu;
        let geom = &self.geom;
        let s = self
            .slots
            .get(slot)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        let src = PrefixSnapshotSrc {
            kv: &s.kv,
            hidden_hist: &s.hidden_hist,
            last_hidden: &s.last_hidden,
            gdp_rec: &s.gdp_rec,
            gdp_conv: &s.gdp_conv,
            cap: s.cap,
            has_hidden,
        };
        capture_prefix_snapshot(
            gpu,
            geom,
            &src,
            tokens,
            prefix_len,
            &mut self.snapshot_stage,
        )
    }

    /// Per-slot [`Self::try_restore_prefix`]: restores into the slot's own
    /// buffers and sets `slot.cur_pos = entry.prefix_len`. Returns false (no
    /// copies) when the entry shape/length does not fit the slot.
    fn try_restore_slot_prefix(
        &mut self,
        slot: usize,
        entry: &prefix_cache::PrefixEntry,
    ) -> Result<bool> {
        let n = entry.prefix_len;
        let rec_bytes = GDP_LAYERS * self.geom.gdp_state_floats() * 4;
        let conv_bytes = GDP_LAYERS * self.geom.gdp_conv_elems() * 2;
        let has_hidden = self.mtp_available();
        let dims = prefix_cache::PrefixDims::new(self.kv.len(), has_hidden, rec_bytes, conv_bytes);
        let max_seq = self.max_seq;
        let log_enabled = self.prefix_cache.log_enabled();
        if !entry.is_valid_for(&dims) || n > max_seq {
            if log_enabled {
                eprintln!(
                    "[mistral5-prefix] slot {slot} snapshot shape mismatch len={} (max_seq={}); falling back",
                    n, max_seq
                );
            }
            return Ok(false);
        }
        self.ensure_slot_capacity(slot, n)?;
        let ws_hidden = self.ws.hidden.ptr;
        let gpu = &self.gpu;
        let s = self
            .slots
            .get_mut(slot)
            .and_then(|x| x.as_mut())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        let ok = restore_prefix_snapshot(
            gpu,
            &dims,
            max_seq,
            s.cap,
            entry,
            &s.kv,
            &s.hidden_hist,
            has_hidden,
            &s.last_hidden,
            ws_hidden,
            &s.gdp_rec,
            &s.gdp_conv,
            log_enabled,
        )?;
        if ok {
            s.cur_pos = n;
            s.mtp_warmed = false;
        }
        Ok(ok)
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

    /// Best-effort per-slot snapshot; same eligibility/dimension/byte policies
    /// as [`Self::try_maybe_snapshot_prefix`], but captures the slot's own
    /// buffers. Any capture/write error is logged and never fails generation.
    fn maybe_snapshot_slot_prefix(&mut self, slot: usize, tokens: &[u32], prefix_len: usize) {
        if let Err(e) = self.try_maybe_snapshot_slot_prefix(slot, tokens, prefix_len) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] slot {slot} snapshot len={prefix_len} failed (ignored): {e:#}"
                );
            }
        }
    }

    fn try_maybe_snapshot_slot_prefix(
        &mut self,
        slot: usize,
        tokens: &[u32],
        prefix_len: usize,
    ) -> Result<()> {
        if !self.prefix_cache.enabled() {
            return Ok(());
        }
        let slot_cap = self
            .slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.cap)
            .unwrap_or(0);
        if prefix_len == 0
            || prefix_len > tokens.len()
            || prefix_len < self.prefix_cache.min_tokens()
            || prefix_len > self.max_seq
            || prefix_len > slot_cap
        {
            return Ok(());
        }
        let prefix_tokens = &tokens[..prefix_len];
        if has_image_tokens(prefix_tokens) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] slot {slot} skip snapshot len={} (contains image tokens)",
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
                        "[mistral5-prefix] slot {slot} skip snapshot len={} (byte size overflow)",
                        prefix_len
                    );
                }
                return Ok(());
            }
        };
        if !self.prefix_cache.accepts_bytes(bytes) {
            if self.prefix_cache.log_enabled() {
                eprintln!(
                    "[mistral5-prefix] slot {slot} skip snapshot len={} bytes={} (over memory/disk limits)",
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
        let entry = self.capture_slot_prefix_entry(slot, tokens, prefix_len)?;
        let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
        let dims = self.prefix_cache.dims();
        if !entry.is_valid_for(&dims) {
            bail!(
                "captured slot prefix snapshot len={} failed shape validation (bytes={})",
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
                "[mistral5-prefix] captured slot={} len={} bytes={} layers={} in {:.1}ms (sync={:.1} cap={:.1} ins={:.1}; mem entries={} bytes={})",
                slot,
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

    fn small_gemm_limit(&self) -> usize {
        if self
            .row_batch_ext
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            MAX_SLOT_ROWS
        } else {
            MAX_BATCH_DECODE
        }
    }

    fn matmul_f32(&self, w: &MatW, x: u64, t: usize, out_f32: u64) -> Result<()> {
        if t <= self.small_gemm_limit() {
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

    /// lm_head over up to `MAX_SLOT_ROWS` rows, chunked into `<= 8`-row calls so
    /// every rank uses the exact small-T GEMV path and TP2 all-reduces run on
    /// identical chunks in lockstep.
    fn lm_head_chunked(&self, x: u64, t: usize, out: u64, row_stride: usize) -> Result<()> {
        let mut off = 0usize;
        while off < t {
            let n = (t - off).min(8);
            self.lm_head_forward(
                x + (off * HIDDEN * 2) as u64,
                n,
                out + (off * row_stride * 4) as u64,
                row_stride,
            )?;
            off += n;
        }
        Ok(())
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
        let small_t = self.small_gemm_limit();
        if t > small_t && t >= prefill_tc_min() {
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
        if t <= small_t {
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
        let small_t = self.small_gemm_limit();
        if t <= small_t && w.k % 8 == 0 && (mask & bit) == 0 {
            return self.gpu.bf16_gemv(w.ptr(), x, out, w.n, w.k, t, 0, -1);
        }
        if t > small_t && t >= prefill_tc_min() && w.k % 64 == 0 && (mask & bit) == 0 {
            return self.gpu.bf16_gemm_tc(x, w.ptr(), out, t, w.n, w.k, w.n, 3);
        }
        self.gpu.gemm_f32(w.ptr(), w.n, w.k, x, t, out)
    }

    fn bf16_matmul_out(&self, w: &MatBf16, x: u64, t: usize, out: u64) -> Result<()> {
        self.bf16_matmul_out_bit(w, x, t, out, 1)
    }

    fn linear_bf16(&self, w: &MatBf16, x: u64, t: usize, out: u64, mode: i32) -> Result<()> {
        let mask = bf16_cublas_mask();
        let small_t = self.small_gemm_limit();
        if t <= small_t && w.k % 8 == 0 && (mask & 4) == 0 {
            return self.gpu.bf16_gemv(w.ptr(), x, out, w.n, w.k, t, out, mode);
        }
        if t > small_t && t >= prefill_tc_min() && w.k % 64 == 0 && (mask & 4) == 0 {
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

    #[allow(clippy::too_many_arguments)]
    fn run_gdp(
        &self,
        gi: usize,
        w: &GdpW,
        pos0: usize,
        t: usize,
        ckpt: bool,
        rec_base: u64,
        conv_base: u64,
    ) -> Result<()> {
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
        let rec_layer = rec_base + (gi * rec_state_bytes) as u64;
        let conv_layer = conv_base + (gi * conv_state_bytes) as u64;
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

    /// Batched GDP mixer for independent rows (per-slot state; packed slot/MTP
    /// verify rounds use up to `MAX_SLOT_ROWS` rows).
    /// Dense projections / gating / output-norm / wo run packed across all T
    /// rows; only the stateful causal conv and recurrent update are launched
    /// per row (`t = 1`) against each row's slot pointers and position.
    fn run_gdp_batch(&self, gi: usize, w: &GdpW, rows: &[RowState]) -> Result<()> {
        let ws = &self.ws;
        let geom = &self.geom;
        let t = rows.len();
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
        for (i, row) in rows.iter().enumerate() {
            let rec_layer = row.gdp_rec + (gi * rec_state_bytes) as u64;
            let conv_layer = row.gdp_conv + (gi * conv_state_bytes) as u64;
            let qkv_row = ws.gdp_qkv_gate.ptr + (i * ld_local * 2) as u64;
            let conv_row = ws.gdp_conv_out.ptr + (i * c_local * 2) as u64;
            let g_row = ws.gdp_g.ptr + (i * h_local * 4) as u64;
            let beta_row = ws.gdp_beta.ptr + (i * 3 * h_local * 4) as u64;
            let core_row = ws.gdp_core.ptr + (i * h_local * 64 * 2) as u64;
            let rec_ckpt = if row.ckpt_rec != 0 {
                row.ckpt_rec
                    + (gi * 4 * rec_state_bytes) as u64
                    + (row.ckpt_idx * rec_state_bytes) as u64
            } else {
                0
            };
            let conv_ckpt = if row.ckpt_conv != 0 {
                row.ckpt_conv
                    + (gi * 4 * conv_state_bytes) as u64
                    + (row.ckpt_idx * conv_state_bytes) as u64
            } else {
                0
            };
            self.gpu.gdp_conv(
                qkv_row,
                w.conv.ptr(),
                conv_layer,
                conv_row,
                1,
                conv_ckpt,
                c_local,
                ld_local,
            )?;
            self.gpu.gdp_recurrent(
                conv_row,
                g_row,
                beta_row,
                rec_layer,
                core_row,
                1,
                rec_ckpt,
                h_local,
                c_local,
            )?;
        }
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
        Ok(())
    }

    fn run_dsa(&self, di: usize, w: &DsaW, kv: &KvPtrs, pos0: usize, t: usize) -> Result<()> {
        let g = self.geom;
        self.run_dsa_kv(
            kv,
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
        kv: &KvPtrs,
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
        self.gpu.dsa_kv_append(ws.dsa_qkv.ptr, kv.kc, kv.vc, kv.ks, kv.vs, pos0, t, qdim)?;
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
                kv.idx_k,
                kv.idx_ks,
                ws.idx_q_fp8.ptr,
                ws.idx_weff.ptr,
            )?;
            // Fused score + top-2048 selection for every token in one launch.
            // For tokens with pos0 + local_t < 2048 the kernel zeroes the row
            // and stores count 0, matching dense attention's skip behavior.
            self.gpu.dsa_indexer_select(
                ws.idx_q_fp8.ptr,
                ws.idx_weff.ptr,
                kv.idx_k,
                kv.idx_ks,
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
                kv.idx_k,
                kv.idx_ks,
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
                kv.kc,
                kv.vc,
                kv.ks,
                kv.vs,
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
                    kv.kc,
                    kv.vc,
                    kv.ks,
                    kv.vs,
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
                    kv.kc,
                    kv.vc,
                    kv.ks,
                    kv.vs,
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

    /// Batched DSA mixer for independent rows (per-slot KV/indexer caches,
    /// up to `MAX_SLOT_ROWS` rows in packed verify rounds). Dense projections
    /// run packed across all T rows; the stateful per-token KV append, indexer
    /// prepare/select, and attention launch once per row (`t = 1`) against
    /// that row's slot cache pointers and position. Attention always uses the
    /// scalar kernel (matching the existing small-T decode path; dense rows
    /// ignore selected/counts, sparse rows are selected per row).
    fn run_dsa_batch(&self, di: usize, w: &DsaW, rows: &[RowState]) -> Result<()> {
        let g = self.geom;
        let ws = &self.ws;
        let t = rows.len();
        let q_heads = g.dsa_q_heads();
        let qdim = g.dsa_qdim();
        let qkv_rows = g.dsa_qkv_rows();
        let out_stride = qdim;
        let do_ar = g.is_tp();
        self.linear(&w.qkv, ws.norm_a.ptr, t, ws.dsa_qkv.ptr, 0)?;
        for (i, row) in rows.iter().enumerate() {
            let kv = &row.kv[di];
            self.gpu.dsa_kv_append(
                ws.dsa_qkv.ptr + (i * qkv_rows * 2) as u64,
                kv.kc,
                kv.vc,
                kv.ks,
                kv.vs,
                row.pos,
                1,
                qdim,
            )?;
        }
        self.linear_bf16(&w.idx_kw, ws.norm_a.ptr, t, ws.idx_kw.ptr, 0)?;
        let any_sparse = rows.iter().any(|r| r.pos >= INDEXER_TOPK);
        if any_sparse {
            self.gpu.dsa_ln3072(
                ws.norm_a.ptr,
                w.idx_q_norm_w.ptr(),
                w.idx_q_norm_b.ptr(),
                ws.idx_q_in.ptr,
                t,
            )?;
            self.linear(&w.idx_wq_b, ws.idx_q_in.ptr, t, ws.idx_q.ptr, 0)?;
        }
        for (i, row) in rows.iter().enumerate() {
            let kv = &row.kv[di];
            let kw_row = ws.idx_kw.ptr + (i * INDEXER_KW_ROWS * 2) as u64;
            if row.pos >= INDEXER_TOPK {
                let q_row = ws.idx_q.ptr + (i * INDEXER_Q_ROWS * 2) as u64;
                let qfp8_row = ws.idx_q_fp8.ptr + (i * INDEXER_Q_ROWS) as u64;
                let weff_row = ws.idx_weff.ptr + (i * 4 * 4) as u64;
                self.gpu.dsa_indexer_prepare(
                    q_row,
                    kw_row,
                    w.idx_k_norm_w.ptr(),
                    w.idx_k_norm_b.ptr(),
                    row.pos,
                    1,
                    kv.idx_k,
                    kv.idx_ks,
                    qfp8_row,
                    weff_row,
                )?;
                self.gpu.dsa_indexer_select(
                    qfp8_row,
                    weff_row,
                    kv.idx_k,
                    kv.idx_ks,
                    ws.selected.ptr + (i * INDEXER_TOPK * 4) as u64,
                    ws.counts.ptr + (i * 4) as u64,
                    row.pos,
                    1,
                )?;
            } else {
                self.gpu.dsa_indexer_prepare(
                    0,
                    kw_row,
                    w.idx_k_norm_w.ptr(),
                    w.idx_k_norm_b.ptr(),
                    row.pos,
                    1,
                    kv.idx_k,
                    kv.idx_ks,
                    0,
                    0,
                )?;
            }
        }
        for (i, row) in rows.iter().enumerate() {
            let kv = &row.kv[di];
            self.gpu.dsa_attention(
                kv.kc,
                kv.vc,
                kv.ks,
                kv.vs,
                ws.dsa_qkv.ptr + (i * qkv_rows * 2) as u64,
                ws.selected.ptr + (i * INDEXER_TOPK * 4) as u64,
                ws.counts.ptr + (i * 4) as u64,
                ws.dsa_attn_out.ptr + (i * out_stride * 2) as u64,
                row.pos,
                1,
                q_heads,
                qkv_rows,
                out_stride,
            )?;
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
                && t > self.small_gemm_limit()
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
        let state = FwdState::Contig(self.main_contig_state(pos0));
        self.forward_core(tokens, logits_rows, ckpt, vision, &state, Some(pos0))
    }

    fn main_contig_state(&self, pos0: usize) -> RowState {
        let mut kv = [KvPtrs::default(); 8];
        for (i, l) in self.kv.iter().take(8).enumerate() {
            kv[i] = l.ptrs();
        }
        RowState::base(pos0, self.gdp_rec.ptr, self.gdp_conv.ptr, kv)
    }

    /// Packed forward core shared by the single-sequence path, per-slot
    /// prompt prefill, and batched decode. `state` maps rows to KV/GDP state
    /// and absolute positions; linear/MoE/wide-residual work runs packed over
    /// all `t` rows, while stateful GDP/DSA updates dispatch to the contiguous
    /// kernels (`Contig`) or per-row `t = 1` launches (`Rows`).
    /// When `aux_pos0` is `Some(pos0)` the main-sequence `last_hidden` and
    /// `hidden_hist` (MTP) side buffers are updated; slot rows pass `None`.
    fn forward_core(
        &self,
        tokens: &[u32],
        logits_rows: u8,
        ckpt: bool,
        vision: Option<&VisionChunk>,
        state: &FwdState,
        aux_pos0: Option<usize>,
    ) -> Result<()> {
        let prev_ext = self
            .row_batch_ext
            .swap(matches!(state, FwdState::Rows(_)), std::sync::atomic::Ordering::Relaxed);
        let res = (|| -> Result<()> {
        let t = tokens.len();
        ensure!(t > 0 && t <= MAX_CHUNK, "chunk size {t} outside 1..={MAX_CHUNK}");
        if logits_rows >= 2 {
            ensure!(
                t <= MAX_SLOT_ROWS,
                "packed logits rows t={t} exceeds max {MAX_SLOT_ROWS}"
            );
        }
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
            match state {
                FwdState::Contig(cs) => match &blk.mixer {
                    MixerW::Gdp(g) => self.run_gdp(
                        blk.spec.gdp_idx as usize,
                        g,
                        cs.pos,
                        t,
                        ckpt,
                        cs.gdp_rec,
                        cs.gdp_conv,
                    )?,
                    MixerW::Dsa(d) => {
                        let di = blk.spec.dsa_idx as usize;
                        self.run_dsa(di, d, &cs.kv[di], cs.pos, t)?
                    }
                },
                FwdState::Rows(rows) => match &blk.mixer {
                    MixerW::Gdp(g) => {
                        self.run_gdp_batch(blk.spec.gdp_idx as usize, g, rows)?
                    }
                    MixerW::Dsa(d) => {
                        self.run_dsa_batch(blk.spec.dsa_idx as usize, d, rows)?
                    }
                },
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
                    self.gpu.begin_alt_from_main()?;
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

        match state {
            FwdState::Contig(cs) => {
                if cs.hidden_dst != 0 && t > 0 {
                    self.gpu
                        .d2d_copy(cs.hidden_dst, ws.hidden.ptr, t * HIDDEN * 2)?;
                }
            }
            FwdState::Rows(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    if row.hidden_dst != 0 {
                        let src = ws.hidden.ptr + (i * HIDDEN * 2) as u64;
                        self.gpu.d2d_copy(row.hidden_dst, src, HIDDEN * 2)?;
                    }
                }
            }
        }
        if let Some(pos0) = aux_pos0 {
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
        }
        if logits_rows == 1 {
            let last_row = ws.hidden.ptr + ((t - 1) * HIDDEN * 2) as u64;
            self.lm_head_forward(last_row, 1, ws.logits.ptr, VOCAB)?;
        } else if logits_rows == 2 {
            self.lm_head_chunked(ws.hidden.ptr, t, ws.logits_all.ptr, VOCAB)?;
            self.gpu.argmax_rows(ws.logits_all.ptr, ws.argmax_ids.ptr, t)?;
        } else if logits_rows == 3 {
            self.lm_head_chunked(ws.hidden.ptr, t, ws.logits_all.ptr, VOCAB)?;
        }
        Ok(())
        })();
        self.row_batch_ext
            .store(prev_ext, std::sync::atomic::Ordering::Relaxed);
        res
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
                if let Some((first_row, positions)) =
                    image_chunk_positions(&image_positions, off, n, &mut img_cursor)
                {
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
        ensure!(
            rows > 0 && rows <= MAX_SLOT_ROWS,
            "logits rows {rows} out of range 1..={MAX_SLOT_ROWS}"
        );
        let mut out = vec![0f32; rows * VOCAB];
        self.gpu.dtoh_at::<f32>(self.ws.logits_all.ptr, &mut out)?;
        Ok(out)
    }

    /// Read one slot-round logits row (raw f32 logits) from `ws.logits_all`.
    pub fn read_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        ensure!(
            row < MAX_SLOT_ROWS,
            "logits row {row} out of range 0..{MAX_SLOT_ROWS}"
        );
        let mut out = vec![0f32; VOCAB];
        self.gpu.dtoh_at::<f32>(
            self.ws.logits_all.ptr + (row * VOCAB * 4) as u64,
            &mut out,
        )?;
        Ok(out)
    }

    /// In-place softmax (temperature + min_p) of `rows` verify/batch logits rows in one launch.
    pub fn logits_softmax_rows(&self, rows: usize, inv_temp: f32, min_p: f32) -> Result<()> {
        self.logits_softmax_rows_at(0, rows, inv_temp, min_p)
    }

    /// In-place softmax of `rows` rows starting at `row_start` in `ws.logits_all`.
    pub fn logits_softmax_rows_at(
        &self,
        row_start: usize,
        rows: usize,
        inv_temp: f32,
        min_p: f32,
    ) -> Result<()> {
        ensure!(
            rows > 0 && row_start + rows <= MAX_SLOT_ROWS,
            "logits rows {row_start}..{} out of range 1..={MAX_SLOT_ROWS}",
            row_start + rows
        );
        let p = self.ws.logits_all.ptr + (row_start * VOCAB * 4) as u64;
        self.gpu.softmax_minp(p, p, rows, VOCAB, inv_temp, min_p)
    }

    /// Gather the argmax token for `t` rows starting at `row_start` into
    /// `argmax_ids[out_start..out_start+t]`.
    pub fn argmax_rows_at(&self, row_start: usize, t: usize, out_start: usize) -> Result<()> {
        ensure!(
            t > 0 && row_start + t <= MAX_SLOT_ROWS && out_start + t <= MAX_SLOT_ROWS,
            "argmax rows {row_start}+{t} / out {out_start} out of range"
        );
        self.gpu.argmax_rows(
            self.ws.logits_all.ptr + (row_start * VOCAB * 4) as u64,
            self.ws.argmax_ids.ptr + (out_start * 4) as u64,
            t,
        )
    }

    /// Read `n` argmax ids previously written by [`Self::argmax_rows_at`] (or
    /// the single-token batch argmax at offset 0).
    pub fn read_argmax_at(&self, out_start: usize, n: usize) -> Result<Vec<u32>> {
        ensure!(
            n > 0 && out_start + n <= MAX_SLOT_ROWS,
            "argmax read {out_start}+{n} out of range"
        );
        let mut out = vec![0i32; n];
        self.gpu.dtoh_at::<i32>(
            self.ws.argmax_ids.ptr + (out_start * 4) as u64,
            &mut out,
        )?;
        Ok(out.into_iter().map(|v| v as u32).collect())
    }

    /// Gather p_i[draft_i] (target row probabilities) and q_i[draft_i] (draft row
    /// probabilities) for i in 0..k with one kernel + one D2H sync.
    pub fn gather_pq(&self, k: usize, drafts: &[u32]) -> Result<Vec<f32>> {
        self.gather_pq_rows(0, 0, k, drafts)
    }

    /// Offset version of [`Self::gather_pq`]: target probability rows start at
    /// `p_row_start` in `ws.logits_all`, draft probability rows at `q_row_start`
    /// in `ws.draft_probs`.
    pub fn gather_pq_rows(
        &self,
        p_row_start: usize,
        q_row_start: usize,
        k: usize,
        drafts: &[u32],
    ) -> Result<Vec<f32>> {
        ensure!(k > 0 && k <= 3 && drafts.len() >= k, "gather_pq k={k}");
        ensure!(
            p_row_start + k <= MAX_SLOT_ROWS && q_row_start + k <= MAX_DRAFT_ROWS,
            "gather_pq rows out of range p={p_row_start} q={q_row_start} k={k}"
        );
        let toks: Vec<i32> = drafts[..k].iter().map(|&t| t as i32).collect();
        self.gpu.htod_i32(self.ws.moe_idx.ptr, &toks)?;
        self.gpu.gather_pq(
            self.ws.logits_all.ptr + (p_row_start * VOCAB * 4) as u64,
            self.ws.draft_probs.ptr + (q_row_start * VOCAB * 4) as u64,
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
        ensure!(
            row < MAX_SLOT_ROWS && (tok as usize) < VOCAB,
            "logits_row_prob out of range"
        );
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
        ensure!(row < MAX_SLOT_ROWS, "logits row {row} out of range");
        let p = self.ws.logits_all.ptr + (row * VOCAB * 4) as u64;
        self.sample_prob_vec(p, 0, false, u)
    }

    pub fn residual_sample_rows(&self, p_row: usize, q_row: usize, u: f32) -> Result<u32> {
        ensure!(
            p_row < MAX_SLOT_ROWS && q_row < MAX_DRAFT_ROWS,
            "residual rows out of range"
        );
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
        self.draft_softmax_and_sample_row(step, inv_temp, min_p, u)
    }

    /// Draft-step softmax + GPU sample into an explicit `ws.draft_probs` row.
    /// Single-sequence path uses rows 0..3; slot engine uses `slot * 4 + step`.
    pub fn draft_softmax_and_sample_row(
        &self,
        q_row: usize,
        inv_temp: f32,
        min_p: f32,
        u: f32,
    ) -> Result<u32> {
        ensure!(
            q_row < MAX_DRAFT_ROWS,
            "draft probability row {q_row} out of range 0..{MAX_DRAFT_ROWS}"
        );
        let logits = self.ws.logits_all.ptr;
        let probs = self.ws.draft_probs.ptr + (q_row * VOCAB * 4) as u64;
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

    /// True once the per-slot MTP prompt KV cache has been warmed for the
    /// slot's current sequence.
    pub fn slot_mtp_warmed(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.mtp_warmed)
            .unwrap_or(false)
    }

    fn slot_hidden_hist_ptr(&self, slot: usize, tok_off: usize, t: usize) -> Result<u64> {
        let s = self
            .slots
            .get(slot)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?;
        ensure!(
            !s.hidden_hist.is_empty(),
            "slot {slot} hidden_hist missing with MTP enabled"
        );
        let rows_end = tok_off
            .checked_add(t)
            .ok_or_else(|| anyhow!("slot {slot} hidden_hist range overflow off={tok_off} t={t}"))?;
        ensure!(
            rows_end <= s.cap,
            "slot {slot} hidden_hist range {tok_off}..{rows_end} exceeds cap {}",
            s.cap
        );
        let off = tok_off
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| anyhow!("slot {slot} hidden_hist byte offset overflow off={tok_off}"))?;
        Ok(s.hidden_hist.ptr + off as u64)
    }

    fn slot_mtp_cache_only(
        &mut self,
        slot: usize,
        tokens: &[u32],
        hidden_hist_off: usize,
        pos0: usize,
    ) -> Result<()> {
        let t = tokens.len();
        ensure!(t > 0 && t <= MAX_CHUNK, "slot mtp cache_only chunk {t}");
        let end = pos0
            .checked_add(t)
            .ok_or_else(|| anyhow!("slot mtp position overflow pos0={pos0} t={t}"))?;
        ensure!(
            end <= self.max_seq,
            "slot mtp pos {end} exceeds max_seq {}",
            self.max_seq
        );
        let hid_end = hidden_hist_off
            .checked_add(t)
            .ok_or_else(|| anyhow!("slot mtp hidden range overflow off={hidden_hist_off} t={t}"))?;
        ensure!(
            hid_end <= self.max_seq,
            "slot mtp hidden end {hid_end} exceeds max_seq {}",
            self.max_seq
        );
        self.ensure_slot_capacity(slot, end.max(hid_end))?;
        let hidden_ptr = self.slot_hidden_hist_ptr(slot, hidden_hist_off, t)?;
        let mtp = self.weights.mtp.as_ref().ok_or_else(|| anyhow!("mtp weights missing"))?;
        let kv_ptrs = self.slots[slot]
            .as_ref()
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?
            .mtp_kv
            .ptrs();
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
            kv_ptrs.kc,
            kv_ptrs.vc,
            kv_ptrs.ks,
            kv_ptrs.vs,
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
            kv_ptrs.idx_k,
            kv_ptrs.idx_ks,
            0,
            0,
        )?;
        Ok(())
    }

    fn slot_mtp_full_step_prep(
        &mut self,
        slot: usize,
        token: u32,
        hidden: MtpHiddenRef,
        pos: usize,
    ) -> Result<()> {
        ensure!(pos < self.max_seq, "slot mtp pos {pos} >= max_seq {}", self.max_seq);
        self.ensure_slot_capacity(slot, pos + 1)?;
        let hidden_ptr = match hidden {
            MtpHiddenRef::Hist(tok_off) => self.slot_hidden_hist_ptr(slot, tok_off, 1)?,
            MtpHiddenRef::WsHidden => self.ws.hidden.ptr,
        };
        let mtp = self.weights.mtp.as_ref().ok_or_else(|| anyhow!("mtp weights missing"))?;
        let kv_ptrs = self.slots[slot]
            .as_ref()
            .ok_or_else(|| anyhow!("slot {slot} is not allocated"))?
            .mtp_kv
            .ptrs();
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
        self.run_dsa_kv(
            &kv_ptrs,
            &mtp.dsa,
            pos,
            1,
            DSA_HEADS,
            DSA_ATTN_OUT,
            DSA_ATTN_OUT + 2 * DSA_KV_DIM,
            DSA_ATTN_OUT,
            false,
        )?;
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

    fn slot_mtp_full_step(
        &mut self,
        slot: usize,
        token: u32,
        hidden: MtpHiddenRef,
        pos: usize,
    ) -> Result<u32> {
        self.slot_mtp_full_step_prep(slot, token, hidden, pos)?;
        self.draft_lm_head_head(0)?;
        let ws = &self.ws;
        self.gpu.argmax_rows(ws.logits_all.ptr, ws.argmax_ids.ptr, 1)?;
        let mut id = [0i32; 1];
        self.gpu.dtoh_at::<i32>(ws.argmax_ids.ptr, &mut id)?;
        Ok(id[0] as u32)
    }

    /// Per-slot [`Self::spec_warm_prompt`]: warm this slot's MTP KV cache for
    /// prompt pairs p = 0 .. L-2 using the slot's own hidden history. Under
    /// TP2 the head broadcasts `Op::SlotWarm` so both ranks warm identically.
    pub fn slot_warm_prompt(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        if !self.mtp_available() {
            return Ok(());
        }
        let l = prompt.len();
        if l <= 1 {
            return Ok(());
        }
        ensure!(
            l <= self.max_seq,
            "slot_warm_prompt len {l} exceeds max_seq {}",
            self.max_seq
        );
        self.ensure_slot_capacity(slot, l)?;
        if let Some(tp) = &self.tp {
            if tp.is_head {
                tp.broadcast_op(&super::tp::Op::SlotWarm {
                    slot: slot as u32,
                    tokens: prompt.to_vec(),
                })?;
            }
        }
        self.slot_warm_prompt_local(slot, prompt)
    }

    fn slot_warm_prompt_local(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
        if !self.mtp_available() {
            return Ok(());
        }
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        let l = prompt.len();
        if l <= 1 {
            return Ok(());
        }
        ensure!(
            l <= self.max_seq,
            "slot_warm_prompt len {l} exceeds max_seq {}",
            self.max_seq
        );
        self.ensure_slot_capacity(slot, l)?;
        let total = l - 1;
        let mut p0 = 0usize;
        while p0 < total {
            let n = (total - p0).min(MAX_CHUNK);
            self.slot_mtp_cache_only(slot, &prompt[p0 + 1..p0 + 1 + n], p0, p0)?;
            p0 += n;
        }
        if let Some(s) = self.slots[slot].as_mut() {
            s.mtp_warmed = true;
        }
        Ok(())
    }

    /// Per-slot greedy MTP commit + draft (mirrors [`Self::mtp_commit_and_draft`]).
    pub fn slot_mtp_commit_and_draft(
        &mut self,
        slot: usize,
        mtp_start_pos: usize,
        commit_toks: &[u32],
        depth: usize,
    ) -> Result<Vec<u32>> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        if !self.mtp_available() || depth == 0 {
            return Ok(Vec::new());
        }
        let cnt = commit_toks.len();
        ensure!(cnt >= 1, "empty commit_toks");
        let p = mtp_start_pos
            .checked_add(cnt - 1)
            .ok_or_else(|| anyhow!("slot mtp position overflow start={mtp_start_pos} cnt={cnt}"))?;
        ensure!(p < self.max_seq, "slot mtp pos {p} >= max_seq {}", self.max_seq);
        let need = p.saturating_add(depth).min(self.max_seq).max(1);
        self.ensure_slot_capacity(slot, need)?;
        if cnt > 1 {
            self.slot_mtp_cache_only(slot, &commit_toks[..cnt - 1], mtp_start_pos, mtp_start_pos)?;
        }
        let d0 = self.slot_mtp_full_step(slot, commit_toks[cnt - 1], MtpHiddenRef::Hist(p), p)?;
        let mut drafts = vec![d0];
        for d in 1..depth {
            let Some(pos) = p.checked_add(d) else { break };
            if pos >= self.max_seq {
                break;
            }
            let out = self.slot_mtp_full_step(slot, drafts[d - 1], MtpHiddenRef::WsHidden, pos)?;
            drafts.push(out);
        }
        Ok(drafts)
    }

    /// Per-slot stochastic MTP commit + draft (mirrors
    /// [`Self::mtp_commit_and_draft_sampled_gpu`]). Draft distributions for
    /// slot `slot` are stored in `ws.draft_probs` rows `slot*4 + step`.
    pub fn slot_mtp_commit_and_draft_sampled_gpu(
        &mut self,
        slot: usize,
        mtp_start_pos: usize,
        commit_toks: &[u32],
        depth: usize,
        inv_temp: f32,
        min_p: f32,
        rng: &mut Rng,
    ) -> Result<Vec<u32>> {
        ensure!(
            slot < MAX_BATCH_SLOTS,
            "slot {slot} out of range 0..{MAX_BATCH_SLOTS}"
        );
        if !self.mtp_available() || depth == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            depth <= MAX_MTP_GROUP_ROWS,
            "slot mtp depth {depth} exceeds {MAX_MTP_GROUP_ROWS}"
        );
        let cnt = commit_toks.len();
        ensure!(cnt >= 1, "empty commit_toks");
        let p = mtp_start_pos
            .checked_add(cnt - 1)
            .ok_or_else(|| anyhow!("slot mtp position overflow start={mtp_start_pos} cnt={cnt}"))?;
        ensure!(p < self.max_seq, "slot mtp pos {p} >= max_seq {}", self.max_seq);
        let need = p.saturating_add(depth).min(self.max_seq).max(1);
        self.ensure_slot_capacity(slot, need)?;
        if cnt > 1 {
            self.slot_mtp_cache_only(slot, &commit_toks[..cnt - 1], mtp_start_pos, mtp_start_pos)?;
        }
        let q_row_base = slot * MAX_MTP_GROUP_ROWS;
        let mut drafts = Vec::with_capacity(depth);
        for d in 0..depth {
            if d == 0 {
                self.slot_mtp_full_step_prep(slot, commit_toks[cnt - 1], MtpHiddenRef::Hist(p), p)?;
            } else {
                let Some(pos) = p.checked_add(d) else { break };
                if pos >= self.max_seq {
                    break;
                }
                let prev = *drafts.last().unwrap();
                self.slot_mtp_full_step_prep(slot, prev, MtpHiddenRef::WsHidden, pos)?;
            }
            self.draft_lm_head_head(d)?;
            let u = rng.next_f32();
            let tok = self.draft_softmax_and_sample_row(q_row_base + d, inv_temp, min_p, u)?;
            drafts.push(tok);
        }
        Ok(drafts)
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
        self.run_dsa_kv(&kv.ptrs(), &mtp.dsa, pos, 1, DSA_HEADS, DSA_ATTN_OUT, DSA_ATTN_OUT + 2 * DSA_KV_DIM, DSA_ATTN_OUT, false)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_batch_steps_packs_positions_and_resets() {
        let slot_pos = [Some(7usize), None, Some(0)];
        let steps = vec![
            BatchStep::new(0, 11),
            BatchStep::new(1, 22),
            BatchStep { slot: 2, token: 33, reset: true },
        ];
        let plan = plan_batch_steps(&steps, &slot_pos, 1024).unwrap();
        assert_eq!(plan, vec![(0, 7, false), (1, 0, false), (2, 0, true)]);
    }

    #[test]
    fn plan_batch_steps_advances_sequentially_per_slot() {
        let mut cur = [0usize; MAX_BATCH_SLOTS];
        for round in 0..4usize {
            let slots: Vec<Option<usize>> = cur.iter().map(|p| Some(*p)).collect();
            let steps = vec![
                BatchStep::new(3, (100 + round) as u32),
                BatchStep::new(0, (200 + round) as u32),
            ];
            let plan = plan_batch_steps(&steps, &slots, 1024).unwrap();
            assert_eq!(plan[0], (3, round, false));
            assert_eq!(plan[1], (0, round, false));
            for (slot, base, _) in plan {
                cur[slot] = base + 1;
            }
        }
        assert_eq!(cur[0], 4);
        assert_eq!(cur[3], 4);
    }

    #[test]
    fn plan_batch_steps_rejects_bad_batches() {
        let slots = vec![Some(0usize); MAX_BATCH_SLOTS];
        assert!(plan_batch_steps(&[], &slots, 1024).is_err());
        // duplicate slot
        let dup = vec![BatchStep::new(1, 5), BatchStep::new(1, 6)];
        assert!(plan_batch_steps(&dup, &slots, 1024).is_err());
        // slot out of range
        let bad = vec![BatchStep::new(MAX_BATCH_SLOTS, 5)];
        assert!(plan_batch_steps(&bad, &slots, 1024).is_err());
        // token out of vocab
        let bad_tok = vec![BatchStep::new(0, VOCAB as u32)];
        assert!(plan_batch_steps(&bad_tok, &slots, 1024).is_err());
        // over max batch width
        let too_many: Vec<BatchStep> = (0..=MAX_BATCH_DECODE)
            .map(|i| BatchStep::new(i, 1))
            .collect();
        assert!(plan_batch_steps(&too_many, &slots, 1024).is_err());
        // position at max_seq
        let mut at_end = vec![None; MAX_BATCH_SLOTS];
        at_end[0] = Some(1024);
        assert!(plan_batch_steps(&[BatchStep::new(0, 1)], &at_end, 1024).is_err());
        // a reset at max_seq is allowed (rewinds to position 0)
        let reset = vec![BatchStep { slot: 0, token: 1, reset: true }];
        assert_eq!(plan_batch_steps(&reset, &at_end, 1024).unwrap(), vec![(0, 0, true)]);
    }

    #[test]
    fn batch_step_serde_roundtrip() {
        let s = BatchStep::reset(3, 42);
        let j = serde_json::to_string(&s).unwrap();
        let back: BatchStep = serde_json::from_str(&j).unwrap();
        assert_eq!(s, back);
        // reset field defaults to false for older/clients omitting it.
        let plain: BatchStep = serde_json::from_str(r#"{"slot":2,"token":9}"#).unwrap();
        assert_eq!(plain, BatchStep::new(2, 9));
    }

    #[test]
    fn decode_row_bounds_fit_max_batch() {
        assert!(MAX_BATCH_DECODE <= 8, "row-major gemv kernels support T <= 8");
        assert!(MAX_BATCH_SLOTS >= MAX_BATCH_DECODE);
    }

    #[test]
    fn image_chunk_positions_slices_across_chunks() {
        let positions = vec![1usize, 5, 6, 9, 12];
        let mut cursor = 0usize;
        // Each image token consumes one embedding row in global order.
        assert_eq!(
            image_chunk_positions(&positions, 0, 4, &mut cursor),
            Some((0, vec![1]))
        );
        assert_eq!(
            image_chunk_positions(&positions, 4, 4, &mut cursor),
            Some((1, vec![1, 2]))
        );
        // A position exactly at chunk_end belongs to the next chunk.
        assert_eq!(
            image_chunk_positions(&positions, 8, 4, &mut cursor),
            Some((3, vec![1]))
        );
        assert_eq!(
            image_chunk_positions(&positions, 12, 4, &mut cursor),
            Some((4, vec![0]))
        );
        assert_eq!(
            image_chunk_positions(&positions, 16, 4, &mut cursor),
            None
        );
        assert_eq!(cursor, positions.len());
    }

    #[test]
    fn image_chunk_positions_handles_empty_prefix_chunks() {
        let positions = vec![10usize];
        let mut cursor = 0usize;
        assert_eq!(image_chunk_positions(&positions, 0, 8, &mut cursor), None);
        assert_eq!(cursor, 0);
        assert_eq!(
            image_chunk_positions(&positions, 8, 8, &mut cursor),
            Some((0, vec![2]))
        );
    }

    #[test]
    fn validate_image_prompt_checks_placeholders_and_spans() {
        let mut tokens = vec![1u32, 2, 3];
        let off = vision::emit_image_placeholders(4, 6, &mut tokens).unwrap();
        assert_eq!(off, 3);
        tokens.extend_from_slice(&[7, 8]);
        let meta = ImageMeta::new(off, 4, 6);
        assert_eq!(meta.token_count, 6);
        assert_eq!(
            Mistral5Model::validate_image_prompt(&tokens, &[meta.clone()]).unwrap(),
            vec![3, 4, 5, 7, 8, 9]
        );
        assert!(Mistral5Model::validate_image_prompt(&tokens, &[]).unwrap().is_empty());

        let mut bad = tokens.clone();
        bad[off + 1] = 1;
        assert!(Mistral5Model::validate_image_prompt(&bad, &[meta.clone()]).is_err());

        let mut two = tokens.clone();
        let off2 = vision::emit_image_placeholders(4, 6, &mut two).unwrap();
        let m1 = ImageMeta::new(off, 4, 6);
        let m2 = ImageMeta::new(off2, 4, 6);
        assert_eq!(
            Mistral5Model::validate_image_prompt(&two, &[m1.clone(), m2.clone()]).unwrap().len(),
            12
        );
        // The second image starting before the first image's span ends is rejected.
        let overlap = ImageMeta::new(off + 1, 4, 6);
        assert!(Mistral5Model::validate_image_prompt(&two, &[m1, overlap, m2]).is_err());
    }
}
