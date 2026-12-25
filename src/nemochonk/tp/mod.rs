//! `nemochonk::tp` — Tensor + Inner-TP/EP + 128-aligned Vocabulary parallelism (`TP1/2/3/4/6/8`),
//! Velo-Fabric RDMA transport (`NemoChonkXport`), pre-sliced RoCEv2 shard shipper (`ship`), and
//! Head/Node lockstep coordinator (`launch`).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use crate::nemochonk::model::BatchedLaneDesc;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;

/// Per-lane post-verify commit descriptor inside `TpOp::BatchedPostCommit`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchedCommitItem {
    pub slot_idx: usize,
    pub base_lane: usize,
    pub log_row_start: usize,
    pub do_rollback: bool,
    pub pre_pos: usize,
    pub n_keep: usize,
    pub mtp_set_pos: Option<usize>,
    pub mtp_commit_first_cur: Option<i32>,
    pub mtp_commit_extra: Vec<i32>,
    pub mtp_commit_h_off: usize,
    pub save_h_row: usize,
    #[serde(default)]
    pub save_h_done: bool,
}

/// Per-lane compact VP-TopS + SplitMix64 verify parameters (`ST-SAMP-016` / `020` / `011`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpVpLaneIn {
    pub slot_idx: usize,
    pub r0: usize,
    pub rlen: usize,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub rep_pen: f32,
    pub freq_pen: f32,
    pub pres_pen: f32,
    pub rng_state: u64,
    pub q_dists: Vec<Vec<(u32, f32)>>,
}

/// Lockstep control message broadcast by rank 0 head to peer nodes `1..world`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpFrame {
    pub seq: u64,
    pub op: TpOp,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TpOp {
    EnsureSlot {
        slot_idx: usize,
    },
    Reset {
        slot_idx: usize,
    },
    PrefillChunk {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        /// Length (in `u16` elements) of raw LE BF16 Pixtral vision embeddings streamed directly
        /// after this `TpOp` frame (`vis_emb_raw_len * 2` bytes on wire — avoids 64 MiB JSON limit!).
        #[serde(default)]
        vis_emb_raw_len: usize,
        /// Chunk-local destination token positions for each row of the vision embeddings.
        #[serde(default)]
        vis_chunk_pos: Option<Vec<i32>>,
        compute_last_logits: bool,
        #[serde(default)]
        df2_commit_p0: Option<usize>,
        /// Coalesced `Reset` before prefill (`ST-SERV-004`: saves 1 TCP RPC round-trip on miss).
        #[serde(default)]
        reset_before: bool,
        /// Coalesced `VmmPrepare { keep, want, victims }` before prefill (`ST-SERV-004`).
        #[serde(default)]
        vmm_prepare: Option<(usize, usize, Vec<usize>)>,
    },
    DecodeOrVerify {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        record_journal: bool,
        all_row_logits: bool,
        use_graph: bool,
        #[serde(default)]
        want_taps: bool,
    },
    Rollback {
        slot_idx: usize,
        pre_pos: usize,
        n_accept: usize,
    },
    SaveSlotHFinal {
        slot_idx: usize,
        row_idx: usize,
    },
    MtpStep {
        slot_idx: usize,
        tok_ids_shifted: Vec<i32>,
        /// `0` = `sc.h_final[h_row_off..]`, `1` = `sc.mtp_h`, `2` = `slots[slot_idx].slot_h_final`
        h_src: u8,
        h_row_off: usize,
        compute_last_logits: bool,
        use_graph: bool,
    },
    MtpSetPos {
        slot_idx: usize,
        mtp_seq_len: usize,
    },
    /// Batched single-RPC MTP draft step (`forward_mtp_step_graphed` + `draft_sample_from_rerank`).
    MtpDraftStep {
        slot_idx: usize,
        tok_id: i32,
        h_src: u8,
        use_graph: bool,
        k_top: usize,
    },
    /// Batched single-RPC verify + sample (`forward_trunk_tokens` + GPU verify / `argmax`/`topk64`).
    VerifyAndSample {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        record_journal: bool,
        use_graph: bool,
        pure_greedy: bool,
        k_top: usize,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        gpu_vp: Option<(TpVpLaneIn, bool)>,
    },
    /// Batched single-RPC post-verify commit (optional rollback + MTP/DFlash2 commit + save `slot_h_final`).
    PostVerifyCommit {
        slot_idx: usize,
        do_rollback: bool,
        pre_pos: usize,
        n_keep: usize,
        mtp_set_pos: Option<usize>,
        mtp_commit_first_cur: Option<i32>,
        mtp_commit_extra: Vec<i32>,
        mtp_commit_h_off: usize,
        save_h_row: usize,
        use_graph: bool,
        #[serde(default)]
        df2_commit: Option<(usize, usize)>,
        #[serde(default)]
        save_h_done: bool,
        #[serde(default)]
        pen_bump: Vec<u32>,
    },
    /// Clear lazy per-slot penalty histogram on request admit/reset (`ST-SAMP-019`).
    PenHistClear {
        slot_idx: usize,
    },
    /// Batch-bump shard penalty histograms (`ST-SAMP-019`).
    PenHistBump {
        updates: Vec<(usize, Vec<u32>)>,
    },
    SchemaMask {
        row_masks: Vec<Option<Vec<u32>>>,
    },
    /// In-kernel `min_tokens` EOS masking (`ST-SAMP-004`) across local vocab shard.
    MaskEos {
        eos_ids: Vec<u32>,
        rows: Vec<usize>,
    },
    Argmax {
        m: usize,
    },
    Topk64 {
        m: usize,
        k_top: usize,
    },
    LogSoftmaxStats {
        m: usize,
        probe_ids: Vec<u32>,
    },
    SavePrefix {
        slot_idx: usize,
        key: u64,
        row_start: usize,
        #[serde(default)]
        include_h: bool,
        #[serde(default)]
        first_tok: Option<u32>,
    },
    RestorePrefix {
        slot_idx: usize,
        key: u64,
        parts: Vec<(u64, usize, usize)>,
    },
    EvictPrefix {
        key: u64,
    },
    VmmBootAgree {
        digest: u64,
    },
    VmmPrepare {
        slot_idx: usize,
        keep: usize,
        want: usize,
        victims: Vec<usize>,
    },
    VmmFork {
        src: usize,
        dst: usize,
        reuse: usize,
        want: usize,
        victims: Vec<usize>,
        gdp_snap_key: Option<u64>,
    },
    /// Boot-time CUDA Graph precapture (`ST-GRAPH-001`) on `slot_idx`.
    PrecaptureGraphs {
        slot_idx: usize,
        mtp_on: bool,
        #[serde(default)]
        want_taps: bool,
    },
    /// Multi-lane batched MTP draft step (`ST-SPEC-013`).
    BatchedMtpDraft {
        slot_idxs: Vec<usize>,
        tok_ids: Vec<i32>,
        from_slot_h: bool,
        k_top: usize,
    },
    /// Multi-depth single-sync GPU batched MTP drafting (`ST-SAMP-013` / `ST-SPEC-055`).
    BatchedMtpDraftGpu {
        slot_idxs: Vec<usize>,
        anchors: Vec<i32>,
        max_d_per_lane: Vec<usize>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        rep_pens: Vec<f32>,
        freq_pens: Vec<f32>,
        pres_pens: Vec<f32>,
        rng_states: Vec<u64>,
        conf_stop: f32,
    },
    /// Lockstep multi-lane DFlash2 block-diffusion draft step (`1..=32` lanes).
    Df2DraftBatched {
        slot_ids: Vec<usize>,
        anchors: Vec<u32>,
        p0s: Vec<usize>,
        blk_len: usize,
        cap: usize,
        use_full_head: bool,
        #[serde(default)]
        temps: Vec<f32>,
        #[serde(default)]
        top_ps: Vec<f32>,
        #[serde(default)]
        min_ps: Vec<f32>,
        #[serde(default)]
        top_ks: Vec<usize>,
        #[serde(default)]
        carry: Option<crate::nemochonk::dflash2::Df2CarryIn>,
    },
    /// Lockstep single-lane Tree-DFlash2 conditional beam/Plackett-Luce draft step.
    Df2DraftTree {
        slot_idx: usize,
        anchor: u32,
        p0: usize,
        blk_len: usize,
        cap: usize,
        n_tot: usize,
        beam: usize,
        use_full_head: bool,
        #[serde(default)]
        temp: f32,
        #[serde(default)]
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        #[serde(default)]
        top_k_sample: usize,
        #[serde(default)]
        carry: Option<crate::nemochonk::dflash2::Df2CarryIn>,
    },
    /// Lockstep single-lane Tree-DFlash2 trunk verify + VP distribution extraction (`TP=1..8`).
    VerifyTreeAndSample {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        parents: Vec<i32>,
        anc_masks: Vec<u32>,
        save_mask: u32,
        use_graph: bool,
        pure_greedy: bool,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        vp_cfg: Option<(usize, f32, f32, f32, usize, f32, f32, f32, bool)>,
    },
    /// Lockstep single-lane Tree-DFlash2 state commit/rollback + DSA compaction + DFlash2 context commit.
    PostTreeCommit {
        slot_idx: usize,
        pre_pos: usize,
        path_nodes: Vec<usize>,
        use_graph: bool,
        #[serde(default)]
        mtp_commit_first_cur: Option<i32>,
        #[serde(default)]
        mtp_commit_extra: Vec<i32>,
        #[serde(default)]
        df2_commit: bool,
        #[serde(default)]
        pen_bump: Vec<u32>,
    },
    /// Multi-lane continuous batching trunk verify/decode + sample (`ST-SERV-001`/`ST-SPEC-013`).
    BatchedVerifyAndSample {
        lanes: Vec<BatchedLaneDesc>,
        tokens: Vec<i32>,
        record_journal: bool,
        row_masks: Option<Vec<Option<Vec<u32>>>>,
        pure_greedy: bool,
        k_top: usize,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        gpu_vp: Option<(Vec<TpVpLaneIn>, bool)>,
    },
    /// Multi-lane post-verify commit (rollback slices + batched MTP/DFlash2 KV sync + `slot_h_final` save).
    BatchedPostCommit {
        items: Vec<BatchedCommitItem>,
        #[serde(default)]
        df2_commits: Vec<(usize, usize, usize, usize)>,
        #[serde(default)]
        pen_bumps: Vec<(usize, Vec<u32>)>,
    },
    EnsureFrontier {
        slot_idx: usize,
    },
    FrontierReplayGdp {
        slot_idx: usize,
        target_pos: usize,
        ext_base_pos: Option<usize>,
    },
    FrontierClamp {
        slot_idx: usize,
        seq_len: usize,
    },
    CopySlotHFinalToScRow {
        slot_idx: usize,
        sc_row: usize,
    },
    BatchedPrefill {
        lanes: Vec<BatchedLaneDesc>,
        tok_ids: Vec<i32>,
        done_lane_indices: Vec<usize>,
    },
    HostOffloadPrefix {
        key: u64,
        vl_digest: u64,
    },
    HostRestoreToGpu {
        key: u64,
    },
    HostEvictPrefix {
        key: u64,
    },
    Park,
    IdleNop,
    Shutdown,
}

pub struct TpCoordinator {
    pub peers: Vec<TcpStream>,
    pub seq_no: u64,
}

impl TpCoordinator {
    pub fn new(mut peers: Vec<TcpStream>) -> Self {
        for s in &mut peers {
            let _ = s.set_nodelay(true);
        }
        Self { peers, seq_no: 0 }
    }

    pub fn broadcast(&mut self, op: &TpOp) -> anyhow::Result<()> {
        let frame = TpFrameRef { seq: self.seq_no, op };
        self.seq_no = self.seq_no.wrapping_add(1);
        for s in &mut self.peers {
            crate::cluster::send_json(s, &frame)?;
        }
        Ok(())
    }

    /// Broadcast a `TpOp` control message followed immediately by raw little-endian `u16` binary
    /// payload bytes on every peer socket (bypasses JSON integer array overhead and 64 MiB cap).
    pub fn broadcast_with_u16_blob(&mut self, op: &TpOp, payload: &[u16]) -> anyhow::Result<()> {
        use std::io::Write as _;
        #[cfg(target_endian = "little")]
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(payload.as_ptr() as *const u8, std::mem::size_of_val(payload))
        };
        #[cfg(not(target_endian = "little"))]
        let owned: Vec<u8> = payload.iter().flat_map(|x| x.to_le_bytes()).collect();
        #[cfg(not(target_endian = "little"))]
        let bytes: &[u8] = &owned;
        let frame = TpFrameRef { seq: self.seq_no, op };
        self.seq_no = self.seq_no.wrapping_add(1);
        for s in &mut self.peers {
            crate::cluster::send_json(s, &frame)?;
            if !bytes.is_empty() {
                s.write_all(bytes)?;
                s.flush()?;
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct TpFrameRef<'a> {
    seq: u64,
    op: &'a TpOp,
}
