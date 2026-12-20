//! Mistral 5 Nano Velo-Fabric TP=2 support (head + zero-config node).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use self::xport::Xport;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::io::{Read, Write};
use std::net::TcpStream;

/// Control-plane op broadcast by rank 0 (head) and replayed by rank 1 (node).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Op {
    Reset,
    Forward {
        tokens: Vec<u32>,
        want_logits: bool,
        /// Prefix length the head matched from its memory/disk prefix cache
        /// (0 = full prefill). When non-zero the node resolves that exact
        /// length from its own rank-local memory/disk cache, replies with
        /// `Op::PrefixAck` *before* restoring/forwarding, and both ranks use
        /// only the acknowledged length. This keeps TP2 suffix forwards and
        /// collectives in lockstep even when rank-local disk/LRU state
        /// diverges (a rejection downgrades both ranks to a full prefill).
        #[serde(default)]
        prefix_len: usize,
        /// Image spans in the prompt (empty for text-only). When non-empty the
        /// head runs the Pixtral tower, then both ranks join lockstep BF16
        /// all-reduce(s) broadcasting the projected embeddings to the node.
        #[serde(default)]
        images: Vec<crate::mistral5::vision::ImageMeta>,
    },
    /// Node -> head prefix handshake reply for a non-zero
    /// `Op::Forward { prefix_len }` or `Op::SlotForward { prefix_len }`: the
    /// announced length if the node found that exact entry locally (memory or
    /// disk), otherwise 0 (the head discards its candidate and both ranks
    /// forward the full prompt from position 0).
    PrefixAck { prefix_len: usize },
    Verify { tokens: Vec<u32>, pos0: usize },
    Commit { acc: usize, k: usize, pos0: usize },
    /// Prefill one prompt into a per-sequence batch slot (serialized per
    /// prompt). Both ranks reset that slot and forward the same chunks in
    /// lockstep. `prefix_len` is the head's matched prefix-cache length
    /// (0 = full prefill); when non-zero the node resolves that exact length
    /// from its own memory/disk cache and replies with `Op::PrefixAck` before
    /// either rank restores/forwards, so a rank-local disk/LRU disagreement
    /// downgrades both ranks to a full prefill.
    SlotForward {
        slot: u32,
        tokens: Vec<u32>,
        want_logits: bool,
        #[serde(default)]
        prefix_len: usize,
        /// Image spans in the prompt (empty for text-only). As with
        /// `Op::Forward`, the head encodes on the head/TP1 before announcing
        /// the op, and both ranks join lockstep BF16 all-reduce(s) broadcasting
        /// the projected embeddings to the node (node supplies zeros).
        #[serde(default)]
        images: Vec<crate::mistral5::vision::ImageMeta>,
    },
    /// Reset a batch slot's GDP state and position to 0 on both ranks.
    SlotReset { slot: u32 },
    /// Release a batch slot (drops GPU state) on both ranks.
    FreeSlot { slot: u32 },
    /// Batched decode: one token per step against per-slot state, packed into
    /// a single forward with shared weight reads. Both ranks apply the same
    /// schedule and join the same collectives; only the head reads logits.
    BatchDecode {
        steps: Vec<crate::mistral5::model::BatchStep>,
    },
    /// Warm one slot's per-sequence MTP KV cache for prompt pairs. Both ranks
    /// use their own slot hidden history/MTP cache to stay state-identical.
    SlotWarm {
        slot: u32,
        tokens: Vec<u32>,
    },
    /// Packed slot-engine decode round: plain single-token steps plus MTP
    /// verify groups (anchor + drafts at the slot's pos0). Both ranks execute
    /// the identical packed forward (shared GEMM/MoE/wide-residual rows and
    /// layer collectives); plain slots advance by one token, MTP slots await
    /// `Op::SlotCommit`.
    SlotVerify {
        plain: Vec<crate::mistral5::model::BatchStep>,
        mtp: Vec<crate::mistral5::model::SlotMtpVerify>,
    },
    /// Apply MTP verify accept decisions on both ranks (GDP rollback to the
    /// accepted checkpoint + `cur_pos = pos0 + 1 + acc`).
    SlotCommit {
        commits: Vec<crate::mistral5::model::SlotCommit>,
    },
    /// Draft-step synchronization: head has placed its MTP hidden in `out_a`;
    /// both ranks run the vocab-sharded draft lm_head and FP32 logits all-reduce.
    Draft { step: usize },
    Shutdown,
}

pub struct TpRank {
    pub x: Xport,
    pub is_head: bool,
    streams: RefCell<Vec<TcpStream>>,
}
unsafe impl Send for TpRank {}
unsafe impl Sync for TpRank {}

impl TpRank {
    pub fn new(x: Xport, is_head: bool, streams: Vec<TcpStream>) -> Result<Self> {
        for s in &streams {
            let _ = s.set_nodelay(true);
        }
        Ok(Self { x, is_head, streams: RefCell::new(streams) })
    }

    pub fn rank(&self) -> usize {
        self.x.rank
    }

    pub fn world(&self) -> usize {
        self.x.world
    }

    pub fn all_reduce_bf16(&self, stream: cudarc::driver::sys::CUstream, ptr: u64, n: usize) -> Result<()> {
        self.x.all_reduce_bf16(stream, ptr, n)
    }

    pub fn all_reduce_f32(&self, stream: cudarc::driver::sys::CUstream, ptr: u64, n: usize) -> Result<()> {
        self.x.all_reduce_f32(stream, ptr, n)
    }

    fn write_op(stream: &mut TcpStream, op: &Op) -> Result<()> {
        let payload = serde_json::to_vec(op)?;
        let len = (payload.len() as u32).to_le_bytes();
        stream.write_all(&len)?;
        stream.write_all(&payload)?;
        Ok(())
    }

    /// Node side: send one op frame (used for `Op::PrefixAck`) on the control
    /// stream. Same framing as head->node `broadcast_op` / `recv_op`.
    pub fn send_op(stream: &mut TcpStream, op: &Op) -> Result<()> {
        Self::write_op(stream, op)
    }

    pub fn broadcast_op(&self, op: &Op) -> Result<()> {
        if !self.is_head {
            return Ok(());
        }
        let mut streams = self.streams.borrow_mut();
        for s in streams.iter_mut() {
            Self::write_op(s, op)?;
        }
        Ok(())
    }

    /// Head side: broadcast `op` (must be `Op::Forward` or `Op::SlotForward`
    /// with non-zero `prefix_len`) and block for one `Op::PrefixAck` from every node. The
    /// node sends the ack after resolving the announced prefix from its local
    /// memory/disk cache and before restoring or forwarding, so a missing or
    /// mismatched entry downgrades both ranks to a full prefill instead of
    /// desyncing the forward schedule. Returns the common acknowledged length
    /// (or an error if nodes disagree or reply with a different op).
    pub fn broadcast_op_await_prefix_ack(&self, op: &Op) -> Result<usize> {
        if !self.is_head {
            return Ok(0);
        }
        let mut streams = self.streams.borrow_mut();
        for s in streams.iter_mut() {
            Self::write_op(s, op)?;
        }
        let mut agreed: Option<usize> = None;
        for (i, s) in streams.iter_mut().enumerate() {
            match Self::recv_op(s)
                .with_context(|| format!("node rank {} prefix ack", i + 1))?
            {
                Op::PrefixAck { prefix_len } => {
                    if let Some(prev) = agreed {
                        ensure!(
                            prev == prefix_len,
                            "mistral5 TP nodes disagreed on prefix ack: {prev} vs {prefix_len}"
                        );
                    }
                    agreed = Some(prefix_len);
                }
                other => bail!(
                    "expected Op::PrefixAck from node rank {}, got {other:?}",
                    i + 1
                ),
            }
        }
        Ok(agreed.unwrap_or(0))
    }

    pub fn recv_op(stream: &mut TcpStream) -> Result<Op> {
        let mut lb = [0u8; 4];
        stream.read_exact(&mut lb)?;
        let len = u32::from_le_bytes(lb) as usize;
        ensure!(len < 64 * 1024 * 1024, "mistral5 tp op frame too large: {len}");
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf)?;
        Ok(serde_json::from_slice(&buf)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mistral5::model::{BatchStep, SlotCommit, SlotMtpVerify};
    use crate::mistral5::vision::ImageMeta;

    #[test]
    fn batch_ops_serde_roundtrip() {
        let image = ImageMeta::new(5, 4, 6);
        let ops = vec![
            Op::SlotForward {
                slot: 2,
                tokens: vec![1, 2, 3],
                want_logits: true,
                prefix_len: 7,
                images: vec![image.clone()],
            },
            Op::SlotReset { slot: 2 },
            Op::FreeSlot { slot: 2 },
            Op::BatchDecode {
                steps: vec![BatchStep::new(0, 11), BatchStep::reset(3, 22)],
            },
            Op::SlotWarm { slot: 1, tokens: vec![4, 5, 6] },
            Op::SlotVerify {
                plain: vec![BatchStep::new(0, 7)],
                mtp: vec![SlotMtpVerify { slot: 1, anchor: 8, drafts: vec![9, 10], pos0: 12 }],
            },
            Op::SlotCommit {
                commits: vec![SlotCommit { slot: 1, acc: 1, k: 2, pos0: 12 }],
            },
        ];
        for op in ops {
            let j = serde_json::to_string(&op).unwrap();
            let back: Op = serde_json::from_str(&j).unwrap();
            match (&op, &back) {
                (
                    Op::BatchDecode { steps: a },
                    Op::BatchDecode { steps: b },
                ) => assert_eq!(a, b),
                (
                    Op::SlotForward {
                        slot: a,
                        tokens: ta,
                        want_logits: wa,
                        prefix_len: pa,
                        images: ia,
                    },
                    Op::SlotForward {
                        slot: b,
                        tokens: tb,
                        want_logits: wb,
                        prefix_len: pb,
                        images: ib,
                    },
                ) => {
                    assert_eq!((a, ta, wa, pa, ia), (b, tb, wb, pb, ib));
                }
                (Op::SlotReset { slot: a }, Op::SlotReset { slot: b }) => assert_eq!(a, b),
                (Op::FreeSlot { slot: a }, Op::FreeSlot { slot: b }) => assert_eq!(a, b),
                (Op::SlotWarm { slot: a, tokens: ta }, Op::SlotWarm { slot: b, tokens: tb }) => {
                    assert_eq!((a, ta), (b, tb));
                }
                (
                    Op::SlotVerify { plain: pa, mtp: ma },
                    Op::SlotVerify { plain: pb, mtp: mb },
                ) => {
                    assert_eq!((pa, ma), (pb, mb));
                }
                (Op::SlotCommit { commits: a }, Op::SlotCommit { commits: b }) => {
                    assert_eq!(a, b);
                }
                _ => panic!("op roundtrip variant mismatch"),
            }
        }
    }

    #[test]
    fn slot_forward_prefix_len_defaults_to_zero_for_legacy_frames() {
        let legacy = r#"{"SlotForward":{"slot":3,"tokens":[4,5],"want_logits":true}}"#;
        let op: Op = serde_json::from_str(legacy).unwrap();
        match op {
            Op::SlotForward { slot, tokens, want_logits, prefix_len, images } => {
                assert_eq!((slot, tokens, want_logits, prefix_len), (3, vec![4, 5], true, 0));
                assert!(images.is_empty());
            }
            other => panic!("unexpected op: {other:?}"),
        }
    }
}
