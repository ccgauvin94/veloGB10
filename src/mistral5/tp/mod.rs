//! Mistral 5 Nano Velo-Fabric TP=2 support (head + zero-config node).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use self::xport::Xport;
use anyhow::{ensure, Result};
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
        /// Prefix length the head matched/restored from its prefix cache
        /// (0 = full prefill). The node resolves the same prefix length from
        /// its locally synchronized memory-only cache and must agree; this
        /// keeps TP2 suffix forwards and collectives in lockstep.
        #[serde(default)]
        prefix_len: usize,
        /// Image spans in the prompt (empty for text-only). When non-empty the
        /// head runs the Pixtral tower, then both ranks join lockstep BF16
        /// all-reduce(s) broadcasting the projected embeddings to the node.
        #[serde(default)]
        images: Vec<crate::mistral5::vision::ImageMeta>,
    },
    Verify { tokens: Vec<u32>, pos0: usize },
    Commit { acc: usize, k: usize, pos0: usize },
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

    pub fn broadcast_op(&self, op: &Op) -> Result<()> {
        if !self.is_head {
            return Ok(());
        }
        let payload = serde_json::to_vec(op)?;
        let len = (payload.len() as u32).to_le_bytes();
        let mut streams = self.streams.borrow_mut();
        for s in streams.iter_mut() {
            s.write_all(&len)?;
            s.write_all(&payload)?;
        }
        Ok(())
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
