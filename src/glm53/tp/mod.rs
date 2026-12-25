//! `glm53::tp` — Tensor + Expert + 128-aligned Vocabulary parallelism (`TP1 / TP2 / TP4 / TP8`),
//! Velo-Fabric RDMA transport (`Glm53Xport`), RoCEv2 shard planner (`ship`), and Head/Node
//! lockstep coordinator (`launch`).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use crate::glm53::model::{BatchRollbackItem, BatchSlotStep};
use serde::{Deserialize, Serialize};
use std::net::TcpStream;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TpOp {
    EnsureSlot {
        slot_idx: usize,
    },
    Reset {
        #[serde(default)]
        slot_idx: usize,
    },
    PrefillChunk {
        #[serde(default)]
        slot_idx: usize,
        tok_ids: Vec<u32>,
        vis_pos_map: Option<Vec<i32>>,
        compute_last_logits: bool,
        want_taps: bool,
    },
    DecodeOrVerify {
        #[serde(default)]
        slot_idx: usize,
        tok_ids: Vec<u32>,
        record_snap: bool,
        use_graph: bool,
        want_taps: bool,
        /// Raw sampled token lockstep audit (`c3234cd4` invariant: recorded BEFORE `think_budget::filter_tok`!).
        prev_raw_tokens: Vec<u32>,
    },
    TreeVerify {
        #[serde(default)]
        slot_idx: usize,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<i32>,
        anc_masks: Vec<u32>,
        use_graph: bool,
        want_taps: bool,
        prev_raw_tokens: Vec<u32>,
    },
    CommitTreePath {
        #[serde(default)]
        slot_idx: usize,
        verify_start: usize,
        accepted_path: Vec<usize>,
        compact_taps: bool,
    },
    DecodeBatch {
        steps: Vec<BatchSlotStep>,
        want_taps: bool,
    },
    Rollback {
        #[serde(default)]
        slot_idx: usize,
        verify_start: usize,
        verify_m: usize,
        accepted_drafts: usize,
    },
    RollbackBatch {
        items: Vec<BatchRollbackItem>,
    },
    MtpForward {
        #[serde(default)]
        slot_idx: usize,
        pos_start: usize,
        next_tokens: Vec<u32>,
        reuse_last_dsa_sel: bool,
    },
    SchemaMask {
        is_mtp: bool,
        rows: usize,
        row_masks: Vec<Option<Vec<u32>>>,
    },
    GatherTopk {
        is_mtp: bool,
        rows: usize,
    },
    LogSoftmaxStats {
        is_mtp: bool,
        rows: usize,
        probe_ids: Vec<i32>,
    },
    DrafterInject {
        #[serde(default)]
        slot_idx: usize,
        pos_start: usize,
        #[serde(default)]
        tap_row_off: usize,
        m: usize,
    },
    DrafterPropose {
        #[serde(default)]
        slot_idx: usize,
        anchor_token: u32,
        #[serde(default)]
        need_top20: bool,
    },
    SavePrefix {
        #[serde(default)]
        slot_idx: usize,
        key: u64,
        #[serde(default)]
        row_start: usize,
    },
    RestorePrefix {
        #[serde(default)]
        slot_idx: usize,
        key: u64,
        /// `PFXPOOL2` ancestor-to-leaf row slices `(snap_key, lo, hi)` covering `[0..seq_len)`.
        /// Empty implies full standalone restore of `key`.
        #[serde(default)]
        parts: Vec<(u64, usize, usize)>,
    },
    EvictPrefix {
        key: u64,
    },
    /// Shared CUDA VMM KV pool lockstep ops (`--kv-pool lazy|full`).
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
        kda_snap_key: Option<u64>,
    },
    Shutdown,
}

pub struct TpCoordinator {
    pub peers: Vec<TcpStream>,
    broken: bool,
}

impl TpCoordinator {
    pub fn new(mut peers: Vec<TcpStream>) -> Self {
        for s in &mut peers {
            let _ = s.set_nodelay(true);
        }
        Self { peers, broken: false }
    }

    pub fn broadcast(&mut self, op: &TpOp) -> anyhow::Result<()> {
        for (idx, s) in self.peers.iter_mut().enumerate() {
            if let Err(e) = crate::cluster::send_json(s, op) {
                self.broken = true;
                return Err(e.context(format!("TP peer {} control stream broken", idx + 1)));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// Non-blocking TCP `MSG_PEEK` liveness probe across every TP worker control socket.
    /// Detects a dead/re-armed worker (`EOF` or `ECONNRESET`) even while the server is idle,
    /// returning `Some(dead_rank)` on the first failed peer (and latching `self.broken = true`).
    pub fn check_peers_alive(&mut self) -> Option<usize> {
        if self.broken {
            return Some(0);
        }
        let mut buf = [0u8; 1];
        for (idx, s) in self.peers.iter().enumerate() {
            let _ = s.set_nonblocking(true);
            let res = s.peek(&mut buf);
            let _ = s.set_nonblocking(false);
            match res {
                Ok(0) => {
                    self.broken = true;
                    return Some(idx + 1);
                }
                Ok(_) => {}
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.broken = true;
                    return Some(idx + 1);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::TpCoordinator;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn tp_coordinator_detects_idle_peer_eof_and_latches_broken() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer_side = TcpStream::connect(addr).unwrap();
        let (head_side, _) = listener.accept().unwrap();

        let mut coord = TpCoordinator::new(vec![head_side]);
        assert!(!coord.is_broken());
        assert_eq!(coord.check_peers_alive(), None);

        drop(peer_side);
        let mut detected = None;
        for _ in 0..50 {
            if let Some(rk) = coord.check_peers_alive() {
                detected = Some(rk);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(detected, Some(1));
        assert!(coord.is_broken());
    }
}
