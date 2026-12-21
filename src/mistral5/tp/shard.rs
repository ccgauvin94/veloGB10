//! TP=2 sharding geometry for Mistral 5 Nano.
//!
//! Only world == 2 is supported initially (exact halvings on every axis):
//! - GDP: 24 heads -> 12 per rank (q/k/v/gate/out all head-parallel)
//! - DSA: 16 Q heads -> 8 per rank; the single KV head is replicated on both ranks
//!   (K/V projections replicated; Q projection + wo sharded)
//! - Dense FFN: w1 rows 12288 -> 6144, w2 cols 12288 -> 6144
//! - MoE: experts inner dim 4096 -> 2048; gate/down_proj replicated; shared expert 4096 -> 2048
//! - Embedding, lm_head, wide residual, norms, indexer, MTP draft head: replicated (head-only MTP run)

use super::super::config::*;
use anyhow::{bail, ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpGeom {
    pub rank: usize,
    pub world: usize,
}

impl TpGeom {
    pub const fn solo() -> Self {
        Self { rank: 0, world: 1 }
    }

    pub fn new(rank: usize, world: usize) -> Result<Self> {
        ensure!(rank < world, "bad rank {rank}/{world}");
        ensure!(world == 1 || world == 2, "mistral5 TP currently supports TP1/TP2 only (got world {world})");
        Ok(Self { rank, world })
    }

    pub fn is_tp(&self) -> bool {
        self.world > 1
    }

    // ---- GDP ----
    pub fn gdp_h(&self) -> usize {
        GDP_HEADS / self.world
    }
    pub fn gdp_h0(&self) -> usize {
        self.rank * self.gdp_h()
    }
    pub fn gdp_q(&self) -> usize {
        self.gdp_h() * GDP_QK_HEAD_DIM
    }
    pub fn gdp_k(&self) -> usize {
        self.gdp_h() * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM
    }
    pub fn gdp_v(&self) -> usize {
        self.gdp_h() * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM
    }
    pub fn gdp_c(&self) -> usize {
        self.gdp_q() + self.gdp_k() + self.gdp_v()
    }
    pub fn gdp_gate(&self) -> usize {
        self.gdp_h() * GDP_V_HEAD_DIM
    }
    pub fn gdp_total_rows(&self) -> usize {
        self.gdp_c() + self.gdp_gate()
    }
    pub fn gdp_out(&self) -> usize {
        self.gdp_h() * GDP_V_HEAD_DIM
    }
    pub fn gdp_decay_rows(&self) -> usize {
        self.gdp_h() * (1 + GDP_HOUSEHOLDER)
    }
    pub fn gdp_state_floats(&self) -> usize {
        self.gdp_h() * GDP_V_HEAD_DIM * GDP_QK_HEAD_DIM
    }
    pub fn gdp_conv_elems(&self) -> usize {
        3 * self.gdp_c()
    }

    // ---- DSA ----
    pub fn dsa_q_heads(&self) -> usize {
        DSA_HEADS / self.world
    }
    pub fn dsa_q0(&self) -> usize {
        self.rank * self.dsa_q_heads()
    }
    pub fn dsa_qdim(&self) -> usize {
        self.dsa_q_heads() * DSA_HEAD_DIM
    }
    pub fn dsa_qkv_rows(&self) -> usize {
        self.dsa_qdim() + 2 * DSA_KV_DIM
    }

    // ---- FFN / MoE ----
    pub fn dense_inter(&self) -> usize {
        DENSE_FFN_INTER / self.world
    }
    pub fn dense_i0(&self) -> usize {
        self.rank * self.dense_inter()
    }
    pub fn shared_inter(&self) -> usize {
        SHARED_INTER / self.world
    }
    pub fn shared_i0(&self) -> usize {
        self.rank * self.shared_inter()
    }
    pub fn expert_inter(&self) -> usize {
        EXPERT_INTER / self.world
    }
    pub fn expert_inter0(&self) -> usize {
        self.rank * self.expert_inter()
    }

    pub fn describe(&self) -> String {
        if self.world == 1 {
            "TP=1".to_string()
        } else {
            format!("TP={} rank {} (GDP {} heads, DSA {} Q heads, expert inter {})",
                self.world, self.rank, self.gdp_h(), self.dsa_q_heads(), self.expert_inter())
        }
    }
}

/// Validate that the fixed Mistral 5 dimensions divide cleanly for `world`.
pub fn ensure_supported(world: usize) -> Result<()> {
    match world {
        1 => Ok(()),
        2 => {
            ensure!(GDP_HEADS % world == 0, "GDP heads {GDP_HEADS} not divisible by {world}");
            ensure!(DSA_HEADS % world == 0, "DSA heads {DSA_HEADS} not divisible by {world}");
            ensure!(DENSE_FFN_INTER % world == 0, "dense inter {DENSE_FFN_INTER} not divisible by {world}");
            ensure!(SHARED_INTER % world == 0, "shared inter {SHARED_INTER} not divisible by {world}");
            ensure!(EXPERT_INTER % world == 0, "expert inter {EXPERT_INTER} not divisible by {world}");
            Ok(())
        }
        w => bail!("mistral5 TP: unsupported world {w} (TP1/TP2 only)"),
    }
}
