//! `hy4::tp::shard` — Single-source-of-truth TP + EP + 128-aligned Vocab shard geometry for
//! `HYV4Flash` across `TP = 1, 2, 3, 4, 6, 8`.
//!
//! - Uneven attention head partitioning (`head_range`) cleanly supports `TP=3` (`32 -> [10, 11, 11]`,
//!   `64 -> [21, 21, 22]`), while keeping every `nh_local * 256` projection `256`-aligned!
//! - `LatentMoE` uses column/row TP slicing (`1536 / W`, `>= 256`) for `W in {1,2,3,4,6}` and EP
//!   slicing (`512 / 8 = 64` experts/rank) for `W = 8` — both emitting partial `[M, 1536]` -> linear
//!   `routed_expert_up_proj [3072, 1536]` + `shared_down` -> SINGLE AllReduce([M, 3072])!

use crate::hy4::config::Hy4Config;
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeParallelMode {
    TpSlice { i0: usize, i1: usize },
    EpRange { e0: usize, e1: usize },
}

#[derive(Clone, Debug)]
pub struct Hy4Shard {
    pub world: usize,
    pub rank: usize,
    /// Sparse-layer MLA head range `[sparse_h0, sparse_h1)` out of `sparse_num_heads` (`32`), plus `DFly2`.
    pub sparse_h0: usize,
    pub sparse_h1: usize,
    /// SWA-layer MLA head range `[swa_h0, swa_h1)` out of `swa_num_heads` (`64`).
    pub swa_h0: usize,
    pub swa_h1: usize,
    /// Dense MLP L0 intermediate range `[dense_i0, dense_i1)` out of `intermediate_size` (`13824`, 128-aligned).
    pub dense_i0: usize,
    pub dense_i1: usize,
    /// Shared-expert intermediate range `[shared_i0, shared_i1)` out of `moe_intermediate_size` (`1536`, 128-aligned).
    pub shared_i0: usize,
    pub shared_i1: usize,
    /// Routed LatentMoE sharding mode (`TpSlice` for W <= 6, `EpRange` for W = 8).
    pub moe: MoeParallelMode,
    /// 128-block-aligned vocabulary slice `[v0, v1)` out of `vocab_size` (`120832`).
    pub v0: usize,
    pub v1: usize,
}

#[inline]
pub fn head_range(total_heads: usize, world: usize, rank: usize) -> (usize, usize) {
    ((total_heads * rank) / world, (total_heads * (rank + 1)) / world)
}

#[inline]
pub fn aligned128_band(total: usize, world: usize, rank: usize) -> (usize, usize) {
    let blocks = total / 128;
    let b0 = (blocks * rank) / world;
    let b1 = (blocks * (rank + 1)) / world;
    (b0 * 128, b1 * 128)
}

impl Hy4Shard {
    pub fn new(cfg: &Hy4Config, world: usize, rank: usize) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4 | 6 | 8),
            "HYV4Flash supports TP world sizes 1, 2, 3, 4, 6, 8 (got {world})"
        );
        ensure!(rank < world, "rank {rank} >= world {world}");
        ensure!(cfg.vocab_size % 128 == 0, "vocab_size {} must be 128-aligned", cfg.vocab_size);
        ensure!(cfg.intermediate_size % 128 == 0, "dense inter {} not 128-aligned", cfg.intermediate_size);
        ensure!(cfg.moe_intermediate_size % 128 == 0, "moe inter {} not 128-aligned", cfg.moe_intermediate_size);

        let (sparse_h0, sparse_h1) = head_range(cfg.sparse_num_heads, world, rank);
        let (swa_h0, swa_h1) = head_range(cfg.swa_num_heads, world, rank);
        let (dense_i0, dense_i1) = aligned128_band(cfg.intermediate_size, world, rank);
        let (shared_i0, shared_i1) = aligned128_band(cfg.moe_intermediate_size, world, rank);
        let (v0, v1) = aligned128_band(cfg.vocab_size, world, rank);

        ensure!(sparse_h1 > sparse_h0 && swa_h1 > swa_h0);
        ensure!((dense_i1 - dense_i0) % 128 == 0 && (dense_i1 - dense_i0) >= 128);
        ensure!((shared_i1 - shared_i0) % 128 == 0 && (shared_i1 - shared_i0) >= 128);

        let moe = if world == 8 {
            ensure!(cfg.n_routed_experts % 8 == 0, "n_routed_experts {} not divisible by 8", cfg.n_routed_experts);
            let per = cfg.n_routed_experts / 8;
            MoeParallelMode::EpRange { e0: rank * per, e1: (rank + 1) * per }
        } else {
            ensure!(
                cfg.moe_intermediate_size % world == 0 && (cfg.moe_intermediate_size / world) % 128 == 0,
                "moe_intermediate_size {} / {world} not 128-aligned",
                cfg.moe_intermediate_size
            );
            let per = cfg.moe_intermediate_size / world;
            MoeParallelMode::TpSlice { i0: rank * per, i1: (rank + 1) * per }
        };

        Ok(Self {
            world,
            rank,
            sparse_h0,
            sparse_h1,
            swa_h0,
            swa_h1,
            dense_i0,
            dense_i1,
            shared_i0,
            shared_i1,
            moe,
            v0,
            v1,
        })
    }

    #[inline]
    pub fn layer_heads(&self, is_sparse: bool) -> (usize, usize) {
        if is_sparse {
            (self.sparse_h0, self.sparse_h1)
        } else {
            (self.swa_h0, self.swa_h1)
        }
    }

    #[inline]
    pub fn sparse_n_heads(&self) -> usize {
        self.sparse_h1 - self.sparse_h0
    }

    #[inline]
    pub fn swa_n_heads(&self) -> usize {
        self.swa_h1 - self.swa_h0
    }

    #[inline]
    pub fn dense_inter_local(&self) -> usize {
        self.dense_i1 - self.dense_i0
    }

    #[inline]
    pub fn shared_inter_local(&self) -> usize {
        self.shared_i1 - self.shared_i0
    }

    #[inline]
    pub fn vocab_local(&self) -> usize {
        self.v1 - self.v0
    }

    #[inline]
    pub fn moe_e_range(&self, n_routed: usize) -> (usize, usize) {
        match self.moe {
            MoeParallelMode::EpRange { e0, e1 } => (e0, e1),
            MoeParallelMode::TpSlice { .. } => (0, n_routed),
        }
    }

    #[inline]
    pub fn moe_inter_local(&self, full_inter: usize) -> usize {
        match self.moe {
            MoeParallelMode::TpSlice { i0, i1 } => i1 - i0,
            MoeParallelMode::EpRange { .. } => full_inter,
        }
    }

    /// Deterministic geometry words mixed into the stage-cache fingerprint.
    pub fn fingerprint_words(&self) -> Vec<u64> {
        let (moe_kind, m0, m1) = match self.moe {
            MoeParallelMode::TpSlice { i0, i1 } => (0u64, i0 as u64, i1 as u64),
            MoeParallelMode::EpRange { e0, e1 } => (1u64, e0 as u64, e1 as u64),
        };
        vec![
            self.world as u64,
            self.rank as u64,
            self.sparse_h0 as u64,
            self.sparse_h1 as u64,
            self.swa_h0 as u64,
            self.swa_h1 as u64,
            self.dense_i0 as u64,
            self.dense_i1 as u64,
            self.shared_i0 as u64,
            self.shared_i1 as u64,
            moe_kind,
            m0,
            m1,
            self.v0 as u64,
            self.v1 as u64,
        ]
    }
}
