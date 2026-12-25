//! `glm53::tp::shard` — Single-source-of-truth TP + EP + 128-aligned Vocab shard geometry
//! shared across `gpu::weights`, `gpu::stage`, `tp::ship`, and `model`.

use crate::glm53::config::Glm53Config;
use anyhow::{ensure, Result};

#[derive(Clone, Debug)]
pub struct Glm53Shard {
    pub world: usize,
    pub rank: usize,
    /// MLA attention head range `[h0, h1)` out of `num_attention_heads = 64`.
    pub h0: usize,
    pub h1: usize,
    /// KDA linear attention head range `[kda_h0, kda_h1)` out of `linear_num_heads = 64`.
    pub kda_h0: usize,
    pub kda_h1: usize,
    /// Dense MLP intermediate column slice `[dense_i0, dense_i1)` out of `intermediate_size = 12288`.
    pub dense_i0: usize,
    pub dense_i1: usize,
    /// Shared-expert intermediate column slice `[shared_i0, shared_i1)` out of `moe_intermediate_size = 2048`.
    pub shared_i0: usize,
    pub shared_i1: usize,
    /// 128-block-aligned vocabulary slice `[v0, v1)` out of `vocab_size = 154880`.
    pub v0: usize,
    pub v1: usize,
    /// Contiguous EP routed expert range `[e0, e1)` out of `n_routed_experts` (`256` or `288`).
    pub e0: usize,
    pub e1: usize,
}

impl Glm53Shard {
    pub fn new(cfg: &Glm53Config, world: usize, rank: usize) -> Result<Self> {
        ensure!(matches!(world, 1 | 2 | 4 | 8), "GLM-5.3 supports TP world sizes 1, 2, 4, 8 (got {world})");
        ensure!(rank < world, "rank {rank} >= world {world}");
        ensure!(cfg.num_attention_heads % world == 0, "MLA heads {} not divisible by {world}", cfg.num_attention_heads);
        ensure!(cfg.linear_num_heads % world == 0, "KDA heads {} not divisible by {world}", cfg.linear_num_heads);
        ensure!(
            (cfg.intermediate_size / world) % 128 == 0,
            "dense intermediate {} / {world} not 128-aligned",
            cfg.intermediate_size
        );
        ensure!(
            (cfg.moe_intermediate_size / world) % 128 == 0,
            "shared expert intermediate {} / {world} not 128-aligned",
            cfg.moe_intermediate_size
        );

        let nh = cfg.num_attention_heads / world;
        let nkda = cfg.linear_num_heads / world;
        let ndense = cfg.intermediate_size / world;
        let nshared = cfg.moe_intermediate_size / world;
        let (v0, v1) = cfg.vocab_band(world, rank);
        let (e0, e1) = cfg.expert_range(world, rank);

        Ok(Self {
            world,
            rank,
            h0: rank * nh,
            h1: (rank + 1) * nh,
            kda_h0: rank * nkda,
            kda_h1: (rank + 1) * nkda,
            dense_i0: rank * ndense,
            dense_i1: (rank + 1) * ndense,
            shared_i0: rank * nshared,
            shared_i1: (rank + 1) * nshared,
            v0,
            v1,
            e0,
            e1,
        })
    }

    #[inline]
    pub fn n_heads_local(&self) -> usize {
        self.h1 - self.h0
    }

    #[inline]
    pub fn n_kda_heads_local(&self) -> usize {
        self.kda_h1 - self.kda_h0
    }

    #[inline]
    pub fn kda_channels_local(&self) -> usize {
        self.n_kda_heads_local() * 128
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
    pub fn n_experts_local(&self) -> usize {
        self.e1 - self.e0
    }

    pub fn fingerprint_words(&self) -> [u64; 12] {
        [
            self.world as u64,
            self.rank as u64,
            self.h0 as u64,
            self.h1 as u64,
            self.kda_h0 as u64,
            self.kda_h1 as u64,
            self.dense_i0 as u64,
            self.dense_i1 as u64,
            self.shared_i0 as u64,
            self.shared_i1 as u64,
            self.v0 as u64,
            self.e0 as u64,
        ]
    }
}
