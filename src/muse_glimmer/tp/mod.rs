//! `muse_glimmer::tp` — Velo-Fabric `TP = 1, 2, 3, 4, 6, 8` tensor parallelism +
//! content-addressed shard shipping + lockstep `Op` execution.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use anyhow::Result;
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;
use std::sync::Arc;
use xport::Xport;

fn default_one_f32() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Debug)]
pub enum Op {
    Forward {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        need_logits: bool,
        #[serde(default)]
        vis_splice: Option<(Vec<u16>, Vec<i32>)>,
        #[serde(default = "default_true")]
        record_taps: bool,
    },
    ForwardBatched {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
        ids: Vec<u32>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        #[serde(default)]
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        seeds: Vec<u64>,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_mask: Option<(Vec<u32>, usize, Vec<i32>)>,
        #[serde(default)]
        ban_pairs: Vec<(i32, u32)>,
    },
    VerifyAndCommit {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        #[serde(default)]
        q_cands: Option<Vec<Vec<(u32, f32)>>>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_mask: Option<(Vec<u32>, usize, Vec<i32>)>,
        #[serde(default)]
        ban_pairs: Vec<(i32, u32)>,
    },
    VerifyBatchedPackedAndCommit {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
        ids: Vec<u32>,
        r_per_lane: usize,
        q_cands: Vec<Option<Vec<Vec<(u32, f32)>>>>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        seeds: Vec<u64>,
        pos0s: Vec<usize>,
        rem_news: Vec<usize>,
        pen: Option<crate::sampler::SparsePenalties>,
        schema_mask: Option<(Vec<u32>, usize, Vec<i32>)>,
        ban_pairs: Vec<(i32, u32)>,
    },
    Df2CommitCtx {
        lane: usize,
        rows: usize,
        p0: usize,
    },
    Df2CommitCtxBatched {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
    },
    Df2CommitCtxSlices {
        slices: Vec<(usize, usize, usize, usize)>,
    },
    Df2Draft {
        lane: usize,
        anchor: u32,
        p0: usize,
        cap: usize,
        temperature: f32,
        #[serde(default = "default_one_f32")]
        top_p: f32,
        seed: u64,
        #[serde(default)]
        schema_row0: Option<Vec<u32>>,
    },
    Df2DraftBatched {
        lanes: Vec<usize>,
        anchors: Vec<u32>,
        p0s: Vec<usize>,
        blk_len: usize,
        cap: usize,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        seeds: Vec<u64>,
        #[serde(default)]
        schema_rows: Option<(Vec<u32>, usize)>,
    },
    Df2Reset {
        lane: usize,
    },
    CopyPfVerifyAndCommit {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
    },
    ApplyPenalties(crate::sampler::SparsePenalties),
    BanTokens(Vec<(i32, u32)>),
    ApplySchemaMask {
        rows: usize,
        words: Vec<u32>,
        nw: usize,
        flags: Vec<i32>,
    },
    CollectLogprob {
        row: usize,
        chosen: u32,
        top_n: usize,
    },
    Sample {
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        prev_check: Vec<u32>,
    },
    SnapSave {
        lane: usize,
        slot: usize,
        pos: usize,
        #[serde(default)]
        row_start: usize,
        #[serde(default)]
        parent_slot: Option<usize>,
    },
    SnapRestore {
        lane: usize,
        slot: usize,
        pos: usize,
        #[serde(default)]
        parts: Vec<(usize, usize, usize)>,
    },
    SnapEvict {
        slots: Vec<usize>,
    },
    LogitsFromLastHidden {
        lane: usize,
    },
    GatherFullLogits {
        m: usize,
    },
    VmmBootAgree {
        digest: u64,
    },
    VmmPrepare {
        lane: usize,
        keep_rows: usize,
        want_rows: usize,
        evict: Vec<usize>,
    },
    VmmFork {
        src: usize,
        dst: usize,
        reuse: usize,
        want_rows: usize,
        evict: Vec<usize>,
        copy_df2: bool,
    },
    Shutdown,
}

pub struct TpRank {
    pub x: Xport,
    pub nodes: Option<Vec<TcpStream>>,
}

impl TpRank {
    pub fn new(_dev: &Arc<CudaDevice>, x: Xport, nodes: Option<Vec<TcpStream>>) -> Result<Self> {
        Ok(Self { x, nodes })
    }

    pub fn broadcast(&mut self, op: &Op) -> Result<()> {
        if let Some(streams) = self.nodes.as_mut() {
            for s in streams.iter_mut() {
                crate::cluster::send_json(s, op)?;
            }
        }
        Ok(())
    }
}
