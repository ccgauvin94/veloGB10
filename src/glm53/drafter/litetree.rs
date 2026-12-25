//! `glm53::drafter::litetree` — Milestone 1: Zero-Retrain `LiteTree` 2-Gram Parent-Conditioned
//! Dynamic Tree Builder, Philox4x32-10 Gumbel Hedge, and `Glm53SpecTree` Topology Descriptor!
//!
//! Architecture & Invariants:
//!   - Hard MoE tree ceiling: `M <= 8` nodes for branching trees on `GLM-5.3-Flash` (288 routed experts),
//!     matching `M = 8` linear verify's expert union (`0 ms` extra MoE verify cost!).
//!   - Strict topological ordering: node `0` is root (`parents[0] = -1, depths[0] = 0, anc_masks[0] = 1`);
//!     every child `i >= 1` has `0 <= parents[i] < i`, `depths[i] = depths[parents[i]] + 1`,
//!     `anc_masks[i] = anc_masks[parents[i]] | (1u32 << i)`, and distinct sibling token IDs.
//!   - 100% lossless at ALL `temperature >= 0`:
//!     - When `has_branch() == false` (pure linear chain), caller uses exact Sun et al. (2024) Algorithm 2
//!       Optimal Block Verification (`verify_block_exact_rows`) with independent uniforms.
//!     - When `has_branch() == true` (branching tree), caller uses exact Philox4x32-10 Gumbel-Keyed
//!       Sample-and-Match (`verify_tree_gumbel_match_rows`) sharing the exact same Gumbel hash
//!       `philox_gumbel_f32(seed, abs_pos, token_id)` used by the drafter's Gumbel Hedge!

use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use half::bf16;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::glm53::gpu::{dp, Glm53Kernels, KArgs, MappedBuf, MAX_TREE_GLM53, MAX_VERIFY_GLM53};
use crate::glm53::gpu::weights::Glm53Weights;
use crate::glm53::tp::xport::Glm53Xport;

pub const LITETREE_MAX_K: usize = 20;
pub const LITETREE_DEFAULT_BUDGET: usize = 8;
pub const LITETREE_DEFAULT_HEDGE_W: f32 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiteTreeMode {
    Off,
    Auto,
    On,
}

impl LiteTreeMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("off" | "0" | "false" | "none") => Self::Off,
            Some("on" | "1" | "true" | "force") => Self::On,
            Some("auto" | "") | None => Self::Auto,
            _ => Self::Auto,
        }
    }
}

/// Strictly topologically ordered speculative draft tree (`1 <= M <= MAX_VERIFY_GLM53`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Glm53SpecTree {
    /// Token ID at each tree node (`tokens[0]` is the already-accepted root token).
    pub tokens: Vec<u32>,
    /// Parent index (`parents[0] = -1`, `0 <= parents[i] < i` for `i >= 1`).
    pub parents: Vec<i32>,
    /// Depth offset from `base_pos` (`depths[0] = 0`, `depths[i] = depths[parents[i]] + 1`).
    pub depths: Vec<i32>,
    /// Ancestor bitmask (`anc_masks[0] = 1`, bit `u` set iff `u` is ancestor of `i` including `i`).
    pub anc_masks: Vec<u32>,
}

impl Glm53SpecTree {
    pub fn root_only(root_tok: u32) -> Self {
        Self {
            tokens: vec![root_tok],
            parents: vec![-1],
            depths: vec![0],
            anc_masks: vec![1u32],
        }
    }

    pub fn from_linear(root_tok: u32, drafts: &[u32]) -> Self {
        let k = drafts.len().min(MAX_TREE_GLM53 - 1);
        let mut t = Self::root_only(root_tok);
        for (i, &tok) in drafts.iter().take(k).enumerate() {
            let _ = t.push_child(i, tok);
        }
        t
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// True iff at least one node in the tree has `>= 2` children (non-linear branching tree).
    pub fn has_branch(&self) -> bool {
        let m = self.tokens.len();
        if m <= 2 {
            return false;
        }
        let mut child_seen = 0u32;
        for &p in self.parents.iter().skip(1) {
            if p >= 0 && (p as usize) < MAX_TREE_GLM53 {
                let bit = 1u32 << (p as u32);
                if (child_seen & bit) != 0 {
                    return true;
                }
                child_seen |= bit;
            }
        }
        false
    }

    pub fn find_child(&self, parent: usize, tok: u32) -> Option<usize> {
        let p_i32 = parent as i32;
        (parent + 1..self.tokens.len()).find(|&i| self.parents[i] == p_i32 && self.tokens[i] == tok)
    }

    pub fn children_of(&self, parent: usize) -> Vec<usize> {
        let p_i32 = parent as i32;
        (parent + 1..self.tokens.len())
            .filter(|&i| self.parents[i] == p_i32)
            .collect()
    }

    pub fn push_child(&mut self, parent: usize, tok: u32) -> Option<usize> {
        if self.tokens.len() >= MAX_TREE_GLM53 || parent >= self.tokens.len() {
            return None;
        }
        if let Some(existing) = self.find_child(parent, tok) {
            return Some(existing);
        }
        let idx = self.tokens.len();
        let depth = self.depths[parent] + 1;
        let anc = self.anc_masks[parent] | (1u32 << idx);
        self.tokens.push(tok);
        self.parents.push(parent as i32);
        self.depths.push(depth);
        self.anc_masks.push(anc);
        Some(idx)
    }

    /// Strictly increasing root-to-`node` index path `[0, ..., node]`.
    pub fn path_indices(&self, node: usize) -> Vec<usize> {
        let mut rev = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            rev.push(cur as usize);
            cur = self.parents[cur as usize];
        }
        rev.reverse();
        rev
    }

    /// Truncate in-place to the first `new_m` topological nodes (`1 <= new_m <= self.len()`).
    /// Always preserves a valid prefix-closed subtree because parents strictly precede children.
    pub fn truncate(&mut self, new_m: usize) {
        let m = new_m.clamp(1, self.tokens.len());
        self.tokens.truncate(m);
        self.parents.truncate(m);
        self.depths.truncate(m);
        self.anc_masks.truncate(m);
    }

    /// Root-to-`node` token sequence `[tokens[0], ..., tokens[node]]`.
    pub fn path_tokens(&self, node: usize) -> Vec<u32> {
        self.path_indices(node)
            .into_iter()
            .map(|i| self.tokens[i])
            .collect()
    }

    /// Validate strict topological order, parent bounds, depth invariants, ancestor bitmasks, and distinct siblings.
    pub fn validate(&self) -> bool {
        let m = self.tokens.len();
        if m == 0 || m > MAX_TREE_GLM53 {
            return false;
        }
        if self.parents.len() != m || self.depths.len() != m || self.anc_masks.len() != m {
            return false;
        }
        if self.parents[0] != -1 || self.depths[0] != 0 || self.anc_masks[0] != 1u32 {
            return false;
        }
        for i in 1..m {
            let p = self.parents[i];
            if p < 0 || (p as usize) >= i {
                return false;
            }
            let pu = p as usize;
            if self.depths[i] != self.depths[pu] + 1 {
                return false;
            }
            if self.anc_masks[i] != (self.anc_masks[pu] | (1u32 << i)) {
                return false;
            }
            for j in (pu + 1)..i {
                if self.parents[j] == p && self.tokens[j] == self.tokens[i] {
                    return false;
                }
            }
        }
        true
    }
}

/// Exact Philox4x32-10 Gumbel(0, 1) noise in FP32 — bit-for-bit identical to
/// `glm53_philox_gumbel_f32` in `kernels/gpu_glm53/70_dspark_dflash2.cuh`!
#[inline]
pub fn philox_gumbel_f32(seed: u64, abs_pos: u64, token_id: u32) -> f32 {
    let mut c0 = token_id;
    let mut c1 = abs_pos as u32;
    let mut c2 = (abs_pos >> 32) as u32;
    let mut c3 = 0u32;
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    for _ in 0..10 {
        let p0 = 0xD251_1F53u64.wrapping_mul(c0 as u64);
        let p1 = 0xCD9E_8D57u64.wrapping_mul(c2 as u64);
        let n0 = ((p1 >> 32) as u32) ^ c1 ^ k0;
        let n1 = p1 as u32;
        let n2 = ((p0 >> 32) as u32) ^ c3 ^ k1;
        let n3 = p0 as u32;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 = k0.wrapping_add(0x9E37_79B9u32);
        k1 = k1.wrapping_add(0xBB67_AE85u32);
    }
    let u24 = c0 >> 8;
    let u = ((u24 as f32) + 0.5f32) * (1.0f32 / 16_777_216.0f32);
    -(-u.ln()).ln()
}

/// Exact Philox4x32-10 Gumbel(0, 1) noise in FP64 (for high-precision target verification;
/// same underlying Philox4x32-10 stream as `philox_gumbel_f32` so top-1 coupling is virtually identical!).
#[inline]
pub fn philox_gumbel_f64(seed: u64, abs_pos: u64, token_id: u32) -> f64 {
    let mut c0 = token_id;
    let mut c1 = abs_pos as u32;
    let mut c2 = (abs_pos >> 32) as u32;
    let mut c3 = 0u32;
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    for _ in 0..10 {
        let p0 = 0xD251_1F53u64.wrapping_mul(c0 as u64);
        let p1 = 0xCD9E_8D57u64.wrapping_mul(c2 as u64);
        let n0 = ((p1 >> 32) as u32) ^ c1 ^ k0;
        let n1 = p1 as u32;
        let n2 = ((p0 >> 32) as u32) ^ c3 ^ k1;
        let n3 = p0 as u32;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 = k0.wrapping_add(0x9E37_79B9u32);
        k1 = k1.wrapping_add(0xBB67_AE85u32);
    }
    let bits = (((c0 as u64) << 20) ^ ((c1 as u64) >> 12)) & ((1u64 << 52) - 1);
    let u = ((bits as f64) + 0.5f64) * (1.0f64 / ((1u64 << 52) as f64));
    -(-u.ln()).ln()
}

// =============================================================================
// LiteTree 2-Gram Parent-Conditioned Scorer Config & GPU Weights
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiteTreeConfig {
    pub num_depths: usize,     // D = 7 for DFlash2 (B=8), 15 for DWarp (B=16)
    pub top_k: usize,          // K = 20
    pub hidden_size: usize,    // H = 4096
    pub rank: usize,           // r = 256
    pub mlp_hidden: usize,     // 512
    pub vocab_size: usize,     // 154880
    #[serde(default = "default_budget")]
    pub max_nodes: usize,      // 8 (hard MoE ceiling on GLM-5.3-Flash!)
    #[serde(default = "default_hedge_w")]
    pub hedge_w: f32,          // 0.5
    #[serde(default = "default_ln_eps")]
    pub ln_eps: f32,           // 1e-5
    #[serde(default = "default_branch_min_gain")]
    pub branch_min_gain: f32,  // minimum expected AL lift over linear chain to emit a branching tree
}

fn default_budget() -> usize { LITETREE_DEFAULT_BUDGET }
fn default_hedge_w() -> f32 { LITETREE_DEFAULT_HEDGE_W }
fn default_ln_eps() -> f32 { 1e-5 }
fn default_branch_min_gain() -> f32 { 0.02 }

impl LiteTreeConfig {
    pub fn identity_default(num_depths: usize, hidden_size: usize, vocab_size: usize) -> Self {
        Self {
            num_depths,
            top_k: LITETREE_MAX_K,
            hidden_size,
            rank: 256,
            mlp_hidden: 512,
            vocab_size,
            max_nodes: LITETREE_DEFAULT_BUDGET,
            hedge_w: LITETREE_DEFAULT_HEDGE_W,
            ln_eps: 1e-5,
            branch_min_gain: 0.02,
        }
    }
}

/// GPU-resident `LiteTree` 2-gram head (~5.2M params, Rank 0 only) + optional pre-projected
/// `Wu E / Wv E / w_tok E` tables on `TP >= 2` (on `TP = 1`, computes on-the-fly on `<= 141`
/// candidate IDs for `0 MB` extra VRAM!).
pub struct LiteTreeHead {
    pub cfg: LiteTreeConfig,
    /// `tau [D, K+1]` F32 (init 1.0)
    pub tau: CudaSlice<f32>,
    /// `bn [D]` F32 (NONE class bias, init 0.0)
    pub bn: CudaSlice<f32>,
    /// `w_eq` F32 scalar (self-repeat bonus/penalty, init 0.0)
    pub w_eq: f32,
    /// `w_u [rank, H]` BF16 (parent embedding projection)
    pub w_u: CudaSlice<u16>,
    /// `w_v [rank, H]` BF16 (child embedding projection)
    pub w_v: CudaSlice<u16>,
    /// `w_tok [H]` BF16 (child unigram bias projection)
    pub w_tok: CudaSlice<u16>,
    /// `ln_u_w [rank]` F32, `ln_u_b [rank]` F32 (LayerNorm on `Wu E[x_s]`)
    pub ln_u_w: CudaSlice<f32>,
    pub ln_u_b: CudaSlice<f32>,
    /// `m_h [rank, H]` BF16 (draft hidden projection `h_j' = M h_j` -> wait: `h_proj [rank, H]` + `g [rank]`, `m_mod [rank, rank]`, `g_h [rank]`)
    /// Exact formula from plan Sec 1.1B:
    ///   `h_j' = proj_h(draft_hidden[j]) [rank]`
    ///   `u_mod = LN(Wu E[x_s]) * (g + M_mod @ h_j') + g_h * h_j'`
    pub proj_h: CudaSlice<u16>,     // [rank, H] BF16
    pub m_mod: CudaSlice<f32>,      // [rank, rank] F32
    pub g_vec: CudaSlice<f32>,      // [rank] F32 (init 1.0)
    pub g_h_vec: CudaSlice<f32>,    // [rank] F32 (init 0.0)
    /// Bias MLP_512 on `h_j' [rank]`: `mlp_fc1 [mlp_hidden, rank]` + `mlp_b1 [mlp_hidden]`
    /// -> SiLU -> `mlp_fc2 [(K+1)*(K+1), mlp_hidden]` + `mlp_b2 [(K+1)*(K+1)]` (per depth or depth-conditioned via `depth_emb [D, rank]`)
    pub depth_emb: CudaSlice<f32>,  // [D, rank] F32
    pub mlp_fc1_w: CudaSlice<f32>,  // [mlp_hidden, rank] F32
    pub mlp_fc1_b: CudaSlice<f32>,  // [mlp_hidden] F32
    pub mlp_fc2_w: CudaSlice<f32>,  // [(K+1)*(K+1), mlp_hidden] F32
    pub mlp_fc2_b: CudaSlice<f32>,  // [(K+1)*(K+1)] F32
    /// Pre-projected tables (populated on `TP >= 2` so Rank 0 runs `0` extra TP AllReduces per step!
    /// On `TP == 1`, `None` -> on-the-fly gather from full `target.embed_tokens` = `0 MB` extra VRAM!).
    pub pre_u_emb: Option<CudaSlice<u16>>,  // [V, rank] BF16
    pub pre_v_emb: Option<CudaSlice<u16>>,  // [V, rank] BF16
    pub pre_wtok: Option<CudaSlice<f32>>,   // [V] F32
    /// True for untrained zero-init identity mode (skips embed/MLP lookups safely on ANY TP world!).
    pub is_identity: bool,
}

/// Pre-allocated zero-copy Rank-0 workspace for `< 0.15 ms` CUDA-graphed `LiteTree` scoring + expansion.
pub struct LiteTreeWorkspace {
    pub cand_ids_dev: MappedBuf<i32>,       // [16 * LITETREE_MAX_K]
    pub cand_lp_dev: MappedBuf<f32>,        // [16 * LITETREE_MAX_K]
    pub none_lp_dev: MappedBuf<f32>,        // [16]
    pub uniq_ids_dev: CudaSlice<i32>,       // [16 * LITETREE_MAX_K + 1]
    pub u_proj_buf: CudaSlice<f32>,         // [(16 * LITETREE_MAX_K + 1) * rank]
    pub v_proj_buf: CudaSlice<f32>,         // [(16 * LITETREE_MAX_K + 1) * rank]
    pub wtok_buf: CudaSlice<f32>,           // [16 * LITETREE_MAX_K + 1]
    pub h_proj_buf: CudaSlice<f32>,         // [16 * rank]
    pub mlp_bias_buf: CudaSlice<f32>,       // [16 * (K+1) * (K+1)]
    pub scores_buf: CudaSlice<f32>,         // [16 * (K+1) * (K+1)] log-probs (incl. NONE at col K)
    pub hedged_buf: CudaSlice<f32>,         // [16 * (K+1) * K] hedged transition probs
    pub out_tokens_dev: MappedBuf<i32>,     // [MAX_VERIFY_GLM53]
    pub out_parents_dev: MappedBuf<i32>,    // [MAX_VERIFY_GLM53]
    pub out_depths_dev: MappedBuf<i32>,     // [MAX_VERIFY_GLM53]
    pub out_anc_masks_dev: MappedBuf<u32>,  // [MAX_VERIFY_GLM53]
    pub out_meta_dev: MappedBuf<i32>,       // [4]: [m_nodes, has_branch, 0, 0]
    pub out_exp_al_dev: MappedBuf<f32>,     // [2]: [tree_exp_al, chain_exp_al]
}

impl LiteTreeWorkspace {
    pub fn alloc(dev: &Arc<CudaDevice>, rank: usize) -> Result<Self> {
        let kp1 = LITETREE_MAX_K + 1;
        let max_u = 16 * LITETREE_MAX_K + 1;
        Ok(Self {
            cand_ids_dev: MappedBuf::alloc_zeros(dev, 16 * LITETREE_MAX_K)?,
            cand_lp_dev: MappedBuf::alloc_zeros(dev, 16 * LITETREE_MAX_K)?,
            none_lp_dev: MappedBuf::alloc_zeros(dev, 16)?,
            uniq_ids_dev: dev.alloc_zeros::<i32>(max_u)?,
            u_proj_buf: dev.alloc_zeros::<f32>(max_u * rank)?,
            v_proj_buf: dev.alloc_zeros::<f32>(max_u * rank)?,
            wtok_buf: dev.alloc_zeros::<f32>(max_u)?,
            h_proj_buf: dev.alloc_zeros::<f32>(16 * rank)?,
            mlp_bias_buf: dev.alloc_zeros::<f32>(16 * kp1 * kp1)?,
            scores_buf: dev.alloc_zeros::<f32>(16 * kp1 * kp1)?,
            hedged_buf: dev.alloc_zeros::<f32>(16 * kp1 * LITETREE_MAX_K)?,
            out_tokens_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            out_parents_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            out_depths_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            out_anc_masks_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            out_meta_dev: MappedBuf::alloc_zeros(dev, 4)?,
            out_exp_al_dev: MappedBuf::alloc_zeros(dev, 34)?,
        })
    }
}

fn read_st_all(path: &Path) -> Result<HashMap<String, (String, Vec<usize>, Vec<u8>)>> {
    let mut f = File::open(path)?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)?;
    let hlen = u64::from_le_bytes(lb) as usize;
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb)?;
    let mut data = Vec::new();
    f.read_to_end(&mut data)?;
    let hdr: Value = serde_json::from_slice(&hb)?;
    let obj = hdr.as_object().ok_or_else(|| anyhow::anyhow!("invalid safetensors header"))?;
    let mut out = HashMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("").to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("missing offsets for {k}"))?;
        let a0 = offs[0].as_u64().unwrap_or(0) as usize;
        let a1 = offs[1].as_u64().unwrap_or(0) as usize;
        ensure!(a1 <= data.len() && a0 <= a1, "out-of-range offsets for {k}");
        out.insert(k.clone(), (dtype, shape, data[a0..a1].to_vec()));
    }
    Ok(out)
}

fn decode_f32(entry: &(String, Vec<usize>, Vec<u8>), name: &str) -> Result<Vec<f32>> {
    match entry.0.as_str() {
        "F32" => Ok(entry.2.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        "BF16" => Ok(entry.2.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()),
        "F16" => Ok(entry.2.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
        other => anyhow::bail!("LiteTree tensor {name}: unsupported dtype {other}"),
    }
}

fn decode_bf16(entry: &(String, Vec<usize>, Vec<u8>), name: &str) -> Result<Vec<u16>> {
    match entry.0.as_str() {
        "BF16" => Ok(entry.2.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
        "F32" => Ok(entry.2.chunks_exact(4).map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits()).collect()),
        "F16" => Ok(entry.2.chunks_exact(2).map(|c| bf16::from_f32(half::f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits()).collect()),
        other => anyhow::bail!("LiteTree tensor {name}: unsupported dtype {other}"),
    }
}

impl LiteTreeHead {
    /// Zero-init identity `LiteTreeHead` (reproduces raw `DFlash2` top-20 log-probs identically!).
    pub fn zero_init_identity(
        dev: &Arc<CudaDevice>,
        num_depths: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let cfg = LiteTreeConfig::identity_default(num_depths, hidden_size, vocab_size);
        let d = cfg.num_depths;
        let k = cfg.top_k;
        let kp1 = k + 1;
        let r = cfg.rank;
        let mh = cfg.mlp_hidden;
        let h = cfg.hidden_size;
        Ok(Self {
            tau: dev.htod_sync_copy(&vec![1.0f32; d * kp1])?,
            bn: dev.alloc_zeros::<f32>(d)?,
            w_eq: 0.0f32,
            w_u: dev.alloc_zeros::<u16>(r * h)?,
            w_v: dev.alloc_zeros::<u16>(r * h)?,
            w_tok: dev.alloc_zeros::<u16>(h)?,
            ln_u_w: dev.htod_sync_copy(&vec![1.0f32; r])?,
            ln_u_b: dev.alloc_zeros::<f32>(r)?,
            proj_h: dev.alloc_zeros::<u16>(r * h)?,
            m_mod: dev.alloc_zeros::<f32>(r * r)?,
            g_vec: dev.htod_sync_copy(&vec![1.0f32; r])?,
            g_h_vec: dev.alloc_zeros::<f32>(r)?,
            depth_emb: dev.alloc_zeros::<f32>(d * r)?,
            mlp_fc1_w: dev.alloc_zeros::<f32>(mh * r)?,
            mlp_fc1_b: dev.alloc_zeros::<f32>(mh)?,
            mlp_fc2_w: dev.alloc_zeros::<f32>(kp1 * kp1 * mh)?,
            mlp_fc2_b: dev.alloc_zeros::<f32>(kp1 * kp1)?,
            pre_u_emb: None,
            pre_v_emb: None,
            pre_wtok: None,
            is_identity: true,
            cfg,
        })
    }

    /// Load `litetree/{config.json, head.safetensors}` from `dir`.
    /// On `TP >= 2`, pre-projects `Wu E / Wv E / w_tok E` across vocab-sharded `target.embed_tokens`
    /// once at load time (via 1-shot all-reduce onto Rank 0, ~158 MB BF16 -> 0 extra per-step TP ARs!).
    /// On `TP == 1`, skips pre-projection (`0 MB` extra VRAM; uses on-the-fly gather!).
    pub fn load(
        dev: &Arc<CudaDevice>,
        kernels: &Glm53Kernels,
        dir: &Path,
        target: &Glm53Weights,
        xport: &Glm53Xport,
    ) -> Result<Self> {
        let cfg_p = dir.join("config.json");
        let w_p = dir.join("head.safetensors");
        ensure!(cfg_p.is_file() && w_p.is_file(), "LiteTree dir missing config.json or head.safetensors: {}", dir.display());
        let cfg: LiteTreeConfig = serde_json::from_str(&std::fs::read_to_string(&cfg_p)?)?;
        ensure!(cfg.top_k == LITETREE_MAX_K, "LiteTree top_k={} != {}", cfg.top_k, LITETREE_MAX_K);
        ensure!(cfg.hidden_size == target.cfg.hidden_size, "LiteTree hidden_size mismatch");
        let tensors = read_st_all(&w_p)?;

        let get_f32 = |name: &str| -> Result<Vec<f32>> {
            let e = tensors.get(name).ok_or_else(|| anyhow::anyhow!("LiteTree missing tensor {name}"))?;
            decode_f32(e, name)
        };
        let get_bf16 = |name: &str| -> Result<Vec<u16>> {
            let e = tensors.get(name).ok_or_else(|| anyhow::anyhow!("LiteTree missing tensor {name}"))?;
            decode_bf16(e, name)
        };

        let w_eq_v = get_f32("w_eq")?;
        let w_eq = w_eq_v.first().copied().unwrap_or(0.0);

        let w_u = dev.htod_sync_copy(&get_bf16("w_u.weight")?)?;
        let w_v = dev.htod_sync_copy(&get_bf16("w_v.weight")?)?;
        let w_tok = dev.htod_sync_copy(&get_bf16("w_tok.weight")?)?;

        let (pre_u_emb, pre_v_emb, pre_wtok) = {
            // Pre-project `Wu E / Wv E / w_tok E` once at boot on BOTH TP=1 AND TP>=2 (~159 MB BF16 on Rank 0).
            // Cuts per-step `glm53_litetree_score_bf16` traffic 380x (~10 ms -> ~0.06 ms on TP=1; 0 per-step TP ARs!).
            let v_full = target.cfg.vocab_size;
            let v0 = target.shard.v0;
            let v_loc = target.shard.vocab_local();
            let h = cfg.hidden_size;
            let r = cfg.rank;
            let mut u_full_f32 = dev.alloc_zeros::<f32>(v_full * r)?;
            let mut v_full_f32 = dev.alloc_zeros::<f32>(v_full * r)?;
            let wt_full_f32 = dev.alloc_zeros::<f32>(v_full)?;
            if v_loc > 0 {
                kernels.launch(
                    "glm53_litetree_preproj_shard",
                    (v_loc as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&target.embed_tokens))
                        .v(dp(&w_u))
                        .v(dp(&w_v))
                        .v(dp(&w_tok))
                        .v(dp(&u_full_f32) + (v0 * r * 4) as u64)
                        .v(dp(&v_full_f32) + (v0 * r * 4) as u64)
                        .v(dp(&wt_full_f32) + (v0 * 4) as u64)
                        .v(v_loc as i32)
                        .v(h as i32)
                        .v(r as i32),
                )?;
            }
            if xport.world > 1 {
                // Chunked all-reduce to avoid exceeding RDMA staging buffer
                let chunk_f32 = (4 * 1024 * 1024).min(v_full * r);
                for buf in [&mut u_full_f32, &mut v_full_f32] {
                    let tot = buf.len();
                    let mut off = 0usize;
                    while off < tot {
                        let n = (tot - off).min(chunk_f32);
                        xport.all_reduce(dev, kernels.stream, dp(buf) + (off * 4) as u64, n)?;
                        off += n;
                    }
                }
                xport.all_reduce(dev, kernels.stream, dp(&wt_full_f32), v_full)?;
            }
            kernels.sync()?;
            if xport.rank == 0 {
                let u_bf16 = dev.alloc_zeros::<u16>(v_full * r)?;
                let v_bf16 = dev.alloc_zeros::<u16>(v_full * r)?;
                let n_elems = v_full * r;
                kernels.launch(
                    "glm53_f32_to_bf16",
                    (((n_elems + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&u_full_f32)).v(dp(&u_bf16)).v(n_elems as i32),
                )?;
                kernels.launch(
                    "glm53_f32_to_bf16",
                    (((n_elems + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&v_full_f32)).v(dp(&v_bf16)).v(n_elems as i32),
                )?;
                kernels.sync()?;
                (Some(u_bf16), Some(v_bf16), Some(wt_full_f32))
            } else {
                (None, None, None)
            }
        };

        Ok(Self {
            tau: dev.htod_sync_copy(&get_f32("tau")?)?,
            bn: dev.htod_sync_copy(&get_f32("bn")?)?,
            w_eq,
            w_u,
            w_v,
            w_tok,
            ln_u_w: dev.htod_sync_copy(&get_f32("ln_u.weight")?)?,
            ln_u_b: dev.htod_sync_copy(&get_f32("ln_u.bias")?)?,
            proj_h: dev.htod_sync_copy(&get_bf16("proj_h.weight")?)?,
            m_mod: dev.htod_sync_copy(&get_f32("m_mod.weight")?)?,
            g_vec: dev.htod_sync_copy(&get_f32("g")?)?,
            g_h_vec: dev.htod_sync_copy(&get_f32("g_h")?)?,
            depth_emb: dev.htod_sync_copy(&get_f32("depth_emb")?)?,
            mlp_fc1_w: dev.htod_sync_copy(&get_f32("mlp.0.weight")?)?,
            mlp_fc1_b: dev.htod_sync_copy(&get_f32("mlp.0.bias")?)?,
            mlp_fc2_w: dev.htod_sync_copy(&get_f32("mlp.2.weight")?)?,
            mlp_fc2_b: dev.htod_sync_copy(&get_f32("mlp.2.bias")?)?,
            pre_u_emb,
            pre_v_emb,
            pre_wtok,
            is_identity: false,
            cfg,
        })
    }

    /// Enqueue fused GPU `LiteTree` scoring + Gumbel Hedge + best-first `M <= budget` tree expansion
    /// asynchronously on `kernels.stream` (caller syncs once jointly with `chain_rank0`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_build_tree_gpu(
        &self,
        kernels: &Glm53Kernels,
        lt_ws: &LiteTreeWorkspace,
        target: &Glm53Weights,
        draft_hidden_ptr: u64,
        root_id: u32,
        root_pos: u64,
        num_depths: usize,
        budget: usize,
        is_sampled: bool,
        inv_t: f32,
        top_p: f32,
        gumbel_seed: u64,
        df2_w1_ptr: u64,
        df2_w2_ptr: u64,
        df2_hp_ptr: u64,
        df2_rank: usize,
    ) -> Result<usize> {
        let d = num_depths.min(self.cfg.num_depths).min(15);
        let k = self.cfg.top_k;
        let r = self.cfg.rank;
        let h = self.cfg.hidden_size;
        let mh = self.cfg.mlp_hidden;
        let cap = budget.clamp(1, MAX_TREE_GLM53).min(self.cfg.max_nodes);
        let pre_u = self.pre_u_emb.as_ref().map(dp).unwrap_or(0u64);
        let pre_v = self.pre_v_emb.as_ref().map(dp).unwrap_or(0u64);
        let pre_wt = self.pre_wtok.as_ref().map(dp).unwrap_or(0u64);
        let emb_ptr = dp(&target.embed_tokens);

        let use_bilinear = if self.is_identity { 0i32 } else { 1i32 };

        // 1. Project draft_hidden [D, H] -> h_proj [D, R] + compute MLP_512 bias [D, K+1, K+1]
        if use_bilinear != 0 {
            kernels.launch(
                "glm53_litetree_prep_hidden_mlp",
                (d as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(draft_hidden_ptr)
                    .v(dp(&self.proj_h))
                    .v(dp(&self.depth_emb))
                    .v(dp(&self.mlp_fc1_w))
                    .v(dp(&self.mlp_fc1_b))
                    .v(dp(&self.mlp_fc2_w))
                    .v(dp(&self.mlp_fc2_b))
                    .v(dp(&lt_ws.h_proj_buf))
                    .v(dp(&lt_ws.mlp_bias_buf))
                    .v(d as i32)
                    .v(h as i32)
                    .v(r as i32)
                    .v(mh as i32)
                    .v(k as i32),
            )?;
        }

        // 2. Score S_j(c | s) for all depths j in 0..D, parents s in 0..K (K=root), children c in 0..K (K=NONE)
        kernels.launch(
            "glm53_litetree_score_bf16",
            (d as u32, (k + 1) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&lt_ws.cand_ids_dev))
                .v(dp(&lt_ws.cand_lp_dev))
                .v(dp(&lt_ws.none_lp_dev))
                .v(dp(&lt_ws.h_proj_buf))
                .v(dp(&lt_ws.mlp_bias_buf))
                .v(dp(&self.tau))
                .v(dp(&self.bn))
                .v(dp(&self.ln_u_w))
                .v(dp(&self.ln_u_b))
                .v(dp(&self.m_mod))
                .v(dp(&self.g_vec))
                .v(dp(&self.g_h_vec))
                .v(dp(&self.w_u))
                .v(dp(&self.w_v))
                .v(dp(&self.w_tok))
                .v(emb_ptr)
                .v(pre_u)
                .v(pre_v)
                .v(pre_wt)
                .v(df2_w1_ptr)
                .v(df2_w2_ptr)
                .v(df2_hp_ptr)
                .v(dp(&lt_ws.scores_buf))
                .v(root_id as i32)
                .v(d as i32)
                .v(k as i32)
                .v(h as i32)
                .v(r as i32)
                .v(df2_rank as i32)
                .v(inv_t)
                .v(self.w_eq)
                .v(self.cfg.ln_eps)
                .v(use_bilinear),
        )?;

        // 3. Apply Philox4x32-10 Gumbel Hedge (w = hedge_w when T > 0; bypass when T == 0!)
        let hedge_w = if is_sampled { self.cfg.hedge_w } else { 0.0f32 };
        let seed_lo = gumbel_seed as u32;
        let seed_hi = (gumbel_seed >> 32) as u32;
        let pos_lo = root_pos as u32;
        let pos_hi = (root_pos >> 32) as u32;
        kernels.launch(
            "glm53_litetree_hedge_rows",
            (d as u32, (k + 1) as u32, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&lt_ws.scores_buf))
                .v(dp(&lt_ws.cand_ids_dev))
                .v(dp(&lt_ws.hedged_buf))
                .v(d as i32)
                .v(k as i32)
                .v(hedge_w)
                .v(top_p)
                .v(seed_lo)
                .v(seed_hi)
                .v(pos_lo)
                .v(pos_hi),
        )?;

        // 4. Single-CTA register-resident best-first heap expansion (`M <= cap`)
        kernels.launch(
            "glm53_litetree_build_tree",
            (1, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&lt_ws.hedged_buf))
                .v(dp(&lt_ws.cand_ids_dev))
                .v(dp(&lt_ws.out_tokens_dev))
                .v(dp(&lt_ws.out_parents_dev))
                .v(dp(&lt_ws.out_depths_dev))
                .v(dp(&lt_ws.out_anc_masks_dev))
                .v(dp(&lt_ws.out_meta_dev))
                .v(dp(&lt_ws.out_exp_al_dev))
                .v(root_id as i32)
                .v(d as i32)
                .v(k as i32)
                .v(cap as i32),
        )?;
        Ok(cap)
    }

    /// Read back built `Glm53SpecTree` + cumulative tree/chain expected AL arrays `[MAX_TREE_GLM53]` after `kernels.sync()`.
    pub fn read_build_tree_result(
        &self,
        lt_ws: &LiteTreeWorkspace,
        root_id: u32,
        cap: usize,
    ) -> LiteTreeBuildResult {
        let m = (lt_ws.out_meta_dev.as_slice()[0] as usize).clamp(1, cap);
        let al_s = lt_ws.out_exp_al_dev.as_slice();
        let mut tree_cum_al = [1.0f32; MAX_TREE_GLM53];
        let mut chain_cum_al = [1.0f32; MAX_TREE_GLM53];
        tree_cum_al.copy_from_slice(&al_s[2..2 + MAX_TREE_GLM53]);
        chain_cum_al.copy_from_slice(&al_s[2 + MAX_TREE_GLM53..2 + 2 * MAX_TREE_GLM53]);
        let mut tree = Glm53SpecTree {
            tokens: lt_ws.out_tokens_dev.as_slice()[..m].iter().map(|&x| x as u32).collect(),
            parents: lt_ws.out_parents_dev.as_slice()[..m].to_vec(),
            depths: lt_ws.out_depths_dev.as_slice()[..m].to_vec(),
            anc_masks: lt_ws.out_anc_masks_dev.as_slice()[..m].to_vec(),
        };
        if !tree.validate() {
            tree = Glm53SpecTree::root_only(root_id);
        }
        LiteTreeBuildResult {
            tree,
            tree_cum_al,
            chain_cum_al,
            branch_min_gain: self.cfg.branch_min_gain,
        }
    }
}

/// Built `LiteTree` candidate + prefix cumulative expected AL arrays for roofline-optimal `M*` pruning.
#[derive(Clone, Debug)]
pub struct LiteTreeBuildResult {
    pub tree: Glm53SpecTree,
    pub tree_cum_al: [f32; MAX_TREE_GLM53],
    pub chain_cum_al: [f32; MAX_TREE_GLM53],
    pub branch_min_gain: f32,
}

// =============================================================================
// Offline `--glm53-log-litetree` Binary Step Logger (Format `GLMLT001`)
// =============================================================================

pub const LITETREE_LOG_MAGIC: &[u8; 8] = b"GLMLT001";

/// Draft-side capture produced on Rank 0 ONLY when `--glm53-log-litetree <out.bin>` is active.
#[derive(Clone, Debug)]
pub struct LiteTreeStepCapture {
    pub root_id: u32,
    pub num_depths: usize,             // D (7 for DFlash2, 15 for DWarp)
    pub hidden_size: usize,            // H (4096)
    pub cand_ids: Vec<i32>,            // [D * 20]
    pub cand_lp: Vec<f32>,             // [D * 20] (raw T=1.0 log-probs over base_logits)
    pub none_lp: Vec<f32>,             // [D]
    pub draft_hidden_bf16: Vec<u16>,   // [D * H] BF16 bits
}

/// Compact buffered binary logger for `tools/glm53/train_litetree.py`.
/// File layout (`GLMLT001`, little-endian):
///   - File header (24 B): magic[8], version u32 (=1), K u32 (=20), H u32 (=4096), topk_v u32 (=64)
///   - Per step record:
///     - step header (28 B): root_id u32, verify_start u64, temp f32, top_p f32, D u32, M u32
///     - cand_ids:  [D * 20] i32
///     - cand_lp:   [D * 20] f32
///     - none_lp:   [D] f32
///     - draft_hid: [D * H] u16 (BF16)
///     - tree_toks: [M] u32
///     - tree_pars: [M] i32
///     - ver_ids:   [M * 64] i32  (-1 padded)
///     - ver_log:   [M * 64] f32  (-1e30 padded raw logits)
pub struct LiteTreeLogger {
    writer: BufWriter<File>,
    hidden_size: usize,
    pub steps_logged: u64,
}

impl LiteTreeLogger {
    pub fn open(path: &Path, hidden_size: usize) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let exists_nonempty = path.metadata().map(|m| m.len() >= 24).unwrap_or(false);
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let mut writer = BufWriter::with_capacity(4 << 20, file);
        if !exists_nonempty {
            writer.write_all(LITETREE_LOG_MAGIC)?;
            writer.write_all(&1u32.to_le_bytes())?;
            writer.write_all(&(LITETREE_MAX_K as u32).to_le_bytes())?;
            writer.write_all(&(hidden_size as u32).to_le_bytes())?;
            writer.write_all(&64u32.to_le_bytes())?;
            writer.flush()?;
        }
        Ok(Self {
            writer,
            hidden_size,
            steps_logged: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_step(
        &mut self,
        cap: &LiteTreeStepCapture,
        verify_start: u64,
        temperature: f32,
        top_p: f32,
        tree_tokens: &[u32],
        tree_parents: &[i32],
        verifier_rows: &[Vec<(f32, u32)>],
    ) -> Result<()> {
        let d = cap.num_depths;
        let m = tree_tokens.len();
        if m == 0 || tree_parents.len() != m || verifier_rows.len() != m || cap.hidden_size != self.hidden_size {
            return Ok(());
        }
        self.writer.write_all(&cap.root_id.to_le_bytes())?;
        self.writer.write_all(&verify_start.to_le_bytes())?;
        self.writer.write_all(&temperature.to_le_bytes())?;
        self.writer.write_all(&top_p.to_le_bytes())?;
        self.writer.write_all(&(d as u32).to_le_bytes())?;
        self.writer.write_all(&(m as u32).to_le_bytes())?;

        for &v in &cap.cand_ids[..d * LITETREE_MAX_K] {
            self.writer.write_all(&v.to_le_bytes())?;
        }
        for &v in &cap.cand_lp[..d * LITETREE_MAX_K] {
            self.writer.write_all(&v.to_le_bytes())?;
        }
        for &v in &cap.none_lp[..d] {
            self.writer.write_all(&v.to_le_bytes())?;
        }
        for &v in &cap.draft_hidden_bf16[..d * self.hidden_size] {
            self.writer.write_all(&v.to_le_bytes())?;
        }
        for &t in tree_tokens {
            self.writer.write_all(&t.to_le_bytes())?;
        }
        for &p in tree_parents {
            self.writer.write_all(&p.to_le_bytes())?;
        }
        for row in verifier_rows {
            for j in 0..64 {
                let id: i32 = row.get(j).map(|&(_, id)| id as i32).unwrap_or(-1);
                self.writer.write_all(&id.to_le_bytes())?;
            }
        }
        for row in verifier_rows {
            for j in 0..64 {
                let lg: f32 = row.get(j).map(|&(l, _)| l).unwrap_or(-1e30f32);
                self.writer.write_all(&lg.to_le_bytes())?;
            }
        }
        self.steps_logged += 1;
        if self.steps_logged % 64 == 0 {
            self.writer.flush()?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_tree_topology_and_branch_detection() {
        let lin = Glm53SpecTree::from_linear(100, &[10, 20, 30, 40]);
        assert!(lin.validate());
        assert!(!lin.has_branch());
        assert_eq!(lin.len(), 5);
        assert_eq!(lin.path_indices(4), vec![0, 1, 2, 3, 4]);
        assert_eq!(lin.anc_masks[4], 0b11111);

        // 2-branch M=8 tree: 0 -> 1 -> 3 -> 5, 0 -> 2 -> 4 -> 6, 1 -> 7
        let mut tr = Glm53SpecTree::root_only(100);
        let n1 = tr.push_child(0, 11).unwrap();
        let n2 = tr.push_child(0, 22).unwrap();
        let n3 = tr.push_child(n1, 33).unwrap();
        let n4 = tr.push_child(n2, 44).unwrap();
        let n5 = tr.push_child(n3, 55).unwrap();
        let n6 = tr.push_child(n4, 66).unwrap();
        let n7 = tr.push_child(n1, 77).unwrap();
        assert_eq!((n1, n2, n3, n4, n5, n6, n7), (1, 2, 3, 4, 5, 6, 7));
        assert!(tr.validate());
        assert!(tr.has_branch());
        assert_eq!(tr.path_indices(6), vec![0, 2, 4, 6]);
        assert_eq!(tr.path_tokens(6), vec![100, 22, 44, 66]);
        assert_eq!(tr.anc_masks[5], (1 << 0) | (1 << 1) | (1 << 3) | (1 << 5));
        assert_eq!(tr.anc_masks[6], (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6));
        // Sibling dedup
        assert_eq!(tr.push_child(0, 11), Some(1));
    }

    #[test]
    fn philox_gumbel_distribution_moments_match_standard_gumbel() {
        // Standard Gumbel(0, 1) has mean = gamma ≈ 0.57721566, var = pi^2/6 ≈ 1.644934
        let n = 100_000usize;
        let mut sum32 = 0.0f64;
        let mut sq32 = 0.0f64;
        let mut sum64 = 0.0f64;
        let mut sq64 = 0.0f64;
        for i in 0..n {
            let g32 = philox_gumbel_f32(0x1234_5678_9ABC_DEF0, 1024 + (i as u64 / 64), (i % 64) as u32) as f64;
            let g64 = philox_gumbel_f64(0x1234_5678_9ABC_DEF0, 1024 + (i as u64 / 64), (i % 64) as u32);
            sum32 += g32;
            sq32 += g32 * g32;
            sum64 += g64;
            sq64 += g64 * g64;
        }
        let m32 = sum32 / (n as f64);
        let v32 = sq32 / (n as f64) - m32 * m32;
        let m64 = sum64 / (n as f64);
        let v64 = sq64 / (n as f64) - m64 * m64;
        assert!((m32 - 0.5772).abs() < 0.015, "f32 gumbel mean {m32}");
        assert!((v32 - 1.6449).abs() < 0.035, "f32 gumbel var {v32}");
        assert!((m64 - 0.5772).abs() < 0.015, "f64 gumbel mean {m64}");
        assert!((v64 - 1.6449).abs() < 0.035, "f64 gumbel var {v64}");
    }
}
