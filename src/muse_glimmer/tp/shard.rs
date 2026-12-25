//! Per-rank tensor-parallel geometry for Meta `Muse-Glimmer-1.5-30B` across `TP = 1, 2, 3, 4, 6, 8`:
//!
//! - **Attention (`32` Q heads, `2` KV heads, `gqa = 16`, `head_dim = 128`)**:
//!   - `world <= 2` (`1, 2`): whole KV head split (`TP=1: 32Q/2KV`, `TP=2: 16Q/1KV`), `kv_replicated = false`.
//!   - `world > 2` (`3, 4, 6, 8`): Q heads split balanced (`[11,11,10]`, `[8×4]`, `[6,6,5,5,5,5]`, `[4×8]`),
//!     and each rank keeps the minimal contiguous span `[kv0 ..= kv_last]` of KV heads its Q heads need
//!     (`1` or `2` KV heads per rank). Notice `nq * 128` (`q_proj`, `gate_proj`, `o_proj.k`) is ALWAYS
//!     a multiple of `128` on every world `1..=8`!
//! - **Dense SwiGLU MLP (`intermediate_size = 19968 = 156 * 128 = 312 * 64`)**:
//!   - `TP = 1, 2, 3, 4, 6`: split in `128`-channel blocks (`19968, 9984, 6656, 4992, 3328`).
//!   - `TP = 8`: split in `64`-channel blocks (`2496 = 39 * 64`, supported natively by F128 `has_64`,
//!     `W4A4` `OMMA.SF.16864` `K % 64 == 0`, and `Bf12B32`/`Bf16B32` `K % 32 == 0`).
//! - **Vocab-parallel `lm_head` (`vocab_size = 202048 = 12628 * 16`)**:
//!   - Split in balanced `16`-row multiples so `vn % 16 == 0` on every rank for every world.

use crate::muse_glimmer::config::{MuseGlimmerConfig, PackFormat};
use anyhow::{ensure, Result};

pub const HEAD_DIM: usize = 128;
pub const SUPPORTED_WORLDS: [usize; 6] = [1, 2, 3, 4, 6, 8];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    pub format: PackFormat,
    pub h0: usize,
    pub nh: usize,
    pub kv0: usize,
    pub nkv: usize,
    pub kv_replicated: bool,
    pub q_to_local_kvh: Vec<i32>,
    pub d0: usize,
    pub d1: usize,
    pub v0: usize,
    pub vn: usize,
}

pub fn split_balanced(total: usize, world: usize, rank: usize) -> (usize, usize) {
    let (base, rem) = (total / world, total % world);
    let start: usize = (0..rank).map(|r| base + usize::from(r < rem)).sum();
    let len = base + usize::from(rank < rem);
    (start, start + len)
}

pub fn vocab_range(v: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    ensure!(v % 16 == 0, "muse_glimmer vocab_size {v} must be a multiple of 16");
    let ntiles = v / 16;
    let (t0, t1) = split_balanced(ntiles, world, rank);
    Ok((t0 * 16, (t1 - t0) * 16))
}

impl Rank {
    pub fn solo(cfg: &MuseGlimmerConfig) -> Self {
        let nh = cfg.text.num_attention_heads;
        let nkv = cfg.text.num_key_value_heads;
        let gqa = nh / nkv;
        let q_to_local_kvh: Vec<i32> = (0..nh).map(|h| (h / gqa) as i32).collect();
        Self {
            rank: 0,
            world: 1,
            format: cfg.pack_format,
            h0: 0,
            nh,
            kv0: 0,
            nkv,
            kv_replicated: false,
            q_to_local_kvh,
            d0: 0,
            d1: cfg.text.intermediate_size,
            v0: 0,
            vn: cfg.text.vocab_size,
        }
    }

    pub fn new(rank: usize, world: usize, cfg: &MuseGlimmerConfig) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4 | 6 | 8) && rank < world,
            "muse_glimmer TP: rank {rank}/{world} (supported worlds: 1, 2, 3, 4, 6, 8)"
        );
        if world == 1 {
            return Ok(Self::solo(cfg));
        }

        let total_q = cfg.text.num_attention_heads;
        let total_kv = cfg.text.num_key_value_heads;
        ensure!(total_q % total_kv == 0, "total_q {total_q} not divisible by total_kv {total_kv}");
        let gqa = total_q / total_kv;

        let (h0, nh, kv0, nkv, kv_replicated) = if world <= total_kv {
            let (kv_s, kv_e) = split_balanced(total_kv, world, rank);
            let nkv = kv_e - kv_s;
            (kv_s * gqa, nkv * gqa, kv_s, nkv, false)
        } else {
            let (q_s, q_e) = split_balanced(total_q, world, rank);
            let nh = q_e - q_s;
            let kv0 = q_s / gqa;
            let kv_last = (q_s + nh - 1) / gqa;
            (q_s, nh, kv0, kv_last - kv0 + 1, true)
        };
        let q_to_local_kvh: Vec<i32> = (0..nh)
            .map(|lh| (((h0 + lh) / gqa) - kv0) as i32)
            .collect();

        let inter = cfg.text.intermediate_size;
        let iblk = if (inter / 128) >= world && (inter / 128) % world == 0 { 128 } else { 64 };
        ensure!(inter % iblk == 0, "intermediate_size {inter} not divisible by {iblk}");
        let n_ib = inter / iblk;
        ensure!(n_ib >= world, "intermediate blocks {n_ib} < world {world}");
        let (b0, b1) = split_balanced(n_ib, world, rank);
        let (d0, d1) = (b0 * iblk, b1 * iblk);

        let (v0, vn) = vocab_range(cfg.text.vocab_size, world, rank)?;
        Ok(Self {
            rank,
            world,
            format: cfg.pack_format,
            h0,
            nh,
            kv0,
            nkv,
            kv_replicated,
            q_to_local_kvh,
            d0,
            d1,
            v0,
            vn,
        })
    }

    #[inline]
    pub fn is_solo(&self) -> bool {
        self.world == 1
    }
    #[inline]
    pub fn dense_inner(&self) -> usize {
        self.d1 - self.d0
    }
    #[inline]
    pub fn qkvg_rows(&self) -> usize {
        (self.nh + 2 * self.nkv + self.nh) * HEAD_DIM
    }

    pub fn describe(&self) -> String {
        format!(
            "rank {}/{} ({}): Q {}..{} ({}) KV {}..{} ({} repl={}), mlp {}..{}, vocab {}..{}",
            self.rank,
            self.world,
            self.format.label(),
            self.h0,
            self.h0 + self.nh,
            self.nh,
            self.kv0,
            self.kv0 + self.nkv,
            self.nkv,
            self.kv_replicated,
            self.d0,
            self.d1,
            self.v0,
            self.v0 + self.vn,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::config::{LayerAttnKind, MuseTextConfig};

    fn test_cfg() -> MuseGlimmerConfig {
        let layer_attn = (0..52)
            .map(|i| if (i + 1) % 4 == 0 { LayerAttnKind::Full } else { LayerAttnKind::Sliding })
            .collect();
        MuseGlimmerConfig {
            pack_format: PackFormat::ModelOptMixed,
            text: MuseTextConfig {
                vocab_size: 202_048,
                hidden_size: 6656,
                intermediate_size: 19968,
                num_hidden_layers: 52,
                num_attention_heads: 32,
                num_key_value_heads: 2,
                head_dim: 128,
                max_position_embeddings: 1_048_576,
                rms_norm_eps: 1e-5,
                post_norm_eps: 1e-8,
                rope_theta: 500_000.0,
                sliding_window: 2048,
                layer_attn,
                qk_scale_factor: 3.87,
                output_multiplier: 0.19611613513818404,
                final_logit_softcapping: 20.0,
                attention_bias: false,
                tie_word_embeddings: false,
                bos_token_id: 200_000,
                pad_token_id: 200_018,
                eos_token_ids: vec![200_001, 200_007, 200_008],
                image_token_id: 200_092,
                video_token_id: 200_091,
            },
            vision: None,
        }
    }

    #[test]
    fn all_topologies_cover_muse_glimmer() {
        let cfg = test_cfg();
        for w in [1usize, 2, 3, 4, 6, 8] {
            let ranks: Vec<Rank> = (0..w).map(|r| Rank::new(r, w, &cfg).unwrap()).collect();
            assert_eq!(ranks.iter().map(|r| r.nh).sum::<usize>(), 32, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.dense_inner()).sum::<usize>(), 19968, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.vn).sum::<usize>(), 202_048, "w={w}");
            for r in &ranks {
                assert_eq!((r.nh * 128) % 128, 0, "o_proj K multiple of 128 at w={w}");
                assert_eq!(r.dense_inner() % 64, 0, "mlp inner multiple of 64 at w={w}");
                assert_eq!(r.vn % 16, 0, "vocab multiple of 16 at w={w}");
                assert!(r.q_to_local_kvh.iter().all(|&k| k >= 0 && (k as usize) < r.nkv));
            }
        }
    }
}
