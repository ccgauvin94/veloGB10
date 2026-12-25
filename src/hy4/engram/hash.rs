//! `hy4::engram::hash` — Exact `HYV4FlashEngramLayer` n-gram hashing & multipliers
//! (`np.random.default_rng(seed + 10007 * layer_id_1based)` via `dsv41::engram::layout::np_rng`).

use crate::dsv41::engram::layout::np_rng::{Pcg64, SeedSequence};
use crate::hy4::config::Hy4EngramCfg;
use anyhow::{ensure, Result};

/// Per-Engram-layer hashing table specification (`layer_id_1based` in `{2, 12, 22, 32}`).
#[derive(Clone, Debug)]
pub struct Hy4EngramLayerHash {
    pub layer0: usize,
    pub layer1: usize,
    pub primes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub total_rows: u64,
    pub multipliers: Vec<i64>,
    pub pad_id: i32,
    pub pad_compressed: i64,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
}

impl Hy4EngramLayerHash {
    pub fn build(
        cfg: &Hy4EngramCfg,
        layer0: usize,
        lookup_table: &[i32],
    ) -> Result<Self> {
        let layer1 = layer0 + 1;
        let primes_usize = cfg
            .layer_head_vocabs
            .get(&layer0)
            .ok_or_else(|| anyhow::anyhow!("missing engram primes for layer {layer0}"))?;
        let n_heads = primes_usize.len();
        ensure!(
            n_heads == (cfg.ngram_size - 1) * cfg.heads_per_ngram,
            "layer {layer1} head count mismatch"
        );
        let mut primes = Vec::with_capacity(n_heads);
        let mut head_offsets = Vec::with_capacity(n_heads);
        let mut acc = 0u64;
        for &p in primes_usize {
            ensure!(p > 0, "zero engram prime at layer {layer1}");
            head_offsets.push(acc);
            primes.push(p as u64);
            acc += p as u64;
        }

        let tsize = lookup_table.len();
        ensure!(tsize == cfg.lookup_table_size, "lookup_table len {} != {}", tsize, cfg.lookup_table_size);
        let mut max_comp = 0i64;
        for &x in lookup_table {
            if (x as i64) > max_comp {
                max_comp = x as i64;
            }
        }
        let compressed_vocab = (max_comp + 1).max(1) as u64;
        let half_bound = ((i64::MAX as u64 / compressed_vocab) / 2).max(1) as i64;
        let entropy = (cfg.seed as u128) + 10007u128 * (layer1 as u128);
        let ss = SeedSequence::from_u128(entropy);
        let mut g = Pcg64::from_seed_sequence(&ss);
        let drawn = g.integers_i64(0, half_bound, cfg.ngram_size)?;
        let multipliers: Vec<i64> = drawn.into_iter().map(|v| v * 2 + 1).collect();

        let pad_idx = cfg.pad_id as usize;
        ensure!(pad_idx < lookup_table.len(), "pad_id {} >= lookup_table len {}", cfg.pad_id, lookup_table.len());
        let pad_compressed = lookup_table[pad_idx] as i64;

        Ok(Self {
            layer0,
            layer1,
            primes,
            head_offsets,
            total_rows: acc,
            multipliers,
            pad_id: cfg.pad_id,
            pad_compressed,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
        })
    }

    #[inline]
    pub fn n_heads(&self) -> usize {
        self.primes.len()
    }

    #[inline]
    fn compress(&self, tok: i32, lookup_table: &[i32]) -> i64 {
        if tok >= 0 && (tok as usize) < lookup_table.len() {
            lookup_table[tok as usize] as i64
        } else {
            self.pad_compressed
        }
    }

    /// Hash one sequence window `[0..seq_len)` into flat `[seq_len, n_heads]` row indices in `[0..total_rows)`
    /// plus `ple_mask` (`1` iff token != pad_id and not a vision pad token).
    /// `pos_offset` tracks distance from sequence/document start (`pos_offset == 0` for token 0).
    pub fn hash_sequence(
        &self,
        tokens: &[u32],
        history_tail: &[u32],
        pos_start: usize,
        lookup_table: &[i32],
        image_token_id: u32,
        video_token_id: u32,
    ) -> (Vec<u32>, Vec<u8>) {
        let n = tokens.len();
        let nh = self.n_heads();
        let mut rows = vec![0u32; n * nh];
        let mut mask = vec![0u8; n];
        for t in 0..n {
            let cur = tokens[t];
            let abs_pos = pos_start + t;
            mask[t] = u8::from(
                cur as i32 != self.pad_id && cur != image_token_id && cur != video_token_id,
            );
            let mut mixed = [0i64; 8];
            for off in 0..self.ngram_size {
                let comp = if abs_pos >= off {
                    if t >= off {
                        self.compress(tokens[t - off] as i32, lookup_table)
                    } else {
                        let back = off - t;
                        if back <= history_tail.len() {
                            self.compress(history_tail[history_tail.len() - back] as i32, lookup_table)
                        } else {
                            self.pad_compressed
                        }
                    }
                } else {
                    self.pad_compressed
                };
                mixed[off] = comp.wrapping_mul(self.multipliers[off]);
            }
            let out = &mut rows[t * nh..(t + 1) * nh];
            let mut mix = mixed[0];
            for order in 2..=self.ngram_size {
                mix ^= mixed[order - 1];
                let h0 = (order - 2) * self.heads_per_ngram;
                let mix_u = mix as u64;
                for hh in 0..self.heads_per_ngram {
                    let h = h0 + hh;
                    let local = mix_u % self.primes[h];
                    out[h] = (self.head_offsets[h] + local) as u32;
                }
            }
        }
        (rows, mask)
    }
}
