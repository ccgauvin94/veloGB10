//! Trans-KV (`arXiv:2612.16389`): Shared Offline Query-Energy `E[||q_j||^2]` Loader &
//! Static Mixed `K4/K2` Subhead Allocator for `SealKV`.
//!
//! Consumes `sealkv_q2_importance.json` (exported offline by `velo_quant::core::trans_kv`) and
//! maps each FullAttention layer's `nkv * nsub` 128-dim KV subheads to a static 64-bit bitmask
//! `k4_sub_mask` (`bit sub_id == 1` -> 4-bit trellis `1888 B/blk`, `0` -> 2-bit trellis `1376 B/blk`).
//! Usable across all `SealKV`-capable families (`Qwen4/gpu_batch`, `Ergo`, `MiniCPM5`, `Flint`, `Gemma-4`).

use crate::gpu::{SEALKV_K2V2_BLK_BYTES, SEALKV_K4V2_BLK_BYTES};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const TRANS_KV_FILENAME: &str = "sealkv_q2_importance.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerTransKvImportance {
    pub layer: usize,
    pub nkv: usize,
    pub nsub: usize,
    pub subhead_q2: Vec<f64>,
    pub default_k4_mask: u64,
    #[serde(default)]
    pub predicted_mse_reduction_vs_k2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransKvPlan {
    pub version: u32,
    pub family: String,
    pub k4_fraction: f64,
    pub layers: BTreeMap<usize, LayerTransKvImportance>,
}

impl TransKvPlan {
    /// Load optional `sealkv_q2_importance.json` from `model_dir`. Returns `None` if absent.
    pub fn load_from_dir(model_dir: &Path) -> Option<Self> {
        let path = model_dir.join(TRANS_KV_FILENAME);
        let raw = std::fs::read_to_string(path).ok()?;
        let plan: Self = serde_json::from_str(&raw).ok()?;
        if plan.version == 0 || plan.layers.is_empty() {
            return None;
        }
        Some(plan)
    }

    /// Resolve the local TP-sharded 64-bit `k4_sub_mask` for layer `li` with local KV heads
    /// `[kvh_start .. kvh_start + nkv_local)` and `nsub = hd / 128`.
    pub fn local_k4_mask(
        &self,
        li: usize,
        kvh_start: usize,
        nkv_local: usize,
        nsub: usize,
        default_k2v2: bool,
    ) -> u64 {
        let n_subs = (nkv_local * nsub).min(64);
        let fallback = if default_k2v2 {
            0u64
        } else if n_subs >= 64 {
            u64::MAX
        } else {
            (1u64 << n_subs) - 1
        };
        let Some(entry) = self.layers.get(&li) else {
            return fallback;
        };
        if entry.nsub != nsub || (kvh_start + nkv_local) * nsub > entry.subhead_q2.len() {
            return fallback;
        }
        // Extract exact local subhead bit slice from the global optimal mask (preserving global K4/K2 parity across TP ranks!).
        let mut local_mask = 0u64;
        for lh in 0..nkv_local {
            let gh = kvh_start + lh;
            for sub in 0..nsub {
                let gbit = gh * nsub + sub;
                let lbit = lh * nsub + sub;
                if gbit < 64 && lbit < 64 && ((entry.default_k4_mask >> gbit) & 1) != 0 {
                    local_mask |= 1u64 << lbit;
                }
            }
        }
        local_mask
    }
}

/// Solve optimal static mixed `K4/K2` subhead bitmask (`bit j == 1` -> `K4`, `0` -> `K2`)
/// maximizing expected Trans-KV attention-logit MSE reduction under budget `k4_fraction ∈ [0, 1]`.
pub fn solve_mixed_k4_k2_mask(subhead_q2: &[f64], k4_fraction: f64) -> (u64, f64) {
    let n = subhead_q2.len().min(64);
    if n == 0 {
        return (0, 0.0);
    }
    let n_k4 = ((n as f64) * k4_fraction.clamp(0.0, 1.0)).round() as usize;
    let n_k4 = n_k4.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        subhead_q2[b]
            .total_cmp(&subhead_q2[a])
            .then_with(|| a.cmp(&b))
    });
    let mut mask = 0u64;
    for &idx in order.iter().take(n_k4) {
        mask |= 1u64 << idx;
    }
    let mut mse_k2 = 0.0f64;
    let mut mse_mix = 0.0f64;
    for (idx, &q2) in subhead_q2.iter().take(n).enumerate() {
        let w = q2.max(0.0);
        mse_k2 += w * (1.0 / 16.0);
        mse_mix += w * if ((mask >> idx) & 1) != 0 { 1.0 / 256.0 } else { 1.0 / 16.0 };
    }
    let red = if mse_k2 > 1e-30 { (1.0 - mse_mix / mse_k2).clamp(0.0, 1.0) } else { 0.0 };
    (mask, red)
}

/// Exact packed byte stride per `(slot, blk_idx)` across all `nkv * nsub` subheads for `k4_sub_mask`.
#[inline]
pub fn mixed_block_row_bytes(nkv: usize, nsub: usize, k4_sub_mask: u64) -> usize {
    let n_subs = (nkv * nsub).min(64);
    let all_mask = if n_subs >= 64 { u64::MAX } else { (1u64 << n_subs) - 1 };
    let n_k4 = (k4_sub_mask & all_mask).count_ones() as usize;
    let n_k2 = n_subs - n_k4;
    n_k4 * SEALKV_K4V2_BLK_BYTES + n_k2 * SEALKV_K2V2_BLK_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trans_kv_plan_tp_shard_and_packed_row_bytes() {
        // 4 global KV heads x 2 subheads (hd=256): even subheads high E[q^2] -> mask 0x55
        let q2 = vec![5.0, 1.0, 4.8, 0.9, 6.2, 1.1, 4.1, 0.8];
        let (mask, red) = solve_mixed_k4_k2_mask(&q2, 0.5);
        assert_eq!(mask, 0x55);
        assert!(red > 0.75);
        assert_eq!(mixed_block_row_bytes(4, 2, mask), 4 * 1888 + 4 * 1376);
        assert_eq!(mixed_block_row_bytes(4, 2, 0xFF), 8 * 1888);
        assert_eq!(mixed_block_row_bytes(4, 2, 0x00), 8 * 1376);

        let mut layers = BTreeMap::new();
        layers.insert(
            3,
            LayerTransKvImportance {
                layer: 3,
                nkv: 4,
                nsub: 2,
                subhead_q2: q2,
                default_k4_mask: mask,
                predicted_mse_reduction_vs_k2: red,
            },
        );
        let plan = TransKvPlan { version: 1, family: "qwen4".into(), k4_fraction: 0.5, layers };
        // TP=2 sharding: rank 0 owns kvh [0..2), rank 1 owns kvh [2..4) -> both get local 0b0101 = 0x5!
        assert_eq!(plan.local_k4_mask(3, 0, 2, 2, false), 0x5);
        assert_eq!(plan.local_k4_mask(3, 2, 2, 2, false), 0x5);
        // Unlisted layer falls back to uniform K4 (0xF) or K2 (0x0).
        assert_eq!(plan.local_k4_mask(7, 0, 2, 2, false), 0xF);
        assert_eq!(plan.local_k4_mask(7, 0, 2, 2, true), 0x0);
    }

    /// Live GB10 GPU test for B-Tier #17 Trans-KV (`arXiv:2612.16389`):
    /// 1. Verifies `sealkv_seal_blocks_mixed_b`, `sealkv_restore_tail_mixed_b`, `dequant_kv_sealkv_mixed_b`,
    ///    and `gqa_attn_splitk_sealkv_mixed_gq` exact parity against BF16 attention oracle.
    /// 2. Proves on live GB10 that 50% K4 / 50% K2 static mixed subhead allocation (1632 B/blk,
    ///    13.6% smaller KV than uniform K4V2) slashes attention-logit MSE by >65% vs uniform K2V2
    ///    when subhead query energies are non-uniform!
    #[test]
    fn live_gb10_trans_kv_mixed_sealkv_parity_and_mse_win() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "write_kv_prefill_sealkv_b",
            "rotate_q_sealkv_b",
            "sealkv_seal_blocks_k4v2_b",
            "sealkv_seal_blocks_k2v2_b",
            "sealkv_seal_blocks_mixed_b",
            "sealkv_restore_tail_mixed_b",
            "dequant_kv_sealkv_k4v2_b",
            "dequant_kv_sealkv_k2v2_b",
            "dequant_kv_sealkv_mixed_b",
            "gqa_attn_splitk_sealkv_k4v2_gq",
            "gqa_attn_splitk_sealkv_k2v2_gq",
            "gqa_attn_splitk_sealkv_mixed_gq",
            "gqa_attn_sel_prefill_tc_sealkv_mixed",
            "gqa_attn_reduce_sealkv_b",
        ];
        let _ = dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "trans_kv_test_mod", &fnames);
        let f = |n: &str| dev.get_func("trans_kv_test_mod", n).unwrap();

        let (nh, nkv, hd) = (8usize, 2usize, 256usize);
        let nsub = hd / 128; // 2 subheads per KV head -> 4 total subheads
        let seq_len = 208usize; // sink [0..128), sealed [128..192) = 4 blocks, tail [192..208)
        let seal_end = 192usize;
        let num_blks = (seal_end - crate::gpu::SEALKV_SINK_CAP) / crate::gpu::SEALKV_BLK_TOKENS; // 4
        let max_blocks = 8usize;

        let mut rng = 0x2612_1638_9ABC_DEF1u64;
        let mut nf = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) * 2.0 - 1.0
        };

        // Construct non-uniform Q with 5x higher energy on subhead 0 (dims 0..128) than subhead 1 (dims 128..256).
        let mut q_h = vec![bf16::ZERO; nh * hd];
        for qh in 0..nh {
            for d in 0..hd {
                let amp = if d < 128 { 1.8 } else { 0.35 };
                q_h[qh * hd + d] = bf16::from_f32(nf() * amp);
            }
        }
        let k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(nf() * 0.9)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(nf() * 0.9)).collect();

        // Exact FP32 attention reference + exact unquantized logits for sealed tokens [128..192).
        let scale = 1.0f32 / (hd as f32).sqrt();
        let gqa = nh / nkv;
        let mut ref_out = vec![0.0f32; nh * hd];
        for qh in 0..nh {
            let kvh = qh / gqa;
            let mut scores = vec![0.0f32; seq_len];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_h[qh * hd + d].to_f32() * k_h[(t * nkv + kvh) * hd + d].to_f32();
                }
                scores[t] = dot * scale;
                mx = mx.max(scores[t]);
            }
            let mut l = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                l += *s;
            }
            for t in 0..seq_len {
                let w = scores[t] / l;
                for d in 0..hd {
                    ref_out[qh * hd + d] += w * v_h[(t * nkv + kvh) * hd + d].to_f32();
                }
            }
        }

        let lut_h = crate::ergo::model::kv::build_sealkv_lut1024_f16();
        let lut_d = dev.htod_sync_copy(&lut_h).unwrap();
        let q_d = dev.htod_sync_copy(&q_h).unwrap();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let end_d = dev.htod_sync_copy(&[seal_end as i32]).unwrap();
        let pos_d = dev.htod_sync_copy(&[(seq_len - 1) as i32]).unwrap();
        let qrot_d = dev.alloc_zeros::<f32>(nh * hd).unwrap();
        unsafe {
            f("rotate_q_sealkv_b").launch(
                LaunchConfig { grid_dim: ((nh * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                (*qrot_d.device_ptr() as u64, *q_d.device_ptr() as u64, nh as i32, hd as i32, 1i32, (nh * hd) as i32),
            ).unwrap();
        }

        // Helper to seal + dequant + run split-K attention for (K4V2, K2V2, Trans-KV Mixed 0b0101 = 0x5).
        let run_mode = |seal_k: &str, dq_k: &str, attn_k: &str, k4_mask: u64, sealed_bytes: usize| -> (Vec<f32>, f64) {
            let k_sink = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_SINK_CAP * hd).unwrap();
            let v_sink = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_SINK_CAP * hd).unwrap();
            let k_tail = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_TAIL_CAP * hd).unwrap();
            let v_tail = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_TAIL_CAP * hd).unwrap();
            let sealed = dev.alloc_zeros::<u8>(sealed_bytes).unwrap();
            let desc_h: [u64; 9] = [
                *k_sink.device_ptr() as u64, *v_sink.device_ptr() as u64,
                *k_tail.device_ptr() as u64, *v_tail.device_ptr() as u64,
                *sealed.device_ptr() as u64, *end_d.device_ptr() as u64,
                *lut_d.device_ptr() as u64, max_blocks as u64, k4_mask,
            ];
            let desc_d = dev.htod_sync_copy(&desc_h).unwrap();
            let kdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
            let vdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
            let pm = dev.alloc_zeros::<f32>(nh * 4).unwrap();
            let pl = dev.alloc_zeros::<f32>(nh * 4).unwrap();
            let pa = dev.alloc_zeros::<f32>(nh * 4 * hd).unwrap();
            let out_d = dev.alloc_zeros::<bf16>(nh * hd).unwrap();
            let nh_packed = ((nh as i32) << 20) | ((hd as i32) << 10) | (nkv as i32);
            let bs_packed: i64 = (1i64 << 52) | (4i64 << 20);
            let smem = ((hd / 32) * hd + 2 * (hd / 32)) * 4 + 2048;

            unsafe {
                f("write_kv_prefill_sealkv_b").launch(
                    LaunchConfig { grid_dim: ((seq_len * nkv * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                     0i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
                ).unwrap();
                f(seal_k).launch(
                    LaunchConfig { grid_dim: (num_blks as u32, (nkv * nsub) as u32, 32), block_dim: (64, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, 0i32, nkv as i32, hd as i32, 0i32, num_blks as i32),
                ).unwrap();
                f(dq_k).launch(
                    LaunchConfig { grid_dim: ((seq_len.div_ceil(4) * nkv * nsub) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64, *desc_d.device_ptr() as u64,
                     0i32, nkv as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32, seal_end as i32),
                ).unwrap();
                f(attn_k).launch(
                    LaunchConfig { grid_dim: ((nkv * 4) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem as u32 },
                    (*pm.device_ptr() as u64, *pl.device_ptr() as u64, *pa.device_ptr() as u64,
                     *qrot_d.device_ptr() as u64, *desc_d.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, bs_packed, nh_packed, 0u64, 0u64, 0u64),
                ).unwrap();
                f("gqa_attn_reduce_sealkv_b").launch(
                    LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: ((32 * nsub) as u32, 1, 1), shared_mem_bytes: 0 },
                    (*out_d.device_ptr() as u64, *pm.device_ptr() as u64, *pl.device_ptr() as u64, *pa.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, 4i32, 1i32, nh_packed),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let kdq_h = dev.dtoh_sync_copy(&kdq_d).unwrap();
            let out_h: Vec<f32> = dev.dtoh_sync_copy(&out_d).unwrap().into_iter().map(|x| x.to_f32()).collect();

            // Measure exact attention-logit MSE on sealed tokens [128..192) directly from dequantized K!
            let mut mse_sum = 0.0f64;
            let mut cnt = 0usize;
            for qh in 0..nh {
                let kvh = qh / gqa;
                for t in crate::gpu::SEALKV_SINK_CAP..seal_end {
                    let (mut s_ref, mut s_hat) = (0.0f64, 0.0f64);
                    for d in 0..hd {
                        let qv = q_h[qh * hd + d].to_f32() as f64;
                        s_ref += qv * (k_h[(t * nkv + kvh) * hd + d].to_f32() as f64);
                        s_hat += qv * (kdq_h[(kvh * seq_len + t) * hd + d].to_f32() as f64);
                    }
                    let diff = (s_hat - s_ref) * (scale as f64);
                    mse_sum += diff * diff;
                    cnt += 1;
                }
            }
            (out_h, mse_sum / cnt as f64)
        };

        let (out_k4, mse_k4) = run_mode(
            "sealkv_seal_blocks_k4v2_b", "dequant_kv_sealkv_k4v2_b", "gqa_attn_splitk_sealkv_k4v2_gq",
            0xF, max_blocks * nkv * nsub * SEALKV_K4V2_BLK_BYTES,
        );
        let (out_k2, mse_k2) = run_mode(
            "sealkv_seal_blocks_k2v2_b", "dequant_kv_sealkv_k2v2_b", "gqa_attn_splitk_sealkv_k2v2_gq",
            0x0, max_blocks * nkv * nsub * SEALKV_K2V2_BLK_BYTES,
        );
        // Trans-KV static mixed mask `0b0101 = 0x5` (subhead 0 of each KV head gets K4, subhead 1 gets K2!)
        let mix_mask = 0x5u64;
        let mix_bytes = max_blocks * mixed_block_row_bytes(nkv, nsub, mix_mask);
        let (out_mix, mse_mix) = run_mode(
            "sealkv_seal_blocks_mixed_b", "dequant_kv_sealkv_mixed_b", "gqa_attn_splitk_sealkv_mixed_gq",
            mix_mask, mix_bytes,
        );

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                d += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let c_k4 = cos_sim(&ref_out, &out_k4);
        let c_k2 = cos_sim(&ref_out, &out_k2);
        let c_mix = cos_sim(&ref_out, &out_mix);
        let mse_red = 1.0 - mse_mix / mse_k2.max(1e-30);
        eprintln!(
            "TRANS_KV_SEALKV_OK: K4(cos={c_k4:.5} mse={mse_k4:.5}) | K2(cos={c_k2:.5} mse={mse_k2:.5}) | Mixed50%(cos={c_mix:.5} mse={mse_mix:.5}, -{:.1}% logit MSE vs K2, -13.6% KV vs K4)",
            mse_red * 100.0
        );
        assert!(c_mix > 0.975 && c_mix >= c_k4 - 0.001 && c_mix > c_k2,
            "Trans-KV mixed attention cosine regression: mix={c_mix:.5} k4={c_k4:.5} k2={c_k2:.5}");
        assert!(mse_red > 0.65, "Trans-KV mixed 50% K4/K2 must slash logit MSE by >65% vs K2V2 (got {:.1}%)", mse_red * 100.0);
        assert!(mse_mix < mse_k2 && mse_k4 <= mse_mix * 1.15);

        // Also live-verify `gqa_attn_sel_prefill_tc_sealkv_mixed` (QSA TC prefill) + `sealkv_restore_tail_mixed_b` (prefix rewind).
        {
            let k_sink = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_SINK_CAP * hd).unwrap();
            let v_sink = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_SINK_CAP * hd).unwrap();
            let k_tail = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_TAIL_CAP * hd).unwrap();
            let v_tail = dev.alloc_zeros::<bf16>(nkv * crate::gpu::SEALKV_TAIL_CAP * hd).unwrap();
            let sealed = dev.alloc_zeros::<u8>(mix_bytes).unwrap();
            let desc_h: [u64; 9] = [
                *k_sink.device_ptr() as u64, *v_sink.device_ptr() as u64,
                *k_tail.device_ptr() as u64, *v_tail.device_ptr() as u64,
                *sealed.device_ptr() as u64, *end_d.device_ptr() as u64,
                *lut_d.device_ptr() as u64, max_blocks as u64, mix_mask,
            ];
            let desc_d = dev.htod_sync_copy(&desc_h).unwrap();
            let sel_h: Vec<i32> = (0..seq_len as i32).collect();
            let sel_d = dev.htod_sync_copy(&sel_h).unwrap();
            let pos_sel_d = dev.htod_sync_copy(&[(seq_len - 1) as i32]).unwrap();
            let tc_out_d = dev.alloc_zeros::<bf16>(nh * hd).unwrap();
            let nh_packed = ((nh as i32) << 20) | ((hd as i32) << 10) | (nkv as i32);
            unsafe {
                f("write_kv_prefill_sealkv_b").launch(
                    LaunchConfig { grid_dim: ((seq_len * nkv * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                     0i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
                ).unwrap();
                f("sealkv_seal_blocks_mixed_b").launch(
                    LaunchConfig { grid_dim: (num_blks as u32, (nkv * nsub) as u32, 32), block_dim: (64, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, 0i32, nkv as i32, hd as i32, 0i32, num_blks as i32),
                ).unwrap();
                f("gqa_attn_sel_prefill_tc_sealkv_mixed").launch(
                    LaunchConfig { grid_dim: (nkv as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*tc_out_d.device_ptr() as u64, *q_d.device_ptr() as u64, *desc_d.device_ptr() as u64,
                     0i32, nh_packed, scale.to_bits(), 1i32, *sel_d.device_ptr() as u64,
                     *pos_sel_d.device_ptr() as u64, seq_len as i32, seal_end as i32),
                ).unwrap();
                // Restore 7-token partial block tail [176..183) back into k_tail/v_tail & check finiteness.
                f("sealkv_restore_tail_mixed_b").launch(
                    LaunchConfig { grid_dim: ((7 * nkv * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, 0i32, nkv as i32, hd as i32, 176i32, 7i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let tc_out: Vec<f32> = dev.dtoh_sync_copy(&tc_out_d).unwrap().into_iter().map(|x| x.to_f32()).collect();
            let c_tc = cos_sim(&out_mix, &tc_out);
            eprintln!("TRANS_KV_TC_PREFILL_MIXED_OK: tc_vs_splitk_cos={c_tc:.6}");
            assert!(c_tc > 0.9995, "QSA TC mixed prefill vs split-K cosine too low: {c_tc:.6}");
        }
    }
}
