//! DSV4.1 `Asym-TFQ5` (`VeloQ1`: `PWV5-2048` + `TFP5` v5) variable-rate routed-expert backend.
//!
//! - Heterogeneous per-expert & per-projection `rate_x2 in {3, 4, 5, 6, 7, 8}` (`1.5..4.0 bpw`).
//! - 1.000x load-balanced `ExpertSplit::Inner` across ALL 6 TP worlds (`TP=1, 2, 3, 4, 6, 8`),
//!   including non-uniform rotated per-expert block counts at `TP=4` (`5/4`) and `TP=8` (`3/2`).
//! - Decode / Verify (`rows <= 32`): 0-ULP batch-invariant FP16 TC `m16n8k16`, CUDA-graph safe,
//!   identical for `temperature == 0` and `temperature > 0`.
//! - Wide Prefill (`rows > 32`): chunked 2x-rate Blackwell `kind::mxf8f6f4` FP8 TC narrow + wide.
//! - Zero-disk-copy Velo-Fabric TP shipping via [`D41Tfp5SliceGenSource`] and 2 MiB `VmmArena`
//!   weight slab backing (`ST-PTX-001`).

pub mod io;
pub mod launch;

pub use io::{
    census_tfq5_layer, from_tfq5_tier, load_tfq5_layer, tfq5_layer_path, D41PwV5Gpu,
    D41Tfp5SliceGenSource, D41Tfq5Layer, Tfq5LayerCensus,
};
pub use launch::{prefetch_tier, scratch_bytes, FNS};

use super::{
    Accum, Act, BackendKind, DenseWeight, DevPtr, Dsv41Weights, Launch, MoeWeight, Route, RowClass,
    Scratch,
};
use crate::dsv41::census::LinearFormat;
use anyhow::{bail, Result};

/// Overwriting MoE launch (`y = routed_sum`, used by `tp::fwd::ffn_core` before adding the shared expert).
pub fn moe_overwrite(
    l: &Launch,
    w: &MoeWeight,
    x: &Act,
    r: &Route,
    y: &Act,
    s: Scratch,
) -> Result<RowClass> {
    launch::moe(l, w, x, r, y, false, s)
}

pub struct Tfq5Weights;

impl Dsv41Weights for Tfq5Weights {
    fn kind(&self) -> BackendKind {
        BackendKind::Tfq5
    }

    fn describe(&self) -> &'static str {
        "variable-rate Asym-TFQ5 (PWV5-2048 + TFP5 v5, 1.5-4.0 bpw) routed experts with FP16 decode & Blackwell FP8 TC wide prefill"
    }

    fn holds(&self, f: &LinearFormat) -> bool {
        matches!(f, LinearFormat::Tfq5 { .. })
    }

    fn scratch_bytes(&self, _w: &DenseWeight, _rows: usize) -> usize {
        0
    }

    fn dense(
        &self,
        _l: &Launch,
        w: &DenseWeight,
        _x: &Act,
        _y: &Act,
        _a: Accum,
        _s: Scratch,
    ) -> Result<RowClass> {
        bail!(
            "dsv41 tfq5 backend does not serve dense linear {} (format {})",
            w.key,
            w.format.label()
        )
    }

    fn moe(
        &self,
        l: &Launch,
        w: &MoeWeight,
        x: &Act,
        r: &Route,
        y: &Act,
        s: Scratch,
    ) -> Result<RowClass> {
        launch::moe(l, w, x, r, y, true, s)
    }

    fn gather(
        &self,
        _l: &Launch,
        w: &DenseWeight,
        _ids: DevPtr,
        _rows: usize,
        _o: &Act,
    ) -> Result<()> {
        bail!("dsv41 tfq5 backend does not serve embedding gather {}", w.key)
    }

    fn logits(
        &self,
        _l: &Launch,
        w: &DenseWeight,
        _x: &Act,
        _o: &Act,
        _s: Scratch,
    ) -> Result<RowClass> {
        bail!("dsv41 tfq5 backend does not serve LM head logits {}", w.key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::weights::tfq5::io::oracle::{
        eval_synth_expert_f64, synth_expert, write_synth_tfp5,
    };
    use crate::ergo::tfq5::Tfq5Tables;
    use crate::shard_plan::GenSource;
    use std::path::PathBuf;

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "d41_tfq5_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn d41_tfq5_slice_gen_source_exact_size_and_roundtrip() {
        let dir = tmp_dir("slice");
        let hidden = 512usize;
        let inter = 2304usize; // 18 blocks of 128 — exact dsv41 moe_inter!
        let n_exp = 12usize;
        let rates: [[u32; 3]; 6] = [
            [3, 4, 5],
            [4, 4, 5],
            [5, 5, 6],
            [6, 6, 7],
            [7, 7, 8],
            [8, 6, 4],
        ];
        let experts: Vec<_> = (0..n_exp)
            .map(|e| synth_expert(hidden, inter, rates[e % rates.len()], 1000 + e as u64))
            .collect();
        let src_path = dir.join("moe_L00.tffp5");
        write_synth_tfp5(&src_path, hidden, inter, &experts).unwrap();

        let info = census_tfq5_layer(&dir, 0, 40, n_exp, hidden, inter)
            .unwrap()
            .expect("census layer 0");
        assert!(!info.is_presliced);
        assert_eq!((info.min_rate_x2, info.max_rate_x2), (3, 8));

        for world in [1usize, 2, 3, 4, 6, 8] {
            let mut sum_nblk = vec![0usize; n_exp];
            for rank in 0..world {
                let gen = D41Tfp5SliceGenSource::new(&info, world, rank).unwrap();
                let mut buf = Vec::new();
                gen.write_to(&mut buf).unwrap();
                assert_eq!(
                    buf.len() as u64,
                    gen.size(),
                    "world={world} rank={rank}: written size != predicted size"
                );
                assert_eq!(gen.size(), info.rank_slice_file_bytes(world, rank));
                let h1 = gen.hash().unwrap();
                let h2 = gen.hash().unwrap();
                assert_eq!(h1, h2);
                assert_eq!(h1.len(), 64);

                let rdir = dir.join(format!("w{world}_r{rank}"));
                std::fs::create_dir_all(&rdir).unwrap();
                std::fs::write(rdir.join("moe_L00.tffp5"), &buf).unwrap();
                let rinfo = census_tfq5_layer(&rdir, 0, 40, n_exp, hidden, inter)
                    .unwrap()
                    .expect("sliced census");
                assert!(rinfo.is_presliced);
                for e in 0..n_exp {
                    sum_nblk[e] += rinfo.expert_nblk[e] as usize;
                }
            }
            for e in 0..n_exp {
                assert_eq!(
                    sum_nblk[e],
                    inter / 128,
                    "world={world} expert={e}: sliced blocks do not partition 18 blocks"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn rel_l2_and_cos(got: &[f32], want: &[f64]) -> (f64, f64) {
        assert_eq!(got.len(), want.len());
        let (mut err2, mut ref2, mut dot, mut got2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want.iter()) {
            let gf = g as f64;
            let d = gf - w;
            err2 += d * d;
            ref2 += w * w;
            got2 += gf * gf;
            dot += gf * w;
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        let cos = dot / (got2.sqrt() * ref2.sqrt()).max(1e-30);
        (rel, cos)
    }

    /// On-silicon GPU parity test covering:
    ///   - All 6 heterogeneous rates `{3, 4, 5, 6, 7, 8}`
    ///   - Clamped SwiGLU (`limit = 10.0`) + `routed_scaling_factor = 1.5`
    ///   - Decode (`M = 1, 6, 24, 32`) vs exact CPU FP64 oracle
    ///   - 0-ULP bit-exact batch invariance (`M = 1` == row 0 of `M = 6, 24, 32`)
    ///   - Wide Blackwell FP8 TC prefill (`M = 64`, exercising both narrow <= 16 & wide >= 17 tiles)
    ///   - `accumulate = true` vs `accumulate = false`
    ///   - Non-uniform rotated `ExpertSplit::Inner` at `TP = 4 (5/4)` and `TP = 8 (3/2)` via BOTH
    ///     direct slicing and `D41Tfp5SliceGenSource` pre-sliced files!
    #[test]
    #[ignore = "GPU"]
    fn d41_tfq5_gpu_decode_wide_batch_invariance_and_tp_parity() {
        use crate::dsv41::fwd::dev::{bf16, f32a, Gpu};
        use crate::vmm_arena::VmmArena;

        let dir = tmp_dir("gpu_parity");
        let hidden = 512usize;
        let inter = 2304usize; // exact dsv41 18 blocks of 128
        let n_exp = 12usize;
        let top_k = 6usize;
        let limit = 10.0f32;
        let rows_max = 64usize;

        let rates: [[u32; 3]; 6] = [
            [3, 4, 5],
            [4, 5, 6],
            [5, 6, 7],
            [6, 7, 8],
            [7, 8, 3],
            [8, 3, 4],
        ];
        let experts: Vec<_> = (0..n_exp)
            .map(|e| synth_expert(hidden, inter, rates[e % rates.len()], 0xD410 + e as u64))
            .collect();
        let src_path = dir.join("moe_L00.tffp5");
        write_synth_tfp5(&src_path, hidden, inter, &experts).unwrap();
        let (tables, pw_bytes) = Tfq5Tables::synthetic();
        std::fs::write(dir.join("pw_v5_tables.bin"), &pw_bytes).unwrap();

        // Deterministic inputs (BF16-rounded so GPU and FP64 oracle see bit-identical x)
        let mut x_bf16 = vec![0u16; rows_max * hidden];
        let mut x_f64 = vec![0.0f64; rows_max * hidden];
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..x_bf16.len() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (((st >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0;
            let b = half::bf16::from_f32(u * 1.25);
            x_bf16[i] = b.to_bits();
            x_f64[i] = b.to_f64();
        }

        // Skewed routing so at M=64 experts 0..5 hit wide tiles (len >= 17) while 6..11 hit narrow tiles (len <= 16)!
        let mut topk_ids = vec![0i32; rows_max * top_k];
        let mut topk_w = vec![0.0f32; rows_max * top_k];
        for r in 0..rows_max {
            let slots: [i32; 6] = if r < 40 {
                // Intentionally unsorted expert IDs to exercise deterministic ascending-ID combine!
                [4, 0, 5, 2, 1, 3]
            } else {
                [11, 6, 9, 7, 10, 8]
            };
            let mut sum = 0.0f32;
            let mut raw_w = [0.0f32; 6];
            for k in 0..top_k {
                raw_w[k] = 0.2 + 0.1 * ((r + k) % 5) as f32;
                sum += raw_w[k];
            }
            for k in 0..top_k {
                topk_ids[r * top_k + k] = slots[k];
                // Includes dsv41 routed_scaling_factor = 1.5
                topk_w[r * top_k + k] = (raw_w[k] / sum) * 1.5;
            }
        }

        // Exact FP64 CPU reference for all 64 rows
        let mut ref_y = vec![0.0f64; rows_max * hidden];
        for r in 0..rows_max {
            let xr = &x_f64[r * hidden..(r + 1) * hidden];
            for k in 0..top_k {
                let eid = topk_ids[r * top_k + k] as usize;
                let rw = topk_w[r * top_k + k] as f64;
                let ey = eval_synth_expert_f64(&experts[eid], xr, hidden, inter, limit as f64, &tables.lut_f32);
                for c in 0..hidden {
                    ref_y[r * hidden + c] += ey[c] * rw;
                }
            }
        }

        let g = Gpu::new().expect("GPU 0");
        let pw = D41PwV5Gpu::load(&g, &dir).unwrap();
        let vmm = VmmArena::new(&g.dev).ok();

        let d_x = g.buf(x_bf16.len() * 2).unwrap();
        g.h2d(d_x.ptr(), bytemuck::cast_slice(&x_bf16)).unwrap();
        let d_ids = g.buf(topk_ids.len() * 4).unwrap();
        g.h2d(d_ids.ptr(), bytemuck::cast_slice(&topk_ids)).unwrap();
        let d_w = g.buf(topk_w.len() * 4).unwrap();
        g.h2d(d_w.ptr(), bytemuck::cast_slice(&topk_w)).unwrap();

        // ---- 1. TP=1: decode (M=1, 6, 24, 32), batch invariance, wide FP8 (M=64), accumulate ----
        let lay1 = load_tfq5_layer(&g, &src_path, 0, 1, 0, n_exp, hidden, inter, pw.clone(), vmm.as_ref()).unwrap();
        let mw1 = MoeWeight {
            layer: 0,
            n_experts: n_exp,
            local: 0..n_exp,
            top_k,
            dim: hidden,
            inter,
            swiglu_limit: limit,
            experts: Vec::new(),
            tfq5: Some(lay1),
        };
        let scr_sz = scratch_bytes(&mw1, 32).max(scratch_bytes(&mw1, rows_max));
        let d_scr = g.buf(scr_sz).unwrap();
        let d_y = g.buf(rows_max * hidden * 4).unwrap();
        let scr = Scratch { ptr: DevPtr(d_scr.ptr()), bytes: d_scr.bytes };
        let route = Route { ids: DevPtr(d_ids.ptr()), weights: DevPtr(d_w.ptr()), top_k };

        // M=1 decode
        let cls1 = moe_overwrite(&g.l(), &mw1, &bf16(d_x.ptr(), 1, hidden, hidden), &route, &f32a(d_y.ptr(), 1, hidden, hidden), scr).unwrap();
        assert_eq!(cls1, RowClass::Gemv);
        let y_m1: Vec<f32> = g.down(d_y.ptr(), hidden).unwrap();
        let (rel1, cos1) = rel_l2_and_cos(&y_m1, &ref_y[..hidden]);
        eprintln!("[tfq5 TP=1 M=1]  rel_l2={rel1:.6} cos={cos1:.7}");
        assert!(rel1 < 2e-3 && cos1 > 0.99999, "TP=1 M=1 parity failed: rel={rel1} cos={cos1}");

        // M=6, 24, 32 decode/verify: exact parity + 0-ULP bit-exact batch invariance on row 0!
        for &m in &[6usize, 24, 32] {
            let cls = moe_overwrite(&g.l(), &mw1, &bf16(d_x.ptr(), m, hidden, hidden), &route, &f32a(d_y.ptr(), m, hidden, hidden), scr).unwrap();
            assert_eq!(cls, RowClass::Coop);
            let ym: Vec<f32> = g.down(d_y.ptr(), m * hidden).unwrap();
            let (rel, cos) = rel_l2_and_cos(&ym, &ref_y[..m * hidden]);
            eprintln!("[tfq5 TP=1 M={m:2}] rel_l2={rel:.6} cos={cos:.7}");
            assert!(rel < 2e-3 && cos > 0.99999, "TP=1 M={m} parity failed: rel={rel} cos={cos}");
            for c in 0..hidden {
                assert_eq!(
                    ym[c].to_bits(),
                    y_m1[c].to_bits(),
                    "batch invariance violated at M={m} col={c}: got {} vs M=1 {}",
                    ym[c],
                    y_m1[c]
                );
            }
        }

        // Accumulate=true check (`Dsv41Weights::moe`): starting from y_m1, adding y_m1 gives 2*y_m1
        let y_seed: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.01 - 2.5).collect();
        g.h2d(d_y.ptr(), bytemuck::cast_slice(&y_seed)).unwrap();
        let b = Tfq5Weights;
        b.moe(&g.l(), &mw1, &bf16(d_x.ptr(), 1, hidden, hidden), &route, &f32a(d_y.ptr(), 1, hidden, hidden), scr).unwrap();
        let y_acc: Vec<f32> = g.down(d_y.ptr(), hidden).unwrap();
        for c in 0..hidden {
            let exp = y_seed[c] + y_m1[c];
            assert!((y_acc[c] - exp).abs() < 1e-5, "accumulate=true mismatch col={c}: {} != {exp}", y_acc[c]);
        }

        // M=64 wide Blackwell FP8 TC prefill (exercises BOTH narrow len<=16 and wide len>=17 tiles!)
        let cls64 = moe_overwrite(&g.l(), &mw1, &bf16(d_x.ptr(), rows_max, hidden, hidden), &route, &f32a(d_y.ptr(), rows_max, hidden, hidden), scr).unwrap();
        assert_eq!(cls64, RowClass::Wide);
        let y_m64: Vec<f32> = g.down(d_y.ptr(), rows_max * hidden).unwrap();
        let (rel64, cos64) = rel_l2_and_cos(&y_m64, &ref_y);
        let (rel_w, cos_w) = rel_l2_and_cos(&y_m64[..40 * hidden], &ref_y[..40 * hidden]);
        let (rel_n, cos_n) = rel_l2_and_cos(&y_m64[40 * hidden..], &ref_y[40 * hidden..]);
        eprintln!("[tfq5 TP=1 M=64 FP8] all: rel_l2={rel64:.6} cos={cos64:.7} | wide(0..40): rel={rel_w:.6} cos={cos_w:.7} | narrow(40..64): rel={rel_n:.6} cos={cos_n:.7}");
        assert!(rel64 < 0.08 && cos64 > 0.996, "TP=1 M=64 FP8 parity failed: rel={rel64} cos={cos64}");
        assert!(rel_w < 0.08 && cos_w > 0.996, "TP=1 M=64 FP8 wide-tile parity failed: rel={rel_w} cos={cos_w}");
        assert!(rel_n < 0.08 && cos_n > 0.996, "TP=1 M=64 FP8 narrow-tile parity failed: rel={rel_n} cos={cos_n}");

        // ---- 2. Non-uniform rotated Inner-TP=4 (5/4 blocks) & TP=8 (3/2 blocks) via GenSource ----
        let info = census_tfq5_layer(&dir, 0, 40, n_exp, hidden, inter).unwrap().unwrap();
        for world in [4usize, 8] {
            let m_test = 6usize;
            let mut sum_direct = vec![0.0f32; m_test * hidden];
            let mut sum_shipped = vec![0.0f32; m_test * hidden];
            for rank in 0..world {
                // Direct slice from full pack
                let lay_d = load_tfq5_layer(&g, &src_path, 0, world, rank, n_exp, hidden, inter, pw.clone(), None).unwrap();
                let mw_d = MoeWeight {
                    layer: 0, n_experts: n_exp, local: 0..n_exp, top_k, dim: hidden, inter,
                    swiglu_limit: limit, experts: Vec::new(), tfq5: Some(lay_d),
                };
                moe_overwrite(&g.l(), &mw_d, &bf16(d_x.ptr(), m_test, hidden, hidden), &route, &f32a(d_y.ptr(), m_test, hidden, hidden), scr).unwrap();
                let yr_d: Vec<f32> = g.down(d_y.ptr(), m_test * hidden).unwrap();
                for i in 0..sum_direct.len() { sum_direct[i] += yr_d[i]; }

                // Shipped pre-sliced file from D41Tfp5SliceGenSource
                let gen = D41Tfp5SliceGenSource::new(&info, world, rank).unwrap();
                let mut bytes = Vec::new();
                gen.write_to(&mut bytes).unwrap();
                let spath = dir.join(format!("ship_w{world}_r{rank}.tffp5"));
                std::fs::write(&spath, &bytes).unwrap();
                let lay_s = load_tfq5_layer(&g, &spath, 0, world, rank, n_exp, hidden, inter, pw.clone(), None).unwrap();
                let mw_s = MoeWeight {
                    layer: 0, n_experts: n_exp, local: 0..n_exp, top_k, dim: hidden, inter,
                    swiglu_limit: limit, experts: Vec::new(), tfq5: Some(lay_s),
                };
                moe_overwrite(&g.l(), &mw_s, &bf16(d_x.ptr(), m_test, hidden, hidden), &route, &f32a(d_y.ptr(), m_test, hidden, hidden), scr).unwrap();
                let yr_s: Vec<f32> = g.down(d_y.ptr(), m_test * hidden).unwrap();
                // Direct slice vs shipped pre-sliced file MUST be 0-ULP bit-identical!
                for i in 0..yr_d.len() {
                    assert_eq!(yr_d[i].to_bits(), yr_s[i].to_bits(), "TP={world} r={rank} direct != shipped at idx={i}");
                    sum_shipped[i] += yr_s[i];
                }
            }
            let (rel_tp, cos_tp) = rel_l2_and_cos(&sum_shipped, &ref_y[..m_test * hidden]);
            eprintln!("[tfq5 TP={world} (rotated non-uniform) M={m_test}] rel_l2={rel_tp:.6} cos={cos_tp:.7}");
            assert!(rel_tp < 2e-3 && cos_tp > 0.99999, "TP={world} sum parity failed: rel={rel_tp} cos={cos_tp}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
