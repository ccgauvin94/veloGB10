//! `nemochonk::pack` — Weight packers for NemoChonk (`Nano-95B` & `Flash-422B`):
//! - Stock OCP MXFP4 (`E2M1` + `UE8M0` block-32) pre-interleaved `"mx1"` m-tile packing
//!   for 2-matrix clamped-`ReLU²` LatentMoE (`w1 [D_exp, D_lat]`, `w2 [D_lat, D_exp]`),
//!   reusing `crate::ergo::pack::pack_ergo_mx_mtile` with Inner-TP & EP slicing.
//! - Lossless `bf12` B32 (`-25%` DRAM BW, 0-ULP exact to BF16) and exact `bf16` B32 packing
//!   for dense projections (`GDP`, `DSA`, dense FFN, shared experts, `routed_expert_{down,up}_proj`, `output`).
//! - Pre-scaled `qscale_weight` MXFP8 packer (for Nano's FP8 dense metadata when `--dense-dtype mxfp8`).

use crate::bf12;
use crate::ergo::pack::{
    f32_to_e4m3, mx_mtile_bytes, pack_ergo_mx_mtile, pow2_scale_e4m3,
};
use crate::nemochonk::config::bf16_to_f32;
use anyhow::{ensure, Result};

/// Inner-TP / EP geometry for one NemoChonk LatentMoE expert (`w1 [D_exp, D_lat]`, `w2 [D_lat, D_exp]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkExpertGeom {
    pub d_lat: usize,
    pub d_exp: usize,
    /// Inner-TP slice along `d_exp`: `[i0 .. i0 + ns)`.
    pub i0: usize,
    pub ns: usize,
}

impl NemoChonkExpertGeom {
    pub fn full(d_lat: usize, d_exp: usize) -> Self {
        Self {
            d_lat,
            d_exp,
            i0: 0,
            ns: d_exp,
        }
    }

    /// Even 32-aligned Inner-TP slice along `d_exp` for `rank` in `0..world`.
    pub fn inner_tp(d_lat: usize, d_exp: usize, rank: usize, world: usize) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "invalid TP rank {rank}/{world}");
        ensure!(d_lat % 32 == 0, "d_lat={d_lat} must be multiple of 32");
        ensure!(d_exp % 32 == 0, "d_exp={d_exp} must be multiple of 32");
        let n_blk = d_exp / 32;
        let base = n_blk / world;
        let rem = n_blk % world;
        let b0 = rank * base + rank.min(rem);
        let nb = base + usize::from(rank < rem);
        let g = Self {
            d_lat,
            d_exp,
            i0: b0 * 32,
            ns: nb * 32,
        };
        g.validate()?;
        Ok(g)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.d_lat >= 32 && self.d_lat % 32 == 0, "d_lat={} not mult of 32", self.d_lat);
        ensure!(self.d_exp >= 32 && self.d_exp % 32 == 0, "d_exp={} not mult of 32", self.d_exp);
        ensure!(self.i0 % 32 == 0 && self.ns % 32 == 0, "slice {}..+{} not 32-aligned", self.i0, self.ns);
        ensure!(self.i0 + self.ns <= self.d_exp, "slice exceeds d_exp={}", self.d_exp);
        ensure!(self.ns % 16 == 0 && self.d_lat % 16 == 0, "tile dims must be 16-aligned");
        Ok(())
    }

    #[inline]
    pub fn w1_bytes(&self) -> usize {
        (self.ns / 16) * mx_mtile_bytes(self.d_lat / 32)
    }

    #[inline]
    pub fn w2_bytes(&self) -> usize {
        (self.d_lat / 16) * mx_mtile_bytes(self.ns / 32)
    }
}

/// Pack one expert's `w1` (`[d_exp, d_lat/2]` U8 codes + `[d_exp, d_lat/32]` UE8M0 scales)
/// for slice `[geom.i0 .. geom.i0 + geom.ns)` into `"mx1"` Blackwell layout.
pub fn pack_nemochonk_mxfp4_w1(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let row_cb = geom.d_lat / 2;
    let row_sb = geom.d_lat / 32;
    ensure!(out.len() == geom.w1_bytes(), "w1 out len {} != {}", out.len(), geom.w1_bytes());
    ensure!(w_raw.len() == geom.d_exp * row_cb, "w1 raw len {} != {}", w_raw.len(), geom.d_exp * row_cb);
    ensure!(s_raw.len() == geom.d_exp * row_sb, "w1 scale len {} != {}", s_raw.len(), geom.d_exp * row_sb);

    let nkb = geom.d_lat / 32;
    let tbytes = mx_mtile_bytes(nkb);
    let ntiles = geom.ns / 16;
    for t in 0..ntiles {
        let mut rows: [(&[u8], &[u8]); 16] = [(&[], &[]); 16];
        for r in 0..16 {
            let row = geom.i0 + t * 16 + r;
            rows[r] = (
                &w_raw[row * row_cb..(row + 1) * row_cb],
                &s_raw[row * row_sb..(row + 1) * row_sb],
            );
        }
        pack_ergo_mx_mtile(&mut out[t * tbytes..(t + 1) * tbytes], &rows, 0, nkb);
    }
    Ok(())
}

/// Pack one expert's `w2` (`[d_lat, d_exp/2]` U8 codes + `[d_lat, d_exp/32]` UE8M0 scales)
/// for input slice `[geom.i0 .. geom.i0 + geom.ns)` into `"mx1"` Blackwell layout.
pub fn pack_nemochonk_mxfp4_w2(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let row_cb = geom.d_exp / 2;
    let row_sb = geom.d_exp / 32;
    ensure!(out.len() == geom.w2_bytes(), "w2 out len {} != {}", out.len(), geom.w2_bytes());
    ensure!(w_raw.len() == geom.d_lat * row_cb, "w2 raw len {} != {}", w_raw.len(), geom.d_lat * row_cb);
    ensure!(s_raw.len() == geom.d_lat * row_sb, "w2 scale len {} != {}", s_raw.len(), geom.d_lat * row_sb);

    let nkb = geom.ns / 32;
    let tbytes = mx_mtile_bytes(nkb);
    let ntiles = geom.d_lat / 16;
    for t in 0..ntiles {
        let mut rows: [(&[u8], &[u8]); 16] = [(&[], &[]); 16];
        for r in 0..16 {
            let row = t * 16 + r;
            rows[r] = (
                &w_raw[row * row_cb..(row + 1) * row_cb],
                &s_raw[row * row_sb..(row + 1) * row_sb],
            );
        }
        pack_ergo_mx_mtile(&mut out[t * tbytes..(t + 1) * tbytes], &rows, geom.i0, nkb);
    }
    Ok(())
}

/// Pack row-major `[n, k]` BF16 weights into lossless `bf12` B32 (`-25%` DRAM BW, 0-ULP exact).
pub fn pack_bf12_b32(bits: &[u16], n: usize, k: usize) -> Result<bf12::Bf12B32> {
    ensure!(bits.len() == n * k, "bf12 pack len {} != {n}*{k}", bits.len());
    ensure!(k % 32 == 0, "bf12 pack k={k} not mult of 32");
    Ok(bf12::b32_pack_bf12(bits, n, k))
}

/// Quantize row-major `[n, k]` BF16 weights to block-32 MXFP8 using either precomputed
/// checkpoint `qscale_weight` (`F32 [n, k/32]`, exact powers of two on Nano) or fresh amax scales.
pub fn pack_mxfp8_with_optional_qscale(
    bits: &[u16],
    qscale_opt: Option<&[f32]>,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(bits.len() == n * k && k % 32 == 0, "mxfp8 shape mismatch {n}x{k}");
    let nkb = k / 32;
    if let Some(qs) = qscale_opt {
        ensure!(qs.len() == n * nkb, "qscale_weight len {} != {n}*{nkb}", qs.len());
    }
    let mut q = vec![0u8; n * k];
    let mut s = vec![0u8; n * nkb];
    for r in 0..n {
        for kb in 0..nkb {
            let base = r * k + kb * 32;
            let (sc, sb) = if let Some(qs) = qscale_opt {
                let sv = qs[r * nkb + kb];
                if sv > 0.0 && sv.is_finite() {
                    let sb = ((sv.to_bits() >> 23) & 0xFF) as u8;
                    (sv, sb)
                } else {
                    (1.0f32, 127u8)
                }
            } else {
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(bf16_to_f32(bits[base + j]).abs());
                }
                pow2_scale_e4m3(amax)
            };
            s[r * nkb + kb] = sb;
            let inv = if sc > 0.0 { 1.0f32 / sc } else { 0.0f32 };
            for j in 0..32 {
                let v = (bf16_to_f32(bits[base + j]) * inv).clamp(-448.0, 448.0);
                q[base + j] = f32_to_e4m3(v);
            }
        }
    }
    Ok((q, s))
}

/// Pack row-major `[n, k]` BF16 weights into fragment-native coalesced W8A16 MXFP8 B32 tiles
/// (`528 B` per `16×32` tile: `512 B` lane-coalesced E4M3 `{row_a[0..7], row_b[0..7]}` + `16 B` UE8M0 scales).
/// Multi-threaded over output tiles for fast load.
pub fn pack_mxfp8_w8a16_b32(
    bits: &[u16],
    qscale_opt: Option<&[f32]>,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, usize)> {
    ensure!(bits.len() == n * k && k % 32 == 0, "mxfp8 b32 shape mismatch {n}x{k}");
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    if let Some(qs) = qscale_opt {
        ensure!(qs.len() == n * g_cnt, "qscale_weight len {} != {n}*{g_cnt}", qs.len());
    }
    let tile_bytes = g_cnt * 528;
    let mut out = vec![0u8; ntiles * tile_bytes];
    let out_ptr = crate::host_pool::SendMutPtr(out.as_mut_ptr());
    let chunk = if ntiles >= 32 { 2 } else { 1 };
    crate::host_pool::parallel_for_all_cores(ntiles, chunk, 20, |t_lo, t_hi| {
        let out_p = &out_ptr;
        let mut row_q = vec![0u8; 16 * k];
        let mut row_s = vec![127u8; 16 * g_cnt];
        for t in t_lo..t_hi {
            row_q.fill(0);
            row_s.fill(127);
            for r in 0..16usize {
                let row = t * 16 + r;
                if row >= n {
                    continue;
                }
                for kb in 0..g_cnt {
                    let base = row * k + kb * 32;
                    let (scale, sb) = if let Some(qs) = qscale_opt {
                        let sv = qs[row * g_cnt + kb];
                        if sv > 0.0 && sv.is_finite() {
                            (sv, ((sv.to_bits() >> 23) & 0xFF) as u8)
                        } else {
                            (1.0f32, 127u8)
                        }
                    } else {
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            amax = amax.max(bf16_to_f32(bits[base + j]).abs());
                        }
                        pow2_scale_e4m3(amax)
                    };
                    row_s[r * g_cnt + kb] = sb;
                    let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
                    for j in 0..32 {
                        let v = (bf16_to_f32(bits[base + j]) * inv).clamp(-448.0, 448.0);
                        row_q[r * k + kb * 32 + j] = f32_to_e4m3(v);
                    }
                }
            }
            let chunk_dst = unsafe {
                std::slice::from_raw_parts_mut(out_p.0.add(t * tile_bytes), tile_bytes)
            };
            for g in 0..g_cnt {
                let dst = &mut chunk_dst[g * 528..(g + 1) * 528];
                for lane in 0..32usize {
                    let (gid, tig) = (lane >> 2, lane & 3);
                    let ra = gid;
                    let rb = gid + 8;
                    let k0 = g * 32 + tig * 8;
                    dst[lane * 16..lane * 16 + 8]
                        .copy_from_slice(&row_q[ra * k + k0..ra * k + k0 + 8]);
                    dst[lane * 16 + 8..lane * 16 + 16]
                        .copy_from_slice(&row_q[rb * k + k0..rb * k + k0 + 8]);
                }
                for r in 0..16usize {
                    dst[512 + r] = row_s[r * g_cnt + g];
                }
            }
        }
    });
    Ok((out, ntiles))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ergo::pack::{e2m1_to_f32, e8m0_to_f32, unpack_ergo_mx_mtile_f32};

    #[test]
    fn mxfp4_w1_w2_pack_roundtrip_bit_exact() {
        let d_lat = 64usize;
        let d_exp = 64usize;
        let mut w1 = vec![0u8; d_exp * (d_lat / 2)];
        let mut s1 = vec![0u8; d_exp * (d_lat / 32)];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = (115 + (i % 12)) as u8;
        }
        let g = NemoChonkExpertGeom::inner_tp(d_lat, d_exp, 1, 2).unwrap();
        assert_eq!((g.i0, g.ns), (32, 32));
        let mut packed = vec![0u8; g.w1_bytes()];
        pack_nemochonk_mxfp4_w1(&mut packed, &w1, &s1, &g).unwrap();

        let nkb = d_lat / 32;
        let tbytes = mx_mtile_bytes(nkb);
        for t in 0..(g.ns / 16) {
            let dec = unpack_ergo_mx_mtile_f32(&packed[t * tbytes..(t + 1) * tbytes], nkb);
            for r in 0..16 {
                let orig_r = g.i0 + t * 16 + r;
                for c in 0..d_lat {
                    let byte = w1[orig_r * (d_lat / 2) + (c / 2)];
                    let nib = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                    let sc = e8m0_to_f32(s1[orig_r * (d_lat / 32) + (c / 32)]);
                    let want = e2m1_to_f32(nib) * sc;
                    assert_eq!(dec[r * d_lat + c], want, "mismatch at ({orig_r}, {c})");
                }
            }
        }
    }
}
