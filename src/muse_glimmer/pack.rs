//! `muse_glimmer::pack` — `ShardReader`-backed safetensors reader (`StDir`), tensor census,
//! exact CPU dequantizers, and SM121a host-side layout permutations for BOTH:
//!   - `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`ModelOptMixed`: NVFP4 text/embed/lm_head +
//!     W4A4-capable QAT MLP + MXFP8/NVFP4/BF16 Vision Tower)
//!   - `meta-models/Muse-Glimmer-1.5-30B` (`StockBf16`: 0-ULP `Bf12B32` / raw `Bf16B32` / 4-6 MSE NVFP4)
//! and paired `DFlash2DraftModel` assistants.

use super::config::{MuseDFlash2Config, MuseGlimmerConfig, PackFormat};
use crate::fp4l::pack::{e4m3, Dt, StDir, E2M1};
use crate::io::ShardReader;
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorClass {
    EmbedLmHead,
    Attn,
    Mlp,
    Norms,
    Vision,
}

impl TensorClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::EmbedLmHead => "embed+lm_head",
            Self::Attn => "self_attn",
            Self::Mlp => "mlp",
            Self::Norms => "norms",
            Self::Vision => "vision",
        }
    }
}

pub fn classify_tensor(name: &str) -> TensorClass {
    if name.starts_with("model.vision_") {
        return TensorClass::Vision;
    }
    if name.starts_with("model.language_model.embed_tokens") || name.starts_with("lm_head") {
        return TensorClass::EmbedLmHead;
    }
    if name == "model.language_model.norm.weight" {
        return TensorClass::Norms;
    }
    if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
        if let Some((_ls, tail)) = rest.split_once('.') {
            if tail.contains("layernorm") {
                return TensorClass::Norms;
            }
            if tail.starts_with("self_attn.") {
                return TensorClass::Attn;
            }
            if tail.starts_with("mlp.") {
                return TensorClass::Mlp;
            }
        }
    }
    TensorClass::Norms
}

pub struct MusePack {
    pub dir: std::path::PathBuf,
    pub st: StDir,
    pub cfg: MuseGlimmerConfig,
    pub presliced: bool,
}

impl MusePack {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut cfg = MuseGlimmerConfig::load(dir)?;
        let st = StDir::open(dir).with_context(|| format!("open safetensors in {}", dir.display()))?;
        let _: &ShardReader = &st.reader;
        // Authoritative tensor-presence detection even if config/quantization metadata trimmed on a shard:
        if st.has("lm_head.weight_scale_2")
            || st.has("model.language_model.layers.0.self_attn.q_proj.weight_scale_2")
        {
            cfg.pack_format = PackFormat::ModelOptMixed;
        } else {
            cfg.pack_format = PackFormat::StockBf16;
        }
        let presliced = dir.join(crate::shard_plan::SHARD_FILE).is_file();
        Ok(Self {
            dir: dir.to_path_buf(),
            st,
            cfg,
            presliced,
        })
    }

    pub fn census(&self) -> BTreeMap<TensorClass, (usize, u64)> {
        let mut out: BTreeMap<TensorClass, (usize, u64)> = BTreeMap::new();
        for (name, r) in &self.st.t {
            let cls = classify_tensor(name);
            let e = out.entry(cls).or_default();
            e.0 += 1;
            e.1 += r.len;
        }
        out
    }

    pub fn has(&self, name: &str) -> bool {
        self.st.has(name)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.st.plain_f32(name)
    }

    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let v = self.st.plain_f32(name)?;
        ensure!(!v.is_empty(), "{name}: empty scalar tensor");
        Ok(v[0])
    }

    /// Read any BF16/F16/F32 tensor and convert to BF16 u16 bits, optionally adding a delta offset
    /// (`+1.0` for Muse-Glimmer zero-centered layer norms, `0.0` for standard norms/embeddings).
    pub fn read_bf16_u16_with_offset(&self, name: &str, offset: f32) -> Result<Vec<u16>> {
        let r = self.st.get(name)?;
        if offset == 0.0 && r.dtype == Dt::Bf16 {
            return self.st.read_u16(name);
        }
        let f = self.st.plain_f32(name)?;
        Ok(f.into_iter()
            .map(|v| half::bf16::from_f32(v + offset).to_bits())
            .collect())
    }

    pub fn read_f32_with_offset(&self, name: &str, offset: f32) -> Result<Vec<f32>> {
        let mut f = self.st.plain_f32(name)?;
        if offset != 0.0 {
            for x in &mut f {
                *x += offset;
            }
        }
        Ok(f)
    }

    pub fn read_bf16_u16(&self, name: &str) -> Result<Vec<u16>> {
        self.read_bf16_u16_with_offset(name, 0.0)
    }

    /// Read raw ModelOpt NVFP4 `(codes [N, K/2], scales [N, K/16], gs, N, K)` for `prefix`.
    pub fn read_nvfp4_raw(&self, prefix: &str) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale");
        let gsname = format!("{prefix}.weight_scale_2");
        let wr = self.st.get(&wname)?;
        ensure!(
            wr.dtype == Dt::U8 && wr.shape.len() == 2,
            "{wname}: expected U8 2D, got {:?} {:?}",
            wr.dtype,
            wr.shape
        );
        let (n, k2) = (wr.shape[0], wr.shape[1]);
        let k = k2 * 2;
        let sr = self.st.get(&sname)?;
        ensure!(
            sr.dtype == Dt::F8e4m3 && sr.shape == [n, k / 16],
            "{sname}: expected F8_E4M3 [{n}, {}], got {:?} {:?}",
            k / 16,
            sr.dtype,
            sr.shape
        );
        let codes = self.st.raw(&wname)?;
        let scales = self.st.raw(&sname)?;
        let gs = self.read_scalar_f32(&gsname)?;
        Ok((codes, scales, gs, n, k))
    }

    /// Read raw ModelOpt MXFP8 `(codes [N, K] E4M3, scales [N, K/32] E8M0, N, K)` for `prefix`.
    pub fn read_mxfp8_raw(&self, prefix: &str) -> Result<(Vec<u8>, Vec<u8>, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale_inv");
        let wr = self.st.get(&wname)?;
        ensure!(
            wr.dtype == Dt::F8e4m3 && wr.shape.len() == 2,
            "{wname}: expected F8_E4M3 2D, got {:?} {:?}",
            wr.dtype,
            wr.shape
        );
        let (n, k) = (wr.shape[0], wr.shape[1]);
        ensure!(k % 32 == 0, "{wname}: K={k} must be a multiple of 32 for MXFP8");
        let sr = self.st.get(&sname)?;
        ensure!(
            sr.dtype == Dt::U8 && sr.shape == [n, k / 32],
            "{sname}: expected U8 [{n}, {}], got {:?} {:?}",
            k / 32,
            sr.dtype,
            sr.shape
        );
        let codes = self.st.raw(&wname)?;
        let scales = self.st.raw(&sname)?;
        Ok((codes, scales, n, k))
    }

    /// Read optional static activation `input_scale` for QAT W4A4 projections (`None` if absent).
    pub fn read_input_scale(&self, prefix: &str) -> Result<Option<f32>> {
        let iname = format!("{prefix}.input_scale");
        if !self.has(&iname) {
            return Ok(None);
        }
        Ok(Some(self.read_scalar_f32(&iname)?))
    }

    /// Read any 2D linear/embedding projection `prefix` (NVFP4, MXFP8, or BF16/F16/F32) and dequantize to `f32 [N, K]`.
    pub fn read_linear_f32(&self, prefix: &str) -> Result<(Vec<f32>, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let wr = self.st.get(&wname)?;
        ensure!(wr.shape.len() == 2, "{wname}: expected 2D, got {:?}", wr.shape);
        match wr.dtype {
            Dt::Bf16 | Dt::F16 | Dt::F32 => {
                let (n, k) = (wr.shape[0], wr.shape[1]);
                Ok((self.read_f32(&wname)?, n, k))
            }
            Dt::U8 => {
                let (codes, scales, gs, n, k) = self.read_nvfp4_raw(prefix)?;
                Ok((dequant_nvfp4(&codes, &scales, gs, n, k)?, n, k))
            }
            Dt::F8e4m3 => {
                let (codes, scales, n, k) = self.read_mxfp8_raw(prefix)?;
                Ok((dequant_mxfp8(&codes, &scales, n, k)?, n, k))
            }
            other => bail!("muse_glimmer pack: unsupported linear dtype {other:?} for {wname}"),
        }
    }
}

pub struct MuseDFlash2Pack {
    pub dir: std::path::PathBuf,
    pub st: StDir,
    pub cfg: MuseDFlash2Config,
}

impl MuseDFlash2Pack {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut cfg = MuseDFlash2Config::load(dir)?;
        let st = StDir::open(dir).with_context(|| format!("open assistant safetensors in {}", dir.display()))?;
        let _: &ShardReader = &st.reader;
        if st.has("fc.weight_scale_2") || st.has("layers.0.self_attn.q_proj.weight_scale_2") {
            cfg.pack_format = PackFormat::ModelOptMixed;
        } else {
            cfg.pack_format = PackFormat::StockBf16;
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            st,
            cfg,
        })
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.st.plain_f32(name)
    }

    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let v = self.st.plain_f32(name)?;
        ensure!(!v.is_empty(), "{name}: empty scalar tensor");
        Ok(v[0])
    }

    pub fn read_bf16_u16(&self, name: &str) -> Result<Vec<u16>> {
        let r = self.st.get(name)?;
        match r.dtype {
            Dt::Bf16 => self.st.read_u16(name),
            Dt::F32 | Dt::F16 => Ok(self
                .st
                .plain_f32(name)?
                .into_iter()
                .map(|x| half::bf16::from_f32(x).to_bits())
                .collect()),
            other => bail!("muse_glimmer df2 pack: read_bf16_u16({name}) unexpected dtype {other:?}"),
        }
    }

    pub fn read_nvfp4_raw(&self, prefix: &str) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale");
        let gsname = format!("{prefix}.weight_scale_2");
        let wr = self.st.get(&wname)?;
        ensure!(
            wr.dtype == Dt::U8 && wr.shape.len() == 2,
            "{wname}: expected U8 2D, got {:?} {:?}",
            wr.dtype,
            wr.shape
        );
        let (n, k2) = (wr.shape[0], wr.shape[1]);
        let k = k2 * 2;
        let sr = self.st.get(&sname)?;
        ensure!(
            sr.dtype == Dt::F8e4m3 && sr.shape == [n, k / 16],
            "{sname}: expected F8_E4M3 [{n}, {}], got {:?} {:?}",
            k / 16,
            sr.dtype,
            sr.shape
        );
        let codes = self.st.raw(&wname)?;
        let scales = self.st.raw(&sname)?;
        let gs = self.read_scalar_f32(&gsname)?;
        Ok((codes, scales, gs, n, k))
    }
}

#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        return f32::NAN;
    }
    f32::from_bits((b as u32) << 23)
}

pub fn dequant_mxfp8(codes: &[u8], scales: &[u8], n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(
        k % 32 == 0 && codes.len() == n * k && scales.len() == n * (k / 32),
        "dequant_mxfp8 shape mismatch [{n}][{k}]"
    );
    let mut out = vec![0.0f32; n * k];
    let k32 = k / 32;
    for r in 0..n {
        for g in 0..k32 {
            let sc = e8m0_to_f32(scales[r * k32 + g]);
            let base = r * k + g * 32;
            for j in 0..32 {
                out[base + j] = e4m3(codes[base + j]) * sc;
            }
        }
    }
    Ok(out)
}

pub fn dequant_nvfp4(codes: &[u8], scales: &[u8], scale2: f32, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(
        k % 16 == 0 && codes.len() == n * (k / 2) && scales.len() == n * (k / 16),
        "dequant_nvfp4 shape mismatch [{n}][{k}]"
    );
    let mut out = vec![0.0f32; n * k];
    let k2 = k / 2;
    let k16 = k / 16;
    for r in 0..n {
        for g in 0..k16 {
            let sc = e4m3(scales[r * k16 + g]) * scale2;
            let dst = r * k + g * 16;
            let src = r * k2 + g * 8;
            for j in 0..8 {
                let b = codes[src + j];
                out[dst + 2 * j] = E2M1[(b & 0x0F) as usize] * sc;
                out[dst + 2 * j + 1] = E2M1[(b >> 4) as usize] * sc;
            }
        }
    }
    Ok(out)
}

/// Slice `[r0, r0 + rn)` rows of a row-major `[N, row_bytes]` buffer.
pub fn slice_rows<T: Copy>(src: &[T], r0: usize, rn: usize, row_len: usize) -> Vec<T> {
    src[r0 * row_len..(r0 + rn) * row_len].to_vec()
}

/// Slice `[c0, c1)` columns of a row-major `[n, cols]` buffer.
pub fn slice_cols_2d<T: Copy>(src: &[T], n: usize, cols: usize, c0: usize, c1: usize) -> Vec<T> {
    let w = c1 - c0;
    let mut out = Vec::with_capacity(n * w);
    for r in 0..n {
        let base = r * cols;
        out.extend_from_slice(&src[base + c0..base + c1]);
    }
    out
}

/// Interleave `gate` `[ni, row_len]` and `up` `[ni, row_len]` into 16-row tiles `[2*ni, row_len]`:
/// rows `0..7` = `gate[8t..8t+7]`, rows `8..15` = `up[8t..8t+7]`.
pub fn pair_gate_up_tiles<T: Copy + Default>(gate: &[T], up: &[T], ni: usize, row_len: usize) -> Vec<T> {
    assert!(ni % 8 == 0 && gate.len() == ni * row_len && up.len() == ni * row_len);
    let mut out = vec![T::default(); 2 * ni * row_len];
    for t in 0..(ni / 8) {
        let src = t * 8 * row_len;
        let dst = t * 16 * row_len;
        out[dst..dst + 8 * row_len].copy_from_slice(&gate[src..src + 8 * row_len]);
        out[dst + 8 * row_len..dst + 16 * row_len].copy_from_slice(&up[src..src + 8 * row_len]);
    }
    out
}

/// NVFP4 "F128" (+ optional 64-k half-block) MMA fragment permutation matching `mg_nv4_gemm*`.
pub fn nv4_frag_into(codes: &[u8], scales: &[u8], n: usize, k: usize, w: &mut [u8], sc: &mut [u8]) {
    assert!(
        n % 16 == 0
            && k % 64 == 0
            && codes.len() == n * k / 2
            && scales.len() == n * k / 16
            && w.len() == codes.len()
            && sc.len() == scales.len()
    );
    let (kb, has_64, k2, k16) = (k / 128, ((k & 64) != 0) as usize, k / 2, k / 16);
    let w_stride = kb * 1024 + has_64 * 512;
    let s_stride = kb * 128 + has_64 * 64;
    for t in 0..(n / 16) {
        let tw = t * w_stride;
        let ts = t * s_stride;
        for h in 0..2 {
            for gid in 0..8 {
                let row = 16 * t + 8 * h + gid;
                for b in 0..kb {
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        for s2 in 0..2 {
                            let o = tw + b * 1024 + h * 512 + lane * 16 + s2 * 8;
                            let i = row * k2 + 64 * b + 32 * s2 + 8 * tig;
                            w[o..o + 8].copy_from_slice(&codes[i..i + 8]);
                            sc[ts + b * 128 + lane * 4 + 2 * h + s2] =
                                scales[row * k16 + 8 * b + 4 * s2 + tig];
                        }
                    }
                }
                if has_64 != 0 {
                    let woff = kb * 1024;
                    let soff = kb * 128;
                    let k_byte = kb * 64;
                    let k_grp = kb * 8;
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let o = tw + woff + h * 256 + lane * 8;
                        let i = row * k2 + k_byte + 8 * tig;
                        w[o..o + 8].copy_from_slice(&codes[i..i + 8]);
                        sc[ts + soff + lane * 2 + h] = scales[row * k16 + k_grp + tig];
                    }
                }
            }
        }
    }
}

/// Raw B32 BF16 permutation (`1024 B` per `16 x 32` tile) matching `mg_bf16_b32_*`.
pub fn b32_pack_bf16(bits: &[u16], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(bits.len(), n * k);
    assert_eq!(k % 32, 0);
    let nt = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut out = vec![0u8; nt * g_cnt * 1024];
    for t in 0..nt {
        for g in 0..g_cnt {
            let base = (t * g_cnt + g) * 1024;
            for h in 0..2 {
                for gid in 0..8 {
                    let row = t * 16 + h * 8 + gid;
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let dst = base + h * 512 + lane * 16;
                        if row < n {
                            let src = row * k + g * 32 + tig * 8;
                            for j in 0..8 {
                                let b = bits[src + j].to_le_bytes();
                                out[dst + 2 * j] = b[0];
                                out[dst + 2 * j + 1] = b[1];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Quantize a BF16 `[N, K]` matrix into 4/6-MSE NVFP4 `(packed_codes, e4m3_scales, gs)` on load.
pub fn quantize_bf16_to_nvfp4(bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(bits.len(), n * k);
    assert_eq!(k % 16, 0);
    let f32s: Vec<f32> = bits.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(16);
    crate::quant::quantize_nvfp4_46mse(&f32s, n, k, th)
}

/// OCP MXFP8 (`F8_E4M3` + `ue8m0` block-32) fragment permutation matching `mg_vit_mx8_gemm`.
pub fn mx8_frag_into(codes: &[u8], scales: &[u8], n: usize, k: usize, w: &mut [u8], sc: &mut [u8]) {
    assert!(
        n % 16 == 0
            && k % 32 == 0
            && codes.len() == n * k
            && scales.len() == n * k / 32
            && w.len() == codes.len()
            && sc.len() == scales.len()
    );
    let kb = k / 64;
    let has_32 = ((k & 32) != 0) as usize;
    let w_stride = kb * 1024 + has_32 * 512;
    let s_stride = kb * 32 + has_32 * 16;
    for t in 0..(n / 16) {
        let tw = t * w_stride;
        let ts = t * s_stride;
        for rr in 0..16 {
            let row = 16 * t + rr;
            let (h, gid) = (rr >> 3, rr & 7);
            let src = &codes[row * k..(row + 1) * k];
            let ssrc = &scales[row * (k / 32)..(row + 1) * (k / 32)];
            for b in 0..kb {
                for gs in 0..2 {
                    for tig in 0..4 {
                        let o = tw + b * 1024 + h * 512 + (gid * 4 + tig) * 16 + gs * 8;
                        let i = 64 * b + 32 * gs + 8 * tig;
                        w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                    }
                    sc[ts + b * 32 + (gid >> 1) * 8 + h * 4 + (gid & 1) * 2 + gs] =
                        ssrc[2 * b + gs];
                }
            }
            if has_32 != 0 {
                for tig in 0..4 {
                    let o = tw + kb * 1024 + h * 256 + (gid * 4 + tig) * 8;
                    let i = 64 * kb + 8 * tig;
                    w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                }
                sc[ts + kb * 32 + (gid >> 1) * 4 + h * 2 + (gid & 1)] = ssrc[2 * kb];
            }
        }
    }
}

/// Native SM121a W4A4 OMMA (`mma.sync.aligned.m16n8k64`) layout directly from row-major NVFP4 bytes.
pub fn nv4_omma_pack(codes: &[u8], scales: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    crate::mxfp4::repack_nvfp4_omma_raw(codes, scales, n, k)
}
