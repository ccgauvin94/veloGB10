//! Mistral 5 Nano consolidated-checkpoint reader + device weight binder.
//!
//! Layout: `consolidated.safetensors.index.json` + `consolidated-0000N-of-0000M.safetensors`
//! (`params.json`, `tekken.json`). Trunk weights are loaded as BF16 (validation/exact mode);
//! routed experts stay quantized on device (MXFP4 or NVFP4). The Pixtral vision tower is loaded
//! on TP1 and on the TP2 head (rank 0) only; the TP2 node's shard excludes vision tensors.

use super::config::*;
use super::tp::shard::TpGeom;
use super::gpu::{DevBuf, Gpu};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dt {
    F32,
    Bf16,
    U8,
    F8E4M3,
    Other(String),
}

#[derive(Clone, Debug)]
struct TensorMeta {
    shard: usize,
    dtype: Dt,
    shape: Vec<usize>,
    offset: u64,
    nbytes: usize,
}

struct Shard {
    name: String,
    #[allow(dead_code)]
    path: PathBuf,
}

pub struct PackReader {
    reader: crate::exl3::ShardReader,
    shards: Vec<Shard>,
    tensors: HashMap<String, TensorMeta>,
    /// `gb10_shard.json` when `dir` is a shipped per-rank shard dir (None for a source pack).
    pub shard_info: Option<crate::shard_plan::ShardInfo>,
    /// True when `shard_info` is a Mistral5 shard with a non-empty `presliced` list.
    pub presliced: bool,
    /// Distributed tensor names whose file shape/bytes are already this rank's local slice
    /// (ships smaller than the full logical tensor). Loaders skip host slicing for these names.
    presliced_names: HashSet<String>,
}

fn parse_dtype(s: &str) -> Dt {
    match s {
        "F32" => Dt::F32,
        "BF16" => Dt::Bf16,
        "U8" => Dt::U8,
        "F8_E4M3" => Dt::F8E4M3,
        other => Dt::Other(other.to_string()),
    }
}

impl PackReader {
    pub fn open(dir: &Path) -> Result<Self> {
        let index_raw = std::fs::read_to_string(dir.join("consolidated.safetensors.index.json"))
            .with_context(|| format!("read {}/consolidated.safetensors.index.json", dir.display()))?;
        let index: serde_json::Value = serde_json::from_str(&index_raw).context("parse index")?;
        let weight_map = index
            .get("weight_map")
            .and_then(|x| x.as_object())
            .context("index weight_map missing")?;
        let mut files: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        files.sort();
        let mut shards = Vec::new();
        let mut tensors = HashMap::new();
        // IOURING1: the shared ShardReader (sequential fadvise + io_uring read-ahead once
        // traffic passes 4 MiB, UMA-sized 512 MiB window) reads the pack; evict_all() drops
        // the page cache once the load is done so weights do not double-count on unified memory.
        let reader = crate::exl3::ShardReader::with_window(
            &dir.to_string_lossy(),
            crate::exl3::PREFETCH_WINDOW_UMA,
        );
        for (si, fname) in files.iter().enumerate() {
            let path = dir.join(fname);
            let len_buf = reader
                .read_bytes_at(fname, 0, 8, "header len")
                .with_context(|| format!("read header len {fname}"))?;
            let hlen = u64::from_le_bytes(len_buf[..8].try_into().unwrap()) as usize;
            let hbuf = reader
                .read_bytes_at(fname, 8, hlen, "header")
                .with_context(|| format!("read header {fname}"))?;
            let header: serde_json::Value =
                serde_json::from_slice(&hbuf).with_context(|| format!("parse header {fname}"))?;
            let obj = header.as_object().context("safetensors header not an object")?;
            let data_start = 8u64 + hlen as u64;
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = parse_dtype(meta.get("dtype").and_then(|x| x.as_str()).unwrap_or(""));
                let shape: Vec<usize> = meta
                    .get("shape")
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default();
                let offsets = meta
                    .get("data_offsets")
                    .and_then(|x| x.as_array())
                    .context("missing data_offsets")?;
                let begin = offsets[0].as_u64().context("bad data_offsets[0]")?;
                let end = offsets[1].as_u64().context("bad data_offsets[1]")?;
                tensors.insert(
                    name.clone(),
                    TensorMeta {
                        shard: si,
                        dtype,
                        shape,
                        offset: data_start + begin,
                        nbytes: (end - begin) as usize,
                    },
                );
            }
            shards.push(Shard { name: fname.clone(), path });
        }
        let shard_info = crate::shard_plan::read_shard_info(dir)?;
        let presliced_names: HashSet<String> = match &shard_info {
            Some(info) if info.format == crate::shard_plan::ShardFormat::Mistral5.name() => {
                info.presliced.iter().cloned().collect()
            }
            _ => HashSet::new(),
        };
        let presliced = !presliced_names.is_empty();
        Ok(Self { reader, shards, tensors, shard_info, presliced, presliced_names })
    }

    fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    /// True when `name` is shipped in this rank's already-local pre-sliced shape/bytes.
    pub fn is_presliced(&self, name: &str) -> bool {
        self.presliced_names.contains(name)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.meta(name)?.shape)
    }

    pub fn nbytes(&self, name: &str) -> Result<usize> {
        Ok(self.meta(name)?.nbytes)
    }

    /// Read a full tensor into `dst` (must match byte length).
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let m = self.meta(name)?;
        ensure!(
            m.nbytes == dst.len(),
            "tensor {name}: size {} != dst {}",
            m.nbytes,
            dst.len()
        );
        self.reader
            .read_exact_into(dst, &self.shards[m.shard].name, m.offset, name)
            .with_context(|| format!("read tensor {name}"))
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let m = self.meta(name)?;
        self.reader
            .read_bytes_at(&self.shards[m.shard].name, m.offset, m.nbytes, name)
            .with_context(|| format!("read tensor {name}"))
    }

    /// Stop read-ahead threads and drop the shards' page-cache pages once loading is done.
    pub fn evict_all(&self) {
        self.reader.evict_all();
    }

    pub fn read_bf16_raw(&self, name: &str) -> Result<Vec<u8>> {
        let m = self.meta(name)?;
        ensure!(m.dtype == Dt::Bf16, "tensor {name}: expected BF16, got {:?}", m.dtype);
        self.read_raw(name)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = self.read_raw(name)?;
        match m.dtype {
            Dt::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            Dt::Bf16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            ref d => bail!("tensor {name}: cannot read {d:?} as f32"),
        }
    }
}

// -----------------------------------------------------------------------------
// Device weight structures
// -----------------------------------------------------------------------------

pub struct MatBf16 {
    pub buf: DevBuf,
    pub n: usize,
    pub k: usize,
    pub lbf12_sm: DevBuf,
    pub lbf12_ec: DevBuf,
    pub lbf12_eb: DevBuf,
}
impl MatBf16 {
    pub fn ptr(&self) -> u64 {
        self.buf.ptr
    }
    pub fn has_lbf12(&self) -> bool {
        self.lbf12_sm.ptr != 0 && self.lbf12_ec.ptr != 0 && self.lbf12_eb.ptr != 0
    }
}

pub struct MxFp8Mat {
    pub codes: DevBuf,
    pub scales: DevBuf,
    pub n: usize,
    pub k: usize,
}
impl MxFp8Mat {
    pub fn codes_ptr(&self) -> u64 { self.codes.ptr }
    pub fn scales_ptr(&self) -> u64 { self.scales.ptr }
}

pub struct Nv4Mat {
    pub codes: DevBuf,
    pub scales: DevBuf,
    pub s2: DevBuf,
    pub n: usize,
    pub k: usize,
}
impl Nv4Mat {
    pub fn codes_ptr(&self) -> u64 { self.codes.ptr }
    pub fn scales_ptr(&self) -> u64 { self.scales.ptr }
    pub fn s2_ptr(&self) -> u64 { self.s2.ptr }
}

pub struct MatW {
    pub bf16: MatBf16,
    pub mx8: Option<MxFp8Mat>,
    pub nv4: Option<Nv4Mat>,
    /// Optional full-row NVFP4 global scale (amax/(448*6)) for column-sharded
    /// matrices whose local `bf16` K slice differs from the full row. Consumed
    /// (taken) by `quantize_mat_nv4`.
    pub nv4_s2_hint: Option<Vec<f32>>,
}
impl MatW {
    pub fn ptr(&self) -> u64 { self.bf16.ptr() }
    pub fn n(&self) -> usize { self.bf16.n }
    pub fn k(&self) -> usize { self.bf16.k }
}

pub struct VecF32 {
    pub buf: DevBuf,
    pub len: usize,
}
impl VecF32 {
    pub fn ptr(&self) -> u64 {
        self.buf.ptr
    }
}

pub struct ConnW {
    pub read_logit: VecF32,
    pub write_logit: VecF32,
    pub retention_logit: VecF32,
}

pub struct GdpW {
    pub wqkv_gate: MatW,
    pub w_decay_beta: MatBf16,
    pub conv: VecF32,
    pub a_log: VecF32,
    pub dt_bias: VecF32,
    pub o_norm: VecF32,
    pub wo: MatW,
}

pub struct DsaW {
    pub qkv: MatW,
    pub wo: MatW,
    pub idx_q_norm_w: VecF32,
    pub idx_q_norm_b: VecF32,
    pub idx_wq_b: MatW,
    pub idx_kw: MatBf16,
    pub idx_k_norm_w: VecF32,
    pub idx_k_norm_b: VecF32,
}

pub struct DenseFfnW {
    pub w1: MatW,
    pub w2: MatW,
}

pub struct ExpertsW {
    pub mx4: bool,
    pub w1: DevBuf,
    pub w1_scale: DevBuf,
    pub w1_s2: DevBuf,
    pub w2: DevBuf,
    pub w2_scale: DevBuf,
    pub w2_s2: DevBuf,
    /// Column-major W2 shadow for activation-sparse decode (empty when disabled).
    pub w2_col: DevBuf,
    pub w2_col_scale: DevBuf,
    pub w2_live: DevBuf,
}
impl ExpertsW {
    pub fn has_sparse_w2(&self) -> bool {
        self.w2_col.ptr != 0 && self.w2_col_scale.ptr != 0 && self.w2_live.ptr != 0
    }
}

pub struct MoeW {
    pub shortcut_read_logit: VecF32,
    pub shortcut_norm: VecF32,
    pub gate: MatBf16,
    pub router_biases: VecF32,
    pub router_biases_host: Vec<f32>,
    pub down_proj: MatBf16,
    pub latent_norm: VecF32,
    pub up_proj: MatBf16,
    pub shared_w1: MatW,
    pub shared_w2: MatW,
    pub experts: ExpertsW,
}

pub struct MtpW {
    pub norm_e: VecF32,
    pub norm_h: VecF32,
    pub final_norm: VecF32,
    pub mtp_linear: MatW,
    pub attn_norm: VecF32,
    pub ffn_norm: VecF32,
    pub dsa: DsaW,
    pub moe: MoeW,
}

pub enum FfnW {
    None,
    Dense(DenseFfnW),
    Moe(MoeW),
}

pub enum MixerW {
    Gdp(GdpW),
    Dsa(DsaW),
}

pub struct BlockW {
    pub spec: BlockSpec,
    pub attn_conn: ConnW,
    pub attn_norm: VecF32,
    pub mixer: MixerW,
    pub ffn_conn: ConnW,
    pub ffn_norm: VecF32,
    pub ffn: FfnW,
}

pub struct Weights {
    pub blocks: Vec<BlockW>,
    pub readout_logit: VecF32,
    pub final_norm: VecF32,
    pub lm_head: MatW,
    pub lm_head_draft: Option<Nv4Mat>,
    pub embed: MatBf16,
    pub mtp: Option<MtpW>,
    /// Pixtral vision tower (TP1 / TP2 head only; None on the TP2 node or text-only packs).
    pub vision: Option<super::vision::tower::VisionWeights>,
    pub cfg: Mistral5Config,
}

fn upload_mat(gpu: &Gpu, data: &[u8], n: usize, k: usize, name: &str) -> Result<MatBf16> {
    ensure!(data.len() == n * k * 2, "{name}: expected {} bytes, got {}", n * k * 2, data.len());
    let buf = gpu.alloc_named(data.len(), name)?;
    gpu.htod(buf.ptr, data)?;
    gpu.sync()?;
    Ok(MatBf16 {
        buf,
        n,
        k,
        lbf12_sm: DevBuf::empty(),
        lbf12_ec: DevBuf::empty(),
        lbf12_eb: DevBuf::empty(),
    })
}

fn lbf12_enabled() -> bool {
    crate::mistral5::opt_bool("MISTRAL5_LBF12", true)
}

/// Upload a BF16 matrix and, when enabled, also build its bit-exact LBF12
/// packed shadow (used by the T <= 8 decode GEMV path).
fn upload_mat_lbf12(
    gpu: &Gpu,
    data: &[u8],
    n: usize,
    k: usize,
    name: &str,
) -> Result<MatBf16> {
    let mut m = upload_mat(gpu, data, n, k, name)?;
    if lbf12_enabled() && k % 32 == 0 {
        let sm = gpu.alloc_named(n * k, &format!("{name}_lbf12_sm"))?;
        let ec = gpu.alloc_named(n * (k / 2), &format!("{name}_lbf12_ec"))?;
        let eb = gpu.alloc_named(n * (k / 32), &format!("{name}_lbf12_eb"))?;
        gpu.pack_bf16_lbf12(m.buf.ptr, n, k, sm.ptr, ec.ptr, eb.ptr)?;
        gpu.sync()?;
        m.lbf12_sm = sm;
        m.lbf12_ec = ec;
        m.lbf12_eb = eb;
    }
    Ok(m)
}

fn mx8_enabled() -> bool {
    crate::mistral5::opt_var("MISTRAL5_DENSE").map(|v| v != "bf16").unwrap_or(true)
}

fn read_optional_qscale(reader: &PackReader, names: &[String], expected: usize) -> Result<Option<Vec<f32>>> {
    let mut out = Vec::new();
    for n in names {
        if !reader.has(n) {
            return Ok(None);
        }
        out.extend_from_slice(&reader.read_f32(n)?);
    }
    if out.len() != expected {
        bail!("qscale concat length {} != {expected} for {names:?}", out.len());
    }
    Ok(Some(out))
}

fn upload_mat_mx(
    gpu: &Gpu,
    data: &[u8],
    n: usize,
    k: usize,
    qscale: Option<&[f32]>,
    name: &str,
) -> Result<MatW> {
    upload_mat_mx_with_s2(gpu, data, n, k, qscale, name, None)
}

fn upload_mat_mx_with_s2(
    gpu: &Gpu,
    data: &[u8],
    n: usize,
    k: usize,
    qscale: Option<&[f32]>,
    name: &str,
    s2_hint: Option<Vec<f32>>,
) -> Result<MatW> {
    if let Some(h) = &s2_hint {
        ensure!(h.len() == n, "{name}: nv4 s2 hint len {} != {n}", h.len());
    }
    let bf16 = upload_mat(gpu, data, n, k, name)?;
    if !mx8_enabled() {
        return Ok(MatW { bf16, mx8: None, nv4: None, nv4_s2_hint: s2_hint });
    }
    ensure!(k % 32 == 0, "{name}: MXFP8 gemv/quant needs K % 32 == 0 (K={k})");
    let codes = gpu.alloc_named(n * k, &format!("{name}_mx8"))?;
    let scales = gpu.alloc_named((n * k / 32).max(64), &format!("{name}_mx8s"))?;
    if let Some(qs) = qscale {
        ensure!(qs.len() == n * k / 32, "{name}: qscale len {} != {}", qs.len(), n * k / 32);
        let qbuf = gpu.alloc_named(qs.len() * 4, &format!("{name}_qs"))?;
        gpu.htod_f32(qbuf.ptr, qs)?;
        gpu.sync()?;
        gpu.quant_mxfp8_qscale(bf16.ptr(), qbuf.ptr, codes.ptr, scales.ptr, n, k)?;
        gpu.sync()?;
        drop(qbuf);
    } else {
        gpu.quant_mxfp8_auto(bf16.ptr(), codes.ptr, scales.ptr, n, k)?;
        gpu.sync()?;
    }
    Ok(MatW { bf16, mx8: Some(MxFp8Mat { codes, scales, n, k }), nv4: None, nv4_s2_hint: s2_hint })
}

fn quantize_src_nv4(
    gpu: &Gpu,
    src: u64,
    n: usize,
    k: usize,
    name: &str,
    s2_override: Option<&[f32]>,
) -> Result<Nv4Mat> {
    ensure!(k % 16 == 0, "{name}: NVFP4 needs K % 16 == 0");
    if let Some(s2o) = s2_override {
        ensure!(s2o.len() == n, "{name}: nv4 s2 override len {} != {n}", s2o.len());
    }
    let codes = gpu.alloc_named(n * (k / 2), &format!("{name}_nv4"))?;
    let scales = gpu.alloc_named(n * (k / 16), &format!("{name}_nv4s"))?;
    let s2 = gpu.alloc_named(n * 4, &format!("{name}_nv4s2"))?;
    let s2_in_buf = match s2_override {
        Some(s2o) => {
            let b = gpu.alloc_named(n * 4, &format!("{name}_nv4s2in"))?;
            gpu.htod_f32(b.ptr, s2o)?;
            gpu.sync()?;
            Some(b)
        }
        None => None,
    };
    let s2_in_ptr = s2_in_buf.as_ref().map(|b| b.ptr).unwrap_or(0);
    gpu.quant_nvfp4(src, codes.ptr, scales.ptr, s2.ptr, n, k, s2_in_ptr)?;
    gpu.sync()?;
    drop(s2_in_buf);
    Ok(Nv4Mat { codes, scales, s2, n, k })
}

fn quantize_mat_nv4(gpu: &Gpu, mat: &mut MatW, name: &str) -> Result<()> {
    let hint = mat.nv4_s2_hint.take();
    if mat.nv4.is_some() {
        return Ok(());
    }
    let n = mat.bf16.n;
    let k = mat.bf16.k;
    ensure!(k % 16 == 0, "{name}: NVFP4 needs K % 16 == 0");
    if let Some(h) = &hint {
        ensure!(h.len() == n, "{name}: nv4 s2 hint len {} != {n}", h.len());
    }
    let codes = gpu.alloc_named(n * (k / 2), &format!("{name}_nv4"))?;
    let scales = gpu.alloc_named(n * (k / 16), &format!("{name}_nv4s"))?;
    let s2 = gpu.alloc_named(n * 4, &format!("{name}_nv4s2"))?;
    let s2_in_buf = match hint.as_deref() {
        Some(h) => {
            let b = gpu.alloc_named(n * 4, &format!("{name}_nv4s2in"))?;
            gpu.htod_f32(b.ptr, h)?;
            gpu.sync()?;
            Some(b)
        }
        None => None,
    };
    let s2_in_ptr = s2_in_buf.as_ref().map(|b| b.ptr).unwrap_or(0);
    gpu.quant_nvfp4(mat.bf16.ptr(), codes.ptr, scales.ptr, s2.ptr, n, k, s2_in_ptr)?;
    gpu.sync()?;
    drop(s2_in_buf);
    drop(hint);
    mat.nv4 = Some(Nv4Mat { codes, scales, s2, n, k });
    Ok(())
}

/// Compute per-row NVFP4 global scale `amax/(448*6)` from a row-major BF16
/// little-endian matrix (`raw.len() == nrows * kcols * 2`). Matches the
/// device kernel's amax reduction; all-zero rows yield 0.0.
fn nv4_row_s2_from_bf16(raw: &[u8], nrows: usize, kcols: usize, name: &str) -> Result<Vec<f32>> {
    ensure!(
        raw.len() == nrows * kcols * 2,
        "{name}: expected {} bytes, got {}",
        nrows * kcols * 2,
        raw.len()
    );
    let inv = 1.0f32 / (448.0f32 * 6.0f32);
    let row_b = kcols * 2;
    let mut out = Vec::with_capacity(nrows);
    for r in 0..nrows {
        let row = &raw[r * row_b..(r + 1) * row_b];
        let mut amax = 0.0f32;
        for c in row.chunks_exact(2) {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            let f = f32::from_bits((bits as u32) << 16);
            amax = amax.max(f.abs());
        }
        out.push(amax * inv);
    }
    Ok(out)
}

fn upload_f32(gpu: &Gpu, data: &[f32], name: &str) -> Result<VecF32> {
    let buf = gpu.alloc_named(data.len() * 4, name)?;
    gpu.htod_f32(buf.ptr, data)?;
    gpu.sync()?;
    Ok(VecF32 { buf, len: data.len() })
}

fn concat_bf16(reader: &PackReader, names: &[&str], out: &mut Vec<u8>) -> Result<()> {
    for n in names {
        out.extend_from_slice(&reader.read_bf16_raw(n)?);
    }
    Ok(())
}

fn read_f32_vec(reader: &PackReader, name: &str) -> Result<Vec<f32>> {
    reader.read_f32(name).with_context(|| format!("read f32 {name}"))
}

fn slice_rows_bytes(raw: &[u8], row_bytes: usize, r0: usize, nrows: usize) -> Vec<u8> {
    let mut out = vec![0u8; nrows * row_bytes];
    out.copy_from_slice(&raw[r0 * row_bytes..(r0 + nrows) * row_bytes]);
    out
}

fn slice_cols_bytes(raw: &[u8], nrows: usize, row_bytes: usize, byte_off: usize, width: usize) -> Vec<u8> {
    let mut out = vec![0u8; nrows * width];
    for r in 0..nrows {
        let src = r * row_bytes + byte_off;
        out[r * width..(r + 1) * width].copy_from_slice(&raw[src..src + width]);
    }
    out
}

fn slice_rows_f32(qs: &[f32], cols: usize, r0: usize, nrows: usize) -> Vec<f32> {
    qs[r0 * cols..(r0 + nrows) * cols].to_vec()
}

fn slice_cols_f32(qs: &[f32], nrows: usize, cols_full: usize, c0: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nrows * cols];
    for r in 0..nrows {
        out[r * cols..(r + 1) * cols].copy_from_slice(&qs[r * cols_full + c0..r * cols_full + c0 + cols]);
    }
    out
}

// -----------------------------------------------------------------------------
// Presliced-aware row/column split helpers
//
// In a pre-sliced shard dir (`gb10_shard.json` lists the tensor in
// `presliced`) the file already holds this rank's local row/column slice, so
// the split helpers validate the local length and return it unchanged. In a
// whole-pack/source or safe-layout shard dir (name NOT listed) they validate
// and slice the full tensor exactly as before.
// -----------------------------------------------------------------------------

fn split_rows_bytes(
    raw: Vec<u8>,
    name: &str,
    row_bytes: usize,
    r0: usize,
    nrows: usize,
    presliced: bool,
) -> Result<Vec<u8>> {
    ensure!(row_bytes > 0, "{name}: zero row bytes");
    let want = nrows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("{name}: row slice size overflow ({nrows} x {row_bytes})"))?;
    if presliced {
        ensure!(
            raw.len() == want,
            "{name}: pre-sliced bytes {} != expected local {} ({nrows} rows x {row_bytes})",
            raw.len(),
            want
        );
        return Ok(raw);
    }
    ensure!(
        raw.len() % row_bytes == 0,
        "{name}: bytes {} not divisible by row bytes {row_bytes}",
        raw.len()
    );
    let full_rows = raw.len() / row_bytes;
    let end = r0
        .checked_add(nrows)
        .ok_or_else(|| anyhow!("{name}: row slice overflow"))?;
    ensure!(
        end <= full_rows,
        "{name}: row slice {r0}..{end} exceeds full tensor shape ({full_rows} rows)"
    );
    if r0 == 0 && nrows == full_rows {
        return Ok(raw);
    }
    Ok(slice_rows_bytes(&raw, row_bytes, r0, nrows))
}

fn split_cols_bytes(
    raw: Vec<u8>,
    name: &str,
    nrows: usize,
    full_row_bytes: usize,
    byte_off: usize,
    width: usize,
    presliced: bool,
) -> Result<Vec<u8>> {
    let want = nrows
        .checked_mul(width)
        .ok_or_else(|| anyhow!("{name}: column slice size overflow ({nrows} x {width})"))?;
    if presliced {
        ensure!(
            raw.len() == want,
            "{name}: pre-sliced bytes {} != expected local {} ({nrows} rows x {width})",
            raw.len(),
            want
        );
        return Ok(raw);
    }
    let full = nrows
        .checked_mul(full_row_bytes)
        .ok_or_else(|| anyhow!("{name}: full tensor size overflow"))?;
    ensure!(
        raw.len() == full,
        "{name}: bytes {} != expected full {} ({nrows} rows x {full_row_bytes} bytes/row)",
        raw.len(),
        full
    );
    ensure!(
        width <= full_row_bytes && byte_off <= full_row_bytes - width,
        "{name}: column slice byte_off {byte_off} + width {width} exceeds full row {full_row_bytes}"
    );
    if byte_off == 0 && width == full_row_bytes {
        return Ok(raw);
    }
    Ok(slice_cols_bytes(&raw, nrows, full_row_bytes, byte_off, width))
}

fn split_rows_f32(
    vals: Vec<f32>,
    name: &str,
    row_elems: usize,
    r0: usize,
    nrows: usize,
    presliced: bool,
) -> Result<Vec<f32>> {
    ensure!(row_elems > 0, "{name}: zero row elements");
    let want = nrows
        .checked_mul(row_elems)
        .ok_or_else(|| anyhow!("{name}: row slice size overflow"))?;
    if presliced {
        ensure!(
            vals.len() == want,
            "{name}: pre-sliced length {} != expected local {} ({nrows} rows x {row_elems})",
            vals.len(),
            want
        );
        return Ok(vals);
    }
    ensure!(
        vals.len() % row_elems == 0,
        "{name}: length {} not divisible by row elements {row_elems}",
        vals.len()
    );
    let full_rows = vals.len() / row_elems;
    let end = r0
        .checked_add(nrows)
        .ok_or_else(|| anyhow!("{name}: row slice overflow"))?;
    ensure!(
        end <= full_rows,
        "{name}: row slice {r0}..{end} exceeds full tensor shape ({full_rows} rows)"
    );
    if r0 == 0 && nrows == full_rows {
        return Ok(vals);
    }
    Ok(slice_rows_f32(&vals, row_elems, r0, nrows))
}

fn split_cols_f32(
    vals: Vec<f32>,
    name: &str,
    nrows: usize,
    full_cols: usize,
    c0: usize,
    cols: usize,
    presliced: bool,
) -> Result<Vec<f32>> {
    let want = nrows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("{name}: column slice size overflow"))?;
    if presliced {
        ensure!(
            vals.len() == want,
            "{name}: pre-sliced length {} != expected local {} ({nrows} rows x {cols})",
            vals.len(),
            want
        );
        return Ok(vals);
    }
    let full = nrows
        .checked_mul(full_cols)
        .ok_or_else(|| anyhow!("{name}: full tensor size overflow"))?;
    ensure!(
        vals.len() == full,
        "{name}: length {} != expected full {} ({nrows} rows x {full_cols})",
        vals.len(),
        full
    );
    ensure!(
        cols <= full_cols && c0 <= full_cols - cols,
        "{name}: column slice {c0}..{} exceeds full row {full_cols}",
        c0.saturating_add(cols)
    );
    if c0 == 0 && cols == full_cols {
        return Ok(vals);
    }
    Ok(slice_cols_f32(&vals, nrows, full_cols, c0, cols))
}

fn read_bf16_rows(
    reader: &PackReader,
    name: &str,
    row_bytes: usize,
    r0: usize,
    nrows: usize,
) -> Result<Vec<u8>> {
    let raw = reader.read_bf16_raw(name)?;
    split_rows_bytes(raw, name, row_bytes, r0, nrows, reader.is_presliced(name))
}

fn read_bf16_cols(
    reader: &PackReader,
    name: &str,
    nrows: usize,
    full_row_bytes: usize,
    byte_off: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let raw = reader.read_bf16_raw(name)?;
    split_cols_bytes(
        raw,
        name,
        nrows,
        full_row_bytes,
        byte_off,
        width,
        reader.is_presliced(name),
    )
}

fn read_f32_rows(
    reader: &PackReader,
    name: &str,
    row_elems: usize,
    r0: usize,
    nrows: usize,
) -> Result<Vec<f32>> {
    let vals = reader.read_f32(name)?;
    split_rows_f32(vals, name, row_elems, r0, nrows, reader.is_presliced(name))
}

fn read_f32_cols(
    reader: &PackReader,
    name: &str,
    nrows: usize,
    full_cols: usize,
    c0: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let vals = reader.read_f32(name)?;
    split_cols_f32(
        vals,
        name,
        nrows,
        full_cols,
        c0,
        cols,
        reader.is_presliced(name),
    )
}

fn read_opt_f32_rows(
    reader: &PackReader,
    name: &str,
    row_elems: usize,
    r0: usize,
    nrows: usize,
) -> Result<Option<Vec<f32>>> {
    if !reader.has(name) {
        return Ok(None);
    }
    Ok(Some(read_f32_rows(reader, name, row_elems, r0, nrows)?))
}

fn read_opt_f32_cols(
    reader: &PackReader,
    name: &str,
    nrows: usize,
    full_cols: usize,
    c0: usize,
    cols: usize,
) -> Result<Option<Vec<f32>>> {
    if !reader.has(name) {
        return Ok(None);
    }
    Ok(Some(read_f32_cols(reader, name, nrows, full_cols, c0, cols)?))
}

fn fill_rows_from_slice(
    raw: &[u8],
    name: &str,
    dst: &mut [u8],
    row_bytes: usize,
    r0: usize,
    nrows: usize,
) -> Result<()> {
    ensure!(row_bytes > 0, "{name}: zero row bytes");
    let want = nrows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("{name}: row slice size overflow"))?;
    ensure!(dst.len() == want, "{name}: dst {} bytes != expected {want}", dst.len());
    ensure!(
        raw.len() % row_bytes == 0,
        "{name}: bytes {} not divisible by row bytes {row_bytes}",
        raw.len()
    );
    let full_rows = raw.len() / row_bytes;
    let end = r0
        .checked_add(nrows)
        .ok_or_else(|| anyhow!("{name}: row slice overflow"))?;
    ensure!(
        end <= full_rows,
        "{name}: row slice {r0}..{end} exceeds full tensor shape ({full_rows} rows)"
    );
    for r in 0..nrows {
        dst[r * row_bytes..(r + 1) * row_bytes]
            .copy_from_slice(&raw[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes]);
    }
    Ok(())
}

fn fill_cols_from_slice(
    raw: &[u8],
    name: &str,
    dst: &mut [u8],
    nrows: usize,
    full_row_bytes: usize,
    byte_off: usize,
    width: usize,
) -> Result<()> {
    let want = nrows
        .checked_mul(width)
        .ok_or_else(|| anyhow!("{name}: column slice size overflow"))?;
    ensure!(dst.len() == want, "{name}: dst {} bytes != expected {want}", dst.len());
    let full = nrows
        .checked_mul(full_row_bytes)
        .ok_or_else(|| anyhow!("{name}: full tensor size overflow"))?;
    ensure!(
        raw.len() == full,
        "{name}: bytes {} != expected full {} ({nrows} rows x {full_row_bytes} bytes/row)",
        raw.len(),
        full
    );
    ensure!(
        width <= full_row_bytes && byte_off <= full_row_bytes - width,
        "{name}: column slice byte_off {byte_off} + width {width} exceeds full row {full_row_bytes}"
    );
    for r in 0..nrows {
        let src = r * full_row_bytes + byte_off;
        dst[r * width..(r + 1) * width].copy_from_slice(&raw[src..src + width]);
    }
    Ok(())
}

fn load_conn(reader: &PackReader, gpu: &Gpu, prefix: &str, kind: &str) -> Result<ConnW> {
    let read_logit = upload_f32(
        gpu,
        &reader.read_f32(&format!("{prefix}.{kind}_connection.reader.read_logit"))?,
        "conn_read",
    )?;
    let write_logit = upload_f32(
        gpu,
        &reader.read_f32(&format!("{prefix}.{kind}_connection.writer.write_logit"))?,
        "conn_write",
    )?;
    let retention_logit = upload_f32(
        gpu,
        &reader
            .read_f32(&format!("{prefix}.{kind}_connection.writer.discount.retention_logit"))?,
        "conn_ret",
    )?;
    Ok(ConnW { read_logit, write_logit, retention_logit })
}

fn load_gdp(reader: &PackReader, gpu: &Gpu, p: &str, geom: &TpGeom) -> Result<GdpW> {
    let gh = geom.gdp_h();
    let h0 = geom.gdp_h0();
    let row_b = HIDDEN * 2;

    let wq_n = format!("{p}.attention.wq.weight");
    let wk_n = format!("{p}.attention.wk.weight");
    let wv_n = format!("{p}.attention.wv.weight");
    let wog_n = format!("{p}.attention.wo_gate.weight");
    let wq = read_bf16_rows(reader, &wq_n, row_b, h0 * GDP_QK_HEAD_DIM, geom.gdp_q())?;
    let wk = read_bf16_rows(
        reader,
        &wk_n,
        row_b,
        h0 * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM,
        geom.gdp_k(),
    )?;
    let wv = read_bf16_rows(
        reader,
        &wv_n,
        row_b,
        h0 * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM,
        geom.gdp_v(),
    )?;
    let wog = read_bf16_rows(reader, &wog_n, row_b, h0 * GDP_V_HEAD_DIM, geom.gdp_gate())?;
    let mut qkv = Vec::with_capacity(geom.gdp_total_rows() * row_b);
    qkv.extend_from_slice(&wq);
    qkv.extend_from_slice(&wk);
    qkv.extend_from_slice(&wv);
    qkv.extend_from_slice(&wog);
    let wqkv_gate = upload_mat_mx(gpu, &qkv, geom.gdp_total_rows(), HIDDEN, None, "gdp_wqkv_gate")?;

    let wd_n = format!("{p}.attention.w_decay.weight");
    let wb_n = format!("{p}.attention.w_beta.weight");
    let wd = read_bf16_rows(reader, &wd_n, row_b, h0, gh)?;
    let wb = read_bf16_rows(
        reader,
        &wb_n,
        row_b,
        h0 * GDP_HOUSEHOLDER,
        gh * GDP_HOUSEHOLDER,
    )?;
    let mut db = Vec::with_capacity(geom.gdp_decay_rows() * row_b);
    db.extend_from_slice(&wd);
    db.extend_from_slice(&wb);
    let w_decay_beta = upload_mat(gpu, &db, geom.gdp_decay_rows(), HIDDEN, "gdp_decay_beta")?;

    let w = GDP_CONV_WIDTH;
    let qc = read_f32_rows(
        reader,
        &format!("{p}.attention.q_conv1d.weight"),
        w,
        h0 * GDP_QK_HEAD_DIM,
        geom.gdp_q(),
    )?;
    let kc = read_f32_rows(
        reader,
        &format!("{p}.attention.k_conv1d.weight"),
        w,
        h0 * GDP_HOUSEHOLDER * GDP_QK_HEAD_DIM,
        geom.gdp_k(),
    )?;
    let vc = read_f32_rows(
        reader,
        &format!("{p}.attention.v_conv1d.weight"),
        w,
        h0 * GDP_HOUSEHOLDER * GDP_V_HEAD_DIM,
        geom.gdp_v(),
    )?;
    let mut conv = Vec::with_capacity(geom.gdp_c() * w);
    conv.extend_from_slice(&qc);
    conv.extend_from_slice(&kc);
    conv.extend_from_slice(&vc);
    ensure!(conv.len() == geom.gdp_c() * w, "gdp conv size");
    let conv = upload_f32(gpu, &conv, "gdp_conv")?;

    let a_log = upload_f32(
        gpu,
        &read_f32_rows(reader, &format!("{p}.attention.decay.A_log"), 1, h0, gh)?,
        "gdp_alog",
    )?;
    let dt_bias = upload_f32(
        gpu,
        &read_f32_rows(reader, &format!("{p}.attention.decay.dt_bias"), 1, h0, gh)?,
        "gdp_dtbias",
    )?;
    let o_norm = upload_f32(
        gpu,
        &read_f32_rows(
            reader,
            &format!("{p}.attention.o_norm.weight"),
            1,
            h0 * GDP_V_HEAD_DIM,
            gh * GDP_V_HEAD_DIM,
        )?,
        "gdp_onorm",
    )?;

    let wo_n = format!("{p}.attention.wo.weight");
    let wo_raw_full = reader.read_bf16_raw(&wo_n)?;
    // Kept whole in the pre-sliced layout: the NVFP4 global scale must be computed over the
    // full row (all GDP_OUT_DIM columns) before local column slicing so TP2 == TP1.
    ensure!(
        !reader.is_presliced(&wo_n),
        "{wo_n}: pre-sliced shard must keep GDP wo whole for the full-row NVFP4 s2 hint"
    );
    let full_wo = HIDDEN * GDP_OUT_DIM * 2;
    ensure!(
        wo_raw_full.len() == full_wo,
        "{wo_n}: bytes {} != expected full GDP wo {}",
        wo_raw_full.len(),
        full_wo
    );
    let wo_s2_hint = Some(nv4_row_s2_from_bf16(&wo_raw_full, HIDDEN, GDP_OUT_DIM, "gdp_wo")?);
    let wo_raw = if geom.is_tp() {
        slice_cols_bytes(
            &wo_raw_full,
            HIDDEN,
            GDP_OUT_DIM * 2,
            h0 * GDP_V_HEAD_DIM * 2,
            geom.gdp_out() * 2,
        )
    } else {
        wo_raw_full
    };
    let wo = upload_mat_mx_with_s2(
        gpu,
        &wo_raw,
        HIDDEN,
        geom.gdp_out(),
        None,
        "gdp_wo",
        wo_s2_hint,
    )?;
    Ok(GdpW { wqkv_gate, w_decay_beta, conv, a_log, dt_bias, o_norm, wo })
}

fn load_dsa(reader: &PackReader, gpu: &Gpu, p: &str, geom: &TpGeom) -> Result<DsaW> {
    let row_b = HIDDEN * 2;
    let q_off_rows = geom.dsa_q0() * DSA_HEAD_DIM;
    let q_local_rows = geom.dsa_qdim();
    let k_local = geom.dsa_qdim();

    let wq_n = format!("{p}.attention.wq.weight");
    let wk_n = format!("{p}.attention.wk.weight");
    let wv_n = format!("{p}.attention.wv.weight");
    let wq = read_bf16_rows(reader, &wq_n, row_b, q_off_rows, q_local_rows)?;
    let wk = read_bf16_rows(reader, &wk_n, row_b, 0, DSA_KV_DIM)?;
    let wv = read_bf16_rows(reader, &wv_n, row_b, 0, DSA_KV_DIM)?;
    let mut qkv_raw = Vec::with_capacity((q_local_rows + 2 * DSA_KV_DIM) * row_b);
    qkv_raw.extend_from_slice(&wq);
    qkv_raw.extend_from_slice(&wk);
    qkv_raw.extend_from_slice(&wv);

    let qblocks = HIDDEN / 32;
    let wq_qn = format!("{p}.attention.wq.qscale_weight");
    let wk_qn = format!("{p}.attention.wk.qscale_weight");
    let wv_qn = format!("{p}.attention.wv.qscale_weight");
    let qkv_qs = if reader.has(&wq_qn) && reader.has(&wk_qn) && reader.has(&wv_qn) {
        let wq_qs = read_f32_rows(reader, &wq_qn, qblocks, q_off_rows, q_local_rows)?;
        let wk_qs = read_f32_rows(reader, &wk_qn, qblocks, 0, DSA_KV_DIM)?;
        let wv_qs = read_f32_rows(reader, &wv_qn, qblocks, 0, DSA_KV_DIM)?;
        let mut v = Vec::with_capacity((q_local_rows + 2 * DSA_KV_DIM) * qblocks);
        v.extend_from_slice(&wq_qs);
        v.extend_from_slice(&wk_qs);
        v.extend_from_slice(&wv_qs);
        Some(v)
    } else {
        None
    };
    let qkv = upload_mat_mx(
        gpu,
        &qkv_raw,
        geom.dsa_qkv_rows(),
        HIDDEN,
        qkv_qs.as_deref(),
        "dsa_qkv",
    )?;

    let wo_n = format!("{p}.attention.wo.weight");
    let wo_raw = read_bf16_cols(
        reader,
        &wo_n,
        HIDDEN,
        DSA_ATTN_OUT * 2,
        q_off_rows * 2,
        k_local * 2,
    )?;
    let wo_qn = format!("{p}.attention.wo.qscale_weight");
    let wo_qs = read_opt_f32_cols(
        reader,
        &wo_qn,
        HIDDEN,
        DSA_ATTN_OUT / 32,
        q_off_rows / 32,
        k_local / 32,
    )?;
    let wo = upload_mat_mx(gpu, &wo_raw, HIDDEN, k_local, wo_qs.as_deref(), "dsa_wo")?;
    let idx_q_norm_w =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.attention.indexer.q_input_norm.weight"))?, "idx_qnw")?;
    let idx_q_norm_b =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.attention.indexer.q_input_norm.bias"))?, "idx_qnb")?;
    let wqb_raw = reader.read_bf16_raw(&format!("{p}.attention.indexer.wq_b.weight"))?;
    let wqb_qs = read_optional_qscale(reader, &[format!("{p}.attention.indexer.wq_b.qscale_weight")], INDEXER_Q_ROWS * (HIDDEN / 32))?;
    let idx_wq_b = upload_mat_mx(gpu, &wqb_raw, INDEXER_Q_ROWS, HIDDEN, wqb_qs.as_deref(), "idx_wqb")?;
    let mut kw = Vec::with_capacity(INDEXER_KW_ROWS * HIDDEN * 2);
    concat_bf16(
        reader,
        &[
            &format!("{p}.attention.indexer.wk.weight"),
            &format!("{p}.attention.indexer.weights_proj.weight"),
        ],
        &mut kw,
    )?;
    let idx_kw = upload_mat(gpu, &kw, INDEXER_KW_ROWS, HIDDEN, "idx_kw")?;
    let idx_k_norm_w =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.attention.indexer.k_norm.weight"))?, "idx_knw")?;
    let idx_k_norm_b =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.attention.indexer.k_norm.bias"))?, "idx_knb")?;
    Ok(DsaW {
        qkv,
        wo,
        idx_q_norm_w,
        idx_q_norm_b,
        idx_wq_b,
        idx_kw,
        idx_k_norm_w,
        idx_k_norm_b,
    })
}

fn sparse_w2_enabled() -> bool {
    crate::mistral5::opt_bool("MISTRAL5_SPARSE_W2", true)
}

fn load_experts(
    reader: &PackReader,
    gpu: &Gpu,
    p: &str,
    mx4: bool,
    geom: &TpGeom,
) -> Result<ExpertsW> {
    let w1_scale_global_row = if mx4 { EXPERT_LATENT / 32 } else { EXPERT_LATENT / 16 };
    let w1_row_bytes = EXPERT_LATENT / 2;
    let w2_code_global_row = EXPERT_INTER / 2;
    let w2_scale_global_row = if mx4 { EXPERT_INTER / 32 } else { EXPERT_INTER / 16 };
    let local_inter = geom.expert_inter();
    let local_k_off = geom.expert_inter0();
    let w1_local_rows = local_inter;
    let w1_exp = w1_local_rows * w1_row_bytes;
    let w1s_exp = w1_local_rows * w1_scale_global_row;
    let w2_row_local = local_inter / 2;
    let w2s_row_local = if mx4 { local_inter / 32 } else { local_inter / 16 };
    let w2_exp = EXPERT_LATENT * w2_row_local;
    let w2s_exp = EXPERT_LATENT * w2s_row_local;

    let mut h_w1 = vec![0u8; EXPERTS * w1_exp];
    let mut h_w1s = vec![0u8; EXPERTS * w1s_exp];
    let mut h_w2 = vec![0u8; EXPERTS * w2_exp];
    let mut h_w2s = vec![0u8; EXPERTS * w2s_exp];
    let mut s2_w1 = vec![0f32; EXPERTS];
    let mut s2_w2 = vec![0f32; EXPERTS];
    let mut tmp = Vec::new();
    for e in 0..EXPERTS {
        let ep = format!("{p}.experts.{e}");
        let w1n = format!("{ep}.w1.weight");
        let w1sn = format!("{ep}.w1.weight_scale");
        let w2n = format!("{ep}.w2.weight");
        let w2sn = format!("{ep}.w2.weight_scale");
        // Source packs / safe-layout shards hold the full tensors (host slice below);
        // pre-sliced shards hold this rank's local rows/columns under the same names.
        if !geom.is_tp() || reader.is_presliced(&w1n) {
            reader.read_into(&w1n, &mut h_w1[e * w1_exp..(e + 1) * w1_exp])?;
        } else {
            let n = reader.nbytes(&w1n)?;
            tmp.resize(n, 0);
            reader.read_into(&w1n, &mut tmp)?;
            fill_rows_from_slice(
                &tmp,
                &w1n,
                &mut h_w1[e * w1_exp..(e + 1) * w1_exp],
                w1_row_bytes,
                local_k_off,
                w1_local_rows,
            )?;
        }
        if !geom.is_tp() || reader.is_presliced(&w1sn) {
            reader.read_into(&w1sn, &mut h_w1s[e * w1s_exp..(e + 1) * w1s_exp])?;
        } else {
            let n = reader.nbytes(&w1sn)?;
            tmp.resize(n, 0);
            reader.read_into(&w1sn, &mut tmp)?;
            fill_rows_from_slice(
                &tmp,
                &w1sn,
                &mut h_w1s[e * w1s_exp..(e + 1) * w1s_exp],
                w1_scale_global_row,
                local_k_off,
                w1_local_rows,
            )?;
        }
        if !geom.is_tp() || reader.is_presliced(&w2n) {
            reader.read_into(&w2n, &mut h_w2[e * w2_exp..(e + 1) * w2_exp])?;
        } else {
            let n = reader.nbytes(&w2n)?;
            tmp.resize(n, 0);
            reader.read_into(&w2n, &mut tmp)?;
            fill_cols_from_slice(
                &tmp,
                &w2n,
                &mut h_w2[e * w2_exp..(e + 1) * w2_exp],
                EXPERT_LATENT,
                w2_code_global_row,
                local_k_off / 2,
                w2_row_local,
            )?;
        }
        if !geom.is_tp() || reader.is_presliced(&w2sn) {
            reader.read_into(&w2sn, &mut h_w2s[e * w2s_exp..(e + 1) * w2s_exp])?;
        } else {
            let n = reader.nbytes(&w2sn)?;
            tmp.resize(n, 0);
            reader.read_into(&w2sn, &mut tmp)?;
            fill_cols_from_slice(
                &tmp,
                &w2sn,
                &mut h_w2s[e * w2s_exp..(e + 1) * w2s_exp],
                EXPERT_LATENT,
                w2_scale_global_row,
                if mx4 { local_k_off / 32 } else { local_k_off / 16 },
                w2s_row_local,
            )?;
        }
        if !mx4 {
            let g1 = reader.read_f32(&format!("{ep}.w1.weight_scale_2"))?;
            let g2 = reader.read_f32(&format!("{ep}.w2.weight_scale_2"))?;
            ensure!(g1.len() == 1 && g2.len() == 1, "{ep}: weight_scale_2 must be scalar");
            s2_w1[e] = g1[0];
            s2_w2[e] = g2[0];
        }
    }
    ensure!(w2s_row_local == w2_scale_global_row || geom.is_tp(), "scale split mismatch");

    let alloc_upload = |data: &[u8], name: &str| -> Result<DevBuf> {
        let buf = gpu.alloc_named(data.len(), name)?;
        gpu.htod(buf.ptr, data)?;
        gpu.sync()?;
        Ok(buf)
    };
    let w1 = alloc_upload(&h_w1, "exp_w1")?;
    drop(h_w1);
    let w1_scale = alloc_upload(&h_w1s, "exp_w1s")?;
    drop(h_w1s);
    let w2 = alloc_upload(&h_w2, "exp_w2")?;
    drop(h_w2);
    let w2_scale = alloc_upload(&h_w2s, "exp_w2s")?;
    drop(h_w2s);
    let (w1_s2, w2_s2) = if mx4 {
        (DevBuf::empty(), DevBuf::empty())
    } else {
        let b1 = gpu.alloc_named(EXPERTS * 4, "exp_w1_s2")?;
        gpu.htod_f32(b1.ptr, &s2_w1)?;
        gpu.sync()?;
        let b2 = gpu.alloc_named(EXPERTS * 4, "exp_w2_s2")?;
        gpu.htod_f32(b2.ptr, &s2_w2)?;
        gpu.sync()?;
        (b1, b2)
    };
    let (w2_col, w2_col_scale, w2_live) = if mx4 && sparse_w2_enabled() {
        let k_blocks = local_inter / 32;
        let col = gpu.alloc_named(EXPERTS * local_inter * (EXPERT_LATENT / 2), &format!("{p}_w2_col"))?;
        let col_scale = gpu.alloc_named(
            EXPERTS * k_blocks * EXPERT_LATENT,
            &format!("{p}_w2_col_scale"),
        )?;
        let live = gpu.alloc_named(EXPERTS * k_blocks * 4, &format!("{p}_w2_live"))?;
        gpu.pack_w2_col(
            w2.ptr,
            w2_scale.ptr,
            local_inter,
            col.ptr,
            col_scale.ptr,
            live.ptr,
            EXPERTS,
            EXPERTS * k_blocks * 4,
        )?;
        gpu.sync()?;
        (col, col_scale, live)
    } else {
        (DevBuf::empty(), DevBuf::empty(), DevBuf::empty())
    };
    Ok(ExpertsW {
        mx4,
        w1,
        w1_scale,
        w1_s2,
        w2,
        w2_scale,
        w2_s2,
        w2_col,
        w2_col_scale,
        w2_live,
    })
}

fn load_moe(reader: &PackReader, gpu: &Gpu, p: &str, mx4: bool, geom: &TpGeom) -> Result<MoeW> {
    load_moe_inner(reader, gpu, p, mx4, true, geom)
}

fn load_moe_inner(
    reader: &PackReader,
    gpu: &Gpu,
    p: &str,
    mx4: bool,
    has_shortcut_reader: bool,
    geom: &TpGeom,
) -> Result<MoeW> {
    let shortcut_read_logit = if has_shortcut_reader {
        upload_f32(gpu, &reader.read_f32(&format!("{p}.shortcut_moe_reader.read_logit"))?, "moe_srl")?
    } else {
        VecF32 { buf: DevBuf::empty(), len: 0 }
    };
    let shortcut_norm =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.shortcut_moe_pre_norm.weight"))?, "moe_snorm")?;
    let gate_raw = reader.read_bf16_raw(&format!("{p}.gate.weight"))?;
    let gate = upload_mat_lbf12(gpu, &gate_raw, EXPERTS, HIDDEN, "moe_gate")?;
    let router_biases_host = reader.read_f32(&format!("{p}.router_biases"))?;
    let router_biases = upload_f32(gpu, &router_biases_host, "moe_router_bias")?;
    let down_raw = reader.read_bf16_raw(&format!("{p}.routed_expert_down_proj.weight"))?;
    let down_proj = upload_mat_lbf12(gpu, &down_raw, EXPERT_LATENT, HIDDEN, "moe_down")?;
    let latent_norm =
        upload_f32(gpu, &reader.read_f32(&format!("{p}.routed_expert_norm.weight"))?, "moe_lnorm")?;
    let up_raw = reader.read_bf16_raw(&format!("{p}.routed_expert_up_proj.weight"))?;
    let up_proj = upload_mat_lbf12(gpu, &up_raw, HIDDEN, EXPERT_LATENT, "moe_up")?;
    let si0 = geom.shared_i0();
    let sin = geom.shared_inter();
    let sw1_n = format!("{p}.shared_experts.w1.weight");
    let sw1_raw = read_bf16_rows(reader, &sw1_n, HIDDEN * 2, si0, sin)?;
    let sw1_qn = format!("{p}.shared_experts.w1.qscale_weight");
    let sw1_qs = read_opt_f32_rows(reader, &sw1_qn, HIDDEN / 32, si0, sin)?;
    let shared_w1 = upload_mat_mx(gpu, &sw1_raw, sin, HIDDEN, sw1_qs.as_deref(), "moe_shared_w1")?;

    let sw2_n = format!("{p}.shared_experts.w2.weight");
    let sw2_full = reader.read_bf16_raw(&sw2_n)?;
    // Kept whole in the pre-sliced layout: the NVFP4 global scale must be computed over
    // the full row (all SHARED_INTER columns) before column slicing so TP2 == TP1.
    ensure!(
        !reader.is_presliced(&sw2_n),
        "{sw2_n}: pre-sliced shard must keep shared_experts.w2.weight whole for the full-row NVFP4 s2 hint"
    );
    let full_sw2 = HIDDEN * SHARED_INTER * 2;
    ensure!(
        sw2_full.len() == full_sw2,
        "{sw2_n}: bytes {} != expected full shared w2 {}",
        sw2_full.len(),
        full_sw2
    );
    let sw2_s2_hint = Some(nv4_row_s2_from_bf16(&sw2_full, HIDDEN, SHARED_INTER, "moe_shared_w2")?);
    let sw2_raw = if geom.is_tp() {
        slice_cols_bytes(&sw2_full, HIDDEN, SHARED_INTER * 2, si0 * 2, sin * 2)
    } else {
        sw2_full
    };
    let sw2_qn = format!("{p}.shared_experts.w2.qscale_weight");
    let sw2_qs = read_opt_f32_cols(
        reader,
        &sw2_qn,
        HIDDEN,
        SHARED_INTER / 32,
        si0 / 32,
        sin / 32,
    )?;
    let shared_w2 = upload_mat_mx_with_s2(
        gpu,
        &sw2_raw,
        HIDDEN,
        sin,
        sw2_qs.as_deref(),
        "moe_shared_w2",
        sw2_s2_hint,
    )?;
    let experts = load_experts(reader, gpu, p, mx4, geom).with_context(|| format!("experts {p}"))?;
    Ok(MoeW {
        shortcut_read_logit,
        shortcut_norm,
        gate,
        router_biases,
        router_biases_host,
        down_proj,
        latent_norm,
        up_proj,
        shared_w1,
        shared_w2,
        experts,
    })
}

fn load_mtp(reader: &PackReader, gpu: &Gpu, mx4: bool) -> Result<MtpW> {
    let t0 = std::time::Instant::now();
    let norm_e = upload_f32(gpu, &reader.read_f32("mtp_norm_e.weight")?, "mtp_norm_e")?;
    let norm_h = upload_f32(gpu, &reader.read_f32("mtp_norm_h.weight")?, "mtp_norm_h")?;
    let final_norm = upload_f32(gpu, &reader.read_f32("mtp_norm.weight")?, "mtp_final_norm")?;
    let lin_raw = reader.read_bf16_raw("mtp_linear.weight")?;
    let lin_qs = read_optional_qscale(
        &reader,
        &["mtp_linear.qscale_weight".to_string()],
        HIDDEN * ((2 * HIDDEN) / 32),
    )?;
    let mtp_linear =
        upload_mat_mx(gpu, &lin_raw, HIDDEN, 2 * HIDDEN, lin_qs.as_deref(), "mtp_linear")?;
    let attn_norm =
        upload_f32(gpu, &reader.read_f32("mtp_layers.0.attention_norm.weight")?, "mtp_attn_norm")?;
    let ffn_norm =
        upload_f32(gpu, &reader.read_f32("mtp_layers.0.ffn_norm.weight")?, "mtp_ffn_norm")?;
    let solo = TpGeom::solo();
    let dsa = load_dsa(reader, gpu, "mtp_layers.0", &solo).context("mtp dsa")?;
    let moe = load_moe_inner(reader, gpu, "mtp_layers.0", mx4, false, &solo).context("mtp moe")?;
    eprintln!("[mistral5] mtp weights loaded in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(MtpW { norm_e, norm_h, final_norm, mtp_linear, attn_norm, ffn_norm, dsa, moe })
}

pub fn lm_shard_enabled() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        crate::mistral5::opt_bool("MISTRAL5_LM_SHARD", true)
    })
}

pub fn load_weights(dir: &Path, gpu: &Gpu, cfg: &Mistral5Config, geom: &TpGeom) -> Result<Weights> {
    // Shipped per-rank shard dirs carry `gb10_shard.json`; refuse a rank/world/format mismatch
    // (source packs have no manifest and return None).
    let _shard_info = crate::shard_plan::check_shard_dir(
        dir,
        crate::shard_plan::ShardFormat::Mistral5,
        geom.world,
        geom.rank,
    )?;
    let reader = PackReader::open(dir)?;
    let mx4 = cfg.expert_fmt == ExpertFmt::Mxfp4;
    let mut blocks = Vec::with_capacity(LAYERS);
    for b in 0..LAYERS {
        let spec = BLOCK_SPECS[b];
        let mpref = format!("layers.{}", spec.mixer_sublayer);
        let attn_conn = load_conn(&reader, gpu, &mpref, "attention")?;
        let attn_norm =
            upload_f32(gpu, &reader.read_f32(&format!("{mpref}.attention_norm.weight"))?, "attn_norm")?;
        let mixer = if spec.is_dsa {
            MixerW::Dsa(load_dsa(&reader, gpu, &mpref, geom).with_context(|| format!("block {b} dsa"))?)
        } else {
            MixerW::Gdp(load_gdp(&reader, gpu, &mpref, geom).with_context(|| format!("block {b} gdp"))?)
        };
        let (ffn_conn, ffn_norm, ffn) = if spec.ffn_kind != FfnKind::None {
            let fpref = format!("layers.{}", spec.ffn_sublayer.unwrap_or(spec.mixer_sublayer));
            let conn = load_conn(&reader, gpu, &fpref, "ffn")?;
            let norm = upload_f32(gpu, &reader.read_f32(&format!("{fpref}.ffn_norm.weight"))?, "ffn_norm")?;
            let ffn = match spec.ffn_kind {
                FfnKind::Dense => {
                    let di0 = geom.dense_i0();
                    let din = geom.dense_inter();
                    let w1_n = format!("{fpref}.ffn.ffn.w1.weight");
                    let w1_raw = read_bf16_rows(&reader, &w1_n, HIDDEN * 2, di0, din)?;
                    let w1_qn = format!("{fpref}.ffn.ffn.w1.qscale_weight");
                    let w1_qs = read_opt_f32_rows(&reader, &w1_qn, HIDDEN / 32, di0, din)?;
                    let w1 = upload_mat_mx(gpu, &w1_raw, din, HIDDEN, w1_qs.as_deref(), "dense_w1")?;
                    let w2_n = format!("{fpref}.ffn.ffn.w2.weight");
                    let w2_raw = read_bf16_cols(
                        &reader,
                        &w2_n,
                        HIDDEN,
                        DENSE_FFN_INTER * 2,
                        di0 * 2,
                        din * 2,
                    )?;
                    let w2_qn = format!("{fpref}.ffn.ffn.w2.qscale_weight");
                    let w2_qs = read_opt_f32_cols(
                        &reader,
                        &w2_qn,
                        HIDDEN,
                        DENSE_FFN_INTER / 32,
                        di0 / 32,
                        din / 32,
                    )?;
                    let w2 = upload_mat_mx(gpu, &w2_raw, HIDDEN, din, w2_qs.as_deref(), "dense_w2")?;
                    FfnW::Dense(DenseFfnW { w1, w2 })
                }
                FfnKind::Moe => {
                    FfnW::Moe(load_moe(&reader, gpu, &fpref, mx4, geom).with_context(|| format!("block {b} moe"))?)
                }
                FfnKind::None => unreachable!(),
            };
            (conn, norm, ffn)
        } else {
            let empty = || upload_f32(gpu, &[0.0f32; 3], "unused");
            (ConnW { read_logit: empty()?, write_logit: empty()?, retention_logit: empty()? },
             upload_f32(gpu, &[0.0f32; HIDDEN], "unused_norm")?, FfnW::None)
        };
        blocks.push(BlockW { spec, attn_conn, attn_norm, mixer, ffn_conn, ffn_norm, ffn });
    }
    let readout_logit = upload_f32(gpu, &reader.read_f32("wide_residual_readout.read_logit")?, "readout")?;
    let final_norm = upload_f32(gpu, &reader.read_f32("norm.weight")?, "final_norm")?;
    let nv4_enabled = crate::mistral5::opt_bool("MISTRAL5_NV4", true);
    let lm_raw = reader.read_bf16_raw("output.weight")?;
    // Under TP2 both ranks receive their contiguous vocab half (`output.weight` is
    // pre-sliced per rank) and both build a local NVFP4 draft head for the sharded
    // MTP draft lm_head. TP1 keeps the full matrix + full draft head.
    let lm_shard = lm_shard_enabled();
    let row_bytes = HIDDEN * 2;
    let (lm_n, lm_raw) = if geom.is_tp() && !lm_shard && geom.rank == 0 && !reader.is_presliced("output.weight") {
        // Diagnostic/fallback path: head loads the full source matrix and computes the
        // full lm_head without a collective; node skips its lm_head (same env on node).
        ensure!(
            lm_raw.len() == VOCAB * row_bytes,
            "output.weight: full bytes {} != expected {}",
            lm_raw.len(),
            VOCAB * row_bytes
        );
        (VOCAB, lm_raw)
    } else if geom.is_tp() && !reader.is_presliced("output.weight") {
        // Head reads the source pack (full BF16) and slices its own rank's vocab half;
        // node shards are pre-sliced so they take the direct branch.
        ensure!(
            lm_raw.len() == VOCAB * row_bytes,
            "output.weight: full bytes {} != expected {}",
            lm_raw.len(),
            VOCAB * row_bytes
        );
        let n = VOCAB / geom.world;
        let off_rows = geom.rank * n;
        (n, split_rows_bytes(lm_raw, "output.weight", row_bytes, off_rows, n, false)?)
    } else {
        let n = VOCAB / geom.world;
        ensure!(
            lm_raw.len() == n * row_bytes,
            "output.weight: bytes {} != expected {} ({n} x {HIDDEN} x 2)",
            lm_raw.len(),
            n * row_bytes
        );
        (n, lm_raw)
    };
    let lm_head = upload_mat_mx(gpu, &lm_raw, lm_n, HIDDEN, None, "lm_head")?;
    let need_draft = nv4_enabled || geom.is_tp();
    let lm_head_draft = if need_draft {
        Some(quantize_src_nv4(
            gpu,
            lm_head.bf16.ptr(),
            lm_n,
            HIDDEN,
            "lm_head_draft",
            None,
        )?)
    } else {
        None
    };
    let emb_raw = reader.read_bf16_raw("tok_embeddings.weight")?;
    let embed = upload_mat(gpu, &emb_raw, VOCAB, HIDDEN, "embed")?;
    // Vision tower: head-only under TP2. The TP2 node shard omits all vision tensors and never
    // runs the tower; rank 0 (and TP1) read the full tower from the source pack.
    let vision = if cfg.has_vision && (!geom.is_tp() || geom.rank == 0) {
        Some(
            super::vision::tower::VisionWeights::load(&reader, gpu)
                .context("load Pixtral vision tower")?,
        )
    } else {
        None
    };
    let mtp_disabled = !crate::mistral5::opt_bool("MISTRAL5_MTP", true);
    let mtp = if !mtp_disabled && reader.has("mtp_linear.weight") {
        Some(load_mtp(&reader, gpu, mx4)?)
    } else {
        None
    };
    if nv4_enabled {
        let t0 = std::time::Instant::now();
        for blk in blocks.iter_mut() {
            if let MixerW::Gdp(g) = &mut blk.mixer {
                quantize_mat_nv4(gpu, &mut g.wqkv_gate, "gdp_wqkv_gate")?;
                quantize_mat_nv4(gpu, &mut g.wo, "gdp_wo")?;
            }
            if let FfnW::Moe(m) = &mut blk.ffn {
                quantize_mat_nv4(gpu, &mut m.shared_w1, "moe_shared_w1")?;
                quantize_mat_nv4(gpu, &mut m.shared_w2, "moe_shared_w2")?;
            }
        }
        eprintln!("[mistral5] dense NVFP4 (GDP+shared) built in {:.1}s", t0.elapsed().as_secs_f64());
    }
    reader.evict_all();
    Ok(Weights {
        blocks,
        readout_logit,
        final_norm,
        lm_head,
        lm_head_draft,
        embed,
        mtp,
        vision,
        cfg: cfg.clone(),
    })
}
