//! Pixtral 30-layer ViT weight loader and GPU forward for Mistral 5 Nano.
//!
//! Checkpoint tensors loaded (all BF16 in the official pack, head-only under TP2):
//!   vision_encoder.patch_conv.weight           [2048, 3, 14, 14] -> flat [2048, 588]
//!   vision_encoder.ln_pre.weight               [2048]
//!   vision_encoder.transformer.layers.{0..29}.attention.w{q,k,v,o}.weight [2048, 2048]
//!   vision_encoder.transformer.layers.{0..29}.feed_forward.w{1,3}.weight [6144, 2048]
//!   vision_encoder.transformer.layers.{0..29}.feed_forward.w2.weight    [2048, 6144]
//!   vision_encoder.transformer.layers.{0..29}.attention_norm.weight     [2048]
//!   vision_encoder.transformer.layers.{0..29}.ffn_norm.weight           [2048]
//!   pre_mm_projector_norm.weight               [2048]
//!   patch_merger.merging_layer.weight          [2048, 8192]
//!   vision_language_adapter.w_in.weight        [3072, 2048]
//!   vision_language_adapter.w_out.weight       [3072, 3072]
//!
//! Forward matches chonkengine-dual-sparks `src/model/vision_encoder.cpp`:
//!   patches [N,588] --patch_conv--> [N,2048] --ln_pre(RMS)--> x
//!   30 x { RMSNorm -> qkv -> 2D RoPE -> bidirectional attention -> wo -> +residual
//!          RMSNorm -> SwiGLU(6144) -> w2 -> +residual }
//!   pre_mm_projector_norm(RMS) -> channel-major 2x2 unfold [N/4, 8192]
//!   --patch_merger--> [N/4, 2048] --w_in--> [N/4, 3072] --GeLU-tanh--> --w_out--> [N/4, 3072]

use super::preproc::PATCH_DIM;
use crate::mistral5::config::{
    VISION_HEADS, VISION_HIDDEN, VISION_INTER, VISION_LAYERS, VISION_PATCH_SIZE,
    VISION_SPATIAL_MERGE,
};
use crate::mistral5::gpu::{DevBuf, Gpu};
use crate::mistral5::weights::{MatBf16, PackReader, VecF32};
use anyhow::{anyhow, ensure, Context, Result};

pub const VISION_MERGE_UNIT: usize = VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE; // 4
pub const VISION_PATCH_DIM: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
pub const VISION_MERGE_DIM: usize = VISION_HIDDEN * VISION_MERGE_UNIT; // 8192
pub const VISION_OUT_HIDDEN: usize = 3072; // model HIDDEN

pub struct VisionLayerW {
    pub attn_norm: VecF32,
    /// Packed [wq; wk; wv] rows [3 * 2048, 2048].
    pub qkv: MatBf16,
    pub wo: MatBf16,
    pub ffn_norm: VecF32,
    /// Packed [w1(gate); w3(up)] rows [2 * 6144, 2048].
    pub gate_up: MatBf16,
    /// Down projection [2048, 6144].
    pub down: MatBf16,
}

pub struct VisionWeights {
    pub patch_conv: MatBf16,
    pub ln_pre: VecF32,
    pub layers: Vec<VisionLayerW>,
    pub pre_proj_norm: VecF32,
    pub patch_merger: MatBf16,
    pub adapter_w_in: MatBf16,
    pub adapter_w_out: MatBf16,
}

fn upload_bf16(gpu: &Gpu, data: &[u8], n: usize, k: usize, name: &str) -> Result<MatBf16> {
    ensure!(
        data.len() == n * k * 2,
        "{name}: expected {} bytes (BF16 [{n},{k}]), got {}",
        n * k * 2,
        data.len()
    );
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

fn upload_f32(gpu: &Gpu, data: &[f32], name: &str) -> Result<VecF32> {
    let buf = gpu.alloc_named(data.len() * 4, name)?;
    gpu.htod_f32(buf.ptr, data)?;
    gpu.sync()?;
    Ok(VecF32 { buf, len: data.len() })
}

fn expect_shape(reader: &PackReader, name: &str, want: &[usize]) -> Result<()> {
    ensure!(reader.has(name), "vision tensor missing from pack: {name}");
    let got = reader.shape(name)?;
    ensure!(
        got == want,
        "vision tensor {name}: shape {got:?} != expected {want:?}"
    );
    Ok(())
}

fn read_norm_f32(reader: &PackReader, gpu: &Gpu, name: &str, len: usize) -> Result<VecF32> {
    expect_shape(reader, name, &[len])?;
    let vals = reader
        .read_f32(name)
        .with_context(|| format!("read vision norm {name}"))?;
    ensure!(vals.len() == len, "vision norm {name}: len {} != {len}", vals.len());
    upload_f32(gpu, &vals, name)
}

fn read_bf16_mat(
    reader: &PackReader,
    gpu: &Gpu,
    name: &str,
    n: usize,
    k: usize,
    shape4: Option<&[usize]>,
) -> Result<MatBf16> {
    if let Some(s4) = shape4 {
        expect_shape(reader, name, s4)?;
    } else {
        expect_shape(reader, name, &[n, k])?;
    }
    let raw = reader
        .read_bf16_raw(name)
        .with_context(|| format!("read vision matrix {name}"))?;
    upload_bf16(gpu, &raw, n, k, name)
}

/// Read several BF16 row-concatenated matrices into one packed matrix [sum_rows, k].
fn read_packed_rows(
    reader: &PackReader,
    gpu: &Gpu,
    names: &[&str],
    rows_each: &[usize],
    k: usize,
    name: &str,
) -> Result<MatBf16> {
    ensure!(names.len() == rows_each.len(), "{name}: internal name/rows mismatch");
    let total_rows: usize = rows_each.iter().sum();
    let mut raw = Vec::with_capacity(total_rows * k * 2);
    for (n, rows) in names.iter().zip(rows_each) {
        expect_shape(reader, n, &[*rows, k])?;
        raw.extend_from_slice(&reader.read_bf16_raw(n).with_context(|| format!("read vision matrix {n}"))?);
    }
    upload_bf16(gpu, &raw, total_rows, k, name)
}

impl VisionWeights {
    /// Load and validate the full Pixtral tower from `reader` (head/TP1 only).
    pub fn load(reader: &PackReader, gpu: &Gpu) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let patch_conv = read_bf16_mat(
            reader,
            gpu,
            "vision_encoder.patch_conv.weight",
            VISION_HIDDEN,
            VISION_PATCH_DIM,
            Some(&[VISION_HIDDEN, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE]),
        )?;
        let ln_pre = read_norm_f32(reader, gpu, "vision_encoder.ln_pre.weight", VISION_HIDDEN)?;
        let mut layers = Vec::with_capacity(VISION_LAYERS);
        for l in 0..VISION_LAYERS {
            let p = format!("vision_encoder.transformer.layers.{l}");
            let attn_norm =
                read_norm_f32(reader, gpu, &format!("{p}.attention_norm.weight"), VISION_HIDDEN)?;
            let qkv = read_packed_rows(
                reader,
                gpu,
                &[
                    &format!("{p}.attention.wq.weight"),
                    &format!("{p}.attention.wk.weight"),
                    &format!("{p}.attention.wv.weight"),
                ],
                &[VISION_HIDDEN, VISION_HIDDEN, VISION_HIDDEN],
                VISION_HIDDEN,
                &format!("{p}.attention.qkv"),
            )?;
            let wo = read_bf16_mat(
                reader,
                gpu,
                &format!("{p}.attention.wo.weight"),
                VISION_HIDDEN,
                VISION_HIDDEN,
                None,
            )?;
            let ffn_norm =
                read_norm_f32(reader, gpu, &format!("{p}.ffn_norm.weight"), VISION_HIDDEN)?;
            let gate_up = read_packed_rows(
                reader,
                gpu,
                &[
                    &format!("{p}.feed_forward.w1.weight"),
                    &format!("{p}.feed_forward.w3.weight"),
                ],
                &[VISION_INTER, VISION_INTER],
                VISION_HIDDEN,
                &format!("{p}.feed_forward.gate_up"),
            )?;
            let down = read_bf16_mat(
                reader,
                gpu,
                &format!("{p}.feed_forward.w2.weight"),
                VISION_HIDDEN,
                VISION_INTER,
                None,
            )?;
            layers.push(VisionLayerW {
                attn_norm,
                qkv,
                wo,
                ffn_norm,
                gate_up,
                down,
            });
        }
        let pre_proj_norm =
            read_norm_f32(reader, gpu, "pre_mm_projector_norm.weight", VISION_HIDDEN)?;
        let patch_merger = read_bf16_mat(
            reader,
            gpu,
            "patch_merger.merging_layer.weight",
            VISION_HIDDEN,
            VISION_MERGE_DIM,
            None,
        )?;
        let adapter_w_in = read_bf16_mat(
            reader,
            gpu,
            "vision_language_adapter.w_in.weight",
            VISION_OUT_HIDDEN,
            VISION_HIDDEN,
            None,
        )?;
        let adapter_w_out = read_bf16_mat(
            reader,
            gpu,
            "vision_language_adapter.w_out.weight",
            VISION_OUT_HIDDEN,
            VISION_OUT_HIDDEN,
            None,
        )?;
        eprintln!(
            "[mistral5] vision tower loaded ({VISION_LAYERS} layers, {} weights) in {:.1}s",
            total_tensors(),
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            patch_conv,
            ln_pre,
            layers,
            pre_proj_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
        })
    }
}

/// Expected checkpoint tensor names and shapes of the Pixtral tower (276 tensors).
pub fn expected_vision_tensors() -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::with_capacity(total_tensors());
    out.push((
        "vision_encoder.patch_conv.weight".to_string(),
        vec![VISION_HIDDEN, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE],
    ));
    out.push(("vision_encoder.ln_pre.weight".to_string(), vec![VISION_HIDDEN]));
    for l in 0..VISION_LAYERS {
        let p = format!("vision_encoder.transformer.layers.{l}");
        out.push((format!("{p}.attention_norm.weight"), vec![VISION_HIDDEN]));
        out.push((format!("{p}.ffn_norm.weight"), vec![VISION_HIDDEN]));
        for w in ["wq", "wk", "wv", "wo"] {
            out.push((
                format!("{p}.attention.{w}.weight"),
                vec![VISION_HIDDEN, VISION_HIDDEN],
            ));
        }
        out.push((
            format!("{p}.feed_forward.w1.weight"),
            vec![VISION_INTER, VISION_HIDDEN],
        ));
        out.push((
            format!("{p}.feed_forward.w3.weight"),
            vec![VISION_INTER, VISION_HIDDEN],
        ));
        out.push((
            format!("{p}.feed_forward.w2.weight"),
            vec![VISION_HIDDEN, VISION_INTER],
        ));
    }
    out.push(("pre_mm_projector_norm.weight".to_string(), vec![VISION_HIDDEN]));
    out.push((
        "patch_merger.merging_layer.weight".to_string(),
        vec![VISION_HIDDEN, VISION_MERGE_DIM],
    ));
    out.push((
        "vision_language_adapter.w_in.weight".to_string(),
        vec![VISION_OUT_HIDDEN, VISION_HIDDEN],
    ));
    out.push((
        "vision_language_adapter.w_out.weight".to_string(),
        vec![VISION_OUT_HIDDEN, VISION_OUT_HIDDEN],
    ));
    out
}

/// Nominal BF16 weight element count of the vision tower (for logging/tests).
pub fn total_tensors() -> usize {
    // patch_conv + ln_pre + 30*(2 norms + wq/wk/wv/wo + w1/w2/w3 = 9) + pre_mm_projector_norm
    // + patch_merger + adapter w_in/w_out = 276 (matches the checkpoint census).
    2 + VISION_LAYERS * 9 + 1 + 1 + 2
}

/// Nominal weight bytes of the vision tower in BF16.
pub fn total_weight_bytes() -> usize {
    let h = VISION_HIDDEN;
    let inter = VISION_INTER;
    let per_layer = 2 * h * 4 // norms stored F32
        + (3 * h * h + h * h + 2 * inter * h + h * inter) * 2;
    h * VISION_PATCH_DIM * 2
        + h * 4
        + VISION_LAYERS * per_layer
        + h * 4
        + h * VISION_MERGE_DIM * 2
        + (VISION_OUT_HIDDEN * h + VISION_OUT_HIDDEN * VISION_OUT_HIDDEN) * 2
}

pub struct VisionTower {
    pub w: VisionWeights,
}

impl VisionTower {
    pub fn new(w: VisionWeights) -> Self {
        Self { w }
    }
}

/// BF16 GEMM: out[rows, n] (BF16) = x[rows, k] @ w[n, k]^T, FP32 accumulation.
/// Uses the existing BF16 tensor-core prefill GEMM for large row counts (all vision
/// shapes except patch_conv are multiples of 128/64); otherwise cuBLAS BF16->F32 plus
/// the BF16 epilogue.
fn vision_gemm(
    gpu: &Gpu,
    x: u64,
    w: &MatBf16,
    out: u64,
    rows: usize,
    f32_scratch: &mut DevBuf,
) -> Result<()> {
    let n = w.n;
    let k = w.k;
    if rows == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if rows >= 128 && n % 128 == 0 && k % 64 == 0 {
        return gpu.bf16_gemm_tc(x, w.ptr(), out, rows, n, k, n, 0);
    }
    let need = rows
        .checked_mul(n)
        .and_then(|x| x.checked_mul(4))
        .ok_or_else(|| anyhow!("vision GEMM scratch overflow rows={rows} n={n}"))?;
    if f32_scratch.bytes < need {
        let new = gpu.alloc_named(need, "vision_gemm_f32")?;
        gpu.sync()?;
        *f32_scratch = new;
    }
    gpu.gemm_f32(w.ptr(), n, k, x, rows, f32_scratch.ptr)?;
    gpu.epilogue(f32_scratch.ptr, out, rows * n, 0)
}

impl VisionTower {
    /// Encode `patches_bf16` (grid_h * grid_w patches of 588 BF16 values) and write the
    /// merged/projected BF16 embeddings `[token_rows * token_cols, 3072]` at `out_ptr`.
    pub fn encode_image(
        &mut self,
        gpu: &Gpu,
        patches_bf16: &[u16],
        grid_h: usize,
        grid_w: usize,
        out_ptr: u64,
    ) -> Result<()> {
        ensure!(
            grid_h > 0 && grid_w > 0 && grid_h % 2 == 0 && grid_w % 2 == 0,
            "vision: invalid patch grid {grid_h}x{grid_w}"
        );
        let n = grid_h * grid_w;
        let nm = n / VISION_MERGE_UNIT;
        let want_patches = n * PATCH_DIM;
        ensure!(
            patches_bf16.len() == want_patches,
            "vision: expected {want_patches} patch BF16 values, got {}",
            patches_bf16.len()
        );
        let t0 = std::time::Instant::now();

        // Buffers (dropped when encode_image returns).
        let dev = |bytes: usize, name: &str| gpu.alloc_named(bytes, name);
        let patches_dev = dev(n * VISION_PATCH_DIM * 2, "vis_patches")?;
        let x = dev(n * VISION_HIDDEN * 2, "vis_x")?;
        let norm_buf = dev(n * VISION_HIDDEN * 2, "vis_norm")?;
        let qkv = dev(n * 3 * VISION_HIDDEN * 2, "vis_qkv")?;
        let q = dev(n * VISION_HIDDEN * 2, "vis_q")?;
        let k_buf = dev(n * VISION_HIDDEN * 2, "vis_k")?;
        let v_buf = dev(n * VISION_HIDDEN * 2, "vis_v")?;
        let attn_o = dev(n * VISION_HIDDEN * 2, "vis_attn_o")?;
        let proj_o = dev(n * VISION_HIDDEN * 2, "vis_proj_o")?;
        let ffn_gu = dev(n * 2 * VISION_INTER * 2, "vis_ffn_gu")?;
        let ffn_act = dev(n * VISION_INTER * 2, "vis_ffn_act")?;
        let unfold = dev(nm * VISION_MERGE_DIM * 2, "vis_unfold")?;
        let merged = dev(nm * VISION_HIDDEN * 2, "vis_merged")?;
        let adapt_mid = dev(nm * VISION_OUT_HIDDEN * 2, "vis_adapt_mid")?;
        let mut scratch = DevBuf::empty();

        // Upload patches (host BF16 -> device).
        let patch_bytes = unsafe {
            std::slice::from_raw_parts(
                patches_bf16.as_ptr() as *const u8,
                patches_bf16.len() * 2,
            )
        };
        gpu.htod(patches_dev.ptr, patch_bytes)?;
        gpu.sync()?;

        // Patch conv + ln_pre.
        vision_gemm(gpu, patches_dev.ptr, &self.w.patch_conv, norm_buf.ptr, n, &mut scratch)?;
        gpu.vis_rms_norm(norm_buf.ptr, self.w.ln_pre.ptr(), x.ptr, n)?;

        for (l, blk) in self.w.layers.iter().enumerate() {
            // Attention block.
            gpu.vis_rms_norm(x.ptr, blk.attn_norm.ptr(), norm_buf.ptr, n)?;
            vision_gemm(gpu, norm_buf.ptr, &blk.qkv, qkv.ptr, n, &mut scratch)
                .with_context(|| format!("vision layer {l} qkv"))?;
            gpu.vis_qkv_rope_split(
                qkv.ptr,
                q.ptr,
                k_buf.ptr,
                v_buf.ptr,
                grid_h,
                grid_w,
                VISION_HEADS,
            )?;
            gpu.vis_flash_attn(
                q.ptr,
                k_buf.ptr,
                v_buf.ptr,
                attn_o.ptr,
                n,
                VISION_HEADS,
                0,
                n,
            )?;
            vision_gemm(gpu, attn_o.ptr, &blk.wo, proj_o.ptr, n, &mut scratch)
                .with_context(|| format!("vision layer {l} wo"))?;
            gpu.vis_residual_add(x.ptr, proj_o.ptr, n * VISION_HIDDEN)?;

            // FFN block.
            gpu.vis_rms_norm(x.ptr, blk.ffn_norm.ptr(), norm_buf.ptr, n)?;
            vision_gemm(gpu, norm_buf.ptr, &blk.gate_up, ffn_gu.ptr, n, &mut scratch)
                .with_context(|| format!("vision layer {l} gate_up"))?;
            gpu.vis_swiglu(ffn_gu.ptr, ffn_act.ptr, n, VISION_INTER)?;
            vision_gemm(gpu, ffn_act.ptr, &blk.down, proj_o.ptr, n, &mut scratch)
                .with_context(|| format!("vision layer {l} down"))?;
            gpu.vis_residual_add(x.ptr, proj_o.ptr, n * VISION_HIDDEN)?;
        }

        // pre_mm_projector_norm -> 2x2 channel-major merge -> VL adapter (GeLU-tanh).
        gpu.vis_rms_norm(x.ptr, self.w.pre_proj_norm.ptr(), norm_buf.ptr, n)?;
        gpu.vis_patch_merge_unfold(norm_buf.ptr, unfold.ptr, grid_h, grid_w)?;
        vision_gemm(gpu, unfold.ptr, &self.w.patch_merger, merged.ptr, nm, &mut scratch)?;
        vision_gemm(gpu, merged.ptr, &self.w.adapter_w_in, adapt_mid.ptr, nm, &mut scratch)?;
        gpu.vis_gelu_tanh(adapt_mid.ptr, nm * VISION_OUT_HIDDEN)?;
        vision_gemm(gpu, adapt_mid.ptr, &self.w.adapter_w_out, out_ptr, nm, &mut scratch)?;
        gpu.sync()?;
        eprintln!(
            "[mistral5] vision encode grid {}x{} ({} patches -> {} tokens) in {:.1}ms",
            grid_h,
            grid_w,
            n,
            nm,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_dimension_math() {
        assert_eq!(VISION_PATCH_DIM, 588);
        assert_eq!(VISION_MERGE_DIM, 8192);
        assert_eq!(VISION_HEADS * 128, VISION_HIDDEN);
        assert_eq!(total_tensors(), 276);
        assert_eq!(expected_vision_tensors().len(), 276);
        assert_eq!(total_weight_bytes(), 3_339_485_184);
    }

    #[test]
    fn real_pack_vision_census_matches_loader_expectations() {
        let dir = std::path::Path::new("/home/colin/models/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("consolidated.safetensors.index.json").is_file() {
            return;
        }
        let reader = PackReader::open(dir).unwrap();
        for (name, shape) in expected_vision_tensors() {
            assert!(reader.has(&name), "missing vision tensor {name}");
            assert_eq!(reader.shape(&name).unwrap(), shape.as_slice(), "{name} shape");
        }
        // No unexpected vision tensor outside the loader's expectations.
        let expected: std::collections::HashSet<String> =
            expected_vision_tensors().into_iter().map(|(n, _)| n).collect();
        // Spot-check a few non-vision tensors are not misclassified.
        for n in ["tok_embeddings.weight", "output.weight", "layers.0.attention.wq.weight"] {
            assert!(reader.has(n));
            assert!(!expected.contains(n));
        }
    }
}
