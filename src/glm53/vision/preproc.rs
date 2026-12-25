//! `glm53::vision::preproc` — `Glm5NextImageProcessor` image decoder (`data:` base64 / `file://` / path),
//! aspect-ratio-preserving smart resize (`factor = patch_size * merge_size = 28`), CLIP normalization,
//! `2x2` spatial-merge patch ordering (`[N_patches, 3 * 2 * 14 * 14 = 1176]` BF16), and exact
//! `Glm5NextVisionRotaryEmbedding` 2D axial `(cos, sin) [N_patches, 64]` tables!

use crate::glm53::config::VisionConfig;
use anyhow::{bail, ensure, Context, Result};
use base64::Engine;
use half::bf16;
use image::{imageops::FilterType, DynamicImage, GenericImageView};

pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
pub const DEFAULT_MIN_IMAGE_TOKENS: usize = 16;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;

#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// `(t=1, gh, gw)` where `gh = H / 14`, `gw = W / 14` (both multiples of `2`).
    pub grid_thw: [usize; 3],
    /// Flattened normalized patches `[N_patches, 3 * 2 * 14 * 14 = 1176]` as BF16 bits.
    pub patches_bf16: Vec<u16>,
    /// Axial 2D RoPE cosine table `[N_patches * 64]` F32.
    pub cos_f32: Vec<f32>,
    /// Axial 2D RoPE sine table `[N_patches * 64]` F32.
    pub sin_f32: Vec<f32>,
    /// Number of merged LLM vision tokens `(gh / 2) * (gw / 2)`.
    pub num_tokens: usize,
    /// Raw canonical pixel digest bytes for `prefix_pool::hash_vl_tag`.
    pub digest_bytes: Vec<u8>,
}

/// Decode an OpenAI `image_url.url` (`data:image/...;base64,...`, `file:///...`, or local path).
pub fn decode_image_source(src: &str) -> Result<(DynamicImage, Vec<u8>)> {
    let s = src.trim();
    let raw: Vec<u8> = if let Some(rest) = s.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| anyhow::anyhow!("unsupported data: URL (expected ;base64,)"))?;
        base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .context("base64 decode image_url")?
    } else if let Some(p) = s.strip_prefix("file://") {
        std::fs::read(p).with_context(|| format!("read image file {p}"))?
    } else if std::path::Path::new(s).is_file() {
        std::fs::read(s).with_context(|| format!("read image file {s}"))?
    } else {
        bail!("unsupported image_url '{s}' (use data:image/...;base64,... or file:// path)");
    };
    let img = image::load_from_memory(&raw).context("decode image bytes")?;
    Ok((img, raw))
}

/// Aspect-ratio-preserving smart resize to multiples of `factor = patch_size * spatial_merge_size` (`28`).
pub fn smart_resize(
    h: usize,
    w: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0, "image dimensions must be positive ({w}x{h})");
    let mut hb = ((h as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut wb = ((w as f64 / factor as f64).round() as usize).max(1) * factor;
    if hb * wb > max_pixels {
        let beta = ((h * w) as f64 / max_pixels as f64).sqrt();
        hb = (((h as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
        wb = (((w as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
    } else if hb * wb < min_pixels {
        let beta = (min_pixels as f64 / (h * w) as f64).sqrt();
        hb = (((h as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
        wb = (((w as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
    }
    Ok((hb, wb))
}

/// Preprocess a single image for `Glm5NextVisionModel`.
pub fn prepare_image(
    img: &DynamicImage,
    raw_bytes: &[u8],
    vcfg: &VisionConfig,
    max_image_tokens: usize,
) -> Result<PreparedImage> {
    let patch = vcfg.patch_size;
    let merge = vcfg.spatial_merge_size;
    let temporal = vcfg.temporal_patch_size;
    let factor = patch * merge; // 28
    let min_px = DEFAULT_MIN_IMAGE_TOKENS * factor * factor;
    let max_px = max_image_tokens.max(DEFAULT_MIN_IMAGE_TOKENS) * factor * factor;

    let (w0, h0) = img.dimensions();
    let (h, w) = smart_resize(h0 as usize, w0 as usize, factor, min_px, max_px)?;
    let rgb = if (w as u32, h as u32) != (w0, h0) {
        img.resize_exact(w as u32, h as u32, FilterType::CatmullRom).to_rgb8()
    } else {
        img.to_rgb8()
    };

    let gh = h / patch;
    let gw = w / patch;
    let bh = gh / merge;
    let bw = gw / merge;
    let n_patches = gh * gw;
    let wpv = vcfg.in_channels * temporal * patch * patch; // 3 * 2 * 14 * 14 = 1176

    let mut patches_bf16 = vec![0u16; n_patches * wpv];
    let mut cos_f32 = vec![0.0f32; n_patches * 64];
    let mut sin_f32 = vec![0.0f32; n_patches * 64];

    // Glm5NextVisionRotaryEmbedding: spatial_dim = 64 / 2 = 32 -> 16 inv_freqs
    let spatial_dim = (vcfg.head_dim / 2) as f32; // 32.0
    let mut inv_freq = [0.0f32; 16];
    for i in 0..16 {
        inv_freq[i] = 1.0 / vcfg.rope_theta.powf((2 * i) as f32 / spatial_dim);
    }

    // Precompute 256-entry BF16 lookup tables per RGB channel (eliminates per-pixel float math!)
    let mut chan_lut = [[0u16; 256]; 3];
    for c in 0..3 {
        let mean = CLIP_MEAN[c];
        let inv_std = 1.0 / CLIP_STD[c];
        for v in 0..256 {
            let val = (v as f32 / 255.0 - mean) * inv_std;
            chan_lut[c][v] = bf16::from_f32(val).to_bits();
        }
    }

    let raw_rgb = rgb.as_raw();
    let row_stride = w * 3;
    let patches_per_by = bw * merge * merge;

    let process_by = |by: usize, p_chunk: &mut [u16], c_chunk: &mut [f32], s_chunk: &mut [f32]| {
        let mut local_row = 0usize;
        for bx in 0..bw {
            for my in 0..merge {
                for mx in 0..merge {
                    let h_coord = by * merge + my;
                    let w_coord = bx * merge + mx;
                    let py0 = h_coord * patch;
                    let px0 = w_coord * patch;
                    let dst = &mut p_chunk[local_row * wpv..(local_row + 1) * wpv];
                    let mut k = 0usize;
                    let p2 = patch * patch;
                    for c in 0..3 {
                        let lut = &chan_lut[c];
                        let t0_start = k;
                        for dy in 0..patch {
                            let base = (py0 + dy) * row_stride + px0 * 3 + c;
                            for dx in 0..patch {
                                dst[k] = lut[raw_rgb[base + dx * 3] as usize];
                                k += 1;
                            }
                        }
                        for _t in 1..temporal {
                            dst.copy_within(t0_start..t0_start + p2, k);
                            k += p2;
                        }
                    }

                    // Recompose 2D RoPE: cat([freq_h(16), freq_w(16), freq_h(16), freq_w(16)]) = 64
                    let cr = &mut c_chunk[local_row * 64..(local_row + 1) * 64];
                    let sr = &mut s_chunk[local_row * 64..(local_row + 1) * 64];
                    for i in 0..16 {
                        let ah = (h_coord as f32) * inv_freq[i];
                        let aw = (w_coord as f32) * inv_freq[i];
                        let (sh, ch) = ah.sin_cos();
                        let (sw, cw) = aw.sin_cos();
                        cr[i] = ch;
                        cr[16 + i] = cw;
                        cr[32 + i] = ch;
                        cr[48 + i] = cw;
                        sr[i] = sh;
                        sr[16 + i] = sw;
                        sr[32 + i] = sh;
                        sr[48 + i] = sw;
                    }
                    local_row += 1;
                }
            }
        }
    };

    if bh < 4 {
        for by in 0..bh {
            let p_off = by * patches_per_by * wpv;
            let r_off = by * patches_per_by * 64;
            process_by(
                by,
                &mut patches_bf16[p_off..p_off + patches_per_by * wpv],
                &mut cos_f32[r_off..r_off + patches_per_by * 64],
                &mut sin_f32[r_off..r_off + patches_per_by * 64],
            );
        }
    } else {
        let p_ptr = crate::host_pool::SendMutPtr(patches_bf16.as_mut_ptr());
        let c_ptr = crate::host_pool::SendMutPtr(cos_f32.as_mut_ptr());
        let s_ptr = crate::host_pool::SendMutPtr(sin_f32.as_mut_ptr());
        crate::host_pool::parallel_for(bh, 1, |by0, by1| {
            for by in by0..by1 {
                let p_off = by * patches_per_by * wpv;
                let r_off = by * patches_per_by * 64;
                let (p_part, c_part, s_part) = unsafe {
                    (
                        p_ptr.slice_mut(p_off, patches_per_by * wpv),
                        c_ptr.slice_mut(r_off, patches_per_by * 64),
                        s_ptr.slice_mut(r_off, patches_per_by * 64),
                    )
                };
                process_by(by, p_part, c_part, s_part);
            }
        });
    }

    Ok(PreparedImage {
        grid_thw: [1, gh, gw],
        patches_bf16,
        cos_f32,
        sin_f32,
        num_tokens: bh * bw,
        digest_bytes: raw_bytes.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm53::config::VisionConfigRaw;

    #[test]
    fn smart_resize_and_axial_rope_shapes_match_glm5_next() {
        let vcfg: VisionConfig = VisionConfigRaw {
            depth: 24,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_heads: 16,
            out_hidden_size: 4096,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            projection_intermediate_size: 10240,
            rms_norm_eps: 1e-5,
            swiglu_limit: 10.0,
            attention_bias: true,
            in_channels: 3,
            rope_parameters: None,
        }
        .into();
        let img = DynamicImage::new_rgb8(224, 224);
        let prep = prepare_image(&img, b"synthetic224", &vcfg, 1024).unwrap();
        // 224 / 14 = 16x16 patches -> 8x8 = 64 merged tokens!
        assert_eq!(prep.grid_thw, [1, 16, 16]);
        assert_eq!(prep.num_tokens, 64);
        assert_eq!(prep.patches_bf16.len(), 256 * 1176);
        assert_eq!(prep.cos_f32.len(), 256 * 64);
        assert_eq!(prep.sin_f32.len(), 256 * 64);
    }
}
