//! Meta `Muse-Glimmer-1.5` Vision & Video preprocessing (`precompute.py` parity):
//!   - Image resize to `28`-aligned grid (`patch_size = 14`, `merge_size = 2`), LANCZOS resample,
//!     `[-1, 1]` normalization (`mean = 0.5, std = 0.5`), `[pt=2, c=3, ps=14, ps=14]` unfolding.
//!   - Video frame-pair resize to `56`-aligned grid (`2 * 2 * 14 = 56`), `pixel_perm [n_out, 4, 4]`
//!     for `2x2` spatial temporal pooling (`video_compression_ratio = 4`).
//!   - Exact `F.grid_sample(mode='bilinear', padding_mode='zeros', align_corners=False)` with
//!     `use_ij_pos_encoding` support for learned `32x32` position table interpolation.
//!   - 1-based 2D Axial RoPE `cos_2d`/`sin_2d` (`theta = 10000`, `half_dim = 48`) + `32x32` window
//!     sparse permutations `(sparse_perm, inv_perm, win_start, win_end)`.

use crate::muse_glimmer::config::MuseVisionConfig;
use anyhow::{bail, ensure, Context, Result};
use base64::Engine as _;
use image::{imageops::FilterType, DynamicImage, GenericImageView, ImageReader, Limits};
use std::io::Cursor;

pub const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
pub const MAX_VIDEO_FRAMES: usize = 600;

#[derive(Clone, Debug)]
pub struct PreparedVisionInput {
    pub grid_h: usize,
    pub grid_w: usize,
    pub n_patches: usize,
    pub n_out_tokens: usize,
    pub samples_per_pos: usize,
    /// `[n_patches * patch_dim]` BF16 bits (`[pt=2, c=3, ps, ps]`).
    pub patches_bf16: Vec<u16>,
    /// `[n_patches]` i32 sparse perm + inv perm.
    pub sparse_perm: Vec<i32>,
    pub inv_perm: Vec<i32>,
    /// Per-permuted-token sparse window `[win_start[p], win_end[p])`.
    pub win_start: Vec<i32>,
    pub win_end: Vec<i32>,
    /// `[n_out_tokens * merge^2 * samples_per_pos]` i32 patch indices for pooling + pixel shuffle.
    pub pixel_perm: Vec<i32>,
    /// Pre-interpolated position embeddings `[n_patches * hidden_size]` BF16 bits.
    pub pos_emb_bf16: Vec<u16>,
    /// Sparse-permuted 2D RoPE `[n_patches * (head_dim / 2)]` f32.
    pub cos_2d_perm: Vec<f32>,
    pub sin_2d_perm: Vec<f32>,
}

pub struct PreparedVideo {
    pub pairs: Vec<PreparedVisionInput>,
    /// Timestamp seconds for each pair's first frame.
    pub pair_times: Vec<f64>,
}

/// Choose closest-aspect `(height, width, n_out_tokens)` multiples of `cell_px` (`28` image / `56` video).
pub fn compute_grid_size(
    img_w: usize,
    img_h: usize,
    cell_px: usize,
    max_tokens: usize,
    tokens_per_cell: usize,
) -> Result<(usize, usize, usize)> {
    ensure!(img_w > 0 && img_h > 0 && cell_px > 0, "empty image {img_w}x{img_h}");
    let max_cells = (max_tokens / tokens_per_cell.max(1)).max(1);
    let mut i_nph = (img_h as f64) / (cell_px as f64);
    let mut i_npw = (img_w as f64) / (cell_px as f64);
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_cells as f64 {
        i_nph = (max_cells as f64 / ratio.max(1e-6)).sqrt();
        i_npw = i_nph * ratio;
    }
    let h_cands = [i_nph.floor().max(1.0) as usize, i_nph.ceil().max(1.0) as usize];
    let w_cands = [i_npw.floor().max(1.0) as usize, i_npw.ceil().max(1.0) as usize];
    let target_aspect = img_h as f64 / img_w as f64;
    let mut best: Option<(f64, usize, usize)> = None;
    for &nh in &h_cands {
        for &nw in &w_cands {
            if nh * nw <= max_cells {
                let err = ((nh as f64 / nw as f64) - target_aspect).abs();
                if best.is_none_or(|b| err < b.0) {
                    best = Some((err, nh, nw));
                }
            }
        }
    }
    let (nh, nw) = match best {
        Some((_, nh, nw)) => (nh, nw),
        None => (
            (i_nph.round() as usize).max(1).min(max_cells),
            (i_npw.round() as usize).max(1).min(max_cells),
        ),
    };
    Ok((nh * cell_px, nw * cell_px, nh * nw * tokens_per_cell))
}

pub fn decode_image_url(url: &str) -> Result<DynamicImage> {
    let trimmed = url.trim();
    let raw_bytes = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(',')
            .context("muse_glimmer vision: malformed data: URL")?;
        ensure!(meta.ends_with(";base64"), "muse_glimmer vision: only base64 data: URLs supported");
        let clean: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .context("muse_glimmer vision: invalid base64 image")?
    } else if std::path::Path::new(trimmed).is_file() {
        let meta = std::fs::metadata(trimmed)?;
        ensure!(meta.len() <= MAX_IMAGE_BYTES as u64, "image file exceeds size limit");
        std::fs::read(trimmed)?
    } else {
        bail!("muse_glimmer vision: unsupported image URL (pass data:...;base64,... or existing local path)");
    };

    ensure!(raw_bytes.len() <= MAX_IMAGE_BYTES, "image exceeds {} B limit", MAX_IMAGE_BYTES);
    let mut reader = ImageReader::new(Cursor::new(&raw_bytes))
        .with_guessed_format()
        .context("muse_glimmer vision: guess image format")?;
    let mut lim = Limits::default();
    lim.max_image_width = Some(MAX_IMAGE_DIM);
    lim.max_image_height = Some(MAX_IMAGE_DIM);
    lim.max_alloc = Some(MAX_IMAGE_PIXELS * 4);
    reader.limits(lim);
    let img = reader.decode().context("muse_glimmer vision: decode image")?;
    let (w, h) = img.dimensions();
    ensure!((w as u64) * (h as u64) <= MAX_IMAGE_PIXELS, "image exceeds 64 MP cap");
    Ok(img)
}

pub fn decode_video_frames(url: &str, vc: &MuseVisionConfig) -> Result<(Vec<DynamicImage>, Vec<f64>)> {
    let trimmed = url.trim();
    let bytes = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, b64) = rest.split_once(',').context("malformed video data: URL")?;
        ensure!(meta.ends_with(";base64"), "only base64 video data: URL supported");
        let clean: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD.decode(&clean)?
    } else if std::path::Path::new(trimmed).is_file() {
        std::fs::read(trimmed)?
    } else {
        bail!("muse_glimmer vision: unsupported video URL (pass data:video/...;base64,... or local file)");
    };

    // Decode frames uniformly at `DEFAULT_VIDEO_FPS` via system `ffmpeg` into raw RGB24 frames.
    let mut tmp = tempfile_path("mg_vid")?;
    std::fs::write(&tmp, &bytes)?;
    let out_dir = tmp.with_extension("frames");
    std::fs::create_dir_all(&out_dir)?;
    let pat = out_dir.join("f_%05d.png");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-v", "error", "-y",
            "-i", tmp.to_str().unwrap_or(""),
            "-vf", &format!("fps={DEFAULT_VIDEO_FPS}"),
            "-frames:v", &MAX_VIDEO_FRAMES.to_string(),
            pat.to_str().unwrap_or(""),
        ])
        .status();
    let _ = std::fs::remove_file(&tmp);
    let ok = status.as_ref().is_ok_and(|s| s.success());
    let mut paths: Vec<_> = std::fs::read_dir(&out_dir)?
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    paths.sort();
    let mut frames = Vec::with_capacity(paths.len());
    for p in &paths {
        if let Ok(img) = image::open(p) {
            frames.push(img);
        }
    }
    let _ = std::fs::remove_dir_all(&out_dir);
    tmp.set_extension("");
    if !ok || frames.is_empty() {
        bail!("ffmpeg failed to extract video frames");
    }
    let times: Vec<f64> = (0..frames.len()).map(|i| (i as f64) / DEFAULT_VIDEO_FPS).collect();
    let _ = vc;
    Ok((frames, times))
}

fn tempfile_path(prefix: &str) -> Result<std::path::PathBuf> {
    let dir = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    Ok(dir.join(format!("{prefix}_{}_{nanos}.bin", std::process::id())))
}

/// Patchify `[frames]` (`1` or `2` RGB images resized to `(H, W)`) into `[grid_h*grid_w, pt*3*ps*ps]`
/// BF16 values matching `precompute.py` `[t=0..pt, c=0..3, dy=0..ps, dx=0..ps]`.
pub fn patchify_frames_bf16(frames: &[&image::RgbImage], h: usize, w: usize, ps: usize, pt: usize) -> Vec<u16> {
    let gh = h / ps;
    let gw = w / ps;
    let pdim = pt * 3 * ps * ps;
    let mut out = vec![0u16; gh * gw * pdim];
    for py in 0..gh {
        for px in 0..gw {
            let p_idx = py * gw + px;
            let dst = &mut out[p_idx * pdim..(p_idx + 1) * pdim];
            let mut k = 0usize;
            for t in 0..pt {
                let rgb = frames[t.min(frames.len() - 1)];
                for c in 0..3 {
                    for dy in 0..ps {
                        let y = (py * ps + dy) as u32;
                        for dx in 0..ps {
                            let x = (px * ps + dx) as u32;
                            let v = (rgb.get_pixel(x, y)[c] as f32 / 255.0) * 2.0 - 1.0;
                            dst[k] = half::bf16::from_f32(v).to_bits();
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact PyTorch `F.grid_sample(pos_table, pos_xy, mode='bilinear', padding_mode='zeros', align_corners=False)`.
pub fn interpolate_pos_emb(
    pos_table_f32: &[f32],
    pos_h: usize,
    pos_w: usize,
    dim: usize,
    grid_h: usize,
    grid_w: usize,
    use_ij: bool,
) -> Vec<u16> {
    let mut out = vec![0u16; grid_h * grid_w * dim];
    let inv_h = 1.0f64 / (grid_h as f64);
    let inv_w = 1.0f64 / (grid_w as f64);
    let ys: Vec<f64> = if grid_h == 1 {
        vec![0.0]
    } else {
        (0..grid_h)
            .map(|i| -1.0 + inv_h + (i as f64) * ((2.0 - 2.0 * inv_h) / ((grid_h - 1) as f64)))
            .collect()
    };
    let xs: Vec<f64> = if grid_w == 1 {
        vec![0.0]
    } else {
        (0..grid_w)
            .map(|i| -1.0 + inv_w + (i as f64) * ((2.0 - 2.0 * inv_w) / ((grid_w - 1) as f64)))
            .collect()
    };

    for ih in 0..grid_h {
        for iw in 0..grid_w {
            let (gx, gy) = if use_ij { (xs[iw], ys[ih]) } else { (ys[ih], xs[iw]) };
            let ix = ((gx + 1.0) * (pos_w as f64) - 1.0) * 0.5;
            let iy = ((gy + 1.0) * (pos_h as f64) - 1.0) * 0.5;
            let x0 = ix.floor() as isize;
            let y0 = iy.floor() as isize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let wx1 = (ix - (x0 as f64)) as f32;
            let wx0 = 1.0f32 - wx1;
            let wy1 = (iy - (y0 as f64)) as f32;
            let wy0 = 1.0f32 - wy1;
            let p_idx = ih * grid_w + iw;
            let dst = &mut out[p_idx * dim..(p_idx + 1) * dim];

            let sample = |yy: isize, xx: isize, w: f32, acc: &mut [f32]| {
                if yy >= 0 && (yy as usize) < pos_h && xx >= 0 && (xx as usize) < pos_w {
                    let row = (yy as usize) * pos_w + (xx as usize);
                    let src = &pos_table_f32[row * dim..(row + 1) * dim];
                    for c in 0..dim {
                        acc[c] += src[c] * w;
                    }
                }
            };
            let mut acc = vec![0.0f32; dim];
            sample(y0, x0, wy0 * wx0, &mut acc);
            sample(y0, x1, wy0 * wx1, &mut acc);
            sample(y1, x0, wy1 * wx0, &mut acc);
            sample(y1, x1, wy1 * wx1, &mut acc);
            for c in 0..dim {
                dst[c] = half::bf16::from_f32(acc[c]).to_bits();
            }
        }
    }
    out
}

pub fn make_2d_rope(grid_h: usize, grid_w: usize, vc: &MuseVisionConfig) -> (Vec<f32>, Vec<f32>) {
    let half_dim = vc.head_dim / 2;
    let quarter = half_dim / 2;
    let n_tokens = grid_h * grid_w;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / vc.rope_theta.powf((2 * k) as f64 / (half_dim as f64)))
        .collect();
    let mut cos = vec![0.0f32; n_tokens * half_dim];
    let mut sin = vec![0.0f32; n_tokens * half_dim];
    for ih in 0..grid_h {
        let fh = (ih + 1) as f64;
        for iw in 0..grid_w {
            let fw = (iw + 1) as f64;
            let p = ih * grid_w + iw;
            let cd = &mut cos[p * half_dim..(p + 1) * half_dim];
            let sd = &mut sin[p * half_dim..(p + 1) * half_dim];
            for k in 0..quarter {
                let (sw, cw) = (fw * inv_freq[k]).sin_cos();
                let (sh, ch) = (fh * inv_freq[k]).sin_cos();
                cd[k] = cw as f32;
                sd[k] = sw as f32;
                cd[quarter + k] = ch as f32;
                sd[quarter + k] = sh as f32;
            }
        }
    }
    (cos, sin)
}

pub fn build_sparse_windows(
    grid_h: usize,
    grid_w: usize,
    win: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let n_tokens = grid_h * grid_w;
    let bh = grid_h.div_ceil(win);
    let bw = grid_w.div_ceil(win);
    let mut sparse_perm = Vec::with_capacity(n_tokens);
    let mut inv_perm = vec![0i32; n_tokens];
    let mut win_start = vec![0i32; n_tokens];
    let mut win_end = vec![0i32; n_tokens];
    for by in 0..bh {
        let y0 = by * win;
        let y1 = (y0 + win).min(grid_h);
        for bx in 0..bw {
            let x0 = bx * win;
            let x1 = (x0 + win).min(grid_w);
            let blk_start = sparse_perm.len() as i32;
            let blk_len = ((y1 - y0) * (x1 - x0)) as i32;
            let blk_end = blk_start + blk_len;
            for y in y0..y1 {
                for x in x0..x1 {
                    let orig = y * grid_w + x;
                    let perm_pos = sparse_perm.len();
                    sparse_perm.push(orig as i32);
                    inv_perm[orig] = perm_pos as i32;
                    win_start[perm_pos] = blk_start;
                    win_end[perm_pos] = blk_end;
                }
            }
        }
    }
    (sparse_perm, inv_perm, win_start, win_end)
}

pub fn build_pixel_perm_image(grid_h: usize, grid_w: usize, f: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(grid_h * grid_w);
    for ty in 0..(grid_h / f) {
        for tx in 0..(grid_w / f) {
            for fy in 0..f {
                for fx in 0..f {
                    out.push(((ty * f + fy) * grid_w + (tx * f + fx)) as i32);
                }
            }
        }
    }
    out
}

pub fn build_pixel_perm_video(grid_h: usize, grid_w: usize, f: usize) -> Vec<i32> {
    let step = 2 * f;
    let mut out = Vec::with_capacity(grid_h * grid_w);
    for by in 0..(grid_h / step) {
        for bx in 0..(grid_w / step) {
            for fy in 0..f {
                for fx in 0..f {
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let y = by * step + fy * 2 + sy;
                            let x = bx * step + fx * 2 + sx;
                            out.push((y * grid_w + x) as i32);
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn prepare_image(
    img: &DynamicImage,
    pos_table_f32: &[f32],
    vc: &MuseVisionConfig,
    max_tokens: Option<usize>,
) -> Result<PreparedVisionInput> {
    let (w0, h0) = img.dimensions();
    let cell = vc.patch_size * vc.merge_size; // 28
    let cap = max_tokens.unwrap_or(vc.max_image_tokens).max(1);
    let (h, w, n_out) = compute_grid_size(w0 as usize, h0 as usize, cell, cap, 1)?;
    let resized = img.resize_exact(w as u32, h as u32, FilterType::Lanczos3).to_rgb8();
    let patches_bf16 = patchify_frames_bf16(&[&resized], h, w, vc.patch_size, vc.patch_temporal);
    build_prepared_common(patches_bf16, h / vc.patch_size, w / vc.patch_size, n_out, 1, pos_table_f32, vc)
}

pub fn prepare_video_pair(
    frame0: &DynamicImage,
    frame1: &DynamicImage,
    pos_table_f32: &[f32],
    vc: &MuseVisionConfig,
    max_frame_tokens: Option<usize>,
) -> Result<PreparedVisionInput> {
    let (w0, h0) = frame0.dimensions();
    let f = vc.merge_size;
    let cell = 2 * f * vc.patch_size; // 56
    let cap = max_frame_tokens.unwrap_or(vc.max_video_frame_tokens).max(1);
    let (h, w, n_out) = compute_grid_size(w0 as usize, h0 as usize, cell, cap, 1)?;
    let r0 = frame0.resize_exact(w as u32, h as u32, FilterType::Lanczos3).to_rgb8();
    let r1 = frame1.resize_exact(w as u32, h as u32, FilterType::Lanczos3).to_rgb8();
    let patches_bf16 = patchify_frames_bf16(&[&r0, &r1], h, w, vc.patch_size, vc.patch_temporal);
    let samples = vc.video_compression_ratio.max(1);
    build_prepared_common(patches_bf16, h / vc.patch_size, w / vc.patch_size, n_out, samples, pos_table_f32, vc)
}

fn build_prepared_common(
    patches_bf16: Vec<u16>,
    grid_h: usize,
    grid_w: usize,
    n_out_tokens: usize,
    samples_per_pos: usize,
    pos_table_f32: &[f32],
    vc: &MuseVisionConfig,
) -> Result<PreparedVisionInput> {
    let n_patches = grid_h * grid_w;
    let pos_grid = (vc.position_embedding_size as f64).sqrt().round() as usize;
    ensure!(pos_grid * pos_grid == vc.position_embedding_size, "pos_table not square");
    let pos_emb_bf16 = interpolate_pos_emb(pos_table_f32, pos_grid, pos_grid, vc.hidden_size, grid_h, grid_w, vc.use_ij_pos_encoding);
    let (cos_raw, sin_raw) = make_2d_rope(grid_h, grid_w, vc);
    let (sparse_perm, inv_perm, win_start, win_end) = build_sparse_windows(grid_h, grid_w, vc.window_size);
    let half_dim = vc.head_dim / 2;
    let mut cos_2d_perm = vec![0.0f32; n_patches * half_dim];
    let mut sin_2d_perm = vec![0.0f32; n_patches * half_dim];
    for (dst_p, &orig_p) in sparse_perm.iter().enumerate() {
        let s = orig_p as usize;
        cos_2d_perm[dst_p * half_dim..(dst_p + 1) * half_dim].copy_from_slice(&cos_raw[s * half_dim..(s + 1) * half_dim]);
        sin_2d_perm[dst_p * half_dim..(dst_p + 1) * half_dim].copy_from_slice(&sin_raw[s * half_dim..(s + 1) * half_dim]);
    }
    let pixel_perm = if samples_per_pos > 1 {
        build_pixel_perm_video(grid_h, grid_w, vc.merge_size)
    } else {
        build_pixel_perm_image(grid_h, grid_w, vc.merge_size)
    };
    Ok(PreparedVisionInput {
        grid_h,
        grid_w,
        n_patches,
        n_out_tokens,
        samples_per_pos,
        patches_bf16,
        sparse_perm,
        inv_perm,
        win_start,
        win_end,
        pixel_perm,
        pos_emb_bf16,
        cos_2d_perm,
        sin_2d_perm,
    })
}
