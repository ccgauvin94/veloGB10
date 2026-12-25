//! `nemochonk::vision::preproc` — Exact Pixtral image preprocessing for NemoChonk:
//!   1. Validate strict `data:image/...;base64,...` URI (no remote fetch or local file read)
//!      and enforce encoded byte / decoded dimension / pixel allocation safety limits.
//!   2. Decode PNG/JPEG/WebP/GIF (`image` crate) and composite RGBA onto solid white (`255, 255, 255`).
//!   3. Compute exact grid via `compute_image_grid` (`max_image_size = 1540`, multiple of `28`).
//!   4. Resize using exact separable 1-D OpenCV `INTER_AREA` (handles downscale, upscale,
//!      and mixed-axis extreme aspect ratios uniformly).
//!   5. Normalize RGB `[0, 1]` with CLIP mean/std (`[0.48145466, 0.4578275, 0.40821073]`,
//!      `[0.26862954, 0.26130258, 0.27577711]`) into contiguous CHW `Vec<f32>`.
//!   6. Cache preprocessed results in a 256 MiB host LRU + SHA-256 content hash for
//!      `VisionEmbedCache` & `hash_vl_tag` prefix disambiguation.

use crate::nemochonk::chat::tekken::TekkenImageConfig;
use crate::nemochonk::chat::template::compute_image_grid;
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use image::{GenericImageView, ImageReader, Limits};
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Maximum encoded image payload accepted per image (32 MiB).
pub const MAX_ENCODED_BYTES: usize = 32 << 20;
/// Maximum decoded pixel count (64 MP).
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;
/// Maximum decoded image side in pixels.
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum decoder heap allocation budget (512 MiB).
pub const MAX_DECODER_ALLOC_BYTES: u64 = 512 << 20;
/// Maximum images accepted per chat completion request.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Maximum aggregate unmerged ViT patches across all images in one request.
pub const MAX_TOTAL_PATCHES: usize = 48_400;
/// Host-memory budget for the preprocessed image LRU cache (256 MiB).
const PREPROC_CACHE_MAX_BYTES: usize = 256 << 20;

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Content hash of the original raw image bytes (SHA-256).
    pub sha256: [u8; 32],
    /// Resized height & width in pixels (both exact multiples of `28`).
    pub h_px: usize,
    pub w_px: usize,
    /// Unmerged patch grid (`h_p = h_px / 14`, `w_p = w_px / 14`).
    pub h_p: usize,
    pub w_p: usize,
    /// Merged vision token grid (`n_rows = h_p / 2`, `n_cols = w_p / 2`).
    pub n_rows: usize,
    pub n_cols: usize,
    /// Normalized CHW float32 tensor (`3 * h_px * w_px`).
    pub chw: Vec<f32>,
}

impl PreprocessedImage {
    #[inline]
    pub fn n_img_tokens(&self) -> usize {
        self.n_rows * self.n_cols
    }

    #[inline]
    pub fn n_patches(&self) -> usize {
        self.h_p * self.w_p
    }

    /// Deterministic 64-bit VL content tag for prefix cache disambiguation (`hash_vl_tag`).
    #[inline]
    pub fn vl_tag(&self) -> u64 {
        u64::from_le_bytes(self.sha256[..8].try_into().unwrap())
    }
}

/// Strictly decode an OpenAI `image_url.url` (`data:image/...;base64,...` only).
/// Rejects remote `http(s)://`, `file://`, and local filesystem paths.
pub fn decode_image_url_bytes_strict(url: &str) -> Result<Vec<u8>> {
    let s = url.trim();
    let Some(rest) = s.strip_prefix("data:") else {
        if s.starts_with("http://") || s.starts_with("https://") {
            bail!("remote image URLs are not supported; send a data:image/...;base64,... URI");
        }
        bail!("unsupported image URL: only data:image/...;base64,... URIs are supported");
    };
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| anyhow!("malformed image data URI (missing comma)"))?;
    if !meta.to_ascii_lowercase().contains(";base64") {
        bail!("image data URI must be base64-encoded (data:image/...;base64,...)");
    }
    let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        bail!("empty image data URI payload");
    }
    let max_b64 = MAX_ENCODED_BYTES.saturating_mul(4) / 3 + 16;
    if cleaned.len() > max_b64 {
        bail!(
            "encoded image exceeds maximum allowed size ({} bytes)",
            MAX_ENCODED_BYTES
        );
    }
    let raw = base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .context("base64 decode image_url")?;
    ensure!(
        raw.len() <= MAX_ENCODED_BYTES,
        "encoded image size {} exceeds max {MAX_ENCODED_BYTES} bytes",
        raw.len()
    );
    Ok(raw)
}

/// Separable 1-D OpenCV `INTER_AREA` resampling (adapted from PR #79 by `ccgauvin94`).
#[allow(clippy::too_many_arguments)]
fn resize_area_1d(
    src: &[f32],
    src_len: usize,
    src_stride: usize,
    dst: &mut [f32],
    dst_len: usize,
    dst_stride: usize,
    channels: usize,
) {
    if src_len == dst_len {
        for i in 0..dst_len {
            for c in 0..channels {
                dst[i * dst_stride + c] = src[i * src_stride + c];
            }
        }
        return;
    }
    let scale = src_len as f64 / dst_len as f64;
    if scale >= 1.0 {
        let inv_scale = 1.0 / scale;
        for dx in 0..dst_len {
            let fx0 = dx as f64 * scale;
            let fx1 = (dx + 1) as f64 * scale;
            let sx0 = (fx0.floor() as i64).clamp(0, src_len as i64 - 1) as usize;
            let sx1 = (fx1.ceil() as i64).clamp(sx0 as i64 + 1, src_len as i64) as usize;
            let mut acc = [0.0f32; 3];
            for sx in sx0..sx1 {
                let lo = fx0.max(sx as f64);
                let hi = fx1.min((sx + 1) as f64);
                let w = ((hi - lo) * inv_scale) as f32;
                for c in 0..channels {
                    acc[c] += src[sx * src_stride + c] * w;
                }
            }
            for c in 0..channels {
                dst[dx * dst_stride + c] = acc[c];
            }
        }
    } else {
        let inv_scale = dst_len as f64 / src_len as f64;
        for dx in 0..dst_len {
            let mut sx = (dx as f64 * scale).floor() as i64;
            let mut fx = (dx + 1) as f64 - (sx + 1) as f64 * inv_scale;
            fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
            if sx < 0 {
                sx = 0;
                fx = 0.0;
            }
            let mut sx1 = sx + 1;
            if sx1 >= src_len as i64 {
                sx = src_len as i64 - 1;
                sx1 = src_len as i64 - 1;
                fx = 0.0;
            }
            let w1 = fx as f32;
            let w0 = 1.0f32 - w1;
            let (sx, sx1) = (sx as usize, sx1 as usize);
            for c in 0..channels {
                dst[dx * dst_stride + c] =
                    src[sx * src_stride + c] * w0 + src[sx1 * src_stride + c] * w1;
            }
        }
    }
}

/// Resize RGB f32 `[sh, sw, 3]` to `[dh, dw, 3]` using exact separable OpenCV `INTER_AREA`.
fn resize_rgb_area(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<f32> {
    if sh == dh && sw == dw {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; sh * dw * 3];
    for y in 0..sh {
        let src_row = &src[y * sw * 3..(y + 1) * sw * 3];
        let dst_row = &mut tmp[y * dw * 3..(y + 1) * dw * 3];
        resize_area_1d(src_row, sw, 3, dst_row, dw, 3, 3);
    }
    let mut dst = vec![0.0f32; dh * dw * 3];
    let row_stride = dw * 3;
    for x in 0..dw {
        resize_area_1d(&tmp[x * 3..], sh, row_stride, &mut dst[x * 3..], dh, row_stride, 3);
    }
    dst
}

/// Preprocess raw image bytes into a normalized CHW tensor matching Pixtral's exact specification.
pub fn preprocess_image_bytes(raw: &[u8], cfg: TekkenImageConfig) -> Result<PreprocessedImage> {
    ensure!(!raw.is_empty(), "empty image bytes");
    ensure!(
        raw.len() <= MAX_ENCODED_BYTES,
        "encoded image size {} exceeds max {MAX_ENCODED_BYTES} bytes",
        raw.len()
    );
    let sha256: [u8; 32] = Sha256::digest(raw).into();

    let mut reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .context("detect image format")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    reader.limits(limits);
    let (ow_u32, oh_u32) = reader.into_dimensions().context("inspect image dimensions")?;
    ensure!(
        ow_u32 > 0 && oh_u32 > 0,
        "empty image {ow_u32}x{oh_u32}"
    );
    ensure!(
        ow_u32 <= MAX_IMAGE_DIM && oh_u32 <= MAX_IMAGE_DIM,
        "image dimensions {ow_u32}x{oh_u32} exceed max {MAX_IMAGE_DIM}"
    );
    ensure!(
        (ow_u32 as u64) * (oh_u32 as u64) <= MAX_IMAGE_PIXELS,
        "image pixel count {} exceeds max {MAX_IMAGE_PIXELS}",
        (ow_u32 as u64) * (oh_u32 as u64)
    );

    let mut dec_reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .context("reopen image format")?;
    let mut limits2 = Limits::default();
    limits2.max_image_width = Some(MAX_IMAGE_DIM);
    limits2.max_image_height = Some(MAX_IMAGE_DIM);
    limits2.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    dec_reader.limits(limits2);
    let img = dec_reader.decode().context("decode image bytes")?;
    let (ow_u32, oh_u32) = img.dimensions();
    let (ow, oh) = (ow_u32 as usize, oh_u32 as usize);
    ensure!(ow > 0 && oh > 0, "empty image {ow}x{oh}");

    // Composite RGBA onto solid white (255, 255, 255) -> RGB f32 in [0, 1]
    let rgba = img.to_rgba8();
    let mut rgb = vec![0.0f32; oh * ow * 3];
    for (i, px) in rgba.pixels().enumerate() {
        let a = px[3] as f32 / 255.0;
        let inv_a = 1.0 - a;
        rgb[i * 3] = (px[0] as f32 / 255.0) * a + inv_a;
        rgb[i * 3 + 1] = (px[1] as f32 / 255.0) * a + inv_a;
        rgb[i * 3 + 2] = (px[2] as f32 / 255.0) * a + inv_a;
    }

    let (n_cols, n_rows, w_px, h_px) = compute_image_grid(ow, oh, cfg);
    let resized = resize_rgb_area(&rgb, oh, ow, h_px, w_px);

    let plane = h_px * w_px;
    let mut chw = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        for c in 0..3 {
            chw[c * plane + i] = (resized[i * 3 + c] - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }

    Ok(PreprocessedImage {
        sha256,
        h_px,
        w_px,
        h_p: h_px / cfg.image_patch_size,
        w_p: w_px / cfg.image_patch_size,
        n_rows,
        n_cols,
        chw,
    })
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct PreprocCacheEntry {
    key: (u64, usize),
    sha256: [u8; 32],
    tick: u64,
    img: PreprocessedImage,
}

#[derive(Default)]
struct PreprocCache {
    entries: Vec<PreprocCacheEntry>,
    total_bytes: usize,
    tick: u64,
}

impl PreprocCache {
    fn bytes_of(img: &PreprocessedImage) -> usize {
        img.chw.len().saturating_mul(4)
    }

    fn get(&mut self, key: (u64, usize), sha256: &[u8; 32]) -> Option<PreprocessedImage> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.key == key && &e.sha256 == sha256)?;
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.entries[pos].tick = tick;
        Some(self.entries[pos].img.clone())
    }

    fn insert(&mut self, key: (u64, usize), sha256: [u8; 32], img: PreprocessedImage) {
        let bytes = Self::bytes_of(&img);
        if bytes > PREPROC_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.sha256 == sha256)
        {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(Self::bytes_of(&self.entries[pos].img));
            self.entries.remove(pos);
        }
        while self.total_bytes + bytes > PREPROC_CACHE_MAX_BYTES && !self.entries.is_empty() {
            let mut oldest = 0usize;
            for (i, e) in self.entries.iter().enumerate() {
                if e.tick < self.entries[oldest].tick {
                    oldest = i;
                }
            }
            let ev = self.entries.remove(oldest);
            self.total_bytes = self.total_bytes.saturating_sub(Self::bytes_of(&ev.img));
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.total_bytes += bytes;
        self.entries.push(PreprocCacheEntry {
            key,
            sha256,
            tick,
            img,
        });
    }
}

fn preproc_cache() -> &'static Mutex<PreprocCache> {
    static CACHE: OnceLock<Mutex<PreprocCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PreprocCache::default()))
}

fn preproc_cache_key(raw: &[u8], cfg: TekkenImageConfig) -> ([u8; 32], (u64, usize)) {
    let sha: [u8; 32] = Sha256::digest(raw).into();
    let mut cfg_bytes = [0u8; 24];
    cfg_bytes[..8].copy_from_slice(&cfg.max_image_size.to_le_bytes());
    cfg_bytes[8..16].copy_from_slice(&cfg.image_patch_size.to_le_bytes());
    cfg_bytes[16..24].copy_from_slice(&cfg.spatial_merge_size.to_le_bytes());
    let h = fnv1a64(&sha) ^ fnv1a64(&cfg_bytes).rotate_left(17);
    (sha, (h, raw.len()))
}

/// Strictly decode `data:image/...;base64,...` and preprocess with a 256 MiB process-wide LRU cache.
pub fn process_image_url_cached(url: &str, cfg: TekkenImageConfig) -> Result<PreprocessedImage> {
    let raw = decode_image_url_bytes_strict(url)?;
    let (sha, key) = preproc_cache_key(&raw, cfg);
    if let Ok(mut c) = preproc_cache().lock() {
        if let Some(hit) = c.get(key, &sha) {
            return Ok(hit);
        }
    }
    let img = preprocess_image_bytes(&raw, cfg)?;
    if let Ok(mut c) = preproc_cache().lock() {
        c.insert(key, sha, img.clone());
    }
    Ok(img)
}

/// Parallel multi-image decode/resize/normalize across `host_pool` (`ST-VIS-012`), preserving exact input order.
pub fn process_image_urls_batch(urls: &[&str], cfg: TekkenImageConfig) -> Result<Vec<PreprocessedImage>> {
    if urls.len() <= 1 {
        return urls.iter().map(|u| process_image_url_cached(u, cfg)).collect();
    }
    let mut results: Vec<Result<PreprocessedImage>> = (0..urls.len())
        .map(|_| Err(anyhow!("uninitialized")))
        .collect();
    let out_ptr = crate::host_pool::SendMutPtr(results.as_mut_ptr());
    crate::host_pool::parallel_for(urls.len(), 1, |start, end| {
        for idx in start..end {
            let r = process_image_url_cached(urls[idx], cfg);
            unsafe { out_ptr.write_at(idx, r) };
        }
    });
    results.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> TekkenImageConfig {
        TekkenImageConfig {
            max_image_size: 1540,
            image_patch_size: 14,
            spatial_merge_size: 2,
        }
    }

    #[test]
    fn strict_url_rejects_remote_and_local_paths() {
        assert!(decode_image_url_bytes_strict("https://example.com/a.png").is_err());
        assert!(decode_image_url_bytes_strict("http://127.0.0.1/a.png").is_err());
        assert!(decode_image_url_bytes_strict("file:///etc/passwd").is_err());
        assert!(decode_image_url_bytes_strict("/etc/passwd").is_err());
        assert!(decode_image_url_bytes_strict("data:image/png;base64,***").is_err());
    }

    #[test]
    fn separable_area_resize_handles_mixed_axis_ratios_and_lru_cache_hits() {
        let mut rgb = vec![0.0f32; 40 * 10 * 3];
        for y in 0..40 {
            for x in 0..10 {
                rgb[(y * 10 + x) * 3] = (y as f32) / 39.0;
                rgb[(y * 10 + x) * 3 + 1] = (x as f32) / 9.0;
            }
        }
        // Mixed axes: downscale height (40 -> 20) while upscaling width (10 -> 20).
        let out = resize_rgb_area(&rgb, 40, 10, 20, 20);
        assert_eq!(out.len(), 20 * 20 * 3);
        assert!(out.iter().all(|v| v.is_finite() && *v >= -1e-5 && *v <= 1.0001));

        // Encode tiny 4x4 PNG and exercise process_image_url_cached
        let mut png_bytes = Vec::new();
        let img = image::RgbImage::from_fn(4, 4, |x, _| {
            if x < 2 {
                image::Rgb([255, 0, 0])
            } else {
                image::Rgb([0, 0, 255])
            }
        });
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let url = format!("data:image/png;base64,{b64}");
        let p1 = process_image_url_cached(&url, test_cfg()).unwrap();
        let p2 = process_image_url_cached(&url, test_cfg()).unwrap();
        assert_eq!(p1.sha256, p2.sha256);
        assert_eq!(p1.chw, p2.chw);
    }
}
