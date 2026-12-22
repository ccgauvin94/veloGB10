//! Pixtral image decoding and preprocessing matching mistral-common `ImageEncoder`
//! (Tekken v15) and the C++/CUDA reference (`src/text/image_processor.cpp` in
//! chonkengine-dual-sparks):
//!   - decode base64 data URIs (`data:image/...;base64,...`), all common formats supported
//!     by the `image` crate (PNG, JPEG, WebP, GIF);
//!   - composite alpha onto white RGB;
//!   - clamp longest edge to `max_image_size` = 1540 (Python `round`, ties-to-even), compute
//!     merged token grid `w_tok = ceil(w / 28)`, `h_tok = ceil(h / 28)`;
//!   - resize with exact OpenCV INTER_AREA (box downscale / area upscale) to
//!     `(w_tok * 28, h_tok * 28)`;
//!   - normalize with CLIP mean/std, pack row-major BF16 patches `[grid_h * grid_w, 588]`
//!     in `(ch, py, px)` order;
//!   - emit the Mistral v15 image placeholder sequence: per token row `w_tok` copies of
//!     `[IMG]`, followed by `[IMG_BREAK]` (or `[IMG_END]` on the last row).

use crate::mistral5::config::{
    TOK_IMG, TOK_IMG_BREAK, TOK_IMG_END, VISION_PATCH_SIZE, VISION_SPATIAL_MERGE,
};
use anyhow::{anyhow, bail, Result};
use base64::Engine as _;
use image::{ImageReader, Limits};
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};

/// Maximum encoded image bytes accepted before base64 decode (32 MiB).
pub const MAX_ENCODED_BYTES: usize = 32 << 20;
/// Decoded pixel safety limit (64 MP).
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;
/// Maximum decoded dimension on either axis.
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum patch grid side (`max_image_size / patch_size` = 110).
pub const MAX_GRID_SIDE: usize = 1540 / VISION_PATCH_SIZE;
/// Maximum patches per image (110 * 110 = 12100).
pub const MAX_PATCHES: usize = MAX_GRID_SIDE * MAX_GRID_SIDE;
/// Patch element count (3 * 14 * 14 = 588).
pub const PATCH_DIM: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE;

/// CLIP normalization constants used by `ImageEncoder.transform_image`.
pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Clone, Debug)]
pub struct ProcessedImage {
    /// ViT patch grid height (padding-free, even; multiple of spatial_merge_size).
    pub grid_h: usize,
    /// ViT patch grid width (even; multiple of spatial_merge_size).
    pub grid_w: usize,
    /// Raw BF16 bits, shape `[grid_h * grid_w, 588]` in `(C, ph, pw)` layout.
    pub patches_bf16: Vec<u16>,
    /// 64-bit content hash of the encoded image bytes (prefix-cache identity).
    pub content_hash: u64,
}

impl ProcessedImage {
    pub fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }
    pub fn token_rows(&self) -> usize {
        self.grid_h / VISION_SPATIAL_MERGE
    }
    pub fn token_cols(&self) -> usize {
        self.grid_w / VISION_SPATIAL_MERGE
    }
    pub fn num_image_tokens(&self) -> usize {
        self.token_rows() * self.token_cols()
    }
    /// Total placeholder tokens in the prompt: rows * (cols + 1) including breaks/end.
    pub fn total_placeholder_tokens(&self) -> usize {
        (self.token_cols() + 1) * self.token_rows()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageProcessOptions {
    pub max_image_size: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub max_encoded_bytes: usize,
}

impl Default for ImageProcessOptions {
    fn default() -> Self {
        Self {
            max_image_size: 1540,
            patch_size: VISION_PATCH_SIZE,
            merge_size: VISION_SPATIAL_MERGE,
            max_encoded_bytes: MAX_ENCODED_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixtralGrid {
    pub width_tokens: usize,
    pub height_tokens: usize,
    pub resized_w: usize,
    pub resized_h: usize,
}

/// Exact mistral-common `ImageEncoder._image_to_num_tokens` geometry.
pub fn pixtral_image_grid(
    height: usize,
    width: usize,
    max_image_size: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<PixtralGrid> {
    if height == 0 || width == 0 {
        bail!("image dimensions must be positive");
    }
    let mut w = width;
    let mut h = height;
    let ratio = (h as f64 / max_image_size as f64).max(w as f64 / max_image_size as f64);
    if ratio > 1.0 {
        w = ((w as f64 / ratio).round_ties_even() as i64).max(1) as usize;
        h = ((h as f64 / ratio).round_ties_even() as i64).max(1) as usize;
    }
    let stride = patch_size * merge_size; // 14 * 2 = 28
    let w_tok = (w - 1) / stride + 1;
    let h_tok = (h - 1) / stride + 1;
    Ok(PixtralGrid {
        width_tokens: w_tok,
        height_tokens: h_tok,
        resized_w: w_tok * stride,
        resized_h: h_tok * stride,
    })
}

#[inline]
fn float_to_bf16_rn(x: f32) -> u16 {
    let u = x.to_bits();
    let lsb = (u >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    if (u & 0x7f80_0000) == 0x7f80_0000 && (u & 0x007f_ffff) != 0 {
        return ((u >> 16) | 0x0040) as u16;
    }
    ((u.wrapping_add(rounding_bias)) >> 16) as u16
}

fn fnv1a_hash(data: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h ^= data.len() as u64;
    h = h.wrapping_mul(1099511628211);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// Composite RGBA onto a white background (mistral-common `_convert_to_rgb`).
fn rgba_to_rgb_white(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
    let npix = w * h;
    let mut rgb = vec![0u8; npix * 3];
    for i in 0..npix {
        let a = rgba[i * 4 + 3] as u32;
        if a == 255 {
            rgb[i * 3] = rgba[i * 4];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        } else {
            let inv = 255 - a;
            for c in 0..3 {
                let v = rgba[i * 4 + c] as u32;
                rgb[i * 3 + c] = ((v * a + 255 * inv + 127) / 255) as u8;
            }
        }
    }
    rgb
}

/// Separable 1-D OpenCV INTER_AREA resampling in f32, matching the reference C++ exactly.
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
        // Downscale: exact box integration over [fx0, fx1).
        let inv_scale = 1.0 / scale;
        for dx in 0..dst_len {
            let fx0 = dx as f64 * scale;
            let fx1 = (dx + 1) as f64 * scale;
            let mut sx0 = fx0.floor() as i64;
            let mut sx1 = fx1.ceil() as i64;
            sx0 = sx0.clamp(0, src_len as i64 - 1);
            sx1 = sx1.clamp(sx0 + 1, src_len as i64);
            let (sx0, sx1) = (sx0 as usize, sx1 as usize);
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
        // Upscale: OpenCV INTER_AREA upscale weights.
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
                dst[dx * dst_stride + c] = src[sx * src_stride + c] * w0 + src[sx1 * src_stride + c] * w1;
            }
        }
    }
}

/// Resize RGB uint8 `[src_h, src_w, 3]` to `[dst_h, dst_w, 3]` in float32 using exact
/// OpenCV INTER_AREA (separable horizontal then vertical pass).
fn resize_rgb_area_f32(rgb: &[u8], src_h: usize, src_w: usize, dst_h: usize, dst_w: usize) -> Vec<f32> {
    let src_f: Vec<f32> = rgb.iter().map(|&b| b as f32).collect();
    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3].
    let mut tmp = vec![0.0f32; src_h * dst_w * 3];
    for y in 0..src_h {
        let src_row = &src_f[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_row = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        resize_area_1d(src_row, src_w, 3, dst_row, dst_w, 3, 3);
    }
    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3].
    let mut dst = vec![0.0f32; dst_h * dst_w * 3];
    let row_stride = dst_w * 3;
    for x in 0..dst_w {
        resize_area_1d(
            &tmp[x * 3..],
            src_h,
            row_stride,
            &mut dst[x * 3..],
            dst_h,
            row_stride,
            3,
        );
    }
    dst
}

/// Pack resized f32 RGB `[dst_h, dst_w, 3]` (0..255) into Pixtral patch input layout
/// `[grid_h * grid_w, 588]` BF16, matching `pack_image_patches` in pixtral.py.
fn pack_pixtral_patches_bf16(rgb_f32: &[f32], dst_h: usize, dst_w: usize) -> Vec<u16> {
    let p = VISION_PATCH_SIZE;
    let grid_h = dst_h / p;
    let grid_w = dst_w / p;
    let mut out = vec![0u16; grid_h * grid_w * PATCH_DIM];
    for pr in 0..grid_h {
        for pc in 0..grid_w {
            let dst = &mut out[(pr * grid_w + pc) * PATCH_DIM..(pr * grid_w + pc + 1) * PATCH_DIM];
            for ch in 0..3 {
                let inv_255_std = 1.0f32 / (255.0f32 * CLIP_STD[ch]);
                let bias = -CLIP_MEAN[ch] / CLIP_STD[ch];
                for py in 0..p {
                    let sy = pr * p + py;
                    for px in 0..p {
                        let sx = pc * p + px;
                        let v = rgb_f32[(sy * dst_w + sx) * 3 + ch];
                        let norm = v * inv_255_std + bias;
                        let idx = (ch * p + py) * p + px;
                        dst[idx] = float_to_bf16_rn(norm);
                    }
                }
            }
        }
    }
    out
}

/// Decode raw encoded image bytes into Pixtral BF16 patches.
pub fn process_image_bytes(
    data: &[u8],
    options: &ImageProcessOptions,
) -> Result<ProcessedImage> {
    if data.is_empty() {
        bail!("empty image data");
    }
    if data.len() > options.max_encoded_bytes {
        bail!(
            "encoded image ({} bytes) exceeds maximum allowed size ({} bytes)",
            data.len(),
            options.max_encoded_bytes
        );
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(512 * 1024 * 1024);
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| anyhow!("failed to read image header: {e}"))?;
    reader.limits(limits);
    let (w32, h32) = reader
        .into_dimensions()
        .map_err(|e| anyhow!("unsupported or corrupt image format: {e}"))?;
    if w32 == 0 || h32 == 0 {
        bail!("image dimensions must be positive");
    }
    if w32 > MAX_IMAGE_DIM
        || h32 > MAX_IMAGE_DIM
        || (w32 as u64) * (h32 as u64) > MAX_IMAGE_PIXELS
    {
        bail!(
            "image dimensions {w32}x{h32} exceed limits (max {MAX_IMAGE_DIM} per side, 64 MP)"
        );
    }
    let mut limits2 = Limits::default();
    limits2.max_image_width = Some(MAX_IMAGE_DIM);
    limits2.max_image_height = Some(MAX_IMAGE_DIM);
    limits2.max_alloc = Some(512 * 1024 * 1024);
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| anyhow!("failed to read image: {e}"))?;
    reader.limits(limits2);
    let dyn_img = reader
        .decode()
        .map_err(|e| anyhow!("failed to decode image: {e}"))?;
    let rgba = dyn_img.to_rgba8();
    let src_w = rgba.width() as usize;
    let src_h = rgba.height() as usize;
    let rgb = rgba_to_rgb_white(rgba.as_raw(), src_w, src_h);

    let grid = pixtral_image_grid(
        src_h,
        src_w,
        options.max_image_size,
        options.patch_size,
        options.merge_size,
    )?;
    let resized_f32 = resize_rgb_area_f32(&rgb, src_h, src_w, grid.resized_h, grid.resized_w);
    let grid_h = grid.height_tokens * options.merge_size;
    let grid_w = grid.width_tokens * options.merge_size;
    let patches_bf16 = pack_pixtral_patches_bf16(&resized_f32, grid.resized_h, grid.resized_w);
    Ok(ProcessedImage {
        grid_h,
        grid_w,
        patches_bf16,
        content_hash: fnv1a_hash(data),
    })
}

/// Decode a `data:image/...;base64,...` URI into Pixtral BF16 patches.
/// Remote `http(s)` URLs and local paths are rejected (no network/disk fetch).
pub fn process_image_url(url: &str, options: &ImageProcessOptions) -> Result<ProcessedImage> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some(comma) = rest.find(',') else {
            bail!("malformed image data URI (missing comma)");
        };
        let meta = &rest[..comma];
        if !meta.to_ascii_lowercase().contains(";base64") {
            bail!("image data URI must be base64-encoded (data:image/...;base64,...)");
        }
        let b64: String = rest[comma + 1..]
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        if b64.is_empty() {
            bail!("empty image data URI payload");
        }
        // Bound the decoded size before allocating.
        let max_b64 = options.max_encoded_bytes.saturating_mul(4) / 3 + 16;
        if b64.len() > max_b64 {
            bail!(
                "encoded image exceeds maximum allowed size ({} bytes)",
                options.max_encoded_bytes
            );
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&b64))
            .map_err(|e| anyhow!("invalid base64 image data URI: {e}"))?;
        return process_image_bytes(&bytes, options);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        bail!("remote image URLs are not supported; send the image as a data:image/...;base64,... URI");
    }
    bail!("unsupported image URL '{trimmed}': only data:image/...;base64,... URIs are supported");
}

// ---------------------------------------------------------------------------
// Process-wide LRU cache for repeated image preprocessing
// ---------------------------------------------------------------------------

/// Host-memory budget for cached `ProcessedImage` patches.
const PREPROC_CACHE_MAX_BYTES: usize = 256 << 20;

struct PreprocCacheEntry {
    key: u64,
    tick: u64,
    img: ProcessedImage,
}

#[derive(Default)]
struct PreprocCache {
    entries: Vec<PreprocCacheEntry>,
    total_bytes: usize,
    tick: u64,
}

impl PreprocCache {
    fn bytes_of(img: &ProcessedImage) -> usize {
        img.patches_bf16.len().saturating_mul(2)
    }

    fn get(&mut self, key: u64) -> Option<ProcessedImage> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.entries[pos].tick = tick;
        Some(self.entries[pos].img.clone())
    }

    fn insert(&mut self, key: u64, img: ProcessedImage) {
        let bytes = Self::bytes_of(&img);
        if bytes > PREPROC_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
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
            let e = self.entries.remove(oldest);
            self.total_bytes = self.total_bytes.saturating_sub(Self::bytes_of(&e.img));
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.total_bytes += bytes;
        self.entries.push(PreprocCacheEntry { key, tick, img });
    }
}

fn preproc_cache() -> &'static Mutex<PreprocCache> {
    static CACHE: OnceLock<Mutex<PreprocCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PreprocCache::default()))
}

fn preproc_cache_key(url: &str, options: &ImageProcessOptions) -> u64 {
    let mut h = fnv1a_hash(url.as_bytes());
    h ^= fnv1a_hash(&options.max_image_size.to_le_bytes()).rotate_left(13);
    h ^= fnv1a_hash(&options.patch_size.to_le_bytes()).rotate_left(29);
    h ^= fnv1a_hash(&options.merge_size.to_le_bytes()).rotate_left(41);
    h ^= fnv1a_hash(&options.max_encoded_bytes.to_le_bytes()).rotate_left(57);
    h
}

/// [`process_image_url`] with a process-wide LRU cache keyed on the data URI
/// and preprocessing options. Chat clients replay every image attachment in
/// the conversation history on each turn; re-decoding and re-resizing the
/// same images costs seconds per request.
pub fn process_image_url_cached(url: &str, options: &ImageProcessOptions) -> Result<ProcessedImage> {
    let key = preproc_cache_key(url, options);
    if let Ok(mut cache) = preproc_cache().lock() {
        if let Some(hit) = cache.get(key) {
            return Ok(hit);
        }
    }
    let img = process_image_url(url, options)?;
    if let Ok(mut cache) = preproc_cache().lock() {
        cache.insert(key, img.clone());
    }
    Ok(img)
}

/// Append the Mistral v15 image placeholder token sequence for a `grid_h x grid_w` patch grid:
/// each of the `h_tok` rows has `w_tok` copies of `[IMG]` followed by `[IMG_BREAK]`
/// (or `[IMG_END]` on the last row).
pub fn emit_image_placeholders(grid_h: usize, grid_w: usize, out: &mut Vec<u32>) -> Result<usize> {
    if grid_h == 0 || grid_w == 0 || grid_h % VISION_SPATIAL_MERGE != 0 || grid_w % VISION_SPATIAL_MERGE != 0 {
        bail!("invalid image patch grid {grid_h}x{grid_w}");
    }
    let h_tok = grid_h / VISION_SPATIAL_MERGE;
    let w_tok = grid_w / VISION_SPATIAL_MERGE;
    let offset = out.len();
    for row in 0..h_tok {
        for _ in 0..w_tok {
            out.push(TOK_IMG);
        }
        out.push(if row + 1 == h_tok { TOK_IMG_END } else { TOK_IMG_BREAK });
    }
    Ok(offset)
}

/// Scatter positions (prompt token indices) of the `[IMG]` tokens for one image,
/// in the same row-major order as the merged ViT output rows.
pub fn image_token_positions(token_offset: usize, grid_h: usize, grid_w: usize) -> Vec<usize> {
    let h_tok = grid_h / VISION_SPATIAL_MERGE;
    let w_tok = grid_w / VISION_SPATIAL_MERGE;
    let mut out = Vec::with_capacity(h_tok * w_tok);
    for r in 0..h_tok {
        for c in 0..w_tok {
            out.push(token_offset + r * (w_tok + 1) + c);
        }
    }
    out
}

/// Verify that `tokens[token_offset..token_offset+span]` is exactly the placeholder sequence
/// emitted for `grid_h x grid_w`, and that `token_count == h_tok * w_tok`.
pub fn validate_image_placeholders(
    tokens: &[u32],
    token_offset: usize,
    token_count: usize,
    grid_h: usize,
    grid_w: usize,
) -> Result<(), String> {
    if grid_h == 0 || grid_w == 0 || grid_h % VISION_SPATIAL_MERGE != 0 || grid_w % VISION_SPATIAL_MERGE != 0 {
        return Err(format!("invalid image grid {grid_h}x{grid_w}"));
    }
    let h_tok = grid_h / VISION_SPATIAL_MERGE;
    let w_tok = grid_w / VISION_SPATIAL_MERGE;
    if token_count != h_tok * w_tok {
        return Err(format!(
            "image token_count {token_count} != {h_tok}*{w_tok}"
        ));
    }
    let span = (w_tok + 1) * h_tok;
    let end = token_offset
        .checked_add(span)
        .ok_or_else(|| "image token offset overflow".to_string())?;
    if end > tokens.len() {
        return Err(format!(
            "image placeholder span {token_offset}..{end} exceeds prompt length {}",
            tokens.len()
        ));
    }
    for r in 0..h_tok {
        for c in 0..w_tok {
            let got = tokens[token_offset + r * (w_tok + 1) + c];
            if got != TOK_IMG {
                return Err(format!(
                    "image placeholder mismatch at token {}: expected [IMG]={TOK_IMG}, got {got}",
                    token_offset + r * (w_tok + 1) + c
                ));
            }
        }
        let sep_idx = token_offset + r * (w_tok + 1) + w_tok;
        let want_sep = if r + 1 == h_tok { TOK_IMG_END } else { TOK_IMG_BREAK };
        if tokens[sep_idx] != want_sep {
            return Err(format!(
                "image placeholder mismatch at token {sep_idx}: expected {want_sep}, got {}",
                tokens[sep_idx]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mistral5::config::{TOK_IMG, TOK_IMG_BREAK, TOK_IMG_END};

    #[test]
    fn pixtral_geometry_matches_reference_cases() {
        // Exact mistral-common ImageEncoder._image_to_num_tokens test cases.
        let g1 = pixtral_image_grid(200, 300, 1540, 14, 2).unwrap();
        assert_eq!((g1.width_tokens, g1.height_tokens), (11, 8));
        assert_eq!((g1.resized_w, g1.resized_h), (308, 224));

        let g2 = pixtral_image_grid(3080, 1540, 1540, 14, 2).unwrap();
        assert_eq!((g2.width_tokens, g2.height_tokens), (28, 55));
        assert_eq!((g2.resized_w, g2.resized_h), (784, 1540));

        let g3 = pixtral_image_grid(28, 28, 1540, 14, 2).unwrap();
        assert_eq!((g3.width_tokens, g3.height_tokens), (1, 1));
        assert_eq!((g3.resized_w, g3.resized_h), (28, 28));

        // Odd rounding ties: Python round(0.5)=0, round(1.5)=2.
        let g4 = pixtral_image_grid(224, 224, 1540, 14, 2).unwrap();
        assert_eq!((g4.width_tokens, g4.height_tokens), (8, 8));
        assert_eq!((g4.resized_w, g4.resized_h), (224, 224));
    }

    #[test]
    fn token_layout_and_validation() {
        // grid 16x22 patches -> 8 rows x 11 cols of merged tokens.
        let mut toks = vec![1u32, 2, 3];
        let off = emit_image_placeholders(16, 22, &mut toks).unwrap();
        assert_eq!(off, 3);
        let span = (11 + 1) * 8;
        assert_eq!(toks.len(), 3 + span);
        assert_eq!(toks[3], TOK_IMG);
        assert_eq!(toks[3 + 11], TOK_IMG_BREAK);
        assert_eq!(toks.last().copied(), Some(TOK_IMG_END));
        validate_image_placeholders(&toks, off, 88, 16, 22).unwrap();
        // Positions: row-major over [IMG] only, skipping breaks.
        let pos = image_token_positions(off, 16, 22);
        assert_eq!(pos.len(), 88);
        assert_eq!(pos[0], off);
        assert_eq!(pos[10], off + 10);
        assert_eq!(pos[11], off + 12); // next row starts after the break token
        assert_eq!(pos[87], off + 7 * 12 + 10);
        for &p in &pos {
            assert_eq!(toks[p], TOK_IMG);
        }
        // Wrong token count / wrong sequence rejected.
        assert!(validate_image_placeholders(&toks, off, 87, 16, 22).is_err());
        let mut bad = toks.clone();
        bad[off + 11] = TOK_IMG;
        assert!(validate_image_placeholders(&bad, off, 88, 16, 22).is_err());
    }

    fn solid_png_rgb(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut img = image::RgbImage::new(w, h);
        for px in img.pixels_mut() {
            *px = image::Rgb(rgb);
        }
        let mut out = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn preprocess_solid_color_patches_are_clip_normalized() {
        let png = solid_png_rgb(28, 28, [255, 0, 0]);
        let img = process_image_bytes(&png, &ImageProcessOptions::default()).unwrap();
        assert_eq!((img.grid_h, img.grid_w), (2, 2));
        assert_eq!(img.num_patches(), 4);
        assert_eq!(img.token_rows(), 1);
        assert_eq!(img.token_cols(), 1);
        assert_eq!(img.num_image_tokens(), 1);
        assert_eq!(img.total_placeholder_tokens(), 2);
        assert_eq!(img.patches_bf16.len(), 4 * PATCH_DIM);

        // Patch (0,0) channel 0 (R=255) -> (1 - meanR)/stdR; other channels (0) -> -mean/std.
        let patch = &img.patches_bf16[..PATCH_DIM];
        let expected: [f32; 3] = [
            (1.0 - CLIP_MEAN[0]) / CLIP_STD[0],
            (0.0 - CLIP_MEAN[1]) / CLIP_STD[1],
            (0.0 - CLIP_MEAN[2]) / CLIP_STD[2],
        ];
        for ch in 0..3 {
            let bits = patch[(ch * 14 + 0) * 14 + 0];
            let got = f32::from_bits((bits as u32) << 16);
            assert!(
                (got - expected[ch]).abs() < 0.02,
                "ch {ch}: got {got} want {}",
                expected[ch]
            );
            // Every pixel of the patch has the same value for a solid image.
            for i in 0..14 * 14 {
                assert_eq!(patch[ch * 196 + i], bits);
            }
        }
    }

    #[test]
    fn preprocess_alpha_composites_onto_white_and_handles_tiny_resize() {
        // RGBA fully transparent red -> white after compositing.
        let mut img = image::RgbaImage::new(10, 10);
        for px in img.pixels_mut() {
            *px = image::Rgba([255, 0, 0, 0]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let out = process_image_bytes(&png, &ImageProcessOptions::default()).unwrap();
        assert_eq!((out.grid_h, out.grid_w), (2, 2));
        let bits = out.patches_bf16[0];
        let got = f32::from_bits((bits as u32) << 16);
        let white = (1.0 - CLIP_MEAN[0]) / CLIP_STD[0];
        assert!((got - white).abs() < 0.05, "got {got} want {white}");
    }

    #[test]
    fn data_uri_and_error_paths() {
        let png = solid_png_rgb(28, 28, [0, 255, 0]);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let uri = format!("data:image/png;base64,{b64}");
        let img = process_image_url(&uri, &ImageProcessOptions::default()).unwrap();
        assert_eq!((img.grid_h, img.grid_w), (2, 2));
        // Whitespace inside base64 is tolerated.
        let wrapped = format!("data:image/png;base64,{}\n{}", &b64[..10], &b64[10..]);
        assert!(process_image_url(&wrapped, &ImageProcessOptions::default()).is_ok());

        for bad in [
            "http://example.com/a.png",
            "https://example.com/a.png",
            "/etc/passwd",
            "file:///etc/passwd",
            "data:image/png,rawbytes",
            "data:image/png;base64,***",
            "data:image/png;base64,",
        ] {
            assert!(process_image_url(bad, &ImageProcessOptions::default()).is_err(), "should reject {bad}");
        }
        assert!(process_image_bytes(&[1, 2, 3, 4], &ImageProcessOptions::default()).is_err());
    }

    #[test]
    fn cached_url_preprocess_reuses_and_matches_uncached() {
        let png = solid_png_rgb(28, 28, [0, 0, 255]);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let uri = format!("data:image/png;base64,{b64}");
        let a = process_image_url_cached(&uri, &ImageProcessOptions::default()).unwrap();
        let b = process_image_url_cached(&uri, &ImageProcessOptions::default()).unwrap();
        let raw = process_image_url(&uri, &ImageProcessOptions::default()).unwrap();
        assert_eq!(
            (a.grid_h, a.grid_w, a.content_hash),
            (b.grid_h, b.grid_w, b.content_hash)
        );
        assert_eq!(
            (a.grid_h, a.grid_w, a.content_hash),
            (raw.grid_h, raw.grid_w, raw.content_hash)
        );
        assert_eq!(a.patches_bf16, b.patches_bf16);
        let other = solid_png_rgb(28, 28, [255, 255, 0]);
        let other_b64 = base64::engine::general_purpose::STANDARD.encode(&other);
        let other_uri = format!("data:image/png;base64,{other_b64}");
        let c = process_image_url_cached(&other_uri, &ImageProcessOptions::default()).unwrap();
        assert_ne!(a.content_hash, c.content_hash);
    }

    #[test]
    fn max_image_size_rounding_caps_long_edge() {
        let g = pixtral_image_grid(4000, 2000, 1540, 14, 2).unwrap();
        assert!(g.resized_h <= 1540 && g.resized_w <= 1540);
        // ratio = 4000/1540; h=1540, w=770 -> ceil(770/28)=28 tokens, ceil(1540/28)=55.
        assert_eq!((g.height_tokens, g.width_tokens), (55, 28));
        assert_eq!((g.resized_h, g.resized_w), (1540, 784));
    }
}
