//! Pixtral vision support for Mistral 5 Nano: image preprocessing (decode, exact
//! mistral-common/OpenCV INTER_AREA resize, CLIP normalization, BF16 patch packing),
//! the 30-layer ViT weight loader + GPU forward, and the image-token layout helpers.
//!
//! The visual tower is **head-only** under TP2: rank 0 loads the full 3.34 GB BF16 tower
//! from the source pack, encodes each image, and broadcasts the merged/projected
//! `[token_count, 3072]` BF16 embeddings to the node by an in-place BF16 all-reduce
//! (head supplies the embeddings, node supplies zeros). The node never loads vision weights
//! and its per-rank shard is therefore unchanged.

pub mod preproc;
pub mod tower;

pub use preproc::{
    emit_image_placeholders, image_token_positions, pixtral_image_grid, process_image_bytes,
    process_image_url, process_image_url_cached, validate_image_placeholders, ImageProcessOptions,
    PixtralGrid, ProcessedImage, CLIP_MEAN, CLIP_STD,
};

use crate::mistral5::config::{HIDDEN, VISION_SPATIAL_MERGE};
use serde::{Deserialize, Serialize};

/// Maximum number of images accepted in one request.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Maximum total pre-split patches across all images in one request (~4 full 1540x1540 images).
pub const MAX_TOTAL_PATCHES: usize = 12_100 * 4;

/// Wire/lockstep metadata describing one image's span in the prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageMeta {
    /// Prompt token offset of the first `[IMG]` token.
    pub token_offset: usize,
    /// Number of `[IMG]` tokens = token_rows * token_cols (merged patches).
    pub token_count: usize,
    /// ViT patch grid height (even, multiple of spatial_merge_size).
    pub grid_h: usize,
    /// ViT patch grid width (even, multiple of spatial_merge_size).
    pub grid_w: usize,
}

impl ImageMeta {
    pub fn new(token_offset: usize, grid_h: usize, grid_w: usize) -> Self {
        let token_rows = grid_h / VISION_SPATIAL_MERGE;
        let token_cols = grid_w / VISION_SPATIAL_MERGE;
        Self {
            token_offset,
            token_count: token_rows * token_cols,
            grid_h,
            grid_w,
        }
    }

    pub fn token_rows(&self) -> usize {
        self.grid_h / VISION_SPATIAL_MERGE
    }

    pub fn token_cols(&self) -> usize {
        self.grid_w / VISION_SPATIAL_MERGE
    }

    /// Total prompt tokens occupied by this image including `[IMG_BREAK]`/`[IMG_END]`.
    pub fn placeholder_span(&self) -> usize {
        (self.token_cols() + 1) * self.token_rows()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.grid_h == 0
            || self.grid_w == 0
            || self.grid_h % VISION_SPATIAL_MERGE != 0
            || self.grid_w % VISION_SPATIAL_MERGE != 0
        {
            return Err(format!(
                "invalid image patch grid {}x{} (must be nonzero multiples of {VISION_SPATIAL_MERGE})",
                self.grid_h, self.grid_w
            ));
        }
        let patches = self.grid_h * self.grid_w;
        if patches > preproc::MAX_PATCHES {
            return Err(format!(
                "image patch grid {patch_count} exceeds maximum {MAX_PATCHES}",
                patch_count = patches,
                MAX_PATCHES = preproc::MAX_PATCHES
            ));
        }
        if patches / (VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE) != self.token_count {
            return Err(format!(
                "image token_count {} != grid {}x{} / {}",
                self.token_count,
                self.grid_h,
                self.grid_w,
                VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE
            ));
        }
        Ok(())
    }
}

/// One image ready for the head's vision tower.
#[derive(Clone, Debug)]
pub struct ImageInput {
    pub meta: ImageMeta,
    /// BF16 patch bits `[grid_h * grid_w, 588]` (C, ph, pw) layout.
    pub patches: Vec<u16>,
    /// 64-bit content hash of the encoded image bytes (vision/prefix cache identity).
    pub content_hash: u64,
}

impl ImageInput {
    pub fn from_processed(img: ProcessedImage, token_offset: usize) -> Self {
        let meta = ImageMeta::new(token_offset, img.grid_h, img.grid_w);
        Self {
            meta,
            patches: img.patches_bf16,
            content_hash: img.content_hash,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.meta.validate()?;
        let want = self.meta.grid_h * self.meta.grid_w * preproc::PATCH_DIM;
        if self.patches.len() != want {
            return Err(format!(
                "image at token_offset {}: expected {want} patch BF16 values (grid {}x{} x {}), got {}",
                self.meta.token_offset,
                self.meta.grid_h,
                self.meta.grid_w,
                preproc::PATCH_DIM,
                self.patches.len()
            ));
        }
        Ok(())
    }
}

/// Projected image embedding stride (model hidden = 3072 BF16 values per image token).
pub const VISION_OUT_HIDDEN: usize = HIDDEN;
