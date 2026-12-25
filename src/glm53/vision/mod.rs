//! `glm53::vision` — Multimodal vision preprocessing, lazy rank-0 GPU ViT (`Glm5NextVisionModel`),
//! and `prefix_pool::hash_vl_tag` digest helper for GLM-5.3-Flash (`Glm5NextForConditionalGeneration`).

pub mod preproc;
pub mod tower;

use self::preproc::{decode_image_source, prepare_image, PreparedImage};
use crate::glm53::config::VisionConfig;
use anyhow::Result;

/// Decode and preprocess all `image_url` strings for one request, returning `(prepared_images, vl_digest)`.
pub fn prepare_request_images(
    image_urls: &[String],
    vcfg: &VisionConfig,
    max_image_tokens: usize,
) -> Result<(Vec<PreparedImage>, u64)> {
    if image_urls.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut prepared = Vec::with_capacity(image_urls.len());
    for url in image_urls {
        let (img, raw) = decode_image_source(url)?;
        prepared.push(prepare_image(&img, &raw, vcfg, max_image_tokens)?);
    }
    let refs: Vec<&[u8]> = prepared.iter().map(|p| p.digest_bytes.as_slice()).collect();
    let digest = crate::prefix_pool::hash_vl_tag(&refs);
    Ok((prepared, digest))
}
