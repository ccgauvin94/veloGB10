//! `hy4::tok` — Tokenizer wrapper & vision placeholder expansion for `Hy4-flash`.

use super::config::{
    HY4_EOS_TOKEN_ID, HY4_IMAGE_END_ID, HY4_IMAGE_NEWLINE_ID, HY4_IMAGE_START_ID,
    HY4_IMAGE_TOKEN_ID, HY4_THINK_END_ID, HY4_THINK_START_ID, HY4_VIDEO_TOKEN_ID,
};
use crate::tokenizer::QwenTokenizer;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;

pub fn load_tokenizer(dir: &Path) -> Result<Arc<QwenTokenizer>> {
    let tok_json = dir.join("tokenizer.json");
    let tok = QwenTokenizer::from_file(&tok_json.to_string_lossy())
        .with_context(|| format!("load Hy4 tokenizer from {}", tok_json.display()))?;
    Ok(Arc::new(tok))
}

/// Expand each `<｜hy_image_pad:opensource｜>` placeholder into `counts[img_idx]` (`= H_m * (W_m + 1)`)
/// tokens so `pos_map[t] >= 0` indexes directly into the flattened `[total_vis_tokens, H]` vision feature buffer.
pub fn expand_vision_placeholders(
    prompt_ids: &[u32],
    image_token_counts: &[usize],
    image_token_id: u32,
    video_token_id: u32,
) -> Result<(Vec<u32>, Vec<i32>)> {
    if image_token_counts.is_empty() {
        return Ok((prompt_ids.to_vec(), vec![-1; prompt_ids.len()]));
    }
    let total_vis: usize = image_token_counts.iter().sum();
    let mut out_ids = Vec::with_capacity(prompt_ids.len() + total_vis);
    let mut pos_map = Vec::with_capacity(prompt_ids.len() + total_vis);
    let mut img_idx = 0usize;
    let mut vis_cursor = 0i32;

    for &id in prompt_ids {
        if id == image_token_id || id == video_token_id {
            let cnt = image_token_counts.get(img_idx).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "prompt contains more image placeholders than decoded images ({})",
                    image_token_counts.len()
                )
            })?;
            img_idx += 1;
            for _ in 0..cnt {
                out_ids.push(image_token_id);
                pos_map.push(vis_cursor);
                vis_cursor += 1;
            }
        } else {
            out_ids.push(id);
            pos_map.push(-1);
        }
    }
    anyhow::ensure!(
        img_idx == image_token_counts.len(),
        "decoded {} images but prompt contained only {img_idx} image placeholders",
        image_token_counts.len()
    );
    let _ = (
        HY4_EOS_TOKEN_ID,
        HY4_IMAGE_START_ID,
        HY4_IMAGE_END_ID,
        HY4_IMAGE_TOKEN_ID,
        HY4_IMAGE_NEWLINE_ID,
        HY4_THINK_START_ID,
        HY4_THINK_END_ID,
        HY4_VIDEO_TOKEN_ID,
    );
    Ok((out_ids, pos_map))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_hy4_vision_placeholders_maps_slots() {
        let prompt = vec![120000, 120118, 120120, 120119, 42, 120025];
        let (ids, pmap) =
            expand_vision_placeholders(&prompt, &[6], HY4_IMAGE_TOKEN_ID, HY4_VIDEO_TOKEN_ID)
                .unwrap();
        assert_eq!(
            ids,
            vec![120000, 120118, 120120, 120120, 120120, 120120, 120120, 120120, 120119, 42, 120025]
        );
        assert_eq!(pmap, vec![-1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1]);
    }
}
