//! `glm53::tok` — Tokenizer wrapper & special-token helper for GLM-5.3 & GLM-5.3-Flash
//! (`vocab_size = 154,880`, identical 36 special tokens `154820..=154855` across both checkpoints).

use super::config::{
    GLM53_EOS_IDS, GLM53_IMAGE_END_ID, GLM53_IMAGE_START_ID, GLM53_IMAGE_TOKEN_ID,
    GLM53_THINK_END_ID, GLM53_THINK_START_ID, GLM53_VIDEO_TOKEN_ID,
};
use crate::tokenizer::QwenTokenizer;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;

pub fn load_tokenizer(dir: &Path) -> Result<Arc<QwenTokenizer>> {
    let tok_json = dir.join("tokenizer.json");
    let tok = QwenTokenizer::from_file(&tok_json.to_string_lossy())
        .with_context(|| format!("load GLM-5.3 tokenizer from {}", tok_json.display()))?;
    Ok(Arc::new(tok))
}

/// Expand single `<|image|>` (`154854`) placeholders inside `<|begin_of_image|><|image|><|end_of_image|>`
/// spans into `counts[img_idx]` copies of `image_token_id`, and return `(expanded_ids, pos_map)` where
/// `pos_map[t] >= 0` gives the vision feature row index (`0..total_vis_tokens`) to splice at token `t`.
pub fn expand_vision_placeholders(
    prompt_ids: &[u32],
    image_token_counts: &[usize],
    image_token_id: u32,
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
        if id == image_token_id || id == GLM53_VIDEO_TOKEN_ID {
            let cnt = image_token_counts.get(img_idx).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "prompt contains more <|image|> placeholders than decoded images ({})",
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
        "decoded {} images but prompt only contained {img_idx} <|image|> placeholders",
        image_token_counts.len()
    );
    let _ = (GLM53_EOS_IDS, GLM53_IMAGE_START_ID, GLM53_IMAGE_END_ID, GLM53_IMAGE_TOKEN_ID, GLM53_THINK_START_ID, GLM53_THINK_END_ID);
    Ok((out_ids, pos_map))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_vision_placeholders_maps_exact_slots() {
        let prompt = vec![154822, 154824, 154827, 154830, 154854, 154831, 42, 154828, 154841];
        let (exp, pmap) = expand_vision_placeholders(&prompt, &[3], 154854).unwrap();
        assert_eq!(exp, vec![154822, 154824, 154827, 154830, 154854, 154854, 154854, 154831, 42, 154828, 154841]);
        assert_eq!(pmap, vec![-1, -1, -1, -1, 0, 1, 2, -1, -1, -1, -1]);
    }
}
