//! Multimodal Vision + Video runtime coordinator (`Muse-Glimmer-1.5`):
//! expands `<|patch|>` / `<|video|>` placeholders from `chat::request::Rendered`, runs the
//! GPU Perception Encoder, caches repeated media embeddings, and produces `(prompt_ids, splice)`.

pub mod preproc;
pub mod tower;

use super::chat::request::{MediaKind, Rendered};
use super::chat::special::{TOK_IMG_END, TOK_IMG_START, TOK_PATCH, TOK_VIDEO, TOK_VID_END, TOK_VID_FRAME_SEP, TOK_VID_START};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::pack::MusePack;
use crate::tokenizer::QwenTokenizer;
use anyhow::{bail, ensure, Result};
use cudarc::driver::CudaDevice;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAX_CACHE_ENTRIES: usize = 32;

pub struct VisionRuntime {
    pub tower: tower::VisionTower,
    cache: Mutex<VisionCache>,
}

struct VisionCache {
    order: VecDeque<[u8; 32]>,
    map: HashMap<[u8; 32], Arc<Vec<Vec<u16>>>>,
}

impl VisionCache {
    fn new() -> Self {
        Self { order: VecDeque::new(), map: HashMap::new() }
    }
    fn get(&self, key: &[u8; 32]) -> Option<Arc<Vec<Vec<u16>>>> {
        self.map.get(key).cloned()
    }
    fn put(&mut self, key: [u8; 32], val: Arc<Vec<Vec<u16>>>) {
        if self.map.contains_key(&key) {
            return;
        }
        while self.order.len() >= MAX_CACHE_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

impl VisionRuntime {
    pub fn maybe_load(dir: &Path, dev: &Arc<CudaDevice>, cfg: &MuseGlimmerConfig) -> Result<Option<Arc<Self>>> {
        if cfg.vision.is_none() {
            return Ok(None);
        }
        let pack = MusePack::open(dir)?;
        if !pack.has("model.vision_projection.weight") {
            return Ok(None);
        }
        let tower = tower::VisionTower::load(dev.clone(), &pack, cfg)?;
        Ok(Some(Arc::new(Self { tower, cache: Mutex::new(VisionCache::new()) })))
    }

    pub fn expand_and_encode(
        &self,
        rendered: &Rendered,
        tok: &QwenTokenizer,
    ) -> Result<(Vec<u32>, Vec<u16>, Vec<i32>, String)> {
        if rendered.media.is_empty() {
            return Ok((rendered.prompt_ids.clone(), Vec::new(), Vec::new(), String::new()));
        }

        let d = self.tower.text_hidden;
        let mut vl_key = String::new();
        let mut expanded = Vec::with_capacity(rendered.prompt_ids.len() + 512 * rendered.media.len());
        let mut splice_embs: Vec<u16> = Vec::new();
        let mut splice_rows: Vec<i32> = Vec::new();
        let mut media_idx = 0usize;

        for &id in &rendered.prompt_ids {
            if id == TOK_PATCH || id == TOK_VIDEO {
                ensure!(media_idx < rendered.media.len(), "more media placeholders than attachments");
                let m = &rendered.media[media_idx];
                media_idx += 1;
                let mut h = Sha256::new();
                h.update(match m.kind { MediaKind::Image => b"img:", MediaKind::Video => b"vid:" });
                h.update(m.url.as_bytes());
                let digest: [u8; 32] = h.finalize().into();
                vl_key.push_str(&format!("{:016x}:", u64::from_le_bytes(digest[..8].try_into().unwrap())));

                match m.kind {
                    MediaKind::Image => {
                        let cached = self.cache.lock().unwrap().get(&digest);
                        let embs = match cached {
                            Some(v) => v,
                            None => {
                                let img = preproc::decode_image_url(&m.url)?;
                                let prep = preproc::prepare_image(&img, &self.tower.pos_table_f32, &self.tower.vc, None)?;
                                let vec_emb = Arc::new(vec![self.tower.encode(&prep)?]);
                                self.cache.lock().unwrap().put(digest, Arc::clone(&vec_emb));
                                vec_emb
                            }
                        };
                        let one = &embs[0];
                        let n_tok = one.len() / d;
                        expanded.push(TOK_IMG_START);
                        for k in 0..n_tok {
                            splice_rows.push(expanded.len() as i32);
                            expanded.push(TOK_PATCH);
                            splice_embs.extend_from_slice(&one[k * d..(k + 1) * d]);
                        }
                        expanded.push(TOK_IMG_END);
                    }
                    MediaKind::Video => {
                        let (frames, times) = preproc::decode_video_frames(&m.url, &self.tower.vc)?;
                        let cached = self.cache.lock().unwrap().get(&digest);
                        let pair_embs = match cached {
                            Some(v) => v,
                            None => {
                                let mut all = Vec::new();
                                for c in frames.chunks(2) {
                                    let f0 = &c[0];
                                    let f1 = if c.len() > 1 { &c[1] } else { &c[0] };
                                    let prep = preproc::prepare_video_pair(f0, f1, &self.tower.pos_table_f32, &self.tower.vc, None)?;
                                    all.push(self.tower.encode(&prep)?);
                                }
                                let arc = Arc::new(all);
                                self.cache.lock().unwrap().put(digest, Arc::clone(&arc));
                                arc
                            }
                        };
                        expanded.push(TOK_VID_START);
                        for (pi, emb) in pair_embs.iter().enumerate() {
                            if pi > 0 {
                                expanded.push(TOK_VID_FRAME_SEP);
                            }
                            let ts = times.get(pi * 2).copied().unwrap_or(0.0);
                            let label = format!("Time: {:.1}s", ts);
                            expanded.extend_from_slice(&tok.encode(&label, false)?);
                            let n_tok = emb.len() / d;
                            for k in 0..n_tok {
                                splice_rows.push(expanded.len() as i32);
                                expanded.push(TOK_PATCH);
                                splice_embs.extend_from_slice(&emb[k * d..(k + 1) * d]);
                            }
                        }
                        expanded.push(TOK_VID_END);
                    }
                }
            } else {
                expanded.push(id);
            }
        }
        if media_idx != rendered.media.len() {
            bail!("{} media attachments supplied, prompt placed {media_idx}", rendered.media.len());
        }
        Ok((expanded, splice_embs, splice_rows, vl_key))
    }
}
