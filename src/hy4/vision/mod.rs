//! `hy4::vision` — Image preprocessor (`factor=32`, `[0.5, 0.5, 0.5]` normalization),
//! Rank-0 GPU 27L ViT (`HYV4VLVisionModel` + `perceive` + `image_newline`), SHA-256 LRU
//! embedding cache (`64 entries / 512 MiB`), and multimodal `vision_position_ids`.

use crate::glm53::vision::preproc::{decode_image_source, smart_resize};
use crate::hy4::config::{Hy4Config, Hy4VisionConfig};
use crate::hy4::gpu::weights::VitWeights;
use crate::hy4::gpu::{dp, Hy4Kernels, KArgs};
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use half::bf16;
use image::{imageops::FilterType, GenericImageView};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub const DEFAULT_MIN_PIXELS: usize = 4096;
pub const DEFAULT_MAX_PIXELS: usize = 4_194_304;
const VISION_CACHE_MAX_ENTRIES: usize = 64;
const DEFAULT_VISION_CACHE_MIB: usize = 512;

#[derive(Clone, Debug)]
pub struct Hy4PreparedImage {
    pub grid_thw: [usize; 3], // [1, gh, gw] where gh, gw are even multiples of spatial_merge_size=2
    pub patches_nchw_f32: Vec<f32>,
    pub num_llm_tokens: usize, // (gh/2) * (gw/2 + 1)
    pub digest_bytes: Vec<u8>,
}

pub fn prepare_request_images(
    image_urls: &[String],
    vcfg: &Hy4VisionConfig,
    max_image_tokens: usize,
) -> Result<(Vec<Hy4PreparedImage>, u64)> {
    if image_urls.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let patch = vcfg.patch_size;
    let merge = vcfg.spatial_merge_size;
    let factor = patch * merge; // 32
    let max_px = (max_image_tokens.max(16) * patch * patch * merge * merge).min(DEFAULT_MAX_PIXELS);
    let mut out = Vec::with_capacity(image_urls.len());

    for url in image_urls {
        let (img, raw) = decode_image_source(url)?;
        let (w0, h0) = img.dimensions();
        let (h, w) = smart_resize(h0 as usize, w0 as usize, factor, DEFAULT_MIN_PIXELS, max_px)?;
        let rgb = if (w as u32, h as u32) != (w0, h0) {
            img.resize_exact(w as u32, h as u32, FilterType::Lanczos3).to_rgb8()
        } else {
            img.to_rgb8()
        };
        let gh = h / patch;
        let gw = w / patch;
        let pdim = 3 * patch * patch;
        let mut patches = vec![0.0f32; gh * gw * pdim];
        let raw_buf = rgb.as_raw();
        for pr in 0..gh {
            for pc in 0..gw {
                let dst = &mut patches[(pr * gw + pc) * pdim..(pr * gw + pc + 1) * pdim];
                for ch in 0..3usize {
                    for ky in 0..patch {
                        for kx in 0..patch {
                            let y = pr * patch + ky;
                            let x = pc * patch + kx;
                            let px = raw_buf[(y * w + x) * 3 + ch] as f32;
                            dst[ch * patch * patch + ky * patch + kx] = (px / 255.0 - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
        let hm = gh / merge;
        let wm = gw / merge;
        let num_llm_tokens = hm * (wm + 1);
        let mut dig = Vec::with_capacity(raw.len() + 24);
        dig.extend_from_slice(&(gh as u64).to_le_bytes());
        dig.extend_from_slice(&(gw as u64).to_le_bytes());
        dig.extend_from_slice(&raw);
        out.push(Hy4PreparedImage {
            grid_thw: [1, gh, gw],
            patches_nchw_f32: patches,
            num_llm_tokens,
            digest_bytes: dig,
        });
    }
    let refs: Vec<&[u8]> = out.iter().map(|i| i.digest_bytes.as_slice()).collect();
    let digest = crate::prefix_pool::hash_vl_tag(&refs);
    Ok((out, digest))
}

/// Compute 3D interleaved mRoPE `position_ids [T, 3]` and optional vision feature map `[T]`.
pub fn build_vision_position_ids(tokens: &[u32], grid_thw: &[[usize; 3]], cfg: &Hy4Config) -> (Vec<[usize; 3]>, Vec<i32>) {
    let mut pos3 = Vec::with_capacity(tokens.len());
    let mut vis_map = vec![-1i32; tokens.len()];
    let mut img_idx = 0usize;
    let mut vis_offset = 0i32;
    let mut text_pos = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        if tokens[i] == cfg.image_token_id && img_idx < grid_thw.len() {
            let [_t, gh, gw] = grid_thw[img_idx];
            let hm = gh / 2;
            let wm = gw / 2;
            let span = hm * (wm + 1);
            let max_hw = hm.max(wm);
            let base = text_pos;
            for k in 0..span {
                if i + k >= tokens.len() {
                    break;
                }
                let r = k / (wm + 1);
                let c = k - r * (wm + 1);
                pos3.push([base, base + r, base + c]);
                vis_map[i + k] = vis_offset;
                vis_offset += 1;
            }
            text_pos += max_hw;
            i += span;
            img_idx += 1;
        } else {
            pos3.push([text_pos, text_pos, text_pos]);
            text_pos += 1;
            i += 1;
        }
    }
    (pos3, vis_map)
}

const VIT_TC_Q_CHUNK: usize = 256;

struct VitScratch {
    cap_patches: usize,
    cap_merged: usize,
    cap_final: usize,
    tc_scores_cap: usize,
    patches_f32: CudaSlice<f32>,
    tok_a: CudaSlice<u16>,
    tok_b: CudaSlice<u16>,
    ln_buf: CudaSlice<u16>,
    q_buf: CudaSlice<u16>,
    k_buf: CudaSlice<u16>,
    v_buf: CudaSlice<u16>,
    q_h: CudaSlice<u16>,
    k_h: CudaSlice<u16>,
    v_h: CudaSlice<u16>,
    o_h: CudaSlice<u16>,
    scores_f32: CudaSlice<f32>,
    probs_bf16: CudaSlice<u16>,
    attn_out: CudaSlice<u16>,
    proj_out: CudaSlice<u16>,
    mlp_h4: CudaSlice<u16>,
    perceive_in: CudaSlice<u16>,
    perceive_mid: CudaSlice<u16>,
    perceive_out: CudaSlice<u16>,
}

impl VitScratch {
    fn alloc(dev: &Arc<CudaDevice>, cap_patches: usize, hv: usize, inter: usize, out_h: usize) -> Result<Self> {
        let cap_merged = (cap_patches / 4).max(16);
        let cap_final = cap_merged + (cap_patches as f64).sqrt().ceil() as usize + 64;
        let pdim = 3 * 16 * 16;
        let sc = Self {
            cap_patches,
            cap_merged,
            cap_final,
            tc_scores_cap: 0,
            patches_f32: dev.alloc_zeros::<f32>(cap_patches * pdim)?,
            tok_a: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            tok_b: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            ln_buf: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            q_buf: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            k_buf: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            v_buf: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            q_h: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            k_h: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            v_h: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            o_h: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            scores_f32: dev.alloc_zeros::<f32>(1)?,
            probs_bf16: dev.alloc_zeros::<u16>(1)?,
            attn_out: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            proj_out: dev.alloc_zeros::<u16>(cap_patches * hv)?,
            mlp_h4: dev.alloc_zeros::<u16>(cap_patches * inter)?,
            perceive_in: dev.alloc_zeros::<u16>(cap_merged * hv * 4)?,
            perceive_mid: dev.alloc_zeros::<u16>(cap_merged * hv * 4)?,
            perceive_out: dev.alloc_zeros::<u16>(cap_final * out_h)?,
        };
        dev.synchronize()?;
        Ok(sc)
    }

    fn ensure_tc_scores(&mut self, dev: &Arc<CudaDevice>, need: usize) -> Result<()> {
        if need > self.tc_scores_cap {
            let cap = need.next_power_of_two();
            self.scores_f32 = dev.alloc_zeros::<f32>(cap)?;
            self.probs_bf16 = dev.alloc_zeros::<u16>(cap)?;
            dev.synchronize()?;
            self.tc_scores_cap = cap;
        }
        Ok(())
    }
}

struct CachedVit {
    bytes: usize,
    embeds_bf16: Arc<Vec<u16>>,
}

struct CacheState {
    entries: HashMap<[u8; 32], CachedVit>,
    order: VecDeque<[u8; 32]>,
    total_bytes: usize,
}

pub struct Hy4VisionTower {
    dev: Arc<CudaDevice>,
    kernels: &'static Hy4Kernels,
    weights: VitWeights,
    vcfg: Hy4VisionConfig,
    max_cache_bytes: usize,
    scratch: Mutex<VitScratch>,
    cache: Mutex<CacheState>,
}

impl Hy4VisionTower {
    pub fn new(
        dev: &Arc<CudaDevice>,
        weights: VitWeights,
        vcfg: Hy4VisionConfig,
        max_cache_mib: usize,
    ) -> Result<Self> {
        let kernels = Hy4Kernels::global(dev)?;
        let scratch = VitScratch::alloc(dev, 4096, vcfg.hidden_size, vcfg.intermediate_size, vcfg.out_hidden_size)?;
        Ok(Self {
            dev: dev.clone(),
            kernels,
            weights,
            vcfg,
            max_cache_bytes: max_cache_mib.saturating_mul(1 << 20),
            scratch: Mutex::new(scratch),
            cache: Mutex::new(CacheState { entries: HashMap::new(), order: VecDeque::new(), total_bytes: 0 }),
        })
    }

    pub fn resolve_cache_mib_from_opts() -> usize {
        crate::opts::lookup("vision-embed-cache-mb")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_VISION_CACHE_MIB)
    }

    pub fn encode_images(&self, images: &[Hy4PreparedImage]) -> Result<Vec<u16>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_bf16 = Vec::new();
        for img in images {
            let mut hasher = Sha256::new();
            hasher.update(&img.digest_bytes);
            let key: [u8; 32] = hasher.finalize().into();
            if self.max_cache_bytes > 0 {
                if let Some(hit) = self.cache.lock().entries.get(&key).map(|c| c.embeds_bf16.clone()) {
                    all_bf16.extend_from_slice(&hit);
                    continue;
                }
            }
            let encoded = self.encode_single_gpu(img)?;
            let arc = Arc::new(encoded);
            all_bf16.extend_from_slice(&arc);
            if self.max_cache_bytes == 0 {
                continue;
            }
            let sz = arc.len() * 2;
            let mut cg = self.cache.lock();
            while (cg.total_bytes + sz > self.max_cache_bytes || cg.entries.len() >= VISION_CACHE_MAX_ENTRIES) && !cg.order.is_empty() {
                if let Some(old) = cg.order.pop_front() {
                    if let Some(rem) = cg.entries.remove(&old) {
                        cg.total_bytes = cg.total_bytes.saturating_sub(rem.bytes);
                    }
                }
            }
            if sz <= self.max_cache_bytes {
                cg.entries.insert(key, CachedVit { bytes: sz, embeds_bf16: arc });
                cg.order.push_back(key);
                cg.total_bytes += sz;
            }
        }
        Ok(all_bf16)
    }

    fn encode_single_gpu(&self, img: &Hy4PreparedImage) -> Result<Vec<u16>> {
        let [_t, gh, gw] = img.grid_thw;
        let np = gh * gw;
        let hv = self.vcfg.hidden_size;
        let inter = self.vcfg.intermediate_size;
        let out_h = self.vcfg.out_hidden_size;
        let nh = self.vcfg.num_attention_heads;
        let hd = hv / nh;
        let hm = gh / 2;
        let wm = gw / 2;
        let merged_n = hm * wm;
        let final_n = hm * (wm + 1);
        let pdim = 3 * self.vcfg.patch_size * self.vcfg.patch_size;
        ensure!(np > 0 && img.patches_nchw_f32.len() == np * pdim);

        let mut sc = self.scratch.lock();
        if np > sc.cap_patches || final_n > sc.cap_final || merged_n > sc.cap_merged {
            let new_cap = np.max(final_n * 4).next_power_of_two();
            *sc = VitScratch::alloc(&self.dev, new_cap, hv, inter, out_h)?;
        }
        let use_tc_attn = np > 64;
        if use_tc_attn {
            let qb_max = np.min(VIT_TC_Q_CHUNK);
            sc.ensure_tc_scores(&self.dev, nh * qb_max * np)?;
        }
        self.kernels.bind_ctx()?;
        crate::hy4::gpu::htod_async_subslice(self.kernels.stream, &img.patches_nchw_f32, &mut sc.patches_f32)?;

        let k = self.kernels;
        let stream = k.stream;
        k.launch_on(
            stream,
            "hy4_vit_patch_pos_bf16",
            (np as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.patches_f32))
                .v(dp(&self.weights.patch_w))
                .v(dp(&self.weights.patch_b))
                .v(dp(&self.weights.pos_embed))
                .v(dp(&sc.tok_a))
                .v(gh as i32)
                .v(gw as i32)
                .v(self.vcfg.position_edge as i32)
                .v(pdim as i32)
                .v(hv as i32),
        )?;

        let scale = (hd as f32).powf(-0.5);
        for ly in &self.weights.layers {
            k.launch_on(stream, "glm53_layernorm_bf16", (np as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.tok_a)).v(dp(&ly.ln1_w)).v(dp(&ly.ln1_b)).v(dp(&sc.ln_buf)).v(np as i32).v(hv as i32).v(self.vcfg.layer_norm_eps))?;
            k.linear_forward_on(stream, &ly.q_w, dp(&sc.ln_buf), dp(&sc.q_buf), np, "vit_q")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.q_buf)).v(dp(&ly.q_b)).v(np as i32).v(hv as i32))?;
            k.linear_forward_on(stream, &ly.k_w, dp(&sc.ln_buf), dp(&sc.k_buf), np, "vit_k")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.k_buf)).v(dp(&ly.k_b)).v(np as i32).v(hv as i32))?;
            k.linear_forward_on(stream, &ly.v_w, dp(&sc.ln_buf), dp(&sc.v_buf), np, "vit_v")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.v_buf)).v(dp(&ly.v_b)).v(np as i32).v(hv as i32))?;

            if use_tc_attn {
                // ST-VIS-004: Query-tiled cuBLAS Strided-Batched Tensor-Core ViT self-attention
                // handles arbitrary image resolutions (including 1024x1024 np=4096) in <=96 MiB scratch!
                let pack_gy = np.div_ceil(8) as u32;
                k.launch_on(stream, "hy4_vit_pack_heads_bf16", (nh as u32, pack_gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.q_buf)).v(dp(&sc.q_h)).v(np as i32).v(nh as i32).v(hd as i32))?;
                k.launch_on(stream, "hy4_vit_pack_heads_bf16", (nh as u32, pack_gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.k_buf)).v(dp(&sc.k_h)).v(np as i32).v(nh as i32).v(hd as i32))?;
                k.launch_on(stream, "hy4_vit_pack_heads_bf16", (nh as u32, pack_gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.v_buf)).v(dp(&sc.v_h)).v(np as i32).v(nh as i32).v(hd as i32))?;
                let mut q0 = 0usize;
                while q0 < np {
                    let qb = (np - q0).min(VIT_TC_Q_CHUNK);
                    let q_chunk_ptr = dp(&sc.q_h) + (q0 * hd * 2) as u64;
                    let o_chunk_ptr = dp(&sc.o_h) + (q0 * hd * 2) as u64;
                    // S_chunk[h, qb, np] = scale * Q_chunk[h, qb, hd] @ K[h, np, hd]^T
                    k.cublas_bf16_strided_batched_gemm_on(
                        stream,
                        true,
                        false,
                        np,
                        qb,
                        hd,
                        scale,
                        dp(&sc.k_h),
                        hd,
                        np * hd,
                        q_chunk_ptr,
                        hd,
                        np * hd,
                        dp(&sc.scores_f32),
                        np,
                        qb * np,
                        nh,
                        true,
                    )?;
                    k.launch_on(
                        stream,
                        "hy4_vit_softmax_f32_to_bf16",
                        ((nh * qb) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.scores_f32))
                            .v(dp(&sc.probs_bf16))
                            .v((nh * qb) as i32)
                            .v(np as i32),
                    )?;
                    // O_chunk[h, qb, hd] = P_chunk[h, qb, np] @ V[h, np, hd]
                    k.cublas_bf16_strided_batched_gemm_on(
                        stream,
                        false,
                        false,
                        hd,
                        qb,
                        np,
                        1.0f32,
                        dp(&sc.v_h),
                        hd,
                        np * hd,
                        dp(&sc.probs_bf16),
                        np,
                        qb * np,
                        o_chunk_ptr,
                        hd,
                        np * hd,
                        nh,
                        false,
                    )?;
                    q0 += qb;
                }
                k.launch_on(stream, "hy4_vit_unpack_heads_bf16", (nh as u32, pack_gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.o_h)).v(dp(&sc.attn_out)).v(np as i32).v(nh as i32).v(hd as i32))?;
            } else {
                k.launch_on(
                    stream,
                    "hy4_vit_attn_bf16",
                    (nh as u32, np.div_ceil(8) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.q_buf)).v(dp(&sc.k_buf)).v(dp(&sc.v_buf)).v(dp(&sc.attn_out)).v(np as i32).v(nh as i32).v(hd as i32).v(scale),
                )?;
            }
            k.linear_forward_on(stream, &ly.o_w, dp(&sc.attn_out), dp(&sc.proj_out), np, "vit_o")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.proj_out)).v(dp(&ly.o_b)).v(np as i32).v(hv as i32))?;
            k.launch_on(stream, "glm53_bf16_add_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.tok_a)).v(dp(&sc.proj_out)).v((np * hv) as i32))?;

            k.launch_on(stream, "glm53_layernorm_bf16", (np as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.tok_a)).v(dp(&ly.ln2_w)).v(dp(&ly.ln2_b)).v(dp(&sc.ln_buf)).v(np as i32).v(hv as i32).v(self.vcfg.layer_norm_eps))?;
            k.linear_forward_on(stream, &ly.fc1_w, dp(&sc.ln_buf), dp(&sc.mlp_h4), np, "vit_fc1")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * inter + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.mlp_h4)).v(dp(&ly.fc1_b)).v(np as i32).v(inter as i32))?;
            k.launch_on(stream, "hy4_vit_gelu_bf16_inplace", (((np * inter + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.mlp_h4)).v((np * inter) as i32))?;
            k.linear_forward_on(stream, &ly.fc2_w, dp(&sc.mlp_h4), dp(&sc.proj_out), np, "vit_fc2")?;
            k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.proj_out)).v(dp(&ly.fc2_b)).v(np as i32).v(hv as i32))?;
            k.launch_on(stream, "glm53_bf16_add_inplace", (((np * hv + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.tok_a)).v(dp(&sc.proj_out)).v((np * hv) as i32))?;
        }

        let c4 = hv * 4;
        k.launch_on(
            stream,
            "hy4_vit_perceive_gather_norm_bf16",
            (merged_n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.tok_a)).v(dp(&self.weights.perceive_norm)).v(dp(&sc.perceive_in)).v(gh as i32).v(gw as i32).v(hv as i32).v(self.vcfg.rms_norm_eps),
        )?;
        k.cublas_bf16_gemm_on(stream, dp(&sc.perceive_in), dp(&self.weights.perceive_proj0_w), dp(&sc.perceive_mid), merged_n, c4, c4, c4)?;
        k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((merged_n * c4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.perceive_mid)).v(dp(&self.weights.perceive_proj0_b)).v(merged_n as i32).v(c4 as i32))?;
        k.launch_on(stream, "hy4_vit_gelu_bf16_inplace", (((merged_n * c4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.perceive_mid)).v((merged_n * c4) as i32))?;
        k.linear_forward_on(stream, &self.weights.perceive_proj2_w, dp(&sc.perceive_mid), dp(&sc.tok_b), merged_n, "vit_perceive_proj2")?;
        k.launch_on(stream, "hy4_add_bias_bf16_inplace", (((merged_n * out_h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.tok_b)).v(dp(&self.weights.perceive_proj2_b)).v(merged_n as i32).v(out_h as i32))?;
        k.launch_on(
            stream,
            "hy4_vit_append_newline_bf16",
            (final_n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.tok_b)).v(dp(&self.weights.image_newline)).v(dp(&sc.perceive_out)).v(hm as i32).v(wm as i32).v(out_h as i32),
        )?;
        k.sync()?;
        crate::hy4::gpu::dtoh_subslice(&self.dev, &sc.perceive_out, final_n * out_h)
    }
}

pub fn bf16_to_f32_vec(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}
