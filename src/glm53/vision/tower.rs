//! `glm53::vision::tower` — Lazy rank-0 GPU Vision Tower (`Glm5NextVisionModel`):
//!   - `patch_embed.proj [1024, 1176]` + bias `[1024]` (cuBLAS BF16 Tensor Cores)
//!   - 24 `Glm5NextVisionBlock`s (`norm1` -> `qkv + bias` -> `q/k_norm + Axial 2D RoPE` ->
//!     Blackwell BF16 TC FlashAttention-2 `glm53_vis_bidir_attn_tc_bf16` -> `proj + bias` ->
//!     `norm2` -> `gate/up + bias` -> `SwiGLU(swiglu_limit=10.0)` -> `down + bias`)
//!   - `post_layernorm [1024]` -> `2x2` spatial permute (`glm53_vis_permute_2x2_bf16`)
//!   - `downsample` `Conv2d(1024->4096, k=2, s=2)` (`[4096, 4096]` cuBLAS TC GEMM + bias)
//!   - `PatchMerger`: `proj [4096, 4096]` -> `post_projection_norm` `LayerNorm(4096, eps=1e-5)` ->
//!     exact-`erf` GELU (`glm53_gelu_exact_bf16`) -> `SwiGLU(gate/up [10240, 4096], limit=10.0)` ->
//!     `down_proj [4096, 10240]`
//!   - Reusable GPU scratch workspace (zero per-request `cudaMalloc` churn, micro-batched at
//!     16,384 patches) + SHA-256 LRU GPU embedding cache (64 images / 512 MiB cap) for instant
//!     multi-turn vision reuse!

use super::preproc::PreparedImage;
use crate::glm53::config::VisionConfig;
use crate::glm53::gpu::weights::LinearWeight;
use crate::glm53::gpu::{dp, Glm53Kernels, KArgs};
use crate::glm53::pack::Glm53Pack;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const VISION_CACHE_MAX_ENTRIES: usize = 64;
const VISION_CACHE_MAX_BYTES: usize = 512 << 20;
const VISION_MAX_BATCH_PATCHES: usize = 16_384;

struct VisionBlockWeights {
    norm1: CudaSlice<u16>,
    qkv_w: LinearWeight,
    qkv_b: CudaSlice<u16>,
    q_norm: CudaSlice<u16>,
    k_norm: CudaSlice<u16>,
    proj_w: LinearWeight,
    proj_b: CudaSlice<u16>,
    norm2: CudaSlice<u16>,
    gate_w: LinearWeight,
    gate_b: CudaSlice<u16>,
    up_w: LinearWeight,
    up_b: CudaSlice<u16>,
    down_w: LinearWeight,
    down_b: CudaSlice<u16>,
}

struct VisionScratch {
    cap_patches: usize,
    cap_merged: usize,
    cap_tiles: usize,
    patches_dev: CudaSlice<u16>,
    cos_dev: CudaSlice<f32>,
    sin_dev: CudaSlice<f32>,
    tile_desc_dev: CudaSlice<i32>,
    h_cur: CudaSlice<u16>,
    h_norm: CudaSlice<u16>,
    qkv_buf: CudaSlice<u16>,
    q_buf: CudaSlice<u16>,
    k_buf: CudaSlice<u16>,
    v_buf: CudaSlice<u16>,
    attn_out: CudaSlice<u16>,
    proj_out: CudaSlice<u16>,
    gate_buf: CudaSlice<u16>,
    up_buf: CudaSlice<u16>,
    swiglu_buf: CudaSlice<u16>,
    perm_buf: CudaSlice<u16>,
    down_out: CudaSlice<u16>,
    m_proj: CudaSlice<u16>,
    m_norm: CudaSlice<u16>,
    m_gate: CudaSlice<u16>,
    m_up: CudaSlice<u16>,
    m_swi: CudaSlice<u16>,
}

impl VisionScratch {
    fn alloc(
        dev: &Arc<CudaDevice>,
        cap_patches: usize,
        cap_merged: usize,
        cap_tiles: usize,
        wpv: usize,
        d: usize,
        inter: usize,
        out_d: usize,
        p_inter: usize,
    ) -> Result<Self> {
        Ok(Self {
            cap_patches,
            cap_merged,
            cap_tiles,
            patches_dev: dev.alloc_zeros::<u16>(cap_patches * wpv)?,
            cos_dev: dev.alloc_zeros::<f32>(cap_patches * 64)?,
            sin_dev: dev.alloc_zeros::<f32>(cap_patches * 64)?,
            tile_desc_dev: dev.alloc_zeros::<i32>(cap_tiles * 4)?,
            h_cur: dev.alloc_zeros::<u16>(cap_patches * d)?,
            h_norm: dev.alloc_zeros::<u16>(cap_patches * d)?,
            qkv_buf: dev.alloc_zeros::<u16>(cap_patches * 3 * d)?,
            q_buf: dev.alloc_zeros::<u16>(cap_patches * d)?,
            k_buf: dev.alloc_zeros::<u16>(cap_patches * d)?,
            v_buf: dev.alloc_zeros::<u16>(cap_patches * d)?,
            attn_out: dev.alloc_zeros::<u16>(cap_patches * d)?,
            proj_out: dev.alloc_zeros::<u16>(cap_patches * d)?,
            gate_buf: dev.alloc_zeros::<u16>(cap_patches * inter)?,
            up_buf: dev.alloc_zeros::<u16>(cap_patches * inter)?,
            swiglu_buf: dev.alloc_zeros::<u16>(cap_patches * inter)?,
            perm_buf: dev.alloc_zeros::<u16>(cap_merged * 4 * d)?,
            down_out: dev.alloc_zeros::<u16>(cap_merged * out_d)?,
            m_proj: dev.alloc_zeros::<u16>(cap_merged * out_d)?,
            m_norm: dev.alloc_zeros::<u16>(cap_merged * out_d)?,
            m_gate: dev.alloc_zeros::<u16>(cap_merged * p_inter)?,
            m_up: dev.alloc_zeros::<u16>(cap_merged * p_inter)?,
            m_swi: dev.alloc_zeros::<u16>(cap_merged * p_inter)?,
        })
    }
}

struct CachedImageEmb {
    key: [u8; 32],
    bytes: usize,
    emb: CudaSlice<u16>,
}

struct VisionRuntime {
    scratch: Option<VisionScratch>,
    cache: VecDeque<CachedImageEmb>,
    cache_bytes: usize,
}

impl VisionRuntime {
    fn new() -> Self {
        Self {
            scratch: None,
            cache: VecDeque::new(),
            cache_bytes: 0,
        }
    }

    fn get_cached(&mut self, key: &[u8; 32]) -> Option<u64> {
        let pos = self.cache.iter().position(|e| &e.key == key)?;
        let entry = self.cache.remove(pos)?;
        let ptr = *entry.emb.device_ptr();
        self.cache.push_back(entry);
        Some(ptr)
    }

    fn insert_cached_keepalive(
        &mut self,
        key: [u8; 32],
        emb: CudaSlice<u16>,
        keepalive: &mut Vec<CudaSlice<u16>>,
    ) {
        let bytes = emb.len() * 2;
        if bytes > VISION_CACHE_MAX_BYTES {
            keepalive.push(emb);
            return;
        }
        if let Some(pos) = self.cache.iter().position(|e| e.key == key) {
            if let Some(old) = self.cache.remove(pos) {
                self.cache_bytes = self.cache_bytes.saturating_sub(old.bytes);
                keepalive.push(old.emb);
            }
        }
        while self.cache.len() >= VISION_CACHE_MAX_ENTRIES
            || self.cache_bytes + bytes > VISION_CACHE_MAX_BYTES
        {
            if let Some(ev) = self.cache.pop_front() {
                self.cache_bytes = self.cache_bytes.saturating_sub(ev.bytes);
                keepalive.push(ev.emb);
            } else {
                break;
            }
        }
        self.cache_bytes += bytes;
        self.cache.push_back(CachedImageEmb { key, bytes, emb });
    }
}

fn image_cache_key(im: &PreparedImage) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&im.digest_bytes);
    for &g in &im.grid_thw {
        h.update((g as u64).to_le_bytes());
    }
    h.finalize().into()
}

pub struct Glm53VisionTower {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static Glm53Kernels,
    pub vcfg: VisionConfig,
    patch_w: LinearWeight,
    patch_b: CudaSlice<u16>,
    blocks: Vec<VisionBlockWeights>,
    post_ln: CudaSlice<u16>,
    down_conv_w: LinearWeight,
    down_conv_b: CudaSlice<u16>,
    merger_proj_w: LinearWeight,
    merger_ln_w: CudaSlice<u16>,
    merger_ln_b: CudaSlice<u16>,
    merger_gate_w: LinearWeight,
    merger_up_w: LinearWeight,
    merger_down_w: LinearWeight,
    rt: Mutex<VisionRuntime>,
}

impl Glm53VisionTower {
    pub fn load_from_dir(dev: &Arc<CudaDevice>, model_dir: &Path, vcfg: &VisionConfig) -> Result<Self> {
        let t0 = Instant::now();
        let pack = Glm53Pack::open(model_dir, None)?;
        let tower = Self::load(dev, &pack, vcfg)?;
        crate::boot_report::notice(&format!(
            "glm53 vision: loaded {}L ViT (D={}, {}H -> H={}, TC FlashAttn + LRU cache) in {:.2}s",
            vcfg.depth,
            vcfg.hidden_size,
            vcfg.num_heads,
            vcfg.out_hidden_size,
            t0.elapsed().as_secs_f64()
        ));
        Ok(tower)
    }

    pub fn load(dev: &Arc<CudaDevice>, pack: &Glm53Pack, vcfg: &VisionConfig) -> Result<Self> {
        let kernels = Glm53Kernels::global(dev)?;
        let load_bf16_lin = |name: &str, n_out: usize, k_in: usize| -> Result<LinearWeight> {
            let u = pack.read_bf16_u16(name)?;
            ensure!(u.len() == n_out * k_in, "vision {name}: len {} != {}", u.len(), n_out * k_in);
            Ok(LinearWeight::Bf16 {
                w: dev.htod_sync_copy(&u)?,
                n_out,
                k_in,
            })
        };
        let load_u16 = |name: &str| -> Result<CudaSlice<u16>> {
            Ok(dev.htod_sync_copy(&pack.read_bf16_u16(name)?)?)
        };

        let wpv = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
        let d = vcfg.hidden_size;
        let inter = vcfg.intermediate_size;
        let out_d = vcfg.out_hidden_size;
        let p_inter = vcfg.projection_intermediate_size;

        let patch_w = load_bf16_lin("model.visual.patch_embed.proj.weight", d, wpv)?;
        let patch_b = load_u16("model.visual.patch_embed.proj.bias")?;

        let mut blocks = Vec::with_capacity(vcfg.depth);
        for b in 0..vcfg.depth {
            let bp = format!("model.visual.blocks.{b}");
            blocks.push(VisionBlockWeights {
                norm1: load_u16(&format!("{bp}.norm1.weight"))?,
                qkv_w: load_bf16_lin(&format!("{bp}.attn.qkv.weight"), 3 * d, d)?,
                qkv_b: load_u16(&format!("{bp}.attn.qkv.bias"))?,
                q_norm: load_u16(&format!("{bp}.attn.q_norm.weight"))?,
                k_norm: load_u16(&format!("{bp}.attn.k_norm.weight"))?,
                proj_w: load_bf16_lin(&format!("{bp}.attn.proj.weight"), d, d)?,
                proj_b: load_u16(&format!("{bp}.attn.proj.bias"))?,
                norm2: load_u16(&format!("{bp}.norm2.weight"))?,
                gate_w: load_bf16_lin(&format!("{bp}.mlp.gate_proj.weight"), inter, d)?,
                gate_b: load_u16(&format!("{bp}.mlp.gate_proj.bias"))?,
                up_w: load_bf16_lin(&format!("{bp}.mlp.up_proj.weight"), inter, d)?,
                up_b: load_u16(&format!("{bp}.mlp.up_proj.bias"))?,
                down_w: load_bf16_lin(&format!("{bp}.mlp.down_proj.weight"), d, inter)?,
                down_b: load_u16(&format!("{bp}.mlp.down_proj.bias"))?,
            });
        }

        let post_ln = load_u16("model.visual.post_layernorm.weight")?;
        let merge_sq = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
        let down_conv_w = load_bf16_lin("model.visual.downsample.weight", out_d, d * merge_sq)?;
        let down_conv_b = load_u16("model.visual.downsample.bias")?;
        let merger_proj_w = load_bf16_lin("model.visual.merger.proj.weight", out_d, out_d)?;
        let merger_ln_w = load_u16("model.visual.merger.post_projection_norm.weight")?;
        let merger_ln_b = load_u16("model.visual.merger.post_projection_norm.bias")?;
        let merger_gate_w = load_bf16_lin("model.visual.merger.gate_proj.weight", p_inter, out_d)?;
        let merger_up_w = load_bf16_lin("model.visual.merger.up_proj.weight", p_inter, out_d)?;
        let merger_down_w = load_bf16_lin("model.visual.merger.down_proj.weight", out_d, p_inter)?;

        pack.evict_cache();
        crate::uma_mem::trim(dev);

        Ok(Self {
            dev: dev.clone(),
            kernels,
            vcfg: vcfg.clone(),
            patch_w,
            patch_b,
            blocks,
            post_ln,
            down_conv_w,
            down_conv_b,
            merger_proj_w,
            merger_ln_w,
            merger_ln_b,
            merger_gate_w,
            merger_up_w,
            merger_down_w,
            rt: Mutex::new(VisionRuntime::new()),
        })
    }

    /// Encode one or more prepared images using cached GPU embeddings for hits and packed
    /// Blackwell TC FlashAttention-2 micro-batches (with bounded reusable GPU scratch) for misses,
    /// returning `[total_merged_tokens, out_hidden_size]` BF16 embeddings on GPU.
    ///
    /// Safe for arbitrary image counts (`images.len() > VISION_CACHE_MAX_ENTRIES`) and arbitrary
    /// batch sizes (`> VISION_CACHE_MAX_BYTES`): hits and freshly encoded misses are copied directly
    /// into `m_final` without relying on the LRU cache to retain the full request simultaneously.
    pub fn encode_images(&self, images: &[PreparedImage]) -> Result<CudaSlice<u16>> {
        let total_merged: usize = images.iter().map(|im| im.num_tokens).sum();
        ensure!(total_merged > 0, "empty vision image batch");
        let out_d = self.vcfg.out_hidden_size;
        let keys: Vec<[u8; 32]> = images.iter().map(image_cache_key).collect();
        let mut img_tok_offs = Vec::with_capacity(images.len());
        let mut cur_tok = 0usize;
        for im in images {
            img_tok_offs.push(cur_tok);
            cur_tok += im.num_tokens;
        }

        let m_final = self.dev.alloc_zeros::<u16>(total_merged * out_d)?;
        let mut rt = self.rt.lock();
        // Hold any evicted cached GPU slices until `self.kernels.sync()` completes so async DtoD
        // reads issued in Pass 1 below can never observe a freed buffer.
        let mut evicted_keepalive: Vec<CudaSlice<u16>> = Vec::new();

        // Pass 1: Copy all cache hits straight into `m_final` BEFORE inserting/evicting anything,
        // and deduplicate misses by content key so repeated images in one request run ViT once.
        let mut unique_misses: Vec<usize> = Vec::new();
        let mut miss_targets: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
        for (i, key) in keys.iter().enumerate() {
            if let Some(src_ptr) = rt.get_cached(key) {
                let nbytes = images[i].num_tokens * out_d * 2;
                let dst_ptr = *m_final.device_ptr() + (img_tok_offs[i] * out_d * 2) as u64;
                let r = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, self.kernels.stream)
                };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "vision hit DtoD: {r:?}");
            } else {
                let entry = miss_targets.entry(*key).or_insert_with(|| {
                    unique_misses.push(i);
                    Vec::new()
                });
                entry.push(i);
            }
        }

        // Pass 2: Micro-batch unique misses (capped at `VISION_MAX_BATCH_PATCHES` per ViT forward,
        // always >= 1 image) so `VisionScratch` stays bounded even for 17..100+ image requests.
        let mut chunk_start = 0usize;
        while chunk_start < unique_misses.len() {
            let mut chunk_end = chunk_start;
            let mut chunk_patches = 0usize;
            while chunk_end < unique_misses.len() {
                let im = &images[unique_misses[chunk_end]];
                let np = im.grid_thw[1] * im.grid_thw[2];
                if chunk_end > chunk_start && chunk_patches + np > VISION_MAX_BATCH_PATCHES {
                    break;
                }
                chunk_patches += np;
                chunk_end += 1;
            }
            let chunk_idxs = &unique_misses[chunk_start..chunk_end];
            let chunk_imgs: Vec<&PreparedImage> = chunk_idxs.iter().map(|&i| &images[i]).collect();
            let chunk_emb = self.encode_uncached_batch(&mut rt, &chunk_imgs)?;
            let mut off_toks = 0usize;
            for &rep_idx in chunk_idxs {
                let ntok = images[rep_idx].num_tokens;
                let n_elems = ntok * out_d;
                let nbytes = n_elems * 2;
                let src_ptr = *chunk_emb.device_ptr() + (off_toks * out_d * 2) as u64;
                let key = keys[rep_idx];

                // Scatter directly from `chunk_emb` into `m_final` for every occurrence of `key`.
                if let Some(req_idxs) = miss_targets.get(&key) {
                    for &req_idx in req_idxs {
                        let dst_ptr = *m_final.device_ptr() + (img_tok_offs[req_idx] * out_d * 2) as u64;
                        let r = unsafe {
                            sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, self.kernels.stream)
                        };
                        ensure!(r == sys::CUresult::CUDA_SUCCESS, "vision assemble DtoD: {r:?}");
                    }
                }

                // Best-effort LRU cache insert (never required for assembling `m_final`).
                if nbytes <= VISION_CACHE_MAX_BYTES {
                    let single = self.dev.alloc_zeros::<u16>(n_elems)?;
                    let r = unsafe {
                        sys::cuMemcpyDtoDAsync_v2(
                            *single.device_ptr(),
                            src_ptr,
                            nbytes,
                            self.kernels.stream,
                        )
                    };
                    ensure!(r == sys::CUresult::CUDA_SUCCESS, "vision cache DtoD: {r:?}");
                    rt.insert_cached_keepalive(key, single, &mut evicted_keepalive);
                }
                off_toks += ntok;
            }
            // Synchronize before dropping `chunk_emb` or overwriting `rt.scratch` on the next chunk.
            self.kernels.sync()?;
            chunk_start = chunk_end;
        }

        self.kernels.sync()?;
        drop(evicted_keepalive);
        Ok(m_final)
    }

    fn encode_uncached_batch(
        &self,
        rt: &mut VisionRuntime,
        images: &[&PreparedImage],
    ) -> Result<CudaSlice<u16>> {
        let total_patches: usize = images.iter().map(|im| im.grid_thw[1] * im.grid_thw[2]).sum();
        let total_merged: usize = images.iter().map(|im| im.num_tokens).sum();
        ensure!(total_patches > 0 && total_merged * 4 == total_patches, "invalid vision batch geometry");

        let wpv = self.vcfg.in_channels * self.vcfg.temporal_patch_size * self.vcfg.patch_size * self.vcfg.patch_size;
        let d = self.vcfg.hidden_size;
        let inter = self.vcfg.intermediate_size;
        let out_d = self.vcfg.out_hidden_size;
        let p_inter = self.vcfg.projection_intermediate_size;
        let eps = self.vcfg.rms_norm_eps;
        let limit = self.vcfg.swiglu_limit;

        let mut all_patches = Vec::with_capacity(total_patches * wpv);
        let mut all_cos = Vec::with_capacity(total_patches * 64);
        let mut all_sin = Vec::with_capacity(total_patches * 64);
        let mut tile_desc: Vec<i32> = Vec::new();
        let mut off = 0i32;
        for im in images {
            let np = (im.grid_thw[1] * im.grid_thw[2]) as i32;
            let s0 = off;
            let s1 = off + np;
            let mut q0 = s0;
            while q0 < s1 {
                let q1 = (q0 + 64).min(s1);
                tile_desc.push(q0);
                tile_desc.push(q1);
                tile_desc.push(s0);
                tile_desc.push(s1);
                q0 = q1;
            }
            off = s1;
            all_patches.extend_from_slice(&im.patches_bf16);
            all_cos.extend_from_slice(&im.cos_f32);
            all_sin.extend_from_slice(&im.sin_f32);
        }
        let num_tiles = tile_desc.len() / 4;

        let need_realloc = match rt.scratch.as_ref() {
            Some(sc) => {
                total_patches > sc.cap_patches
                    || total_merged > sc.cap_merged
                    || num_tiles > sc.cap_tiles
            }
            None => true,
        };
        if need_realloc {
            let new_p = total_patches.max(rt.scratch.as_ref().map_or(0, |s| s.cap_patches));
            let new_m = total_merged.max(rt.scratch.as_ref().map_or(0, |s| s.cap_merged));
            let new_t = num_tiles.max(rt.scratch.as_ref().map_or(0, |s| s.cap_tiles));
            rt.scratch = Some(VisionScratch::alloc(
                &self.dev, new_p, new_m, new_t, wpv, d, inter, out_d, p_inter,
            )?);
        }
        let sc = rt.scratch.as_mut().unwrap();

        self.dev.htod_sync_copy_into(&all_patches, &mut sc.patches_dev.slice_mut(0..all_patches.len()))?;
        self.dev.htod_sync_copy_into(&all_cos, &mut sc.cos_dev.slice_mut(0..all_cos.len()))?;
        self.dev.htod_sync_copy_into(&all_sin, &mut sc.sin_dev.slice_mut(0..all_sin.len()))?;
        self.dev.htod_sync_copy_into(&tile_desc, &mut sc.tile_desc_dev.slice_mut(0..tile_desc.len()))?;

        let k = self.kernels;
        let add_bias = |buf: u64, bias: &CudaSlice<u16>, rows: usize, dim: usize| -> Result<()> {
            let tot = rows * dim;
            k.launch(
                "glm53_vis_add_bias_bf16",
                (((tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(buf).v(dp(bias)).v(rows as i32).v(dim as i32),
            )
        };

        // 1. Patch embed (cuBLAS BF16 Tensor Cores)
        k.linear_forward(&self.patch_w, dp(&sc.patches_dev), dp(&sc.h_cur), 0, 0, total_patches, "glm53_vis_patch")?;
        add_bias(dp(&sc.h_cur), &self.patch_b, total_patches, d)?;

        // 2. 24 ViT blocks (cuBLAS TC GEMMs + Blackwell TC FlashAttention-2)
        for blk in &self.blocks {
            k.launch(
                "glm53_rmsnorm_bf16",
                (total_patches as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.h_cur))
                    .v(dp(&blk.norm1))
                    .v(dp(&sc.h_norm))
                    .v(total_patches as i32)
                    .v(d as i32)
                    .v(eps),
            )?;
            k.linear_forward(&blk.qkv_w, dp(&sc.h_norm), dp(&sc.qkv_buf), 0, 0, total_patches, "glm53_vis_qkv")?;
            add_bias(dp(&sc.qkv_buf), &blk.qkv_b, total_patches, 3 * d)?;

            k.launch(
                "glm53_vis_qkv_norm_axial_rope_bf16",
                (total_patches as u32, 16, 1),
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.qkv_buf))
                    .v(dp(&blk.q_norm))
                    .v(dp(&blk.k_norm))
                    .v(dp(&sc.cos_dev))
                    .v(dp(&sc.sin_dev))
                    .v(dp(&sc.q_buf))
                    .v(dp(&sc.k_buf))
                    .v(dp(&sc.v_buf))
                    .v(total_patches as i32)
                    .v(eps),
            )?;
            k.launch(
                "glm53_vis_bidir_attn_tc_bf16",
                (num_tiles as u32, 16, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_buf))
                    .v(dp(&sc.k_buf))
                    .v(dp(&sc.v_buf))
                    .v(dp(&sc.tile_desc_dev))
                    .v(dp(&sc.attn_out))
                    .v(num_tiles as i32),
            )?;
            k.linear_forward(&blk.proj_w, dp(&sc.attn_out), dp(&sc.proj_out), 0, 0, total_patches, "glm53_vis_proj")?;
            add_bias(dp(&sc.proj_out), &blk.proj_b, total_patches, d)?;
            k.launch(
                "glm53_bf16_add_inplace",
                (((total_patches * d + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.proj_out)).v((total_patches * d) as i32),
            )?;

            k.launch(
                "glm53_rmsnorm_bf16",
                (total_patches as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.h_cur))
                    .v(dp(&blk.norm2))
                    .v(dp(&sc.h_norm))
                    .v(total_patches as i32)
                    .v(d as i32)
                    .v(eps),
            )?;
            k.linear_forward(&blk.gate_w, dp(&sc.h_norm), dp(&sc.gate_buf), 0, 0, total_patches, "glm53_vis_gate")?;
            add_bias(dp(&sc.gate_buf), &blk.gate_b, total_patches, inter)?;
            k.linear_forward(&blk.up_w, dp(&sc.h_norm), dp(&sc.up_buf), 0, 0, total_patches, "glm53_vis_up")?;
            add_bias(dp(&sc.up_buf), &blk.up_b, total_patches, inter)?;
            let n_inter = total_patches * inter;
            k.launch(
                "glm53_swiglu_bf16",
                (((n_inter + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.gate_buf))
                    .v(dp(&sc.up_buf))
                    .v(dp(&sc.swiglu_buf))
                    .v(n_inter as i32)
                    .v(limit),
            )?;
            k.linear_forward(&blk.down_w, dp(&sc.swiglu_buf), dp(&sc.proj_out), 0, 0, total_patches, "glm53_vis_down")?;
            add_bias(dp(&sc.proj_out), &blk.down_b, total_patches, d)?;
            k.launch(
                "glm53_bf16_add_inplace",
                (((total_patches * d + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.proj_out)).v((total_patches * d) as i32),
            )?;
        }

        // 3. post_layernorm -> 2x2 permute -> Conv2d downsample -> PatchMerger
        k.launch(
            "glm53_rmsnorm_bf16",
            (total_patches as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(dp(&self.post_ln))
                .v(dp(&sc.h_norm))
                .v(total_patches as i32)
                .v(d as i32)
                .v(eps),
        )?;

        let m_final = self.dev.alloc_zeros::<u16>(total_merged * out_d)?;
        k.launch(
            "glm53_vis_permute_2x2_bf16",
            (total_merged as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_norm))
                .v(dp(&sc.perm_buf))
                .v(total_merged as i32)
                .v(d as i32),
        )?;
        k.linear_forward(&self.down_conv_w, dp(&sc.perm_buf), dp(&sc.down_out), 0, 0, total_merged, "glm53_vis_down_conv")?;
        add_bias(dp(&sc.down_out), &self.down_conv_b, total_merged, out_d)?;

        // PatchMerger: proj -> LayerNorm(eps=1e-5) -> GELU(erf) -> SwiGLU(limit=10.0) -> down_proj
        k.linear_forward(&self.merger_proj_w, dp(&sc.down_out), dp(&sc.m_proj), 0, 0, total_merged, "glm53_vis_merger_proj")?;
        k.launch(
            "glm53_layernorm_bf16",
            (total_merged as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.m_proj))
                .v(dp(&self.merger_ln_w))
                .v(dp(&self.merger_ln_b))
                .v(dp(&sc.m_norm))
                .v(total_merged as i32)
                .v(out_d as i32)
                .v(1e-5f32),
        )?;
        let tot_out = total_merged * out_d;
        k.launch(
            "glm53_gelu_exact_bf16",
            (((tot_out + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.m_norm)).v(tot_out as i32),
        )?;
        k.linear_forward(&self.merger_gate_w, dp(&sc.m_norm), dp(&sc.m_gate), 0, 0, total_merged, "glm53_vis_merger_gate")?;
        k.linear_forward(&self.merger_up_w, dp(&sc.m_norm), dp(&sc.m_up), 0, 0, total_merged, "glm53_vis_merger_up")?;
        let tot_pi = total_merged * p_inter;
        k.launch(
            "glm53_swiglu_bf16",
            (((tot_pi + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.m_gate))
                .v(dp(&sc.m_up))
                .v(dp(&sc.m_swi))
                .v(tot_pi as i32)
                .v(limit),
        )?;
        k.linear_forward(&self.merger_down_w, dp(&sc.m_swi), dp(&m_final), 0, 0, total_merged, "glm53_vis_merger_down")?;
        Ok(m_final)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn vis_bidir_attn_tc_matches_scalar_reference() {
        let Ok(dev) = CudaDevice::new(0) else { return };
        let k = Glm53Kernels::global(&dev).expect("glm53 kernels");
        // Three packed variable-length images (non-multiples of 32 and 64!)
        let lens = [17usize, 64, 130];
        let n_tot: usize = lens.iter().sum();
        let elems = n_tot * 16 * 64;
        let mut q = vec![0u16; elems];
        let mut kk = vec![0u16; elems];
        let mut v = vec![0u16; elems];
        let mut state: u64 = 0x51A1_0001_BEEF_CAFE;
        let mut next_f32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (x - 0.5) * 2.0
        };
        for i in 0..elems {
            q[i] = bf16::from_f32(next_f32()).to_bits();
            kk[i] = bf16::from_f32(next_f32()).to_bits();
            v[i] = bf16::from_f32(next_f32()).to_bits();
        }
        let mut bounds = Vec::with_capacity(n_tot * 2);
        let mut tiles = Vec::new();
        let mut off = 0i32;
        for &len in &lens {
            let s0 = off;
            let s1 = off + len as i32;
            for _ in 0..len {
                bounds.push(s0);
                bounds.push(s1);
            }
            let mut q0 = s0;
            while q0 < s1 {
                let q1 = (q0 + 64).min(s1);
                tiles.extend_from_slice(&[q0, q1, s0, s1]);
                q0 = q1;
            }
            off = s1;
        }
        let q_d = dev.htod_sync_copy(&q).unwrap();
        let k_d = dev.htod_sync_copy(&kk).unwrap();
        let v_d = dev.htod_sync_copy(&v).unwrap();
        let b_d = dev.htod_sync_copy(&bounds).unwrap();
        let t_d = dev.htod_sync_copy(&tiles).unwrap();
        let out_ref = dev.alloc_zeros::<u16>(elems).unwrap();
        let out_tc = dev.alloc_zeros::<u16>(elems).unwrap();

        k.launch(
            "glm53_vis_bidir_attn_bf16",
            (n_tot as u32, 16, 1),
            (64, 1, 1),
            0,
            KArgs::new()
                .v(dp(&q_d))
                .v(dp(&k_d))
                .v(dp(&v_d))
                .v(dp(&b_d))
                .v(dp(&out_ref))
                .v(n_tot as i32),
        )
        .unwrap();
        let n_tiles = tiles.len() / 4;
        k.launch(
            "glm53_vis_bidir_attn_tc_bf16",
            (n_tiles as u32, 16, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&q_d))
                .v(dp(&k_d))
                .v(dp(&v_d))
                .v(dp(&t_d))
                .v(dp(&out_tc))
                .v(n_tiles as i32),
        )
        .unwrap();
        k.sync().unwrap();

        let hr = dev.dtoh_sync_copy(&out_ref).unwrap();
        let ht = dev.dtoh_sync_copy(&out_tc).unwrap();
        let mut max_diff = 0.0f32;
        for i in 0..elems {
            let a = bf16::from_bits(hr[i]).to_f32();
            let b = bf16::from_bits(ht[i]).to_f32();
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff <= 2e-2,
            "glm53_vis_bidir_attn_tc_bf16 max_diff={max_diff} > 2e-2 vs scalar ref"
        );
    }

    #[test]
    #[ignore]
    fn vis_bidir_attn_tc_speedup_bench() {
        let dev = CudaDevice::new(0).expect("cuda");
        let k = Glm53Kernels::global(&dev).expect("glm53 kernels");
        for &n_tot in &[1024usize, 4096usize] {
            let elems = n_tot * 16 * 64;
            let q = dev.alloc_zeros::<u16>(elems).unwrap();
            let kk = dev.alloc_zeros::<u16>(elems).unwrap();
            let v = dev.alloc_zeros::<u16>(elems).unwrap();
            let out = dev.alloc_zeros::<u16>(elems).unwrap();
            let mut bounds = Vec::with_capacity(n_tot * 2);
            for _ in 0..n_tot {
                bounds.push(0i32);
                bounds.push(n_tot as i32);
            }
            let mut tiles = Vec::new();
            let mut q0 = 0i32;
            while q0 < n_tot as i32 {
                let q1 = (q0 + 64).min(n_tot as i32);
                tiles.extend_from_slice(&[q0, q1, 0, n_tot as i32]);
                q0 = q1;
            }
            let b_d = dev.htod_sync_copy(&bounds).unwrap();
            let t_d = dev.htod_sync_copy(&tiles).unwrap();
            let n_tiles = tiles.len() / 4;
            // Warmup
            k.launch("glm53_vis_bidir_attn_bf16", (n_tot as u32, 16, 1), (64, 1, 1), 0,
                KArgs::new().v(dp(&q)).v(dp(&kk)).v(dp(&v)).v(dp(&b_d)).v(dp(&out)).v(n_tot as i32)).unwrap();
            k.launch("glm53_vis_bidir_attn_tc_bf16", (n_tiles as u32, 16, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&q)).v(dp(&kk)).v(dp(&v)).v(dp(&t_d)).v(dp(&out)).v(n_tiles as i32)).unwrap();
            k.sync().unwrap();

            let iters = 24usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                k.launch("glm53_vis_bidir_attn_bf16", (n_tot as u32, 16, 1), (64, 1, 1), 0,
                    KArgs::new().v(dp(&q)).v(dp(&kk)).v(dp(&v)).v(dp(&b_d)).v(dp(&out)).v(n_tot as i32)).unwrap();
            }
            k.sync().unwrap();
            let scalar_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            for _ in 0..iters {
                k.launch("glm53_vis_bidir_attn_tc_bf16", (n_tiles as u32, 16, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&q)).v(dp(&kk)).v(dp(&v)).v(dp(&t_d)).v(dp(&out)).v(n_tiles as i32)).unwrap();
            }
            k.sync().unwrap();
            let tc_ms = t1.elapsed().as_secs_f64() * 1e3;
            println!(
                "VIS_ATTN_BENCH N={n_tot} (24L total): scalar={scalar_ms:.2}ms tc={tc_ms:.2}ms speedup={:.2}x",
                scalar_ms / tc_ms
            );
        }
    }

    #[test]
    fn vision_lru_eviction_preserves_keepalive_beyond_max_entries() {
        let Ok(dev) = CudaDevice::new(0) else { return };
        let mut rt = VisionRuntime::new();
        let mut keepalive = Vec::new();
        let total = VISION_CACHE_MAX_ENTRIES + 8;
        for i in 0..total {
            let mut key = [0u8; 32];
            key[0] = i as u8;
            let buf = dev.alloc_zeros::<u16>(16).unwrap();
            rt.insert_cached_keepalive(key, buf, &mut keepalive);
        }
        assert_eq!(rt.cache.len(), VISION_CACHE_MAX_ENTRIES);
        assert_eq!(keepalive.len(), 8);
        // Oldest 8 evicted; newest VISION_CACHE_MAX_ENTRIES retained.
        let mut evicted_key = [0u8; 32];
        evicted_key[0] = 0;
        assert!(rt.get_cached(&evicted_key).is_none());
        let mut newest_key = [0u8; 32];
        newest_key[0] = (total - 1) as u8;
        assert!(rt.get_cached(&newest_key).is_some());
    }
}
