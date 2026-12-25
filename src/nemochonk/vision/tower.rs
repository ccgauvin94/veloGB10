//! `nemochonk::vision::tower` — Lazy rank-0 30-layer Pixtral Vision Tower + SHA-256 byte-bounded
//! LRU Cache for NemoChonk (`Nano-95B` & `Flash-422B`).
//!
//! Pipeline (100% oracle-matched):
//!   `patch_conv (14x14)` -> `ln_pre (RMSNorm)` -> 30L SwiGLU ViT (fused `qkv` + inline 2D RoPE +
//!   `ST-VIS-005` 64x16 TC bidirectional attention + fused `w13` SwiGLU)
//!   -> `pre_mm_projector_norm (RMSNorm)` -> channel-major `2x2` `patch_merger` (`4*c + 2*dy + dx`)
//!   -> `patch_merger.merging_layer` -> `vision_language_adapter.w_in` -> `GELU(tanh)`
//!   -> `vision_language_adapter.w_out` -> `[n_img_tokens, D]` BF16!

use crate::nemochonk::config::{f32_to_bf16_rne, NemoChonkConfig, NemoChonkIndex, VisionConfig};
use crate::nemochonk::gpu::{dp, NemoChonkKernels};
use crate::nemochonk::vision::preproc::PreprocessedImage;
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

/// Default byte budget for cached `[n_img_tokens, D]` BF16 image embeddings on host (512 MiB,
/// matching `src/opts_table.rs::vision-embed-cache-mb`).
const VISION_EMBED_CACHE_DEFAULT_MB: usize = 512;
const VISION_CUBLAS_WS_BYTES: usize = 16 * 1024 * 1024;

struct VitBlasHandle(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for VitBlasHandle {}
unsafe impl Sync for VitBlasHandle {}

struct VitStream(sys::CUstream);
unsafe impl Send for VitStream {}
unsafe impl Sync for VitStream {}

#[derive(Default)]
struct VitScratch {
    cap_px: usize,
    cap_p: usize,
    cap_tok: usize,
    d_img: Option<CudaSlice<f32>>,
    x: Option<CudaSlice<u16>>,
    xn: Option<CudaSlice<u16>>,
    qkv: Option<CudaSlice<u16>>,
    q: Option<CudaSlice<u16>>,
    kk: Option<CudaSlice<u16>>,
    v: Option<CudaSlice<u16>>,
    o: Option<CudaSlice<u16>>,
    tmp: Option<CudaSlice<u16>>,
    fa_fb: Option<CudaSlice<u16>>,
    fa: Option<CudaSlice<u16>>,
    merged: Option<CudaSlice<u16>>,
    pm: Option<CudaSlice<u16>>,
    ad: Option<CudaSlice<u16>>,
    out: Option<CudaSlice<u16>>,
}

impl VitScratch {
    fn ensure(
        &mut self,
        dev: &Arc<CudaDevice>,
        n_px_floats: usize,
        n_p: usize,
        n_tok: usize,
        dv: usize,
        ff: usize,
        d_llm: usize,
    ) -> Result<()> {
        if n_px_floats > self.cap_px {
            self.d_img = Some(dev.alloc_zeros::<f32>(n_px_floats)?);
            self.cap_px = n_px_floats;
        }
        if n_p > self.cap_p {
            self.x = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.xn = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.qkv = Some(dev.alloc_zeros::<u16>(n_p * 3 * dv)?);
            self.q = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.kk = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.v = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.o = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.tmp = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.fa_fb = Some(dev.alloc_zeros::<u16>(n_p * 2 * ff)?);
            self.fa = Some(dev.alloc_zeros::<u16>(n_p * ff)?);
            self.cap_p = n_p;
        }
        if n_tok > self.cap_tok {
            self.merged = Some(dev.alloc_zeros::<u16>(n_tok * 4 * dv)?);
            self.pm = Some(dev.alloc_zeros::<u16>(n_tok * dv)?);
            self.ad = Some(dev.alloc_zeros::<u16>(n_tok * d_llm)?);
            self.out = Some(dev.alloc_zeros::<u16>(n_tok * d_llm)?);
            self.cap_tok = n_tok;
        }
        Ok(())
    }
}

struct VitLayerDev {
    attention_norm: CudaSlice<u16>,
    w_qkv: CudaSlice<u16>, // [3 * dv, dv]
    wo: CudaSlice<u16>,
    ffn_norm: CudaSlice<u16>,
    w_13: CudaSlice<u16>,  // [2 * ff, dv]
    w2: CudaSlice<u16>,
}

pub struct NemoChonkVisionTower {
    dev: Arc<CudaDevice>,
    pub vcfg: VisionConfig,
    pub llm_dim: usize,
    vision_stream: VitStream,
    vision_blas: VitBlasHandle,
    _vision_ws: CudaSlice<u8>,
    scratch: VitScratch,
    warmed: bool,
    patch_conv: CudaSlice<u16>,            // [2048, 3, 14, 14]
    ln_pre: CudaSlice<u16>,                // [2048]
    layers: Vec<VitLayerDev>,              // 30 layers
    pre_mm_projector_norm: CudaSlice<u16>, // [2048]
    merging_layer: CudaSlice<u16>,         // [2048, 8192]
    adapter_w_in: CudaSlice<u16>,          // [D, 2048]
    adapter_w_out: CudaSlice<u16>,         // [D, D]
    /// True byte-bounded SHA-256 LRU cache compressed with `BF16PLZ2` (`ST-IO-010`).
    cache: HashMap<[u8; 32], (usize, Vec<u8>)>,
    lru: VecDeque<[u8; 32]>,
    cache_bytes: usize,
    max_cache_bytes: usize,
}

impl Drop for NemoChonkVisionTower {
    fn drop(&mut self) {
        let _ = unsafe { result::ctx::set_current(*self.dev.cu_primary_ctx()) };
        if !self.vision_blas.0.is_null() {
            unsafe { cudarc::cublas::sys::cublasDestroy_v2(self.vision_blas.0) };
        }
        if !self.vision_stream.0.is_null() {
            unsafe { sys::cuStreamDestroy_v2(self.vision_stream.0) };
        }
    }
}

fn load_bf16(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, name: &str) -> Result<CudaSlice<u16>> {
    let (bits, _) = idx.read_bf16_u16(name)?;
    Ok(dev.htod_sync_copy(&bits)?)
}

fn load_norm_bf16(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, name: &str) -> Result<CudaSlice<u16>> {
    let dtype = &idx.entry(name)?.dtype;
    if dtype == "F32" {
        let (vals, _) = idx.read_as_f32(name)?;
        let bits: Vec<u16> = vals.into_iter().map(f32_to_bf16_rne).collect();
        Ok(dev.htod_sync_copy(&bits)?)
    } else {
        load_bf16(dev, idx, name)
    }
}

fn load_concat_bf16(
    dev: &Arc<CudaDevice>,
    idx: &NemoChonkIndex,
    names: &[&str],
) -> Result<CudaSlice<u16>> {
    let mut joined = Vec::new();
    for &n in names {
        let (bits, _) = idx.read_bf16_u16(n)?;
        joined.extend_from_slice(&bits);
    }
    Ok(dev.htod_sync_copy(&joined)?)
}

impl NemoChonkVisionTower {
    /// Lazily load all 30 Pixtral ViT layers & projector weights via `ShardReader` (`NemoChonkIndex`).
    pub fn load(dev: &Arc<CudaDevice>, dir: &Path, cfg: &NemoChonkConfig) -> Result<Self> {
        let vcfg = cfg
            .vision
            .clone()
            .ok_or_else(|| anyhow::anyhow!("model params.json has no vision_encoder section"))?;
        let t0 = std::time::Instant::now();
        let idx = NemoChonkIndex::open(dir)?;

        let patch_conv = load_bf16(dev, &idx, "vision_encoder.patch_conv.weight")?;
        let ln_pre = load_norm_bf16(dev, &idx, "vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            let wq_n = format!("{p}.attention.wq.weight");
            let wk_n = format!("{p}.attention.wk.weight");
            let wv_n = format!("{p}.attention.wv.weight");
            let w1_n = format!("{p}.feed_forward.w1.weight");
            let w3_n = format!("{p}.feed_forward.w3.weight");
            layers.push(VitLayerDev {
                attention_norm: load_norm_bf16(dev, &idx, &format!("{p}.attention_norm.weight"))?,
                w_qkv: load_concat_bf16(dev, &idx, &[&wq_n, &wk_n, &wv_n])?,
                wo: load_bf16(dev, &idx, &format!("{p}.attention.wo.weight"))?,
                ffn_norm: load_norm_bf16(dev, &idx, &format!("{p}.ffn_norm.weight"))?,
                w_13: load_concat_bf16(dev, &idx, &[&w1_n, &w3_n])?,
                w2: load_bf16(dev, &idx, &format!("{p}.feed_forward.w2.weight"))?,
            });
        }
        let pre_mm_projector_norm = load_norm_bf16(dev, &idx, "pre_mm_projector_norm.weight")?;
        let merging_layer = load_bf16(dev, &idx, "patch_merger.merging_layer.weight")?;
        let adapter_w_in = load_bf16(dev, &idx, "vision_language_adapter.w_in.weight")?;
        let adapter_w_out = load_bf16(dev, &idx, "vision_language_adapter.w_out.weight")?;

        idx.evict_all();
        drop(idx);
        crate::uma_mem::trim(dev);
        crate::rprintln!(
            "[nemochonk] loaded {}-layer Pixtral Vision Tower (D_v={}) in {:.2}s",
            vcfg.num_hidden_layers,
            vcfg.hidden_size,
            t0.elapsed().as_secs_f64()
        );

        let cache_mb = crate::opts::lookup("vision-embed-cache-mb")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(VISION_EMBED_CACHE_DEFAULT_MB);
        let max_cache_bytes = cache_mb.saturating_mul(1usize << 20);

        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
            .map_err(|e| anyhow!("nemochonk vision ctx bind: {e}"))?;
        let mut vst: sys::CUstream = std::ptr::null_mut();
        let rv = unsafe {
            sys::cuStreamCreate(&mut vst, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32)
        };
        ensure!(rv == sys::CUresult::CUDA_SUCCESS && !vst.is_null(), "vision cuStreamCreate: {rv:?}");
        let mut vblas: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let rb = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut vblas) };
        ensure!(
            rb == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !vblas.is_null(),
            "vision cublasCreate_v2: {rb:?}"
        );
        let rs = unsafe {
            cudarc::cublas::sys::cublasSetStream_v2(vblas, vst as cudarc::cublas::sys::cudaStream_t)
        };
        ensure!(rs == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "vision cublasSetStream: {rs:?}");
        let vision_ws = dev.alloc_zeros::<u8>(VISION_CUBLAS_WS_BYTES)?;
        let rw = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(
                vblas,
                (*vision_ws.device_ptr()) as *mut c_void,
                VISION_CUBLAS_WS_BYTES,
            )
        };
        ensure!(rw == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "vision cublasSetWorkspace: {rw:?}");

        Ok(Self {
            dev: Arc::clone(dev),
            vcfg,
            llm_dim: cfg.dim,
            vision_stream: VitStream(vst),
            vision_blas: VitBlasHandle(vblas),
            _vision_ws: vision_ws,
            scratch: VitScratch::default(),
            warmed: false,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            merging_layer,
            adapter_w_in,
            adapter_w_out,
            cache: HashMap::new(),
            lru: VecDeque::new(),
            cache_bytes: 0,
            max_cache_bytes,
        })
    }

    fn touch_lru(&mut self, key: &[u8; 32]) {
        if self.lru.back() == Some(key) {
            return;
        }
        if let Some(pos) = self.lru.iter().position(|k| k == key) {
            self.lru.remove(pos);
            self.lru.push_back(*key);
        }
    }

    fn insert_cached(&mut self, key: [u8; 32], val: &[u16]) {
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(val.as_ptr() as *const u8, val.len() * 2)
        };
        let comp = crate::bf12::compress_bf16_planes(raw_bytes);
        let bytes = comp.len();
        if self.max_cache_bytes == 0 || bytes > self.max_cache_bytes {
            return;
        }
        if let Some(old) = self.cache.remove(&key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(old.1.len());
            if let Some(pos) = self.lru.iter().position(|k| k == &key) {
                self.lru.remove(pos);
            }
        }
        while self.cache_bytes.saturating_add(bytes) > self.max_cache_bytes {
            let Some(ev_k) = self.lru.pop_front() else {
                break;
            };
            if let Some(ev_v) = self.cache.remove(&ev_k) {
                self.cache_bytes = self.cache_bytes.saturating_sub(ev_v.1.len());
            }
        }
        self.cache_bytes += bytes;
        self.lru.push_back(key);
        self.cache.insert(key, (val.len(), comp));
    }

    /// Encode one preprocessed image on the isolated Vision CUDA stream (`ST-VIS-008/009`, `BF16PLZ2` cache).
    pub fn encode(&mut self, k: &NemoChonkKernels, img: &PreprocessedImage) -> Result<Vec<u16>> {
        if let Some((orig_u16s, comp)) = self.cache.get(&img.sha256) {
            let n_elems = *orig_u16s;
            let raw = crate::bf12::decompress_bf16_planes(comp)?;
            ensure!(raw.len() == n_elems * 2, "vision cache decode size mismatch");
            let out = crate::podread::pod_cow::<u16>(&raw).into_owned();
            self.touch_lru(&img.sha256);
            return Ok(out);
        }
        let dv = self.vcfg.hidden_size;
        let ff = self.vcfg.intermediate_size;
        let hv = self.vcfg.num_attention_heads;
        let d_llm = self.llm_dim;
        let n_p = img.h_p * img.w_p;
        let n_tok = img.n_img_tokens();
        ensure!(n_p > 0 && n_tok > 0, "empty patch grid");

        if !self.warmed {
            self.warmed = true;
            // Warm up ViT kernels & cuBLAS heuristics on tiny `2x2` dummy grid before first request image
            let ps = self.vcfg.patch_size.max(14);
            let dummy = PreprocessedImage {
                sha256: [0u8; 32],
                h_px: 2 * ps,
                w_px: 2 * ps,
                h_p: 2,
                w_p: 2,
                n_rows: 1,
                n_cols: 1,
                chw: vec![0.0f32; 3 * (2 * ps) * (2 * ps)],
            };
            if img.sha256 != [0u8; 32] && dummy.n_patches() < n_p.max(8) {
                let _ = self.run_gpu_encode(k, &dummy);
            }
        }

        let host = self.run_gpu_encode(k, img)?;
        if img.sha256 != [0u8; 32] {
            self.insert_cached(img.sha256, &host);
        }
        Ok(host)
    }

    fn run_gpu_encode(&mut self, k: &NemoChonkKernels, img: &PreprocessedImage) -> Result<Vec<u16>> {
        let dev = &self.dev;
        let vst = self.vision_stream.0;
        let vblas = self.vision_blas.0;
        let dv = self.vcfg.hidden_size;
        let ff = self.vcfg.intermediate_size;
        let hv = self.vcfg.num_attention_heads;
        let d_llm = self.llm_dim;
        let n_p = img.h_p * img.w_p;
        let n_tok = img.n_img_tokens();

        self.scratch.ensure(dev, img.chw.len(), n_p, n_tok, dv, ff, d_llm)?;
        let d_img = dp(self.scratch.d_img.as_ref().unwrap());
        let x = dp(self.scratch.x.as_ref().unwrap());
        let xn = dp(self.scratch.xn.as_ref().unwrap());
        let qkv = dp(self.scratch.qkv.as_ref().unwrap());
        let q = dp(self.scratch.q.as_ref().unwrap());
        let kk = dp(self.scratch.kk.as_ref().unwrap());
        let v = dp(self.scratch.v.as_ref().unwrap());
        let o = dp(self.scratch.o.as_ref().unwrap());
        let tmp = dp(self.scratch.tmp.as_ref().unwrap());
        let fa_fb = dp(self.scratch.fa_fb.as_ref().unwrap());
        let fa = dp(self.scratch.fa.as_ref().unwrap());
        let merged = dp(self.scratch.merged.as_ref().unwrap());
        let pm = dp(self.scratch.pm.as_ref().unwrap());
        let ad = dp(self.scratch.ad.as_ref().unwrap());
        let out = dp(self.scratch.out.as_ref().unwrap());

        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
            .map_err(|e| anyhow!("vision ctx bind: {e}"))?;
        let rh = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                d_img,
                img.chw.as_ptr() as *const c_void,
                img.chw.len() * std::mem::size_of::<f32>(),
                vst,
            )
        };
        ensure!(rh == sys::CUresult::CUDA_SUCCESS, "vision cuMemcpyHtoDAsync_v2: {rh:?}");

        k.run_on_stream(vst, || -> Result<()> {
            k.vit_patch_conv(d_img, dp(&self.patch_conv), x, img.h_px, img.w_px, img.w_p, n_p, dv)?;
            k.rmsnorm_bf16(x, dp(&self.ln_pre), x, n_p, dv, 1e-5)?;
            if !self.layers.is_empty() {
                k.rmsnorm_bf16(x, dp(&self.layers[0].attention_norm), xn, n_p, dv, 1e-5)?;
            }
            let n_layers = self.layers.len();
            for (li, layer) in self.layers.iter().enumerate() {
                k.cublas_bf16_gemm_on(vblas, vst, xn, dp(&layer.w_qkv), qkv, n_p, 3 * dv, dv, dv, 3 * dv, false)?;
                k.vit_qkv_rope_split(qkv, q, kk, v, n_p, hv, img.w_p, self.vcfg.rope_theta)?;
                k.vit_bidir_attn(q, kk, v, o, n_p, hv)?;
                k.cublas_bf16_gemm_on(vblas, vst, o, dp(&layer.wo), tmp, n_p, dv, dv, dv, dv, false)?;
                k.vit_add_rmsnorm(x, tmp, dp(&layer.ffn_norm), xn, n_p, dv, 1e-5)?;

                k.cublas_bf16_gemm_on(vblas, vst, xn, dp(&layer.w_13), fa_fb, n_p, 2 * ff, dv, dv, 2 * ff, false)?;
                k.vit_swiglu_strided(fa_fb, fa, n_p, ff)?;
                k.cublas_bf16_gemm_on(vblas, vst, fa, dp(&layer.w2), tmp, n_p, dv, ff, ff, dv, false)?;
                if li + 1 < n_layers {
                    k.vit_add_rmsnorm(x, tmp, dp(&self.layers[li + 1].attention_norm), xn, n_p, dv, 1e-5)?;
                } else if self.vcfg.add_pre_mm_projector_layer_norm {
                    k.vit_add_rmsnorm(x, tmp, dp(&self.pre_mm_projector_norm), x, n_p, dv, 1e-5)?;
                } else {
                    k.bf16_add_inplace(x, tmp, n_p * dv)?;
                }
            }
            if n_layers == 0 && self.vcfg.add_pre_mm_projector_layer_norm {
                k.rmsnorm_bf16(x, dp(&self.pre_mm_projector_norm), x, n_p, dv, 1e-5)?;
            }

            k.vit_patch_merge(x, merged, img.n_rows, img.n_cols, dv)?;
            k.cublas_bf16_gemm_on(vblas, vst, merged, dp(&self.merging_layer), pm, n_tok, dv, 4 * dv, 4 * dv, dv, false)?;
            k.cublas_bf16_gemm_on(vblas, vst, pm, dp(&self.adapter_w_in), ad, n_tok, d_llm, dv, dv, d_llm, false)?;
            k.vit_gelu_tanh(ad, n_tok * d_llm)?;
            k.cublas_bf16_gemm_on(vblas, vst, ad, dp(&self.adapter_w_out), out, n_tok, d_llm, d_llm, d_llm, d_llm, false)?;
            Ok(())
        })?;

        let mut host = vec![0u16; n_tok * d_llm];
        let rd = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host.as_mut_ptr() as *mut c_void,
                out,
                host.len() * std::mem::size_of::<u16>(),
                vst,
            )
        };
        ensure!(rd == sys::CUresult::CUDA_SUCCESS, "vision cuMemcpyDtoHAsync_v2: {rd:?}");
        crate::host_wait::stream_wait(vst).map_err(|e| anyhow!("vision stream_wait: {e:?}"))?;
        Ok(host)
    }
}
