//! GPU 50-layer Perception Vision/Video Tower (`H=1536`, `16H`, `HD=96`, MXFP8 + NVFP4 + BF16) +
//! 2x2 pixel-shuffle + `vision_adapter` + `vision_projection` + `perception_emb_norm`.

use super::preproc::PreparedVisionInput;
use crate::fp4l::pack::Dt;
use crate::muse_glimmer::config::{MuseGlimmerConfig, MuseVisionConfig};
use crate::muse_glimmer::gpu::{dp, KArgs, MuseKernels, OwnedCublas};
use crate::muse_glimmer::pack::{mx8_frag_into, nv4_frag_into, MusePack};
use anyhow::{anyhow, bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

struct VisionStream(sys::CUstream);
unsafe impl Send for VisionStream {}
unsafe impl Sync for VisionStream {}
impl Drop for VisionStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuStreamDestroy_v2(self.0); }
        }
    }
}

struct VisionWork {
    cap_p: usize,
    cap_out: usize,
    d_patches: CudaSlice<u16>,
    d_pos: CudaSlice<u16>,
    d_cos: CudaSlice<f32>,
    d_sin: CudaSlice<f32>,
    d_sperm: CudaSlice<i32>,
    d_iperm: CudaSlice<i32>,
    d_wstart: CudaSlice<i32>,
    d_wend: CudaSlice<i32>,
    d_pperm: CudaSlice<i32>,
    x_raw: CudaSlice<u16>,
    x_perm: CudaSlice<u16>,
    x_norm: CudaSlice<u16>,
    x_f16: CudaSlice<u16>,
    q_b: CudaSlice<u16>,
    k_b: CudaSlice<u16>,
    v_b: CudaSlice<u16>,
    a_b: CudaSlice<u16>,
    a_f16: CudaSlice<u16>,
    dlt: CudaSlice<u16>,
    f_mid: CudaSlice<u16>,
    f_f16: CudaSlice<u16>,
    pooled: CudaSlice<u16>,
    a1: CudaSlice<u16>,
    a2: CudaSlice<u16>,
    out_emb: CudaSlice<u16>,
}

fn htod_async_slice<T>(st: sys::CUstream, src: &[T], dst: &CudaSlice<T>) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(src);
    let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dp(dst), src.as_ptr() as *const c_void, bytes, st) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "vit cuMemcpyHtoDAsync({bytes} B): {r:?}");
    Ok(())
}

pub enum VitProj {
    Mx8 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        bias: Option<CudaSlice<u16>>,
        n: usize,
        k: usize,
    },
    Nv4 {
        w: CudaSlice<u8>,
        s: CudaSlice<u8>,
        gs: f32,
        bias: Option<CudaSlice<u16>>,
        n: usize,
        k: usize,
    },
    Bf16 {
        w: CudaSlice<u16>,
        bias: Option<CudaSlice<u16>>,
        n: usize,
        k: usize,
    },
}

impl VitProj {
    pub fn load(dev: &Arc<CudaDevice>, pack: &MusePack, prefix: &str, with_bias: bool) -> Result<Self> {
        let bias = if with_bias && pack.has(&format!("{prefix}.bias")) {
            Some(dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        let wr = pack.st.get(&format!("{prefix}.weight"))?;
        match wr.dtype {
            Dt::F8e4m3 => {
                let (codes, scales, n, k) = pack.read_mxfp8_raw(prefix)?;
                let mut w = vec![0u8; codes.len()];
                let mut s = vec![0u8; scales.len()];
                mx8_frag_into(&codes, &scales, n, k, &mut w, &mut s);
                Ok(Self::Mx8 { w: dev.htod_sync_copy(&w)?, s: dev.htod_sync_copy(&s)?, bias, n, k })
            }
            Dt::U8 => {
                let (codes, scales, gs, n, k) = pack.read_nvfp4_raw(prefix)?;
                let mut w = vec![0u8; codes.len()];
                let mut s = vec![0u8; scales.len()];
                nv4_frag_into(&codes, &scales, n, k, &mut w, &mut s);
                Ok(Self::Nv4 { w: dev.htod_sync_copy(&w)?, s: dev.htod_sync_copy(&s)?, gs, bias, n, k })
            }
            Dt::Bf16 | Dt::F16 | Dt::F32 => {
                let (n, k) = (wr.shape[0], wr.shape[1]);
                let bits = pack.read_bf16_u16(&format!("{prefix}.weight"))?;
                Ok(Self::Bf16 { w: dev.htod_sync_copy(&bits)?, bias, n, k })
            }
            other => bail!("vision proj {prefix}: unsupported dtype {other:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_on(
        &self,
        k: &MuseKernels,
        blas: cudarc::cublas::sys::cublasHandle_t,
        stream: sys::CUstream,
        x_bf16: u64,
        x_f16: u64,
        out_bf16: u64,
        m: usize,
        apply_gelu: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match self {
            Self::Mx8 { w, s, bias, n, k: ki } => {
                let bp = bias.as_ref().map_or(0u64, dp);
                if m >= 33 {
                    k.launch_on(
                        stream,
                        "mg_vit_mx8_gemm_pf",
                        (n.div_ceil(16).div_ceil(4) as u32, m.div_ceil(64) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(x_f16).v(bp).v(out_bf16)
                            .v(m as i32).v(*ki as i32).v(*n as i32).v(i32::from(apply_gelu)),
                    )
                } else {
                    k.launch_on(
                        stream,
                        "mg_vit_mx8_gemm",
                        (n.div_ceil(16).div_ceil(4) as u32, m.div_ceil(16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(x_f16).v(bp).v(out_bf16)
                            .v(m as i32).v(*ki as i32).v(*n as i32).v(i32::from(apply_gelu)),
                    )
                }
            }
            Self::Nv4 { w, s, gs, bias, n, k: ki } => {
                if m >= 33 && (*ki % 128 == 0) {
                    k.launch_on(
                        stream,
                        "mg_nv4_gemm_pf",
                        ((m.div_ceil(64) * n.div_ceil(16).div_ceil(8)) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(0u64).v(*gs)
                            .v(x_bf16).v(out_bf16).v(0u64).v(0u64)
                            .v(m as i32).v(*ki as i32).v(*n as i32).v(0i32),
                    )?;
                } else {
                    k.launch_on(
                        stream,
                        "mg_nv4_gemm",
                        (n.div_ceil(16).div_ceil(4) as u32, m.div_ceil(16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(0u64).v(*gs)
                            .v(x_bf16).v(out_bf16).v(0u64).v(0u64)
                            .v(m as i32).v(*ki as i32).v(*n as i32).v(0i32),
                    )?;
                }
                let bp = bias.as_ref().map_or(0u64, dp);
                if bp != 0 || apply_gelu {
                    k.launch_on(
                        stream,
                        "mg_vit_bias_gelu",
                        (n.div_ceil(256) as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(out_bf16).v(bp).v(m as i32).v(*n as i32).v(i32::from(apply_gelu)),
                    )?;
                }
                Ok(())
            }
            Self::Bf16 { w, bias, n, k: ki } => {
                let bp = bias.as_ref().map_or(0u64, dp);
                if m >= 16 {
                    k.bf16_gemm_ldc_on(blas, stream, x_bf16, dp(w), out_bf16, m, *n, *ki, *n, 0)?;
                    if bp != 0 || apply_gelu {
                        k.launch_on(
                            stream,
                            "mg_vit_bias_gelu",
                            (n.div_ceil(256) as u32, m as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(out_bf16).v(bp).v(m as i32).v(*n as i32).v(i32::from(apply_gelu)),
                        )?;
                    }
                    Ok(())
                } else {
                    k.launch_on(
                        stream,
                        "mg_vit_bf16_linear",
                        (n.div_ceil(4) as u32, m as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_bf16).v(dp(w)).v(bp).v(out_bf16)
                            .v(m as i32).v(*ki as i32).v(*n as i32).v(i32::from(apply_gelu)),
                    )
                }
            }
        }
    }
}

pub struct VitLayer {
    pub norm1_w: CudaSlice<u16>,
    pub norm1_b: CudaSlice<u16>,
    pub norm2_w: CudaSlice<u16>,
    pub norm2_b: CudaSlice<u16>,
    pub q_proj: VitProj,
    pub k_proj: VitProj,
    pub v_proj: VitProj,
    pub proj: VitProj,
    pub fc1: VitProj,
    pub fc2: VitProj,
}

pub struct VisionTower {
    pub dev: Arc<CudaDevice>,
    pub vc: MuseVisionConfig,
    pub text_hidden: usize,
    pub text_rms_eps: f32,
    pub pos_table_f32: Vec<f32>,
    pub patch_embed: VitProj,
    pub ln_pre_w: CudaSlice<u16>,
    pub ln_pre_b: CudaSlice<u16>,
    pub ln_post_w: CudaSlice<u16>,
    pub ln_post_b: CudaSlice<u16>,
    pub layers: Vec<VitLayer>,
    pub adapter_fc1: VitProj,
    pub adapter_fc2: VitProj,
    pub vision_proj: VitProj,
    stream: VisionStream,
    blas: OwnedCublas,
    work: Mutex<Option<VisionWork>>,
}

impl VisionTower {
    pub fn load(dev: Arc<CudaDevice>, pack: &MusePack, cfg: &MuseGlimmerConfig) -> Result<Self> {
        let vc = cfg.vision.clone().ok_or_else(|| anyhow::anyhow!("missing vision_config"))?;
        let pos_table_f32 = pack
            .read_f32("model.vision_tower.patch_embedder.position_embedding_table.weight")?
            .into_iter()
            .map(|v| half::bf16::from_f32(v).to_f32())
            .collect();
        let patch_embed = VitProj::load(&dev, pack, "model.vision_tower.patch_embedder.patch_embedding", false)?;
        let ln_pre_w = dev.htod_sync_copy(&pack.read_bf16_u16("model.vision_tower.ln_pre.weight")?)?;
        let ln_pre_b = dev.htod_sync_copy(&pack.read_bf16_u16("model.vision_tower.ln_pre.bias")?)?;
        let ln_post_w = dev.htod_sync_copy(&pack.read_bf16_u16("model.vision_tower.ln_post.weight")?)?;
        let ln_post_b = dev.htod_sync_copy(&pack.read_bf16_u16("model.vision_tower.ln_post.bias")?)?;

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for l in 0..vc.num_hidden_layers {
            let p = format!("model.vision_tower.layers.{l}");
            layers.push(VitLayer {
                norm1_w: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.norm1.weight"))?)?,
                norm1_b: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.norm1.bias"))?)?,
                norm2_w: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.norm2.weight"))?)?,
                norm2_b: dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{p}.norm2.bias"))?)?,
                q_proj: VitProj::load(&dev, pack, &format!("{p}.attn.q_proj"), true)?,
                k_proj: VitProj::load(&dev, pack, &format!("{p}.attn.k_proj"), true)?,
                v_proj: VitProj::load(&dev, pack, &format!("{p}.attn.v_proj"), true)?,
                proj: VitProj::load(&dev, pack, &format!("{p}.attn.proj"), true)?,
                fc1: VitProj::load(&dev, pack, &format!("{p}.mlp.fc1"), true)?,
                fc2: VitProj::load(&dev, pack, &format!("{p}.mlp.fc2"), true)?,
            });
        }
        let adapter_fc1 = VitProj::load(&dev, pack, "model.vision_adapter.fc1", false)?;
        let adapter_fc2 = VitProj::load(&dev, pack, "model.vision_adapter.fc2", false)?;
        let vision_proj = VitProj::load(&dev, pack, "model.vision_projection", false)?;

        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "vit cuStreamCreate: {sr:?}");
        let stream = VisionStream(st);
        let blas = OwnedCublas::new(&dev, stream.0, 8usize << 20)?;
        let k = MuseKernels::global(&dev)?;
        if let VitProj::Bf16 { w, n, k: ki, .. } = &patch_embed {
            let dummy_x = dev.alloc_zeros::<u16>(16 * (*ki))?;
            let dummy_y = dev.alloc_zeros::<u16>(16 * (*n))?;
            k.bf16_gemm_ldc_on(blas.handle, stream.0, dp(&dummy_x), dp(w), dp(&dummy_y), 16, *n, *ki, *n, 0)?;
            crate::host_wait::stream_wait(stream.0)?;
        }

        Ok(Self {
            dev,
            vc,
            text_hidden: cfg.text.hidden_size,
            text_rms_eps: cfg.text.rms_norm_eps,
            pos_table_f32,
            patch_embed,
            ln_pre_w,
            ln_pre_b,
            ln_post_w,
            ln_post_b,
            layers,
            adapter_fc1,
            adapter_fc2,
            vision_proj,
            stream,
            blas,
            work: Mutex::new(None),
        })
    }

    pub fn encode(&self, inp: &PreparedVisionInput) -> Result<Vec<u16>> {
        let p = inp.n_patches;
        let d = self.vc.hidden_size;
        let inter = self.vc.intermediate_size;
        let nh = self.vc.num_attention_heads;
        let hd = self.vc.head_dim;
        let ff = self.vc.merge_size * self.vc.merge_size;
        let n_out = inp.n_out_tokens;
        ensure!(hd == 96 && ff == 4, "vision kernel assumes hd=96, merge=2");
        let k = MuseKernels::global(&self.dev)?;
        k.bind_ctx()?;
        let st = self.stream.0;
        let blas = self.blas.handle;

        let mut work_guard = self.work.lock().map_err(|_| anyhow!("vision work mutex poisoned"))?;
        let patch_dim = if p > 0 {
            inp.patches_bf16.len() / p
        } else {
            3 * self.vc.patch_size * self.vc.patch_size
        };
        let samples = inp.samples_per_pos.max(1);
        let need_pperm = n_out * ff * samples;
        let need_p = p.max(256);
        let need_out = n_out.max(64);
        let realloc = match work_guard.as_ref() {
            Some(w) => {
                p > w.cap_p
                    || n_out > w.cap_out
                    || need_pperm > w.d_pperm.len()
                    || p * patch_dim > w.d_patches.len()
            }
            None => true,
        };
        if realloc {
            let cp = need_p.next_power_of_two();
            let co = need_out.next_power_of_two();
            *work_guard = Some(VisionWork {
                cap_p: cp,
                cap_out: co,
                d_patches: self.dev.alloc_zeros::<u16>(cp * patch_dim)?,
                d_pos: self.dev.alloc_zeros::<u16>(cp * d)?,
                d_cos: self.dev.alloc_zeros::<f32>(cp * 48)?,
                d_sin: self.dev.alloc_zeros::<f32>(cp * 48)?,
                d_sperm: self.dev.alloc_zeros::<i32>(cp)?,
                d_iperm: self.dev.alloc_zeros::<i32>(cp)?,
                d_wstart: self.dev.alloc_zeros::<i32>(cp)?,
                d_wend: self.dev.alloc_zeros::<i32>(cp)?,
                d_pperm: self.dev.alloc_zeros::<i32>(co * ff * samples.max(4))?,
                x_raw: self.dev.alloc_zeros::<u16>(cp * d)?,
                x_perm: self.dev.alloc_zeros::<u16>(cp * d)?,
                x_norm: self.dev.alloc_zeros::<u16>(cp * d)?,
                x_f16: self.dev.alloc_zeros::<u16>(cp * d)?,
                q_b: self.dev.alloc_zeros::<u16>(cp * d)?,
                k_b: self.dev.alloc_zeros::<u16>(cp * d)?,
                v_b: self.dev.alloc_zeros::<u16>(cp * d)?,
                a_b: self.dev.alloc_zeros::<u16>(cp * d)?,
                a_f16: self.dev.alloc_zeros::<u16>(cp * d)?,
                dlt: self.dev.alloc_zeros::<u16>(cp * d)?,
                f_mid: self.dev.alloc_zeros::<u16>(cp * inter)?,
                f_f16: self.dev.alloc_zeros::<u16>(cp * inter)?,
                pooled: self.dev.alloc_zeros::<u16>(co * d * ff)?,
                a1: self.dev.alloc_zeros::<u16>(co * self.vc.projector_hidden_size)?,
                a2: self.dev.alloc_zeros::<u16>(co * self.vc.projector_hidden_size)?,
                out_emb: self.dev.alloc_zeros::<u16>(co * self.text_hidden)?,
            });
        }
        let w = work_guard.as_ref().unwrap();
        htod_async_slice(st, &inp.patches_bf16, &w.d_patches)?;
        htod_async_slice(st, &inp.pos_emb_bf16, &w.d_pos)?;
        htod_async_slice(st, &inp.cos_2d_perm, &w.d_cos)?;
        htod_async_slice(st, &inp.sin_2d_perm, &w.d_sin)?;
        htod_async_slice(st, &inp.sparse_perm, &w.d_sperm)?;
        htod_async_slice(st, &inp.inv_perm, &w.d_iperm)?;
        htod_async_slice(st, &inp.win_start, &w.d_wstart)?;
        htod_async_slice(st, &inp.win_end, &w.d_wend)?;
        htod_async_slice(st, &inp.pixel_perm, &w.d_pperm)?;

        self.patch_embed.forward_on(k, blas, st, dp(&w.d_patches), 0, dp(&w.x_raw), p, false)?;
        k.launch_on(
            st,
            "mg_vit_add_bf16",
            ((p * d).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&w.x_raw)).v(dp(&w.d_pos)).v((p * d) as i32),
        )?;
        k.launch_on(
            st,
            "mg_vit_layernorm",
            (p as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&w.x_raw)).v(dp(&self.ln_pre_w)).v(dp(&self.ln_pre_b))
                .v(dp(&w.x_norm)).v(0u64).v(p as i32).v(d as i32).v(self.vc.layer_norm_eps),
        )?;
        k.launch_on(
            st,
            "mg_vit_permute_gather",
            (d.div_ceil(256) as u32, p as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&w.x_norm)).v(dp(&w.d_sperm)).v(dp(&w.x_perm)).v(p as i32).v(d as i32),
        )?;

        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        for (li, lw) in self.layers.iter().enumerate() {
            let is_win = self.vc.is_window_layer[li];
            k.launch_on(
                st,
                "mg_vit_layernorm",
                (p as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&w.x_perm)).v(dp(&lw.norm1_w)).v(dp(&lw.norm1_b))
                    .v(dp(&w.x_norm)).v(dp(&w.x_f16)).v(p as i32).v(d as i32).v(self.vc.layer_norm_eps),
            )?;
            lw.q_proj.forward_on(k, blas, st, dp(&w.x_norm), dp(&w.x_f16), dp(&w.q_b), p, false)?;
            lw.k_proj.forward_on(k, blas, st, dp(&w.x_norm), dp(&w.x_f16), dp(&w.k_b), p, false)?;
            lw.v_proj.forward_on(k, blas, st, dp(&w.x_norm), dp(&w.x_f16), dp(&w.v_b), p, false)?;

            k.launch_on(
                st,
                "mg_vit_rope2d_interleaved",
                ((2 * nh) as u32, p as u32, 1),
                (64, 1, 1),
                0,
                KArgs::new().v(dp(&w.q_b)).v(dp(&w.k_b)).v(dp(&w.d_cos)).v(dp(&w.d_sin)).v(p as i32).v(nh as i32),
            )?;
            if p >= 16 {
                k.launch_on(
                    st,
                    "mg_vit_attn_hd96_tc",
                    (nh as u32, p.div_ceil(64) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&w.q_b)).v(dp(&w.k_b)).v(dp(&w.v_b))
                        .v(if is_win { dp(&w.d_wstart) } else { 0u64 })
                        .v(if is_win { dp(&w.d_wend) } else { 0u64 })
                        .v(dp(&w.a_b)).v(dp(&w.a_f16)).v(p as i32).v(nh as i32).v(attn_scale),
                )?;
            } else {
                k.launch_on(
                    st,
                    "mg_vit_attn_hd96",
                    (nh as u32, p as u32, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&w.q_b)).v(dp(&w.k_b)).v(dp(&w.v_b))
                        .v(if is_win { dp(&w.d_wstart) } else { 0u64 })
                        .v(if is_win { dp(&w.d_wend) } else { 0u64 })
                        .v(dp(&w.a_b)).v(dp(&w.a_f16)).v(p as i32).v(nh as i32).v(attn_scale),
                )?;
            }
            lw.proj.forward_on(k, blas, st, dp(&w.a_b), dp(&w.a_f16), dp(&w.dlt), p, false)?;
            k.launch_on(
                st,
                "mg_vit_add_bf16",
                ((p * d).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&w.x_perm)).v(dp(&w.dlt)).v((p * d) as i32),
            )?;

            k.launch_on(
                st,
                "mg_vit_layernorm",
                (p as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&w.x_perm)).v(dp(&lw.norm2_w)).v(dp(&lw.norm2_b))
                    .v(dp(&w.x_norm)).v(dp(&w.x_f16)).v(p as i32).v(d as i32).v(self.vc.layer_norm_eps),
            )?;
            lw.fc1.forward_on(k, blas, st, dp(&w.x_norm), dp(&w.x_f16), dp(&w.f_mid), p, true)?;
            k.launch_on(
                st,
                "mg_bf16_to_f16",
                ((p * inter).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&w.f_mid)).v(dp(&w.f_f16)).v((p * inter) as i32),
            )?;
            lw.fc2.forward_on(k, blas, st, dp(&w.f_mid), dp(&w.f_f16), dp(&w.dlt), p, false)?;
            k.launch_on(
                st,
                "mg_vit_add_bf16",
                ((p * d).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&w.x_perm)).v(dp(&w.dlt)).v((p * d) as i32),
            )?;
        }

        k.launch_on(
            st,
            "mg_vit_permute_gather",
            (d.div_ceil(256) as u32, p as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&w.x_perm)).v(dp(&w.d_iperm)).v(dp(&w.x_raw)).v(p as i32).v(d as i32),
        )?;
        k.launch_on(
            st,
            "mg_vit_layernorm",
            (p as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&w.x_raw)).v(dp(&self.ln_post_w)).v(dp(&self.ln_post_b))
                .v(dp(&w.x_norm)).v(0u64).v(p as i32).v(d as i32).v(self.vc.layer_norm_eps),
        )?;

        k.launch_on(
            st,
            "mg_vit_pool_pixel_shuffle",
            (d.div_ceil(256) as u32, n_out as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&w.x_norm)).v(dp(&w.d_pperm)).v(dp(&w.pooled))
                .v(n_out as i32).v(d as i32).v(ff as i32).v(inp.samples_per_pos as i32),
        )?;

        self.adapter_fc1.forward_on(k, blas, st, dp(&w.pooled), 0, dp(&w.a1), n_out, true)?;
        self.adapter_fc2.forward_on(k, blas, st, dp(&w.a1), 0, dp(&w.a2), n_out, true)?;
        self.vision_proj.forward_on(k, blas, st, dp(&w.a2), 0, dp(&w.out_emb), n_out, false)?;
        k.launch_on(
            st,
            "mg_rmsnorm_noweight",
            (n_out as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&w.out_emb)).v(dp(&w.out_emb)).v(n_out as i32)
                .v(self.text_hidden as i32).v(self.text_rms_eps),
        )?;
        crate::host_wait::stream_wait(st)?;
        let out_len = n_out * self.text_hidden;
        let mut out = vec![0u16; out_len];
        let r = unsafe { sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dp(&w.out_emb), out_len * 2) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "vit cuMemcpyDtoH({} B): {r:?}", out_len * 2);
        Ok(out)
    }
}
