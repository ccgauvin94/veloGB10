//! `hy4::gpu::stage` — `O_DIRECT` flat-binary NVMe stage cache adapter (`crate::stage_cache` +
//! `crate::vmm_arena`) for `HYV4Flash` warm reboots at ~6.6 GB/s.

use super::weights::{
    DenseDtype, DenseMlpWeights, DflyHiddenCorrection, DflyLayerWeights, DflyWeights, EngramLayerDev,
    Hy4LinearWeight, Hy4Weights, HyperHeadWeights, IhcWeights, IndexerWeights, LatentMoeWeights,
    LayerMlpWeights, LayerWeights, MlaWeights, VitLayerDev, VitWeights,
};
use crate::hy4::config::Hy4Config;
use crate::hy4::engram::{Hy4EngramLayerHash, Hy4EngramRuntime};
use crate::hy4::tp::shard::Hy4Shard;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceRepr, DeviceSlice, ValidAsZeroBits};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
struct LinMeta {
    kind: u8, // 0=Nvfp4, 1=Fp8B32, 2=Bf12, 3=Bf16
    k_in: usize,
    n_out: usize,
    gs_bits: u32,
    eb: u32,
    ntiles: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct IdxMeta {
    token_key_proj: LinMeta,
    query_proj: LinMeta,
    head_weight_proj: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct MlaMeta {
    nh_local: usize,
    is_sparse: bool,
    window: usize,
    rope_theta_bits: u32,
    q_a_proj: LinMeta,
    q_b_proj: LinMeta,
    kv_a_proj: LinMeta,
    linear_gate: LinMeta,
    o_proj: LinMeta,
    indexer: Option<IdxMeta>,
}

#[derive(Serialize, Deserialize, Debug)]
struct DenseMeta {
    gate: LinMeta,
    up: LinMeta,
    down: LinMeta,
    has_post_norm: bool,
}

#[derive(Serialize, Deserialize, Debug)]
struct LatentMoeMeta {
    router_gate: LinMeta,
    routed_down: LinMeta,
    routed_up: LinMeta,
    shared: DenseMeta,
    i_local: usize,
    e0: usize,
    e1: usize,
}

#[derive(Serialize, Deserialize, Debug)]
enum MlpMeta {
    Dense(DenseMeta),
    LatentMoe(LatentMoeMeta),
}

#[derive(Serialize, Deserialize, Debug)]
struct EngramMeta {
    layer0: usize,
    lookup_table: Vec<i32>,
    value_proj: LinMeta,
    key_projs: Vec<LinMeta>,
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    attn: MlaMeta,
    engram: Option<EngramMeta>,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct DflyLayerMeta {
    attn: MlaMeta,
    mlp: DenseMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct DflyHcMeta {
    gate: LinMeta,
    up: LinMeta,
    down: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct DflyMeta {
    eh_proj: LinMeta,
    layers: Vec<DflyLayerMeta>,
    hc: Option<DflyHcMeta>,
    conf_w: Option<LinMeta>,
}

#[derive(Serialize, Deserialize, Debug)]
struct VitLayerMeta {
    q: LinMeta,
    k: LinMeta,
    v: LinMeta,
    o: LinMeta,
    fc1: LinMeta,
    fc2: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct VitMeta {
    layers: Vec<VitLayerMeta>,
    proj2: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct Hy4StageMeta {
    inv_gain_bits: u32,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
    dfly: Option<DflyMeta>,
    vit: Option<VitMeta>,
}

fn stage_fingerprint(
    dir: &Path,
    cfg: &Hy4Config,
    shard: &Hy4Shard,
    enable_dfly: bool,
    enable_vit: bool,
    dt: DenseDtype,
) -> String {
    let tag = format!(
        "hy4-v2:tfp5={}:dfly={}:vit={}:dense={}:h={}:L={}",
        u8::from(cfg.is_veloq1_tfp5),
        u8::from(enable_dfly),
        u8::from(enable_vit),
        dt.label(),
        cfg.hidden_size,
        cfg.num_hidden_layers
    );
    stage_cache::compute_fingerprint(dir, "hy4", &shard.fingerprint_words(), &tag)
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    model_dir: &Path,
    cfg: &Hy4Config,
    shard: &Hy4Shard,
    enable_dfly: bool,
    enable_vit: bool,
    dt: DenseDtype,
) -> Result<Option<Hy4Weights>> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off || mode == StageMode::On {
        return Ok(None);
    }
    let fprint = stage_fingerprint(model_dir, cfg, shard, enable_dfly, enable_vit, dt);
    let path = stage_cache::stage_path("hy4", shard.world, shard.rank, &fprint);
    let Some((meta, mut rd)) = StageReader::open::<Hy4StageMeta>(&path, &fprint)? else {
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let res: Result<Hy4Weights> = (|| {
        let vmm = VmmArena::new(dev).ok();
        let va = vmm.as_ref();

        let tfq5_lut_fp16 = rd_cu(dev, &mut rd)?;
        let tfq5_lut_e4m3 = rd_cu(dev, &mut rd)?;
        let tfq5_lut_e2m1 = rd_cu(dev, &mut rd)?;
        let embed_tokens = rd_wb(dev, va, &mut rd)?;
        let final_norm = rd_cu(dev, &mut rd)?;
        let hc_head = HyperHeadWeights {
            fn_w: rd_cu(dev, &mut rd)?,
            base: rd_cu(dev, &mut rd)?,
            scale: rd_cu(dev, &mut rd)?,
        };
        let lm_head = rd_lin(dev, va, &mut rd, &meta.lm_head)?;

        let mut layers = Vec::with_capacity(meta.layers.len());
        for lm in &meta.layers {
            let hc_attn = IhcWeights {
                hc_fn: rd_cu(dev, &mut rd)?,
                hc_base: rd_cu(dev, &mut rd)?,
                hc_scale: rd_cu(dev, &mut rd)?,
            };
            let input_norm = rd_cu(dev, &mut rd)?;
            let attn = rd_mla(dev, va, &mut rd, &lm.attn)?;
            let hc_mlp = IhcWeights {
                hc_fn: rd_cu(dev, &mut rd)?,
                hc_base: rd_cu(dev, &mut rd)?,
                hc_scale: rd_cu(dev, &mut rd)?,
            };
            let post_attn_norm = rd_cu(dev, &mut rd)?;
            let engram = match &lm.engram {
                Some(em) => {
                    let ecfg = cfg.engram.as_ref().unwrap();
                    let hash = Hy4EngramLayerHash::build(ecfg, em.layer0, &em.lookup_table)?;
                    let per_head_norms = rd_cu(dev, &mut rd)?;
                    let value_proj = rd_lin(dev, va, &mut rd, &em.value_proj)?;
                    let value_bias = rd_cu(dev, &mut rd)?;
                    let mut key_projs = Vec::with_capacity(em.key_projs.len());
                    let mut key_biases = Vec::with_capacity(em.key_projs.len());
                    for kp in &em.key_projs {
                        key_projs.push(rd_lin(dev, va, &mut rd, kp)?);
                        key_biases.push(rd_cu(dev, &mut rd)?);
                    }
                    Some(EngramLayerDev {
                        layer0: em.layer0,
                        hash,
                        lookup_table: em.lookup_table.clone(),
                        per_head_norms,
                        value_proj,
                        value_bias,
                        key_projs,
                        key_biases,
                        norm_key: rd_cu(dev, &mut rd)?,
                        norm_query: rd_cu(dev, &mut rd)?,
                        pre_gamma: rd_cu(dev, &mut rd)?,
                        per_hc_scales: rd_cu(dev, &mut rd)?,
                    })
                }
                None => None,
            };
            let mlp = match &lm.mlp {
                MlpMeta::Dense(dm) => LayerMlpWeights::Dense(rd_dense(dev, va, &mut rd, dm)?),
                MlpMeta::LatentMoe(mm) => LayerMlpWeights::LatentMoe(LatentMoeWeights {
                    router_gate: rd_lin(dev, va, &mut rd, &mm.router_gate)?,
                    router_bias: rd_cu(dev, &mut rd)?,
                    routed_down: rd_lin(dev, va, &mut rd, &mm.routed_down)?,
                    routed_up: rd_lin(dev, va, &mut rd, &mm.routed_up)?,
                    shared: rd_dense(dev, va, &mut rd, &mm.shared)?,
                    combine_norm: rd_cu(dev, &mut rd)?,
                    i_local: mm.i_local,
                    e0: mm.e0,
                    e1: mm.e1,
                    tier_layer: None,
                    w1_w: rd_wb(dev, va, &mut rd)?,
                    w1_word_offs: rd_cu(dev, &mut rd)?,
                    w1_rx2: rd_cu(dev, &mut rd)?,
                    w1_scales: rd_cu(dev, &mut rd)?,
                    w1_su: rd_cu(dev, &mut rd)?,
                    w1_sv: rd_cu(dev, &mut rd)?,
                    w3_w: rd_wb(dev, va, &mut rd)?,
                    w3_word_offs: rd_cu(dev, &mut rd)?,
                    w3_rx2: rd_cu(dev, &mut rd)?,
                    w3_scales: rd_cu(dev, &mut rd)?,
                    w3_su: rd_cu(dev, &mut rd)?,
                    w3_sv: rd_cu(dev, &mut rd)?,
                    w2_w: rd_wb(dev, va, &mut rd)?,
                    w2_word_offs: rd_cu(dev, &mut rd)?,
                    w2_rx2: rd_cu(dev, &mut rd)?,
                    w2_scales: rd_cu(dev, &mut rd)?,
                    w2_su: rd_cu(dev, &mut rd)?,
                    w2_sv: rd_cu(dev, &mut rd)?,
                }),
            };
            layers.push(LayerWeights { hc_attn, input_norm, attn, hc_mlp, post_attn_norm, engram, mlp });
        }

        let dfly = match &meta.dfly {
            Some(dm) => {
                let enorm = rd_cu(dev, &mut rd)?;
                let hnorm = rd_cu(dev, &mut rd)?;
                let eh_proj = rd_lin(dev, va, &mut rd, &dm.eh_proj)?;
                let gate = rd_cu(dev, &mut rd)?;
                let mut dlayers = Vec::with_capacity(dm.layers.len());
                for l in &dm.layers {
                    dlayers.push(DflyLayerWeights {
                        input_norm: rd_cu(dev, &mut rd)?,
                        attn: rd_mla(dev, va, &mut rd, &l.attn)?,
                        post_attn_norm: rd_cu(dev, &mut rd)?,
                        mlp: rd_dense(dev, va, &mut rd, &l.mlp)?,
                    });
                }
                let final_norm_df = rd_cu(dev, &mut rd)?;
                let hc = match &dm.hc {
                    Some(hm) => Some(DflyHiddenCorrection {
                        hidden_norm: rd_cu(dev, &mut rd)?,
                        embed_norm: rd_cu(dev, &mut rd)?,
                        gate_proj: rd_lin(dev, va, &mut rd, &hm.gate)?,
                        up_proj: rd_lin(dev, va, &mut rd, &hm.up)?,
                        down_proj: rd_lin(dev, va, &mut rd, &hm.down)?,
                    }),
                    None => None,
                };
                let (conf_w, conf_b) = match &dm.conf_w {
                    Some(cw) => (Some(rd_lin(dev, va, &mut rd, cw)?), Some(rd_cu(dev, &mut rd)?)),
                    None => (None, None),
                };
                Some(DflyWeights {
                    enorm,
                    hnorm,
                    eh_proj,
                    gate,
                    layers: dlayers,
                    final_norm: final_norm_df,
                    hidden_correction: hc,
                    conf_w,
                    conf_b,
                })
            }
            None => None,
        };

        let vit = match &meta.vit {
            Some(vm) => {
                let patch_w = rd_cu(dev, &mut rd)?;
                let patch_b = rd_cu(dev, &mut rd)?;
                let pos_embed = rd_cu(dev, &mut rd)?;
                let mut vl = Vec::with_capacity(vm.layers.len());
                for l in &vm.layers {
                    vl.push(VitLayerDev {
                        ln1_w: rd_cu(dev, &mut rd)?,
                        ln1_b: rd_cu(dev, &mut rd)?,
                        q_w: rd_lin(dev, va, &mut rd, &l.q)?,
                        q_b: rd_cu(dev, &mut rd)?,
                        k_w: rd_lin(dev, va, &mut rd, &l.k)?,
                        k_b: rd_cu(dev, &mut rd)?,
                        v_w: rd_lin(dev, va, &mut rd, &l.v)?,
                        v_b: rd_cu(dev, &mut rd)?,
                        o_w: rd_lin(dev, va, &mut rd, &l.o)?,
                        o_b: rd_cu(dev, &mut rd)?,
                        ln2_w: rd_cu(dev, &mut rd)?,
                        ln2_b: rd_cu(dev, &mut rd)?,
                        fc1_w: rd_lin(dev, va, &mut rd, &l.fc1)?,
                        fc1_b: rd_cu(dev, &mut rd)?,
                        fc2_w: rd_lin(dev, va, &mut rd, &l.fc2)?,
                        fc2_b: rd_cu(dev, &mut rd)?,
                    });
                }
                Some(VitWeights {
                    patch_w,
                    patch_b,
                    pos_embed,
                    layers: vl,
                    perceive_norm: rd_cu(dev, &mut rd)?,
                    perceive_proj0_w: rd_cu(dev, &mut rd)?,
                    perceive_proj0_b: rd_cu(dev, &mut rd)?,
                    perceive_proj2_w: rd_lin(dev, va, &mut rd, &vm.proj2)?,
                    perceive_proj2_b: rd_cu(dev, &mut rd)?,
                    image_newline: rd_cu(dev, &mut rd)?,
                })
            }
            None => None,
        };
        rd.finish()?;

        let engram_rt = if cfg.engram.is_some() && shard.rank == 0 {
            let m = crate::hy4::config::EngramRamMode::from_opts();
            let cmib = crate::hy4::config::resolve_engram_cache_mib(shard.world);
            Hy4EngramRuntime::open(model_dir, cfg, m, cmib)?.map(Arc::new)
        } else {
            None
        };

        let mut out = Hy4Weights {
            cfg: cfg.clone(),
            shard: shard.clone(),
            tfq5_lut_fp16,
            tfq5_lut_e4m3,
            tfq5_lut_e2m1,
            tfq5_lut_e2m1_inv_gain: f32::from_bits(meta.inv_gain_bits),
            embed_tokens,
            final_norm,
            hc_head,
            lm_head,
            layers,
            dfly,
            vit,
            engram_rt,
            moe_tier: None,
            total_device_bytes: 0,
        };
        out.total_device_bytes = out.compute_device_bytes();
        Ok(out)
    })();

    match res {
        Ok(w) => {
            crate::boot_report::notice(&format!(
                "hy4 stage_cache HIT rank {} ({}) -> {:.2} GiB in {:.2}s",
                shard.rank,
                path.display(),
                w.total_device_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            ));
            Ok(Some(w))
        }
        Err(e) => {
            crate::boot_report::warn(&format!(
                "hy4 stage_cache fallback to pack load ({}): {e:#}",
                path.display()
            ));
            Ok(None)
        }
    }
}

pub fn try_save(
    dev: &Arc<CudaDevice>,
    model_dir: &Path,
    w: &Hy4Weights,
    enable_dfly: bool,
    enable_vit: bool,
    dt: DenseDtype,
) -> Result<()> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off || w.moe_tier.is_some() {
        return Ok(());
    }
    let fprint = stage_fingerprint(model_dir, &w.cfg, &w.shard, enable_dfly, enable_vit, dt);
    let path = stage_cache::stage_path("hy4", w.shard.world, w.shard.rank, &fprint);
    if mode == StageMode::Auto && path.exists() {
        return Ok(());
    }

    let mut lens = Vec::with_capacity(w.layers.len() * 64 + 128);
    lens.push(cu_bytes(&w.tfq5_lut_fp16));
    lens.push(cu_bytes(&w.tfq5_lut_e4m3));
    lens.push(cu_bytes(&w.tfq5_lut_e2m1));
    lens.push(wb_bytes(&w.embed_tokens));
    lens.push(cu_bytes(&w.final_norm));
    lens.push(cu_bytes(&w.hc_head.fn_w));
    lens.push(cu_bytes(&w.hc_head.base));
    lens.push(cu_bytes(&w.hc_head.scale));
    let lm_head = plan_lin(&w.lm_head, &mut lens);

    let mut layers_meta = Vec::with_capacity(w.layers.len());
    for l in &w.layers {
        lens.push(cu_bytes(&l.hc_attn.hc_fn));
        lens.push(cu_bytes(&l.hc_attn.hc_base));
        lens.push(cu_bytes(&l.hc_attn.hc_scale));
        lens.push(cu_bytes(&l.input_norm));
        let attn = plan_mla(&l.attn, &mut lens);
        lens.push(cu_bytes(&l.hc_mlp.hc_fn));
        lens.push(cu_bytes(&l.hc_mlp.hc_base));
        lens.push(cu_bytes(&l.hc_mlp.hc_scale));
        lens.push(cu_bytes(&l.post_attn_norm));
        let engram = l.engram.as_ref().map(|e| {
            lens.push(cu_bytes(&e.per_head_norms));
            let value_proj = plan_lin(&e.value_proj, &mut lens);
            lens.push(cu_bytes(&e.value_bias));
            let mut key_projs = Vec::with_capacity(e.key_projs.len());
            for (kp, kb) in e.key_projs.iter().zip(e.key_biases.iter()) {
                key_projs.push(plan_lin(kp, &mut lens));
                lens.push(cu_bytes(kb));
            }
            lens.push(cu_bytes(&e.norm_key));
            lens.push(cu_bytes(&e.norm_query));
            lens.push(cu_bytes(&e.pre_gamma));
            lens.push(cu_bytes(&e.per_hc_scales));
            EngramMeta {
                layer0: e.layer0,
                lookup_table: e.lookup_table.clone(),
                value_proj,
                key_projs,
            }
        });
        let mlp = match &l.mlp {
            LayerMlpWeights::Dense(d) => MlpMeta::Dense(plan_dense(d, &mut lens)),
            LayerMlpWeights::LatentMoe(m) => {
                let router_gate = plan_lin(&m.router_gate, &mut lens);
                lens.push(cu_bytes(&m.router_bias));
                let routed_down = plan_lin(&m.routed_down, &mut lens);
                let routed_up = plan_lin(&m.routed_up, &mut lens);
                let shared = plan_dense(&m.shared, &mut lens);
                lens.push(cu_bytes(&m.combine_norm));
                lens.push(wb_bytes(&m.w1_w));
                lens.push(cu_bytes(&m.w1_word_offs));
                lens.push(cu_bytes(&m.w1_rx2));
                lens.push(cu_bytes(&m.w1_scales));
                lens.push(cu_bytes(&m.w1_su));
                lens.push(cu_bytes(&m.w1_sv));
                lens.push(wb_bytes(&m.w3_w));
                lens.push(cu_bytes(&m.w3_word_offs));
                lens.push(cu_bytes(&m.w3_rx2));
                lens.push(cu_bytes(&m.w3_scales));
                lens.push(cu_bytes(&m.w3_su));
                lens.push(cu_bytes(&m.w3_sv));
                lens.push(wb_bytes(&m.w2_w));
                lens.push(cu_bytes(&m.w2_word_offs));
                lens.push(cu_bytes(&m.w2_rx2));
                lens.push(cu_bytes(&m.w2_scales));
                lens.push(cu_bytes(&m.w2_su));
                lens.push(cu_bytes(&m.w2_sv));
                MlpMeta::LatentMoe(LatentMoeMeta {
                    router_gate,
                    routed_down,
                    routed_up,
                    shared,
                    i_local: m.i_local,
                    e0: m.e0,
                    e1: m.e1,
                })
            }
        };
        layers_meta.push(LayerMeta { attn, engram, mlp });
    }

    let dfly_meta = w.dfly.as_ref().map(|d| {
        lens.push(cu_bytes(&d.enorm));
        lens.push(cu_bytes(&d.hnorm));
        let eh_proj = plan_lin(&d.eh_proj, &mut lens);
        lens.push(cu_bytes(&d.gate));
        let mut dl_meta = Vec::with_capacity(d.layers.len());
        for dl in &d.layers {
            lens.push(cu_bytes(&dl.input_norm));
            let attn = plan_mla(&dl.attn, &mut lens);
            lens.push(cu_bytes(&dl.post_attn_norm));
            let mlp = plan_dense(&dl.mlp, &mut lens);
            dl_meta.push(DflyLayerMeta { attn, mlp });
        }
        lens.push(cu_bytes(&d.final_norm));
        let hc = d.hidden_correction.as_ref().map(|h| {
            lens.push(cu_bytes(&h.hidden_norm));
            lens.push(cu_bytes(&h.embed_norm));
            DflyHcMeta {
                gate: plan_lin(&h.gate_proj, &mut lens),
                up: plan_lin(&h.up_proj, &mut lens),
                down: plan_lin(&h.down_proj, &mut lens),
            }
        });
        let conf_w = if let (Some(cw), Some(cb)) = (&d.conf_w, &d.conf_b) {
            let cm = plan_lin(cw, &mut lens);
            lens.push(cu_bytes(cb));
            Some(cm)
        } else {
            None
        };
        DflyMeta { eh_proj, layers: dl_meta, hc, conf_w }
    });

    let vit_meta = w.vit.as_ref().map(|v| {
        lens.push(cu_bytes(&v.patch_w));
        lens.push(cu_bytes(&v.patch_b));
        lens.push(cu_bytes(&v.pos_embed));
        let mut vl_meta = Vec::with_capacity(v.layers.len());
        for ly in &v.layers {
            lens.push(cu_bytes(&ly.ln1_w));
            lens.push(cu_bytes(&ly.ln1_b));
            let q = plan_lin(&ly.q_w, &mut lens);
            lens.push(cu_bytes(&ly.q_b));
            let k = plan_lin(&ly.k_w, &mut lens);
            lens.push(cu_bytes(&ly.k_b));
            let v_p = plan_lin(&ly.v_w, &mut lens);
            lens.push(cu_bytes(&ly.v_b));
            let o = plan_lin(&ly.o_w, &mut lens);
            lens.push(cu_bytes(&ly.o_b));
            lens.push(cu_bytes(&ly.ln2_w));
            lens.push(cu_bytes(&ly.ln2_b));
            let fc1 = plan_lin(&ly.fc1_w, &mut lens);
            lens.push(cu_bytes(&ly.fc1_b));
            let fc2 = plan_lin(&ly.fc2_w, &mut lens);
            lens.push(cu_bytes(&ly.fc2_b));
            vl_meta.push(VitLayerMeta { q, k, v: v_p, o, fc1, fc2 });
        }
        lens.push(cu_bytes(&v.perceive_norm));
        lens.push(cu_bytes(&v.perceive_proj0_w));
        lens.push(cu_bytes(&v.perceive_proj0_b));
        let proj2 = plan_lin(&v.perceive_proj2_w, &mut lens);
        lens.push(cu_bytes(&v.perceive_proj2_b));
        lens.push(cu_bytes(&v.image_newline));
        VitMeta { layers: vl_meta, proj2 }
    });

    let meta = Hy4StageMeta {
        inv_gain_bits: w.tfq5_lut_e2m1_inv_gain.to_bits(),
        lm_head,
        layers: layers_meta,
        dfly: dfly_meta,
        vit: vit_meta,
    };

    let Some(mut wr) = StageWriter::create(&path, &fprint, &meta, lens, true)? else {
        return Ok(());
    };
    wr_cu(dev, &mut wr, &w.tfq5_lut_fp16)?;
    wr_cu(dev, &mut wr, &w.tfq5_lut_e4m3)?;
    wr_cu(dev, &mut wr, &w.tfq5_lut_e2m1)?;
    wr_wb(dev, &mut wr, &w.embed_tokens)?;
    wr_cu(dev, &mut wr, &w.final_norm)?;
    wr_cu(dev, &mut wr, &w.hc_head.fn_w)?;
    wr_cu(dev, &mut wr, &w.hc_head.base)?;
    wr_cu(dev, &mut wr, &w.hc_head.scale)?;
    wr_lin(dev, &mut wr, &w.lm_head)?;
    for l in &w.layers {
        wr_cu(dev, &mut wr, &l.hc_attn.hc_fn)?;
        wr_cu(dev, &mut wr, &l.hc_attn.hc_base)?;
        wr_cu(dev, &mut wr, &l.hc_attn.hc_scale)?;
        wr_cu(dev, &mut wr, &l.input_norm)?;
        wr_mla(dev, &mut wr, &l.attn)?;
        wr_cu(dev, &mut wr, &l.hc_mlp.hc_fn)?;
        wr_cu(dev, &mut wr, &l.hc_mlp.hc_base)?;
        wr_cu(dev, &mut wr, &l.hc_mlp.hc_scale)?;
        wr_cu(dev, &mut wr, &l.post_attn_norm)?;
        if let Some(ref e) = l.engram {
            wr_cu(dev, &mut wr, &e.per_head_norms)?;
            wr_lin(dev, &mut wr, &e.value_proj)?;
            wr_cu(dev, &mut wr, &e.value_bias)?;
            for (kp, kb) in e.key_projs.iter().zip(e.key_biases.iter()) {
                wr_lin(dev, &mut wr, kp)?;
                wr_cu(dev, &mut wr, kb)?;
            }
            wr_cu(dev, &mut wr, &e.norm_key)?;
            wr_cu(dev, &mut wr, &e.norm_query)?;
            wr_cu(dev, &mut wr, &e.pre_gamma)?;
            wr_cu(dev, &mut wr, &e.per_hc_scales)?;
        }
        match &l.mlp {
            LayerMlpWeights::Dense(d) => wr_dense(dev, &mut wr, d)?,
            LayerMlpWeights::LatentMoe(m) => {
                wr_lin(dev, &mut wr, &m.router_gate)?;
                wr_cu(dev, &mut wr, &m.router_bias)?;
                wr_lin(dev, &mut wr, &m.routed_down)?;
                wr_lin(dev, &mut wr, &m.routed_up)?;
                wr_dense(dev, &mut wr, &m.shared)?;
                wr_cu(dev, &mut wr, &m.combine_norm)?;
                wr_wb(dev, &mut wr, &m.w1_w)?;
                wr_cu(dev, &mut wr, &m.w1_word_offs)?;
                wr_cu(dev, &mut wr, &m.w1_rx2)?;
                wr_cu(dev, &mut wr, &m.w1_scales)?;
                wr_cu(dev, &mut wr, &m.w1_su)?;
                wr_cu(dev, &mut wr, &m.w1_sv)?;
                wr_wb(dev, &mut wr, &m.w3_w)?;
                wr_cu(dev, &mut wr, &m.w3_word_offs)?;
                wr_cu(dev, &mut wr, &m.w3_rx2)?;
                wr_cu(dev, &mut wr, &m.w3_scales)?;
                wr_cu(dev, &mut wr, &m.w3_su)?;
                wr_cu(dev, &mut wr, &m.w3_sv)?;
                wr_wb(dev, &mut wr, &m.w2_w)?;
                wr_cu(dev, &mut wr, &m.w2_word_offs)?;
                wr_cu(dev, &mut wr, &m.w2_rx2)?;
                wr_cu(dev, &mut wr, &m.w2_scales)?;
                wr_cu(dev, &mut wr, &m.w2_su)?;
                wr_cu(dev, &mut wr, &m.w2_sv)?;
            }
        }
    }
    if let Some(ref d) = w.dfly {
        wr_cu(dev, &mut wr, &d.enorm)?;
        wr_cu(dev, &mut wr, &d.hnorm)?;
        wr_lin(dev, &mut wr, &d.eh_proj)?;
        wr_cu(dev, &mut wr, &d.gate)?;
        for dl in &d.layers {
            wr_cu(dev, &mut wr, &dl.input_norm)?;
            wr_mla(dev, &mut wr, &dl.attn)?;
            wr_cu(dev, &mut wr, &dl.post_attn_norm)?;
            wr_dense(dev, &mut wr, &dl.mlp)?;
        }
        wr_cu(dev, &mut wr, &d.final_norm)?;
        if let Some(ref h) = d.hidden_correction {
            wr_cu(dev, &mut wr, &h.hidden_norm)?;
            wr_cu(dev, &mut wr, &h.embed_norm)?;
            wr_lin(dev, &mut wr, &h.gate_proj)?;
            wr_lin(dev, &mut wr, &h.up_proj)?;
            wr_lin(dev, &mut wr, &h.down_proj)?;
        }
        if let (Some(cw), Some(cb)) = (&d.conf_w, &d.conf_b) {
            wr_lin(dev, &mut wr, cw)?;
            wr_cu(dev, &mut wr, cb)?;
        }
    }
    if let Some(ref v) = w.vit {
        wr_cu(dev, &mut wr, &v.patch_w)?;
        wr_cu(dev, &mut wr, &v.patch_b)?;
        wr_cu(dev, &mut wr, &v.pos_embed)?;
        for ly in &v.layers {
            wr_cu(dev, &mut wr, &ly.ln1_w)?; wr_cu(dev, &mut wr, &ly.ln1_b)?;
            wr_lin(dev, &mut wr, &ly.q_w)?; wr_cu(dev, &mut wr, &ly.q_b)?;
            wr_lin(dev, &mut wr, &ly.k_w)?; wr_cu(dev, &mut wr, &ly.k_b)?;
            wr_lin(dev, &mut wr, &ly.v_w)?; wr_cu(dev, &mut wr, &ly.v_b)?;
            wr_lin(dev, &mut wr, &ly.o_w)?; wr_cu(dev, &mut wr, &ly.o_b)?;
            wr_cu(dev, &mut wr, &ly.ln2_w)?; wr_cu(dev, &mut wr, &ly.ln2_b)?;
            wr_lin(dev, &mut wr, &ly.fc1_w)?; wr_cu(dev, &mut wr, &ly.fc1_b)?;
            wr_lin(dev, &mut wr, &ly.fc2_w)?; wr_cu(dev, &mut wr, &ly.fc2_b)?;
        }
        wr_cu(dev, &mut wr, &v.perceive_norm)?;
        wr_cu(dev, &mut wr, &v.perceive_proj0_w)?;
        wr_cu(dev, &mut wr, &v.perceive_proj0_b)?;
        wr_lin(dev, &mut wr, &v.perceive_proj2_w)?;
        wr_cu(dev, &mut wr, &v.perceive_proj2_b)?;
        wr_cu(dev, &mut wr, &v.image_newline)?;
    }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "hy4 stage_cache SAVED rank {} ({}) -> {:.2} GiB",
        w.shard.rank,
        path.display(),
        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    ));
    Ok(())
}

#[inline]
fn cu_bytes<T>(s: &CudaSlice<T>) -> usize {
    s.len() * std::mem::size_of::<T>()
}

#[inline]
fn wb_bytes<T>(w: &WeightBuf<T>) -> usize {
    w.len() * std::mem::size_of::<T>()
}

fn plan_lin(w: &Hy4LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match w {
        Hy4LinearWeight::Nvfp4 { w, s, gs, k_in, n_out } => {
            lens.push(wb_bytes(w));
            lens.push(cu_bytes(s));
            LinMeta { kind: 0, k_in: *k_in, n_out: *n_out, gs_bits: gs.to_bits(), eb: 0, ntiles: 0 }
        }
        Hy4LinearWeight::Fp8B32 { w8, sc, ntiles, k_in, n_out } => {
            lens.push(wb_bytes(w8));
            lens.push(cu_bytes(sc));
            LinMeta { kind: 1, k_in: *k_in, n_out: *n_out, gs_bits: 0, eb: 0, ntiles: *ntiles }
        }
        Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
            lens.push(wb_bytes(w12));
            lens.push(cu_bytes(esc_off));
            lens.push(cu_bytes(esc_kv));
            LinMeta { kind: 2, k_in: *k_in, n_out: *n_out, gs_bits: 0, eb: *eb, ntiles: 0 }
        }
        Hy4LinearWeight::Bf16 { w, k_in, n_out } => {
            lens.push(cu_bytes(w));
            LinMeta { kind: 3, k_in: *k_in, n_out: *n_out, gs_bits: 0, eb: 0, ntiles: 0 }
        }
    }
}

fn plan_mla(m: &MlaWeights, lens: &mut Vec<usize>) -> MlaMeta {
    let q_a_proj = plan_lin(&m.q_a_proj, lens);
    lens.push(cu_bytes(&m.q_a_norm));
    let q_b_proj = plan_lin(&m.q_b_proj, lens);
    let kv_a_proj = plan_lin(&m.kv_a_proj, lens);
    lens.push(cu_bytes(&m.kv_a_norm));
    lens.push(cu_bytes(&m.w_uk));
    lens.push(cu_bytes(&m.w_uv));
    let linear_gate = plan_lin(&m.linear_gate, lens);
    let o_proj = plan_lin(&m.o_proj, lens);
    lens.push(cu_bytes(&m.sinks));
    lens.push(cu_bytes(&m.post_proj_norm));
    let indexer = m.indexer.as_ref().map(|i| {
        let token_key_proj = plan_lin(&i.token_key_proj, lens);
        lens.push(cu_bytes(&i.token_key_norm));
        lens.push(cu_bytes(&i.key_value_proj_f32));
        lens.push(cu_bytes(&i.key_gate_proj_f32));
        lens.push(cu_bytes(&i.intra_group_ape_f32));
        lens.push(cu_bytes(&i.key_norm_f32));
        let query_proj = plan_lin(&i.query_proj, lens);
        let head_weight_proj = plan_lin(&i.head_weight_proj, lens);
        IdxMeta { token_key_proj, query_proj, head_weight_proj }
    });
    MlaMeta {
        nh_local: m.nh_local,
        is_sparse: m.is_sparse,
        window: m.window,
        rope_theta_bits: m.rope_theta.to_bits(),
        q_a_proj,
        q_b_proj,
        kv_a_proj,
        linear_gate,
        o_proj,
        indexer,
    }
}

fn plan_dense(d: &DenseMlpWeights, lens: &mut Vec<usize>) -> DenseMeta {
    let gate = plan_lin(&d.gate_proj, lens);
    let up = plan_lin(&d.up_proj, lens);
    let down = plan_lin(&d.down_proj, lens);
    if let Some(ref p) = d.post_norm {
        lens.push(cu_bytes(p));
    }
    DenseMeta { gate, up, down, has_post_norm: d.post_norm.is_some() }
}

fn wr_cu<T: DeviceRepr>(dev: &Arc<CudaDevice>, wr: &mut StageWriter, s: &CudaSlice<T>) -> Result<()> {
    wr.write_slice(dev, s)
}

fn wr_wb<T: bytemuck::Pod + DeviceRepr + ValidAsZeroBits + Default + Clone>(
    dev: &Arc<CudaDevice>,
    wr: &mut StageWriter,
    wb: &WeightBuf<T>,
) -> Result<()> {
    wb.write_stage(wr, dev)
}

fn rd_cu<T: DeviceRepr + ValidAsZeroBits>(dev: &Arc<CudaDevice>, rd: &mut StageReader) -> Result<CudaSlice<T>> {
    rd.next_slice::<T>(dev)
}

fn rd_wb<T: bytemuck::Pod + DeviceRepr + ValidAsZeroBits + Default + Clone>(
    dev: &Arc<CudaDevice>,
    va: Option<&Arc<VmmArena>>,
    rd: &mut StageReader,
) -> Result<WeightBuf<T>> {
    WeightBuf::<T>::from_stage(rd, dev, va)
}

fn wr_lin(dev: &Arc<CudaDevice>, wr: &mut StageWriter, w: &Hy4LinearWeight) -> Result<()> {
    match w {
        Hy4LinearWeight::Nvfp4 { w, s, .. } => { wr_wb(dev, wr, w)?; wr_cu(dev, wr, s) }
        Hy4LinearWeight::Fp8B32 { w8, sc, .. } => { wr_wb(dev, wr, w8)?; wr_cu(dev, wr, sc) }
        Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, .. } => { wr_wb(dev, wr, w12)?; wr_cu(dev, wr, esc_off)?; wr_cu(dev, wr, esc_kv) }
        Hy4LinearWeight::Bf16 { w, .. } => wr_cu(dev, wr, w),
    }
}

fn rd_lin(dev: &Arc<CudaDevice>, va: Option<&Arc<VmmArena>>, rd: &mut StageReader, m: &LinMeta) -> Result<Hy4LinearWeight> {
    Ok(match m.kind {
        0 => Hy4LinearWeight::Nvfp4 { w: rd_wb(dev, va, rd)?, s: rd_cu(dev, rd)?, gs: f32::from_bits(m.gs_bits), k_in: m.k_in, n_out: m.n_out },
        1 => Hy4LinearWeight::Fp8B32 { w8: rd_wb(dev, va, rd)?, sc: rd_cu(dev, rd)?, ntiles: m.ntiles, k_in: m.k_in, n_out: m.n_out },
        2 => Hy4LinearWeight::Bf12 { w12: rd_wb(dev, va, rd)?, esc_off: rd_cu(dev, rd)?, esc_kv: rd_cu(dev, rd)?, eb: m.eb, k_in: m.k_in, n_out: m.n_out },
        3 => Hy4LinearWeight::Bf16 { w: rd_cu(dev, rd)?, k_in: m.k_in, n_out: m.n_out },
        k => bail!("hy4 stage: unknown LinMeta kind {k}"),
    })
}

fn wr_mla(dev: &Arc<CudaDevice>, wr: &mut StageWriter, m: &MlaWeights) -> Result<()> {
    wr_lin(dev, wr, &m.q_a_proj)?; wr_cu(dev, wr, &m.q_a_norm)?; wr_lin(dev, wr, &m.q_b_proj)?;
    wr_lin(dev, wr, &m.kv_a_proj)?; wr_cu(dev, wr, &m.kv_a_norm)?; wr_cu(dev, wr, &m.w_uk)?;
    wr_cu(dev, wr, &m.w_uv)?; wr_lin(dev, wr, &m.linear_gate)?; wr_lin(dev, wr, &m.o_proj)?;
    wr_cu(dev, wr, &m.sinks)?; wr_cu(dev, wr, &m.post_proj_norm)?;
    if let Some(ref i) = m.indexer {
        wr_lin(dev, wr, &i.token_key_proj)?; wr_cu(dev, wr, &i.token_key_norm)?;
        wr_cu(dev, wr, &i.key_value_proj_f32)?; wr_cu(dev, wr, &i.key_gate_proj_f32)?;
        wr_cu(dev, wr, &i.intra_group_ape_f32)?; wr_cu(dev, wr, &i.key_norm_f32)?;
        wr_lin(dev, wr, &i.query_proj)?; wr_lin(dev, wr, &i.head_weight_proj)?;
    }
    Ok(())
}

fn rd_mla(dev: &Arc<CudaDevice>, va: Option<&Arc<VmmArena>>, rd: &mut StageReader, m: &MlaMeta) -> Result<MlaWeights> {
    let q_a_proj = rd_lin(dev, va, rd, &m.q_a_proj)?;
    let q_a_norm = rd_cu(dev, rd)?;
    let q_b_proj = rd_lin(dev, va, rd, &m.q_b_proj)?;
    let kv_a_proj = rd_lin(dev, va, rd, &m.kv_a_proj)?;
    let kv_a_norm = rd_cu(dev, rd)?;
    let w_uk = rd_cu(dev, rd)?;
    let w_uv = rd_cu(dev, rd)?;
    let linear_gate = rd_lin(dev, va, rd, &m.linear_gate)?;
    let o_proj = rd_lin(dev, va, rd, &m.o_proj)?;
    let sinks = rd_cu(dev, rd)?;
    let post_proj_norm = rd_cu(dev, rd)?;
    let indexer = match &m.indexer {
        Some(im) => Some(IndexerWeights {
            token_key_proj: rd_lin(dev, va, rd, &im.token_key_proj)?,
            token_key_norm: rd_cu(dev, rd)?,
            key_value_proj_f32: rd_cu(dev, rd)?,
            key_gate_proj_f32: rd_cu(dev, rd)?,
            intra_group_ape_f32: rd_cu(dev, rd)?,
            key_norm_f32: rd_cu(dev, rd)?,
            query_proj: rd_lin(dev, va, rd, &im.query_proj)?,
            head_weight_proj: rd_lin(dev, va, rd, &im.head_weight_proj)?,
        }),
        None => None,
    };
    Ok(MlaWeights {
        nh_local: m.nh_local,
        is_sparse: m.is_sparse,
        window: m.window,
        rope_theta: f32::from_bits(m.rope_theta_bits),
        q_a_proj, q_a_norm, q_b_proj, kv_a_proj, kv_a_norm, w_uk, w_uv, linear_gate, o_proj, sinks, post_proj_norm, indexer,
    })
}

fn wr_dense(dev: &Arc<CudaDevice>, wr: &mut StageWriter, d: &DenseMlpWeights) -> Result<()> {
    wr_lin(dev, wr, &d.gate_proj)?; wr_lin(dev, wr, &d.up_proj)?; wr_lin(dev, wr, &d.down_proj)?;
    if let Some(ref p) = d.post_norm { wr_cu(dev, wr, p)?; }
    Ok(())
}

fn rd_dense(dev: &Arc<CudaDevice>, va: Option<&Arc<VmmArena>>, rd: &mut StageReader, m: &DenseMeta) -> Result<DenseMlpWeights> {
    Ok(DenseMlpWeights {
        gate_proj: rd_lin(dev, va, rd, &m.gate)?,
        up_proj: rd_lin(dev, va, rd, &m.up)?,
        down_proj: rd_lin(dev, va, rd, &m.down)?,
        post_norm: if m.has_post_norm { Some(rd_cu(dev, rd)?) } else { None },
    })
}
