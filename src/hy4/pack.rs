//! `hy4::pack` — Safetensors census + `ShardReader` (`io_uring` + `DONTNEED` + `pod_cow`),
//! per-tensor `CHALICE-NVFP4` vs `BF16` linear storage inspection, `PWV5` v5 + `TFP5` v5
//! expert layer loader (`moe_L{01..41}.tffp5`), and deterministic synthetic test checkpoint writer.

use crate::ergo::tfq5::{Tfp5Header, Tfp5TensorMeta, Tfq5Tables};
use crate::hy4::config::Hy4Config;
use crate::kimi31::tfq5::{load_tables, tfq5_layer_path, KimiTfp5Reader};
use crate::tfq5::parallel::ParallelTfq5Reader;
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// UMA-bounded prefetch window matching `glm53` (prevents page-cache OOM during 50-75 GiB loads).
pub const HY4_PREFETCH_WINDOW_UMA: usize = 512 << 20;

#[derive(Clone, Debug)]
pub struct Hy4TensorMeta {
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub data_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hy4LinearStorage {
    Bf16 { out_features: usize, in_features: usize },
    Nvfp4 { out_features: usize, in_features: usize },
}

pub struct Hy4Pack {
    pub dir: PathBuf,
    pub cfg: Hy4Config,
    pub tensors: HashMap<String, Hy4TensorMeta>,
    pub shard_files: Vec<String>,
    pub reader: crate::io::ShardReader,
}

impl Hy4Pack {
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = Hy4Config::from_dir(dir)?;
        let shard_files = collect_main_shards(dir)?;
        let mut tensors = HashMap::new();
        for sf in &shard_files {
            read_safetensors_header(dir, sf, &mut tensors)?;
        }
        let reader = crate::io::ShardReader::with_window(&dir.to_string_lossy(), HY4_PREFETCH_WINDOW_UMA as u64);
        Ok(Self {
            dir: dir.to_path_buf(),
            cfg,
            tensors,
            shard_files,
            reader,
        })
    }

    pub fn evict_cache(&self) {
        self.reader.evict_all();
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&Hy4TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("hy4 pack missing tensor '{name}'"))
    }

    /// Detect per-projection storage (`CHALICE-NVFP4` triplet vs native `BF16` matrix), allowing QDA
    /// per-layer/per-matrix fallback in Speed packs! Note: 1x1 conv projections (e.g.
    /// `vit.perceive.proj.2.weight` with shape `[out, in, 1, 1]`) share identical row-major layout
    /// with `[out, in]` linear matrices.
    pub fn linear_storage(&self, prefix: &str) -> Result<Hy4LinearStorage> {
        let wt = format!("{prefix}.weight");
        let ti = self.info(&wt)?;
        let (out_features, in_features) = match ti.shape.as_slice() {
            [o, i] => (*o, *i),
            [o, i, 1, 1] => (*o, *i),
            _ => bail!("{wt}: expected 2D [out, in] or 1x1 conv [out, in, 1, 1], got {:?}", ti.shape),
        };
        let ws = format!("{prefix}.weight_scale");
        let ws2 = format!("{prefix}.weight_scale_2");
        if ti.dtype == "U8" && self.has(&ws) && self.has(&ws2) {
            Ok(Hy4LinearStorage::Nvfp4 {
                out_features,
                in_features: in_features * 2,
            })
        } else {
            Ok(Hy4LinearStorage::Bf16 {
                out_features,
                in_features,
            })
        }
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        self.reader
            .read_bytes_at(&ti.shard, ti.data_offset, ti.data_len as usize, name)
    }

    pub fn read_raw_range(&self, name: &str, rel_off: u64, len: usize) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        ensure!(
            rel_off + (len as u64) <= ti.data_len,
            "hy4 read_raw_range {name}: {rel_off}+{len} > {}",
            ti.data_len
        );
        self.reader
            .read_bytes_at(&ti.shard, ti.data_offset + rel_off, len, name)
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let raw = self.read_raw(name)?;
        ensure!(raw.len() % 2 == 0, "{name}: odd byte length {}", raw.len());
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Read tensor (BF16 or F32 or F16) into exact `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.info(name)?;
        let raw = self.read_raw(name)?;
        match ti.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            other => bail!("{name}: cannot read dtype '{other}' as f32"),
        }
    }

    /// Read tensor (BF16 or F32) normalized into `Vec<u16>` BF16 bits.
    pub fn read_as_bf16_u16(&self, name: &str) -> Result<Vec<u16>> {
        let ti = self.info(name)?;
        let raw = self.read_raw(name)?;
        match ti.dtype.as_str() {
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_f32(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).to_bits())
                .collect()),
            other => bail!("{name}: cannot convert dtype '{other}' to bf16"),
        }
    }

    pub fn read_i32(&self, name: &str) -> Result<Vec<i32>> {
        let ti = self.info(name)?;
        ensure!(ti.dtype == "I32" || ti.dtype == "INT32", "{name}: expected I32, got {}", ti.dtype);
        let raw = self.read_raw(name)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn read_tfq5_tables(&self) -> Result<Tfq5Tables> {
        load_tables(&self.dir)
    }

    pub fn open_tfq5_layer(&self, layer: usize) -> Result<KimiTfp5Reader> {
        let p = tfq5_layer_path(&self.dir, layer);
        KimiTfp5Reader::open(&p)
    }

    pub fn open_parallel_tfq5_layer(&self, layer: usize, workers: usize) -> Result<ParallelTfq5Reader> {
        let p = tfq5_layer_path(&self.dir, layer);
        ParallelTfq5Reader::open_with_workers(&p, workers)
    }
}

fn collect_main_shards(dir: &Path) -> Result<Vec<String>> {
    let idx_path = dir.join("model.safetensors.index.json");
    let mut set = BTreeSet::new();
    if idx_path.exists() {
        let raw = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let v: Value = serde_json::from_str(&raw)?;
        if let Some(wm) = v.get("weight_map").and_then(Value::as_object) {
            for val in wm.values() {
                if let Some(s) = val.as_str() {
                    if !s.contains("engram_source") {
                        set.insert(s.to_string());
                    }
                }
            }
        }
    } else {
        for ent in std::fs::read_dir(dir)? {
            let e = ent?;
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".safetensors") {
                set.insert(name);
            }
        }
    }
    ensure!(!set.is_empty(), "hy4: no main safetensors shards in {}", dir.display());
    Ok(set.into_iter().collect())
}

fn read_safetensors_header(
    dir: &Path,
    shard: &str,
    out: &mut HashMap<String, Hy4TensorMeta>,
) -> Result<()> {
    let path = dir.join(shard);
    let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)?;
    let hlen = u64::from_le_bytes(lb) as usize;
    let mut hdr = vec![0u8; hlen];
    f.seek(SeekFrom::Start(8))?;
    f.read_exact(&mut hdr)?;
    let data_base = 8u64 + hlen as u64;
    let val: Value = serde_json::from_slice(&hdr)?;
    let obj = val.as_object().context("safetensors header object")?;
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v.get("dtype").and_then(Value::as_str).context("tensor dtype")?.to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .context("tensor shape")?
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as usize))
            .collect();
        let offs = v.get("data_offsets").and_then(Value::as_array).context("data_offsets")?;
        let s0 = offs[0].as_u64().unwrap_or(0);
        let s1 = offs[1].as_u64().unwrap_or(0);
        out.insert(
            k.clone(),
            Hy4TensorMeta {
                shard: shard.to_string(),
                dtype,
                shape,
                data_offset: data_base + s0,
                data_len: s1 - s0,
            },
        );
    }
    Ok(())
}

/// Deterministic tiny synthetic Hy4-flash + TFP5 + external Engram + DFly2 + ViT pack writer
/// for fast pure-Rust CPU oracle & SM121a GPU kernel parity verification (`tests::*` & `--hy4-gen-synth`).
pub fn write_synthetic_hy4_pack(out_dir: &Path, with_dfly: bool, with_chalice_nvfp4: bool) -> Result<Hy4Config> {
    std::fs::create_dir_all(out_dir)?;
    let eng_dir = out_dir.join("engram_source");
    std::fs::create_dir_all(&eng_dir)?;

    let h = 256usize; // 256 = 2 * 128 for clean TFQ5 blocks and ViT/MLA shapes
    let num_layers = 4usize; // L0 dense MLP, L1 (sparse+engram+moe), L2 (swa+moe), L3 (sparse+moe)
    let first_k_dense = 1usize;
    let vocab = 1024usize;
    let dense_inter = 512usize;
    let moe_hidden = 128usize; // routed_expert_hidden_size
    let moe_inter = 128usize;
    let n_experts = 8usize;
    let top_k = 2usize;
    let sparse_heads = 8usize;
    let swa_heads = 16usize;
    let q_lora = 128usize;
    let kv_lora = 512usize;
    let qk_nope = 192usize;
    let qk_rope = 64usize;
    let v_hd = 256usize;
    let idx_heads = 4usize;
    let idx_hd = 128usize;
    let eng_hd = 32usize;
    let eng_heads_per_ng = 4usize; // orders 2..3 => 8 heads total * 32 = 256

    // Build PWV5 tables
    let (_pw, pw_bytes) = Tfq5Tables::synthetic();
    std::fs::write(out_dir.join("pw_v5_tables.bin"), &pw_bytes)?;

    struct SynthRng(u64);
    impl SynthRng {
        fn next(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((self.0 >> 40) as f32) * (1.0 / 16777216.0) * 2.0 - 1.0;
            u * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next(scale)).collect()
        }
    }
    struct SynthSt(Vec<(String, &'static str, Vec<usize>, Vec<u8>)>);
    impl SynthSt {
        fn bf16(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            self.0.push((name, "BF16", shape, bytes));
        }
        fn f32(&mut self, name: String, shape: Vec<usize>, vals: Vec<f32>) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.0.push((name, "F32", shape, bytes));
        }
        fn i32(&mut self, name: String, shape: Vec<usize>, vals: Vec<i32>) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.0.push((name, "I32", shape, bytes));
        }
        fn proj(&mut self, pname: &str, m: usize, k: usize, as_nv4: bool, wvals: Vec<f32>) {
            if as_nv4 {
                let bvals: Vec<bf16> = wvals.iter().map(|&v| bf16::from_f32(v)).collect();
                let nv = crate::quant::quantize_nvfp4(&bvals, m, k);
                let s2 = if nv.global_scale > 0.0 { 1.0f32 / nv.global_scale } else { 1.0f32 };
                self.0.push((format!("{pname}.weight"), "U8", vec![m, k / 2], nv.qweight));
                self.0.push((format!("{pname}.weight_scale"), "F8_E4M3", vec![m, k / 16], nv.scales));
                self.0.push((format!("{pname}.weight_scale_2"), "F32", vec![], s2.to_le_bytes().to_vec()));
            } else {
                self.bf16(format!("{pname}.weight"), vec![m, k], wvals);
            }
        }
    }

    let mut rng = SynthRng(0x517cc1b7_27220a95u64);
    let mut st = SynthSt(Vec::new());

    // Spine
    st.bf16("model.embed_tokens.weight".into(), vec![vocab, h], rng.vec(vocab * h, 0.05));
    st.bf16("lm_head.weight".into(), vec![vocab, h], rng.vec(vocab * h, 0.05));
    st.bf16("model.norm.weight".into(), vec![h], vec![1.0; h]);
    st.f32("model.hc_head.hc_head_fn".into(), vec![4, 4 * h], rng.vec(4 * 4 * h, 0.02));
    st.f32("model.hc_head.hc_head_base".into(), vec![4], vec![-1.0986; 4]);
    st.f32("model.hc_head.hc_head_scale".into(), vec![1], vec![0.01]);

    // Engram layer 1 (`layer_id_1based = 2`)
    let eng_primes: Vec<usize> = vec![101, 103, 107, 109, 113, 127, 131, 137];
    let eng_rows: usize = eng_primes.iter().sum();
    let eng_raw = rng.vec(eng_rows * eng_hd, 0.1);
    let mut eng_bytes = Vec::with_capacity(eng_raw.len() * 2);
    for v in &eng_raw {
        eng_bytes.extend_from_slice(&bf16::from_f32(*v).to_bits().to_le_bytes());
    }
    write_single_st(
        &eng_dir.join("model-00004-of-00148.safetensors"),
        &[(
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight".to_string(),
            "BF16",
            vec![eng_rows, eng_hd],
            eng_bytes,
        )],
    )?;

    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        let is_sparse = l < 2 || l == 3;
        let nh = if is_sparse { sparse_heads } else { swa_heads };
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            st.f32(format!("{lp}.{hc}.hc_pre.hc_fn"), vec![8, 4 * h], rng.vec(8 * 4 * h, 0.02));
            st.f32(format!("{lp}.{hc}.hc_pre.hc_base"), vec![8], vec![-0.5; 8]);
            st.f32(format!("{lp}.{hc}.hc_pre.hc_scale"), vec![2], vec![0.01, 0.01]);
        }
        st.bf16(format!("{lp}.input_layernorm.weight"), vec![h], vec![1.0; h]);
        st.bf16(format!("{lp}.post_attention_layernorm.weight"), vec![h], vec![1.0; h]);

        st.bf16(format!("{lp}.self_attn.q_a_proj.weight"), vec![q_lora, h], rng.vec(q_lora * h, 0.03));
        st.bf16(format!("{lp}.self_attn.q_a_layernorm.weight"), vec![q_lora], vec![1.0; q_lora]);
        st.bf16(format!("{lp}.self_attn.q_b_proj.weight"), vec![nh * 256, q_lora], rng.vec(nh * 256 * q_lora, 0.02));
        st.bf16(format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"), vec![576, h], rng.vec(576 * h, 0.03));
        st.bf16(format!("{lp}.self_attn.kv_a_layernorm.weight"), vec![kv_lora], vec![1.0; kv_lora]);
        st.bf16(format!("{lp}.self_attn.kv_b_proj.weight"), vec![nh * (qk_nope + v_hd), kv_lora], rng.vec(nh * (qk_nope + v_hd) * kv_lora, 0.02));
        st.bf16(format!("{lp}.self_attn.linear_gate.weight"), vec![nh * v_hd, h], rng.vec(nh * v_hd * h, 0.02));
        st.bf16(format!("{lp}.self_attn.o_proj.weight"), vec![h, nh * v_hd], rng.vec(h * nh * v_hd, 0.02));
        st.f32(format!("{lp}.self_attn.learnable_sink_param"), vec![nh], vec![-1.0; nh]);
        st.bf16(format!("{lp}.self_attn.post_proj_norm.weight"), vec![h], vec![1.0; h]);

        if is_sparse {
            st.bf16(format!("{lp}.self_attn.compressed_indexer.head_weight_projection.weight"), vec![idx_heads, h], rng.vec(idx_heads * h, 0.04));
            st.bf16(format!("{lp}.self_attn.compressed_indexer.query_projection.weight"), vec![idx_heads * idx_hd, q_lora], rng.vec(idx_heads * idx_hd * q_lora, 0.03));
            st.bf16(format!("{lp}.self_attn.compressed_indexer.token_key_projection.weight"), vec![idx_hd, h], rng.vec(idx_hd * h, 0.03));
            st.bf16(format!("{lp}.self_attn.compressed_indexer.token_key_norm.weight"), vec![idx_hd], vec![1.0; idx_hd]);
            st.f32(format!("{lp}.self_attn.compressed_indexer.key_value_projection.weight"), vec![idx_hd, idx_hd], rng.vec(idx_hd * idx_hd, 0.05));
            st.f32(format!("{lp}.self_attn.compressed_indexer.key_gate_projection.weight"), vec![idx_hd, idx_hd], rng.vec(idx_hd * idx_hd, 0.05));
            st.f32(format!("{lp}.self_attn.compressed_indexer.intra_group_ape"), vec![4, idx_hd], rng.vec(4 * idx_hd, 0.02));
            st.f32(format!("{lp}.self_attn.compressed_indexer.key_norm.weight"), vec![idx_hd], vec![1.0; idx_hd]);
        }

        if l == 1 {
            st.i32(format!("{lp}.engram_layer.lookup_table"), vec![vocab], (0..vocab as i32).collect());
            for hh in 0..8 {
                st.bf16(format!("{lp}.engram_layer.lookup_per_head_norms.{hh}.weight"), vec![eng_hd], vec![1.0; eng_hd]);
            }
            st.bf16(format!("{lp}.engram_layer.value_proj.weight"), vec![h, h], rng.vec(h * h, 0.04));
            st.bf16(format!("{lp}.engram_layer.value_proj.bias"), vec![h], rng.vec(h, 0.01));
            st.bf16(format!("{lp}.engram_layer.unified_pre_gamma"), vec![h], vec![1.0; h]);
            for s in 0..4 {
                st.bf16(format!("{lp}.engram_layer.key_projs.{s}.weight"), vec![h, h], rng.vec(h * h, 0.04));
                st.bf16(format!("{lp}.engram_layer.key_projs.{s}.bias"), vec![h], rng.vec(h, 0.01));
                st.bf16(format!("{lp}.engram_layer.norm_key.{s}.weight"), vec![h], vec![1.0; h]);
                st.bf16(format!("{lp}.engram_layer.norm_query.{s}.weight"), vec![h], vec![1.0; h]);
                st.bf16(format!("{lp}.engram_layer.unified_per_hc_scales.{s}"), vec![h], vec![0.05; h]);
            }
        }

        if l < first_k_dense {
            let vg = rng.vec(dense_inter * h, 0.03);
            let vu = rng.vec(dense_inter * h, 0.03);
            let vd = rng.vec(h * dense_inter, 0.03);
            st.proj(&format!("{lp}.mlp.gate_proj"), dense_inter, h, false, vg);
            st.proj(&format!("{lp}.mlp.up_proj"), dense_inter, h, with_chalice_nvfp4, vu);
            st.proj(&format!("{lp}.mlp.down_proj"), h, dense_inter, with_chalice_nvfp4, vd);
            st.bf16(format!("{lp}.mlp.post_fc2_norm.weight"), vec![h], vec![1.0; h]);
        } else {
            st.bf16(format!("{lp}.mlp.gate.weight"), vec![n_experts, h], rng.vec(n_experts * h, 0.04));
            st.f32(format!("{lp}.mlp.gate.e_score_correction_bias"), vec![n_experts], rng.vec(n_experts, 0.01));
            st.bf16(format!("{lp}.mlp.routed_expert_down_proj.weight"), vec![moe_hidden, h], rng.vec(moe_hidden * h, 0.03));
            st.bf16(format!("{lp}.mlp.routed_expert_up_proj.weight"), vec![h, moe_hidden], rng.vec(h * moe_hidden, 0.03));
            st.bf16(format!("{lp}.mlp.shared_experts.gate_proj.weight"), vec![moe_inter, h], rng.vec(moe_inter * h, 0.03));
            st.bf16(format!("{lp}.mlp.shared_experts.up_proj.weight"), vec![moe_inter, h], rng.vec(moe_inter * h, 0.03));
            st.bf16(format!("{lp}.mlp.shared_experts.down_proj.weight"), vec![h, moe_inter], rng.vec(h * moe_inter, 0.03));
            st.bf16(format!("{lp}.mlp.combine_output_norm.weight"), vec![h], vec![1.0; h]);

            // Write deterministic TFP5 v5 file for layer l (`moe_L{l:02}.tffp5`)
            write_synthetic_tfp5_layer(
                &tfq5_layer_path(out_dir, l),
                l,
                n_experts,
                moe_hidden,
                moe_inter,
                &mut |sc| rng.next(sc),
            )?;
        }
    }

    if with_dfly {
        st.bf16("model.dfly_layers.mtp_fusion.enorm.weight".into(), vec![h], vec![1.0; h]);
        st.bf16("model.dfly_layers.mtp_fusion.hnorm.weight".into(), vec![h], vec![1.0; h]);
        st.bf16("model.dfly_layers.mtp_fusion.eh_proj.weight".into(), vec![h, 2 * h], rng.vec(h * 2 * h, 0.02));
        st.bf16("model.dfly_layers.mtp_fusion.gate".into(), vec![h], vec![0.25; h]);
        st.bf16("model.dfly_layers.hidden_correction.embed_norm.weight".into(), vec![h], vec![1.0; h]);
        st.bf16("model.dfly_layers.hidden_correction.hidden_norm.weight".into(), vec![h], vec![1.0; h]);
        st.bf16("model.dfly_layers.hidden_correction.gate_proj.weight".into(), vec![h, 2 * h], rng.vec(h * 2 * h, 0.02));
        st.bf16("model.dfly_layers.hidden_correction.up_proj.weight".into(), vec![h, 2 * h], rng.vec(h * 2 * h, 0.02));
        st.bf16("model.dfly_layers.hidden_correction.down_proj.weight".into(), vec![h, h], rng.vec(h * h, 0.01));
        st.bf16("model.dfly_layers.final_norm.weight".into(), vec![h], vec![1.0; h]);
        st.bf16("model.dfly_layers.confidence_head.proj.weight".into(), vec![1, h], rng.vec(h, 0.02));
        st.bf16("model.dfly_layers.confidence_head.proj.bias".into(), vec![1], vec![0.5]);

        let dp = "model.dfly_layers.0";
        st.bf16(format!("{dp}.input_layernorm.weight"), vec![h], vec![1.0; h]);
        st.bf16(format!("{dp}.post_attention_layernorm.weight"), vec![h], vec![1.0; h]);
        st.bf16(format!("{dp}.self_attn.q_a_proj.weight"), vec![q_lora, h], rng.vec(q_lora * h, 0.03));
        st.bf16(format!("{dp}.self_attn.q_a_layernorm.weight"), vec![q_lora], vec![1.0; q_lora]);
        st.bf16(format!("{dp}.self_attn.q_b_proj.weight"), vec![sparse_heads * 256, q_lora], rng.vec(sparse_heads * 256 * q_lora, 0.02));
        st.bf16(format!("{dp}.self_attn.kv_a_proj_with_mqa.weight"), vec![576, h], rng.vec(576 * h, 0.03));
        st.bf16(format!("{dp}.self_attn.kv_a_layernorm.weight"), vec![kv_lora], vec![1.0; kv_lora]);
        st.bf16(format!("{dp}.self_attn.kv_b_proj.weight"), vec![sparse_heads * (qk_nope + v_hd), kv_lora], rng.vec(sparse_heads * (qk_nope + v_hd) * kv_lora, 0.02));
        st.bf16(format!("{dp}.self_attn.linear_gate.weight"), vec![sparse_heads * v_hd, h], rng.vec(sparse_heads * v_hd * h, 0.02));
        st.bf16(format!("{dp}.self_attn.o_proj.weight"), vec![h, sparse_heads * v_hd], rng.vec(h * sparse_heads * v_hd, 0.02));
        st.bf16(format!("{dp}.self_attn.learnable_sink_param"), vec![sparse_heads], vec![-0.5; sparse_heads]);
        st.bf16(format!("{dp}.self_attn.post_proj_norm.weight"), vec![h], vec![1.0; h]);
        st.bf16(format!("{dp}.mlp.gate_proj.weight"), vec![512, h], rng.vec(512 * h, 0.02));
        st.bf16(format!("{dp}.mlp.up_proj.weight"), vec![512, h], rng.vec(512 * h, 0.02));
        st.bf16(format!("{dp}.mlp.down_proj.weight"), vec![h, 512], rng.vec(h * 512, 0.02));
    }

    write_single_st(&out_dir.join("model.safetensors"), &st.0)?;

    let mut tc = serde_json::Map::new();
    let mut put = |k: &str, v: Value| {
        tc.insert(k.to_string(), v);
    };
    put("model_type", json!("hy_v4_flash_text"));
    put("hidden_size", json!(h));
    put("intermediate_size", json!(dense_inter));
    put("moe_hidden_size", json!(moe_hidden));
    put("moe_intermediate_size", json!(moe_inter));
    put("num_hidden_layers", json!(num_layers));
    put("first_k_dense_replace", json!(first_k_dense));
    put("vocab_size", json!(vocab));
    put("max_position_embeddings", json!(8192));
    put("rms_norm_eps", json!(1e-5));
    put("hc_mult", json!(4));
    put("hc_magnitude", json!(2.0));
    put("hc_eps", json!(1e-6));
    put("q_lora_rank", json!(q_lora));
    put("kv_lora_rank", json!(kv_lora));
    put("qk_nope_head_dim", json!(qk_nope));
    put("qk_rope_head_dim", json!(qk_rope));
    put("v_head_dim", json!(v_hd));
    put("num_attention_heads", json!(sparse_heads));
    put("swa_num_attention_heads", json!(swa_heads));
    put("sliding_window", json!(16));
    put("index_topk", json!(8));
    put("index_head_dim", json!(idx_hd));
    put("index_n_heads", json!(idx_heads));
    put("index_kpool", json!(4));
    put("n_routed_experts", json!(n_experts));
    put("n_shared_experts", json!(1));
    put("num_experts_per_tok", json!(top_k));
    put("n_group", json!(1));
    put("topk_group", json!(1));
    put("norm_topk_prob", json!(true));
    put("routed_scaling_factor", json!(3.998));
    put("swiglu_limit", json!(10.0));
    put("bos_token_id", json!(1));
    put("pad_token_id", json!(2));
    put("eos_token_id", json!(3));
    put(
        "layer_types",
        json!([
            "indexed_attention",
            "indexed_attention",
            "sliding_attention",
            "indexed_attention"
        ]),
    );
    put(
        "rope_parameters",
        json!({
            "deepseek_sparse_attention": { "rope_theta": 10000000.0, "mrope_section": [12, 10, 10] },
            "sliding_attention": { "rope_theta": 10000.0, "mrope_section": [12, 10, 10] }
        }),
    );
    put("engram_layer_ids", json!([2]));
    put("engram_max_ngram_size", json!(3));
    put("engram_n_head_per_ngram", json!(eng_heads_per_ng));
    put("engram_n_embed_per_ngram", json!(eng_heads_per_ng * eng_hd));
    put("engram_pad_id", json!(2));
    put("engram_seed", json!(0));
    put("engram_lookup_table_size", json!(vocab));
    put(
        "engram_layer_head_vocab_sizes",
        json!({ "2": [eng_primes[0..4].to_vec(), eng_primes[4..8].to_vec()] }),
    );
    let text_cfg = Value::Object(tc);
    let cfg_json = json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "dfly_block_size": 4,
        "dfly_mtp_fusion": "slot0",
        "dfly_target_index_topk": 8,
        "dfly_enable_hidden_correction": true,
        "dfly_enable_confidence_head": true,
        "dfly_num_hidden_layers": if with_dfly { 1 } else { 0 },
        "dfly_mask_token_id": 1009,
        "dfly_target_index_layer": [3],
        "dfly_target_kv_layers": [3],
        "quantization_config": {
            "quant_method": "veloq1_tfp5",
            "chalice_dense_nvfp4": with_chalice_nvfp4,
            "close_think_token_id": 1020
        },
        "text_config": text_cfg
    });
    std::fs::write(out_dir.join("config.json"), serde_json::to_string_pretty(&cfg_json)?)?;
    std::fs::write(
        out_dir.join("generation_config.json"),
        serde_json::to_string_pretty(&json!({ "eos_token_id": [3, 1021], "temperature": 0.9, "top_p": 1.0, "top_k": -1 }))?,
    )?;
    Hy4Config::from_dir(out_dir)
}

fn write_single_st(path: &Path, items: &[(String, &'static str, Vec<usize>, Vec<u8>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dt, shape, data) in items {
        let end = off + data.len();
        header.insert(
            name.clone(),
            json!({ "dtype": dt, "shape": shape, "data_offsets": [off, end] }),
        );
        off = end;
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(header))?;
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut f = File::create(path)?;
    f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
    f.write_all(&hbytes)?;
    for (_, _, _, data) in items {
        f.write_all(data)?;
    }
    Ok(())
}

fn write_synthetic_tfp5_layer(
    path: &Path,
    _layer: usize,
    n_experts: usize,
    moe_hidden: usize,
    moe_inter: usize,
    rng_f: &mut impl FnMut(f32) -> f32,
) -> Result<()> {
    use crate::ergo::tfq5::{xxh64, TFP5_ALIGN, TFP5_MAGIC, TFP5_VERSION};
    let align_up = |x: u64| (x + TFP5_ALIGN - 1) & !(TFP5_ALIGN - 1);
    let num_tensors = n_experts * 3;
    let off_meta = 64u64;
    let off_scales = align_up(off_meta + (num_tensors * 128) as u64);

    let mut scales_u16: Vec<u16> = Vec::new();
    let mut su_sv_u16: Vec<u16> = Vec::new();
    let mut weights_u32: Vec<u32> = Vec::new();
    let mut metas: Vec<Tfp5TensorMeta> = Vec::with_capacity(num_tensors);

    for e in 0..n_experts {
        for (proj, r, c, rx2) in [
            ("gate", moe_inter, moe_hidden, 5u32),
            ("up", moe_inter, moe_hidden, 6u32),
            ("down", moe_hidden, moe_inter, 7u32),
        ] {
            let n_sc = (r / 128) * (c / 128);
            let n_w = n_sc * 64 * 4 * (rx2 as usize);
            let sc_off = scales_u16.len() as u32;
            for _ in 0..n_sc {
                let s = 0.05 + rng_f(0.05).abs();
                scales_u16.push(half::f16::from_f32(s).to_bits());
            }
            let su_off = su_sv_u16.len() as u32;
            for _ in 0..c {
                su_sv_u16.push(half::f16::from_f32(0.5 + rng_f(0.2)).to_bits());
            }
            let sv_off = su_sv_u16.len() as u32;
            for _ in 0..r {
                su_sv_u16.push(half::f16::from_f32(0.5 + rng_f(0.2)).to_bits());
            }
            let word_off = weights_u32.len() as u64;
            let mut w_bytes = Vec::with_capacity(n_w * 4);
            for _ in 0..n_w {
                let w = rng_f(1.0).to_bits().wrapping_mul(2654435761) ^ (e as u32 + 1);
                weights_u32.push(w);
                w_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let weight_xxh64 = xxh64(&w_bytes, 0);
            let mut name = [0u8; 56];
            let ns = format!("e{e:03}.{proj}");
            name[..ns.len()].copy_from_slice(ns.as_bytes());
            metas.push(Tfp5TensorMeta {
                name,
                r: r as u32,
                c: c as u32,
                orig_r: r as u32,
                orig_c: c as u32,
                rate_x2: rx2,
                flags: 0,
                sc_off,
                su_off,
                sv_off,
                snr_db: 15.8,
                word_off,
                word_count: n_w as u64,
                weight_xxh64,
                block_meta_off: 0,
            });
        }
    }

    let sc_bytes = (scales_u16.len() * 2) as u64;
    let off_su_sv = align_up(off_scales + sc_bytes);
    let susv_bytes = (su_sv_u16.len() * 2) as u64;
    let off_weights = align_up(off_su_sv + susv_bytes);
    let hdr = Tfp5Header {
        magic: TFP5_MAGIC,
        version: TFP5_VERSION,
        num_tensors: num_tensors as u32,
        flags: 0,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        total_scale_halfs: scales_u16.len() as u64,
        total_weight_words: weights_u32.len() as u64,
    };

    let mut f = File::create(path)?;
    f.write_all(&hdr.to_bytes())?;
    for m in &metas {
        f.write_all(&m.to_bytes())?;
    }
    let mut cur = off_meta + (num_tensors * 128) as u64;
    if cur < off_scales {
        f.write_all(&vec![0u8; (off_scales - cur) as usize])?;
    }
    for &v in &scales_u16 {
        f.write_all(&v.to_le_bytes())?;
    }
    cur = off_scales + sc_bytes;
    if cur < off_su_sv {
        f.write_all(&vec![0u8; (off_su_sv - cur) as usize])?;
    }
    for &v in &su_sv_u16 {
        f.write_all(&v.to_le_bytes())?;
    }
    cur = off_su_sv + susv_bytes;
    if cur < off_weights {
        f.write_all(&vec![0u8; (off_weights - cur) as usize])?;
    }
    for &w in &weights_u32 {
        f.write_all(&w.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hy4::config::{EngramRamMode, LayerAttnKind, LayerMlpKind};
    use crate::hy4::engram::{Hy4EngramLayerHash, Hy4EngramRuntime};

    #[test]
    fn synthetic_hy4_pack_engram_and_tfq5_roundtrip() {
        let dir = std::env::temp_dir().join(format!("hy4_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = write_synthetic_hy4_pack(&dir, true, true).unwrap();
        assert_eq!(cfg.layer_attn.len(), 4);
        assert_eq!(cfg.layer_attn[0], LayerAttnKind::IndexedSparse);
        assert_eq!(cfg.layer_mlp[0], LayerMlpKind::Dense);
        assert_eq!(cfg.layer_mlp[1], LayerMlpKind::LatentMoe);
        assert_eq!(cfg.layer_attn[2], LayerAttnKind::SlidingWindow);
        assert_eq!(cfg.layer_attn[3], LayerAttnKind::IndexedSparse);
        assert!(cfg.dfly.is_some());

        let pack = Hy4Pack::open(&dir).unwrap();
        assert!(matches!(
            pack.linear_storage("model.layers.0.mlp.gate_proj").unwrap(),
            Hy4LinearStorage::Bf16 { .. }
        ));
        assert!(matches!(
            pack.linear_storage("model.layers.0.mlp.up_proj").unwrap(),
            Hy4LinearStorage::Nvfp4 { .. }
        ));

        let tables = pack.read_tfq5_tables().unwrap();
        assert_eq!(tables.lut_f32.len(), 2048);
        let rd1 = pack.open_tfq5_layer(1).unwrap();
        assert_eq!(rd1.metas.len(), 8 * 3);

        // Exercise Engram hash + io_uring O_DIRECT + CLOCK cache
        let eng_rt = Hy4EngramRuntime::open(&dir, &cfg, EngramRamMode::Off, 64)
            .unwrap()
            .unwrap();
        let lut = pack.read_i32("model.layers.1.engram_layer.lookup_table").unwrap();
        let hash = Hy4EngramLayerHash::build(cfg.engram.as_ref().unwrap(), 1, &lut).unwrap();
        let tids = vec![10u32, 42, 77, 2, 19]; // includes pad_token_id=2
        let (row_ids, ple_mask) =
            hash.hash_sequence(&tids, &[], 0, &lut, cfg.image_token_id, cfg.video_token_id);
        assert_eq!(row_ids.len(), tids.len() * hash.n_heads());
        assert_eq!(ple_mask, vec![1, 1, 1, 0, 1]);
        let r1 = eng_rt.fetch_rows_bf16(1, &row_ids).unwrap();
        let r2 = eng_rt.fetch_rows_bf16(1, &row_ids).unwrap();
        assert_eq!(r1, r2);
        let (hits, misses) = eng_rt.cache_stats();
        assert!(misses > 0 && hits >= row_ids.len() as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
