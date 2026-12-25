//! Loading `GpuModel`: slice / layer upload from the pack (staged), including the TP shard split.
//! Siblings: `step.rs` runs the loaded layers; `mod.rs` has the directory map.

use super::*;
use crate::moe_tier::BlobExpertReader;
use std::os::unix::fs::FileExt;

/// Zero-repack EXL3 trellis reader backed by persistent shard file descriptors for [`crate::moe_tier::BlobTierManager`].
struct NaiveExl3BlobReader {
    files: Vec<std::fs::File>,
    /// `[tier_pos][local_e] -> [(file_idx, abs_file_off, n_bytes); 3]` for `(gate, up, down)`.
    extents: Vec<Vec<[(usize, u64, usize); 3]>>,
    experts_per_layer: usize,
    sub_offs: [u64; 3],
    payload_bytes: usize,
}

impl NaiveExl3BlobReader {
    fn open(pack: &NaivePack, moe_layers: &[usize], shard: &super::shard::Shard) -> Result<Self> {
        let local_experts = shard.local_experts(pack.cfg.num_experts);
        let el = local_experts.len();
        ensure!(!moe_layers.is_empty() && el > 0, "NaiveExl3BlobReader: empty MoE geometry");

        let mut shard_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut files: Vec<std::fs::File> = Vec::new();
        let mut extents: Vec<Vec<[(usize, u64, usize); 3]>> = Vec::with_capacity(moe_layers.len());
        let mut max_b = [0usize; 3];

        for &l in moe_layers {
            let p = format!("model.layers.{l}.mlp.experts.");
            let mut layer_ext = Vec::with_capacity(el);
            for &ex in &local_experts {
                let g = pack.quad(&format!("{p}{ex}.gate_proj"))?;
                let u = pack.quad(&format!("{p}{ex}.up_proj"))?;
                let d = pack.quad(&format!("{p}{ex}.down_proj"))?;
                let mut triple = [(0usize, 0u64, 0usize); 3];
                for (mi, tm) in [&g.trellis, &u.trellis, &d.trellis].into_iter().enumerate() {
                    let fidx = if let Some(&idx) = shard_map.get(&tm.shard) {
                        idx
                    } else {
                        let path = format!("{}/{}", pack.dir, tm.shard);
                        let f = std::fs::File::open(&path)
                            .with_context(|| format!("NaiveExl3BlobReader: open {path}"))?;
                        let idx = files.len();
                        files.push(f);
                        shard_map.insert(tm.shard.clone(), idx);
                        idx
                    };
                    max_b[mi] = max_b[mi].max(tm.n_bytes);
                    triple[mi] = (fidx, tm.offset as u64, tm.n_bytes);
                }
                layer_ext.push(triple);
            }
            extents.push(layer_ext);
        }

        let align256 = |v: usize| (v + 255) & !255;
        let off_g = 0u64;
        let off_u = align256(max_b[0]) as u64;
        let off_d = align256(off_u as usize + max_b[1]) as u64;
        let payload_bytes = align256(off_d as usize + max_b[2]);

        Ok(Self {
            files,
            extents,
            experts_per_layer: el,
            sub_offs: [off_g, off_u, off_d],
            payload_bytes,
        })
    }
}

impl crate::moe_tier::BlobExpertReader for NaiveExl3BlobReader {
    fn format_label(&self) -> &'static str {
        "exl3"
    }
    fn num_layers(&self) -> usize {
        self.extents.len()
    }
    fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }
    fn slot_payload_bytes(&self) -> usize {
        self.payload_bytes
    }
    fn slot_sub_offs_bytes(&self) -> [u64; 3] {
        self.sub_offs
    }
    fn offset_elem_bytes(&self) -> u64 {
        2
    }
    fn read_expert_into(&self, layer_pos: usize, local_e: usize, dst: &mut [u8]) -> Result<()> {
        let triple = self.extents[layer_pos][local_e];
        for (mi, &(fidx, off, len)) in triple.iter().enumerate() {
            let s0 = self.sub_offs[mi] as usize;
            self.files[fidx]
                .read_exact_at(&mut dst[s0..s0 + len], off)
                .with_context(|| format!("NaiveExl3BlobReader read L{layer_pos} E{local_e} M{mi}"))?;
        }
        Ok(())
    }
}

impl GpuModel {
    /// Estimate KV + indexer + lane-state bytes for `n_slots` before weight upload or allocation.
    pub fn estimate_boot_kv_bytes(
        c: &NaiveConfig,
        n_layers: usize,
        max_pos: usize,
        ring: usize,
        n_slots: usize,
        shard: &super::shard::Shard,
        kv_nvfp4: bool,
        allow_vmm: bool,
    ) -> u64 {
        let (hd, vd) = (c.head_dim, c.v_head_dim);
        let k_u16 = if kv_nvfp4 { (hd * 9) / 32 } else { hd };
        let v_u16 = if kv_nvfp4 { (vd * 9) / 32 } else { vd };
        let vmm_mode = if allow_vmm { crate::kv_vmm::mode_from_opts() } else { None };
        let floor = 4096usize.min(max_pos);
        let mut swa_bytes = 0u64;
        let mut dsa_floor_or_eager = 0u64;
        for l in 0..n_layers.min(c.num_layers) {
            let kv = shard.kv_heads(c.num_heads, c.kv_heads(l)).map_or(1, |(_, k)| k);
            if c.attn[l] == AttnKind::Swa {
                swa_bytes += ((kv * ring * (k_u16 + v_u16) * n_slots) as u64) * 2;
            } else {
                let dsa_rows = if vmm_mode == Some(crate::kv_vmm::Mode::Lazy) { floor } else { max_pos };
                let kv_plane = (kv * dsa_rows * (k_u16 + v_u16) * n_slots) as u64 * 2;
                let kq_plane = (dsa_rows * c.index_head_dim * n_slots) as u64;
                let ks_plane = (max_pos * n_slots) as u64 * 4;
                dsa_floor_or_eager += kv_plane + kq_plane + ks_plane;
            }
        }
        let vmm_fixed = match vmm_mode {
            Some(_) => crate::kv_vmm::pool_bytes_from_opts().unwrap_or(0) as u64,
            None => 0,
        };
        let lane_tab = if n_slots > 1 { (n_slots * c.vocab_size * 5) as u64 } else { 0 };
        swa_bytes + dsa_floor_or_eager.max(vmm_fixed) + lane_tab
    }

    /// Load layers `0..n_layers` (+ embeddings, final norm, lm_head). `max_pos` sizes the DSA caches
    /// and the indexer key planes; `ring` (power of two >= window + max chunk) the SWA rings;
    /// `n_slots` the per-request slot dimension in front of every pos-keyed cache.
    pub fn load_slice(pack: &NaivePack, n_layers: usize, max_pos: usize, ring: usize, n_slots: usize) -> Result<GpuModel> {
        let dev = CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CudaDevice::new(crate::tp::cuda_device_ordinal())")?;
        Self::load_slice_on(dev, pack, n_layers, max_pos, ring, n_slots, super::shard::Shard::single())
    }

    /// The first `n_layers` layers, this rank's shard, on `dev` (the TP transport attaches afterwards).
    pub fn load_slice_on(dev: Arc<CudaDevice>, pack: &NaivePack, n_layers: usize, max_pos: usize, ring: usize, n_slots: usize, shard: super::shard::Shard) -> Result<GpuModel> {
        Self::load_slice_on_vmm(dev, pack, n_layers, max_pos, ring, n_slots, shard, false)
    }

    /// Serving loader: same as [`Self::load_slice_on`], optionally backing the DSA layers' positional KV
    /// slabs (`kc`, `vc`, `kq`) with the shared CUDA VMM pool when `--kv-pool lazy|full` is requested.
    pub fn load_slice_on_vmm(
        dev: Arc<CudaDevice>,
        pack: &NaivePack,
        n_layers: usize,
        max_pos: usize,
        ring: usize,
        n_slots: usize,
        shard: super::shard::Shard,
        allow_vmm: bool,
    ) -> Result<GpuModel> {
        let c = pack.cfg.clone();
        if let Some((w, r)) = pack.shard {
            ensure!(w == shard.world && r == shard.rank, "{} is rank {r}'s shard of world {w}; this load is rank {} of world {}", pack.dir, shard.rank, shard.world);
        }
        ensure!(n_layers <= c.num_layers, "n_layers {n_layers}");
        ensure!(ring.is_power_of_two() && ring >= 2 * c.sliding_window, "ring {ring} must be a power of two >= 2*window");
        load_module(&dev)?;
        if allow_vmm && shard.world > 1 {
            crate::kv_vmm::note_tp_role();
            let uniform = (0..n_layers)
                .filter(|&l| c.attn[l] == AttnKind::Dsa)
                .all(|l| {
                    let kv_t = c.kv_heads(l);
                    let Ok((_, k0)) = (super::shard::Shard { rank: 0, world: shard.world }).kv_heads(c.num_heads, kv_t) else {
                        return false;
                    };
                    (1..shard.world).all(|r| {
                        (super::shard::Shard { rank: r, world: shard.world })
                            .kv_heads(c.num_heads, kv_t)
                            .map_or(false, |(_, kr)| kr == k0)
                    })
                });
            crate::kv_vmm::note_tp_shards(uniform);
        }
        let kv_nvfp4 = matches!(
            crate::opts::var(crate::opt!("kv-cache")).ok().as_deref(),
            Some("nvfp4" | "fp4")
        );
        if kv_nvfp4 {
            ensure!(
                c.head_dim % 32 == 0 && c.v_head_dim % 32 == 0,
                "naive --kv-cache nvfp4 requires head_dim ({}) and v_head_dim ({}) divisible by 32",
                c.head_dim, c.v_head_dim
            );
        }
        let vmm_mode = if allow_vmm { crate::kv_vmm::mode_from_opts() } else { None };
        let vmm_max_pos = if vmm_mode == Some(crate::kv_vmm::Mode::Lazy) && n_slots > 1 {
            // Align per-slot DSA stride so `kc`, `vc`, and `kq` all start on exact 2 MiB boundaries
            // across every slot (`262,144` is already aligned for both F16 and NVFP4 at TP=1/2/4!).
            let align = if kv_nvfp4 {
                let min_dsa_kv = (0..n_layers)
                    .filter(|&l| c.attn[l] == AttnKind::Dsa)
                    .filter_map(|l| shard.kv_heads(c.num_heads, c.kv_heads(l)).ok().map(|(_, k)| k))
                    .min()
                    .unwrap_or(1)
                    .max(1);
                (524_288usize / min_dsa_kv).max(16_384)
            } else {
                16_384usize
            };
            max_pos.div_ceil(align).saturating_mul(align)
        } else {
            max_pos
        };
        let est_kv = Self::estimate_boot_kv_bytes(&c, n_layers, vmm_max_pos, ring, n_slots, &shard, kv_nvfp4, allow_vmm);
        crate::memwatch::check_boot_kv_fit(
            "naive",
            n_slots,
            max_pos,
            est_kv,
            crate::memwatch::default_boot_headroom_bytes(shard.world <= 1),
        )?;
        let mut vmm_pool = if allow_vmm {
            let floor = 4096usize.min(vmm_max_pos);
            crate::kv_vmm::planes::PlanePool::from_opts(dev.clone(), n_slots, vmm_max_pos, floor)?
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        // LOADFAST (stage.rs): staged host images — cache + worker pipeline. The pre section
        // (embed/norm/lm_head) arrives first, then the layers, uploaded in order as staged.
        let mut opts = super::stage::LoadOpts::from_opts();
        let etp = etp_of(pack, &shard);
        crate::metrics::NAIVE_MOE_TP.store(etp, std::sync::atomic::Ordering::Relaxed);
        // Pre-flight check whether EXL3 MoE trellises should stream via `crate::moe_tier::BlobTierManager`
        // (zero overhead when resident; avoids reading 138 GB of trellises at boot when tiered!).
        let tier_opts = crate::moe_tier::MoeTierOpts::from_cli()?;
        let moe_layers: Vec<usize> = (0..n_layers).filter(|&l| c.moe[l]).collect();
        let mut tier_pos_of_layer: Vec<Option<usize>> = vec![None; n_layers];
        let mut blob_reader: Option<Arc<NaiveExl3BlobReader>> = None;
        let mut post_tier_reserve: Option<u64> = None;
        if tier_opts.mode != crate::moe_tier::ExpertTierMode::Vram && !etp && !moe_layers.is_empty() {
            let rdr = Arc::new(NaiveExl3BlobReader::open(pack, &moe_layers, &shard)?);
            let slot_stride = crate::moe_tier::slab::align_up_usize(
                rdr.slot_payload_bytes(),
                crate::tier_io::DIRECT_ALIGN,
            );
            let max_layer_bytes = crate::moe_tier::slab::align_up_usize(
                rdr.experts_per_layer() * slot_stride,
                crate::tier_io::DIRECT_ALIGN,
            );
            let total_moe_bytes = (moe_layers.len() as u64) * (max_layer_bytes as u64);
            let est_non_moe: u64 = (pack.total_bytes as u64).saturating_sub(total_moe_bytes);
            let is_uma = crate::memwatch::is_integrated_uma();
            let (free_vram, total_vram) = if is_uma {
                let avail = crate::memwatch::mem_available_bytes().unwrap_or(64u64 << 30);
                (avail, avail)
            } else {
                crate::memwatch::device_mem_info().unwrap_or((16u64 << 30, 16u64 << 30))
            };
            let free_host = crate::memwatch::mem_available_bytes().unwrap_or(free_vram);
            post_tier_reserve = discrete_post_tier_vram_reserve(
                &c,
                n_layers,
                vmm_max_pos,
                n_slots,
                &shard,
                kv_nvfp4,
                total_moe_bytes,
                &pack.dir,
            );
            let post_res = post_tier_reserve
                .unwrap_or_else(|| crate::moe_tier::opts::default_vram_reserve_bytes(is_uma, total_vram));
            let pre_inp = crate::moe_tier::TierBudgetInputs {
                is_uma,
                free_vram_bytes: free_vram,
                total_vram_bytes: total_vram,
                free_host_ram_bytes: free_host,
                total_moe_bytes,
                num_layers: moe_layers.len(),
                experts_per_layer: rdr.experts_per_layer(),
                slot_stride_bytes: slot_stride,
                max_layer_bytes,
                vram_reserve_bytes: est_kv
                    .saturating_add(est_non_moe)
                    .saturating_add(post_res),
                host_ram_reserve_bytes: crate::moe_tier::opts::default_host_ram_reserve_bytes(),
            };
            if crate::moe_tier::check_tier_fit(&tier_opts, &pre_inp)?.is_tiered() {
                opts.skip_moe_trellis = true;
                opts.cache = false;
                for (tp, &l) in moe_layers.iter().enumerate() {
                    tier_pos_of_layer[l] = Some(tp);
                }
                blob_reader = Some(rdr);
            }
        }
        // expert TP: every expert is local (identity map); else the interleaved ownership map
        let local_of = dev.htod_sync_copy(&if etp { (0..c.num_experts as i32).collect::<Vec<i32>>() } else { shard.local_of(c.num_experts) })?;
        if etp && shard.rank == 0 {
            let (_, mi_r0) = shard.moe_inter_span(c.moe_intermediate_size)?;
            let (_, mi_last) = super::shard::Shard { rank: shard.world - 1, world: shard.world }.moe_inter_span(c.moe_intermediate_size)?;
            let slice_desc = if mi_r0 == mi_last { format!("{mi_r0}") } else { format!("{mi_last}..{mi_r0}") };
            println!("[naive] experts: TENSOR-parallel (--naive-moe-shard tp; auto = tp at TP>=4): ranks hold {slice_desc} of each expert's {} intermediate columns — no per-layer expert-count skew; \
                      the MoE partial sums are over K slices (a different fp32 summation order from the expert-parallel deal: tolerance class)",
                     c.moe_intermediate_size);
        } else if shard.world > 1 && shard.rank == 0 {
            println!("[naive] experts: expert-parallel (whole experts per rank; --naive-moe-shard auto = ep at TP=2, where expert TP has not run on \
                      hardware; --naive-moe-shard tp asks for it)");
        }
        let mut layers = Vec::with_capacity(n_layers);
        let (mut embed, mut norm, mut lm_head) = (None, None, None);
        let (mut v0, mut vl) = (0usize, c.vocab_size);
        super::stage::run(pack, n_layers, shard, &opts, |item| -> Result<()> {
            match item {
                super::stage::Item::Pre(pre) => {
                    embed = Some(dev.htod_sync_copy(pre.plain("model.embed_tokens.weight")?)?);
                    norm = Some(dev.htod_sync_copy(pre.plain("model.norm.weight")?)?);
                    lm_head = Some(pre.quad("lm_head")?.upload(&dev)?);
                    if shard.world != 1 {
                        let (a, n) = shard.vocab_span(c.vocab_size)?;
                        v0 = a; vl = n;
                    }
                    Ok(())
                }
                super::stage::Item::Layer(l, s) => {
                    layers.push(Self::upload_layer(&dev, &c, l, vmm_max_pos, ring, n_slots, &shard, etp, kv_nvfp4, s, vmm_pool.as_mut(), tier_pos_of_layer[l])?);
                    crate::dprintln!("[naive] layer {l} ({:?}, {}) loaded, {:.1} s", c.attn[l], if c.moe[l] { "moe" } else { "dense" }, t0.elapsed().as_secs_f32());
                    Ok(())
                }
            }
        })?;
        if let Some(ref mut pool) = vmm_pool {
            pool.seal_and_map_floor()?;
        }
        pack.reader.evict_all();
        let blob_tier = if let Some(rdr) = blob_reader {
            let mut eff_opts = tier_opts.clone();
            if eff_opts.mode == crate::moe_tier::ExpertTierMode::Auto && eff_opts.vram_budget_bytes.is_none() {
                // Pre-flight already skipped resident trellis upload; ensure BlobTierManager activates even
                // if post-load VRAM fragmentation changed slightly.
                eff_opts.mode = if crate::memwatch::is_integrated_uma() {
                    crate::moe_tier::ExpertTierMode::Ssd
                } else {
                    crate::moe_tier::ExpertTierMode::Auto
                };
            }
            let (mgr, init_offs) = crate::moe_tier::BlobTierManager::try_init(
                &dev,
                None,
                rdr,
                c.num_experts_per_tok,
                post_tier_reserve,
                &eff_opts,
            )?
            .context("Naive BlobTierManager expected tiered activation after skipping resident trellises")?;
            for (tp, &l) in moe_layers.iter().enumerate() {
                if let GpuMlp::Moe(ref mut mo) = layers[l].mlp {
                    mo.tier_offs_g = Some(dev.htod_sync_copy(&init_offs[tp].gt_offs)?);
                    mo.tier_offs_u = Some(dev.htod_sync_copy(&init_offs[tp].up_offs)?);
                    mo.tier_offs_d = Some(dev.htod_sync_copy(&init_offs[tp].dn_offs)?);
                }
            }
            Some(mgr)
        } else {
            None
        };
        let embed = embed.context("staged pre section: embed missing")?;
        let norm = norm.context("staged pre section: norm missing")?;
        let lm_head = lm_head.context("staged pre section: lm_head missing")?;
        let stream = dev.fork_default_stream().context("fork stream")?;
        // AGENTS.md S2 rule 2: `alloc_zeros` does NOT zero (async alloc). Both buffers below are read by
        // kernels on the FIRST decode step. `sids_buf` in particular is written by ONLY the
        // --probe-naive-slots path; the serving path never uploads it, so every decode step read
        // uninitialised pool memory as the slot id and addressed garbage KV planes -- silent, no
        // bounds check, corrupt logits (every draft rejected, output degenerating to '*').
        // cudarc 0.9.15 has no memset_* API, so zero explicitly the way decode.rs:290 does.
        let zero_sink = dev.htod_sync_copy(&vec![0u16; c.num_heads])?;
        // the per-row slot ids every cache-addressing kernel takes (uploaded per step by the caller)
        // MAX_PREFILL_ROWS, NOT MAX_ROWS: every cache-addressing kernel indexes slot_ids[m] for
        // m in 0..m, and the serving path feeds THIS ONE buffer chunks of up to `chunk` rows
        // (PREFILL_CHUNK = 1024, clamped to MAX_PREFILL_ROWS). Sized at MAX_ROWS (16) it silently
        // read past the allocation for rows >= 16, and the garbage slot id is used as the KV plane
        // stride `slot * (kv * S * hd)` with S = max_pos = 262144 -- an enormous stride, so every
        // prefill wider than 16 rows died with CUDA_ERROR_ILLEGAL_ADDRESS while short prompts
        // (m <= 16) served fine. The decode/verify path still never exceeds MAX_ROWS.
        let sids_buf = dev.htod_sync_copy(&vec![0i32; MAX_PREFILL_ROWS])?;
        let sids: u64 = dptr(&sids_buf);
        dev.synchronize()?;
        // F13 counters: an explicit zero upload (alloc_zeros does not zero: AGENTS §2.2), then the kernels
        // keep them zero (the last CTA of every tile resets its counter)
        let fuse_cnt = dev.htod_sync_copy(&vec![0i32; super::gpu::FUSE_COUNTERS])?;
        dev.synchronize()?;
        if crate::l2_pin::init_persisting_l2(&dev) > 0 {
            let _ = crate::l2_pin::pin_stream_window(
                stream.stream,
                dptr(&norm),
                crate::l2_pin::target_bytes(),
                1.0,
            );
        }
        Ok(GpuModel { dev, stream, cfg: c, zero_sink, shard, tp: None, local_of, layers, embed, norm, lm_head, v0, vl, max_pos: vmm_max_pos, ring, n_slots, sids, sids_buf, fuse_cnt, kv_nvfp4, vmm_pool, hidraft: None, blob_tier })
    }

    /// One layer's weights + caches on the device: this rank's shard (`Shard::single()` = whole layer).
    /// One layer's weights + caches on the device: this rank's shard (`Shard::single()` = whole layer).
    /// The classic one-shot path (stage + upload inline, no cache) — probes keep this shape.
    pub fn load_layer(dev: &Arc<CudaDevice>, pack: &NaivePack, l: usize, max_pos: usize, ring: usize, n_slots: usize, shard: &super::shard::Shard) -> Result<GpuLayer> {
        let s = super::stage::stage_layer(pack, l, shard)?;
        let kv_nvfp4 = matches!(
            crate::opts::var(crate::opt!("kv-cache")).ok().as_deref(),
            Some("nvfp4" | "fp4")
        );
        Self::upload_layer(dev, &pack.cfg, l, max_pos, ring, n_slots, shard, etp_of(pack, shard), kv_nvfp4, &s, None, None)
    }

    /// The device half of a staged layer (the old `load_layer`'s upload side, verbatim): quads are
    /// found by name prefix (staging decided whole/slice; the name records which), plains by name.
    /// The interm_div guard runs HERE, so cold (pack) and warm (cache) loads validate identically.
    #[allow(clippy::too_many_arguments)]
    fn upload_layer(dev: &Arc<CudaDevice>, c: &NaiveConfig, l: usize, max_pos: usize, ring: usize, n_slots: usize,
                    shard: &super::shard::Shard, etp: bool, kv_nvfp4: bool, s: &super::stage::StagedLayer,
                    mut vmm_pool: Option<&mut crate::kv_vmm::planes::PlanePool>,
                    tier_layer: Option<usize>) -> Result<GpuLayer> {
        let (h, hd, vd) = (c.hidden_size, c.head_dim, c.v_head_dim);
        let k_u16 = if kv_nvfp4 { (hd * 9) / 32 } else { hd };
        let v_u16 = if kv_nvfp4 { (vd * 9) / 32 } else { vd };
        {
            let p = format!("model.layers.{l}.");
            let kv_total = c.kv_heads(l);
            let (q0, nh_l) = shard.q_heads(c.num_heads)?;
            let (k0, kv_l) = shard.kv_heads(c.num_heads, kv_total)?;
            let kv = kv_l;
            let slots = if c.attn[l] == AttnKind::Swa { ring } else { max_pos };
            let (kc, vc) = if c.attn[l] == AttnKind::Dsa {
                if let Some(pool) = vmm_pool.as_deref_mut() {
                    let ka = pool.reserve_slab_linear(kv, slots, k_u16 * 2, 1, false)?;
                    let va = pool.reserve_slab_linear(kv, slots, v_u16 * 2, 1, false)?;
                    (
                        unsafe { crate::kv_vmm::planes::KvBuf::from_vmm(dev, ka, kv * slots * k_u16 * n_slots) },
                        unsafe { crate::kv_vmm::planes::KvBuf::from_vmm(dev, va, kv * slots * v_u16 * n_slots) },
                    )
                } else {
                    (
                        crate::kv_vmm::planes::KvBuf::owned(dev.alloc_zeros::<u16>(kv * slots * k_u16 * n_slots)?),
                        crate::kv_vmm::planes::KvBuf::owned(dev.alloc_zeros::<u16>(kv * slots * v_u16 * n_slots)?),
                    )
                }
            } else {
                (
                    crate::kv_vmm::planes::KvBuf::owned(dev.alloc_zeros::<u16>(kv * slots * k_u16 * n_slots)?),
                    crate::kv_vmm::planes::KvBuf::owned(dev.alloc_zeros::<u16>(kv * slots * v_u16 * n_slots)?),
                )
            };
            // attention projections: q columns of this rank's heads, k/v columns of its kv heads
            // (v is stored per-head padded to hd), o rows of its heads' values
            let (q, k, v, o, k_off, v_off) = if shard.world == 1 {
                (s.quad(&format!("{p}self_attn.q_proj"))?.upload(dev)?,
                 s.quad(&format!("{p}self_attn.k_proj"))?.upload(dev)?,
                 s.quad(&format!("{p}self_attn.v_proj"))?.upload(dev)?,
                 s.quad(&format!("{p}self_attn.o_proj"))?.upload(dev)?,
                 0, 0)
            } else {
                // a staged shard carries o_proj PRE-SLICED to this rank's rows (k == nh_l * vd);
                // the whole pack was sliced at staging time
                let ks = s.quad(&format!("{p}self_attn.k_proj"))?;
                let vs = s.quad(&format!("{p}self_attn.v_proj"))?;
                let k_off = ks.col_off;
                let v_off = vs.col_off;
                (s.quad(&format!("{p}self_attn.q_proj"))?.upload(dev)?, ks.upload(dev)?, vs.upload(dev)?,
                 s.quad(&format!("{p}self_attn.o_proj"))?.upload(dev)?, k_off, v_off)
            };
            let idx = if c.attn[l] == AttnKind::Dsa {
                let kq = if let Some(pool) = vmm_pool.as_deref_mut() {
                    let a = pool.reserve_slab_linear(1, max_pos, c.index_head_dim, 1, false)?;
                    unsafe { crate::kv_vmm::planes::KvBuf::from_vmm(dev, a, max_pos * c.index_head_dim * n_slots) }
                } else {
                    crate::kv_vmm::planes::KvBuf::owned(dev.alloc_zeros::<u8>(max_pos * c.index_head_dim * n_slots)?)
                };
                Some(GpuIndexer {
                    wq: s.quad(&format!("{p}self_attn.indexer.wq"))?.upload(dev)?,
                    wk: s.quad(&format!("{p}self_attn.indexer.wk"))?.upload(dev)?,
                    wp: s.quad(&format!("{p}self_attn.indexer.weights_proj"))?.upload(dev)?,
                    kn_w: dev.htod_sync_copy(s.plain(&format!("{p}self_attn.indexer.k_norm.weight"))?)?,
                    kn_b: dev.htod_sync_copy(s.plain(&format!("{p}self_attn.indexer.k_norm.bias"))?)?,
                    kq,
                    ks: dev.alloc_zeros::<f32>(max_pos * n_slots)?,
                })
            } else { None };
            let sink = if c.has_sink(l) {
                Some(dev.htod_sync_copy(s.plain(&format!("{p}self_attn.attention_sink_bias"))?)?)
            } else { None };
            let mlp = if c.moe[l] {
                let (e, mi) = (c.num_experts, c.moe_intermediate_size);
                let mi_l = if etp { shard.moe_inter_span(mi)?.1 } else { mi };
                let experts: Vec<usize> = if etp { (0..e).collect() } else { shard.local_experts(e) };
                let el = experts.len();
                let m = s.moe.as_ref().with_context(|| format!("layer {l}: staged image has no MoE planes"))?;
                super::stage::check_interm_div(l, m, c.moe_interm_div[l])?;
                let g_words = ((h / 16) * (mi_l / 16) * m.bpb) as u64;
                let d_words = ((mi_l / 16) * (h / 16) * m.bpb) as u64;
                let (g_tr, u_tr, d_tr) = if tier_layer.is_some() && m.g_tr.is_empty() {
                    ensure!(m.svh_g.len() == el * mi_l && m.suh_d.len() == el * mi_l,
                            "layer {l}: tiered expert scale planes do not match {el} experts x mi {mi_l}");
                    (dev.htod_sync_copy(&[0u16])?, dev.htod_sync_copy(&[0u16])?, dev.htod_sync_copy(&[0u16])?)
                } else {
                    ensure!(m.g_tr.len() as u64 == el as u64 * g_words && m.d_tr.len() as u64 == el as u64 * d_words && m.svh_g.len() == el * mi_l && m.suh_d.len() == el * mi_l,
                            "layer {l}: expert planes do not match {el} experts x mi {mi_l}");
                    (dev.htod_sync_copy(&m.g_tr)?, dev.htod_sync_copy(&m.u_tr)?, dev.htod_sync_copy(&m.d_tr)?)
                };
                let offs_g = dev.htod_sync_copy(&(0..el as u64).map(|i| i * g_words).collect::<Vec<u64>>())?;
                let offs_d = dev.htod_sync_copy(&(0..el as u64).map(|i| i * d_words).collect::<Vec<u64>>())?;
                GpuMlp::Moe(GpuMoe {
                    router: dev.htod_sync_copy(s.plain(&format!("{p}mlp.gate.weight"))?)?,
                    bias: dev.htod_sync_copy(s.plain32(&format!("{p}mlp.gate.e_score_correction_bias"))?)?,
                    g_tr, u_tr, d_tr,
                    suh_g: dev.htod_sync_copy(&m.suh_g)?, svh_g: dev.htod_sync_copy(&m.svh_g)?,
                    suh_u: dev.htod_sync_copy(&m.suh_u)?, svh_u: dev.htod_sync_copy(&m.svh_u)?,
                    suh_d: dev.htod_sync_copy(&m.suh_d)?, svh_d: dev.htod_sync_copy(&m.svh_d)?,
                    g_words, u_words: g_words, d_words, bpb: m.bpb, offs_g, offs_d,
                    scale: c.pack_router_scale(l), mi_l, el,
                    tier_layer,
                    tier_offs_g: None,
                    tier_offs_u: None,
                    tier_offs_d: None,
                })
            } else {
                // dense MLP: the staged quad under each name is whole (world 1) or already
                // column/row-sliced to this rank (world > 1) — staging made that decision
                GpuMlp::Dense {
                    gate: s.quad(&format!("{p}mlp.gate_proj"))?.upload(dev)?,
                    up: s.quad(&format!("{p}mlp.up_proj"))?.upload(dev)?,
                    down: s.quad(&format!("{p}mlp.down_proj"))?.upload(dev)?,
                }
            };
            Ok(GpuLayer {
                kind: c.attn[l], nh_l, kv_l, k_off, v_off,
                in_norm: dev.htod_sync_copy(s.plain(&format!("{p}input_layernorm.weight"))?)?,
                post_norm: dev.htod_sync_copy(s.plain(&format!("{p}post_attention_layernorm.weight"))?)?,
                q, k, v, o, sink, idx, mlp, kc, vc, slots,
            })
        }
    }

}

/// Exact estimator of VRAM allocated AFTER `BlobTierManager::try_init` on discrete GPUs
/// (`pf_ws` + `step_ws` + optional `--prefix-cache` SWA snapshots + optional DSpark drafter
/// + CUDA graph pool + NVIDIA driver GPU MMU overhead for pinned L2 Host RAM).
#[allow(clippy::too_many_arguments)]
fn discrete_post_tier_vram_reserve(
    c: &NaiveConfig,
    n_layers: usize,
    max_pos: usize,
    n_slots: usize,
    shard: &super::shard::Shard,
    kv_nvfp4: bool,
    total_moe_bytes: u64,
    model_dir: &str,
) -> Option<u64> {
    if crate::memwatch::is_integrated_uma() {
        return None;
    }
    let cli_args: Vec<String> = std::env::args().collect();
    let chunk: usize = crate::opt_or_arg(&cli_args, "--prefill-chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(super::super::serve::PREFILL_CHUNK)
        .clamp(1, MAX_PREFILL_ROWS);
    let pf_ws = ws_bytes(c, chunk, max_pos, 0) as u64;
    let m_ws = n_slots.min(MAX_ROWS).max(8);
    let step_ws = ws_bytes(c, m_ws, max_pos, 0) as u64;
    let prefix_on = super::super::serve::prefix_flag(&cli_args);
    let mut prefix_bytes = 0u64;
    if prefix_on {
        let k_u16 = if kv_nvfp4 { (c.head_dim * 9) / 32 } else { c.head_dim };
        let v_u16 = if kv_nvfp4 { (c.v_head_dim * 9) / 32 } else { c.v_head_dim };
        for l in 0..n_layers.min(c.num_layers) {
            if c.attn[l] == AttnKind::Swa {
                let kv = shard.kv_heads(c.num_heads, c.kv_heads(l)).map_or(1, |(_, k)| k);
                prefix_bytes = prefix_bytes.saturating_add(
                    ((kv * c.sliding_window * (k_u16 + v_u16) * n_slots) as u64) * 2,
                );
            }
        }
    }
    let spec_on = super::super::serve::spec_cfg(&cli_args, model_dir).is_some();
    let spec_bytes = if spec_on { 1536u64 << 20 } else { 0 };
    // DecodeStep + CUDA graph pool + ~1.5% NVIDIA driver GPU MMU tables for large pinned L2 slabs.
    let graphs_and_mmu = (1536u64 << 20).saturating_add((total_moe_bytes / 64).min(3u64 << 30));
    Some(
        pf_ws
            .saturating_add(step_ws)
            .saturating_add(prefix_bytes)
            .saturating_add(spec_bytes)
            .saturating_add(graphs_and_mmu),
    )
}
