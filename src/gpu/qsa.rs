//! qwen4_exp QSA sparse-attention indexer, host side: `QsaIn` and the `qsa_*` methods. Gated by `qsa_enabled(kv_stride)`;
//! off, the engine is the pre-indexer engine byte for byte. Map: `mod.rs`.

use super::*;

// ===================== qwen4_exp QSA sparse-attention indexer (host side) =====================
// Kernels + reference notes: kernels/gpu_batch.cu, "qwen4_exp QSA". Everything here is gated by
// `qsa_enabled(kv_stride)` — off, the engine is the pre-indexer engine byte for byte.

/// Per-row histogram bins for exact 2-launch histogram-guided fused `QSA Score + Top-K`
/// (`qsa_score_pooled_mr_hist_{bf16,q8}` + `qsa_topk_hist_b`, matching `QSA_HIST_BINS` in CUDA).
pub const QSA_HIST_BINS: usize = 256;

/// Per-call indexer inputs for `full_attn_batch`: the layer's indexer, its raw-key cache
/// (`[kv_slots][QSA_RAW_RING][hd_idx]` bf16 ring for main layers; `[kv_slots][stride][hd_idx]`
/// flat bf16 for the MTP.0 head), its unconditional pooled block-key plane (`pool_ptr`, plus
/// `pool_sc_ptr != 0` when `QsaIdxDtype::Q8`), and the LOGICAL positions + verify rank->column tables.
pub struct QsaIn<'a> {
    pub idx: &'a GpuIndexer,
    pub keys_ptr: u64,
    /// Unconditional pooled-key cache plane `[kv_slots][stride/ratio][hd_idx]` (BF16 if `pool_sc_ptr == 0`,
    /// symmetric INT8 if `pool_sc_ptr != 0`; `0` = legacy MTP.0 unpooled path).
    pub pool_ptr: u64,
    /// Per-block f32 scale plane `[kv_slots][stride/ratio]` for `QsaIdxDtype::Q8` (`0` for BF16/off).
    pub pool_sc_ptr: u64,
    /// True for main layers (compact 4096-row raw ring + unconditional pooled plane); false for MTP.0.
    pub compact_ring: bool,
    pub logical_ptr: u64,
    pub path_ptr: u64,
    pub cps_ptr: u64,
}

impl GpuModel {
    /// Visible-token count up to which the indexer selects EVERY block (dense attention is exact):
    /// indexer_budget + compress_ratio - 1. Also the row pitch of the selection lists.
    pub fn qsa_limit(&self) -> usize { self.cfg.indexer_budget + self.cfg.indexer_compress_ratio - 1 }

    /// Whether the indexer is live at this context length. A query can only lose blocks once it sees
    /// more than `qsa_limit()` tokens, so a shorter `kv_stride` is served dense (bit-identical to the
    /// pre-indexer engine, CUDA graphs included). --q4-dense-attn=1 forces dense at any length —
    /// an A/B escape, NOT the reference model past the limit. The sparse kernels read a bf16 KV cache.
    pub fn qsa_enabled(&self, kv_stride: usize) -> bool {
        if !self.cfg.has_indexer() || kv_stride <= self.qsa_limit() { return false; }
        if crate::opts::var(crate::opt!("q4-dense-attn")).is_ok() { return false; }
        // k8v4 is served by gqa_attn_sel_splitk_k8v4 (decode/verify) and by the bf16 dequant
        // mirror/scratch (prefill); SealKV is served by gqa_attn_sel_splitk_sealkv_{k4v2,k2v2}[_gq]
        // (decode/verify) and by dequant_kv_sealkv_{k4v2,k2v2}_b (prefill).
        assert!(!(self.kv_quant || self.kv_tq || self.kv_k8v8),
                "qwen4_exp QSA sparse attention reads a bf16, k8v4, nvfp4, or sealkv KV cache: use --kv-cache bf16|k8v4|nvfp4|sealkv|sealkv-k4v2|sealkv-k2v2 (or --max-seq-len <= {})", self.qsa_limit());
        true
    }

    /// Elements of the MTP head's K buffer: its KV heads, plus (QSA live) the head's raw-key cache
    /// `[kv_stride][hd_idx]` appended at the end — see `qsa_in_mtp`.
    pub fn mtp_kc_elems(&self, kv_stride: usize) -> usize {
        let base = self.mtp_kv_heads() * kv_stride * self.cfg.head_dim;
        let head_has_indexer = self.mtp.as_ref().map_or(false, |m| m.fa.indexer.is_some());
        if head_has_indexer && self.qsa_enabled(kv_stride) { base + kv_stride * self.cfg.indexer_head_dim } else { base }
    }

    /// The device `QsaParams` block (layout mirrors the kernel struct: 4 pointers, eps, 7 ints).
    pub(super) fn qsa_params(dev: &Arc<CudaDevice>, cfg: &crate::qwen::Config, cos_t: u64, sin_t: u64, kw: u64, qw: u64)
                  -> cudarc::driver::CudaSlice<u8> {
        let (hd, heads, ratio) = (cfg.indexer_head_dim, cfg.indexer_n_heads, cfg.indexer_compress_ratio);
        assert!(hd % 32 == 0 && hd <= 128, "qwen4_exp QSA: indexer_head_dim {hd} must be a multiple of 32 <= 128");
        assert!((1..=8).contains(&heads), "qwen4_exp QSA: indexer_n_heads {heads} must be 1..=8");
        assert!((1..=8).contains(&ratio), "qwen4_exp QSA: indexer_compress_ratio {ratio} must be 1..=8");
        assert!(cfg.rotary_dim <= hd && cfg.rotary_dim % 2 == 0, "qwen4_exp QSA: rotary_dim {} vs indexer_head_dim {hd}", cfg.rotary_dim);
        let mut b = Vec::with_capacity(64);
        for p in [cos_t, sin_t, kw, qw] { b.extend_from_slice(&p.to_le_bytes()); }
        b.extend_from_slice(&(cfg.rms_eps as f32).to_le_bytes());
        for v in [hd, heads, cfg.rotary_dim, ratio, cfg.indexer_budget / ratio, cfg.indexer_budget + ratio - 1, 0] {
            b.extend_from_slice(&(v as i32).to_le_bytes());
        }
        b.extend_from_slice(&0u64.to_le_bytes()); // VIS-3 QsaParams.mr: no per-slot mrope on this engine
        dev.htod_sync_copy(&b).expect("QsaParams upload")
    }

    /// Resolved QSA pooled-plane dtype (`--qsa-idx-dtype auto|bf16|q8`):
    /// `auto` picks `Q8` under `--kv-cache nvfp4` (higher SNR and 4x smaller than legacy FP8 raw keys)
    /// and `Bf16` (0-ULP bit-exact, 4.9x smaller than legacy) otherwise.
    pub fn qsa_idx_dtype(&self) -> QsaIdxDtype {
        match crate::opts::var(crate::opt!("qsa-idx-dtype")).ok().as_deref() {
            Some(v) if v.eq_ignore_ascii_case("q8") => QsaIdxDtype::Q8,
            Some(v) if v.eq_ignore_ascii_case("bf16") => QsaIdxDtype::Bf16,
            _ => if self.kv_nvfp4 { QsaIdxDtype::Q8 } else { QsaIdxDtype::Bf16 },
        }
    }

    /// Bytes per pooled QSA block entry (`256 B` BF16 or `128 B` Q8 at `indexer_head_dim = 128`).
    #[inline]
    pub fn qsa_pool_blk_bytes(&self) -> usize {
        match self.qsa_idx_dtype() {
            QsaIdxDtype::Bf16 => self.cfg.indexer_head_dim * 2,
            QsaIdxDtype::Q8 => self.cfg.indexer_head_dim,
        }
    }

    /// Bytes per raw BF16 QSA key row inside the 4096-row raw ring.
    #[inline]
    pub fn qsa_raw_row_bytes(&self) -> usize {
        self.cfg.indexer_head_dim * 2
    }

    /// Whether exact 4-stage in-register fused `QSA Score + Top-K` is active (`--qsa-fused-topk on`).
    pub fn qsa_fused_topk_enabled(&self) -> bool {
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        if self.cfg.indexer_budget / ratio > 512 {
            return false;
        }
        crate::opts::var(crate::opt!("qsa-fused-topk"))
            .map_or(true, |v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    }

    /// Indexer inputs of main layer `li` (None when the layer has no indexer or QSA is off).
    pub(crate) fn qsa_in<'a>(&'a self, state: &BatchGpuState, fa: &'a GpuFullAttn, li: usize, kv_stride: usize,
                             logical_ptr: u64, path_ptr: u64, cps_ptr: u64) -> Option<QsaIn<'a>> {
        if !self.qsa_enabled(kv_stride) { return None; }
        let idx = fa.indexer.as_ref()?;
        let keys = state.qsa_keys.get(li).and_then(|k| k.as_ref()).expect("qwen4_exp QSA: raw-key ring missing for a full-attention layer");
        let (pool_ptr, pool_sc_ptr) = match state.qsa_idx_dtype {
            QsaIdxDtype::Bf16 => {
                let p = state.qsa_pool.get(li).and_then(|p| p.as_ref()).expect("qwen4_exp QSA: BF16 pooled plane missing");
                (d(p), 0u64)
            }
            QsaIdxDtype::Q8 => {
                let p = state.qsa_pool_q8.get(li).and_then(|p| p.as_ref()).expect("qwen4_exp QSA: Q8 pooled plane missing");
                let sc = state.qsa_pool_sc.get(li).and_then(|s| s.as_ref()).expect("qwen4_exp QSA: Q8 scale plane missing");
                (*p.device_ptr() as u64, d(sc))
            }
        };
        Some(QsaIn { idx, keys_ptr: d(keys), pool_ptr, pool_sc_ptr, compact_ring: true, logical_ptr, path_ptr, cps_ptr })
    }

    /// Save the `pos % ratio` partial-block raw keys of `slot` into `state.qsa_ckpt_tail` so
    /// rewinds to `prompt_ckpt_slot` after `> QSA_RAW_RING` generated tokens stay 100% bit-exact.
    pub fn save_qsa_ckpt_tail(&self, state: &mut BatchGpuState, slot: usize, pos: usize) {
        if slot >= state.qsa_ckpt_tail_len.len() { return; }
        state.qsa_ckpt_tail_len[slot] = pos;
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        let rem = pos % ratio;
        if rem == 0 { return; }
        debug_assert!(rem <= QSA_CKPT_TAIL_CAP && QSA_RAW_RING % ratio == 0);
        let row_b = self.qsa_raw_row_bytes();
        let start_rcol = (pos - rem) & (QSA_RAW_RING - 1);
        let copy_b = rem * row_b;
        let stream = self.stream.stream;
        for (qk_opt, tail_opt) in state.qsa_keys.iter().zip(state.qsa_ckpt_tail.iter()) {
            if let (Some(qk), Some(tail)) = (qk_opt.as_ref(), tail_opt.as_ref()) {
                let src = *qk.device_ptr() + ((slot * QSA_RAW_RING + start_rcol) * row_b) as u64;
                let dst = *tail.device_ptr() + (slot * QSA_CKPT_TAIL_CAP * row_b) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)
                        .expect("save_qsa_ckpt_tail dtod");
                }
            }
        }
    }

    /// Restore the saved `pos % ratio` partial-block raw keys from `src_slot`'s `qsa_ckpt_tail`
    /// back into `dst_slot`'s 4096-row raw ring before resuming suffix prefill at `pos`.
    pub fn restore_qsa_ckpt_tail(&self, state: &BatchGpuState, src_slot: usize, dst_slot: usize, pos: usize) {
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        let rem = pos % ratio;
        if rem == 0 { return; }
        if src_slot >= state.qsa_ckpt_tail_len.len() || state.qsa_ckpt_tail_len[src_slot] != pos {
            return;
        }
        let row_b = self.qsa_raw_row_bytes();
        let start_rcol = (pos - rem) & (QSA_RAW_RING - 1);
        let copy_b = rem * row_b;
        let stream = self.stream.stream;
        for (qk_opt, tail_opt) in state.qsa_keys.iter().zip(state.qsa_ckpt_tail.iter()) {
            if let (Some(qk), Some(tail)) = (qk_opt.as_ref(), tail_opt.as_ref()) {
                let src = *tail.device_ptr() + (src_slot * QSA_CKPT_TAIL_CAP * row_b) as u64;
                let dst = *qk.device_ptr() + ((dst_slot * QSA_RAW_RING + start_rcol) * row_b) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)
                        .expect("restore_qsa_ckpt_tail dtod");
                }
            }
        }
    }

    /// Copy the `pos % ratio` partial-block raw keys across an active-lane VMM alias fork
    /// (`from_ckpt == true` reads `src_slot`'s `qsa_ckpt_tail`; `false` reads `src_slot`'s live ring)
    /// into BOTH `dst_slot`'s live ring and `dst_slot`'s `qsa_ckpt_tail`.
    pub fn copy_qsa_fork_tail(&self, state: &mut BatchGpuState, src_slot: usize, dst_slot: usize, pos: usize, from_ckpt: bool) {
        if dst_slot >= state.qsa_ckpt_tail_len.len() { return; }
        state.qsa_ckpt_tail_len[dst_slot] = pos;
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        let rem = pos % ratio;
        if rem == 0 { return; }
        let row_b = self.qsa_raw_row_bytes();
        let start_rcol = (pos - rem) & (QSA_RAW_RING - 1);
        let copy_b = rem * row_b;
        let stream = self.stream.stream;
        let use_tail = from_ckpt && src_slot < state.qsa_ckpt_tail_len.len() && state.qsa_ckpt_tail_len[src_slot] == pos;
        for (qk_opt, tail_opt) in state.qsa_keys.iter().zip(state.qsa_ckpt_tail.iter()) {
            if let (Some(qk), Some(tail)) = (qk_opt.as_ref(), tail_opt.as_ref()) {
                let src = if use_tail {
                    *tail.device_ptr() + (src_slot * QSA_CKPT_TAIL_CAP * row_b) as u64
                } else {
                    *qk.device_ptr() + ((src_slot * QSA_RAW_RING + start_rcol) * row_b) as u64
                };
                let dst_ring = *qk.device_ptr() + ((dst_slot * QSA_RAW_RING + start_rcol) * row_b) as u64;
                let dst_tail = *tail.device_ptr() + (dst_slot * QSA_CKPT_TAIL_CAP * row_b) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst_ring, src, copy_b, stream)
                        .expect("copy_qsa_fork_tail ring dtod");
                    cudarc::driver::result::memcpy_dtod_async(dst_tail, src, copy_b, stream)
                        .expect("copy_qsa_fork_tail ckpt dtod");
                }
            }
        }
    }

    /// Refresh pooled block keys covering raw positions `[pos_lo, pos_hi)` in `slot` from the 4096-row raw ring.
    pub(crate) fn qsa_pool_refresh_range(&self, state: &BatchGpuState, li: usize, slot: usize, kv_stride: usize, pos_lo: usize, pos_hi: usize) {
        let ratio = self.cfg.indexer_compress_ratio;
        let j0 = pos_lo / ratio;
        let j1 = pos_hi / ratio;
        if j1 <= j0 { return; }
        let Some(keys_buf) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) else { return; };
        let Some(idx) = self.layers.get(li).and_then(|l| l.fa.as_ref()).and_then(|fa| fa.indexer.as_ref()) else { return; };
        let hdx = self.cfg.indexer_head_dim;
        let nblk_plane = kv_stride / ratio;
        let keys_slot = *keys_buf.device_ptr() as u64 + (slot * QSA_RAW_RING * hdx * 2) as u64;
        match state.qsa_idx_dtype {
            QsaIdxDtype::Bf16 => {
                let Some(pool_buf) = state.qsa_pool.get(li).and_then(|o| o.as_ref()) else { return; };
                let pool_slot = *pool_buf.device_ptr() as u64 + (slot * nblk_plane * hdx * 2) as u64;
                blaunch!(self, "qsa_pool_range_ring_bf16_b", ((j1 - j0).div_ceil(8) as u32, 1, 1), (256, 1, 1), 0,
                    (pool_slot, 0u64, keys_slot, d(&idx.params), j0 as i32, j1 as i32, -1i32));
            }
            QsaIdxDtype::Q8 => {
                let Some(pool_buf) = state.qsa_pool_q8.get(li).and_then(|o| o.as_ref()) else { return; };
                let Some(sc_buf) = state.qsa_pool_sc.get(li).and_then(|o| o.as_ref()) else { return; };
                let pool_slot = *pool_buf.device_ptr() as u64 + (slot * nblk_plane * hdx) as u64;
                let sc_slot = *sc_buf.device_ptr() as u64 + (slot * nblk_plane * 4) as u64;
                blaunch!(self, "qsa_pool_range_ring_q8_b", ((j1 - j0).div_ceil(8) as u32, 1, 1), (256, 1, 1), 0,
                    (pool_slot, sc_slot, keys_slot, d(&idx.params), j0 as i32, j1 as i32, -1i32));
            }
        }
    }

    /// Indexer inputs of the MTP head: uses explicit `mtp_qsa_ptr` when non-zero (contiguous multi-slot
    /// slab), or falls back to the tail of `mtp_kc_ptr` (`mtp_kc_elems`) for legacy single-slot callers.
    pub(crate) fn qsa_in_mtp_at<'a>(&self, fa: &'a GpuFullAttn, mtp_kc_ptr: u64, mtp_qsa_ptr: u64,
                                    kv_stride: usize, logical_ptr: u64) -> Option<QsaIn<'a>> {
        if !self.qsa_enabled(kv_stride) { return None; }
        let idx = fa.indexer.as_ref()?;
        let keys_ptr = if mtp_qsa_ptr != 0 {
            mtp_qsa_ptr
        } else {
            mtp_kc_ptr + (self.mtp_kv_heads() * kv_stride * self.cfg.head_dim * 2) as u64
        };
        Some(QsaIn { idx, keys_ptr, pool_ptr: 0, pool_sc_ptr: 0, compact_ring: false, logical_ptr, path_ptr: 0, cps_ptr: 0 })
    }

    /// Legacy single-slot helper (tail of `mtp_kc_ptr`).
    pub(crate) fn qsa_in_mtp<'a>(&self, fa: &'a GpuFullAttn, mtp_kc_ptr: u64, kv_stride: usize, logical_ptr: u64) -> Option<QsaIn<'a>> {
        self.qsa_in_mtp_at(fa, mtp_kc_ptr, 0, kv_stride, logical_ptr)
    }

    /// index_qk_proj on `batch` columns → `[qk_dim, batch]` bf16 (heads*hd q | raw key), and the q
    /// heads normed (q_layernorm) + roped in place at the columns' positions (`cos`/`sin` [batch][rdim]).
    pub(super) fn qsa_qk(&self, pool: &mut Pool, idx: &GpuIndexer, hidden: &B, cos: &S, sin: &S, batch: usize) -> (B, usize) {
        let cfg = &self.cfg;
        let (hdx, heads) = (cfg.indexer_head_dim, cfg.indexer_n_heads);
        let qk_dim = (heads + 1) * hdx;
        let mut qk = pool.get_bf16(qk_dim * batch);
        self.gemm_act(&idx.qk_proj, hidden, &mut qk, cfg.hidden_size, qk_dim, batch);
        blaunch!(self, "rmsnorm_rope_b", ((batch*heads) as u32,1,1), (hdx as u32,1,1), (hdx*4) as u32,
            (d(&qk), d(&idx.q_norm), d(cos), d(sin), heads as i32, hdx as i32, cfg.rotary_dim as i32, batch as i32,
             fbits(cfg.rms_eps), 0i32, qk_dim as i32));
        (qk, qk_dim)
    }

    /// Decode / verify selection: writes the columns' raw keys at (slot_ids[b], pos[b]), updates
    /// completed pooled block keys, scores every visible block (exact in-register fused Score+Top-K
    /// when `--qsa-fused-topk on`, or pooled multi-row + radix top-k), and returns
    /// `(sel [batch][sel_max] i32, pos_sel [batch] = nsel-1)`, pool-owned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_select_cols(&self, pool: &mut Pool, idx: &GpuIndexer, hidden: &B, keys_ptr: u64, pool_ptr: u64, pool_sc_ptr: u64,
                                  compact_ring: bool, stride: usize, pos_ptr: u64, logical_ptr: u64, slot_ids_ptr: u64,
                                  path_ptr: u64, cps_ptr: u64, cos: &S, sin: &S, batch: usize, max_pc: usize,
                                  hidraft_stage: Option<(u64, usize)>) -> (S, S) {
        let cfg = &self.cfg;
        let (hdx, heads, ratio) = (cfg.indexer_head_dim, cfg.indexer_n_heads, cfg.indexer_compress_ratio);
        let (qk, qk_dim) = self.qsa_qk(pool, idx, hidden, cos, sin, batch);
        let eff_logical = if logical_ptr != 0 { logical_ptr } else { pos_ptr };
        let sel_max = self.qsa_limit();
        let sel = pool.get(batch * sel_max);
        let pos_sel = pool.get(batch);

        if compact_ring && pool_ptr != 0 {
            let is_q8 = pool_sc_ptr != 0;
            let nblk_plane = (stride / ratio).max(1);
            let geom: u64 = pack_qsa_geom(stride, qk_dim, nblk_plane);
            // 1. Write raw keys into the 4096-row ring.
            blaunch!(self, "qsa_key_write_ring_b", grid(batch * hdx), (256, 1, 1), 0,
                (keys_ptr, d(&qk), pos_ptr, slot_ids_ptr, stride as i32, 0i32, qk_dim as i32, (heads * hdx) as i32, hdx as i32, batch as i32));
            // 2. Update any completed linear-path blocks directly into the pooled plane
            //    (auto-updates decode, single chain, AND multi-lane Forest chains; branching
            //    SpecTree siblings are skipped and refreshed on commit by `compact_kv`).
            let upd_k = if is_q8 { "qsa_pool_update_ring_q8_b" } else { "qsa_pool_update_ring_bf16_b" };
            blaunch!(self, upd_k, (batch.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0,
                (pool_ptr, pool_sc_ptr, keys_ptr, eff_logical, slot_ids_ptr, path_ptr, cps_ptr,
                 d(&idx.params), geom as i64, batch as i32));

            let dump_on = crate::opts::var(crate::opt!("qsa-dump")).is_ok();
            let use_fused = self.qsa_fused_topk_enabled();
            let nr_max = batch.min(8);
            let scores = pool.get(batch * nblk_plane);
            if use_fused {
                // Exact 2-launch histogram-guided fused Score + Top-K (100% multi-row qsa_pool reuse,
                // 0 overflow rescans, 5x less Top-K score read traffic via single vectorized float4 pass!).
                let hist_words = batch * QSA_HIST_BINS;
                let hist_g = pool.get(hist_words);
                unsafe {
                    cudarc::driver::sys::cuMemsetD32Async(
                        *hist_g.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                        0,
                        hist_words,
                        self.stream.stream,
                    );
                }
                let smem = (nr_max * heads * hdx * 4 + nr_max * QSA_HIST_BINS * 4) as u32;
                let geom_m = (geom & !0xFFFFFu64) | (batch as u64 & 0xFFFFFu64);
                let score_k = if is_q8 { "qsa_score_pooled_mr_hist_q8" } else { "qsa_score_pooled_mr_hist_bf16" };
                blaunch!(self, score_k, (192u32, batch.div_ceil(8) as u32, 1), (256, 1, 1), smem,
                    (d(&scores), d(&hist_g), d(&qk), pool_ptr, pool_sc_ptr, keys_ptr, eff_logical,
                     slot_ids_ptr, path_ptr, cps_ptr, d(&idx.params), geom_m as i64));
                if let Some((stage_ptr, stage_ps)) = hidraft_stage {
                    blaunch!(self, "hidraft_record_qsa_pages_b",
                        (batch as u32, stage_ps.div_ceil(8).max(1) as u32, 1), (256, 1, 1), 0,
                        (d(&scores), eff_logical, stage_ptr,
                         batch as i32, nblk_plane as i32, stage_ps as i32, ratio as i32));
                }
                blaunch!(self, "qsa_topk_hist_b", (batch as u32, 1, 1), (1024, 1, 1), 0,
                    (d(&sel), d(&pos_sel), d(&scores), d(&hist_g), eff_logical, path_ptr, cps_ptr,
                     d(&idx.params), nblk_plane as i32));
                if dump_on { for b in 0..batch { self.qsa_dump_scores("cols", &scores, nblk_plane, b); } }
                pool.release(hist_g, hist_words);
            } else {
                // Non-fused escape path (`--qsa-fused-topk off`): pooled multi-row + 5-pass qsa_topk_b.
                let smem = (nr_max * heads * hdx * 4) as u32;
                let score_k = if is_q8 { "qsa_score_pooled_mr_ext_q8" } else { "qsa_score_pooled_mr_ext_bf16" };
                blaunch!(self, score_k, (192u32, batch.div_ceil(8) as u32, 1), (256, 1, 1), smem,
                    (d(&scores), d(&qk), pool_ptr, pool_sc_ptr, keys_ptr, eff_logical,
                     slot_ids_ptr, path_ptr, cps_ptr, d(&idx.params), geom as i64, batch as i32));
                if let Some((stage_ptr, stage_ps)) = hidraft_stage {
                    blaunch!(self, "hidraft_record_qsa_pages_b",
                        (batch as u32, stage_ps.div_ceil(8).max(1) as u32, 1), (256, 1, 1), 0,
                        (d(&scores), eff_logical, stage_ptr,
                         batch as i32, nblk_plane as i32, stage_ps as i32, ratio as i32));
                }
                blaunch!(self, "qsa_topk_b", (batch as u32, 1, 1), (1024, 1, 1), 0,
                    (d(&sel), d(&pos_sel), d(&scores), eff_logical, path_ptr, cps_ptr, d(&idx.params), nblk_plane as i32, 0i32));
                if dump_on { for b in 0..batch { self.qsa_dump_scores("cols", &scores, nblk_plane, b); } }
            }
            pool.release(scores, batch * nblk_plane);
            pool.release_bf16(qk, qk_dim * batch);
            if dump_on { self.qsa_dump("cols", keys_ptr, &sel, &pos_sel, batch, None); }
            return (sel, pos_sel);
        }

        // Legacy unpooled flat-key path (MTP.0 draft head only).
        blaunch!(self, "qsa_key_write_b", grid(batch * hdx), (256, 1, 1), 0,
            (keys_ptr, d(&qk), pos_ptr, slot_ids_ptr, stride as i32, 0i32, qk_dim as i32, (heads * hdx) as i32, hdx as i32, batch as i32));
        let nblk_stride = (max_pc / ratio).max(1);
        let scores = pool.get(batch * nblk_stride);
        let geom: u64 = pack_qsa_geom(stride, qk_dim, nblk_stride);
        let nblk_blocks = nblk_stride.div_ceil(8);
        let max_gx = ((device_sm_count() * 4).div_ceil(batch.max(1))).max(16);
        let gx = nblk_blocks.min(max_gx) as u32;
        blaunch!(self, "qsa_score_b", (gx, batch as u32, 1), (256, 1, 1), 0,
            (d(&scores), d(&qk), keys_ptr, eff_logical, slot_ids_ptr, path_ptr, cps_ptr, d(&idx.params), geom as i64));
        if let Some((stage_ptr, stage_ps)) = hidraft_stage {
            blaunch!(self, "hidraft_record_qsa_pages_b",
                (batch as u32, stage_ps.div_ceil(8).max(1) as u32, 1), (256, 1, 1), 0,
                (d(&scores), eff_logical, stage_ptr,
                 batch as i32, nblk_stride as i32, stage_ps as i32, ratio as i32));
        }
        blaunch!(self, "qsa_topk_b", (batch as u32, 1, 1), (1024, 1, 1), 0,
            (d(&sel), d(&pos_sel), d(&scores), eff_logical, path_ptr, cps_ptr, d(&idx.params), nblk_stride as i32, 0i32));
        if crate::opts::var(crate::opt!("qsa-dump")).is_ok() { for b in 0..batch { self.qsa_dump_scores("cols", &scores, nblk_stride, b); } }
        pool.release(scores, batch * nblk_stride);
        pool.release_bf16(qk, qk_dim * batch);
        if crate::opts::var(crate::opt!("qsa-dump")).is_ok() { self.qsa_dump("cols", keys_ptr, &sel, &pos_sel, batch, None); }
        (sel, pos_sel)
    }

    fn qsa_dump_scores(&self, tag: &str, scores: &S, row_stride: usize, row: usize) {
        self.sync_stream();
        let mut h = vec![0f32; row_stride];
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut h, *scores.device_ptr() + (row * row_stride * 4) as u64).unwrap(); }
        eprintln!("[qsa-scores] {tag} col={row} scores={:?}", h);
    }

    /// --qsa-dump=1: print the selection lists (validation against the HF reference; syncs).
    fn qsa_dump(&self, tag: &str, keys_ptr: u64, sel: &S, pos_sel: &S, n: usize, only: Option<usize>) {
        self.sync_stream();
        let sel_max = self.qsa_limit();
        let mut hs = vec![0i32; n * sel_max]; let mut hp = vec![0i32; n];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut hs, *sel.device_ptr()).unwrap();
            cudarc::driver::result::memcpy_dtoh_sync(&mut hp, *pos_sel.device_ptr()).unwrap();
        }
        for b in 0..n {
            if only.map_or(false, |o| o != b) { continue; }
            let ns = (hp[b] + 1) as usize;
            let row = &hs[b * sel_max..b * sel_max + ns];
            eprintln!("[qsa-dump] {tag} keys={keys_ptr:#x} col={b} nsel={ns} sel={:?}", row);
        }
    }

    /// Prefill selection for a chain of `n` tokens at positions pos_start.. into ONE slot (`keys_ptr`
    /// = that slot's raw-key ring base, `pool_ptr` = that slot's pooled block-key plane base):
    /// newly completed blocks are pooled directly from `qk` (plus `<= ratio-1` boundary rows from the
    /// raw ring), trailing `min(n, QSA_RAW_RING)` raw keys are saved into the ring, and every query
    /// is scored directly against the pooled plane.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_select_prefill(&self, pool: &mut Pool, idx: &GpuIndexer, hidden: &B, keys_ptr: u64, pool_ptr: u64, pool_sc_ptr: u64,
                                     compact_ring: bool, stride: usize, pos_start: usize, n: usize, cos: &S, sin: &S) -> Option<(S, S, bool)> {
        let cfg = &self.cfg;
        let (hdx, heads, ratio) = (cfg.indexer_head_dim, cfg.indexer_n_heads, cfg.indexer_compress_ratio);
        let timing = crate::opts::var(crate::opt!("qsa-time")).is_ok();
        let t0 = std::time::Instant::now();
        let (qk, qk_dim) = self.qsa_qk(pool, idx, hidden, cos, sin, n);
        let is_q8 = pool_sc_ptr != 0;
        let use_pool_plane = compact_ring && pool_ptr != 0;
        if use_pool_plane {
            // 1. Pool all newly completed blocks directly from L2-hot `qk` (+ partial boundary block
            //    from `keys_ptr` ring) — handles arbitrary chunk lengths `n` (even `n > 4096`) cleanly!
            let j0 = pos_start / ratio;
            let j1 = (pos_start + n) / ratio;
            if j1 > j0 {
                let kname = if is_q8 { "qsa_pool_range_prefill_q8_b" } else { "qsa_pool_range_prefill_bf16_b" };
                blaunch!(self, kname, ((j1 - j0).div_ceil(8) as u32, 1, 1), (256, 1, 1), 0,
                    (pool_ptr, pool_sc_ptr, keys_ptr, d(&qk), d(&idx.params),
                     pos_start as i32, n as i32, qk_dim as i32, (heads * hdx) as i32, -1i32));
            }
            // 2. Write only the trailing `min(n, QSA_RAW_RING)` raw keys into the ring (zero wrap race!).
            let tail_off = n.saturating_sub(QSA_RAW_RING);
            let n_write = n - tail_off;
            if n_write > 0 {
                blaunch!(self, "qsa_key_write_ring_b", grid(n_write * hdx), (256, 1, 1), 0,
                    (keys_ptr, d(&qk) + (tail_off * qk_dim * 2) as u64, 0u64, 0u64,
                     stride as i32, (pos_start + tail_off) as i32, qk_dim as i32, (heads * hdx) as i32, hdx as i32, n_write as i32));
            }
        } else {
            // Legacy flat raw-key path (MTP.0 draft head only).
            blaunch!(self, "qsa_key_write_b", grid(n * hdx), (256, 1, 1), 0,
                (keys_ptr, d(&qk), 0u64, 0u64, stride as i32, pos_start as i32, qk_dim as i32, (heads * hdx) as i32, hdx as i32, n as i32));
        }
        if pos_start + n <= self.qsa_limit() {
            // Every query of this window sees at most `limit` tokens: the indexer would select every
            // block. Raw keys (and pooled plane) are cached (later windows need them); dense attention runs.
            pool.release_bf16(qk, qk_dim * n);
            return None;
        }
        let sel_max = self.qsa_limit();
        let sel = pool.get(n * sel_max);
        let pos_sel = pool.get(n);
        let mut adindex_grouped = false;
        let nblk = (pos_start + n) / ratio;
        if nblk == 0 {
            // Every query sees fewer than `ratio` tokens: tail ranks only, no scores read.
            blaunch!(self, "qsa_topk_b", (n as u32,1,1), (1024,1,1), 0,
                (d(&sel), d(&pos_sel), d(&pos_sel), 0u64, 0u64, 0u64, d(&idx.params), 1i32, pos_start as i32));
        } else {
            let adindex_mode: u8 = {
                static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
                *MODE.get_or_init(|| match crate::opts::var(crate::opt!("qsa-adindex")).ok().as_deref() {
                    Some(v) if v.eq_ignore_ascii_case("off") => 0,
                    Some(v) if v.eq_ignore_ascii_case("on") => 2,
                    _ => 1, // auto
                })
            };
            let k_budget = cfg.indexer_budget / ratio;
            let dump_on = crate::opts::var(crate::opt!("qsa-dump")).is_ok();
            let can_adindex = !dump_on
                && crate::opts::var(crate::opt!("qsa-scalar")).is_err()
                && heads <= 4 && hdx <= 128 && k_budget <= 512
                && match adindex_mode {
                    2 => nblk > k_budget,
                    _ => false,
                };
            let scalar = crate::opts::var(crate::opt!("qsa-scalar")).is_ok();
            let use_tc_fused = !scalar
                && hdx == 128
                && heads <= 4
                && crate::opts::var(crate::opt!("qsa-tc-fused")).map_or(true, |v| v != "0");
            // Direct Q8 TC prefill reads Q8 pooled keys without any BF16 dequant buffer!
            let direct_q8_tc = use_pool_plane && is_q8 && use_tc_fused && !can_adindex;
            let blocks_tmp = if use_pool_plane && (!is_q8 || direct_q8_tc) {
                None
            } else if use_pool_plane && is_q8 {
                let b = pool.get_bf16(nblk * hdx);
                blaunch!(self, "qsa_dequant_q8_b", grid(nblk * hdx), (256, 1, 1), 0,
                    (d(&b), pool_ptr, pool_sc_ptr, nblk as i32, hdx as i32));
                Some(b)
            } else {
                let b = pool.get_bf16(nblk * hdx);
                blaunch!(self, "qsa_block_keys_b", (nblk.div_ceil(8) as u32,1,1), (256,1,1), 0,
                    (d(&b), keys_ptr, d(&idx.params), nblk as i32, -1i32));
                Some(b)
            };
            let blocks_ptr = match &blocks_tmp {
                Some(b) => d(b),
                None => pool_ptr,
            };
            if timing { self.sync_stream(); eprintln!("[qsa-time] prefill n={n} pos_start={pos_start}: qk+keys+blocks {:.2} ms", t0.elapsed().as_secs_f32()*1e3); }
            if can_adindex {
                let gsz: usize = 16;
                let n_groups = n.div_ceil(gsz);
                blaunch!(self, "qsa_adindex_fused_topk_b", (n_groups as u32, 1, 1), (256, 1, 1), 0,
                    (d(&sel), d(&pos_sel), d(&qk), blocks_ptr, d(&idx.params),
                     pos_start as i32, n as i32, nblk as i32, qk_dim as i32, gsz as i32));
                if let Some(b) = blocks_tmp { pool.release_bf16(b, nblk * hdx); }
                adindex_grouped = true;
            } else {
            const QCH: usize = 256;
            const QT: usize = 8; // QSA_PF_QT
            let qch = if use_tc_fused {
                let target_q = (1_572_864 / nblk.max(1)).clamp(48, 240);
                if n >= 48 { ((target_q / 48) * 48).max(48).min(n) } else { n }
            } else {
                n.min(QCH)
            };
            let scores = pool.get(qch * nblk);
            let gbuf = if scalar || use_tc_fused { None } else { Some(pool.get(heads * qch * nblk)) };
            let smem = (QT * heads * hdx * 4) as u32;
            for t0 in (0..n).step_by(qch) {
                let nch = (n - t0).min(qch);
                if direct_q8_tc {
                    blaunch!(self, "qsa_score_tc_fused_q8_b",
                        (nblk.div_ceil(256) as u32, nch.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                        (d(&scores), d(&qk) + (t0 * qk_dim * 2) as u64, pool_ptr, pool_sc_ptr, d(&idx.params),
                         (pos_start + t0) as i32, nch as i32, nblk as i32, qk_dim as i32));
                } else if use_tc_fused {
                    blaunch!(self, "qsa_score_tc_fused_b",
                        (nblk.div_ceil(256) as u32, nch.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                        (d(&scores), d(&qk) + (t0 * qk_dim * 2) as u64, blocks_ptr, d(&idx.params),
                         (pos_start + t0) as i32, nch as i32, nblk as i32, qk_dim as i32));
                } else if let Some(g) = &gbuf {
                    use cudarc::cublas::sys::{cudaDataType, cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t as OP};
                    let alpha: f32 = 1.0 / (hdx as f32).sqrt();
                    if crate::numerics::numerics_bitwise() {
                        use cudarc::cublaslt::sys as ltsys;
                        crate::numerics::cublaslt_gemm_canonical(
                            self.stream.stream,
                            OP::CUBLAS_OP_T, OP::CUBLAS_OP_N,
                            nblk as i32, nch as i32, hdx as i32,
                            alpha,
                            blocks_ptr, ltsys::cudaDataType_t::CUDA_R_16BF, hdx as i64, 0,
                            d(&qk) + (t0 * qk_dim * 2) as u64, ltsys::cudaDataType_t::CUDA_R_16BF, qk_dim as i64, hdx as i64,
                            0.0,
                            *g.device_ptr() as u64, ltsys::cudaDataType_t::CUDA_R_32F, nblk as i64, (nch * nblk) as i64,
                            heads as i32, ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        ).expect("canonical qsa score GEMM");
                    } else {
                        let zero: f32 = 0.0;
                        unsafe {
                            cudarc::cublas::result::gemm_strided_batched_ex(
                                *self.blas.handle(),
                                OP::CUBLAS_OP_T, OP::CUBLAS_OP_N,
                                nblk as i32, nch as i32, hdx as i32,
                                &alpha as *const f32 as *const _,
                                blocks_ptr as *const _, cudaDataType::CUDA_R_16BF, hdx as i32, 0i64,
                                (d(&qk) + (t0 * qk_dim * 2) as u64) as *const _, cudaDataType::CUDA_R_16BF, qk_dim as i32, hdx as i64,
                                &zero as *const f32 as *const _,
                                *g.device_ptr() as *mut _, cudaDataType::CUDA_R_32F, nblk as i32, (nch * nblk) as i64,
                                heads as i32, cublasComputeType_t::CUBLAS_COMPUTE_32F, cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                            ).expect("qsa score GEMM");
                        }
                    }
                    blaunch!(self, "qsa_score_combine_b", grid(nch * nblk), (256,1,1), 0,
                        (d(&scores), d(g), d(&idx.params), (pos_start + t0) as i32, nch as i32, nblk as i32));
                } else {
                    blaunch!(self, "qsa_score_prefill_b", (nblk.div_ceil(256) as u32, nch.div_ceil(QT) as u32, 1), (256,1,1), smem,
                        (d(&scores), d(&qk) + (t0 * qk_dim * 2) as u64, blocks_ptr, d(&idx.params),
                         (pos_start + t0) as i32, nch as i32, nblk as i32, qk_dim as i32));
                }
                blaunch!(self, "qsa_topk_b", (nch as u32,1,1), (1024,1,1), 0,
                    (d(&sel) + (t0 * sel_max * 4) as u64, d(&pos_sel) + (t0 * 4) as u64, d(&scores), 0u64, 0u64, 0u64,
                     d(&idx.params), nblk as i32, (pos_start + t0) as i32));
                if dump_on && t0 + nch == n { self.qsa_dump_scores("prefill", &scores, nblk, nch - 1); }
            }
            pool.release(scores, qch * nblk);
            if let Some(g) = gbuf { pool.release(g, heads * qch * nblk); }
            if let Some(b) = blocks_tmp { pool.release_bf16(b, nblk * hdx); }
            }
        }
        pool.release_bf16(qk, qk_dim * n);
        if timing { self.sync_stream(); eprintln!("[qsa-time] prefill n={n}: scores+topk done at {:.2} ms", t0.elapsed().as_secs_f32()*1e3); }
        if crate::opts::var(crate::opt!("qsa-dump")).is_ok() { self.qsa_dump("prefill", keys_ptr, &sel, &pos_sel, n, Some(n - 1)); }
        Some((sel, pos_sel, adindex_grouped))
    }

    pub(crate) fn qsa_release(&self, pool: &mut Pool, sel: S, pos_sel: S, n: usize) {
        pool.release(sel, n * self.qsa_limit());
        pool.release(pos_sel, n);
    }

    /// Causal prefill attention over per-query selection lists (`gqa_attn_sel_prefill_tc` on BF16
    /// Tensor Cores for `hd == 256, gqa <= 16`, with `--qsa-scalar` / `--qsa-sel-v1` escapes);
    /// `kc/vc` are the slot's bases, `q` packed `[n][nh*hd]`, out `attn` `[n][nh*hd]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_attn_prefill_ptrs(&self, attn: &mut B, q: &B, kc_ptr: u64, vc_ptr: u64, stride: usize,
                                        nh: usize, nkv: usize, hd: usize, scale: f32, n: usize, sel_ptr: u64, pos_sel_ptr: u64) {
        let nh_packed = pack_nh(nh, hd, nkv);
        let use_tc = hd == 256 && nkv > 0 && (nh / nkv) <= 16
            && crate::opts::var(crate::opt!("qsa-scalar")).is_err()
            && crate::opts::var(crate::opt!("qsa-sel-v1")).is_err();
        if use_tc {
            blaunch!(self, "gqa_attn_sel_prefill_tc", ((n * nkv) as u32, 1, 1), (128, 1, 1), 0,
                (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale), n as i32, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
        } else if hd <= 256 && crate::opts::var(crate::opt!("qsa-sel-v1")).is_err() {
            // v2: K/V rows fetched once per 4-head group, 4 keys in flight (bit-identical to v1).
            let ngroups = (nh / nkv).div_ceil(4);
            blaunch!(self, "gqa_attn_sel_prefill2", ((n.div_ceil(8) * nkv * ngroups) as u32,1,1), (256,1,1), 0,
                (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale), n as i32, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
        } else {
        blaunch!(self, "gqa_attn_sel_prefill", ((n.div_ceil(8) * nh) as u32,1,1), (256,1,1), 0,
            (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale), n as i32, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
        }
    }

    /// Whether direct on-the-fly quantized QSA prefill (`k8v4` / `SealKV`) can bypass `kv_mirror`
    /// and the `>32K` O(L^2) BF16 `kdq`/`vdq` full-cache dequant.
    pub(crate) fn can_qsa_direct_tc(&self, nh: usize, nkv: usize, hd: usize) -> bool {
        hd == 256 && nkv > 0 && (nh / nkv) <= 16
            && crate::opts::var(crate::opt!("qsa-scalar")).is_err()
            && crate::opts::var(crate::opt!("qsa-sel-v1")).is_err()
    }

    /// Whether true ADIndex G=8 shared-bank tiled QSA prefill (`8x` KV reuse) applies.
    pub(crate) fn can_qsa_g8_tc(&self, nh: usize, nkv: usize, hd: usize, n: usize, adindex_grouped: bool) -> bool {
        adindex_grouped && n >= 8 && hd == 256 && nkv > 0 && (nh / nkv) <= 8
            && self.cfg.indexer_compress_ratio <= 8
            && crate::opts::var(crate::opt!("qsa-scalar")).is_err()
            && crate::opts::var(crate::opt!("qsa-sel-v1")).is_err()
    }

    /// True ADIndex G=8 shared-bank BF16 QSA Tensor-Core prefill (`8x` KV reuse).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_attn_prefill_g8_ptrs(&self, attn: &mut B, q: &B, kc_ptr: u64, vc_ptr: u64, stride: usize,
                                           nh: usize, nkv: usize, hd: usize, scale: f32, n: usize, pos_start: usize,
                                           sel_ptr: u64, pos_sel_ptr: u64) {
        let nh_packed = pack_nh(nh, hd, nkv);
        let pos_ratio = ((pos_start as i64) << 16) | (self.cfg.indexer_compress_ratio as i64);
        blaunch!(self, "gqa_attn_sel_prefill_tc_g8", ((n.div_ceil(8) * nkv) as u32, 1, 1), (512, 1, 1), 0,
            (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale),
             n as i32, pos_ratio, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
    }

    /// Direct on-the-fly packed-KV QSA Tensor-Core prefill (zero `kv_mirror`, zero `kdq`/`vdq`):
    /// k8v4 or nvfp4, dispatched on `self.kv_nvfp4`. Uses the 8-query shared-bank `_g8` kernel
    /// whenever `ADIndex G=16` is active (`8x` KV reuse!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_attn_prefill_direct_tc_ptrs(&self, attn: &mut B, q: &B, kc_ptr: u64, vc_ptr: u64, stride: usize,
                                                  nh: usize, nkv: usize, hd: usize, scale: f32, n: usize, pos_start: usize,
                                                  sel_ptr: u64, pos_sel_ptr: u64, adindex_grouped: bool) {
        let nh_packed = pack_nh(nh, hd, nkv);
        if self.can_qsa_g8_tc(nh, nkv, hd, n, adindex_grouped) {
            let pos_ratio = ((pos_start as i64) << 16) | (self.cfg.indexer_compress_ratio as i64);
            blaunch!(self, if self.kv_nvfp4 { "gqa_attn_sel_prefill_tc_nvfp4_g8" } else { "gqa_attn_sel_prefill_tc_k8v4_g8" }, ((n.div_ceil(8) * nkv) as u32, 1, 1), (512, 1, 1), 0,
                (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale),
                 n as i32, pos_ratio, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
        } else {
            blaunch!(self, if self.kv_nvfp4 { "gqa_attn_sel_prefill_tc_nvfp4" } else { "gqa_attn_sel_prefill_tc_k8v4" }, ((n * nkv) as u32, 1, 1), (128, 1, 1), 0,
                (d(attn), d(q), kc_ptr, vc_ptr, stride as i32, nh_packed, fbits(scale), n as i32, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32));
        }
    }

    /// Direct on-the-fly `SealKV` QSA Tensor-Core prefill (zero `kv_mirror`, zero `kdq`/`vdq`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_attn_prefill_sealkv_ptrs(&self, attn: &mut B, q: &B, desc_ptr: u64, slot: usize,
                                               nh: usize, nkv: usize, hd: usize, scale: f32, n: usize, sel_ptr: u64, pos_sel_ptr: u64, seal_end: usize) {
        let nh_packed = pack_nh(nh, hd, nkv);
        let kname = if self.sealkv_mixed() { "gqa_attn_sel_prefill_tc_sealkv_mixed" }
            else if self.kv_sealkv_k2v2 { "gqa_attn_sel_prefill_tc_sealkv_k2v2" }
            else { "gqa_attn_sel_prefill_tc_sealkv_k4v2" };
        blaunch!(self, kname, ((n * nkv) as u32, 1, 1), (128, 1, 1), 0,
            (d(attn), d(q), desc_ptr, slot as i32, nh_packed, fbits(scale), n as i32, sel_ptr, pos_sel_ptr, self.qsa_limit() as i32, seal_end as i32));
    }
}

#[cfg(test)]
mod qsa_adindex_tests {
    use super::*;

    #[test]
    fn qsa_adindex_fused_topk_exact_and_needle_recall() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = ["qsa_score_prefill_b", "qsa_topk_b", "qsa_adindex_fused_topk_b"];
        dev.load_ptx(ptx, "gpu_batch_qsa_adindex_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_qsa_adindex_t", n).unwrap();

        let (hd, heads, ratio, topk) = (128usize, 4usize, 4usize, 512usize);
        let sel_max = topk * ratio + ratio - 1; // 2051
        let qk_dim = (heads + 1) * hd;
        let pos_start = 10_000usize; // 2500+ blocks (> topk=512 -> exercises multi-tile streaming!)
        let n = 32usize;             // 2 ADIndex G=16 groups
        let mut adindex_grouped = false;
        let nblk = (pos_start + n) / ratio; // 2508 blocks = 5 streaming tiles!

        // Upload minimal QsaParams (cos/sin/kw/qw unused by score+topk).
        let mut pb = Vec::with_capacity(64);
        for _ in 0..4 { pb.extend_from_slice(&0u64.to_le_bytes()); }
        pb.extend_from_slice(&1e-6f32.to_le_bytes());
        for v in [hd, heads, 64, ratio, topk, sel_max, 0] {
            pb.extend_from_slice(&(v as i32).to_le_bytes());
        }
        pb.extend_from_slice(&0u64.to_le_bytes());
        let params_d = dev.htod_sync_copy(&pb).unwrap();

        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };
        let mut qk_h = vec![bf16::from_f32(0.0); n * qk_dim];
        let mut blk_h = vec![bf16::from_f32(0.0); nblk * hd];
        for x in qk_h.iter_mut() { *x = bf16::from_f32(next_f() * 0.5); }
        for x in blk_h.iter_mut() { *x = bf16::from_f32(next_f() * 0.5); }

        // Plant a high-salience "needle" block at j = 777 specifically matching query qq = 5 (group 0)
        // and another needle block at j = 1888 specifically matching query qq = 29 (group 1)!
        let needle0 = 777usize;
        let needle1 = 1888usize;
        for d_i in 0..hd {
            let v0 = if d_i % 2 == 0 { 2.0f32 } else { -2.0f32 };
            let v1 = if d_i % 3 == 0 { 2.0f32 } else { -1.5f32 };
            blk_h[needle0 * hd + d_i] = bf16::from_f32(v0);
            blk_h[needle1 * hd + d_i] = bf16::from_f32(v1);
            for h in 0..heads {
                qk_h[5 * qk_dim + h * hd + d_i] = bf16::from_f32(v0);
                qk_h[29 * qk_dim + h * hd + d_i] = bf16::from_f32(v1);
            }
        }
        let qk_d = dev.htod_sync_copy(&qk_h).unwrap();
        let blk_d = dev.htod_sync_copy(&blk_h).unwrap();

        // 1. Reference path: qsa_score_prefill_b + qsa_topk_b.
        let scores_d = dev.alloc_zeros::<f32>(n * nblk).unwrap();
        let sel_ref_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
        let pos_ref_d = dev.alloc_zeros::<i32>(n).unwrap();
        let smem = (8 * heads * hd * 4) as u32;
        unsafe {
            f("qsa_score_prefill_b").launch(
                LaunchConfig { grid_dim: (nblk.div_ceil(256) as u32, n.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                (*scores_d.device_ptr() as u64, *qk_d.device_ptr() as u64, *blk_d.device_ptr() as u64,
                 *params_d.device_ptr() as u64, pos_start as i32, n as i32, nblk as i32, qk_dim as i32),
            ).unwrap();
            f("qsa_topk_b").launch(
                LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                (*sel_ref_d.device_ptr() as u64, *pos_ref_d.device_ptr() as u64, *scores_d.device_ptr() as u64,
                 0u64, 0u64, 0u64, *params_d.device_ptr() as u64, nblk as i32, pos_start as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let sel_ref = dev.dtoh_sync_copy(&sel_ref_d).unwrap();
        let pos_ref = dev.dtoh_sync_copy(&pos_ref_d).unwrap();

        // 2. AttnEx exact streaming (`group_sz = 1`) — MUST be 100% BIT-IDENTICAL to reference!
        let sel_g1_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
        let pos_g1_d = dev.alloc_zeros::<i32>(n).unwrap();
        unsafe {
            f("qsa_adindex_fused_topk_b").launch(
                LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*sel_g1_d.device_ptr() as u64, *pos_g1_d.device_ptr() as u64, *qk_d.device_ptr() as u64,
                 *blk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                 pos_start as i32, n as i32, nblk as i32, qk_dim as i32, 1i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let sel_g1 = dev.dtoh_sync_copy(&sel_g1_d).unwrap();
        let pos_g1 = dev.dtoh_sync_copy(&pos_g1_d).unwrap();
        assert_eq!(pos_g1, pos_ref, "AttnEx G=1 pos_sel diverged from reference!");
        for t in 0..n {
            let ns = (pos_ref[t] + 1) as usize;
            assert_eq!(
                &sel_g1[t * sel_max..t * sel_max + ns],
                &sel_ref[t * sel_max..t * sel_max + ns],
                "AttnEx G=1 selection list diverged at query t={t}"
            );
        }

        // 3. ADIndex (`group_sz = 16`) — verify strict causality, sortedness, AND 100% needle recall!
        let sel_g16_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
        let pos_g16_d = dev.alloc_zeros::<i32>(n).unwrap();
        unsafe {
            f("qsa_adindex_fused_topk_b").launch(
                LaunchConfig { grid_dim: (n.div_ceil(16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*sel_g16_d.device_ptr() as u64, *pos_g16_d.device_ptr() as u64, *qk_d.device_ptr() as u64,
                 *blk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                 pos_start as i32, n as i32, nblk as i32, qk_dim as i32, 16i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let sel_g16 = dev.dtoh_sync_copy(&sel_g16_d).unwrap();
        let pos_g16 = dev.dtoh_sync_copy(&pos_g16_d).unwrap();
        for t in 0..n {
            let pc = (pos_start + t + 1) as i32;
            let ns = (pos_g16[t] + 1) as usize;
            assert!(ns <= sel_max && ns >= (topk - 4) * ratio, "query {t} nsel={ns} out of expected range");
            let row = &sel_g16[t * sel_max..t * sel_max + ns];
            assert!(row.windows(2).all(|w| w[0] < w[1]), "query {t} selection not strictly ascending");
            assert!(*row.last().unwrap() < pc, "query {t} violated causality (max={} >= pc={pc})", row.last().unwrap());
        }
        // Planted needles MUST be selected for their target queries (100% NIAH recall!).
        let r5 = &sel_g16[5 * sel_max..5 * sel_max + (pos_g16[5] + 1) as usize];
        let r29 = &sel_g16[29 * sel_max..29 * sel_max + (pos_g16[29] + 1) as usize];
        assert!(r5.contains(&((needle0 * ratio) as i32)), "ADIndex G=16 missed planted needle0!");
        assert!(r29.contains(&((needle1 * ratio) as i32)), "ADIndex G=16 missed planted needle1!");
        crate::reprintln!("[qsa-adindex test] G=1 BIT-EXACT PASS (32x2508 blks), G=16 causal+sorted+100% NIAH needle recall PASS!");
    }

    #[test]
    fn qsa_direct_tc_k8v4_and_sealkv_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "write_kv_prefill_k8v4", "dequant_kv_k8v4", "dequant_kv_q4",
            "gqa_attn_sel_prefill_tc", "gqa_attn_sel_prefill_tc_k8v4",
            "write_kv_prefill_sealkv_b", "sealkv_seal_blocks_k4v2_b", "sealkv_seal_blocks_k2v2_b",
            "dequant_kv_sealkv_k4v2_b", "dequant_kv_sealkv_k2v2_b",
            "gqa_attn_sel_prefill_tc_sealkv_k4v2", "gqa_attn_sel_prefill_tc_sealkv_k2v2",
        ];
        dev.load_ptx(ptx, "gpu_batch_qsa_direct_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_qsa_direct_t", n).unwrap();

        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let nh_packed = pack_nh(nh, hd, nkv);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let seq_len = 240usize; // covers SealKV sink [0..32), sealed [32..192), and tail [192..240)
        let n_q = 8usize;
        let sel_max = 96usize;

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };

        let q_h: Vec<bf16> = (0..n_q * nh * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();
        let k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();

        // Build per-query selection lists that span sink (<32), sealed (32..192), and tail (192..240).
        let mut sel_h = vec![-1i32; n_q * sel_max];
        let mut pos_sel_h = vec![0i32; n_q];
        for q_i in 0..n_q {
            let mut list = Vec::new();
            for t in (0..32).step_by(3) { list.push(t as i32); }
            for t in (32 + q_i..192).step_by(4) { list.push(t as i32); }
            for t in (192..232 + q_i).step_by(2) { list.push(t as i32); }
            assert!(list.len() <= sel_max);
            for (j, &pos) in list.iter().enumerate() { sel_h[q_i * sel_max + j] = pos; }
            pos_sel_h[q_i] = (list.len() - 1) as i32;
        }

        let q_d = dev.htod_sync_copy(&q_h).unwrap();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let sel_d = dev.htod_sync_copy(&sel_h).unwrap();
        let pos_sel_d = dev.htod_sync_copy(&pos_sel_h).unwrap();

        // --- 1. k8v4 direct TC vs dequant + BF16 TC reference ---
        let stride = seq_len + 16;
        let kc_k8 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 20).unwrap();
        let vc_q4 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 12).unwrap();
        let kdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let vdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let out_ref_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
        let out_dir_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
        unsafe {
            let g = ((seq_len * nkv * (hd / 16)).div_ceil(256) as u32, 1, 1);
            f("write_kv_prefill_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            f("dequant_kv_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kdq_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("dequant_kv_q4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*vdq_d.device_ptr() as u64, *vc_q4.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc").launch(
                LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_ref_d.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                 seq_len as i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_k8v4").launch(
                LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_dir_d.device_ptr() as u64, *q_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64,
                 stride as i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let o_ref = dev.dtoh_sync_copy(&out_ref_d).unwrap();
        let o_dir = dev.dtoh_sync_copy(&out_dir_d).unwrap();
        let max_k8v4 = o_ref.iter().zip(&o_dir).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        assert!(max_k8v4 <= 1e-4, "gqa_attn_sel_prefill_tc_k8v4 max diff {max_k8v4} > 1e-4");

        // --- 2. SealKV k4v2 and k2v2 direct TC vs dequant + BF16 TC reference ---
        let lut_h = crate::ergo::model::kv::build_sealkv_lut1024_f16();
        let lut_d = dev.htod_sync_copy(&lut_h).unwrap();
        let nsub = hd / 128;
        let seal_end = 192usize; // 10 sealed blocks of 16 tokens: [32..192)
        let first_blk = 0usize;
        let num_blks = (seal_end - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
        let max_blocks = 16usize;
        let end_d = dev.htod_sync_copy(&[seal_end as i32]).unwrap();

        for (is_k2, seal_k, dq_k, tc_k, blk_bytes) in [
            (false, "sealkv_seal_blocks_k4v2_b", "dequant_kv_sealkv_k4v2_b", "gqa_attn_sel_prefill_tc_sealkv_k4v2", SEALKV_K4V2_BLK_BYTES),
            (true,  "sealkv_seal_blocks_k2v2_b", "dequant_kv_sealkv_k2v2_b", "gqa_attn_sel_prefill_tc_sealkv_k2v2", SEALKV_K2V2_BLK_BYTES),
        ] {
            let k_sink = dev.alloc_zeros::<bf16>(nkv * SEALKV_SINK_CAP * hd).unwrap();
            let v_sink = dev.alloc_zeros::<bf16>(nkv * SEALKV_SINK_CAP * hd).unwrap();
            let k_tail = dev.alloc_zeros::<bf16>(nkv * SEALKV_TAIL_CAP * hd).unwrap();
            let v_tail = dev.alloc_zeros::<bf16>(nkv * SEALKV_TAIL_CAP * hd).unwrap();
            let sealed = dev.alloc_zeros::<u8>(nkv * max_blocks * nsub * blk_bytes).unwrap();
            let desc_h: [u64; 8] = [
                *k_sink.device_ptr() as u64, *v_sink.device_ptr() as u64,
                *k_tail.device_ptr() as u64, *v_tail.device_ptr() as u64,
                *sealed.device_ptr() as u64, *end_d.device_ptr() as u64,
                *lut_d.device_ptr() as u64, max_blocks as u64,
            ];
            let desc_d = dev.htod_sync_copy(&desc_h).unwrap();
            let out_sref_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
            let out_sdir_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
            unsafe {
                f("write_kv_prefill_sealkv_b").launch(
                    LaunchConfig { grid_dim: ((seq_len * nkv * nsub) as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                     0i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
                ).unwrap();
                f(seal_k).launch(
                    LaunchConfig { grid_dim: (num_blks as u32, (nkv * nsub) as u32, 32u32), block_dim: (64, 1, 1), shared_mem_bytes: 0 },
                    (*desc_d.device_ptr() as u64, 0i32, nkv as i32, hd as i32, first_blk as i32, num_blks as i32),
                ).unwrap();
                f(dq_k).launch(
                    LaunchConfig { grid_dim: ((seq_len.div_ceil(4) * nkv * nsub) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64, *desc_d.device_ptr() as u64,
                     0i32, nkv as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32, seal_end as i32),
                ).unwrap();
                f("gqa_attn_sel_prefill_tc").launch(
                    LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*out_sref_d.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                     seq_len as i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
                f(tc_k).launch(
                    LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*out_sdir_d.device_ptr() as u64, *q_d.device_ptr() as u64, *desc_d.device_ptr() as u64,
                     0i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32, seal_end as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let sr = dev.dtoh_sync_copy(&out_sref_d).unwrap();
            let sd = dev.dtoh_sync_copy(&out_sdir_d).unwrap();
            let max_d = sr.iter().zip(&sd).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
            assert!(max_d <= 0.015, "{tc_k} (k2={is_k2}) max diff {max_d} > 0.015");
            crate::reprintln!("[qsa-direct-tc test] {tc_k}: max_diff={max_d:.6} PASS!");
        }
        crate::reprintln!("[qsa-direct-tc test] gqa_attn_sel_prefill_tc_k8v4: max_diff={max_k8v4:.6} PASS!");
    }

    #[test]
    fn qsa_direct_tc_nvfp4_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "write_kv_prefill_nvfp4", "write_kv_b_nvfp4", "dequant_kv_nvfp4",
            "gqa_attn_sel_prefill_tc", "gqa_attn_sel_prefill_tc_nvfp4",
        ];
        dev.load_ptx(ptx, "gpu_batch_qsa_nvfp4_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_qsa_nvfp4_t", n).unwrap();

        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let nh_packed = pack_nh(nh, hd, nkv);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let seq_len = 240usize;
        let n_q = 8usize;
        let sel_max = 96usize;
        let stride = seq_len + 16;

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };
        let q_h: Vec<bf16> = (0..n_q * nh * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();
        let mut k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.2)).collect();
        for (i, x) in [6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                       -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0].iter().enumerate() {
            k_h[i] = bf16::from_f32(*x);
        }
        let mut sel_h = vec![-1i32; n_q * sel_max];
        let mut pos_sel_h = vec![0i32; n_q];
        for q_i in 0..n_q {
            let mut list = Vec::new();
            for t in (0..32).step_by(3) { list.push(t as i32); }
            for t in (32 + q_i..192).step_by(4) { list.push(t as i32); }
            for t in (192..232 + q_i).step_by(2) { list.push(t as i32); }
            assert!(list.len() <= sel_max);
            for (j, &pos) in list.iter().enumerate() { sel_h[q_i * sel_max + j] = pos; }
            pos_sel_h[q_i] = (list.len() - 1) as i32;
        }
        let q_d = dev.htod_sync_copy(&q_h).unwrap();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let sel_d = dev.htod_sync_copy(&sel_h).unwrap();
        let pos_sel_d = dev.htod_sync_copy(&pos_sel_h).unwrap();

        let kdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let vdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let row_bytes = hd / 2 + hd / 16;
        let kc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let vc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let out_nref_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
        let out_ndir_d = dev.alloc_zeros::<bf16>(n_q * nh * hd).unwrap();
        unsafe {
            let g = ((seq_len * nkv * (hd / 16)).div_ceil(256) as u32, 1, 1);
            f("write_kv_prefill_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            for (dq, cache) in [(&kdq_d, &kc_nv), (&vdq_d, &vc_nv)] {
                f("dequant_kv_nvfp4").launch(
                    LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*dq.device_ptr() as u64, *cache.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
                ).unwrap();
            }
            f("gqa_attn_sel_prefill_tc").launch(
                LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_nref_d.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                 seq_len as i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_nvfp4").launch(
                LaunchConfig { grid_dim: ((n_q * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_ndir_d.device_ptr() as u64, *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                 stride as i32, nh_packed, fbits(scale), n_q as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let nr = dev.dtoh_sync_copy(&out_nref_d).unwrap();
        let nd = dev.dtoh_sync_copy(&out_ndir_d).unwrap();
        let max_nv = nr.iter().zip(&nd).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_nv, 0.0, "gqa_attn_sel_prefill_tc_nvfp4 max diff {max_nv} != 0");

        fn e4m3_val(b: u8) -> f32 {
            let (sign, exp, man) = ((b >> 7) as i32, ((b >> 3) & 0xF) as i32, (b & 7) as f32);
            let v = if exp == 0 { man / 8.0 * 2f32.powi(-6) }
                    else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
            if sign == 1 { -v } else { v }
        }
        fn f32_to_e4m3(x: f32) -> u8 {
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for b in 0u8..=0x7E {
                let err = (e4m3_val(b) - x).abs();
                if err < best_err || (err == best_err && b % 2 == 0 && best % 2 == 1) {
                    best = b; best_err = err;
                }
            }
            best
        }
        fn e2m1_code(x: f32) -> u8 {
            let a = x.abs();
            let mag = (a > 0.25) as u8 + (a >= 0.75) as u8 + (a > 1.25) as u8
                + (a >= 1.75) as u8 + (a > 2.5) as u8 + (a >= 3.5) as u8 + (a > 5.0) as u8;
            mag | if x < 0.0 && mag != 0 { 8 } else { 0 }
        }
        let kc_host = dev.dtoh_sync_copy(&kc_nv).unwrap();
        assert_eq!(&kc_host[0..8], &[0x07, 0x22, 0x44, 0x66, 0xA0, 0xCA, 0xEC, 0xFE],
                   "nvfp4 tie codes (ties-to-even) regressed");
        assert_eq!(kc_host[hd / 2], 0x38, "nvfp4 tie-block scale != e4m3(1.0)");
        for kvh in 0..nkv {
            for t in 0..seq_len {
                let row = &k_h[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                let packed = &kc_host[(kvh * stride + t) * row_bytes..(kvh * stride + t + 1) * row_bytes];
                for blk in 0..hd / 16 {
                    let xs: Vec<f32> = row[blk * 16..blk * 16 + 16].iter().map(|v| v.to_f32()).collect();
                    let amax = xs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let s = if amax > 0.0 { e4m3_val(f32_to_e4m3(amax / 6.0)) } else { 0.0 };
                    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                    assert_eq!(packed[hd / 2 + blk], f32_to_e4m3(amax / 6.0),
                               "nvfp4 scale kvh={kvh} t={t} blk={blk}");
                    for j in 0..8 {
                        let want = e2m1_code(xs[2 * j] * inv_s)
                            | (e2m1_code(xs[2 * j + 1] * inv_s) << 4);
                        assert_eq!(packed[blk * 8 + j], want,
                                   "nvfp4 code kvh={kvh} t={t} blk={blk} j={j}");
                    }
                }
            }
        }

        let kc_b = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let vc_b = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let t_one = 137usize;
        let k_one: Vec<bf16> = (0..nkv * hd).map(|i| k_h[(t_one * nkv) * hd + i]).collect();
        let v_one: Vec<bf16> = (0..nkv * hd).map(|i| v_h[(t_one * nkv) * hd + i]).collect();
        let k_one_d = dev.htod_sync_copy(&k_one).unwrap();
        let v_one_d = dev.htod_sync_copy(&v_one).unwrap();
        let pos_d = dev.htod_sync_copy(&[t_one as i32]).unwrap();
        let slot_d = dev.htod_sync_copy(&[0i32]).unwrap();
        unsafe {
            f("write_kv_b_nvfp4").launch(
                LaunchConfig { grid_dim: ((nkv * (hd / 16)).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_b.device_ptr() as u64, *vc_b.device_ptr() as u64, *k_one_d.device_ptr() as u64, *v_one_d.device_ptr() as u64,
                 *pos_d.device_ptr() as u64, stride as i32, nkv as i32, hd as i32, 1i32, *slot_d.device_ptr() as u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let kc_b_host = dev.dtoh_sync_copy(&kc_b).unwrap();
        let vc_host = dev.dtoh_sync_copy(&vc_nv).unwrap();
        let vc_b_host = dev.dtoh_sync_copy(&vc_b).unwrap();
        for kvh in 0..nkv {
            let at = (kvh * stride + t_one) * row_bytes;
            assert_eq!(&kc_b_host[at..at + row_bytes], &kc_host[at..at + row_bytes],
                       "write_kv_b_nvfp4 K row kvh={kvh} differs from prefill write");
            assert_eq!(&vc_b_host[at..at + row_bytes], &vc_host[at..at + row_bytes],
                       "write_kv_b_nvfp4 V row kvh={kvh} differs from prefill write");
        }
        crate::reprintln!("[qsa-direct-tc test] gqa_attn_sel_prefill_tc_nvfp4: max_diff={max_nv:.6} + quantizer golden + decode-write parity PASS!");
    }

    #[test]
    fn qsa_g8_shared_bank_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "qsa_adindex_fused_topk_b",
            "write_kv_prefill_k8v4", "dequant_kv_k8v4", "dequant_kv_q4",
            "gqa_attn_sel_prefill_tc", "gqa_attn_sel_prefill_tc_k8v4",
            "gqa_attn_sel_prefill_tc_g8", "gqa_attn_sel_prefill_tc_k8v4_g8",
            "write_kv_prefill_nvfp4", "dequant_kv_nvfp4", "gqa_attn_sel_prefill_tc_nvfp4_g8",
        ];
        dev.load_ptx(ptx, "gpu_batch_qsa_g8_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_qsa_g8_t", n).unwrap();

        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let nh_packed = pack_nh(nh, hd, nkv);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let (hdx, heads, ratio, topk) = (128usize, 4usize, 4usize, 512usize);
        let sel_max = topk * ratio + ratio - 1;
        let qk_dim = (heads + 1) * hdx;
        // Deliberately unaligned pos_start=2301 (not divisible by 4 or 8) and n=29 (partial final 8-group!).
        let pos_start = 2301usize;
        let n = 29usize;
        let seq_len = pos_start + n;
        let nblk = seq_len / ratio;

        let mut pb = Vec::with_capacity(64);
        for _ in 0..4 { pb.extend_from_slice(&0u64.to_le_bytes()); }
        pb.extend_from_slice(&1e-6f32.to_le_bytes());
        for v in [hdx, heads, 64, ratio, topk, sel_max, 0] {
            pb.extend_from_slice(&(v as i32).to_le_bytes());
        }
        pb.extend_from_slice(&0u64.to_le_bytes());
        let params_d = dev.htod_sync_copy(&pb).unwrap();

        let mut rng = 0xfeed_cafe_babe_1234u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };

        let qk_h: Vec<bf16> = (0..n * qk_dim).map(|_| bf16::from_f32(next_f() * 0.5)).collect();
        let blk_h: Vec<bf16> = (0..nblk * hdx).map(|_| bf16::from_f32(next_f() * 0.5)).collect();
        let q_h: Vec<bf16> = (0..n * nh * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();

        let qk_d = dev.htod_sync_copy(&qk_h).unwrap();
        let blk_d = dev.htod_sync_copy(&blk_h).unwrap();
        let q_d = dev.htod_sync_copy(&q_h).unwrap();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let sel_d = dev.alloc_zeros::<i32>(n * sel_max).unwrap();
        let pos_sel_d = dev.alloc_zeros::<i32>(n).unwrap();

        // Build ADIndex G=16 selections (same kernel as production!).
        unsafe {
            f("qsa_adindex_fused_topk_b").launch(
                LaunchConfig { grid_dim: (n.div_ceil(16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, *qk_d.device_ptr() as u64,
                 *blk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                 pos_start as i32, n as i32, nblk as i32, qk_dim as i32, 16i32),
            ).unwrap();
        }

        // Write k8v4 cache and also dequant to BF16 cache to test BOTH BF16 _g8 and k8v4 _g8!
        let stride = seq_len + 16;
        let kc_k8 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 20).unwrap();
        let vc_q4 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 12).unwrap();
        let kdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let vdq_d = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let out_bf_ref = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
        let out_bf_g8  = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
        let out_q_ref  = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
        let out_q_g8   = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
        let row_bytes = hd / 2 + hd / 16;
        let kc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let vc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let kdq_nv = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let vdq_nv = dev.alloc_zeros::<bf16>(nkv * seq_len * hd).unwrap();
        let out_bf_nv_g8 = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();
        let out_nv_g8    = dev.alloc_zeros::<bf16>(n * nh * hd).unwrap();

        unsafe {
            let g = ((seq_len * nkv * (hd / 16)).div_ceil(256) as u32, 1, 1);
            f("write_kv_prefill_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            f("dequant_kv_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kdq_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("dequant_kv_q4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*vdq_d.device_ptr() as u64, *vc_q4.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc").launch(
                LaunchConfig { grid_dim: ((n * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_bf_ref.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                 seq_len as i32, nh_packed, fbits(scale), n as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            let pos_ratio = ((pos_start as i64) << 16) | (ratio as i64);
            f("gqa_attn_sel_prefill_tc_g8").launch(
                LaunchConfig { grid_dim: ((n.div_ceil(8) * nkv) as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 },
                (*out_bf_g8.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                 seq_len as i32, nh_packed, fbits(scale), n as i32, pos_ratio,
                 *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_k8v4").launch(
                LaunchConfig { grid_dim: ((n * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                (*out_q_ref.device_ptr() as u64, *q_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64,
                 stride as i32, nh_packed, fbits(scale), n as i32, *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_k8v4_g8").launch(
                LaunchConfig { grid_dim: ((n.div_ceil(8) * nkv) as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 },
                (*out_q_g8.device_ptr() as u64, *q_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64,
                 stride as i32, nh_packed, fbits(scale), n as i32, pos_ratio,
                 *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("write_kv_prefill_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            f("dequant_kv_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kdq_nv.device_ptr() as u64, *kc_nv.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("dequant_kv_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*vdq_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, seq_len as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_g8").launch(
                LaunchConfig { grid_dim: ((n.div_ceil(8) * nkv) as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 },
                (*out_bf_nv_g8.device_ptr() as u64, *q_d.device_ptr() as u64, *kdq_nv.device_ptr() as u64, *vdq_nv.device_ptr() as u64,
                 seq_len as i32, nh_packed, fbits(scale), n as i32, pos_ratio,
                 *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
            f("gqa_attn_sel_prefill_tc_nvfp4_g8").launch(
                LaunchConfig { grid_dim: ((n.div_ceil(8) * nkv) as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 },
                (*out_nv_g8.device_ptr() as u64, *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                 stride as i32, nh_packed, fbits(scale), n as i32, pos_ratio,
                 *sel_d.device_ptr() as u64, *pos_sel_d.device_ptr() as u64, sel_max as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let bf_ref = dev.dtoh_sync_copy(&out_bf_ref).unwrap();
        let bf_g8  = dev.dtoh_sync_copy(&out_bf_g8).unwrap();
        let q_ref  = dev.dtoh_sync_copy(&out_q_ref).unwrap();
        let q_g8   = dev.dtoh_sync_copy(&out_q_g8).unwrap();
        let bf_nv_g8 = dev.dtoh_sync_copy(&out_bf_nv_g8).unwrap();
        let nv_g8    = dev.dtoh_sync_copy(&out_nv_g8).unwrap();
        let d_bf = bf_ref.iter().zip(&bf_g8).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        let d_q  = q_ref.iter().zip(&q_g8).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        let d_nv = nv_g8.iter().zip(&bf_nv_g8).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        assert!(d_bf <= 1e-3, "gqa_attn_sel_prefill_tc_g8 max diff {d_bf} > 1e-3");
        assert!(d_q  <= 1e-3, "gqa_attn_sel_prefill_tc_k8v4_g8 max diff {d_q} > 1e-3");
        assert_eq!(d_nv, 0.0, "gqa_attn_sel_prefill_tc_nvfp4_g8 max diff {d_nv} != 0");
        crate::reprintln!("[qsa-g8 test] bf16_g8 max_diff={d_bf:.6}, k8v4_g8 max_diff={d_q:.6}, nvfp4_g8 max_diff={d_nv:.6} (pos_start={pos_start}, n={n}) PASS!");
    }

    #[test]
    fn qsa_sel_splitk_gq_bit_exact() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "write_kv_prefill_k8v4", "dequant_kv_k8v4", "dequant_kv_q4",
            "gqa_attn_sel_splitk", "gqa_attn_sel_splitk_gq",
            "gqa_attn_sel_splitk_k8v4", "gqa_attn_sel_splitk_k8v4_gq",
        ];
        dev.load_ptx(ptx, "gpu_batch_qsa_gq_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_qsa_gq_t", n).unwrap();

        let (nh, nkv, hd, batch) = (16usize, 2usize, 256usize, 4usize);
        let nh_packed = pack_nh(nh, hd, nkv);
        let seq_len = 256usize;
        let stride = seq_len + 16;
        let sel_max = 128usize;
        let ns_grid = 8usize;
        let q_pitch = nh * hd;
        let bs_packed = pack_bs(stride, ns_grid, batch, q_pitch);
        let nw = hd / 32;
        let smem = ((nw * hd + 2 * nw) * 4) as u32;

        let mut rng = 0xabcdef_012345_6789u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };
        let q_h: Vec<bf16> = (0..batch * q_pitch).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let mut sel_h = vec![0i32; batch * sel_max];
        let mut pos_sel_h = vec![0i32; batch];
        for b in 0..batch {
            let cnt = 48 + b * 17;
            for j in 0..cnt { sel_h[b * sel_max + j] = ((j * 2 + b) % seq_len) as i32; }
            pos_sel_h[b] = (cnt - 1) as i32;
        }
        let slot_ids_h = vec![0i32; batch];

        let q_d = dev.htod_sync_copy(&q_h).unwrap();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let sel_d = dev.htod_sync_copy(&sel_h).unwrap();
        let pos_sel_d = dev.htod_sync_copy(&pos_sel_h).unwrap();
        let slot_d = dev.htod_sync_copy(&slot_ids_h).unwrap();

        let kc_k8 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 20).unwrap();
        let vc_q4 = dev.alloc_zeros::<u8>(nkv * stride * (hd / 16) * 12).unwrap();
        let kdq_d = dev.alloc_zeros::<bf16>(nkv * stride * hd).unwrap();
        let vdq_d = dev.alloc_zeros::<bf16>(nkv * stride * hd).unwrap();
        unsafe {
            let g = ((seq_len * nkv * (hd / 16)).div_ceil(256) as u32, 1, 1);
            f("write_kv_prefill_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            f("dequant_kv_k8v4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kdq_d.device_ptr() as u64, *kc_k8.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, stride as i32),
            ).unwrap();
            f("dequant_kv_q4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*vdq_d.device_ptr() as u64, *vc_q4.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, stride as i32),
            ).unwrap();
        }

        let npart = batch * nh * ns_grid;
        for (tag, k_ref, k_gq, kp, vp) in [
            ("bf16", "gqa_attn_sel_splitk", "gqa_attn_sel_splitk_gq", *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64),
            ("k8v4", "gqa_attn_sel_splitk_k8v4", "gqa_attn_sel_splitk_k8v4_gq", *kc_k8.device_ptr() as u64, *vc_q4.device_ptr() as u64),
        ] {
            let pm1 = dev.alloc_zeros::<f32>(npart).unwrap();
            let pl1 = dev.alloc_zeros::<f32>(npart).unwrap();
            let pa1 = dev.alloc_zeros::<f32>(npart * hd).unwrap();
            let pm2 = dev.alloc_zeros::<f32>(npart).unwrap();
            let pl2 = dev.alloc_zeros::<f32>(npart).unwrap();
            let pa2 = dev.alloc_zeros::<f32>(npart * hd).unwrap();
            unsafe {
                f(k_ref).launch(
                    LaunchConfig { grid_dim: ((batch * nh * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*pm1.device_ptr() as u64, *pl1.device_ptr() as u64, *pa1.device_ptr() as u64,
                     *q_d.device_ptr() as u64, kp, vp, *pos_sel_d.device_ptr() as u64,
                     bs_packed, nh_packed, *slot_d.device_ptr() as u64, *sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
                f(k_gq).launch(
                    LaunchConfig { grid_dim: ((batch * nkv * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*pm2.device_ptr() as u64, *pl2.device_ptr() as u64, *pa2.device_ptr() as u64,
                     *q_d.device_ptr() as u64, kp, vp, *pos_sel_d.device_ptr() as u64,
                     bs_packed, nh_packed, *slot_d.device_ptr() as u64, *sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let m1 = dev.dtoh_sync_copy(&pm1).unwrap();
            let m2 = dev.dtoh_sync_copy(&pm2).unwrap();
            let l1 = dev.dtoh_sync_copy(&pl1).unwrap();
            let l2 = dev.dtoh_sync_copy(&pl2).unwrap();
            let a1 = dev.dtoh_sync_copy(&pa1).unwrap();
            let a2 = dev.dtoh_sync_copy(&pa2).unwrap();
            assert_eq!(m1, m2, "qsa {tag} _gq out_m not bit-identical!");
            assert_eq!(l1, l2, "qsa {tag} _gq out_l not bit-identical!");
            assert_eq!(a1, a2, "qsa {tag} _gq out_acc not bit-identical!");
            crate::reprintln!("[qsa-gq test] {tag}: BIT-IDENTICAL (0.000000 diff across {npart} partials) PASS!");
        }
    }

    /// Regression test locking in `pack_bs` bit-52..59 `B` unpacking and bit-identical NVFP4
    /// split-K output (per-head vs GQA-packed, dense vs QSA-selected) at BOTH `B = 8` and `B = 32`.
    #[test]
    fn nvfp4_splitk_batch32_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "write_kv_prefill_nvfp4", "dequant_kv_nvfp4",
            "gqa_attn_splitk", "gqa_attn_splitk_nvfp4", "gqa_attn_splitk_nvfp4_gq",
            "gqa_attn_sel_splitk", "gqa_attn_sel_splitk_nvfp4", "gqa_attn_sel_splitk_nvfp4_gq",
        ];
        dev.load_ptx(ptx, "gpu_batch_nvfp4_b32_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_nvfp4_b32_t", n).unwrap();

        let (nh, nkv, hd) = (16usize, 2usize, 256usize);
        let nh_packed = pack_nh(nh, hd, nkv);
        let seq_len = 192usize;
        let stride = seq_len + 16;
        let sel_max = 128usize;
        let ns_grid = 8usize;
        let q_pitch = nh * hd;
        let nw = hd / 32;
        let smem = ((nw * hd + 2 * nw) * 4) as u32;
        let row_bytes = hd / 2 + hd / 16;

        let mut rng = 0x5152_6364_7576_8788u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };
        let k_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let v_h: Vec<bf16> = (0..seq_len * nkv * hd).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
        let k_d = dev.htod_sync_copy(&k_h).unwrap();
        let v_d = dev.htod_sync_copy(&v_h).unwrap();
        let kc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let vc_nv = dev.alloc_zeros::<u8>(nkv * stride * row_bytes).unwrap();
        let kdq_d = dev.alloc_zeros::<bf16>(nkv * stride * hd).unwrap();
        let vdq_d = dev.alloc_zeros::<bf16>(nkv * stride * hd).unwrap();
        unsafe {
            let g = ((seq_len * nkv * (hd / 16)).div_ceil(256) as u32, 1, 1);
            f("write_kv_prefill_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64, *k_d.device_ptr() as u64, *v_d.device_ptr() as u64,
                 stride as i32, nkv as i32, hd as i32, seq_len as i32, 0i32),
            ).unwrap();
            f("dequant_kv_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*kdq_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, stride as i32),
            ).unwrap();
            f("dequant_kv_nvfp4").launch(
                LaunchConfig { grid_dim: g, block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*vdq_d.device_ptr() as u64, *vc_nv.device_ptr() as u64, nkv as i32, stride as i32, hd as i32, seq_len as i32, 0i32, stride as i32),
            ).unwrap();
        }

        for batch in [8usize, 32usize] {
            let bs_packed = pack_bs(stride, ns_grid, batch, q_pitch);
            let q_h: Vec<bf16> = (0..batch * q_pitch).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
            let pos_h: Vec<i32> = (0..batch).map(|b| (64 + (b * 3) % (seq_len - 64)) as i32).collect();
            let mut sel_h = vec![0i32; batch * sel_max];
            let mut pos_sel_h = vec![0i32; batch];
            for b in 0..batch {
                let cnt = 40 + (b % 24) * 3;
                for j in 0..cnt { sel_h[b * sel_max + j] = ((j * 2 + b) % seq_len) as i32; }
                pos_sel_h[b] = (cnt - 1) as i32;
            }
            let slot_d = dev.htod_sync_copy(&vec![0i32; batch]).unwrap();
            let q_d = dev.htod_sync_copy(&q_h).unwrap();
            let pos_d = dev.htod_sync_copy(&pos_h).unwrap();
            let sel_d = dev.htod_sync_copy(&sel_h).unwrap();
            let pos_sel_d = dev.htod_sync_copy(&pos_sel_h).unwrap();
            let npart = batch * nh * ns_grid;

            // 1. Dense split-K: BF16 dequant ref vs nvfp4 per-head vs nvfp4_gq.
            let (pm0, pl0, pa0) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            let (pm1, pl1, pa1) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            let (pm2, pl2, pa2) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            unsafe {
                f("gqa_attn_splitk").launch(
                    LaunchConfig { grid_dim: ((batch * nh * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*pm0.device_ptr() as u64, *pl0.device_ptr() as u64, *pa0.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, 0u64, 0u64),
                ).unwrap();
                f("gqa_attn_splitk_nvfp4").launch(
                    LaunchConfig { grid_dim: ((batch * nh * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*pm1.device_ptr() as u64, *pl1.device_ptr() as u64, *pa1.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, 0u64, 0u64),
                ).unwrap();
                f("gqa_attn_splitk_nvfp4_gq").launch(
                    LaunchConfig { grid_dim: ((batch * nkv * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*pm2.device_ptr() as u64, *pl2.device_ptr() as u64, *pa2.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, 0u64, 0u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let (m0, l0, a0) = (dev.dtoh_sync_copy(&pm0).unwrap(), dev.dtoh_sync_copy(&pl0).unwrap(), dev.dtoh_sync_copy(&pa0).unwrap());
            let (m1, l1, a1) = (dev.dtoh_sync_copy(&pm1).unwrap(), dev.dtoh_sync_copy(&pl1).unwrap(), dev.dtoh_sync_copy(&pa1).unwrap());
            let (m2, l2, a2) = (dev.dtoh_sync_copy(&pm2).unwrap(), dev.dtoh_sync_copy(&pl2).unwrap(), dev.dtoh_sync_copy(&pa2).unwrap());
            assert_eq!(m0, m1, "dense splitk B={batch}: nvfp4 vs bf16_dq out_m mismatch");
            assert_eq!(l0, l1, "dense splitk B={batch}: nvfp4 vs bf16_dq out_l mismatch");
            assert_eq!(a0, a1, "dense splitk B={batch}: nvfp4 vs bf16_dq out_acc mismatch");
            assert_eq!(m1, m2, "dense splitk B={batch}: nvfp4 vs nvfp4_gq out_m mismatch");
            assert_eq!(l1, l2, "dense splitk B={batch}: nvfp4 vs nvfp4_gq out_l mismatch");
            assert_eq!(a1, a2, "dense splitk B={batch}: nvfp4 vs nvfp4_gq out_acc mismatch");

            // 2. QSA-selected split-K: BF16 dequant ref vs nvfp4 per-head vs nvfp4_gq.
            let (sm0, sl0, sa0) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            let (sm1, sl1, sa1) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            let (sm2, sl2, sa2) = (dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart).unwrap(), dev.alloc_zeros::<f32>(npart * hd).unwrap());
            unsafe {
                f("gqa_attn_sel_splitk").launch(
                    LaunchConfig { grid_dim: ((batch * nh * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*sm0.device_ptr() as u64, *sl0.device_ptr() as u64, *sa0.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kdq_d.device_ptr() as u64, *vdq_d.device_ptr() as u64,
                     *pos_sel_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, *sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
                f("gqa_attn_sel_splitk_nvfp4").launch(
                    LaunchConfig { grid_dim: ((batch * nh * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*sm1.device_ptr() as u64, *sl1.device_ptr() as u64, *sa1.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                     *pos_sel_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, *sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
                f("gqa_attn_sel_splitk_nvfp4_gq").launch(
                    LaunchConfig { grid_dim: ((batch * nkv * ns_grid) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: smem },
                    (*sm2.device_ptr() as u64, *sl2.device_ptr() as u64, *sa2.device_ptr() as u64,
                     *q_d.device_ptr() as u64, *kc_nv.device_ptr() as u64, *vc_nv.device_ptr() as u64,
                     *pos_sel_d.device_ptr() as u64, bs_packed, nh_packed, *slot_d.device_ptr() as u64, *sel_d.device_ptr() as u64, sel_max as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let (m0, l0, a0) = (dev.dtoh_sync_copy(&sm0).unwrap(), dev.dtoh_sync_copy(&sl0).unwrap(), dev.dtoh_sync_copy(&sa0).unwrap());
            let (m1, l1, a1) = (dev.dtoh_sync_copy(&sm1).unwrap(), dev.dtoh_sync_copy(&sl1).unwrap(), dev.dtoh_sync_copy(&sa1).unwrap());
            let (m2, l2, a2) = (dev.dtoh_sync_copy(&sm2).unwrap(), dev.dtoh_sync_copy(&sl2).unwrap(), dev.dtoh_sync_copy(&sa2).unwrap());
            assert_eq!(m0, m1, "sel splitk B={batch}: nvfp4 vs bf16_dq out_m mismatch");
            assert_eq!(l0, l1, "sel splitk B={batch}: nvfp4 vs bf16_dq out_l mismatch");
            assert_eq!(a0, a1, "sel splitk B={batch}: nvfp4 vs bf16_dq out_acc mismatch");
            assert_eq!(m1, m2, "sel splitk B={batch}: nvfp4 vs nvfp4_gq out_m mismatch");
            assert_eq!(l1, l2, "sel splitk B={batch}: nvfp4 vs nvfp4_gq out_l mismatch");
            assert_eq!(a1, a2, "sel splitk B={batch}: nvfp4 vs nvfp4_gq out_acc mismatch");
            crate::reprintln!("[nvfp4-splitk test] B={batch}: dense + sel, per-head + _gq BIT-IDENTICAL to BF16 dequant PASS!");
        }
    }

    #[test]
    fn compact_pooled_q8_and_fused_topk_exact_parity() {
        use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let Ok(dev) = CudaDevice::new(0) else {
            eprintln!("skipping compact_pooled_q8_and_fused_topk_exact_parity (no GPU)");
            return;
        };
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let klist = [
            "qsa_key_write_b", "qsa_key_write_ring_b", "qsa_score_b",
            "qsa_compact_ring_b", "qsa_pool_range_ring_bf16_b", "qsa_pool_range_ring_q8_b",
            "qsa_pool_range_prefill_bf16_b", "qsa_pool_range_prefill_q8_b",
            "qsa_pool_update_ring_bf16_b", "qsa_pool_update_ring_q8_b",
            "qsa_score_pooled_mr_ext_bf16", "qsa_score_pooled_mr_ext_q8",
            "qsa_score_pooled_mr_hist_bf16", "qsa_score_pooled_mr_hist_q8",
            "qsa_score_tc_fused_q8_b", "qsa_dequant_q8_b", "qsa_topk_b", "qsa_topk_hist_b",
        ];
        dev.load_ptx(ptx, "qsa_fused_test", &klist).unwrap();
        let f = |n: &str| dev.get_func("qsa_fused_test", n).unwrap();

        let (hdx, heads, rdim, ratio, topk) = (128usize, 4usize, 64usize, 4usize, 512usize);
        let sel_max = topk * ratio + ratio - 1;
        let qk_dim = (heads + 1) * hdx;
        let stride = 65_536usize; // 16,384 blocks (> QSA_RAW_RING=4096 AND > MAX_CAND=8192)
        let nblk_plane = stride / ratio;
        let n_slots = 4usize;

        let mut cos_h = vec![0f32; stride * rdim];
        let mut sin_h = vec![0f32; stride * rdim];
        for p in 0..stride {
            for d in 0..rdim / 2 {
                let ang = (p as f32) * (10000.0f32).powf(-((2 * d) as f32) / rdim as f32);
                let (s, c) = ang.sin_cos();
                cos_h[p * rdim + d] = c;
                cos_h[p * rdim + d + rdim / 2] = c;
                sin_h[p * rdim + d] = s;
                sin_h[p * rdim + d + rdim / 2] = s;
            }
        }
        let kw_h = vec![0.1f32; hdx];
        let qw_h = vec![0.0f32; hdx];
        let cos_d = dev.htod_sync_copy(&cos_h).unwrap();
        let sin_d = dev.htod_sync_copy(&sin_h).unwrap();
        let kw_d = dev.htod_sync_copy(&kw_h).unwrap();
        let qw_d = dev.htod_sync_copy(&qw_h).unwrap();
        let mut pb = Vec::with_capacity(64);
        for p in [*cos_d.device_ptr(), *sin_d.device_ptr(), *kw_d.device_ptr(), *qw_d.device_ptr()] {
            pb.extend_from_slice(&(p as u64).to_le_bytes());
        }
        pb.extend_from_slice(&1e-6f32.to_le_bytes());
        for v in [hdx, heads, rdim, ratio, topk, sel_max, 0] {
            pb.extend_from_slice(&(v as i32).to_le_bytes());
        }
        pb.extend_from_slice(&0u64.to_le_bytes());
        let params_d = dev.htod_sync_copy(&pb).unwrap();

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5
        };

        // Allocate compact ring + BF16/Q8 pooled planes across 4 slots.
        let ring_d = dev.alloc_zeros::<bf16>(n_slots * QSA_RAW_RING * hdx).unwrap();
        let pool_bf16_d = dev.alloc_zeros::<bf16>(n_slots * nblk_plane * hdx).unwrap();
        let pool_q8_d = dev.alloc_zeros::<u8>(n_slots * nblk_plane * hdx).unwrap();
        let pool_sc_d = dev.alloc_zeros::<f32>(n_slots * nblk_plane).unwrap();

        // Populate slot 0 via two prefill chunks spanning a non-4-aligned boundary (pos=0..6145, 6145..65536)
        // to exercise BOTH >QSA_RAW_RING chunks AND partial boundary block reads from the raw ring!
        let mut raw_slot0_h = vec![bf16::from_f32(0.0); stride * hdx];
        for v in raw_slot0_h.iter_mut() { *v = bf16::from_f32(next_f() * 1.3); }
        let flat_keys_slot0_d = dev.htod_sync_copy(&raw_slot0_h).unwrap();
        for &(ps, chunk_n) in &[(0usize, 6145usize), (6145usize, stride - 6145usize)] {
            let chunk_d = dev.htod_sync_copy(&raw_slot0_h[ps * hdx..(ps + chunk_n) * hdx]).unwrap();
            let j0 = ps / ratio;
            let j1 = (ps + chunk_n) / ratio;
            unsafe {
                f("qsa_pool_range_prefill_bf16_b").launch(
                    LaunchConfig { grid_dim: ((j1 - j0).div_ceil(8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*pool_bf16_d.device_ptr() as u64, 0u64, *ring_d.device_ptr() as u64, *chunk_d.device_ptr() as u64,
                     *params_d.device_ptr() as u64, ps as i32, chunk_n as i32, hdx as i32, 0i32, -1i32),
                ).unwrap();
                f("qsa_pool_range_prefill_q8_b").launch(
                    LaunchConfig { grid_dim: ((j1 - j0).div_ceil(8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*pool_q8_d.device_ptr() as u64, *pool_sc_d.device_ptr() as u64, *ring_d.device_ptr() as u64,
                     *chunk_d.device_ptr() as u64, *params_d.device_ptr() as u64, ps as i32, chunk_n as i32, hdx as i32, 0i32, -1i32),
                ).unwrap();
                let tail_off = chunk_n.saturating_sub(QSA_RAW_RING);
                let n_write = chunk_n - tail_off;
                f("qsa_key_write_ring_b").launch(
                    LaunchConfig { grid_dim: ((n_write * hdx).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*ring_d.device_ptr() as u64, *chunk_d.device_ptr() as u64 + (tail_off * hdx * 2) as u64,
                     0u64, 0u64, stride as i32, (ps + tail_off) as i32, hdx as i32, 0i32, hdx as i32, n_write as i32),
                ).unwrap();
            }
        }
        // Populate slots 1, 2, 3 with independent pooled data for ragged multi-lane testing.
        for sl in 1..n_slots {
            let chunk_n = 8192usize;
            let raw_s: Vec<bf16> = (0..chunk_n * hdx).map(|_| bf16::from_f32(next_f() * 1.1)).collect();
            let chunk_d = dev.htod_sync_copy(&raw_s).unwrap();
            let ring_s = *ring_d.device_ptr() as u64 + (sl * QSA_RAW_RING * hdx * 2) as u64;
            let pbf_s = *pool_bf16_d.device_ptr() as u64 + (sl * nblk_plane * hdx * 2) as u64;
            let pq8_s = *pool_q8_d.device_ptr() as u64 + (sl * nblk_plane * hdx) as u64;
            let psc_s = *pool_sc_d.device_ptr() as u64 + (sl * nblk_plane * 4) as u64;
            let j1 = chunk_n / ratio;
            unsafe {
                f("qsa_pool_range_prefill_bf16_b").launch(
                    LaunchConfig { grid_dim: (j1.div_ceil(8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (pbf_s, 0u64, ring_s, *chunk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                     0i32, chunk_n as i32, hdx as i32, 0i32, -1i32),
                ).unwrap();
                f("qsa_pool_range_prefill_q8_b").launch(
                    LaunchConfig { grid_dim: (j1.div_ceil(8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (pq8_s, psc_s, ring_s, *chunk_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                     0i32, chunk_n as i32, hdx as i32, 0i32, -1i32),
                ).unwrap();
            }
        }
        dev.synchronize().unwrap();

        // Helper to run reference (`mr_ext + qsa_topk_b`) vs 4-stage fused (`seed + scan + rescue + finalize`)
        // and assert 100% BIT-EXACT `(sel, pos_sel)` equality!
        let check_fused_parity = |tag: &str, is_q8: bool, qk_h: &[bf16], pos_h: &[i32], slot_h: &[i32],
                                  path_h: Option<&[u8]>, cps_h: Option<&[i32]>,
                                  plane_ptr: u64, sc_ptr: u64| -> (Vec<i32>, Vec<i32>, Vec<f32>) {
            let batch = pos_h.len();
            let qk_d = dev.htod_sync_copy(qk_h).unwrap();
            let pos_d = dev.htod_sync_copy(pos_h).unwrap();
            let slot_d = dev.htod_sync_copy(slot_h).unwrap();
            let path_d = path_h.map(|p| dev.htod_sync_copy(p).unwrap());
            let cps_d = cps_h.map(|c| dev.htod_sync_copy(c).unwrap());
            let path_ptr = path_d.as_ref().map_or(0u64, |b| *b.device_ptr() as u64);
            let cps_ptr = cps_d.as_ref().map_or(0u64, |b| *b.device_ptr() as u64);
            let geom = pack_qsa_geom(stride, qk_dim, nblk_plane);
            let smem = (batch.min(8) * heads * hdx * 4) as u32;
            let smem_hist = (batch.min(8) * heads * hdx * 4 + batch.min(8) * QSA_HIST_BINS * 4) as u32;

            let scores_d = dev.alloc_zeros::<f32>(batch * nblk_plane).unwrap();
            let scores_fus_d = dev.alloc_zeros::<f32>(batch * nblk_plane).unwrap();
            let hist_d = dev.alloc_zeros::<u32>(batch * QSA_HIST_BINS).unwrap();
            let sel_ref_d = dev.alloc_zeros::<i32>(batch * sel_max).unwrap();
            let ps_ref_d = dev.alloc_zeros::<i32>(batch).unwrap();
            let sel_fus_d = dev.alloc_zeros::<i32>(batch * sel_max).unwrap();
            let ps_fus_d = dev.alloc_zeros::<i32>(batch).unwrap();

            let (k_mr, k_hist) = if is_q8 {
                ("qsa_score_pooled_mr_ext_q8", "qsa_score_pooled_mr_hist_q8")
            } else {
                ("qsa_score_pooled_mr_ext_bf16", "qsa_score_pooled_mr_hist_bf16")
            };
            unsafe {
                f(k_mr).launch(
                    LaunchConfig { grid_dim: (192, batch.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                    (*scores_d.device_ptr() as u64, *qk_d.device_ptr() as u64, plane_ptr, sc_ptr,
                     *ring_d.device_ptr() as u64, *pos_d.device_ptr() as u64, *slot_d.device_ptr() as u64,
                     path_ptr, cps_ptr, *params_d.device_ptr() as u64, geom as i64, batch as i32),
                ).unwrap();
                f("qsa_topk_b").launch(
                    LaunchConfig { grid_dim: (batch as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                    (*sel_ref_d.device_ptr() as u64, *ps_ref_d.device_ptr() as u64, *scores_d.device_ptr() as u64,
                     *pos_d.device_ptr() as u64, path_ptr, cps_ptr, *params_d.device_ptr() as u64, nblk_plane as i32, 0i32),
                ).unwrap();
                let geom_m = (geom & !0xFFFFFu64) | (batch as u64 & 0xFFFFFu64);
                f(k_hist).launch(
                    LaunchConfig { grid_dim: (192, batch.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_hist },
                    (*scores_fus_d.device_ptr() as u64, *hist_d.device_ptr() as u64, *qk_d.device_ptr() as u64, plane_ptr, sc_ptr,
                     *ring_d.device_ptr() as u64, *pos_d.device_ptr() as u64, *slot_d.device_ptr() as u64,
                     path_ptr, cps_ptr, *params_d.device_ptr() as u64, geom_m as i64),
                ).unwrap();
                f("qsa_topk_hist_b").launch(
                    LaunchConfig { grid_dim: (batch as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                    (*sel_fus_d.device_ptr() as u64, *ps_fus_d.device_ptr() as u64, *scores_fus_d.device_ptr() as u64,
                     *hist_d.device_ptr() as u64, *pos_d.device_ptr() as u64, path_ptr, cps_ptr,
                     *params_d.device_ptr() as u64, nblk_plane as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let ps_ref = dev.dtoh_sync_copy(&ps_ref_d).unwrap();
            let ps_fus = dev.dtoh_sync_copy(&ps_fus_d).unwrap();
            let sel_ref = dev.dtoh_sync_copy(&sel_ref_d).unwrap();
            let sel_fus = dev.dtoh_sync_copy(&sel_fus_d).unwrap();
            assert_eq!(ps_ref, ps_fus, "{tag}: pos_sel mismatch");
            for b in 0..batch {
                let ns = (ps_ref[b] + 1) as usize;
                let r_row = &sel_ref[b * sel_max..b * sel_max + ns];
                let f_row = &sel_fus[b * sel_max..b * sel_max + ns];
                assert_eq!(r_row, f_row, "{tag}: sel mismatch on row {b} (ns={ns})");
            }
            let sc_h = dev.dtoh_sync_copy(&scores_d).unwrap();
            (sel_fus, ps_fus, sc_h)
        };

        // 1. Multi-lane ragged batch=16 spanning dense (nb=64), unseeded (nb=2000), seeded (nb=16384),
        //    odd/even nb across same & distinct slots, both BF16 and Q8!
        let pos_ragged: Vec<i32> = vec![
            257, 7999, 65535, 65533, 4099, 8003, 65531, 1025,
            8007, 65529, 255, 8011, 65527, 4103, 8015, 65525,
        ];
        let slot_ragged: Vec<i32> = vec![1, 2, 0, 0, 3, 2, 0, 1, 2, 0, 3, 2, 0, 3, 2, 0];
        let qk_ragged: Vec<bf16> = (0..16 * qk_dim).map(|_| bf16::from_f32(next_f() * 0.8)).collect();
        let (sel_bf16, ps_bf16, sc_bf16) = check_fused_parity(
            "ragged16_bf16", false, &qk_ragged, &pos_ragged, &slot_ragged, None, None,
            *pool_bf16_d.device_ptr() as u64, 0u64);
        let (sel_q8, _ps_q8, _sc_q8) = check_fused_parity(
            "ragged16_q8", true, &qk_ragged, &pos_ragged, &slot_ragged, None, None,
            *pool_q8_d.device_ptr() as u64, *pool_sc_d.device_ptr() as u64);

        // Verify BF16 pooled scores on slot 0 (row 2, pos=65535) are 0-ULP BIT-IDENTICAL to legacy `qsa_score_b`!
        let qk_row2_d = dev.htod_sync_copy(&qk_ragged[2 * qk_dim..3 * qk_dim]).unwrap();
        let pos_row2_d = dev.htod_sync_copy(&[65535i32]).unwrap();
        let slot_row2_d = dev.htod_sync_copy(&[0i32]).unwrap();
        let legacy_sc_d = dev.alloc_zeros::<f32>(nblk_plane).unwrap();
        let geom = pack_qsa_geom(stride, qk_dim, nblk_plane);
        unsafe {
            f("qsa_score_b").launch(
                LaunchConfig { grid_dim: (64, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*legacy_sc_d.device_ptr() as u64, *qk_row2_d.device_ptr() as u64, *flat_keys_slot0_d.device_ptr() as u64,
                 *pos_row2_d.device_ptr() as u64, *slot_row2_d.device_ptr() as u64, 0u64, 0u64, *params_d.device_ptr() as u64, geom as i64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let legacy_sc = dev.dtoh_sync_copy(&legacy_sc_d).unwrap();
        for j in 0..nblk_plane {
            assert_eq!(sc_bf16[2 * nblk_plane + j].to_bits(), legacy_sc[j].to_bits(),
                "compact BF16 pooled score differs from legacy qsa_score_b at block {j}");
        }

        // Verify Q8 vs BF16 Top-512 block overlap on row 2 (nb=16384): expect >= 97% overlap!
        let ns2 = (ps_bf16[2] + 1) as usize;
        let bf_set: std::collections::HashSet<i32> = sel_bf16[2 * sel_max..2 * sel_max + ns2].iter().copied().collect();
        let ov = sel_q8[2 * sel_max..2 * sel_max + ns2].iter().filter(|x| bf_set.contains(x)).count();
        let overlap_pct = (ov as f64) * 100.0 / (ns2 as f64);
        assert!(overlap_pct >= 97.0, "Q8 vs BF16 QSA top-512 overlap too low: {overlap_pct:.2}%");

        // 2. Adversarial all-zero tie-storm at nb=16384 (triggers Stage 3 Rescue Path 1: tie_cnt=16384 > 4096)!
        let qk_zero = vec![bf16::from_f32(0.0); 2 * qk_dim];
        check_fused_parity("tie_storm_bf16", false, &qk_zero, &[65535, 65533], &[0, 0], None, None,
            *pool_bf16_d.device_ptr() as u64, 0u64);
        check_fused_parity("tie_storm_q8", true, &qk_zero, &[65535, 65533], &[0, 0], None, None,
            *pool_q8_d.device_ptr() as u64, *pool_sc_d.device_ptr() as u64);

        // 3. Adversarial overflow storm (Stage 3 Rescue Path 2: >8192 blocks beat Stage 1's seed tau)!
        //    Construct a dedicated plane on slot 0 where blocks in Stage 1's 2048-sample seed set
        //    are 0 while 10,000 non-seed interior blocks are +1.0 -> seed tau = 0, gt_cnt = 10,000 > 8192!
        let mut ovf_plane_h = vec![bf16::from_f32(1.0); nblk_plane * hdx];
        let mid_span = (nblk_plane - 1152) as usize;
        let mut seed_mask = vec![false; nblk_plane];
        for s in 0..2048usize {
            let j = if s < 128 { s } else if s < 1024 { 128 + ((s - 128) * mid_span) / 896 } else { nblk_plane - 1024 + (s - 1024) };
            seed_mask[j] = true;
        }
        let mut hot_cnt = 0usize;
        for j in 0..nblk_plane {
            let val = if seed_mask[j] {
                0.0f32
            } else {
                hot_cnt += 1;
                // Distinct rising scores across >10,000 non-seed blocks so overflow & exact selection both fire!
                0.01f32 + (j as f32) * 1e-5f32
            };
            for d in 0..hdx { ovf_plane_h[j * hdx + d] = bf16::from_f32(val); }
        }
        assert!(hot_cnt > 10_000);
        let ovf_plane_d = dev.htod_sync_copy(&ovf_plane_h).unwrap();
        let qk_ones = vec![bf16::from_f32(1.0); qk_dim];
        check_fused_parity("overflow_rescue_bf16", false, &qk_ones, &[65535], &[0], None, None,
            *ovf_plane_d.device_ptr() as u64, 0u64);

        // 4. Non-identity SpecTree path (`path != 0`) with on-tree tail blocks (`j >= pos_start / ratio`)!
        let pos_start_tree = 65520usize; // 16380 committed blocks + 4 on-tree blocks (16 tokens)!
        let mut path_h = vec![0u8; 4 * MAX_VERIFY];
        // Branch A (col 0..1): identity; Branch B (col 2..3): jumps over sibling col 1!
        for d in 0..16 {
            path_h[0 * MAX_VERIFY + d] = d as u8;
            path_h[1 * MAX_VERIFY + d] = d as u8;
            path_h[2 * MAX_VERIFY + d] = if d < 8 { d as u8 } else { (d + 1) as u8 };
            path_h[3 * MAX_VERIFY + d] = if d < 4 { d as u8 } else { (d + 2) as u8 };
        }
        let pos_tree = vec![65527i32, 65531, 65534, 65535];
        let cps_tree = vec![pos_start_tree as i32; 4];
        let slot_tree = vec![0i32; 4];
        let qk_tree: Vec<bf16> = (0..4 * qk_dim).map(|_| bf16::from_f32(next_f() * 0.9)).collect();
        check_fused_parity("spectree_bf16", false, &qk_tree, &pos_tree, &slot_tree,
            Some(&path_h), Some(&cps_tree), *pool_bf16_d.device_ptr() as u64, 0u64);
        check_fused_parity("spectree_q8", true, &qk_tree, &pos_tree, &slot_tree,
            Some(&path_h), Some(&cps_tree), *pool_q8_d.device_ptr() as u64, *pool_sc_d.device_ptr() as u64);

        // 5. Prefill Q8 Tensor-Core scorer (`qsa_score_tc_fused_q8_b`) vs `qsa_score_pooled_mr_ext_q8`!
        let tc_n = 16usize;
        let tc_ps = stride - tc_n;
        let tc_qk_d = dev.htod_sync_copy(&qk_ragged[..tc_n * qk_dim]).unwrap();
        let tc_scores_d = dev.alloc_zeros::<f32>(tc_n * nblk_plane).unwrap();
        let tc_pos_h: Vec<i32> = (tc_ps..stride).map(|p| p as i32).collect();
        let tc_slot_h = vec![0i32; tc_n];
        let tc_pos_d = dev.htod_sync_copy(&tc_pos_h).unwrap();
        let tc_slot_d = dev.htod_sync_copy(&tc_slot_h).unwrap();
        let mr_scores_d = dev.alloc_zeros::<f32>(tc_n * nblk_plane).unwrap();
        unsafe {
            f("qsa_score_tc_fused_q8_b").launch(
                LaunchConfig { grid_dim: (nblk_plane.div_ceil(256) as u32, tc_n.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*tc_scores_d.device_ptr() as u64, *tc_qk_d.device_ptr() as u64, *pool_q8_d.device_ptr() as u64,
                 *pool_sc_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                 tc_ps as i32, tc_n as i32, nblk_plane as i32, qk_dim as i32),
            ).unwrap();
            let smem = (8 * heads * hdx * 4) as u32;
            f("qsa_score_pooled_mr_ext_q8").launch(
                LaunchConfig { grid_dim: (192, tc_n.div_ceil(8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                (*mr_scores_d.device_ptr() as u64, *tc_qk_d.device_ptr() as u64, *pool_q8_d.device_ptr() as u64,
                 *pool_sc_d.device_ptr() as u64, *ring_d.device_ptr() as u64, *tc_pos_d.device_ptr() as u64,
                 *tc_slot_d.device_ptr() as u64, 0u64, 0u64, *params_d.device_ptr() as u64, geom as i64, tc_n as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let tc_sc = dev.dtoh_sync_copy(&tc_scores_d).unwrap();
        let mr_sc = dev.dtoh_sync_copy(&mr_scores_d).unwrap();
        let mut max_tc_diff = 0.0f32;
        for row in 0..tc_n {
            let nb_r = (tc_ps + row + 1) / ratio;
            for j in 0..nb_r {
                let d = (tc_sc[row * nblk_plane + j] - mr_sc[row * nblk_plane + j]).abs();
                if d > max_tc_diff { max_tc_diff = d; }
            }
        }
        assert!(max_tc_diff < 1e-4, "qsa_score_tc_fused_q8_b vs mr_ext_q8 max diff {max_tc_diff}");

        // 6. Decode/Forest `qsa_pool_update_ring_{bf16,q8}_b` + `qsa_compact_ring_b` + `qsa_pool_range_ring_bf16_b`:
        //    overwrite block `nblk_plane - 1` via ring update and verify 0-ULP match with `qsa_pool_range_prefill_bf16_b`!
        let last_blk = nblk_plane - 1;
        let orig_blk_h = dev.dtoh_sync_copy(&pool_bf16_d).unwrap();
        let orig_last = orig_blk_h[last_blk * hdx..(last_blk + 1) * hdx].to_vec();
        let zero_blk = vec![bf16::from_f32(0.0); hdx];
        unsafe {
            cudarc::driver::result::memcpy_htod_sync(
                *pool_bf16_d.device_ptr() + (last_blk * hdx * 2) as u64, &zero_blk).unwrap();
            let p_upd = dev.htod_sync_copy(&[(stride - 1) as i32]).unwrap();
            let s_upd = dev.htod_sync_copy(&[0i32]).unwrap();
            f("qsa_pool_update_ring_bf16_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*pool_bf16_d.device_ptr() as u64, 0u64, *ring_d.device_ptr() as u64, *p_upd.device_ptr() as u64,
                 *s_upd.device_ptr() as u64, 0u64, 0u64, *params_d.device_ptr() as u64, geom as i64, 1i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let upd_blk_h = dev.dtoh_sync_copy(&pool_bf16_d).unwrap();
        assert_eq!(&upd_blk_h[last_blk * hdx..(last_blk + 1) * hdx], &orig_last[..],
            "qsa_pool_update_ring_bf16_b differs from qsa_pool_range_prefill_bf16_b");

        // Compact reverse order `[3, 2, 1, 0]` inside ring, then compact back `[3, 2, 1, 0]` and re-pool -> 0-ULP exact!
        let rev_src_d = dev.htod_sync_copy(&[3i32, 2, 1, 0]).unwrap();
        let scratch_c_d = dev.alloc_zeros::<bf16>(4 * hdx).unwrap();
        unsafe {
            for _ in 0..2 {
                for dir in 0..2i32 {
                    f("qsa_compact_ring_b").launch(
                        LaunchConfig { grid_dim: ((4 * hdx).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*ring_d.device_ptr() as u64, *scratch_c_d.device_ptr() as u64, *rev_src_d.device_ptr() as u64,
                         4i32, (stride - 4) as i32, 0i32, hdx as i32, dir),
                    ).unwrap();
                }
            }
            cudarc::driver::result::memcpy_htod_sync(
                *pool_bf16_d.device_ptr() + (last_blk * hdx * 2) as u64, &zero_blk).unwrap();
            f("qsa_pool_range_ring_bf16_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*pool_bf16_d.device_ptr() as u64, 0u64, *ring_d.device_ptr() as u64, *params_d.device_ptr() as u64,
                 last_blk as i32, nblk_plane as i32, -1i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let cmp_blk_h = dev.dtoh_sync_copy(&pool_bf16_d).unwrap();
        assert_eq!(&cmp_blk_h[last_blk * hdx..(last_blk + 1) * hdx], &orig_last[..],
            "qsa_compact_ring_b + qsa_pool_range_ring_bf16_b mismatch");

        crate::reprintln!("[qsa-compact-fused test] ALL PASS: ragged-16 BF16/Q8, 0-ULP legacy parity, Q8 overlap={overlap_pct:.2}%, Q8-TC max_diff={max_tc_diff:.2e}, ring-update/compact, tie-storm rescue, overflow rescue, SpecTree tail!");
    }
}
