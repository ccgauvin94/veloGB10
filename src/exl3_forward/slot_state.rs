//! `impl FwdModel` methods that act on per-slot state: sampling and penalty setters, reset / snapshot /
//! restore, the prefix pool (pool_*), KV / state spill and `copy_slot_state`, plus small accessors.
//! See `mod.rs` for the file map.

use super::*;

impl FwdModel {
    /// Host copy of the full logits scratch [W rows x vocab] - sampled serving lanes read
    /// their row from here (the device argmax path skips it).
    /// API-parity G2: stage per-row sampler params for the NEXT forward_step / mtp_round
    /// (row r = scratch row r). `None` rows are greedy. Must be called before every step
    /// whose rows differ from the last staged set; an all-greedy call after an all-greedy
    /// state is free (no upload).
    pub fn set_sampling(&self, sc: &mut Scratch, rows: &[Option<SampParams>]) -> Result<()> {
        let live = rows.iter().any(|r| r.is_some());
        if !live && !sc.samp_live {
            return Ok(());
        }
        let n = sc.samp.len();
        anyhow::ensure!(rows.len() * 8 <= n, "set_sampling: {} rows > scratch width {}", rows.len(), n / 8);
        let mut buf = vec![0u32; n];
        for (r, p) in rows.iter().enumerate() {
            if let Some(p) = p {
                buf[r * 8..r * 8 + 8].copy_from_slice(&p.pack());
            }
        }
        self.dev.htod_copy_into(buf, &mut sc.samp)?;
        sc.samp_live = live;
        Ok(())
    }

    /// WP24: `set_sampling` for an MTP round plus the real-q draft sampler. `rq = None` is
    /// exactly `set_sampling` (draft mode 0, match-rule verify: today's graphs) and clears every
    /// WP24 staging bit. Mode 2 stages the sampled rows with flag 2 (xq_sample_rows_rq: rows
    /// 0..m-2 judge their draft under min(1, p/q'), the bonus row samples p) and the draft params;
    /// mode 1 (--wp24-dump) keeps the match-rule rows and only adds the top-32 lists. The modes
    /// ride the draft / verify graph keys (rq_draft_key / rq_verify_key).
    pub fn set_spec_sampling(&self, sc: &mut Scratch, rows: &[Option<SampParams>],
                             rq: Option<RqStage>) -> Result<()> {
        let Some(rq) = rq else {
            sc.rq_mode = 0;
            sc.rq_live = false;
            sc.rq_dctr = 0;
            return self.set_sampling(sc, rows);
        };
        anyhow::ensure!(rq.mode == 1 || rq.mode == 2, "set_spec_sampling: mode {} (1 dump, 2 real-q)", rq.mode);
        anyhow::ensure!(rq.tau.is_finite() && rq.tau > 0.0, "set_spec_sampling: draft temperature {}", rq.tau);
        if rq.mode == 2 {
            let n = sc.samp.len();
            anyhow::ensure!(rows.len() * 8 <= n, "set_spec_sampling: {} rows > scratch width {}", rows.len(), n / 8);
            let mut buf = vec![0u32; n];
            for (r, p) in rows.iter().enumerate() {
                if let Some(p) = p {
                    // flag 2 = a real-q row (xq_sample_rows treats any non-zero flag as sampled)
                    buf[r * 8..r * 8 + 8].copy_from_slice(&p.pack_flag(2));
                }
            }
            self.dev.htod_copy_into(buf, &mut sc.samp)?;
            sc.samp_live = rows.iter().any(|r| r.is_some());
        } else {
            self.set_sampling(sc, rows)?;
        }
        let d = rq.pack();
        if d != sc.rq_dsamp_host {
            self.dev.htod_copy_into(d.to_vec(), &mut sc.rq_dsamp)?;
            sc.rq_dsamp_host = d;
        }
        sc.rq_mode = rq.mode;
        sc.rq_live = rq.mode == 2;
        sc.rq_dctr = rq.dctr as i32;
        Ok(())
    }

    /// WP15: stage per-row penalty params for the NEXT forward_step / mtp_round (row r = scratch
    /// row r, same contract as set_sampling). All-None after an all-None state is free.
    pub fn set_penalties(&self, sc: &mut Scratch, rows: &[Option<PenParams>]) -> Result<()> {
        let live = rows.iter().any(|r| r.is_some());
        if !live && !sc.pen_live {
            return Ok(());
        }
        let n = sc.pen.len();
        anyhow::ensure!(rows.len() * 8 <= n, "set_penalties: {} rows > scratch width {}", rows.len(), n / 8);
        let mut buf = vec![0u32; n];
        for (r, p) in rows.iter().enumerate() {
            if let Some(p) = p {
                buf[r * 8..r * 8 + 8].copy_from_slice(&p.pack());
            }
        }
        self.dev.htod_copy_into(buf, &mut sc.pen)?;
        sc.pen_live = live;
        sc.pen_mono = rows.iter().flatten().all(|p| p.monotone());
        Ok(())
    }

    /// W2-EXL3: stage the JSON-schema masks for the NEXT forward_step: row r of the step keeps
    /// only the tokens set in `rows[r]` (a `vmask_words(V)`-word little-endian bitset; shorter
    /// bitsets are zero-padded = the missing ids are disallowed); `None` rows are untouched.
    /// All-`None` stages nothing. One-shot: forward_step consumes the staging.
    pub fn set_vmask(&self, sc: &mut Scratch, rows: &[Option<&[u32]>]) -> Result<()> {
        let live = rows.iter().any(|r| r.is_some());
        if !live {
            sc.vmask_live = false;
            return Ok(());
        }
        let nw = vmask_words(self.cfg.vocab_size);
        let w = sc.vmask_flags.len();
        anyhow::ensure!(rows.len() <= w, "set_vmask: {} rows > scratch width {}", rows.len(), w);
        let mut words = vec![0u32; sc.vmask.len()];
        let mut flags = vec![0i32; w];
        for (r, bits) in rows.iter().enumerate() {
            if let Some(bits) = bits {
                let n = bits.len().min(nw);
                words[r * nw..r * nw + n].copy_from_slice(&bits[..n]);
                flags[r] = 1;
            }
        }
        self.dev.htod_copy_into(words, &mut sc.vmask)?;
        self.dev.htod_copy_into(flags, &mut sc.vmask_flags)?;
        sc.vmask_live = true;
        Ok(())
    }

    /// SCHEMA-SPEC: stage a schema lane's FSM for the next `mtp_verify` (None = clear). The
    /// verify masks each of its rows with the allowed set of the state that row continues, so
    /// both greedy (T=0) and exact Leviathan sampled (T>0) rounds emit strictly schema-valid
    /// tokens from the exact masked target distribution.
    pub fn set_vspec(&self, sc: &mut Scratch, spec: Option<(Arc<crate::json_schema::SchemaMask>, u32, bool)>) {
        sc.vspec = spec;
    }

    /// WP15: seed `slot`'s penalty ring with the committed prompt positions 0..toks.len() (the
    /// chunk-prefilled prompt[..plen-1]; the seam step commits the last prompt token itself).
    /// Only the tail the largest window can reach is written.
    pub fn pen_seed(&self, sc: &mut Scratch, slot: usize, toks: &[u32]) -> Result<()> {
        anyhow::ensure!((slot + 1) * PEN_RING <= sc.pen_hist.len(),
                        "pen_seed: slot {slot} outside the scratch penalty ring");
        let mut ring = vec![0i32; PEN_RING];
        let from = toks.len().saturating_sub(PEN_RING - 64);
        for (p, &t) in toks.iter().enumerate().skip(from) {
            ring[p & (PEN_RING - 1)] = t as i32;
        }
        let mut dst = sc.pen_hist.slice_mut(slot * PEN_RING..(slot + 1) * PEN_RING);
        self.dev.htod_sync_copy_into(&ring, &mut dst)?;
        Ok(())
    }

    pub fn logits_host(&self, sc: &Scratch) -> Result<Vec<u16>> {
        Ok(self.dtoh(&sc.logits)?)
    }

    /// TP-C (G-T1-b graphed): FNV-64 digests of the replicated outputs the last step / round left
    /// in the scratch — each of the first `rows` logits rows, the whole residual (the tap class)
    /// and the whole taps window — to be compared across ranks. Syncs + dtoh: harness only.
    pub fn tp_ident_digests(&self, sc: &Scratch, rows: usize) -> Result<Vec<u64>> {
        self.dsync()?;
        let fnv = |it: &mut dyn Iterator<Item = u32>| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for w in it { h ^= w as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
            h
        };
        let v = self.cfg.vocab_size;
        // TP-H #4: under the vocab-parallel greedy tail the logits are per-rank SHARDS (not
        // replicated); the replicated output of the tail is the merged key row (value + global id)
        // and the ids — digest those instead.
        let mut out: Vec<u64> = if self.vp_greedy_for(sc, rows, sc.wp27_cls == crate::exl3_wp27::CLS_VERIFY) {
            let ks = self.dtoh(&sc.vp_keys)?;
            let ids = self.dtoh(&sc.argmax)?;
            (0..rows.min(16)).map(|r| fnv(&mut [ks[r] as u32, (ks[r] >> 32) as u32, ids[r] as u32].into_iter())).collect()
        } else {
            let lg = self.dtoh(&sc.logits)?;
            (0..rows.min(lg.len() / v))
                .map(|r| fnv(&mut lg[r * v..(r + 1) * v].iter().map(|&x| x as u32))).collect()
        };
        let rs = self.dtoh(&sc.resid)?;
        out.push(fnv(&mut rs.iter().map(|x| x.to_bits())));
        let tk = self.dtoh(&sc.taps_keep)?;
        out.push(fnv(&mut tk.iter().map(|x| x.to_bits())));
        // MTPAGREE1 (diagnostic): the MTP head's own state next to the trunk's — its collapsed hidden
        // (sc.x, the lm-head input of the last draft pass), the DHEAD-rotated copy (sc.chain_xh) and
        // the head's KV rows of slot 0, positions 0..512 of every K|V plane (where the head attends).
        // Labels in exl3_serve::tp_round: m = resid, m+1 = taps, m+2 = x, m+3 = chain_xh, m+4 = head_kv.
        let xs = self.dtoh(&sc.x)?;
        out.push(fnv(&mut xs.iter().map(|&x| x as u32)));
        let cx = self.dtoh(&sc.chain_xh)?;
        out.push(fnv(&mut cx.iter().map(|&x| x as u32)));
        if let Some(head) = self.mtp.as_ref() {
            let nkv = self.cfg.num_kv_heads;
            let rb = kv_rowbytes(self.kv_fmt, self.cfg.head_dim);
            let npos = self.max_pos.min(512);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for plane in 0..2 * nkv {
                let start = (plane * self.max_pos) * rb; // slot 0
                let mut bytes = vec![0u8; npos * rb];
                self.dtoh_into(&head.kv.slice(start..start + npos * rb), &mut bytes)?;
                for b in bytes { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
            }
            out.push(h);
        } else { out.push(0); }
        Ok(out)
    }

    pub fn dev(&self) -> &Arc<CudaDevice> { &self.dev }
    /// S-A3-e serve fix: zero this slot's conv + GDN recurrent state rows and the host
    /// PLE n-gram ring. Finished lanes left state behind and the next request on the slot
    /// inherited it (request 1 exact, later requests drift). k_cache needs no reset
    /// (write-before-read per position).
    pub fn reset_slot(&self, slot: usize) -> Result<()> {
        self.reset_slot_ex(slot, false)
    }

    /// PFX1 (b): `reset_slot` for a slot whose next use is a CHUNKED prefill from position 0
    /// (the serve's fresh-prompt admit). With the head fill on (--exl3-head-fill != 0) the
    /// slot's head-KV memset (1.07 GB f32 / 0.28 GB q8 at a 262K window) is skipped: every
    /// head-KV row a draft pass can READ is written by this request before it is read —
    ///   rows 0..plen-2   head_fill_rows (every prefill chunk, the full row incl. q8 scales),
    ///   row  plen-1      the seam prime (mtp_seam_prime: head_kv_rows, or head_prime),
    ///   row  p (round)   draft pass 0 writes (xq_attn_prep) before its attention, or the
    ///                    control round's mtp_plain_prime; rows p+1.. the chain's own passes;
    ///   accepted rows    rewritten by the re-prime (device path: rows < a only);
    /// and every head-attention kernel reads positions 0..=p only (xq_attn_dense_splitk4 t < p+1,
    /// xq_attn_softmax / xq_attn_scan t <= p, QSA selections <= p). Stale rows > p are never read.
    /// The one-time zero at load stays. Bench/probe callers keep `reset_slot` (their token-by-
    /// token prefill has no head fill), as does the boot warm-up.
    pub fn reset_slot_for_prefill(&self, slot: usize) -> Result<()> {
        self.reset_slot_ex(slot, pfx1_on(PFX1_HEADKV) && head_fill_on())
    }

    fn reset_slot_ex(&self, slot: usize, skip_head_kv: bool) -> Result<()> {
        let cfg = &self.tc; // TP-B: the trunk's per-rank geometry
        let per_conv = (cfg.key_dim() * 2 + cfg.value_dim()) * cfg.conv_kernel;
        let per_s = cfg.lin_num_v_heads * cfg.lin_k_dim * cfg.lin_v_dim;
        let l = Launcher { dev: &self.dev, stream: &self.stream };
        let grid = |n: usize| (((n + 255) / 256) as u32, 1, 1);
        // KVPOOL: a reset lane's position rows are dead (every caller prefills from row 0 next, write-before-read):
        // privatize any aliased PROT_READ floor pages first, drop pages past floor, and ensure private floor
        // mappings exist before `xq_memset_u16` touches `head.kv` below.
        let lazy = self.vmm_lazy();
        if lazy {
            self.vmm_privatize_past(slot, 0)?;
            self.vmm_truncate(slot, 0)?;
            self.vmm_ensure(slot, VMM_FLOOR_ROWS)?;
        }
        for cs in &self.conv_state {
            let n = per_conv as i64;
            xqlaunch!(l, "xq_memset_f32", grid(per_conv), (256, 1, 1), 0,
                      (cs, (slot as i64) * n, n))?;
        }
        for ss in &self.s_state {
            let n = per_s as i64;
            xqlaunch!(l, "xq_memset_f32", grid(per_s), (256, 1, 1), 0,
                      (ss, (slot as i64) * n, n))?;
        }
        // S-A3-f-d: the M1 head's own KV must reset with the slot — the chain-verify
        // draft steps attend the head window [0..pos], and stale entries from the
        // previous request on this slot would poison the draft history (harmless to
        // losslessness — verify rejects — but they drift acceptance round to round).
        if let Some(head) = &self.mtp {
            let per = (head.kv.len() / self.width / 4) as i64; // f32 words (row bytes are % 16)
            if lazy {
                // KVPOOL: only the mapped rows of each K|V segment exist — zero (or poison) those; rows mapped later
                // are written before they are read (the PFX1 (b) invariant above) or zero/poisoned by the next reset.
                if !skip_head_kv || pfx1_headkv_poison() {
                    let rows = self.vmm_rows_mapped(slot).min(self.max_pos);
                    let hrb = kv_rowbytes(self.kv_fmt, self.cfg.head_dim);
                    let val = if skip_head_kv { 0x7FC0i32 } else { 0i32 };
                    for (at, bytes) in spill_row_regions(*head.kv.device_ptr() as u64, head.kv.len(), self.width, slot,
                                                         self.max_pos, hrb, rows)? {
                        let n = (bytes / 2) as i64;
                        xqlaunch!(l, "xq_memset_u16", grid(n as usize), (256, 1, 1), 0, (at, n, val))?;
                    }
                }
            } else if !skip_head_kv {
                xqlaunch!(l, "xq_memset_f32", grid(per as usize), (256, 1, 1), 0,
                          (&head.kv, (slot as i64) * per, per))?;
            } else if pfx1_headkv_poison() {
                // PFX1 (b) gate: NaN-poison the slot's head KV instead of zeroing it — 0x7FC0 is a
                // NaN as f16 (q8 scales), as f32 (0x7FC07FC0) and in the fp8 value/scale bytes, so a
                // draft pass that ever READ a row this request did not write would go NaN and move
                // drafted/accepted. Hashes + drafted/accepted identical to --pfx1-off=headkv
                // prove the invariant on the served path.
                let n = per * 2; // u16 elements
                xqlaunch!(l, "xq_memset_u16", grid(n as usize), (256, 1, 1), 0,
                          (*head.kv.device_ptr() as u64 + (slot as u64) * (per as u64) * 4, n, 0x7FC0i32))?;
            }
        }
        // S-A3-e FIX: reset ONLY the admitted slot's ring pair - the whole-ring reset wiped
        // the state of lanes already decoding in other slots.
        {
            let mut h = self.ple_hist.lock().unwrap();
            h[slot * 2] = self.ple_eos;
            h[slot * 2 + 1] = self.ple_eos;
        }
        // PLE device-side conv ring ([W*10240*9] f16, rolled per step, SLOT-indexed as of
        // this build): zero only this slot's row. Zero f16 == 0x0000; row is even-sized.
        {
            let n = (10240 * 9 / 2) as i64;
            let start = (slot as i64) * n;
            xqlaunch!(l, "xq_memset_f32", grid(46080), (256, 1, 1), 0,
                      (*self.ple_state.device_ptr() as u64, start, n))?;
        }
        Ok(())
    }

    /// Prefix cache: copy slot's recurrent state (+ the head-fill carry in `psc`) into its
    /// snapshot. Device copies on the compute stream: bit-exact.
    pub fn snapshot_slot(&self, slot: usize, psc: &PrefillScratch) -> Result<()> {
        self.copy_slot_state(slot, psc, true)
    }
    /// Prefix cache: restore slot's recurrent state (+ carry into `psc`) from its snapshot.
    pub fn restore_slot(&self, slot: usize, psc: &mut PrefillScratch) -> Result<()> {
        self.copy_slot_state(slot, psc, false)
    }
    /// Active-lane fork: restore `dst`'s live recurrent state (+ carry into `psc`) from `src`'s
    /// immutable prompt-end snapshot while `src` continues decoding untouched.
    pub fn restore_slot_from(&self, src: usize, dst: usize, psc: &mut PrefillScratch) -> Result<()> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        anyhow::ensure!(src < self.width && dst < self.width,
            "restore_slot_from: slot out of range ({src} -> {dst}, width {})", self.width);
        let cfg = &self.tc;
        let l = Launcher { dev: &self.dev, stream: &self.stream };
        let grid = |n: usize| ((((n as u64) + 255) / 256) as u32, 1, 1);
        let per_conv = (cfg.key_dim() * 2 + cfg.value_dim()) * cfg.conv_kernel;
        let per_s = cfg.lin_num_v_heads * cfg.lin_k_dim * cfg.lin_v_dim;
        let rw = cfg.hc_count.max(1) * cfg.hidden_size;
        let mut cp = |live: u64, sn: u64, n: usize| -> Result<()> {
            let doff = (dst * n) as i64;
            let soff = (src * n) as i64;
            xqlaunch!(l, "xq_copy_f32", grid(n), (256, 1, 1), 0, (live, sn, n as i64, doff, soff))?;
            Ok(())
        };
        for (lv, sv) in self.conv_state.iter().zip(snap.conv.iter()) {
            cp(*lv.device_ptr() as u64, *sv.device_ptr() as u64, per_conv)?;
        }
        for (lv, sv) in self.s_state.iter().zip(snap.s.iter()) {
            cp(*lv.device_ptr() as u64, *sv.device_ptr() as u64, per_s)?;
        }
        cp(*self.ple_state.device_ptr() as u64, *snap.ple.device_ptr() as u64, 10240 * 9 / 2)?;
        if psc.hfill_carry.len() >= rw {
            xqlaunch!(l, "xq_copy_f32", grid(rw), (256, 1, 1), 0,
                (*psc.hfill_carry.device_ptr() as u64, *snap.carry.device_ptr() as u64,
                 rw as i64, 0i64, (src * rw) as i64))?;
        }
        let mut live = self.ple_hist.lock().unwrap();
        let sh = snap.hist.lock().unwrap();
        live[dst * 2] = sh[src * 2];
        live[dst * 2 + 1] = sh[src * 2 + 1];
        Ok(())
    }
    pub fn prefix_snapshots(&self) -> bool { self.snap.is_some() }
    // ---------------------------------------------------------- LANERES2: --kv-spill
    /// The per-slot spill regions in capture order: (device ptr, byte len). Every plane here is
    /// [width × rest], so the slot stride is len()/width — no layout knowledge beyond that. The
    /// position planes (trunk KV, QSA keys/pool) are read from the LIVE buffers (rows 0..tokens
    /// of this slot are the conversation's own); the recurrent state is read from the snapshot
    /// buffers snapshot_slot filled at the end of the last prefill — and restored the same way,
    /// so the existing restore_slot path keeps working unchanged.
    fn spill_regions(&self, slot: usize, tokens: usize) -> Result<Vec<(u64, usize)>> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated (--prefix-cache off)")?;
        let w = self.width;
        anyhow::ensure!(slot < w, "spill: slot {slot} >= width {w}");
        let mut v: Vec<(u64, usize)> = Vec::new();
        // ISSUES 122: BYTE offsets and lengths (u8 KV, u16 QSA keys/pool + PLE ring, f32 GDN conv/S + head-fill carry).
        fn push<T>(v: &mut Vec<(u64, usize)>, p: &CudaSlice<T>, w: usize, slot: usize) -> usize {
            let (at, bytes) = spill_slot_region(*p.device_ptr() as u64, p.len(), std::mem::size_of::<T>(), w, slot);
            v.push((at, bytes));
            bytes
        }
        // ISSUES 123: the POSITION planes carry only the rows the conversation uses (`spill_rows`): a 4K-token snapshot
        // was the whole 262K-position lane (2.75 GB per rank at TP=4). The recurrent state planes stay whole (per slot).
        let ratio = if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio } else { 1 };
        let rows = spill_rows(tokens, ratio, self.max_pos);
        let kv_rb = kv_rowbytes(self.kv_fmt, self.tc.head_dim);
        for l in &self.k_cache {
            let r = spill_row_regions(*l.device_ptr() as u64, l.len(), w, slot, self.max_pos, kv_rb, rows)?;
            anyhow::ensure!(r.len() == 2 * self.tc.num_kv_heads, "spill: KV plane has {} segments, want 2 x {}", r.len(), self.tc.num_kv_heads);
            v.extend(r);
        }
        let hdx_b = self.cfg.indexer_head_dim * 2; // bf16 rows
        for l in &self.qsa_keys {
            if l.len() == 0 { continue; }
            v.extend(spill_row_regions(*l.device_ptr() as u64, l.len() * 2, w, slot, self.max_pos, hdx_b, rows)?);
        }
        let nblk = qsa_nblk_stride(self.max_pos, ratio); // issue #41: the kernels' lane stride (was ceil)
        for l in &self.qsa_pool {
            if l.len() == 0 { continue; }
            v.extend(spill_row_regions(*l.device_ptr() as u64, l.len() * 2, w, slot, nblk, hdx_b, rows.div_ceil(ratio).min(nblk))?);
        }
        // PFXPOOL: the draft head's own positional planes (KV + raw / pooled QSA keys). A lane's own prefix hit keeps
        // them (the head fill wrote rows 0..plen-2 during the prefill); a snapshot restored into ANOTHER lane must bring
        // them, or the draft passes attend the previous conversation's rows: lossless (verify rejects) but acceptance
        // drops for that request. Payload version 4. The head is replicated under TP (full cfg geometry).
        if let Some(head) = self.mtp.as_ref() {
            if head.kv.len() > 0 {
                let hrb = kv_rowbytes(self.kv_fmt, self.cfg.head_dim);
                let r = spill_row_regions(*head.kv.device_ptr() as u64, head.kv.len(), w, slot, self.max_pos, hrb, rows)?;
                anyhow::ensure!(r.len() == 2 * self.cfg.num_kv_heads, "spill: head KV plane has {} segments, want 2 x {}", r.len(), self.cfg.num_kv_heads);
                v.extend(r);
            }
            if let Some(k) = head.qsa_keys.as_ref() {
                v.extend(spill_row_regions(*k.device_ptr() as u64, k.len() * 2, w, slot, self.max_pos, hdx_b, rows)?);
            }
            if let Some(pl) = head.qsa_pool.as_ref() {
                v.extend(spill_row_regions(*pl.device_ptr() as u64, pl.len() * 2, w, slot, nblk, hdx_b, rows.div_ceil(ratio).min(nblk))?);
            }
        }
        for sn in &snap.conv { push(&mut v, sn, w, slot); }
        for sn in &snap.s { push(&mut v, sn, w, slot); }
        push(&mut v, &snap.ple, w, slot);
        push(&mut v, &snap.carry, w, slot);
        Ok(v)
    }

    // ---------------------------------------------------------- PFXPOOL: the prefix pool
    /// PFXPOOL: bytes one pool entry of `tokens` cached positions takes on THIS rank (the spill regions, the draft head's planes
    /// included).
    pub fn pool_entry_bytes(&self, tokens: usize) -> Result<u64> {
        Ok(self.spill_regions(0, tokens)?.iter().map(|(_, b)| *b as u64).sum())
    }

    /// Extra GDN recurrent-state bytes on rank 0 (the max-GDN-head rank) over this rank (0 on all symmetric TP=1/2/4/8
    /// splits; positive on the trailing ranks of uneven TP=3/TP=6 GDN splits so prefix-pool policy accounting and
    /// `tp_boot_agree` stay 100% rank-invariant).
    fn pool_policy_gdn_pad_bytes(&self) -> u64 {
        let Some(tp) = self.tp.as_ref() else { return 0 };
        let Ok(r0_tc) = xtp::trunk_cfg_rank(&self.cfg, 0, tp.world as usize) else { return 0 };
        let n_gdn = self.s_state.len().min(self.conv_state.len()) as u64;
        if n_gdn == 0 { return 0; }
        let gdn_bytes = |c: &crate::qwen::Config| -> u64 {
            let conv = ((c.key_dim() * 2 + c.value_dim()) * c.conv_kernel * 4) as u64; // f32 conv ring (PrefixSnap.conv)
            let s = (c.lin_num_v_heads * c.lin_k_dim * c.lin_v_dim * 4) as u64;        // f32 state
            n_gdn * (conv + s)
        };
        gdn_bytes(&r0_tc).saturating_sub(gdn_bytes(&self.tc))
    }

    /// Rank-invariant upper-bound pool entry bytes for replicated prefix-pool policy & `tp_boot_agree`
    /// (identical to `pool_entry_bytes` on symmetric TP=1/2/4/8; uses rank 0's GDN state size on uneven TP=3/TP=6).
    pub fn pool_policy_entry_bytes(&self, tokens: usize) -> Result<u64> {
        Ok(self.pool_entry_bytes(tokens)? + self.pool_policy_gdn_pad_bytes())
    }

    /// Rank-invariant upper-bound snapshot bytes for replicated prefix-pool policy (`>= pool_snap_bytes()`).
    pub fn pool_policy_snap_bytes(&self) -> Result<u64> {
        Ok(self.pool_snap_bytes()? + self.pool_policy_gdn_pad_bytes())
    }

    /// Rank-invariant upper-bound WP16 checkpoint bytes for replicated prefix-pool policy (`>= ckpt_bytes()`).
    pub fn pool_policy_ckpt_bytes(&self) -> u64 {
        let Some(tp) = self.tp.as_ref() else { return self.ckpt_bytes() };
        let Ok(r0_tc) = xtp::trunk_cfg_rank(&self.cfg, 0, tp.world as usize) else { return self.ckpt_bytes() };
        let n_gdn = self.s_state.len().min(self.conv_state.len());
        let l = crate::exl3_forward::wp16::CkptLayout {
            n_gdn,
            per_conv: (r0_tc.key_dim() * 2 + r0_tc.value_dim()) * r0_tc.conv_kernel,
            per_s: r0_tc.lin_num_v_heads * r0_tc.lin_k_dim * r0_tc.lin_v_dim,
            ple_words: 10240 * 9 / 2,
            carry_words: r0_tc.hc_count.max(1) * r0_tc.hidden_size,
        };
        l.bytes() as u64
    }

    /// PFXPOOL: an uninitialised device buffer of `bytes` (the pool's entry slab).
    pub fn pool_alloc(&self, bytes: usize) -> Result<CudaSlice<u8>> {
        Ok(unsafe { self.dev.alloc::<u8>(bytes.max(1)) }?)
    }

    /// PFXPOOL2: how many of `spill_regions`' entries (at its tail) are the recurrent snapshot planes.
    fn pool_n_snap(&self) -> Result<usize> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        Ok(snap.conv.len() + snap.s.len() + 2)
    }

    /// PFXPOOL2: bytes of the recurrent snapshot planes of one slot (the part of an entry that is not positional rows;
    /// a child entry holds only this). Deterministic boot geometry, like `pool_entry_bytes`.
    pub fn pool_snap_bytes(&self) -> Result<u64> {
        let r = self.spill_regions(0, 1)?;
        let k = self.pool_n_snap()?;
        Ok(r[r.len().saturating_sub(k)..].iter().map(|(_, b)| *b as u64).sum())
    }

    /// PFXPOOL2: copy `slot`'s recurrent snapshot planes to device address `dst` (back to back, `pool_snap_bytes`
    /// long). Compute stream, no sync. Returns the host PLE ring pair.
    pub fn pool_capture_snap_to(&self, slot: usize, dst: u64) -> Result<[i32; 2]> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        let r = self.spill_regions(slot, 1)?;
        let k = self.pool_n_snap()?;
        let mut off = 0u64;
        for (src, n) in &r[r.len().saturating_sub(k)..] {
            if *n > 0 { unsafe { cudarc::driver::result::memcpy_dtod_async(dst + off, *src, *n, self.stream.stream) }?; }
            off += *n as u64;
        }
        let h = snap.hist.lock().unwrap();
        Ok([h[slot * 2], h[slot * 2 + 1]])
    }

    /// PFXPOOL2: write recurrent snapshot planes from device address `src` (as `pool_capture_snap_to` laid them out)
    /// into `slot`'s snapshot buffers, and the PLE pair into its hist (the caller then runs `restore_slot`, as an
    /// own-lane prefix hit does). Compute stream, no sync.
    pub fn pool_restore_snap_from(&self, slot: usize, src: u64, hist: [i32; 2]) -> Result<()> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        let r = self.spill_regions(slot, 1)?;
        let k = self.pool_n_snap()?;
        let mut off = 0u64;
        for (dst, n) in &r[r.len().saturating_sub(k)..] {
            if *n > 0 { unsafe { cudarc::driver::result::memcpy_dtod_async(*dst, src + off, *n, self.stream.stream) }?; }
            off += *n as u64;
        }
        let mut h = snap.hist.lock().unwrap();
        h[slot * 2] = hist[0];
        h[slot * 2 + 1] = hist[1];
        Ok(())
    }

    /// PFXPOOL2: device-to-device copy on the compute stream (pool slab reshaping).
    pub fn pool_copy(&self, dst: u64, src: u64, n: usize) -> Result<()> {
        if n > 0 { unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, n, self.stream.stream) }?; }
        Ok(())
    }

    // ---------------------------------------------------------- KVPOOL (fork): on-demand position rows
    /// True when the position planes are VMM-backed and mapped on demand.
    pub fn vmm_lazy(&self) -> bool {
        self.vmm.as_ref().map_or(false, |v| v.lock().unwrap().mode() == crate::kv_vmm::Mode::Lazy)
    }
    /// KVPOOL: lane `slot` is about to touch position rows `< rows` (written or read). Transactional:
    /// checks up-front `pages_needed_union <= free_pages()` before modifying any page table.
    pub fn vmm_ensure(&self, slot: usize, rows: usize) -> Result<()> {
        let Some(v) = self.vmm.as_ref() else { return Ok(()) };
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(slot < self.width, "kv-vmm: slot {slot} >= width {}", self.width);
        let want = crate::kv_vmm::rows_grid(rows + VMM_MARGIN_ROWS, self.max_pos);
        if want <= self.vmm_rows[slot].load(Relaxed) { return Ok(()); }
        let planes = self.pool_planes(slot)?;
        let ranges: Vec<(u64, usize)> = planes.iter()
            .map(|&(at, rb, div, cap)| (at, plane_units(want, div, cap) * rb)).collect();
        let mut g = v.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            self.vmm_rows[slot].store(self.max_pos, Relaxed);
            self.vmm_pool_rows[slot].store(self.max_pos, Relaxed);
            self.vmm_hw_rows[slot].store(self.max_pos, Relaxed);
            self.vmm_hw_pool_rows[slot].store(self.max_pos, Relaxed);
            return Ok(());
        }
        let need = g.pages_needed_union(&ranges)?;
        if need > g.free_pages() {
            anyhow::bail!("kv-vmm: pool exhausted (need {need} pages, {} free)", g.free_pages());
        }
        self.dev.bind_to_thread()?;
        self.vmm_hw_rows[slot].fetch_max(want, Relaxed);
        self.vmm_hw_pool_rows[slot].fetch_max(want, Relaxed);
        for (at, len) in ranges {
            g.ensure(at, len)?;
        }
        self.vmm_rows[slot].store(want, Relaxed);
        self.vmm_pool_rows[slot].fetch_max(want, Relaxed);
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        Ok(())
    }
    /// KVPOOL: the lanes of one multi-lane launch reach position rows `< rows` between them.
    /// Transactional: checks up-front `pages_needed_union <= free_pages()` before mapping.
    pub fn vmm_ensure_pooled(&self, slot: usize, rows: usize) -> Result<()> {
        let Some(v) = self.vmm.as_ref() else { return Ok(()) };
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(slot < self.width, "kv-vmm: slot {slot} >= width {}", self.width);
        let want = crate::kv_vmm::rows_grid(rows + VMM_MARGIN_ROWS, self.max_pos);
        if want <= self.vmm_pool_rows[slot].load(Relaxed) { return Ok(()); }
        let planes = self.pool_planes(slot)?;
        let ranges: Vec<(u64, usize)> = planes.iter()
            .filter(|&&(_, _, div, _)| div > 1)
            .map(|&(at, rb, div, cap)| (at, (want.div_ceil(div) + 1).min(cap) * rb))
            .collect();
        let mut g = v.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            self.vmm_pool_rows[slot].store(self.max_pos, Relaxed);
            self.vmm_hw_pool_rows[slot].store(self.max_pos, Relaxed);
            return Ok(());
        }
        let need = g.pages_needed_union(&ranges)?;
        if need > g.free_pages() {
            anyhow::bail!("kv-vmm: pool exhausted (need {need} pooled pages, {} free)", g.free_pages());
        }
        self.dev.bind_to_thread()?;
        self.vmm_hw_pool_rows[slot].fetch_max(want, Relaxed);
        for (at, len) in ranges {
            g.ensure(at, len)?;
        }
        self.vmm_pool_rows[slot].store(want, Relaxed);
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        Ok(())
    }
    /// KVPOOL: `vmm_ensure` for every lane of one launch at its own position + the pooled-key planes of all of them
    /// out to the longest (see `vmm_ensure_pooled`). `lanes` = (slot, next position).
    pub fn vmm_ensure_group(&self, lanes: &[(usize, usize)]) -> Result<()> {
        if self.vmm.is_none() { return Ok(()); }
        let top = lanes.iter().map(|l| l.1).max().unwrap_or(0);
        for &(s, p) in lanes {
            self.vmm_ensure(s, p)?;
            if lanes.len() > 1 { self.vmm_ensure_pooled(s, top)?; }
        }
        Ok(())
    }
    /// KVPOOL: lane `slot` no longer needs rows `>= keep` (0 = the lane is empty): return their pages to the pool.
    /// Driven by monotonic `vmm_hw_*` so slots whose `vmm_rows` was reset to 0 by privatization or rollback never leak.
    pub fn vmm_truncate(&self, slot: usize, keep: usize) -> Result<()> {
        let Some(v) = self.vmm.as_ref() else { return Ok(()) };
        use std::sync::atomic::Ordering::Relaxed;
        let keep = crate::kv_vmm::rows_grid(keep.max(VMM_FLOOR_ROWS) + VMM_MARGIN_ROWS, self.max_pos);
        if keep >= self.vmm_hw_rows[slot].load(Relaxed)
            && keep >= self.vmm_hw_pool_rows[slot].load(Relaxed)
            && keep >= self.vmm_rows[slot].load(Relaxed)
            && keep >= self.vmm_pool_rows[slot].load(Relaxed)
        {
            return Ok(());
        }
        let mut g = v.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full { return Ok(()); }
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        unsafe { cudarc::driver::result::stream::synchronize(self.stream.stream)?; }
        // Publish reduced contiguous counts BEFORE the first unmap.
        self.vmm_rows[slot].fetch_min(keep, Relaxed);
        self.vmm_pool_rows[slot].fetch_min(keep, Relaxed);
        for (at, rb, div, cap) in self.pool_planes(slot)? {
            let k = plane_units(keep, div, cap);
            g.drop_range(at + (k * rb) as u64, (cap - k) * rb)?;
        }
        self.vmm_hw_rows[slot].store(keep, Relaxed);
        self.vmm_hw_pool_rows[slot].store(keep, Relaxed);
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
        Ok(())
    }
    /// TPPOOL (design v3 step 4): how many pool pages `vmm_ensure(slot, rows)` would map right now.
    pub fn vmm_pages_needed(&self, slot: usize, rows: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(slot < self.width, "kv-vmm: slot {slot} >= width {}", self.width);
        let want = crate::kv_vmm::rows_grid(rows + VMM_MARGIN_ROWS, self.max_pos);
        if want <= self.vmm_rows[slot].load(Relaxed) { return Ok(0); }
        let g = v.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full { return Ok(0); }
        let ranges: Vec<(u64, usize)> = self.pool_planes(slot)?.into_iter()
            .map(|(at, rb, div, cap)| (at, plane_units(want, div, cap) * rb)).collect();
        g.pages_needed_union(&ranges)
    }
    /// TPPOOL (design v3 step 4): how many pool pages `vmm_truncate(slot, keep)` would return right now.
    pub fn vmm_pages_freed(&self, slot: usize, keep: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        use std::sync::atomic::Ordering::Relaxed;
        let keep = crate::kv_vmm::rows_grid(keep.max(VMM_FLOOR_ROWS) + VMM_MARGIN_ROWS, self.max_pos);
        if keep >= self.vmm_hw_rows[slot].load(Relaxed) && keep >= self.vmm_hw_pool_rows[slot].load(Relaxed) {
            return Ok(0);
        }
        let g = v.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full { return Ok(0); }
        let mut n = 0;
        for (at, rb, div, cap) in self.pool_planes(slot)? {
            let k = plane_units(keep, div, cap);
            n += g.pages_freed(at + (k * rb) as u64, (cap - k) * rb)?;
        }
        Ok(n)
    }
    /// Read-only dry-run: exact physical pages freed by truncating `victims` sequentially down
    /// to the slot floor (tracks cumulative refcount decrements across idle-to-idle shared pages).
    pub fn vmm_victims_pages_freed(&self, victims: &[usize]) -> Result<usize> {
        if victims.is_empty() { return Ok(0); }
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        let g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return Ok(0); }
        let keep = crate::kv_vmm::rows_grid(VMM_FLOOR_ROWS + VMM_MARGIN_ROWS, self.max_pos);
        let mut lists = Vec::with_capacity(victims.len());
        for &slot in victims {
            let mut ranges = Vec::new();
            for (at, rb, div, cap) in self.pool_planes(slot)? {
                let k = plane_units(keep, div, cap);
                if k < cap {
                    ranges.push((at + (k * rb) as u64, (cap - k) * rb));
                }
            }
            lists.push(ranges);
        }
        g.pages_freed_seq(&lists)
    }
    /// Exact new pool pages a non-fork admission on `slot` for `rows` tokens (keeping `[0..keep_rows)`)
    /// needs: unmapped pages inside `extent(rows)` plus aliased pages inside `extent(rows)` past
    /// `keep_rows` that privatization will unmap (freeing 0 while `refs > 1`) and refill privately.
    pub fn vmm_slot_net_pages_needed(&self, slot: usize, rows: usize, keep_rows: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        let g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return Ok(0); }
        let want = crate::kv_vmm::rows_grid(rows + VMM_MARGIN_ROWS, self.max_pos);
        let planes = self.pool_planes(slot)?;
        let ext_ranges: Vec<(u64, usize)> = planes.iter()
            .map(|&(at, rb, div, cap)| (at, plane_units(want, div, cap) * rb)).collect();
        let unmapped = g.pages_needed_union(&ext_ranges)?;
        let write_ranges = exl3_write_ranges_past(&planes, keep_rows);
        let shared_in_write = g.shared_pages_touched_union(&write_ranges)?;
        let shared_in_ext = g.shared_pages_touched_union(&ext_ranges)?;
        Ok(unmapped.saturating_add(shared_in_write.min(shared_in_ext)))
    }
    /// Exact net pool pages an active-lane fork from `src` into `dst` (reusing `reuse`,
    /// extending to `rows`) needs: `total_pages(dst, extent(rows)) - shared_pages - priv_mapped`.
    pub fn vmm_fork_pages_needed(&self, src: usize, dst: usize, reuse: usize, rows: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        let g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return Ok(0); }
        let want = crate::kv_vmm::rows_grid(rows + VMM_MARGIN_ROWS, self.max_pos);
        let dst_planes = self.pool_planes(dst)?;
        let ext_ranges: Vec<(u64, usize)> = dst_planes.iter()
            .map(|&(at, rb, div, cap)| (at, plane_units(want, div, cap) * rb)).collect();
        let total = crate::gpu::kv_pool_geom::union_pages(&ext_ranges);
        let plan = self.build_alias_plan(src, dst, reuse)?;
        let priv_mapped = g.private_pages_mapped_union(&ext_ranges)?;
        Ok(total.saturating_sub(plan.shared_pages()).saturating_sub(priv_mapped))
    }
    /// Distinct straddling aliased pages that `vmm_privatize_past(slot, keep_rows)` needs to
    /// COW-refill privately.
    pub fn vmm_cow_pages_needed(&self, slot: usize, keep_rows: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        let g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return Ok(0); }
        let page = crate::kv_vmm::PAGE as u64;
        let planes = self.pool_planes(slot)?;
        let mut seen = std::collections::HashSet::new();
        for (at, _len) in exl3_write_ranges_past(&planes, keep_rows) {
            if at % page != 0 && g.is_shared_page(at) {
                seen.insert(at - at % page);
            }
        }
        Ok(seen.len())
    }
    /// Unmap every aliased page `slot` would write when resuming at `keep_rows` (using floor
    /// block boundary for `qsa_pool`), COW-preserving any straddling page prefix through the
    /// pre-allocated 2 MiB staging buffer. Transactional on COW pool headroom.
    pub fn vmm_privatize_past(&self, slot: usize, keep_rows: usize) -> Result<usize> {
        let Some(v) = self.vmm.as_ref() else { return Ok(0) };
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(slot < self.width, "kv-vmm: slot {slot} >= width {}", self.width);
        let planes = self.pool_planes(slot)?;
        let write_ranges = exl3_write_ranges_past(&planes, keep_rows);
        let mut g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return Ok(0); }
        if g.shared_pages_touched_union(&write_ranges)? == 0 {
            return Ok(0);
        }
        let page = crate::kv_vmm::PAGE as u64;
        let mut cow_pages = std::collections::HashSet::new();
        for &(at, _len) in &write_ranges {
            if at % page != 0 && g.is_shared_page(at) {
                cow_pages.insert(at - at % page);
            }
        }
        if cow_pages.len() > g.free_pages() {
            anyhow::bail!(
                "kv-vmm: pool exhausted (COW privatize needs {} pages, {} free)",
                cow_pages.len(), g.free_pages());
        }
        let cow_ptr = *self.vmm_cow_buf.as_ref()
            .context("kv-vmm: missing pre-allocated COW staging buffer")?.device_ptr() as u64;
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        unsafe { cudarc::driver::result::stream::synchronize(self.stream.stream)?; }
        // Contiguous fast-path no longer holds; reset `vmm_rows` while PRESERVING `vmm_hw_*`.
        self.vmm_rows[slot].store(0, Relaxed);
        self.vmm_pool_rows[slot].store(0, Relaxed);
        let stream = self.stream.stream;
        let mut n = 0usize;
        for (at, len) in write_ranges {
            let cow = if at % page != 0 && g.is_shared_page(at) {
                let page_at = at - at % page;
                let keep_b = (at - page_at) as usize;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(cow_ptr, page_at, keep_b, stream)?;
                    cudarc::driver::result::stream::synchronize(stream)?;
                }
                Some((page_at, keep_b))
            } else {
                None
            };
            n += g.privatize_range(at, len)?;
            if let Some((page_at, keep_b)) = cow {
                g.ensure(page_at, crate::kv_vmm::PAGE)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(page_at, cow_ptr, keep_b, stream)?;
                    cudarc::driver::result::stream::synchronize(stream)?;
                }
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
        Ok(n)
    }
    fn build_alias_plan(&self, src: usize, dst: usize, reuse: usize) -> Result<Exl3AliasPlan> {
        let ratio = if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio.max(1) } else { 1 };
        let sp = self.pool_planes_typed(src)?;
        let dp = self.pool_planes_typed(dst)?;
        anyhow::ensure!(sp.len() == dp.len(), "kv-vmm: src/dst plane count mismatch");
        let zipped: Vec<(u64, u64, usize, usize, usize, bool)> = sp.into_iter().zip(dp)
            .map(|((sa, rb, div, cap, is_qk), (da, _, _, _, _))| (sa, da, rb, div, cap, is_qk))
            .collect();
        Ok(plan_exl3_alias_ranges(&zipped, reuse, ratio))
    }
    /// Active-lane fork: privatize `dst`, then alias every interior page-aligned immutable 2 MiB
    /// page of `src`'s `[0..reuse)` prefix into `dst` (protected `PROT_READ` in hardware).
    /// Handles 128K, 256K, AND 320K (odd-MiB segment boundaries copy 1 MiB head privately).
    pub fn vmm_alias_fork(&self, src: usize, dst: usize, reuse: usize) -> Result<Exl3AliasPlan> {
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(src != dst, "kv-vmm: alias fork source == destination slot {src}");
        self.vmm_privatize_past(dst, 0)?;
        let v = self.vmm.as_ref().context("kv-vmm: alias fork without a pool")?;
        let plan = self.build_alias_plan(src, dst, reuse)?;
        anyhow::ensure!(plan.shared_pages() > 0 || plan.copy_bytes() > 0,
            "kv-vmm: alias fork of {reuse} tokens has nothing to alias or copy");
        let mut g = v.lock().unwrap();
        anyhow::ensure!(g.mode() == crate::kv_vmm::Mode::Lazy, "kv-vmm: alias fork is lazy-pool only");
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        unsafe { cudarc::driver::result::stream::synchronize(self.stream.stream)?; }
        let want = crate::kv_vmm::rows_grid(reuse + VMM_MARGIN_ROWS, self.max_pos);
        self.vmm_hw_rows[dst].fetch_max(want, Relaxed);
        self.vmm_hw_pool_rows[dst].fetch_max(want, Relaxed);
        if plan.shared_pages() == 0 {
            return Ok(plan);
        }
        self.vmm_rows[dst].store(0, Relaxed);
        self.vmm_pool_rows[dst].store(0, Relaxed);
        // Drop dst's existing private pages covering the interior aligned regions first.
        for r in &plan.ranges {
            if r.shared_len > 0 {
                g.drop_range(r.dst_at + r.head_copy as u64, r.shared_len)?;
            }
        }
        let mut done: Vec<(u64, usize)> = Vec::new();
        for r in &plan.ranges {
            if r.shared_len == 0 { continue; }
            let sa = r.src_at + r.head_copy as u64;
            let da = r.dst_at + r.head_copy as u64;
            match g.alias_range(sa, da, r.shared_len) {
                Ok(_) => done.push((da, r.shared_len)),
                Err(e) => {
                    for (at, len) in done { let _ = g.drop_range(at, len); }
                    crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
                    crate::kv_vmm::SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
                    return Err(e);
                }
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
        Ok(plan)
    }
    /// Drop `dst`'s aliased mappings on a failed fork while preserving `vmm_hw_*` for clean truncate.
    pub fn vmm_alias_rollback(&self, dst: usize, plan: &Exl3AliasPlan) {
        let Some(v) = self.vmm.as_ref() else { return };
        use std::sync::atomic::Ordering::Relaxed;
        let mut g = v.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy { return; }
        let _ = self.dev.bind_to_thread();
        let _ = self.dev.synchronize();
        unsafe { let _ = cudarc::driver::result::stream::synchronize(self.stream.stream); }
        self.vmm_rows[dst].store(0, Relaxed);
        self.vmm_pool_rows[dst].store(0, Relaxed);
        for r in &plan.ranges {
            if r.shared_len > 0 {
                let _ = g.drop_range(r.dst_at + r.head_copy as u64, r.shared_len);
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
    }
    /// Copy each plane's unaligned head/tail bytes and zero any partial-block `qsa_keys` tail
    /// `[reuse .. ceil(reuse/ratio)*ratio)` on `self.stream`.
    pub fn vmm_copy_fork_tail(&self, plan: &Exl3AliasPlan) -> Result<()> {
        let stream = self.stream.stream;
        for r in &plan.ranges {
            if r.head_copy > 0 {
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(r.dst_at, r.src_at, r.head_copy, stream)?;
                }
            }
            if r.tail_copy > 0 {
                let off = (r.head_copy + r.shared_len) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        r.dst_at + off, r.src_at + off, r.tail_copy, stream)?;
                }
            }
            if r.zero_tail > 0 {
                let zoff = (r.head_copy + r.shared_len + r.tail_copy) as u64;
                unsafe {
                    let st = cudarc::driver::sys::cuMemsetD8Async(
                        (r.dst_at + zoff) as cudarc::driver::sys::CUdeviceptr, 0, r.zero_tail, stream);
                    anyhow::ensure!(st == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                        "kv-vmm: qsa_keys tail zero failed: {st:?}");
                }
            }
        }
        Ok(())
    }
    /// TPPOOL (design v3 step 4): unmapped pages left in the lazy pool (None = no lazy pool).
    pub fn vmm_free_pages(&self) -> Option<usize> {
        let g = self.vmm.as_ref()?.lock().unwrap();
        (g.mode() == crate::kv_vmm::Mode::Lazy).then(|| g.free_pages())
    }
    /// Extra mappings beyond the first for physical pages currently aliased across lanes.
    pub fn vmm_shared_mappings(&self) -> usize {
        self.vmm.as_ref().map_or(0, |v| v.lock().unwrap().shared_mappings())
    }
    /// KVPOOL: (pool bytes, mapped bytes, reserved bytes) — None when the pool is off.
    pub fn vmm_stats(&self) -> Option<(usize, usize, usize)> {
        self.vmm.as_ref().map(|v| { let g = v.lock().unwrap(); (g.pool_bytes(), g.mapped_bytes(), g.reserved_bytes()) })
    }
    /// KVPOOL: rows of `slot` currently guaranteed contiguously mapped.
    pub fn vmm_rows_mapped(&self, slot: usize) -> usize {
        self.vmm_rows.get(slot).map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }
    /// KVPOOL: monotonic high-water rows of `slot` (used by idle victim ordering so privatized
    /// or rolled-back slots still get evicted and can never leak pages past floor).
    pub fn vmm_high_water_rows(&self, slot: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let a = self.vmm_hw_rows.get(slot).map_or(0, |x| x.load(Relaxed));
        let b = self.vmm_hw_pool_rows.get(slot).map_or(0, |x| x.load(Relaxed));
        a.max(b)
    }

    /// PFXPOOL2 / Tier 2C: positional planes of `slot` tagged with `is_qsa_keys`.
    fn pool_planes_typed(&self, slot: usize) -> Result<Vec<(u64, usize, usize, usize, bool)>> {
        let w = self.width;
        anyhow::ensure!(slot < w, "pool: slot {slot} >= width {w}");
        let mut v = Vec::new();
        let ratio = if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio.max(1) } else { 1 };
        let nblk = qsa_nblk_stride(self.max_pos, ratio); // issue #41: the kernels' lane stride (was ceil)
        let kv_rb = kv_rowbytes(self.kv_fmt, self.tc.head_dim);
        let hdx_b = self.cfg.indexer_head_dim * 2;
        let mut add = |base: u64, bytes: usize, cap: usize, rb: usize, div: usize, is_qk: bool| -> Result<()> {
            for (at, _) in spill_row_regions(base, bytes, w, slot, cap, rb, 0)? { v.push((at, rb, div, cap, is_qk)); }
            Ok(())
        };
        for l in &self.k_cache { add(*l.device_ptr() as u64, l.len(), self.max_pos, kv_rb, 1, false)?; }
        for l in &self.qsa_keys { if l.len() > 0 { add(*l.device_ptr() as u64, l.len() * 2, self.max_pos, hdx_b, 1, true)?; } }
        for l in &self.qsa_pool { if l.len() > 0 { add(*l.device_ptr() as u64, l.len() * 2, nblk, hdx_b, ratio, false)?; } }
        if let Some(head) = self.mtp.as_ref() {
            if head.kv.len() > 0 {
                add(*head.kv.device_ptr() as u64, head.kv.len(), self.max_pos, kv_rowbytes(self.kv_fmt, self.cfg.head_dim), 1, false)?;
            }
            if let Some(k) = head.qsa_keys.as_ref() { add(*k.device_ptr() as u64, k.len() * 2, self.max_pos, hdx_b, 1, true)?; }
            if let Some(pl) = head.qsa_pool.as_ref() { add(*pl.device_ptr() as u64, pl.len() * 2, nblk, hdx_b, ratio, false)?; }
        }
        Ok(v)
    }

    /// PFXPOOL2: the positional planes of `slot`, in `spill_regions` order: (address of the slot's unit 0, bytes per
    /// unit, rows per unit, units in the plane). A unit is a row, or a pooled QSA block of `indexer_compress_ratio` rows.
    fn pool_planes(&self, slot: usize) -> Result<Vec<(u64, usize, usize, usize)>> {
        Ok(self.pool_planes_typed(slot)?.into_iter().map(|(at, rb, div, cap, _)| (at, rb, div, cap)).collect())
    }

    /// PFXPOOL2: rows a pool entry of `tokens` cached positions holds (the spill tier's row count) and the row grid a
    /// shared prefix is cut on (a pooled QSA block is never split).
    pub fn pool_rows_for(&self, tokens: usize) -> usize {
        let ratio = if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio } else { 1 };
        spill_rows(tokens, ratio, self.max_pos)
    }
    pub fn pool_row_grid(&self) -> usize {
        if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio.max(1) } else { 1 }
    }

    /// PFXPOOL2: (first, end) unit of rows r0..r1 in a plane (r0 on the row grid).
    fn pool_units(r0: usize, r1: usize, div: usize, cap: usize) -> (usize, usize) {
        ((r0 / div).min(cap), r1.div_ceil(div).min(cap))
    }

    /// PFXPOOL2: bytes of positional rows r0..r1 over every plane (deterministic boot geometry).
    pub fn pool_rows_bytes(&self, r0: usize, r1: usize) -> Result<u64> {
        Ok(self.pool_planes(0)?.iter().map(|&(_, rb, div, cap)| {
            let (u0, u1) = Self::pool_units(r0, r1, div, cap);
            (u1.saturating_sub(u0) * rb) as u64
        }).sum())
    }

    /// PFXPOOL2: copy rows r0..r1 of every positional plane of `slot` to `dst`, plane after plane. Compute stream.
    /// Returns the bytes written.
    pub fn pool_capture_rows(&self, slot: usize, r0: usize, r1: usize, dst: u64) -> Result<u64> {
        let mut off = 0u64;
        for (at, rb, div, cap) in self.pool_planes(slot)? {
            let (u0, u1) = Self::pool_units(r0, r1, div, cap);
            let n = u1.saturating_sub(u0) * rb;
            if n > 0 {
                unsafe { cudarc::driver::result::memcpy_dtod_async(dst + off, at + (u0 * rb) as u64, n, self.stream.stream) }?;
            }
            off += n as u64;
        }
        Ok(off)
    }

    /// PFXPOOL2: write rows a..b of every positional plane of `slot` from an entry slab at `src` that holds rows e0..e1
    /// (laid out by `pool_capture_rows`). a and e0 are on the row grid; e0 <= a <= b <= e1. Compute stream, no sync.
    pub fn pool_restore_rows_part(&self, slot: usize, a: usize, b: usize, e0: usize, e1: usize, src: u64) -> Result<()> {
        anyhow::ensure!(e0 <= a && a <= b && b <= e1, "pool: rows {a}..{b} outside the entry's {e0}..{e1}");
        self.vmm_ensure(slot, b)?; // KVPOOL
        let mut off = 0u64;
        for (at, rb, div, cap) in self.pool_planes(slot)? {
            let (eu0, eu1) = Self::pool_units(e0, e1, div, cap);
            let (u0, u1) = Self::pool_units(a, b, div, cap);
            let n = u1.saturating_sub(u0) * rb;
            if n > 0 {
                anyhow::ensure!(u0 >= eu0 && u1 <= eu1, "pool: plane units {u0}..{u1} outside {eu0}..{eu1}");
                let from = src + off + ((u0 - eu0) * rb) as u64;
                unsafe { cudarc::driver::result::memcpy_dtod_async(at + (u0 * rb) as u64, from, n, self.stream.stream) }?;
            }
            off += (eu1.saturating_sub(eu0) * rb) as u64;
        }
        Ok(())
    }

    /// PFXPOOL: bytes of one WP16 checkpoint on this rank (pool entries carry copies).
    pub fn ckpt_bytes(&self) -> u64 { self.ckpt_layout().bytes() as u64 }

    /// Serialized v6 file sizes `(base, full)` without and with the WP16 checkpoints,
    /// computed before any device-to-host copy or host allocation.
    pub(crate) fn spill_capture_sizes(&self, slot: usize, tokens: usize,
                                      cks: &[(u64, u64, &RecurCkpt)]) -> Result<(u64, u64)> {
        anyhow::ensure!(tokens > 0 && tokens <= self.max_pos, "spill: tokens {tokens} out of range");
        let regions = self.spill_regions(slot, tokens)?;
        let total = regions.iter().map(|(_, b)| *b).sum();
        let checkpoints = cks.iter().map(|(_, _, ck)| ck.spill_bytes()).sum();
        Ok((crate::kv_spill::capture_file_bytes(total, 0, 0) as u64,
            crate::kv_spill::capture_file_bytes(total, checkpoints, cks.len()) as u64))
    }

    /// LANERES2 (`--kv-spill`): serialize slot's prefix snapshot into `out` (GB10SPIL, payload version SPILL_PAYLOAD_VERSION):
    /// 8B magic, u32 version, u64 tokens, u64 region count, u64 payload bytes, the raw regions
    /// in spill_regions order, then the 2 host PLE ring ids. Bit-exact by construction: every
    /// region is a memcpy of the exact device words the serving path reads. IMAGE PROMPTS INCLUDED (PFXPOOL4
    /// note, 2026-11-22 — the old "TEXT-ONLY" claim was never enforced and is wrong about the engine): the
    /// per-slot VIS rope rows are NOT part of any cache payload because they are per-REQUEST state — admit arms
    /// them (vision_setup) for the full incoming prompt before any restore, and RoPE rotation is baked into the
    /// K rows at write, so the row slab ports unchanged between lanes. D2H runs on the NULL stream through a reused pinned
    /// staging chunk (the PinnedHost pattern, WP05): the compute stream is synchronized first
    /// so the planes' writers retire, then chunked copies run (~5 GB/s on .13, ~0.1 s per
    /// 0.5-GiB snapshot). Evictions are rare and the admission round is dominated by the next
    /// conversation's prefill; the DISK write is the async part (kv_spill::Store writer thread).
    /// SPILLTRUNC: `ck_c` + `cks` (ascending (position, prefix_key, checkpoint)) are the lane's WP16 checkpoints
    /// for THIS conversation (Wp16::ckpts_under + kv_spill::prefix_keys); they ride the file in the section the
    /// payload format gained at version 6, so a later prompt that is a TRUNCATED prefix of `tokens` can resume at
    /// a carried boundary (spill_trunc_restore) instead of eating a full re-prefill — the checkpoint bytes are
    /// sized from the checkpoint layout and D2H-copied through the same pinned staging as regions.
    /// Returns `fixed`: the file bytes that do NOT scale with rows (both headers + the state planes + hist + the
    /// checkpoint section) — kv_spill::Policy::trunc_read prices a truncated restore with it.
    pub fn spill_capture(&self, slot: usize, tokens: usize, out: &mut Vec<u8>, ck_c: u32,
                         cks: &[(u64, u64, &RecurCkpt)]) -> Result<u64> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        anyhow::ensure!(tokens > 0 && tokens <= self.max_pos, "spill: tokens {tokens} out of range");
        let regions = self.spill_regions(slot, tokens)?;
        let total: usize = regions.iter().map(|(_, b)| *b).sum();
        let checkpoint_bytes = cks.iter().map(|(_, _, ck)| ck.spill_bytes()).sum();
        let file_bytes = crate::kv_spill::capture_file_bytes(total, checkpoint_bytes, cks.len());
        out.clear();
        // Reserve the exact final size in one allocation so appending WP16 checkpoints never
        // reallocates and transiently holds both old and new GiB-scale buffers in host RAM.
        out.try_reserve_exact(file_bytes).context("spill: reserve capture buffer")?;
        out.resize(72, 0); // LANERES3: outer 36B (kv_spill::finalize_header) + inner 36B
        // body header (GB10SPIL) that spill_restore parses — LANERES2 shipped the capture
        // without it (restores never engaged on hardware, so every restore would have
        // died "bad magic/length"; first exercised by LANERES3's TP tier).
        // order: retire ALL device work (the planes' writers run on the compute stream) before
        // the NULL-stream DtoH reads them; device-wide is stronger than stream sync and this
        // path is rare + dominated by the next prefill.
        self.dsync()?;
        const CHUNK: usize = crate::kv_spill::CAPTURE_CHUNK_BYTES;
        let largest_ckpt = cks.iter().map(|(_, _, ck)| ck.spill_bytes()).max().unwrap_or(0);
        let mut pin = PinnedHost::new(&self.dev, CHUNK.min(total.max(largest_ckpt).max(16)))?;
        for (src, bytes) in &regions {
            let mut left = *bytes;
            let mut at = *src;
            while left > 0 {
                let n = left.min(CHUNK);
                pin.dtoh(0, at, n)?;
                self.dsync()?;
                out.extend_from_slice(pin.as_bytes(0, n));
                at += n as u64;
                left -= n;
            }
        }
        // the inner body header the restore parses (magic, ver, tokens, nreg, total):
        out[36..44].copy_from_slice(b"GB10SPIL");
        out[44..48].copy_from_slice(&SPILL_PAYLOAD_VERSION.to_le_bytes());
        out[48..56].copy_from_slice(&(tokens as u64).to_le_bytes());
        out[56..64].copy_from_slice(&(regions.len() as u64).to_le_bytes());
        out[64..72].copy_from_slice(&(total as u64).to_le_bytes());
        let h = snap.hist.lock().unwrap();
        out.extend_from_slice(&h[slot * 2].to_le_bytes());
        out.extend_from_slice(&h[slot * 2 + 1].to_le_bytes());
        // SPILLTRUNC section: trailer, table, then the checkpoint words (table order). The grid `ck_c` records
        // the chunk width they were taken at: Wp16::resume_point only honors a checkpoint store built at THIS
        // run's width, so a capture from a foreign grid is stored honestly and simply never offered (lookup_at).
        let nck = cks.len() as u64;
        let snap_bytes: u64 = {
            let k = self.pool_n_snap()?;
            regions[regions.len().saturating_sub(k)..].iter().map(|(_, b)| *b as u64).sum()
        };
        let fixed = crate::kv_spill::capture_file_bytes(snap_bytes as usize, checkpoint_bytes, nck as usize) as u64;
        out.extend_from_slice(&(cks.len() as u32).to_le_bytes());
        out.extend_from_slice(&ck_c.to_le_bytes());
        out.extend_from_slice(&fixed.to_le_bytes());
        for (pos, key, ck) in cks {
            out.extend_from_slice(&pos.to_le_bytes());
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&ck.hist()[0].to_le_bytes());
            out.extend_from_slice(&ck.hist()[1].to_le_bytes());
        }
        for (_, _, ck) in cks {
            let (at0, bytes) = ck.spill_span();
            let mut left = bytes;
            let mut at = at0;
            while left > 0 {
                let n = left.min(CHUNK);
                pin.dtoh(0, at, n)?;
                self.dsync()?;
                out.extend_from_slice(pin.as_bytes(0, n));
                at += n as u64;
                left -= n;
            }
        }
        debug_assert_eq!(out.len(), file_bytes);
        Ok(fixed)
    }

    /// LANERES2: restore a spill_capture payload into `slot`. The position planes go to the
    /// LIVE planes (rows 0..tokens), the recurrent snapshot into the snapshot buffers (the
    /// caller then runs restore_slot, exactly like a prefix-cache hit), the PLE ring ids into
    /// the snapshot's hist. Any mismatch (magic/version/shape — a different model or flag set
    /// captured the file) is an Err: the caller falls back to re-prefill and counts it; the
    /// server never refuses a request over a spilled snapshot.
    /// LANERES3: the parse-only half of `spill_restore` — validates a payload (magic,
    /// version, shape against THIS model's regions) without touching GPU state, so the
    /// TP tier can agree the PARSE outcome across ranks before either side restores: a
    /// payload one rank cannot parse is dropped everywhere (graceful re-prefill), never
    /// a post-agree fatal. Returns the payload's token count.
    pub fn spill_restore_check(&self, slot: usize, payload: &[u8]) -> Result<usize> {
        // payload = Store::get's payload (the OUTER file header is already stripped):
        // inner GB10SPIL header (36B), the regions, then the 8B hist tail. Both TP callers
        // pass exactly this; treating it as the whole file double-strips 36B and rejects
        // every capture (lr3dbg receipt, 2026-10-22).
        anyhow::ensure!(payload.len() >= 44, "spill: file too short");
        let bytes = payload;
        anyhow::ensure!(bytes.len() >= 44 && &bytes[0..8] == b"GB10SPIL", "spill: bad magic/length");
        let ver = u32::from_le_bytes(bytes[8..12].try_into()?);
        anyhow::ensure!(ver == SPILL_PAYLOAD_VERSION, "spill: payload version {ver}, this build reads {SPILL_PAYLOAD_VERSION} \
                        (older files: dropped, re-prefill)");
        let tokens = u64::from_le_bytes(bytes[12..20].try_into()?) as usize;
        let nreg = u64::from_le_bytes(bytes[20..28].try_into()?) as usize;
        let total = u64::from_le_bytes(bytes[28..36].try_into()?) as usize;
        // SPILLTRUNC: the v6 checkpoint section after the hist tail must match THIS model's checkpoint size
        anyhow::ensure!((total as u64).saturating_add(36 + 8 + 16) <= bytes.len() as u64,
                        "spill: missing checkpoint-section trailer");
        let nck = u32::from_le_bytes(bytes[36 + total + 8..36 + total + 12].try_into()?) as usize;
        anyhow::ensure!(bytes.len() as u64
            == 36u64 + total as u64 + 8 + 16
            + (nck as u64) * (crate::kv_spill::CK_TABLE_ENTRY_BYTES + self.ckpt_bytes()),
                        "spill: payload length mismatch");
        anyhow::ensure!(tokens > 0 && tokens <= self.max_pos, "spill: tokens {tokens} out of range");
        let regions = self.spill_regions(slot, tokens)?;
        anyhow::ensure!(regions.len() == nreg, "spill: region count {} != {nreg}", regions.len());
        anyhow::ensure!(total == regions.iter().map(|(_, b)| *b).sum::<usize>(),
                        "spill: payload bytes {total} != this model's regions (flags/model changed since capture)");
        Ok(tokens)
    }

    pub fn spill_restore(&self, slot: usize, payload: &[u8]) -> Result<usize> {
        // payload = Store::get's payload: the capture body (its own 36B header: MAGIC, ver,
        // tokens, nreg, total), then the regions, then the 8B hist tail.
        let tokens = self.spill_restore_check(slot, payload)?;
        self.vmm_ensure(slot, spill_rows(tokens, if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio } else { 1 }, self.max_pos))?; // KVPOOL
        let bytes = payload;
        let total = u64::from_le_bytes(bytes[28..36].try_into()?) as usize;
        self.dsync()?;
        const CHUNK: usize = 64 << 20;
        let mut pin = PinnedHost::new(&self.dev, CHUNK.min(total.max(16)))?;
        let regions = self.spill_regions(slot, tokens)?; // LANERES3: re-derive (the check validated them)
        let mut off = 36usize;
        for (dst, dbytes) in &regions {
            let mut left = *dbytes;
            let mut at = *dst;
            while left > 0 {
                let n = left.min(CHUNK);
                pin.copy_from_slice(0, &bytes[off..off + n]);
                pin.htod(0, at, n)?;
                self.dsync()?;
                at += n as u64;
                left -= n;
                off += n;
            }
        }
        let snap = self.snap.as_ref().unwrap();
        let h0 = i32::from_le_bytes(bytes[off..off + 4].try_into()?);
        let h1 = i32::from_le_bytes(bytes[off + 4..off + 8].try_into()?);
        let mut h = snap.hist.lock().unwrap();
        h[slot * 2] = h0;
        h[slot * 2 + 1] = h1;
        Ok(tokens)
    }

    /// SPILLTRUNC: restore a snapshot DEEPER than the incoming prompt at the deepest carried checkpoint
    /// `q <= want`. Payload bytes arrive through `read` (payload-relative spans — the pool wires them to
    /// `kv_spill::Store::read_at`): only the inner header, each ROW region's 0..q prefix, the checkpoint table
    /// and the ONE consumed checkpoint are ever read; the snapshot's state planes and hist describe depth n and
    /// are NOT usable at q, so a truncated restore is rows + carried checkpoint — never the snapshot's own state
    /// (which regions survive truncation, as demanded: every positional row plane YES; conv/S/PLE/carry/hist at
    /// n NO — the checkpoint at q replaces them, installed via `ckpt_restore` by the WP16 resume that picks up
    /// the caller's `Wp16::install`). `prompt` is the incoming prompt: the engine redoes the FULL proof itself
    /// (`0 < pos <= prompt.len()` and `conv_key(prompt[..pos]) ==` the table's key — kv_spill::conv_key, the same
    /// FNV the capture wrote), never trusting the caller's decision — and resumes at the deepest proven q. The
    /// policy ran the identical proof on the identical tokens, so both land on the same q by construction.
    /// Returns (q, checkpoint at q incl. its host PLE pair). Any Err = fall back to a plain miss (never a failed
    /// round; under TP the Ok/Err outcome rides the SpillFlag agree BEFORE anything is installed, so the ranks
    /// stay identical). The lane's rows 0..q are already written when Ok is returned.
    pub fn spill_trunc_restore(&self, slot: usize, prompt: &[u32], c: usize,
                               read: &mut dyn FnMut(u64, usize) -> Result<Vec<u8>>) -> Result<(usize, RecurCkpt)> {
        let want = prompt.len();
        let hdr = read(0, 36)?;
        anyhow::ensure!(&hdr[0..8] == b"GB10SPIL", "spill-trunc: bad magic");
        let ver = u32::from_le_bytes(hdr[8..12].try_into()?);
        anyhow::ensure!(ver == SPILL_PAYLOAD_VERSION, "spill-trunc: payload version {ver}");
        let tokens = u64::from_le_bytes(hdr[12..20].try_into()?) as usize;
        let nreg = u64::from_le_bytes(hdr[20..28].try_into()?) as usize;
        let total = u64::from_le_bytes(hdr[28..36].try_into()?) as usize;
        anyhow::ensure!(tokens > 0 && tokens <= self.max_pos, "spill-trunc: tokens {tokens} out of range");
        anyhow::ensure!(want < tokens, "spill-trunc: want {want} >= snapshot depth {tokens} (that is a full restore)");
        let regions_n = self.spill_regions(slot, tokens)?;
        anyhow::ensure!(regions_n.len() == nreg, "spill-trunc: region count {} != {nreg}", regions_n.len());
        anyhow::ensure!(total as u64 == regions_n.iter().map(|(_, b)| *b as u64).sum::<u64>(),
                        "spill-trunc: payload bytes {total} != this model's regions (flags/model changed)");
        let ck_b = self.ckpt_bytes() as usize;
        let troff = 36 + total + 8;
        let tr = read(troff as u64, 16)?;
        let nck = u32::from_le_bytes(tr[0..4].try_into()?) as usize;
        let ck_c = u32::from_le_bytes(tr[4..8].try_into()?) as usize;
        anyhow::ensure!(ck_c == c && ck_c > 0, "spill-trunc: carried grid C={ck_c}, this run uses C={c}");
        const CKE: usize = crate::kv_spill::CK_TABLE_ENTRY_BYTES as usize; // (pos, prefix key, hist pair)
        let tab = read((troff + 16) as u64, nck.checked_mul(CKE).ok_or_else(|| anyhow::anyhow!("spill-trunc: nck absurd"))?)?;
        let mut q = 0usize;
        let mut qi = usize::MAX;
        let mut hist = [0i32; 2];
        for i in 0..nck {
            let e = &tab[i * CKE..i * CKE + CKE];
            let pos = u64::from_le_bytes(e[0..8].try_into()?) as usize;
            let key = u64::from_le_bytes(e[8..16].try_into()?);
            if pos > 0 && pos <= want && pos > q && crate::kv_spill::conv_key(&prompt[..pos]) == key {
                q = pos;
                qi = i;
                hist = [i32::from_le_bytes(e[16..20].try_into()?), i32::from_le_bytes(e[20..24].try_into()?)];
            }
        }
        anyhow::ensure!(q > 0, "spill-trunc: no carried checkpoint at-or-below {want}");
        self.vmm_ensure(slot, spill_rows(q, if self.cfg.has_indexer() { self.cfg.indexer_compress_ratio } else { 1 }, self.max_pos))?; // KVPOOL
        let regions_q = self.spill_regions(slot, q)?;
        anyhow::ensure!(regions_q.len() == regions_n.len(), "spill-trunc: region count changed with depth");
        let nsnap = self.pool_n_snap()?;
        self.dsync()?;
        const CHUNK: usize = 64 << 20;
        let mut pin = PinnedHost::new(&self.dev, CHUNK.min(total.max(ck_b).max(16)))?;
        // rows only: every row region starts at its plane's row 0 at any depth, so the file's region-i span at
        // its n-depth offset, cut to the q-depth size, is exactly rows 0..q of that plane
        let mut off_n = 36usize;
        for i in 0..regions_n.len().saturating_sub(nsnap) {
            let (dst, bytes_n) = regions_n[i];
            let bytes_q = regions_q[i].1;
            anyhow::ensure!(bytes_q <= bytes_n && regions_q[i].0 == dst, "spill-trunc: region {i} changed with depth");
            let (mut left, mut at, mut soff) = (bytes_q, dst, off_n);
            while left > 0 {
                let n = left.min(CHUNK);
                let b = read(soff as u64, n)?;
                anyhow::ensure!(b.len() == n, "spill-trunc: short span at {soff}");
                pin.copy_from_slice(0, &b);
                pin.htod(0, at, n)?;
                self.dsync()?;
                at += n as u64;
                soff += n;
                left -= n;
            }
            off_n += bytes_n;
        }
        // the consumed checkpoint: upload into a fresh buffer + carry its host PLE pair; the WP16 resume branch
        // (prefill) installs it over the lane exactly like any other checkpoint resume
        let mut ck = self.ckpt_alloc()?;
        anyhow::ensure!(ck.spill_bytes() == ck_b, "spill-trunc: checkpoint size changed since capture");
        let cb = read((troff + 16) as u64 + (nck as u64) * (CKE as u64) + (qi as u64) * (ck_b as u64), ck_b)?;
        anyhow::ensure!(cb.len() == ck_b, "spill-trunc: short checkpoint span");
        let (mut left, mut at, mut soff) = (ck_b, ck.spill_span().0, 0usize);
        while left > 0 {
            let n = left.min(CHUNK);
            pin.copy_from_slice(0, &cb[soff..soff + n]);
            pin.htod(0, at, n)?;
            self.dsync()?;
            at += n as u64;
            soff += n;
            left -= n;
        }
        ck.set_hist(hist);
        Ok((q, ck))
    }

    fn copy_slot_state(&self, slot: usize, psc: &PrefillScratch, save: bool) -> Result<()> {
        let snap = self.snap.as_ref().context("prefix snapshots not allocated")?;
        let cfg = &self.tc; // TP-B: the trunk's per-rank geometry
        let l = Launcher { dev: &self.dev, stream: &self.stream };
        let grid = |n: usize| ((((n as u64) + 255) / 256) as u32, 1, 1);
        let per_conv = (cfg.key_dim() * 2 + cfg.value_dim()) * cfg.conv_kernel;
        let per_s = cfg.lin_num_v_heads * cfg.lin_k_dim * cfg.lin_v_dim;
        let rw = cfg.hc_count.max(1) * cfg.hidden_size;
        let mut cp = |live: u64, sn: u64, n: usize| -> Result<()> {
            let off = (slot * n) as i64;
            let (dst, src) = if save { (sn, live) } else { (live, sn) };
            xqlaunch!(l, "xq_copy_f32", grid(n), (256, 1, 1), 0, (dst, src, n as i64, off, off))?;
            Ok(())
        };
        for (lv, sv) in self.conv_state.iter().zip(snap.conv.iter()) {
            cp(*lv.device_ptr() as u64, *sv.device_ptr() as u64, per_conv)?;
        }
        for (lv, sv) in self.s_state.iter().zip(snap.s.iter()) {
            cp(*lv.device_ptr() as u64, *sv.device_ptr() as u64, per_s)?;
        }
        // PLE f16 ring row = 10240*9 halves = 46080 f32 words
        cp(*self.ple_state.device_ptr() as u64, *snap.ple.device_ptr() as u64, 10240 * 9 / 2)?;
        // head-fill carry: psc holds ONE carry (the slot being prefilled); the snapshot keeps one per slot
        {
            let (dst, src, doff, soff) = if save {
                (*snap.carry.device_ptr() as u64, *psc.hfill_carry.device_ptr() as u64, (slot * rw) as i64, 0i64)
            } else {
                (*psc.hfill_carry.device_ptr() as u64, *snap.carry.device_ptr() as u64, 0i64, (slot * rw) as i64)
            };
            if psc.hfill_carry.len() >= rw {
                xqlaunch!(l, "xq_copy_f32", grid(rw), (256, 1, 1), 0, (dst, src, rw as i64, doff, soff))?;
            }
        }
        let mut live = self.ple_hist.lock().unwrap();
        let mut sh = snap.hist.lock().unwrap();
        if save { sh[slot * 2] = live[slot * 2]; sh[slot * 2 + 1] = live[slot * 2 + 1]; }
        else { live[slot * 2] = sh[slot * 2]; live[slot * 2 + 1] = sh[slot * 2 + 1]; }
        Ok(())
    }

    /// Argmax ids of the last forward_step, read back to host (serve prefill uses this
    /// to capture the first generated token).
    pub fn argmax_host(&self, sc: &Scratch) -> Result<Vec<u32>> {
        let v = self.dtoh(&sc.argmax)?;
        Ok(v.iter().map(|&x| x as u32).collect())
    }
    pub fn max_pos(&self) -> usize { self.max_pos }
    /// Host bytes held by the RAM-resident PLE n-gram table ([ple-ram], see ple_ram_load);
    /// 0 when the table is read through the page cache (pread) or the model has no PLE. These are
    /// ordinary host Vec pages — invisible to nvidia-smi — but on GB10 they come out of the same
    /// unified pool cuMemGetInfo reports, so they are part of a load's measured footprint.
    pub fn ple_ram_bytes(&self) -> u64 {
        self.ple.as_ref().and_then(|p| p.ram.get())
            .map(|r| r.iter().map(|v| v.len() as u64).sum()).unwrap_or(0)
    }
    /// CF-P1d `--ple-ram auto`: called once the boot has allocated every lane's KV, scratch, graphs and the vision
    /// tower. Moves the n-gram table into RAM iff it fits with headroom to spare (16 GiB base +
    /// `--ple-headroom-per-lane-gb` per additional lane; default per-lane 0 = the old fixed 16 GiB
    /// — PR #17 ported as opt-in), measured now; otherwise it stays on SSD (identical output,
    /// ~1-2% decode) and the log says why. No-op for ram / ssd or a model without PLE.
    pub fn ple_promote_auto(&self) -> Result<()> {
        let Some(p) = self.ple.as_ref() else { return Ok(()) };
        if ple_mode() != "auto" || p.ram.get().is_some() { return Ok(()); }
        let per = p.rows_per_shard as usize * p.row_bytes;
        let need = per as u64 * p.shards.len() as u64;
        let avail = mem_available_bytes();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let headroom = ple_auto_headroom(self.width);
        if avail < need + headroom {
            crate::boot_report::notice(&format!("PLE n-gram table: stays on SSD (--ple-ram auto: after the boot {:.1} GiB are free, the table needs {:.1} GiB + {:.1} GiB headroom; \
                      output is identical, decode ~1-2% slower; fewer lanes / a shorter --max-seq-len would let it move to RAM)",
                     gib(avail), gib(need), headroom as f64 / (1u64 << 30) as f64));
            p.ensure_local_ssd_cache()?;
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let t = match p.fx.as_ref() {
            Some(fx) => fp4l_fwd::ple_fx_ram(&p.shards, fx, p.rows_per_shard)?, // FP4L: interleaved 90-B rows
            None => ple_read_table(&p.shards, &p.shard_data_off, per)?,
        };
        let _ = p.ram.set(t);
        crate::boot_report::notice(&format!("PLE n-gram table moved to RAM: {:.1} GiB in {:.1}s (--ple-ram auto; {:.1} GiB were free after the boot)",
                 gib(need), t0.elapsed().as_secs_f32(), gib(avail)));
        Ok(())
    }

    /// PLE n-gram table residency label for receipts: "on" (RAM-resident), "pread" (page cache),
    /// or "none" (the model has no PLE).
    pub fn ple_residency(&self) -> &'static str {
        match self.ple.as_ref() {
            None => "none",
            Some(p) if p.ram.get().is_some() => "on",
            Some(_) => "pread",
        }
    }

    /// S-A3-f-g: staging size (u16 elements) for the prefill reconstruct path —
    /// the largest trunk dense matrix the wide-M arm will dequant per call.
    /// lm_head is excluded (it only ever runs at m=1 in prefill and stays trellis).
    pub fn recon_staging_elems(&self) -> usize {
        let mut mx = 0usize;
        let mut scan = |q: &Quad| mx = mx.max(q.k as usize * q.n as usize);
        for l in &self.layers {
            match &l.mixer {
                Mixer::Gdn(g) => { scan(&g.in_qkv); scan(&g.in_z); scan(&g.out_proj); }
                Mixer::Attn(a) => { scan(&a.q_proj); scan(&a.k_proj); scan(&a.v_proj); scan(&a.o_proj); }
            }
            scan(&l.moe.sh_gate);
            scan(&l.moe.sh_up);
            scan(&l.moe.sh_down);
        }
        // TP4 boot fix (2026-10-17): the MTP head is REPLICATED at every world, so its
        // full-width quads (dense-MLP sh_* at h x mi, fc_*, draft attn) exceed the trunk
        // scan's max once the trunk slices shrink at world >= 4 — the node's boot recon
        // dry-run then trips "recon staging too small: need 16777216 have 12582912"
        // (9B pack, world=4). Scan the draft head's chain quads with the same rule.
        if let Some(mtp) = &self.mtp {
            scan(&mtp.moe.sh_gate);
            scan(&mtp.moe.sh_up);
            scan(&mtp.moe.sh_down);
            scan(&mtp.fc_hidden);
            scan(&mtp.fc_embed);
            scan(&mtp.attn.q_proj); scan(&mtp.attn.k_proj); scan(&mtp.attn.v_proj); scan(&mtp.attn.o_proj);
        }
        mx
    }

}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_usize(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 { 0 } else { (a / gcd_usize(a, b)).saturating_mul(b) }
}

/// Align virtual `max_pos` up under `--kv-pool lazy` (0 extra physical KV bytes) so every lane's
/// K/V (`2*nkv*max_pos*kv_rb`) and QSA-key (`max_pos*hdx_b`) slot strides are multiples of 2 MiB.
pub(crate) fn lazy_vmm_aligned_max_pos(max_pos: usize, kv_rb: usize, hdx_b: usize) -> usize {
    let page = crate::kv_vmm::PAGE;
    let kv_step = page / gcd_usize(2 * kv_rb.max(1), page);
    let qk_step = if hdx_b > 0 { page / gcd_usize(hdx_b, page) } else { 1 };
    let step = lcm_usize(kv_step, qk_step).max(1);
    let aligned = max_pos.div_ceil(step).saturating_mul(step);
    if aligned > max_pos && check_max_pos_packable(aligned).is_ok() {
        aligned
    } else {
        max_pos
    }
}

/// One positional segment's 3-piece interior aliasing plan for an EXL3/FP4L active-lane fork:
/// `[0..head_copy)` copied privately (handles odd-MiB segment boundaries at 320K),
/// `[head_copy..head_copy+shared_len)` page-aligned zero-copy alias (hardware `PROT_READ`),
/// `[head_copy+shared_len..total)` copied privately, plus optional `zero_tail` for partial-block `qsa_keys`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3AliasRange {
    pub src_at: u64,
    pub dst_at: u64,
    pub head_copy: usize,
    pub shared_len: usize,
    pub tail_copy: usize,
    pub zero_tail: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exl3AliasPlan {
    pub ranges: Vec<Exl3AliasRange>,
}

impl Exl3AliasPlan {
    pub fn shared_pages(&self) -> usize {
        self.ranges.iter().map(|r| r.shared_len / crate::kv_vmm::PAGE).sum()
    }
    pub fn copy_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.head_copy + r.tail_copy).sum()
    }
}

/// Pure 3-piece interior aliasing planner (unit-tested with no GPU across 128K, 256K, 320K, and `qsa_pool`).
pub(crate) fn plan_exl3_alias_ranges(
    planes: &[(u64, u64, usize, usize, usize, bool)],
    reuse: usize,
    ratio: usize,
) -> Exl3AliasPlan {
    let page = crate::kv_vmm::PAGE;
    let page64 = page as u64;
    let ratio = ratio.max(1);
    let mut ranges = Vec::with_capacity(planes.len());
    for &(src_at, dst_at, rb, div, cap, is_qk) in planes {
        // Pooled QSA planes MUST use floor (`reuse / div`) so any partial pooled block at `reuse`
        // is never aliased RO (suffix prefill recomputes that block in `qsa_pool_range_b`).
        let imm_units = if div > 1 { (reuse / div).min(cap) } else { reuse.min(cap) };
        let total = imm_units * rb;
        let zero_tail = if is_qk && ratio > 1 {
            let aligned_end = (reuse.div_ceil(ratio) * ratio).min(cap);
            aligned_end.saturating_sub(imm_units) * rb
        } else {
            0
        };
        if total == 0 && zero_tail == 0 {
            continue;
        }
        let (head_copy, shared_len, tail_copy) = if total >= page && src_at % page64 == dst_at % page64 {
            let phase = (src_at % page64) as usize;
            let head = if phase == 0 { 0 } else { page - phase };
            if total >= head + page {
                let rem = total - head;
                let shared = (rem / page) * page;
                (head, shared, rem - shared)
            } else {
                (0, 0, total)
            }
        } else {
            (0, 0, total)
        };
        ranges.push(Exl3AliasRange { src_at, dst_at, head_copy, shared_len, tail_copy, zero_tail });
    }
    Exl3AliasPlan { ranges }
}

/// Write ranges a resuming EXL3/FP4L lane writes from `keep_rows` onward (uses floor block index
/// for `qsa_pool` so any straddling pooled block is privatized before `qsa_pool_range_b`).
fn exl3_write_ranges_past(planes: &[(u64, usize, usize, usize)], keep_rows: usize) -> Vec<(u64, usize)> {
    let mut out = Vec::with_capacity(planes.len());
    for &(at, rb, div, cap) in planes {
        let keep_units = if div > 1 { (keep_rows / div).min(cap) } else { keep_rows.min(cap) };
        if keep_units < cap {
            out.push((at + (keep_units * rb) as u64, (cap - keep_units) * rb));
        }
    }
    out
}

#[cfg(test)]
mod alias_plan_tests {
    use super::*;
    use crate::kv_vmm::PAGE;

    #[test]
    fn alias_plan_256k_aligned_and_qsa_pool_floor() {
        let base = 0x1_0000_0000u64;
        let max_pos = 262_144usize;
        let kv_rb = 272usize; // q8 KV row
        let seg_b = max_pos * kv_rb; // 68 MiB (multiple of 2 MiB)
        let hdx_b = 256usize; // bf16 QSA key row
        let ratio = 16usize;
        let nblk = max_pos / ratio;
        let qk_seg = max_pos * hdx_b; // 64 MiB
        let qp_seg = nblk * hdx_b; // 4 MiB
        let planes = vec![
            (base, base + (2 * seg_b) as u64, kv_rb, 1, max_pos, false),
            (base + 0x4000_0000, base + 0x4000_0000 + qk_seg as u64, hdx_b, 1, max_pos, true),
            (base + 0x8000_0000, base + 0x8000_0000 + qp_seg as u64, hdx_b, ratio, nblk, false),
        ];
        // reuse = 100_005 (not a multiple of ratio=16):
        // - KV: 100_005 * 272 = 27_201_360 -> 12 full 2 MiB pages (25_165_824), 2_035_536 tail
        // - qsa_keys: 100_005 * 256 = 25_601_280 -> 12 full pages, zero_tail = 11 * 256 = 2816
        // - qsa_pool: floor(100_005/16) = 6250 blocks * 256 = 1_600_000 (< 2 MiB -> 0 shared, copy 1_600_000)
        let plan = plan_exl3_alias_ranges(&planes, 100_005, ratio);
        assert_eq!(plan.ranges.len(), 3);
        assert_eq!(plan.ranges[0].head_copy, 0);
        assert_eq!(plan.ranges[0].shared_len, 12 * PAGE);
        assert_eq!(plan.ranges[0].tail_copy, 100_005 * kv_rb - 12 * PAGE);
        assert_eq!(plan.ranges[0].zero_tail, 0);
        assert_eq!(plan.ranges[1].head_copy, 0);
        assert_eq!(plan.ranges[1].shared_len, 12 * PAGE);
        assert_eq!(plan.ranges[1].zero_tail, (100_016 - 100_005) * hdx_b);
        assert_eq!(plan.ranges[2].shared_len, 0);
        assert_eq!(plan.ranges[2].tail_copy, (100_005 / ratio) * hdx_b);
    }

    #[test]
    fn alias_plan_320k_odd_mib_segment_uses_3_piece_interior_aliasing() {
        let base = 0x2_0000_0000u64;
        let max_pos = 327_680usize;
        let kv_rb = 272usize;
        let seg_b = max_pos * kv_rb; // 85 MiB (odd MiB!)
        assert_eq!(seg_b % PAGE, 1 << 20);
        // Slot stride for 2*nkv=4 segments = 340 MiB (even -> 2 MiB aligned!), so odd segment
        // starts at +1 MiB on BOTH src and dst!
        let slot_b = 4 * seg_b;
        let src_odd = base + seg_b as u64;
        let dst_odd = base + (slot_b + seg_b) as u64;
        assert_eq!(src_odd % PAGE as u64, 1 << 20);
        assert_eq!(dst_odd % PAGE as u64, 1 << 20);
        // qsa_pool at 320K: nblk = 20480, qp_seg = 5 MiB (odd!) -> src_slot0 % PAGE == 0,
        // dst_slot1 % PAGE == 1 MiB -> phase mismatch -> copy-only fallback!
        let qp_base = 0x4_0000_0000u64;
        let qp_seg = (max_pos / 16) * 256; // 5 MiB
        let planes = vec![
            (src_odd, dst_odd, kv_rb, 1, max_pos, false),
            (qp_base, qp_base + qp_seg as u64, 256, 16, max_pos / 16, false),
        ];
        let plan = plan_exl3_alias_ranges(&planes, 32_768, 16);
        // Odd KV segment: 32_768 * 272 = 8_912_896 B (8.5 MiB) -> 1 MiB head + 6 MiB (3 pages) interior + 1.5 MiB tail!
        assert_eq!(plan.ranges[0].head_copy, 1 << 20);
        assert_eq!(plan.ranges[0].shared_len, 3 * PAGE);
        assert_eq!(plan.ranges[0].tail_copy, 32_768 * kv_rb - (1 << 20) - 3 * PAGE);
        assert_eq!((src_odd + plan.ranges[0].head_copy as u64) % PAGE as u64, 0);
        assert_eq!((dst_odd + plan.ranges[0].head_copy as u64) % PAGE as u64, 0);
        // Phase-mismatched qsa_pool falls back cleanly to copy-only.
        assert_eq!(plan.ranges[1].head_copy, 0);
        assert_eq!(plan.ranges[1].shared_len, 0);
        assert_eq!(plan.ranges[1].tail_copy, (32_768 / 16) * 256);
    }

    #[test]
    fn lazy_vmm_max_pos_aligns_odd_headroom_for_zero_copy_aliasing() {
        // --max-seq-len 262144 passes max_pos=262145 (+1 headroom); q8 (272 B) + QSA (256 B)
        // aligns to 327680 so slot_stride % 2 MiB == 0 for both K/V and QSA-key planes.
        assert_eq!(lazy_vmm_aligned_max_pos(262_145, 272, 256), 327_680);
        assert_eq!(lazy_vmm_aligned_max_pos(131_073, 272, 256), 196_608);
        assert_eq!(lazy_vmm_aligned_max_pos(262_145, 144, 256), 327_680);
        assert_eq!(lazy_vmm_aligned_max_pos(262_145, 512, 256), 270_336);
        // Near MAX_PACKED_POS where rounding up would overflow 20-bit packings: stays packable.
        assert_eq!(lazy_vmm_aligned_max_pos(1_048_575, 272, 256), 1_048_575);
    }
}
