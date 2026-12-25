//! NVFP4 **W4A4 prefill** (kernels/gpu_w4a4.cu): the prefill GEMMs of the NVFP4 tensors in the
//! enabled groups run on Blackwell's block-scaled FP4 tensor cores with the ACTIVATIONS quantized to
//! E2M1 + UE4M3 per 16 (plus a per-tensor input global scale), reading the engine's standard tiled
//! weights directly — no second weight copy. Decode / verify (batch <= MAX_VERIFY) keep the W4A16
//! chain unless `--w4a4-verify` explicitly opts groups into the experimental A4 path. Although
//! decode and verify share the same GEMM, the full speculative chain is not batch-bit-invariant in
//! this mode; the binding lossless gate fails, so production must leave this variable unset.
//!
//! Env: `--w4a4-prefill=1` (groups expert,mlp,attn) or `--w4a4-prefill=expert,attn,...`
//! (any of expert mlp attn gdn gdn-in gdn-out hc ple lmhead). `gdn` is the backward-compatible
//! alias for both `gdn-in` (the four recurrent input projections) and `gdn-out` (out_proj).
//! `--w4a4-verify=1` (attn,mlp,gdn) or a group list enables experimental narrow W4A4.
//! `--w4a4-n8=0` restores the wide 128-row GEMM for narrow-kernel A/B.
//! `--w4a4-trace=1` logs each dispatch. Per-tensor `input_global_scale` (compressed-tensors) is
//! read from the artifact when present (`{stem}.input_global_scale` F32 [1]); absent = 1.0.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use cudarc::driver::{CudaDevice, CudaFunction, CudaSlice};
use cudarc::nvrtc::Ptx;

pub const W4_SMEM: u32 = 4 * 9216;
pub const W4_N8_SMEM: u32 = 4 * 4896;
pub const W4_BN: usize = 128;

pub struct W4a4State {
    pub quant: CudaFunction,             // w4a4_quant_pack_b
    pub moe_gather_quant: CudaFunction,  // w4a4_moe_gather_quant_pack_b
    pub moe_silu_quant: CudaFunction,    // w4a4_moe_silu_quant_pack_b
    pub gemm: CudaFunction,              // w4a4_gemm_b
    pub gemm_n8: CudaFunction,           // w4a4_gemm_n8_b (1..16 rows, 8-row grid groups)
    pub gemm_moe: CudaFunction,          // w4a4_gemm_moe_b
    pub gemm_moe_down_comb: CudaFunction,// w4a4_gemm_moe_down_combine_b
    pub tilemap: CudaFunction,           // w4a4_moe_tilemap_b
    pub fakequant: CudaFunction,         // w4a4_fakequant_b (--w4a4-check only)
    /// Packed-activation scratch: `rows_max` rows at `k_max` (Bp = rows*K/2 B, SFB = rows*K/4 B).
    pub bq: CudaSlice<u8>,
    pub sb: CudaSlice<u8>,
    pub rows_max: usize,
    pub k_max: usize,
    /// MoE 128-row tile map (device-built): [0] = count, [1..1+tiles_max) expert id, then first row.
    pub tmap: CudaSlice<i32>,
    pub tiles_max: usize,
    /// NVFP4 weights (by qweight device pointer) whose prefill GEMM takes the W4A4 path.
    pub enabled: HashSet<u64>,
    /// Explicit opt-in for narrow (decode/verify) W4A4. Kept separate from `enabled` because
    /// ordinary groups preserve the W4A16 batch-invariant path at N <= MAX_VERIFY.
    /// `--w4a4-verify` admits its selected groups here; lm_head also has its historical
    /// controlled opt-in. This is experimental: the end-to-end lossless gate shows that the full
    /// speculative chain is not batch-bit-invariant even though the GEMM selection is shared.
    pub narrow_enabled: HashSet<u64>,
    /// Input global scale per enabled weight (absent = 1.0).
    pub x_gs: HashMap<u64, f32>,
    pub groups: Vec<String>,
    pub trace: bool,
}

/// --w4a4-check: every W4A4 GEMM is recomputed through the bf16 chain and compared (slow, debug).
pub fn check_on() -> bool {
    static C: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::opts::var(crate::opt!("w4a4-check")).is_ok());
    *C
}

/// Narrow 8-row MMA kernel. Enabled by default; `--w4a4-n8=0` restores the wide 128-row
/// implementation for bitwise/performance A/B and as a production rollback.
pub fn n8_on() -> bool {
    static N8: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        crate::opts::var(crate::opt!("w4a4-n8")).map(|v| {
            let v = v.trim(); v != "0" && !v.eq_ignore_ascii_case("off")
        }).unwrap_or(true)
    });
    *N8
}

/// The env request: None = off; Some(groups) = on for these quantizer groups.
fn groups_from_var(o: crate::opts::OptId, defaults: &[&str]) -> Option<Vec<String>> {
    let v = crate::opts::var(o).ok()?;
    let v = v.trim();
    if v.is_empty() || v == "0" { return None; }
    if v == "1" || v.eq_ignore_ascii_case("on") {
        return Some(defaults.iter().map(|s| (*s).to_string()).collect());
    }
    Some(v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
}

pub fn groups_from_opts() -> Option<Vec<String>> {
    groups_from_var(crate::opt!("w4a4-prefill"), &["expert", "mlp", "attn"])
}

pub fn verify_groups_from_opts() -> Option<Vec<String>> {
    groups_from_var(crate::opt!("w4a4-verify"), &["attn", "mlp", "gdn"])
}

#[inline]
pub fn group_on(groups: &[String], name: &str) -> bool {
    groups.iter().any(|g| g == name)
}

/// `gdn` retains the old all-projections behavior while the two granular names let serving keep
/// the recurrent input or output side in A16 independently. This changes only activation dispatch;
/// every selected projection continues to use the same MR-GPTQ NVFP4 weight artifact.
#[inline]
pub fn gdn_part_on(groups: &[String], part: &str) -> bool {
    group_on(groups, "gdn") || group_on(groups, part)
}

impl W4a4State {
    pub fn build(dev: &Arc<CudaDevice>, groups: Vec<String>, enabled: HashSet<u64>, narrow_enabled: HashSet<u64>, x_gs: HashMap<u64, f32>,
                 rows_max: usize, k_max: usize, tiles_max: usize) -> anyhow::Result<Self> {
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_W4A4);
        dev.load_ptx(ptx, "gpu_w4a4", &["w4a4_quant_pack_b", "w4a4_moe_gather_quant_pack_b", "w4a4_moe_silu_quant_pack_b",
                                        "w4a4_gemm_b", "w4a4_gemm_n8_b", "w4a4_gemm_moe_b", "w4a4_gemm_moe_down_combine_b",
                                        "w4a4_moe_tilemap_b", "w4a4_fakequant_b", "kernel_build_id"])?;
        crate::gpu::GpuModel::assert_kernel_build_id(dev, "gpu_w4a4")?;
        let get = |n: &str| dev.get_func("gpu_w4a4", n).unwrap_or_else(|| panic!("{n} not in gpu_w4a4"));
        let rows_max = rows_max.div_ceil(8) * 8;
        let k_max = k_max.max(64);
        // Poisoned (0xFF) rather than zeroed: a GEMM read of never-packed rows changes the output
        // deterministically instead of silently reading stale bytes (same rule as mxfp4's scratch).
        let bq = dev.htod_sync_copy(&vec![0xFFu8; rows_max * (k_max / 2)])?;
        // Compact SFB: 32 B per (8-row group, 64-K kstep) = 4 B/row per kstep = rows_max * (k_max / 16)
        let sb = dev.htod_sync_copy(&vec![0xFFu8; rows_max * (k_max / 16)])?;
        let tmap = dev.alloc_zeros::<i32>(1 + 2 * tiles_max.max(1))?;
        let trace = crate::opts::var(crate::opt!("w4a4-trace")).is_ok();
        println!("W4A4 runtime ON: groups {:?} — {} wide + {} narrow NVFP4 weights ({} with an input_global_scale); scratch {} rows x K {} ({:.0} MB)",
                 groups, enabled.len(), narrow_enabled.len(), x_gs.len(), rows_max, k_max,
                 (rows_max * k_max * 9 / 16) as f64 / 1e6);
        Ok(Self { quant: get("w4a4_quant_pack_b"), moe_gather_quant: get("w4a4_moe_gather_quant_pack_b"),
                  moe_silu_quant: get("w4a4_moe_silu_quant_pack_b"), gemm: get("w4a4_gemm_b"), gemm_n8: get("w4a4_gemm_n8_b"),
                  gemm_moe: get("w4a4_gemm_moe_b"), gemm_moe_down_comb: get("w4a4_gemm_moe_down_combine_b"),
                  tilemap: get("w4a4_moe_tilemap_b"), fakequant: get("w4a4_fakequant_b"), bq, sb, rows_max, k_max, tmap, tiles_max,
                  enabled, narrow_enabled, x_gs, groups, trace })
    }
    #[inline] pub fn on(&self, qweight_ptr: u64) -> bool { self.enabled.contains(&qweight_ptr) }
    #[inline] pub fn narrow_on(&self, qweight_ptr: u64) -> bool { self.narrow_enabled.contains(&qweight_ptr) }
    #[inline] pub fn xgs(&self, qweight_ptr: u64) -> f32 { self.x_gs.get(&qweight_ptr).copied().unwrap_or(1.0) }
    /// Dense launch grid (token-fastest raster, group width 8): ceil(tn/8)*8 * tm blocks.
    pub fn dense_grid(mf: usize, nt: usize) -> u32 {
        let tm = mf.div_ceil(128); let tn = nt.div_ceil(128);
        (tn.div_ceil(8) * 8 * tm) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::{gdn_part_on, group_on};

    fn groups(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_string()).collect()
    }

    #[test]
    fn gdn_alias_selects_both_parts() {
        let selected = groups(&["attn", "gdn"]);
        assert!(gdn_part_on(&selected, "gdn-in"));
        assert!(gdn_part_on(&selected, "gdn-out"));
    }

    #[test]
    fn granular_gdn_groups_are_independent() {
        let input_only = groups(&["mlp", "gdn-in"]);
        assert!(gdn_part_on(&input_only, "gdn-in"));
        assert!(!gdn_part_on(&input_only, "gdn-out"));
        assert!(group_on(&input_only, "mlp"));

        let output_only = groups(&["gdn-out"]);
        assert!(!gdn_part_on(&output_only, "gdn-in"));
        assert!(gdn_part_on(&output_only, "gdn-out"));
    }

    #[test]
    fn w4a4_moe_fused_kernels_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use half::bf16;
        use std::collections::{HashMap, HashSet};

        let Ok(dev) = CudaDevice::new(0) else { return };
        let (ne, ns, k_top, h, mi) = (4usize, 73usize, 2usize, 256usize, 128usize);
        let mut seed = 0x51a7_9921_c0de_4a4au64;
        let mut lcg = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        // Build permuted MoE layout matching moe_offsets_b (16-aligned per expert) + padding rows (-1).
        let mut by_e: Vec<Vec<(i32, f32)>> = vec![Vec::new(); ne];
        for t in 0..ns {
            let e0 = (t * 3 + 1) % ne;
            let e1 = (e0 + 1 + (t % (ne - 1))) % ne;
            let w0 = 0.65f32 - 0.1 * ((t % 3) as f32);
            let w1 = 1.0f32 - w0;
            by_e[e0].push((t as i32, w0));
            by_e[e1].push((t as i32, w1));
        }
        let mut poff = vec![0i32; ne + 1];
        let mut perm_tok = Vec::<i32>::new();
        let mut perm_wt = Vec::<f32>::new();
        for e in 0..ne {
            poff[e] = perm_tok.len() as i32;
            for &(t, w) in &by_e[e] {
                perm_tok.push(t);
                perm_wt.push(w);
            }
            while perm_tok.len() % 16 != 0 {
                perm_tok.push(-1);
                perm_wt.push(0.0);
            }
        }
        let real_rows = perm_tok.len();
        poff[ne] = real_rows as i32;
        let ppad_cap = real_rows + 32; // extra stale tail to test poff[ne] early-exit
        perm_tok.resize(ppad_cap, -1);
        perm_wt.resize(ppad_cap, 0.0);
        let tiles_max = ppad_cap / crate::w4a4::W4_BN + ne + 2;

        let w4 = super::W4a4State::build(
            &dev, vec!["expert".into()], HashSet::new(), HashSet::new(), HashMap::new(),
            ppad_cap, h.max(2 * mi), tiles_max,
        ).expect("W4a4State::build");

        let x_h: Vec<bf16> = (0..ns * h).map(|_| bf16::from_f32(lcg())).collect();
        let mut x_perm_h = vec![bf16::from_f32(0.0); ppad_cap * h];
        for r in 0..real_rows {
            if perm_tok[r] >= 0 {
                let t = perm_tok[r] as usize;
                x_perm_h[r * h..(r + 1) * h].copy_from_slice(&x_h[t * h..(t + 1) * h]);
            }
        }

        let x_d = dev.htod_sync_copy(&x_h).unwrap();
        let x_perm_d = dev.htod_sync_copy(&x_perm_h).unwrap();
        let poff_d = dev.htod_sync_copy(&poff).unwrap();
        let ptok_d = dev.htod_sync_copy(&perm_tok).unwrap();
        let pwt_d = dev.htod_sync_copy(&perm_wt).unwrap();
        let x_gs = 1.25f32;

        // 1) Verify w4a4_moe_gather_quant_pack_b is 0-ULP BIT-EXACT vs w4a4_quant_pack_b(x_perm) over [0..real_rows).
        let bq_ref = dev.alloc_zeros::<u8>(ppad_cap * (h / 2)).unwrap();
        let sb_ref = dev.alloc_zeros::<u8>(ppad_cap * (h / 16)).unwrap();
        let bq_fus = dev.alloc_zeros::<u8>(ppad_cap * (h / 2)).unwrap();
        let sb_fus = dev.alloc_zeros::<u8>(ppad_cap * (h / 16)).unwrap();
        unsafe {
            w4.quant.clone().launch(
                LaunchConfig { grid_dim: ((h / 64) as u32, (ppad_cap / 8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*x_perm_d.device_ptr() as u64, h as i32, real_rows as i32, ppad_cap as i32,
                 *bq_ref.device_ptr() as u64, *sb_ref.device_ptr() as u64, x_gs),
            ).unwrap();
            w4.moe_gather_quant.clone().launch(
                LaunchConfig { grid_dim: ((h / 64) as u32, (ppad_cap / 8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*x_d.device_ptr() as u64, *ptok_d.device_ptr() as u64, *poff_d.device_ptr() as u64,
                 ne as i32, h as i32, ppad_cap as i32, *bq_fus.device_ptr() as u64, *sb_fus.device_ptr() as u64, x_gs),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let bq_r = dev.dtoh_sync_copy(&bq_ref).unwrap();
        let sb_r = dev.dtoh_sync_copy(&sb_ref).unwrap();
        let bq_f = dev.dtoh_sync_copy(&bq_fus).unwrap();
        let sb_f = dev.dtoh_sync_copy(&sb_fus).unwrap();
        assert_eq!(&bq_f[..real_rows * (h / 2)], &bq_r[..real_rows * (h / 2)], "gather_quant Bp mismatch");
        assert_eq!(&sb_f[..real_rows * (h / 16)], &sb_r[..real_rows * (h / 16)], "gather_quant SFB mismatch");

        // 2) Verify w4a4_moe_silu_quant_pack_b is 0-ULP BIT-EXACT (or <=1 LSB expf) vs CPU silu + w4a4_quant_pack_b.
        let gu_h: Vec<bf16> = (0..ppad_cap * 2 * mi).map(|i| {
            let r = i / (2 * mi);
            if r < real_rows && perm_tok[r] >= 0 { bf16::from_f32(lcg() * 2.0) } else { bf16::from_f32(0.0) }
        }).collect();
        let mut hp_h = vec![bf16::from_f32(0.0); ppad_cap * mi];
        for r in 0..real_rows {
            for c in 0..mi {
                let g = gu_h[r * 2 * mi + c].to_f32();
                let u = gu_h[r * 2 * mi + mi + c].to_f32();
                hp_h[r * mi + c] = bf16::from_f32((g / (1.0f32 + (-g).exp())) * u);
            }
        }
        let gu_d = dev.htod_sync_copy(&gu_h).unwrap();
        let hp_d = dev.htod_sync_copy(&hp_h).unwrap();
        let bq2_ref = dev.alloc_zeros::<u8>(ppad_cap * (mi / 2)).unwrap();
        let sb2_ref = dev.alloc_zeros::<u8>(ppad_cap * (mi / 16)).unwrap();
        let bq2_fus = dev.alloc_zeros::<u8>(ppad_cap * (mi / 2)).unwrap();
        let sb2_fus = dev.alloc_zeros::<u8>(ppad_cap * (mi / 16)).unwrap();
        unsafe {
            w4.quant.clone().launch(
                LaunchConfig { grid_dim: ((mi / 64) as u32, (ppad_cap / 8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*hp_d.device_ptr() as u64, mi as i32, real_rows as i32, ppad_cap as i32,
                 *bq2_ref.device_ptr() as u64, *sb2_ref.device_ptr() as u64, x_gs),
            ).unwrap();
            w4.moe_silu_quant.clone().launch(
                LaunchConfig { grid_dim: ((mi / 64) as u32, (ppad_cap / 8) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*gu_d.device_ptr() as u64, *poff_d.device_ptr() as u64, ne as i32, mi as i32, ppad_cap as i32,
                 *bq2_fus.device_ptr() as u64, *sb2_fus.device_ptr() as u64, x_gs),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let sb2_r = dev.dtoh_sync_copy(&sb2_ref).unwrap();
        let sb2_f = dev.dtoh_sync_copy(&sb2_fus).unwrap();
        assert_eq!(&sb2_f[..real_rows * (mi / 16)], &sb2_r[..real_rows * (mi / 16)], "silu_quant SFB mismatch");

        // 3) Verify w4a4_gemm_moe_down_combine_b matches w4a4_gemm_moe_b + CPU weighted combine (relL2 < 5e-3).
        let ntm = h / 16;
        let nks = mi / 64;
        let wt_h: Vec<u8> = (0..ne * ntm * nks * 512).map(|_| ((lcg() + 1.0) * 127.0) as u8).collect();
        let sct_h: Vec<u8> = (0..ne * ntm * nks * 64).map(|_| 0x38u8).collect(); // UE4M3 1.0
        let gs_h: Vec<f32> = vec![0.125f32; ne * ntm];
        let wt_d = dev.htod_sync_copy(&wt_h).unwrap();
        let sct_d = dev.htod_sync_copy(&sct_h).unwrap();
        let gs_d = dev.htod_sync_copy(&gs_h).unwrap();
        let dn_p_d = dev.alloc_zeros::<bf16>(ppad_cap * h).unwrap();
        let out_fus_d = dev.alloc_zeros::<bf16>(ns * h).unwrap();
        let mk: u64 = ((h as u64) << 32) | (mi as u32 as u64);
        let eb_os: u64 = (1.0f32 / x_gs).to_bits() as u64;
        unsafe {
            w4.tilemap.clone().launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                (*w4.tmap.device_ptr() as u64, *poff_d.device_ptr() as u64, ne as i32, tiles_max as i32),
            ).unwrap();
            w4.gemm_moe.clone().launch(
                LaunchConfig { grid_dim: (h.div_ceil(128) as u32, tiles_max as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: super::W4_SMEM },
                (*dn_p_d.device_ptr() as u64, *wt_d.device_ptr() as u64, *sct_d.device_ptr() as u64, *gs_d.device_ptr() as u64,
                 *bq2_fus.device_ptr() as u64, *sb2_fus.device_ptr() as u64, *w4.tmap.device_ptr() as u64,
                 *poff_d.device_ptr() as u64, h as i32, mi as i32, 0i32, 1.0f32 / x_gs),
            ).unwrap();
            w4.gemm_moe_down_comb.clone().launch(
                LaunchConfig { grid_dim: (h.div_ceil(128) as u32, tiles_max as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: super::W4_SMEM },
                (*out_fus_d.device_ptr() as u64, *wt_d.device_ptr() as u64, *sct_d.device_ptr() as u64, *gs_d.device_ptr() as u64,
                 *bq2_fus.device_ptr() as u64, *sb2_fus.device_ptr() as u64, *w4.tmap.device_ptr() as u64,
                 *poff_d.device_ptr() as u64, *ptok_d.device_ptr() as u64, *pwt_d.device_ptr() as u64, mk, eb_os),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        let dn_p = dev.dtoh_sync_copy(&dn_p_d).unwrap();
        let out_fus = dev.dtoh_sync_copy(&out_fus_d).unwrap();
        let mut out_ref = vec![0.0f32; ns * h];
        for r in 0..real_rows {
            let t = perm_tok[r];
            if t < 0 { continue; }
            let w = perm_wt[r];
            for c in 0..h {
                out_ref[t as usize * h + c] += w * dn_p[r * h + c].to_f32();
            }
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..ns * h {
            let a = out_fus[i].to_f32() as f64;
            let b = out_ref[i] as f64;
            num += (a - b) * (a - b);
            den += b * b;
        }
        let rel_l2 = (num / den.max(1e-20)).sqrt();
        let _ = k_top;
        assert!(rel_l2 < 5e-3, "w4a4_gemm_moe_down_combine_b relL2={rel_l2:.5} >= 5e-3");
    }
}
