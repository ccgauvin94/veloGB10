//! Opt-in bitwise-invariant numerics contract (`--numerics auto|bitwise`).
//!
//! Under `--numerics bitwise` (default `auto` leaves all paths untouched):
//! - Sampled (`T > 0`) decoding keys every token's uniform draw strictly by its absolute generated
//!   token position (advancing the sampler key/counter once per emitted token, never per staged or
//!   discarded verify row), so speculative decoding emits the exact same token bytes as plain
//!   decoding for the same seed regardless of draft depth, concurrency, or round splits.
//! - On the batch scheduler (Qwen4 / Flash-Next), prefill windows use a fixed 512-aligned grid
//!   (`bitwise_pf_grid`), deterministic FP32 MoE combine at every chunk width, and grid-only
//!   prefix reuse so cold, warm, solo, and concurrent requests see bit-identical hidden states.
//! - On EXL3 serve, sampled lanes verify under `--spec-sampling match`, prefill stays on the fixed
//!   chunk grid without `absorb`/tail/system splits or packed prefill, and `--spec-sampling ratio`
//!   or approximate profiles (`--spec-profile fast`, `--moe-budget`, `--accept-*`, `--cpu-sample`)
//!   are refused at boot.
//! - Across SM12x GPUs (DGX Spark `sm_121` and RTX PRO Blackwell / RTX 50-series `sm_120`),
//!   `--numerics bitwise` locks SM-dependent split heuristics to [`CANONICAL_SPLIT_SMS`] (48),
//!   replaces heuristic `cuBLAS`/`cuBLASLt` algorithm selection with a canonical zero-workspace,
//!   `SPLITK_NUM = 1`, `REDUCTION_SCHEME = NONE` algorithm chosen independently of SM count, and
//!   routes MoE prefill away from non-associative BF16/F16 atomic reductions.

/// Canonical reference SM count used for SM-dependent reduction-split heuristics under
/// `--numerics bitwise` (matches GB10 / DGX Spark's 48 SMs so 30–188 SM GPUs share identical trees).
pub const CANONICAL_SPLIT_SMS: usize = 48;

/// Return [`CANONICAL_SPLIT_SMS`] under `--numerics bitwise`, otherwise `actual_sms`.
/// Use only for decisions that affect floating-point reduction geometry (`split_k`, attention
/// `n_splits`, etc.); non-reduction persistent CTA counts should keep the real SM count.
#[inline]
pub fn effective_split_sms(actual_sms: usize) -> usize {
    if numerics_bitwise() { CANONICAL_SPLIT_SMS } else { actual_sms }
}

/// Pure helper for unit tests: same rule as [`effective_split_sms`] with explicit flag.
#[inline]
pub fn effective_split_sms_of(bitwise: bool, actual_sms: usize) -> usize {
    if bitwise { CANONICAL_SPLIT_SMS } else { actual_sms }
}

/// Select a canonical, SM-count-independent, `SPLITK_NUM = 1`, `REDUCTION_SCHEME = NONE`,
/// zero-workspace `cublasLtMatmulAlgo_t` for `(desc, a_layout, b_layout, c_layout)`.
///
/// Enumerates legal algorithm IDs via `cublasLtMatmulAlgoGetIds` (sorted ascending by ID),
/// then tile / stages IDs (sorted ascending), configures `SPLITK_NUM = 1`,
/// `REDUCTION_SCHEME = NONE`, `CTA_SWIZZLING = 0`, `CUSTOM_OPTION = 0`, and returns the first
/// configuration passing `cublasLtMatmulAlgoCheck` with `workspaceSize == 0`.
/// Falls back to a sorted, zero-workspace, `splitk == 1` scan over `cublasLtMatmulAlgoGetHeuristic`
/// if no `CUSTOM_OPTION = 0` configuration passes (e.g. kernels requiring a nonzero custom option).
pub fn select_canonical_lt_algo(
    handle: cudarc::cublaslt::sys::cublasLtHandle_t,
    desc: cudarc::cublaslt::sys::cublasLtMatmulDesc_t,
    a_layout: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    b_layout: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    c_layout: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    compute_ty: cudarc::cublaslt::sys::cublasComputeType_t,
    scale_ty: cudarc::cublaslt::sys::cudaDataType_t,
    a_ty: cudarc::cublaslt::sys::cudaDataType_t,
    b_ty: cudarc::cublaslt::sys::cudaDataType_t,
    c_ty: cudarc::cublaslt::sys::cudaDataType_t,
) -> std::result::Result<cudarc::cublaslt::sys::cublasLtMatmulAlgo_t, String> {
    use cudarc::cublaslt::sys as ltsys;
    use ltsys::cublasLtMatmulAlgoCapAttributes_t as Cap;
    use ltsys::cublasLtMatmulAlgoConfigAttributes_t as Cfg;
    use ltsys::cublasStatus_t as St;

    let read_i32_vec = |algo: &ltsys::cublasLtMatmulAlgo_t, attr: Cap| -> Vec<i32> {
        let mut need = 0usize;
        if unsafe { ltsys::cublasLtMatmulAlgoCapGetAttribute(algo, attr, std::ptr::null_mut(), 0, &mut need) } != St::CUBLAS_STATUS_SUCCESS || need == 0 {
            return Vec::new();
        }
        let n = need / std::mem::size_of::<i32>();
        if n == 0 { return Vec::new(); }
        let mut v = vec![0i32; n];
        let mut written = 0usize;
        if unsafe {
            ltsys::cublasLtMatmulAlgoCapGetAttribute(
                algo, attr, v.as_mut_ptr() as *mut _, n * std::mem::size_of::<i32>(), &mut written,
            )
        } != St::CUBLAS_STATUS_SUCCESS {
            return Vec::new();
        }
        v.truncate(written / std::mem::size_of::<i32>());
        v.sort_unstable();
        v.dedup();
        v
    };

    let get_cfg_i32 = |algo: &ltsys::cublasLtMatmulAlgo_t, attr: Cfg| -> i32 {
        let mut v = -1i32;
        let mut w = 0usize;
        let rc = unsafe { ltsys::cublasLtMatmulAlgoConfigGetAttribute(algo, attr, &mut v as *mut _ as *mut _, 4, &mut w) };
        if rc == St::CUBLAS_STATUS_SUCCESS && w == 4 { v } else { -1 }
    };

    let mut ids = [0i32; 64];
    let mut n_ids = 0i32;
    if unsafe {
        ltsys::cublasLtMatmulAlgoGetIds(
            handle, compute_ty, scale_ty, a_ty, b_ty, c_ty, c_ty,
            ids.len() as i32, ids.as_mut_ptr(), &mut n_ids,
        )
    } == St::CUBLAS_STATUS_SUCCESS && n_ids > 0 {
        let mut sorted_ids: Vec<i32> = ids[..n_ids as usize].to_vec();
        sorted_ids.sort_unstable();
        let splitk_one: i32 = 1;
        let red_none: u32 = ltsys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as u32;
        let zero_u32: u32 = 0;
        let zero_u16: u16 = 0;

        for id in sorted_ids {
            let mut base = std::mem::MaybeUninit::<ltsys::cublasLtMatmulAlgo_t>::zeroed();
            if unsafe {
                ltsys::cublasLtMatmulAlgoInit(
                    handle, compute_ty, scale_ty, a_ty, b_ty, c_ty, c_ty, id, base.as_mut_ptr(),
                )
            } != St::CUBLAS_STATUS_SUCCESS {
                continue;
            }
            let base = unsafe { base.assume_init() };
            let tiles = read_i32_vec(&base, Cap::CUBLASLT_ALGO_CAP_TILE_IDS);
            let tile_cands = if tiles.is_empty() { vec![-1] } else { tiles };
            let stages = read_i32_vec(&base, Cap::CUBLASLT_ALGO_CAP_STAGES_IDS);
            let stage_cands = if stages.is_empty() { vec![-1] } else { stages };

            for &tid in &tile_cands {
                for &sid in &stage_cands {
                    let mut algo = base;
                    unsafe {
                        let _ = ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk_one as *const _ as *const _, 4);
                        let _ = ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_none as *const _ as *const _, 4);
                        let _ = ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &zero_u32 as *const _ as *const _, 4);
                        let _ = ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &zero_u32 as *const _ as *const _, 4);
                        if tid >= 0 {
                            let tu = tid as u32;
                            if ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                                &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_TILE_ID, &tu as *const _ as *const _, 4,
                            ) != St::CUBLAS_STATUS_SUCCESS {
                                continue;
                            }
                        }
                        if sid >= 0 {
                            let su = sid as u32;
                            if ltsys::cublasLtMatmulAlgoConfigSetAttribute(
                                &mut algo, Cfg::CUBLASLT_ALGO_CONFIG_STAGES_ID, &su as *const _ as *const _, 4,
                            ) != St::CUBLAS_STATUS_SUCCESS {
                                continue;
                            }
                        }
                        let _ = zero_u16;
                        let mut chk = std::mem::MaybeUninit::<ltsys::cublasLtMatmulHeuristicResult_t>::zeroed();
                        if ltsys::cublasLtMatmulAlgoCheck(
                            handle, desc, a_layout, b_layout, c_layout, c_layout, &algo, chk.as_mut_ptr(),
                        ) == St::CUBLAS_STATUS_SUCCESS {
                            let res = chk.assume_init();
                            if res.state == St::CUBLAS_STATUS_SUCCESS && res.workspaceSize == 0 {
                                return Ok(algo);
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: zero-workspace heuristic candidates filtered to split-K == 1 & no reduction,
    // sorted canonically by (id, tile_id, stages_id, custom_option, cta_swizzling).
    let mut pref: ltsys::cublasLtMatmulPreference_t = std::ptr::null_mut();
    if unsafe { ltsys::cublasLtMatmulPreferenceCreate(&mut pref) } != St::CUBLAS_STATUS_SUCCESS {
        return Err("canonical cublasLtMatmulPreferenceCreate failed".into());
    }
    let ws0: usize = 0;
    let red_mask: u32 = ltsys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_INPLACE as u32;
    let mut res_arr = [unsafe { std::mem::zeroed::<ltsys::cublasLtMatmulHeuristicResult_t>() }; 64];
    let mut ret_cnt = 0i32;
    let rc = unsafe {
        let _ = ltsys::cublasLtMatmulPreferenceSetAttribute(
            pref, ltsys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ws0 as *const _ as *const _, std::mem::size_of::<usize>(),
        );
        let _ = ltsys::cublasLtMatmulPreferenceSetAttribute(
            pref, ltsys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            &red_mask as *const _ as *const _, 4,
        );
        let r = ltsys::cublasLtMatmulAlgoGetHeuristic(
            handle, desc, a_layout, b_layout, c_layout, c_layout, pref,
            res_arr.len() as i32, res_arr.as_mut_ptr(), &mut ret_cnt,
        );
        let _ = ltsys::cublasLtMatmulPreferenceDestroy(pref);
        r
    };
    if rc != St::CUBLAS_STATUS_SUCCESS || ret_cnt <= 0 {
        return Err(format!("canonical cublasLt heuristic failed: {rc:?} (cnt={ret_cnt})"));
    }
    let mut cands: Vec<((i32, i32, i32, i32, i32), ltsys::cublasLtMatmulAlgo_t)> = Vec::new();
    for r in &res_arr[..ret_cnt as usize] {
        if r.state != St::CUBLAS_STATUS_SUCCESS || r.workspaceSize != 0 { continue; }
        let sk = get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
        let rd = get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
        if sk != 1 || rd != 0 { continue; }
        let key = (
            get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_ID),
            get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_TILE_ID),
            get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_STAGES_ID),
            get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
            get_cfg_i32(&r.algo, Cfg::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
        );
        cands.push((key, r.algo));
    }
    cands.sort_by_key(|(k, _)| *k);
    cands
        .into_iter()
        .next()
        .map(|(_, a)| a)
        .ok_or_else(|| "no split-K=1 zero-workspace canonical cublasLt algorithm found".into())
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct CanonicalGemmKey {
    op_a: u32,
    op_b: u32,
    m: i32,
    n: i32,
    k: i32,
    lda: i64,
    ldb: i64,
    ldc: i64,
    a_ty: u32,
    b_ty: u32,
    c_ty: u32,
    compute_ty: u32,
    batch_count: i32,
    stride_a: i64,
    stride_b: i64,
    stride_c: i64,
}

struct CanonicalGemmPlan {
    algo: cudarc::cublaslt::sys::cublasLtMatmulAlgo_t,
    desc: cudarc::cublaslt::sys::cublasLtMatmulDesc_t,
    la: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    lb: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    lc: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
}
unsafe impl Send for CanonicalGemmPlan {}

/// Run a column-major (or strided-batched) GEMM via `cublasLtMatmul` using
/// [`select_canonical_lt_algo`] (zero workspace, `SPLITK_NUM = 1`, `REDUCTION_SCHEME = NONE`),
/// guaranteeing SM-count-independent bit-identical execution under `--numerics bitwise`.
#[allow(clippy::too_many_arguments)]
pub fn cublaslt_gemm_canonical(
    stream: cudarc::driver::sys::CUstream,
    op_a: cudarc::cublas::sys::cublasOperation_t,
    op_b: cudarc::cublas::sys::cublasOperation_t,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a_ptr: u64,
    a_ty: cudarc::cublaslt::sys::cudaDataType_t,
    lda: i64,
    stride_a: i64,
    b_ptr: u64,
    b_ty: cudarc::cublaslt::sys::cudaDataType_t,
    ldb: i64,
    stride_b: i64,
    beta: f32,
    c_ptr: u64,
    c_ty: cudarc::cublaslt::sys::cudaDataType_t,
    ldc: i64,
    stride_c: i64,
    batch_count: i32,
    compute_ty: cudarc::cublaslt::sys::cublasComputeType_t,
) -> anyhow::Result<()> {
    use cudarc::cublaslt::sys as ltsys;
    use ltsys::cublasLtMatrixLayoutAttribute_t as LA;
    use ltsys::cublasStatus_t as St;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static HANDLE: OnceLock<usize> = OnceLock::new();
    static PLANS: OnceLock<Mutex<HashMap<CanonicalGemmKey, CanonicalGemmPlan>>> = OnceLock::new();

    let handle = *HANDLE.get_or_init(|| {
        let mut h: ltsys::cublasLtHandle_t = std::ptr::null_mut();
        let st = unsafe { ltsys::cublasLtCreate(&mut h) };
        assert_eq!(st, St::CUBLAS_STATUS_SUCCESS, "canonical cublasLtCreate failed: {st:?}");
        h as usize
    }) as ltsys::cublasLtHandle_t;

    let key = CanonicalGemmKey {
        op_a: op_a as u32,
        op_b: op_b as u32,
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        a_ty: a_ty as u32,
        b_ty: b_ty as u32,
        c_ty: c_ty as u32,
        compute_ty: compute_ty as u32,
        batch_count,
        stride_a,
        stride_b,
        stride_c,
    };

    let mut map = PLANS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    if !map.contains_key(&key) {
        let scale_ty = ltsys::cudaDataType_t::CUDA_R_32F;
        let mut desc: ltsys::cublasLtMatmulDesc_t = std::ptr::null_mut();
        let st = unsafe { ltsys::cublasLtMatmulDescCreate(&mut desc, compute_ty, scale_ty) };
        anyhow::ensure!(st == St::CUBLAS_STATUS_SUCCESS, "canonical desc create: {st:?}");
        let ta_v = op_a as u32;
        let tb_v = op_b as u32;
        unsafe {
            let s1 = ltsys::cublasLtMatmulDescSetAttribute(
                desc, ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &ta_v as *const _ as *const _, 4,
            );
            let s2 = ltsys::cublasLtMatmulDescSetAttribute(
                desc, ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &tb_v as *const _ as *const _, 4,
            );
            anyhow::ensure!(s1 == St::CUBLAS_STATUS_SUCCESS && s2 == St::CUBLAS_STATUS_SUCCESS, "canonical desc trans: {s1:?}/{s2:?}");
        }
        let (ar, ac) = if op_a == cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N { (m, k) } else { (k, m) };
        let (br, bc) = if op_b == cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N { (k, n) } else { (n, k) };
        let mk_layout = |ty, rows: i32, cols: i32, ld: i64, stride: i64| -> anyhow::Result<ltsys::cublasLtMatrixLayout_t> {
            let mut l: ltsys::cublasLtMatrixLayout_t = std::ptr::null_mut();
            let s = unsafe { ltsys::cublasLtMatrixLayoutCreate(&mut l, ty, rows as u64, cols as u64, ld) };
            anyhow::ensure!(s == St::CUBLAS_STATUS_SUCCESS, "canonical layout ({rows}x{cols} ld={ld}): {s:?}");
            if batch_count > 1 {
                let s1 = unsafe {
                    ltsys::cublasLtMatrixLayoutSetAttribute(
                        l, LA::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        &batch_count as *const _ as *const _, 4,
                    )
                };
                let s2 = unsafe {
                    ltsys::cublasLtMatrixLayoutSetAttribute(
                        l, LA::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        &stride as *const _ as *const _, 8,
                    )
                };
                anyhow::ensure!(s1 == St::CUBLAS_STATUS_SUCCESS && s2 == St::CUBLAS_STATUS_SUCCESS, "canonical layout batch: {s1:?}/{s2:?}");
            }
            Ok(l)
        };
        let la = mk_layout(a_ty, ar, ac, lda, stride_a)?;
        let lb = mk_layout(b_ty, br, bc, ldb, stride_b)?;
        let lc = mk_layout(c_ty, m, n, ldc, stride_c)?;
        let algo = select_canonical_lt_algo(
            handle, desc, la, lb, lc, compute_ty, scale_ty, a_ty, b_ty, c_ty,
        ).map_err(|e| anyhow::anyhow!("{e} (m={m} n={n} k={k} b={batch_count})"))?;
        map.insert(key, CanonicalGemmPlan { algo, desc, la, lb, lc });
    }
    let plan = map.get(&key).unwrap();
    let st = unsafe {
        ltsys::cublasLtMatmul(
            handle,
            plan.desc,
            &alpha as *const f32 as *const _,
            a_ptr as *const _,
            plan.la,
            b_ptr as *const _,
            plan.lb,
            &beta as *const f32 as *const _,
            c_ptr as *const _,
            plan.lc,
            c_ptr as *mut _,
            plan.lc,
            &plan.algo,
            std::ptr::null_mut(),
            0,
            stream as usize as ltsys::cudaStream_t,
        )
    };
    anyhow::ensure!(st == St::CUBLAS_STATUS_SUCCESS, "canonical cublasLtMatmul(m={m} n={n} k={k} b={batch_count}): {st:?}");
    Ok(())
}

/// True when `--numerics bitwise` was requested (read once from the option registry).
pub fn numerics_bitwise() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| numerics_bitwise_of(crate::opts::get(crate::opt!("numerics")).as_deref()))
}

/// Pure parser for `--numerics` values (`bitwise` case-insensitive; anything else is `auto`).
pub fn numerics_bitwise_of(v: Option<&str>) -> bool {
    v.map_or(false, |v| v.trim().eq_ignore_ascii_case("bitwise"))
}

/// Why a resolved serving configuration cannot honour `--numerics bitwise` (`None` = compatible).
/// Operates on resolved settings rather than profile names so explicit `--moe-budget` / `--accept-*`
/// overrides are caught as well as `--spec-profile fast`.
pub fn bitwise_conflict(cpu_sample: bool, sp: &crate::gpu::SpecProfileCfg) -> Option<&'static str> {
    if cpu_sample {
        return Some("--cpu-sample draws from an unseeded host RNG (not position-keyed); drop --cpu-sample");
    }
    if sp.fast {
        return Some("--spec-profile fast (budgeted expert sharing, relaxed acceptance) is not exact");
    }
    if sp.moe_budget_active() {
        return Some("--moe-budget shares experts across verify rows (verify != plain decoding); use --moe-budget 0");
    }
    if sp.pack_relax().0 != 0 {
        return Some("--accept-top-k/--accept-margin/--accept-soft relax speculative acceptance; leave them at auto");
    }
    None
}

/// Startup validation (no-op unless `--numerics bitwise`). `is_exl3` selects profile defaults.
pub fn numerics_bitwise_check(is_exl3: bool) -> anyhow::Result<()> {
    if !numerics_bitwise() {
        return Ok(());
    }
    let cpu_sample = crate::opts::var(crate::opt!("cpu-sample")).is_ok();
    match bitwise_conflict(cpu_sample, &crate::gpu::spec_profile_cfg(is_exl3)) {
        None => Ok(()),
        Some(why) => anyhow::bail!("--numerics bitwise refused: {why}"),
    }
}

/// Sampler-counter advance of one EXL3 verify round:
/// - `auto`: every row the round staged (existing behaviour).
/// - `bitwise`: only the tokens emitted (a discarded row's uniform was never observed, so reusing
///   it for the next round at the same position preserves the exact marginal law while matching
///   plain decoding's 1-per-emitted-token counter progression).
pub fn ctr_advance(bitwise: bool, plain_step: bool, staged_rows: usize, emitted: usize) -> u32 {
    if plain_step {
        1
    } else if bitwise {
        emitted.max(1) as u32
    } else {
        staged_rows as u32
    }
}

#[cfg(test)]
mod tests {
    use super::{bitwise_conflict, ctr_advance, numerics_bitwise_of};

    fn exact() -> crate::gpu::SpecProfileCfg {
        crate::gpu::SpecProfileCfg {
            fast: false,
            moe_per_req: 0,
            moe_max_cap: 0,
            moe_keep: 4,
            moe_parseval: true,
            moe_parseval_beta: -0.25,
            accept_top_k: 1,
            accept_margin: 0.0,
            accept_soft: 0.0,
            soft_gate_k: 0,
            soft_gate_margin: 0.0,
        }
    }

    #[test]
    fn conflict_rules_on_resolved_settings() {
        assert_eq!(bitwise_conflict(false, &exact()), None);
        assert!(bitwise_conflict(true, &exact()).is_some(), "cpu-sample");
        assert!(bitwise_conflict(false, &crate::gpu::SpecProfileCfg { fast: true, ..exact() }).is_some());
        assert!(bitwise_conflict(false, &crate::gpu::SpecProfileCfg { moe_max_cap: 40, moe_per_req: 18, ..exact() }).is_some());
        assert!(bitwise_conflict(false, &crate::gpu::SpecProfileCfg { accept_top_k: 3, accept_margin: 2.0, ..exact() }).is_some());
        assert!(bitwise_conflict(false, &crate::gpu::SpecProfileCfg { accept_soft: 0.35, ..exact() }).is_some());
        // A top-k override with zero margin stays exact (pack_relax == 0).
        assert_eq!(bitwise_conflict(false, &crate::gpu::SpecProfileCfg { accept_top_k: 3, ..exact() }), None);
    }

    #[test]
    fn parses_only_bitwise() {
        assert!(!numerics_bitwise_of(None));
        assert!(!numerics_bitwise_of(Some("auto")));
        assert!(numerics_bitwise_of(Some("bitwise")));
        assert!(numerics_bitwise_of(Some(" BITWISE ")));
        assert!(!numerics_bitwise_of(Some("bitwis")));
    }

    #[test]
    fn effective_split_sms_locks_to_canonical_under_bitwise() {
        assert_eq!(super::effective_split_sms_of(false, 188), 188);
        assert_eq!(super::effective_split_sms_of(false, 34), 34);
        assert_eq!(super::effective_split_sms_of(true, 188), super::CANONICAL_SPLIT_SMS);
        assert_eq!(super::effective_split_sms_of(true, 170), super::CANONICAL_SPLIT_SMS);
        assert_eq!(super::effective_split_sms_of(true, 34), super::CANONICAL_SPLIT_SMS);
        assert_eq!(super::CANONICAL_SPLIT_SMS, 48);
    }

    #[test]
    fn counter_tracks_emitted_tokens_under_bitwise() {
        assert_eq!(ctr_advance(false, true, 1, 1), 1);
        assert_eq!(ctr_advance(true, true, 1, 1), 1);
        assert_eq!(ctr_advance(false, false, 8, 3), 8);
        assert_eq!(ctr_advance(true, false, 8, 3), 3);
        let split = |rounds: &[(usize, usize)]| {
            rounds.iter().map(|&(st, em)| ctr_advance(true, false, st, em)).sum::<u32>()
        };
        assert_eq!(split(&[(8, 3), (8, 5), (4, 2)]), 10);
        assert_eq!(split(&[(3, 1); 10]), 10);
    }

    #[test]
    #[ignore = "requires live CUDA GPU"]
    fn canonical_cublaslt_gemm_is_deterministic_on_gpu() {
        use cudarc::cublas::sys::cublasOperation_t;
        use cudarc::cublaslt::sys as ltsys;
        use cudarc::driver::{CudaDevice, DevicePtr};

        let dev = CudaDevice::new(0).expect("cuda device 0");
        let stream = dev.fork_default_stream().expect("non-default stream");
        let (k, n, m) = (256usize, 256usize, 64usize);
        let a_h: Vec<half::bf16> = (0..n * k).map(|i| half::bf16::from_f32(((i % 13) as f32 - 6.0) * 0.125)).collect();
        let b_h: Vec<half::bf16> = (0..m * k).map(|i| half::bf16::from_f32(((i % 11) as f32 - 5.0) * 0.125)).collect();
        let a_d = dev.htod_sync_copy(&a_h).expect("htod a");
        let b_d = dev.htod_sync_copy(&b_h).expect("htod b");
        let c1_d = dev.alloc_zeros::<half::bf16>(m * n).expect("alloc c1");
        let c2_d = dev.alloc_zeros::<half::bf16>(m * n).expect("alloc c2");

        for c_d in [&c1_d, &c2_d] {
            super::cublaslt_gemm_canonical(
                stream.stream,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                1.0,
                *a_d.device_ptr(),
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k as i64,
                0,
                *b_d.device_ptr(),
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k as i64,
                0,
                0.0,
                *c_d.device_ptr(),
                ltsys::cudaDataType_t::CUDA_R_16BF,
                n as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            ).expect("canonical cublaslt gemm");
        }
        assert_eq!(
            unsafe { cudarc::driver::sys::cuStreamSynchronize(stream.stream) },
            cudarc::driver::sys::CUresult::CUDA_SUCCESS,
        );
        let c1 = dev.dtoh_sync_copy(&c1_d).expect("dtoh c1");
        let c2 = dev.dtoh_sync_copy(&c2_d).expect("dtoh c2");
        assert_eq!(c1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   c2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
}
