//! Memory-Length-Aware State Weighting `c(tau_h, W)^2` (`arXiv:2612.12939` §5).
//!
//! Short-window (`W = 1K..2K`) calibration systematically underestimates quantization sensitivity
//! of long-memory linear-attention / GDN / KDA heads (`tau_h > 1000`), hurting 32K–256K needle
//! and RULER retrieval while appearing invisible on short-context perplexity.
//!
//! For a recurrent head `h` with resting retention decay `alpha_h = exp(g_h)` (`g_h < 0`) and
//! characteristic memory length `tau_h = -1 / ln(alpha_h) = -1 / g_h > 0`, the steady-state
//! squared state energy ratio between target long context `L` and calibration window `W` is:
//!
//!   c(tau_h, W, L)^2 = (1 - exp(-2 L / tau_h)) / (1 - exp(-2 W / tau_h))
//!
//! with exact asymptotic limits:
//!   - `tau_h << W` (fast-decay head): `c^2 -> 1.0`
//!   - `tau_h >> L` (persistent retrieval head): `c^2 -> L / W` (`16x` at `W=2048, L=32768`).
//!
//! This shared module computes exact per-head `tau_h` and `c(tau_h, W, L)^2` directly from
//! global model decay weights (`A_log`, `dt_bias`) deterministically before TP sharding so all
//! TP ranks protect the exact same long-memory layers/heads in lossless FP32 under `--gdn-state
//! ruiz|q8ef` (`Qwen4`/`Qwen3.8`) and `StateTier` resting KDA snapshots (`kimi31`/`ling32`/`glm53`).

/// Default short calibration window `W` matching standard 2K calibration runs.
pub const DEFAULT_CALIB_W: usize = 2048;
/// Default long-context evaluation horizon `L` (32K RULER / long-ctx needle).
pub const DEFAULT_TARGET_L: usize = 32_768;
/// Characteristic memory-length threshold (tokens) above which a head is long-memory.
pub const DEFAULT_LONG_MEM_TAU: f64 = 1000.0;
/// Default fraction of linear-attention / KDA layers to keep in lossless FP32.
pub const DEFAULT_FP32_PROTECT_FRAC: f64 = 0.25;

/// Numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
pub fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Resting characteristic memory length `tau_h = -1 / g_h^(0)` (in tokens) for a GDN/KDA head
/// with decay log-rate `a_log` and neutral (`a = 0`) gate bias `dt_bias`:
///   `g_h^(0) = -exp(a_log) * softplus(dt_bias)`
///   `tau_h   = 1 / (exp(a_log) * softplus(dt_bias))`.
#[inline]
pub fn head_tau_from_decay_params(a_log: f32, dt_bias: f32) -> f64 {
    if !a_log.is_finite() || !dt_bias.is_finite() {
        return 0.0;
    }
    let rate = (a_log as f64).clamp(-20.0, 20.0).exp() * softplus(dt_bias as f64);
    if rate <= 1e-12 {
        1e12
    } else {
        (1.0 / rate).min(1e12)
    }
}

/// Extract per-head resting memory lengths `tau_h` from `(a_log, dt_bias)`.
/// Supports both:
///   - per-head `dt_bias` (`dt_bias.len() == a_log.len()`, e.g. Qwen3.5/3.8/4 GDN)
///   - per-channel `dt_bias` (`dt_bias.len() == a_log.len() * head_dim`, e.g. Kimi/GLM KDA),
///     where each head's effective retention uses the 25th-percentile (slower-decay) channel bias
///     so a head with persistent memory channels is never masked by fast-decay channels!
pub fn head_taus_from_weights(a_log: &[f32], dt_bias: &[f32]) -> Vec<f64> {
    let nh = a_log.len();
    if nh == 0 {
        return Vec::new();
    }
    if dt_bias.len() == nh {
        return (0..nh)
            .map(|h| head_tau_from_decay_params(a_log[h], dt_bias[h]))
            .collect();
    }
    if dt_bias.len() > nh && dt_bias.len() % nh == 0 {
        let hd = dt_bias.len() / nh;
        let mut out = Vec::with_capacity(nh);
        let mut chan = Vec::with_capacity(hd);
        for h in 0..nh {
            chan.clear();
            for &b in &dt_bias[h * hd..(h + 1) * hd] {
                if b.is_finite() {
                    chan.push(b);
                }
            }
            let eff_bias = if chan.is_empty() {
                0.0f32
            } else {
                let q = chan.len() / 4;
                let (_, v, _) = chan.select_nth_unstable_by(q, |a, b| a.total_cmp(b));
                *v
            };
            out.push(head_tau_from_decay_params(a_log[h], eff_bias));
        }
        return out;
    }
    // Fallback if dt_bias shape is unexpected: neutral dt_bias = 0.0
    a_log
        .iter()
        .map(|&al| head_tau_from_decay_params(al, 0.0))
        .collect()
}

/// Exact closed-form memory-length weighting factor `c(tau_h, W, L)^2` (`arXiv:2612.12939` §5):
///
///   `c(tau_h, W, L)^2 = (1 - exp(-2 L / tau_h)) / (1 - exp(-2 W / tau_h))`
///
/// Always `>= 1.0` for `L >= W`, monotonically increasing in `tau_h`, bounded cleanly by `L / W`.
#[inline]
pub fn mem_length_weight_sq(tau_h: f64, calib_w: usize, target_l: usize) -> f64 {
    if calib_w == 0 || target_l <= calib_w || !tau_h.is_finite() || tau_h <= 0.0 {
        return 1.0;
    }
    let w = calib_w as f64;
    let l = target_l as f64;
    let ratio_max = l / w;
    let x_w = 2.0 * w / tau_h;
    let x_l = 2.0 * l / tau_h;
    if x_w < 1e-6 {
        // Exact Taylor limit: (x_l - x_l^2/2) / (x_w - x_w^2/2) -> L / W
        let num = x_l * (1.0 - 0.5 * x_l);
        let den = x_w * (1.0 - 0.5 * x_w);
        return (num / den).clamp(1.0, ratio_max);
    }
    if x_w > 50.0 {
        return 1.0;
    }
    let num = -(-x_l).exp_m1();
    let den = -(-x_w).exp_m1();
    if den <= 1e-18 {
        ratio_max
    } else {
        (num / den).clamp(1.0, ratio_max)
    }
}

/// Per-layer memory-length sensitivity profile computed from global `(A_log, dt_bias)`.
#[derive(Clone, Debug)]
pub struct LayerMemProfile {
    pub layer_idx: usize,
    pub total_heads: usize,
    pub long_mem_heads: usize,
    pub max_tau: f64,
    pub mean_c2: f64,
    pub max_c2: f64,
}

impl LayerMemProfile {
    pub fn from_weights(
        layer_idx: usize,
        a_log: &[f32],
        dt_bias: &[f32],
        calib_w: usize,
        target_l: usize,
        min_tau: f64,
    ) -> Self {
        let taus = head_taus_from_weights(a_log, dt_bias);
        if taus.is_empty() {
            return Self {
                layer_idx,
                total_heads: 0,
                long_mem_heads: 0,
                max_tau: 0.0,
                mean_c2: 1.0,
                max_c2: 1.0,
            };
        }
        let mut sum_c2 = 0.0f64;
        let mut max_c2 = 1.0f64;
        let mut max_tau = 0.0f64;
        let mut long_mem_heads = 0usize;
        for &tau in &taus {
            let c2 = mem_length_weight_sq(tau, calib_w, target_l);
            sum_c2 += c2;
            if c2 > max_c2 {
                max_c2 = c2;
            }
            if tau > max_tau {
                max_tau = tau;
            }
            if tau >= min_tau {
                long_mem_heads += 1;
            }
        }
        Self {
            layer_idx,
            total_heads: taus.len(),
            long_mem_heads,
            max_tau,
            mean_c2: sum_c2 / (taus.len() as f64),
            max_c2,
        }
    }
}

/// Deterministically select linear-attention / KDA layers to keep in lossless FP32 using
/// memory-length-weighted sensitivity `mean_c2` (`arXiv:2612.12939` §5).
///
/// Returns a `Vec<bool>` indexed by `layer_idx` (`len == num_layers`):
///   - If `always_protect_layer0` is true, layer `0` (if present in `profiles`) is always `true`.
///   - Among remaining layers with `max_tau >= min_tau`, selects the top layers by descending
///     `(mean_c2, max_c2, max_tau)` up to `ceil(profiles.len() * protect_frac)` total protected
///     layers (deterministic tie-break by ascending `layer_idx` so all TP ranks agree bit-for-bit).
pub fn select_fp32_protected_layers(
    num_layers: usize,
    profiles: &[LayerMemProfile],
    always_protect_layer0: bool,
    protect_frac: f64,
    min_tau: f64,
) -> Vec<bool> {
    let mut mask = vec![false; num_layers];
    if profiles.is_empty() || num_layers == 0 {
        return mask;
    }
    let mut protected = 0usize;
    if always_protect_layer0 {
        if let Some(p0) = profiles.iter().find(|p| p.layer_idx == 0) {
            if p0.layer_idx < num_layers {
                mask[p0.layer_idx] = true;
                protected += 1;
            }
        }
    }
    let budget = ((profiles.len() as f64) * protect_frac.clamp(0.0, 1.0)).ceil() as usize;
    if protected >= budget {
        return mask;
    }

    let mut cands: Vec<&LayerMemProfile> = profiles
        .iter()
        .filter(|p| {
            p.layer_idx < num_layers
                && !mask[p.layer_idx]
                && p.max_tau >= min_tau
                && p.long_mem_heads > 0
        })
        .collect();

    cands.sort_by(|a, b| {
        b.mean_c2
            .total_cmp(&a.mean_c2)
            .then_with(|| b.max_c2.total_cmp(&a.max_c2))
            .then_with(|| b.max_tau.total_cmp(&a.max_tau))
            .then_with(|| a.layer_idx.cmp(&b.layer_idx))
    });

    for p in cands.into_iter().take(budget.saturating_sub(protected)) {
        mask[p.layer_idx] = true;
    }
    mask
}

/// Per-head selection helper for fine-grained head-level bit/rank allocation.
/// Returns a `Vec<bool>` of length `a_log.len()` marking the top `protect_frac` long-memory heads
/// (`tau_h >= min_tau`) ranked by descending `c(tau_h, W, L)^2`.
pub fn select_fp32_protected_heads(
    a_log: &[f32],
    dt_bias: &[f32],
    calib_w: usize,
    target_l: usize,
    protect_frac: f64,
    min_tau: f64,
) -> Vec<bool> {
    let taus = head_taus_from_weights(a_log, dt_bias);
    let nh = taus.len();
    let mut mask = vec![false; nh];
    if nh == 0 {
        return mask;
    }
    let budget = ((nh as f64) * protect_frac.clamp(0.0, 1.0)).ceil() as usize;
    let mut ranked: Vec<(usize, f64, f64)> = taus
        .iter()
        .enumerate()
        .filter(|&(_, &tau)| tau >= min_tau)
        .map(|(h, &tau)| (h, mem_length_weight_sq(tau, calib_w, target_l), tau))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    for (h, _, _) in ranked.into_iter().take(budget) {
        mask[h] = true;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_c2_matches_exact_analytical_values_and_monotonicity() {
        let w = 2048;
        let l = 32_768;
        let c2_fast = mem_length_weight_sq(50.0, w, l);
        let c2_1k = mem_length_weight_sq(1_000.0, w, l);
        let c2_4k = mem_length_weight_sq(4_000.0, w, l);
        let c2_20k = mem_length_weight_sq(20_000.0, w, l);
        let c2_inf = mem_length_weight_sq(1e10, w, l);

        assert!((c2_fast - 1.0).abs() < 1e-6, "fast={c2_fast}");
        assert!(c2_1k > 1.01 && c2_1k < 1.02, "1k={c2_1k}");
        assert!(c2_4k > 1.50 && c2_4k < 1.65, "4k={c2_4k}");
        assert!(c2_20k > 5.0 && c2_20k < 5.4, "20k={c2_20k}");
        assert!((c2_inf - 16.0).abs() < 1e-3, "inf={c2_inf}");
        assert!(c2_fast < c2_1k && c2_1k < c2_4k && c2_4k < c2_20k && c2_20k < c2_inf);
    }

    #[test]
    fn layer_selector_protects_layer0_and_highest_memory_length_layers() {
        // 8 linear-attention layers: L0 always protected; L3 and L6 have ultra-long tau > 10,000;
        // remaining layers have fast decay tau ~ 20..100.
        let fast_a = vec![0.0f32; 8];       // exp(0) * softplus(0) = 0.693 -> tau ~ 1.44
        let fast_b = vec![0.0f32; 8];
        let long_a = vec![-6.0f32; 8];      // exp(-6) * softplus(-4) ~ 4.5e-5 -> tau ~ 22,000!
        let long_b = vec![-4.0f32; 8];
        let med_a = vec![-4.0f32; 8];       // exp(-4) * softplus(-3) ~ 8.9e-4 -> tau ~ 1,124
        let med_b = vec![-3.0f32; 8];

        let mut profiles = Vec::new();
        for li in 0..8 {
            let (al, db) = match li {
                3 => (&long_a, &long_b),
                6 => (&long_a, &long_b),
                5 => (&med_a, &med_b),
                _ => (&fast_a, &fast_b),
            };
            profiles.push(LayerMemProfile::from_weights(
                li, al, db, DEFAULT_CALIB_W, DEFAULT_TARGET_L, DEFAULT_LONG_MEM_TAU,
            ));
        }

        // Budget = ceil(8 * 0.375) = 3 layers -> L0 (always), L3, L6 (highest c^2)
        let mask = select_fp32_protected_layers(8, &profiles, true, 0.375, DEFAULT_LONG_MEM_TAU);
        assert!(mask[0], "layer 0 must stay FP32");
        assert!(mask[3], "long-memory layer 3 must be protected");
        assert!(mask[6], "long-memory layer 6 must be protected");
        assert!(!mask[1] && !mask[2] && !mask[4] && !mask[5] && !mask[7]);
    }

    #[test]
    fn per_channel_kda_dt_bias_detects_persistent_heads() {
        // 4 heads, head_dim = 8; head 2 has slow negative dt_bias channels -> tau >> 1000
        let a_log = vec![0.0f32, 0.0, -5.0, 0.0];
        let mut dt_bias = vec![0.5f32; 4 * 8];
        for c in 0..8 {
            dt_bias[2 * 8 + c] = -4.0;
        }
        let head_mask = select_fp32_protected_heads(
            &a_log, &dt_bias, DEFAULT_CALIB_W, DEFAULT_TARGET_L, 0.25, DEFAULT_LONG_MEM_TAU,
        );
        assert_eq!(head_mask, vec![false, false, true, false]);
    }
}
