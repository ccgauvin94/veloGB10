//! `glm53::cpu` — Bit-exact FP32 CPU reference oracle for **both** GLM-5.3 (`GlmMoeDsaForCausalLM`)
//! and GLM-5.3-Flash (`Glm5NextForConditionalGeneration`), plus Vision, MTP, DSpark/DFlash2 drafters,
//! and lossless `temperature > 0` Leviathan speculative rejection sampling!
//!
//! Used by `--probe-glm53-cpu` and `cargo test --lib glm53::cpu` (100% CPU, zero GPU required).

/// Reference RMSNorm matching `Glm5NextTextRMSNorm` / `GlmMoeDsaRMSNorm` (intermediate BF16 round before weight multiply).
pub fn rmsnorm_bf16_ref(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    assert_eq!(d, weight.len());
    let sq_mean = x.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
    let inv = 1.0f32 / (sq_mean + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&xi, &wi)| {
            let n_bf = half::bf16::from_f32(xi * inv).to_f32();
            let w_bf = half::bf16::from_f32(wi).to_f32();
            half::bf16::from_f32(n_bf * w_bf).to_f32()
        })
        .collect()
}

/// Reference FP32 LayerNorm with weight + bias (`indexer.k_norm` & Vision `post_projection_norm`).
pub fn layernorm_ref(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let mean = x.iter().sum::<f32>() / (d as f32);
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
    let inv = 1.0f32 / (var + eps).sqrt();
    (0..d)
        .map(|i| half::bf16::from_f32((x[i] - mean) * inv * weight[i] + bias[i]).to_f32())
        .collect()
}

/// Reference SwiGLU (`limit <= 0.0` = unclamped GLM-5.3; `limit = 10.0` = clamped GLM-5.3-Flash:
/// `gate = min(gate, limit)` with NO min clamp, `up = clamp(up, -limit, +limit)`).
pub fn swiglu_ref(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g0, &u0)| {
            let (g, u) = if limit > 0.0 {
                (g0.min(limit), u0.clamp(-limit, limit))
            } else {
                (g0, u0)
            };
            let silu = g / (1.0 + (-g).exp());
            silu * u
        })
        .collect()
}

/// Reference GLM-5.3 interleaved RoPE (`modeling_glm_moe_dsa.py::apply_rotary_pos_emb_interleave`):
/// de-interleaves `x[0::2]` and `x[1::2]` and concatenates `[x1 * cos - x2 * sin, x2 * cos + x1 * sin]`.
pub fn apply_rope_interleave_ref(x: &[f32], pos: usize, rope_theta: f32) -> Vec<f32> {
    let dim = x.len();
    assert!(dim % 2 == 0);
    let half_d = dim / 2;
    let mut out = vec![0.0f32; dim];
    for j in 0..half_d {
        let inv_freq = rope_theta.powf(-2.0 * (j as f32) / (dim as f32));
        let angle = (pos as f32) * inv_freq;
        let c = half::bf16::from_f32(angle.cos()).to_f32();
        let s = half::bf16::from_f32(angle.sin()).to_f32();
        let x1 = x[2 * j];
        let x2 = x[2 * j + 1];
        out[j] = half::bf16::from_f32(x1 * c - x2 * s).to_f32();
        out[half_d + j] = half::bf16::from_f32(x2 * c + x1 * s).to_f32();
    }
    out
}

/// Reference GLM-5.3-Flash 4-stream manifold-constrained Hyper-Connection (`Glm5NextTextHyperConnection`).
/// Returns `(post[4], comb[4][4], collapsed[D])`.
pub fn mhc_pre_sinkhorn_ref(
    streams: &[[f32; 4]], // [D][4] or flattened [4, D] passed via slice below
    streams_flat: &[f32], // [4 * D]
    fn_w: &[f32],         // [24, 4 * D]
    base_b: &[f32; 24],
    scale_s: &[f32; 3],
    d: usize,
    sinkhorn_iters: usize,
    rms_eps: f32,
    hc_eps: f32,
) -> ([f32; 4], [[f32; 4]; 4], Vec<f32>) {
    let _ = streams;
    let flat_d = 4 * d;
    assert_eq!(streams_flat.len(), flat_d);
    assert_eq!(fn_w.len(), 24 * flat_d);

    let sq_mean = streams_flat.iter().map(|&v| v * v).sum::<f32>() / (flat_d as f32);
    let inv = 1.0f32 / (sq_mean + rms_eps).sqrt();
    let normed: Vec<f32> = streams_flat.iter().map(|&v| v * inv).collect();

    let mut lin = [0.0f32; 24];
    for r in 0..24 {
        let wr = &fn_w[r * flat_d..(r + 1) * flat_d];
        lin[r] = normed.iter().zip(wr.iter()).map(|(&a, &b)| a * b).sum();
    }

    let mut pre = [0.0f32; 4];
    let mut post = [0.0f32; 4];
    for s in 0..4 {
        pre[s] = 1.0 / (1.0 + (-(lin[s] * scale_s[0] + base_b[s])).exp()) + hc_eps;
        post[s] = 2.0 / (1.0 + (-(lin[4 + s] * scale_s[1] + base_b[4 + s])).exp());
    }

    let mut comb = [[0.0f32; 4]; 4];
    for i in 0..4 {
        let mut mx = f32::NEG_INFINITY;
        for j in 0..4 {
            comb[i][j] = lin[8 + i * 4 + j] * scale_s[2] + base_b[8 + i * 4 + j];
            mx = mx.max(comb[i][j]);
        }
        let mut sm = 0.0f32;
        for j in 0..4 {
            comb[i][j] = (comb[i][j] - mx).exp();
            sm += comb[i][j];
        }
        for j in 0..4 {
            comb[i][j] = comb[i][j] / sm + hc_eps;
        }
    }

    // 1st col norm + (sinkhorn_iters - 1) row+col norms
    for j in 0..4 {
        let csum = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
        for i in 0..4 {
            comb[i][j] /= csum;
        }
    }
    for _ in 1..sinkhorn_iters {
        for i in 0..4 {
            let rsum = comb[i][0] + comb[i][1] + comb[i][2] + comb[i][3] + hc_eps;
            for j in 0..4 {
                comb[i][j] /= rsum;
            }
        }
        for j in 0..4 {
            let csum = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
            for i in 0..4 {
                comb[i][j] /= csum;
            }
        }
    }

    let mut collapsed = vec![0.0f32; d];
    for col in 0..d {
        let acc = pre[0] * streams_flat[col]
            + pre[1] * streams_flat[d + col]
            + pre[2] * streams_flat[2 * d + col]
            + pre[3] * streams_flat[3 * d + col];
        collapsed[col] = half::bf16::from_f32(acc).to_f32();
    }
    (post, comb, collapsed)
}

/// Reference GLM-5.3-Flash KDA single-head step (`hd = 128`, `safe_gate_lower_bound = -5.0`).
pub fn kda_head_step_ref(
    q: &[f32; 128],
    k: &[f32; 128],
    v: &[f32; 128],
    raw_f: &[f32; 128],
    dt_bias: &[f32; 128],
    a_log: f32,
    raw_beta: f32,
    state: &mut [[f32; 128]; 128],
    gate_lower_bound: f32,
) -> ([f32; 128], [f32; 128], [f32; 128], [f32; 128]) {
    let a_exp = a_log.exp();
    let mut sg = [0.0f32; 128];
    for i in 0..128 {
        let fv = raw_f[i] + dt_bias[i];
        let g = if gate_lower_bound < 0.0 {
            gate_lower_bound / (1.0 + (-a_exp * fv).exp())
        } else {
            let sp = if fv > 20.0 { fv } else { (1.0 + fv.exp()).ln() };
            -a_exp * sp
        };
        sg[i] = g.exp();
    }

    let q_inv = 1.0f32 / (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt() * (128.0f32).powf(-0.5);
    let k_inv = 1.0f32 / (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
    let mut sq = [0.0f32; 128];
    let mut sk = [0.0f32; 128];
    for i in 0..128 {
        sq[i] = q[i] * q_inv;
        sk[i] = k[i] * k_inv;
    }

    let beta = 1.0f32 / (1.0 + (-raw_beta).exp());
    let mut delta = [0.0f32; 128];
    let mut out = [0.0f32; 128];

    for dv in 0..128 {
        let mut vhat = 0.0f32;
        for dk in 0..128 {
            state[dk][dv] *= sg[dk];
            vhat += state[dk][dv] * sk[dk];
        }
        let d = beta * (v[dv] - vhat);
        delta[dv] = d;
        let mut o = 0.0f32;
        for dk in 0..128 {
            state[dk][dv] += sk[dk] * d;
            o += state[dk][dv] * sq[dk];
        }
        out[dv] = o;
    }
    (out, sk, sg, delta)
}

/// Reference GLM-5.3-Flash `index_kpool = 4` pool key compression for one 4-token pool (`[4, 128]`).
pub fn kpool4_compress_ref(
    keys: &[[f32; 128]; 4],
    gates: &[[f32; 128]; 4],
    ape: &[[f32; 128]; 4],
) -> [f32; 128] {
    let mut pool_key = [0.0f32; 128];
    for d in 0..128 {
        let mut lg = [0.0f32; 4];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..4 {
            lg[j] = gates[j][d] + ape[j][d];
            mx = mx.max(lg[j]);
        }
        let mut sm = 0.0f32;
        for j in 0..4 {
            lg[j] = (lg[j] - mx).exp();
            sm += lg[j];
        }
        let mut acc = 0.0f32;
        for j in 0..4 {
            let p_bf = half::bf16::from_f32(lg[j] / sm).to_f32();
            acc += p_bf * keys[j][d];
        }
        pool_key[d] = half::bf16::from_f32(acc).to_f32();
    }
    pool_key
}

/// Reference MoE sigmoid + `e_score_correction_bias` top-K router (`E=256` or `288`, `topk=8`, `scale=2.5`).
pub fn moe_router_topk_ref(
    logits: &[f32],
    bias: &[f32],
    topk: usize,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    assert_eq!(logits.len(), bias.len());
    let e_cnt = logits.len();
    let probs: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut cands: Vec<(usize, f32)> = (0..e_cnt).map(|e| (e, probs[e] + bias[e])).collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cands.truncate(topk);
    let sum_p: f32 = cands.iter().map(|&(e, _)| probs[e]).sum::<f32>() + 1e-20;
    cands
        .into_iter()
        .map(|(e, _)| (e, probs[e] * routed_scaling_factor / sum_p))
        .collect()
}

/// Exact Leviathan et al. (2023) speculative rejection sampling step (`temperature > 0` lossless!).
/// Given target sparse distribution `p` (`Vec<(tok, prob)>`, summing to 1.0) and draft distribution `q`,
/// returns `(accepted: bool, emitted_token: u32)`.
pub fn leviathan_verify_step(
    target_dist: &[(u32, f32)],
    draft_dist: &[(u32, f32)],
    draft_tok: u32,
    u_accept: f32,
    u_resample: f32,
) -> (bool, u32) {
    let p_x = target_dist
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_x = draft_dist
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, q)| q)
        .unwrap_or(0.0);

    let accept_prob = if q_x <= 0.0 {
        if p_x > 0.0 { 1.0 } else { 0.0 }
    } else {
        (p_x / q_x).min(1.0)
    };
    if u_accept < accept_prob {
        return (true, draft_tok);
    }

    // Residual distribution: norm(max(0, p(v) - q(v)))
    let mut resid = Vec::with_capacity(target_dist.len());
    let mut sum_r = 0.0f32;
    for &(id, pv) in target_dist {
        let qv = draft_dist
            .iter()
            .find(|&&(qid, _)| qid == id)
            .map(|&(_, q)| q)
            .unwrap_or(0.0);
        let rv = (pv - qv).max(0.0);
        if rv > 0.0 {
            resid.push((id, rv));
            sum_r += rv;
        }
    }
    if sum_r <= 0.0 || resid.is_empty() {
        return (false, target_dist.first().map(|x| x.0).unwrap_or(draft_tok));
    }
    let thresh = u_resample * sum_r;
    let mut acc = 0.0f32;
    for &(id, rv) in &resid {
        acc += rv;
        if acc >= thresh {
            return (false, id);
        }
    }
    (false, resid.last().unwrap().0)
}

/// Run the full CPU self-test suite (invoked by `--probe-glm53-cpu` and unit tests).
pub fn run_cpu_oracle_suite() -> anyhow::Result<String> {
    // 1. mHC 20-iter Sinkhorn doubly-stochastic check using realistic GLM-5.3-Flash L0 scale/base
    let d = 128usize;
    let streams_flat: Vec<f32> = (0..4 * d)
        .map(|i| (((i * 2654435761) & 0xffff) as f32 / 32768.0) - 1.0)
        .collect();
    let fn_w: Vec<f32> = (0..24 * 4 * d)
        .map(|i| ((((i * 2246822519 + 13) & 0xffff) as f32 / 32768.0) - 1.0) * 0.04)
        .collect();
    let base_b = [
        -7.5831f32, 0.5753, -7.2021, -7.7596,
        2.6923, 1.4962, -1.5322, -1.1476,
        0.0001, -8.0, -8.0, -8.0,
        -8.0, -0.0003, -8.0, -8.0,
        -8.0, -8.0, -0.0003, -8.0,
        -8.0, -8.0, -8.0, -0.0003,
    ];
    let scale_s = [0.0614f32, 0.0446, 0.0889];
    let (post, comb, collapsed) =
        mhc_pre_sinkhorn_ref(&[], &streams_flat, &fn_w, &base_b, &scale_s, d, 20, 1e-5, 1e-6);
    anyhow::ensure!(collapsed.len() == d && post.iter().all(|&p| p > 0.0 && p < 2.0));
    for i in 0..4 {
        let rsum: f32 = comb[i].iter().sum();
        let csum: f32 = (0..4).map(|r| comb[r][i]).sum();
        anyhow::ensure!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row {i} sum={rsum}");
        anyhow::ensure!((csum - 1.0).abs() < 1e-3, "Sinkhorn col {i} sum={csum}");
    }

    // 2. KDA Base-S + Rank-1 Replay Rollback 0-ULP bit-exactness check
    let mut s_true = [[0.01f32; 128]; 128];
    let s_base = s_true;
    let mut logs = Vec::new();
    for step in 0..5usize {
        let mut q = [0.0f32; 128];
        let mut k = [0.0f32; 128];
        let mut v = [0.0f32; 128];
        let mut rf = [0.0f32; 128];
        let dt = [-0.2f32; 128];
        for i in 0..128 {
            q[i] = ((step * 131 + i) as f32 * 0.11).sin();
            k[i] = ((step * 97 + i) as f32 * 0.07).cos();
            v[i] = ((step * 53 + i) as f32 * 0.05).sin();
            rf[i] = ((step * 31 + i) as f32 * 0.03).cos();
        }
        let (_out, sk, sg, delta) =
            kda_head_step_ref(&q, &k, &v, &rf, &dt, 0.3, 0.2, &mut s_true, -5.0);
        logs.push((sk, sg, delta, s_true));
    }
    // Rollback to step_idx = 2 from s_base + rank-1 logs must be 0-ULP identical to s_true after step 2!
    let mut s_rb = s_base;
    for t in 0..=2 {
        let (ref sk, ref sg, ref delta, _) = logs[t];
        for dv in 0..128 {
            for dk in 0..128 {
                s_rb[dk][dv] = s_rb[dk][dv] * sg[dk] + sk[dk] * delta[dv];
            }
        }
    }
    for dk in 0..128 {
        for dv in 0..128 {
            anyhow::ensure!(
                s_rb[dk][dv].to_bits() == logs[2].3[dk][dv].to_bits(),
                "KDA rollback ULP mismatch at ({dk},{dv})"
            );
        }
    }

    // 3. Clamped SwiGLU asymmetry check (`gate` has NO min clamp, `up` is clamped to `[-10, 10]`)
    let sw = swiglu_ref(&[-25.0, 25.0], &[-25.0, 25.0], 10.0);
    let g_neg = -25.0f32 / (1.0 + 25.0f32.exp()) * (-10.0f32);
    let g_pos = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0f32;
    anyhow::ensure!((sw[0] - g_neg).abs() < 1e-6 && (sw[1] - g_pos).abs() < 1e-4);

    // 4. Leviathan T > 0 exact marginal distribution check across 100x100 deterministic grid
    let target = vec![(10u32, 0.55f32), (20, 0.30), (30, 0.15)];
    let draft = vec![(10u32, 0.25f32), (20, 0.60), (30, 0.15)];
    let mut marginal = [0.0f64; 3];
    let n_grid = 200usize;
    for &(dtok, dq) in &draft {
        for ia in 0..n_grid {
            let ua = (ia as f32 + 0.5) / (n_grid as f32);
            for ir in 0..n_grid {
                let ur = (ir as f32 + 0.5) / (n_grid as f32);
                let (_acc, out_tok) = leviathan_verify_step(&target, &draft, dtok, ua, ur);
                let idx = match out_tok {
                    10 => 0,
                    20 => 1,
                    _ => 2,
                };
                marginal[idx] += (dq as f64) / ((n_grid * n_grid) as f64);
            }
        }
    }
    for (i, &(_, tp)) in target.iter().enumerate() {
        anyhow::ensure!(
            (marginal[i] - tp as f64).abs() < 3e-3,
            "Leviathan marginal[{i}] = {:.5} != {:.5}",
            marginal[i],
            tp
        );
    }

    Ok("GLM53_CPU_ORACLE_OK mhc_sinkhorn20=PASS kda_0ulp_rollback=PASS clamped_swiglu=PASS leviathan_t_gt_0=PASS".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_oracle_suite_passes() {
        let msg = run_cpu_oracle_suite().unwrap();
        assert!(msg.starts_with("GLM53_CPU_ORACLE_OK"));
    }

    #[test]
    fn interleaved_rope_preserves_inner_product_shift_invariance() {
        let q: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).sin()).collect();
        let k: Vec<f32> = (0..64).map(|i| (i as f32 * 0.23).cos()).collect();
        // Relative position delta = 7 should match at (10, 3) vs (110, 103) up to BF16 cos/sin rounding!
        let qa = apply_rope_interleave_ref(&q, 10, 8_000_000.0);
        let ka = apply_rope_interleave_ref(&k, 3, 8_000_000.0);
        let qb = apply_rope_interleave_ref(&q, 110, 8_000_000.0);
        let kb = apply_rope_interleave_ref(&k, 103, 8_000_000.0);
        let dot_a: f32 = qa.iter().zip(ka.iter()).map(|(a, b)| a * b).sum();
        let dot_b: f32 = qb.iter().zip(kb.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_a - dot_b).abs() < 5e-2, "dot_a={dot_a} vs dot_b={dot_b}");
    }
}
