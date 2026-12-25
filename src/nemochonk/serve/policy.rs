//! Speculative budget allocator, per-depth confidence calibration (`cal_j`), concave
//! water-filling across up to 32 active lanes, and `--spec-lanes-max auto` crossover meter
//! (`ST-SPEC-052`, `ST-SPEC-053`, `ST-SPEC-031`, `ST-SERV-005`).

const NB: usize = 16;
const MAX_D: usize = 16;

/// Mode for `--spec-lanes-max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecLanesMode {
    /// Measure speculative batched throughput vs plain M=B step rate and switch automatically.
    Auto,
    /// Fixed hard cap on active concurrent lanes using speculation.
    Cap(usize),
}

impl SpecLanesMode {
    pub fn from_cli() -> Self {
        let val = crate::opts::get(crate::opt!("spec-lanes-max"))
            .unwrap_or_else(|| "auto".to_string())
            .trim()
            .to_ascii_lowercase();
        match val.as_str() {
            "" | "auto" | "v1" | "v2" => Self::Auto,
            _ => val
                .parse::<usize>()
                .map(|c| Self::Cap(c.clamp(0, 32)))
                .unwrap_or(Self::Auto),
        }
    }
}

/// Online calibrated draft-length & verify-cost policy shared by scheduler decode rounds.
#[derive(Clone, Debug)]
pub struct SpecPolicy {
    /// Confidence bucket `(acc_ema, tried_ema)` over `[0, 1)`.
    acc: [(f64, f64); NB],
    /// BudgetSpec per-depth ratio `(real_acc, pred_acc)` for `cal_j` in `[0.75, 1.15]`.
    depth_cal: [(f64, f64); MAX_D],
    /// Online linear verify-cost model `verify_ms(m) ~= v_base + v_slope * (m - 1)`.
    pub v_base: f64,
    pub v_slope: f64,
    pub draft_ms: f64,
    /// Empirical rate EWMA per `(busy_lanes_idx 0..=32, greedy 0/1, arm 0=plain, 1=spec)` (`tok/ms`).
    arm_rate: [[[f64; 2]; 2]; 33],
    arm_steps: [[[u64; 2]; 2]; 33],
    cur_arm: [usize; 2],
    steps_in_arm: [u64; 2],
}

#[inline]
fn conf_bucket(c: f32) -> usize {
    ((c.clamp(0.0, 0.999_999) as f64) * (NB as f64)) as usize
}

impl SpecPolicy {
    pub fn new(v_base_ms: f64, v_slope_ms: f64, draft_ms: f64) -> Self {
        let mut acc = [(0.0, 0.0); NB];
        for (b, slot) in acc.iter_mut().enumerate() {
            let mid = (b as f64 + 0.5) / (NB as f64);
            *slot = (4.0 * mid * 0.9, 4.0);
        }
        Self {
            acc,
            depth_cal: [(8.0, 8.0); MAX_D],
            v_base: v_base_ms.max(1.0),
            v_slope: v_slope_ms.max(0.05),
            draft_ms: draft_ms.max(0.1),
            arm_rate: [[[0.0; 2]; 2]; 33],
            arm_steps: [[[0; 2]; 2]; 33],
            cur_arm: [1, 1],
            steps_in_arm: [0, 0],
        }
    }

    #[inline]
    pub fn verify_ms(&self, m_rows: usize) -> f64 {
        self.v_base + self.v_slope * (m_rows.saturating_sub(1) as f64)
    }

    #[inline]
    pub fn est_accept(&self, conf: f32, depth: usize) -> f64 {
        let (a, n) = self.acc[conf_bucket(conf)];
        let base = (a / n.max(1e-6)).clamp(0.0, 1.0);
        let (r, p) = self.depth_cal[depth.min(MAX_D - 1)];
        let cal_j = (r / p.max(1e-3)).clamp(0.75, 1.15);
        (base * cal_j).clamp(0.0, 1.0)
    }

    pub fn observe_confs_only(&mut self, confs: &[f32], accepted: usize) {
        let w = 0.08f64;
        for (j, &c) in confs.iter().enumerate() {
            let pred = self.est_accept(c, j);
            let real = if j < accepted { 1.0 } else { 0.0 };
            let b = conf_bucket(c);
            self.acc[b].0 = self.acc[b].0 * (1.0 - w) + real * 4.0 * w;
            self.acc[b].1 = self.acc[b].1 * (1.0 - w) + 4.0 * w;
            let dc = &mut self.depth_cal[j.min(MAX_D - 1)];
            dc.0 = dc.0 * (1.0 - w) + real * 8.0 * w;
            dc.1 = dc.1 * (1.0 - w) + pred * 8.0 * w;
            if j >= accepted {
                break;
            }
        }
    }

    /// Observe outcome of one speculative round (`accepted` out of `confs.len()` drafted tokens)
    /// and update `cal_j`, confidence buckets, verify linear cost curve, and `S-C4XOVER` arm meter.
    pub fn observe_spec_round(
        &mut self,
        busy_lanes: usize,
        is_greedy: bool,
        m_verify_rows: usize,
        confs: &[f32],
        accepted: usize,
        wall_ms: f64,
        delivered_tokens: usize,
    ) {
        if !confs.is_empty() {
            self.observe_confs_only(confs, accepted);
        }
        if wall_ms > 0.1 {
            let err = wall_ms - self.draft_ms - self.verify_ms(m_verify_rows);
            if m_verify_rows <= 2 {
                self.v_base = (self.v_base + 0.05 * err).clamp(2.0, 200.0);
            } else {
                self.v_base = (self.v_base + 0.02 * err).clamp(2.0, 200.0);
                let step_s = err / (m_verify_rows - 1) as f64;
                self.v_slope = (self.v_slope + 0.03 * step_s).clamp(0.05, 10.0);
            }
            self.observe_arm(1, is_greedy, busy_lanes, delivered_tokens, wall_ms);
        }
    }

    pub fn observe_arm(
        &mut self,
        arm: usize,
        is_greedy: bool,
        busy_lanes: usize,
        delivered_tokens: usize,
        wall_ms: f64,
    ) {
        if wall_ms <= 0.05 {
            return;
        }
        let bl = busy_lanes.clamp(1, 32);
        let gi = usize::from(is_greedy);
        let tok_ms = (delivered_tokens as f64) / wall_ms;
        let prev = self.arm_rate[bl][gi][arm];
        self.arm_rate[bl][gi][arm] = if prev <= 0.0 || self.arm_steps[bl][gi][arm] < 4 {
            let n = (self.arm_steps[bl][gi][arm] + 1) as f64;
            prev + (tok_ms - prev) / n
        } else {
            prev * 0.90 + tok_ms * 0.10
        };
        self.arm_steps[bl][gi][arm] += 1;
        crate::metrics::spec_arm_charge(arm, wall_ms, delivered_tokens as f64);
        crate::metrics::spec_lanes_measured(arm, self.arm_rate[bl][gi][arm] * 1e3);
    }

    /// Decide whether concurrent step at `busy_lanes` uses speculation (`true`) or plain batched
    /// `1`-tok/lane (`false`), keeping `<= 8` lanes always speculative and probing/switching at
    /// high concurrency (`>= 9`) with hysteresis (`S-C4XOVER`).
    pub fn should_speculate_batched(
        &mut self,
        busy_lanes: usize,
        is_greedy: bool,
        mode: SpecLanesMode,
    ) -> bool {
        let bl = busy_lanes.clamp(1, 32);
        match mode {
            SpecLanesMode::Cap(cap) => bl <= cap,
            SpecLanesMode::Auto => {
                if bl <= 8 {
                    return true;
                }
                let gi = usize::from(is_greedy);
                self.steps_in_arm[gi] += 1;
                let s_spec = self.arm_steps[bl][gi][1];
                let s_plain = self.arm_steps[bl][gi][0];
                if s_spec < 8 {
                    self.cur_arm[gi] = 1;
                    return true;
                }
                if s_plain < 8 {
                    self.cur_arm[gi] = 0;
                    return false;
                }
                let r_spec = self.arm_rate[bl][gi][1] * 1e3;
                let r_plain = self.arm_rate[bl][gi][0] * 1e3;
                crate::metrics::spec_lanes_decision(r_spec, r_plain, 1.0, bl);
                if self.steps_in_arm[gi] >= 384 {
                    self.steps_in_arm[gi] = 0;
                    let alt = 1 - self.cur_arm[gi];
                    crate::metrics::spec_lanes_probe(alt);
                    self.cur_arm[gi] = alt;
                    return alt == 1;
                }
                let want = if self.cur_arm[gi] == 1 {
                    usize::from(r_spec * 1.03 >= r_plain)
                } else {
                    usize::from(r_spec >= r_plain * 1.02)
                };
                if want != self.cur_arm[gi] && self.steps_in_arm[gi] >= 12 {
                    self.cur_arm[gi] = want;
                    self.steps_in_arm[gi] = 0;
                    crate::metrics::spec_lanes_switch(want);
                }
                self.cur_arm[gi] == 1
            }
        }
    }

    /// Global concave water-filling over active lanes (`ST-SPEC-053`, `ST-SPEC-031`): given per-lane
    /// `max_drafts[b]`, predicted confidences `confs_opt[b]` (or `None` to use average curve), and
    /// total verify row budget `verify_budget` (`<= NC_MAX_VERIFY`), assigns `L_r in 0..=max_drafts[b]`
    /// such that `sum_b (1 + L_r) <= verify_budget` and expected net tokens/step is maximized!
    pub fn allocate_ragged_lengths(
        &self,
        max_drafts: &[usize],
        confs_opt: &[Option<&[f32]>],
        verify_budget: usize,
    ) -> Vec<usize> {
        let b_cnt = max_drafts.len();
        if b_cnt == 0 {
            return Vec::new();
        }
        let mut l_out = vec![0usize; b_cnt];
        let mut rem_rows = verify_budget.saturating_sub(b_cnt);
        let mut marginal_p = vec![1.0f64; b_cnt];

        // Greedy water-filling: at each step add 1 draft slot to the lane with highest marginal
        // acceptance `P(accept up to L_r + 1)` while above cost threshold (`v_slope / v_base`).
        while rem_rows > 0 {
            let mut best_b = None;
            let mut best_gain = 0.0f64;
            for b in 0..b_cnt {
                let d = l_out[b];
                if d >= max_drafts[b] {
                    continue;
                }
                let step_p = match confs_opt.get(b).and_then(|c| *c) {
                    Some(cs) if d < cs.len() => self.est_accept(cs[d], d),
                    _ => self.est_accept(0.68, d),
                };
                let gain = marginal_p[b] * step_p;
                if gain > best_gain {
                    best_gain = gain;
                    best_b = Some((b, gain));
                }
            }
            let Some((b, gain)) = best_b else {
                break;
            };
            // Marginal value check: stop adding slots if expected accepted token < incremental verify cost
            let cur_m = b_cnt + l_out.iter().sum::<usize>();
            let min_worthwhile = (self.v_slope / self.verify_ms(cur_m).max(1.0)).clamp(0.05, 0.45);
            if gain < min_worthwhile {
                break;
            }
            l_out[b] += 1;
            marginal_p[b] = gain;
            rem_rows -= 1;
        }
        l_out
    }
}
