//! `SlackTier`: deadline-driven Engram / PLE Host-RAM budget allocator.
//!
//! At step start (`t = 0`), a token's n-gram hash addresses are known immediately for **every**
//! Engram/PLE layer `L_i`. An embedding table consumed at layer `L_i` therefore enjoys an
//! asynchronous NVMe prefetch slack window:
//!
//!   `Slack(L_i) = sum_{l < L_i} T_hat_l`
//!
//! - Early layers (`L0` PLE on `Qwen4`, `L1` Engram on `Hy4-Flash` / `DSv4.1-Flash`) have `< 0.8 ms`
//!   slack — smaller than NVMe `p99` jitter — so they are **deadline-critical** and receive
//!   `85–95%` of `--engram-ram-gb` (or full resident RAM pin if the table fits).
//! - Deep layers (`L11 / L14 / L21 / L31`) enjoy `5–40 ms` of forward-pass slack — `20×–150×`
//!   larger than NVMe Ring-A `p99` (`~150–250 µs`) — so they only need a compact ring / hot CLOCK
//!   buffer (`64–256 MiB`) and stream misses completely latency-hidden off Ring A, freeing `90%+`
//!   of Host DDR5 RAM for Phase 2 L2 MoE experts!

use std::fmt;

/// Specification of one Engram or PLE lookup table attached to a model layer.
#[derive(Clone, Debug)]
pub struct EngramTableSpec {
    /// Human-readable label (e.g. `"L0_ple"`, `"L1_engram"`, `"L11_engram"`).
    pub id: String,
    /// 0-based transformer layer index where this table is consumed.
    pub layer_idx: usize,
    /// Full on-disk size of this table in bytes.
    pub total_bytes: u64,
    /// Single row record size in bytes (e.g., `96` B NVFP4 PLE, `192` B Hy4 BF16, `264` B D41).
    pub row_bytes: usize,
    /// Random reads issued per decode token for this table.
    pub reads_per_tok: usize,
}

/// Placement class chosen by [`SlackTierPlan::build`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlackClass {
    /// Entire table fits inside its deadline-critical RAM budget (0 disk reads during decode).
    ResidentPin,
    /// Deadline-critical early layer (`slack_ms < required_io_ms`): receives prioritized Host RAM
    /// CLOCK cache (85–95% of budget) so hot n-grams hit in `< 5 µs`.
    HotClockCache,
    /// Latency-hidden deep layer (`slack_ms >= required_io_ms`): streams misses asynchronously
    /// via Ring A starting at `t = 0`, using only a compact ring/hot buffer (`64–256 MiB`).
    StreamHidden,
}

impl fmt::Display for SlackClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SlackClass::ResidentPin => write!(f, "ResidentPin"),
            SlackClass::HotClockCache => write!(f, "HotClockCache"),
            SlackClass::StreamHidden => write!(f, "StreamHidden"),
        }
    }
}

/// Hardware & budget parameters driving [`SlackTierPlan::build`].
#[derive(Clone, Debug)]
pub struct SlackTierConfig {
    /// Total Host-RAM budget available for Engram/PLE tables (bytes).
    pub total_ram_budget_bytes: u64,
    /// Measured (or estimated) Ring-A NVMe 4 KiB read `p99` latency in microseconds.
    pub nvme_p99_us: f64,
    /// Safety multiplier on `nvme_p99_us` when judging whether a layer's slack hides NVMe I/O.
    pub safety_factor: f64,
    /// Minimum compact ring/CLOCK buffer allocated per latency-hidden deep table (bytes).
    pub hidden_layer_floor_bytes: u64,
    /// Maximum compact cache cap for a latency-hidden deep table before surplus is given to
    /// deadline-critical layers (bytes).
    pub hidden_layer_cap_bytes: u64,
    /// Estimated additional queuing overhead per concurrent Ring-A read in microseconds.
    pub per_read_queue_us: f64,
}

impl Default for SlackTierConfig {
    fn default() -> Self {
        Self {
            total_ram_budget_bytes: 4u64 << 30,
            nvme_p99_us: 250.0,
            safety_factor: 4.0,
            hidden_layer_floor_bytes: 64u64 << 20,
            hidden_layer_cap_bytes: 128u64 << 20,
            per_read_queue_us: 8.0,
        }
    }
}

/// Computed RAM allocation & prefetch schedule for one table.
#[derive(Clone, Debug)]
pub struct TableAllocation {
    pub id: String,
    pub layer_idx: usize,
    pub total_bytes: u64,
    pub slack_ms: f64,
    pub required_io_ms: f64,
    pub class: SlackClass,
    pub assigned_ram_bytes: u64,
    pub cache_slots: usize,
    /// Layer index at which async Ring-A prefetch should fire (`0` = at step start `t = 0`).
    pub prefetch_trigger_layer: usize,
}

/// Complete `SlackTier` allocation across all Engram/PLE tables of a model.
#[derive(Clone, Debug)]
pub struct SlackTierPlan {
    pub total_ram_budget_bytes: u64,
    pub assigned_total_bytes: u64,
    pub unallocated_ram_bytes: u64,
    pub tables: Vec<TableAllocation>,
}

impl SlackTierPlan {
    /// Build a deterministic, budget-conserving allocation from per-layer forward timings
    /// `layer_ms` (length = number of transformer layers) and `specs`.
    pub fn build(layer_ms: &[f64], specs: &[EngramTableSpec], cfg: &SlackTierConfig) -> Self {
        if specs.is_empty() {
            return Self {
                total_ram_budget_bytes: cfg.total_ram_budget_bytes,
                assigned_total_bytes: 0,
                unallocated_ram_bytes: cfg.total_ram_budget_bytes,
                tables: Vec::new(),
            };
        }

        let avg_layer_ms = if layer_ms.is_empty() {
            0.5
        } else {
            let sum: f64 = layer_ms.iter().copied().filter(|x| x.is_finite() && *x > 0.0).sum();
            (sum / layer_ms.len() as f64).max(0.05)
        };

        let mut allocs: Vec<TableAllocation> = Vec::with_capacity(specs.len());
        let mut critical_idxs = Vec::new();
        let mut hidden_idxs = Vec::new();

        for (i, s) in specs.iter().enumerate() {
            let slack_ms: f64 = (0..s.layer_idx)
                .map(|l| layer_ms.get(l).copied().unwrap_or(avg_layer_ms).max(0.0))
                .sum();
            let required_io_ms =
                (cfg.nvme_p99_us * cfg.safety_factor + s.reads_per_tok as f64 * cfg.per_read_queue_us)
                    / 1000.0;
            let is_hidden = slack_ms >= required_io_ms && s.layer_idx > 0;
            let class = if is_hidden {
                hidden_idxs.push(i);
                SlackClass::StreamHidden
            } else {
                critical_idxs.push(i);
                SlackClass::HotClockCache
            };
            allocs.push(TableAllocation {
                id: s.id.clone(),
                layer_idx: s.layer_idx,
                total_bytes: s.total_bytes,
                slack_ms,
                required_io_ms,
                class,
                assigned_ram_bytes: 0,
                cache_slots: 0,
                prefetch_trigger_layer: 0,
            });
        }

        let mut remaining = cfg.total_ram_budget_bytes;

        // 1. Reserve compact ring/CLOCK buffers for latency-hidden deep layers first, capped at
        //    at most 15% of total budget whenever deadline-critical layers also exist so critical
        //    early layers always keep >= 85% of `--engram-ram-gb`.
        if !hidden_idxs.is_empty() {
            let hidden_pool_cap = if critical_idxs.is_empty() {
                remaining
            } else {
                let pct15 = (cfg.total_ram_budget_bytes as f64 * 0.15) as u64;
                pct15.min(remaining)
            };
            let per_hidden_target = (hidden_pool_cap / hidden_idxs.len() as u64)
                .min(cfg.hidden_layer_cap_bytes);
            for &idx in &hidden_idxs {
                let want = if critical_idxs.is_empty() {
                    specs[idx].total_bytes.min(cfg.hidden_layer_cap_bytes)
                } else {
                    per_hidden_target
                        .max(cfg.hidden_layer_floor_bytes.min(hidden_pool_cap / hidden_idxs.len() as u64))
                        .min(specs[idx].total_bytes)
                };
                let grant = want.min(remaining);
                allocs[idx].assigned_ram_bytes = grant;
                remaining -= grant;
            }
        }

        // 2. Allocate remaining RAM across deadline-critical layers weighted by urgency
        //    `reads_per_tok / (slack_ms + 0.1)`, pinning any critical table that fits completely.
        if !critical_idxs.is_empty() && remaining > 0 {
            let mut weights: Vec<(usize, f64)> = critical_idxs
                .iter()
                .map(|&idx| {
                    let w = (specs[idx].reads_per_tok.max(1) as f64)
                        / (allocs[idx].slack_ms + 0.1);
                    (idx, w)
                })
                .collect();
            // Iteratively water-fill so tables smaller than their proportional share cap at
            // `total_bytes` (becoming ResidentPin) and pass surplus to larger critical tables.
            let mut unresolved: Vec<(usize, f64)> = weights.drain(..).collect();
            while !unresolved.is_empty() && remaining > 0 {
                let w_sum: f64 = unresolved.iter().map(|(_, w)| *w).sum();
                if w_sum <= 0.0 {
                    break;
                }
                let mut pinned_any = false;
                let mut next_unresolved = Vec::new();
                let mut grants = Vec::with_capacity(unresolved.len());
                for &(idx, w) in &unresolved {
                    let share = ((remaining as f64) * (w / w_sum)) as u64;
                    let need = specs[idx]
                        .total_bytes
                        .saturating_sub(allocs[idx].assigned_ram_bytes);
                    if share >= need {
                        allocs[idx].assigned_ram_bytes += need;
                        allocs[idx].class = SlackClass::ResidentPin;
                        remaining -= need;
                        pinned_any = true;
                    } else {
                        grants.push((idx, share));
                        next_unresolved.push((idx, w));
                    }
                }
                if !pinned_any {
                    for (idx, share) in grants {
                        let g = share.min(remaining);
                        allocs[idx].assigned_ram_bytes += g;
                        remaining -= g;
                    }
                    break;
                }
                unresolved = next_unresolved;
            }
        }

        // 3. If surplus RAM still remains after pinning all critical tables, top up hidden layers
        //    up to their full table sizes in ascending layer order (earliest layers first).
        if remaining > 0 && !hidden_idxs.is_empty() {
            let mut by_layer = hidden_idxs.clone();
            by_layer.sort_by_key(|&i| specs[i].layer_idx);
            for idx in by_layer {
                if remaining == 0 {
                    break;
                }
                let need = specs[idx]
                    .total_bytes
                    .saturating_sub(allocs[idx].assigned_ram_bytes);
                let grant = need.min(remaining);
                allocs[idx].assigned_ram_bytes += grant;
                remaining -= grant;
                if allocs[idx].assigned_ram_bytes >= specs[idx].total_bytes {
                    allocs[idx].class = SlackClass::ResidentPin;
                }
            }
        }

        // 4. Compute exact slot counts & earliest prefetch trigger layer.
        for (i, a) in allocs.iter_mut().enumerate() {
            let rb = specs[i].row_bytes.max(1) as u64;
            a.cache_slots = (a.assigned_ram_bytes / rb) as usize;
            a.prefetch_trigger_layer = 0;
        }

        let assigned_total_bytes: u64 = allocs.iter().map(|a| a.assigned_ram_bytes).sum();
        Self {
            total_ram_budget_bytes: cfg.total_ram_budget_bytes,
            assigned_total_bytes,
            unallocated_ram_bytes: cfg.total_ram_budget_bytes.saturating_sub(assigned_total_bytes),
            tables: allocs,
        }
    }

    /// Look up the allocation assigned to a specific 0-based `layer_idx`.
    pub fn for_layer(&self, layer_idx: usize) -> Option<&TableAllocation> {
        self.tables.iter().find(|t| t.layer_idx == layer_idx)
    }

    /// Format a compact single-line summary for boot logs.
    pub fn summary_line(&self) -> String {
        let parts: Vec<String> = self
            .tables
            .iter()
            .map(|t| {
                format!(
                    "{}(L{}, slack={:.1}ms, {}, {:.0} MiB)",
                    t.id,
                    t.layer_idx,
                    if t.slack_ms.abs() < 1e-9 { 0.0 } else { t.slack_ms },
                    t.class,
                    t.assigned_ram_bytes as f64 / (1024.0 * 1024.0)
                )
            })
            .collect();
        format!(
            "SlackTier budget={:.2} GiB assigned={:.2} GiB: {}",
            self.total_ram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.assigned_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            parts.join(", ")
        )
    }
}

/// Built-in table specification helper for 4-layer external Engram models (`L1, L11, L21, L31`).
pub fn specs_four_layer_engram(per_layer_bytes: u64, row_bytes: usize, reads_per_tok: usize) -> Vec<EngramTableSpec> {
    [1usize, 11, 21, 31]
        .into_iter()
        .map(|l| EngramTableSpec {
            id: format!("L{l}_engram"),
            layer_idx: l,
            total_bytes: per_layer_bytes,
            row_bytes,
            reads_per_tok,
        })
        .collect()
}

/// Built-in table specification helper for 2-layer external Engram models (`L1, L14`).
pub fn specs_two_layer_engram(per_layer_bytes: u64, row_bytes: usize, reads_per_tok: usize) -> Vec<EngramTableSpec> {
    [1usize, 14]
        .into_iter()
        .map(|l| EngramTableSpec {
            id: format!("L{l}_engram"),
            layer_idx: l,
            total_bytes: per_layer_bytes,
            row_bytes,
            reads_per_tok,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slack_tier_prioritizes_l1_over_deep_engram_layers() {
        // 42-layer model @ ~0.35 ms/layer: L1 slack = 0.35ms (< 1.1ms), L11 = 3.85ms, L21 = 7.35ms, L31 = 10.85ms.
        let layer_ms = vec![0.35; 42];
        let specs = specs_four_layer_engram(30u64 << 30, 192, 16);
        let cfg = SlackTierConfig {
            total_ram_budget_bytes: 4u64 << 30,
            ..Default::default()
        };
        let plan = SlackTierPlan::build(&layer_ms, &specs, &cfg);
        assert!(plan.assigned_total_bytes <= cfg.total_ram_budget_bytes);

        let l1 = plan.for_layer(1).unwrap();
        let l11 = plan.for_layer(11).unwrap();
        let l21 = plan.for_layer(21).unwrap();
        let l31 = plan.for_layer(31).unwrap();

        assert_eq!(l1.class, SlackClass::HotClockCache);
        assert_eq!(l11.class, SlackClass::StreamHidden);
        assert_eq!(l21.class, SlackClass::StreamHidden);
        assert_eq!(l31.class, SlackClass::StreamHidden);
        // L1 must receive >= 85% of the 4 GiB budget!
        assert!(
            l1.assigned_ram_bytes >= (cfg.total_ram_budget_bytes as f64 * 0.85) as u64,
            "expected L1 >= 85% budget, got {} / {}",
            l1.assigned_ram_bytes,
            cfg.total_ram_budget_bytes
        );
        // Deep layers stay compact (<= 128 MiB each).
        assert!(l11.assigned_ram_bytes <= (128u64 << 20));
        assert!(l21.assigned_ram_bytes <= (128u64 << 20));
        assert!(l31.assigned_ram_bytes <= (128u64 << 20));
    }

    #[test]
    fn slack_tier_pins_early_table_when_budget_large_and_spills_surplus() {
        let layer_ms = vec![0.4; 42];
        let specs = specs_two_layer_engram(100u64 << 20, 264, 16);
        let cfg = SlackTierConfig {
            total_ram_budget_bytes: 160u64 << 20,
            hidden_layer_floor_bytes: 16u64 << 20,
            hidden_layer_cap_bytes: 32u64 << 20,
            ..Default::default()
        };
        let plan = SlackTierPlan::build(&layer_ms, &specs, &cfg);
        let l1 = plan.for_layer(1).unwrap();
        let l14 = plan.for_layer(14).unwrap();
        assert_eq!(l1.class, SlackClass::ResidentPin);
        assert_eq!(l1.assigned_ram_bytes, 100u64 << 20);
        assert_eq!(l14.assigned_ram_bytes, 60u64 << 20);
        assert_eq!(plan.assigned_total_bytes, 160u64 << 20);
    }

    #[test]
    fn slack_tier_handles_l0_single_table_and_zero_budget() {
        let layer_ms = vec![0.25; 40];
        let spec = vec![EngramTableSpec {
            id: "L0_ple".into(),
            layer_idx: 0,
            total_bytes: 28u64 << 30,
            row_bytes: 96,
            reads_per_tok: 16,
        }];
        let plan_zero = SlackTierPlan::build(
            &layer_ms,
            &spec,
            &SlackTierConfig {
                total_ram_budget_bytes: 0,
                ..Default::default()
            },
        );
        assert_eq!(plan_zero.assigned_total_bytes, 0);
        assert_eq!(plan_zero.tables[0].cache_slots, 0);

        let plan_full = SlackTierPlan::build(
            &layer_ms,
            &spec,
            &SlackTierConfig {
                total_ram_budget_bytes: 32u64 << 30,
                ..Default::default()
            },
        );
        assert_eq!(plan_full.tables[0].class, SlackClass::ResidentPin);
        assert_eq!(plan_full.tables[0].assigned_ram_bytes, 28u64 << 30);
        assert_eq!(plan_full.unallocated_ram_bytes, 4u64 << 30);
    }
}
