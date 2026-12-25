//! `nemochonk::serve::metrics` — Prometheus `/metrics` counters for NemoChonk (`Nano-95B` & `Flash-422B`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static START: OnceLock<Instant> = OnceLock::new();
pub static SERVING: AtomicU64 = AtomicU64::new(0);
pub static WORLD: AtomicU64 = AtomicU64::new(1);
pub static PREFIX_ON: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);
pub static REQUESTS: AtomicU64 = AtomicU64::new(0);
pub static TOKENS_OUT: AtomicU64 = AtomicU64::new(0);
pub static SPEC_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static SPEC_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static SPEC_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static GRAPH_REPLAYS: AtomicU64 = AtomicU64::new(0);

pub fn mark_start() {
    let _ = START.set(Instant::now());
}

pub fn set(c: &AtomicU64, v: u64) {
    c.store(v, Ordering::Relaxed);
}

pub fn add(c: &AtomicU64, v: u64) {
    c.fetch_add(v, Ordering::Relaxed);
}

fn row(o: &mut String, name: &str, help: &str, kind: &str, v: u64) {
    o.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n"));
}

pub fn render() -> String {
    let up = START.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
    let sp_r = SPEC_ROUNDS.load(Ordering::Relaxed);
    let sp_d = SPEC_DRAFTED.load(Ordering::Relaxed);
    let sp_a = SPEC_ACCEPTED.load(Ordering::Relaxed);
    let cs_r = COPYSPAN_ROUNDS.load(Ordering::Relaxed);
    let cs_d = COPYSPAN_DRAFTED.load(Ordering::Relaxed);
    let cs_a = COPYSPAN_ACCEPTED.load(Ordering::Relaxed);
    let tot_d = sp_d + cs_d;
    let tot_a = sp_a + cs_a;
    let accept_rate = if tot_d > 0 { tot_a as f64 / tot_d as f64 } else { 0.0 };

    let mut o = String::with_capacity(2048);
    row(&mut o, "velogb10_nemochonk_serving", "1 when serving NemoChonk.", "gauge", SERVING.load(Ordering::Relaxed));
    o.push_str(&format!(
        "# HELP velogb10_nemochonk_uptime_seconds Uptime seconds.\n# TYPE velogb10_nemochonk_uptime_seconds gauge\nvelogb10_nemochonk_uptime_seconds {up:.1}\n"
    ));
    row(&mut o, "velogb10_nemochonk_world", "Active Velo-Fabric TP world size.", "gauge", WORLD.load(Ordering::Relaxed));
    row(&mut o, "velogb10_nemochonk_prefix_on", "1 when prefix caching is active.", "gauge", PREFIX_ON.load(Ordering::Relaxed));
    row(&mut o, "velogb10_nemochonk_prefix_hits_total", "Total NemoChonk prefix cache hits.", "counter", PREFIX_HITS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_nemochonk_requests_total", "Total NemoChonk HTTP requests.", "counter", REQUESTS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_nemochonk_tokens_out_total", "Total generated tokens on NemoChonk.", "counter", TOKENS_OUT.load(Ordering::Relaxed));
    row(&mut o, "velogb10_nemochonk_spec_rounds_total", "Total MTP depth-3 rounds.", "counter", sp_r);
    row(&mut o, "velogb10_nemochonk_spec_drafted_total", "Total MTP depth-3 drafted tokens.", "counter", sp_d);
    row(&mut o, "velogb10_nemochonk_spec_accepted_total", "Total MTP depth-3 accepted tokens.", "counter", sp_a);
    row(&mut o, "velogb10_nemochonk_copyspan_rounds_total", "Total Copy-Span rounds.", "counter", cs_r);
    row(&mut o, "velogb10_nemochonk_copyspan_drafted_total", "Total Copy-Span drafted tokens.", "counter", cs_d);
    row(&mut o, "velogb10_nemochonk_copyspan_accepted_total", "Total Copy-Span accepted tokens.", "counter", cs_a);
    row(&mut o, "velogb10_nemochonk_graph_replays_total", "Total CUDA Graph replays.", "counter", GRAPH_REPLAYS.load(Ordering::Relaxed));
    o.push_str(&format!(
        "# HELP velogb10_nemochonk_spec_accept_rate Cumulative speculation acceptance rate.\n# TYPE velogb10_nemochonk_spec_accept_rate gauge\nvelogb10_nemochonk_spec_accept_rate {accept_rate:.4}\n"
    ));
    crate::copy_prefill::metrics_append(&mut o);
    o
}

pub fn render_all(alive: bool) -> String {
    let mut o = crate::metrics::render(alive);
    o.push_str(&render());
    o
}
