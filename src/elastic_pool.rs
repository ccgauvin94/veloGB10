//! Wave 5 (`C4`) — Elastic Sub-Cluster Pool (`DP2 x TP4` / `DP2 x TP3` / `DP4 x TP2` / `DP8 x TP1`)
//! + Prefix-Aware Zero-Buffering Streaming HTTP/SSE Router (`--exec-mode elastic-pool`).
//!
//! Two ways to run:
//! 1. **Single-command auto-orchestrated cluster (zero SSH, reuses existing `--node` supervisors):**
//!    `gb10_inference --server --model-dir <M> --exec-mode elastic-pool --pool-tp 4 --nodes .12,.13,.14,.15,.16,.17,.18 --port 8000 ...`
//!    - Splits 8 boxes into `DP = 2` independent `TP = 4` replicas:
//!      - Replica 0: local `.11` + `.12,.13,.14` listening on `127.0.0.1:8001`
//!      - Replica 1: sub-head `.15` (synced via content-addressed RoCEv2 bulk RDMA blob cache through its
//!        normal `--node` supervisor!) + `.16,.17,.18` listening on `192.0.2.15:8001`
//!    - Tears down ALL replicas cleanly when the pool head exits or receives SIGINT/SIGTERM.
//! 2. **Attach to explicit backend URLs:**
//!    `gb10_inference --server --exec-mode elastic-pool --pool-backends http://127.0.0.1:8001,http://192.0.2.15:8001 --port 8000`
//!
//! Routing policy:
//! - Extracts canonical prefix hash (`FNV-1a` over system + multi-turn prefix messages or prompt prefix)
//! - Routes to home replica `hash % DP` when `inflight[home] <= min_inflight + affinity_slack`
//!   (maximizing KV prefix-cache reuse on multi-turn chats & shared-prefix agents)
//! - Otherwise spills cleanly to the least-loaded healthy replica (maximizing aggregate throughput at c4-c32).

use anyhow::{anyhow, bail, ensure, Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderValue, Method, Request, StatusCode};
use axum::response::Response;
use axum::routing::{any, get};
use axum::Router;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub const SUBHEAD_PREFIX: &str = "elastic-subhead:";

/// Spec shipped inside `TpConfig.exl3_mode` to a remote `--node` that becomes a sub-cluster head.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubHeadSpec {
    pub replica_idx: usize,
    pub port: u16,
    pub tp: usize,
    pub peers: Vec<String>,
    pub forwarded_args: Vec<String>,
}

/// Strip pool-orchestrator / topology flags when forwarding model/serving args to a child replica server.
pub fn strip_pool_flags(args: &[String]) -> Vec<String> {
    const VALUE_FLAGS: &[&str] = &[
        "--exec-mode",
        "--pool-tp",
        "--pool-backends",
        "--pool-affinity-slack",
        "--tp",
        "--nodes",
        "--port",
        "--host",
        "--model-dir",
        "--draft-dir",
        "--ergo-draft",
        "--minicpm5-draft",
    ];
    let mut out = Vec::with_capacity(args.len());
    let mut i = 1; // skip argv[0]
    while i < args.len() {
        let a = &args[i];
        if a == "--server" || a == "server" {
            i += 1;
            continue;
        }
        if let Some(vf) = VALUE_FLAGS.iter().find(|&&f| a == f || a.starts_with(&format!("{f}="))) {
            if a == *vf {
                // Skip optional value token (for `--tp`, value may be omitted if next token starts with `--`).
                if i + 1 < args.len() && (*vf != "--tp" || !args[i + 1].starts_with("--")) {
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

/// Node-side handler for `tpc.exl3_mode.starts_with("elastic-subhead:")`:
/// spawns a local `--server` child on `model_dir` (and `draft_dir` if shipped) with `spec.tp` & `spec.peers`,
/// then holds it alive until the pool head closes the retained control TCP stream (or the child exits).
pub fn run_subhead_node(
    tpc: &crate::tp::TpConfig,
    model_dir: &Path,
    draft_dir: Option<&Path>,
    mut stream: StdTcpStream,
) -> Result<()> {
    let Some(json) = tpc.exl3_mode.strip_prefix(SUBHEAD_PREFIX) else {
        bail!("elastic-subhead: unexpected mode '{}'", tpc.exl3_mode);
    };
    let spec: SubHeadSpec = serde_json::from_str(json).context("parse elastic-subhead spec")?;
    let exe = std::env::current_exe().context("current_exe")?;
    let mut cmd = Command::new(&exe);
    cmd.arg("--server")
        .arg("--model-dir")
        .arg(model_dir)
        .arg("--host")
        .arg("0.0.0.0")
        .arg("--port")
        .arg(spec.port.to_string());
    if let Some(dd) = draft_dir {
        cmd.arg("--draft-dir").arg(dd);
    }
    if spec.tp >= 2 {
        cmd.arg("--tp").arg(spec.tp.to_string());
        if !spec.peers.is_empty() {
            cmd.arg("--nodes").arg(spec.peers.join(","));
        }
    }
    for a in &spec.forwarded_args {
        cmd.arg(a);
    }
    let log_path = format!("/tmp/elastic_subhead_r{}.log", spec.replica_idx);
    if let Ok(lf) = std::fs::File::create(&log_path) {
        if let Ok(lf2) = lf.try_clone() {
            cmd.stdout(Stdio::from(lf)).stderr(Stdio::from(lf2));
        }
    }
    crate::boot_report::notice(&format!(
        "elastic-pool subhead replica {}: launching TP={} on port {} (peers={:?}, log={})",
        spec.replica_idx, spec.tp, spec.port, spec.peers, log_path
    ));
    let mut child = cmd.spawn().context("spawn elastic subhead child")?;

    // Monitor retained control stream from pool head: EOF/error => kill subhead child and re-arm --node!
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let mut buf = [0u8; 64];
    loop {
        if let Some(status) = child.try_wait()? {
            crate::boot_report::notice(&format!(
                "elastic-pool subhead replica {} child exited ({status})",
                spec.replica_idx
            ));
            return Ok(());
        }
        match stream.read(&mut buf) {
            Ok(0) => {
                crate::boot_report::notice(&format!(
                    "elastic-pool subhead replica {}: head disconnected — stopping child",
                    spec.replica_idx
                ));
                let _ = child.kill();
                let _ = child.wait();
                return Ok(());
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(());
            }
        }
    }
}

/// FNV-1a 64-bit hash helper for prefix affinity.
#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Prefix routing hints extracted from an OpenAI JSON request body for Premix cache-aware DP routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixRouteInfo {
    /// Stable anchor hash (`tools` + leading `system`/`developer` messages, else `messages[0]`).
    pub anchor_hash: u64,
    /// Deeper conversation-level hash (`anchor` + first user turn when `messages` has both system & user),
    /// allowing concurrent users sharing one system prompt to keep distinct multi-turn KV locality.
    pub conv_hash: Option<u64>,
    /// Conservative estimated prompt token count (`chars / 4`, clamped `>= 1`) for `saved_prefill_ms`.
    pub est_prompt_tokens: usize,
}

/// Extract deterministic prefix hashes + estimated prompt length from an OpenAI JSON body.
pub fn extract_prefix_info(body: &[u8]) -> Option<PrefixRouteInfo> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fed = 0usize;
    let mut total_chars = 0usize;
    if let Some(msgs) = v.get("messages").and_then(Value::as_array) {
        if msgs.is_empty() {
            return None;
        }
        // 1. Canonicalized `tools` catalog (if present and non-empty).
        if let Some(tools) = v.get("tools").and_then(Value::as_array).filter(|a| !a.is_empty()) {
            let canon = crate::prefix_audit::canonicalize_tools(tools);
            if let Ok(ser) = serde_json::to_string(&canon) {
                total_chars = total_chars.saturating_add(ser.len());
                let take = ser.len().min(8192);
                h = fnv1a_update(h, b"tools:");
                h = fnv1a_update(h, &ser.as_bytes()[..take]);
                h = fnv1a_update(h, b"\n");
                fed += take;
            }
        }
        for m in msgs {
            if let Some(c) = m.get("content") {
                total_chars = total_chars.saturating_add(crate::prefix_audit::normalize_content_for_hash(c).len());
            }
        }
        // 2. Stable anchor messages: all leading system/developer messages, else messages[0].
        let sys_n = msgs
            .iter()
            .take_while(|m| {
                m.get("role")
                    .and_then(Value::as_str)
                    .is_some_and(|r| r.eq_ignore_ascii_case("system") || r.eq_ignore_ascii_case("developer"))
            })
            .count();
        let (anchor, msg_cap) = if sys_n > 0 {
            (&msgs[..sys_n], 4096usize)
        } else {
            (&msgs[..1], 2048usize)
        };
        let mut msg_fed = 0usize;
        for m in anchor {
            if let Some(role) = m.get("role").and_then(Value::as_str) {
                h = fnv1a_update(h, role.to_ascii_lowercase().as_bytes());
                h = fnv1a_update(h, b":");
            }
            if let Some(c) = m.get("content") {
                let norm = crate::prefix_audit::normalize_content_for_hash(c);
                if !norm.is_empty() {
                    let take = norm.len().min(msg_cap.saturating_sub(msg_fed));
                    h = fnv1a_update(h, &norm.as_bytes()[..take]);
                    msg_fed += take;
                    fed += take;
                }
            }
            h = fnv1a_update(h, b"\n");
            if msg_fed >= msg_cap {
                break;
            }
        }
        if fed == 0 {
            return None;
        }
        // 3. Deeper conversation hash when leading system messages are followed by a first user turn.
        let conv_hash = if sys_n > 0 && sys_n < msgs.len() {
            let mut ch = h;
            let mut cfed = 0usize;
            if let Some(c) = msgs[sys_n].get("content") {
                let norm = crate::prefix_audit::normalize_content_for_hash(c);
                if !norm.is_empty() {
                    let take = norm.len().min(2048);
                    ch = fnv1a_update(ch, b"u0:");
                    ch = fnv1a_update(ch, &norm.as_bytes()[..take]);
                    cfed = take;
                }
            }
            (cfed > 0).then_some(ch)
        } else {
            None
        };
        let est_prompt_tokens = (total_chars / 4).max(1);
        return Some(PrefixRouteInfo {
            anchor_hash: h,
            conv_hash,
            est_prompt_tokens,
        });
    }
    if let Some(p) = v.get("prompt").and_then(Value::as_str) {
        if p.is_empty() {
            return None;
        }
        let take = p.len().min(2048);
        h = fnv1a_update(h, &p.as_bytes()[..take]);
        return Some(PrefixRouteInfo {
            anchor_hash: h,
            conv_hash: None,
            est_prompt_tokens: (p.len() / 4).max(1),
        });
    }
    None
}

/// Extract a deterministic 64-bit prefix hash from an OpenAI `/v1/chat/completions` or `/v1/completions` JSON body.
pub fn extract_prefix_hash(body: &[u8]) -> Option<u64> {
    extract_prefix_info(body).map(|info| info.anchor_hash)
}

/// Bounded per-replica warm-prefix shadow directory for Premix cache-aware DP routing
/// (`saved_prefill_ms - backlog_ms`). Zero extra RPCs; updated atomically on route & completion.
const REPLICA_CACHE_DIR_CAP: usize = 2048;
/// Default conservative GB10 prefill speed estimate (`2.0 tok/ms` = `2,000 tok/s`) used to convert
/// saved prefix tokens into estimated TTFT milliseconds saved.
const DEFAULT_PREFILL_TOK_PER_MS: f64 = 2.0;
/// Default marginal queuing penalty (`150 ms`) per excess in-flight request beyond `affinity_slack`.
const DEFAULT_BACKLOG_MS_PER_INFLIGHT: f64 = 150.0;

#[derive(Default)]
struct ReplicaPrefixDir {
    tick: u64,
    /// `prefix_hash -> (last_tick, max_cached_est_tokens)`
    entries: HashMap<u64, (u64, usize)>,
}

impl ReplicaPrefixDir {
    fn lookup(&self, hash: u64) -> usize {
        self.entries.get(&hash).map_or(0, |&(_, toks)| toks)
    }

    fn record(&mut self, hash: u64, est_tokens: usize) {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some(v) = self.entries.get_mut(&hash) {
            v.0 = t;
            v.1 = v.1.max(est_tokens);
            return;
        }
        if self.entries.len() >= REPLICA_CACHE_DIR_CAP {
            if let Some((&old_k, _)) = self.entries.iter().min_by_key(|(_, &(ts, _))| ts) {
                self.entries.remove(&old_k);
            }
        }
        self.entries.insert(hash, (t, est_tokens));
    }
}

/// One replica backend in the elastic pool.
pub struct Replica {
    pub id: usize,
    pub host_port: String,
    pub label: String,
    pub inflight: AtomicUsize,
    pub requests: AtomicU64,
    pub errors: AtomicU64,
    pub healthy: AtomicBool,
    prefix_dir: Mutex<ReplicaPrefixDir>,
}

pub struct PoolState {
    pub replicas: Vec<Replica>,
    pub affinity_slack: usize,
    pub rr_cursor: AtomicUsize,
    pub req_total: AtomicU64,
    pub affinity_hits: AtomicU64,
    pub affinity_spills: AtomicU64,
    pub cache_aware_hits: AtomicU64,
    pub cache_saved_tokens_est: AtomicU64,
    pub mode_desc: String,
}

impl PoolState {
    pub fn new(urls: Vec<String>, affinity_slack: usize, mode_desc: String) -> Result<Self> {
        ensure!(!urls.is_empty(), "elastic-pool requires at least 1 backend replica");
        let mut replicas = Vec::with_capacity(urls.len());
        for (id, raw) in urls.into_iter().enumerate() {
            let hp = parse_host_port(&raw)?;
            replicas.push(Replica {
                id,
                host_port: hp.clone(),
                label: raw,
                inflight: AtomicUsize::new(0),
                requests: AtomicU64::new(0),
                errors: AtomicU64::new(0),
                healthy: AtomicBool::new(true),
                prefix_dir: Mutex::new(ReplicaPrefixDir::default()),
            });
        }
        Ok(Self {
            replicas,
            affinity_slack,
            rr_cursor: AtomicUsize::new(0),
            req_total: AtomicU64::new(0),
            affinity_hits: AtomicU64::new(0),
            affinity_spills: AtomicU64::new(0),
            cache_aware_hits: AtomicU64::new(0),
            cache_saved_tokens_est: AtomicU64::new(0),
            mode_desc,
        })
    }

    /// Record that `replica_idx` now holds warm KV for `info` (called on dispatch, including spills!).
    fn record_replica_warm(&self, replica_idx: usize, info: PrefixRouteInfo) {
        if let Ok(mut dir) = self.replicas[replica_idx].prefix_dir.lock() {
            dir.record(info.anchor_hash, info.est_prompt_tokens);
            if let Some(ch) = info.conv_hash {
                dir.record(ch, info.est_prompt_tokens);
            }
        }
    }

    /// Premix cache-aware DP router: chooses the healthy replica maximizing
    /// `saved_prefill_ms(r) - backlog_ms(r)` across all warm replicas (including prior spills),
    /// while bounding max imbalance so a single hot prefix cannot starve a replica.
    pub fn acquire_cache_aware(&self, info: Option<PrefixRouteInfo>) -> Option<(usize, bool)> {
        let Some(info) = info else {
            return self.acquire(None);
        };
        let n = self.replicas.len();
        let mut min_load = usize::MAX;
        for r in &self.replicas {
            if r.healthy.load(Ordering::Relaxed) {
                min_load = min_load.min(r.inflight.load(Ordering::Relaxed));
            }
        }
        let use_all = min_load == usize::MAX;
        if use_all {
            for r in &self.replicas {
                min_load = min_load.min(r.inflight.load(Ordering::Relaxed));
            }
        }

        let home = (info.anchor_hash as usize) % n;
        let max_excess = self.affinity_slack.saturating_add(4).max(8);
        let rr_start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;

        // First scan warm-cache hits across all healthy replicas.
        let mut any_warm = false;
        let mut warm_toks = vec![0usize; n];
        for (idx, r) in self.replicas.iter().enumerate() {
            if !use_all && !r.healthy.load(Ordering::Relaxed) {
                continue;
            }
            if let Ok(dir) = r.prefix_dir.lock() {
                let c_hit = info.conv_hash.map_or(0, |ch| dir.lookup(ch));
                let a_hit = dir.lookup(info.anchor_hash);
                let hit = c_hit.max(a_hit).min(info.est_prompt_tokens);
                if hit > 0 {
                    warm_toks[idx] = hit;
                    any_warm = true;
                }
            }
        }

        let chosen = if !any_warm {
            // Cold prefix: preserve stateless home-replica affinity when within `affinity_slack`,
            // else spill to least-loaded healthy replica.
            let home_ok = use_all || self.replicas[home].healthy.load(Ordering::Relaxed);
            let home_load = self.replicas[home].inflight.load(Ordering::Relaxed);
            if home_ok && home_load <= min_load.saturating_add(self.affinity_slack) {
                self.affinity_hits.fetch_add(1, Ordering::Relaxed);
                (home, true)
            } else {
                self.affinity_spills.fetch_add(1, Ordering::Relaxed);
                let mut best = home;
                let mut best_load = usize::MAX;
                for k in 0..n {
                    let idx = (rr_start + k) % n;
                    if !use_all && !self.replicas[idx].healthy.load(Ordering::Relaxed) {
                        continue;
                    }
                    let ld = self.replicas[idx].inflight.load(Ordering::Relaxed);
                    if ld < best_load {
                        best_load = ld;
                        best = idx;
                    }
                }
                (best, false)
            }
        } else {
            // Warm prefix exists on >= 1 replica: score `saved_prefill_ms - backlog_ms`.
            let mut best_idx = home;
            let mut best_score = f64::NEG_INFINITY;
            let mut best_load = usize::MAX;
            let mut best_saved = 0usize;
            for k in 0..n {
                let idx = (rr_start + k) % n;
                if !use_all && !self.replicas[idx].healthy.load(Ordering::Relaxed) {
                    continue;
                }
                let ld = self.replicas[idx].inflight.load(Ordering::Relaxed);
                let excess = ld.saturating_sub(min_load);
                if excess > max_excess {
                    continue;
                }
                let saved = warm_toks[idx];
                let saved_ms = (saved as f64) / DEFAULT_PREFILL_TOK_PER_MS;
                let backlog_ms = if excess <= self.affinity_slack {
                    (excess as f64) * 25.0
                } else {
                    (self.affinity_slack as f64) * 25.0
                        + ((excess - self.affinity_slack) as f64) * DEFAULT_BACKLOG_MS_PER_INFLIGHT
                };
                let score = saved_ms - backlog_ms;
                let better = score > best_score + 1e-6
                    || ((score - best_score).abs() <= 1e-6
                        && (ld < best_load || (ld == best_load && idx == home)));
                if better {
                    best_score = score;
                    best_idx = idx;
                    best_load = ld;
                    best_saved = saved;
                }
            }
            if best_saved > 0 {
                self.affinity_hits.fetch_add(1, Ordering::Relaxed);
                self.cache_aware_hits.fetch_add(1, Ordering::Relaxed);
                self.cache_saved_tokens_est.fetch_add(best_saved as u64, Ordering::Relaxed);
                (best_idx, true)
            } else {
                self.affinity_spills.fetch_add(1, Ordering::Relaxed);
                (best_idx, false)
            }
        };

        self.replicas[chosen.0].inflight.fetch_add(1, Ordering::Relaxed);
        self.replicas[chosen.0].requests.fetch_add(1, Ordering::Relaxed);
        self.req_total.fetch_add(1, Ordering::Relaxed);
        self.record_replica_warm(chosen.0, info);
        Some(chosen)
    }

    /// Select replica index `(idx, was_affinity_hit)` and atomically increment its `inflight` counter.
    pub fn acquire(&self, prefix_hash: Option<u64>) -> Option<(usize, bool)> {
        let n = self.replicas.len();
        let mut min_load = usize::MAX;
        for r in &self.replicas {
            if r.healthy.load(Ordering::Relaxed) {
                min_load = min_load.min(r.inflight.load(Ordering::Relaxed));
            }
        }
        // Fallback: if health checks haven't cleared a transient blip, consider all replicas.
        let use_all = min_load == usize::MAX;
        if use_all {
            for r in &self.replicas {
                min_load = min_load.min(r.inflight.load(Ordering::Relaxed));
            }
        }
        let chosen = if let Some(h) = prefix_hash {
            let home = (h as usize) % n;
            let home_ok = use_all || self.replicas[home].healthy.load(Ordering::Relaxed);
            let home_load = self.replicas[home].inflight.load(Ordering::Relaxed);
            if home_ok && home_load <= min_load.saturating_add(self.affinity_slack) {
                self.affinity_hits.fetch_add(1, Ordering::Relaxed);
                (home, true)
            } else {
                self.affinity_spills.fetch_add(1, Ordering::Relaxed);
                let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
                let mut best = home;
                let mut best_load = usize::MAX;
                for k in 0..n {
                    let idx = (start + k) % n;
                    if !use_all && !self.replicas[idx].healthy.load(Ordering::Relaxed) {
                        continue;
                    }
                    let ld = self.replicas[idx].inflight.load(Ordering::Relaxed);
                    if ld < best_load {
                        best_load = ld;
                        best = idx;
                    }
                }
                (best, false)
            }
        } else {
            let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
            let mut best = 0usize;
            let mut best_load = usize::MAX;
            for k in 0..n {
                let idx = (start + k) % n;
                if !use_all && !self.replicas[idx].healthy.load(Ordering::Relaxed) {
                    continue;
                }
                let ld = self.replicas[idx].inflight.load(Ordering::Relaxed);
                if ld < best_load {
                    best_load = ld;
                    best = idx;
                }
            }
            (best, false)
        };
        self.replicas[chosen.0].inflight.fetch_add(1, Ordering::Relaxed);
        self.replicas[chosen.0].requests.fetch_add(1, Ordering::Relaxed);
        self.req_total.fetch_add(1, Ordering::Relaxed);
        Some(chosen)
    }
}

struct InflightGuard {
    pool: Arc<PoolState>,
    idx: usize,
}
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.pool.replicas[self.idx].inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

fn parse_host_port(url: &str) -> Result<String> {
    let s = url.trim().trim_end_matches('/');
    let rest = s
        .strip_prefix("http://")
        .or_else(|| s.strip_prefix("https://"))
        .unwrap_or(s);
    let hp = rest.split('/').next().unwrap_or("");
    ensure!(hp.contains(':'), "backend '{url}' must include host:port (e.g. http://127.0.0.1:8001)");
    Ok(hp.to_string())
}

/// Probe `GET /health` on `host_port`; returns true on HTTP 200.
async fn probe_health_once(host_port: &str) -> bool {
    let Ok(Ok(mut stream)) = tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(host_port)).await else {
        return false;
    };
    let req = format!("GET /health HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).await.is_err() {
        return false;
    }
    let mut head = [0u8; 64];
    let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut head)).await else {
        return false;
    };
    let line = std::str::from_utf8(&head[..n]).unwrap_or("");
    line.contains(" 200 ")
}

/// Zero-buffering HTTP/1.1 streaming reverse proxy (supports both chunked SSE and Content-Length JSON).
async fn forward_http(
    pool: Arc<PoolState>,
    idx: usize,
    method: Method,
    path_and_query: String,
    content_type: Option<String>,
    body: Bytes,
) -> Response {
    let guard = InflightGuard { pool: pool.clone(), idx };
    let host_port = pool.replicas[idx].host_port.clone();
    let mut stream = match TcpStream::connect(&host_port).await {
        Ok(s) => s,
        Err(e) => {
            pool.replicas[idx].errors.fetch_add(1, Ordering::Relaxed);
            pool.replicas[idx].healthy.store(false, Ordering::Relaxed);
            return error_json(StatusCode::BAD_GATEWAY, &format!("replica {} ({host_port}) connect failed: {e}", idx));
        }
    };
    let _ = stream.set_nodelay(true);
    let mut req_hdr = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        method.as_str(),
        path_and_query,
        host_port,
        body.len()
    );
    if let Some(ct) = content_type {
        req_hdr.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    req_hdr.push_str("\r\n");
    if let Err(e) = stream.write_all(req_hdr.as_bytes()).await {
        pool.replicas[idx].errors.fetch_add(1, Ordering::Relaxed);
        return error_json(StatusCode::BAD_GATEWAY, &format!("replica {idx} header write failed: {e}"));
    }
    if !body.is_empty() {
        if let Err(e) = stream.write_all(&body).await {
            pool.replicas[idx].errors.fetch_add(1, Ordering::Relaxed);
            return error_json(StatusCode::BAD_GATEWAY, &format!("replica {idx} body write failed: {e}"));
        }
    }

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if let Err(e) = reader.read_line(&mut status_line).await {
        pool.replicas[idx].errors.fetch_add(1, Ordering::Relaxed);
        return error_json(StatusCode::BAD_GATEWAY, &format!("replica {idx} status read failed: {e}"));
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .and_then(|c| StatusCode::from_u16(c).ok())
        .unwrap_or(StatusCode::BAD_GATEWAY);

    let mut resp_ct: Option<String> = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line).await {
            Ok(0) => break,
            Ok(_) => {
                let tr = line.trim_end_matches(&['\r', '\n'][..]);
                if tr.is_empty() {
                    break;
                }
                if let Some((k, v)) = tr.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    let vv = v.trim();
                    if kl == "content-type" {
                        resp_ct = Some(vv.to_string());
                    } else if kl == "transfer-encoding" && vv.to_ascii_lowercase().contains("chunked") {
                        is_chunked = true;
                    }
                }
            }
            Err(e) => {
                pool.replicas[idx].errors.fetch_add(1, Ordering::Relaxed);
                return error_json(StatusCode::BAD_GATEWAY, &format!("replica {idx} response header error: {e}"));
            }
        }
    }

    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let _keep_inflight = guard;
        if is_chunked {
            loop {
                let mut sz_line = String::new();
                match reader.read_line(&mut sz_line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                let hex = sz_line.trim().split(';').next().unwrap_or("");
                let Ok(chunk_len) = usize::from_str_radix(hex, 16) else { break };
                if chunk_len == 0 {
                    break;
                }
                let mut left = chunk_len;
                while left > 0 {
                    let want = left.min(16384);
                    let mut buf = vec![0u8; want];
                    if reader.read_exact(&mut buf).await.is_err() {
                        return;
                    }
                    if tx.send(Ok(Bytes::from(buf))).await.is_err() {
                        return;
                    }
                    left -= want;
                }
                let mut crlf = [0u8; 2];
                if reader.read_exact(&mut crlf).await.is_err() {
                    break;
                }
            }
        } else {
            let mut buf = [0u8; 16384];
            loop {
                match reader.read(&mut buf).await {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(Ok(Bytes::copy_from_slice(&buf[..n]))).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                }
            }
        }
    });

    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *resp.status_mut() = status_code;
    if let Some(ct) = resp_ct {
        if let Ok(hv) = HeaderValue::from_str(&ct) {
            resp.headers_mut().insert(header::CONTENT_TYPE, hv);
        }
    }
    resp.headers_mut().insert("x-velogb10-replica", HeaderValue::from(idx));
    resp
}

fn error_json(status: StatusCode, msg: &str) -> Response {
    let mut r = Response::new(Body::from(
        serde_json::json!({"error": {"message": msg, "type": "server_error"}}).to_string(),
    ));
    *r.status_mut() = status;
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

async fn pool_health(State(pool): State<Arc<PoolState>>) -> Response {
    let mut up = 0usize;
    let mut reps = Vec::with_capacity(pool.replicas.len());
    for r in &pool.replicas {
        let h = r.healthy.load(Ordering::Relaxed);
        if h {
            up += 1;
        }
        reps.push(serde_json::json!({
            "id": r.id,
            "addr": r.host_port,
            "healthy": h,
            "inflight": r.inflight.load(Ordering::Relaxed),
            "requests": r.requests.load(Ordering::Relaxed),
        }));
    }
    let st = if up > 0 { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let mut resp = Response::new(Body::from(
        serde_json::json!({
            "status": if up > 0 { "ok" } else { "degraded" },
            "mode": pool.mode_desc,
            "replicas_healthy": up,
            "replicas_total": pool.replicas.len(),
            "replicas": reps,
        })
        .to_string(),
    ));
    *resp.status_mut() = st;
    resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    resp
}

async fn pool_metrics(State(pool): State<Arc<PoolState>>) -> Response {
    let mut s = String::new();
    s.push_str(&format!("velogb10_pool_replicas {}\n", pool.replicas.len()));
    s.push_str(&format!("velogb10_pool_requests_total {}\n", pool.req_total.load(Ordering::Relaxed)));
    s.push_str(&format!("velogb10_pool_affinity_hits_total {}\n", pool.affinity_hits.load(Ordering::Relaxed)));
    s.push_str(&format!("velogb10_pool_affinity_spills_total {}\n", pool.affinity_spills.load(Ordering::Relaxed)));
    s.push_str(&format!("velogb10_pool_cache_aware_hits_total {}\n", pool.cache_aware_hits.load(Ordering::Relaxed)));
    s.push_str(&format!("velogb10_pool_cache_saved_tokens_est_total {}\n", pool.cache_saved_tokens_est.load(Ordering::Relaxed)));
    for r in &pool.replicas {
        s.push_str(&format!(
            "velogb10_pool_replica_inflight{{replica=\"{}\",addr=\"{}\"}} {}\n",
            r.id, r.host_port, r.inflight.load(Ordering::Relaxed)
        ));
        s.push_str(&format!(
            "velogb10_pool_replica_requests_total{{replica=\"{}\",addr=\"{}\"}} {}\n",
            r.id, r.host_port, r.requests.load(Ordering::Relaxed)
        ));
        s.push_str(&format!(
            "velogb10_pool_replica_healthy{{replica=\"{}\",addr=\"{}\"}} {}\n",
            r.id, r.host_port, usize::from(r.healthy.load(Ordering::Relaxed))
        ));
    }
    let mut resp = Response::new(Body::from(s));
    resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; version=0.0.4"));
    resp
}

async fn proxy_handler(State(pool): State<Arc<PoolState>>, req: Request<Body>) -> Response {
    let method = req.method().clone();
    let path_q = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let ct = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = match axum::body::to_bytes(req.into_body(), 128 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => return error_json(StatusCode::BAD_REQUEST, &format!("body read error: {e}")),
    };
    let pfx_info = if method == Method::POST
        && (path_q.starts_with("/v1/chat/completions") || path_q.starts_with("/v1/completions"))
    {
        extract_prefix_info(&body)
    } else {
        None
    };
    let idx = if path_q.starts_with("/v1/models") {
        0
    } else {
        match pool.acquire_cache_aware(pfx_info) {
            Some((i, _)) => i,
            None => return error_json(StatusCode::SERVICE_UNAVAILABLE, "no replicas available"),
        }
    };
    if path_q.starts_with("/v1/models") {
        // Still count inflight cleanly via forward_http (it expects acquire was called; increment here).
        pool.replicas[idx].inflight.fetch_add(1, Ordering::Relaxed);
        pool.replicas[idx].requests.fetch_add(1, Ordering::Relaxed);
    }
    forward_http(pool, idx, method, path_q, ct, body).await
}

pub fn build_router(pool: Arc<PoolState>) -> Router {
    Router::new()
        .route("/health", get(pool_health))
        .route("/metrics", get(pool_metrics))
        .fallback(any(proxy_handler))
        .layer(
            tower_http::cors::CorsLayer::new()
                .allow_origin(tower_http::cors::Any)
                .allow_methods(tower_http::cors::Any)
                .allow_headers(tower_http::cors::Any),
        )
        .layer(axum::extract::DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(pool)
}

/// Cleanup guard that kills local replica 0 child & drops retained subhead TCP streams on exit!
struct PoolGuard {
    local_child: Option<Child>,
    subhead_streams: Vec<StdTcpStream>,
}
impl Drop for PoolGuard {
    fn drop(&mut self) {
        self.subhead_streams.clear();
        if let Some(mut c) = self.local_child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn parse_nodes(args: &[String]) -> Result<Vec<SocketAddr>> {
    let Some(s) = crate::arg_value(args, "--nodes") else {
        bail!("--exec-mode elastic-pool without --pool-backends requires --nodes <ip1[:29500],ip2,...>");
    };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let sa: SocketAddr = if p.contains(':') {
            p.parse().with_context(|| format!("bad --nodes entry '{p}'"))?
        } else {
            SocketAddr::new(p.parse().with_context(|| format!("bad --nodes IP '{p}'"))?, 29500)
        };
        v.push(sa);
    }
    Ok(v)
}

/// Top-level entry for `--server --exec-mode elastic-pool`.
pub fn run_head_pool(args: &[String]) -> Result<()> {
    let t_boot = Instant::now();
    let port: u16 = crate::arg_value(args, "--port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8000);
    let affinity_slack: usize = crate::opt_or_arg(args, "--pool-affinity-slack")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let explicit_backends = crate::opt_or_arg(args, "--pool-backends")
        .filter(|s| !s.is_empty() && s != "unset");

    let mut guard = PoolGuard {
        local_child: None,
        subhead_streams: Vec::new(),
    };
    let (backend_urls, mode_desc) = if let Some(raw) = explicit_backends {
        let urls: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let desc = format!("DP{} (external)", urls.len());
        (urls, desc)
    } else {
        let model_dir = crate::arg_value(args, "--model-dir")
            .context("--exec-mode elastic-pool requires --model-dir <dir> (or --pool-backends <urls>)")?;
        let dir_abs = std::fs::canonicalize(model_dir)
            .with_context(|| format!("--model-dir {model_dir}"))?;
        let pool_tp: usize = crate::opt_or_arg(args, "--pool-tp")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        ensure!(
            matches!(pool_tp, 1 | 2 | 3 | 4 | 6 | 8),
            "--pool-tp must be 1, 2, 3, 4, 6, or 8 (got {pool_tp})"
        );
        let nodes = parse_nodes(args)?;
        let total_boxes = 1 + nodes.len();
        ensure!(
            total_boxes >= 2 * pool_tp && total_boxes % pool_tp == 0,
            "--exec-mode elastic-pool --pool-tp {pool_tp}: total boxes (1 head + {} --nodes = {total_boxes}) must be a multiple >= {} (e.g. 8 boxes -> --pool-tp 4 gives DP2xTP4, 6 boxes -> --pool-tp 3 gives DP2xTP3)",
            nodes.len(),
            2 * pool_tp
        );
        let dp = total_boxes / pool_tp;
        let rep_port = port.checked_add(1).context("--port overflow")?;
        let forwarded = strip_pool_flags(args);
        let draft_dir = crate::opt_or_arg(args, "--draft-dir")
            .or_else(|| crate::opt_or_arg(args, "--ergo-draft"))
            .or_else(|| crate::opt_or_arg(args, "--minicpm5-draft"))
            .filter(|s| !s.is_empty() && s != "unset" && s != "off" && s != "none");

        crate::boot_report::notice(&format!(
            "elastic-pool: launching DP{dp} x TP{pool_tp} across {total_boxes} boxes (internal replica port {rep_port}, router port {port})"
        ));

        // 1. Spawn Replica 0 locally (this head + nodes[0..pool_tp-1]).
        let exe = std::env::current_exe().context("current_exe")?;
        let peers0: Vec<String> = nodes[..pool_tp - 1].iter().map(|a| a.to_string()).collect();
        let mut cmd0 = Command::new(&exe);
        cmd0.arg("--server")
            .arg("--model-dir")
            .arg(&dir_abs)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(rep_port.to_string());
        if let Some(ref dd) = draft_dir {
            cmd0.arg("--draft-dir").arg(dd);
        }
        if pool_tp >= 2 {
            cmd0.arg("--tp").arg(pool_tp.to_string());
            cmd0.arg("--nodes").arg(peers0.join(","));
        }
        for a in &forwarded {
            cmd0.arg(a);
        }
        let log0 = "/tmp/elastic_replica0.log";
        if let Ok(lf) = std::fs::File::create(log0) {
            if let Ok(lf2) = lf.try_clone() {
                cmd0.stdout(Stdio::from(lf)).stderr(Stdio::from(lf2));
            }
        }
        crate::boot_report::notice(&format!(
            "elastic-pool replica 0: local TP={pool_tp} (peers={peers0:?}) -> http://127.0.0.1:{rep_port} (log={log0})"
        ));
        guard.local_child = Some(cmd0.spawn().context("spawn replica 0")?);

        // 2. In parallel, ship full pack + SubHeadSpec to each remote sub-head `r = 1..dp-1` via its --node supervisor!
        let mut remote_jobs: Vec<(usize, SocketAddr, SubHeadSpec)> = Vec::with_capacity(dp - 1);
        for r in 1..dp {
            let subhead_addr = nodes[r * pool_tp - 1];
            let peers_r: Vec<String> = nodes[r * pool_tp..(r + 1) * pool_tp - 1]
                .iter()
                .map(|a| a.to_string())
                .collect();
            let spec = SubHeadSpec {
                replica_idx: r,
                port: rep_port,
                tp: pool_tp,
                peers: peers_r,
                forwarded_args: forwarded.clone(),
            };
            remote_jobs.push((r, subhead_addr, spec));
        }

        let mut urls = vec![format!("http://127.0.0.1:{rep_port}")];
        for (r, addr, spec) in &remote_jobs {
            crate::boot_report::notice(&format!(
                "elastic-pool replica {r}: remote subhead {} TP={pool_tp} (peers={:?}) -> http://{}:{rep_port}",
                addr, spec.peers, addr.ip()
            ));
            urls.push(format!("http://{}:{rep_port}", addr.ip()));
        }

        // Build the whole-pack manifest ONCE on the head before fanning out to all DP-1 remote subheads!
        let (whole_model_id, whole_arts) = crate::cluster::build_whole_manifest(&dir_abs)?;
        let streams: Vec<StdTcpStream> = std::thread::scope(|sc| -> Result<Vec<StdTcpStream>> {
            let handles: Vec<_> = remote_jobs
                .into_iter()
                .map(|(_, addr, spec)| {
                    let dir_ref = &dir_abs;
                    let mid_ref = whole_model_id.as_str();
                    let arts_ref = whole_arts.as_slice();
                    let dd_ref = draft_dir.as_deref();
                    sc.spawn(move || -> Result<StdTcpStream> {
                        let mut tpc = crate::tp::TpConfig::from_opts();
                        tpc.world = 1;
                        tpc.mode_serve = false;
                        if let Some(dd) = dd_ref {
                            tpc.df2_draft_dir = dd.to_string();
                        }
                        tpc.exl3_mode = format!(
                            "{SUBHEAD_PREFIX}{}",
                            serde_json::to_string(&spec).context("serialize subhead spec")?
                        );
                        crate::cluster::ship_subhead(dir_ref, mid_ref, arts_ref, addr, &tpc)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(h.join().map_err(|_| anyhow!("subhead ship thread panicked"))??);
            }
            Ok(out)
        })?;
        guard.subhead_streams = streams;
        (urls, format!("DP{dp}xTP{pool_tp}"))
    };

    let pool = Arc::new(PoolState::new(backend_urls.clone(), affinity_slack, mode_desc.clone())?);
    let rt = tokio::runtime::Runtime::new().context("tokio runtime")?;
    let res: Result<()> = rt.block_on(async {
        // Wait for EVERY replica to become healthy before advertising SERVING!
        let deadline = Instant::now() + Duration::from_secs(600);
        let mut ready_flags = vec![false; pool.replicas.len()];
        loop {
            if let Some(ref mut c0) = guard.local_child {
                if let Some(st) = c0.try_wait()? {
                    bail!("elastic-pool replica 0 exited prematurely ({st}) — see /tmp/elastic_replica0.log");
                }
            }
            for (si, strm) in guard.subhead_streams.iter_mut().enumerate() {
                let _ = strm.set_nonblocking(true);
                let mut peek = [0u8; 1];
                match strm.read(&mut peek) {
                    Ok(0) => bail!("elastic-pool remote subhead replica {} disconnected prematurely (check /tmp/elastic_subhead_r{}.log on subhead)", si + 1, si + 1),
                    Err(e) if e.kind() != std::io::ErrorKind::WouldBlock => {
                        bail!("elastic-pool remote subhead replica {} stream error: {e}", si + 1);
                    }
                    _ => {}
                }
            }
            for (i, r) in pool.replicas.iter().enumerate() {
                if !ready_flags[i] && probe_health_once(&r.host_port).await {
                    ready_flags[i] = true;
                    r.healthy.store(true, Ordering::Relaxed);
                    crate::boot_report::notice(&format!(
                        "elastic-pool replica {i} ({}) READY in {:.1}s",
                        r.host_port,
                        t_boot.elapsed().as_secs_f64()
                    ));
                }
            }
            if ready_flags.iter().all(|&x| x) {
                break;
            }
            if Instant::now() >= deadline {
                bail!("elastic-pool timed out waiting for replicas to become healthy: {ready_flags:?}");
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }

        // Background health monitor (every 3s)
        let pool_mon = pool.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(3)).await;
                for r in &pool_mon.replicas {
                    let ok = probe_health_once(&r.host_port).await;
                    r.healthy.store(ok, Ordering::Relaxed);
                }
            }
        });

        let app = build_router(pool.clone());
        let addr = crate::server::http_bind_addr(port).unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], port)));
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind elastic-pool router on {addr}"))?;
        crate::logq::send(
            false,
            format!(
                "SERVING family=elastic-pool mode={} replicas={} affinity_slack={} port={} url=http://0.0.0.0:{} boot={:.1}s backends=[{}]",
                mode_desc,
                pool.replicas.len(),
                affinity_slack,
                port,
                port,
                t_boot.elapsed().as_secs_f64(),
                backend_urls.join(",")
            ),
        );
        axum::serve(listener, app)
            .tcp_nodelay(true)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .context("elastic-pool axum serve")?;
        Ok(())
    });
    drop(guard);
    res
}

/// Every serving family that exposes `--server --host <ip> --port <p>` and `/health` (200/503) is
/// compatible with `--exec-mode elastic-pool` (DPxTP sub-cluster replicas).
pub fn supports_family(family: &str) -> bool {
    matches!(family, "exl3/fp4l" | "naive" | "dsv41" | "gemma4" | "ling32" | "inkling2" | "ergo" | "minicpm5" | "flint" | "kimi31" | "glm53" | "nemochonk" | "hy4" | "muse_glimmer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_pool_flags_removes_pool_and_topology_args() {
        let args: Vec<String> = [
            "gb10_inference", "--server", "--model-dir", "/m", "--exec-mode", "elastic-pool",
            "--pool-tp=4", "--pool-affinity-slack", "3", "--nodes", "1.1.1.2,1.1.1.3",
            "--host", "0.0.0.0", "--port", "8000", "--max-batch", "8", "--max-seq-len=65536", "--kv-cache", "bf12",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let kept = strip_pool_flags(&args);
        assert_eq!(kept, vec!["--max-batch", "8", "--max-seq-len=65536", "--kv-cache", "bf12"]);
        for fam in ["exl3/fp4l", "naive", "dsv41", "gemma4", "ling32", "inkling2", "ergo", "minicpm5", "flint", "kimi31", "glm53", "nemochonk", "hy4", "muse_glimmer"] {
            assert!(supports_family(fam), "{fam} must be supported by elastic-pool");
        }
    }

    #[test]
    fn prefix_hash_sticks_shared_system_prompt_and_spills_under_load() {
        let body_a = br#"{"model":"m","messages":[{"role":"system","content":"You are a Rust kernel engineer."},{"role":"user","content":"Question A"}]}"#;
        let body_b = br#"{"model":"m","messages":[{"role":"system","content":"You are a Rust kernel engineer."},{"role":"user","content":"Question B"}]}"#;
        let ha = extract_prefix_hash(body_a).unwrap();
        let hb = extract_prefix_hash(body_b).unwrap();
        assert_eq!(ha, hb, "same system prefix must hash identically across different user turns");

        let pool = PoolState::new(
            vec!["http://127.0.0.1:8001".into(), "http://192.0.2.15:8001".into()],
            2,
            "DP2xTP4".into(),
        )
        .unwrap();
        let home = (ha as usize) % 2;
        // First 3 requests stay on home (inflight 0, 1, 2 <= min(0) + slack(2))
        for _ in 0..3 {
            let (idx, hit) = pool.acquire(Some(ha)).unwrap();
            assert_eq!(idx, home);
            assert!(hit);
        }
        // 4th request has home_load=3 > min_load(0)+2 -> spills to the other replica!
        let (idx4, hit4) = pool.acquire(Some(ha)).unwrap();
        assert_ne!(idx4, home);
        assert!(!hit4);
        assert_eq!(pool.affinity_hits.load(Ordering::Relaxed), 3);
        assert_eq!(pool.affinity_spills.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn prefix_hash_sticks_multi_turn_short_system_tools_and_content_blocks() {
        // Multi-turn with short (< 4 KiB) system prompt: Turn 1, Turn 2, Turn 3 MUST hash identically!
        let t1 = br#"{"model":"m","messages":[{"role":"system","content":"Short sys."},{"role":"user","content":"Turn 1"}]}"#;
        let t2 = br#"{"model":"m","messages":[{"role":"system","content":"Short sys."},{"role":"user","content":"Turn 1"},{"role":"assistant","content":"Reply 1"},{"role":"user","content":"Turn 2"}]}"#;
        let t3 = br#"{"model":"m","messages":[{"role":"system","content":"Short sys."},{"role":"user","content":"Turn 1"},{"role":"assistant","content":"Reply 1"},{"role":"user","content":"Turn 2"},{"role":"assistant","content":"Reply 2"},{"role":"user","content":"Turn 3"}]}"#;
        let h1 = extract_prefix_hash(t1).unwrap();
        let h2 = extract_prefix_hash(t2).unwrap();
        let h3 = extract_prefix_hash(t3).unwrap();
        assert_eq!(h1, h2, "Turn 1 and Turn 2 with short system prompt must stick to the same replica");
        assert_eq!(h2, h3, "Turn 2 and Turn 3 with short system prompt must stick to the same replica");

        // Multi-turn without a system prompt: Turn 1, Turn 2, Turn 3 anchor on messages[0] and stick!
        let ns1 = br#"{"model":"m","messages":[{"role":"user","content":"Investigate deadlock in worker.rs"}]}"#;
        let ns2 = br#"{"model":"m","messages":[{"role":"user","content":"Investigate deadlock in worker.rs"},{"role":"assistant","content":"Checking lock order..."},{"role":"user","content":"Now patch it"}]}"#;
        assert_eq!(extract_prefix_hash(ns1), extract_prefix_hash(ns2));

        // Tools matter, AND tool-order / JSON-key-order permutations + content-block arrays hash identically!
        let tools_a = br#"{"model":"m","tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"}}}}},{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"messages":[{"role":"system","content":"Agent"},{"role":"user","content":"Go"}]}"#;
        let tools_b = br#"{"model":"m","tools":[{"function":{"parameters":{"properties":{"path":{"type":"string"}},"type":"object"},"name":"write"},"type":"function"},{"function":{"name":"read","parameters":{"properties":{"n":{"type":"integer"},"path":{"type":"string"}},"type":"object"}},"type":"function"}],"messages":[{"role":"system","content":[{"type":"text","text":"Agent","cache_control":{"type":"ephemeral"}}]},{"role":"user","content":"Go"},{"role":"assistant","content":"ok"},{"role":"user","content":"Next"}]}"#;
        let tools_c = br#"{"model":"m","tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],"messages":[{"role":"system","content":"Agent"},{"role":"user","content":"Go"}]}"#;
        assert_eq!(
            extract_prefix_hash(tools_a),
            extract_prefix_hash(tools_b),
            "reordered tools, flipped JSON keys, and content-block arrays must hash identically across turns"
        );
        assert_ne!(
            extract_prefix_hash(tools_a),
            extract_prefix_hash(tools_c),
            "distinct tool catalogs must not collide onto the same hash"
        );
    }

    #[test]
    fn premix_cache_aware_routing_weighs_saved_prefill_against_backlog_and_tracks_spills() {
        let pool = PoolState::new(
            vec!["http://127.0.0.1:8001".into(), "http://192.0.2.15:8001".into()],
            0, // zero static slack: stateless routing would ALWAYS spill when home has inflight=1!
            "DP2xTP4".into(),
        )
        .unwrap();

        // 1. Long 20K-token prompt (80,000 chars): Turn 1 warms home replica.
        let big_sys = "A".repeat(80_000);
        let big_body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Analyze this codebase."}
            ]
        })
        .to_string();
        let info_big = extract_prefix_info(big_body.as_bytes()).unwrap();
        assert!(info_big.est_prompt_tokens >= 20_000);
        let (home, hit1) = pool.acquire_cache_aware(Some(info_big)).unwrap();
        assert!(hit1);

        // Turn 2 arrives while `home` still has inflight=1 (backlog=150ms), other replica has inflight=0.
        // Saved prefill = 20,000 / 2.0 = 10,000 ms >> 150 ms -> MUST stay on warm `home`!
        let (r2, hit2) = pool.acquire_cache_aware(Some(info_big)).unwrap();
        assert_eq!(r2, home, "long 20K warm prompt must stick to warm replica despite inflight=1");
        assert!(hit2);
        assert_eq!(pool.cache_aware_hits.load(Ordering::Relaxed), 1);

        // 2. Tiny 20-token prompt (saved_prefill=10ms << backlog=150ms) warms a replica, then spills when busy!
        let tiny_body = br#"{"model":"m","messages":[{"role":"user","content":"Hi there!"}]}"#;
        let info_tiny = extract_prefix_info(tiny_body).unwrap();
        assert!(info_tiny.est_prompt_tokens < 50);
        // Reset inflight on both replicas, then occupy tiny's home with 1 request.
        pool.replicas[0].inflight.store(0, Ordering::Relaxed);
        pool.replicas[1].inflight.store(0, Ordering::Relaxed);
        let (t_home, _) = pool.acquire_cache_aware(Some(info_tiny)).unwrap();
        // Now t_home has inflight=1 (150 ms backlog) vs other replica inflight=0; saved=1.5ms < 150ms -> spills!
        let (t_spill, hit_spill) = pool.acquire_cache_aware(Some(info_tiny)).unwrap();
        assert_ne!(t_spill, t_home, "tiny prompt must spill to idle replica when warm replica is busy");
        assert!(!hit_spill);

        // 3. Follow-up of a SPILLED long prompt tracks the spilled replica as warm!
        pool.replicas[0].inflight.store(0, Ordering::Relaxed);
        pool.replicas[1].inflight.store(0, Ordering::Relaxed);
        let big2 = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "B".repeat(60_000)},
                {"role": "user", "content": "Turn 1 on B"}
            ]
        })
        .to_string();
        let info_b = extract_prefix_info(big2.as_bytes()).unwrap();
        let b_home = (info_b.anchor_hash as usize) % 2;
        let b_other = 1 - b_home;
        // Make b_home busy on cold Turn 1 so Turn 1 spills to b_other and warms b_other!
        pool.replicas[b_home].inflight.store(3, Ordering::Relaxed);
        let (r_b1, _) = pool.acquire_cache_aware(Some(info_b)).unwrap();
        assert_eq!(r_b1, b_other);
        // Now clear load on b_home (inflight=0) while b_other has inflight=1:
        // Turn 2 of B knows b_other is warm (7,500ms saved vs 150ms backlog) and routes to b_other!
        pool.replicas[b_home].inflight.store(0, Ordering::Relaxed);
        let (r_b2, hit_b2) = pool.acquire_cache_aware(Some(info_b)).unwrap();
        assert_eq!(r_b2, b_other, "warm spilled replica must attract Turn 2 even after original home becomes idle");
        assert!(hit_b2);
    }
}
