//! OpenAI-compatible HTTP server for the Mistral 5 Nano family.
//!
//! Endpoints: `/v1/chat/completions` and `/v1/completions` (streaming + non-streaming),
//! `/v1/models`, `/v1/models/:id`, `/health`, `/tokenize`, `/v1/tokenize` and `/v1/detokenize`.
//!
//! Chat request extensions: `n` (sequential choices), `logprobs`/`top_logprobs`, `stop_token_ids`,
//! `repetition_penalty`, `logit_bias`, `stream_options.include_usage`, `response_format`
//! (`json_object` / `json_schema`, compiled with the shared `crate::json_schema` V1 machine and
//! honoring `--json-schema-enforce`; responses carry `x-json-schema-enforced: full|none`), and
//! Mistral v15 `tools` / `tool_choice` validation + output tool-call parsing.
//!
//! Tool-call output parsing (`crate::mistral5::tool_calls`) is wired for chat responses whenever
//! offered tools are active (`uses_tools`, i.e. tools were not disabled by `tool_choice:"none"`):
//! - Non-streaming: the complete visible content is parsed with the declared tool names; valid
//!   calls become `message.tool_calls` (content prefix or `null` when empty) with finish reason
//!   `tool_calls`. Malformed/unknown-tool output falls back to raw content with no `tool_calls`.
//! - Streaming: visible content passes through `ToolCallStreamParser`, so partial markers and the
//!   tool region are held back; on generation end the tail content is flushed and calls are
//!   emitted as `delta.tool_calls` entries (`index` 0..n-1, full `arguments` per entry), with
//!   `finish_reason: "tool_calls"` on the finish chunk. Non-tool requests keep the original path.
//! - Stop strings apply to visible content before tool parsing (matching chonkengine's output
//!   session). A stop string that truncates a tool-call region therefore makes the parse fall back;
//!   non-streaming preserves the raw fallback content per the parser contract, while streaming
//!   drops a buffered raw `[TOOL_CALLS]` region when the stop string fired so markers never leak.
//! - `tools` cannot be combined with a JSON `response_format` (`json_object`/`json_schema`) while
//!   tools are active: the schema mask disables the tool-call control tokens. `tool_choice:"none"`
//!   omits tools from the prompt, so it may be used with `response_format`.
//!
//! Legacy `/v1/completions` rejects `tools`/`tool_choice` (clear 400), rejects `echo=true` together
//! with `logprobs` (prompt logprobs are not computed), accepts `logprobs: false`/`null` as off,
//! and accepts `logprobs: true` as depth 0 for client compatibility. Sampling defaults and
//! validation are shared with chat (`top_p` must be in `(0, 1]`; default `min_p = 0.005`).

use super::chat::{self, ChatMessage, ContentPart, ResponseFormat, ToolCall};
use super::config::*;
use super::model::{
    BatchStep, Mistral5Model, Rng, SamplingParams, SlotCommit, SlotMtpDraftJob, SlotMtpVerify,
    MAX_BATCH_SLOTS, MAX_MTP_GROUP_ROWS,
};
use super::sched::{ActiveJob, CancelReason, CancelToken, Scheduler, SchedulerConfig, SubmitError};
use super::tok::TekkenTokenizer;
use super::vision::ImageInput;
use super::tool_calls::{
    self, ParsedToolOutput, ToolCallOut, ToolCallStreamParser, ToolParseOptions,
};
use crate::json_schema::{RequestSchema, SchemaMask, SchemaStep, SchemaTracker, VocabTable};
use anyhow::{anyhow, bail, Context, Result};
use axum::body::Body;
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_CHOICES: usize = 64;
const MAX_TOP_LOGPROBS: usize = 20;
const DEFAULT_CHAT_MAX_TOKENS: usize = 4096;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 256;
/// Default `min_p` matches chonkengine/Mistral sampling configuration (shared by chat and
/// legacy completions through `parse_sampling`).
const DEFAULT_MIN_P: f32 = 0.005;

/// One unit of scheduled generation work. The scheduler worker owns the model and drives
/// every admitted job through the continuous-batching slot engine (one slot per job).
struct GenerationTask {
    spec: GenSpec,
    kind: TaskKind,
}

/// Where a scheduled task sends its lifecycle messages: either a non-streaming oneshot pair
/// or a streaming worker-message channel.
enum TaskKind {
    Single {
        started: Option<tokio::sync::oneshot::Sender<()>>,
        done: Option<tokio::sync::oneshot::Sender<Result<GenSummary, GenFailure>>>,
    },
    Stream {
        tx: std::sync::mpsc::SyncSender<WorkerMsg>,
    },
}

#[derive(Clone)]
struct App {
    /// FIFO request scheduler. The scheduler worker owns the model and runs every job
    /// through the continuous-batching slot engine (max_batch=1 is a single slot).
    sched: Arc<Scheduler<GenerationTask>>,
    tok: Arc<TekkenTokenizer>,
    model_name: Arc<String>,
    default_effort: Arc<String>,
    max_seq: usize,
    api_key: Option<Arc<String>>,
    /// True when the loaded model pack has a Pixtral vision encoder (params.json vision_encoder).
    has_vision: bool,
    /// Shared vocabulary byte trie for `crate::json_schema`, built lazily on the first
    /// schema-constrained request (262K Tekken ids; one trie per server process).
    schema_vocab: Arc<OnceLock<VocabTable>>,
    /// Shared scheduler-policy default for loop detection (`parse_loop_detect`).
    default_loop_detect: Option<(usize, usize)>,
    /// True while the scheduler/model worker thread is alive (shared /health + /metrics).
    worker_alive: Arc<AtomicBool>,
    /// Optional OTel generation-telemetry emitter (`--otel-endpoint`; None = off).
    otel: Option<Arc<crate::otel::OtelSink>>,
}

fn arg_val(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn parse_tp_world(args: &[String]) -> Option<u32> {
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(v) = a.strip_prefix("--tp=") {
            return v.parse().ok();
        }
        if a == "--tp" {
            return match args.get(i + 1).and_then(|x| x.parse::<u32>().ok()) {
                Some(w) => Some(w),
                None => Some(2),
            };
        }
        i += 1;
    }
    None
}

fn arg_or_env(args: &[String], flag: &str, _env: &str) -> Option<String> {
    // CLI-1: options come from the shared registry (or argv), never the environment.
    // Explicit argv first so direct callers/tests that predate main's parse_cli still parse.
    arg_val(args, flag).or_else(|| crate::opt_or_arg(args, flag))
}

/// Parse scheduler/admission settings (shared option registry; former env names are refused):
///   --max-batch N                   active job limit (default 1, 1..=MAX_BATCH_SLOTS)
///   --max-queue N                   waiting queue cap (default 16, 1..=4096)
///   --queue-timeout-ms MS           0 = disabled (default 120000)
///   --generation-timeout-ms MS      0 = disabled (default 0)
fn parse_scheduler_config(args: &[String]) -> Result<SchedulerConfig> {
    let parse_num = |flag: &str, env: &str, default: usize, min: usize, max: usize| -> Result<usize> {
        match arg_or_env(args, flag, env) {
            None => Ok(default),
            Some(raw) => {
                let v: usize = raw
                    .trim()
                    .parse()
                    .map_err(|_| anyhow!("{flag}/{env} must be an integer (got '{raw}')"))?;
                if v < min {
                    bail!("{flag}/{env} must be >= {min} (got {v})");
                }
                if v > max {
                    bail!("{flag}/{env} must be <= {max} (got {v})");
                }
                Ok(v)
            }
        }
    };
    let max_batch = parse_num("--max-batch", "MISTRAL5_MAX_BATCH", 1, 1, MAX_BATCH_SLOTS)?;
    let max_queue = parse_num("--max-queue", "MISTRAL5_MAX_QUEUE", 16, 1, 4096)?;
    let queue_timeout_ms = parse_num(
        "--queue-timeout-ms",
        "MISTRAL5_QUEUE_TIMEOUT_MS",
        120_000,
        0,
        usize::MAX,
    )?;
    let generation_timeout_ms = parse_num(
        "--generation-timeout-ms",
        "MISTRAL5_GENERATION_TIMEOUT_MS",
        0,
        0,
        usize::MAX,
    )?;
    // Guard against overflow when converting absurdly large values to u64 (32-bit hosts).
    let to_dur = |ms: usize| -> Option<Duration> {
        if ms == 0 {
            None
        } else {
            Some(Duration::from_millis(ms.min(u64::MAX as usize) as u64))
        }
    };
    Ok(SchedulerConfig {
        max_batch,
        max_queue,
        queue_timeout: to_dur(queue_timeout_ms),
        generation_timeout: to_dur(generation_timeout_ms),
    })
}

pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let host = arg_or_env(args, "--host", "").unwrap_or_else(|| "127.0.0.1".to_string());
    let port: u16 = arg_or_env(args, "--port", "")
        .and_then(|s| s.parse().ok())
        .unwrap_or(9000);
    let max_seq_req: usize = match arg_or_env(args, "--max-seq-len", "")
        .or_else(|| arg_or_env(args, "--max-context", ""))
    {
        Some(s) => s
            .parse()
            .map_err(|_| anyhow!("--max-seq-len/--max-context must be a positive integer (got '{s}')"))?,
        None => 32768,
    };
    if max_seq_req == 0 {
        return Err(anyhow!("--max-seq-len/--max-context must be >= 1 (got 0)"));
    }
    let model_name = arg_or_env(args, "--model-id", "").unwrap_or_else(|| "mistral-5-nano".to_string());
    let default_effort = arg_or_env(args, "--default-reasoning-effort", "")
        .unwrap_or_else(|| "max".to_string());
    let api_key = arg_or_env(args, "--api-key", "");
    let sched_cfg = parse_scheduler_config(args)?;
    // Shared cross-family boot plumbing (the same modules every serving family wires).
    crate::dispatch_assert::init_from_opts();
    let _ = crate::kelly_sched::set_from_args(args).map_err(|e| anyhow!("{e}"))?;
    crate::tool_scrub::boot_notice();
    let default_loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    crate::metrics::set_max_batch(sched_cfg.max_batch);
    debug_assert!(crate::elastic_pool::supports_family("mistral5"));

    let t0 = std::time::Instant::now();
    let tp_world = parse_tp_world(args).unwrap_or(1);
    let model = if tp_world > 1 {
        eprintln!(
            "[mistral5] TP={} head boot: model_dir={} max_seq={} host={}:{}",
            tp_world, model_dir, max_seq_req, host, port
        );
        let hb = super::tp::launch::boot_head(
            args,
            std::path::Path::new(model_dir),
            tp_world as usize,
            max_seq_req,
        )?;
        eprintln!("[mistral5] tp ready: {}", hb.describe);
        hb.model
    } else {
        eprintln!(
            "[mistral5] loading {} (max_seq={}, host={}:{})",
            model_dir, max_seq_req, host, port
        );
        Mistral5Model::load(
            std::path::Path::new(model_dir),
            max_seq_req,
            super::tp::shard::TpGeom::solo(),
        )?
    };
    // The model clamps the requested context to the checkpoint's max_positions; App.max_seq must
    // reflect the actual capacity so prompt/length checks match what the model can allocate.
    let max_seq = model.max_seq;
    let has_vision = model.cfg.has_vision;
    let tok = model.tok.clone();
    // Unified-memory hygiene + shared hardware/observability wiring after the weights are on.
    crate::uma_mem::trim(&model.gpu.dev);
    let _ = crate::l2_pin::init_persisting_l2(&model.gpu.dev);
    crate::kv_vmm::bind_notice();
    if tp_world > 1 {
        crate::kv_vmm::note_tp_role();
    }
    let _ = crate::cpu_affinity::apply_for_serve(args, &[], "mistral5");
    let otel_sink = crate::otel::sink_from_args(args, &model_name, Some(tp_world))?;
    let prefix_on = crate::mistral5::opt_bool("MISTRAL5_PREFIX_CACHE", true);
    let mtp_on = crate::mistral5::opt_bool("MISTRAL5_MTP", true) && model.mtp_available();
    let graph_on = crate::mistral5::opt_bool("MISTRAL5_GRAPH", true);
    crate::family_defaults::record_family(
        "mistral5",
        tp_world as usize,
        vec![
            crate::family_defaults::resolved("max-batch", sched_cfg.max_batch.to_string()),
            crate::family_defaults::resolved("max-seq-len", max_seq.to_string()),
            crate::family_defaults::resolved("prefix-cache", if prefix_on { "on" } else { "off" }),
            crate::family_defaults::resolved("mtp", if mtp_on { "on" } else { "off" }),
            crate::family_defaults::resolved("cuda-graph", if graph_on { "on" } else { "off" }),
        ],
    );
    let default_effort = resolve_default_effort(&tok, &default_effort)?;
    eprintln!(
        "[mistral5] ready in {:.1}s; expert_fmt={:?} kv={} vision={}",
        t0.elapsed().as_secs_f64(),
        model.cfg.expert_fmt,
        if model.cfg.dsa_fp8_kv { "fp8" } else { "bf16" },
        if has_vision { "pixtral-30L" } else { "off" }
    );
    let sched = Scheduler::new(sched_cfg.clone());
    eprintln!(
        "[mistral5] scheduler: max_batch={} (slot engine: {}; MTP + prefix cache + vision) max_queue={} queue_timeout={} generation_timeout={}",
        sched_cfg.max_batch,
        if sched_cfg.max_batch == 1 {
            "single slot"
        } else {
            "continuous batching"
        },
        sched_cfg.max_queue,
        sched_cfg
            .queue_timeout
            .map(|t| format!("{}ms", t.as_millis()))
            .unwrap_or_else(|| "disabled".to_string()),
        sched_cfg
            .generation_timeout
            .map(|t| format!("{}ms", t.as_millis()))
            .unwrap_or_else(|| "disabled".to_string()),
    );
    let model = Arc::new(Mutex::new(model));
    let worker_alive = Arc::new(AtomicBool::new(false));
    {
        let sched = sched.clone();
        let model = model.clone();
        let tok_worker = tok.clone();
        let alive = worker_alive.clone();
        std::thread::Builder::new()
            .name("mistral5-sched".to_string())
            .spawn(move || scheduler_worker_loop(sched, model, tok_worker, alive))
            .context("spawn mistral5 scheduler worker")?;
    }
    let kv_label = if model_uses_fp8_kv(&model) { "fp8" } else { "bf16" };
    let url = format!("http://{host}:{port}");
    crate::boot_report::serving(&crate::boot_report::ServingLine {
        family: "mistral5",
        model: &model_name,
        tp: tp_world,
        ctx: max_seq,
        batch: sched_cfg.max_batch,
        kv: kv_label,
        prefix: if prefix_on { "on" } else { "off" },
        mtp: if mtp_on { "on" } else { "none" },
        spec: if mtp_on { "mtp" } else { "plain" },
        port,
        url: url.clone(),
    });
    let app = Arc::new(App {
        sched,
        tok,
        model_name: Arc::new(model_name),
        default_effort: Arc::new(default_effort),
        max_seq,
        api_key: api_key.map(Arc::new),
        has_vision,
        schema_vocab: Arc::new(OnceLock::new()),
        default_loop_detect,
        worker_alive,
        otel: otel_sink.clone(),
    });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/models", get(models))
        .route("/v1/models/*id", get(model_one))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/tokenize", post(tokenize))
        .route("/v1/tokenize", post(tokenize))
        .route("/v1/detokenize", post(detokenize));
    let router = crate::server::apply_common_shell(router).with_state(app);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("tokio runtime")?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let addr = format!("{host}:{port}");
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        eprintln!("[mistral5] listening on http://{addr}/v1");
        axum::serve(listener, router).tcp_nodelay(true).await.context("axum serve")
    })
}

fn model_uses_fp8_kv(model: &Arc<Mutex<Mistral5Model>>) -> bool {
    model
        .lock()
        .map(|m| m.cfg.dsa_fp8_kv)
        .unwrap_or(false)
}

fn json_err(status: u16, msg: &str) -> Response {
    json_err_typed(status, "invalid_request_error", msg, None)
}

/// OpenAI-style error object with explicit `type` and optional `code`.
fn json_err_typed(status: u16, kind: &str, msg: &str, code: Option<&str>) -> Response {
    let mut err = Map::new();
    err.insert("message".into(), Value::String(msg.to_string()));
    err.insert("type".into(), Value::String(kind.to_string()));
    if let Some(c) = code {
        err.insert("code".into(), Value::String(c.to_string()));
    }
    let body = json!({"error": Value::Object(err)}).to_string();
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn json_ok(v: Value) -> Response {
    let mut r = Response::new(Body::from(v.to_string()));
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn check_auth(a: &App, headers: &HeaderMap) -> Option<Response> {
    let Some(key) = &a.api_key else { return None };
    let got = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));
    if got == Some(key.as_str()) {
        None
    } else {
        Some(json_err(401, "invalid API key"))
    }
}

async fn health(State(a): State<Arc<App>>) -> Response {
    crate::server::health_response(a.worker_alive.load(Ordering::Relaxed))
}

async fn metrics(State(a): State<Arc<App>>) -> Response {
    let alive = a.worker_alive.load(Ordering::Relaxed);
    let (active, queued) = a.sched.counts();
    let stats = a.sched.stats();
    let cfg = a.sched.config();
    // `metrics::render` already appends the shared family_defaults block (via the
    // exl3_serve copy-span metrics chain), so only the Mistral5-specific series are added here.
    let mut body = crate::metrics::render(alive);
    body.push_str(&format!(
        "# HELP velogb10_mistral5_worker_alive Mistral 5 Nano scheduler/model worker liveness.\n# TYPE velogb10_mistral5_worker_alive gauge\nvelogb10_mistral5_worker_alive {}\n\
         # HELP velogb10_mistral5_requests_active Active requests in the slot engine.\n# TYPE velogb10_mistral5_requests_active gauge\nvelogb10_mistral5_requests_active {active}\n\
         # HELP velogb10_mistral5_requests_queued Waiting requests.\n# TYPE velogb10_mistral5_requests_queued gauge\nvelogb10_mistral5_requests_queued {queued}\n\
         # HELP velogb10_mistral5_requests_total Requests accepted into the scheduler.\n# TYPE velogb10_mistral5_requests_total counter\nvelogb10_mistral5_requests_total {}\n\
         # HELP velogb10_mistral5_requests_admitted Requests admitted to slots.\n# TYPE velogb10_mistral5_requests_admitted counter\nvelogb10_mistral5_requests_admitted {}\n\
         # HELP velogb10_mistral5_requests_rejected_queue_full Submissions rejected because the queue was full.\n# TYPE velogb10_mistral5_requests_rejected_queue_full counter\nvelogb10_mistral5_requests_rejected_queue_full {}\n\
         # HELP velogb10_mistral5_requests_cancelled_waiting Queued requests dropped on cancellation.\n# TYPE velogb10_mistral5_requests_cancelled_waiting counter\nvelogb10_mistral5_requests_cancelled_waiting {}\n\
         # HELP velogb10_mistral5_requests_queue_timeout Queued requests dropped on queue timeout.\n# TYPE velogb10_mistral5_requests_queue_timeout counter\nvelogb10_mistral5_requests_queue_timeout {}\n\
         # HELP velogb10_mistral5_max_batch Configured maximum active slots.\n# TYPE velogb10_mistral5_max_batch gauge\nvelogb10_mistral5_max_batch {}\n\
         # HELP velogb10_mistral5_max_queue Configured waiting queue cap.\n# TYPE velogb10_mistral5_max_queue gauge\nvelogb10_mistral5_max_queue {}\n",
        u8::from(alive),
        stats.submitted,
        stats.admitted,
        stats.rejected_queue_full,
        stats.dropped_cancelled,
        stats.dropped_queue_timeout,
        cfg.max_batch,
        cfg.max_queue,
    ));
    crate::server::metrics_response(body)
}

fn model_card(a: &App) -> Value {
    crate::server::model_card(&a.model_name, 1797626396, "mistral5", a.max_seq)
}

async fn models(State(a): State<Arc<App>>) -> Response {
    crate::server::models_list_response(model_card(&a))
}

async fn model_one(State(a): State<Arc<App>>, AxPath(id): AxPath<String>) -> Response {
    crate::server::model_one_response(&id, &a.model_name, model_card(&a))
}

fn valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= chat::TOOL_NAME_MAX_LEN
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn require_function_name(obj: &Value, _param: &str) -> Result<String, String> {
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "function name must be a string".to_string())?;
    if !valid_tool_name(name) {
        return Err("function name must match [A-Za-z0-9_-]{1,64}".into());
    }
    Ok(name.to_string())
}

fn parse_content_parts_for_message(
    content: &Value,
    role: &str,
    index: usize,
    out: &mut String,
    parts: &mut Vec<ContentPart>,
) -> Result<(), String> {
    match content {
        Value::String(s) => {
            out.push_str(s);
            Ok(())
        }
        Value::Array(arr) => {
            for p in arr {
                let obj = p
                    .as_object()
                    .ok_or_else(|| format!("messages[{index}]: content parts must be objects"))?;
                let ty = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!("messages[{index}]: content parts must contain a string type")
                    })?;
                match ty {
                    "text" => {
                        let t = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            format!("messages[{index}]: text content part must contain a string text")
                        })?;
                        out.push_str(t);
                        parts.push(ContentPart::Text(t.to_string()));
                    }
                    "refusal" => {
                        if role != "assistant" {
                            return Err(
                                "refusal content is only valid on assistant messages".into()
                            );
                        }
                        let t = obj.get("refusal").and_then(Value::as_str).ok_or_else(|| {
                            format!(
                                "messages[{index}]: refusal content part must contain a string refusal"
                            )
                        })?;
                        out.push_str(t);
                        parts.push(ContentPart::Text(t.to_string()));
                    }
                    "image_url" | "image" | "input_image" => {
                        let url = if let Some(img) = obj.get("image_url") {
                            if let Some(s) = img.as_str() {
                                s.to_string()
                            } else if let Some(u) = img.get("url").and_then(Value::as_str) {
                                u.to_string()
                            } else {
                                return Err(format!(
                                    "messages[{index}]: image_url content part must contain a string image_url.url"
                                ));
                            }
                        } else if let Some(u) = obj.get("url").and_then(Value::as_str) {
                            u.to_string()
                        } else if let Some(u) = obj.get("image").and_then(Value::as_str) {
                            u.to_string()
                        } else if let Some(b) = obj.get("base64").and_then(Value::as_str) {
                            format!("data:image/png;base64,{b}")
                        } else {
                            return Err(format!(
                                "messages[{index}]: image content part must contain image_url.url, url, image, or base64"
                            ));
                        };
                        if url.is_empty() {
                            return Err(format!("messages[{index}]: image_url must not be empty"));
                        }
                        parts.push(ContentPart::ImageUrl(url));
                    }
                    "video_url" | "input_audio" => {
                        return Err(format!("content part type '{ty}' is not supported"));
                    }
                    other => {
                        return Err(format!("content part type '{other}' is not supported"));
                    }
                }
            }
            Ok(())
        }
        _ => Err(format!("messages[{index}].content must be a string or array")),
    }
}

fn parse_messages(v: &Value) -> Result<Vec<ChatMessage>, String> {
    let arr = v.as_array().ok_or("messages must be an array")?;
    if arr.is_empty() {
        return Err("messages must be a non-empty array".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let obj = m
            .as_object()
            .ok_or_else(|| format!("message {i} must be an object with a string role"))?;
        let role_name = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("message {i} must be an object with a string role"))?;
        let legacy_function = role_name == "function";
        let role: &str = if legacy_function {
            "tool"
        } else {
            match role_name {
                "system" => "system",
                "developer" => "developer",
                "user" => "user",
                "assistant" => "assistant",
                "tool" => "tool",
                other => return Err(format!("unsupported role: {other}")),
            }
        };

        if let Some(name_val) = obj.get("name") {
            if !name_val.is_null() {
                let name = name_val.as_str().ok_or("message name must be a string")?;
                if !name.is_empty() && role != "tool" {
                    return Err(
                        "a non-empty message name changes participant identity, which \
                         chonkengine's chat template cannot represent"
                            .into(),
                    );
                }
            }
        }
        if legacy_function {
            require_function_name(m, "messages")?;
        }
        if role != "assistant" {
            if let Some(fc) = obj.get("function_call") {
                if !fc.is_null() {
                    return Err("function_call is only valid on assistant messages".into());
                }
            }
            for key in ["reasoning", "reasoning_content"] {
                if let Some(val) = obj.get(key) {
                    if !val.is_null() {
                        let s = val
                            .as_str()
                            .ok_or_else(|| format!("{key} must be a string"))?;
                        if !s.is_empty() {
                            return Err(format!(
                                "{key} is only valid on assistant messages"
                            ));
                        }
                    }
                }
            }
        }
        if role != "tool" {
            if let Some(tid) = obj.get("tool_call_id") {
                if !tid.is_null() {
                    let s = tid.as_str().ok_or("tool_call_id must be a string")?;
                    if !s.is_empty() {
                        return Err(
                            "a non-empty tool_call_id is only valid on tool messages".into()
                        );
                    }
                }
            }
        }

        let mut content = String::new();
        let mut parts: Vec<ContentPart> = Vec::new();
        let mut reasoning_content = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut tool_call_id = String::new();

        match role {
            "tool" => {
                if let Some(tcv) = obj.get("tool_calls") {
                    if !tcv.is_null() {
                        let arr_tc = tcv.as_array().ok_or("tool_calls must be an array")?;
                        if !arr_tc.is_empty() {
                            return Err("tool messages cannot contain tool_calls".into());
                        }
                    }
                }
                if !legacy_function {
                    match obj.get("tool_call_id") {
                        Some(Value::String(s)) => tool_call_id = s.clone(),
                        _ => {
                            return Err(
                                "tool messages must contain a string tool_call_id".into()
                            )
                        }
                    }
                } else if let Some(tid) = obj.get("tool_call_id") {
                    if !tid.is_null() {
                        tool_call_id = tid
                            .as_str()
                            .ok_or("tool_call_id must be a string")?
                            .to_string();
                    }
                }
                let cv = obj
                    .get("content")
                    .ok_or("tool messages must contain content")?;
                if cv.is_null() {
                    return Err("tool messages must contain content".into());
                }
                parse_content_parts_for_message(cv, "tool", i, &mut content, &mut parts)?;
            }
            "assistant" => {
                if let Some(audio) = obj.get("audio") {
                    if !audio.is_null() {
                        return Err(
                            "assistant audio history requires resolving a previous audio \
                             response, which chonkengine cannot provide"
                                .into(),
                        );
                    }
                }
                if let Some(tcv) = obj.get("tool_calls") {
                    if !tcv.is_null() {
                        let arr_tc = tcv.as_array().ok_or_else(|| {
                            format!("assistant message {i} tool_calls must be an array")
                        })?;
                        for tc in arr_tc {
                            let tco = tc
                                .as_object()
                                .ok_or("tool_calls entries must contain a string id")?;
                            let id = tco
                                .get("id")
                                .and_then(Value::as_str)
                                .ok_or("tool_calls entries must contain a string id")?
                                .to_string();
                            match tco.get("type").and_then(Value::as_str) {
                                Some("function") => {}
                                _ => return Err("only function tool_calls are supported".into()),
                            }
                            let func = tco
                                .get("function")
                                .filter(|x| x.is_object())
                                .ok_or("tool_calls entries must contain a function object")?;
                            let args = func
                                .get("arguments")
                                .and_then(Value::as_str)
                                .ok_or("function tool_calls must contain string arguments")?
                                .to_string();
                            let name = require_function_name(func, "messages")?;
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments_json: args,
                            });
                        }
                    }
                }
                // Legacy assistant function_call renders as a leading tool call.
                if let Some(fc) = obj.get("function_call") {
                    if !fc.is_null() {
                        if !fc.is_object() {
                            return Err(format!(
                                "assistant message {i} function_call must be an object"
                            ));
                        }
                        let args = fc
                            .get("arguments")
                            .and_then(Value::as_str)
                            .ok_or("assistant function_call must contain string arguments")?
                            .to_string();
                        let name = require_function_name(fc, "messages")?;
                        tool_calls.insert(
                            0,
                            ToolCall {
                                id: String::new(),
                                name,
                                arguments_json: args,
                            },
                        );
                    }
                }
                let parse_reason = |key: &str| -> Result<Option<String>, String> {
                    match obj.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(Value::String(s)) => {
                            Ok(if s.is_empty() { None } else { Some(s.clone()) })
                        }
                        Some(_) => Err(format!(
                            "assistant message {i} {key} must be a string"
                        )),
                    }
                };
                let rc = parse_reason("reasoning_content")?;
                let r = parse_reason("reasoning")?;
                if let (Some(a), Some(b)) = (&rc, &r) {
                    if a != b {
                        return Err(
                            "conflicting assistant reasoning and reasoning_content values"
                                .into(),
                        );
                    }
                }
                reasoning_content = r.or(rc).unwrap_or_default();
                if let Some(cv) = obj.get("content") {
                    if !cv.is_null() {
                        parse_content_parts_for_message(cv, "assistant", i, &mut content, &mut parts)?;
                    }
                }
                if let Some(rv) = obj.get("refusal") {
                    if !rv.is_null() {
                        let s = rv
                            .as_str()
                            .ok_or("assistant refusal must be a string")?;
                        if !s.is_empty() {
                            content.push_str(s);
                        }
                    }
                }
            }
            _ => {
                if let Some(tcv) = obj.get("tool_calls") {
                    if !tcv.is_null() {
                        let arr_tc = tcv.as_array().ok_or("tool_calls must be an array")?;
                        if !arr_tc.is_empty() {
                            return Err(
                                "non-empty tool_calls are only valid on assistant messages"
                                    .into(),
                            );
                        }
                    }
                }
                let cv = obj
                    .get("content")
                    .ok_or_else(|| format!("message {i} must have content"))?;
                if cv.is_null() {
                    return Err(format!("message {i} must have content"));
                }
                parse_content_parts_for_message(cv, role, i, &mut content, &mut parts)?;
            }
        }
        out.push(ChatMessage {
            role: role.to_string(),
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
            parts,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Request parameter parsing / validation helpers
// ---------------------------------------------------------------------------

fn parse_bool_opt(v: &Value, key: &str) -> Result<Option<bool>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("'{key}' must be a boolean")),
    }
}

fn parse_f32_opt(v: &Value, key: &str) -> Result<Option<f32>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let x = n.as_f64().ok_or_else(|| format!("'{key}' must be a finite number"))?;
            if !x.is_finite() {
                return Err(format!("'{key}' must be a finite number"));
            }
            let f = x as f32;
            if !f.is_finite() {
                return Err(format!("'{key}' is out of range"));
            }
            Ok(Some(f))
        }
        Some(_) => Err(format!("'{key}' must be a number")),
    }
}

fn parse_seed_opt(v: &Value) -> Result<Option<u64>, String> {
    match v.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(x) => Ok(Some(x)),
            None => Err("'seed' must be a non-negative integer".into()),
        },
        Some(_) => Err("'seed' must be a non-negative integer".into()),
    }
}

fn parse_max_tokens(v: &Value, keys: &[&str], default: usize) -> Result<usize, String> {
    for key in keys {
        match v.get(*key) {
            None | Some(Value::Null) => continue,
            Some(Value::Number(n)) => match n.as_u64() {
                Some(k) => return Ok(k.min(usize::MAX as u64) as usize),
                None => return Err(format!("'{key}' must be a non-negative integer")),
            },
            Some(_) => return Err(format!("'{key}' must be a non-negative integer")),
        }
    }
    Ok(default)
}

fn parse_n(v: &Value) -> Result<usize, String> {
    match v.get("n") {
        None | Some(Value::Null) => Ok(1),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(k) if k >= 1 && k as usize <= MAX_CHOICES => Ok(k as usize),
            Some(0) => Err("'n' must be >= 1".into()),
            Some(k) => Err(format!("'n' = {k} is not supported (maximum {MAX_CHOICES})")),
            None => Err("'n' must be a positive integer".into()),
        },
        Some(_) => Err("'n' must be a positive integer".into()),
    }
}

fn parse_stops(v: &Value) -> Result<Vec<String>, String> {
    match v.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Err("stop strings must not be empty".into())
            } else {
                Ok(vec![s.clone()])
            }
        }
        Some(Value::Array(arr)) => {
            if arr.len() > 4 {
                return Err("stop supports at most four strings".into());
            }
            let mut out = Vec::with_capacity(arr.len());
            for (i, x) in arr.iter().enumerate() {
                let s = x.as_str().ok_or_else(|| format!("stop[{i}] must be a string"))?;
                if s.is_empty() {
                    return Err("stop strings must not be empty".into());
                }
                out.push(s.to_string());
            }
            Ok(out)
        }
        Some(_) => Err("'stop' must be a string or array of strings".into()),
    }
}

fn parse_stop_token_ids(v: &Value, vocab_size: usize) -> Result<Vec<u32>, String> {
    match v.get("stop_token_ids") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, x) in arr.iter().enumerate() {
                let id = x
                    .as_u64()
                    .ok_or_else(|| format!("stop_token_ids[{i}] must be a non-negative integer"))?;
                if id as usize >= vocab_size {
                    return Err(format!(
                        "stop_token_ids[{i}] = {id} is out of range [0, {vocab_size})"
                    ));
                }
                out.push(id as u32);
            }
            Ok(out)
        }
        Some(_) => Err("'stop_token_ids' must be an array of token ids".into()),
    }
}

fn merged_stop_ids(tok: &TekkenTokenizer, extra: Vec<u32>) -> Vec<u32> {
    let mut ids = tok.default_stop_ids.clone();
    for id in extra {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

fn parse_logit_bias(v: &Value, vocab_size: usize) -> Result<Vec<(u32, f32)>, String> {
    match v.get("logit_bias") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Object(m)) => {
            let mut out = Vec::with_capacity(m.len());
            for (k, val) in m {
                let id: u32 = k
                    .parse()
                    .map_err(|_| format!("logit_bias key '{k}' must be a token id integer"))?;
                if id as usize >= vocab_size {
                    return Err(format!(
                        "logit_bias token id {id} is out of range [0, {vocab_size})"
                    ));
                }
                let b = val
                    .as_f64()
                    .ok_or_else(|| format!("logit_bias['{k}'] must be a number"))?;
                if !b.is_finite() || !(-100.0..=100.0).contains(&b) {
                    return Err(format!(
                        "logit_bias['{k}'] must be a finite number in [-100, 100]"
                    ));
                }
                out.push((id, b as f32));
            }
            // Deterministic application order regardless of JSON key order.
            out.sort_by_key(|x| x.0);
            Ok(out)
        }
        Some(_) => Err("'logit_bias' must be an object mapping token-id strings to numbers".into()),
    }
}

#[derive(Clone, Debug)]
struct ExtraSample {
    repetition_penalty: f32,
    logit_bias: Vec<(u32, f32)>,
}

impl Default for ExtraSample {
    fn default() -> Self {
        Self { repetition_penalty: 1.0, logit_bias: Vec::new() }
    }
}

impl ExtraSample {
    fn is_default(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() < 1e-6 && self.logit_bias.is_empty()
    }
}

struct ParsedSampling {
    sampling: SamplingParams,
    extra: ExtraSample,
}

fn parse_sampling(v: &Value, vocab_size: usize) -> Result<ParsedSampling, String> {
    let temperature = parse_f32_opt(v, "temperature")?.unwrap_or(1.0);
    if !(0.0..=2.0).contains(&temperature) {
        return Err(format!("'temperature' must be in [0, 2] (got {temperature})"));
    }
    let top_p = parse_f32_opt(v, "top_p")?.unwrap_or(1.0);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(format!("'top_p' must be in (0, 1] (got {top_p})"));
    }
    let top_k: usize = match v.get("top_k") {
        None | Some(Value::Null) => 0,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(k) => k.min(usize::MAX as u64) as usize,
            None => return Err("'top_k' must be a non-negative integer".into()),
        },
        Some(_) => return Err("'top_k' must be a non-negative integer".into()),
    };
    let min_p = parse_f32_opt(v, "min_p")?.unwrap_or(DEFAULT_MIN_P);
    if !(0.0..=1.0).contains(&min_p) {
        return Err(format!("'min_p' must be in [0, 1] (got {min_p})"));
    }
    let presence_penalty = parse_f32_opt(v, "presence_penalty")?.unwrap_or(0.0);
    if !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(format!("'presence_penalty' must be in [-2, 2] (got {presence_penalty})"));
    }
    let frequency_penalty = parse_f32_opt(v, "frequency_penalty")?.unwrap_or(0.0);
    if !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err(format!("'frequency_penalty' must be in [-2, 2] (got {frequency_penalty})"));
    }
    let repetition_penalty = parse_f32_opt(v, "repetition_penalty")?.unwrap_or(1.0);
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err(format!(
            "'repetition_penalty' must be a finite number > 0 (got {repetition_penalty})"
        ));
    }
    if repetition_penalty < 1.0 {
        eprintln!(
            "[mistral5] WARNING: repetition_penalty {repetition_penalty} < 1 rewards repetition (accepted)"
        );
    }
    let logit_bias = parse_logit_bias(v, vocab_size)?;
    let seed = parse_seed_opt(v)?;
    Ok(ParsedSampling {
        sampling: SamplingParams {
            temperature,
            top_p,
            top_k,
            min_p,
            seed,
            presence_penalty,
            frequency_penalty,
        },
        extra: ExtraSample { repetition_penalty, logit_bias },
    })
}

fn parse_chat_logprobs(v: &Value) -> Result<Option<usize>, String> {
    let logprobs = parse_bool_opt(v, "logprobs")?.unwrap_or(false);
    let top = match v.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(k) if k as usize <= MAX_TOP_LOGPROBS => Some(k as usize),
            _ => {
                return Err(format!(
                    "'top_logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}"
                ))
            }
        },
        Some(_) => {
            return Err(format!(
                "'top_logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}"
            ))
        }
    };
    match (logprobs, top) {
        (false, Some(_)) => Err("'top_logprobs' requires 'logprobs' to be true".into()),
        (false, None) => Ok(None),
        (true, Some(k)) => Ok(Some(k)),
        (true, None) => Ok(Some(0)),
    }
}

fn parse_completion_logprobs(v: &Value) -> Result<Option<usize>, String> {
    match v.get("logprobs") {
        None | Some(Value::Null) => Ok(None),
        // Legacy clients sometimes send the chat-style boolean. `false` is the same as null
        // (no logprobs); accept `true` as the default depth 0 for compatibility.
        Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(0)),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(k) if k as usize <= MAX_TOP_LOGPROBS => Ok(Some(k as usize)),
            _ => Err(format!(
                "'logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}"
            )),
        },
        Some(_) => Err(format!(
            "'logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}"
        )),
    }
}

fn parse_stream_options(v: &Value) -> Result<bool, String> {
    match v.get("stream_options") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Object(m)) => {
            let include_usage = match m.get("include_usage") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("'stream_options.include_usage' must be a boolean".into()),
            };
            if let Some(io) = m.get("include_obfuscation") {
                if !io.is_null() && !io.is_boolean() {
                    return Err("'stream_options.include_obfuscation' must be a boolean".into());
                }
            }
            Ok(include_usage)
        }
        Some(_) => Err("'stream_options' must be an object".into()),
    }
}

fn validate_min_tokens_ignore_eos(v: &Value) -> Result<(), String> {
    if let Some(mt) = v.get("min_tokens") {
        if !mt.is_null() {
            let n = mt
                .as_u64()
                .ok_or("'min_tokens' must be a non-negative integer")?;
            if n > 0 {
                return Err("'min_tokens' > 0 is not supported".into());
            }
        }
    }
    if let Some(ie) = v.get("ignore_eos") {
        if !ie.is_null() {
            let b = ie.as_bool().ok_or("'ignore_eos' must be a boolean")?;
            if b {
                return Err("'ignore_eos' = true is not supported".into());
            }
        }
    }
    Ok(())
}

fn validate_chat_unsupported(v: &Value, uses_tools: bool) -> Result<(), String> {
    if let Some(f) = v.get("functions") {
        if !f.is_null() {
            let arr = f.as_array().ok_or("'functions' must be an array")?;
            if !arr.is_empty() {
                return Err(
                    "legacy non-empty 'functions' is not supported; use 'tools' instead".into(),
                );
            }
        }
    }
    if let Some(fc) = v.get("function_call") {
        if !fc.is_null() {
            match fc.as_str() {
                Some("none") | Some("auto") => {}
                Some(_) => {
                    return Err(
                        "legacy named 'function_call' is not supported; use tool_choice".into(),
                    )
                }
                None => {
                    return Err(
                        "legacy named 'function_call' is not supported; use tool_choice".into(),
                    )
                }
            }
        }
    }
    if let Some(m) = v.get("modalities") {
        if !m.is_null() {
            let arr = m.as_array().ok_or("'modalities' must be an array")?;
            if arr.is_empty() {
                return Err("'modalities' must be a non-empty array".into());
            }
            for x in arr {
                let s = x.as_str().ok_or("'modalities' entries must be strings")?;
                if s != "text" {
                    return Err(format!(
                        "modality '{s}' is not supported (this server produces text only)"
                    ));
                }
            }
        }
    }
    if let Some(w) = v.get("web_search_options") {
        if !w.is_null() {
            return Err("'web_search_options' is not supported".into());
        }
    }
    if let Some(m) = v.get("moderation") {
        if !m.is_null() {
            return Err("'moderation' is not supported".into());
        }
    }
    if let Some(s) = v.get("store") {
        if !s.is_null() {
            let b = s.as_bool().ok_or("'store' must be a boolean")?;
            if b {
                return Err("'store' = true is not supported".into());
            }
        }
    }
    if let Some(verb) = v.get("verbosity") {
        if !verb.is_null() {
            let s = verb
                .as_str()
                .ok_or("'verbosity' must be 'low', 'medium', or 'high'")?;
            if !matches!(s, "low" | "medium" | "high") {
                return Err("'verbosity' must be 'low', 'medium', or 'high'".into());
            }
            if s != "medium" {
                return Err(format!("'verbosity' = '{s}' is not supported (only 'medium')"));
            }
        }
    }
    if let Some(pt) = v.get("parallel_tool_calls") {
        if !pt.is_null() {
            let b = pt.as_bool().ok_or("'parallel_tool_calls' must be a boolean")?;
            if !b && uses_tools {
                return Err(
                    "'parallel_tool_calls' = false is not supported when tools are enabled".into(),
                );
            }
        }
    }
    validate_min_tokens_ignore_eos(v)?;
    for field in [
        "grammar",
        "structured_outputs",
        "guided_json",
        "guided_regex",
        "guided_choice",
        "guided_grammar",
    ] {
        if let Some(val) = v.get(field) {
            if !val.is_null() {
                if field == "grammar" && val.as_str() == Some("") {
                    continue;
                }
                return Err(format!(
                    "'{field}' is not supported; use response_format with json_schema instead"
                ));
            }
        }
    }
    Ok(())
}

fn validate_completion_unsupported(v: &Value) -> Result<(), String> {
    if let Some(t) = v.get("tools") {
        if !t.is_null() {
            return Err(
                "'tools' is not supported on /v1/completions; use /v1/chat/completions".into(),
            );
        }
    }
    if let Some(tc) = v.get("tool_choice") {
        if !tc.is_null() {
            return Err(
                "'tool_choice' is not supported on /v1/completions; use /v1/chat/completions"
                    .into(),
            );
        }
    }
    if let Some(suf) = v.get("suffix") {
        if !suf.is_null() {
            let s = suf.as_str().ok_or("'suffix' must be a string")?;
            if !s.is_empty() {
                return Err("'suffix' is not supported".into());
            }
        }
    }
    if let Some(bo) = v.get("best_of") {
        if !bo.is_null() {
            let n = bo.as_u64().ok_or("'best_of' must be a positive integer")?;
            if n == 0 || n > 1 {
                return Err("'best_of' > 1 is not supported".into());
            }
        }
    }
    validate_min_tokens_ignore_eos(v)?;
    if let Some(rf) = v.get("response_format") {
        if !rf.is_null() {
            let ty = rf.get("type").and_then(|x| x.as_str()).unwrap_or("");
            if ty != "text" {
                return Err(
                    "'response_format' is only supported on /v1/chat/completions".into(),
                );
            }
        }
    }
    Ok(())
}

struct ToolPlan {
    tool_jsons: Vec<String>,
    /// Names of the tools actually offered to the model (after `tool_choice` filtering). Passed
    /// to the output tool-call parser so undeclared names fall back to raw content.
    tool_names: Vec<String>,
    uses_tools: bool,
    /// True when `tool_choice` requires a call (informational; JSON response_format rejection is
    /// applied to every active-tools request).
    #[allow(dead_code)]
    required: bool,
}

/// Validate `tools` and apply `tool_choice` semantics at the prompt level (the same tool set
/// chonkengine's translate.cpp would expose to the model):
///   - `none`: tools are validated, then omitted from the prompt.
///   - `auto`/absent: all tools offered.
///   - `required`/`any`: all tools offered, and `required=true` (validated against a JSON
///     `response_format`; tool-call output parsing is owned by the separate tool_calls module).
///   - `{"type":"function",...}`: the named function must be declared; only it is offered.
///   - `{"type":"allowed_tools",...}`: filter to the declared subset, mode auto|required.
fn plan_tools(v: &Value) -> Result<ToolPlan, String> {
    let defs: Vec<chat::RenderedTool> = match v.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(t) => chat::render_tool_definitions(t).map_err(|e| e.to_string())?,
    };
    let mut required = false;
    let selected: Vec<chat::RenderedTool> = match v.get("tool_choice") {
        None | Some(Value::Null) => defs.clone(),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => defs.clone(),
            "none" => Vec::new(),
            "required" | "any" => {
                if defs.is_empty() {
                    return Err(
                        "'tool_choice' = 'required' requires at least one function tool".into(),
                    );
                }
                required = true;
                defs.clone()
            }
            other => {
                return Err(format!(
                    "'tool_choice' = '{other}' is not supported (expected 'auto', 'none', \
                     'required', 'any', or a function object)"
                ))
            }
        },
        Some(Value::Object(choice)) => {
            let ty = choice
                .get("type")
                .and_then(|x| x.as_str())
                .ok_or("'tool_choice' objects must contain a string 'type'")?;
            match ty {
                "function" => {
                    let name = choice
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|x| x.as_str())
                        .ok_or("'tool_choice.function' must contain a string 'name'")?;
                    let found: Vec<chat::RenderedTool> =
                        defs.iter().filter(|d| d.name == name).cloned().collect();
                    if found.is_empty() {
                        return Err(format!(
                            "tool_choice function '{name}' is not declared in tools"
                        ));
                    }
                    required = true;
                    found
                }
                "allowed_tools" => {
                    let cfg = if let Some(inner) = choice.get("allowed_tools") {
                        inner
                            .as_object()
                            .ok_or("'tool_choice.allowed_tools' must be an object")?
                    } else {
                        choice
                    };
                    let mode = match cfg.get("mode") {
                        None | Some(Value::Null) => "auto",
                        Some(Value::String(s)) if s.as_str() == "auto" || s.as_str() == "required" => s.as_str(),
                        Some(_) => {
                            return Err(
                                "'tool_choice.allowed_tools.mode' must be 'auto' or 'required'"
                                    .into(),
                            )
                        }
                    };
                    let arr = cfg
                        .get("tools")
                        .and_then(|x| x.as_array())
                        .ok_or("'tool_choice.allowed_tools.tools' must be an array")?;
                    let mut names: Vec<String> = Vec::new();
                    for it in arr {
                        let ety = it.get("type").and_then(|x| x.as_str()).unwrap_or("function");
                        if ety != "function" {
                            return Err(
                                "allowed_tools entries must be function tools".into()
                            );
                        }
                        let name = it
                            .pointer("/function/name")
                            .and_then(|x| x.as_str())
                            .or_else(|| it.get("name").and_then(|x| x.as_str()))
                            .ok_or("allowed_tools entries must contain a function name")?;
                        if !defs.iter().any(|d| d.name == name) {
                            return Err(format!(
                                "allowed tool '{name}' is not present in tools"
                            ));
                        }
                        if !names.iter().any(|n| n.as_str() == name) {
                            names.push(name.to_string());
                        }
                    }
                    if mode == "required" {
                        if names.is_empty() {
                            return Err(
                                "'tool_choice' = 'required' needs at least one allowed function"
                                    .into(),
                            );
                        }
                        required = true;
                    }
                    defs.iter()
                        .filter(|d| names.iter().any(|n| n.as_str() == d.name.as_str()))
                        .cloned()
                        .collect()
                }
                "custom" => return Err("custom 'tool_choice' is not supported".into()),
                other => return Err(format!("unsupported tool_choice type '{other}'")),
            }
        }
        Some(_) => return Err("'tool_choice' must be a string or object".into()),
    };
    let uses_tools = !selected.is_empty();
    let tool_names = selected.iter().map(|t| t.name.clone()).collect();
    Ok(ToolPlan {
        tool_jsons: selected.into_iter().map(|t| t.json).collect(),
        tool_names,
        uses_tools,
        required,
    })
}

fn build_schema_vocab(tok: &TekkenTokenizer) -> VocabTable {
    let t0 = std::time::Instant::now();
    // Only non-special/non-control tokens carry output bytes; special tokens are never valid
    // JSON output and are deliberately omitted from the trie (they can never be allowed).
    let mut pieces = Vec::with_capacity(tok.vocab_size.saturating_sub(tok.num_special));
    for id in 0..(tok.vocab_size as u32) {
        if tok.is_special(id) || tok.is_control(id) {
            continue;
        }
        let bytes = tok.decode_bytes(&[id], false);
        if !bytes.is_empty() {
            pieces.push((id, bytes));
        }
    }
    let table = VocabTable::build(pieces);
    eprintln!(
        "[mistral5] json_schema vocabulary table built: {} ids ({:.0} ms)",
        table.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    table
}

fn schema_vocab(a: &App) -> &VocabTable {
    a.schema_vocab.get_or_init(|| build_schema_vocab(a.tok.as_ref()))
}

/// Validate and compile `response_format` with the shared V1 JSON-schema helper, honoring
/// `--json-schema-enforce` and recording the shared schema metrics like the other families.
/// The returned `RequestSchema` carries the compiled mask (when enforced) or the reason it is
/// served unconstrained (`x-json-schema-enforced: none`).
fn compile_schema_request(
    a: &App,
    v: &Value,
) -> Result<(ResponseFormat, RequestSchema), String> {
    let rf = match v.get("response_format") {
        None | Some(Value::Null) => return Ok((ResponseFormat::None, RequestSchema::default())),
        Some(x) => x,
    };
    if !rf.is_object() {
        return Err("'response_format' must be an object".into());
    }
    if let Some(js) = rf.get("json_schema") {
        if let Some(strict) = js.get("strict") {
            if !strict.is_null() && !strict.is_boolean() {
                return Err("'response_format.json_schema.strict' must be a boolean".into());
            }
        }
    }
    let format = match rf.get("type").and_then(|x| x.as_str()).unwrap_or("") {
        "json_object" => ResponseFormat::JsonObject,
        "json_schema" => {
            let schema = rf
                .pointer("/json_schema/schema")
                .or_else(|| rf.get("schema"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            ResponseFormat::JsonSchema(schema.to_string())
        }
        _ => ResponseFormat::None,
    };
    // `thinking_on=false`: the Mistral SchemaGuard handles an optional model-emitted [THINK]
    // block dynamically, so the mask itself must be armed from token 0 (not defer_until-fixed).
    let req_schema = crate::json_schema::compile_request_schema_for_vocab(
        Some(rf),
        schema_vocab(a),
        false,
        None,
    );
    // Preserve the mistral5 contract that an unsupported/invalid schema is a loud 400 naming the
    // offending keyword (the shared helper records it as "schema not compiled: ..."). Only a
    // compilable schema served unconstrained because --json-schema-enforce is off returns 200
    // with `x-json-schema-enforced: none`.
    if let Some(why) = req_schema.unenforced.as_deref() {
        if let Some(msg) = why.strip_prefix("schema not compiled: ") {
            return Err(msg.to_string());
        }
    }
    if let Some(m) = &req_schema.mask {
        eprintln!(
            "[mistral5] response_format: constrained decoding armed ({})",
            m.summary()
        );
    } else if let Some(why) = &req_schema.unenforced {
        eprintln!(
            "[mistral5] response_format: served unconstrained (x-json-schema-enforced: none): {why}"
        );
    }
    Ok((format, req_schema))
}

struct ParsedChat {
    prompt_ids: Vec<u32>,
    /// Preprocessed images (empty for text-only prompts). Shared so `n` choices and
    /// streaming workers clone a pointer, not the patch buffers.
    images: Arc<Vec<ImageInput>>,
    max_tokens: usize,
    sampling: SamplingParams,
    extra: ExtraSample,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    schema: Option<Arc<SchemaMask>>,
    schema_unenforced: bool,
    /// Present when offered tools are active; parsing options carry the declared tool names.
    tool_parse: Option<ToolParseOptions>,
    /// `uses_tools || has_tool_history`: mirrors chonkengine's `preserve_special_tokens`.
    preserve_special: bool,
    /// True when offered tools were not disabled by `tool_choice: "none"`.
    tools_active: bool,
    logprobs: Option<usize>,
    n: usize,
    stream: bool,
    include_usage: bool,
    /// Per-request thinking budget (`thinking_token_budget`; None = unlimited/absent).
    think_budget_cap: Option<usize>,
    /// Shared loop-detector config (window, min reps), from `--loop-detect`.
    loop_detect: Option<(usize, usize)>,
}

impl Clone for ParsedChat {
    fn clone(&self) -> Self {
        Self {
            prompt_ids: self.prompt_ids.clone(),
            images: self.images.clone(),
            max_tokens: self.max_tokens,
            sampling: self.sampling.clone(),
            extra: self.extra.clone(),
            stops: self.stops.clone(),
            stop_ids: self.stop_ids.clone(),
            schema: self.schema.clone(),
            schema_unenforced: self.schema_unenforced,
            tool_parse: self.tool_parse.clone(),
            preserve_special: self.preserve_special,
            tools_active: self.tools_active,
            logprobs: self.logprobs,
            n: self.n,
            stream: self.stream,
            include_usage: self.include_usage,
            think_budget_cap: self.think_budget_cap,
            loop_detect: self.loop_detect,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EffortLevel {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl EffortLevel {
    /// Mistral 5 Nano [MODEL_SETTINGS] effort rendering. Deployment aliases:
    /// xhigh->max, medium->high, minimal/off/none->low (documented compatibility).
    fn render(self) -> &'static str {
        match self {
            EffortLevel::Off | EffortLevel::Minimal | EffortLevel::Low => "low",
            EffortLevel::Medium | EffortLevel::High => "high",
            EffortLevel::XHigh | EffortLevel::Max => "max",
        }
    }
}

fn parse_effort_level(s: &str) -> Option<EffortLevel> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => Some(EffortLevel::Off),
        "minimal" => Some(EffortLevel::Minimal),
        "low" => Some(EffortLevel::Low),
        "medium" => Some(EffortLevel::Medium),
        "high" => Some(EffortLevel::High),
        "xhigh" => Some(EffortLevel::XHigh),
        "max" => Some(EffortLevel::Max),
        _ => None,
    }
}

fn map_effort(s: &str) -> Option<&'static str> {
    parse_effort_level(s).map(EffortLevel::render)
}

fn resolve_default_effort(tok: &TekkenTokenizer, cli: &str) -> Result<String> {
    let source = if cli.is_empty() {
        tok.default_effort.as_str()
    } else {
        cli
    };
    let mapped = map_effort(source).ok_or_else(|| {
        anyhow!(
            "--default-reasoning-effort '{source}' is not supported by Mistral 5 Nano \
             (expected low, high, or max; aliases off/none/minimal->low, medium->high, xhigh->max)"
        )
    })?;
    if !tok.valid_efforts.iter().any(|v| v == mapped) {
        bail!(
            "--default-reasoning-effort '{source}' maps to '{mapped}', which is not in \
             tokenizer valid efforts ({})",
            tok.valid_efforts.join(", ")
        );
    }
    Ok(mapped.to_string())
}

fn parse_optional_bool_value(obj: &Value, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("'{key}' must be a boolean or null")),
    }
}

/// Resolve `reasoning_effort` / `chat_template_kwargs` / `enable_thinking` /
/// `preserve_thinking` with chonkengine's conflict checks:
///   * top-level and `chat_template_kwargs` aliases must agree when both are set
///   * `chat_template_kwargs.reasoning_effort` is validated as a string and merged with
///     top-level `reasoning_effort`
///   * explicit effort conflicts with `enable_thinking` when the boolean disagrees with
///     whether thinking is enabled
///   * `enable_thinking: false` without an explicit effort selects `low` (deployment patch
///     for Mistral 5 Nano, which has no "off" effort)
fn resolve_chat_effort(
    tok: &TekkenTokenizer,
    default_effort: &str,
    v: &Value,
) -> Result<String, String> {
    let mut enable_thinking = parse_optional_bool_value(v, "enable_thinking")?;
    let _preserve_thinking = parse_optional_bool_value(v, "preserve_thinking")?;
    let mut kw_effort: Option<EffortLevel> = None;
    if let Some(kw) = v.get("chat_template_kwargs") {
        if !kw.is_null() {
            let obj = kw
                .as_object()
                .ok_or("'chat_template_kwargs' must be an object")?;
            if let Some(nested) = parse_optional_bool_value(kw, "enable_thinking")? {
                if let Some(top) = enable_thinking {
                    if top != nested {
                        return Err("conflicting enable_thinking values".into());
                    }
                }
                enable_thinking = Some(nested);
            }
            if let Some(nested) = parse_optional_bool_value(kw, "preserve_thinking")? {
                if let Some(top) = _preserve_thinking {
                    if top != nested {
                        return Err("conflicting preserve_thinking values".into());
                    }
                }
            }
            if let Some(re) = obj.get("reasoning_effort") {
                if !re.is_null() {
                    let s = re
                        .as_str()
                        .ok_or("'reasoning_effort' must be a string")?;
                    kw_effort = Some(parse_effort_level(s).ok_or_else(|| {
                        format!("invalid reasoning_effort '{s}'")
                    })?);
                }
            }
        }
    }
    let top_effort = match v.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(parse_effort_level(s).ok_or_else(|| {
            format!("reasoning_effort '{s}' is not supported (supported: low, high, max)")
        })?),
        Some(_) => return Err("'reasoning_effort' must be a string or null".into()),
    };
    let effort = match (top_effort, kw_effort) {
        (Some(a), Some(b)) => {
            if a != b {
                return Err("conflicting reasoning_effort values".into());
            }
            Some(a)
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if let Some(level) = effort {
        let enables = level != EffortLevel::Off;
        if let Some(enabled) = enable_thinking {
            if enabled != enables {
                return Err("reasoning effort conflicts with enable_thinking".into());
            }
        }
        Ok(level.render().to_string())
    } else if enable_thinking == Some(false) {
        Ok("low".to_string())
    } else {
        let source = if default_effort.is_empty() {
            tok.default_effort.as_str()
        } else {
            default_effort
        };
        let mapped = map_effort(source).ok_or_else(|| {
            format!("default reasoning_effort '{source}' is not supported")
        })?;
        Ok(mapped.to_string())
    }
}

fn parse_chat_request(a: &App, v: &Value) -> Result<ParsedChat, String> {
    let messages = parse_messages(v.get("messages").ok_or("messages is required")?)?;
    let tools = plan_tools(v)?;
    validate_chat_unsupported(v, tools.uses_tools)?;
    let (response_format, req_schema) = compile_schema_request(a, v)?;
    // The shared JSON-schema mask only permits JSON tokens/tool-oblivious output and therefore
    // removes the Mistral tool-call control tokens. Reject the combination whenever tools are
    // actually offered (also for tool_choice=auto/absent, not only required). `tool_choice:none`
    // leaves tools.uses_tools=false (tools are omitted from the prompt), so response_format is
    // still allowed there.
    if tools.uses_tools && !matches!(response_format, ResponseFormat::None) {
        return Err(
            "'tools' cannot be combined with a JSON 'response_format' (json_object/json_schema) \
             while tools are active: constrained decoding masks the tool-call control tokens \
             (use tool_choice 'none' or omit response_format)"
                .into(),
        );
    }
    let schema = req_schema.mask.clone();
    let schema_unenforced = req_schema.is_unenforced();
    let tool_parse = if tools.uses_tools {
        let mut opts = ToolParseOptions::default().with_known_tool_names(tools.tool_names.clone());
        opts.max_tool_name_length = chat::TOOL_NAME_MAX_LEN;
        Some(opts)
    } else {
        None
    };
    let effort = resolve_chat_effort(&a.tok, &a.default_effort, v)?;
    let has_images = messages
        .iter()
        .any(|m| m.parts.iter().any(|p| matches!(p, ContentPart::ImageUrl(_))));
    if has_images && !a.has_vision {
        return Err(
            "image input is not supported by this model pack (params.json has no vision_encoder)"
                .into(),
        );
    }
    let encoded = chat::encode_chat_with_images(
        &a.tok,
        &messages,
        Some(&effort),
        &a.default_effort,
        &response_format,
        &tools.tool_jsons,
    )
    .map_err(|e| e.to_string())?;
    let prompt_ids = encoded.token_ids;
    let images: Vec<ImageInput> = encoded
        .images
        .into_iter()
        .map(|ci| ImageInput::from_processed(ci.image, ci.token_offset))
        .collect();
    for (i, im) in images.iter().enumerate() {
        im.validate().map_err(|e| format!("image[{i}]: {e}"))?;
    }
    let images = Arc::new(images);
    if prompt_ids.len() >= a.max_seq {
        return Err(format!(
            "prompt of {} tokens exceeds max_seq_len {}",
            prompt_ids.len(),
            a.max_seq
        ));
    }
    let has_tool_history = messages
        .iter()
        .any(|m| !m.tool_calls.is_empty() || m.role == "tool");
    let preserve_special = tools.uses_tools || has_tool_history;
    let tools_active = tools.uses_tools;
    let stream = parse_bool_opt(v, "stream")?.unwrap_or(false);
    let include_usage = parse_stream_options(v)?;
    let max_tokens_req =
        parse_max_tokens(v, &["max_completion_tokens", "max_tokens"], DEFAULT_CHAT_MAX_TOKENS)?;
    let room = a.max_seq - prompt_ids.len();
    let max_tokens = max_tokens_req.min(room);
    let sp = parse_sampling(v, a.tok.vocab_size)?;
    let stops = parse_stops(v)?;
    let extra_stop_ids = parse_stop_token_ids(v, a.tok.vocab_size)?;
    let stop_ids = merged_stop_ids(&a.tok, extra_stop_ids);
    let logprobs = parse_chat_logprobs(v)?;
    let n = parse_n(v)?;
    let think_budget_cap = crate::think_budget::parse_value(v.get("thinking_token_budget"))
        .map_err(|e| e.to_string())?;
    Ok(ParsedChat {
        prompt_ids,
        images,
        max_tokens,
        sampling: sp.sampling,
        extra: sp.extra,
        stops,
        stop_ids,
        schema,
        schema_unenforced,
        tool_parse,
        preserve_special,
        tools_active,
        logprobs,
        n,
        stream,
        include_usage,
        think_budget_cap,
        loop_detect: a.default_loop_detect,
    })
}

struct CompletionPrompt {
    tokens: Vec<u32>,
    echo_text: String,
}

struct ParsedCompletion {
    prompts: Vec<CompletionPrompt>,
    max_tokens: usize,
    sampling: SamplingParams,
    extra: ExtraSample,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    logprobs: Option<usize>,
    n: usize,
    echo: bool,
    stream: bool,
    include_usage: bool,
    prompt_tokens: usize,
    loop_detect: Option<(usize, usize)>,
}

/// Encode a raw `/v1/completions` prompt with Tekken/Mistral rules: no chat template, plain
/// Tekken v15 tokenization (matching `/tokenize`'s parse_added_tokens=false safety), and by
/// default a leading `<s>` (TOK_BOS=1) — the same BOS every Mistral v15 chat prompt starts
/// with. Pass `add_special_tokens: false` to omit the automatic BOS (token-id prompts are
/// always used verbatim).
fn encode_completion_text(tok: &TekkenTokenizer, text: &str, add_special: bool) -> Vec<u32> {
    let mut ids = tok.encode(text, false);
    if add_special && ids.first().copied() != Some(TOK_BOS) {
        ids.insert(0, TOK_BOS);
    }
    ids
}

fn parse_token_id_array(arr: &[Value], what: &str, vocab_size: usize) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (i, x) in arr.iter().enumerate() {
        let id = x
            .as_u64()
            .ok_or_else(|| format!("{what}[{i}] must be a non-negative integer token id"))?;
        if id as usize >= vocab_size {
            return Err(format!(
                "{what}[{i}] = {id} is out of range [0, {vocab_size})"
            ));
        }
        out.push(id as u32);
    }
    if out.is_empty() {
        return Err(format!("{what} must not be empty"));
    }
    Ok(out)
}

fn parse_completions_request(a: &App, v: &Value) -> Result<ParsedCompletion, String> {
    validate_completion_unsupported(v)?;
    let add_special = parse_bool_opt(v, "add_special_tokens")?.unwrap_or(true);
    let prompt_v = v.get("prompt").ok_or("'prompt' is required")?;
    let vocab = a.tok.vocab_size;
    let mut prompts: Vec<CompletionPrompt> = Vec::new();
    match prompt_v {
        Value::Null => return Err("'prompt' is required".into()),
        Value::String(s) => {
            let ids = encode_completion_text(&a.tok, s, add_special);
            if ids.is_empty() {
                return Err("'prompt' is empty (nothing to tokenize)".into());
            }
            prompts.push(CompletionPrompt { tokens: ids, echo_text: s.clone() });
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err("'prompt' must not be empty".into());
            }
            if arr.iter().all(|x| x.as_u64().is_some()) {
                let ids = parse_token_id_array(arr, "prompt", vocab)?;
                let echo_text = a.tok.decode(&ids, false);
                prompts.push(CompletionPrompt { tokens: ids, echo_text });
            } else if arr.iter().all(|x| x.is_string()) {
                for (i, x) in arr.iter().enumerate() {
                    let s = x.as_str().unwrap();
                    let ids = encode_completion_text(&a.tok, s, add_special);
                    if ids.is_empty() {
                        return Err(format!("prompt[{i}] is empty (nothing to tokenize)"));
                    }
                    prompts.push(CompletionPrompt { tokens: ids, echo_text: s.to_string() });
                }
            } else if arr.iter().all(|x| x.is_array()) {
                for (i, x) in arr.iter().enumerate() {
                    let ids = parse_token_id_array(
                        x.as_array().unwrap(),
                        &format!("prompt[{i}]"),
                        vocab,
                    )?;
                    let echo_text = a.tok.decode(&ids, false);
                    prompts.push(CompletionPrompt { tokens: ids, echo_text });
                }
            } else {
                return Err(
                    "'prompt' array must contain all strings or all token-id arrays".into(),
                );
            }
        }
        _ => return Err("'prompt' must be a string or an array of strings/token ids".into()),
    }
    let max_prompt_len = prompts.iter().map(|p| p.tokens.len()).max().unwrap_or(0);
    if max_prompt_len >= a.max_seq {
        return Err(format!(
            "prompt of {} tokens exceeds max_seq_len {}",
            max_prompt_len, a.max_seq
        ));
    }
    let room = a.max_seq - max_prompt_len;
    let max_tokens_req = parse_max_tokens(
        v,
        &["max_tokens", "max_completion_tokens"],
        DEFAULT_COMPLETION_MAX_TOKENS,
    )?;
    let max_tokens = max_tokens_req.min(room);
    let sp = parse_sampling(v, vocab)?;
    let stops = parse_stops(v)?;
    let extra_stop_ids = parse_stop_token_ids(v, vocab)?;
    let stop_ids = merged_stop_ids(&a.tok, extra_stop_ids);
    let logprobs = parse_completion_logprobs(v)?;
    let n = parse_n(v)?;
    let echo = parse_bool_opt(v, "echo")?.unwrap_or(false);
    if echo && logprobs.is_some() {
        return Err(
            "'echo' = true with 'logprobs' is not supported on /v1/completions: prompt token \
             logprobs are not computed (set echo=false or omit logprobs)"
                .into(),
        );
    }
    let stream = parse_bool_opt(v, "stream")?.unwrap_or(false);
    let include_usage = parse_stream_options(v)?;
    let prompt_tokens: usize = prompts.iter().map(|p| p.tokens.len()).sum();
    Ok(ParsedCompletion {
        prompts,
        max_tokens,
        sampling: sp.sampling,
        extra: sp.extra,
        stops,
        stop_ids,
        logprobs,
        n,
        echo,
        stream,
        include_usage,
        prompt_tokens,
        loop_detect: a.default_loop_detect,
    })
}

// ---------------------------------------------------------------------------
// Host-side sampling: penalties, logit_bias, JSON-schema mask, logprobs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TokenLogprob {
    logprob: f32,
    top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
struct LogprobEntry {
    token_id: u32,
    bytes: Vec<u8>,
    logprob: f32,
    top: Vec<(u32, f32)>,
    /// Byte offset of this token's contribution in the generated content string.
    start_byte: usize,
}

enum SchemaPhase {
    BeforeOutput,
    Thinking,
    Active,
}

/// Mistral v15 thinking-aware wrapper around the shared `SchemaTracker`.
///
/// Chonkengine accepts both `[THINK]...[/THINK]{json}` and direct `{json}` for constrained chat
/// replies. Before the first token we allow only schema-start tokens plus `[THINK]`; while inside
/// `[THINK]...[/THINK]` the mask is deferred (reasoning is free text); after `[THINK]` closes the
/// schema is armed from its start state for every subsequent token.
struct SchemaGuard {
    tracker: SchemaTracker,
    phase: SchemaPhase,
}

impl SchemaGuard {
    fn new(mask: Arc<SchemaMask>) -> Self {
        Self { tracker: SchemaTracker::new(mask), phase: SchemaPhase::BeforeOutput }
    }

    fn allowed_bitset(&self) -> Option<Arc<Vec<u32>>> {
        match self.phase {
            SchemaPhase::Thinking => None,
            SchemaPhase::BeforeOutput => {
                let base = self.tracker.allowed_bitset()?;
                let mut words = (*base).clone();
                let idx = TOK_BEGIN_THINK as usize;
                let w = idx >> 5;
                if words.len() <= w {
                    words.resize(w + 1, 0);
                }
                words[w] |= 1u32 << (idx & 31);
                Some(Arc::new(words))
            }
            SchemaPhase::Active => self.tracker.allowed_bitset(),
        }
    }

    fn step(&mut self, tok: u32) -> SchemaStep {
        match self.phase {
            SchemaPhase::BeforeOutput => {
                if tok == TOK_BEGIN_THINK {
                    self.phase = SchemaPhase::Thinking;
                    SchemaStep::Continue
                } else {
                    self.phase = SchemaPhase::Active;
                    self.tracker.step(tok)
                }
            }
            SchemaPhase::Thinking => {
                if tok == TOK_END_THINK {
                    self.phase = SchemaPhase::Active;
                }
                SchemaStep::Continue
            }
            SchemaPhase::Active => self.tracker.step(tok),
        }
    }
}

fn argmax_finite(logits: &[f32]) -> Option<u32> {
    let mut best: Option<usize> = None;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if v > logits[b] => best = Some(i),
            _ => {}
        }
    }
    best.map(|i| i as u32)
}

/// Softmax + min_p + top_k + top_p of already-penalized/bias/mask logits, returning a normalized
/// descending `(token_id, probability)` candidate list. Temperature is applied before softmax;
/// temperature <= 0 uses T=1 here (only for reporting logprobs of a greedy token).
fn truncated_distribution(
    logits: &[f32],
    temperature: f32,
    min_p: f32,
    top_k: usize,
    top_p: f32,
) -> Result<Vec<(u32, f32)>, String> {
    let t = if temperature > 0.0 { temperature } else { 1.0 };
    let mut mx = f32::NEG_INFINITY;
    let mut scaled = Vec::with_capacity(logits.len());
    for &v in logits {
        if !v.is_finite() {
            scaled.push(f32::NEG_INFINITY);
            continue;
        }
        let s = v / t;
        let s = if s.is_finite() {
            s
        } else if v > 0.0 {
            f32::MAX
        } else {
            f32::MIN
        };
        if s > mx {
            mx = s;
        }
        scaled.push(s);
    }
    if !mx.is_finite() {
        return Err("sampling: no finite logits available (all tokens masked or non-finite)".into());
    }
    let mut norm = 0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &v in &scaled {
        if v.is_finite() {
            let d = v as f64 - mx as f64;
            let e = if d < -745.0 { 0.0 } else { d.exp() };
            norm += e;
            probs.push(e as f32);
        } else {
            probs.push(0.0);
        }
    }
    if !(norm > 0.0) || !norm.is_finite() {
        return Err("sampling: degenerate logits distribution".into());
    }
    for p in probs.iter_mut() {
        *p = (*p as f64 / norm) as f32;
    }
    if min_p > 0.0 {
        let mut pmax = 0.0f32;
        for &p in &probs {
            if p > pmax {
                pmax = p;
            }
        }
        let thresh = min_p * pmax;
        for p in probs.iter_mut() {
            if *p < thresh {
                *p = 0.0;
            }
        }
    }
    let mut cand: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0 && p.is_finite())
        .map(|(i, &p)| (i as u32, p))
        .collect();
    cand.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    if top_k > 0 && cand.len() > top_k {
        cand.truncate(top_k);
    }
    if top_p > 0.0 && top_p < 1.0 && !cand.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cand {
            keep += 1;
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        cand.truncate(keep.max(1));
    }
    let sum: f64 = cand.iter().map(|&(_, p)| p as f64).sum();
    if cand.is_empty() || !(sum > 0.0) || !sum.is_finite() {
        return Err("sampling: empty truncated candidate distribution".into());
    }
    for x in cand.iter_mut() {
        x.1 = (x.1 as f64 / sum) as f32;
    }
    Ok(cand)
}

fn logprob_of(cand: &[(u32, f32)], chosen: u32, top_n: usize) -> TokenLogprob {
    let logprob = cand
        .iter()
        .find(|&&(id, _)| id == chosen)
        .map(|&(_, p)| (p as f64).ln() as f32)
        .unwrap_or(f32::NEG_INFINITY);
    let top = cand
        .iter()
        .take(top_n)
        .map(|&(id, p)| (id, (p as f64).ln() as f32))
        .collect();
    TokenLogprob { logprob, top }
}

/// Sample one token on the host, applying repetition/presence/frequency penalties, logit_bias,
/// the active JSON-schema mask, temperature scaling, min_p/top_k/top_p truncation, and (when
/// requested) reporting the sampled token's logprob plus the top-N alternatives.
///
/// Denoising order (matching the rest of the repo): penalties -> logit_bias -> schema mask
/// (-inf for disallowed) -> temperature -> softmax -> min_p -> top_k -> top_p -> renormalize.
/// Logprobs are natural logs of the final *sampled* (post-temperature, post-truncation,
/// renormalized) distribution. For greedy requests (`temperature <= 0`) the chosen token is the
/// argmax, while reported logprobs use the T=1 truncated distribution (documented fallback; a
/// true point mass would make every logprob 0).
#[inline(always)]
fn fast_exp_nonpos(d: f32) -> f32 {
    if d < -87.0 {
        return 0.0;
    }
    const LOG2E: f32 = 1.4426950408889634;
    let x = d * LOG2E;
    let n = x.floor();
    let f = x - n;
    let p = 1.0
        + f * (0.69314718
            + f * (0.24022651
                + f * (0.05550411
                    + f * (0.009618129
                        + f * (0.001333356 + f * 0.00015404)))));
    let bits = ((n as i32 + 127) << 23) as u32;
    p * f32::from_bits(bits)
}

fn sample_token_fast_uniform(
    logits: &[f32],
    temperature: f32,
    min_p: f32,
    rng: &mut Rng,
) -> Result<u32, String> {
    // Common decode path: temperature > 0, no penalties/bias/schema/logprobs, no
    // top_k/top_p truncation (min_p is applied by thresholding, which does not need
    // the whole 262k vocabulary sorted). Avoid cloning logits, avoid f64 exp, and
    // avoid sorting all 262,144 probabilities (the old generic path dominated
    // temp>0 decode latency).
    let inv_t = 1.0f32 / temperature;
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let s = v * inv_t;
            if s > mx {
                mx = s;
            }
        }
    }
    if !mx.is_finite() {
        return Err("sampling: no finite logits available (all tokens masked or non-finite)".into());
    }
    let mut exps: Vec<f32> = Vec::with_capacity(logits.len());
    let mut max_e = 0.0f32;
    for &v in logits {
        let e = if v.is_finite() {
            let d = v * inv_t - mx;
            if d < -104.0 { 0.0f32 } else { fast_exp_nonpos(d) }
        } else {
            0.0f32
        };
        if e > max_e {
            max_e = e;
        }
        exps.push(e);
    }
    if !(max_e > 0.0) || !max_e.is_finite() {
        return Err("sampling: degenerate logits distribution".into());
    }
    let thresh = if min_p > 0.0 { min_p * max_e } else { 0.0f32 };
    let mut sum = 0.0f64;
    for &e in &exps {
        if e >= thresh {
            sum += e as f64;
        }
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return Err("sampling: empty truncated candidate distribution".into());
    }
    let r = rng.next_f32() as f64 * sum;
    let mut acc = 0.0f64;
    let mut tok = 0u32;
    for (i, &e) in exps.iter().enumerate() {
        if e >= thresh {
            acc += e as f64;
            tok = i as u32;
            if r <= acc {
                break;
            }
        }
    }
    Ok(tok)
}

fn sample_token_ext(
    logits: &[f32],
    params: &SamplingParams,
    extra: &ExtraSample,
    prompt_tokens: &[u32],
    generated: &[u32],
    schema: Option<&SchemaGuard>,
    logprobs_top: Option<usize>,
    rng: &mut Rng,
) -> Result<(u32, Option<TokenLogprob>), String> {
    let need_counts = params.presence_penalty != 0.0
        || params.frequency_penalty != 0.0
        || (extra.repetition_penalty - 1.0).abs() >= 1e-6;
    let fast_uniform = params.temperature > 0.0
        && !need_counts
        && extra.logit_bias.is_empty()
        && schema.is_none()
        && logprobs_top.is_none()
        && params.top_k <= 0
        && !(params.top_p > 0.0 && params.top_p < 1.0);
    if fast_uniform {
        return Ok((
            sample_token_fast_uniform(logits, params.temperature, params.min_p, rng)?,
            None,
        ));
    }
    let mut l = logits.to_vec();
    if need_counts {
        let mut counts = HashMap::<u32, u32>::new();
        for &t in prompt_tokens.iter().chain(generated.iter()) {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (tok, cnt) in counts {
            let idx = tok as usize;
            if idx >= l.len() || !l[idx].is_finite() {
                continue;
            }
            if (extra.repetition_penalty - 1.0).abs() >= 1e-6 {
                let rp = extra.repetition_penalty;
                if l[idx] > 0.0 {
                    l[idx] /= rp;
                } else {
                    l[idx] *= rp;
                }
            }
            if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
                l[idx] -= params.presence_penalty + params.frequency_penalty * cnt as f32;
            }
        }
    }
    for &(id, bias) in &extra.logit_bias {
        let idx = id as usize;
        if idx < l.len() && l[idx].is_finite() {
            l[idx] += bias;
        }
    }
    if let Some(g) = schema {
        if let Some(bits) = g.allowed_bitset() {
            for (i, lg) in l.iter_mut().enumerate() {
                let w = i >> 5;
                let allowed = bits
                    .get(w)
                    .map_or(false, |&word| ((word >> (i & 31)) & 1) != 0);
                if !allowed {
                    *lg = f32::NEG_INFINITY;
                }
            }
        }
    }
    if params.temperature <= 0.0 {
        let tok = argmax_finite(&l)
            .ok_or_else(|| "sampling: no finite logits available after masking".to_string())?;
        let lp = match logprobs_top {
            Some(k) => {
                let cand = truncated_distribution(
                    &l,
                    1.0,
                    params.min_p,
                    params.top_k,
                    params.top_p,
                )?;
                Some(logprob_of(&cand, tok, k))
            }
            None => None,
        };
        return Ok((tok, lp));
    }
    let cand = truncated_distribution(
        &l,
        params.temperature,
        params.min_p,
        params.top_k,
        params.top_p,
    )?;
    let r = rng.next_f32() as f64;
    let mut acc = 0.0f64;
    let mut tok = cand[0].0;
    for &(id, p) in &cand {
        acc += p as f64;
        if r <= acc {
            tok = id;
            break;
        }
        tok = id;
    }
    let lp = logprobs_top.map(|k| logprob_of(&cand, tok, k));
    Ok((tok, lp))
}

// ---------------------------------------------------------------------------
// Generation specs/events and shared sampling helpers (slot engine)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GenSpec {
    prompt_ids: Vec<u32>,
    /// Preprocessed Pixtral images for a multimodal prompt (empty for text-only).
    images: Arc<Vec<ImageInput>>,
    max_tokens: usize,
    sampling: SamplingParams,
    extra: ExtraSample,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    schema: Option<Arc<SchemaMask>>,
    logprobs: Option<usize>,
    /// true for chat (split `[THINK]...[/THINK]` into reasoning/content); false for raw
    /// /v1/completions (all visible text is completion text).
    parse_channels: bool,
    /// Mirrors chonkengine `preserve_special = uses_tools || has_tool_history`.
    preserve_special: bool,
    /// Offered tools active (`tool_choice` != none); permits [TOOL_CALLS]/[ARGS]/[CALL_ID]
    /// control tokens when special preservation is otherwise off.
    tools_active: bool,
    /// Per-request thinking budget cap from `thinking_token_budget` (None = unlimited).
    think_budget_cap: Option<usize>,
    /// Shared streaming-loop detector config (window, min reps) from `--loop-detect`.
    loop_detect: Option<(usize, usize)>,
}

enum GenEvent {
    Reasoning(String),
    Content {
        text: String,
        logprobs: Vec<LogprobEntry>,
        start_byte: usize,
    },
}

struct GenSummary {
    content: String,
    reasoning: String,
    finish: String,
    completion_tokens: usize,
    content_logprobs: Vec<LogprobEntry>,
    generated: Vec<u32>,
    /// True when a configured stop string truncated the reply (as opposed to a stop token or
    /// token budget). Used by streaming tool-call decoding to suppress a truncated raw tool
    /// region after a stop string.
    stopped_by_string: bool,
    /// `loop_detected` when the shared streaming loop detector ended the reply.
    stop_reason: Option<String>,
    /// Wall-clock time the first output token was accepted (for shared request metrics).
    first_token: Option<Instant>,
}

#[derive(Clone, Debug)]
struct LpRecord {
    start: usize,
    end: usize,
    token: u32,
    bytes: Vec<u8>,
    lp: TokenLogprob,
}

fn utf8_take(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let n = e.valid_up_to();
                if n > 0 {
                    out.push_str(&String::from_utf8_lossy(&buf[..n]));
                    buf.drain(..n);
                    continue;
                }
                if let Some(errlen) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..errlen);
                    continue;
                }
                break;
            }
        }
    }
    out
}

fn find_stop(content: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| content.find(s.as_str())).min()
}

/// Keep the tokens that overlap a final content length; tokens straddling a stop-string cut are
/// clipped to the emitted bytes so their logprob entry describes the emitted part.
fn clip_lp_records(records: &mut Vec<LpRecord>, final_len: usize) {
    let mut kept = Vec::with_capacity(records.len());
    for mut r in records.drain(..) {
        if r.start < final_len {
            if r.end > final_len {
                let max_bytes = final_len - r.start;
                if r.bytes.len() > max_bytes {
                    r.bytes.truncate(max_bytes);
                }
                r.end = final_len;
            }
            kept.push(r);
        }
    }
    *records = kept;
}

/// Emit `content[emitted..target]` (snapped to a char boundary) together with any logprob
/// entries whose content bytes have now been emitted.
fn emit_content_to(
    content: &str,
    emitted: &mut usize,
    target: usize,
    records: &[LpRecord],
    cursor: &mut usize,
    emit: &mut dyn FnMut(GenEvent),
) {
    let mut target = target.min(content.len());
    while target > *emitted && !content.is_char_boundary(target) {
        target -= 1;
    }
    if target <= *emitted {
        return;
    }
    let start_byte = *emitted;
    let text = content[start_byte..target].to_string();
    let mut logprobs = Vec::new();
    while *cursor < records.len() {
        let r = &records[*cursor];
        if r.end <= target {
            logprobs.push(LogprobEntry {
                token_id: r.token,
                bytes: r.bytes.clone(),
                logprob: r.lp.logprob,
                top: r.lp.top.clone(),
                start_byte: r.start,
            });
            *cursor += 1;
        } else {
            break;
        }
    }
    emit(GenEvent::Content { text, logprobs, start_byte });
    *emitted = target;
}

/// Eligibility for the slot engine's MTP speculative path (greedy when
/// `temperature <= 0`, stochastic otherwise). Stochastic speculative decoding
/// supports `min_p` but requires `top_k`/`top_p` at defaults (dense target and
/// draft distributions need no sorted truncation); ineligible requests use
/// plain per-slot decode with the standard sampler.
fn spec_mtp_eligible(spec: &GenSpec, mtp_available: bool) -> bool {
    // A request with `thinking_token_budget` runs plain decode so the shared budget filter
    // sees every emitted token in order (speculative batches would be committed before the
    // forced `[/THINK]` replacement can change them).
    if spec.think_budget_cap.is_some() {
        return false;
    }
    let base = spec.sampling.presence_penalty == 0.0
        && spec.sampling.frequency_penalty == 0.0
        && spec.extra.is_default()
        && spec.schema.is_none()
        && spec.logprobs.is_none()
        && mtp_available;
    if !base {
        return false;
    }
    if spec.sampling.temperature <= 0.0 {
        true
    } else {
        spec.sampling.top_k <= 0 && !(spec.sampling.top_p > 0.0 && spec.sampling.top_p < 1.0)
    }
}

fn mtp_depth() -> usize {
    crate::mistral5::opt_var("MISTRAL5_MTP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
        .clamp(1, 3)
}

/// Stochastic MTP draft depth (temperature > 0). Two drafts is the sweet spot for
/// low-acceptance prose: the third draft+verify row costs more than its expected
/// recovery (measured +10-20% temp=1 prose vs depth 3); greedy keeps `mtp_depth()`.
fn stochastic_mtp_depth() -> usize {
    crate::mistral5::opt_var("MISTRAL5_STOCHASTIC_MTP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .clamp(1, 3)
}

fn env_flag_enabled(name: &str) -> bool {
    crate::mistral5::opt_bool(name, true)
}

/// Greedy MTP verification is exact argmax, so adaptive draft depth does not
/// change outputs. Single-stream latency prefers depth 3; with multiple MTP
/// slots the extra verify rows cost bandwidth, so drop to depth 1 (default).
/// Stochastic requests keep a fixed depth to preserve seeded RNG-sequence parity.
fn greedy_mtp_depth_for_slots(mtp_slots: usize) -> usize {
    let base = mtp_depth();
    if !env_flag_enabled("MISTRAL5_MTP_ADAPTIVE") || base <= 1 {
        return base;
    }
    let threshold = crate::mistral5::opt_var("MISTRAL5_MTP_GREEDY_CONC_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1);
    if mtp_slots >= threshold {
        crate::mistral5::opt_var("MISTRAL5_MTP_GREEDY_CONC_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, base)
    } else {
        base
    }
}

/// Draft temperature scale applied to stochastic MTP drafts
/// (`MISTRAL5_DRAFT_TEMP_FACTOR`, default 0.7).
fn draft_temp_factor() -> f32 {
    crate::mistral5::opt_var("MISTRAL5_DRAFT_TEMP_FACTOR")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.7)
}

/// Per-request dynamic MTP draft depth (ChonkEngine patch-2 thresholds).
/// Keeps an EMA of accepted/(accepted+1) draft trials and moves depth 1..3:
/// starts at stochastic_mtp_depth()/greedy depth, drops to 1 when prose-like
/// acceptance is low, rises to 2/3 when acceptance is high. Disable with
/// `MISTRAL5_DYN_MTP=0` (fixed depth / greedy slot policy).
fn dyn_mtp_enabled() -> bool {
    env_flag_enabled("MISTRAL5_DYN_MTP")
}

fn dyn_mtp_threshold(name: &str, default: f32) -> f32 {
    crate::mistral5::opt_var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn next_dynamic_mtp_depth(cur: usize, p_ema: f32) -> usize {
    let drop1 = dyn_mtp_threshold("MISTRAL5_DYN_DROP1", 0.44);
    let rise2 = dyn_mtp_threshold("MISTRAL5_DYN_RISE2", 0.50);
    let rise3 = dyn_mtp_threshold("MISTRAL5_DYN_RISE3", 0.68);
    let drop2 = dyn_mtp_threshold("MISTRAL5_DYN_DROP2", 0.60);
    let mut d = cur.clamp(1, 3);
    if d == 1 && p_ema > rise2 {
        d = 2;
    } else if d == 2 && p_ema < drop1 {
        d = 1;
    } else if d == 2 && p_ema > rise3 {
        d = 3;
    } else if d == 3 && p_ema < drop2 {
        d = 2;
    }
    d
}

// ---------------------------------------------------------------------------
// Scheduler worker + request submission helpers
// ---------------------------------------------------------------------------

impl TaskKind {
    fn send_started(&mut self, cancel: &CancelToken) {
        match self {
            TaskKind::Single { started, .. } => {
                if let Some(s) = started.take() {
                    let _ = s.send(());
                }
            }
            TaskKind::Stream { tx } => {
                if tx.send(WorkerMsg::Started).is_err() {
                    cancel.cancel();
                }
            }
        }
    }

    fn emit(&mut self, ev: GenEvent, cancel: &CancelToken) {
        if let TaskKind::Stream { tx } = self {
            if cancel.is_cancelled() {
                return;
            }
            if tx.send(WorkerMsg::Event(ev)).is_err() {
                cancel.cancel();
            }
        }
    }

    fn complete(self, res: Result<GenSummary, GenFailure>, _cancel: &CancelToken) {
        match self {
            TaskKind::Single { done, .. } => {
                if let Some(d) = done {
                    let _ = d.send(res);
                }
            }
            TaskKind::Stream { tx } => {
                let _ = tx.send(WorkerMsg::Done(res));
            }
        }
    }
}

/// Scheduler worker: the single owner of model execution. Every admitted job runs through
/// the continuous-batching slot engine (`run_batched_jobs`), which handles per-slot prefix
/// cache, per-slot MTP speculative decode for eligible requests packed together with plain
/// decode for the rest, and per-request Pixtral vision prefills inside slots. `max_batch=1`
/// simply runs one slot; the same admission, queue timeout, cancellation and output paths
/// apply at every batch size.
struct WorkerAliveGuard(Arc<AtomicBool>);

impl Drop for WorkerAliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

fn scheduler_worker_loop(
    sched: Arc<Scheduler<GenerationTask>>,
    model: Arc<Mutex<Mistral5Model>>,
    tok: Arc<TekkenTokenizer>,
    alive: Arc<AtomicBool>,
) {
    crate::cpu_affinity::pin_worker();
    alive.store(true, Ordering::Relaxed);
    let _alive_guard = WorkerAliveGuard(alive);
    let cfg = sched.config().clone();
    let max_batch = cfg.max_batch.max(1);
    let batch_window = if max_batch > 1 {
        let ms = crate::mistral5::opt_usize("MISTRAL5_BATCH_WINDOW_MS", 2)
            .min(50) as u64;
        Duration::from_millis(ms)
    } else {
        Duration::ZERO
    };
    loop {
        let mut jobs = sched.next_jobs(max_batch);
        if jobs.is_empty() {
            break; // scheduler closed
        }
        if max_batch > 1 && jobs.len() < max_batch && !batch_window.is_zero() {
            let deadline = Instant::now() + batch_window;
            while jobs.len() < max_batch {
                let more = sched.try_next_jobs(max_batch - jobs.len());
                if !more.is_empty() {
                    jobs.extend(more);
                    continue;
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        if let Some(d) = cfg.generation_timeout {
            for j in jobs.iter() {
                j.cancel.set_deadline_in(d);
            }
        }
        run_batched_jobs(&sched, &model, &tok, jobs);
    }
}

/// Cancels the request token when dropped: an aborted streaming body / dropped handler
/// future (client disconnect) drops this guard and promptly stops queued or running work.
struct CancelOnDrop(Option<CancelToken>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            t.cancel();
        }
    }
}

/// Failure reported by a scheduled generation task itself (worker closure -> handler).
#[derive(Debug)]
enum GenFailure {
    Cancelled,
    QueueTimeout,
    Timeout,
    Error(String),
}

/// Failure returned to the HTTP handler for a non-streaming scheduled choice.
#[derive(Debug)]
enum WaitError {
    QueueFull,
    Closed,
    Cancelled,
    QueueTimeout,
    GenerationTimeout,
    Error(String),
}

fn make_single_task(
    spec: GenSpec,
    started: tokio::sync::oneshot::Sender<()>,
    done: tokio::sync::oneshot::Sender<Result<GenSummary, GenFailure>>,
) -> GenerationTask {
    GenerationTask {
        spec,
        kind: TaskKind::Single {
            started: Some(started),
            done: Some(done),
        },
    }
}

/// Messages from a streaming generation task to its per-request coordinator thread.
enum WorkerMsg {
    /// Sent as the first action of the task (job admitted and about to generate).
    Started,
    Event(GenEvent),
    Done(Result<GenSummary, GenFailure>),
}

struct StreamChoice {
    rx: std::sync::mpsc::Receiver<WorkerMsg>,
    submit_time: Instant,
}

fn make_stream_task(spec: GenSpec, tx: std::sync::mpsc::SyncSender<WorkerMsg>) -> GenerationTask {
    GenerationTask {
        spec,
        kind: TaskKind::Stream { tx },
    }
}

// ---------------------------------------------------------------------------
// Continuous-batching slot engine (the only generation path; max_batch=1 = one slot)
// ---------------------------------------------------------------------------

/// Shared per-sequence generation state machine for the slot engine: greedy/sampling,
/// stops, JSON schema, reason/content channel split, streaming deltas and logprob records.
/// Used for plain decode and MTP licensed tokens alike; there is no separate single-sequence
/// output loop.
struct GenState {
    rng: Rng,
    schema_guard: Option<SchemaGuard>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    stop_reason: Option<String>,
    first_token: Option<Instant>,
    generated: Vec<u32>,
    in_think: bool,
    reasoning: String,
    reason_buf: Vec<u8>,
    content: String,
    content_buf: Vec<u8>,
    emitted: usize,
    finish: String,
    holdback: usize,
    stopped: bool,
    stopped_by_string: bool,
    logprobs_enabled: bool,
    lp_records: Vec<LpRecord>,
    lp_cursor: usize,
    done: bool,
}

impl GenState {
    fn new(spec: &GenSpec) -> Self {
        // Seed derivation: explicit seed wins, otherwise wall-clock nanos for
        // sampling and 42 for greedy (whose RNG is unused by deterministic samplers).
        let default_seed = if spec.sampling.temperature > 0.0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        } else {
            42
        };
        let seed = spec.sampling.seed.unwrap_or(default_seed);
        let think_budget = spec.think_budget_cap.map(|budget| {
            crate::think_budget::ThinkBudget::new(
                budget,
                mistral_think_markers(),
                &spec.prompt_ids,
            )
        });
        Self {
            rng: Rng::new(seed),
            schema_guard: spec.schema.clone().map(SchemaGuard::new),
            think_budget,
            loop_det: spec
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r)),
            stop_reason: None,
            first_token: None,
            generated: Vec::new(),
            in_think: false,
            reasoning: String::new(),
            reason_buf: Vec::new(),
            content: String::new(),
            content_buf: Vec::new(),
            emitted: 0,
            finish: "length".to_string(),
            holdback: spec.stops.iter().map(|s| s.len()).max().unwrap_or(0),
            stopped: false,
            stopped_by_string: false,
            logprobs_enabled: spec.logprobs.is_some(),
            lp_records: Vec::new(),
            lp_cursor: 0,
            done: false,
        }
    }

    fn sample_and_process(
        &mut self,
        logits: &[f32],
        spec: &GenSpec,
        tok: &TekkenTokenizer,
        emit: &mut dyn FnMut(GenEvent),
    ) -> Result<(), String> {
        let (id, token_lp) = sample_token_ext(
            logits,
            &spec.sampling,
            &spec.extra,
            &spec.prompt_ids,
            &self.generated,
            self.schema_guard.as_ref(),
            spec.logprobs,
            &mut self.rng,
        )?;
        self.process_sampled_token(id, token_lp, spec, tok, emit)
    }

    /// Process one already-sampled token (used by both plain sampling and the
    /// MTP verify path, which produces a batch of licensed tokens per round).
    fn process_sampled_token(
        &mut self,
        id: u32,
        token_lp: Option<TokenLogprob>,
        spec: &GenSpec,
        tok: &TekkenTokenizer,
        emit: &mut dyn FnMut(GenEvent),
    ) -> Result<(), String> {
        let id = crate::think_budget::filter_tok(&mut self.think_budget, id);
        if spec.stop_ids.contains(&id) {
            self.finish = "stop".to_string();
            self.done = true;
            return Ok(());
        }
        let mut schema_step: Option<SchemaStep> = None;
        if let Some(g) = self.schema_guard.as_mut() {
            let step = g.step(id);
            if step == SchemaStep::Invalid {
                eprintln!("[mistral5] json_schema dead-end on token {id}; stopping the reply");
                self.finish = "stop".to_string();
                self.stopped = true;
                self.done = true;
                return Ok(());
            }
            schema_step = Some(step);
        }
        if let Some(ld) = self.loop_det.as_mut() {
            if ld.feed(id) {
                if let Some(period) = ld.period() {
                    eprintln!(
                        "[mistral5] loop_detected: stopped after {} tokens (period={period})",
                        ld.total()
                    );
                }
                self.finish = "stop".to_string();
                self.stopped = true;
                self.stop_reason = Some("loop_detected".to_string());
                self.done = true;
                return Ok(());
            }
        }
        self.generated.push(id);
        if self.first_token.is_none() {
            self.first_token = Some(Instant::now());
        }
        let mut hit_content_stop = false;
        if spec.parse_channels && id == TOK_BEGIN_THINK {
            self.in_think = true;
        } else if spec.parse_channels && id == TOK_END_THINK {
            self.in_think = false;
            let s = utf8_take(&mut self.reason_buf);
            if !s.is_empty() {
                self.reasoning.push_str(&s);
                emit(GenEvent::Reasoning(s));
            }
        } else if tok.is_special(id) && tok.is_control(id) && !matches!(id, 9 | 32 | 33) {
            // hidden control token
        } else {
            let bytes = tok.decode_bytes(&[id], false);
            if spec.parse_channels && self.in_think {
                self.reason_buf.extend_from_slice(&bytes);
                let s = utf8_take(&mut self.reason_buf);
                if !s.is_empty() {
                    self.reasoning.push_str(&s);
                    emit(GenEvent::Reasoning(s));
                }
            } else {
                let before = self.content.len();
                self.content_buf.extend_from_slice(&bytes);
                let s = utf8_take(&mut self.content_buf);
                self.content.push_str(&s);
                if self.logprobs_enabled && !bytes.is_empty() {
                    if let Some(lp) = &token_lp {
                        self.lp_records.push(LpRecord {
                            start: before,
                            end: self.content.len(),
                            token: id,
                            bytes: bytes.clone(),
                            lp: lp.clone(),
                        });
                    }
                }
                if let Some(pos) = find_stop(&self.content, &spec.stops) {
                    let mpos = pos;
                    clip_lp_records(&mut self.lp_records, mpos);
                    emit_content_to(
                        &self.content,
                        &mut self.emitted,
                        mpos,
                        &self.lp_records,
                        &mut self.lp_cursor,
                        emit,
                    );
                    self.content.truncate(mpos);
                    self.finish = "stop".to_string();
                    self.stopped = true;
                    self.stopped_by_string = true;
                    hit_content_stop = true;
                }
                if !hit_content_stop {
                    if !spec.stops.is_empty() && self.content.len() > self.emitted {
                        let target = self.content.len().saturating_sub(self.holdback).max(self.emitted);
                        emit_content_to(
                            &self.content,
                            &mut self.emitted,
                            target,
                            &self.lp_records,
                            &mut self.lp_cursor,
                            emit,
                        );
                    } else if self.content.len() > self.emitted {
                        let target = self.content.len();
                        emit_content_to(
                            &self.content,
                            &mut self.emitted,
                            target,
                            &self.lp_records,
                            &mut self.lp_cursor,
                            emit,
                        );
                    }
                }
            }
        }
        if hit_content_stop {
            self.done = true;
            return Ok(());
        }
        if matches!(schema_step, Some(SchemaStep::Complete)) {
            self.finish = "stop".to_string();
            self.stopped = true;
            self.done = true;
            return Ok(());
        }
        if self.generated.len() >= spec.max_tokens {
            self.finish = "length".to_string();
            self.done = true;
        }
        Ok(())
    }

    fn finish_summary(
        &mut self,
        spec: &GenSpec,
        emit: &mut dyn FnMut(GenEvent),
    ) -> GenSummary {
        let s = utf8_take(&mut self.reason_buf);
        if !s.is_empty() {
            self.reasoning.push_str(&s);
            emit(GenEvent::Reasoning(s));
        }
        if !self.stopped {
            let s = utf8_take(&mut self.content_buf);
            if !s.is_empty() {
                self.content.push_str(&s);
            }
            if let Some(pos) = find_stop(&self.content, &spec.stops) {
                clip_lp_records(&mut self.lp_records, pos);
                emit_content_to(
                    &self.content,
                    &mut self.emitted,
                    pos,
                    &self.lp_records,
                    &mut self.lp_cursor,
                    emit,
                );
                self.content.truncate(pos);
                self.finish = "stop".to_string();
                self.stopped_by_string = true;
            }
        } else {
            self.content_buf.clear();
        }
        if self.emitted < self.content.len() {
            let target = self.content.len();
            emit_content_to(
                &self.content,
                &mut self.emitted,
                target,
                &self.lp_records,
                &mut self.lp_cursor,
                emit,
            );
        }
        let content_logprobs: Vec<LogprobEntry> = self
            .lp_records
            .iter()
            .take(self.lp_cursor)
            .map(|r| LogprobEntry {
                token_id: r.token,
                bytes: r.bytes.clone(),
                logprob: r.lp.logprob,
                top: r.lp.top.clone(),
                start_byte: r.start,
            })
            .collect();
        GenSummary {
            content: self.content.clone(),
            reasoning: self.reasoning.clone(),
            finish: self.finish.clone(),
            completion_tokens: self.generated.len(),
            content_logprobs,
            generated: self.generated.clone(),
            stopped_by_string: self.stopped_by_string,
            stop_reason: self.stop_reason.clone(),
            first_token: self.first_token,
        }
    }
}

/// Mistral 5 `[THINK]` / `[/THINK]` control-token markers for the shared thinking budget.
fn mistral_think_markers() -> crate::think_budget::Markers {
    crate::think_budget::Markers {
        start: vec![TOK_BEGIN_THINK],
        end: vec![TOK_END_THINK],
        force: vec![TOK_END_THINK],
    }
}

fn empty_summary() -> GenSummary {
    GenSummary {
        content: String::new(),
        reasoning: String::new(),
        finish: "length".to_string(),
        completion_tokens: 0,
        content_logprobs: Vec::new(),
        generated: Vec::new(),
        stopped_by_string: false,
        stop_reason: None,
        first_token: None,
    }
}

struct SlotMtpState {
    anchor: u32,
    drafts: Vec<u32>,
    depth: usize,
    stochastic: bool,
    /// Rolling per-request draft acceptance estimate for dynamic MTP depth.
    p_ema: f32,
    /// Current verify base position (next unprocessed token = slot cur_pos).
    base: usize,
}

struct BatchJob {
    guard: ActiveJob<GenerationTask>,
    cancel: CancelToken,
    spec: GenSpec,
    kind: TaskKind,
    slot: usize,
    choice: GenState,
    pending_token: u32,
    mtp: Option<SlotMtpState>,
    max_seq: usize,
}

fn finish_batch_job(
    model: &Arc<Mutex<Mistral5Model>>,
    job: BatchJob,
    res: Result<GenSummary, GenFailure>,
) {
    let BatchJob {
        guard,
        cancel,
        kind,
        slot,
        ..
    } = job;
    if let Ok(mut m) = model.lock() {
        if let Err(e) = m.free_slot(slot) {
            eprintln!("[mistral5] batch free_slot({slot}) failed: {e:#}");
        }
    }
    kind.complete(res, &cancel);
    drop(guard);
}

fn reason_to_failure(r: CancelReason) -> GenFailure {
    match r {
        CancelReason::Cancelled => GenFailure::Cancelled,
        CancelReason::Timeout => GenFailure::Timeout,
    }
}

fn run_batched_jobs(
    sched: &Arc<Scheduler<GenerationTask>>,
    model: &Arc<Mutex<Mistral5Model>>,
    tok: &Arc<TekkenTokenizer>,
    mut incoming: Vec<ActiveJob<GenerationTask>>,
) {
    let cfg = sched.config().clone();
    let mut active: Vec<BatchJob> = Vec::new();
    let mut pending_prefill: Vec<(ActiveJob<GenerationTask>, CancelToken, GenSpec, TaskKind, usize)> = Vec::new();

    'batch: loop {
        // Pull newly queued requests into free active slots (non-blocking).
        incoming.extend(sched.try_next_jobs(cfg.max_batch));

        let newly = std::mem::take(&mut incoming);
        for mut guard in newly {
            let cancel = guard.cancel.clone();
            if let Some(d) = cfg.generation_timeout {
                cancel.set_deadline_in(d);
            }
            let task = guard.take_payload();
            let GenerationTask { spec, mut kind } = task;
            kind.send_started(&cancel);
            if cancel.is_cancelled() {
                kind.complete(Err(GenFailure::Cancelled), &cancel);
                drop(guard);
                continue;
            }
            if spec.max_tokens == 0 {
                kind.complete(Ok(empty_summary()), &cancel);
                drop(guard);
                continue;
            }
            if spec.prompt_ids.is_empty() {
                kind.complete(Err(GenFailure::Error("prompt must not be empty".to_string())), &cancel);
                drop(guard);
                continue;
            }
            // Allocate a slot on both ranks deterministically: the head picks the lowest free
            // slot id and announces it via SlotForward; the node creates it lazily during
            // SlotForward prefill.
            let slot_res = model.lock().map_err(|_| anyhow!("model mutex poisoned")).and_then(|mut m| m.alloc_slot());
            match slot_res {
                Ok(slot) => pending_prefill.push((guard, cancel, spec, kind, slot)),
                Err(e) => {
                    kind.complete(Err(GenFailure::Error(format!("batch alloc_slot: {e:#}"))), &cancel);
                    drop(guard);
                }
            }
        }

        // Prefill newly admitted text jobs sequentially, then enqueue them for decode.
        let prefill = std::mem::take(&mut pending_prefill);
        for (guard, cancel, spec, mut kind, slot) in prefill {
            if let Err(reason) = cancel.check() {
                kind.complete(Err(reason_to_failure(reason)), &cancel);
                if let Ok(mut m) = model.lock() {
                    let _ = m.free_slot(slot);
                }
                drop(guard);
                continue;
            }
            let greedy_slots_hint = active.len() + 1;
            let prefill_res: Result<(GenState, Option<SlotMtpState>, usize), String> = (|| {
                let mut m = model
                    .lock()
                    .map_err(|_| "model mutex poisoned".to_string())?;
                m.prefill_slot_with_images(slot, &spec.prompt_ids, spec.images.as_slice(), true)
                    .map_err(|e| format!("batch prefill_slot: {e:#}"))?;
                let logits = m
                    .read_logits()
                    .map_err(|e| format!("batch read_logits: {e:#}"))?;
                let max_seq = m.max_seq;
                let mut choice = GenState::new(&spec);
                choice
                    .sample_and_process(&logits, &spec, tok, &mut |ev| kind.emit(ev, &cancel))
                    .map_err(|e| format!("batch sampling: {e}"))?;
                let mut mtp_state = None;
                if !choice.done && spec_mtp_eligible(&spec, m.mtp_available()) {
                    let first_id = *choice
                        .generated
                        .last()
                        .ok_or_else(|| "batch mtp: sampled token missing".to_string())?;
                    let stochastic = spec.sampling.temperature > 0.0;
                    let depth = if stochastic {
                        stochastic_mtp_depth()
                    } else {
                        greedy_mtp_depth_for_slots(greedy_slots_hint)
                    };
                    m.slot_warm_prompt(slot, &spec.prompt_ids)
                        .map_err(|e| format!("batch slot_warm_prompt: {e:#}"))?;
                    let base = m
                        .slot_pos(slot)
                        .map_err(|e| format!("batch slot_pos: {e:#}"))?;
                    let drafts = if stochastic {
                        let draft_temp_factor = draft_temp_factor();
                        let draft_inv_temp = 1.0f32 / (spec.sampling.temperature * draft_temp_factor);
                        let min_p = spec.sampling.min_p;
                        m.slot_mtp_commit_and_draft_sampled_gpu(
                            slot,
                            base.saturating_sub(1),
                            &[first_id],
                            depth,
                            draft_inv_temp,
                            min_p,
                            &mut choice.rng,
                        )
                        .map_err(|e| format!("batch slot mtp draft: {e:#}"))?
                    } else {
                        m.slot_mtp_commit_and_draft(
                            slot,
                            base.saturating_sub(1),
                            &[first_id],
                            depth,
                        )
                        .map_err(|e| format!("batch slot mtp draft: {e:#}"))?
                    };
                    mtp_state = Some(SlotMtpState {
                        anchor: first_id,
                        drafts,
                        depth,
                        stochastic,
                        p_ema: 0.5,
                        base,
                    });
                }
                Ok((choice, mtp_state, max_seq))
            })();
            if let Err(reason) = cancel.check() {
                if let Ok(mut m) = model.lock() {
                    let _ = m.free_slot(slot);
                }
                kind.complete(Err(reason_to_failure(reason)), &cancel);
                drop(guard);
                continue;
            }
            match prefill_res {
                Ok((mut choice, _mtp, _max_seq)) if choice.done => {
                    let summary = choice.finish_summary(&spec, &mut |ev| kind.emit(ev, &cancel));
                    if let Ok(mut m) = model.lock() {
                        if let Err(e) = m.free_slot(slot) {
                            eprintln!("[mistral5] batch free_slot({slot}) failed: {e:#}");
                        }
                    }
                    kind.complete(Ok(summary), &cancel);
                    drop(guard);
                }
                Ok((choice, mtp, max_seq)) => {
                    let pending_token = *choice.generated.last().expect("non-done choice has a token");
                    active.push(BatchJob {
                        guard,
                        cancel,
                        spec,
                        kind,
                        slot,
                        choice,
                        pending_token,
                        mtp,
                        max_seq,
                    });
                }
                Err(msg) => {
                    if let Ok(mut m) = model.lock() {
                        let _ = m.free_slot(slot);
                    }
                    kind.complete(Err(GenFailure::Error(msg)), &cancel);
                    drop(guard);
                }
            }
        }

        // Drop cancelled/timed-out active jobs at decode boundaries (never mid-collective).
        let mut idx = 0usize;
        while idx < active.len() {
            if let Err(reason) = active[idx].cancel.check() {
                let job = active.remove(idx);
                finish_batch_job(model, job, Err(reason_to_failure(reason)));
            } else {
                idx += 1;
            }
        }

        if active.is_empty() {
            break;
        }

        let round_t0 = std::time::Instant::now();
        let spec_log = crate::mistral5::opt_bool("MISTRAL5_SPEC_LOG", false);
        let mut round_stats: Vec<(usize, usize, usize, usize, bool, f32)> = Vec::new();

        // Build one packed round: plain steps for non-MTP slots and verify groups
        // (anchor + drafts) for MTP slots; both can coexist in the same forward.
        let mut plain_steps: Vec<BatchStep> = Vec::new();
        let mut plain_job_idx: Vec<usize> = Vec::new();
        let mut mtp_groups: Vec<SlotMtpVerify> = Vec::new();
        let mut mtp_job_idx: Vec<usize> = Vec::new();
        for (i, job) in active.iter_mut().enumerate() {
            if let Some(st) = job.mtp.as_mut() {
                let cap = job.max_seq.saturating_sub(st.base).saturating_sub(1);
                if st.drafts.len() > cap {
                    st.drafts.truncate(cap);
                }
                if st.drafts.is_empty() {
                    job.choice.finish = "length".to_string();
                    job.choice.done = true;
                    continue;
                }
                mtp_groups.push(SlotMtpVerify {
                    slot: job.slot as u32,
                    anchor: st.anchor,
                    drafts: st.drafts.clone(),
                    pos0: st.base,
                });
                mtp_job_idx.push(i);
            } else {
                plain_steps.push(BatchStep::new(job.slot, job.pending_token));
                plain_job_idx.push(i);
            }
        }

        let mut plain_logits: Vec<Option<Vec<f32>>> = (0..active.len()).map(|_| None).collect();
        // (accepted drafts count, licensed tokens) for each MTP slot in this round.
        let mut mtp_decisions: Vec<Option<(usize, Vec<u32>)>> = (0..active.len()).map(|_| None).collect();
        let do_forward = !plain_steps.is_empty() || !mtp_groups.is_empty();
        let forward_res: Result<(), String> = (|| {
            if !do_forward {
                return Ok(());
            }
            let mut m = model
                .lock()
                .map_err(|_| "model mutex poisoned".to_string())?;
            let layout = m
                .slot_verify_round(&plain_steps, &mtp_groups)
                .map_err(|e| format!("batch slot_verify_round: {e:#}"))?;
            for (pi, &job_idx) in plain_job_idx.iter().enumerate() {
                let row = layout.plain_rows[pi];
                plain_logits[job_idx] = Some(
                    m.read_logits_row(row)
                        .map_err(|e| format!("batch read_logits_row: {e:#}"))?,
                );
            }
            let mut commits: Vec<SlotCommit> = Vec::with_capacity(mtp_job_idx.len());
            let n_mtp = mtp_job_idx.len();
            let mut mtp_argmax: Vec<u32> = Vec::new();
            let mut any_greedy = false;
            let mut softmax_rows: Vec<(usize, f32, f32)> = Vec::new();
            let mut gather_triples: Vec<(usize, usize, u32)> = Vec::new();
            let mut stoch_info: Vec<Option<(usize, usize)>> = vec![None; n_mtp];
            let mut mtp_row_base = 0usize;
            let mut mtp_total_rows = 0usize;
            if n_mtp > 0 {
                mtp_row_base = layout.mtp_rows[0].0;
                mtp_total_rows =
                    layout.total_rows.saturating_sub(layout.plain_rows.len());
                for (mi, &job_idx) in mtp_job_idx.iter().enumerate() {
                    let (row_start, _len) = layout.mtp_rows[mi];
                    let job = &active[job_idx];
                    let st = job
                        .mtp
                        .as_ref()
                        .ok_or_else(|| "batch round: missing mtp state".to_string())?;
                    let k = st.drafts.len();
                    if st.stochastic {
                        let inv_temp = 1.0f32 / job.spec.sampling.temperature;
                        let min_p = job.spec.sampling.min_p;
                        for i in 0..=k {
                            softmax_rows.push((row_start + i, inv_temp, min_p));
                        }
                        let q_row_base = job.slot * MAX_MTP_GROUP_ROWS;
                        let pq_off = gather_triples.len();
                        for i in 0..k {
                            gather_triples.push((row_start + i, q_row_base + i, st.drafts[i]));
                        }
                        stoch_info[mi] = Some((pq_off, q_row_base));
                    } else {
                        any_greedy = true;
                    }
                }
            }
            if any_greedy && mtp_total_rows > 0 {
                m.argmax_rows_at(mtp_row_base, mtp_total_rows, 0)
                    .map_err(|e| format!("batch verify argmax: {e:#}"))?;
                mtp_argmax = m
                    .read_argmax_at(0, mtp_total_rows)
                    .map_err(|e| format!("batch verify read argmax: {e:#}"))?;
            }
            if !softmax_rows.is_empty() {
                m.logits_softmax_rows_multi(&softmax_rows)
                    .map_err(|e| format!("batch verify softmax: {e:#}"))?;
            }
            let pq_vals = if !gather_triples.is_empty() {
                m.gather_pq_rows_multi(&gather_triples)
                    .map_err(|e| format!("batch verify gather_pq: {e:#}"))?
            } else {
                Vec::new()
            };
            // Sample requests (one residual or bonus token per stochastic slot)
            // are collected first so their kernels launch batched, preserving
            // each slot's own RNG draw order.
            let mut sample_reqs: Vec<(usize, usize, bool, f32)> = Vec::new();
            // (sample req index, acc, licensed prefix without sampled token)
            let mut pending_samples: Vec<Option<(usize, usize, Vec<u32>)>> =
                (0..n_mtp).map(|_| None).collect();
            for (mi, &job_idx) in mtp_job_idx.iter().enumerate() {
                let (row_start, _len) = layout.mtp_rows[mi];
                let job = &mut active[job_idx];
                let (slot, stochastic, drafts, base) = {
                    let st = job
                        .mtp
                        .as_ref()
                        .ok_or_else(|| "batch round: missing mtp state".to_string())?;
                    (job.slot, st.stochastic, st.drafts.clone(), st.base)
                };
                let k = drafts.len();
                if stochastic {
                    let (pq_off, q_row_base) = stoch_info[mi]
                        .ok_or_else(|| "batch verify: missing gather info".to_string())?;
                    let mut acc = 0usize;
                    let mut licensed: Vec<u32> = Vec::with_capacity(k + 1);
                    let mut rejected = false;
                    for i in 0..k {
                        let d = drafts[i];
                        let pd = pq_vals[2 * (pq_off + i)] as f64;
                        let qd = pq_vals[2 * (pq_off + i) + 1] as f64;
                        let accept_prob = if qd > 0.0 { (pd / qd).min(1.0) } else { 0.0 };
                        if (job.choice.rng.next_f32() as f64) < accept_prob {
                            licensed.push(d);
                            acc += 1;
                        } else {
                            let u = job.choice.rng.next_f32();
                            let req_i = sample_reqs.len();
                            sample_reqs.push((row_start + i, q_row_base + i, true, u));
                            pending_samples[mi] =
                                Some((req_i, acc, std::mem::take(&mut licensed)));
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected {
                        let u = job.choice.rng.next_f32();
                        let req_i = sample_reqs.len();
                        sample_reqs.push((row_start + k, 0, false, u));
                        pending_samples[mi] = Some((req_i, acc, licensed));
                    }
                    commits.push(SlotCommit {
                        slot: slot as u32,
                        acc,
                        k,
                        pos0: base,
                    });
                } else {
                    let pred_off = row_start
                        .checked_sub(mtp_row_base)
                        .ok_or_else(|| "batch verify argmax offset underflow".to_string())?;
                    let preds = mtp_argmax
                        .get(pred_off..pred_off + k + 1)
                        .ok_or_else(|| "batch verify argmax slice out of range".to_string())?;
                    let mut acc = 0usize;
                    while acc < k && preds[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let mut licensed: Vec<u32> = Vec::with_capacity(acc + 1);
                    licensed.extend_from_slice(&drafts[..acc]);
                    licensed.push(preds[acc]);
                    commits.push(SlotCommit {
                        slot: slot as u32,
                        acc,
                        k,
                        pos0: base,
                    });
                    mtp_decisions[job_idx] = Some((acc, licensed));
                }
            }
            if !sample_reqs.is_empty() {
                let sampled = m
                    .sample_rows_batch(&sample_reqs)
                    .map_err(|e| format!("batch verify sample: {e:#}"))?;
                for mi in 0..n_mtp {
                    if let Some((req_i, acc, mut licensed)) = pending_samples[mi].take() {
                        licensed.push(sampled[req_i]);
                        mtp_decisions[mtp_job_idx[mi]] = Some((acc, licensed));
                    }
                }
            }
            if !commits.is_empty() {
                m.slot_commit(&commits)
                    .map_err(|e| format!("batch slot_commit: {e:#}"))?;
            }
            Ok(())
        })();
        if let Err(msg) = forward_res {
            for job in active.drain(..) {
                finish_batch_job(model, job, Err(GenFailure::Error(msg.clone())));
            }
            break;
        }

        let mut next_active: Vec<BatchJob> = Vec::with_capacity(active.len());
        // (index into next_active, verify pos0 before commit, licensed tokens)
        let mut pending_drafts: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        for (i, mut job) in active.drain(..).enumerate() {
            if job.mtp.is_some() {
                let Some((acc, licensed)) = mtp_decisions[i].take() else {
                    let summary = {
                        let BatchJob { cancel, spec, kind, choice, .. } = &mut job;
                        choice.finish_summary(spec, &mut |ev| kind.emit(ev, cancel))
                    };
                    finish_batch_job(model, job, Ok(summary));
                    continue;
                };
                let old_base = job.mtp.as_ref().map(|st| st.base).unwrap_or(0);
                let mut sample_err: Option<String> = None;
                for &tid in &licensed {
                    let res = {
                        let BatchJob { cancel, spec, kind, choice, .. } = &mut job;
                        choice.process_sampled_token(
                            tid,
                            None,
                            spec,
                            tok,
                            &mut |ev| kind.emit(ev, cancel),
                        )
                    };
                    if let Err(msg) = res {
                        sample_err = Some(format!("batch sampling: {msg}"));
                        break;
                    }
                    if job.choice.done {
                        break;
                    }
                }
                if let Some(msg) = sample_err {
                    finish_batch_job(model, job, Err(GenFailure::Error(msg)));
                    continue;
                }
                if job.choice.done {
                    let summary = {
                        let BatchJob { cancel, spec, kind, choice, .. } = &mut job;
                        choice.finish_summary(spec, &mut |ev| kind.emit(ev, cancel))
                    };
                    finish_batch_job(model, job, Ok(summary));
                    continue;
                }
                let (k_try, stochastic_try) = job
                    .mtp
                    .as_ref()
                    .map(|st| (st.drafts.len(), st.stochastic))
                    .unwrap_or((0, false));
                if let Some(st) = job.mtp.as_mut() {
                    if dyn_mtp_enabled() && k_try > 0 {
                        let trials = (acc + 1).min(k_try) as f32;
                        let p_hat = acc as f32 / trials;
                        st.p_ema = 0.85 * st.p_ema + 0.15 * p_hat;
                        st.depth = next_dynamic_mtp_depth(st.depth, st.p_ema);
                    }
                    if spec_log {
                        round_stats.push((job.slot, k_try, acc, st.depth, st.stochastic, st.p_ema));
                    }
                    st.anchor = *licensed.last().expect("licensed tokens non-empty");
                    st.base = old_base + 1 + acc;
                    st.drafts.clear();
                }
                let next_idx = next_active.len();
                pending_drafts.push((next_idx, old_base, licensed));
                next_active.push(job);
            } else {
                let Some(logits) = plain_logits[i].take() else {
                    let msg = "batch round: missing plain logits row".to_string();
                    finish_batch_job(model, job, Err(GenFailure::Error(msg)));
                    continue;
                };
                let step_res = {
                    let BatchJob { cancel, spec, kind, choice, .. } = &mut job;
                    choice.sample_and_process(&logits, spec, tok, &mut |ev| kind.emit(ev, cancel))
                };
                match step_res {
                    Ok(()) if job.choice.done => {
                        let summary = {
                            let BatchJob { cancel, spec, kind, choice, .. } = &mut job;
                            choice.finish_summary(spec, &mut |ev| kind.emit(ev, cancel))
                        };
                        finish_batch_job(model, job, Ok(summary));
                    }
                    Ok(()) => {
                        job.pending_token = *job
                            .choice
                            .generated
                            .last()
                            .expect("non-done choice has a token");
                        next_active.push(job);
                    }
                    Err(msg) => {
                        finish_batch_job(
                            model,
                            job,
                            Err(GenFailure::Error(format!("batch sampling: {msg}"))),
                        );
                    }
                }
            }
        }

        if !pending_drafts.is_empty() {
            let draft_res: Result<(), String> = (|| {
                let mut m = model
                    .lock()
                    .map_err(|_| "model mutex poisoned".to_string())?;
                let draft_temp_factor = draft_temp_factor();
                let mtp_slots = next_active.iter().filter(|j| j.mtp.is_some()).count();
                let mut jobs: Vec<SlotMtpDraftJob> = Vec::with_capacity(pending_drafts.len());
                let mut job_indices: Vec<usize> = Vec::with_capacity(pending_drafts.len());
                for (job_idx, old_base, licensed) in pending_drafts.iter() {
                    let (stochastic, depth) = {
                        let st = next_active[*job_idx]
                            .mtp
                            .as_ref()
                            .ok_or_else(|| "batch draft: missing mtp state".to_string())?;
                        let s = st.stochastic;
                        let d = if s {
                            if dyn_mtp_enabled() {
                                st.depth
                            } else {
                                stochastic_mtp_depth()
                            }
                        } else if dyn_mtp_enabled() {
                            greedy_mtp_depth_for_slots(mtp_slots).min(st.depth)
                        } else {
                            greedy_mtp_depth_for_slots(mtp_slots)
                        };
                        (s, d)
                    };
                    if let Some(st) = next_active[*job_idx].mtp.as_mut() {
                        st.depth = depth;
                    }
                    let job = &next_active[*job_idx];
                    let (inv_temp, min_p) = if stochastic {
                        let draft_inv_temp =
                            1.0f32 / (job.spec.sampling.temperature * draft_temp_factor);
                        (draft_inv_temp, job.spec.sampling.min_p)
                    } else {
                        (0.0, 0.0)
                    };
                    jobs.push(SlotMtpDraftJob {
                        slot: job.slot,
                        mtp_start_pos: *old_base,
                        commit_toks: licensed.as_slice(),
                        depth,
                        stochastic,
                        inv_temp,
                        min_p,
                    });
                    job_indices.push(*job_idx);
                }
                let draft_results = m
                    .slot_mtp_draft_batch(&jobs, |j, _d| {
                        next_active[job_indices[j]].choice.rng.next_f32()
                    })
                    .map_err(|e| format!("batch slot mtp draft: {e:#}"))?;
                for (j, drafts) in draft_results.into_iter().enumerate() {
                    if let Some(st) = next_active[job_indices[j]].mtp.as_mut() {
                        st.drafts = drafts;
                    }
                }
                Ok(())
            })();
            if let Err(msg) = draft_res {
                for job in next_active.drain(..) {
                    finish_batch_job(model, job, Err(GenFailure::Error(msg.clone())));
                }
                break 'batch;
            }
        }
        if spec_log && !round_stats.is_empty() {
            let dt_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
            for (slot, k, acc, depth, stoch, p) in &round_stats {
                eprintln!(
                    "[spec] dt_ms={:.2} slot={} stoch={} k={} acc={} depth={} p={:.3}",
                    dt_ms, slot, stoch, k, acc, depth, p
                );
            }
        }
        active = next_active;
    }
}

fn submit_stream_choice(
    sched: &Arc<Scheduler<GenerationTask>>,
    spec: GenSpec,
    cancel: &CancelToken,
) -> Result<StreamChoice, SubmitError> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<WorkerMsg>(64);
    let rem_hint = spec.prompt_ids.len();
    let task = make_stream_task(spec, tx);
    let submit_time = Instant::now();
    sched.submit_with_hint(task, cancel.clone(), rem_hint)?;
    Ok(StreamChoice { rx, submit_time })
}

fn classify_stream_closed(
    cancel: &CancelToken,
    submit_time: Instant,
    queue_timeout: Option<Duration>,
) -> GenFailure {
    if cancel.is_cancelled() {
        return GenFailure::Cancelled;
    }
    if let Some(t) = queue_timeout {
        if submit_time.elapsed() >= t {
            return GenFailure::QueueTimeout;
        }
    }
    GenFailure::Error("generation task ended before completing".to_string())
}

/// Receive the next message from a streaming task. While waiting for `Started` the queue
/// timeout applies (measured from submission, so slow prefill/decoding is never mistaken for
/// queueing once the job is admitted); after `Started`, generation timeouts are enforced by
/// the worker via the cancel token's deadline.
fn recv_worker_msg(
    choice: &StreamChoice,
    started: &mut bool,
    cancel: &CancelToken,
    queue_timeout: Option<Duration>,
) -> Result<WorkerMsg, GenFailure> {
    let msg = if !*started {
        match queue_timeout {
            Some(qt) => {
                let deadline = choice.submit_time + qt;
                let now = Instant::now();
                if now >= deadline {
                    cancel.cancel();
                    return Err(GenFailure::QueueTimeout);
                }
                match choice.rx.recv_timeout(deadline - now) {
                    Ok(m) => m,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        cancel.cancel();
                        return Err(GenFailure::QueueTimeout);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(classify_stream_closed(cancel, choice.submit_time, queue_timeout));
                    }
                }
            }
            None => match choice.rx.recv() {
                Ok(m) => m,
                Err(_) => {
                    return Err(classify_stream_closed(cancel, choice.submit_time, queue_timeout))
                }
            },
        }
    } else {
        match choice.rx.recv() {
            Ok(m) => m,
            Err(_) => return Err(classify_stream_closed(cancel, choice.submit_time, queue_timeout)),
        }
    };
    if matches!(msg, WorkerMsg::Started) {
        *started = true;
    }
    Ok(msg)
}

/// Submit one non-streaming choice and await its result. Queue timeout only covers admission
/// (waiting for `Started`); the optional generation timeout is armed by the worker on the
/// request's cancel token and checked at every decode boundary.
async fn wait_single_job(
    sched: &Arc<Scheduler<GenerationTask>>,
    spec: GenSpec,
    cancel: &CancelToken,
) -> Result<GenSummary, WaitError> {
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let rem_hint = spec.prompt_ids.len();
    let task = make_single_task(spec, started_tx, done_tx);
    let submit_time = Instant::now();
    let queue_timeout = sched.config().queue_timeout;
    if let Err(e) = sched.submit_with_hint(task, cancel.clone(), rem_hint) {
        return Err(match e {
            SubmitError::QueueFull => WaitError::QueueFull,
            SubmitError::Closed => WaitError::Closed,
        });
    }
    if let Some(qt) = queue_timeout {
        match tokio::time::timeout(qt, started_rx).await {
            Err(_) => {
                cancel.cancel();
                return Err(WaitError::QueueTimeout);
            }
            Ok(Err(_)) => {
                return Err(if cancel.is_cancelled() {
                    WaitError::Cancelled
                } else if submit_time.elapsed() >= qt {
                    WaitError::QueueTimeout
                } else {
                    WaitError::Error("generation task ended before starting".to_string())
                });
            }
            Ok(Ok(())) => {}
        }
    } else if started_rx.await.is_err() {
        return Err(if cancel.is_cancelled() {
            WaitError::Cancelled
        } else {
            WaitError::Error("generation task ended before starting".to_string())
        });
    }
    match done_rx.await {
        Ok(Ok(sum)) => Ok(sum),
        Ok(Err(GenFailure::Cancelled)) => Err(WaitError::Cancelled),
        Ok(Err(GenFailure::Timeout)) => Err(WaitError::GenerationTimeout),
        Ok(Err(GenFailure::QueueTimeout)) => Err(WaitError::QueueTimeout),
        Ok(Err(GenFailure::Error(msg))) => Err(WaitError::Error(msg)),
        Err(_) => {
            if cancel.is_cancelled() {
                Err(WaitError::Cancelled)
            } else {
                Err(WaitError::Error("generation task dropped".to_string()))
            }
        }
    }
}

fn submit_error_parts(
    e: SubmitError,
    sched: &Scheduler<GenerationTask>,
) -> (u16, &'static str, String, &'static str) {
    match e {
        SubmitError::QueueFull => (
            429,
            "rate_limit_error",
            format!(
                "server busy: request queue is full (max_queue={}); retry later",
                sched.config().max_queue
            ),
            "queue_full",
        ),
        SubmitError::Closed => (
            503,
            "server_error",
            "scheduler is shutting down".to_string(),
            "scheduler_closed",
        ),
    }
}

fn submit_error_response(e: SubmitError, sched: &Scheduler<GenerationTask>) -> Response {
    let (status, kind, msg, code) = submit_error_parts(e, sched);
    let mut r = json_err_typed(status, kind, &msg, Some(code));
    if status == 429 {
        r.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    r
}

fn wait_error_response(e: WaitError, sched: &Scheduler<GenerationTask>) -> Response {
    match e {
        WaitError::QueueFull => submit_error_response(SubmitError::QueueFull, sched),
        WaitError::Closed => submit_error_response(SubmitError::Closed, sched),
        WaitError::Cancelled => {
            json_err_typed(499, "cancelled", "request cancelled", Some("request_cancelled"))
        }
        WaitError::QueueTimeout => json_err_typed(
            504,
            "timeout_error",
            &format!(
                "request timed out waiting in queue (queue_timeout={}ms)",
                sched
                    .config()
                    .queue_timeout
                    .map(|t| t.as_millis())
                    .unwrap_or(0)
            ),
            Some("queue_timeout"),
        ),
        WaitError::GenerationTimeout => {
            json_err_typed(504, "timeout_error", "generation timed out", Some("generation_timeout"))
        }
        WaitError::Error(msg) => json_err(500, &format!("generation error: {msg}")),
    }
}

fn sse_error_chunk(msg: &str, kind: &str, code: &str) -> String {
    let err = json!({"error": {"message": msg, "type": kind, "code": code}});
    format!("data: {}\n\n", err)
}

fn send_sse_error(
    tx: &tokio::sync::mpsc::Sender<String>,
    msg: &str,
    kind: &str,
    code: &str,
) -> bool {
    tx.blocking_send(sse_error_chunk(msg, kind, code)).is_ok()
}

/// Build the generation spec for choice `choice` of a chat request. Per-choice seeds are
/// deterministic (`base_seed + choice`) so scheduling order does not change outputs.
fn chat_gen_spec(req: &ParsedChat, choice: usize, base_seed: u64) -> GenSpec {
    let mut sampling = req.sampling.clone();
    sampling.seed = Some(base_seed.wrapping_add(choice as u64));
    GenSpec {
        prompt_ids: req.prompt_ids.clone(),
        images: req.images.clone(),
        max_tokens: req.max_tokens,
        sampling,
        extra: req.extra.clone(),
        stops: req.stops.clone(),
        stop_ids: req.stop_ids.clone(),
        schema: req.schema.clone(),
        logprobs: req.logprobs,
        parse_channels: true,
        preserve_special: req.preserve_special,
        tools_active: req.tools_active,
        think_budget_cap: req.think_budget_cap,
        loop_detect: req.loop_detect,
    }
}

/// Build the generation spec for choice `choice_idx` of a legacy `/v1/completions` request.
fn completion_gen_spec(
    req: &ParsedCompletion,
    prompt_tokens: &[u32],
    choice_idx: usize,
    base_seed: u64,
) -> GenSpec {
    let mut sampling = req.sampling.clone();
    sampling.seed = Some(base_seed.wrapping_add(choice_idx as u64));
    GenSpec {
        prompt_ids: prompt_tokens.to_vec(),
        images: Arc::new(Vec::new()),
        max_tokens: req.max_tokens,
        sampling,
        extra: req.extra.clone(),
        stops: req.stops.clone(),
        stop_ids: req.stop_ids.clone(),
        schema: None,
        logprobs: req.logprobs,
        parse_channels: false,
        preserve_special: false,
        tools_active: false,
        think_budget_cap: None,
        loop_detect: req.loop_detect,
    }
}

// ---------------------------------------------------------------------------
// Response / SSE formatting
// ---------------------------------------------------------------------------

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn now_nanos_u64() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

fn make_completion_id() -> String {
    format!("chatcmpl-{:016x}", now_nanos_u64())
}

fn make_text_completion_id() -> String {
    format!("cmpl-{:016x}", now_nanos_u64())
}

/// OpenAI `tool_calls` wire array for parsed calls. Non-streaming omits `index` (like
/// chonkengine / OpenAI chat completions); streaming includes `index` 0..n-1.
fn tool_calls_json(calls: &[ToolCallOut], include_index: bool) -> Value {
    let mut arr = Vec::with_capacity(calls.len());
    for (i, c) in calls.iter().enumerate() {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(c.name.clone()));
        func.insert("arguments".into(), Value::String(c.arguments.clone()));
        let mut obj = Map::new();
        obj.insert("id".into(), Value::String(c.id.clone()));
        obj.insert("type".into(), Value::String("function".into()));
        obj.insert("function".into(), Value::Object(func));
        if include_index {
            obj.insert("index".into(), json!(i));
        }
        arr.push(Value::Object(obj));
    }
    Value::Array(arr)
}

/// Keep only logprob entries whose content bytes fall within `final_len` bytes of visible
/// content, clipping a token that straddles the prefix boundary (e.g. when a parsed tool-call
/// region is removed from `content`).
fn clip_logprob_entries(entries: Vec<LogprobEntry>, final_len: usize) -> Vec<LogprobEntry> {
    let mut kept = Vec::with_capacity(entries.len());
    for mut e in entries {
        if e.start_byte >= final_len {
            continue;
        }
        let max_bytes = final_len - e.start_byte;
        if e.bytes.len() > max_bytes {
            e.bytes.truncate(max_bytes);
        }
        kept.push(e);
    }
    kept
}

/// Streaming tool-call logprobs: pop buffered entries whose raw content bytes have been fully
/// published by the tool-call stream parser (entries inside a held-back/tool region stay pending).
fn take_ready_logprobs(pending: &mut Vec<LogprobEntry>, published_bytes: usize) -> Vec<LogprobEntry> {
    let mut ready = Vec::new();
    let mut n = 0usize;
    while n < pending.len() {
        let end = pending[n].start_byte.saturating_add(pending[n].bytes.len());
        if end <= published_bytes {
            ready.push(pending[n].clone());
            n += 1;
        } else {
            break;
        }
    }
    if n > 0 {
        pending.drain(..n);
    }
    ready
}

fn sse_chat_chunk(
    id: &str,
    created: i64,
    model: &str,
    index: usize,
    delta: Value,
    finish_reason: Option<&str>,
    logprobs: Option<Value>,
) -> String {
    let mut choice = Map::new();
    choice.insert("index".into(), json!(index));
    choice.insert("delta".into(), delta);
    choice.insert("logprobs".into(), logprobs.unwrap_or(Value::Null));
    choice.insert(
        "finish_reason".into(),
        finish_reason.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
    );
    let v = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [Value::Object(choice)]
    });
    format!("data: {}\n\n", v)
}

/// Streaming chat finish chunk with an optional `stop_reason` (e.g. `loop_detected`).
fn sse_chat_finish_chunk(
    id: &str,
    created: i64,
    model: &str,
    index: usize,
    finish_reason: &str,
    logprobs: Option<Value>,
    stop_reason: Option<&str>,
) -> String {
    let mut choice = Map::new();
    choice.insert("index".into(), json!(index));
    choice.insert("delta".into(), json!({}));
    choice.insert("logprobs".into(), logprobs.unwrap_or(Value::Null));
    choice.insert("finish_reason".into(), Value::String(finish_reason.to_string()));
    if let Some(sr) = stop_reason {
        choice.insert("stop_reason".into(), Value::String(sr.to_string()));
    }
    let v = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [Value::Object(choice)]
    });
    format!("data: {}\n\n", v)
}

/// Apply the shared emission-side tool-secret scrubber to parsed tool-call arguments.
fn scrub_tool_call_args(
    calls: &mut [ToolCallOut],
    scrubber: Option<&crate::tool_scrub::Scrubber>,
) {
    if let Some(sc) = scrubber {
        for tc in calls.iter_mut() {
            tc.arguments = sc.scrub_full(&tc.arguments).into_owned();
        }
    }
}

/// Convert the family's parsed tool calls to the shared `tool_trace` record shape.
/// True when `--tool-trace` is armed (so the prompt decode for capture is skipped otherwise).
fn tool_trace_armed() -> bool {
    crate::opts::get(crate::opt!("tool-trace"))
        .map(|p| {
            let p = p.trim();
            !p.is_empty() && p != "off" && p != "0"
        })
        .unwrap_or(false)
}

fn shared_tool_calls(calls: &[ToolCallOut]) -> Vec<crate::tokenizer::ToolCall> {
    calls
        .iter()
        .map(|c| crate::tokenizer::ToolCall {
            id: c.id.clone(),
            kind: "function".to_string(),
            function: crate::tokenizer::FunctionCall {
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            },
        })
        .collect()
}

fn sse_text_chunk(
    id: &str,
    created: i64,
    model: &str,
    index: usize,
    text: &str,
    finish_reason: Option<&str>,
    logprobs: Option<Value>,
) -> String {
    let mut choice = Map::new();
    choice.insert("text".into(), json!(text));
    choice.insert("index".into(), json!(index));
    choice.insert("logprobs".into(), logprobs.unwrap_or(Value::Null));
    choice.insert(
        "finish_reason".into(),
        finish_reason.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
    );
    // OpenAI legacy text-completion chunks keep object "text_completion".
    let v = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [Value::Object(choice)]
    });
    format!("data: {}\n\n", v)
}

fn chat_logprobs_json(tok: &TekkenTokenizer, entries: &[LogprobEntry]) -> Value {
    let content: Vec<Value> = entries
        .iter()
        .map(|e| {
            let top: Vec<Value> = e
                .top
                .iter()
                .map(|&(id, lp)| {
                    let b = tok.decode_bytes(&[id], false);
                    let token = String::from_utf8_lossy(&b).into_owned();
                    json!({"token": token, "logprob": lp, "bytes": b})
                })
                .collect();
            let token = String::from_utf8_lossy(&e.bytes).into_owned();
            json!({
                "token": token,
                "logprob": e.logprob,
                "bytes": e.bytes.clone(),
                "top_logprobs": top
            })
        })
        .collect();
    json!({"content": content})
}

fn completion_logprobs_json(
    tok: &TekkenTokenizer,
    gen_content: &str,
    entries: &[LogprobEntry],
    echo_chars: usize,
) -> Value {
    let mut tokens: Vec<Value> = Vec::with_capacity(entries.len());
    let mut token_logprobs: Vec<Value> = Vec::with_capacity(entries.len());
    let mut top_logprobs: Vec<Value> = Vec::with_capacity(entries.len());
    let mut text_offset: Vec<Value> = Vec::with_capacity(entries.len());
    for e in entries {
        let tok_str = String::from_utf8_lossy(&e.bytes).into_owned();
        tokens.push(Value::String(tok_str));
        token_logprobs.push(json!(e.logprob));
        let mut m = Map::new();
        for &(id, lp) in &e.top {
            let b = tok.decode_bytes(&[id], false);
            let k = String::from_utf8_lossy(&b).into_owned();
            m.entry(k).or_insert_with(|| json!(lp));
        }
        top_logprobs.push(Value::Object(m));
        let mut b = e.start_byte.min(gen_content.len());
        while b > 0 && !gen_content.is_char_boundary(b) {
            b -= 1;
        }
        let off = echo_chars + gen_content[..b].chars().count();
        text_offset.push(json!(off));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset
    })
}

/// Legacy streaming completions logprobs chunk: offsets are character offsets into the full
/// completion text (echo prefix + generated content) for the tokens carried by this chunk.
fn completion_logprobs_chunk_json(
    tok: &TekkenTokenizer,
    text: &str,
    chunk_start_byte: usize,
    entries: &[LogprobEntry],
    base_char_offset: usize,
) -> Value {
    let mut tokens: Vec<Value> = Vec::with_capacity(entries.len());
    let mut token_logprobs: Vec<Value> = Vec::with_capacity(entries.len());
    let mut top_logprobs: Vec<Value> = Vec::with_capacity(entries.len());
    let mut text_offset: Vec<Value> = Vec::with_capacity(entries.len());
    for e in entries {
        let tok_str = String::from_utf8_lossy(&e.bytes).into_owned();
        tokens.push(Value::String(tok_str));
        token_logprobs.push(json!(e.logprob));
        let mut m = Map::new();
        for &(id, lp) in &e.top {
            let b = tok.decode_bytes(&[id], false);
            let k = String::from_utf8_lossy(&b).into_owned();
            m.entry(k).or_insert_with(|| json!(lp));
        }
        top_logprobs.push(Value::Object(m));
        let mut rel = e.start_byte.saturating_sub(chunk_start_byte).min(text.len());
        while rel > 0 && !text.is_char_boundary(rel) {
            rel -= 1;
        }
        let off = base_char_offset + text[..rel].chars().count();
        text_offset.push(json!(off));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset
    })
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    })
}

// ---------------------------------------------------------------------------
// /v1/chat/completions
// ---------------------------------------------------------------------------

async fn chat_completions(
    State(a): State<Arc<App>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    if let Some(r) = check_auth(&a, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_err(400, &format!("invalid JSON: {e}")),
    };
    let req = match parse_chat_request(&a, &v) {
        Ok(r) => r,
        Err(e) => return json_err(400, &e),
    };
    let created = now_secs();
    let id = make_completion_id();
    let model_name = a.model_name.clone();
    let prompt_tokens = req.prompt_ids.len();
    let schema_enforced = req.schema.is_some();
    let schema_unenforced = req.schema_unenforced;
    let want_logprobs = req.logprobs.is_some();
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_turn = if tool_trace_armed() && crate::tool_trace::has_tool_context(&v) {
        let prompt_text = a.tok.decode(&req.prompt_ids, false);
        crate::tool_trace::capture(
            &prompt_text,
            json!({
                "family": "mistral5",
                "req_id": id,
                "model": *model_name,
                "prompt_tokens": prompt_tokens,
                "stream": req.stream,
            }),
        )
    } else {
        None
    };
    let mut metrics_req = crate::metrics::Req::start(prompt_tokens);

    if !req.stream {
        let cancel = CancelToken::new();
        let _cancel_guard = CancelOnDrop(Some(cancel.clone()));
        // Choices are generated sequentially (each is a separate scheduled job that resets +
        // prefills, keeping TP=2 ops in lockstep). Distinct but reproducible per-choice seed
        // = base + index.
        let base_seed = req.sampling.seed.unwrap_or_else(now_nanos_u64);
        let mut sums = Vec::with_capacity(req.n);
        for i in 0..req.n {
            if cancel.is_cancelled() {
                metrics_req.finish("cancelled");
                return wait_error_response(WaitError::Cancelled, &a.sched);
            }
            let spec = chat_gen_spec(&req, i, base_seed);
            match wait_single_job(&a.sched, spec, &cancel).await {
                Ok(sum) => sums.push(sum),
                Err(e) => {
                    metrics_req.finish("error");
                    return wait_error_response(e, &a.sched);
                }
            }
        }
        {
            let scrubber = scrub_msgs
                .as_ref()
                .map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut choices: Vec<Value> = Vec::with_capacity(sums.len());
            let mut total_completion = 0usize;
            let mut metrics_finish = "stop".to_string();
            for (i, sum) in sums.into_iter().enumerate() {
                total_completion += sum.completion_tokens;
                metrics_req.observe_tokens(sum.completion_tokens, sum.first_token);
                let GenSummary {
                    content,
                    reasoning: raw_reasoning,
                    finish,
                    content_logprobs,
                    stop_reason,
                    ..
                } = sum;
                let raw_content = content.clone();
                let mut reasoning = raw_reasoning.clone();
                let mut content_value = Value::String(content.clone());
                let mut tool_calls_value: Option<Value> = None;
                let mut finish_reason = finish;
                let mut visible_content_len = content.len();
                let mut parsed_calls: Vec<ToolCallOut> = Vec::new();
                let mut final_content_for_trace = raw_content.clone();
                if let Some(opts) = req.tool_parse.as_ref() {
                    let mut parsed: ParsedToolOutput =
                        tool_calls::parse_tool_output_with_options(&content, opts);
                    if !parsed.tool_calls.is_empty() {
                        // Valid calls: prose prefix (or null when empty) + structured calls;
                        // raw [TOOL_CALLS]/[ARGS]/[CALL_ID] markers are stripped.
                        scrub_tool_call_args(&mut parsed.tool_calls, scrubber.as_ref());
                        content_value = if parsed.content.is_empty() {
                            Value::Null
                        } else {
                            Value::String(parsed.content.clone())
                        };
                        tool_calls_value = Some(tool_calls_json(&parsed.tool_calls, false));
                        finish_reason = "tool_calls".to_string();
                        visible_content_len = parsed.content.len();
                        final_content_for_trace = parsed.content.clone();
                        parsed_calls = parsed.tool_calls;
                    } else {
                        // Otherwise fallback: keep raw content exactly as generated, no calls.
                        final_content_for_trace = parsed.content.clone();
                    }
                }
                if let Some(sc) = scrubber.as_ref() {
                    if let Some(s) = content_value.as_str() {
                        let scrubbed = sc.scrub_full(s).into_owned();
                        if scrubbed != s {
                            content_value = Value::String(scrubbed);
                        }
                    }
                    if !reasoning.is_empty() {
                        reasoning = sc.scrub_full(&reasoning).into_owned();
                    }
                }
                if i == 0 {
                    if let Some(turn) = trace_turn.as_ref() {
                        let calls = shared_tool_calls(&parsed_calls);
                        crate::tool_trace::log(
                            turn,
                            &format!("{raw_reasoning}{raw_content}"),
                            &raw_content,
                            Some(&final_content_for_trace),
                            &calls,
                            &finish_reason,
                        );
                    }
                    metrics_finish = finish_reason.clone();
                }
                let mut msg = Map::new();
                msg.insert("role".into(), Value::String("assistant".into()));
                msg.insert("content".into(), content_value);
                if !reasoning.is_empty() {
                    msg.insert("reasoning_content".into(), Value::String(reasoning));
                }
                if let Some(tcs) = tool_calls_value {
                    msg.insert("tool_calls".into(), tcs);
                }
                let mut choice = Map::new();
                choice.insert("index".into(), json!(i));
                choice.insert("message".into(), Value::Object(msg));
                if want_logprobs {
                    let entries = clip_logprob_entries(content_logprobs, visible_content_len);
                    choice.insert(
                        "logprobs".into(),
                        chat_logprobs_json(a.tok.as_ref(), &entries),
                    );
                } else {
                    choice.insert("logprobs".into(), Value::Null);
                }
                if let Some(sr) = stop_reason {
                    choice.insert("stop_reason".into(), Value::String(sr));
                }
                choice.insert("finish_reason".into(), Value::String(finish_reason));
                choices.push(Value::Object(choice));
            }
            metrics_req.finish(&metrics_finish);
            let body = json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": *model_name,
                "choices": choices,
                "usage": usage_json(prompt_tokens, total_completion)
            });
            let mut resp = json_ok(body);
            crate::json_schema::attach_schema_header(
                &mut resp,
                schema_enforced,
                req.schema_unenforced,
            );
            resp
        }
    } else {
        let cancel = CancelToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(128);
        let base_seed = req.sampling.seed.unwrap_or_else(now_nanos_u64);
        let queue_timeout = a.sched.config().queue_timeout;
        let mut role_chunk = String::new();
        for i in 0..req.n {
            let chunk = sse_chat_chunk(
                &id,
                created,
                &model_name,
                i,
                json!({"role": "assistant", "content": ""}),
                None,
                None,
            );
            if i == 0 {
                role_chunk = chunk.clone();
            }
            let _ = tx.try_send(chunk);
        }
        // Submit the first choice BEFORE returning the SSE response so a saturated queue is
        // reported as a clean HTTP 429 JSON error instead of a 200 stream that errors later.
        let first_choice = match submit_stream_choice(
            &a.sched,
            chat_gen_spec(&req, 0, base_seed),
            &cancel,
        ) {
            Ok(c) => c,
            Err(e) => {
                metrics_req.finish("error");
                return submit_error_response(e, &a.sched);
            }
        };
        let otel_req = a.otel.as_ref().map(|sink| {
            let sid = headers.get("x-session-id").and_then(|v| v.to_str().ok());
            sink.open_from_json(sid, &v, &id).1
        });
        if let Some(o) = otel_req.as_ref() {
            o.start(crate::otel::sse_json(&role_chunk));
        }
        let spawn_tx = tx.clone();
        let tok_json = a.tok.clone();
        let req2 = req.clone();
        let id2 = id.clone();
        let model_name2 = (*model_name).clone();
        let cancel_worker = cancel.clone();
        let sched = a.sched.clone();
        let include_usage = req.include_usage;
        tokio::task::spawn_blocking(move || {
            let cancel = cancel_worker;
            let mut total_completion = 0usize;
            let mut errored = false;
            let mut cancelled = false;
            let mut next_choice = Some(first_choice);
            let mut req_finish: &'static str = "cancelled";
            let otel = otel_req;
            for i in 0..req2.n {
                // Choice boundary cancellation check.
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                let choice = match next_choice.take() {
                    Some(c) => c,
                    None => {
                        let spec = chat_gen_spec(&req2, i, base_seed);
                        match submit_stream_choice(&sched, spec, &cancel) {
                            Ok(c) => c,
                            Err(e) => {
                                let (_, kind, msg, code) = submit_error_parts(e, &sched);
                                if !send_sse_error(&spawn_tx, &msg, kind, code) {
                                    cancel.cancel();
                                    cancelled = true;
                                    break;
                                }
                                errored = true;
                                break;
                            }
                        }
                    }
                };
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                let mut scrubber = scrub_msgs
                    .as_ref()
                    .map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
                let tool_parse_opts = req2.tool_parse.clone();
                let mut tool_parser = tool_parse_opts
                    .as_ref()
                    .map(|opts| ToolCallStreamParser::with_options(opts.clone()));
                let mut tool_lp_pending: Vec<LogprobEntry> = Vec::new();
                let mut tool_published_bytes: usize = 0;
                let mut chunks_ok = true;
                let mut started = false;
                let mut gen_res: Result<GenSummary, GenFailure> = Err(GenFailure::Cancelled);
                {
                    let sink_tx = spawn_tx.clone();
                    let sink_tok = tok_json.clone();
                    let id_s = id2.clone();
                    let model_s = model_name2.clone();
                    let cancel_sink = cancel.clone();
                    let otel_ref = otel.as_ref();
                    let mut sink = |ev: GenEvent, chunks_ok: &mut bool| {
                        if cancel_sink.is_cancelled() {
                            *chunks_ok = false;
                            return;
                        }
                        let chunk_opt: Option<String> = match ev {
                            GenEvent::Reasoning(s) => {
                                let out = match scrubber.as_mut() {
                                    Some(sc) => sc.push_reasoning(&s).into_owned(),
                                    None => s,
                                };
                                if out.is_empty() {
                                    None
                                } else {
                                    Some(sse_chat_chunk(
                                        &id_s,
                                        created,
                                        &model_s,
                                        i,
                                        json!({"reasoning_content": out}),
                                        None,
                                        None,
                                    ))
                                }
                            }
                            GenEvent::Content { text, logprobs, .. } => {
                                if let Some(parser) = tool_parser.as_mut() {
                                    if want_logprobs {
                                        tool_lp_pending.extend(logprobs);
                                    }
                                    let safe = parser.push(&text);
                                    if safe.is_empty() {
                                        None
                                    } else {
                                        tool_published_bytes += safe.len();
                                        let out = match scrubber.as_mut() {
                                            Some(sc) => sc.push_content(&safe).into_owned(),
                                            None => safe,
                                        };
                                        if out.is_empty() {
                                            None
                                        } else {
                                            let lp = if want_logprobs {
                                                let ready = take_ready_logprobs(
                                                    &mut tool_lp_pending,
                                                    tool_published_bytes,
                                                );
                                                Some(chat_logprobs_json(sink_tok.as_ref(), &ready))
                                            } else {
                                                None
                                            };
                                            Some(sse_chat_chunk(
                                                &id_s,
                                                created,
                                                &model_s,
                                                i,
                                                json!({"content": out}),
                                                None,
                                                lp,
                                            ))
                                        }
                                    }
                                } else {
                                    let out = match scrubber.as_mut() {
                                        Some(sc) => sc.push_content(&text).into_owned(),
                                        None => text,
                                    };
                                    if out.is_empty() {
                                        None
                                    } else {
                                        let lp = if want_logprobs {
                                            Some(chat_logprobs_json(sink_tok.as_ref(), &logprobs))
                                        } else {
                                            None
                                        };
                                        Some(sse_chat_chunk(
                                            &id_s,
                                            created,
                                            &model_s,
                                            i,
                                            json!({"content": out}),
                                            None,
                                            lp,
                                        ))
                                    }
                                }
                            }
                        };
                        if let Some(chunk) = chunk_opt {
                            if let Some(o) = otel_ref {
                                o.delta(crate::otel::sse_json(&chunk));
                            }
                            if sink_tx.blocking_send(chunk).is_err() {
                                *chunks_ok = false;
                                cancel_sink.cancel();
                            }
                        }
                    };
                    loop {
                        match recv_worker_msg(&choice, &mut started, &cancel, queue_timeout) {
                            Ok(WorkerMsg::Started) => {}
                            Ok(WorkerMsg::Event(ev)) => {
                                sink(ev, &mut chunks_ok);
                                if !chunks_ok {
                                    cancelled = true;
                                    break;
                                }
                            }
                            Ok(WorkerMsg::Done(res)) => {
                                gen_res = res;
                                break;
                            }
                            Err(f) => {
                                gen_res = Err(f);
                                break;
                            }
                        }
                    }
                }
                match gen_res {
                    Ok(sum) if chunks_ok => {
                        if cancel.is_cancelled() {
                            cancelled = true;
                            break;
                        }
                        total_completion += sum.completion_tokens;
                        metrics_req.observe_tokens(sum.completion_tokens, sum.first_token);
                        let mut finish_reason = sum.finish.clone();
                        // Flush the scrubber's held-back reasoning tail before the finish chunk.
                        let tail_reason = scrubber
                            .as_mut()
                            .map(|sc| sc.finish_reasoning(""))
                            .unwrap_or_default();
                        if !tail_reason.is_empty() {
                            let chunk = sse_chat_chunk(
                                &id2,
                                created,
                                &model_name2,
                                i,
                                json!({"reasoning_content": tail_reason}),
                                None,
                                None,
                            );
                            if let Some(o) = otel.as_ref() {
                                o.delta(crate::otel::sse_json(&chunk));
                            }
                            if spawn_tx.blocking_send(chunk).is_err() {
                                cancelled = true;
                                break;
                            }
                        }
                        let mut calls_for_trace: Vec<ToolCallOut> = Vec::new();
                        let mut content_for_trace = sum.content.clone();
                        if let Some(parser) = tool_parser.as_mut() {
                            let fin = parser.finish();
                            let suppress_raw_tool_region = sum.stopped_by_string
                                && fin.content.starts_with(tool_calls::TOOL_CALLS_MARKER);
                            if !fin.tool_calls.is_empty() {
                                let mut tcs_out = fin.tool_calls.clone();
                                scrub_tool_call_args(&mut tcs_out, scrubber.as_ref());
                                // Flush any prose the scrubber still holds before the calls.
                                let tail = scrubber
                                    .as_mut()
                                    .map(|sc| sc.finish_content(""))
                                    .unwrap_or_default();
                                if !tail.is_empty() {
                                    let chunk = sse_chat_chunk(
                                        &id2,
                                        created,
                                        &model_name2,
                                        i,
                                        json!({"content": tail}),
                                        None,
                                        None,
                                    );
                                    if let Some(o) = otel.as_ref() {
                                        o.delta(crate::otel::sse_json(&chunk));
                                    }
                                    if spawn_tx.blocking_send(chunk).is_err() {
                                        cancelled = true;
                                        break;
                                    }
                                }
                                // One full-arguments delta per call, indexes 0..n-1.
                                let tcs = tool_calls_json(&tcs_out, true);
                                let chunk = sse_chat_chunk(
                                    &id2,
                                    created,
                                    &model_name2,
                                    i,
                                    json!({"tool_calls": tcs}),
                                    None,
                                    None,
                                );
                                if let Some(o) = otel.as_ref() {
                                    o.delta(crate::otel::sse_json(&chunk));
                                }
                                if spawn_tx.blocking_send(chunk).is_err() {
                                    cancelled = true;
                                    break;
                                }
                                finish_reason = "tool_calls".to_string();
                                calls_for_trace = tcs_out;
                            } else {
                                if !suppress_raw_tool_region {
                                    content_for_trace = fin.content.clone();
                                }
                                let tail = scrubber
                                    .as_mut()
                                    .map(|sc| {
                                        if suppress_raw_tool_region {
                                            sc.finish_content("")
                                        } else {
                                            sc.finish_content(&fin.content)
                                        }
                                    })
                                    .unwrap_or_default();
                                if !tail.is_empty() {
                                    let lp = if want_logprobs {
                                        tool_published_bytes += fin.content.len();
                                        let ready = take_ready_logprobs(
                                            &mut tool_lp_pending,
                                            tool_published_bytes,
                                        );
                                        Some(chat_logprobs_json(tok_json.as_ref(), &ready))
                                    } else {
                                        None
                                    };
                                    let chunk = sse_chat_chunk(
                                        &id2,
                                        created,
                                        &model_name2,
                                        i,
                                        json!({"content": tail}),
                                        None,
                                        lp,
                                    );
                                    if let Some(o) = otel.as_ref() {
                                        o.delta(crate::otel::sse_json(&chunk));
                                    }
                                    if spawn_tx.blocking_send(chunk).is_err() {
                                        cancelled = true;
                                        break;
                                    }
                                }
                            }
                        } else {
                            let tail = scrubber
                                .as_mut()
                                .map(|sc| sc.finish_content(""))
                                .unwrap_or_default();
                            if !tail.is_empty() {
                                let chunk = sse_chat_chunk(
                                    &id2,
                                    created,
                                    &model_name2,
                                    i,
                                    json!({"content": tail}),
                                    None,
                                    None,
                                );
                                if let Some(o) = otel.as_ref() {
                                    o.delta(crate::otel::sse_json(&chunk));
                                }
                                if spawn_tx.blocking_send(chunk).is_err() {
                                    cancelled = true;
                                    break;
                                }
                            }
                        }
                        if i == 0 {
                            if let Some(turn) = trace_turn.as_ref() {
                                let calls = shared_tool_calls(&calls_for_trace);
                                crate::tool_trace::log(
                                    turn,
                                    &format!("{}{}", sum.reasoning, sum.content),
                                    &sum.content,
                                    Some(&content_for_trace),
                                    &calls,
                                    &finish_reason,
                                );
                            }
                            req_finish = if finish_reason == "length" {
                                "length"
                            } else if finish_reason == "tool_calls" {
                                "tool_calls"
                            } else {
                                "stop"
                            };
                        }
                        let finish_chunk = sse_chat_finish_chunk(
                            &id2,
                            created,
                            &model_name2,
                            i,
                            &finish_reason,
                            None,
                            sum.stop_reason.as_deref(),
                        );
                        if let Some(o) = otel.as_ref() {
                            o.end(crate::otel::sse_json(&finish_chunk));
                        }
                        if spawn_tx.blocking_send(finish_chunk).is_err() {
                            cancelled = true;
                            break;
                        }
                    }
                    Ok(_) | Err(GenFailure::Cancelled) => {
                        if !chunks_ok {
                            cancel.cancel();
                        }
                        cancelled = true;
                        break;
                    }
                    Err(GenFailure::QueueTimeout) => {
                        let _ = send_sse_error(
                            &spawn_tx,
                            "request timed out waiting in queue",
                            "timeout_error",
                            "queue_timeout",
                        );
                        errored = true;
                        break;
                    }
                    Err(GenFailure::Timeout) => {
                        let _ = send_sse_error(
                            &spawn_tx,
                            "generation timed out",
                            "timeout_error",
                            "generation_timeout",
                        );
                        errored = true;
                        break;
                    }
                    Err(GenFailure::Error(msg)) => {
                        let err = json!({
                            "error": {"message": msg, "type": "server_error"}
                        });
                        let _ = spawn_tx.blocking_send(format!("data: {}\n\n", err));
                        errored = true;
                        break;
                    }
                }
            }
            if errored {
                req_finish = "error";
            } else if cancelled {
                if req_finish != "length" && req_finish != "tool_calls" && req_finish != "stop" {
                    req_finish = "cancelled";
                }
            } else if req_finish == "cancelled" {
                req_finish = "stop";
            }
            metrics_req.finish(req_finish);
            if !cancelled && !errored && include_usage {
                let usage = json!({
                    "id": id2,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name2,
                    "choices": [],
                    "usage": usage_json(prompt_tokens, total_completion)
                });
                let chunk = format!("data: {}\n\n", usage);
                if let Some(o) = otel.as_ref() {
                    o.delta(crate::otel::sse_json(&chunk));
                }
                let _ = spawn_tx.blocking_send(chunk);
            }
            if !cancelled {
                let _ = spawn_tx.blocking_send("data: [DONE]\n\n".to_string());
            }
        });
        let guard = CancelOnDrop(Some(cancel.clone()));
        let body_stream = async_stream::stream! {
            let _guard = guard;
            while let Some(chunk) = rx.recv().await {
                yield Ok::<String, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r.into_response()
    }
}

// ---------------------------------------------------------------------------
// /v1/completions (OpenAI legacy text completions)
// ---------------------------------------------------------------------------

struct CompletionChoiceResult {
    index: usize,
    text: String,
    gen_content: String,
    content_logprobs: Vec<LogprobEntry>,
    echo_chars: usize,
    finish: String,
    completion_tokens: usize,
}

async fn completions(
    State(a): State<Arc<App>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    if let Some(r) = check_auth(&a, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_err(400, &format!("invalid JSON: {e}")),
    };
    let req = match parse_completions_request(&a, &v) {
        Ok(r) => r,
        Err(e) => return json_err(400, &e),
    };
    let created = now_secs();
    let id = make_text_completion_id();
    let model_name = a.model_name.clone();
    let prompt_tokens = req.prompt_tokens;
    let want_logprobs = req.logprobs.is_some();
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let mut metrics_req = crate::metrics::Req::start(prompt_tokens);

    if !req.stream {
        let cancel = CancelToken::new();
        let _cancel_guard = CancelOnDrop(Some(cancel.clone()));
        let base_seed = req.sampling.seed.unwrap_or_else(now_nanos_u64);
        let scrubber = (scrub_mode != crate::tool_scrub::Mode::Off)
            .then(|| crate::tool_scrub::Scrubber::new(scrub_mode, &[]));
        let mut results = Vec::with_capacity(req.prompts.len() * req.n);
        let mut total_completion = 0usize;
        let mut metrics_finish = "stop".to_string();
        for (pi, p) in req.prompts.iter().enumerate() {
            for ci in 0..req.n {
                let idx = pi * req.n + ci;
                if cancel.is_cancelled() {
                    metrics_req.finish("cancelled");
                    return wait_error_response(WaitError::Cancelled, &a.sched);
                }
                let spec = completion_gen_spec(&req, &p.tokens, idx, base_seed);
                let sum = match wait_single_job(&a.sched, spec, &cancel).await {
                    Ok(s) => s,
                    Err(e) => {
                        metrics_req.finish("error");
                        return wait_error_response(e, &a.sched);
                    }
                };
                total_completion += sum.completion_tokens;
                metrics_req.observe_tokens(sum.completion_tokens, sum.first_token);
                if idx == 0 {
                    metrics_finish = sum.finish.clone();
                }
                let echo_prefix = if req.echo && !p.echo_text.is_empty() {
                    p.echo_text.clone()
                } else {
                    String::new()
                };
                let echo_chars = if req.echo { p.echo_text.chars().count() } else { 0 };
                let gen_text = match scrubber.as_ref() {
                    Some(sc) => sc.scrub_full(&sum.content).into_owned(),
                    None => sum.content.clone(),
                };
                let text = format!("{}{}", echo_prefix, &gen_text);
                results.push(CompletionChoiceResult {
                    index: idx,
                    text,
                    gen_content: sum.content,
                    content_logprobs: sum.content_logprobs,
                    echo_chars,
                    finish: sum.finish,
                    completion_tokens: sum.completion_tokens,
                });
            }
        }
        metrics_req.finish(&metrics_finish);
        {
            let mut choices: Vec<Value> = Vec::with_capacity(results.len());
            for r in results {
                let lp_val = if want_logprobs {
                    completion_logprobs_json(
                        a.tok.as_ref(),
                        &r.gen_content,
                        &r.content_logprobs,
                        r.echo_chars,
                    )
                } else {
                    Value::Null
                };
                choices.push(json!({
                    "text": r.text,
                    "index": r.index,
                    "logprobs": lp_val,
                    "finish_reason": r.finish
                }));
            }
            let body = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": *model_name,
                "choices": choices,
                "usage": usage_json(prompt_tokens, total_completion)
            });
            json_ok(body)
        }
    } else {
        let cancel = CancelToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(128);
        let base_seed = req.sampling.seed.unwrap_or_else(now_nanos_u64);
        let queue_timeout = a.sched.config().queue_timeout;
        // Submit the first choice (prompt 0, choice 0) before returning the SSE response so
        // a saturated queue yields a clean HTTP 429 JSON error.
        let first_spec = completion_gen_spec(&req, &req.prompts[0].tokens, 0, base_seed);
        let first_choice = match submit_stream_choice(&a.sched, first_spec, &cancel) {
            Ok(c) => c,
            Err(e) => {
                metrics_req.finish("error");
                return submit_error_response(e, &a.sched);
            }
        };
        let spawn_tx = tx.clone();
        let tok_json = a.tok.clone();
        let id2 = id.clone();
        let model_name2 = (*model_name).clone();
        let cancel_worker = cancel.clone();
        let sched = a.sched.clone();
        let include_usage = req.include_usage;
        tokio::task::spawn_blocking(move || {
            let cancel = cancel_worker;
            let mut total_completion = 0usize;
            let mut errored = false;
            let mut cancelled = false;
            let mut req_finish: &'static str = "cancelled";
            let mut next_choice = Some(first_choice);
            let total_choices = req.prompts.len() * req.n;
            'outer: for idx in 0..total_choices {
                // Choice boundary cancellation check.
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                let pi = idx / req.n;
                let p = &req.prompts[pi];
                let echo_text = if req.echo { p.echo_text.clone() } else { String::new() };
                let echo_chars = if req.echo { p.echo_text.chars().count() } else { 0 };
                if req.echo && !echo_text.is_empty() {
                    let chunk = sse_text_chunk(
                        &id2,
                        created,
                        &model_name2,
                        idx,
                        &echo_text,
                        None,
                        None,
                    );
                    if spawn_tx.blocking_send(chunk).is_err() {
                        cancel.cancel();
                        cancelled = true;
                        break 'outer;
                    }
                }
                let choice = match next_choice.take() {
                    Some(c) => c,
                    None => {
                        let spec = completion_gen_spec(&req, &p.tokens, idx, base_seed);
                        match submit_stream_choice(&sched, spec, &cancel) {
                            Ok(c) => c,
                            Err(e) => {
                                let (_, kind, msg, code) = submit_error_parts(e, &sched);
                                if !send_sse_error(&spawn_tx, &msg, kind, code) {
                                    cancel.cancel();
                                    cancelled = true;
                                    break 'outer;
                                }
                                errored = true;
                                break 'outer;
                            }
                        }
                    }
                };
                if cancel.is_cancelled() {
                    cancelled = true;
                    break 'outer;
                }
                let mut content_char_cursor = 0usize;
                let mut chunks_ok = true;
                let mut started = false;
                let mut scrubber = (scrub_mode != crate::tool_scrub::Mode::Off)
                    .then(|| crate::tool_scrub::Scrubber::new(scrub_mode, &[]));
                let mut gen_res: Result<GenSummary, GenFailure> = Err(GenFailure::Cancelled);
                {
                    let sink_tx = spawn_tx.clone();
                    let sink_tok = tok_json.clone();
                    let id_s = id2.clone();
                    let model_s = model_name2.clone();
                    let cancel_sink = cancel.clone();
                    let mut sink = |ev: GenEvent, chunks_ok: &mut bool| {
                        if cancel_sink.is_cancelled() {
                            *chunks_ok = false;
                            return;
                        }
                        match ev {
                            GenEvent::Reasoning(_) => {}
                            GenEvent::Content { text, logprobs, start_byte } => {
                                let text = match scrubber.as_mut() {
                                    Some(sc) => sc.push_content(&text).into_owned(),
                                    None => text,
                                };
                                if text.is_empty() {
                                    return;
                                }
                                let lp = if want_logprobs && !logprobs.is_empty() {
                                    Some(completion_logprobs_chunk_json(
                                        sink_tok.as_ref(),
                                        &text,
                                        start_byte,
                                        &logprobs,
                                        echo_chars + content_char_cursor,
                                    ))
                                } else {
                                    None
                                };
                                content_char_cursor += text.chars().count();
                                let chunk = sse_text_chunk(
                                    &id_s,
                                    created,
                                    &model_s,
                                    idx,
                                    &text,
                                    None,
                                    lp,
                                );
                                if sink_tx.blocking_send(chunk).is_err() {
                                    *chunks_ok = false;
                                    cancel_sink.cancel();
                                }
                            }
                        }
                    };
                    loop {
                        match recv_worker_msg(&choice, &mut started, &cancel, queue_timeout) {
                            Ok(WorkerMsg::Started) => {}
                            Ok(WorkerMsg::Event(ev)) => {
                                sink(ev, &mut chunks_ok);
                                if !chunks_ok {
                                    cancelled = true;
                                    break;
                                }
                            }
                            Ok(WorkerMsg::Done(res)) => {
                                gen_res = res;
                                break;
                            }
                            Err(f) => {
                                gen_res = Err(f);
                                break;
                            }
                        }
                    }
                }
                match gen_res {
                    Ok(sum) if chunks_ok => {
                        if cancel.is_cancelled() {
                            cancelled = true;
                            break 'outer;
                        }
                        total_completion += sum.completion_tokens;
                        metrics_req.observe_tokens(sum.completion_tokens, sum.first_token);
                        if idx == 0 {
                            req_finish = if sum.finish == "length" {
                                "length"
                            } else {
                                "stop"
                            };
                        }
                        let tail = scrubber
                            .as_mut()
                            .map(|sc| sc.finish_content(""))
                            .unwrap_or_default();
                        if !tail.is_empty() {
                            let chunk = sse_text_chunk(
                                &id2,
                                created,
                                &model_name2,
                                idx,
                                &tail,
                                None,
                                None,
                            );
                            if spawn_tx.blocking_send(chunk).is_err() {
                                cancelled = true;
                                break 'outer;
                            }
                        }
                        let chunk = sse_text_chunk(
                            &id2,
                            created,
                            &model_name2,
                            idx,
                            "",
                            Some(&sum.finish),
                            None,
                        );
                        if spawn_tx.blocking_send(chunk).is_err() {
                            cancelled = true;
                            break 'outer;
                        }
                    }
                    Ok(_) | Err(GenFailure::Cancelled) => {
                        if !chunks_ok {
                            cancel.cancel();
                        }
                        cancelled = true;
                        break 'outer;
                    }
                    Err(GenFailure::QueueTimeout) => {
                        let _ = send_sse_error(
                            &spawn_tx,
                            "request timed out waiting in queue",
                            "timeout_error",
                            "queue_timeout",
                        );
                        errored = true;
                        break 'outer;
                    }
                    Err(GenFailure::Timeout) => {
                        let _ = send_sse_error(
                            &spawn_tx,
                            "generation timed out",
                            "timeout_error",
                            "generation_timeout",
                        );
                        errored = true;
                        break 'outer;
                    }
                    Err(GenFailure::Error(msg)) => {
                        let err = json!({
                            "error": {"message": msg, "type": "server_error"}
                        });
                        let _ = spawn_tx.blocking_send(format!("data: {}\n\n", err));
                        errored = true;
                        break 'outer;
                    }
                }
            }
            if errored {
                req_finish = "error";
            } else if cancelled {
                if req_finish != "length" && req_finish != "stop" {
                    req_finish = "cancelled";
                }
            } else if req_finish == "cancelled" {
                req_finish = "stop";
            }
            metrics_req.finish(req_finish);
            if !cancelled && !errored && include_usage {
                let usage = json!({
                    "id": id2,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name2,
                    "choices": [],
                    "usage": usage_json(prompt_tokens, total_completion)
                });
                let _ = spawn_tx.blocking_send(format!("data: {}\n\n", usage));
            }
            if !cancelled {
                let _ = spawn_tx.blocking_send("data: [DONE]\n\n".to_string());
            }
        });
        let guard = CancelOnDrop(Some(cancel.clone()));
        let body_stream = async_stream::stream! {
            let _guard = guard;
            while let Some(chunk) = rx.recv().await {
                yield Ok::<String, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r.into_response()
    }
}

// ---------------------------------------------------------------------------
// Tokenization endpoints (preserved)
// ---------------------------------------------------------------------------

async fn tokenize(State(a): State<Arc<App>>, headers: HeaderMap, body: String) -> Response {
    if let Some(r) = check_auth(&a, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_err(400, &format!("invalid JSON: {e}")),
    };
    if !v.is_object() {
        return json_err(400, "tokenize request body must be a JSON object");
    }
    let has_text = v.get("text").map_or(false, |x| !x.is_null());
    let has_prompt = v.get("prompt").map_or(false, |x| !x.is_null());
    let key = if has_text {
        Some("text")
    } else if has_prompt {
        Some("prompt")
    } else {
        None
    };
    if let Some(key) = key {
        let text = match v.get(key).and_then(Value::as_str) {
            Some(t) => t,
            None => return json_err(400, &format!("'{key}' must be a string")),
        };
        let toks = a.tok.encode(text, false);
        return json_ok(json!({"tokens": toks, "count": toks.len()}));
    }
    if let Some(msgs) = v.get("messages") {
        if !msgs.is_null() {
            // Reuse the exact chat-completions validation + prompt-encoding path (messages,
            // tools/tool_choice filtering, response_format [MODEL_SETTINGS], reasoning_effort
            // and chat_template_kwargs validation, max_seq check, prompt token ids).
            let parsed = match parse_chat_request(&a, &v) {
                Ok(p) => p,
                Err(e) => return json_err(400, &e),
            };
            let ids = parsed.prompt_ids;
            return json_ok(json!({"tokens": ids, "count": ids.len()}));
        }
    }
    json_err(400, "tokenize request must contain 'text', 'prompt', or 'messages'")
}

async fn detokenize(State(a): State<Arc<App>>, headers: HeaderMap, body: String) -> Response {
    if let Some(r) = check_auth(&a, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_err(400, &format!("invalid JSON: {e}")),
    };
    let Some(toks) = v.get("tokens").and_then(|x| x.as_array()) else {
        return json_err(400, "detokenize request must contain 'tokens'");
    };
    let mut ids: Vec<u32> = Vec::with_capacity(toks.len());
    for (i, x) in toks.iter().enumerate() {
        let id = match x.as_u64() {
            Some(id) if (id as usize) < a.tok.vocab_size => id as u32,
            _ => {
                return json_err(
                    400,
                    &format!(
                        "tokens[{i}] must be an integer in [0, {}) (got {x})",
                        a.tok.vocab_size
                    ),
                )
            }
        };
        ids.push(id);
    }
    let skip = match parse_bool_opt(&v, "skip_special_tokens") {
        Ok(Some(b)) => b,
        Ok(None) => false,
        Err(e) => return json_err(400, &e),
    };
    json_ok(json!({"text": a.tok.decode(&ids, skip)}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_config_parsing_and_validation() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        let c = parse_scheduler_config(&args(&[])).unwrap();
        assert_eq!(c.max_batch, 1);
        assert_eq!(c.max_queue, 16);
        assert_eq!(c.queue_timeout, Some(Duration::from_millis(120_000)));
        assert_eq!(c.generation_timeout, None);

        let c = parse_scheduler_config(&args(&[
            "--max-batch",
            "4",
            "--max-queue=8",
            "--queue-timeout-ms",
            "2500",
            "--generation-timeout-ms",
            "9000",
        ]))
        .unwrap();
        assert_eq!(c.max_batch, 4);
        assert_eq!(c.max_queue, 8);
        assert_eq!(c.queue_timeout, Some(Duration::from_millis(2500)));
        assert_eq!(c.generation_timeout, Some(Duration::from_millis(9000)));

        // 0 disables the timeout knobs.
        let c = parse_scheduler_config(&args(&[
            "--queue-timeout-ms=0",
            "--generation-timeout-ms",
            "0",
        ]))
        .unwrap();
        assert_eq!(c.queue_timeout, None);
        assert_eq!(c.generation_timeout, None);

        // Validation errors are explicit.
        assert!(parse_scheduler_config(&args(&["--max-batch", "0"])).is_err());
        assert!(parse_scheduler_config(&args(&["--max-batch", "abc"])).is_err());
        assert!(parse_scheduler_config(&args(&["--max-batch", "65"])).is_err());
        assert!(parse_scheduler_config(&args(&["--max-queue", "0"])).is_err());
        assert!(parse_scheduler_config(&args(&["--queue-timeout-ms", "-1"])).is_err());
        assert!(parse_scheduler_config(&args(&["--generation-timeout-ms", "x"])).is_err());
    }

    #[test]
    fn cancel_reason_classifies_for_handlers() {
        let t = CancelToken::new();
        assert!(t.check().is_ok());
        t.cancel();
        let reason = t.check().unwrap_err();
        assert_eq!(reason, CancelReason::Cancelled);
        assert!(matches!(reason_to_failure(reason), GenFailure::Cancelled));

        let t2 = CancelToken::new();
        t2.set_deadline_in(Duration::from_millis(5));
        std::thread::sleep(Duration::from_millis(15));
        let reason = t2.check().unwrap_err();
        assert_eq!(reason, CancelReason::Timeout);
        assert!(matches!(reason_to_failure(reason), GenFailure::Timeout));
    }

    #[test]
    fn sampling_validation_and_logprobs() {
        let v = json!({"temperature": 0.5, "top_p": 0.9, "top_k": 3, "min_p": 0.01, "seed": 7});
        let sp = parse_sampling(&v, 100).unwrap();
        assert_eq!(sp.sampling.temperature, 0.5);
        assert_eq!(sp.sampling.top_k, 3);
        assert_eq!(sp.sampling.seed, Some(7));
        assert!(parse_sampling(&json!({"temperature": 3.0}), 100).is_err());
        assert!(parse_sampling(&json!({"top_p": 2.0}), 100).is_err());
        assert!(parse_sampling(&json!({"top_p": 0.0}), 100).is_err());
        assert!(parse_sampling(&json!({"top_p": -0.1}), 100).is_err());
        assert_eq!(parse_sampling(&json!({}), 100).unwrap().sampling.min_p, DEFAULT_MIN_P);
        assert!(parse_sampling(&json!({"repetition_penalty": 0.0}), 100).is_err());
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": false})).unwrap(), None);
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": null})).unwrap(), None);
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": true})).unwrap(), Some(0));
        assert_eq!(parse_completion_logprobs(&json!({"logprobs": 2})).unwrap(), Some(2));
        let v = json!({"logit_bias": {"5": 2.0, "1": -1.0}});
        let lb = parse_logit_bias(&v, 100).unwrap();
        assert_eq!(lb, vec![(1, -1.0), (5, 2.0)]);
        assert!(parse_logit_bias(&json!({"logit_bias": {"100": 1.0}}), 100).is_err());

        let logits = vec![0.0f32, 2.0, 1.0, f32::NEG_INFINITY];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(1),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        };
        let extra = ExtraSample::default();
        let mut rng = Rng::new(1);
        let (tok, lp) = sample_token_ext(
            &logits,
            &params,
            &extra,
            &[],
            &[],
            None,
            Some(2),
            &mut rng,
        )
        .unwrap();
        assert!(tok < 3);
        let lp = lp.unwrap();
        assert_eq!(lp.top.len(), 2);
        assert!(lp.logprob <= 0.0 && lp.logprob.is_finite());
        // Softmax probabilities of the finite entries sum to 1 in log-space.
        let p_sum: f64 = (0..3).map(|i| (logits[i] as f64 - 2.0).exp()).sum();
        let expect_top0 = (2.0f64 - 2.0).exp() / p_sum;
        assert!((lp.top[0].1.exp() as f64 - expect_top0).abs() < 1e-5);

        // Greedy chooses argmax and reports T=1 fallback logprobs.
        let greedy = SamplingParams { temperature: 0.0, ..params.clone() };
        let mut rng = Rng::new(1);
        let (tok_g, lp_g) = sample_token_ext(
            &logits,
            &greedy,
            &extra,
            &[],
            &[],
            None,
            Some(1),
            &mut rng,
        )
        .unwrap();
        assert_eq!(tok_g, 1);
        assert!(lp_g.unwrap().top[0].0 == 1);
    }

    #[test]
    fn stop_ids_and_n_validation() {
        let tok_stub_vocab = 50usize;
        assert_eq!(
            parse_stop_token_ids(&json!({"stop_token_ids": [2, 7]}), tok_stub_vocab).unwrap(),
            vec![2, 7]
        );
        assert!(parse_stop_token_ids(&json!({"stop_token_ids": [50]}), tok_stub_vocab).is_err());
        assert_eq!(parse_n(&json!({})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": 3})).unwrap(), 3);
        assert!(parse_n(&json!({"n": 0})).is_err());
        assert!(parse_n(&json!({"n": 65})).is_err());
        assert_eq!(parse_stops(&json!({"stop": ["x", "y"]})).unwrap(), vec!["x".to_string(), "y".to_string()]);
        assert_eq!(parse_stops(&json!({"stop": "x"})).unwrap(), vec!["x".to_string()]);
        assert!(parse_stops(&json!({"stop": ["x", ""]})).is_err());
        assert!(parse_stops(&json!({"stop": ""})).is_err());
        assert!(parse_stops(&json!({"stop": ["a", "b", "c", "d", "e"]})).is_err());
        assert!(parse_stops(&json!({"stop": [1]})).is_err());
    }

    #[test]
    fn schema_guard_thinks_then_masks_json() {
        let rf = json!({"type":"json_schema","json_schema":{"name":"t","schema":{"type":"object"}}});
        let mut mask = crate::json_schema::compile_response_format(&rf).unwrap().unwrap();
        // Synthetic tiny vocab: token ids 1000.. are bytes; schema root object allows '{' and '}'.
        let pieces: Vec<(u32, Vec<u8>)> = vec![
            (1000, b"{".to_vec()),
            (1001, b"}".to_vec()),
            (1002, b" ".to_vec()),
        ];
        mask.set_vocab(pieces);
        let mut guard = SchemaGuard::new(Arc::new(mask));
        let bits: Vec<u32> = (*guard.allowed_bitset().unwrap()).clone();
        let has = |bits: &[u32], id: u32| {
            let w = (id as usize) >> 5;
            bits.get(w).map_or(false, |&word| ((word >> (id as usize & 31)) & 1) != 0)
        };
        assert!(has(&bits, TOK_BEGIN_THINK), "think start allowed before output");
        assert!(has(&bits, 1000), "json object start allowed");
        assert!(!has(&bits, TOK_END_THINK));
        assert_eq!(guard.step(TOK_BEGIN_THINK), SchemaStep::Continue);
        assert!(guard.allowed_bitset().is_none(), "deferred during thinking");
        assert_eq!(guard.step(TOK_END_THINK), SchemaStep::Continue);
        let bits: Vec<u32> = (*guard.allowed_bitset().unwrap()).clone();
        assert!(has(&bits, 1000));
        assert!(!has(&bits, TOK_BEGIN_THINK), "think not allowed once JSON is armed");
        assert_eq!(guard.step(1000), SchemaStep::Continue);
        assert_eq!(guard.step(1001), SchemaStep::Complete);
    }

    #[test]
    fn parse_messages_accepts_image_content_parts() {
        let v = json!([
            {"role": "user", "content": "plain text"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look at "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "image", "image": "data:image/jpeg;base64,BBBB"},
                    {"type": "input_image", "base64": "CCCC"},
                    {"type": "text", "text": " done"}
                ]
            }
        ]);
        let msgs = parse_messages(&v).unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].parts.is_empty());
        assert_eq!(msgs[1].content, "look at  done");
        assert_eq!(msgs[1].parts.len(), 5);
        assert_eq!(msgs[1].parts[0], ContentPart::Text("look at ".into()));
        assert_eq!(
            msgs[1].parts[1],
            ContentPart::ImageUrl("data:image/png;base64,AAAA".into())
        );
        assert_eq!(
            msgs[1].parts[2],
            ContentPart::ImageUrl("data:image/jpeg;base64,BBBB".into())
        );
        assert_eq!(
            msgs[1].parts[3],
            ContentPart::ImageUrl("data:image/png;base64,CCCC".into())
        );
        assert_eq!(msgs[1].parts[4], ContentPart::Text(" done".into()));

        // Malformed image parts are rejected with 400-worthy messages.
        for bad in [
            json!([{"role":"user","content":[{"type":"image_url","image_url":{}}]}]),
            json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":""}}]}]),
            json!([{"role":"user","content":[{"type":"video_url","video_url":{"url":"x"}}]}]),
        ] {
            assert!(parse_messages(&bad).is_err(), "should reject {bad}");
        }
    }
}
