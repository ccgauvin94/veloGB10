//! `hy4::serve` — Production OpenAI-compatible HTTP/SSE server & speculative worker for
//! `HYV4Flash` (`Hy4-flash-VeloQ1-2.00bpw-Speed` & `Hy4-flash-VeloQ1-3.35bpw-Quality`).
//!
//! Default server settings follow global standards (`--host 0.0.0.0 --port 9000`,
//! `--max-seq-len 262144`, `--max-tokens 65536`, `--max-batch 1..=32`).

pub mod http;
pub mod metrics;
mod sched;

use self::http::{router, AppState, HttpSettings};
use self::sched::{run_continuous_scheduler, AsciiIntTable, WorkerCtx};
use crate::hy4::config::{is_hy4_dir, Hy4Config, Hy4Options, MAX_LANES};
use crate::hy4::model::{
    kv::{Hy4PrefixSnapshot, Hy4SequenceState, KvMode},
    spec::RowSampleCfg,
    Hy4Engine, Hy4Scratch,
};
use crate::hy4::pack::Hy4Pack;
use crate::hy4::tok::load_tokenizer;
use crate::hy4::tp::launch::boot_head;
use crate::hy4::tp::shard::Hy4Shard;
use crate::hy4::tp::xport::Hy4Xport;
use crate::hy4::tp::Hy4TpOp;
use crate::hy4::vision::Hy4PreparedImage;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

pub const DEFAULT_CTX: usize = 262_144;
pub const DEFAULT_MAX_TOKENS: usize = 65_536;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
pub const PREFIX_CACHE_MAX_ENTRIES: usize = 32;
pub const PREFIX_CACHE_MAX_TOKENS: usize = 262_144;

pub fn is_hy4_pack(dir: &str) -> bool {
    is_hy4_dir(Path::new(dir))
}

#[derive(Clone, Copy, Debug)]
pub enum EndReason {
    Stop,
    Length,
    LoopDetected,
}

pub enum WorkerEvent {
    Admitted(usize),
    Logprob(crate::request_opts::TokenLogprob),
    Token(u32),
    Done(EndReason),
    Error(String),
}

pub struct Job {
    pub prompt_ids: Vec<u32>,
    pub images: Vec<Hy4PreparedImage>,
    pub vis_pos_map: Option<Vec<i32>>,
    pub pos3_flat: Vec<i32>,
    pub vl_digest: u64,
    pub max_new_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub sample: RowSampleCfg,
    pub seed: u64,
    pub eos_ids: Vec<u32>,
    pub think_budget: Option<usize>,
    pub schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub loop_detect: Option<(usize, usize)>,
    pub logprobs: Option<u8>,
    pub tx: mpsc::UnboundedSender<WorkerEvent>,
}

pub struct WorkerHandle {
    tx: mpsc::UnboundedSender<Job>,
    alive: Arc<AtomicBool>,
}

impl WorkerHandle {
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    pub fn submit(&self, job: Job) -> std::result::Result<(), ()> {
        self.tx.send(job).map_err(|_| ())
    }
}

struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

pub struct Setup {
    pub settings: HttpSettings,
    pub tp: usize,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub opts: Hy4Options,
    pub host: String,
    pub port: u16,
}

pub fn default_sampling(dir: &Path) -> (f32, f32, usize) {
    crate::request_opts::load_gen_sampling_defaults(dir, 0.9, 1.0, 0)
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let cfg = Hy4Config::from_dir(dir)?;
    let opts = Hy4Options::from_args(args, &cfg)?;

    let tp_asked: usize = crate::parse_tp_world(args).unwrap_or(1);
    let tp = match tp_asked {
        0 | 1 => 1,
        2 => 2,
        3 => 3,
        4 | 5 => 4,
        6 | 7 => 6,
        _ => 8,
    };

    let max_seq_len = arg("--max-seq-len")
        .map(|s| s.parse::<usize>())
        .transpose()
        .context("--max-seq-len")?
        .unwrap_or(DEFAULT_CTX)
        .min(cfg.max_position_embeddings);
    let max_batch = arg("--max-batch")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, MAX_LANES);
    let kv_mode = KvMode::from_opts_checked()?;
    let loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    let (temperature, top_p, top_k) = default_sampling(dir);

    let settings = HttpSettings {
        model_name: crate::server::resolve_model_name(
            arg("--model-name").as_deref(),
            arg("--served-model-name").as_deref(),
            model_dir,
        ),
        vision_cfg: cfg.vision.clone(),
        eos_ids: cfg.eos_token_ids.clone(),
        image_token_id: cfg.image_token_id,
        image_max_tokens: arg("--image-max-tokens")
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_MAX_IMAGE_TOKENS),
        cfg,
        max_seq_len,
        default_max_tokens: Some(
            arg("--max-tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(DEFAULT_MAX_TOKENS),
        ),
        temperature,
        top_p,
        top_k,
        loop_detect,
        default_think_budget: crate::opt_or_arg(args, "--think-budget")
            .and_then(|s| s.parse::<usize>().ok()),
        reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults::from_args(args),
    };

    Ok(Setup {
        settings,
        tp,
        max_batch,
        max_seq_len,
        kv_mode,
        opts,
        host: arg("--host").unwrap_or_else(|| "0.0.0.0".into()),
        port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000),
    })
}

pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("hy4"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family(
        "hy4",
        su.tp,
        vec![
            crate::family_defaults::resolved("kv-cache", su.kv_mode.label()),
            crate::family_defaults::resolved("dense-dtype", su.opts.dense_dtype.label()),
            crate::family_defaults::resolved("prefix-cache", if su.opts.kv_prefix_cache { "on" } else { "off" }),
            crate::family_defaults::resolved("tfq5-prefill", su.opts.tfq5_prefill.as_str()),
        ],
    );
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?}: Kelly-Stall + Sarathi active on Hy4"
    ));

    let dir = Path::new(model_dir);
    let tok = load_tokenizer(dir)?;

    let (mut engine, mut tp_coord) = if su.tp >= 2 {
        let boot = boot_head(args, dir, su.tp, &su.opts)?;
        crate::boot_report::notice(&format!("hy4 TP={}: {}", su.tp, boot.describe));
        (boot.engine, Some(boot.coord))
    } else {
        let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
        let pack = Hy4Pack::open(dir)?;
        let shard = Hy4Shard::new(&pack.cfg, 1, 0)?;
        let weights = crate::hy4::gpu::weights::Hy4Weights::load(
            &dev,
            &pack,
            &shard,
            su.opts.dfly_enabled,
            su.opts.vision_enabled,
            su.opts.dense_dtype.into(),
        )?;
        pack.evict_cache();
        let xport = Hy4Xport::solo(weights.cfg.hidden_size);
        let eng = Hy4Engine::new(&dev, weights, xport, !su.opts.no_cuda_graph)?;
        (eng, None)
    };

    if tp_coord.is_some() {
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
    }

    let mut scratch = Hy4Scratch::alloc(&engine.dev, &engine.weights.cfg, &engine.weights.shard, su.max_seq_len)?;
    let (mut seq_slots, vmm_pool) = Hy4SequenceState::alloc_serve_slots(
        &engine.dev,
        &engine.weights.cfg,
        &engine.weights.shard,
        su.max_batch,
        su.max_seq_len,
        su.kv_mode,
        true,
    )?;
    if let Some(c) = tp_coord.as_mut() {
        let digest = vmm_pool.as_ref().map_or(0, |p| p.boot_digest());
        c.broadcast(&Hy4TpOp::VmmBootAgree { digest })?;
    }
    crate::kv_vmm::bind_notice();

    crate::uma_mem::trim(&engine.dev);
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5], "hy4")?;

    metrics::mark_start();
    metrics::set(&metrics::SERVING, 1);
    metrics::set(&metrics::WORLD, su.tp as u64);
    metrics::set(&metrics::PREFIX_ON, if su.opts.kv_prefix_cache { 1 } else { 0 });
    let dfly_blk = if su.opts.dfly_enabled {
        engine.weights.cfg.dfly.as_ref().map_or(0, |d| {
            let def_b = if crate::hy4::model::spec::dfly_adapt_opt() {
                d.block_size.min(6)
            } else {
                d.block_size.min(4)
            };
            crate::hy4::model::spec::dfly_block_opt()
                .unwrap_or(def_b)
                .clamp(2, d.block_size)
                .min(8)
        })
    } else {
        0
    };
    crate::tel::set_boot(su.tp, dfly_blk);

    let tok_bytes = std::fs::read(dir.join("tokenizer.json")).unwrap_or_default();
    let vocab_sz = engine.weights.cfg.vocab_size as u32;
    let max_batch = su.max_batch;
    let max_seq_len = su.max_seq_len;
    let kv_mode = su.kv_mode;
    let opts_worker = su.opts.clone();
    let tok_worker = Arc::clone(&tok);

    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<Job>();
    let alive = Arc::new(AtomicBool::new(true));
    let alive_worker = alive.clone();

    std::thread::Builder::new()
        .name("hy4-gpu-worker".into())
        .spawn(move || {
            let _guard = AliveGuard(alive_worker);
            crate::cpu_affinity::ensure_worker_mask(&[5]);
            crate::net::pin_thread(5);
            if tp_coord.is_some() {
                crate::kv_vmm::note_tp_role();
            }

            let int_tbl = AsciiIntTable::build(&tok_worker, vocab_sz as usize);
            crate::copy_prefill::set_max_rows(crate::copy_prefill::CPV_MAX_ROWS_DEFAULT);
            crate::copy_prefill::set_state(crate::copy_prefill::State::NotAsked);

            let mut copy_rec = if opts_worker.copy_span && opts_worker.history_drafts {
                let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, vocab_sz);
                Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
            } else {
                None
            };
            let reprobe_cfg = crate::mtp_reprobe::ReProbeCfg::default();
            let mut prefix_pool: crate::prefix_pool::Pool<(u64, u64, Hy4PrefixSnapshot)> =
                crate::prefix_pool::Pool::new(crate::prefix_pool::cap_bytes_from_opts(8));

            let dwarp_world = engine.xport.world;
            let mut ctx = WorkerCtx {
                engine: &mut engine,
                sc: &mut scratch,
                slots: &mut seq_slots,
                vmm_pool: vmm_pool.as_ref(),
                tp_coord: &mut tp_coord,
                tok: &tok_worker,
                opts: &opts_worker,
                int_tbl: &int_tbl,
                prefix_pool: &mut prefix_pool,
                copy_rec: &mut copy_rec,
                reprobe_cfg: &reprobe_cfg,
                dwarp_ctrl: crate::hy4::model::spec::Hy4DwarpController::new(dwarp_world),
                max_batch,
                max_seq_len,
                kv_mode,
            };
            run_continuous_scheduler(&mut ctx, &mut job_rx);
            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&Hy4TpOp::Shutdown);
            }
            drop(ctx);
            drop(seq_slots);
            drop(vmm_pool);
        })?;

    let worker = Arc::new(WorkerHandle { tx: job_tx, alive });
    let otel_sink = crate::otel::sink_from_args(args, &su.settings.model_name, (su.tp >= 2).then_some(su.tp as u32))?;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let spec_label = if su.opts.dfly_enabled && su.opts.copy_span {
        "dfly2+copy+leviathan"
    } else if su.opts.dfly_enabled {
        "dfly2+leviathan"
    } else if su.opts.copy_span {
        "copy+suffix"
    } else {
        "plain"
    };

    let app = Arc::new(AppState {
        settings: su.settings.clone(),
        tok,
        worker,
        created,
        otel: otel_sink.clone(),
    });

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let addr = crate::server::http_bind_addr(su.port).unwrap_or_else(|_| {
            format!("{}:{}", su.host, su.port)
                .parse()
                .unwrap_or_else(|_| std::net::SocketAddr::from(([0, 0, 0, 0], su.port)))
        });
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "hy4",
            model: &su.settings.model_name,
            tp: su.tp as u32,
            ctx: su.max_seq_len,
            batch: su.max_batch,
            kv: su.kv_mode.label(),
            prefix: if su.opts.kv_prefix_cache { "on" } else { "off" },
            mtp: if su.opts.dfly_enabled { "on" } else { "off" },
            spec: spec_label,
            port: su.port,
            url: format!("http://{addr}"),
        });
        crate::kv_vmm::bind_notice();
        axum::serve(listener, router(app))
            .tcp_nodelay(true)
            .await
            .context("axum serve")
    })
}
