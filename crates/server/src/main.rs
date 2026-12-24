// velox-server — axum HTTP + SSE streaming endpoint.
mod handlers;
mod rate_limit;
mod pacing;
mod auth;
mod scheduler;

use std::net::SocketAddr;
use anyhow::Result;
use clap::Parser;
use tracing::{info};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use tower_http::cors::{Any, CorsLayer};
use std::sync::Arc;

use velox_engine::{Engine, GgufEngine, GgufInner};

/// Creates one engine handle per request, sharing weights across requests.
pub type EngineFactory = Arc<dyn Fn() -> Box<dyn Engine> + Send + Sync>;

/// Default GGUF model path, relative to the repo root.
const DEFAULT_MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";

#[derive(Parser, Debug)]
#[command(name = "velox-server", about = "High-throughput LLM inference runtime")]
struct Args {
    /// HTTP listen address
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: SocketAddr,

    /// Model path for the GGUF engine (default: models/qwen2.5-0.5b-instruct-q4_k_m.gguf if present, else FakeEngine)
    #[arg(long)]
    model: Option<std::path::PathBuf>,

    /// Tokenizer JSON path (default: tokenizer.json next to the model)
    #[arg(long)]
    tokenizer: Option<std::path::PathBuf>,

    /// Draft model path for speculative decoding
    #[arg(long)]
    draft_model: Option<std::path::PathBuf>,

    /// Speculative lookahead K (default 4, clamp [2,4])
    #[arg(long, default_value_t = 4)]
    draft_k: usize,

    /// Bearer token for API auth (off by default — no auth when absent)
    #[arg(long)]
    api_token: Option<String>,

    /// Force the FakeEngine path (uses the continuous batching scheduler)
    #[arg(long)]
    fake: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("velox_server=info".parse().expect("bad filter directive")),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    let args = Args::parse();

    // Real GGUF engine when a model file is available; otherwise the
    // deterministic FakeEngine keeps the vertical slice working.
    if let Some(path) = &args.model {
        if !path.exists() {
            anyhow::bail!("model not found: {}", path.display());
        }
    }
    let model = args.model.clone().or_else(|| {
        let default = std::path::PathBuf::from(DEFAULT_MODEL);
        default.exists().then_some(default)
    });
    if let Some(path) = &args.draft_model {
        if !path.exists() {
            anyhow::bail!("draft model not found: {}", path.display());
        }
    }
    let draft_model = args.draft_model.clone();
    let engine_factory: Option<EngineFactory> = model.filter(|_| !args.fake).map(|model_path| {
        let tokenizer_path = args.tokenizer.clone().unwrap_or_else(|| {
            let sibling = model_path
                .parent()
                .map(|dir| dir.join("tokenizer.json"))
                .unwrap_or_else(|| std::path::PathBuf::from("tokenizer.json"));
            if sibling.exists() {
                sibling
            } else {
                std::path::PathBuf::from("tokenizer.json")
            }
        });
        let draft_path = draft_model.clone();
        info!(
            "engine: GGUF model {} (tokenizer {}, draft {})",
            model_path.display(),
            tokenizer_path.display(),
            draft_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "off".to_string())
        );
        let shared: Arc<GgufInner> =
            GgufEngine::shared_with_draft(&model_path, &tokenizer_path, draft_path.as_deref());
        let draft_k = args.draft_k;
        let factory: EngineFactory =
            Arc::new(move || Box::new(GgufEngine::session_with_k(&shared, draft_k)));
        factory
    });
    if engine_factory.is_none() {
        info!(
            "engine: FakeEngine (no GGUF model at {}; pass --model <path> for real inference)",
            DEFAULT_MODEL
        );
    }

    // Continuous batching scheduler on the FakeEngine path (no GGUF model or
    // --fake). The GGUF engine path stays on the serialized single-model stream.
    let (scheduler, scheduler_metrics) = if engine_factory.is_none() {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        let metrics = Arc::new(scheduler::SchedulerMetrics::default());
        let sched = scheduler::Scheduler::new(
            scheduler::SchedulerConfig::default(),
            rx,
            Box::new(scheduler::FakeSeqModel),
            metrics.clone(),
        );
        tokio::spawn(sched.run());
        info!(
            "scheduler: continuous batching active (max {} sequences, {} token context, {} KV blocks)",
            scheduler::MAX_RUNNING,
            scheduler::MAX_CONTEXT,
            scheduler::SchedulerConfig::default().total_blocks
        );
        (Some(tx), Some(metrics))
    } else {
        (None, None)
    };

    let limiter = Arc::new(rate_limit::RateLimiter::new());

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    // CORS must be added after the routes so it wraps them, and last so it is
    // the outermost layer (headers are present on error responses too).
    let app = axum::Router::new()
        .route("/v1/chat/completions", axum::routing::post(handlers::chat_completions))
        .route("/health", axum::routing::get(handlers::health))
        .route("/metrics", axum::routing::get(handlers::metrics))
        .layer(axum::middleware::from_fn_with_state(
            args.api_token.clone(),
            auth::require_auth,
        ))
        .layer(axum::middleware::from_fn_with_state(
            limiter.clone(),
            rate_limit::token_bucket_middleware,
        ))
        .layer(cors)
        .with_state(Arc::new(ServerState {
            engine_factory,
            scheduler,
            scheduler_metrics,
            _api_token: args.api_token,
            _limiter: limiter,
        }));

    info!("velox-server listening on http://{}", args.addr);
    let listener = tokio::net::TcpListener::bind(args.addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

struct ServerState {
    engine_factory: Option<EngineFactory>,
    scheduler: Option<tokio::sync::mpsc::Sender<scheduler::SchedulerCommand>>,
    scheduler_metrics: Option<Arc<scheduler::SchedulerMetrics>>,
    _api_token: Option<String>,
    _limiter: Arc<rate_limit::RateLimiter>,
}
