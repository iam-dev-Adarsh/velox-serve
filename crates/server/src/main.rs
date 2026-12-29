// velox-server — axum HTTP + SSE streaming endpoint.
mod auth;
mod handlers;
mod metrics;
mod openai;
mod pacing;
mod rate_limit;
mod scheduler;
mod sse;

use anyhow::Result;
use clap::Parser;
use std::net::SocketAddr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use tower_http::cors::{Any, CorsLayer};

use velox_engine::{GgufEngine, GgufInner};

/// Real GGUF engine shared state plus the draft lookahead for the scheduler.
pub type RealEngine = (Arc<GgufInner>, usize);

/// Default GGUF model path, relative to the repo root.
const DEFAULT_MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";

#[derive(Parser, Debug)]
#[command(
    name = "velox-server",
    version,
    about = "High-throughput LLM inference runtime"
)]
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

    /// Draft tokens per speculative round K (default 3, max 3)
    #[arg(long = "draft-tokens", alias = "draft-k", default_value_t = 3)]
    draft_k: usize,

    /// Legacy single Bearer token for API auth (off by default; VELOX_API_KEYS takes tenant:key pairs)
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

    let mut loaded_tokenizer: Option<Arc<tokenizers::Tokenizer>> = None;
    let mut real_engine: Option<RealEngine> = None;
    if let Some(model_path) = model.filter(|_| !args.fake) {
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
        if tokenizer_path.exists() {
            match tokenizers::Tokenizer::from_file(&tokenizer_path) {
                Ok(tok) => loaded_tokenizer = Some(Arc::new(tok)),
                Err(err) => tracing::warn!(
                    "tokenizer {} could not be loaded ({err}); using word-count token estimates",
                    tokenizer_path.display()
                ),
            }
        }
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
        if let Err(err) = shared.ensure_ready() {
            tracing::error!("engine init failed: {err}");
        }
        real_engine = Some((shared, args.draft_k));
    } else {
        info!(
            "engine: FakeEngine (no GGUF model at {}; pass --model <path> for real inference)",
            DEFAULT_MODEL
        );
    }

    // One continuous batching scheduler runs both the fake and the real GGUF
    // engine. Each running sequence has its own KV state; the block pool and
    // preemption limit concurrency.
    let (model_box, config): (Box<dyn scheduler::SequenceModel>, scheduler::SchedulerConfig) =
        if let Some((shared, draft_k)) = real_engine {
            let budget = shared.kv_block_budget();
            let cfg = scheduler::SchedulerConfig {
                total_blocks: budget,
                ..Default::default()
            };
            info!(
                "scheduler: real GGUF engine, KV budget {budget} blocks ({} tokens, draft_k {draft_k})",
                budget * scheduler::BLOCK_TOKENS
            );
            (
                Box::new(scheduler::GgufSeqModel::new(shared, draft_k)),
                cfg,
            )
        } else {
            (Box::new(scheduler::FakeSeqModel), scheduler::SchedulerConfig::default())
        };
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let sched_metrics = Arc::new(scheduler::SchedulerMetrics::default());
    let sched = scheduler::Scheduler::new(config, rx, model_box, sched_metrics.clone());
    tokio::spawn(sched.run());
    info!(
        "scheduler: continuous batching active (max {} sequences, {} token context, {} KV blocks)",
        scheduler::MAX_RUNNING,
        scheduler::MAX_CONTEXT,
        config.total_blocks
    );
    let (scheduler, scheduler_metrics) = (Some(tx), Some(sched_metrics));

    let metrics = Arc::new(metrics::Metrics::default());

    let auth_config = auth::AuthConfig::from_env(args.api_token.clone());
    if auth_config.requires_auth() {
        info!(
            "auth: Bearer keys active ({} tenants from VELOX_API_KEYS / --api-token)",
            auth_config.tenant_count()
        );
    } else {
        info!("auth: off (set VELOX_API_KEYS=tenant:key,... or --api-token to require a Bearer key)");
    }
    let auth_state = Arc::new(auth::AuthState {
        config: auth_config,
        metrics: metrics.clone(),
    });

    let limiter = rate_limit::RateLimiter::from_env().await;
    let rate_state = Arc::new(rate_limit::RateLimitState {
        limiter,
        metrics: metrics.clone(),
    });

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let state = Arc::new(ServerState {
        scheduler,
        scheduler_metrics,
        metrics: metrics.clone(),
        tokenizer: loaded_tokenizer,
        next_seq: AtomicU64::new(1),
    });

    // Layer order from outside in: cors -> auth -> metrics -> rate limit -> route.
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            axum::routing::post(handlers::chat_completions),
        )
        .route("/", axum::routing::get(handlers::root))
        .route("/health", axum::routing::get(handlers::health))
        .route("/metrics", axum::routing::get(handlers::metrics))
        .layer(axum::middleware::from_fn_with_state(
            rate_state,
            rate_limit::token_bucket_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            metrics.clone(),
            metrics::metrics_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            auth_state,
            auth::require_auth,
        ))
        .layer(cors)
        .with_state(state);

    info!("velox-server listening on http://{}", args.addr);
    let listener = tokio::net::TcpListener::bind(args.addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

pub struct ServerState {
    pub scheduler: Option<tokio::sync::mpsc::Sender<scheduler::SchedulerCommand>>,
    pub scheduler_metrics: Option<Arc<scheduler::SchedulerMetrics>>,
    pub metrics: Arc<metrics::Metrics>,
    pub tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    pub next_seq: AtomicU64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_flag_prints_package_version() {
        let err = Args::try_parse_from(["velox-server", "--version"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert_eq!(
            err.to_string().trim(),
            concat!("velox-server ", env!("CARGO_PKG_VERSION"))
        );
    }
}
