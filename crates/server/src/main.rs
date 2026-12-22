// velox-server — axum HTTP + SSE streaming endpoint.
mod handlers;
mod rate_limit;
mod pacing;
mod auth;

use std::net::SocketAddr;
use anyhow::Result;
use clap::Parser;
use tracing::{info};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use tower_http::cors::{Any, CorsLayer};
use std::sync::Arc;

use velox_engine::Engine;

#[derive(Parser, Debug)]
#[command(name = "velox-server", about = "High-throughput LLM inference runtime")]
struct Args {
    /// HTTP listen address
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: SocketAddr,

    /// Model path for the GGUF engine (default: use FakeEngine)
    #[arg(long)]
    model: Option<std::path::PathBuf>,

    /// Draft model path for speculative decoding
    #[arg(long)]
    draft_model: Option<std::path::PathBuf>,

    /// Speculative lookahead K (default 5, clamp [2,6])
    #[arg(long, default_value_t = 5)]
    draft_k: usize,

    /// Bearer token for API auth (off by default — no auth when absent)
    #[arg(long)]
    api_token: Option<String>,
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

    // Vertical slice: always use a per-request FakeEngine (handlers creates one
    // for each completion). The shared engine is None until the GGUF backend is
    // wired in (then set to Some(load_gguf_engine(args.model))).
    let engine: Option<Box<dyn Engine>> = None;

    let limiter = Arc::new(rate_limit::RateLimiter::new());

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = axum::Router::new()
        .layer(cors)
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
        .with_state(Arc::new(ServerState {
            _engine: engine,
            _api_token: args.api_token,
            _limiter: limiter,
        }));

    info!("velox-server listening on http://{}", args.addr);
    let listener = tokio::net::TcpListener::bind(args.addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

struct ServerState {
    _engine: Option<Box<dyn Engine>>,
    _api_token: Option<String>,
    _limiter: Arc<rate_limit::RateLimiter>,
}
