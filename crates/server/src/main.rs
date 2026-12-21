use axum::{
    extract::State,
    response::sse::{Event, KeepAlive, Sse},
    routing::post, Json, Router,
};
use clap::Parser;
use futures::Stream;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tower_http::cors::{Any, CorsLayer};
use tokio_stream::wrappers::ReceiverStream;
use tracing_subscriber::EnvFilter;
use velox_common::GenerateRequest;
use velox_engine::{Engine, FakeEngine, GgufEngine};

#[derive(Parser, Debug)]
#[command(name = "velox-server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    #[arg(long, default_value_t = 30)]
    delay_ms: u64,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState { engine: Arc<dyn Engine> }

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let args = Args::parse();

    let engine: Arc<dyn Engine> = if let Some(model_path) = &args.model {
        let tok_path = args.tokenizer.clone().unwrap_or_else(|| {
            model_path.parent().unwrap_or_else(|| std::path::Path::new("."))
                .join("tokenizer.json")
        });
        tracing::info!("loading GGUF model from {}", model_path.display());
        Arc::new(GgufEngine::new(model_path, tok_path))
    } else {
        tracing::info!("no model specified, using stub engine");
        Arc::new(FakeEngine { delay_ms: args.delay_ms })
    };

    let state = AppState { engine };

    let app = Router::new()
        .route("/generate", post(generate))
        .layer(CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any))
        .with_state(state);

    let listener = TcpListener::bind(&args.addr).await?;
    tracing::info!("velox-server listening on {}", args.addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Sse<Pin<Box<dyn Stream<Item = Result<Event, axum::Error>> + Send>>> {
    let stream: Pin<Box<dyn Stream<Item = Result<Event, axum::Error>> + Send>> =
        match state.engine.generate(req).await {
            Ok(s) => {
                let mapped = s.map(|chunk| {
                    Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()))
                });
                Box::pin(mapped)
            }
            Err(e) => {
                tracing::error!("generate failed: {e}");
                let (tx, rx) = mpsc::channel(1);
                let _ = tx.send(Ok(Event::default().data(format!("[error: {e}]")))).await;
                drop(tx);
                Box::pin(ReceiverStream::new(rx))
            }
        };
    Sse::new(stream).keep_alive(KeepAlive::default())
}
