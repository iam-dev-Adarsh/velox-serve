use axum::{
    extract::State,
    response::sse::{Event, KeepAlive, Sse},
    routing::post,
    Json, Router,
};
use clap::Parser;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_stream::StreamExt;
use tracing_subscriber::EnvFilter;
use velox_common::{GenerateRequest, TokenChunk};
use velox_engine::{Engine, FakeEngine};

#[derive(Parser, Debug)]
#[command(name = "velox-server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    #[arg(long, default_value_t = 30)]
    delay_ms: u64,
}

#[derive(Clone)]
struct AppState {
    engine: Arc<dyn Engine>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let args = Args::parse();
    let state = AppState {
        engine: Arc::new(FakeEngine { delay_ms: args.delay_ms }),
    };

    let app = Router::new()
        .route("/generate", post(generate))
        .with_state(state);

    let listener = TcpListener::bind(&args.addr).await?;
    tracing::info!("velox-server listening on {}", args.addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, axum::Error>>> {
    let stream = state.engine.generate(req).await.unwrap();
    let sse = stream.map(|chunk: TokenChunk| {
        Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()))
    });
    Sse::new(sse).keep_alive(KeepAlive::default())
}
