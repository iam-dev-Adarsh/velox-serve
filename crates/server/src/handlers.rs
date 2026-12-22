// velox-server — axum handlers.
use super::pacing::stream_completion;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Json;
use futures::Stream;
use serde_json::json;
use std::sync::Arc;
use std::convert::Infallible;
use velox_engine::{Engine, FakeEngine};
use velox_common::ChatCompletionRequest;

/// OpenAI-compatible chat completions (SSE streaming).
pub async fn chat_completions(
    State(_state): State<Arc<super::ServerState>>,
    req: Json<ChatCompletionRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let req = req.0;

    tracing::info!(
        "completion request: model={} max_tokens={:?} messages={}",
        req.model, req.max_tokens, req.messages.len()
    );

    let max_tokens = req.max_tokens.unwrap_or(64);
    let engine: Box<dyn Engine> =
        Box::new(FakeEngine::new("FakeEngine (vertical slice — no GPU)"));
    let req = ChatCompletionRequest {
        max_tokens: Some(max_tokens),
        ..req
    };

    let stream = stream_completion(engine, req);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

pub async fn health() -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
        "engine": "velox-server",
        "version": "0.1.0",
    }))
}

pub async fn metrics() -> Json<serde_json::Value> {
    Json(json!({
        "engine": "velox-server",
        "version": "0.1.0",
        "model": "FakeEngine (vertical slice)",
        "note": "Prometheus /metrics with real telemetry when GGUF engine is loaded.",
    }))
}
