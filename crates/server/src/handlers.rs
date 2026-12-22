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
    State(state): State<Arc<super::ServerState>>,
    req: Json<ChatCompletionRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let req = req.0;

    let preview: String = req
        .messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(80)
        .collect();
    tracing::info!(
        "completion request: model={} max_tokens={:?} messages={} prompt={:?}",
        req.model,
        req.max_tokens,
        req.messages.len(),
        preview
    );

    let max_tokens = req.max_tokens.unwrap_or(64);
    let engine: Box<dyn Engine> = match &state.engine_factory {
        Some(factory) => factory(),
        None => Box::new(FakeEngine::new("FakeEngine (vertical slice — no GPU)")),
    };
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

pub async fn metrics(State(state): State<Arc<super::ServerState>>) -> Json<serde_json::Value> {
    let telemetry = state.engine_factory.as_ref().map(|factory| factory().telemetry());
    let (model, kv_cache) = match telemetry {
        Some(t) => (
            "GGUF engine",
            json!({
                "total_blocks": t.kv_blocks_total,
                "free_blocks": t.kv_blocks_free,
                "used_blocks": t.kv_blocks_used,
                "prefix_cache_hits": t.prefix_cache_hits,
                "prefix_cache_misses": t.prefix_cache_misses,
                "prefix_cache_hit_rate": t.prefix_cache_hit_rate,
            }),
        ),
        None => (
            "FakeEngine (vertical slice)",
            json!({
                "total_blocks": null,
                "free_blocks": null,
                "used_blocks": null,
                "prefix_cache_hits": null,
                "prefix_cache_misses": null,
                "prefix_cache_hit_rate": null,
            }),
        ),
    };
    Json(json!({
        "engine": "velox-server",
        "version": "0.1.0",
        "model": model,
        "kv_cache": kv_cache,
    }))
}
