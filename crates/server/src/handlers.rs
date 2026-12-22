// velox-server — axum handlers.
use super::pacing::stream_completion;
use super::scheduler::{SchedulerCommand, SeqEvent};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Json;
use futures::Stream;
use serde_json::json;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use velox_common::ChatCompletionRequest;
use velox_engine::{Engine, FakeEngine};

type SseStream = Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>;

/// OpenAI-compatible chat completions (SSE streaming).
///
/// When the server runs the FakeEngine path the request goes through the
/// continuous batching scheduler (bounded command channel + per-sequence
/// reply channel). With a real GGUF model the request uses the engine stream.
pub async fn chat_completions(
    State(state): State<Arc<super::ServerState>>,
    req: Json<ChatCompletionRequest>,
) -> Sse<SseStream> {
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

    if let Some(scheduler) = state.scheduler.clone() {
        let stream = scheduler_completion(scheduler, state.clone(), req, max_tokens);
        return Sse::new(stream).keep_alive(KeepAlive::default());
    }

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

/// Submit one request to the scheduler and pump its reply channel into SSE
/// events. Ends with the usual telemetry event.
fn scheduler_completion(
    scheduler: mpsc::Sender<SchedulerCommand>,
    state: Arc<super::ServerState>,
    req: ChatCompletionRequest,
    max_tokens: usize,
) -> SseStream {
    let prompt = req
        .messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let (reply_tx, reply_rx) = mpsc::channel::<SeqEvent>(64);
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let start = Instant::now();
        let mut first_token: Option<Instant> = None;
        let mut tokens = 0usize;
        let mut reply_rx = reply_rx;

        let cmd = SchedulerCommand::Submit {
            prompt,
            max_tokens,
            priority: 1,
            reply: reply_tx,
        };
        if scheduler.send(cmd).await.is_err() {
            let _ = sse_tx
                .send(Ok(Event::default().data("[error: scheduler stopped]")))
                .await;
            return;
        }

        while let Some(ev) = reply_rx.recv().await {
            match ev {
                SeqEvent::Token(text) => {
                    if first_token.is_none() {
                        first_token = Some(Instant::now());
                    }
                    tokens += 1;
                    if sse_tx.send(Ok(Event::default().data(text))).await.is_err() {
                        break;
                    }
                }
                SeqEvent::Error(msg) => {
                    let _ = sse_tx
                        .send(Ok(Event::default().data(format!("[error: {msg}]"))))
                        .await;
                    break;
                }
                SeqEvent::Done => break,
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        let ttft_ms = first_token
            .map(|t| (t - start).as_secs_f64() * 1000.0)
            .unwrap_or(elapsed * 1000.0);
        let tok_per_s = if elapsed > 0.0 && tokens > 1 {
            (tokens - 1) as f64 / elapsed
        } else {
            0.0
        };
        let eng = match &state.engine_factory {
            Some(factory) => factory().telemetry(),
            None => Default::default(),
        };
        let sched = state
            .scheduler_metrics
            .as_ref()
            .map(|m| m.snapshot())
            .unwrap_or_default();
        let telemetry = json!({
            "telemetry": true,
            "engine": "FakeEngine (scheduler)",
            "tokens": tokens,
            "tok_per_s": (tok_per_s * 10.0).round() / 10.0,
            "ttft_ms": (ttft_ms * 10.0).round() / 10.0,
            "vram_gb_used": null,
            "vram_gb_total": null,
            "speculative_speedup": 1.0,
            "speculative_accept_rate": 0.0,
            "kv_blocks_total": eng.kv_blocks_total,
            "kv_blocks_free": eng.kv_blocks_free,
            "kv_blocks_used": eng.kv_blocks_used,
            "prefix_cache_hits": eng.prefix_cache_hits,
            "prefix_cache_misses": eng.prefix_cache_misses,
            "prefix_cache_hit_rate": eng.prefix_cache_hit_rate,
            "scheduler_waiting": sched.waiting,
            "scheduler_running": sched.running,
            "scheduler_finished_total": sched.finished_total,
            "scheduler_preemptions": sched.preemptions,
        });
        let _ = sse_tx
            .send(Ok(Event::default().data(telemetry.to_string())))
            .await;
    });

    Box::pin(ReceiverStream::new(sse_rx))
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
    let scheduler = match &state.scheduler_metrics {
        Some(m) => {
            let s = m.snapshot();
            json!({
                "waiting": s.waiting,
                "running": s.running,
                "finished_total": s.finished_total,
                "preemptions": s.preemptions,
                "rejected_total": s.rejected_total,
                "free_blocks": s.free_blocks,
                "total_blocks": s.total_blocks,
            })
        }
        None => json!({
            "waiting": null,
            "running": null,
            "finished_total": null,
            "preemptions": null,
            "rejected_total": null,
            "free_blocks": null,
            "total_blocks": null,
        }),
    };
    Json(json!({
        "engine": "velox-server",
        "version": "0.1.0",
        "model": model,
        "kv_cache": kv_cache,
        "scheduler": scheduler,
    }))
}
