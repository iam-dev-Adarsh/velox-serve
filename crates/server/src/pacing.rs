// Per-request SSE streaming helper. Returns an axum 0.7.9 Sse-compatible stream
// of Event items so the handler can build an Sse response.
use std::pin::Pin;
use tokio_stream::{Stream, wrappers::ReceiverStream};
use tokio::sync::mpsc;
use axum::response::sse::Event;
use std::convert::Infallible;
use velox_engine::{Engine, EngineState};
use velox_common::ChatCompletionRequest;

pub fn stream_completion(
    engine: Box<dyn Engine>,
    req: ChatCompletionRequest,
) -> Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>> {
    let (tx, rx) = mpsc::channel(64);
    let mut engine = engine;
    let req = req;

    tokio::spawn(async move {
        let mut engine_state = EngineState::default();
        let mut index = 0usize;
        let start = std::time::Instant::now();
        let mut first_token: Option<std::time::Instant> = None;
        let mut tokens = 0usize;
        let model_name = engine.model_name().to_string();
        loop {
            match engine.step(&req, &mut engine_state).await {
                Ok(Some(chunk)) => {
                    if !chunk.token.is_empty() {
                        if first_token.is_none() {
                            first_token = Some(std::time::Instant::now());
                        }
                        tokens += 1;
                        let event = Event::default().data(chunk.token);
                        if tx.send(Ok(event)).await.is_err() {
                            break;
                        }
                    }
                    if chunk.is_finished {
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    tracing::warn!("engine error: {err}");
                    break;
                }
            }
            index += 1;
            if req.max_tokens.map(|m| index >= m).unwrap_or(false) {
                break;
            }
        }

        // Live telemetry snapshot for the dashboard KPI strip.
        let elapsed = start.elapsed().as_secs_f64();
        let ttft_ms = first_token
            .map(|t| (t - start).as_secs_f64() * 1000.0)
            .unwrap_or(elapsed * 1000.0);
        let tok_per_s = if elapsed > 0.0 && tokens > 1 {
            (tokens - 1) as f64 / elapsed
        } else {
            0.0
        };
        let (vram_used, vram_total) = match velox_engine::gpu_vram_gb() {
            Some((used, total)) => (Some(used), Some(total)),
            None => (None, None),
        };
        let eng = engine.telemetry();
        // Single-model serving: no draft model runs, so the speculative path
        // is not active. Speedup vs the baseline path is 1.0x and draft
        // acceptance is 0%.
        let spec_speedup = eng.speculative_speedup.unwrap_or(1.0);
        let accept_rate = eng.draft_accept_rate.unwrap_or(0.0);
        let telemetry = serde_json::json!({
            "telemetry": true,
            "engine": model_name,
            "tokens": tokens,
            "tok_per_s": (tok_per_s * 10.0).round() / 10.0,
            "ttft_ms": (ttft_ms * 10.0).round() / 10.0,
            "vram_gb_used": vram_used,
            "vram_gb_total": vram_total,
            "speculative_speedup": (spec_speedup * 100.0).round() / 100.0,
            "speculative_accept_rate": (accept_rate * 1000.0).round() / 1000.0,
            "accept_rate": (accept_rate * 1000.0).round() / 1000.0,
            "k": eng.draft_k,
            "target_passes": eng.target_passes.unwrap_or(0),
            "kv_blocks_total": eng.kv_blocks_total,
            "kv_blocks_free": eng.kv_blocks_free,
            "kv_blocks_used": eng.kv_blocks_used,
            "prefix_cache_hits": eng.prefix_cache_hits,
            "prefix_cache_misses": eng.prefix_cache_misses,
            "prefix_cache_hit_rate": eng.prefix_cache_hit_rate,
        });
        if tx.send(Ok(Event::default().data(telemetry.to_string()))).await.is_ok() {
            let _ = tx.send(Ok(Event::default().event("stop"))).await;
        }
    });

    Box::pin(ReceiverStream::new(rx))
}
