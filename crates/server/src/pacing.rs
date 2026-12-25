// Shared generation streams. Both the GGUF engine path and the FakeEngine
// scheduler path produce the same `GenEvent` stream, which the HTTP handler
// turns into OpenAI SSE chunks or a non-streaming completion object.
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::{Stream, wrappers::ReceiverStream};
use velox_common::ChatCompletionRequest;
use velox_engine::{Engine, EngineState};

use super::metrics::Metrics;
use super::scheduler::{SchedulerCommand, SeqEvent};

/// Generation stats carried in the terminal event.
#[derive(Clone, Debug, Default)]
pub struct GenResult {
    pub finish_reason: String,
    pub tokens: usize,
    pub ttft_secs: f64,
    pub elapsed_secs: f64,
    pub accept_rate: Option<f32>,
    pub speedup: Option<f32>,
    pub kv_blocks_used: Option<usize>,
    pub kv_blocks_free: Option<usize>,
}

pub enum GenEvent {
    Token(String),
    Error(String),
    Done(GenResult),
}

/// Cancel a scheduler sequence when the HTTP stream is dropped.
pub struct CancelGuard {
    tx: Option<mpsc::Sender<SchedulerCommand>>,
    id: u64,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(SchedulerCommand::Cancel { id: self.id });
        }
    }
}

pub struct GenHandle {
    pub rx: mpsc::Receiver<GenEvent>,
    pub guard: Option<CancelGuard>,
}

/// Wrap a stream so dropping it drops the cancel guard.
pub struct GuardedStream<S> {
    inner: Pin<Box<S>>,
    _guard: Option<CancelGuard>,
}

impl<S: Stream> Stream for GuardedStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl<S: Stream> GuardedStream<S> {
    pub fn new(inner: S, guard: Option<CancelGuard>) -> Self {
        Self {
            inner: Box::pin(inner),
            _guard: guard,
        }
    }
}

pub fn guarded_receiver(
    rx: mpsc::Receiver<Result<axum::response::sse::Event, std::convert::Infallible>>,
    guard: Option<CancelGuard>,
) -> GuardedStream<ReceiverStream<Result<axum::response::sse::Event, std::convert::Infallible>>> {
    GuardedStream::new(ReceiverStream::new(rx), guard)
}

/// Existing GGUF engine generation loop, emitting `GenEvent` items.
pub fn engine_generation(
    mut engine: Box<dyn Engine>,
    req: ChatCompletionRequest,
    max_tokens: usize,
) -> GenHandle {
    let (tx, rx) = mpsc::channel::<GenEvent>(64);
    tokio::spawn(async move {
        let mut engine_state = EngineState::default();
        let mut index = 0usize;
        let start = Instant::now();
        let mut first_token: Option<Instant> = None;
        let mut tokens = 0usize;
        let mut finish_reason = "stop".to_string();
        loop {
            let step = tokio::select! {
                _ = tx.closed() => break,
                r = engine.step(&req, &mut engine_state) => r,
            };
            match step {
                Ok(Some(chunk)) => {
                    if !chunk.token.is_empty() {
                        if first_token.is_none() {
                            first_token = Some(Instant::now());
                        }
                        tokens += 1;
                        if tx.send(GenEvent::Token(chunk.token)).await.is_err() {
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
                    let _ = tx.send(GenEvent::Error(err.to_string())).await;
                    return;
                }
            }
            index += 1;
            if index >= max_tokens {
                finish_reason = "length".to_string();
                break;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ttft = first_token
            .map(|t| (t - start).as_secs_f64())
            .unwrap_or(elapsed);
        let eng = engine.telemetry();
        let result = GenResult {
            finish_reason,
            tokens,
            ttft_secs: ttft,
            elapsed_secs: elapsed,
            accept_rate: Some(eng.draft_accept_rate.unwrap_or(0.0)),
            speedup: Some(eng.speculative_speedup.unwrap_or(1.0)),
            kv_blocks_used: eng.kv_blocks_used,
            kv_blocks_free: eng.kv_blocks_free,
        };
        let _ = tx.send(GenEvent::Done(result)).await;
    });
    GenHandle { rx, guard: None }
}

/// Submit one request to the scheduler and expose its tokens as `GenEvent`s.
pub fn scheduler_generation(
    scheduler: mpsc::Sender<SchedulerCommand>,
    id: u64,
    req: &ChatCompletionRequest,
    max_tokens: usize,
) -> GenHandle {
    let prompt = req
        .messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let (reply_tx, mut reply_rx) = mpsc::channel::<SeqEvent>(64);
    let (tx, rx) = mpsc::channel::<GenEvent>(64);
    let guard_tx = scheduler.clone();

    tokio::spawn(async move {
        let start = Instant::now();
        let mut first_token: Option<Instant> = None;
        let mut tokens = 0usize;
        let cmd = SchedulerCommand::Submit {
            id,
            prompt,
            max_tokens,
            priority: 1,
            reply: reply_tx,
        };
        if scheduler.send(cmd).await.is_err() {
            let _ = tx
                .send(GenEvent::Error("scheduler stopped".to_string()))
                .await;
            return;
        }
        loop {
            let ev = tokio::select! {
                _ = tx.closed() => break,
                ev = reply_rx.recv() => ev,
            };
            match ev {
                Some(SeqEvent::Token(text)) => {
                    if first_token.is_none() {
                        first_token = Some(Instant::now());
                    }
                    tokens += 1;
                    if tx.send(GenEvent::Token(text)).await.is_err() {
                        break;
                    }
                }
                Some(SeqEvent::Error(msg)) => {
                    let _ = tx.send(GenEvent::Error(msg)).await;
                    break;
                }
                Some(SeqEvent::Done) | None => break,
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ttft = first_token
            .map(|t| (t - start).as_secs_f64())
            .unwrap_or(elapsed);
        let finish_reason = if tokens >= max_tokens {
            "length".to_string()
        } else {
            "stop".to_string()
        };
        let result = GenResult {
            finish_reason,
            tokens,
            ttft_secs: ttft,
            elapsed_secs: elapsed,
            accept_rate: Some(0.0),
            speedup: Some(1.0),
            kv_blocks_used: None,
            kv_blocks_free: None,
        };
        let _ = tx.send(GenEvent::Done(result)).await;
    });

    GenHandle {
        rx,
        guard: Some(CancelGuard {
            tx: Some(guard_tx),
            id,
        }),
    }
}

/// Record one completed generation in the metrics registry.
pub fn record_generation(metrics: &Metrics, result: &GenResult) {
    metrics.record_generation(
        result.tokens,
        result.ttft_secs,
        result.elapsed_secs,
        result.accept_rate,
        result.speedup,
    );
}
