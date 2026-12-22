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
        let mut index = 0;
        loop {
            match engine.step(&req, &mut engine_state).await {
                Ok(Some(chunk)) => {
                    let event = Event::default().data(chunk.token);
                    if tx.send(Ok(event)).await.is_err() {
                        break;
                    }
                    if chunk.is_finished {
                        break;
                    }
                }
                Ok(None) => break,
                Err(_) => break, // engine error — end the stream cleanly
            }
            index += 1;
            if req.max_tokens.map(|m| index >= m).unwrap_or(false) {
                break;
            }
        }
        let _ = tx.send(Ok(Event::default().event("stop"))).await;
    });

    Box::pin(ReceiverStream::new(rx))
}
