// velox-server — axum handlers.
use axum::body::Bytes;
use axum::extract::{Extension, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use serde_json::json;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
use velox_engine::{Engine, FakeEngine};

use super::metrics::prometheus_response;
use super::openai::{
    ApiError, MAX_CONTEXT_TOKENS, chunk_json, completion_response, created_now, new_completion_id,
    parse_chat_request, prompt_token_count, resolved_max_tokens, validate_context,
};
use super::pacing::{self, GenEvent};
use super::scheduler::MAX_RUNNING;
use super::auth::TenantId;

/// OpenAI-compatible chat completions: stream (SSE chunks) or non-stream JSON.
/// Both the scheduler path and the GGUF engine path use the shared generation
/// streams in `pacing`.
pub async fn chat_completions(
    State(state): State<Arc<super::ServerState>>,
    tenant: Option<Extension<TenantId>>,
    body: Bytes,
) -> Response {
    let tenant = tenant
        .map(|Extension(t)| t)
        .unwrap_or(TenantId("anonymous".to_string()));

    let req = match parse_chat_request(&body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let max_tokens = resolved_max_tokens(&req);
    let scheduler_path = state.scheduler.is_some();
    let prompt_tokens = prompt_token_count(&req, state.tokenizer.as_deref(), scheduler_path);
    if let Err(e) = validate_context(prompt_tokens, max_tokens, MAX_CONTEXT_TOKENS) {
        return e.into_response();
    }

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
        "completion request: tenant={} model={} max_tokens={} messages={} stream={:?} prompt={:?}",
        tenant.0,
        req.model,
        max_tokens,
        req.messages.len(),
        req.stream,
        preview
    );

    // Concurrent sequence limit: the scheduler queues beyond MAX_RUNNING; the
    // engine path waits on a 16-permit semaphore, so no 17th sequence starts.
    let permit = if scheduler_path {
        None
    } else {
        match state.engine_slots.clone().acquire_owned().await {
            Ok(p) => Some(p),
            Err(_) => return ApiError::bad_request("server is shutting down").into_response(),
        }
    };

    let gen = if let Some(scheduler) = state.scheduler.clone() {
        let id = state.next_seq.fetch_add(1, Ordering::Relaxed);
        pacing::scheduler_generation(scheduler, id, &req, max_tokens)
    } else {
        let engine: Box<dyn Engine> = match &state.engine_factory {
            Some(factory) => factory(),
            None => Box::new(FakeEngine::new("FakeEngine (vertical slice — no GPU)")),
        };
        pacing::engine_generation(engine, req.clone(), max_tokens)
    };

    let id = new_completion_id();
    let created = created_now();
    let streaming = req.stream.unwrap_or(false);

    if streaming {
        let model = req.model.clone();
        let metrics = state.metrics.clone();
        let (out_tx, out_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let mut gen_rx = gen.rx;
        tokio::spawn(async move {
            let _permit = permit;
            let mut role_sent = false;
            loop {
                let ev = tokio::select! {
                    _ = out_tx.closed() => break,
                    ev = gen_rx.recv() => ev,
                };
                match ev {
                    Some(GenEvent::Token(text)) => {
                        let delta = if role_sent {
                            json!({"content": text})
                        } else {
                            role_sent = true;
                            json!({"role": "assistant", "content": text})
                        };
                        let payload = chunk_json(&id, created, &model, delta, None);
                        if out_tx
                            .send(Ok(Event::default().data(payload)))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Some(GenEvent::Error(msg)) => {
                        tracing::warn!("generation error: {msg}");
                        break;
                    }
                    Some(GenEvent::Done(result)) => {
                        pacing::record_generation(&metrics, &result);
                        let payload = chunk_json(
                            &id,
                            created,
                            &model,
                            json!({}),
                            Some(&result.finish_reason),
                        );
                        let _ = out_tx.send(Ok(Event::default().data(payload))).await;
                        let _ = out_tx.send(Ok(Event::default().data("[DONE]"))).await;
                        break;
                    }
                    None => break,
                }
            }
        });
        let stream = pacing::guarded_receiver(out_rx, gen.guard);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming: drain the same generation stream and build the object.
    let _permit = permit;
    let _guard = gen.guard;
    let mut gen_rx = gen.rx;
    let mut content = String::new();
    let mut result = None;
    let mut error = None;
    while let Some(ev) = gen_rx.recv().await {
        match ev {
            GenEvent::Token(t) => content.push_str(&t),
            GenEvent::Error(msg) => error = Some(msg),
            GenEvent::Done(res) => result = Some(res),
        }
    }
    if let Some(msg) = error {
        return ApiError::bad_request(msg).into_response();
    }
    let Some(res) = result else {
        return ApiError::bad_request("generation ended without a result").into_response();
    };
    pacing::record_generation(&state.metrics, &res);
    let obj = completion_response(
        &id,
        created,
        &req.model,
        &content,
        &res.finish_reason,
        prompt_tokens,
        res.tokens,
    );
    Json(obj).into_response()
}

pub async fn health() -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
        "engine": "velox-server",
        "version": "0.1.0",
    }))
}

/// GET /metrics in Prometheus text exposition format.
pub async fn metrics(State(state): State<Arc<super::ServerState>>) -> Response {
    let (used, free, active) = if let Some(m) = &state.scheduler_metrics {
        let s = m.snapshot();
        (
            Some(s.total_blocks.saturating_sub(s.free_blocks)),
            Some(s.free_blocks),
            s.running,
        )
    } else {
        let active = MAX_RUNNING.saturating_sub(state.engine_slots.available_permits());
        let tele = state.engine_factory.as_ref().map(|factory| factory().telemetry());
        match tele {
            Some(t) => (t.kv_blocks_used, t.kv_blocks_free, active),
            None => (None, None, active),
        }
    };
    let body = state.metrics.render(used, free, active);
    prometheus_response(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{AuthConfig, AuthState};
    use crate::metrics::Metrics;
    use crate::scheduler::{FakeSeqModel, Scheduler, SchedulerConfig, SchedulerMetrics};
    use axum::http::StatusCode;
    use axum::middleware;
    use axum::routing::post;
    use axum::{body::to_bytes, body::Body, http::Request, Router};
    use tower::ServiceExt;

    async fn test_state() -> Arc<crate::ServerState> {
        let (tx, rx) = mpsc::channel(64);
        let sched_metrics = Arc::new(SchedulerMetrics::default());
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            rx,
            Box::new(FakeSeqModel),
            sched_metrics.clone(),
        );
        tokio::spawn(sched.run());
        Arc::new(crate::ServerState {
            engine_factory: None,
            scheduler: Some(tx),
            scheduler_metrics: Some(sched_metrics),
            metrics: Arc::new(Metrics::default()),
            tokenizer: None,
            engine_slots: Arc::new(tokio::sync::Semaphore::new(MAX_RUNNING)),
            next_seq: std::sync::atomic::AtomicU64::new(1),
        })
    }

    fn app(state: Arc<crate::ServerState>) -> Router {
        let metrics = state.metrics.clone();
        Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/metrics", axum::routing::get(metrics_endpoint))
            .layer(middleware::from_fn_with_state(
                metrics,
                crate::metrics::metrics_middleware,
            ))
            .with_state(state)
    }

    async fn metrics_endpoint(
        state: State<Arc<crate::ServerState>>,
    ) -> Response {
        metrics(state).await
    }

    async fn post_json(app: Router, body: &str, auth: Option<&str>) -> (StatusCode, String, Vec<u8>) {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json");
        if let Some(token) = auth {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let req = builder.body(Body::from(body.to_string())).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, ctype, bytes.to_vec())
    }

    #[tokio::test]
    async fn streaming_sse_has_openai_chunks_and_done() {
        let state = test_state().await;
        let body = json!({
            "model": "qwen2.5-3b",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
            "temperature": 0,
            "stream": true,
        })
        .to_string();
        let (status, ctype, bytes) = post_json(app(state), &body, None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(ctype.contains("text/event-stream"), "content-type {ctype}");
        let text = String::from_utf8(bytes).unwrap();
        let data: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        assert!(!data.is_empty());
        assert_eq!(*data.last().unwrap(), "[DONE]");
        let chunks = &data[..data.len() - 1];
        assert!(!chunks.is_empty());
        let mut content = String::new();
        let mut last_finish = None;
        for (i, line) in chunks.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["object"], "chat.completion.chunk");
            assert_eq!(v["model"], "qwen2.5-3b");
            assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
            assert_eq!(v["choices"][0]["index"], 0);
            if i == 0 {
                assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
            }
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                content.push_str(c);
            }
            last_finish = v["choices"][0]["finish_reason"].as_str().map(str::to_string);
        }
        assert!(!content.is_empty());
        assert_eq!(last_finish.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn non_stream_returns_completion_object_with_usage() {
        let state = test_state().await;
        let body = json!({
            "model": "my-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "stream": false,
        })
        .to_string();
        let (status, ctype, bytes) = post_json(app(state), &body, None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(ctype.contains("application/json"));
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["model"], "my-model");
        assert!(v["choices"][0]["message"]["content"].as_str().unwrap().len() > 0);
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        let usage = &v["usage"];
        assert_eq!(usage["completion_tokens"], 4);
        assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
        assert_eq!(
            usage["total_tokens"].as_u64().unwrap(),
            usage["prompt_tokens"].as_u64().unwrap() + 4
        );
    }

    #[tokio::test]
    async fn context_too_long_returns_400_error_body() {
        let state = test_state().await;
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "word ".repeat(2048)}],
            "max_tokens": 64,
            "stream": true,
        })
        .to_string();
        let (status, _, bytes) = post_json(app(state), &body, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
    }

    #[tokio::test]
    async fn bad_json_returns_400_error_body() {
        let state = test_state().await;
        let (status, _, bytes) = post_json(app(state), "{not json", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("JSON"));
    }

    #[tokio::test]
    async fn auth_missing_or_wrong_key_returns_401() {
        let state = test_state().await;
        let auth_state = Arc::new(AuthState {
            config: AuthConfig::parse("acme:secret-key", None),
            metrics: state.metrics.clone(),
        });
        let secured = app(state).layer(middleware::from_fn_with_state(
            auth_state,
            crate::auth::require_auth,
        ));
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "stream": false,
        })
        .to_string();
        let (status, _, bytes) = post_json(secured.clone(), &body, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "authentication_error");
        let (status, _, _) = post_json(secured.clone(), &body, Some("wrong")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = post_json(secured, &body, Some("secret-key")).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn metrics_endpoint_is_prometheus_text() {
        let state = test_state().await;
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "stream": false,
        })
        .to_string();
        let _ = post_json(app(state.clone()), &body, None).await;
        let req = Request::builder()
            .uri("/metrics")
            .body(Body::empty())
            .unwrap();
        let resp = app(state).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ctype = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(ctype.starts_with("text/plain"));
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        for needle in [
            "tokens_generated_total 2",
            "kv_blocks_free",
            "active_sequences 0",
            "requests_total{tenant=\"anonymous\",status=\"200\"} 1",
            "time_to_first_token_seconds_bucket",
        ] {
            assert!(text.contains(needle), "missing {needle} in:\n{text}");
        }
    }
}
