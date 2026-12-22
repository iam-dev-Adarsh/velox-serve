// Rate limiting: in-memory token-bucket middleware.
// Top-0.02% spec: per-tenant Redis token-bucket rate limiting at the axum
// middleware layer. This stub uses an in-memory bucket so the server can run
// without Redis; wire Redis when available.
use std::sync::Arc;
use std::collections::HashMap;
use std::time::Instant;
use tokio::sync::RwLock;
use axum::extract::State;
use axum::http::{header, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::body::Body;
use axum::http::StatusCode;
use serde_json::json;
use tracing::warn;

#[derive(Clone)]
pub struct RateLimiter {
    buckets: Arc<RwLock<HashMap<String, Bucket>>>,
}

#[derive(Clone)]
struct Bucket {
    tokens: f64,
    max_tokens: f64,
    last_refill: Instant,
    refill_rate: f64,
}

impl RateLimiter {
    pub fn new() -> Self {
        Self {
            buckets: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn check(&self, tenant: &str, cost: f64) -> bool {
        let mut buckets = self.buckets.write().await;
        let bucket = buckets
            .entry(tenant.to_string())
            .or_insert(Bucket {
                tokens: 100.0,
                max_tokens: 100.0,
                last_refill: Instant::now(),
                refill_rate: 50.0,
            });
        let now = Instant::now();
        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * bucket.refill_rate).min(bucket.max_tokens);
        bucket.last_refill = now;
        if bucket.tokens >= cost {
            bucket.tokens -= cost;
            true
        } else {
            warn!("rate limit exceeded for tenant={}", tenant);
            false
        }
    }
}

pub async fn token_bucket_middleware(
    State(limiter): State<Arc<RateLimiter>>,
    req: Request<Body>,
    next: Next,
) -> impl IntoResponse {
    let tenant = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("anonymous");
    if !limiter.check(tenant, 1.0).await {
        return RateLimitError.into_response();
    }
    next.run(req).await
}

#[derive(Debug, Clone)]
struct RateLimitError;

impl IntoResponse for RateLimitError {
    fn into_response(self) -> Response {
        let body = Body::from(
            serde_json::to_string(&json!({
                "error": {
                    "message": "Rate limit exceeded",
                    "type": "rate_limit_error",
                    "code": 429,
                }
            }))
            .unwrap(),
        );
        let mut resp = Response::new(body);
        *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        );
        resp
    }
}
