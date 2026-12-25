// Prometheus metrics registry for the server.
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, Request, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::auth::TenantId;

const TTFT_BUCKETS: [f64; 9] = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0];

#[derive(Default)]
struct TtftHist {
    buckets: [u64; TTFT_BUCKETS.len()],
    sum: f64,
    count: u64,
}

#[derive(Default)]
pub struct Metrics {
    requests: Mutex<BTreeMap<(String, u16), u64>>,
    tokens_generated: AtomicU64,
    ttft: Mutex<TtftHist>,
    last_tps: Mutex<f64>,
    last_accept_rate: Mutex<f64>,
    last_spec_speedup: Mutex<f64>,
    rate_limited: AtomicU64,
}

impl Metrics {
    pub fn record_request(&self, tenant: &str, status: u16) {
        let mut map = self.requests.lock().unwrap();
        *map.entry((tenant.to_string(), status)).or_insert(0) += 1;
    }

    pub fn record_rate_limited(&self) {
        self.rate_limited.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_generation(
        &self,
        tokens: usize,
        ttft_secs: f64,
        elapsed_secs: f64,
        accept_rate: Option<f32>,
        speedup: Option<f32>,
    ) {
        self.tokens_generated
            .fetch_add(tokens as u64, Ordering::Relaxed);
        {
            let mut h = self.ttft.lock().unwrap();
            h.count += 1;
            h.sum += ttft_secs.max(0.0);
            for (i, bound) in TTFT_BUCKETS.iter().enumerate() {
                if ttft_secs <= *bound {
                    h.buckets[i] += 1;
                }
            }
        }
        let tps = if elapsed_secs > 0.0 && tokens > 1 {
            (tokens - 1) as f64 / elapsed_secs
        } else {
            0.0
        };
        *self.last_tps.lock().unwrap() = tps;
        if let Some(a) = accept_rate {
            *self.last_accept_rate.lock().unwrap() = a as f64;
        }
        if let Some(s) = speedup {
            *self.last_spec_speedup.lock().unwrap() = s as f64;
        }
    }

    /// Render Prometheus text exposition format.
    pub fn render(
        &self,
        kv_blocks_in_use: Option<usize>,
        kv_blocks_free: Option<usize>,
        active_sequences: usize,
    ) -> String {
        let mut out = String::new();
        let requests = self.requests.lock().unwrap().clone();

        out.push_str("# HELP requests_total Total requests by tenant and status\n");
        out.push_str("# TYPE requests_total counter\n");
        for ((tenant, status), count) in requests {
            out.push_str(&format!(
                "requests_total{{tenant=\"{}\",status=\"{}\"}} {}\n",
                escape_label(&tenant),
                status,
                count
            ));
        }

        out.push_str("# HELP tokens_generated_total Total generated tokens\n");
        out.push_str("# TYPE tokens_generated_total counter\n");
        out.push_str(&format!(
            "tokens_generated_total {}\n",
            self.tokens_generated.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP time_to_first_token_seconds Time to first token\n");
        out.push_str("# TYPE time_to_first_token_seconds histogram\n");
        {
            let h = self.ttft.lock().unwrap();
            for (i, bound) in TTFT_BUCKETS.iter().enumerate() {
                out.push_str(&format!(
                    "time_to_first_token_seconds_bucket{{le=\"{bound}\"}} {}\n",
                    h.buckets[i]
                ));
            }
            out.push_str(&format!(
                "time_to_first_token_seconds_bucket{{le=\"+Inf\"}} {}\n",
                h.count
            ));
            out.push_str(&format!(
                "time_to_first_token_seconds_sum {}\n",
                h.sum
            ));
            out.push_str(&format!(
                "time_to_first_token_seconds_count {}\n",
                h.count
            ));
        }

        out.push_str("# HELP generation_tokens_per_second Last observed generation speed\n");
        out.push_str("# TYPE generation_tokens_per_second gauge\n");
        out.push_str(&format!(
            "generation_tokens_per_second {}\n",
            *self.last_tps.lock().unwrap()
        ));

        out.push_str("# HELP kv_blocks_in_use KV blocks currently in use\n");
        out.push_str("# TYPE kv_blocks_in_use gauge\n");
        out.push_str(&format!(
            "kv_blocks_in_use {}\n",
            kv_blocks_in_use.unwrap_or(0)
        ));

        out.push_str("# HELP kv_blocks_free KV blocks currently free\n");
        out.push_str("# TYPE kv_blocks_free gauge\n");
        out.push_str(&format!(
            "kv_blocks_free {}\n",
            kv_blocks_free.unwrap_or(0)
        ));

        out.push_str("# HELP draft_accept_rate Last observed draft accept rate\n");
        out.push_str("# TYPE draft_accept_rate gauge\n");
        out.push_str(&format!(
            "draft_accept_rate {}\n",
            *self.last_accept_rate.lock().unwrap()
        ));

        out.push_str("# HELP speculative_speedup Last observed speculative speedup\n");
        out.push_str("# TYPE speculative_speedup gauge\n");
        out.push_str(&format!(
            "speculative_speedup {}\n",
            *self.last_spec_speedup.lock().unwrap()
        ));

        out.push_str("# HELP rate_limited_total Requests rejected by the rate limiter\n");
        out.push_str("# TYPE rate_limited_total counter\n");
        out.push_str(&format!(
            "rate_limited_total {}\n",
            self.rate_limited.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP active_sequences Sequences running now\n");
        out.push_str("# TYPE active_sequences gauge\n");
        out.push_str(&format!("active_sequences {active_sequences}\n"));
        out
    }
}

fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Record every completed request by tenant and status.
pub async fn metrics_middleware(
    State(metrics): State<Arc<Metrics>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let tenant = req
        .extensions()
        .get::<TenantId>()
        .map(|t| t.0.clone())
        .unwrap_or_else(|| "anonymous".to_string());
    let resp = next.run(req).await;
    metrics.record_request(&tenant, resp.status().as_u16());
    resp
}

/// Build a Prometheus text response.
pub fn prometheus_response(body: String) -> Response {
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        "text/plain; version=0.0.4; charset=utf-8".parse().unwrap(),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_has_required_metric_names() {
        let m = Metrics::default();
        m.record_request("acme", 200);
        m.record_request("acme", 429);
        m.record_generation(12, 0.05, 0.5, Some(0.66), Some(1.25));
        let text = m.render(Some(3), Some(5), 2);
        for name in [
            "requests_total{tenant=\"acme\",status=\"200\"} 1",
            "requests_total{tenant=\"acme\",status=\"429\"} 1",
            "tokens_generated_total 12",
            "time_to_first_token_seconds_bucket",
            "time_to_first_token_seconds_sum",
            "time_to_first_token_seconds_count 1",
            "generation_tokens_per_second",
            "kv_blocks_in_use 3",
            "kv_blocks_free 5",
            "draft_accept_rate",
            "speculative_speedup",
            "rate_limited_total 0",
            "active_sequences 2",
        ] {
            assert!(text.contains(name), "missing {name} in:\n{text}");
        }
    }
}
