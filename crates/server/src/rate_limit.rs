// Per-tenant token bucket rate limiting.
// Uses a Redis Lua script when VELOX_REDIS_URL is set and reachable at startup;
// otherwise falls back to an in-process bucket per tenant.
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

use super::auth::TenantId;
use super::metrics::Metrics;

pub const DEFAULT_RATE_PER_MIN: f64 = 60.0;
pub const DEFAULT_BURST: f64 = 10.0;

/// Atomic token bucket. Time is in seconds from any monotonic clock; tests pass
/// a fake clock directly.
#[derive(Clone, Debug)]
pub struct TokenBucket {
    capacity: f64,
    refill_per_sec: f64,
    tokens: f64,
    last: f64,
}

impl TokenBucket {
    pub fn new(rate_per_min: f64, burst: f64, now: f64) -> Self {
        let capacity = burst.max(1.0);
        let refill_per_sec = (rate_per_min / 60.0).max(0.0001);
        Self {
            capacity,
            refill_per_sec,
            tokens: capacity,
            last: now,
        }
    }

    /// Consume one token at time `now` (seconds). On failure returns the
    /// Retry-After value in whole seconds (at least 1).
    pub fn check(&mut self, now: f64, cost: f64) -> Result<(), u64> {
        let elapsed = (now - self.last).max(0.0);
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        self.last = now;
        if self.tokens >= cost {
            self.tokens -= cost;
            Ok(())
        } else {
            let deficit = cost - self.tokens;
            let secs = (deficit / self.refill_per_sec).ceil() as u64;
            Err(secs.max(1))
        }
    }

    pub fn tokens(&self) -> f64 {
        self.tokens
    }
}

struct LocalLimiter {
    buckets: Mutex<HashMap<String, TokenBucket>>,
    start: Instant,
    rate_per_min: f64,
    burst: f64,
}

impl LocalLimiter {
    fn new(rate_per_min: f64, burst: f64) -> Self {
        Self {
            buckets: Mutex::new(HashMap::new()),
            start: Instant::now(),
            rate_per_min,
            burst,
        }
    }

    fn check_at(&self, tenant: &str, now: f64) -> Result<(), u64> {
        let mut map = self.buckets.lock().unwrap();
        let bucket = map
            .entry(tenant.to_string())
            .or_insert_with(|| TokenBucket::new(self.rate_per_min, self.burst, now));
        bucket.check(now, 1.0)
    }

    fn check(&self, tenant: &str) -> Result<(), u64> {
        let now = self.start.elapsed().as_secs_f64();
        self.check_at(tenant, now)
    }
}

const REDIS_LUA: &str = r#"
local key = KEYS[1]
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then
  tokens = burst
  ts = now
end
local elapsed = math.max(0, (now - ts) / 1000.0)
tokens = math.min(burst, tokens + elapsed * rate)
local allowed = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
end
redis.call('HSET', key, 'tokens', tostring(tokens), 'ts', tostring(now))
local ttl = math.ceil((burst / rate) * 1000) + 1000
redis.call('PEXPIRE', key, ttl)
local retry = 0
if allowed == 0 then
  retry = math.ceil(((cost - tokens) / rate) * 1000)
end
return {allowed, retry}
"#;

struct RedisLimiter {
    addr: String,
    rate_per_min: f64,
    burst: f64,
    fallback: LocalLimiter,
    warned: AtomicBool,
}

pub enum RateLimiter {
    Local(LocalLimiter),
    Redis(RedisLimiter),
}

impl RateLimiter {
    pub fn local(rate_per_min: f64, burst: f64) -> Arc<Self> {
        Arc::new(Self::Local(LocalLimiter::new(rate_per_min, burst)))
    }

    /// Read env: VELOX_REDIS_URL, VELOX_RATE_PER_MIN (60), VELOX_BURST (10).
    /// If Redis is configured but unreachable, log one warning and use the
    /// in-process bucket.
    pub async fn from_env() -> Arc<Self> {
        let rate_per_min = env_f64("VELOX_RATE_PER_MIN", DEFAULT_RATE_PER_MIN);
        let burst = env_f64("VELOX_BURST", DEFAULT_BURST);
        let redis_url = std::env::var("VELOX_REDIS_URL").unwrap_or_default();
        let redis_url = redis_url.trim();
        if redis_url.is_empty() {
            tracing::info!(
                "rate limiter: in-process token bucket (rate_per_min={rate_per_min}, burst={burst})"
            );
            return Self::local(rate_per_min, burst);
        }
        let addr = parse_redis_addr(redis_url);
        match ping_redis(&addr).await {
            Ok(()) => {
                tracing::info!(
                    "rate limiter: Redis token bucket at {addr} (rate_per_min={rate_per_min}, burst={burst})"
                );
                Arc::new(Self::Redis(RedisLimiter {
                    addr,
                    rate_per_min,
                    burst,
                    fallback: LocalLimiter::new(rate_per_min, burst),
                    warned: AtomicBool::new(false),
                }))
            }
            Err(err) => {
                tracing::warn!(
                    "rate limiter: Redis at {addr} is unreachable ({err}); falling back to in-process token bucket"
                );
                Self::local(rate_per_min, burst)
            }
        }
    }

    pub async fn check(&self, tenant: &str) -> Result<(), u64> {
        match self {
            Self::Local(l) => l.check(tenant),
            Self::Redis(r) => match redis_check(r, tenant).await {
                Ok(res) => res,
                Err(err) => {
                    if !r.warned.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            "rate limiter: Redis error ({err}); using in-process fallback"
                        );
                    }
                    r.fallback.check(tenant)
                }
            },
        }
    }
}

fn env_f64(name: &str, default: f64) -> f64 {
    match std::env::var(name) {
        Ok(v) => match v.trim().parse::<f64>() {
            Ok(x) if x.is_finite() && x > 0.0 => x,
            _ => {
                tracing::warn!("{name} is not a positive number; using default {default}");
                default
            }
        },
        Err(_) => default,
    }
}

fn parse_redis_addr(url: &str) -> String {
    let rest = url
        .strip_prefix("redis://")
        .or_else(|| url.strip_prefix("rediss://"))
        .unwrap_or(url);
    let host_path = rest.split('/').next().unwrap_or(rest);
    let host_port = host_path.rsplit('@').next().unwrap_or(host_path);
    if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:6379")
    }
}

async fn redis_check(limiter: &RedisLimiter, tenant: &str) -> anyhow::Result<Result<(), u64>> {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let rate_per_sec = (limiter.rate_per_min / 60.0).max(0.0001);
    let key = format!("velox:rl:{tenant}");
    let args = vec![
        "EVAL".to_string(),
        REDIS_LUA.to_string(),
        "1".to_string(),
        key,
        rate_per_sec.to_string(),
        limiter.burst.to_string(),
        now_ms.to_string(),
        "1".to_string(),
    ];
    let reply = redis_cmd(&limiter.addr, &args).await?;
    match reply {
        Resp::Array(items) if items.len() >= 2 => {
            let allowed = match &items[0] {
                Resp::Int(v) => *v != 0,
                _ => anyhow::bail!("unexpected redis reply"),
            };
            let retry_ms = match &items[1] {
                Resp::Int(v) => *v,
                _ => 0,
            };
            if allowed {
                Ok(Ok(()))
            } else {
                let secs = ((retry_ms + 999) / 1000).max(1) as u64;
                Ok(Err(secs))
            }
        }
        other => anyhow::bail!("unexpected redis reply: {other:?}"),
    }
}

async fn ping_redis(addr: &str) -> anyhow::Result<()> {
    let reply = redis_cmd(
        addr,
        &["PING".to_string()],
    )
    .await?;
    match reply {
        Resp::Simple(s) if s == "PONG" => Ok(()),
        other => anyhow::bail!("unexpected PING reply: {other:?}"),
    }
}

#[derive(Debug)]
enum Resp {
    Simple(String),
    Int(i64),
    Array(Vec<Resp>),
    Nil,
}

fn encode_resp(args: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(format!("*{}\r\n", args.len()).as_bytes());
    for a in args {
        out.extend_from_slice(format!("${}\r\n", a.len()).as_bytes());
        out.extend_from_slice(a.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out
}

async fn redis_cmd(addr: &str, args: &[String]) -> anyhow::Result<Resp> {
    let fut = async {
        let mut stream = TcpStream::connect(addr).await?;
        stream.write_all(&encode_resp(args)).await?;
        stream.flush().await?;
        let mut reader = BufReader::new(stream);
        read_resp(&mut reader).await
    };
    tokio::time::timeout(Duration::from_millis(500), fut)
        .await
        .map_err(|_| anyhow::anyhow!("redis timeout"))?
}

async fn read_line(reader: &mut BufReader<TcpStream>) -> anyhow::Result<String> {
    let mut line = String::new();
    let n = reader.read_line(&mut line).await?;
    if n == 0 {
        anyhow::bail!("redis connection closed");
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

async fn read_resp(reader: &mut BufReader<TcpStream>) -> anyhow::Result<Resp> {
    let line = read_line(reader).await?;
    let (tag, rest) = line.split_at(1);
    match tag {
        "+" => Ok(Resp::Simple(rest.to_string())),
        "-" => anyhow::bail!("redis error: {rest}"),
        ":" => Ok(Resp::Int(rest.parse()?)),
        "$" => {
            let len: i64 = rest.parse()?;
            if len < 0 {
                return Ok(Resp::Nil);
            }
            let mut buf = vec![0u8; len as usize + 2];
            tokio::io::AsyncReadExt::read_exact(reader, &mut buf).await?;
            Ok(Resp::Simple(
                String::from_utf8_lossy(&buf[..len as usize]).to_string(),
            ))
        }
        "*" => {
            let count: usize = rest.parse()?;
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(Box::pin(read_resp(reader)).await?);
            }
            Ok(Resp::Array(items))
        }
        _ => anyhow::bail!("bad redis response line: {line}"),
    }
}

pub struct RateLimitState {
    pub limiter: Arc<RateLimiter>,
    pub metrics: Arc<Metrics>,
}

pub async fn token_bucket_middleware(
    State(state): State<Arc<RateLimitState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let tenant = req
        .extensions()
        .get::<TenantId>()
        .map(|t| t.0.clone())
        .unwrap_or_else(|| "anonymous".to_string());
    if let Err(retry_after) = state.limiter.check(&tenant).await {
        state.metrics.record_rate_limited();
        tracing::warn!("rate limit exceeded for tenant={tenant}");
        let body = serde_json::json!({
            "error": {
                "message": "Rate limit exceeded",
                "type": "rate_limit_error",
                "param": null,
                "code": "rate_limit_exceeded",
            }
        });
        let mut resp = Response::new(Body::from(body.to_string()));
        *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        );
        if let Ok(v) = header::HeaderValue::from_str(&retry_after.to_string()) {
            resp.headers_mut().insert(header::RETRY_AFTER, v);
        }
        return resp;
    }
    next.run(req).await
}

#[allow(dead_code)]
struct RateLimitError;

impl IntoResponse for RateLimitError {
    fn into_response(self) -> Response {
        Response::new(Body::from("rate limited"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Fake clock: the test passes explicit timestamps in seconds.
    #[test]
    fn bucket_allows_burst_then_limits_with_retry_after() {
        let mut b = TokenBucket::new(60.0, 3.0, 0.0); // 1 token/sec, burst 3
        let t = 0.0;
        assert!(b.check(t, 1.0).is_ok());
        assert!(b.check(t, 1.0).is_ok());
        assert!(b.check(t, 1.0).is_ok());
        let retry = b.check(t, 1.0).unwrap_err();
        assert_eq!(retry, 1, "one token refills in one second");
        // Half a second later: still limited, Retry-After stays 1 second.
        let retry = b.check(0.5, 1.0).unwrap_err();
        assert_eq!(retry, 1);
        // One second after the burst: one token is back.
        assert!(b.check(1.0, 1.0).is_ok());
        assert!(b.check(1.0, 1.0).is_err());
        // Idle long enough: bucket fills up to the burst capacity, not more.
        assert!(b.check(100.0, 1.0).is_ok());
        assert!(b.check(100.0, 1.0).is_ok());
        assert!(b.check(100.0, 1.0).is_ok());
        assert!(b.check(100.0, 1.0).is_err());
        assert!((b.tokens() - 0.0).abs() < 1e-9);
    }

    #[test]
    fn local_limiter_is_per_tenant() {
        let limiter = LocalLimiter::new(60.0, 2.0);
        assert!(limiter.check_at("a", 0.0).is_ok());
        assert!(limiter.check_at("a", 0.0).is_ok());
        assert!(limiter.check_at("a", 0.0).is_err());
        assert!(
            limiter.check_at("b", 0.0).is_ok(),
            "tenant b has its own bucket"
        );
        assert!(limiter.check_at("a", 1.0).is_ok());
    }

    #[test]
    fn parses_redis_urls() {
        assert_eq!(parse_redis_addr("redis://localhost:6379"), "localhost:6379");
        assert_eq!(parse_redis_addr("redis://redis:6380/2"), "redis:6380");
        assert_eq!(parse_redis_addr("redis://cache"), "cache:6379");
        assert_eq!(
            parse_redis_addr("redis://user:pass@127.0.0.1:6379/0"),
            "127.0.0.1:6379"
        );
    }
}
