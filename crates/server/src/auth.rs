// Per-tenant Bearer auth middleware.
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;

use super::metrics::Metrics;
use super::openai::ApiError;

/// Tenant id resolved from the API key for the current request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenantId(pub String);

/// Maps Bearer API keys to tenant ids.
#[derive(Clone, Debug, Default)]
pub struct AuthConfig {
    token_to_tenant: HashMap<String, String>,
}

impl AuthConfig {
    /// Build from `VELOX_API_KEYS` (`tenant:key` pairs split by commas) plus
    /// the legacy `--api-token` flag (mapped to tenant `default`).
    pub fn from_env(legacy_token: Option<String>) -> Self {
        let raw = std::env::var("VELOX_API_KEYS").unwrap_or_default();
        Self::parse(&raw, legacy_token.as_deref())
    }

    pub fn parse(keys: &str, legacy_token: Option<&str>) -> Self {
        let mut token_to_tenant = HashMap::new();
        for entry in keys.split(',') {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((tenant, key)) = entry.split_once(':') else {
                tracing::warn!("ignoring VELOX_API_KEYS entry without ':'");
                continue;
            };
            let tenant = tenant.trim();
            let key = key.trim();
            if tenant.is_empty() || key.is_empty() {
                tracing::warn!("ignoring VELOX_API_KEYS entry with empty tenant or key");
                continue;
            }
            token_to_tenant.insert(key.to_string(), tenant.to_string());
        }
        if let Some(token) = legacy_token {
            let token = token.trim();
            if !token.is_empty() {
                token_to_tenant.insert(token.to_string(), "default".to_string());
            }
        }
        Self { token_to_tenant }
    }

    pub fn requires_auth(&self) -> bool {
        !self.token_to_tenant.is_empty()
    }

    pub fn tenant_count(&self) -> usize {
        let mut tenants: Vec<&String> = self.token_to_tenant.values().collect();
        tenants.sort();
        tenants.dedup();
        tenants.len()
    }

    /// Resolve an Authorization header value to a tenant id. Returns None when
    /// the key is missing or wrong while auth is required.
    pub fn resolve(&self, authorization: Option<&str>) -> Option<String> {
        if !self.requires_auth() {
            return Some("anonymous".to_string());
        }
        let supplied = authorization
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(str::trim)
            .filter(|v| !v.is_empty());
        supplied.and_then(|key| self.token_to_tenant.get(key).cloned())
    }
}

pub struct AuthState {
    pub config: AuthConfig,
    pub metrics: Arc<Metrics>,
}

/// Paths that answer without a Bearer key. `/` is a small public info page for
/// visitors, and `/health` is a liveness probe that returns only status, engine
/// and version; neither can require a tenant key.
fn is_public_path(path: &str) -> bool {
    matches!(path, "/" | "/health")
}

pub async fn require_auth(
    State(state): State<Arc<AuthState>>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    if is_public_path(req.uri().path()) {
        return next.run(req).await;
    }
    let supplied = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    match state.config.resolve(supplied) {
        Some(tenant) => {
            req.extensions_mut().insert(TenantId(tenant));
            next.run(req).await
        }
        None => {
            state.metrics.record_request("unknown", 401);
            ApiError::unauthorized("Incorrect API key provided.").into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::http::StatusCode;
    use axum::routing::get;
    use tower::ServiceExt;

    fn app_with_keys() -> axum::Router {
        let state = Arc::new(AuthState {
            config: AuthConfig::parse("acme:key-a", None),
            metrics: Arc::new(Metrics::default()),
        });
        axum::Router::new()
            .route("/", get(|| async { "info" }))
            .route("/health", get(|| async { "ok" }))
            .route("/metrics", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(state, require_auth))
    }

    async fn status_of(path: &str, authorization: Option<&str>) -> StatusCode {
        let mut req = Request::builder().uri(path);
        if let Some(value) = authorization {
            req = req.header(header::AUTHORIZATION, value);
        }
        app_with_keys()
            .oneshot(req.body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn health_answers_without_a_key() {
        assert_eq!(status_of("/health", None).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn root_answers_without_a_key() {
        assert_eq!(status_of("/", None).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn metrics_still_requires_a_key() {
        assert_eq!(status_of("/metrics", None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(
            status_of("/metrics", Some("Bearer key-a")).await,
            StatusCode::OK
        );
    }

    #[test]
    fn parses_tenant_key_pairs_and_legacy_token() {
        let cfg = AuthConfig::parse(" acme:key-a, beta:key-b ,bad-entry,, :x", Some("legacy"));
        assert_eq!(cfg.resolve(Some("Bearer key-a")).as_deref(), Some("acme"));
        assert_eq!(cfg.resolve(Some("Bearer key-b")).as_deref(), Some("beta"));
        assert_eq!(
            cfg.resolve(Some("Bearer legacy")).as_deref(),
            Some("default")
        );
        assert_eq!(cfg.resolve(Some("Bearer nope")), None);
        assert_eq!(cfg.resolve(None), None);
        assert_eq!(cfg.resolve(Some("key-a")), None);
        assert!(cfg.requires_auth());
        assert_eq!(cfg.tenant_count(), 3);
    }

    #[test]
    fn no_keys_allows_anonymous() {
        let cfg = AuthConfig::parse("", None);
        assert!(!cfg.requires_auth());
        assert_eq!(cfg.resolve(None).as_deref(), Some("anonymous"));
        assert_eq!(
            cfg.resolve(Some("Bearer anything")).as_deref(),
            Some("anonymous")
        );
    }

    #[test]
    fn legacy_token_alone_still_works() {
        let cfg = AuthConfig::parse("", Some("secret"));
        assert_eq!(cfg.resolve(Some("Bearer secret")).as_deref(), Some("default"));
        assert_eq!(cfg.resolve(Some("Bearer wrong")), None);
    }
}
