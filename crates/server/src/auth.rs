// Auth middleware: Bearer token check + typed Unauthorized response.
use axum::extract::State;
use axum::http::{header, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::body::Body;
use axum::http::StatusCode;
use serde_json::json;

pub async fn require_auth(
    State(token): State<Option<String>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if let Some(api_token) = token {
        let supplied = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        if supplied != Some(api_token.as_str()) {
            return Unauthorized.into_response();
        }
    }
    next.run(req).await
}

#[allow(dead_code)]
struct Unauthorized;

impl IntoResponse for Unauthorized {
    fn into_response(self) -> Response {
        let body = Body::from(
            serde_json::to_string(&json!({
                "error": {
                    "message": "Unauthorized",
                    "type": "authentication_error",
                    "code": 401,
                }
            }))
            .unwrap(),
        );
        let mut resp = Response::new(body);
        *resp.status_mut() = StatusCode::UNAUTHORIZED;
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        resp
    }
}
