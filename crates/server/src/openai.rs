// OpenAI-compatible request validation, response builders, and SSE helpers.
use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use velox_common::{ChatCompletionRequest, ChatMessage};

/// Maximum context in tokens (prompt + max_tokens).
pub const MAX_CONTEXT_TOKENS: usize = 2048;
/// Default max_tokens when the request omits it.
pub const DEFAULT_MAX_TOKENS: usize = 64;

/// OpenAI-style API error.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub kind: &'static str,
    pub code: Option<String>,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            code: None,
        }
    }

    pub fn bad_request_code(message: impl Into<String>, code: &str) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            code: Some(code.to_string()),
        }
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
            kind: "authentication_error",
            code: Some("invalid_api_key".to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": null,
                "code": self.code,
            }
        });
        let mut resp = Response::new(Body::from(body.to_string()));
        *resp.status_mut() = self.status;
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        resp
    }
}

/// Parse and validate the JSON request body.
pub fn parse_chat_request(body: &[u8]) -> Result<ChatCompletionRequest, ApiError> {
    let req: ChatCompletionRequest = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("invalid JSON body: {e}")))?;
    validate_chat_request(&req)?;
    Ok(req)
}

/// Structural validation independent of the model context.
pub fn validate_chat_request(req: &ChatCompletionRequest) -> Result<(), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    for m in &req.messages {
        validate_message(m)?;
    }
    if let Some(max_tokens) = req.max_tokens {
        if max_tokens == 0 {
            return Err(ApiError::bad_request("max_tokens must be at least 1"));
        }
    }
    if let Some(temperature) = req.temperature {
        if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
            return Err(ApiError::bad_request(
                "temperature must be between 0 and 2",
            ));
        }
    }
    if let Some(top_p) = req.top_p {
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
            return Err(ApiError::bad_request("top_p must be between 0 and 1"));
        }
    }
    Ok(())
}

pub fn validate_message(m: &ChatMessage) -> Result<(), ApiError> {
    match m.role.as_str() {
        "system" | "user" | "assistant" => Ok(()),
        other => Err(ApiError::bad_request(format!(
            "unsupported message role {other:?}; use system, user, or assistant"
        ))),
    }
}

pub fn resolved_max_tokens(req: &ChatCompletionRequest) -> usize {
    req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).max(1)
}

/// Count prompt tokens. The scheduler path uses the FakeSeqModel convention
/// (words + 5 wrapper tokens). The real model path uses the tokenizer when it
/// is available, with a word-count fallback.
pub fn prompt_token_count(
    req: &ChatCompletionRequest,
    tokenizer: Option<&tokenizers::Tokenizer>,
    scheduler_path: bool,
) -> usize {
    let joined = req
        .messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if scheduler_path || tokenizer.is_none() {
        return joined.split_whitespace().count().max(1) + 5;
    }
    let tok = tokenizer.expect("tokenizer checked above");
    let mut count = 0usize;
    for m in &req.messages {
        let n = match tok.encode(m.content.as_str(), false) {
            Ok(enc) => enc.get_ids().len(),
            Err(_) => m.content.split_whitespace().count(),
        };
        count += n + 4;
    }
    count + 2
}

/// Reject a request whose prompt plus max_tokens exceeds the context limit.
pub fn validate_context(
    prompt_tokens: usize,
    max_tokens: usize,
    max_context: usize,
) -> Result<(), ApiError> {
    let total = prompt_tokens.saturating_add(max_tokens);
    if prompt_tokens > max_context || total > max_context {
        return Err(ApiError::bad_request_code(
            format!(
                "This model's maximum context length is {max_context} tokens. \
                 However, your request has {total} tokens (prompt {prompt_tokens} + max_tokens {max_tokens})."
            ),
            "context_length_exceeded",
        ));
    }
    Ok(())
}

pub fn new_completion_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("chatcmpl-{ms:x}-{n:x}")
}

pub fn created_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Serialize one `chat.completion.chunk` object.
pub fn chunk_json(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

/// Serialize the non-streaming completion object.
pub fn completion_response(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
            },
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    })
}

pub const SSE_DONE: &str = "data: [DONE]\n\n";

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req(value: Value) -> Result<ChatCompletionRequest, ApiError> {
        parse_chat_request(value.to_string().as_bytes())
    }

    #[test]
    fn bad_json_is_a_bad_request() {
        let err = parse_chat_request(b"{not json").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.kind, "invalid_request_error");
        assert!(err.message.contains("invalid JSON"));
    }

    #[test]
    fn request_validation_rejects_bad_role_and_ranges() {
        let err = sample_req(json!({
            "model": "m",
            "messages": [{"role": "tool", "content": "x"}],
        }))
        .unwrap_err();
        assert!(err.message.contains("role"));
        let err = sample_req(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "temperature": 3.0,
        }))
        .unwrap_err();
        assert!(err.message.contains("temperature"));
    }

    #[test]
    fn context_too_long_is_rejected() {
        let prompt_tokens = 2048;
        let err = validate_context(prompt_tokens, 64, MAX_CONTEXT_TOKENS).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code.as_deref(), Some("context_length_exceeded"));
        assert!(err.message.contains("2048"));
        assert!(validate_context(200, 64, MAX_CONTEXT_TOKENS).is_ok());
        assert!(validate_context(1984, 64, MAX_CONTEXT_TOKENS).is_ok());
        assert!(validate_context(1985, 64, MAX_CONTEXT_TOKENS).is_err());
    }

    #[test]
    fn chunk_format_has_openai_fields() {
        let chunk = chunk_json(
            "chatcmpl-1",
            123,
            "qwen2.5-3b",
            json!({"content": "Hi"}),
            None,
        );
        let v: Value = serde_json::from_str(&chunk).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["id"], "chatcmpl-1");
        assert_eq!(v["created"], 123);
        assert_eq!(v["model"], "qwen2.5-3b");
        assert_eq!(v["choices"][0]["index"], 0);
        assert_eq!(v["choices"][0]["delta"]["content"], "Hi");
        assert!(v["choices"][0]["finish_reason"].is_null());

        let last = chunk_json("chatcmpl-1", 123, "qwen2.5-3b", json!({}), Some("stop"));
        let v: Value = serde_json::from_str(&last).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");

        let full = completion_response("chatcmpl-1", 123, "m", "hello", "stop", 5, 1);
        assert_eq!(full["object"], "chat.completion");
        assert_eq!(full["choices"][0]["message"]["content"], "hello");
        assert_eq!(full["usage"]["total_tokens"], 6);
    }
}
