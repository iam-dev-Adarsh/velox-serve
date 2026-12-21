//! Shared domain types for velox-serve.
//!
//! One wire format for HTTP, engine, and bench. Same struct used for
//! request body and SSE payload — no manual JSON mapping.

use serde::{Deserialize, Serialize};

/// Request accepted by POST /generate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]          // missing field -> None (not an error)
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>, // None = greedy decoding
}

/// Single token emitted over the SSE stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenChunk {
    pub token: String,
    pub index: usize,          // 0-based position in this response
}

/// Aggregated metrics for a completed request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    pub ttft_ms: f64,         // Time-To-First-Token
    pub tokens_per_sec: f64,   // steady-state throughput
    pub total_tokens: usize,
    pub vram_used_mb: Option<u64>, // None in CPU/replay mode
}
