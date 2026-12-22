// velox-common — shared types. Single wire format across crates.
use serde::{Deserialize, Serialize};

/// A single token chunk streamed over SSE from the server to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenChunk {
    pub token: String,
    pub index: usize,
    pub logprob: Option<f32>,
    pub is_finished: bool,
}

/// Chat completion request (OpenAI-compatible subset we support).
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub stream: Option<bool>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// SSE event line payload the UI actually consumes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SseEvent {
    pub id: Option<String>,
    pub delta: Option<String>,
    pub finish_reason: Option<String>,
    pub is_final: bool,
}

/// Metrics the UI renders in the KPI strip.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LiveMetrics {
    pub throughput_tok_per_s: Option<f32>,
    pub ttft_ms: Option<f32>,
    pub vram_gb_used: Option<f32>,
    pub vram_gb_total: Option<f32>,
    pub speculative_speedup: Option<f32>,
    pub speculative_accept_rate: Option<f32>,
    pub active_sequences: Option<usize>,
    pub kv_blocks_free: Option<usize>,
}
