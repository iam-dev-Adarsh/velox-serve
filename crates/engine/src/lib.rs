// velox-engine — engine trait + fake engine (vertical slice).
// The real GGUF backend lives in src/gguf.rs (candle + CUDA) and is wired in
// when the Qwen2.5 GGUF models are available. For the vertical slice we use
// FakeEngine, which streams a deterministic response with no GPU.
pub mod gguf;
pub mod kv_cache;
pub mod qwen2;
pub mod speculative;
pub use gguf::{gpu_vram_gb, GgufEngine, GgufInner, GgufSequence};
pub use speculative::{
    adapt_k, rejection_step, sample_residual, speculative_decode, DraftLike, RejectOutcome, Rng,
    SpecConfig, SpecResult, TargetLike,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use velox_common::{ChatCompletionRequest, TokenChunk};

/// The interface every backend engine must implement.
#[async_trait]
pub trait Engine: Send + Sync {
    /// Return the human-readable model name this engine serves.
    fn model_name(&self) -> &str;

    /// Single-step inference: given a prompt + current state, emit one token chunk.
    /// Return None when the sequence is finished.
    async fn step(
        &mut self,
        req: &ChatCompletionRequest,
        state: &mut EngineState,
    ) -> anyhow::Result<Option<TokenChunk>>;

    /// Called once at boot to verify weight integrity (SHA-256 manifest check).
    async fn verify_weights(&self) -> anyhow::Result<()>;

    /// Optional: report live telemetry the server can forward to the UI.
    fn telemetry(&self) -> EngineTelemetry {
        EngineTelemetry::default()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub vram_gb_used: Option<f32>,
    pub kv_blocks_total: Option<usize>,
    pub kv_blocks_free: Option<usize>,
    pub kv_blocks_used: Option<usize>,
    pub prefix_cache_hits: Option<u64>,
    pub prefix_cache_misses: Option<u64>,
    pub prefix_cache_hit_rate: Option<f32>,
    pub draft_accept_rate: Option<f32>,
    pub speculative_speedup: Option<f32>,
    /// Adaptive speculative lookahead K in use when telemetry was read.
    pub draft_k: Option<usize>,
    /// Target verify passes made by this engine handle.
    pub target_passes: Option<u64>,
}

/// Per-sequence state the engine mutates across forward steps.
#[derive(Debug, Default)]
pub struct EngineState {
    pub tokens: Vec<u32>,
    pub finished: bool,
    pub step_index: usize,
}

// ---------------------------------------------------------------------------
// Fake engine — deterministic, no GPU, no model weights.
// Used for the vertical slice and for CI/UI dev when no CUDA model is present.
// ---------------------------------------------------------------------------

pub struct FakeEngine {
    model_name: String,
}

impl FakeEngine {
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
        }
    }
}

const FAKE_RESPONSE: &[u8] = b"Speculative decoding pairs a small draft model with a large target model. The draft proposes K tokens; the target verifies them in a single parallel forward pass. Rejection sampling keeps the output distribution identical to the standalone target model.";

#[async_trait]
impl Engine for FakeEngine {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    async fn step(
        &mut self,
        _req: &ChatCompletionRequest,
        state: &mut EngineState,
    ) -> anyhow::Result<Option<TokenChunk>> {
        if state.finished {
            return Ok(None);
        }
        let idx = state.step_index;
        if idx >= FAKE_RESPONSE.len() {
            state.finished = true;
            return Ok(Some(TokenChunk {
                token: String::new(),
                index: idx,
                logprob: None,
                is_finished: true,
            }));
        }
        // Skip leading spaces so we land on the next word.
        let mut ws = idx;
        while ws < FAKE_RESPONSE.len() && FAKE_RESPONSE[ws] == b' ' {
            ws += 1;
        }
        if ws >= FAKE_RESPONSE.len() {
            state.finished = true;
            return Ok(Some(TokenChunk {
                token: String::new(),
                index: ws,
                logprob: None,
                is_finished: true,
            }));
        }
        let chunk = FAKE_RESPONSE[ws..]
            .iter()
            .copied()
            .take_while(|&b| b != b' ')
            .map(|b| b as char)
            .collect::<String>();
        let next = ws + chunk.len();
        let end = if next < FAKE_RESPONSE.len() && FAKE_RESPONSE[next] == b' ' {
            next + 1
        } else {
            next
        };
        state.step_index = end;
        if end >= FAKE_RESPONSE.len() {
            state.finished = true;
        }
        Ok(Some(TokenChunk {
            token: chunk,
            index: ws,
            logprob: None,
            is_finished: state.finished,
        }))
    }

    async fn verify_weights(&self) -> anyhow::Result<()> {
        Ok(())
    }
}
