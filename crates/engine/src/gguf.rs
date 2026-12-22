//! GGUF quantized inference backend (candle, CPU/CUDA).
//!
//! Streams real tokens from a quantized Qwen2/Qwen2.5 GGUF file. One
//! `GgufEngine` instance exists per request; weights and the tokenizer are
//! shared through `GgufInner` and loaded on first use.

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::quantized_qwen2::ModelWeights;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use velox_common::{ChatCompletionRequest, TokenChunk};

use crate::{Engine, EngineState};

/// Shared, lazily loaded model state. Cloned cheaply through its `Arc`.
pub struct GgufInner {
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    device: Device,
    model: Mutex<Option<ModelWeights>>,
    tokenizer: Mutex<Option<Tokenizer>>,
    eos_ids: Mutex<Vec<u32>>,
    /// Serializes full generations: candle's KV cache lives inside ModelWeights.
    gen_lock: Arc<tokio::sync::Mutex<()>>,
    model_name: String,
}

impl GgufInner {
    fn ensure_loaded(&self) -> anyhow::Result<()> {
        let mut tok = self
            .tokenizer
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if tok.is_none() {
            if !self.tokenizer_path.exists() {
                anyhow::bail!(
                    "tokenizer not found: {}",
                    self.tokenizer_path.display()
                );
            }
            let t = Tokenizer::from_file(&self.tokenizer_path)
                .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;
            let mut eos = Vec::new();
            for candidate in ["<|im_end|>", "<|endoftext|>", "</s>", "<eos>"] {
                if let Some(id) = t.token_to_id(candidate) {
                    eos.push(id);
                }
            }
            *self.eos_ids.lock().map_err(|e| anyhow::anyhow!("{e}"))? = eos;
            *tok = Some(t);
        }
        drop(tok);

        let mut model = self.model.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
        if model.is_none() {
            if !self.model_path.exists() {
                anyhow::bail!("model not found: {}", self.model_path.display());
            }
            let started = Instant::now();
            let mut file = std::fs::File::open(&self.model_path)
                .map_err(|e| anyhow::anyhow!("cannot open model: {e}"))?;
            let content = gguf_file::Content::read(&mut file)
                .map_err(|e| anyhow::anyhow!("GGUF read failed: {e}"))?;
            let weights = ModelWeights::from_gguf(content, &mut file, &self.device)
                .map_err(|e| anyhow::anyhow!("model load failed: {e}"))?;
            tracing::info!(
                "GGUF model loaded in {:.1}s on {:?}",
                started.elapsed().as_secs_f32(),
                self.device
            );
            *model = Some(weights);
        }
        Ok(())
    }

    /// Format the chat into the ChatML template Qwen2.5-Instruct expects.
    fn encode_chat(&self, req: &ChatCompletionRequest) -> anyhow::Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let tok = tok
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("tokenizer not loaded"))?;
        let mut prompt = String::new();
        for message in &req.messages {
            prompt.push_str(&format!(
                "<|im_start|>{}\n{}<|im_end|>\n",
                message.role, message.content
            ));
        }
        prompt.push_str("<|im_start|>assistant\n");
        let encoding = tok
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        let tok = self
            .tokenizer
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let tok = tok
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("tokenizer not loaded"))?;
        tok.decode(ids, true)
            .map_err(|e| anyhow::anyhow!("decode failed: {e}"))
    }
}

struct Session {
    last_logits: Tensor,
    pos: usize,
}

/// Per-request handle that shares weights with other requests and owns one
/// generation session (KV cache position + last logits).
pub struct GgufEngine {
    inner: Arc<GgufInner>,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    session: Option<Session>,
    max_tokens: usize,
    generated: usize,
}

impl GgufEngine {
    /// Build the shared state for a model/tokenizer pair.
    pub fn shared(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Arc<GgufInner> {
        let model_path = model_path.as_ref().to_path_buf();
        let model_name = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "gguf".to_string());
        Arc::new(GgufInner {
            model_path,
            tokenizer_path: tokenizer_path.as_ref().to_path_buf(),
            device: Device::Cpu,
            model: Mutex::new(None),
            tokenizer: Mutex::new(None),
            eos_ids: Mutex::new(Vec::new()),
            gen_lock: Arc::new(tokio::sync::Mutex::new(())),
            model_name,
        })
    }

    /// Create a per-request engine bound to the shared weights.
    pub fn session(inner: &Arc<GgufInner>) -> Self {
        Self {
            inner: inner.clone(),
            guard: None,
            session: None,
            max_tokens: 64,
            generated: 0,
        }
    }
}

#[async_trait::async_trait]
impl Engine for GgufEngine {
    fn model_name(&self) -> &str {
        &self.inner.model_name
    }

    async fn step(
        &mut self,
        req: &ChatCompletionRequest,
        state: &mut EngineState,
    ) -> anyhow::Result<Option<TokenChunk>> {
        if state.finished {
            return Ok(None);
        }

        // First step of a request: take the generation lock, load the model
        // if needed, and prefill the prompt.
        if self.guard.is_none() {
            self.guard = Some(self.inner.gen_lock.clone().lock_owned().await);
            let inner = self.inner.clone();
            tokio::task::spawn_blocking(move || inner.ensure_loaded()).await??;
            self.max_tokens = req.max_tokens.unwrap_or(64);
            self.generated = 0;
        }

        if self.session.is_none() {
            let ids = self.inner.encode_chat(req)?;
            if ids.is_empty() {
                anyhow::bail!("empty prompt");
            }
            let mut model = self.inner.model.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            let model = model
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("model not loaded"))?;
            model.clear_kv_cache();
            let input = Tensor::new(ids.as_slice(), &self.inner.device)?.unsqueeze(0)?;
            // forward() returns [batch, vocab] logits for the last position.
            let logits = model.forward(&input, 0)?;
            let last = logits.squeeze(0)?.to_dtype(DType::F32)?;
            self.session = Some(Session {
                last_logits: last,
                pos: ids.len(),
            });
        }

        let eos_ids = self
            .inner
            .eos_ids
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone();
        let next_id = {
            let sess = self.session.as_ref().expect("session present");
            let logits = sess.last_logits.to_vec1::<f32>()?;
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(best_i, best_v), (i, &v)| {
                    if v > best_v {
                        (i, v)
                    } else {
                        (best_i, best_v)
                    }
                })
                .0
        };
        let text = self.inner.decode(&[next_id as u32])?;
        let hit_eos = eos_ids.contains(&(next_id as u32));
        self.generated += 1;
        let finished = hit_eos || self.generated >= self.max_tokens;

        if finished {
            state.finished = true;
            self.session = None;
            self.guard = None;
            return Ok(Some(TokenChunk {
                token: if hit_eos { String::new() } else { text },
                index: state.step_index,
                logprob: None,
                is_finished: true,
            }));
        }

        // Feed the sampled token back to get the next logits.
        let next_logits = {
            let mut model = self.inner.model.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            let model = model
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("model not loaded"))?;
            let pos = self.session.as_ref().expect("session present").pos;
            let input = Tensor::new(&[next_id as u32], &self.inner.device)?.unsqueeze(0)?;
            let logits = model.forward(&input, pos)?;
            logits.squeeze(0)?.to_dtype(DType::F32)?
        };
        let sess = self.session.as_mut().expect("session present");
        sess.last_logits = next_logits;
        sess.pos += 1;
        let idx = state.step_index;
        state.step_index += 1;
        Ok(Some(TokenChunk {
            token: text,
            index: idx,
            logprob: None,
            is_finished: false,
        }))
    }

    async fn verify_weights(&self) -> anyhow::Result<()> {
        if !self.inner.model_path.exists() {
            anyhow::bail!("model not found: {}", self.inner.model_path.display());
        }
        Ok(())
    }
}

/// Read GPU memory (used, total) in GB through nvidia-smi. Returns None when
/// no NVIDIA GPU / driver tool is available.
pub fn gpu_vram_gb() -> Option<(f32, f32)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let mut parts = line.split(',');
    let used: f32 = parts.next()?.trim().parse().ok()?;
    let total: f32 = parts.next()?.trim().parse().ok()?;
    Some((used / 1024.0, total / 1024.0))
}
