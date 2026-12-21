//! GGUF quantized inference backend (candle + CUDA/CPU).

use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama::ModelWeights;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;
use velox_common::{GenerateRequest, TokenChunk};

use crate::Engine;

#[derive(Clone)]
pub struct GgufInner {
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub device: Device,
    pub model: Arc<Mutex<Option<ModelWeights>>>,
    pub tokenizer: Arc<Mutex<Option<Tokenizer>>>,
    pub eos_token_id: Arc<Mutex<Option<u32>>>,
}

pub struct GgufEngine {
    inner: Arc<GgufInner>,
}

impl GgufEngine {
    pub fn new(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Self {
        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        Self {
            inner: Arc::new(GgufInner {
                model_path: model_path.as_ref().to_path_buf(),
                tokenizer_path: tokenizer_path.as_ref().to_path_buf(),
                device,
                model: Arc::new(Mutex::new(None)),
                tokenizer: Arc::new(Mutex::new(None)),
                eos_token_id: Arc::new(Mutex::new(None)),
            }),
        }
    }

    fn ensure_loaded(&self) -> anyhow::Result<()> {
        let inner = &self.inner;
        {
            let mut tok = inner.tokenizer.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            if tok.is_none() {
                if !inner.tokenizer_path.exists() {
                    return Err(anyhow::anyhow!("tokenizer not found: {}", inner.tokenizer_path.display()));
                }
                let t = Tokenizer::from_file(&inner.tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;
                *tok = Some(t);
            }
        }
        {
            let mut model = inner.model.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            if model.is_none() {
                if !inner.model_path.exists() {
                    return Err(anyhow::anyhow!("model not found: {}", inner.model_path.display()));
                }
                let mut file = std::fs::File::open(&inner.model_path)
                    .map_err(|e| anyhow::anyhow!("cannot open model: {e}"))?;
                let content = candle_core::quantized::gguf_file::Content::read(&mut file)
                    .map_err(|e| anyhow::anyhow!("GGUF read failed: {e}"))?;
                let m = ModelWeights::from_gguf(content, &mut file, &inner.device)
                    .map_err(|e| anyhow::anyhow!("model load failed: {e}"))?;
                *model = Some(m);
            }
        }
        {
            let mut eos = inner.eos_token_id.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            if eos.is_none() {
                let tok = inner.tokenizer.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                if let Some(t) = tok.as_ref() {
                    for candidate in ["</s>", "<|endoftext|>", "<|im_end|>", "<eos>"] {
                        if let Some(id) = t.token_to_id(candidate) {
                            *eos = Some(id);
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl Engine for GgufEngine {
    async fn generate(
        &self,
        req: GenerateRequest,
    ) -> anyhow::Result<tokio_stream::wrappers::ReceiverStream<TokenChunk>> {
        if req.prompt.trim().is_empty() {
            return Err(anyhow::anyhow!("prompt must not be empty"));
        }
        let max_tokens = req.max_tokens.unwrap_or(256).clamp(1, 4096);
        let temperature = req.temperature.unwrap_or(0.0);

        self.ensure_loaded()?;

        let (tx, rx) = tokio::sync::mpsc::channel::<TokenChunk>(64);

        let inner = self.inner.clone();
        let prompt = req.prompt.clone();

        tokio::task::spawn_blocking(move || {
            run_generation(&inner, &prompt, max_tokens, temperature, tx);
        });

        Ok(tokio_stream::wrappers::ReceiverStream::new(rx))
    }
}

fn run_generation(
    inner: &GgufInner,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    tx: tokio::sync::mpsc::Sender<TokenChunk>,
) {
    let mut model_guard = match inner.model.lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let tok_guard = match inner.tokenizer.lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let model = match model_guard.as_mut() {
        Some(m) => m,
        None => {
            let _ = tx.blocking_send(TokenChunk { token: "[error: model not loaded]".into(), index: 0 });
            return;
        }
    };
    let tokenizer = match tok_guard.as_ref() {
        Some(t) => t,
        None => {
            let _ = tx.blocking_send(TokenChunk { token: "[error: tokenizer not loaded]".into(), index: 0 });
            return;
        }
    };

    model.clear_kv_cache();

    let encoding = match tokenizer.encode(prompt, true) {
        Ok(e) => e,
        Err(e) => {
            let _ = tx.blocking_send(TokenChunk { token: format!("[error: tokenize: {e}]"), index: 0 });
            return;
        }
    };
    let prompt_tokens = encoding.get_ids();
    if prompt_tokens.is_empty() {
        let _ = tx.blocking_send(TokenChunk { token: "[error: empty tokenization]".into(), index: 0 });
        return;
    }

    let input = match Tensor::new(prompt_tokens, &inner.device) {
        Ok(t) => match t.unsqueeze(0) {
            Ok(t) => t,
            Err(_) => {
                let _ = tx.blocking_send(TokenChunk { token: "[error: tensor unsqueeze]".into(), index: 0 });
                return;
            }
        },
        Err(e) => {
            let _ = tx.blocking_send(TokenChunk { token: format!("[error: tensor: {e}]"), index: 0 });
            return;
        }
    };

    let logits = match model.forward(&input, 0) {
        Ok(l) => l,
        Err(e) => {
            let _ = tx.blocking_send(TokenChunk { token: format!("[error: forward: {e}]"), index: 0 });
            return;
        }
    };

    let last_logits = match logits.squeeze(0).and_then(|t| {
        let last = t.dims()[0] - 1;
        t.get(last)
    }) {
        Ok(l) => l,
        Err(e) => {
            let _ = tx.blocking_send(TokenChunk { token: format!("[error: logits: {e}]"), index: 0 });
            return;
        }
    };

    let mut next_token = sample_token(&last_logits, temperature);
    let eos_id = *inner.eos_token_id.lock().unwrap();

    for i in 0..max_tokens {
        if let Some(eos) = eos_id {
            if next_token == eos { break; }
        }

        let token_str = tokenizer.decode(&[next_token], true)
            .unwrap_or_else(|_| format!("<{next_token}>"));

        if tx.blocking_send(TokenChunk { token: token_str, index: i }).is_err() {
            break;
        }

        let input = match Tensor::new(&[next_token], &inner.device) {
            Ok(t) => match t.unsqueeze(0) { Ok(t) => t, Err(_) => break },
            Err(_) => break,
        };
        let index_pos = prompt_tokens.len() + i;
        let logits = match model.forward(&input, index_pos) {
            Ok(l) => l,
            Err(_) => break,
        };
        let last = match logits.squeeze(0).and_then(|t| t.get(0)) {
            Ok(l) => l,
            Err(_) => break,
        };
        next_token = sample_token(&last, temperature);
    }
}

fn sample_token(logits: &Tensor, temperature: f32) -> u32 {
    if temperature <= 0.0 {
        logits.argmax(candle_core::D::Minus1)
            .and_then(|t| t.to_scalar::<u32>())
            .unwrap_or(0)
    } else {
        let scaled = logits.affine(1.0 / temperature as f64, 0.0)
            .unwrap_or_else(|_| logits.clone());
        let probs = candle_nn::ops::softmax(&scaled, candle_core::D::Minus1)
            .unwrap_or_else(|_| {
                Tensor::ones(logits.dims(), logits.dtype(), logits.device()).unwrap()
            });
        probs.argmax(candle_core::D::Minus1)
            .and_then(|t| t.to_scalar::<u32>())
            .unwrap_or(0)
    }
}
