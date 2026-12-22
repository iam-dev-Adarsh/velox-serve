//! GGUF quantized inference backend (candle, CPU/CUDA).
//!
//! Streams real tokens from a quantized Qwen2/Qwen2.5 GGUF file. One
//! `GgufEngine` instance exists per request; weights, tokenizer and the KV
//! prefix cache are shared through `GgufInner` and loaded on first use.
//!
//! KV cache: the prompt is split into fixed 16-token blocks. The block pool and
//! the radix-tree prefix cache (`kv_cache`) own the KV bytes of full prompt
//! blocks, so a repeated or shared prefix reuses its blocks instead of being
//! recomputed. Generated tokens beyond the prompt stay in the model's working
//! KV cache for the lifetime of the request.

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use velox_common::{ChatCompletionRequest, TokenChunk};

use crate::kv_cache::{
    block_bytes_for, PrefixCache, BLOCK_TOKENS, KV_ELEM_BYTES, MAX_POOL_BYTES,
};
use crate::qwen2::ModelWeights;
use crate::{Engine, EngineState, EngineTelemetry};

/// Model geometry needed to size KV blocks (all layers, K and V).
#[derive(Clone, Copy, Debug)]
struct KvDims {
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Default for KvDims {
    fn default() -> Self {
        // Qwen2.5-0.5B: 24 layers, 2 KV heads, 64 head dim.
        Self {
            layers: 24,
            kv_heads: 2,
            head_dim: 64,
        }
    }
}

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
    dims: KvDims,
    /// Fixed KV block pool + radix-tree prefix cache.
    cache: Mutex<PrefixCache>,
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

/// Read layer/head geometry from GGUF metadata (no tensor data is loaded).
fn peek_dims(model_path: &Path) -> Option<KvDims> {
    let mut file = std::fs::File::open(model_path).ok()?;
    let content = gguf_file::Content::read(&mut file).ok()?;
    let get = |key: &str| -> Option<usize> {
        content
            .metadata
            .get(key)
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
    };
    let layers = get("qwen2.block_count")?;
    let kv_heads = get("qwen2.attention.head_count_kv")?;
    let heads = get("qwen2.attention.head_count")?;
    let embd = get("qwen2.embedding_length")?;
    if heads == 0 || kv_heads == 0 || layers == 0 {
        return None;
    }
    Some(KvDims {
        layers,
        kv_heads,
        head_dim: embd / heads,
    })
}

/// Pack one 16-token block of KV rows into bytes. Layout per layer: K then V,
/// each `kv_heads * BLOCK_TOKENS * head_dim` f32 values in row order.
fn block_bytes_from_kv(
    layers_kv: &[(Tensor, Tensor)],
    dims: KvDims,
    block_index: usize,
) -> anyhow::Result<Vec<u8>> {
    let per_tensor = dims.kv_heads * BLOCK_TOKENS * dims.head_dim;
    let mut out = Vec::with_capacity(layers_kv.len() * 2 * per_tensor * KV_ELEM_BYTES);
    for (k, v) in layers_kv {
        for tensor in [k, v] {
            let rows = tensor
                .narrow(2, block_index * BLOCK_TOKENS, BLOCK_TOKENS)?
                .contiguous()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for value in rows {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Rebuild per-layer (K, V) tensors from cached prefix blocks.
fn kv_layers_from_blocks(
    cache: &PrefixCache,
    blocks: &[usize],
    dims: KvDims,
    device: &Device,
) -> anyhow::Result<Vec<(Tensor, Tensor)>> {
    let per_tensor_bytes = dims.kv_heads * BLOCK_TOKENS * dims.head_dim * KV_ELEM_BYTES;
    let per_layer_bytes = per_tensor_bytes * 2;
    let mut out = Vec::with_capacity(dims.layers);
    for layer in 0..dims.layers {
        let mut ks = Vec::with_capacity(blocks.len());
        let mut vs = Vec::with_capacity(blocks.len());
        for &block_id in blocks {
            let bytes = cache
                .block_bytes(block_id)
                .ok_or_else(|| anyhow::anyhow!("KV block {block_id} is not live"))?;
            if bytes.len() < per_layer_bytes * dims.layers {
                anyhow::bail!("KV block {block_id} is too small");
            }
            let base = layer * per_layer_bytes;
            let k_bytes = &bytes[base..base + per_tensor_bytes];
            let v_bytes = &bytes[base + per_tensor_bytes..base + per_layer_bytes];
            let kf: Vec<f32> = k_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let vf: Vec<f32> = v_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let shape = (1, dims.kv_heads, BLOCK_TOKENS, dims.head_dim);
            ks.push(Tensor::from_vec(kf, shape, device)?);
            vs.push(Tensor::from_vec(vf, shape, device)?);
        }
        let k = if ks.len() == 1 {
            ks.remove(0)
        } else {
            Tensor::cat(&ks, 2)?
        };
        let v = if vs.len() == 1 {
            vs.remove(0)
        } else {
            Tensor::cat(&vs, 2)?
        };
        out.push((k, v));
    }
    Ok(out)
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
    /// Build the shared state for a model/tokenizer pair. Carves the fixed KV
    /// block pool here, at startup.
    pub fn shared(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Arc<GgufInner> {
        let model_path = model_path.as_ref().to_path_buf();
        let model_name = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "gguf".to_string());
        let dims = peek_dims(&model_path).unwrap_or_default();
        let block_bytes = block_bytes_for(dims.layers, dims.kv_heads, dims.head_dim, BLOCK_TOKENS);
        let total_blocks = (MAX_POOL_BYTES / block_bytes.max(1)).max(1);
        tracing::info!(
            "KV pool: {total_blocks} blocks x {} KiB ({} MiB cap), {} blocks/token-span",
            block_bytes / 1024,
            (total_blocks * block_bytes) / (1024 * 1024),
            BLOCK_TOKENS
        );
        Arc::new(GgufInner {
            model_path,
            tokenizer_path: tokenizer_path.as_ref().to_path_buf(),
            device: Device::Cpu,
            model: Mutex::new(None),
            tokenizer: Mutex::new(None),
            eos_ids: Mutex::new(Vec::new()),
            gen_lock: Arc::new(tokio::sync::Mutex::new(())),
            model_name,
            dims,
            cache: Mutex::new(PrefixCache::new(total_blocks, block_bytes)),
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
            let dims = self.inner.dims;
            let device = self.inner.device.clone();

            // Reserve KV blocks for this request; fails cleanly when full.
            let mut plan = {
                let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                cache.begin_request(&ids, BLOCK_TOKENS)?
            };
            let matched = plan.matched_blocks;
            let prefix_tokens = matched * BLOCK_TOKENS;
            let full_prompt_blocks = ids.len() / BLOCK_TOKENS;

            let mut model_guard = self.inner.model.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
            let model = model_guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("model not loaded"))?;

            let logits = if matched > 0 {
                // Prefix hit: restore the cached KV blocks and prefill only the
                // new suffix tokens.
                let layers_kv = {
                    let cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                    kv_layers_from_blocks(&cache, &plan.reused_blocks, dims, &device)?
                };
                model.set_kv_cache_layers(layers_kv)?;
                let suffix = &ids[prefix_tokens..];
                let input = Tensor::new(suffix, &device)?.unsqueeze(0)?;
                model.forward(&input, prefix_tokens)?
            } else {
                model.clear_kv_cache();
                let input = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
                model.forward(&input, 0)?
            };

            // Snapshot newly computed full prompt blocks into the pool and
            // index them in the radix tree.
            if full_prompt_blocks > matched {
                if let Some(layers_kv) = model.kv_cache_layers() {
                    let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                    for seq_block in matched..full_prompt_blocks {
                        let bytes = block_bytes_from_kv(&layers_kv, dims, seq_block)?;
                        cache.store_block(&mut plan, seq_block, &bytes)?;
                    }
                }
            }
            drop(model_guard);
            {
                let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                cache.finish_request(plan, &ids, BLOCK_TOKENS);
            }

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

    fn telemetry(&self) -> EngineTelemetry {
        let mut telemetry = EngineTelemetry::default();
        if let Ok(cache) = self.inner.cache.lock() {
            let stats = cache.stats();
            telemetry.kv_blocks_total = Some(stats.total_blocks);
            telemetry.kv_blocks_free = Some(stats.free_blocks);
            telemetry.kv_blocks_used = Some(stats.used_blocks);
            telemetry.prefix_cache_hits = Some(stats.prefix_cache_hits);
            telemetry.prefix_cache_misses = Some(stats.prefix_cache_misses);
            telemetry.prefix_cache_hit_rate = Some(stats.hit_rate);
        }
        telemetry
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
