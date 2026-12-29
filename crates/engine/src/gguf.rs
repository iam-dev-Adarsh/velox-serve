//! GGUF quantized inference backend (candle, CPU/CUDA).
//!
//! Streams real tokens from a quantized Qwen2/Qwen2.5 GGUF file. Model weights
//! live once in `GgufInner`; every running sequence gets its own forked
//! `ModelWeights` (shared weight tensors, private KV cache) on the worker
//! thread, so several sequences run together with isolated KV state. A single
//! worker thread still touches the GPU and serializes one forward step at a
//! time; there is no per-generation lock.
//!
//! KV cache: the prompt is split into fixed 16-token blocks. The block pool and
//! the radix-tree prefix cache (`kv_cache`) own the KV bytes of full prompt
//! blocks, so a repeated or shared prefix reuses its blocks instead of being
//! recomputed. Each running sequence's KV tensors grow on the device as tokens
//! are generated and are dropped as soon as the sequence finishes, is
//! cancelled, disconnects, or is preempted.

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use velox_common::{ChatCompletionRequest, ChatMessage, TokenChunk};

use crate::kv_cache::{
    block_bytes_for, PrefixCache, BLOCK_TOKENS, KV_ELEM_BYTES, MAX_POOL_BYTES,
};
use crate::qwen2::ModelWeights;
use crate::speculative::{speculative_decode, DraftLike, Rng, SpecConfig, TargetLike};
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

impl KvDims {
    /// Bytes of K and V per token for this geometry (FP32 KV).
    fn bytes_per_token(&self) -> usize {
        self.layers * 2 * self.kv_heads * self.head_dim * KV_ELEM_BYTES
    }
}

/// A job sent to the single CUDA worker thread.
type WorkerJob = Box<dyn FnOnce(&mut WorkerState) -> anyhow::Result<()> + Send>;

/// Shared per-model weights and, for the draft model, the captured graph
/// scratch state. Only the worker thread touches the device and KV tensors.
struct SlotState {
    model: ModelWeights,
    /// Scratch KV length used by the draft graph (positions in graph buffers).
    kv_len: usize,
    /// Last logits on the shared slot (kept for the old single-slot helpers).
    last_logits: Option<Vec<f32>>,
    /// CUDA graph for the draft decode step (one capture per KV bucket).
    draft_graph: Option<DraftGraph>,
    /// Set when a capture or replay failed; draft steps fall back to eager.
    draft_graph_disabled: bool,
}

#[cfg(feature = "cuda")]
type GraphPool = candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool;
#[cfg(not(feature = "cuda"))]
type GraphPool = ();

/// Captured draft decode graph for one fixed KV bucket.
#[cfg(feature = "cuda")]
struct DraftGraph {
    bucket: usize,
    graph: candle_core::cuda_backend::cudarc::driver::CudaGraph,
    logits: Tensor,
    zero_idx: Tensor,
    emb: Tensor,
    pos: Tensor,
    /// Fixed KV buffers captured by the graph; keep them alive across requests.
    kv: Vec<(Tensor, Tensor)>,
}

#[cfg(not(feature = "cuda"))]
struct DraftGraph {
    #[allow(dead_code)]
    kv: Vec<(Tensor, Tensor)>,
}

/// Per-running-sequence KV state. Lives only on the worker thread.
struct SessionKv {
    /// Dedicated target weights (shared tensors) with a private KV cache.
    target: ModelWeights,
    target_kv_len: usize,
    target_last_logits: Option<Vec<f32>>,
    /// Dedicated draft weights (shared tensors) with a private eager KV cache.
    draft: Option<ModelWeights>,
    draft_kv_len: usize,
    draft_last_logits: Option<Vec<f32>>,
    spec: Option<SpecRuntime>,
    /// CUDA graph for this sequence's plain decode step, one per KV bucket.
    target_graph: Option<DraftGraph>,
    /// Set when a capture or replay failed; this sequence decodes eagerly.
    target_graph_disabled: bool,
}

/// Speculative decode state for one running sequence.
struct SpecRuntime {
    cfg: SpecConfig,
    rng: Rng,
    pending: Option<u32>,
    queue: VecDeque<u32>,
    drafted_total: u64,
    accepted_total: u64,
    target_passes: u64,
    emitted_total: u64,
}

struct WorkerState {
    device: Device,
    target: Option<SlotState>,
    target_path: PathBuf,
    draft: Option<SlotState>,
    draft_path: Option<PathBuf>,
    /// Private CUDA memory pool for non-graph allocations (target/draft KV).
    verify_pool: Option<GraphPool>,
    /// One KV state per open sequence, keyed by session id.
    sessions: HashMap<u64, SessionKv>,
}

/// Result of one real-model decode step for one sequence.
struct StepInfo {
    token: u32,
    accept_rate: f32,
    speedup: f32,
}

/// Log the largest tensors and total size of a GGUF file, plus whether the
/// output projection is tied to the token embedding table.
fn log_vram_table(content: &gguf_file::Content, label: &str) {
    let mut rows: Vec<(String, String, f64)> = Vec::with_capacity(content.tensor_infos.len());
    let mut total_bytes: usize = 0;
    for (name, info) in &content.tensor_infos {
        let elems: usize = info.shape.dims().iter().product();
        let block = info.ggml_dtype.block_size().max(1);
        let bytes = elems.div_ceil(block) * info.ggml_dtype.type_size();
        total_bytes += bytes;
        rows.push((
            name.clone(),
            format!("{:?}", info.ggml_dtype),
            bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    let tied = !content.tensor_infos.contains_key("output.weight")
        && content.tensor_infos.contains_key("token_embd.weight");
    tracing::info!(
        "vram_table {label}: total={:.1} MB tensors={} output_tied_to_token_embd={tied}",
        total_bytes as f64 / (1024.0 * 1024.0),
        rows.len()
    );
    for (name, dtype, mb) in rows.iter().take(8) {
        tracing::info!("vram_table {label}: {name} {dtype} {mb:.1} MB");
    }
}

/// Load one GGUF model onto `device` and log device, path and load time.
fn load_weights(device: &Device, path: &Path, label: &str) -> anyhow::Result<ModelWeights> {
    if !path.exists() {
        anyhow::bail!("{label} model not found: {}", path.display());
    }
    let started = Instant::now();
    let mut file = std::fs::File::open(path)
        .map_err(|e| anyhow::anyhow!("cannot open {label} model: {e}"))?;
    let content = gguf_file::Content::read(&mut file)
        .map_err(|e| anyhow::anyhow!("{label} GGUF read failed: {e}"))?;
    log_vram_table(&content, label);
    let mut weights = ModelWeights::from_gguf(content, &mut file, device)
        .map_err(|e| anyhow::anyhow!("{label} model load failed: {e}"))?;

    tracing::info!(
        "loaded {label} model {} in {:.2}s on {:?} (thread {})",
        path.display(),
        started.elapsed().as_secs_f32(),
        device,
        std::thread::current().name().unwrap_or("unknown")
    );
    Ok(weights)
}

/// Shared, lazily loaded model state. Cloned cheaply through its `Arc`.
pub struct GgufInner {
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    device_name: String,
    /// Normal-priority worker jobs (forward steps, prefill, load).
    worker_tx: std::sync::mpsc::Sender<WorkerJob>,
    /// High-priority jobs (session release) drained before the next step.
    urgent_tx: std::sync::mpsc::Sender<WorkerJob>,
    tokenizer: Mutex<Option<Tokenizer>>,
    eos_ids: Mutex<Vec<u32>>,
    model_name: String,
    dims: KvDims,
    draft_dims: Option<KvDims>,
    /// Fixed KV block pool + radix-tree prefix cache.
    cache: Mutex<PrefixCache>,
    /// Eager load error captured at startup (for example CUDA OOM).
    startup_error: Mutex<Option<String>>,
    /// True when a draft model path is configured for speculative decoding.
    draft_configured: bool,
    /// Fast path for per-sequence startup after the models are loaded.
    models_loaded: AtomicBool,
    next_session_id: AtomicU64,
}

/// Pick the inference device once at startup. With the `cuda` feature on, try
/// GPU 0 first and fall back to CPU with a warning. Without the feature, use CPU.
fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    match Device::new_cuda(0) {
        Ok(device) => {
            tracing::info!("device: CUDA GPU 0 selected ({device:?})");
            return device;
        }
        Err(err) => {
            tracing::warn!("device: CUDA GPU 0 unavailable ({err}); falling back to CPU");
        }
    }
    tracing::info!("device: CPU selected");
    Device::Cpu
}

impl GgufInner {
    /// Name of the device this engine runs on.
    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }

    /// True when a draft model path is configured for speculative decoding.
    pub fn has_draft(&self) -> bool {
        self.draft_configured
    }

    /// Load the tokenizer and both models if they are not loaded yet.
    pub fn ensure_ready(&self) -> anyhow::Result<()> {
        self.ensure_loaded()
    }

    /// Token-level KV block budget for the scheduler. Starts from the prefix
    /// cache pool size and caps it by free VRAM so 4 GB cards do not run out
    /// of memory when many long sequences run together. The scheduler limits
    /// running sequences to this block count and preempts when it is full.
    pub fn kv_block_budget(&self) -> usize {
        let total = self
            .cache
            .lock()
            .map(|c| c.stats().total_blocks)
            .unwrap_or(128);
        let mut per_token = self.dims.bytes_per_token();
        if let Some(d) = self.draft_dims {
            per_token += d.bytes_per_token();
        }
        let per_block = per_token.saturating_mul(BLOCK_TOKENS).max(1);
        let headroom = match gpu_vram_gb() {
            Some((used, total_gb)) => {
                let free = (total_gb - used).max(0.0) as f64;
                // Keep a large share of free VRAM for activations, the draft
                // graph scratch and allocator fragmentation.
                (free * 0.55 * 1024.0 * 1024.0 * 1024.0) as usize
            }
            None => 256 * 1024 * 1024,
        };
        (headroom / per_block).max(8).min(total)
    }

    fn ensure_loaded(&self) -> anyhow::Result<()> {
        // Fast path after startup: models and tokenizer are already loaded, so
        // opening a new sequence never queues a blocking worker job.
        if self.models_loaded.load(Ordering::Acquire)
            && self.tokenizer.lock().map(|t| t.is_some()).unwrap_or(false)
        {
            return Ok(());
        }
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

        if let Some(err) = self
            .startup_error
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone()
        {
            anyhow::bail!("{err}");
        }
        self.load_models()?;
        Ok(())
    }

    /// Load the target model and, when configured, the draft model on the
    /// worker thread. Idempotent: already-loaded models are skipped.
    fn load_models(&self) -> anyhow::Result<()> {
        self.run_job(move |state| {
            if state.target.is_none() {
                let path = state.target_path.clone();
                let weights = load_weights(&state.device, &path, "target")?;
                state.target = Some(SlotState {
                    model: weights,
                    kv_len: 0,
                    last_logits: None,
                    draft_graph: None,
                    draft_graph_disabled: false,
                });
            }
            if state.draft.is_none() {
                if let Some(path) = state.draft_path.clone() {
                    let weights = load_weights(&state.device, &path, "draft")?;
                    state.draft = Some(SlotState {
                        model: weights,
                        kv_len: 0,
                        last_logits: None,
                        draft_graph: None,
                        draft_graph_disabled: false,
                    });
                }
            }
            Ok(())
        })
    }

    /// Send one job to the CUDA worker thread and wait for its result.
    fn run_job<T, F>(&self, job: F) -> anyhow::Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut WorkerState) -> anyhow::Result<T> + Send + 'static,
    {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        let sent = self.worker_tx.send(Box::new(move |state: &mut WorkerState| {
            let result = job(state);
            if let Err(err) = &result {
                let thread = std::thread::current().name().unwrap_or("unknown").to_string();
                tracing::warn!(thread = %thread, "engine job failed: {err}");
            }
            let _ = reply_tx.send(result);
            Ok(())
        }));
        if sent.is_err() {
            anyhow::bail!(
                "CUDA worker thread is not running (caller thread {:?})",
                std::thread::current().name()
            );
        }
        reply_rx.recv().map_err(|_| {
            anyhow::anyhow!(
                "CUDA worker thread stopped before replying (caller thread {:?})",
                std::thread::current().name()
            )
        })?
    }

    /// Same as `run_job`, but waits on the blocking pool so async tasks do not block.
    async fn run_job_async<T, F>(self: &Arc<Self>, job: F) -> anyhow::Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut WorkerState) -> anyhow::Result<T> + Send + 'static,
    {
        let inner = self.clone();
        tokio::task::spawn_blocking(move || inner.run_job(job)).await?
    }

    /// Queue a high-priority job (used to free a session's KV state).
    fn send_urgent<F>(&self, job: F)
    where
        F: FnOnce(&mut WorkerState) -> anyhow::Result<()> + Send + 'static,
    {
        let _ = self.urgent_tx.send(Box::new(job));
    }

    /// Format a message list into the ChatML template Qwen2.5-Instruct expects.
    fn encode_messages(&self, messages: &[ChatMessage]) -> anyhow::Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let tok = tok
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("tokenizer not loaded"))?;
        let mut prompt = String::new();
        for message in messages {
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

    /// Keep the legacy request-based encoder for the `Engine` trait path.
    fn encode_chat(&self, req: &ChatCompletionRequest) -> anyhow::Result<Vec<u32>> {
        self.encode_messages(&req.messages)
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

    fn eos_ids_vec(&self) -> anyhow::Result<Vec<u32>> {
        Ok(self
            .eos_ids
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone())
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
    blocks: &[Vec<u8>],
    dims: KvDims,
    device: &Device,
) -> anyhow::Result<Vec<(Tensor, Tensor)>> {
    let per_tensor_bytes = dims.kv_heads * BLOCK_TOKENS * dims.head_dim * KV_ELEM_BYTES;
    let per_layer_bytes = per_tensor_bytes * 2;
    let mut out = Vec::with_capacity(dims.layers);
    for layer in 0..dims.layers {
        let mut ks = Vec::with_capacity(blocks.len());
        let mut vs = Vec::with_capacity(blocks.len());
        for (i, bytes) in blocks.iter().enumerate() {
            if bytes.len() < per_layer_bytes * dims.layers {
                anyhow::bail!("KV block {i} is too small");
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

/// One generation sequence on the shared real model. Holds no device state;
/// its KV state lives on the worker thread under `id`, created on the first
/// token request and freed through `release` / `preempt` (or on drop).
pub struct GgufSequence {
    inner: Arc<GgufInner>,
    id: u64,
    prompt_ids: Vec<u32>,
    prompt_tokens: usize,
    emitted: Vec<u32>,
    max_tokens: usize,
    draft_k: usize,
    session_open: bool,
    finished: bool,
    released: bool,
    accept_rate: f32,
    speedup: f32,
}

impl GgufSequence {
    /// Encode the chat messages into prompt token ids and allocate a session id.
    pub fn new(
        inner: Arc<GgufInner>,
        messages: &[ChatMessage],
        max_tokens: usize,
        draft_k: usize,
    ) -> anyhow::Result<Self> {
        inner.ensure_loaded()?;
        let prompt_ids = inner.encode_messages(messages)?;
        if prompt_ids.is_empty() {
            anyhow::bail!("empty prompt");
        }
        let id = inner.next_session_id.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner,
            id,
            prompt_tokens: prompt_ids.len(),
            prompt_ids,
            emitted: Vec::new(),
            max_tokens: max_tokens.max(1),
            draft_k,
            session_open: false,
            finished: false,
            released: false,
            accept_rate: 0.0,
            speedup: 1.0,
        })
    }

    /// Context tokens so far: prompt tokens plus emitted tokens.
    pub fn context_tokens(&self) -> usize {
        self.prompt_tokens + self.emitted.len()
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Last observed speculative accept rate and speedup for this sequence.
    pub fn stats(&self) -> (f32, f32) {
        (self.accept_rate, self.speedup)
    }

    /// Free this sequence's KV state on the worker thread.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if self.session_open {
            self.session_open = false;
            let id = self.id;
            self.inner.send_urgent(move |state| {
                state.sessions.remove(&id);
                Ok(())
            });
        }
    }

    /// Drop this sequence's KV state but keep the emitted tokens so the next
    /// call re-prefills prompt + emitted tokens and resumes the sequence.
    pub fn preempt(&mut self) {
        if self.released {
            return;
        }
        if self.session_open {
            self.session_open = false;
            let id = self.id;
            self.inner.send_urgent(move |state| {
                state.sessions.remove(&id);
                Ok(())
            });
        }
    }

    /// Produce the next token text. Returns None at EOS or max tokens.
    pub async fn next_token(&mut self) -> anyhow::Result<Option<String>> {
        if self.finished || self.released {
            return Ok(None);
        }
        let id = self.id;
        if !self.session_open {
            let mut ids = self.prompt_ids.clone();
            ids.extend_from_slice(&self.emitted);
            let inner = self.inner.clone();
            let inner_job = inner.clone();
            let draft_k = self.draft_k;
            let emitted_base = self.emitted.len() as u64;
            inner
                .run_job_async(move |state| {
                    session_open_job(&inner_job, state, id, &ids, draft_k, emitted_base)
                })
                .await?;
            self.session_open = true;
        }
        let inner = self.inner.clone();
        let step: StepInfo = inner
            .run_job_async(move |state| session_step_job(state, id))
            .await?;
        self.accept_rate = step.accept_rate;
        self.speedup = step.speedup;
        log_token_id(step.token);
        let eos = inner.eos_ids_vec()?;
        if eos.contains(&step.token) {
            self.finished = true;
            return Ok(None);
        }
        let text = inner.decode(&[step.token])?;
        self.emitted.push(step.token);
        if self.emitted.len() >= self.max_tokens {
            self.finished = true;
        }
        Ok(Some(text))
    }
}

impl Drop for GgufSequence {
    fn drop(&mut self) {
        if !self.released && self.session_open {
            let id = self.id;
            let _ = self.inner.urgent_tx.send(Box::new(
                move |state: &mut WorkerState| {
                    state.sessions.remove(&id);
                    Ok(())
                },
            ));
        }
    }
}

/// Mutable state owned by the historical single-request `Engine::step` path.
/// Each `GgufEngine` owns one `GgufSequence` backed by its own worker session.
pub struct GgufEngine {
    inner: Arc<GgufInner>,
    draft_k: usize,
    seq: Option<GgufSequence>,
}

impl GgufEngine {
    /// Build the shared state for a model/tokenizer pair. Carves the fixed KV
    /// block pool here, at startup. If `VELOX_DRAFT_MODEL` is set, that GGUF
    /// path is loaded as the draft model on the same worker thread.
    pub fn shared(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Arc<GgufInner> {
        let draft = std::env::var_os("VELOX_DRAFT_MODEL").map(PathBuf::from);
        Self::shared_with_draft(model_path, tokenizer_path, draft.as_deref())
    }

    /// Build shared state with an optional draft model loaded on the same
    /// `velox-cuda` worker thread. Both models load eagerly here so a VRAM
    /// shortfall is reported at startup.
    pub fn shared_with_draft(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        draft_path: Option<&Path>,
    ) -> Arc<GgufInner> {
        let model_path = model_path.as_ref().to_path_buf();
        let draft_path = draft_path.map(|p| p.to_path_buf());
        let model_name = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "gguf".to_string());
        let dims = peek_dims(&model_path).unwrap_or_default();
        let draft_dims = draft_path.as_ref().and_then(|p| peek_dims(p));
        let block_bytes = block_bytes_for(dims.layers, dims.kv_heads, dims.head_dim, BLOCK_TOKENS);
        let total_blocks = (MAX_POOL_BYTES / block_bytes.max(1)).max(1);
        let (worker_tx, worker_rx) = std::sync::mpsc::channel::<WorkerJob>();
        let (urgent_tx, urgent_rx) = std::sync::mpsc::channel::<WorkerJob>();
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<String>(1);
        let worker_target_path = model_path.clone();
        let worker_draft_path = draft_path.clone();
        std::thread::Builder::new()
            .name("velox-cuda".to_string())
            .spawn(move || {
                let device = select_device();
                let _ = init_tx.send(format!("{device:?}"));
                let mut state = WorkerState {
                    device,
                    target: None,
                    target_path: worker_target_path,
                    draft: None,
                    draft_path: worker_draft_path,
                    verify_pool: None,
                    sessions: HashMap::new(),
                };
                while let Ok(job) = worker_rx.recv() {
                    // Free sessions first so released KV memory is reclaimed
                    // before the next forward step starts.
                    while let Ok(urgent) = urgent_rx.try_recv() {
                        if let Err(err) = urgent(&mut state) {
                            tracing::warn!("urgent worker job failed: {err}");
                        }
                    }
                    let thread = std::thread::current().name().unwrap_or("unknown").to_string();
                    if let Err(err) = job(&mut state) {
                        tracing::warn!(thread = %thread, "worker job failed: {err}");
                    }
                    while let Ok(urgent) = urgent_rx.try_recv() {
                        if let Err(err) = urgent(&mut state) {
                            tracing::warn!("urgent worker job failed: {err}");
                        }
                    }
                }
                while let Ok(urgent) = urgent_rx.try_recv() {
                    let _ = urgent(&mut state);
                }
            })
            .expect("spawn velox-cuda worker thread");
        let device_name = init_rx.recv().unwrap_or_else(|_| "Cpu".to_string());
        tracing::info!(
            "KV pool: {total_blocks} blocks x {} KiB ({} MiB cap), {} blocks/token-span",
            block_bytes / 1024,
            (total_blocks * block_bytes) / (1024 * 1024),
            BLOCK_TOKENS
        );
        let draft_configured = draft_path.is_some();
        let inner = Arc::new(GgufInner {
            model_path,
            tokenizer_path: tokenizer_path.as_ref().to_path_buf(),
            device_name,
            worker_tx,
            urgent_tx,
            tokenizer: Mutex::new(None),
            eos_ids: Mutex::new(Vec::new()),
            model_name,
            dims,
            draft_dims,
            cache: Mutex::new(PrefixCache::new(total_blocks, block_bytes)),
            startup_error: Mutex::new(None),
            draft_configured,
            models_loaded: AtomicBool::new(false),
            next_session_id: AtomicU64::new(1),
        });
        // Eager load so a VRAM shortfall is logged at startup, not mid-request.
        let loaded = inner.load_models();
        match &loaded {
            Ok(()) => {
                inner.models_loaded.store(true, Ordering::Release);
                if let Some((used, total)) = gpu_vram_gb() {
                    tracing::info!("VRAM after models loaded: {used:.2}/{total:.2} GB (used/total)");
                }
            }
            Err(err) => {
                tracing::error!("model load failed on thread velox-cuda: {err}");
                if let Ok(mut slot) = inner.startup_error.lock() {
                    *slot = Some(format!("model load failed: {err}"));
                }
                if let Some((used, total)) = gpu_vram_gb() {
                    tracing::info!("VRAM after failed load: {used:.2}/{total:.2} GB (used/total)");
                }
            }
        }
        inner
    }

    /// Create a per-request engine bound to the shared weights.
    pub fn session(inner: &Arc<GgufInner>) -> Self {
        Self::session_with_k(inner, SpecConfig::default().k)
    }

    /// Create a per-request engine. When the shared state has a draft model,
    /// the speculative decode path is enabled with lookahead `draft_k`.
    pub fn session_with_k(inner: &Arc<GgufInner>, draft_k: usize) -> Self {
        Self {
            inner: inner.clone(),
            draft_k,
            seq: None,
        }
    }

    async fn ensure_loaded_async(&self) -> anyhow::Result<()> {
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || inner.ensure_loaded()).await?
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
        if self.seq.is_none() {
            self.ensure_loaded_async().await?;
            let max_tokens = req.max_tokens.unwrap_or(64).max(1);
            let seq = GgufSequence::new(
                self.inner.clone(),
                &req.messages,
                max_tokens,
                self.draft_k,
            )?;
            self.seq = Some(seq);
        }
        let seq = self.seq.as_mut().expect("sequence created above");
        match seq.next_token().await? {
            Some(text) => {
                let finished = seq.is_finished();
                let idx = state.step_index;
                state.step_index += 1;
                Ok(Some(TokenChunk {
                    token: text,
                    index: idx,
                    logprob: None,
                    is_finished: finished,
                }))
            }
            None => {
                state.finished = true;
                Ok(None)
            }
        }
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
        if let Some(seq) = &self.seq {
            let (accept_rate, speedup) = seq.stats();
            telemetry.draft_accept_rate = Some(accept_rate);
            telemetry.speculative_speedup = Some(speedup);
        }
        telemetry
    }
}

/// Prefill a sequence's forked target model with `ids`, using the shared
/// radix prefix cache when leading blocks match. Returns the next-token logits.
fn prefill_target_fork(
    inner: &Arc<GgufInner>,
    device: &Device,
    model: &mut ModelWeights,
    ids: &[u32],
    verify_pool: &mut Option<GraphPool>,
) -> anyhow::Result<Vec<f32>> {
    let dims = inner.dims;
    let mut plan = {
        let mut cache = inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
        cache.begin_request(ids, BLOCK_TOKENS)?
    };
    let matched = plan.matched_blocks;
    let prefix_tokens = matched * BLOCK_TOKENS;
    let full_prompt_blocks = ids.len() / BLOCK_TOKENS;
    let reused_bytes = if matched > 0 {
        let cache = inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut blocks = Vec::with_capacity(plan.reused_blocks.len());
        for &block_id in &plan.reused_blocks {
            let bytes = cache
                .block_bytes(block_id)
                .ok_or_else(|| anyhow::anyhow!("KV block {block_id} is not live"))?;
            blocks.push(bytes.to_vec());
        }
        blocks
    } else {
        Vec::new()
    };

    let pool_guard = enter_pool(verify_pool, device).ok().flatten();
    let computed = (|| -> anyhow::Result<Vec<f32>> {
        let logits_t = if matched > 0 {
            let layers_kv = kv_layers_from_blocks(&reused_bytes, dims, device)?;
            model.set_kv_cache_layers(layers_kv)?;
            let suffix = &ids[prefix_tokens..];
            let input = Tensor::new(suffix, device)?.unsqueeze(0)?;
            model.forward(&input, prefix_tokens)?
        } else {
            model.clear_kv_cache();
            let input = Tensor::new(ids, device)?.unsqueeze(0)?;
            model.forward(&input, 0)?
        };
        Ok(logits_t
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?)
    })();
    leave_pool(pool_guard);
    let logits = match computed {
        Ok(l) => l,
        Err(err) => {
            if let Ok(mut cache) = inner.cache.lock() {
                cache.finish_request(plan, ids, BLOCK_TOKENS);
            }
            return Err(err);
        }
    };

    // Snapshot newly computed full prompt blocks to the block pool.
    let mut new_blocks: Vec<(usize, Vec<u8>)> = Vec::new();
    if full_prompt_blocks > matched {
        if let Some(layers_kv) = model.kv_cache_layers() {
            let pool_guard = enter_pool(verify_pool, device).ok().flatten();
            let res = (|| -> anyhow::Result<Vec<(usize, Vec<u8>)>> {
                let mut out = Vec::new();
                for seq_block in matched..full_prompt_blocks {
                    let bytes = block_bytes_from_kv(&layers_kv, dims, seq_block)?;
                    out.push((seq_block, bytes));
                }
                Ok(out)
            })();
            leave_pool(pool_guard);
            match res {
                Ok(b) => new_blocks = b,
                Err(err) => {
                    if let Ok(mut cache) = inner.cache.lock() {
                        cache.finish_request(plan, ids, BLOCK_TOKENS);
                    }
                    return Err(err);
                }
            }
        }
    }
    {
        let mut cache = inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
        if !new_blocks.is_empty() {
            for (seq_block, bytes) in &new_blocks {
                cache.store_block(&mut plan, *seq_block, bytes)?;
            }
        }
        cache.finish_request(plan, ids, BLOCK_TOKENS);
    }
    if std::env::var_os("VELOX_PARITY_LOG").is_some() {
        let (i1, v1, i2, v2) = top2(&logits);
        tracing::info!(
            target: "parity_log",
            "fill top1_id={i1} top1={v1:.6} top2_id={i2} top2={v2:.6} gap={:.6e}",
            v1 - v2
        );
    }
    Ok(logits)
}

/// Open one worker-side sequence: fork target/draft weights with empty KV,
/// prefill the prefix, and (re)set the speculative state.
fn session_open_job(
    inner: &Arc<GgufInner>,
    state: &mut WorkerState,
    id: u64,
    ids: &[u32],
    draft_k: usize,
    emitted_base: u64,
) -> anyhow::Result<()> {
    let WorkerState {
        device,
        target,
        draft,
        verify_pool,
        sessions,
        ..
    } = state;
    let device = device.clone();
    let mut target_model = target
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("target model not loaded"))?
        .model
        .fork_empty_kv()?;
    let logits = prefill_target_fork(inner, &device, &mut target_model, ids, verify_pool)?;
    target_model.clear_masks();

    let mut draft_model = if draft_k > 0 {
        match draft.as_ref() {
            Some(src) => Some(src.model.fork_empty_kv()?),
            None => None,
        }
    } else {
        None
    };
    let mut draft_last_logits = None;
    let mut draft_kv_len = 0usize;
    if let Some(dm) = draft_model.as_mut() {
        let pool_guard = enter_pool(verify_pool, &device).ok().flatten();
        let res = (|| -> anyhow::Result<Vec<f32>> {
            dm.clear_kv_cache();
            let input = Tensor::new(ids, &device)?.unsqueeze(0)?;
            let out = dm.forward(&input, 0)?;
            Ok(out.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
        })();
        leave_pool(pool_guard);
        let dl = res?;
        dm.clear_masks();
        draft_last_logits = Some(dl);
        draft_kv_len = ids.len();
    }
    let spec = if draft_model.is_some() {
        let mut cfg = SpecConfig::default();
        cfg.max_k = 3;
        cfg.k = draft_k.clamp(cfg.min_k, cfg.max_k);
        Some(SpecRuntime {
            cfg,
            rng: Rng::new(SpecConfig::default().seed),
            pending: None,
            queue: VecDeque::new(),
            drafted_total: 0,
            accepted_total: 0,
            target_passes: 0,
            emitted_total: emitted_base,
        })
    } else {
        None
    };
    sessions.insert(
        id,
        SessionKv {
            target: target_model,
            target_kv_len: ids.len(),
            target_last_logits: Some(logits),
            draft: draft_model,
            draft_kv_len,
            draft_last_logits,
            spec,
            target_graph: None,
            target_graph_disabled: false,
        },
    );
    Ok(())
}

/// Advance one worker-side sequence by one token.
fn session_step_job(state: &mut WorkerState, id: u64) -> anyhow::Result<StepInfo> {
    let WorkerState {
        device,
        draft: draft_scratch,
        verify_pool,
        sessions,
        ..
    } = state;
    let device = device.clone();
    let sess = sessions
        .get_mut(&id)
        .ok_or_else(|| anyhow::anyhow!("session {id} is not open"))?;
    let SessionKv {
        target,
        target_kv_len,
        target_last_logits,
        draft,
        draft_kv_len,
        draft_last_logits,
        spec,
        target_graph,
        target_graph_disabled,
    } = sess;

    if spec.is_none() {
        let logits = target_last_logits
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("target KV not primed"))?;
        let tok = argmax_f32(logits);
        let pos = *target_kv_len;
        let next = plain_step(
            target,
            &device,
            verify_pool,
            target_graph,
            target_graph_disabled,
            tok,
            pos,
        )?;
        *target_kv_len = pos + 1;
        *target_last_logits = Some(next);
        return Ok(StepInfo {
            token: tok,
            accept_rate: 0.0,
            speedup: 1.0,
        });
    }

    if spec.as_ref().expect("spec state").queue.is_empty() {
        let (pending, k_before, mut cfg, mut rng) = {
            let s = spec.as_ref().expect("spec state");
            (s.pending, s.cfg.k, s.cfg.clone(), s.rng.clone())
        };
        let start = *target_kv_len;
        debug_assert_eq!(start, *draft_kv_len);
        let draft_model = draft
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("draft model missing"))?;
        let (proposals, graph_used) = draft_batch(
            &device,
            draft_model,
            draft_kv_len,
            draft_last_logits,
            draft_scratch,
            verify_pool,
            pending,
            k_before,
        )?;
        let draft_tokens: Vec<u32> = proposals.iter().map(|(t, _)| *t).collect();
        let target_dists = target_verify_session(
            &device,
            verify_pool,
            target,
            target_kv_len,
            target_last_logits,
            pending,
            &draft_tokens,
        )?;

        struct CachedDraft {
            items: VecDeque<(u32, Vec<f32>)>,
        }
        impl DraftLike for CachedDraft {
            fn draft_step(&mut self) -> Vec<(u32, Vec<f32>)> {
                self.items.pop_front().map(|x| vec![x]).unwrap_or_default()
            }
        }
        struct CachedTarget {
            dists: Vec<Vec<f32>>,
        }
        impl TargetLike for CachedTarget {
            fn verify(&mut self, _tokens: &[u32]) -> Vec<Vec<f32>> {
                self.dists.clone()
            }
        }
        let mut draft_impl = CachedDraft {
            items: proposals.into(),
        };
        let mut target_impl = CachedTarget {
            dists: target_dists,
        };
        let result = speculative_decode(&mut draft_impl, &mut target_impl, &mut cfg, &mut rng);
        if result.tokens.is_empty() {
            anyhow::bail!("speculative round produced no tokens");
        }
        let accepted = result.tokens.len() - 1;
        let base = start + usize::from(pending.is_some());
        let new_kv_len = base + accepted;

        // Trim the target KV to the accepted prefix.
        let pool_guard = enter_pool(verify_pool, &device).ok().flatten();
        let trim_res = target.truncate_kv(new_kv_len);
        leave_pool(pool_guard);
        trim_res?;
        *target_kv_len = new_kv_len;
        *target_last_logits = None;

        // Update the draft KV to the accepted prefix.
        if graph_used {
            let graph_kv = draft_scratch
                .as_ref()
                .and_then(|s| s.draft_graph.as_ref())
                .map(|g| g.kv.clone())
                .ok_or_else(|| anyhow::anyhow!("draft graph buffers missing"))?;
            let add = new_kv_len.saturating_sub(start);
            if add > 0 {
                let cur_layers = draft
                    .as_ref()
                    .and_then(|m| m.kv_cache_layers())
                    .ok_or_else(|| anyhow::anyhow!("draft eager KV missing"))?;
                let pool_guard = enter_pool(verify_pool, &device).ok().flatten();
                let res = (|| -> anyhow::Result<Vec<(Tensor, Tensor)>> {
                    let mut merged = Vec::with_capacity(cur_layers.len());
                    for ((ck, cv), (gk, gv)) in cur_layers.iter().zip(graph_kv.iter()) {
                        let gk_rows = gk.narrow(2, start, add)?.contiguous()?;
                        let gv_rows = gv.narrow(2, start, add)?.contiguous()?;
                        merged.push((
                            Tensor::cat(&[ck, &gk_rows], 2)?,
                            Tensor::cat(&[cv, &gv_rows], 2)?,
                        ));
                    }
                    Ok(merged)
                })();
                leave_pool(pool_guard);
                draft
                    .as_mut()
                    .expect("draft model present")
                    .set_kv_cache_layers(res?)?;
            }
            *draft_kv_len = new_kv_len;
            *draft_last_logits = None;
        } else {
            if let Some(dm) = draft.as_mut() {
                let pool_guard = enter_pool(verify_pool, &device).ok().flatten();
                let res = dm.truncate_kv(new_kv_len);
                leave_pool(pool_guard);
                res?;
            }
            *draft_kv_len = new_kv_len;
            *draft_last_logits = None;
        }

        let s = spec.as_mut().expect("spec state");
        s.cfg = cfg;
        s.rng = rng;
        s.pending = result.tokens.last().copied();
        s.queue.extend(result.tokens.iter().copied());
        s.drafted_total += k_before as u64;
        s.accepted_total += accepted as u64;
        s.target_passes += 1;
    }

    let s = spec.as_mut().expect("spec state");
    let tok = s
        .queue
        .pop_front()
        .ok_or_else(|| anyhow::anyhow!("speculative queue is empty"))?;
    s.emitted_total += 1;
    let accept_rate = if s.drafted_total > 0 {
        s.accepted_total as f32 / s.drafted_total as f32
    } else {
        0.0
    };
    let speedup = if s.target_passes > 0 {
        s.emitted_total as f32 / s.target_passes as f32
    } else {
        1.0
    };
    Ok(StepInfo {
        token: tok,
        accept_rate,
        speedup,
    })
}

/// Run the draft side of one speculative round: pending feed plus K greedy
/// draft steps. Uses the shared CUDA graph scratch when available and falls
/// back to the sequence's eager draft KV otherwise.
fn draft_batch(
    device: &Device,
    draft_model: &mut ModelWeights,
    draft_kv_len: &mut usize,
    draft_last_logits: &mut Option<Vec<f32>>,
    draft_scratch: &mut Option<SlotState>,
    verify_pool: &mut Option<GraphPool>,
    pending: Option<u32>,
    k: usize,
) -> anyhow::Result<(Vec<(u32, Vec<f32>)>, bool)> {
    let start = *draft_kv_len;
    #[cfg(feature = "cuda")]
    if let Some(scratch) = draft_scratch.as_mut() {
        if !scratch.draft_graph_disabled
            && std::env::var_os("VELOX_DISABLE_DRAFT_GRAPH").is_none()
        {
            let res = graph_draft_batch(
                scratch,
                device,
                draft_model,
                start,
                draft_last_logits.as_ref(),
                pending,
                k,
            );
            match res {
                Ok(proposals) => {
                    *draft_kv_len = start + usize::from(pending.is_some()) + k;
                    *draft_last_logits = None;
                    return Ok((proposals, true));
                }
                Err(err) => {
                    tracing::warn!(
                        "draft CUDA graph step failed ({err}); falling back to eager draft"
                    );
                    scratch.draft_graph_disabled = true;
                    scratch.draft_graph = None;
                }
            }
        }
    }

    // Eager path on the sequence's own draft KV cache.
    let mut last_logits = if let Some(p) = pending {
        let pos = *draft_kv_len;
        let pool_guard = enter_pool(verify_pool, device).ok().flatten();
        let res = decode_weights(draft_model, device, "draft", p, pos);
        leave_pool(pool_guard);
        let logits = res?;
        *draft_kv_len = pos + 1;
        logits
    } else {
        draft_last_logits
            .clone()
            .ok_or_else(|| anyhow::anyhow!("draft KV not primed"))?
    };
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let probs = softmax_f32(&last_logits);
        let tok = argmax_f32(&last_logits);
        let pos = *draft_kv_len;
        let pool_guard = enter_pool(verify_pool, device).ok().flatten();
        let res = decode_weights(draft_model, device, "draft", tok, pos);
        leave_pool(pool_guard);
        last_logits = res?;
        *draft_kv_len = pos + 1;
        out.push((tok, probs));
    }
    *draft_last_logits = Some(last_logits);
    Ok((out, false))
}

/// Target verify for one session: score `pending` (if any) plus the K draft
/// tokens in one forward pass, using the same exact arithmetic as plain decode.
fn target_verify_session(
    device: &Device,
    verify_pool: &mut Option<GraphPool>,
    target: &mut ModelWeights,
    target_kv_len: &mut usize,
    target_last_logits: &mut Option<Vec<f32>>,
    pending: Option<u32>,
    drafts: &[u32],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let prefix_logits = target_last_logits.clone();
    let mut seq: Vec<u32> = Vec::with_capacity(drafts.len() + usize::from(pending.is_some()));
    if let Some(p) = pending {
        seq.push(p);
    }
    seq.extend_from_slice(drafts);
    let k = drafts.len();
    let rows: Vec<Vec<f32>> = if seq.is_empty() {
        Vec::new()
    } else {
        let real_len = seq.len();
        let kv_before = *target_kv_len;
        let mut kv_len = *target_kv_len;
        let pool_guard = enter_pool(verify_pool, device).ok().flatten();
        let computed = (|| -> anyhow::Result<(Vec<f32>, usize)> {
            let input = Tensor::new(seq.as_slice(), device)?.unsqueeze(0)?;
            let logits = target.forward_verify(&input, kv_len)?;
            kv_len += real_len;
            let vocab = logits.dims().last().copied().unwrap_or(0);
            let flat = logits
                .flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            Ok((flat, vocab))
        })();
        leave_pool(pool_guard);
        let (flat, vocab) = computed?;
        if let Some(idx) = flat.iter().position(|v| !v.is_finite()) {
            let row = if vocab > 0 { idx / vocab } else { 0 };
            let col = if vocab > 0 { idx % vocab } else { 0 };
            tracing::warn!(
                "target verify non-finite logits at row={row} col={col} value={} seq_len={real_len} kv_len_before={kv_before} pending={:?} drafts={:?}",
                flat[idx], pending, drafts
            );
        }
        let mut rows = Vec::with_capacity(real_len);
        if vocab > 0 {
            for chunk in flat.chunks(vocab).take(real_len) {
                if std::env::var_os("VELOX_PARITY_LOG").is_some() {
                    let (i1, v1, i2, v2) = top2(chunk);
                    tracing::info!(
                        target: "parity_log",
                        "verify top1_id={i1} top1={v1:.6} top2_id={i2} top2={v2:.6} gap={:.6e}",
                        v1 - v2
                    );
                }
                rows.push(chunk.to_vec());
            }
        }
        *target_kv_len = kv_len;
        if let Some(last) = rows.last() {
            *target_last_logits = Some(last.clone());
        }
        rows
    };
    let mut dists = Vec::with_capacity(k + 1);
    if pending.is_none() {
        let pl = prefix_logits
            .ok_or_else(|| anyhow::anyhow!("target KV not primed; call fill first"))?;
        dists.push(greedy_one_hot(&pl));
        for row in rows.iter().take(k) {
            dists.push(greedy_one_hot(row));
        }
    } else {
        for row in &rows {
            dists.push(greedy_one_hot(row));
        }
    }
    Ok(dists)
}

/// Decode one token into a forked model and return its FP32 logits. KV stays
/// in device tensors throughout.
fn decode_weights(
    model: &mut ModelWeights,
    device: &Device,
    label: &str,
    token: u32,
    pos: usize,
) -> anyhow::Result<Vec<f32>> {
    let input = Tensor::new(&[token], device)?.unsqueeze(0)?;
    let logits_t = model.forward(&input, pos)?;
    let logits = logits_t
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    if label == "target" && std::env::var_os("VELOX_PARITY_LOG").is_some() {
        let (i1, v1, i2, v2) = top2(&logits);
        tracing::info!(
            target: "parity_log",
            "plain top1_id={i1} top1={v1:.6} top2_id={i2} top2={v2:.6} gap={:.6e}",
            v1 - v2
        );
    }
    Ok(logits)
}

/// Plain greedy decode step for one target token. Uses the sequence graph when
/// it is available and falls back to the eager path on any graph error.
fn plain_step(
    target: &mut ModelWeights,
    device: &Device,
    verify_pool: &mut Option<GraphPool>,
    graph: &mut Option<DraftGraph>,
    graph_disabled: &mut bool,
    tok: u32,
    pos: usize,
) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    {
        if !*graph_disabled && std::env::var_os("VELOX_DISABLE_TARGET_GRAPH").is_none() {
            match plain_step_graph(target, device, graph, tok, pos) {
                Ok(logits) => return Ok(logits),
                Err(err) => {
                    tracing::warn!(
                        "target graph step failed ({err}); falling back to eager target"
                    );
                    *graph_disabled = true;
                    *graph = None;
                }
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (graph, graph_disabled);
    }
    let pool_guard = enter_pool(verify_pool, device).ok().flatten();
    let res = decode_weights(target, device, "target", tok, pos);
    leave_pool(pool_guard);
    res
}

/// Replay the sequence's target graph at `pos`, capturing it first when it is
/// missing or too small. The graph KV buffers become the sequence KV, so the
/// eager prefix is copied in only once per capture.
#[cfg(feature = "cuda")]
fn plain_step_graph(
    target: &mut ModelWeights,
    device: &Device,
    graph: &mut Option<DraftGraph>,
    tok: u32,
    pos: usize,
) -> anyhow::Result<Vec<f32>> {
    let need = pos + 1;
    let recapture = match graph.as_ref() {
        Some(g) => need > g.bucket,
        None => true,
    };
    if recapture {
        let prefix: Vec<(Tensor, Tensor)> = if pos == 0 {
            Vec::new()
        } else {
            let rows: Vec<(Tensor, Tensor)> = match graph.as_ref() {
                Some(g) => g.kv.clone(),
                None => target
                    .kv_cache_layers()
                    .ok_or_else(|| anyhow::anyhow!("target KV cache is empty"))?
                    .to_vec(),
            };
            let mut out = Vec::with_capacity(rows.len());
            for (k, v) in rows.iter() {
                out.push((
                    k.narrow(2, 0, pos)?.contiguous()?,
                    v.narrow(2, 0, pos)?.contiguous()?,
                ));
            }
            out
        };
        let bucket = plain_bucket_for(need);
        let fresh = capture_decode_graph(target, device, bucket)?;
        if pos > 0 {
            write_graph_prefix(&fresh, &prefix, pos, device)?;
        }
        set_pos_slot(&fresh.pos, pos, device)?;
        *graph = Some(fresh);
    }
    let g = graph
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("target graph not captured"))?;
    replay_graph(target, g, device, tok)
}

/// Smallest power-of-two KV bucket (at least 32) that holds `need` positions.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn plain_bucket_for(need: usize) -> usize {
    let mut bucket = 32usize;
    while bucket < need {
        bucket *= 2;
    }
    bucket
}

/// Smallest power-of-two KV bucket (at least 32) that holds `need` positions.
#[cfg(feature = "cuda")]
fn draft_bucket_for(need: usize) -> usize {
    let mut bucket = 32usize;
    while bucket < need {
        bucket *= 2;
    }
    bucket
}

#[cfg(feature = "cuda")]
fn set_pos_slot(pos: &Tensor, value: usize, device: &Device) -> anyhow::Result<()> {
    let zeros = pos.zeros_like()?;
    let v = Tensor::new(&[value as u32], device)?;
    pos.scatter_set(&zeros, &v, 0)?;
    Ok(())
}

/// Capture one decode graph for `bucket` with empty fixed KV buffers.
/// The first replay writes the sequence prefix into those buffers, so the
/// caller must copy its rows in before the first launch.
#[cfg(feature = "cuda")]
fn capture_decode_graph(
    model: &mut ModelWeights,
    device: &Device,
    bucket: usize,
) -> anyhow::Result<DraftGraph> {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    use candle_core::cuda_backend::cudarc::driver::sys::{
        CUgraphInstantiate_flags, CUstreamCaptureMode,
    };
    let started = Instant::now();
    model.init_graph_kv(bucket, device)?;
    let graph_kv = model
        .kv_cache_layers()
        .ok_or_else(|| anyhow::anyhow!("graph KV buffers missing"))?
        .to_vec();
    let hidden = model.hidden_size();
    let emb = Tensor::zeros((1, 1, hidden), DType::F32, device)?;
    let pos = Tensor::new(&[0u32], device)?;
    let (logits_buf, zero_idx) = model.alloc_graph_io(device)?;
    let cuda_dev = device.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    let htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
    // Warm the allocator and kernels outside capture.
    for _ in 0..2 {
        set_pos_slot(&pos, 0, device)?;
        model.set_embedding_slot(0, &emb)?;
        let _ = model.graph_forward(&emb, &pos, bucket)?;
        device.synchronize()?;
    }
    set_pos_slot(&pos, 0, device)?;
    device.synchronize()?;
    // Capture on the default pool; session tensor work uses a private pool.
    let captured_result = (|| -> anyhow::Result<cudarc_driver::CudaGraph> {
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin capture: {e}"))?;
        let captured = model.graph_forward_into(
            &emb,
            &pos,
            bucket,
            &logits_buf,
            &zero_idx,
        );
        let ended = stream.end_capture(CUgraphInstantiate_flags(0));
        let () = captured?;
        let graph = ended
            .map_err(|e| anyhow::anyhow!("end capture: {e}"))?
            .ok_or_else(|| anyhow::anyhow!("capture returned no graph"))?;
        Ok(graph)
    })();
    drop(htod_guard);
    let graph = captured_result?;
    let vram = match gpu_vram_gb() {
        Some((used, total)) => format!(" vram={used:.2}/{total:.2} GB"),
        None => String::new(),
    };
    tracing::info!(
        "decode graph capture bucket={bucket} ms={:.1}{vram}",
        started.elapsed().as_secs_f64() * 1000.0
    );
    Ok(DraftGraph {
        bucket,
        graph,
        logits: logits_buf,
        zero_idx,
        emb,
        pos,
        kv: graph_kv,
    })
}

/// Capture the draft decode graph for the shared draft scratch.
#[cfg(feature = "cuda")]
fn capture_draft_graph(
    slot: &mut SlotState,
    device: &Device,
    bucket: usize,
) -> anyhow::Result<()> {
    slot.draft_graph = None;
    let graph = capture_decode_graph(&mut slot.model, device, bucket)?;
    slot.draft_graph = Some(graph);
    slot.kv_len = 0;
    Ok(())
}

/// Run one draft batch with the shared CUDA graph scratch: load the sequence
/// prefix into the graph KV buffers, feed `pending` (if any), then K greedy
/// draft steps. The caller copies the accepted rows back into the sequence's
/// eager draft KV.
#[cfg(feature = "cuda")]
fn graph_draft_batch(
    scratch: &mut SlotState,
    device: &Device,
    draft_model: &ModelWeights,
    start: usize,
    initial_logits: Option<&Vec<f32>>,
    pending: Option<u32>,
    k: usize,
) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
    let need = start + usize::from(pending.is_some()) + k;
    let bucket = draft_bucket_for(need);
    let recapture = match &scratch.draft_graph {
        Some(g) => need > g.bucket,
        None => true,
    };
    if recapture {
        capture_draft_graph(scratch, device, bucket)?;
    }
    if start > 0 {
        let layers = draft_model
            .kv_cache_layers()
            .ok_or_else(|| anyhow::anyhow!("draft KV cache is empty"))?;
        let g = scratch
            .draft_graph
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft graph missing"))?;
        write_graph_prefix(g, &layers, start, device)?;
    }
    {
        let g = scratch
            .draft_graph
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft graph missing"))?;
        set_pos_slot(&g.pos, start, device)?;
    }
    let mut cur = start;
    let mut last_logits: Option<Vec<f32>> = None;
    if let Some(p) = pending {
        scratch.kv_len = cur;
        let logits = replay_draft_graph(scratch, device, p)?;
        cur += 1;
        last_logits = Some(logits);
    }
    let mut last_logits = match last_logits {
        Some(l) => l,
        None => initial_logits
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("draft KV not primed"))?,
    };
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let probs = softmax_f32(&last_logits);
        let tok = argmax_f32(&last_logits);
        scratch.kv_len = cur;
        last_logits = replay_draft_graph(scratch, device, tok)?;
        cur += 1;
        out.push((tok, probs));
    }
    Ok(out)
}

/// Enter a private memory pool for session allocations, so graph memory nodes
/// (which live in the default pool) can never alias sequence KV tensors.
#[cfg(feature = "cuda")]
fn enter_pool(
    pool: &mut Option<GraphPool>,
    device: &Device,
) -> anyhow::Result<Option<(candle_core::cuda_backend::cudarc::driver::sys::CUdevice, candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool)>> {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    let cuda_dev = device.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    let cu_dev = cudarc_driver::result::device::get(stream.context().ordinal() as i32)
        .map_err(|e| anyhow::anyhow!("get device: {e}"))?;
    let prev = unsafe { cudarc_driver::result::device::get_mem_pool(cu_dev) }
        .map_err(|e| anyhow::anyhow!("get mem pool: {e}"))?;
    if pool.is_none() {
        let mut props: cudarc_driver::sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType =
            cudarc_driver::sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes =
            cudarc_driver::sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        props.location.type_ =
            cudarc_driver::sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = stream.context().ordinal() as i32;
        let created = unsafe { cudarc_driver::result::mem_pool::create(&props as *const _) }
            .map_err(|e| anyhow::anyhow!("create session pool: {e}"))?;
        *pool = Some(created);
    }
    unsafe {
        cudarc_driver::result::device::set_mem_pool(cu_dev, pool.expect("pool"))
    }
    .map_err(|e| anyhow::anyhow!("set session pool: {e}"))?;
    Ok(Some((cu_dev, prev)))
}

#[cfg(not(feature = "cuda"))]
fn enter_pool(_pool: &mut Option<()>, _device: &Device) -> anyhow::Result<Option<()>> {
    Ok(None)
}

#[cfg(feature = "cuda")]
fn leave_pool(guard: Option<(candle_core::cuda_backend::cudarc::driver::sys::CUdevice, candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool)>) {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    if let Some((cu_dev, prev)) = guard {
        let _ = unsafe { cudarc_driver::result::device::set_mem_pool(cu_dev, prev) };
    }
}

#[cfg(not(feature = "cuda"))]
fn leave_pool(_guard: Option<()>) {}

#[cfg(feature = "cuda")]
fn replay_graph(
    model: &ModelWeights,
    g: &DraftGraph,
    device: &Device,
    token: u32,
) -> anyhow::Result<Vec<f32>> {
    let started = Instant::now();
    model.set_embedding_slot(token, &g.emb)?;
    g.graph
        .launch()
        .map_err(|e| anyhow::anyhow!("graph launch: {e}"))?;
    device.synchronize()?;
    let logits = g
        .logits
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    if logits.iter().any(|v| !v.is_finite()) {
        tracing::warn!(
            "draft graph non-finite logits bucket={} token={}",
            g.bucket,
            token
        );
    }
    if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
        tracing::info!(
            "graph_step_us={} bucket={}",
            started.elapsed().as_micros(),
            g.bucket
        );
    }
    Ok(logits)
}

/// Replay the draft scratch graph for one token.
#[cfg(feature = "cuda")]
fn replay_draft_graph(
    slot: &mut SlotState,
    device: &Device,
    token: u32,
) -> anyhow::Result<Vec<f32>> {
    let g = slot
        .draft_graph
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("draft graph not captured"))?;
    replay_graph(&slot.model, g, device, token)
}

/// Copy the eager prefix rows into the graph's fixed KV buffers in place. Rows
/// past `kv_len` stay untouched: the graph masks them out until overwritten.
#[cfg(feature = "cuda")]
fn write_graph_prefix(
    g: &DraftGraph,
    prefix: &[(Tensor, Tensor)],
    kv_len: usize,
    device: &Device,
) -> anyhow::Result<()> {
    if kv_len == 0 {
        return Ok(());
    }
    let idx: Vec<u32> = (0..kv_len as u32).collect();
    let idx = Tensor::new(idx.as_slice(), device)?;
    for ((k_buf, v_buf), (pk, pv)) in g.kv.iter().zip(prefix.iter()) {
        let dims = pk.dims().to_vec();
        let shape = (1, dims[1], kv_len, dims[3]);
        let idx_b = idx
            .reshape((1, 1, kv_len, 1))?
            .broadcast_as(shape)?
            .contiguous()?;
        k_buf.scatter_set(&idx_b, &pk.contiguous()?, 2)?;
        v_buf.scatter_set(&idx_b, &pv.contiguous()?, 2)?;
    }
    Ok(())
}

/// One-hot greedy distribution over the full vocab.
fn greedy_one_hot(logits: &[f32]) -> Vec<f32> {
    let best = argmax_f32(logits) as usize;
    let mut v = vec![0.0f32; logits.len()];
    if best < v.len() {
        v[best] = 1.0;
    }
    v
}

/// When VELOX_DUMP_IDS is set, log every emitted token id (for parity checks).
#[allow(dead_code)]
fn log_token_id(id: u32) {
    if std::env::var_os("VELOX_DUMP_IDS").is_some() {
        tracing::info!(target: "velox_dump", "token_id {id}");
    }
}

/// Top two logits by value with their token ids.
fn top2(values: &[f32]) -> (u32, f32, u32, f32) {
    let (mut i1, mut v1, mut i2, mut v2) = (0u32, f32::NEG_INFINITY, 0u32, f32::NEG_INFINITY);
    for (i, &v) in values.iter().enumerate() {
        if v > v1 {
            i2 = i1;
            v2 = v1;
            i1 = i as u32;
            v1 = v;
        } else if v > v2 {
            i2 = i as u32;
            v2 = v;
        }
    }
    (i1, v1, i2, v2)
}

/// Index of the largest value (first on ties).
fn argmax_f32(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0 as u32
}

/// Numerically stable FP32 softmax over the full vocab.
fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for p in out.iter_mut() {
            *p /= sum;
        }
    }
    out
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

#[cfg(test)]
mod plain_graph_tests {
    use super::plain_bucket_for;

    #[test]
    fn plain_graph_bucket_covers_need() {
        let cases: [(usize, usize); 7] = [
            (1, 32),
            (31, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (100, 128),
            (2048, 2048),
        ];
        for (need, want) in cases {
            assert_eq!(plain_bucket_for(need), want, "need {need}");
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod plain_graph_cuda_tests {
    use super::*;

    /// Greedy ids from the graph path must match the eager path. Set
    /// VELOX_TEST_MODEL to a Qwen2 GGUF path to run it on a GPU machine.
    #[test]
    fn plain_graph_matches_eager_ids() {
        let Ok(path) = std::env::var("VELOX_TEST_MODEL") else {
            println!("VELOX_TEST_MODEL is not set; skipping plain graph parity");
            return;
        };
        let device = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(err) => {
                println!("no CUDA device ({err}); skipping plain graph parity");
                return;
            }
        };
        let mut model = load_weights(&device, &PathBuf::from(path), "parity").expect("load model");
        let prompt: [u32; 4] = [1, 9906, 11, 323];
        let input = Tensor::new(prompt.as_slice(), &device)
            .expect("input")
            .unsqueeze(0)
            .expect("unsqueeze");
        let mut logits = model
            .forward(&input, 0)
            .expect("prefill")
            .squeeze(0)
            .expect("squeeze")
            .to_dtype(DType::F32)
            .expect("f32")
            .to_vec1::<f32>()
            .expect("vec");
        let mut eager_ids = Vec::new();
        let mut pos = prompt.len();
        for _ in 0..8 {
            let tok = argmax_f32(&logits);
            eager_ids.push(tok);
            let step = Tensor::new(&[tok], &device)
                .expect("token")
                .unsqueeze(0)
                .expect("unsqueeze");
            logits = model
                .forward(&step, pos)
                .expect("eager step")
                .squeeze(0)
                .expect("squeeze")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec1::<f32>()
                .expect("vec");
            pos += 1;
        }
        let prefix: Vec<(Tensor, Tensor)> = model
            .kv_cache_layers()
            .expect("prefill KV")
            .iter()
            .map(|(k, v)| {
                (
                    k.narrow(2, 0, prompt.len())
                        .expect("narrow")
                        .contiguous()
                        .expect("contiguous"),
                    v.narrow(2, 0, prompt.len())
                        .expect("narrow")
                        .contiguous()
                        .expect("contiguous"),
                )
            })
            .collect();
        let bucket = plain_bucket_for(prompt.len() + 9);
        let graph = capture_decode_graph(&mut model, &device, bucket).expect("capture");
        write_graph_prefix(&graph, &prefix, prompt.len(), &device).expect("prefix");
        set_pos_slot(&graph.pos, prompt.len(), &device).expect("pos");
        let mut tok = eager_ids[0];
        let mut graph_ids = Vec::new();
        for _ in 0..8 {
            let out = replay_graph(&model, &graph, &device, tok).expect("replay");
            let next = argmax_f32(&out);
            graph_ids.push(next);
            tok = next;
        }
        assert_eq!(
            &graph_ids[..7],
            &eager_ids[1..8],
            "graph ids {graph_ids:?} eager ids {eager_ids:?}"
        );
    }

    /// Greedy ids from the graph path must match the eager path across the
    /// 32 to 64 bucket recapture, and the graph must grow past bucket 32.
    #[test]
    fn plain_graph_matches_eager_past_bucket_32() {
        let Ok(path) = std::env::var("VELOX_TEST_MODEL") else {
            println!("VELOX_TEST_MODEL is not set; skipping plain graph parity");
            return;
        };
        let device = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(err) => {
                println!("no CUDA device ({err}); skipping plain graph parity");
                return;
            }
        };
        let mut model = load_weights(&device, &PathBuf::from(path), "parity").expect("load model");
        let prompt: Vec<u32> = vec![
            151644, 872, 198, 3838, 374, 220, 16, 20, 3266, 315, 220, 17, 15, 15, 30, 151645, 198,
            151644, 77091, 198,
        ];
        let input = Tensor::new(prompt.as_slice(), &device)
            .expect("input")
            .unsqueeze(0)
            .expect("unsqueeze");
        let mut logits = model
            .forward(&input, 0)
            .expect("prefill")
            .squeeze(0)
            .expect("squeeze")
            .to_dtype(DType::F32)
            .expect("f32")
            .to_vec1::<f32>()
            .expect("vec");
        let steps = 32usize;
        let mut eager_ids = Vec::new();
        let mut pos = prompt.len();
        for _ in 0..steps {
            let tok = argmax_f32(&logits);
            eager_ids.push(tok);
            let step = Tensor::new(&[tok], &device)
                .expect("token")
                .unsqueeze(0)
                .expect("unsqueeze");
            logits = model
                .forward(&step, pos)
                .expect("eager step")
                .squeeze(0)
                .expect("squeeze")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec1::<f32>()
                .expect("vec");
            pos += 1;
        }
        let mut graph = None;
        let mut graph_ids = Vec::new();
        for (i, tok) in eager_ids.iter().enumerate() {
            let out = plain_step_graph(&mut model, &device, &mut graph, *tok, prompt.len() + i)
                .expect("graph step");
            graph_ids.push(argmax_f32(&out));
        }
        assert_eq!(
            graph.as_ref().expect("graph captured").bucket,
            64,
            "test must cross the 32 to 64 bucket boundary"
        );
        assert_eq!(
            &graph_ids[..steps - 1],
            &eager_ids[1..steps],
            "graph ids {graph_ids:?} eager ids {eager_ids:?}"
        );
    }
}
