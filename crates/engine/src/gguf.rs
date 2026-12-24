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
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use velox_common::{ChatCompletionRequest, TokenChunk};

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

/// Which model in the shared engine a call targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSlot {
    /// The large target model.
    Target,
    /// The small draft model used by speculative decoding.
    Draft,
}

/// A job sent to the single CUDA worker thread.
type WorkerJob = Box<dyn FnOnce(&mut WorkerState) -> anyhow::Result<()> + Send>;

/// State owned by the CUDA worker thread. Only this thread touches the device,
/// the loaded weights and the KV tensors, so the CUDA context stays valid.
/// Target and draft each have their own `ModelWeights`; candle's KV cache lives
/// inside `ModelWeights`, so each model keeps its own KV state.
/// Per-model incremental state on the worker thread.
struct SlotState {
    model: ModelWeights,
    /// Number of token positions currently held in the model KV cache.
    kv_len: usize,
    /// FP32 logits for the next token after `kv_len`, when available.
    last_logits: Option<Vec<f32>>,
    /// CUDA graph for the draft decode step (one capture per KV bucket).
    draft_graph: Option<DraftGraph>,
    /// Set when a capture or replay failed; the request stays on eager draft.
    draft_graph_disabled: bool,
    /// True after a fresh prefill changed the draft KV; the next graph step
    /// must copy the eager prefix into the graph's fixed KV buffers.
    draft_graph_stale: bool,
    /// Private CUDA memory pool for target allocations (fill, verify,
    /// truncate), isolated from the default pool where the draft graph's
    /// memory nodes live.
    verify_pool: Option<GraphPool>,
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
struct DraftGraph {}

struct WorkerState {
    device: Device,
    target: Option<SlotState>,
    target_path: PathBuf,
    draft: Option<SlotState>,
    draft_path: Option<PathBuf>,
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
    worker_tx: std::sync::mpsc::Sender<WorkerJob>,
    tokenizer: Mutex<Option<Tokenizer>>,
    eos_ids: Mutex<Vec<u32>>,
    /// Serializes full generations: candle's KV cache lives inside ModelWeights.
    gen_lock: Arc<tokio::sync::Mutex<()>>,
    model_name: String,
    dims: KvDims,
    /// Fixed KV block pool + radix-tree prefix cache.
    cache: Mutex<PrefixCache>,
    /// Eager load error captured at startup (for example CUDA OOM).
    startup_error: Mutex<Option<String>>,
    /// True when a draft model path is configured for speculative decoding.
    draft_configured: bool,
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
                    draft_graph_stale: false,
                    verify_pool: None,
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
                        draft_graph_stale: false,
                        verify_pool: None,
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

struct Session {
    last_logits: Vec<f32>,
    pos: usize,
}

/// Mutable state for the speculative decode path of one request.
struct SpecState {
    cfg: SpecConfig,
    rng: Rng,
    pending: Option<u32>,
    kv_len: usize,
    queue: VecDeque<u32>,
    rounds: u64,
    drafted_total: u64,
    accepted_total: u64,
    target_passes: u64,
}

/// Per-request handle that shares weights with other requests and owns one
/// generation session (KV cache position + last logits).
pub struct GgufEngine {
    inner: Arc<GgufInner>,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    session: Option<Session>,
    max_tokens: usize,
    generated: usize,
    spec: Option<SpecState>,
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
        let block_bytes = block_bytes_for(dims.layers, dims.kv_heads, dims.head_dim, BLOCK_TOKENS);
        let total_blocks = (MAX_POOL_BYTES / block_bytes.max(1)).max(1);
        let (worker_tx, worker_rx) = std::sync::mpsc::channel::<WorkerJob>();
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
                };
                while let Ok(job) = worker_rx.recv() {
                    let thread = std::thread::current().name().unwrap_or("unknown").to_string();
                    if let Err(err) = job(&mut state) {
                        tracing::warn!(thread = %thread, "worker job failed: {err}");
                    }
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
            tokenizer: Mutex::new(None),
            eos_ids: Mutex::new(Vec::new()),
            gen_lock: Arc::new(tokio::sync::Mutex::new(())),
            model_name,
            dims,
            cache: Mutex::new(PrefixCache::new(total_blocks, block_bytes)),
            startup_error: Mutex::new(None),
            draft_configured,
        });
        // Eager load so a VRAM shortfall is logged at startup, not mid-request.
        let loaded = inner.load_models();
        match &loaded {
            Ok(()) => {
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
        let spec = if inner.has_draft() {
            let mut cfg = SpecConfig::default();
            // Adaptive clamp is [2, 3]; with at most 3 drafts plus the pending
            // token the verify batch has at most 4 rows. Four rows stay in the
            // same MMVQ kernel as plain single-token decode (one weight pass).
            cfg.max_k = 3;
            cfg.k = draft_k.clamp(cfg.min_k, cfg.max_k);
            let rng = Rng::new(cfg.seed);
            Some(SpecState {
                cfg,
                rng,
                pending: None,
                kv_len: 0,
                queue: VecDeque::new(),
                rounds: 0,
                drafted_total: 0,
                accepted_total: 0,
                target_passes: 0,
            })
        } else {
            None
        };
        Self {
            inner: inner.clone(),
            guard: None,
            session: None,
            max_tokens: 64,
            generated: 0,
            spec,
        }
    }

    /// Return FP32 probability vectors (full-vocab softmax) for the next
    /// `extra_steps` positions after `tokens`, for either model slot.
    ///
    /// One prefill over `tokens` gives the first distribution. Each further
    /// position decodes the argmax token of the previous distribution. The
    /// chosen model's KV cache is cleared first; each slot keeps its own KV
    /// state inside its own `ModelWeights`.
    pub async fn probs_for(
        &mut self,
        which: ModelSlot,
        tokens: &[u32],
        extra_steps: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            anyhow::bail!("probs_for needs a non-empty token prefix");
        }
        let _local_guard = if self.guard.is_none() {
            Some(self.inner.gen_lock.clone().lock_owned().await)
        } else {
            None
        };
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || inner.ensure_loaded()).await??;

        let tokens = tokens.to_vec();
        self.inner
            .run_job_async(move |state| {
                let device = state.device.clone();
                let slot = match which {
                    ModelSlot::Target => state.target.as_mut(),
                    ModelSlot::Draft => state.draft.as_mut(),
                }
                .ok_or_else(|| anyhow::anyhow!("{which:?} model not loaded"))?;
                if which == ModelSlot::Draft {
                    slot.draft_graph = None;
                    slot.draft_graph_disabled = false;
                    slot.draft_graph_stale = false;
                }
                slot.model.clear_kv_cache();
                let input = Tensor::new(tokens.as_slice(), &device)?.unsqueeze(0)?;;
                let mut logits = slot
                    .model
                    .forward(&input, 0)?
                    .squeeze(0)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                let mut probs = Vec::with_capacity(extra_steps);
                let mut pos = tokens.len();
                for step in 0..extra_steps {
                    if step > 0 {
                        let next_tok = argmax_f32(&logits);
                        let input = Tensor::new(&[next_tok], &device)?.unsqueeze(0)?;
                        logits = slot
                            .model
                            .forward(&input, pos)?
                            .squeeze(0)?
                            .to_dtype(DType::F32)?
                            .to_vec1::<f32>()?;
                        pos += 1;
                    }
                    probs.push(softmax_f32(&logits));
                }
                slot.kv_len = pos;
                slot.last_logits = Some(logits);
                Ok(probs)
            })
            .await
    }

    async fn ensure_loaded_async(&self) -> anyhow::Result<()> {
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || inner.ensure_loaded()).await?
    }

    /// Prefill a fresh prefix into `which`'s KV cache. Clears that KV first.
    pub async fn fill(&mut self, which: ModelSlot, tokens: &[u32]) -> anyhow::Result<()> {
        if tokens.is_empty() {
            anyhow::bail!("fill needs a non-empty token prefix");
        }
        let _local_guard = if self.guard.is_none() {
            Some(self.inner.gen_lock.clone().lock_owned().await)
        } else {
            None
        };
        self.ensure_loaded_async().await?;
        let tokens = tokens.to_vec();
        self.inner
            .run_job_async(move |state| job_fill(state, which, &tokens))
            .await
    }

    /// Decode `n` positions on top of the current KV state of `which`.
    /// Returns one FP32 full-vocab probability vector per position.
    pub async fn probs_next(
        &mut self,
        which: ModelSlot,
        n: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let _local_guard = if self.guard.is_none() {
            Some(self.inner.gen_lock.clone().lock_owned().await)
        } else {
            None
        };
        self.ensure_loaded_async().await?;
        self.inner
            .run_job_async(move |state| job_probs_next(state, which, n))
            .await
    }

    /// Truncate `which`'s KV cache to `len` positions.
    pub async fn truncate_kv(&mut self, which: ModelSlot, len: usize) -> anyhow::Result<()> {
        self.inner
            .run_job_async(move |state| job_truncate(state, which, len))
            .await
    }

    /// Speculative decode path: each step emits one queued token; when the
    /// queue is empty it runs one speculative round (K draft steps + one
    /// target verify pass) on the worker thread.
    async fn speculative_step(
        &mut self,
        req: &ChatCompletionRequest,
        state: &mut EngineState,
    ) -> anyhow::Result<Option<TokenChunk>> {
        if self.guard.is_none() {
            self.guard = Some(self.inner.gen_lock.clone().lock_owned().await);
            self.ensure_loaded_async().await?;
            self.max_tokens = req.max_tokens.unwrap_or(64);
            self.generated = 0;
            let ids = self.inner.encode_chat(req)?;
            if ids.is_empty() {
                anyhow::bail!("empty prompt");
            }
            self.fill(ModelSlot::Target, &ids).await?;
            self.fill(ModelSlot::Draft, &ids).await?;
            if let Some(spec) = self.spec.as_mut() {
                spec.kv_len = ids.len();
                spec.pending = None;
                spec.queue.clear();
                spec.rounds = 0;
                spec.drafted_total = 0;
                spec.accepted_total = 0;
                spec.target_passes = 0;
            }
        }

        let need_round = self
            .spec
            .as_ref()
            .map(|s| s.queue.is_empty())
            .unwrap_or(false);
        if need_round {
            let spec = self.spec.as_mut().expect("spec state");
            let cfg = spec.cfg.clone();
            let rng = spec.rng.clone();
            let pending = spec.pending;
            let kv_len = spec.kv_len;
            let inner = self.inner.clone();
            let (outcome, cfg, rng) = tokio::task::spawn_blocking(move || {
                let mut cfg = cfg;
                let mut rng = rng;
                let outcome = speculative_round(&inner, &mut cfg, &mut rng, pending, kv_len)?;
                Ok::<_, anyhow::Error>((outcome, cfg, rng))
            })
            .await??;
            let spec = self.spec.as_mut().expect("spec state");
            spec.cfg = cfg;
            spec.rng = rng;
            spec.kv_len = outcome.new_kv_len;
            spec.pending = outcome.new_pending;
            spec.rounds += 1;
            spec.target_passes += 1;
            spec.drafted_total += outcome.k_before as u64;
            spec.accepted_total +=
                (outcome.accept_rate * outcome.k_before as f32).round() as u64;
            spec.queue.extend(outcome.tokens);
        }

        let next_id = self
            .spec
            .as_mut()
            .expect("spec state")
            .queue
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("speculative queue is empty"))?;
        log_token_id(next_id);
        let eos_ids = self
            .inner
            .eos_ids
            .lock()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone();
        let text = self.inner.decode(&[next_id])?;
        let hit_eos = eos_ids.contains(&next_id);
        self.generated += 1;
        let finished = hit_eos || self.generated >= self.max_tokens;
        if finished {
            state.finished = true;
            self.guard = None;
            if let Some(spec) = self.spec.as_mut() {
                spec.queue.clear();
            }
            return Ok(Some(TokenChunk {
                token: if hit_eos { String::new() } else { text },
                index: state.step_index,
                logprob: None,
                is_finished: true,
            }));
        }
        let idx = state.step_index;
        state.step_index += 1;
        Ok(Some(TokenChunk {
            token: text,
            index: idx,
            logprob: None,
            is_finished: false,
        }))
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

        if self.spec.is_some() {
            return self.speculative_step(req, state).await;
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

            // Reserve KV blocks for this request; fails cleanly when full.
            let mut plan = {
                let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                cache.begin_request(&ids, BLOCK_TOKENS)?
            };
            let matched = plan.matched_blocks;
            let prefix_tokens = matched * BLOCK_TOKENS;
            let full_prompt_blocks = ids.len() / BLOCK_TOKENS;

            // Copy the cached prefix blocks on the CPU side; the worker turns
            // them back into device tensors on the CUDA thread.
            let reused_bytes = if matched > 0 {
                let cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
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

            let job_ids = ids.clone();
            let (logits, new_blocks) = self
                .inner
                .run_job_async(move |state| {
                    let device = state.device.clone();
                    let slot = state
                        .target
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("target model not loaded"))?;
                    let model = &mut slot.model;
                    let logits = if matched > 0 {
                        // Prefix hit: restore the cached KV blocks and prefill
                        // only the new suffix tokens.
                        let layers_kv = kv_layers_from_blocks(&reused_bytes, dims, &device)?;
                        model.set_kv_cache_layers(layers_kv)?;
                        let suffix = &job_ids[prefix_tokens..];
                        let input = Tensor::new(suffix, &device)?.unsqueeze(0)?;
                        model.forward(&input, prefix_tokens)?
                    } else {
                        model.clear_kv_cache();
                        let input = Tensor::new(job_ids.as_slice(), &device)?.unsqueeze(0)?;
                        model.forward(&input, 0)?
                    };
                    // Snapshot newly computed full prompt blocks (device to CPU).
                    let mut new_blocks = Vec::new();
                    if full_prompt_blocks > matched {
                        if let Some(layers_kv) = model.kv_cache_layers() {
                            for seq_block in matched..full_prompt_blocks {
                                let bytes = block_bytes_from_kv(&layers_kv, dims, seq_block)?;
                                new_blocks.push((seq_block, bytes));
                            }
                        }
                    }
                    let logits = logits.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                    slot.kv_len = job_ids.len();
                    slot.last_logits = Some(logits.clone());
                    Ok((logits, new_blocks))
                })
                .await?;

            if !new_blocks.is_empty() {
                let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                for (seq_block, bytes) in &new_blocks {
                    cache.store_block(&mut plan, *seq_block, bytes)?;
                }
            }
            {
                let mut cache = self.inner.cache.lock().map_err(|e| anyhow::anyhow!("{e}"))?;
                cache.finish_request(plan, &ids, BLOCK_TOKENS);
            }

            self.session = Some(Session {
                last_logits: logits,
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
            sess.last_logits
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
        log_token_id(next_id as u32);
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

        // Feed the sampled token back to get the next logits on the worker.
        let pos = self.session.as_ref().expect("session present").pos;
        let roundtrip_started = Instant::now();
        let next_logits = self
            .inner
            .run_job_async(move |state| {
                let device = state.device.clone();
                let slot = state
                    .target
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("target model not loaded"))?;
                decode_one(slot, &device, "target", next_id as u32)?;
                let logits = slot
                    .last_logits
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("missing logits after decode"))?;
                slot.kv_len = pos + 1;
                Ok(logits)
            })
            .await?;
        if std::env::var_os("VELOX_IO_PROFILE").is_some() {
            tracing::info!(
                "io_roundtrip target decode us={}",
                roundtrip_started.elapsed().as_micros()
            );
        }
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
        if let Some(spec) = &self.spec {
            let accept_rate = if spec.drafted_total > 0 {
                spec.accepted_total as f32 / spec.drafted_total as f32
            } else {
                0.0
            };
            telemetry.draft_accept_rate = Some(accept_rate);
            telemetry.draft_k = Some(spec.cfg.k);
            telemetry.target_passes = Some(spec.target_passes);
            // Tokens emitted per target verify pass: the speculative speedup
            // factor relative to one token per target pass.
            telemetry.speculative_speedup = Some(if spec.target_passes > 0 {
                self.generated as f32 / spec.target_passes as f32
            } else {
                1.0
            });
        }
        telemetry
    }
}

/// Prefill a fresh prefix into one slot's KV cache.
fn job_fill(state: &mut WorkerState, which: ModelSlot, tokens: &[u32]) -> anyhow::Result<()> {
    let device = state.device.clone();
    let slot = match which {
        ModelSlot::Target => state.target.as_mut(),
        ModelSlot::Draft => state.draft.as_mut(),
    }
    .ok_or_else(|| anyhow::anyhow!("{which:?} model not loaded"))?;
    if which == ModelSlot::Draft {
        // Fresh request: keep any captured graph for reuse if its bucket fits,
        // clear the one-request fallback flag, and mark the graph KV stale so
        // the next step copies this request's prefix into it.
        slot.draft_graph_disabled = false;
        slot.draft_graph_stale = true;
    }
    let pool_guard = if which == ModelSlot::Target {
        enter_pool(slot, &device).ok().flatten()
    } else {
        None
    };
    let computed = (|| -> anyhow::Result<Vec<f32>> {
        slot.model.clear_kv_cache();
        let input = Tensor::new(tokens, &device)?.unsqueeze(0)?;
        Ok(slot
            .model
            .forward(&input, 0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?)
    })();
    leave_pool(pool_guard);
    let logits = computed?;
    slot.kv_len = tokens.len();
    if which == ModelSlot::Target && std::env::var_os("VELOX_PARITY_LOG").is_some() {
        let (i1, v1, i2, v2) = top2(&logits);
        tracing::info!(
            target: "parity_log",
            "fill top1_id={i1} top1={v1:.6} top2_id={i2} top2={v2:.6} gap={:.6e}",
            v1 - v2
        );
    }
    slot.last_logits = Some(logits);
    Ok(())
}

/// Decode `n` positions on top of one slot's KV state (greedy argmax feed).
fn job_probs_next(
    state: &mut WorkerState,
    which: ModelSlot,
    n: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let device = state.device.clone();
    let slot = match which {
        ModelSlot::Target => state.target.as_mut(),
        ModelSlot::Draft => state.draft.as_mut(),
    }
    .ok_or_else(|| anyhow::anyhow!("{which:?} model not loaded"))?;
    if which == ModelSlot::Draft && slot.draft_graph.is_some() {
        // Leave graph mode: restore the KV prefix into eager tensors.
        let prefix = draft_prefix(slot, slot.kv_len)?;
        slot.draft_graph = None;
        restore_draft_eager(slot, prefix)?;
    }
    let mut logits = slot
        .last_logits
        .clone()
        .ok_or_else(|| anyhow::anyhow!("probs_next: no KV state, call fill first"))?;
    let mut probs = Vec::with_capacity(n);
    for step in 0..n {
        probs.push(softmax_f32(&logits));
        if step + 1 < n {
            let tok = argmax_f32(&logits);
            let input = Tensor::new(&[tok], &device)?.unsqueeze(0)?;
            logits = slot
                .model
                .forward(&input, slot.kv_len)?
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            slot.kv_len += 1;
        }
    }
    slot.last_logits = Some(logits);
    Ok(probs)
}

/// Truncate one slot's KV cache to `len` positions.
fn job_truncate(state: &mut WorkerState, which: ModelSlot, len: usize) -> anyhow::Result<()> {
    let device = state.device.clone();
    let slot = match which {
        ModelSlot::Target => state.target.as_mut(),
        ModelSlot::Draft => state.draft.as_mut(),
    }
    .ok_or_else(|| anyhow::anyhow!("{which:?} model not loaded"))?;
    if len > slot.kv_len {
        anyhow::bail!("truncate_kv: len {len} > current KV length {}", slot.kv_len);
    }
    #[cfg(feature = "cuda")]
    if which == ModelSlot::Draft {
        if let Some(g) = slot.draft_graph.as_ref() {
            // Graph KV buffers keep their size; only the device position slot
            // moves back. Rows past the position are masked and overwritten.
            set_pos_slot(&g.pos, len, &device)?;
            slot.kv_len = len;
            slot.last_logits = None;
            return Ok(());
        }
    }
    let pool_guard = if which == ModelSlot::Target {
        enter_pool(slot, &device).ok().flatten()
    } else {
        None
    };
    let res = slot.model.truncate_kv(len);
    leave_pool(pool_guard);
    res?;
    slot.kv_len = len;
    slot.last_logits = None;
    Ok(())
}

/// Decode one token into `slot` and return its FP32 logits. When
/// `VELOX_IO_PROFILE` is set, sync after each phase and log the H2D copy,
/// kernel, and D2H copy times. KV stays in device tensors throughout.
fn decode_one(
    slot: &mut SlotState,
    device: &Device,
    label: &str,
    token: u32,
) -> anyhow::Result<Vec<f32>> {
    let profile = std::env::var_os("VELOX_IO_PROFILE").is_some();
    let pos = slot.kv_len;
    let input;
    let logits_t;
    let mut h2d_us = 0u128;
    let mut kernel_us = 0u128;
    if profile {
        device.synchronize()?;
        let t = Instant::now();
        input = Tensor::new(&[token], device)?.unsqueeze(0)?;
        device.synchronize()?;
        h2d_us = t.elapsed().as_micros();
        let t = Instant::now();
        logits_t = slot.model.forward(&input, pos)?;
        device.synchronize()?;
        kernel_us = t.elapsed().as_micros();
    } else {
        input = Tensor::new(&[token], device)?.unsqueeze(0)?;
        logits_t = slot.model.forward(&input, pos)?;
    }
    let t = Instant::now();
    let logits = logits_t
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let d2h_us = t.elapsed().as_micros();
    if label == "target" && std::env::var_os("VELOX_PARITY_LOG").is_some() {
        let (i1, v1, i2, v2) = top2(&logits);
        tracing::info!(
            target: "parity_log",
            "plain top1_id={i1} top1={v1:.6} top2_id={i2} top2={v2:.6} gap={:.6e}",
            v1 - v2
        );
    }
    if profile {
        tracing::info!(
            "io_profile {label} pos={pos} h2d_us={h2d_us} kernel_us={kernel_us} d2h_us={d2h_us}"
        );
    }
    slot.kv_len += 1;
    slot.last_logits = Some(logits.clone());
    Ok(logits)
}

/// Feed one token into one slot's KV cache and update its last logits.
fn job_feed(state: &mut WorkerState, which: ModelSlot, token: u32) -> anyhow::Result<()> {
    let device = state.device.clone();
    let slot = match which {
        ModelSlot::Target => state.target.as_mut(),
        ModelSlot::Draft => state.draft.as_mut(),
    }
    .ok_or_else(|| anyhow::anyhow!("{which:?} model not loaded"))?;
    if which == ModelSlot::Draft {
        draft_decode_token(slot, &device, token)?;
        return Ok(());
    }
    decode_one(slot, &device, "target", token)?;
    Ok(())
}

/// Draft step: softmax the current draft logits, pick the greedy token, feed
/// it into the draft KV cache and return `(token, probs)`.
fn job_draft_step(state: &mut WorkerState) -> anyhow::Result<(u32, Vec<f32>)> {
    let device = state.device.clone();
    let slot = state
        .draft
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("draft model not loaded"))?;
    let logits = slot
        .last_logits
        .clone()
        .ok_or_else(|| anyhow::anyhow!("draft KV not primed"))?;
    let probs = softmax_f32(&logits);
    let tok = argmax_f32(&logits);
    draft_decode_token(slot, &device, tok)?;
    Ok((tok, probs))
}

/// Narrow the draft KV cache to its first `len` rows (a standalone prefix).
fn draft_prefix(
    slot: &SlotState,
    len: usize,
) -> anyhow::Result<Option<Vec<(Tensor, Tensor)>>> {
    if len == 0 {
        return Ok(None);
    }
    let kv = slot
        .model
        .kv_cache_layers()
        .ok_or_else(|| anyhow::anyhow!("draft KV cache is empty"))?;
    let mut out = Vec::with_capacity(kv.len());
    for (k, v) in kv {
        out.push((
            k.narrow(2, 0, len)?.contiguous()?,
            v.narrow(2, 0, len)?.contiguous()?,
        ));
    }
    Ok(Some(out))
}

/// Put the draft model back into eager KV mode with `prefix` rows.
fn restore_draft_eager(
    slot: &mut SlotState,
    prefix: Option<Vec<(Tensor, Tensor)>>,
) -> anyhow::Result<()> {
    match prefix {
        Some(layers) => slot.model.set_kv_cache_layers(layers)?,
        None => slot.model.clear_kv_cache(),
    }
    Ok(())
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

/// Capture one draft decode graph for `bucket`, copying the current KV prefix
/// into the fixed bucket buffers. Replaces any previous capture.
#[cfg(feature = "cuda")]
fn capture_draft_graph(
    slot: &mut SlotState,
    device: &Device,
    bucket: usize,
    warm_token: u32,
) -> anyhow::Result<()> {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    use candle_core::cuda_backend::cudarc::driver::sys::{
        CUgraphInstantiate_flags, CUstreamCaptureMode,
    };
    let started = Instant::now();
    let kv_len = slot.kv_len;
    let prefix = draft_prefix(slot, kv_len)?;
    // Drop the old capture before creating the new one.
    slot.draft_graph = None;
    let result = (|| -> anyhow::Result<DraftGraph> {
        slot.model.init_graph_kv(bucket, device)?;
        if let Some(prefix) = &prefix {
            let zeros_layers = slot
                .model
                .kv_cache_layers()
                .ok_or_else(|| anyhow::anyhow!("graph KV buffers missing"))?;
            let pad = bucket - kv_len;
            let mut merged = Vec::with_capacity(zeros_layers.len());
            for ((old_k, old_v), (zero_k, _zero_v)) in prefix.iter().zip(zeros_layers) {
                let d = zero_k.dims();
                let zk = Tensor::zeros((d[0], d[1], pad, d[3]), DType::F32, device)?;
                let zv = Tensor::zeros((d[0], d[1], pad, d[3]), DType::F32, device)?;
                merged.push((
                    Tensor::cat(&[old_k, &zk], 2)?,
                    Tensor::cat(&[old_v, &zv], 2)?,
                ));
            }
            slot.model.set_kv_cache_layers(merged)?;
        }
        let graph_kv = slot
            .model
            .kv_cache_layers()
            .ok_or_else(|| anyhow::anyhow!("graph KV buffers missing"))?
            .to_vec();
        let hidden = slot.model.hidden_size();
        let emb = Tensor::zeros((1, 1, hidden), DType::F32, device)?;
        let pos = Tensor::new(&[kv_len as u32], device)?;
        let (logits_buf, zero_idx) = slot.model.alloc_graph_io(device)?;
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        // Warm the allocator and kernels outside capture.
        for _ in 0..2 {
            set_pos_slot(&pos, kv_len, device)?;
            slot.model.set_embedding_slot(warm_token, &emb)?;
            let _ = slot.model.graph_forward(&emb, &pos, bucket)?;
            device.synchronize()?;
        }
        set_pos_slot(&pos, kv_len, device)?;
        device.synchronize()?;
        // Capture on the default pool; target allocations use a private pool.
        let captured_result = (|| -> anyhow::Result<cudarc_driver::CudaGraph> {
            stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(|e| anyhow::anyhow!("begin capture: {e}"))?;
            let captured = slot.model.graph_forward_into(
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
        let graph = captured_result?;
        Ok(DraftGraph {
            bucket,
            graph,
            logits: logits_buf,
            zero_idx,
            emb,
            pos,
            kv: graph_kv,
        })
    })();
    match result {
        Ok(graph) => {
            slot.draft_graph = Some(graph);
            slot.draft_graph_stale = false;
            let vram = match gpu_vram_gb() {
                Some((used, total)) => format!(" vram={used:.2}/{total:.2} GB"),
                None => String::new(),
            };
            tracing::info!(
                "draft graph capture bucket={bucket} kv_len={kv_len} ms={:.1}{vram}",
                started.elapsed().as_secs_f64() * 1000.0
            );
            Ok(())
        }
        Err(err) => {
            restore_draft_eager(slot, prefix)?;
            Err(err)
        }
    }
}

/// Enter a private memory pool for target allocations, so graph memory nodes
/// (which live in the default pool) can never alias target KV tensors.
#[cfg(feature = "cuda")]
fn enter_pool(
    slot: &mut SlotState,
    device: &Device,
) -> anyhow::Result<Option<(candle_core::cuda_backend::cudarc::driver::sys::CUdevice, candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool)>> {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    let cuda_dev = device.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    let cu_dev = cudarc_driver::result::device::get(stream.context().ordinal() as i32)
        .map_err(|e| anyhow::anyhow!("get device: {e}"))?;
    let prev = unsafe { cudarc_driver::result::device::get_mem_pool(cu_dev) }
        .map_err(|e| anyhow::anyhow!("get mem pool: {e}"))?;
    if slot.verify_pool.is_none() {
        let mut props: cudarc_driver::sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType =
            cudarc_driver::sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes =
            cudarc_driver::sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        props.location.type_ =
            cudarc_driver::sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = stream.context().ordinal() as i32;
        let pool = unsafe { cudarc_driver::result::mem_pool::create(&props as *const _) }
            .map_err(|e| anyhow::anyhow!("create target pool: {e}"))?;
        slot.verify_pool = Some(pool);
    }
    unsafe {
        cudarc_driver::result::device::set_mem_pool(cu_dev, slot.verify_pool.expect("pool"))
    }
    .map_err(|e| anyhow::anyhow!("set target pool: {e}"))?;
    Ok(Some((cu_dev, prev)))
}

#[cfg(not(feature = "cuda"))]
fn enter_pool(_slot: &mut SlotState, _device: &Device) -> anyhow::Result<Option<()>> {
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
fn replay_draft_graph(
    slot: &mut SlotState,
    device: &Device,
    token: u32,
) -> anyhow::Result<Vec<f32>> {
    use candle_core::cuda_backend::cudarc::driver as cudarc_driver;
    let started = Instant::now();
    let g = slot
        .draft_graph
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("draft graph not captured"))?;
    slot.model.set_embedding_slot(token, &g.emb)?;
    g.graph
        .launch()
        .map_err(|e| anyhow::anyhow!("graph launch: {e}"))?;
    device.synchronize()?;
    let logits = g
        .logits
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let check_env = std::env::var_os("VELOX_GRAPH_CHECK").is_some();
    if check_env || logits.iter().any(|v| !v.is_finite()) {
        let pos_after = g.pos.flatten_all()?.to_vec1::<u32>()?;
        let bad = logits.iter().position(|v| !v.is_finite());
        let kv_pos = slot.kv_len;
        if let Some(idx) = bad {
            let (mut kv_bad, mut kv_max) = (0usize, 0f32);
            for (k, v) in g.kv.iter().take(1) {
                for t in [k, v] {
                    let vals = t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                    kv_bad += vals.iter().filter(|x| !x.is_finite()).count();
                    kv_max = kv_max.max(vals.iter().fold(0f32, |m, x| m.max(x.abs())));
                }
            }
            tracing::warn!(
                "draft graph non-finite logits at idx={idx} value={} pos_slot_after={pos_after:?} kv_len_before={kv_pos} bucket={} token={} layer0_kv_bad={kv_bad} layer0_kv_maxabs={kv_max:.3e}",
                logits[idx], g.bucket, token
            );
        } else if check_env {
            tracing::info!(
                "draft graph ok pos_slot_after={pos_after:?} kv_len_before={kv_pos} bucket={}",
                g.bucket
            );
        }
    }
    if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
        tracing::info!(
            "draft_graph_step_us={} bucket={}",
            started.elapsed().as_micros(),
            g.bucket
        );
    }
    Ok(logits)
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

/// Decode one draft token, using the captured CUDA graph when possible and
/// falling back to eager decode for the request if capture or replay fails.
fn draft_decode_token(
    slot: &mut SlotState,
    device: &Device,
    token: u32,
) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if !slot.draft_graph_disabled
        && std::env::var_os("VELOX_DISABLE_DRAFT_GRAPH").is_none()
    {
        let need = slot.kv_len + 1;
        let recapture = match &slot.draft_graph {
            Some(g) => need > g.bucket,
            None => true,
        };
        if recapture {
            let bucket = draft_bucket_for(need);
            if let Err(err) = capture_draft_graph(slot, device, bucket, token) {
                tracing::warn!(
                    "draft CUDA graph capture failed ({err}); falling back to eager draft for this request"
                );
                slot.draft_graph_disabled = true;
                slot.draft_graph = None;
            }
        } else if slot.draft_graph_stale {
            // Reuse the captured graph: copy this request's KV prefix into its
            // fixed buffers and reset the device position slot.
            match draft_prefix(slot, slot.kv_len) {
                Ok(prefix) => {
                    let res = (|| -> anyhow::Result<()> {
                        let g = slot.draft_graph.as_ref().expect("draft graph present");
                        if let Some(rows) = prefix.as_deref() {
                            write_graph_prefix(g, rows, slot.kv_len, device)?;
                        }
                        let kv = g.kv.clone();
                        let pos = g.pos.clone();
                        slot.model.set_kv_cache_layers(kv)?;
                        set_pos_slot(&pos, slot.kv_len, device)?;
                        slot.draft_graph_stale = false;
                        Ok(())
                    })();
                    if let Err(err) = res {
                        tracing::warn!(
                            "draft CUDA graph prefix load failed ({err}); falling back to eager draft for this request"
                        );
                        slot.draft_graph_disabled = true;
                        restore_draft_eager(slot, prefix)?;
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        "draft CUDA graph prefix read failed ({err}); falling back to eager draft for this request"
                    );
                    slot.draft_graph_disabled = true;
                }
            }
        }
        if !slot.draft_graph_disabled && std::env::var_os("VELOX_GRAPH_CAPTURE_ONLY").is_some() {
            let prefix = draft_prefix(slot, slot.kv_len)?;
            slot.draft_graph = None;
            slot.draft_graph_disabled = true;
            restore_draft_eager(slot, prefix)?;
        }
        if !slot.draft_graph_disabled {
            match replay_draft_graph(slot, device, token) {
                Ok(logits) => {
                    slot.kv_len += 1;
                    slot.last_logits = Some(logits.clone());
                    return Ok(logits);
                }
                Err(err) => {
                    tracing::warn!(
                        "draft CUDA graph replay failed ({err}); falling back to eager draft for this request"
                    );
                    slot.draft_graph_disabled = true;
                    let prefix = draft_prefix(slot, slot.kv_len).ok().flatten();
                    slot.draft_graph = None;
                    restore_draft_eager(slot, prefix)?;
                }
            }
        }
    }
    decode_one(slot, device, "draft", token)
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

/// Target verify: one forward pass over `pending` (if any) plus the K draft
/// tokens. Returns greedy (temperature 0) one-hot target distributions over
/// the full vocab: K draft positions plus the bonus position (K+1 vectors).
fn job_target_verify(
    state: &mut WorkerState,
    pending: Option<u32>,
    drafts: &[u32],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let device = state.device.clone();
    let slot = state
        .target
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("target model not loaded"))?;
    let prefix_logits = slot.last_logits.clone();
    let mut seq: Vec<u32> = Vec::with_capacity(drafts.len() + usize::from(pending.is_some()));
    if let Some(p) = pending {
        seq.push(p);
    }
    seq.extend_from_slice(drafts);
    let k = drafts.len();
    let verify_started = Instant::now();
    let rows: Vec<Vec<f32>> = if seq.is_empty() {
        Vec::new()
    } else {
        // Target allocations use a private pool, separate from the default
        // pool where the draft graph's memory nodes live.
        let real_len = seq.len();
        let kv_before = slot.kv_len;
        let pool_guard = enter_pool(slot, &device).ok().flatten();
        let computed = (|| -> anyhow::Result<(Vec<f32>, usize)> {
            let input = Tensor::new(seq.as_slice(), &device)?.unsqueeze(0)?;
            let logits = slot.model.forward_verify(&input, slot.kv_len)?;
            slot.kv_len += real_len;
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
        if let Some(last) = rows.last() {
            slot.last_logits = Some(last.clone());
        }
        rows
    };
    if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
        tracing::info!(
            "target_verify compute_ms={:.1} seq_len={}",
            verify_started.elapsed().as_secs_f64() * 1000.0,
            seq.len()
        );
    }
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

/// Draft side of the real engine. Each `draft_step` decodes one greedy token
/// from the draft model and advances the draft KV cache.
/// Run the whole draft loop (pending feed + K autoregressive steps) on the
/// worker thread in one job so a round needs one channel round trip.
fn job_draft_batch(
    state: &mut WorkerState,
    pending: Option<u32>,
    k: usize,
) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
    let started = Instant::now();
    if let Some(p) = pending {
        job_feed(state, ModelSlot::Draft, p)?;
    }
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        out.push(job_draft_step(state)?);
    }
    if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
        tracing::info!(
            "draft_batch compute_ms={:.1} k={}",
            started.elapsed().as_secs_f64() * 1000.0,
            k
        );
    }
    Ok(out)
}

struct RealDraft {
    inner: Arc<GgufInner>,
    pending: Option<u32>,
    k: usize,
    fetched: bool,
    cache: Vec<(u32, Vec<f32>)>,
    error: Option<String>,
    job_us: u128,
}

impl DraftLike for RealDraft {
    fn draft_step(&mut self) -> Vec<(u32, Vec<f32>)> {
        if !self.fetched {
            self.fetched = true;
            let pending = self.pending;
            let k = self.k;
            let started = Instant::now();
            let res = self
                .inner
                .run_job(move |state| job_draft_batch(state, pending, k));
            let elapsed = started.elapsed().as_micros();
            self.job_us += elapsed;
            if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
                tracing::info!("draft_batch roundtrip_ms={:.1}", elapsed as f64 / 1000.0);
            }
            match res {
                Ok(batch) => self.cache = batch,
                Err(err) => {
                    self.error = Some(format!("draft batch failed: {err}"));
                    return Vec::new();
                }
            }
        }
        if self.cache.is_empty() {
            Vec::new()
        } else {
            vec![self.cache.remove(0)]
        }
    }
}

/// Target side of the real engine. `verify` runs one forward pass over the
/// pending token (if any) plus the K draft tokens and returns greedy one-hot
/// target distributions for the K draft positions plus the bonus position.
struct RealTarget {
    inner: Arc<GgufInner>,
    pending: Option<u32>,
    error: Option<String>,
    verify_us: u128,
}

impl TargetLike for RealTarget {
    fn verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let pending = self.pending;
        let tokens = tokens.to_vec();
        let started = Instant::now();
        let res = self
            .inner
            .run_job(move |state| job_target_verify(state, pending, &tokens));
        let elapsed = started.elapsed().as_micros();
        self.verify_us += elapsed;
        if std::env::var_os("VELOX_IO_PROFILE").is_some() {
            tracing::info!("io_roundtrip target verify us={elapsed}");
        }
        match res {
            Ok(dists) => dists,
            Err(err) => {
                self.error = Some(format!("target verify failed: {err}"));
                Vec::new()
            }
        }
    }
}

struct RoundOutcome {
    tokens: Vec<u32>,
    accept_rate: f32,
    k_before: usize,
    new_kv_len: usize,
    new_pending: Option<u32>,
}

/// Run one speculative round: draft proposes K tokens, target verifies them
/// in one pass, the accepted tokens are emitted, and both KV caches are
/// truncated to the accepted prefix.
fn speculative_round(
    inner: &Arc<GgufInner>,
    cfg: &mut SpecConfig,
    rng: &mut Rng,
    pending: Option<u32>,
    kv_len: usize,
) -> anyhow::Result<RoundOutcome> {
    let k_before = cfg.k;
    let mut draft = RealDraft {
        inner: inner.clone(),
        pending,
        k: k_before,
        fetched: false,
        cache: Vec::new(),
        error: None,
        job_us: 0,
    };
    let mut target = RealTarget {
        inner: inner.clone(),
        pending,
        error: None,
        verify_us: 0,
    };
    let result = speculative_decode(&mut draft, &mut target, cfg, rng);
    if let Some(err) = draft.error.take() {
        anyhow::bail!("{err}");
    }
    if let Some(err) = target.error.take() {
        anyhow::bail!("{err}");
    }
    if result.tokens.is_empty() {
        anyhow::bail!("speculative round produced no tokens");
    }
    if result.target_passes != 1 {
        anyhow::bail!(
            "expected 1 target pass per round, got {}",
            result.target_passes
        );
    }
    let accepted = result.tokens.len() - 1;
    let base = kv_len + usize::from(pending.is_some());
    let new_kv_len = base + accepted;
    let trunc_started = Instant::now();
    for which in [ModelSlot::Target, ModelSlot::Draft] {
        inner.run_job(move |state| job_truncate(state, which, new_kv_len))?;
    }
    let truncate_us = trunc_started.elapsed().as_micros();
    if std::env::var_os("VELOX_SPEC_PROFILE").is_some() {
        tracing::info!(
            "spec round: k={} emitted={} draft_ms={:.1} target_verify_ms={:.1} truncate_ms={:.1}",
            k_before,
            result.tokens.len(),
            draft.job_us as f64 / 1000.0,
            target.verify_us as f64 / 1000.0,
            truncate_us as f64 / 1000.0
        );
    }
    let new_pending = result.tokens.last().copied();
    Ok(RoundOutcome {
        tokens: result.tokens,
        accept_rate: result.accept_rate,
        k_before,
        new_kv_len,
        new_pending,
    })
}

/// When VELOX_DUMP_IDS is set, log every emitted token id (for parity checks).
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
