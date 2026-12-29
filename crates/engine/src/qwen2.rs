//! Qwen2 model implementation with quantization support.
//!
//! Adapted from candle-transformers 0.11.1 (`models/quantized_qwen2.rs`,
//! MIT/Apache-2.0) with helpers added to snapshot and restore the per-layer
//! KV cache, so the engine can keep prefix blocks in its own block pool.
//!
//! Qwen2 is a chat-optimized language model that supports 8-bit quantization
//! for reduced memory usage and faster inference.
//!
//! References:
//! - [Model Card](https://huggingface.co/Qwen/Qwen2)
//!

use candle_core::{
    quantized::{gguf_file, QMatMul},
    DType, Device, IndexOp, Result, Tensor,
};
use candle_transformers::{quantized_nn::RmsNorm, utils::repeat_kv};
use candle_nn::Module;
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

/// Run a quantized matmul with a fixed row width so plain decode and the
/// speculative verify batch use the same kernel and accumulation order.
/// Rows beyond `seq` are padding copies; only the first `seq` rows are kept.
fn qmm_fixed(qm: &QMatMul, x: &Tensor, width: Option<usize>) -> Result<Tensor> {
    let Some(width) = width else {
        return qm.forward(x);
    };
    let (b, seq, _) = x.dims3()?;
    if b != 1 || seq <= width {
        return qm.forward(x);
    }
    let mut outs = Vec::new();
    let mut start = 0;
    while start < seq {
        let take = (seq - start).min(width);
        let chunk = x.narrow(1, start, take)?;
        outs.push(qmm_fixed(qm, &chunk, Some(width))?);
        start += take;
    }
    Tensor::cat(&outs, 1)
}

thread_local! {
    static OP_PROF: std::cell::RefCell<HashMap<String, (usize, f64, String, String)>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Time one op when `VELOX_OP_PROFILE` is set, syncing the device around it.
fn op_prof(
    name: &str,
    device: &Device,
    f: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    if std::env::var_os("VELOX_OP_PROFILE").is_none() {
        return f();
    }
    device.synchronize()?;
    let t = std::time::Instant::now();
    let r = f()?;
    device.synchronize()?;
    let us = t.elapsed().as_secs_f64() * 1e6;
    let dt = format!("{:?}", r.dtype());
    let shp = format!("{:?}", r.dims());
    OP_PROF.with(|m| {
        let mut m = m.borrow_mut();
        let e = m
            .entry(name.to_string())
            .or_insert((0, 0.0, String::new(), String::new()));
        e.0 += 1;
        e.1 += us;
        e.2 = dt;
        e.3 = shp;
    });
    Ok(r)
}

/// Log the top 5 ops by total time and clear the accumulator.
fn op_prof_report(label: &str) {
    if std::env::var_os("VELOX_OP_PROFILE").is_none() {
        return;
    }
    OP_PROF.with(|m| {
        let mut rows: Vec<(String, (usize, f64, String, String))> = m.borrow_mut().drain().collect();
        rows.sort_by(|a, b| {
            b.1 .1
                .partial_cmp(&a.1 .1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let total: f64 = rows.iter().map(|r| r.1 .1).sum();
        tracing::info!("op_profile {label} total_ms={:.2}", total / 1000.0);
        for (name, (count, us, dt, shp)) in rows.iter().take(5) {
            tracing::info!(
                "op_profile {label}: {name} {dt} {shp} count={count} total_ms={:.2} avg_us={:.0}",
                us / 1000.0,
                us / *count as f64
            );
        }
    });
}

impl Mlp {
    fn forward(&self, xs: &Tensor, width: Option<usize>) -> Result<Tensor> {
        let dev = xs.device();
        let w1 = op_prof("mlp_w1", dev, || qmm_fixed(&self.feed_forward_w1, xs, width))?;
        let w3 = op_prof("mlp_w3", dev, || qmm_fixed(&self.feed_forward_w3, xs, width))?;
        let act = op_prof("mlp_act", dev, move || {
            candle_nn::ops::silu(&w1)? * w3
        })?;
        op_prof("mlp_w2", dev, || qmm_fixed(&self.feed_forward_w2, &act, width))
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_bq: Tensor,
    attention_bk: Tensor,
    attention_bv: Tensor,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    mlp: Mlp,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: Option<(Tensor, Tensor)>,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

/// Smallest power-of-two KV bucket (at least 32) that holds `kv_len` positions.
/// Plain decode and graph decode pad attention to the same bucket so both run
/// the same attention GEMM shapes and produce matching logits.
fn plain_decode_bucket(kv_len: usize) -> usize {
    let mut bucket = 32usize;
    while bucket < kv_len {
        bucket *= 2;
    }
    bucket
}

impl LayerWeights {
    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span_rot.enter();
        let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        width: Option<usize>,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, n_embd) = x.dims3()?;

        let dev = x.device();
        let q = op_prof("attn_wq", dev, || qmm_fixed(&self.attention_wq, x, width))?;
        let k = op_prof("attn_wk", dev, || qmm_fixed(&self.attention_wk, x, width))?;
        let v = op_prof("attn_wv", dev, || qmm_fixed(&self.attention_wv, x, width))?;

        let q = q.broadcast_add(&self.attention_bq)?;
        let k = k.broadcast_add(&self.attention_bk)?;
        let v = v.broadcast_add(&self.attention_bv)?;

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // let (q, k) = self
        //     .rotary_embedding
        //     .apply_rotary_emb_qkv(&q, &k, index_pos)?;
        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;

        let (k, v) = match &self.kv_cache {
            None => (k, v),
            Some((k_cache, v_cache)) => {
                if index_pos == 0 {
                    (k, v)
                } else {
                    let k = Tensor::cat(&[k_cache, &k], 2)?;
                    let v = Tensor::cat(&[v_cache, &v], 2)?;
                    (k, v)
                }
            }
        };
        self.kv_cache = Some((k.clone(), v.clone()));

        // Decode steps pad the KV cache to the same fixed bucket that the
        // CUDA graph uses. Extra rows are zero and masked out. With identical
        // shapes both paths run the same attention reduction order, which
        // matters because quantized matmuls quantize activations.
        let (k, v, decode_mask) = if seq_len == 1 {
            let kv_len = k.dims()[2];
            let bucket = plain_decode_bucket(kv_len);
            let (k, v) = if bucket > kv_len {
                let pad = bucket - kv_len;
                let (b, h, _, d) = k.dims4()?;
                let k_pad = Tensor::zeros((b, h, pad, d), k.dtype(), k.device())?;
                let v_pad = Tensor::zeros((b, h, pad, d), v.dtype(), v.device())?;
                (
                    Tensor::cat(&[&k, &k_pad], 2)?,
                    Tensor::cat(&[&v, &v_pad], 2)?,
                )
            } else {
                (k, v)
            };
            let positions = Tensor::arange(0u32, bucket as u32, dev)?;
            let pos_b = Tensor::new(&[index_pos as u32], dev)?
                .reshape((1, 1, 1, 1))?
                .broadcast_as((1, 1, 1, bucket))?;
            let allowed = positions
                .reshape((1, 1, 1, bucket))?
                .le(&pos_b)?;
            (k, v, Some(allowed))
        } else {
            (k, v, None)
        };

        // Support for MQA, useful for 70B models and mistral.
        let k = repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = repeat_kv(v, self.n_head / self.n_kv_head)?;

        let att = op_prof("attn_qk", x.device(), || {
            Ok((q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?)
        })?;
        let att = if let Some(allowed) = &decode_mask {
            let allowed = allowed.broadcast_as(att.dims())?;
            allowed.where_cond(&att, &self.neg_inf.broadcast_as(att.dims())?)?
        } else {
            match mask {
                None => att,
                Some(mask) => {
                    let mask = mask.broadcast_as(att.shape())?;
                    masked_fill(&att, &mask, &self.neg_inf)?
                }
            }
        };
        let att = op_prof("attn_softmax", x.device(), || {
            candle_nn::ops::softmax_last_dim(&att)
        })?;
        // Convert to contiguous as matmul doesn't support strided vs for now.
        let y = op_prof("attn_av", x.device(), || att.matmul(&v.contiguous()?))?;
        let y = y
            .transpose(1, 2)?
            .reshape(&[b_sz, seq_len, n_embd])?
            .contiguous()?;
        let y = op_prof("attn_wo", x.device(), || qmm_fixed(&self.attention_wo, &y, width))?;
        Ok(y)
    }

    /// Verify-batch attention: the same arithmetic as `forward_attn` with
    /// `seq_len == 1`, applied to every row in order. Each row attends over the
    /// growing KV cache with no mask and the same tensor shapes as plain decode,
    /// so its output matches plain decode row for row.
    fn forward_attn_verify(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        width: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        if b_sz != 1 {
            return self.forward_attn(x, None, index_pos, Some(width));
        }
        let _enter = self.span_attn.enter();
        let dev = x.device();
        let q = op_prof("attn_wq", dev, || qmm_fixed(&self.attention_wq, x, Some(width)))?;
        let k = op_prof("attn_wk", dev, || qmm_fixed(&self.attention_wk, x, Some(width)))?;
        let v = op_prof("attn_wv", dev, || qmm_fixed(&self.attention_wv, x, Some(width)))?;
        let q = q.broadcast_add(&self.attention_bq)?;
        let k = k.broadcast_add(&self.attention_bk)?;
        let v = v.broadcast_add(&self.attention_bv)?;
        let q = q
            .reshape((1, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;
        let kv_start = match &self.kv_cache {
            None => 0,
            Some((k_cache, v_cache)) => {
                let n = k_cache.dims()[2];
                self.kv_cache = Some((
                    Tensor::cat(&[k_cache, &k], 2)?,
                    Tensor::cat(&[v_cache, &v], 2)?,
                ));
                n
            }
        };
        if kv_start == 0 && self.kv_cache.is_none() {
            self.kv_cache = Some((k, v));
        }
        let (k_full, v_full) = self.kv_cache.clone().expect("kv cache set");
        let k_rep = repeat_kv(k_full, self.n_head / self.n_kv_head)?;
        let v_rep = repeat_kv(v_full, self.n_head / self.n_kv_head)?;
        let mut ys = Vec::with_capacity(seq_len);
        for r in 0..seq_len {
            let q_r = q.narrow(2, r, 1)?;
            let kv_len = kv_start + r + 1;
            let bucket = plain_decode_bucket(kv_len);
            let (k_slice, v_slice) = if bucket > kv_len {
                let pad = bucket - kv_len;
                let (b, h, _, d) = k_rep.dims4()?;
                let k_pad = Tensor::zeros((b, h, pad, d), k_rep.dtype(), dev)?;
                let v_pad = Tensor::zeros((b, h, pad, d), v_rep.dtype(), dev)?;
                let k_slice = Tensor::cat(&[&k_rep.narrow(2, 0, kv_len)?, &k_pad], 2)?;
                let v_slice = Tensor::cat(&[&v_rep.narrow(2, 0, kv_len)?, &v_pad], 2)?;
                (k_slice, v_slice)
            } else {
                (k_rep.narrow(2, 0, kv_len)?, v_rep.narrow(2, 0, kv_len)?)
            };
            let positions = Tensor::arange(0u32, bucket as u32, dev)?;
            let pos_b = Tensor::new(&[(kv_len - 1) as u32], dev)?
                .reshape((1, 1, 1, 1))?
                .broadcast_as((1, 1, 1, bucket))?;
            let allowed = positions.reshape((1, 1, 1, bucket))?.le(&pos_b)?;
            let att = (q_r.matmul(&k_slice.t()?)? / (self.head_dim as f64).sqrt())?;
            let allowed = allowed.broadcast_as(att.dims())?;
            let att = allowed.where_cond(&att, &self.neg_inf.broadcast_as(att.dims())?)?;
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let y = att.matmul(&v_slice.contiguous()?)?;
            ys.push(y);
        }
        let y = if seq_len == 1 {
            ys.pop().expect("one row")
        } else {
            Tensor::cat(&ys, 2)?
        };
        let y = y
            .transpose(1, 2)?
            .reshape(&[1, seq_len, n_embd])?
            .contiguous()?;
        qmm_fixed(&self.attention_wo, &y, Some(width))
    }

    /// Decode one token for a fixed-size KV buffer and a device position slot.
    /// Uses no host reads and no host-indexed slicing, so it can be captured in
    /// a CUDA graph. `kv_cache` must hold fixed buffers of length `bucket`.
    fn forward_attn_graph(&mut self, x: &Tensor, pos: &Tensor, bucket: usize) -> Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let dev = x.device();
        let q = qmm_fixed(&self.attention_wq, x, None)?;
        let k = qmm_fixed(&self.attention_wk, x, None)?;
        let v = qmm_fixed(&self.attention_wv, x, None)?;
        let q = q.broadcast_add(&self.attention_bq)?;
        let k = k.broadcast_add(&self.attention_bk)?;
        let v = v.broadcast_add(&self.attention_bv)?;
        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let cos = self.cos.index_select(pos, 0)?;
        let sin = self.sin.index_select(pos, 0)?;
        let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
        let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;
        let (k_buf, v_buf) = self
            .kv_cache
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("graph kv buffers not set"))?
            .clone();
        let idx = pos
            .reshape((1, 1, 1, 1))?
            .broadcast_as(k.dims())?
            .contiguous()?;
        k_buf.scatter_set(&idx, &k, 2)?;
        v_buf.scatter_set(&idx, &v, 2)?;
        let k = repeat_kv(k_buf, self.n_head / self.n_kv_head)?;
        let v = repeat_kv(v_buf, self.n_head / self.n_kv_head)?;
        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        let positions = Tensor::arange(0u32, bucket as u32, dev)?;
        let pos_b = pos.reshape((1, 1, 1, 1))?.broadcast_as((1, 1, 1, bucket))?;
        let allowed = positions
            .reshape((1, 1, 1, bucket))?
            .le(&pos_b)?
            .broadcast_as(att.dims())?;
        let att = allowed.where_cond(&att, &self.neg_inf.broadcast_as(att.dims())?)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y
            .transpose(1, 2)?
            .reshape(&[b_sz, seq_len, n_embd])?
            .contiguous()?;
        qmm_fixed(&self.attention_wo, &y, None)
    }
}

#[derive(Clone)]
pub struct ModelWeights {
    /// F32 embedding matrix kept on CPU to save GPU VRAM. Rows are gathered
    /// on the host and the small result is copied to the model device.
    tok_embeddings: Tensor,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    masks: HashMap<(usize, usize), Tensor>,
    span: tracing::Span,
    span_output: tracing::Span,
    /// Fixed batch width for quantized matmuls (None = no padding).
    fixed_batch: Option<usize>,
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    context_length: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, context_length as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((context_length, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

impl ModelWeights {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let md_get = |s: &str| match ct.metadata.get(s) {
            None => candle_core::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };

        let head_count = md_get("qwen2.attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("qwen2.attention.head_count_kv")?.to_u32()? as usize;
        let embedding_length = md_get("qwen2.embedding_length")?.to_u32()? as usize;
        let context_length = md_get("qwen2.context_length")?.to_u32()? as usize;
        let block_count = md_get("qwen2.block_count")?.to_u32()? as usize;
        let rms_norm_eps = md_get("qwen2.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("qwen2.rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(10000f32);

        let head_dim = embedding_length / head_count;

        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let tok_embeddings = ct.tensor(reader, "token_embd.weight", &Device::Cpu)?;
        let tok_embeddings = tok_embeddings.dequantize(&Device::Cpu)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(v) => QMatMul::from_qtensor(v)?,
            _ => {
                // use tie_word_embeddings
                QMatMul::from_qtensor(ct.tensor(reader, "token_embd.weight", device)?)?
            }
        };

        let (cos, sin) = precomput_freqs_cis(head_dim, rope_freq_base, context_length, device)?;

        let mut layers = Vec::with_capacity(block_count);

        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let attention_wq = ct.tensor(reader, &format!("{prefix}.attn_q.weight"), device)?;
            let attention_wk = ct.tensor(reader, &format!("{prefix}.attn_k.weight"), device)?;
            let attention_wv = ct.tensor(reader, &format!("{prefix}.attn_v.weight"), device)?;

            let attention_bq = ct.tensor(reader, &format!("{prefix}.attn_q.bias"), device)?;
            let attention_bk = ct.tensor(reader, &format!("{prefix}.attn_k.bias"), device)?;
            let attention_bv = ct.tensor(reader, &format!("{prefix}.attn_v.bias"), device)?;

            let attention_wo =
                ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;

            let mlp = {
                let feed_forward_w1 =
                    ct.tensor(reader, &format!("{prefix}.ffn_gate.weight"), device)?;
                let feed_forward_w2 =
                    ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;
                let feed_forward_w3 =
                    ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?;
                Mlp {
                    feed_forward_w1: QMatMul::from_qtensor(feed_forward_w1)?,
                    feed_forward_w2: QMatMul::from_qtensor(feed_forward_w2)?,
                    feed_forward_w3: QMatMul::from_qtensor(feed_forward_w3)?,
                }
            };

            let attention_norm =
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?;
            let ffn_norm = ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?;

            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");

            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_bq: attention_bq.dequantize(device)?,
                attention_bk: attention_bk.dequantize(device)?,
                attention_bv: attention_bv.dequantize(device)?,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, rms_norm_eps)?,
                cos: cos.clone(),
                sin: sin.clone(),
                mlp,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                neg_inf: neg_inf.clone(),
                kv_cache: None,
                span_attn,
                span_rot,
                span_mlp,
            });
        }

        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");

        Ok(Self {
            tok_embeddings,
            layers,
            norm,
            output,
            masks: HashMap::new(),
            span,
            span_output,
            fixed_batch: None,
        })
    }

    /// Gather token embedding rows on CPU and copy only those rows to the
    /// model device, so the full embedding matrix uses no GPU VRAM.
    fn embed(&self, x: &Tensor) -> Result<Tensor> {
        let mut out_dims = x.dims().to_vec();
        let hidden = self.tok_embeddings.dims()[1];
        out_dims.push(hidden);
        let ids = x.flatten_all()?.to_vec1::<u32>()?;
        let ids_t = Tensor::new(ids.as_slice(), &Device::Cpu)?;
        let rows = self.tok_embeddings.index_select(&ids_t, 0)?;
        rows.to_device(x.device())?.reshape(out_dims)
    }

    fn mask(&mut self, seq_len: usize, index_pos: usize, device: &Device) -> Result<Tensor> {
        let kv_len = index_pos + seq_len;
        if let Some(mask) = self.masks.get(&(seq_len, kv_len)) {
            Ok(mask.clone())
        } else {
            let mask = candle_transformers::utils::build_causal_mask(seq_len, index_pos, device)?;
            self.masks.insert((seq_len, kv_len), mask.clone());
            Ok(mask)
        }
    }

    /// Force every quantized matmul to use a fixed row width.
    pub fn set_fixed_batch(&mut self, width: Option<usize>) {
        self.fixed_batch = width;
    }

    /// Clone the model weights, sharing all parameter tensors (cheap Arc
    /// clones) but with an empty, independent KV cache. One fork per running
    /// sequence gives every sequence its own KV state without copying weights.
    pub fn fork_empty_kv(&self) -> Result<Self> {
        let mut layers = self.layers.clone();
        for layer in layers.iter_mut() {
            layer.kv_cache = None;
        }
        Ok(Self {
            tok_embeddings: self.tok_embeddings.clone(),
            layers,
            norm: self.norm.clone(),
            output: self.output.clone(),
            masks: HashMap::new(),
            span: self.span.clone(),
            span_output: self.span_output.clone(),
            fixed_batch: self.fixed_batch,
        })
    }

    /// Drop cached attention masks (only needed during multi-token prefill).
    pub fn clear_masks(&mut self) {
        self.masks.clear();
    }

    /// Clear the KV cache across all layers.
    ///
    /// Call this between independent conversations to free cached attention
    /// state without recreating the model.
    pub fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.kv_cache = None;
        }
    }

    /// Number of token positions currently held in the KV cache.
    pub fn kv_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|layer| layer.kv_cache.as_ref())
            .and_then(|(k, _)| k.dims().get(2).copied())
            .unwrap_or(0)
    }

    /// Clone the per-layer `(k, v)` cache tensors (cheap: tensors are ref-counted).
    pub fn kv_cache_layers(&self) -> Option<Vec<(Tensor, Tensor)>> {
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            out.push(layer.kv_cache.clone()?);
        }
        Some(out)
    }

    /// Replace the per-layer `(k, v)` cache with stored prefix tensors.
    pub fn set_kv_cache_layers(&mut self, layers: Vec<(Tensor, Tensor)>) -> Result<()> {
        if layers.len() != self.layers.len() {
            candle_core::bail!(
                "kv cache layer count mismatch: got {}, expected {}",
                layers.len(),
                self.layers.len()
            );
        }
        for (layer, kv) in self.layers.iter_mut().zip(layers.into_iter()) {
            layer.kv_cache = Some(kv);
        }
        Ok(())
    }

    /// Truncate every layer's KV cache to `len` positions. Used after a
    /// speculative round drops the KV of rejected draft tokens.
    pub fn truncate_kv(&mut self, len: usize) -> Result<()> {
        for layer in self.layers.iter_mut() {
            if let Some((k, v)) = layer.kv_cache.clone() {
                let cur = k.dims().get(2).copied().unwrap_or(0);
                if len < cur {
                    let k = k.narrow(2, 0, len)?.contiguous()?;
                    let v = v.narrow(2, 0, len)?.contiguous()?;
                    layer.kv_cache = Some((k, v));
                }
            }
        }
        Ok(())
    }

    /// Forward all sequence positions and return logits for every position,
    /// shape `[batch, seq, vocab]`. Used by the speculative target verify pass
    /// so K draft tokens are scored in one pass.
    pub fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let profile = std::env::var_os("VELOX_PROFILE").is_some();
        let t_total = std::time::Instant::now();
        let (_b_sz, seq_len) = x.dims2()?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos, x.device())?)
        };
        let _enter = self.span.enter();
        let mut layer_in = self.embed(x)?;
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn(&x, mask.as_ref(), index_pos, self.fixed_batch)?;
            let x = (attn + residual)?;
            let _enter = layer.span_mlp.enter();
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x, self.fixed_batch)?;
            let x = (x + residual)?;
            layer_in = x
        }
        let t_layers = std::time::Instant::now();
        if profile {
            // Sync the async CUDA queue so the layer time is real.
            let _sync = layer_in
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
        }
        let layers_ms = t_layers.elapsed().as_secs_f64() * 1000.0;
        let x = self.norm.forward(&layer_in)?;
        let _enter = self.span_output.enter();
        let t_out = std::time::Instant::now();
        let out = qmm_fixed(&self.output, &x, self.fixed_batch)?;
        if profile {
            let _sync = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            tracing::info!(
                "profile_all: seq_len={seq_len} layers_sync_ms={layers_ms:.1} output_sync_ms={:.1} total_ms={:.1}",
                t_out.elapsed().as_secs_f64() * 1000.0,
                t_total.elapsed().as_secs_f64() * 1000.0
            );
        }
        op_prof_report("forward_all");
        Ok(out)
    }

    /// Verify pass whose rows use the same arithmetic as plain single-token
    /// decode: fixed-width-4 quantized matmuls (the same MMVQ kernel as batch
    /// 1) and row-by-row attention with `seq_len == 1` shapes.
    pub fn forward_verify(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        const WIDTH: usize = 4;
        let (_b_sz, seq_len) = x.dims2()?;
        let _enter = self.span.enter();
        let mut layer_in = self.embed(x)?;
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn_verify(&x, index_pos, WIDTH)?;
            let x = (attn + residual)?;
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x, Some(WIDTH))?;
            let x = (x + residual)?;
            layer_in = x;
        }
        let x = self.norm.forward(&layer_in)?;
        let out = qmm_fixed(&self.output, &x, Some(WIDTH))?;
        debug_assert_eq!(out.dims3()?.1, seq_len);
        op_prof_report("forward_verify");
        Ok(out)
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let profile = std::env::var_os("VELOX_PROFILE").is_some();
        let t_total = std::time::Instant::now();
        let (_b_sz, seq_len) = x.dims2()?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos, x.device())?)
        };
        let _enter = self.span.enter();
        let t_emb = std::time::Instant::now();
        let mut layer_in = self.embed(x)?;
        let emb_us = t_emb.elapsed().as_micros();
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn(&x, mask.as_ref(), index_pos, self.fixed_batch)?;
            let x = (attn + residual)?;

            // MLP
            let _enter = layer.span_mlp.enter();
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x, self.fixed_batch)?;
            let x = (x + residual)?;
            layer_in = x
        }
        let x = self.norm.forward(&layer_in)?;
        let _enter = self.span_output.enter();
        let t_mm = std::time::Instant::now();
        let full = op_prof("output", x.device(), || {
            qmm_fixed(&self.output, &x, self.fixed_batch)
        })?;
        op_prof_report("forward");
        let out = full.i((.., seq_len - 1, ..))?;
        if profile {
            // Force the async CUDA queue to finish so the output matmul time is real.
            let _sync = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            tracing::info!(
                "profile: seq_len={seq_len} embedding_us={emb_us} output_mm_ms={:.2} forward_ms={:.2}",
                t_mm.elapsed().as_secs_f64() * 1000.0,
                t_total.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(out)
    }

    /// Hidden width of the model (embedding row length).
    pub fn hidden_size(&self) -> usize {
        self.tok_embeddings.dims()[1]
    }

    /// Allocate fixed KV buffers of length `bucket` for graph decode.
    pub fn init_graph_kv(&mut self, bucket: usize, device: &Device) -> Result<()> {
        for layer in self.layers.iter_mut() {
            let k = Tensor::zeros((1, layer.n_kv_head, bucket, layer.head_dim), DType::F32, device)?;
            let v = Tensor::zeros((1, layer.n_kv_head, bucket, layer.head_dim), DType::F32, device)?;
            layer.kv_cache = Some((k, v));
        }
        self.masks.clear();
        Ok(())
    }

    /// Graph-safe decode step: `emb` is `[1, 1, hidden]` and `pos` is `[1]` U32
    /// on the model device. Writes K/V at `pos`, attends over the fixed buffer,
    /// advances `pos` on device, and returns logits `[1, 1, vocab]`.
    pub fn graph_forward(
        &mut self,
        emb: &Tensor,
        pos: &Tensor,
        bucket: usize,
    ) -> Result<Tensor> {
        let mut layer_in = emb.clone();
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn_graph(&x, pos, bucket)?;
            let x = (attn + residual)?;
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x, None)?;
            let x = (x + residual)?;
            layer_in = x;
        }
        let x = self.norm.forward(&layer_in)?;
        let out = qmm_fixed(&self.output, &x, None)?;
        let next = pos.add(&pos.ones_like()?)?;
        let zeros = pos.zeros_like()?;
        pos.scatter_set(&zeros, &next, 0)?;
        Ok(out)
    }

    /// Allocate fixed graph I/O buffers: logits output `[1, 1, vocab]` and a
    /// zero index tensor used to copy into it inside the graph.
    pub fn alloc_graph_io(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        let vocab = self.tok_embeddings.dims()[0];
        let out = Tensor::zeros((1, 1, vocab), DType::F32, device)?;
        let idx = Tensor::zeros((1, 1, vocab), DType::U32, device)?;
        Ok((out, idx))
    }

    /// Graph-safe decode step that copies its logits into the caller's fixed
    /// output buffer, so the temporary graph logits tensor is freed inside the
    /// graph and no allocation remains unfreed at launch.
    pub fn graph_forward_into(
        &mut self,
        emb: &Tensor,
        pos: &Tensor,
        bucket: usize,
        out: &Tensor,
        zero_idx: &Tensor,
    ) -> Result<()> {
        let logits = self.graph_forward(emb, pos, bucket)?;
        out.scatter_set(zero_idx, &logits, 0)?;
        Ok(())
    }

    /// Copy one token's embedding into a fixed device slot `[1, 1, hidden]`.
    pub fn set_embedding_slot(&self, token_id: u32, slot: &Tensor) -> Result<()> {
        let ids = Tensor::new(&[token_id], &Device::Cpu)?;
        let row = self.tok_embeddings.index_select(&ids, 0)?;
        let dev = slot.device();
        let src = row.to_device(dev)?.reshape(slot.dims())?;
        let zeros = Tensor::zeros(slot.dims(), DType::U32, dev)?;
        slot.scatter_set(&zeros, &src, 0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};

    fn q(t: &Tensor) -> QTensor {
        QTensor::quantize(t, GgmlDType::F32).unwrap()
    }

    /// Build a one-layer tiny Qwen2 GGUF in memory and load it through the real
    /// `ModelWeights::from_gguf` path, so the per-sequence KV fork is tested on
    /// the actual forward code.
    fn tiny_model() -> ModelWeights {
        let dev = Device::Cpu;
        let vocab = 16usize;
        let hidden = 8usize;
        let inter = 16usize;
        let ctx = 32usize;
        let r = |a: usize, b: usize| Tensor::randn(0f32, 0.02, (a, b), &dev).unwrap();
        let ones = |n: usize| Tensor::ones(n, DType::F32, &dev).unwrap();
        let zeros = |n: usize| Tensor::zeros(n, DType::F32, &dev).unwrap();
        let mut tensors: Vec<(String, QTensor)> = Vec::new();
        tensors.push(("token_embd.weight".into(), q(&r(vocab, hidden))));
        tensors.push(("output_norm.weight".into(), q(&ones(hidden))));
        tensors.push(("output.weight".into(), q(&r(vocab, hidden))));
        tensors.push(("blk.0.attn_q.weight".into(), q(&r(hidden, hidden))));
        tensors.push(("blk.0.attn_k.weight".into(), q(&r(hidden, hidden))));
        tensors.push(("blk.0.attn_v.weight".into(), q(&r(hidden, hidden))));
        tensors.push(("blk.0.attn_output.weight".into(), q(&r(hidden, hidden))));
        tensors.push(("blk.0.attn_q.bias".into(), q(&zeros(hidden))));
        tensors.push(("blk.0.attn_k.bias".into(), q(&zeros(hidden))));
        tensors.push(("blk.0.attn_v.bias".into(), q(&zeros(hidden))));
        tensors.push(("blk.0.attn_norm.weight".into(), q(&ones(hidden))));
        tensors.push(("blk.0.ffn_norm.weight".into(), q(&ones(hidden))));
        tensors.push(("blk.0.ffn_gate.weight".into(), q(&r(inter, hidden))));
        tensors.push(("blk.0.ffn_down.weight".into(), q(&r(hidden, inter))));
        tensors.push(("blk.0.ffn_up.weight".into(), q(&r(inter, hidden))));
        let metadata: Vec<(&str, gguf_file::Value)> = vec![
            ("qwen2.attention.head_count", gguf_file::Value::U32(1)),
            ("qwen2.attention.head_count_kv", gguf_file::Value::U32(1)),
            ("qwen2.embedding_length", gguf_file::Value::U32(hidden as u32)),
            ("qwen2.context_length", gguf_file::Value::U32(ctx as u32)),
            ("qwen2.block_count", gguf_file::Value::U32(1)),
            (
                "qwen2.attention.layer_norm_rms_epsilon",
                gguf_file::Value::F32(1e-5),
            ),
            ("qwen2.rope.freq_base", gguf_file::Value::F32(10000.0)),
        ];
        let meta_refs: Vec<(&str, &gguf_file::Value)> =
            metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensor_refs: Vec<(&str, &QTensor)> = tensors
            .iter()
            .map(|(name, t)| (name.as_str(), t))
            .collect();
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        gguf_file::write(&mut cursor, &meta_refs, &tensor_refs).unwrap();
        cursor.set_position(0);
        let content = gguf_file::Content::read(&mut cursor).unwrap();
        ModelWeights::from_gguf(content, &mut cursor, &dev).unwrap()
    }

    fn logits(model: &mut ModelWeights, tokens: &[u32], pos: usize) -> Vec<f32> {
        let input = Tensor::new(tokens, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        model
            .forward(&input, pos)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    #[test]
    fn forked_kv_states_are_isolated_per_sequence() {
        let base = tiny_model();
        let mut a = base.fork_empty_kv().unwrap();
        let mut b = base.fork_empty_kv().unwrap();
        assert!(a.kv_cache_layers().is_none());
        assert!(b.kv_cache_layers().is_none());

        // Two sequences prefill different prompts at position 0.
        let a_first = logits(&mut a, &[1, 2, 3], 0);
        let b_first = logits(&mut b, &[4, 5], 0);
        assert_eq!(a.kv_len(), 3);
        assert_eq!(b.kv_len(), 2);

        // Decode interleaved: a's step must not touch b's KV or b's logits.
        let a_next = logits(&mut a, &[6], 3);
        assert_eq!(a.kv_len(), 4);
        assert_eq!(b.kv_len(), 2);
        let b_next = logits(&mut b, &[7], 2);
        assert_eq!(b.kv_len(), 3);

        // A fresh fork (weights shared, empty KV) reproduces the same
        // sequence results: weights are shared, KV is per sequence.
        let mut a_ref = base.fork_empty_kv().unwrap();
        let a_ref_first = logits(&mut a_ref, &[1, 2, 3], 0);
        let a_ref_next = logits(&mut a_ref, &[6], 3);
        assert_eq!(a_first, a_ref_first);
        assert_eq!(a_next, a_ref_next);

        let mut b_ref = base.fork_empty_kv().unwrap();
        let b_ref_first = logits(&mut b_ref, &[4, 5], 0);
        let b_ref_next = logits(&mut b_ref, &[7], 2);
        assert_eq!(b_first, b_ref_first);
        assert_eq!(b_next, b_ref_next);

        // Truncating one sequence's KV leaves the other unchanged.
        let before_b = b.kv_cache_layers().unwrap();
        a.truncate_kv(2).unwrap();
        assert_eq!(a.kv_len(), 2);
        assert_eq!(b.kv_len(), 3);
        let after_b = b.kv_cache_layers().unwrap();
        for ((bk0, bv0), (bk1, bv1)) in before_b.iter().zip(after_b.iter()) {
            assert_eq!(
                bk0.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                bk1.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
            assert_eq!(
                bv0.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                bv1.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
    }
}
