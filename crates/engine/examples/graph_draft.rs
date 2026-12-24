//! Micro-benchmark: CUDA graph capture and replay of one draft decode step.
//!
//! Run with:
//!   cargo run --release -p velox-engine --features cuda --example graph_draft -- <draft.gguf>

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys::{
        CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode,
    };
    use candle_core::quantized::gguf_file;
    use candle_core::{DType, Device, Tensor};
    use std::time::Instant;
    use velox_engine::qwen2::ModelWeights;

    let path = std::env::args().nth(1).unwrap_or_else(|| {
        "/home/adarsh_ultraman/velox-models/qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string()
    });
    let bucket: usize = 32;
    let dev = Device::new_cuda(0)?;
    let cuda_dev = dev.as_cuda_device()?;
    // Single-stream benchmark: no cross-stream event tracking.
    unsafe { cuda_dev.disable_event_tracking() };
    let stream = cuda_dev.cuda_stream();

    let mut file = std::fs::File::open(&path)?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut model = ModelWeights::from_gguf(content, &mut file, &dev)?;
    let hidden = model.hidden_size();
    println!("model={path} hidden={hidden} bucket={bucket}");

    // Reference eager step at pos 0 (token 0) for a sanity check.
    model.clear_kv_cache();
    let ids = Tensor::new(&[[0u32]], &dev)?;
    let base = model.forward(&ids, 0)?;
    let base_logits = base.flatten_all()?.to_vec1::<f32>()?;
    let base_top = argmax(&base_logits);

    // Baseline eager timing at increasing positions.
    model.clear_kv_cache();
    for i in 0..5 {
        let _ = model.forward(&ids, i)?;
    }
    stream.synchronize()?;
    let mut eager_ms = Vec::new();
    for i in 5..25 {
        let ev0 = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        let _ = model.forward(&ids, i)?;
        let ev1 = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        eager_ms.push(ev0.elapsed_ms(&ev1)?);
    }
    let t = Instant::now();
    for i in 25..45 {
        let _ = model.forward(&ids, i)?;
    }
    stream.synchronize()?;
    let eager_wall_us = t.elapsed().as_secs_f64() * 1e6 / 20.0;
    println!(
        "eager: event_ms_mean={:.2} wall_us_per_tok={:.0} top1={base_top}",
        mean_f32(&eager_ms),
        eager_wall_us
    );

    // Graph buffers.
    let emb_slot = Tensor::zeros((1, 1, hidden), DType::F32, &dev)?;
    let pos_slot = Tensor::zeros((1,), DType::U32, &dev)?;
    let one_u32 = Tensor::new(&[1u32], &dev)?;
    let reset_pos = |pos: &Tensor| -> candle_core::Result<()> {
        let zeros = Tensor::zeros((1,), DType::U32, pos.device())?;
        let z = Tensor::new(&[0u32], pos.device())?;
        pos.scatter_set(&zeros, &z, 0)
    };
    let _ = one_u32;

    // Warm the pool and kernels twice outside capture, then reset buffers.
    let htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
    for _ in 0..2 {
        model.init_graph_kv(bucket, &dev)?;
        model.set_embedding_slot(0, &emb_slot)?;
        reset_pos(&pos_slot)?;
        let _ = model.graph_forward(&emb_slot, &pos_slot, bucket)?;
        stream.synchronize()?;
    }
    stream.synchronize()?;

    // Fresh state, capture one step.
    model.init_graph_kv(bucket, &dev)?;
    model.set_embedding_slot(0, &emb_slot)?;
    reset_pos(&pos_slot)?;
    stream.synchronize()?;
    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let graph_logits = model.graph_forward(&emb_slot, &pos_slot, bucket)?;
    let graph = match stream.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)? {
        Some(g) => g,
        None => anyhow::bail!("CUDA graph capture returned no graph"),
    };
    drop(htod_guard);
    eprintln!("fresh: sync");
    stream.synchronize()?;

    // Sanity check: one replay at pos 0 must match the eager step.
    graph.launch()?;
    stream.synchronize()?;
    let gl = graph_logits.flatten_all()?.to_vec1::<f32>()?;
    let g_top = argmax(&gl);
    let max_diff = base_logits
        .iter()
        .zip(gl.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "capture ok: sanity_top1_eager={base_top} sanity_top1_graph={g_top} max_logit_diff={max_diff:.5}"
    );

    // Reset position (KV beyond pos is masked and overwritten on replay).
    reset_pos(&pos_slot)?;
    stream.synchronize()?;
    // Warm replays including the input copy.
    for _ in 0..8 {
        model.set_embedding_slot(0, &emb_slot)?;
        graph.launch()?;
    }
    stream.synchronize()?;

    let mut replay_wall_us = Vec::new();
    let mut replay_kernel_ms = Vec::new();
    for _ in 0..16 {
        let t0 = Instant::now();
        model.set_embedding_slot(0, &emb_slot)?;
        let ev0 = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        graph.launch()?;
        let ev1 = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        stream.synchronize()?;
        replay_wall_us.push(t0.elapsed().as_secs_f64() * 1e6);
        replay_kernel_ms.push(ev0.elapsed_ms(&ev1)?);
    }
    println!(
        "graph replay (incl input copy, sync): wall_us_mean={:.0} kernel_ms_mean={:.2}",
        mean_f64(&replay_wall_us),
        mean_f32(&replay_kernel_ms)
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(feature = "cuda")]
fn mean_f32(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[cfg(feature = "cuda")]
fn mean_f64(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("graph_draft requires --features cuda");
}
