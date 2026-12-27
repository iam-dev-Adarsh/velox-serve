# llama.cpp comparison

An honest, same-GPU benchmark of velox-serve against llama.cpp `llama-server`
on an NVIDIA RTX 3050 Ti (4 GB). Both engines run the same GGUF model, the same
20 prompts, temperature 0, `max_tokens` 32, one request at a time, warm server.
The GPU runs only one engine at a time.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB, compute capability 8.6)
- Driver: 617.42
- CUDA: 12.6
- OS: WSL (Ubuntu), x86_64
- llama.cpp commit: `3c13a6e30951f860e91391cc898ed1407daa3c73` (1.2.0-dev)
- llama.cpp build: Release, CUDA enabled, minimal (no tests/examples)
- velox-serve build: `cargo build --release --features cuda -p velox-server`,
  binary at `/home/adarsh_ultraman/velox-target/release/velox-server`
  (the workspace `.cargo/config.toml` sets `target-dir` there)

## Prompt dataset

Both engines use `benchmarks/prompts.txt`: 20 prompts, one per line, with
comments and blank lines skipped. The set is a fixed mix of short code, math
and factual prompts, plus one longer prompt of roughly 300 tokens (prompt 20).
Both engines use the same Qwen2.5 tokenizer, so token counts match on both
sides.

## Settings shared by both engines

- Target model: `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf` (Q4_K_M, 3B)
- velox-serve context: scheduler context, 2048 tokens per sequence
- llama.cpp context: `-c 4096`
- GPU layers: all layers on GPU (llama.cpp `-ngl 99`; velox-serve runs on CUDA
  GPU 0 with the `cuda` feature)
- Streams: llama.cpp `-np 1` (single stream); velox-serve uses the CUDA worker
  thread plus the async runtime
- Temperature: 0
- Max generated tokens: 32
- Server warm: one request sent before the 20-prompt measurement
- Token counting: generated tokens from the `/v1/chat/completions` response
- One request at a time, GPU never shared between engines

## Commands

### velox-serve plain

```
/home/adarsh_ultraman/velox-target/release/velox-server \
  --model models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  --tokenizer models/tokenizer.json \
  --addr 127.0.0.1:8082
```

Then 20 requests to `http://127.0.0.1:8082/v1/chat/completions` with
`temperature=0`, `max_tokens=32`, `stream=true`, one per prompt from
`benchmarks/prompts.txt`.

### llama.cpp plain

```
/tmp/llama.cpp/build/bin/llama-server \
  -m models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  -ngl 99 -c 4096 --no-webui \
  --host 127.0.0.1 --port 8081
```

Then 20 requests to `http://127.0.0.1:8081/v1/chat/completions` with
`temperature=0`, `max_tokens=32`, `stream=true`, one per prompt from
`benchmarks/prompts.txt`.

## Results

Output tokens per second (generated tokens only, 32 max per prompt, 20 prompts,
temperature 0, warm server). Higher is better.

| Setup | Mean tok/s | Median tok/s | Peak VRAM | Prompts valid | Timing method |
|---|---:|---:|---:|---:|---|
| velox-serve plain (3B Q4_K_M) | 26.40 | 26.98 | 2309 MiB | 20/20 | wall clock, includes prefill |
| llama.cpp plain (3B Q4_K_M) | 70.12 | 69.17 | 2137 MiB | 20/20 | server-reported |

## What the numbers mean

- On this GPU, llama.cpp plain reaches 70.12 mean / 69.17 median tok/s.
  velox-serve plain reaches 26.40 mean / 26.98 median tok/s. The gap is about
  2.6x.
- All 20 outputs were valid on both engines.
- Peak VRAM is close: 2309 MiB for velox-serve, 2137 MiB for llama.cpp, on a
  4 GB card.
- velox-serve is a young Rust engine. llama.cpp has years of CUDA tuning behind
  these numbers. A gap at this size is the expected starting point, and the
  point of publishing it is to track it down in public.

## Limits and next step

- The two timing methods differ. velox-serve is timed as wall clock per
  request, which includes prompt processing and HTTP. llama.cpp reports its own
  generation speed. The gap is real, but this is not yet an apples to apples
  comparison.
- This is one run of 20 prompts, one engine at a time. Run-to-run noise on a
  laptop GPU is a few percent.
- Next step: profile one token inside velox-serve to find where the time goes,
  fix the largest piece, rerun the same 20 prompts, and report both engines
  with the same timing method. velox-serve has a per-op timer for this:
  `VELOX_OP_PROFILE=1` logs the top ops by total time per forward pass.

## Reproduce

1. Build llama.cpp from source in WSL with CUDA. Verify
   `/tmp/llama.cpp/build/bin/llama-server` exists and is an ELF64 x86-64 binary
   linked with libcudart.
2. Build velox-serve with `cargo build --release --features cuda -p
   velox-server`.
3. Place the GGUF model and the tokenizer under `models/`:
   - `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf`
   - `models/tokenizer.json`
4. Use `benchmarks/prompts.txt` as the prompt set.
5. Run one engine at a time, never two on the GPU:
   - Start the engine with the command above.
   - Warm it with one request.
   - Send the 20 prompts one at a time at temperature 0, `max_tokens` 32,
     `stream=true`.
   - Count generated tokens from each streamed response and compute tok/s per
     prompt. Sample VRAM with `nvidia-smi --query-gpu=memory.used` during the
     run.
6. Compare mean and median tok/s and peak VRAM.
