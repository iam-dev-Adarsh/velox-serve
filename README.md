# velox-serve

Rust inference server with CUDA kernels and a Wasm path, and a Next.js dashboard that runs on the RTX 3050 Ti replay mode.

## Layout

- `crates/server/` — axum server with SSE chat completions, health and metrics endpoints, Bearer-token auth, and an in-memory token-bucket rate limiter.
- `crates/engine/` — engine trait plus a FakeEngine vertical slice used for the replay/demo path.
- `crates/common/` — shared request/response types used by the server and the bench.
- `crates/bench/` — a small CLI that hits `/v1/chat/completions` and counts streamed tokens.
- `ui/` — Next.js dashboard for the RTX 3050 Ti replay mode.
- `deploy/` — Dockerfile, docker-compose, and deployment stubs.

## Design

The UI follows `DESIGN.md` (Obsidian Glass from freedesignmd.com). Space Grotesk headings, Inter body, JetBrains Mono for code and numbers, near-black blue canvas, 28px-blur glass panes with a bright top edge. Liquid Glass is used only on small controls; data and metrics use solid dark cards.

## Run the server

From the repo root:

```
cargo run --release -p velox-server --features cuda -- --addr 127.0.0.1:8080
```

The server exposes `POST /v1/chat/completions` (SSE), `GET /health`, and `GET /metrics`.

### Real model (optional)

At boot the server looks for `models/qwen2.5-0.5b-instruct-q4_k_m.gguf` and `models/tokenizer.json`. If they exist, it answers prompts with that GGUF model through candle (CPU build by default). For the GPU build add `--features cuda` to `cargo run` / `cargo build` (for example `cargo run --release -p velox-server --features cuda -- --addr 127.0.0.1:8080`). Pass `--model <path>` and `--tokenizer <path>` to load other files. If no model is found, the server falls back to `FakeEngine`, which streams a fixed sample reply.

Download the model files (about 470 MB, not in git):

```
curl -L -o models/tokenizer.json https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json
curl -L -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Use a release build for CPU inference. The debug build is much slower.

Each stream ends with a telemetry event: tokens, tokens/s, time to first token, VRAM used/total from `nvidia-smi`, and speculative fields. Only one model runs, so there is no draft model: speedup is 1.0x and acceptance rate is 0%.

## Run the UI

From `ui/`:

```
npm run dev
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` to the server base URL if you want the dashboard to hit a live server; otherwise it falls back to replay telemetry.

## Run the bench

From the repo root, with the server running:

```
cargo run -p velox-bench -- --url http://127.0.0.1:8080/v1/chat/completions --prompt "..." --max-tokens 64
```

## Build

- UI: `cd ui && npm run build`
- Rust: `cargo check` at the repo root
