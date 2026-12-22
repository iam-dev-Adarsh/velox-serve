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
cargo run -p velox-server -- --addr 127.0.0.1:8080
```

The server exposes `POST /v1/chat/completions` (SSE), `GET /health`, and `GET /metrics`.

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
