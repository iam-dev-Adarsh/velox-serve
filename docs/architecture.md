# velox-serve Architecture

## Goal

A Rust LLM serving engine that fits a 4 GB VRAM budget (RTX 3050 Ti) and
maximizes token throughput.

## Current layout

```
velox-serve/
├── crates/
│   ├── common/   Shared request/response types (serde)
│   ├── engine/   Engine trait, FakeEngine, GgufEngine (candle)
│   ├── server/   axum HTTP router + SSE streaming (/generate)
│   └── bench/    Latency/throughput client (TTFT, tok/s, total ms)
├── ui/           Next.js telemetry playground
├── deploy/       Dockerfile, docker-compose, Modal app
├── docs/         Architecture, security, post-mortem
└── benchmarks/   Load scripts and captured GPU profiles
```

## Request flow

1. `POST /generate` accepts `{prompt, max_tokens?, temperature?}`.
2. The handler calls `Engine::generate` and returns an SSE stream at once.
3. Generation runs on a spawned tokio task and sends `TokenChunk`s through a
   bounded mpsc channel (size 64).
4. A slow or dropped client closes the receiver; the generator stops.

## Target architecture (planned)

- Continuous batching scheduler: add/remove requests per token iteration.
- Speculative decoding: Qwen2.5-0.5B draft + Qwen2.5-3B target in Q4_K_M.
- Radix-tree prefix cache with LRU block eviction.
- SHA-256 weight manifest check before mmap.
- Prometheus `/metrics` endpoint and Grafana dashboard.

## ADRs

### ADR-001: Trait-object engine
`Arc<dyn Engine>` keeps HTTP code independent of the backend. The stub engine
makes tests fast and lets the server run without a GPU.

### ADR-002: Bounded channel for backpressure
A capacity-64 mpsc channel bounds memory when clients are slow and stops
work when a client disconnects.

### ADR-003: SSE, not JSON buffering
Tokens are serialized once and streamed. This keeps TTFT low.
