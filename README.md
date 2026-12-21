# velox-serve

High-throughput LLM inference runtime in Rust — OpenAI-compatible streaming
endpoint with continuous batching, speculative decoding, and Radix-tree KV
prefix caching, targeting consumer edge GPUs (4 GB VRAM).

Built to demonstrate production systems-engineering depth: memory-safe Rust on
the hot path, zero-copy scheduling, and reproducible benchmarks — not API
wrappers.

## Status

Vertical slice in progress: HTTP/SSE streaming path + metrics are live against
a stub engine. Real GGUF inference backend (candle, CUDA) is being wired in.

## Quickstart

```bash
# build
cargo build --release

# run server (stub engine, 30 ms/token)
cargo run -p velox-server --release -- --addr 127.0.0.1:8080 --delay-ms 30

# benchmark
cargo run -p velox-bench --release -- --prompt "Hello" --max-tokens 20
```

## Architecture

```
velox-serve/
├── crates/
│   ├── common/   shared request/response types (serde)
│   ├── engine/   Engine trait + implementations (stub → GGUF/CUDA)
│   ├── server/   axum HTTP + SSE streaming endpoint
│   └── bench/    latency/throughput client (TTFT, tok/s)
├── benchmarks/   k6/Locust scripts + captured ncu reports (planned)
├── deploy/       multi-stage Dockerfile + Modal app (planned)
├── docs/         ADRs, threat model, post-mortem (planned)
└── ui/           Next.js + shadcn telemetry playground (planned)
```

## Design goals

- **Memory safety on the hot path** — Rust, no Python in the serving loop.
- **Latency-first** — TTFT and inter-token latency are first-class metrics.
- **VRAM-aware** — fits a quantized model + KV cache into 4 GB (RTX 3050 Ti).
- **Observable** — Prometheus metrics, structured tracing, reproducible benchmarks.

## Roadmap

- [x] HTTP/SSE streaming scaffold + metrics
- [ ] GGUF inference backend (candle + CUDA)
- [ ] Continuous batching scheduler
- [ ] Radix-tree KV prefix cache + LRU eviction
- [ ] Speculative decoding (0.5B draft + 3B target)
- [ ] Quantization benchmarks (INT4/INT8 vs FP16)
- [ ] Distroless container + CI security gates
- [ ] Live Cloudflare demo + replay fallback

## License

MIT — see [LICENSE](./LICENSE).
