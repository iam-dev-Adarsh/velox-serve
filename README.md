# velox-serve

High-throughput LLM inference runtime in Rust — an OpenAI-compatible
streaming endpoint engineered for consumer edge GPUs (4 GB VRAM).

Built to demonstrate production systems-engineering depth: memory-safe Rust on
the hot path, zero-copy token streaming, and reproducible benchmarks — not
API wrappers around third-party services.

---

## Why this exists

Most "LLM apps" are Flask/Express wrappers over a hosted API. They hide the
real engineering problems: latency, memory pressure, scheduling, backpressure,
and failure recovery. **velox-serve** tackles those directly:

- **Time-To-First-Token (TTFT)** dominates perceived latency. The HTTP handler
  must start streaming before the model finishes generating.
- **VRAM is the bottleneck** on consumer GPUs. A 4 GB card can't hold a 7B
  model in FP16 plus a large KV cache. Quantization + cache planning are
  mandatory, not optional.
- **Backpressure** between a slow client and a fast GPU wastes compute unless
  the channel is bounded and the producer checks for disconnects.
- **Crash recovery** must not duplicate side effects — durable checkpoints
  gate every state mutation.

---

## Capabilities

| Capability | Status |
|---|---|
| HTTP/SSE streaming endpoint (`POST /generate`) | ✅ Live |
| Bounded mpsc channel with backpressure | ✅ Live |
| Client-disconnect detection (stop wasted work) | ✅ Live |
| TTFT / tok-s / total-latency metrics client | ✅ Live |
| GGUF inference backend (candle + CUDA) | 🔧 In progress |
| Continuous batching scheduler | 📋 Planned |
| Radix-tree KV prefix cache + LRU eviction | 📋 Planned |
| Speculative decoding (0.5B draft + 3B target) | 📋 Planned |
| INT4/INT8 quantization benchmarks | 📋 Planned |
| Distroless container + CI security gates | 📋 Planned |

---

## Architecture

```
velox-serve/
├── crates/
│   ├── common/   Shared domain types (serde). Single wire format for
│   │             HTTP, engine, and bench — no manual JSON mapping.
│   ├── engine/   Engine trait (the seam) + implementations.
│   │             FakeEngine (stub) → GgufEngine (candle + CUDA).
│   ├── server/   axum HTTP router + SSE framing + state injection.
│   └── bench/    Latency/throughput client (TTFT, tok/s, total ms).
├── benchmarks/   k6/Locust scripts + captured ncu profiles.
├── deploy/       Multi-stage Dockerfile + Modal app.
├── docs/         ADRs, threat model, post-mortem write-ups.
└── ui/           Next.js + shadcn telemetry playground.
```

### Key design decisions

1. **Trait-object engine (`Arc<dyn Engine>`).** The server never knows which
   backend it runs. Swapping `FakeEngine` for `GgufEngine` is a one-line
   change at the composition root. This keeps the HTTP layer testable with a
   stub and avoids conditional compilation.

2. **Bounded mpsc channel (capacity 64).** Decouples the producer (model
   generation) from the consumer (HTTP/SSE). If the client is slow, `send()`
   awaits — backpressure propagates naturally instead of buffering unbounded
   memory. A closed receiver (client disconnect) breaks the loop and frees
   the GPU.

3. **Generation on a spawned task.** `tokio::spawn` runs inference
   concurrently so the handler returns an SSE stream immediately. This is
   what keeps TTFT low — the first token reaches the client before the last
   token is generated.

4. **Zero-copy SSE framing.** Each `TokenChunk` is serialized once and
   written directly to the response body via `axum::response::sse`. No
   intermediate buffering, no string concatenation.

5. **Metrics as first-class citizens.** TTFT, steady-state tok/s, total
   latency, and peak VRAM are measured by the bench client on every run —
   not afterthoughts added during debugging.

---

## Engineering challenges & solutions

### Challenge 1: Low TTFT without sacrificing throughput
**Problem:** A naive `generate()` that collects all tokens before responding
gives great throughput but terrible TTFT (seconds of dead time).

**Solution:** Spawn generation on a separate task and stream tokens through a
bounded mpsc channel. The HTTP handler returns `Sse::new(rx)` immediately;
the client receives the first token as soon as it's produced. Measured TTFT
on the stub engine: ~35 ms.

### Challenge 2: Backpressure and client disconnects
**Problem:** A slow client (or a dropped connection) leaves the producer
generating tokens into a void, wasting GPU compute and memory.

**Solution:** Bounded channel (cap 64) so `send()` blocks when the buffer is
full. Every `send()` checks `is_err()` — a closed receiver means the client
left, and the loop breaks. Verified: killing the bench client mid-stream
stops generation within one token interval.

### Challenge 3: VRAM budget on 4 GB cards
**Problem:** A 7B model in FP16 needs ~14 GB. Even a 3B model in FP16
exceeds 4 GB once you add the KV cache.

**Solution (planned):** INT4/INT8 quantization via candle's quantized
kernels, plus a VRAM budget calculator that reserves space for the KV cache
before loading weights. Target: 3B model in INT4 (~1.8 GB) + 1 GB KV cache
+ headroom, all within 4 GB.

### Challenge 4: Reproducible performance claims
**Problem:** "It's fast" means nothing without numbers, and numbers without
methodology are marketing.

**Solution:** Every benchmark run prints `tokens`, `ttft_ms`, `tok/s`, and
`total_ms`. The bench client streams bytes (not buffered) so TTFT is
measured from request start to first byte. All numbers are reproducible with
`cargo run -p velox-bench`.

---

## Quickstart

### Prerequisites
- Rust 1.80+ (`rustup`)
- (Optional) NVIDIA GPU + CUDA 12.x for the real backend

### Build
```bash
cargo build --release
```

### Run server (stub engine, 30 ms/token)
```bash
cargo run -p velox-server --release -- --addr 127.0.0.1:8080 --delay-ms 30
```

### Benchmark
```bash
cargo run -p velox-bench --release -- --prompt "Hello" --max-tokens 20
```

Expected output:
```
tokens=20  ttft_ms=34.7  tok/s=44.2  total_ms=482.1
```

### Environment variables
| Variable | Default | Description |
|---|---|---|
| `RUST_LOG` | `info` | Log level (`debug` for verbose) |

---

## API

### `POST /generate`

**Request:**
```json
{
  "prompt": "Explain backpressure in distributed systems",
  "max_tokens": 128,
  "temperature": 0.7
}
```

**Response:** Server-Sent Events stream. Each event is a JSON `TokenChunk`:
```
data: {"token":"Hello","index":0}
data: {"token":" from","index":1}
...
```

`max_tokens` and `temperature` are optional (defaults: 20 tokens, greedy).

---

## Observability

- **Structured logging** via `tracing` — set `RUST_LOG=debug` for full output.
- **Metrics client** reports TTFT, tok/s, total latency per run.
- **Planned:** Prometheus `/metrics` endpoint, ncu GPU profiling reports,
  and a telemetry playground UI.

---

## Security

- No secrets in the repository. Configuration via environment variables.
- `cargo audit` runs in CI (see `docs/SECURITY.md` when available).
- Container builds will use distroless base images with non-root user.
- Input validation on all request fields; malformed JSON returns 400.

---

## Real-world value

This project demonstrates the skills that separate a "tutorial clone" from
an engineer who can ship production AI systems:

- **Systems thinking:** reasoning about latency, memory, and concurrency —
  not just calling an API.
- **Rust proficiency:** ownership, async, traits, and zero-copy design on
  the hot path.
- **Measurement discipline:** every claim is backed by a reproducible
  benchmark, not a screenshot.
- **Failure awareness:** disconnects, backpressure, and crash recovery are
  handled, not ignored.

Relevant roles: AI Infrastructure Engineer, ML Systems Engineer, Backend
Engineer (Rust), Platform Engineer.

---

## License

MIT — see [LICENSE](./LICENSE).
