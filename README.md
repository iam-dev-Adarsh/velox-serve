# velox-serve

Rust inference server with a CUDA-graph speculative draft decoder, an OpenAI-compatible API, per-tenant auth and rate limits, and a Next.js dashboard.

## Where this is going

velox-serve aims to be the easiest way to serve an LLM on a small consumer GPU (4 to 12 GB), in Rust, with an OpenAI-compatible API. Today it supports one model family (Qwen2), one GPU, and no tensor parallel.

See [ROADMAP.md](ROADMAP.md) for the next milestones and good first issues.

## Layout

- `crates/server/` — axum server: OpenAI-compatible chat completions (SSE and non-stream), per-tenant Bearer auth, Redis or in-process token buckets, Prometheus metrics, and the continuous batching scheduler (drives both the real GGUF engine and FakeEngine).
- `crates/engine/` — GGUF Qwen2 model with CUDA graph draft decode, speculative decoding, per-sequence KV state and the KV block pool. The CUDA build is opt-in.
- `crates/common/` — shared request/response types used by the server and the bench.
- `crates/bench/` — a small CLI that hits `/v1/chat/completions` and counts streamed tokens.
- `ui/` — Next.js dashboard for the RTX 3050 Ti replay mode.
- `deploy/` — Dockerfile, docker-compose, and deployment stubs.

## Measured results (step 4)

Target model: Qwen2.5-3B-Instruct Q4_K_M on an RTX 3050 Ti (4 GB). Draft model: Qwen2.5-0.5B-Instruct Q4_K_M. Warm server, temperature 0, `max_tokens` 32, 20 prompts:

| Metric | Plain 3B | Speculative |
|---|---:|---:|
| Mean tok/s | 23.14 | **25.61** (+10.7%) |
| Median tok/s | 23.70 | **25.55** |
| VRAM | 1.94 GB | **2.36 GB** |

- Round-based draft accept rate: **0.66** (260 accepted drafts out of 392 drafted tokens, 148 rounds, 2.76 emitted tokens per round).
- Greedy parity: **20/20** prompts give the exact same token IDs as plain 3B greedy decode.
- Lookahead K is capped at 3 (`--draft-tokens`, default 3) so the verify batch fits in one quantized matmul pass.
- The draft decode step runs from a captured CUDA graph. Captures happen only when the KV bucket grows (32, 64, 128, 256, 512); the graph is reused across requests.
- A 300-token prompt ran at 28.3 tok/s with the same setup; VRAM grew to 2.42 GB at the 512-token bucket.

## Measured results (step 6: real path through the scheduler)

The real GGUF engine now runs one sequence per KV state behind the continuous batching scheduler. Each sequence gets its own forked KV cache (shared weight tensors, empty KV) on the worker thread; target and draft KV live on the GPU. KV blocks come from the 16-token block pool and radix prefix cache, and are freed on finish, cancel, disconnect or preemption.

- On the RTX 3050 Ti (4 GB): 16 concurrent `POST /v1/chat/completions` requests with different prompts all finished coherently (`16/16`), peak `active_sequences` = 16, no OOM. VRAM was 2.33 GB after model load, 2.55 GB peak observed during load (`nvidia-smi`), and 2.42-2.46 GB during draft graph captures.
- KV block budget after load: 646 blocks (10336 tokens, target + draft per-token KV); `kv_blocks_in_use` returned to 0 and `kv_blocks_free` to 646 after every run. A cancelled/disconnected stream freed its blocks within one scheduler iteration.
- Greedy parity: **20/20** prompts still give exact same token IDs as plain 3B greedy decode with the 0.5B draft and CUDA graph draft.
- Full-length (2048-token) sequences need about 128 blocks each, so the KV budget allows about 5 full-length sequences at once; shorter requests fit all 16 slots. The pool size and preemption decide when 16 long requests cannot all run at once.

## Build and test

CPU build (no CUDA toolkit needed; this is what CI runs):

```
cargo test --workspace
cargo build --release -p velox-server
```

GPU build (CUDA toolkit required; the feature is opt-in):

```
cargo build --release -p velox-server --features cuda
cargo test -p velox-engine --features cuda
cargo run --release -p velox-engine --features cuda --example graph_draft -- models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

## Run the server

From the repo root. The server binds `127.0.0.1:8080` by default; pass `--addr` to change it. `GET /` and `GET /health` answer without a key, and all API routes keep their auth.

FakeEngine (no model file needed, uses the continuous batching scheduler):

```
cargo run --release -p velox-server -- --fake --addr 127.0.0.1:8080
```

Real model on CPU:

```
cargo run --release -p velox-server -- \
  --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --tokenizer models/tokenizer.json \
  --addr 127.0.0.1:8080
```

Real 3B target with the 0.5B draft model on GPU (speculative decode, K = 3):

```
cargo run --release -p velox-server --features cuda -- \
  --model models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  --tokenizer models/tokenizer.json \
  --draft-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --draft-tokens 3 \
  --addr 127.0.0.1:8080
```

- `--draft-model <path>` enables speculative decoding. Without it, the server runs the target model alone.
- `--draft-tokens <N>` sets the draft lookahead. The server clamps N to 3; `--draft-k` is accepted as an alias.
- If no `--model` is given, the server looks for `models/qwen2.5-0.5b-instruct-q4_k_m.gguf`. If it is missing or `--fake` is set, it uses FakeEngine.

Download the small model files (about 470 MB, not in git):

```
curl -L -o models/tokenizer.json https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json
curl -L -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

## Endpoints

### GET /

Public service info. No API key is needed:

```
curl http://127.0.0.1:8080/
```

Returns JSON with `name`, `version`, `repo` and `health`.

### POST /v1/chat/completions

OpenAI-compatible. Accepts `model`, `messages` (roles `system`, `user`, `assistant`), `max_tokens` (default 64), `temperature`, `top_p`, `stream` (default false). The response echoes the requested `model`.

Streaming (`"stream": true`) returns `data: {...}` SSE lines with `chat.completion.chunk` deltas, then a final `finish_reason` chunk, then `data: [DONE]`:

```
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <api-key>" \
  -d '{"model":"qwen2.5-3b","messages":[{"role":"user","content":"Name two primary colors."}],"max_tokens":32,"temperature":0,"stream":true}'
```

Non-streaming returns one `chat.completion` object with `id`, `object`, `created`, `choices[0].message.content`, `finish_reason` and `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`):

```
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-3b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":16,"stream":false}'
```

Errors use an OpenAI-style body: `{"error":{"message":"...","type":"...","param":null,"code":"..."}}`.
- 400: bad JSON, invalid role/field, or context too long (`code: "context_length_exceeded"`).
- 401: missing or wrong Bearer key.
- 429: rate limit exceeded, with a `Retry-After` header in seconds.

### GET /health

Public liveness probe. No API key is needed, so a container healthcheck works
when `VELOX_API_KEYS` is set:

```
curl http://127.0.0.1:8080/health
```

### GET /metrics

Prometheus text format (`text/plain; version=0.0.4`):

```
curl http://127.0.0.1:8080/metrics
```

| Metric | Type | Labels | Description |
|---|---|---|---|
| `requests_total` | counter | `tenant`, `status` | Total chat completion requests. |
| `tokens_generated_total` | counter | none | Total generated tokens. |
| `time_to_first_token_seconds` | histogram | none | Time to first token in seconds. |
| `generation_tokens_per_second` | gauge | none | Generation speed in tokens per second. |
| `kv_blocks_in_use` | gauge | none | KV cache blocks currently in use. |
| `kv_blocks_free` | gauge | none | KV cache blocks currently free. |
| `draft_accept_rate` | gauge | none | Fraction of draft tokens accepted. |
| `speculative_speedup` | gauge | none | Speculative decoding speedup. |
| `rate_limited_total` | counter | none | Requests rejected by rate limits. |
| `active_sequences` | gauge | none | Sequences currently running. |

The `time_to_first_token_seconds` histogram also emits `_bucket` (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5 and +Inf), `_sum` and `_count` series.

When auth is enabled, `/metrics` needs a Bearer key. `/` and `/health` answer without a key, so a container health check can run without one.

## Auth

Per-tenant Bearer keys come from `VELOX_API_KEYS` as `tenant:key` pairs split by commas:

```
VELOX_API_KEYS="acme:key-acme,beta:key-beta" cargo run --release -p velox-server --features cuda -- ...
```

Each request resolves to its tenant id, which scopes the rate limit bucket and the `requests_total` label. The legacy `--api-token <token>` flag still works and maps that token to tenant `default`. If neither is set, auth is off and requests use tenant `anonymous`.

## Rate limits and request limits

- Token bucket per tenant. Defaults: `VELOX_RATE_PER_MIN=60` tokens per minute and `VELOX_BURST=10`.
- With `VELOX_REDIS_URL` set (for example `redis://127.0.0.1:6379`), the bucket is updated by one atomic Lua script, so it works across processes. If Redis is unreachable at startup, the server logs one warning and uses an in-process bucket per tenant.
- Over the limit returns 429 with `Retry-After` and increments `rate_limited_total`.
- `max_context` is 2048 tokens: prompt tokens plus `max_tokens` above 2048 is rejected with 400.
- `max_concurrent_seqs` is 16 across the server. Extra requests wait in the queue; a 17th sequence does not start until a slot frees. The KV block pool can limit running sequences below 16 on small GPUs and preempts the lowest-priority sequence when the pool is tight; `/metrics` reports the real `active_sequences`, `kv_blocks_in_use` and `kv_blocks_free` from the scheduler.
- Cancel: when a client disconnects (or a stream is dropped), the sequence is cancelled and its KV blocks return to the pool on the next scheduler iteration.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `VELOX_API_KEYS` | unset | `tenant:key` pairs split by commas. Unset with no `--api-token` means auth is off (`anonymous` tenant). |
| `VELOX_REDIS_URL` | unset | Redis URL for the shared token bucket. Unset means in-process bucket. |
| `VELOX_RATE_PER_MIN` | `60` | Token bucket refill rate per tenant, tokens per minute. |
| `VELOX_BURST` | `10` | Token bucket burst size per tenant. |
| `VELOX_DRAFT_MODEL` | unset | Engine-level draft GGUF path; the `--draft-model` flag is the normal way to set it. |
| `RUST_LOG` | `velox_server=info` | Log filter. |
| `VELOX_SPEC_PROFILE` | off | Log speculative round timings. |
| `VELOX_PARITY_LOG` | off | Log top-2 logits per target step for parity checks. |
| `VELOX_DUMP_IDS` | off | Log every emitted token id. |
| `VELOX_DISABLE_DRAFT_GRAPH` | off | Force eager draft decode. |

## Run the UI

From `ui/`:

```
npm run dev
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` to the server base URL if you want the dashboard to hit a live server; otherwise it falls back to replay telemetry. Set `NEXT_PUBLIC_API_KEY` to a tenant key from `VELOX_API_KEYS` when server auth is on; the UI sends it as a Bearer token.

## Run the bench

From the repo root, with the server running:

```
cargo run -p velox-bench -- --url http://127.0.0.1:8080/v1/chat/completions --prompt "..." --max-tokens 64
```

## Build

- UI: `cd ui && npm run build`
- Rust: `cargo check`
- Rust GPU: `cargo check --features cuda -p velox-server`

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the next milestones. Want to help? Pick a [good first issue](https://github.com/iam-dev-Adarsh/velox-serve/labels/good%20first%20issue).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build, test, commit, and PR guidance. Issues are welcome first for big changes. The project is licensed under Apache License 2.0; see [LICENSE](LICENSE).
