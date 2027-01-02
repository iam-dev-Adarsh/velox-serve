# velox-serve

Rust inference server with a CUDA-graph speculative draft decoder, a CUDA target decode graph for plain decode, an OpenAI-compatible API, per-tenant auth and rate limits, and a Next.js dashboard.

## Where this is going

velox-serve aims to be the easiest way to serve an LLM on a small consumer GPU (4 to 12 GB), in Rust, with an OpenAI-compatible API. Today it supports one model family (Qwen2), one GPU, and no tensor parallel.

See [ROADMAP.md](ROADMAP.md) for the next milestones and good first issues.

## Layout

- `crates/server/` - axum server: OpenAI-compatible chat completions (SSE and non-stream), per-tenant Bearer auth, Redis or in-process token buckets, Prometheus metrics, and the continuous batching scheduler (drives both the real GGUF engine and FakeEngine).
- `crates/engine/` - GGUF Qwen2 model with a CUDA graph for plain target decode and for draft decode, speculative decoding, per-sequence KV state and the KV block pool. The CUDA build is opt-in.
- `crates/common/` - shared request/response types used by the server and the bench.
- `crates/bench/` - a small CLI that hits `/v1/chat/completions` and counts streamed tokens.
- `ui/` - Next.js dashboard with a live mode and a replay mode that uses captured telemetry.
- `deploy/` - Dockerfile, docker-compose, and deployment stubs.

## Measured results

Target model: Qwen2.5-3B-Instruct-Q4_K_M. Draft model: Qwen2.5-0.5B-Instruct Q4_K_M. GPU: RTX 3050 Ti (4 GB). Greedy decode, `max_tokens` 32, 20 prompts from `benchmarks/prompts.txt`, one request at a time. Latest run on main at commit 43628f8:

| Setup | Mean tok/s | Median tok/s | Peak VRAM | Cold start |
|---|---:|---:|---:|---:|
| Target decode graph (default) | **33.29** | **37.24** | 2405 MiB | 9.252 s |
| Eager fallback (`VELOX_DISABLE_TARGET_GRAPH=1`) | 20.26 | 19.78 | 2309 MiB | 6.850 s |
| Plain decode before this work (no target graph) | 26.40 | 26.98 | 2309 MiB | not recorded |

- Token parity: **20/20** prompts give the exact same token IDs as the eager fallback on the same run.
- The plain decode path runs a per-sequence CUDA target graph by default on the CUDA build. Graph KV buckets are powers of two from 32 up (32, 64, 128, ...). The graph is recaptured when a sequence crosses into a larger bucket. The earlier cap at bucket 32 was removed in 43628f8.
- Plain eager decode pads attention to the same power-of-two KV bucket as the graph, with the same mask, so both paths share attention shapes and logits. Eager fallback is slower than before because of this padding. This is expected. Set `VELOX_DISABLE_TARGET_GRAPH=1` to force eager target decode.
- Round-based draft accept rate: **0.66** (260 accepted drafts out of 392 drafted tokens, 148 rounds, 2.76 emitted tokens per round). Lookahead K is capped at 3 (`--draft-tokens`, default 3) so the verify batch fits in one quantized matmul pass.
- The draft decode step also runs from a captured CUDA graph. Captures happen when the KV bucket grows. The draft graph is reused across requests.
- The 20-prompt set includes one prompt of about 300 tokens.
- On the 4 GB card, 16 concurrent `POST /v1/chat/completions` requests with different prompts all finished coherently (16/16), with peak `active_sequences` = 16 and no OOM.
- The KV block budget after load was 646 blocks (10336 tokens, target plus draft per-token KV). `kv_blocks_in_use` returned to 0 and `kv_blocks_free` to 646 after every run. A cancelled or disconnected stream freed its blocks within one scheduler iteration.
- Full-length (2048-token) sequences need about 128 blocks each, so the KV budget allows about 5 full-length sequences at once. Shorter requests fit all 16 slots. The pool size and preemption decide when 16 long requests cannot all run at once.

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

`plain_graph_bucket_covers_need` runs on CPU and checks the bucket sizes. The CUDA parity tests `plain_graph_matches_eager_ids` and `plain_graph_matches_eager_past_bucket_32` need a CUDA device and `VELOX_TEST_MODEL` set to a Qwen2 GGUF path. Without them, the tests print a skip message and return. `plain_graph_matches_eager_past_bucket_32` walks past the 32 to 64 bucket recapture.

## Run the server

From the repo root. The server binds `127.0.0.1:8080` by default; pass `--addr` to change it. `GET /` and `GET /health` answer without a key, and all other routes keep their auth.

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

- `--draft-model <path>` enables speculative decoding. Without it, the server runs the target model alone and uses the target decode graph on CUDA.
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
- 400: bad JSON, invalid role or field, out-of-range value, or context too long (`code: "context_length_exceeded"`).
- 401: missing or wrong Bearer key.
- 429: rate limit exceeded, with a `Retry-After` header in seconds.

### GET /health

Public liveness probe. No API key is needed, so a container healthcheck works when `VELOX_API_KEYS` is set:

```
curl http://127.0.0.1:8080/health
```

Returns JSON with `status`, `engine` and `version`.

### GET /metrics

Prometheus text format (`text/plain; version=0.0.4; charset=utf-8`):

```
curl http://127.0.0.1:8080/metrics
```

| Metric | Type | Labels | Description |
|---|---|---|---|
| `requests_total` | counter | `tenant`, `status` | Total HTTP requests by tenant and status. |
| `tokens_generated_total` | counter | none | Total generated tokens. |
| `time_to_first_token_seconds` | histogram | none | Time to first token in seconds. |
| `generation_tokens_per_second` | gauge | none | Last observed generation speed in tokens per second. |
| `kv_blocks_in_use` | gauge | none | KV cache blocks currently in use. |
| `kv_blocks_free` | gauge | none | KV cache blocks currently free. |
| `draft_accept_rate` | gauge | none | Last observed fraction of draft tokens accepted. |
| `speculative_speedup` | gauge | none | Last observed speculative decoding speedup. |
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
- With `VELOX_REDIS_URL` set (for example `redis://127.0.0.1:6379`), the bucket is updated by one atomic Lua script, so it works across processes. If Redis is unreachable at startup, the server logs one warning and uses an in-process bucket per tenant. If Redis fails later, the server logs one warning and falls back to the in-process bucket.
- Over the limit returns 429 with `Retry-After` and increments `rate_limited_total`.
- The fixed context limit is 2048 tokens: prompt tokens plus `max_tokens` above 2048 is rejected with 400.
- The scheduler runs at most 16 sequences at once. Extra requests wait in the queue; a 17th sequence does not start until a slot frees. The KV block pool can limit running sequences below 16 on small GPUs and preempts the lowest-priority sequence when the pool is tight. `/metrics` reports the real `active_sequences`, `kv_blocks_in_use` and `kv_blocks_free` from the scheduler.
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
| `VELOX_DISABLE_TARGET_GRAPH` | off | Force eager target decode. |
| `VELOX_OP_PROFILE` | off | Log the top 5 ops by total time per forward pass. |
| `VELOX_PROFILE` | off | Log per-step forward timings and sync the device. |
| `VELOX_TEST_MODEL` | unset | Qwen2 GGUF path for the CUDA parity tests. Unset means the tests skip. |

## Run the UI

From `ui/`:

```
npm run dev
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` to the server base URL if you want the dashboard to hit a live server; otherwise it uses replay telemetry from `public/captured_telemetry.json`. Set `NEXT_PUBLIC_API_KEY` to a tenant key from `VELOX_API_KEYS` when server auth is on; the UI sends it as a Bearer token.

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

If velox-serve is useful to you, a star on this repository helps other people find it. Thank you for stopping by.
