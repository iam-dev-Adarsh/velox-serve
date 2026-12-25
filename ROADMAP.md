# Roadmap

This is what we want next, not what is finished. Each item says what "done" means. If you want to work on one, open an issue first so we can agree on the shape.

## Future items

### Model sharding and bigger models across GPUs

Run a model that does not fit on one card by splitting layers or tensors across GPUs, and keep the request path and scheduler the same.

Where to start: `crates/engine/src/gguf.rs`, `crates/engine/src/qwen2.rs`.

Done when: a model larger than one GPU's memory runs across two or more GPUs, greedy output matches single-GPU output on a small test model, and the README lists measured tokens per second and VRAM per GPU.

### Router across replicas with prefix awareness

Add a small router that sits in front of several velox replicas and sends each request to the replica most likely to have its prefix cached.

Where to start: `crates/server/src/main.rs`, `crates/server/src/handlers.rs`; a new `crates/server/src/router.rs`.

Done when: a router routes requests to replicas by prefix hash and reports cache-aware routing metrics, with tests showing repeated system prompts hit the same replica.

### Quotas and billing per key

Add monthly or daily token quotas per tenant key and a usage record that can be used for billing.

Where to start: `crates/server/src/auth.rs`, `crates/server/src/rate_limit.rs`, `crates/server/src/metrics.rs`.

Done when: a key that reaches its quota gets a clear 429 with a reset time, usage is recorded per tenant, and tests cover quota, reset, and over-quota behavior.

### More OpenAI-compatible endpoints

Add embeddings, tool calls, and `GET /v1/models`.

Where to start: `crates/server/src/handlers.rs`, `crates/server/src/openai.rs`, `crates/server/src/main.rs`.

Done when: `/v1/models` lists loaded models, tool call fields round-trip in chat completions, embeddings return a vector with stable shape, and each endpoint has request validation and tests.

### Live Redis test coverage for the rate limiter

Test the Redis Lua token bucket against a real Redis server, not only the in-process fallback.

Where to start: `crates/server/src/rate_limit.rs`, `.github/workflows/ci.yml`, `deploy/docker-compose.yml`.

Done when: a CI job or an ignored local test runs the Redis path against a real Redis service, covers burst and refill behavior, and passes on push.

### Mobile-friendly UI

Make the dashboard usable on a phone: readable metrics, no horizontal scrolling, touch-sized controls.

Where to start: `ui/app/page.tsx`, `ui/app/globals.css`, `ui/components/liquid-glass.tsx`.

Done when: the dashboard fits a 360px wide viewport, all cards and charts are readable, and the Next build passes.

### Replay mode with a live mode switch

Let the UI switch between replay telemetry and a live server from the page, without rebuilding with a new environment variable.

Where to start: `ui/app/page.tsx`, `ui/lib/utils.ts`.

Done when: a switch in the UI changes the data source at runtime, the choice is shown clearly, and the page works in both modes.

### Grafana Cloud dashboard

Ship a ready Grafana dashboard JSON for the Prometheus metrics that velox already exposes.

Where to start: `crates/server/src/metrics.rs` for metric names; add `deploy/grafana/dashboard.json` and setup notes in `README.md`.

Done when: the dashboard imports into Grafana Cloud, shows requests, tokens per second, KV blocks, active sequences, and draft metrics, and the setup steps are written down.

## Good first issues

Small, contained tasks. Ask in the issue if the file location is not clear.

1. **Add `/v1/models` endpoint** — `crates/server/src/handlers.rs`, `crates/server/src/main.rs`. Return the loaded model name and object type. Size: small.
2. **Add a `--version` flag to the server** — `crates/server/src/main.rs` (clap `Args`). Print the crate version. Size: small.
3. **Tighten request validation tests** — `crates/server/src/openai.rs`. Cover empty messages, bad roles, and `max_tokens` bounds. Size: small.
4. **Add unit tests for prefix cache eviction** — `crates/engine/src/kv_cache.rs`. Cover eviction order and refcounts. Size: small to medium.
5. **Add a scheduler test for three queued requests over the context limit** — `crates/server/src/scheduler.rs`. Size: small.
6. **Document the metrics in a table** — `README.md`, `crates/server/src/metrics.rs`. Add one line per metric with type and meaning. Size: small.
7. **Make the UI show the active KV block count** — `ui/app/page.tsx`. Read `kv_blocks_in_use` and `kv_blocks_free` from `/metrics`. Size: small.
8. **Add a Docker health check** — `deploy/Dockerfile`, `deploy/docker-compose.yml`. Hit `/health`. Size: small.
9. **Log a clear warning when model and tokenizer paths are missing** — `crates/engine/src/gguf.rs`. Size: small.
