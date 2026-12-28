# Deploy velox-serve on Modal

`deploy/modal_app.py` runs `velox-server` with the real GGUF models on one
Modal T4 GPU container. It scales to zero 60 seconds after the last request.

- Image: `nvidia/cuda:12.6.3-devel-ubuntu22.04`, Python 3.12, Rust 1.100.1
  (pinned), builds `cargo build --release -p velox-server --features cuda`
  with `CUDA_COMPUTE_CAP=75` (T4).
- Models: Volume `velox-models` with `Qwen2.5-3B-Instruct-Q4_K_M.gguf`
  (target), `qwen2.5-0.5b-instruct-q4_k_m.gguf` (draft, speculative decode
  K=3) and `tokenizer.json`. They are mounted at `/models`.
- Env: Secret `velox-serve-secrets` with `VELOX_API_KEYS` (demo tenants
  `alpha` and `beta`; the key values live only in the Modal secret).
  `modal_app.py` sets `VELOX_RATE_PER_MIN=60` and `VELOX_BURST=30`, which
  override the rate limit from the secret. `VELOX_REDIS_URL` is not set, so
  the server uses its in-process token bucket.
- Limits: 60 requests per minute per key with a burst of 30. `gpu="T4"`,
  `max_containers=1`, `scaledown_window=60`, `timeout=600`, and
  `modal.concurrent(max_inputs=64)` so the server's 16-sequence scheduler cap
  can be reached. Server binds `0.0.0.0:8080`.

## Setup (once)

Run from the repo root in WSL. The Modal CLI is in `~/modal-venv/bin/modal`.

```bash
# Volume for the model weights.
~/modal-venv/bin/modal volume create velox-models

# Upload weights from the local copy (about 2.4 GB).
~/modal-venv/bin/modal volume put velox-models models/Qwen2.5-3B-Instruct-Q4_K_M.gguf Qwen2.5-3B-Instruct-Q4_K_M.gguf
~/modal-venv/bin/modal volume put velox-models models/qwen2.5-0.5b-instruct-q4_k_m.gguf qwen2.5-0.5b-instruct-q4_k_m.gguf
~/modal-venv/bin/modal volume put velox-models models/tokenizer.json tokenizer.json

# Secret with API keys (values never go in the repo). Demo tenants are
# alpha and beta; put the real key values here, not in the repository.
~/modal-venv/bin/modal secret create velox-serve-secrets --force \
  VELOX_API_KEYS="alpha:<alpha-key>,beta:<beta-key>" \
  VELOX_RATE_PER_MIN=60 VELOX_BURST=30
```

Change the demo keys with `modal secret create velox-serve-secrets --force ...`.

## Deploy

```bash
~/modal-venv/bin/modal deploy deploy/modal_app.py
```

The first deploy builds the Rust binary in the image (several minutes). Later
deploys reuse the cached image layer until the repo sources change. The
command prints the HTTPS URL for `serve`.

## Call it

```bash
URL="https://<workspace>--velox-serve-serve.modal.run"

curl "$URL/v1/chat/completions" \
  -H "Authorization: Bearer <alpha-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-3b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"temperature":0}'
```

Use `"stream": true` with `curl -N` for SSE. A wrong Bearer key returns 401.
Each key allows 60 requests per minute with a burst of 30. `GET /` returns
public service info and `GET /health` is public. `GET /metrics` and
`/v1/chat/completions` require a valid key.

## Logs

```bash
~/modal-venv/bin/modal app logs velox-serve -f    # follow
~/modal-venv/bin/modal app logs velox-serve       # recent
```

The startup lines show the engine (GGUF model paths), the scheduler KV budget
and `rate limiter: in-process token bucket`. Request lines show the tenant.

## Stop

```bash
~/modal-venv/bin/modal app stop velox-serve
```

The app stays deployed after a stop; the next request starts a container again
unless you also remove the deployment with `modal app stop` and redeploy later.
To keep the cost at zero, leave the idle window at 60 seconds and use one
container.
