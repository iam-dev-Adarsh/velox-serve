# velox-serve Benchmarks

Store reproducible measurement artifacts here. Keep files small (text, CSV,
PNG); never commit model weights or raw profiler dumps.

| Run | Date | Model / engine | Tokens | TTFT ms | tok/s | Notes |
|---|---|---|---|---|---|---|
| 1 | _pending_ | stub engine | 20 | _pending_ | _pending_ | baseline |

## Commands

```bash
cargo run -p velox-bench --release -- --prompt "Hello" --max-tokens 20
```

## Concurrent streaming

Run one wave against a server listening on localhost (Python 3.9+, standard library).
The default tenant burst is 10, so start a fresh test server with room for all
16 requests, e.g. `VELOX_BURST=64 cargo run --release -p velox-server -- --fake`.
Run the following command from the repository root in another terminal.

```bash
python3 benchmarks/stress.py --clients 16 --max-tokens 20
```

Use `--url` for the full endpoint (default `http://127.0.0.1:8080/v1/chat/completions`)
and `--api-key` for Bearer auth. Each client sends a distinct prompt. The
request timeout (`--timeout`, default 120 seconds) applies to socket operations
and is checked between SSE lines. Any failed request, including HTTP 429 or a
stream missing its finish event or `[DONE]`, gives a nonzero exit. A 429 is a
rate limit. The client cannot determine KV preemption from these responses.

- TTFT runs from request start (including connection setup) to the first complete
  SSE data event. First text tracks the first nonempty content separately.
  Percentiles use nearest rank over successful samples only. With 16 successes,
  p99 is the maximum. Use repeated runs to investigate tail latency.
- velox sends one content delta per generated token, including empty decodes.
  Role-only and terminal events add no tokens. Mean tok/s averages the successful
  requests' individual token counts divided by their time through `[DONE]`.
  Wall time spans the entire wave, including errors.

Run the loopback tests with `python3 -m unittest discover -s benchmarks -p test_stress.py`.

## Planned

- k6 and Locust load scripts for concurrent clients.
- `ncu` roofline and warp-stall captures for the GGUF kernels.
