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

## Planned

- k6 and Locust load scripts for concurrent clients.
- `ncu` roofline and warp-stall captures for the GGUF kernels.
