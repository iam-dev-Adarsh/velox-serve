# Operations checklist

velox-serve is a Rust inference server with a CUDA-graph speculative draft decoder, an OpenAI-compatible API, per-tenant auth and rate limits, and a Next.js dashboard. Use this checklist when you run it for other people.

## Before you expose the API

- Set a separate Bearer token per tenant and store tokens outside the repository.
- Decide whether rate limits use Redis or the in-process token buckets. In-process limits do not coordinate across replicas.
- Confirm the model files match the target and draft pair you benchmarked, and that VRAM headroom covers the longest prompt bucket.

## Smoke tests

1. Send one non-streaming chat completion and one streaming request to the OpenAI-compatible endpoint.
2. Send a request with no token and one over the rate limit, and confirm both are rejected cleanly.
3. Cancel a stream mid-response and confirm KV blocks return to the pool in the metrics.

## Watch in production

- Scrape the Prometheus metrics and alert on active sequences, KV blocks in use, and error rate.
- Record GPU model, VRAM, target and draft model names, and draft token settings with every benchmark. Numbers without that context are hard to compare.
- After a CUDA or driver upgrade, rerun the greedy parity check before trusting throughput numbers.

## Reporting an issue

Include the build features, GPU and driver, model files, the exact request shape with tokens removed, and the relevant metric values.
