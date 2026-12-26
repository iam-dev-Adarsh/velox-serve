# Contributing to velox-serve

## Why contribute

velox is a small, readable inference engine in Rust and CUDA. It runs a real 3B model on a 4GB laptop GPU, keeps exact greedy parity, and has a faster speculative decoder. A contributor can read the whole engine in an evening and see their change move real numbers: tokens per second, prefix cache hit rate, memory per request.

Every PR gets a real review and a thanks.

## Build

You need Rust stable. For the CPU build, no GPU or CUDA toolkit is needed.

```
cargo build --release -p velox-server
```

For the GPU build, install the CUDA toolkit and enable the `cuda` feature. The feature is opt-in, so CI can build without a toolkit.

```
cargo build --release -p velox-server --features cuda
```

Note on `sm_86`: the reference GPU is an RTX 3050 Ti (compute capability 8.6). When you build on your own machine, set the compute capability for your GPU, or leave it unset and let candle pick it. For the reference card, this works:

```
CI=1 CUDA_COMPUTE_CAP=86 cargo build --release -p velox-server --features cuda
```

## Tests

Run the CPU workspace tests before every PR:

```
cargo test --workspace
```

Run the engine tests with CUDA when you touch `crates/engine/` and have a GPU with the toolkit:

```
cargo test -p velox-engine --features cuda
```

UI build (from `ui/`):

```
npm run build
```

## Commit style

Use short conventional commits, lowercase, imperative, as in the repo history:

```
feat: speculative decoding with a CUDA-graph draft and exact 3B greedy parity
fix: send the bearer key from the ui when auth is enabled
docs: add license, contributing guide, roadmap and templates
build: make the cuda feature opt-in so CI builds without a toolkit
```

Keep one logical change per commit.

## What a good PR looks like

- Small and focused on one thing.
- Tests added or updated when behavior changes. For model or scheduler changes, say what you ran on GPU and what the numbers were.
- `cargo test --workspace` passes locally.
- CI is green (the `rust` and `audit` jobs).
- The PR description says what changed, why, and what you could not verify.

## Issues first for big changes

Open an issue before you start on a big change, a new endpoint, a new dependency, or a design change. Small fixes and tests can go straight to a PR. If you want a starting point, look at the good first issues in [ROADMAP.md](ROADMAP.md).

## Code of conduct and security

By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Do not report security problems in public issues. Use the private channels in
[SECURITY.md](SECURITY.md).
