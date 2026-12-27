# Roadmap

velox-serve aims to be the easiest way to serve an LLM on a small consumer GPU (4 to 12 GB), in Rust, with an OpenAI-compatible API. Today it has one model family (Qwen2), one GPU, and no tensor parallel.

## v0.2: prove it on one GPU

- Compare against llama.cpp and vLLM on the same card with a repeatable benchmark script and published prompts.
- Make the Docker build work and keep `/health` public for container healthchecks.
- Write a WSL quickstart.

## v0.3: more models

- Add Qwen2.5 1.5B and 7B, and Llama 3.2 1B and 3B.
- Publish a supported-model table.

## Later

- Prefix-cache tests.
- Stress test tool.
- Grafana dashboard.

## How to help

Pick a [good first issue](https://github.com/iam-dev-Adarsh/velox-serve/labels/good%20first%20issue) or a [help wanted issue](https://github.com/iam-dev-Adarsh/velox-serve/labels/help%20wanted). Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request.
