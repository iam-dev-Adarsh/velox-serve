# llama.cpp comparison

This page reports a fair, same-GPU benchmark of velox-serve against
llama.cpp `llama-server` on an NVIDIA RTX 3050 Ti (4 GB). Both engines run
the same GGUF model, the same 20 prompts, temperature 0, `max_tokens` 32,
one request at a time, warm server. The GPU runs only one engine at a time.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB, compute capability 8.6)
- Driver: 617.42
- CUDA: 12.6 (runtime libcudart from CUDA 12.6 install)
- OS: WSL (Ubuntu), x86_64
- llama.cpp commit: `a7309679fed956cbe27856a5e013835b8c658db5`
  (origin/master, 2026-12-27, "vulkan: implement mmvq for iq2_xxs, ... #34121")
- llama.cpp build: Release, CUDA enabled, minimal (no tests/examples), see
  BUILD_METADATA.txt in this directory for the full CMake flag list.
- velox-serve build: `cargo build --release --features cuda -p velox-server`,
  binary at `/home/adarsh_ultraman/velox-target/release/velox-server`.

## Prompt dataset

Both engines use the same file: `benchmarks/prompts.txt` (20 prompts, one per
line, comments and blank lines skipped). The set is a fixed mix of short code,
math, and factual prompts, plus one longer prompt of roughly 300 tokens
(prompt 20). The exact token count of prompt 20 depends on the tokenizer; both
engines use the same Qwen2.5 tokenizer so the count is identical on both sides.

Prompts (in file order):

1. Write a Python function to reverse a string.
2. What is 15 percent of 200?
3. What is the capital of France?
4. Who wrote Romeo and Juliet?
5. What does the git status command do?
6. What is the square root of 144?
7. What is the largest planet in our solar system?
8. Name two primary colors.
9. Explain what a for loop does in Python.
10. If a train travels 60 miles in one hour, how far does it travel in three hours?
11. What is the opposite of hot?
12. Translate hello to French.
13. What is a variable in programming?
14. What is 7 times 8?
15. How many legs does a cat have?
16. What color is the sky on a clear day?
17. Give a one-sentence definition of machine learning.
18. What is the difference between a list and a tuple in Python?
19. What is 12 squared?
20. Describe how a modern CPU executes a simple program, starting with the
    fetch-decode-execute cycle. ... (approx. 300 tokens)

## Settings shared by both engines

- Target model: `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf` (Q4_K_M, 3B)
- Draft model (speculative setups only):
  `models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (Q4_K_M, 0.5B)
- Context size: 2048 tokens (`-c 2048` for llama.cpp, scheduler context for
  velox-serve)
- GPU layers: all layers on GPU (llama.cpp `-ngl 999`; velox-serve runs on
  CUDA GPU 0 with the `cuda` feature)
- Threads: llama.cpp `-np 1` (single stream); velox-serve uses the CUDA
  worker thread + async runtime
- Temperature: 0
- Max generated tokens: 32
- Server warm: one request sent before the 20-prompt measurement
- Token counting: generated tokens only (completion tokens from the
  `/v1/chat/completions` response)
- One request at a time, GPU never shared between engines

## Commands

### velox-serve plain

```
/home/adarsh_ultraman/velox-target/release/velox-server \
  --model models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  --tokenizer models/tokenizer.json \
  --addr 127.0.0.1:8080
```

Then 20 requests to `http://127.0.0.1:8080/v1/chat/completions` with
`model=qwen2.5-3b`, `temperature=0`, `max_tokens=32`, `stream=true`, one per
prompt from `benchmarks/prompts.txt`.

### velox-serve speculative

```
/home/adarsh_ultraman/velox-target/release/velox-server \
  --model models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  --tokenizer models/tokenizer.json \
  --draft-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --draft-tokens 3 \
  --addr 127.0.0.1:8080
```

### llama.cpp plain

```
/tmp/llama.cpp/build/bin/llama-server \
  -m models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  -c 2048 -np 1 -ngl 999 -fa on --jinja \
  --alias qwen2.5-3b --host 127.0.0.1 --port 9931
```

Then 20 requests to `http://127.0.0.1:9931/v1/chat/completions` with
`model=qwen2.5-3b`, `temperature=0`, `max_tokens=32`, `stream=true`.

### llama.cpp speculative

```
/tmp/llama.cpp/build/bin/llama-server \
  -m models/Qwen2.5-3B-Instruct-Q4_K_M.gguf \
  -c 2048 -np 1 -ngl 999 -fa on --jinja \
  --alias qwen2.5-3b --host 127.0.0.1 --port 9931 \
  --spec-type draft-simple \
  --spec-draft-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --spec-draft-n-max 3
```

llama.cpp speculative decoding is supported by this build (`--spec-type
draft-simple` accepts `--spec-draft-model`). The draft model is the same 0.5B
GGUF used by velox-serve speculative. K = 3 (`--spec-draft-n-max 3`).

## Results

Output tokens per second (generated tokens only, 32 max per prompt,
20 prompts, temperature 0, warm server). Higher is better.

| Setup | Mean tok/s | Median tok/s | Peak VRAM | Prompts valid |
|---|---:|---:|---:|---:|
| velox-serve plain (3B Q4_K_M) | 24.91 | 25.45 | 2.25 GB | 20/20 |
| velox-serve speculative (3B + 0.5B draft, K=3) | 26.42 | 27.61 | 2.46 GB | 20/20 |
| llama.cpp plain (3B Q4_K_M, `-ngl 999`) | 57.73 | 58.39 | 2.01 GB | 20/20 |
| llama.cpp speculative (3B + 0.5B draft, K=3, draft-simple) | 45.16 | 47.20 | 2.40 GB | 20/20 |

Headline numbers:

- llama.cpp plain is the fastest setup on this GPU: **57.73 mean / 58.39
  median tok/s**, with the lowest VRAM (2.01 GB).
- llama.cpp speculative is faster than its plain run in this build's earlier
  measurement but slower than llama.cpp plain in the numbers above; on this
  hardware the speculative path adds overhead (45.16 mean / 47.20 median tok/s,
  2.40 GB VRAM).
- velox-serve plain: 24.91 mean / 25.45 median tok/s, 2.25 GB VRAM.
- velox-serve speculative: 26.42 mean / 27.61 median tok/s, 2.46 GB VRAM
  (about 6% faster than velox-serve plain, more VRAM).

Note on llama.cpp speculative: the earlier run reported here used the same
llama-server build and the same 0.5B draft GGUF. The llama-server log warned
"failed to fit params to free device memory: n_gpu_layers already set by user
to 999, abort" when the draft model was added, but the server still loaded and
served; peak VRAM rose to 2.40 GB. The result is reported as measured.

## Reproduce

1. Build llama.cpp from source in WSL with CUDA (see BUILD_METADATA.txt for the
   exact CMake flags used). Verify `/tmp/llama.cpp/build/bin/llama-server`
   exists and is an ELF64 x86-64 binary linked with libcudart.
2. Build velox-serve with `cargo build --release --features cuda -p
   velox-server`. The binary lands at
   `/home/adarsh_ultraman/velox-target/release/velox-server` because the
   workspace `.cargo/config.toml` sets `target-dir` there.
3. Place the two GGUF files and the tokenizer under `models/`:
   - `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf`
   - `models/qwen2.5-0.5b-instruct-q4_k_m.gguf`
   - `models/tokenizer.json`
4. Use `benchmarks/prompts.txt` as the prompt set (20 prompts).
5. Run one engine at a time, never two on the GPU simultaneously:
   - Start the engine with the command above.
   - Warm it with one request.
   - Send the 20 prompts one at a time at temperature 0, `max_tokens` 32,
     `stream=true`.
   - Count generated tokens from the streamed response and compute tok/s per
     prompt. Sample VRAM via `nvidia-smi --query-gpu=memory.used` during the
     run.
6. Compare mean and median tok/s and peak VRAM.

The script `benchmarks/run_comparison.sh` automates this for all four setups.
Usage:

```
bash benchmarks/run_comparison.sh velox-plain
bash benchmarks/run_comparison.sh velox-spec
bash benchmarks/run_comparison.sh llama-plain
bash benchmarks/run_comparison.sh llama-spec
```

Each mode starts the engine, warms it, runs the 20 prompts from
`benchmarks/prompts.txt` (temperature 0, `max_tokens` 32, one at a time),
prints mean and median tok/s, peak VRAM, and writes a JSON row to a temp
directory. The script requires `curl`, `jq`, and `python3`.

## Build metadata

See `BUILD_METADATA.txt` in this directory for the llama.cpp commit, CMake
flags, toolchain, and GPU details used for the llama.cpp runs. The velox-serve
binary was built with `cargo build --release --features cuda -p velox-server`
on the same WSL machine; the `.cargo/config.toml` redirects the build to
`/home/adarsh_ultraman/velox-target`.
