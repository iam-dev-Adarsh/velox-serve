# velox-serve on Modal: one T4 GPU container that serves the real GGUF model
# (Qwen2.5-3B target + Qwen2.5-0.5B draft, speculative decode) over HTTPS and
# scales to zero 60 seconds after the last request.
#
# Deploy from the repo root (see deploy/README.md for setup commands):
#   ~/modal-venv/bin/modal deploy deploy/modal_app.py
#
# API keys, rate limit and burst come from the Modal secret
# `velox-serve-secrets` (VELOX_API_KEYS, VELOX_RATE_PER_MIN, VELOX_BURST).
# VELOX_REDIS_URL is left unset, so the server uses the in-process token bucket.

import subprocess

import modal

app = modal.App("velox-serve")

MODEL_DIR = "/models"
TARGET_MODEL = f"{MODEL_DIR}/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
DRAFT_MODEL = f"{MODEL_DIR}/qwen2.5-0.5b-instruct-q4_k_m.gguf"
TOKENIZER = f"{MODEL_DIR}/tokenizer.json"

# Weights uploaded once with `modal volume put` (not downloaded per cold start).
models_volume = modal.Volume.from_name("velox-models", create_if_missing=True)

# CUDA 12.6 devel image with Python 3.12, a pinned Rust toolchain and the
# release binary built with the `cuda` feature. A T4 is compute capability 7.5,
# so candle kernels are compiled for sm_75. The repo's .cargo/config.toml is not
# copied, so the build target stays inside the image.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install(
        "build-essential",
        "pkg-config",
        "libssl-dev",
        "curl",
        "git",
        "ca-certificates",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
        "sh -s -- -y --default-toolchain 1.100.1 --profile minimal"
    )
    .env(
        {
            "RUSTUP_HOME": "/root/.rustup",
            "CARGO_HOME": "/root/.cargo",
            "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "CUDA_HOME": "/usr/local/cuda",
            "CUDACXX": "/usr/local/cuda/bin/nvcc",
            "CUDA_COMPUTE_CAP": "75",
            "CI": "1",
        }
    )
    .add_local_file("Cargo.toml", "/app/Cargo.toml", copy=True)
    .add_local_file("Cargo.lock", "/app/Cargo.lock", copy=True)
    .add_local_dir("crates", "/app/crates", copy=True)
    .run_commands(
        "cd /app && cargo build --release -p velox-server --features cuda "
        "&& cp target/release/velox-server /usr/local/bin/velox-server"
    )
    .run_commands("rm -rf /app/target")
)


@app.function(
    image=image,
    gpu="T4",
    scaledown_window=60,
    timeout=600,
    max_containers=1,
    secrets=[modal.Secret.from_name("velox-serve-secrets")],
    # Override the rate limit from the secret (appended last in Modal).
    env={"VELOX_RATE_PER_MIN": "60", "VELOX_BURST": "30"},
    volumes={MODEL_DIR: models_volume},
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8080, startup_timeout=600)
def serve():
    cmd = [
        "/usr/local/bin/velox-server",
        "--model",
        TARGET_MODEL,
        "--tokenizer",
        TOKENIZER,
        "--draft-model",
        DRAFT_MODEL,
        "--draft-tokens",
        "3",
        "--addr",
        "0.0.0.0:8080",
    ]
    print("starting:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
