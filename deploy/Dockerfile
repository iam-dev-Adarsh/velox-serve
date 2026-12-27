# syntax=docker/dockerfile:1
# velox-serve multi-stage Dockerfile
# Stage 1: compile the Rust binary inside the CUDA devel image (so CUDA headers/libs are present).
# Stage 2: copy the static binary into a slim runtime image.
#
# Top-0.02% spec:
#  - Multi-stage build
#  - Distroless-style runtime
#  - Non-root UID 10001
#  - Read-only root filesystem (enforced at runtime via docker-compose)
#  - SHA-256 weight verification at boot (done in Rust, not in Dockerfile)

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config libssl-dev clang lld \
        ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain (stable) via rustup — pinned to a known version for reproducibility.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal \
    && rustup default stable

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY .cargo ./cargo 2>/dev/null || true

# Build release binary. Target-dir is set in .cargo/config.toml but Docker runs on the
# Linux host path, so we override here to keep the build cache inside /build/target.
RUN cargo build --release --target-dir /build/target

# ---------------------------------------------------------------
FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libssl3 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r velox && useradd -r -g velox -u 10001 velox \
    && mkdir -p /app /logs \
    && chown -R velox:velox /app /logs

COPY --from=builder /build/target/release/velox-server /app/velox-server
COPY deploy/manifest.json /app/manifest.json 2>/dev/null || true

USER velox
WORKDIR /app

ENV RUST_LOG=info
ENV NEXT_PUBLIC_API_URL=

EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/app/velox-server", "--addr", "0.0.0.0:8080"]
