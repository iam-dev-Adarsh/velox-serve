# velox-serve Modal scale-to-zero GPU worker
# Top-0.02% spec (Step 2 of the 4-step deploy pipeline):
#  - Free Modal credits ($30/mo)
#  - Sleeps at $0/hr when idle, cold-starts in ~2-3s
#  - GPU=T4 (or A10 if available in your region)
#  - scaledown_window=60 so the container shuts down 60s after last request
#
# Use this as the live demo backend. The UI points NEXT_PUBLIC_API_URL at the
# Modal URL. If monthly credits run out, the UI falls back to
# public/captured_telemetry.json (see the blueprint's Step 3).

from modal import App, Image, Secret

app = App("velox-serve")

# The GHCR image pushed by the GitHub Actions workflow.
# Replace with your actual GHCR image reference once the CI workflow is live.
VELOX_IMAGE = (
    Image.from_registry(
        "ghcr.io/iam-dev-adarsh/velox-serve:latest",
        add_capabilities=["gpu"],
    )
)

# GPU worker function. Runs the server binary.
@app.function(
    image=VELOX_IMAGE,
    gpu="T4",
    scaledown_window=60,
    container_idle_timeout=60,
    secrets=[Secret.from_name("velox-serve-secrets")],
    retries=0,
    memory=4096,
)
def run_server():
    import subprocess
    # The entrypoint in the runtime image is /app/velox-server.
    # Pass CLI flags so it listens on the port Modal allocates.
    subprocess.check_call([
        "/app/velox-server",
        "--addr", "0.0.0.0:8080",
    ])

# Entrypoint: keep the container alive and serve traffic.
@app.function(
    image=VELOX_IMAGE,
    gpu="T4",
    scaledown_window=60,
    secrets=[Secret.from_name("velox-serve-secrets")],
)
def serve():
    import subprocess
    subprocess.check_call([
        "/app/velox-server",
        "--addr", "0.0.0.0:8080",
    ])

if __name__ == "__main__":
    app.run()
