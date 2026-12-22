# velox-serve Security Model

## Threats and controls

| Threat | Control | Status |
|---|---|---|
| API abuse / GPU DoS | Scoped bearer auth + per-tenant token-bucket rate limit in axum middleware | Planned |
| VRAM OOM attacks | Hard caps on `max_tokens`, prompt length, and per-tenant KV pages | Planned |
| Tampered model weights | SHA-256 checksum manifest checked at boot; no pickle formats | Planned |
| Supply chain | `cargo audit` + `cargo auditable` + Trivy image scan in CI | In CI workflow |

## Current state

- No secrets in the repo. Settings are passed as flags or environment variables.
- CORS is currently open (`Any`) for local UI development. Restrict origins
  before any public deploy.
- `POST /generate` has no auth yet. Do not expose it to the internet.

## Reporting

Open a private GitHub security advisory for vulnerabilities. Do not post
details in a public issue.
