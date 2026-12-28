# API error handling guide

VeloxServe returns JSON errors for common request problems. Client code should branch on the HTTP status code first, then show or log the error detail.

## Status codes to handle

| Status | Meaning | Suggested client action |
| --- | --- | --- |
| 400 | Invalid request body or validation failure | Fix the request fields and do not retry unchanged |
| 401 | Missing or invalid API key | Check the Authorization header and the configured key |
| 429 | Rate limit exceeded | Wait before retrying and reduce request frequency |

## Practical rules

- Send `Authorization: Bearer <api_key>` on `POST /v1/chat/completions` and `GET /metrics`. `/` and `/health` are public.
- Treat a 400 response as a caller bug. Log the validation detail during development, but show a short message to end users.
- Treat a 401 response as a configuration problem. Do not keep retrying with the same key.
- For a 429 response, use a delay with jitter and a small retry limit so clients do not add load while the limiter is active.
- Check `GET /health` when errors start suddenly, and review `GET /metrics` for request counts, error counts, and rate limit hits.

## Logging checklist

Record the route, status code, model name when relevant, and a client side request identifier. Never log the full API key.
