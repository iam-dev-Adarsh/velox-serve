# FAQ and troubleshooting

Common questions for velox-serve, the Rust and CUDA LLM inference server with paged KV cache, continuous batching, speculative decoding, an OpenAI compatible API and Prometheus metrics.

## Quick checks with curl

The server listens on `127.0.0.1:8080` by default. This first check needs no API key, because `/health` is public:

```bash
curl http://127.0.0.1:8080/health
```

A healthy server replies with a small JSON body saying the status is ok and whether the model has finished loading.

Then try a chat completion:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "velox",
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
    "max_tokens": 64
  }'
```

If you have turned auth on (see the 401 section below), add `-H 'Authorization: Bearer sk-your-key'` with one of your keys. Without auth configured, that header is not needed.

## FAQ

### Which clients can call the API?

Clients that speak the OpenAI compatible API shape should work against `POST /v1/chat/completions`. There is no `/v1/models` route, so do not point a client at one and expect a model list back. The `model` field in your request is not checked against a list either. Whatever name you send is echoed back in the response, so use the name you passed in the request when you are reading responses or logs, rather than looking for a name the server reports.

### Why use continuous batching?

It lets new requests join work already in progress, which can improve GPU use under mixed request lengths. The batch size is a fixed constant in the server rather than a setting you tune, and at most 16 sequences run at once, with further requests waiting in the queue. Compare latency and throughput with your own prompt mix before assuming batching is the bottleneck.

### What does speculative decoding change?

It can reduce latency when draft tokens are accepted often. If acceptance is low for a model or prompt style, the extra work may not help.

### Where should I look for health and performance data?

Use `/health` for a quick liveness check, the server logs for startup and request errors, and Prometheus metrics at `/metrics` for request rates, latency and cache behaviour over time.

## Troubleshooting

### I get 401 Unauthorized

Auth is off until you turn it on. Set `VELOX_API_KEYS` before starting the server, as a comma separated list of `tenant:key` pairs, for example `VELOX_API_KEYS=alice:sk-alice-key,bob:sk-bob-key`. Clients then send their key as a Bearer token:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer sk-alice-key' \
  -d '{"model": "velox", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16}'
```

A 401 means the header was missing or the key did not match any configured key. Check that the client is sending `Authorization: Bearer <key>` with the key part only, not the `tenant:key` pair, and that the server was restarted after `VELOX_API_KEYS` changed. `/health` stays public either way, so a working health check does not prove your key is right.

### I get 429 Too Many Requests

You are being rate limited. The response includes a `Retry-After` header saying how many seconds to wait, so back off for at least that long and then retry, ideally with a bit of jitter so clients do not all come back at once. If you hit this constantly, slow the client down or spread requests out rather than retrying in a tight loop, which just keeps the limit tripped.

### I get 400 with `context_length_exceeded`

Your prompt plus the requested output is too long. Each request is limited to 2048 tokens in total, counting both the prompt and `max_tokens`. Shorten the prompt, trim earlier messages from the conversation, or lower `max_tokens`, then send it again. Lowering `max_tokens` is the quickest check, because it tells you straight away whether the prompt itself fits.

### The server fails to start or cannot see the GPU

Confirm the CUDA driver and toolkit match the build, check that the process can access the GPU, and read the first startup error. Test with a small model before loading the full configuration.

### Requests return route errors

Check the base URL and endpoint path first. The routes are `GET /health`, `POST /v1/chat/completions` and `GET /metrics`. There is no `/v1/models` route, and the model name is whatever you send in the request, echoed back in the response. Send the minimal curl request above to separate client issues from server issues.

### The server runs out of GPU memory

There is no context length, batch size or KV cache size setting to turn down. The 2048 token limit per request, the batch size and the KV cache pool are fixed constants, and at most 16 sequences run at once. What you can control is the load you send: keep prompts and `max_tokens` shorter, send fewer requests at the same time so fewer sequences are running together, and check whether another process is holding GPU memory. If it still runs out of memory with a single short request, that is worth reporting with your GPU model and the model you loaded.

### Throughput is lower than expected

Compare prompt length, output length and speculative decoding acceptance, and check whether requests are queueing behind the 16 running sequences. Use metrics to find whether the bottleneck is queueing, prefill or decode.

### Streaming responses stop early

Check client timeouts, proxy buffering and server logs for the request. Test the same prompt without streaming to isolate the problem.

## Reporting a problem

Include the commit, GPU model, driver and CUDA versions, the model name you sent in the request, server configuration with secrets removed, and a minimal request that reproduces the issue. Never paste a real API key from `VELOX_API_KEYS` into a report.
