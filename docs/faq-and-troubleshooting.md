# FAQ and troubleshooting

Common questions for velox-serve, the Rust and CUDA LLM inference server with paged KV cache, continuous batching, speculative decoding, an OpenAI compatible API and Prometheus metrics.

## FAQ

### Which clients can call the API?

Clients that speak the OpenAI compatible API shape should work with the documented base URL and model name. Check the model name returned by the server before debugging client code.

### Why use continuous batching?

It lets new requests join work already in progress, which can improve GPU use under mixed request lengths. Compare latency and throughput with your own prompt mix before tuning batch limits.

### What does speculative decoding change?

It can reduce latency when draft tokens are accepted often. If acceptance is low for a model or prompt style, the extra work may not help.

### Where should I look for health and performance data?

Use the server logs for startup and request errors, and Prometheus metrics for request rates, latency and cache behaviour over time.

## Troubleshooting

### The server fails to start or cannot see the GPU

Confirm the CUDA driver and toolkit match the build, check that the process can access the GPU, and read the first startup error. Test with a small model before loading the full configuration.

### Requests return model or route errors

Verify the base URL, endpoint path and model name. Send one minimal request with curl or an equivalent tool to separate client issues from server issues.

### The server runs out of GPU memory

Reduce context length, batch size or KV cache allocation, and check whether another process is holding GPU memory. Note the model, precision and longest prompt in any report.

### Throughput is lower than expected

Compare prompt length, output length, batching settings and speculative decoding acceptance. Use metrics from a steady load period rather than the first seconds after startup.

### Streaming responses stop early

Check client timeouts, proxy buffering and server logs for the request. Test the same prompt without streaming to see whether generation itself completes.

## Reporting a problem

Include the commit, GPU model, driver and CUDA versions, model name, server configuration with secrets removed, a minimal request, expected result, actual result and relevant log lines.
