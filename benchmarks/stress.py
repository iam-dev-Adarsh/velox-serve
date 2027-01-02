"""Run one concurrent wave of streaming chat requests against velox-serve."""

import argparse
import http.client
import json
import math
import socket
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit


@dataclass
class Sample:
    start: float
    end: float
    ttft: Optional[float] = None
    first_text: Optional[float] = None
    tokens: int = 0
    error: Optional[str] = None


class StreamError(Exception):
    pass


def events(response, deadline):
    # HTTP chunks can split a line (even inside a UTF-8 character).
    lines = []
    for line in response:
        now = time.perf_counter()
        if now >= deadline:
            raise TimeoutError
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            lines.append(line[5:].removeprefix(b" "))
        elif not line and lines:
            yield now, b"\n".join(lines).decode("utf-8")
            lines.clear()


def consume(response, start, timeout):
    first = text = None
    tokens = 0
    finished = False
    for now, data in events(response, start + timeout):
        if data == "[DONE]":
            if not finished:
                raise StreamError("missing finish")
            return Sample(start, now, first, text, tokens)
        if finished:
            raise StreamError("data after finish")
        obj = json.loads(data)
        if not isinstance(obj, dict) or "error" in obj:
            raise StreamError("stream error")
        choices = obj.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise StreamError("bad choices")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
            raise StreamError("bad delta")
        if first is None:
            first = now - start
        delta = choice["delta"]
        reason = choice.get("finish_reason")
        if reason is not None:
            if reason not in ("stop", "length") or delta:
                raise StreamError("bad finish")
            finished = True
        elif "content" in delta:
            # velox sends one content delta per Token, even for empty decodes.
            if not isinstance(delta["content"], str):
                raise StreamError("bad content")
            tokens += 1
            if text is None and delta["content"]:
                text = now - start
        elif delta.get("role") != "assistant":
            raise StreamError("missing content")
    raise StreamError("missing [DONE]")


def request(args, gate, index):
    url = args.url
    client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    body = json.dumps({
        "model": "test",
        "stream": True,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": f"Tell a short story about the number {index}."}],
    })
    path = url.path or "/"
    if url.query:
        path += "?" + url.query
    gate.wait(timeout=10)
    start = time.perf_counter()
    try:
        with closing(client(url.hostname, url.port, timeout=args.timeout)) as conn:
            conn.request("POST", path, body, headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise StreamError(f"HTTP {response.status}")
                if response.headers.get_content_type() != "text/event-stream":
                    raise StreamError("expected text/event-stream")
                return consume(response, start, args.timeout)
    except StreamError as exc:
        error = str(exc)
    except (TimeoutError, socket.timeout):
        error = "timeout"
    except (OSError, http.client.HTTPException, ValueError, OverflowError) as exc:
        error = type(exc).__name__
    return Sample(start, time.perf_counter(), error=error)


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return "p50=N/A p99=N/A"
    return " ".join(
        f"p{p}={1000 * ordered[math.ceil(p * len(ordered) / 100) - 1]:.2f}ms"
        for p in (50, 99)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=urlsplit, default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--api-key")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=120, help="seconds per request")
    args = parser.parse_args()
    if args.clients < 1 or args.max_tokens < 1 or not 0 < args.timeout < math.inf:
        parser.error("clients, max-tokens and timeout must be positive and finite")
    if (args.url.scheme not in ("http", "https") or not args.url.hostname
            or args.url.username is not None or args.url.fragment):
        parser.error("pass a full HTTP(S) endpoint without credentials")
    try:
        if args.url.port == 0:
            parser.error("invalid endpoint port")
    except ValueError as exc:
        parser.error(str(exc))
    gate = threading.Barrier(args.clients)
    with ThreadPoolExecutor(args.clients) as pool:
        results = list(pool.map(lambda i: request(args, gate, i), range(args.clients)))
    return report(results)


def report(results):
    samples = [r for r in results if r.error is None]
    errors = Counter(r.error for r in results if r.error)
    elapsed = max(r.end for r in results) - min(r.start for r in results)
    texts = [s.first_text for s in samples if s.first_text is not None]
    print(f"clients={len(results)} success={len(samples)} "
          f"errors={sum(errors.values())} wall={elapsed:.3f}s")
    print("TTFT", percentiles([s.ttft for s in samples]))
    print(f"first text n={len(texts)}", percentiles(texts))
    mean = statistics.mean(s.tokens / (s.end - s.start) for s in samples) if samples else None
    rate = f"{mean:.2f}" if mean is not None else "N/A"
    zero = sum(s.tokens == 0 for s in samples)
    print(f"tokens={sum(s.tokens for s in samples)} zero_output={zero} mean tok/s={rate}")
    for reason, count in errors.items():
        print(f"{count} x {reason}", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
