"""Run with python3 -m unittest discover -s benchmarks -p test_stress.py."""

import io
import json
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import stress


def frame(delta, finish=None):
    choice = {"delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}, ensure_ascii=False).encode() + b"\r\n\r\n"


ROLE = frame({"role": "assistant"})
TOKEN = frame({"role": "assistant", "content": "猫"})
FINISH = frame({}, "stop")
DONE = b"data: [DONE]\r\n\r\n"


class StreamTest(unittest.TestCase):
    def test_first_data_first_text_and_count(self):
        body = (b": ping\n\n" + ROLE + frame({"content": ""})
                + frame({"content": "猫"}) + FINISH + DONE)
        with patch("stress.time.perf_counter", side_effect=range(1, 13)):
            sample = stress.consume(io.BytesIO(body), 0, 20)
        self.assertEqual(sample, stress.Sample(0, 12, 4, 8, 2))

    def test_multiline_data_and_whitespace_token(self):
        data = frame({"content": " "}).replace(b'{"choices": ', b'{"choices":\ndata: ')
        sample = stress.consume(io.BytesIO(data + FINISH + DONE), stress.time.perf_counter(), 5)
        self.assertEqual(sample.tokens, 1)
        self.assertEqual(sample.first_text, sample.ttft)

    def test_empty_completion(self):
        with patch("stress.time.perf_counter", return_value=1):
            self.assertEqual(stress.consume(io.BytesIO(FINISH + DONE), 0, 2),
                             stress.Sample(0, 1, 1, None, 0))

    def test_reject_bad_or_incomplete_streams(self):
        for body in (b"", TOKEN, TOKEN + DONE, TOKEN + FINISH, FINISH + TOKEN + DONE,
                     TOKEN + FINISH + DONE[:-2],
                     b"data: {}\n\n", b'data: {"error":{}}\n\n', b"data: !\n\n",
                     b"data: \xff\n\n", frame({"content": 7}) + FINISH + DONE):
            with self.subTest(body=body), self.assertRaises((stress.StreamError, ValueError)):
                stress.consume(io.BytesIO(body), stress.time.perf_counter(), 5)

    def test_heartbeats_do_not_extend_deadline(self):
        with patch("stress.time.perf_counter", side_effect=range(1, 10)):
            with self.assertRaises(TimeoutError):
                stress.consume(io.BytesIO(b": ping\n\n" + TOKEN + FINISH + DONE), 0, 2)

    def test_success_only_statistics(self):
        self.assertEqual(stress.percentiles([n / 1000 for n in range(16, 0, -1)]),
                         "p50=8.00ms p99=16.00ms")
        results = [stress.Sample(0, 1, .1, .1, 2), stress.Sample(0, 2, .2, .3, 8),
                   stress.Sample(1, 4, error="timeout")]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            self.assertEqual(stress.report(results), 1)
        self.assertIn("success=2 errors=1 wall=4.000s", out.getvalue())
        self.assertIn("tokens=10 zero_output=0 mean tok/s=3.00", out.getvalue())


class CommandTest(unittest.TestCase):
    def run_wave(self, replies, *options):
        prompts = set()
        gate = threading.Barrier(len(replies))

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if (self.path != "/v1/chat/completions" or not body["stream"]
                        or body["max_tokens"] != 1 or self.headers["Authorization"] != "Bearer demo"):
                    self.send_error(400)
                    return
                prompts.add(body["messages"][0]["content"])
                status, data = replies[gate.wait(timeout=5)]
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # A one-byte HTTP chunk splits the data prefix and UTF-8 sequence.
                self.wfile.write(b"".join(b"1\r\n%c\r\n" % byte for byte in data) + b"0\r\n\r\n")

        class Server(ThreadingHTTPServer):
            request_queue_size = 32

        with Server(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                result = subprocess.run([
                    sys.executable, str(Path(__file__).with_name("stress.py")),
                    "--url", f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    "--max-tokens", "1", "--api-key", "demo", *options,
                ], capture_output=True, text=True, timeout=10)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(len(prompts), len(replies))
        self.assertNotIn("demo", result.stdout + result.stderr)
        return result

    def test_concurrent_and_fragmented(self):
        result = self.run_wave([(200, TOKEN + FINISH + DONE)] * 16)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("success=16 errors=0", result.stdout)
        self.assertIn("tokens=16 ", result.stdout)

    def test_partial_and_total_failure(self):
        failures = [(429, b""), (200, TOKEN)]
        for good in (0, 1):
            replies = failures + [(200, TOKEN + FINISH + DONE)] * good
            result = self.run_wave(replies, "--clients", str(len(replies)))
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"success={good} errors=2", result.stdout)
            self.assertIn(f"tokens={good} ", result.stdout)
            self.assertIn("HTTP 429", result.stderr)
            self.assertIn("missing [DONE]", result.stderr)
            if not good:
                self.assertIn("TTFT p50=N/A p99=N/A", result.stdout)
                self.assertIn("mean tok/s=N/A", result.stdout)
