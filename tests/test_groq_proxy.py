# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for groq_proxy.py. Stdlib only, no network, no key.

A fake Groq server (local HTTP) records what the proxy forwards, so the
model rewrite, judge-suffix rewrite, 429 passthrough (the proxy retries
nothing -- run #13), request-budget backstop and SSE passthrough can be
verified without a real Groq key or any outbound call.

Run:  python3 tests/test_groq_proxy.py -v
"""

import http.client
import http.server
import json
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import groq_proxy  # noqa: E402


def _sse_chunk(content: str) -> bytes:
    payload = {"choices": [{"delta": {"content": content}, "finish_reason": None}]}
    return f"data: {json.dumps(payload)}\n\n".encode()


class FakeGroqHandler(http.server.BaseHTTPRequestHandler):
    """Records requests; behaviour is set on the server object."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # keep tests quiet
        pass

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler name
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = {}
        self.server.requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        mode = self.server.mode
        if mode == "always-429":
            self._reply(429, b'{"error": {"message": "rate limit"}}',
                        {"Retry-After": "0"})
            return
        if mode == "429-then-ok":
            seen = len(self.server.requests)
            if seen <= 2:
                self._reply(429, b'{"error": {"message": "rate limit"}}',
                            {"Retry-After": "0"})
                return
        chunks = [_sse_chunk("Hello "), _sse_chunk("world"), b"data: [DONE]\n\n"]
        payload = b"".join(chunks)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True

    def _reply(self, status: int, body: bytes, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True


class FakeGroqServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.mode = "ok"
        super().__init__(("127.0.0.1", 0), FakeGroqHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


def _post(url: str, body: dict) -> tuple[int, bytes]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class GroqProxyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeGroqServer()
        self._fake_thread = threading.Thread(
            target=self.fake.serve_forever, daemon=True
        )
        self._fake_thread.start()
        self.proxy = groq_proxy.run_server(
            "127.0.0.1",
            0,
            api_key="test-key",
            base_url=self.fake.url,
            model="openai/gpt-oss-120b",
        )
        self._proxy_thread = threading.Thread(
            target=self.proxy.serve_forever, daemon=True
        )
        self._proxy_thread.start()
        self.proxy_url = (
            f"http://127.0.0.1:{self.proxy.server_address[1]}/v1/chat/completions"
        )

    def tearDown(self) -> None:
        self.proxy.shutdown()
        self.proxy.server_close()
        self.fake.shutdown()
        self.fake.server_close()

    def test_rewrites_model_name_and_auth(self) -> None:
        """harness sends model=gpt-oss-120b; Groq must see openai/gpt-oss-120b."""
        status, body = _post(
            self.proxy_url,
            {"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        # Fake Groq answers with SSE chunks even for non-stream requests;
        # the proxy must pass them through untouched.
        self.assertIn(b"Hello ", body)
        self.assertIn(b"world", body)
        self.assertEqual(len(self.fake.requests), 1)
        seen = self.fake.requests[0]
        self.assertEqual(seen["body"]["model"], "openai/gpt-oss-120b")
        self.assertEqual(seen["auth"], "Bearer test-key")
        self.assertEqual(seen["path"], "/v1/chat/completions")

    def test_rewrites_judge_suffix(self) -> None:
        """The kit asks the judge as <model>-judge; same Groq model serves it."""
        status, _ = _post(
            self.proxy_url,
            {"model": "gpt-oss-120b-judge", "messages": [{"role": "user", "content": "grade"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.fake.requests[0]["body"]["model"], "openai/gpt-oss-120b")

    def test_streaming_passthrough_in_order(self) -> None:
        """SSE chunks must arrive in order, unmodified, as a stream."""
        status, body = _post(
            self.proxy_url,
            {
                "model": "gpt-oss-120b",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            body,
            _sse_chunk("Hello ") + _sse_chunk("world") + b"data: [DONE]\n\n",
        )

    def test_429_passed_through_without_retry(self) -> None:
        """A 429 goes straight back, Retry-After forwarded, 1 upstream call.

        Run #13: proxy retries capped a hours-long daily-quota
        Retry-After at 120 s and burned requests until the step
        timeout killed the run. The harness is the single retry
        owner now; the proxy must not amplify attempts.
        """
        self.fake.mode = "429-then-ok"
        req = urllib.request.Request(
            self.proxy_url,
            data=json.dumps(
                {"model": "gpt-oss-120b",
                 "messages": [{"role": "user", "content": "hi"}]}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 429)
        # Groq's own wait reaches the harness unmodified.
        self.assertEqual(ctx.exception.headers.get("Retry-After"), "0")
        self.assertEqual(len(self.fake.requests), 1)

    def test_request_budget_counts_attempts_and_stops(self) -> None:
        """Budget of 2 against always-429: 2 upstream calls, then local 400.

        Post-2026-12-14 Groq allows 100 requests/day/model; every
        attempt must count against the budget, and exhaustion must be
        a recognisable 400 so the harness stops gracefully instead of
        looping. The proxy itself never retries, so each post here is
        exactly one upstream attempt.
        """
        self.fake.mode = "always-429"
        self.proxy.request_budget = 2
        for _ in range(2):
            status, _ = _post(
                self.proxy_url,
                {"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 429)
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(self.proxy.requests_used, 2)
        # A further request is refused locally, no upstream call.
        status, body = _post(
            self.proxy_url,
            {"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 400)
        self.assertIn(b"request_budget_exhausted", body)
        self.assertEqual(len(self.fake.requests), 2)

    def test_request_budget_zero_is_unlimited(self) -> None:
        self.proxy.request_budget = 0
        for _ in range(3):
            self.proxy.claim_upstream_request()
        self.assertEqual(self.proxy.requests_used, 3)

    def test_models_endpoint_is_local(self) -> None:
        """GET /v1/models is answered by the proxy itself, no Groq call."""
        with urllib.request.urlopen(
            self.proxy_url.replace("/chat/completions", "/models"), timeout=10
        ) as resp:
            payload = json.load(resp)
        self.assertEqual(resp.status, 200)
        self.assertEqual(
            [m["id"] for m in payload["data"]], ["gpt-oss-120b"]
        )
        self.assertEqual(self.fake.requests, [])

    def test_unknown_path_404_without_upstream_call(self) -> None:
        status, _ = _post(
            self.proxy_url.replace("/chat/completions", "/embeddings"),
            {"model": "gpt-oss-120b"},
        )
        self.assertEqual(status, 404)
        self.assertEqual(self.fake.requests, [])

    def test_invalid_json_400(self) -> None:
        req = urllib.request.Request(
            self.proxy_url,
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)
        self.assertEqual(self.fake.requests, [])


class BindTests(unittest.TestCase):
    """Regression for dev-run #9: the harness runs in a container and
    reaches the proxy via host.docker.internal (the host bridge IP), so
    the workflow binds 0.0.0.0. A 127.0.0.1 bind must refuse non-loopback
    connections; a 0.0.0.0 bind must accept them."""

    def _non_loopback_ip(self) -> str:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))  # no packet sent; picks the iface
            ip = sock.getsockname()[0]
        except OSError:
            self.skipTest("no non-loopback interface available")
        finally:
            sock.close()
        if ip.startswith("127."):
            self.skipTest("only loopback interface available")
        return ip

    def _serve(self, host: str) -> groq_proxy.GroqProxyServer:
        proxy = groq_proxy.run_server(
            host,
            0,
            api_key="test-key",
            base_url="http://127.0.0.1:1/v1",  # /v1/models never goes upstream
            model="openai/gpt-oss-120b",
        )
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        return proxy

    def _get_models(self, ip: str, port: int) -> int:
        url = f"http://{ip}:{port}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return resp.status
        except http.client.BadStatusLine as exc:
            # Some sandboxes intercept TCP to non-loopback addresses with a
            # policy banner instead of routing it; bind behaviour cannot
            # be observed there. Skip rather than fail.
            if "Other TCP connections" in str(exc):
                self.skipTest("sandbox intercepts non-loopback TCP")
            raise

    def test_wildcard_bind_reachable_off_loopback(self) -> None:
        ip = self._non_loopback_ip()
        proxy = self._serve("0.0.0.0")
        self.assertEqual(self._get_models(ip, proxy.server_address[1]), 200)

    def test_loopback_bind_refuses_off_loopback(self) -> None:
        ip = self._non_loopback_ip()
        proxy = self._serve("127.0.0.1")
        with self.assertRaises(urllib.error.URLError):
            self._get_models(ip, proxy.server_address[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
