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

"""OpenAI-compatible proxy shim: kit -> Groq.

The kit reaches a google-cloud model through MODEL_PROXY_URL /
MODEL_PROXY_KEY and sends model="gpt-oss-120b" (the judge, when used, is
"gpt-oss-120b-judge"). Groq needs model="openai/gpt-oss-120b" and its own
API key, so this tiny stdlib-only proxy listens on port 8080 (127.0.0.1
by default; GROQ_PROXY_HOST=0.0.0.0 in the dev-run workflow, where the
containerised harness reaches it via host.docker.internal), rewrites
the model field of every chat-completions request, and forwards it to
https://api.groq.com/openai/v1/chat/completions with the Groq key.

Why a proxy instead of editing harness.py: the model name comes from the
kit (MODEL_NAME is parsed out of model_api) and the judge suffix comes
from eval/run.py -- both outside this repo. Rewriting at the proxy keeps
harness.py and submission.yaml untouched and works for every model name
the kit can send. The kit never checks the proxy's model name, and the
egress proxy already allows localhost:8080 (the same port llama-server
used), so no kit change is needed.

Rate limits (Groq free tier, read from Groq's docs 2026-11-30): each free
model gets 30 RPM / 1,000 RPD / 8,000 TPM / 200,000 TPD per organisation;
a report dated 2026-12-08 says from 2026-12-14 this drops to 10 RPM /
100 RPD with token caps unchanged (re-verify on the console Limits page
once the key exists). A 13k-token prompt exceeds the 8k TPM, so 429s are
expected on late turns: this proxy retries them (Retry-After, max 3),
and the OpenAI client plus harness.solve() retry again above it. Groq's
automatic prompt caching means the repeated prefix of each turn does not
count toward TPM/TPD -- that is what makes one full dev run fit in the
200k tokens/day cap (see PROGRESS.md Step 9 for the budget).

Env: GROQ_API_KEY (required), GROQ_MODEL (default openai/gpt-oss-120b),
GROQ_BASE_URL (default https://api.groq.com/openai/v1), PORT (default
8080). The key is never printed and never written to a file by this
module; request bodies are never logged either.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import time
import urllib.parse

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# 429 retries at this layer: the OpenAI client (max_retries=5) and the
# harness loop retry again above it, so 3 here is enough -- a 429 that
# survives all three layers is a real quota wall, not a hiccup.
MAX_RETRIES = 3
RETRY_WAITS = (5.0, 15.0, 30.0)
# A gpt-oss-120b reply is capped at 4096 tokens by the harness and Groq
# runs at ~500 tok/s, so a reply takes seconds; 1800 s matches the
# harness client timeout and leaves room for a long Retry-After wait.
UPSTREAM_TIMEOUT = 1800
MAX_WAIT_SEC = 120.0


def _retry_after_seconds(headers: object) -> float | None:
    """Seconds from a Retry-After header, or None when absent/unparseable.

    Accepts the header mapping of an http.client response or anything with
    a .get(). An HTTP-date value is not parsed -- the caller falls back to
    its fixed waits instead.
    """
    get = getattr(headers, "get", None)
    if get is None:
        return None
    value = get("Retry-After") or get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class GroqProxyServer(http.server.ThreadingHTTPServer):
    """HTTP server holding the Groq credentials and target for handlers."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        parsed = urllib.parse.urlsplit(base_url)
        self._scheme = parsed.scheme or "https"
        self._host = parsed.hostname or "api.groq.com"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        super().__init__(address, _ProxyHandler)

    def upstream_path(self) -> str:
        return f"{self._base_path}/chat/completions"

    def _connection(self) -> http.client.HTTPConnection:
        cls = (
            http.client.HTTPSConnection
            if self._scheme == "https"
            else http.client.HTTPConnection
        )
        return cls(self._host, self._port, timeout=UPSTREAM_TIMEOUT)


class _ProxyHandler(http.server.BaseHTTPRequestHandler):
    """One request: rewrite the model, forward to Groq, stream it back."""

    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------
    def log_message(self, fmt: str, *args: object) -> None:  # keep logs quiet
        sys.stderr.write(f"groq-proxy: {self.address_string()} {fmt % args}\n")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    # -- endpoints ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler name
        self.close_connection = True
        if self.path == "/v1/models":
            # Answered locally: no Groq call, no tokens spent. The kit's
            # readiness check only needs the model id to be listed.
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "gpt-oss-120b",
                            "object": "model",
                            "created": 0,
                            "owned_by": "groq",
                        }
                    ],
                },
            )
            return
        if self.path in ("/", "/health"):
            self._send_json(200, {"status": "ok", "model": self.server.model})
            return
        self._send_json(404, {"error": f"unknown path: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler name
        self.close_connection = True
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": f"unknown path: {self.path}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "request body is not valid JSON"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "request body must be a JSON object"})
            return
        original_model = body.get("model")
        body["model"] = self.server.model
        stream = body.get("stream") is True
        data = json.dumps(body).encode()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.server.api_key}",
            "Accept": self.headers.get("Accept", "application/json"),
        }
        try:
            status, resp_headers, resp = self._forward_with_retry(headers, data)
        except (OSError, http.client.HTTPException) as exc:
            # Upstream unreachable after retries: 502 is retryable for the
            # OpenAI client and the harness loop above this proxy.
            sys.stderr.write(f"groq-proxy: upstream error: {exc}\n")
            self._send_json(502, {"error": f"upstream error: {exc}"})
            return
        sys.stderr.write(
            "groq-proxy: POST /v1/chat/completions "
            f"model={original_model!r}->{self.server.model!r} "
            f"status={status} stream={stream}\n"
        )
        content_type = resp_headers.get("Content-Type", "application/json")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        if stream:
            # Stream chunk by chunk; the connection close delimits the body
            # (no Content-Length), which httpx/urllib both accept. A 429
            # can only arrive before the first byte, so no retry is
            # possible -- or needed -- once streaming has started.
            self.end_headers()
            try:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                resp.close()
        else:
            payload = resp.read()
            resp.close()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    # -- upstream ----------------------------------------------------------
    def _forward_with_retry(
        self, headers: dict[str, str], data: bytes
    ) -> tuple[int, object, http.client.HTTPResponse]:
        """POST to Groq, retrying 429s (and only 429s) up to MAX_RETRIES.

        Returns (status, headers, response). The caller owns the response:
        it must read or close it. A 429 that survives all retries is
        returned as-is so the client above sees a real 429.
        """
        for attempt in range(MAX_RETRIES + 1):
            conn = self.server._connection()
            try:
                conn.request("POST", self.server.upstream_path(), body=data, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                conn.close()
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAITS[attempt])
                    continue
                raise
            if resp.status != 429 or attempt == MAX_RETRIES:
                return resp.status, resp.headers, resp
            wait = _retry_after_seconds(resp.headers)
            if wait is None:
                wait = RETRY_WAITS[attempt]
            resp.read()  # drain so the connection can close cleanly
            resp.close()
            conn.close()
            wait = min(wait, MAX_WAIT_SEC)
            sys.stderr.write(
                f"groq-proxy: 429 from Groq, attempt {attempt + 1}/{MAX_RETRIES + 1}, "
                f"waiting {wait:.0f}s\n"
            )
            time.sleep(wait)
        # Unreachable: the loop either returns or raises.
        raise AssertionError("unreachable")  # pragma: no cover


def run_server(
    host: str,
    port: int,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
) -> GroqProxyServer:
    """Build (but do not start) a proxy server; the caller serves it."""
    return GroqProxyServer((host, port), api_key, base_url, model)


def main() -> int:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        sys.stderr.write(
            "groq-proxy: GROQ_API_KEY is not set; get a free key at "
            "console.groq.com and set it as the GROQ_API_KEY secret.\n"
        )
        return 1
    # Default loopback for local use. When the caller runs in a container
    # (the dev-run workflow), GROQ_PROXY_HOST must be 0.0.0.0: the kit
    # rewrites MODEL_PROXY_URL's localhost to host.docker.internal, which
    # resolves to the host bridge IP, and a 127.0.0.1 listener never sees
    # those connections (dev-run #9: "could not connect to
    # host.docker.internal:8080", zero agent calls reached the proxy).
    host = os.environ.get("GROQ_PROXY_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8080"))
    model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
    base_url = os.environ.get("GROQ_BASE_URL", DEFAULT_BASE_URL)
    server = run_server(host, port, api_key, base_url, model)
    sys.stderr.write(
        f"groq-proxy: listening on {host}:{port}, model {model}, "
        f"upstream {urllib.parse.urlsplit(base_url).hostname}\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
