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

Rate limits (Groq free tier): each free model got 30 RPM / 1,000 RPD /
8,000 TPM / 200,000 TPD per organisation; Groq's 2026-12-01 email
("GroqCloud rate limit update effective December 14", reported by
several independent trackers and re-checked 2026-12-13) cuts this from
2026-12-14 to 10 RPM / 100 RPD with token caps unchanged. That makes
the request count, not just tokens, a budget. Run #13 is the evidence
for how NOT to handle it: three retry layers (this proxy, the OpenAI
client, harness.solve()) each retried 429s, the proxy alone waited
10,246 s across 124 waits -- the tail was the daily token cap, whose
Retry-After is hours, capped here at 120 s and retried anyway -- and
the run was killed by the workflow step timeout with nothing exported.
So this proxy no longer retries ANYTHING: a 429 (or a connection
error, as 502) goes straight back to the harness with Groq's
Retry-After header forwarded, and harness.solve() is the single retry
owner -- it knows the session deadline, the attempt budget and the
difference between a per-minute window (Retry-After under ~3 min:
wait and retry) and a dead daily quota (Retry-After in hours: stop
gracefully and export the checkpoint). One harness attempt is now
exactly one upstream attempt is exactly one request against the
100/day cap. As a backstop this proxy still counts every upstream
attempt -- the workflow's preflight probe included -- against
GROQ_REQUEST_BUDGET (default 85, leaving headroom inside the 100/day
cap; 0 disables) and then refuses locally with a non-retryable 400,
which the harness turns into the same graceful stop. Groq's
automatic prompt caching means the repeated prefix of each turn may
not count toward TPM/TPD, but runs #10/#13 showed cached=0 often
enough that nothing here relies on it (see PROGRESS.md Steps 9-15).

Env: GROQ_API_KEY (required), GROQ_MODEL (default openai/gpt-oss-120b),
GROQ_BASE_URL (default https://api.groq.com/openai/v1),
GROQ_REQUEST_BUDGET (default 85 upstream attempts, 0 = unlimited),
PORT (default 8080). The key is never printed and never written to a
file by this module; request bodies are never logged either.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import threading
import urllib.parse

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# No retries at this layer, ever (run #13: proxy retries capped a
# hours-long daily-quota Retry-After at 120 s and burned requests and
# wall time until the step timeout killed the run). harness.solve()
# is the single retry owner; this proxy forwards the status and the
# Retry-After header and lets it decide.
# A gpt-oss-120b reply is capped by the harness and Groq runs at
# ~500 tok/s, so a reply takes seconds; 1800 s matches the harness
# client timeout. The harness bounds each call with its own deadline
# on top of this, so a hung upstream cannot block the session clock.
UPSTREAM_TIMEOUT = 1800
# Upstream attempts allowed per proxy lifetime (one dev run): the
# harness hard-stops at 78 attempts plus one summary call and the
# workflow probe takes at most 3, so 85 covers a full run with
# margin while staying inside Groq's post-2026-12-14 free cap of
# 100 requests/day/model. Backstop only -- the harness budgets
# itself well under this.
DEFAULT_REQUEST_BUDGET = 85


class RequestBudgetExhausted(Exception):
    """The local upstream-request budget for this run is spent."""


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
        request_budget: int = DEFAULT_REQUEST_BUDGET,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.request_budget = request_budget
        self.requests_used = 0
        self._budget_lock = threading.Lock()
        parsed = urllib.parse.urlsplit(base_url)
        self._scheme = parsed.scheme or "https"
        self._host = parsed.hostname or "api.groq.com"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        super().__init__(address, _ProxyHandler)

    def upstream_path(self) -> str:
        return f"{self._base_path}/chat/completions"

    def claim_upstream_request(self) -> None:
        """Count one upstream attempt; raise once the budget is spent.

        Every attempt counts, probe included: after 2026-12-14 Groq's
        free tier allows only 100 requests/day/model, and a retry
        storm (run #12: 223 rate-limit waits, run #13: 124) must not
        be able to spend the whole day before the harness gives up.
        """
        with self._budget_lock:
            if (
                self.request_budget > 0
                and self.requests_used >= self.request_budget
            ):
                raise RequestBudgetExhausted(
                    f"groq request budget exhausted: "
                    f"{self.requests_used}/{self.request_budget} upstream "
                    f"attempts used this run"
                )
            self.requests_used += 1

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
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": self.server.model,
                    "requests_used": self.server.requests_used,
                    "request_budget": self.server.request_budget,
                },
            )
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
            status, resp_headers, resp = self._forward(headers, data)
        except RequestBudgetExhausted as exc:
            # Deliberately a 400, not a 429: the harness recognises
            # request_budget_exhausted and stops gracefully (summary
            # from whatever is on disk) instead of retrying, and the
            # workflow exports the checkpoint deliverable instead of
            # burning the rest of the day's request cap.
            sys.stderr.write(f"groq-proxy: {exc}\n")
            self._send_json(
                400,
                {
                    "error": {
                        "message": str(exc),
                        "type": "request_budget_exhausted",
                    }
                },
            )
            return
        except (OSError, http.client.HTTPException) as exc:
            # Upstream unreachable: 502, no retry here -- the harness
            # owns retries and decides with its deadline in view.
            sys.stderr.write(f"groq-proxy: upstream error: {exc}\n")
            self._send_json(502, {"error": f"upstream error: {exc}"})
            return
        sys.stderr.write(
            "groq-proxy: POST /v1/chat/completions "
            f"model={original_model!r}->{self.server.model!r} "
            f"status={status} stream={stream} "
            f"requests={self.server.requests_used}/"
            f"{self.server.request_budget}\n"
        )
        content_type = resp_headers.get("Content-Type", "application/json")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        # Forward Retry-After: the harness is the single retry owner
        # and needs Groq's own wait to tell a per-minute window from
        # a dead daily quota (run #13's tail Retry-After was hours).
        retry_after = resp_headers.get("Retry-After")
        if retry_after:
            self.send_header("Retry-After", retry_after)
        self.send_header("Connection", "close")
        if stream:
            # Stream chunk by chunk; the connection close delimits the body
            # (no Content-Length), which httpx/urllib both accept. A 429
            # arrives before the first byte and is passed through as-is:
            # retrying it is the harness's call, with its deadline in view.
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
    def _forward(
        self, headers: dict[str, str], data: bytes
    ) -> tuple[int, object, http.client.HTTPResponse]:
        """POST to Groq exactly once; never retry here (run #13).

        Returns (status, headers, response). The caller owns the
        response: it must read or close it. A 429 is returned as-is
        with its Retry-After header; whether waiting is worthwhile
        is the harness's decision, made with the session deadline
        and attempt budget in view -- this proxy knows neither, and
        its old capped-at-120 s retries turned a dead daily quota
        into hours of burned requests.
        """
        self.server.claim_upstream_request()
        conn = self.server._connection()
        try:
            conn.request("POST", self.server.upstream_path(), body=data, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException):
            conn.close()
            raise
        return resp.status, resp.headers, resp


def run_server(
    host: str,
    port: int,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    request_budget: int = DEFAULT_REQUEST_BUDGET,
) -> GroqProxyServer:
    """Build (but do not start) a proxy server; the caller serves it."""
    return GroqProxyServer(
        (host, port), api_key, base_url, model, request_budget
    )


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
    request_budget = int(
        os.environ.get("GROQ_REQUEST_BUDGET", str(DEFAULT_REQUEST_BUDGET))
    )
    server = run_server(host, port, api_key, base_url, model, request_budget)
    sys.stderr.write(
        f"groq-proxy: listening on {host}:{port}, model {model}, "
        f"upstream {urllib.parse.urlsplit(base_url).hostname}, "
        f"request budget {request_budget}\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
