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

"""Serve-protocol (v1) client for the PLE agent harness.

Original implementation written for this entry from the public protocol
specification (docs/protocol.md in google-research/ple). It speaks the same
wire format as the official samples -- one JSON object per UTF-8 text frame,
at most 16 MiB -- but shares no code with the upstream ``taskbridge.py``.

Design notes
------------
* A :class:`Session` talks to a *transport*, any object with async
  ``send(str)`` / ``recv() -> str`` methods. The real transport wraps a
  ``websockets`` connection (see :func:`serve_forever`); the smoke test
  supplies an in-memory fake transport, so the protocol logic can be
  exercised with no network, no Docker and no model.
* Requests carry an id chosen by the harness. At most 8 may run at once;
  one-way messages (``log`` / ``usage`` / ``done`` / ``error``) take no slot.
* The model is only ever reached through the egress proxy's environment
  variables (``OPENAI_BASE_URL`` / ``OPENAI_API_KEY`` and friends, set by the
  evaluator). This module never opens any other outbound connection, never
  searches the web, and never reads a key from the repository.
* ``http`` requests are refused unless the URL sits under one of the task's
  declared ``mcp_servers`` -- the evaluator would refuse them anyway, and
  failing early keeps malformed frames out of the 20-per-task budget.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from typing import Any

MAX_FRAME_BYTES = 16 * 2**20
MAX_REQUESTS_IN_FLIGHT = 8
MAX_WRITE_BYTES = 10 * 2**20
CANCEL_GRACE_SEC = 10.0


class TaskError(Exception):
    """A request failed inside the task container (``ok: false``)."""


class Cancelled(Exception):
    """The evaluator cancelled the task (timeout or explicit cancel)."""


def _frame(message: dict[str, Any]) -> str:
    """Serialise one protocol message; the evaluator rejects oversized frames."""
    text = json.dumps(message, allow_nan=False)
    if len(text.encode("utf-8")) > MAX_FRAME_BYTES:
        raise ValueError("protocol frame exceeds 16 MiB")
    return text


def _b64encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


class Session:
    """One task: the harness side of a single evaluator WebSocket."""

    def __init__(self, transport: Any, task: dict[str, Any]) -> None:
        self._transport = transport
        self._send_lock = asyncio.Lock()
        self._counter = 0
        self._pending: dict[str, asyncio.Future] = {}
        self._receiver: asyncio.Task | None = None
        self.cancelled = False
        self.cancel_reason: str | None = None

        self.session_id = task.get("session", "")
        self.instruction = task.get("instruction", "")
        self.workdir = task.get("workdir", "/app")
        self.limits = task.get("limits") or {}
        self.mcp_servers = task.get("mcp_servers") or []
        self.final_message = "Nothing delivered yet."
        timeout = self.limits.get("agent_timeout_sec")
        self._deadline: float | None = (
            time.monotonic() + float(timeout) if timeout else None
        )

    # -- clock -------------------------------------------------------------
    def time_left(self) -> float | None:
        """Seconds left on the task clock, or None when the task is untimed."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    # -- low-level send / receive ------------------------------------------
    async def _send(self, message: dict[str, Any]) -> None:
        async with self._send_lock:
            await self._transport.send(_frame(message))

    async def _receiver_loop(self) -> None:
        """Dispatch evaluator replies: results to their waiter, cancel to all."""
        try:
            while True:
                raw = await self._transport.recv()
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue  # a garbled frame is the evaluator's problem, not ours
                mtype = message.get("type")
                if mtype == "result":
                    fut = self._pending.pop(message.get("id", ""), None)
                    if fut is not None and not fut.done():
                        fut.set_result(message)
                elif mtype == "cancel":
                    self.cancelled = True
                    self.cancel_reason = str(message.get("reason", "cancelled"))
                    for fut in list(self._pending.values()):
                        if not fut.done():
                            fut.set_exception(Cancelled(self.cancel_reason))
                    self._pending.clear()
                    return
                # Anything else (e.g. a stray "task") is ignored: only the
                # first frame of a connection is a task message.
        except (asyncio.CancelledError, Exception):
            # Transport closed or loop torn down: wake every waiter so the
            # agent loop can finish with what it has instead of hanging.
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(Cancelled("transport closed"))
            self._pending.clear()
            raise

    async def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send one request and wait for its single result frame."""
        if self.cancelled:
            raise Cancelled(self.cancel_reason or "cancelled")
        if len(self._pending) >= MAX_REQUESTS_IN_FLIGHT:
            raise TaskError("too many requests in flight (max 8)")
        self._counter += 1
        rid = str(self._counter)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[rid] = fut
        await self._send({**request, "id": rid})
        return await fut

    # -- requests (harness -> evaluator) ------------------------------------
    async def exec(self, command: str, timeout_sec: int | None = None) -> dict[str, Any]:
        """Run ``bash -c <command>`` in the task container; returns its result."""
        if not command:
            raise ValueError("exec needs a non-empty command")
        req: dict[str, Any] = {"type": "exec", "command": command}
        if timeout_sec is not None:
            req["timeout_sec"] = max(1, int(timeout_sec))
        result = await self._call(req)
        if not result.get("ok", True):
            raise TaskError(str(result.get("error", "exec failed")))
        return result

    async def read_file(self, path: str) -> bytes:
        """Read a file from the task container (at most 10 MB per call)."""
        if not path:
            raise ValueError("read_file needs a non-empty path")
        result = await self._call({"type": "read_file", "path": path})
        if not result.get("ok"):
            raise TaskError(str(result.get("error", f"cannot read {path}")))
        return _b64decode(result.get("content_b64", ""))

    async def write_file(self, path: str, content: str | bytes) -> int:
        """Write a file in the task container; parent folders are created.

        Payloads over 10 MB must be split by the caller with ``append``.
        """
        if not path:
            raise ValueError("write_file needs a non-empty path")
        data = content.encode("utf-8") if isinstance(content, str) else content
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError("write_file payload exceeds 10 MB; split it first")
        result = await self._call(
            {"type": "write_file", "path": path, "content_b64": _b64encode(data)}
        )
        if not result.get("ok"):
            raise TaskError(str(result.get("error", f"cannot write {path}")))
        return int(result.get("size", len(data)))

    def mcp_allowed(self, url: str) -> bool:
        """True when ``url`` sits under one of the task's MCP servers."""
        if not url or "\\" in url or "/./" in url or "/../" in url:
            return False
        lowered = url.lower()
        if "%2f" in lowered or "%5c" in lowered or "%3b" in lowered:
            return False
        for server in self.mcp_servers:
            base = str(server.get("url", ""))
            if base and (url == base or url.startswith(base)):
                return True
        return False

    async def http(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """POST/GET a task MCP server. Any other host is refused locally."""
        if not self.mcp_allowed(url):
            raise TaskError(f"http refused: {url} is not a declared MCP server")
        req: dict[str, Any] = {"type": "http", "method": method, "url": url}
        if headers:
            req["headers"] = headers
        if body is not None:
            req["body_b64"] = _b64encode(body)
        if timeout_sec is not None:
            req["timeout_sec"] = max(1, int(timeout_sec))
        result = await self._call(req)
        if not result.get("ok"):
            raise TaskError(str(result.get("error", "http failed")))
        return result

    # -- one-way messages (harness -> evaluator, no reply) -------------------
    async def log(self, text: str) -> None:
        await self._send({"type": "log", "text": str(text)[:4000]})

    async def usage(
        self, model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0
    ) -> None:
        await self._send(
            {
                "type": "usage",
                "model": model,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cache_read_tokens": int(cache_read_tokens),
            }
        )

    async def done(self, final_message: str | None = None) -> None:
        await self._send(
            {"type": "done", "final_message": final_message or self.final_message}
        )

    async def error(self, message: str) -> None:
        await self._send({"type": "error", "message": str(message)[:4000]})


async def run_session(transport: Any, handler: Any) -> str:
    """Serve one task on ``transport`` and return the final message sent.

    Reads the first ``task`` frame, runs ``handler(session)``, then sends
    ``done`` with the handler's summary. On cancel/timeout the handler is
    given up to 10 seconds of grace (the evaluator's window) to finish with
    its best summary; a crashing handler ends the task with ``error``.
    """
    raw = await transport.recv()
    task = json.loads(raw)
    if task.get("type") != "task":
        raise ValueError("first frame is not a task message")
    session = Session(transport, task)
    session._receiver = asyncio.create_task(session._receiver_loop())
    final = session.final_message
    try:
        final = await handler(session) or session.final_message
    except Cancelled:
        final = session.final_message
    except asyncio.CancelledError:
        final = session.final_message
    except Exception as exc:  # handler crashed: report, keep deliverables
        try:
            await session.error(f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        raise
    finally:
        if session._receiver is not None:
            session._receiver.cancel()
    try:
        await asyncio.wait_for(session.done(final), timeout=CANCEL_GRACE_SEC)
    except (asyncio.TimeoutError, Exception):
        pass
    return final


class _WebSocketTransport:
    """Adapts a ``websockets`` connection to the send/recv transport."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws

    async def send(self, text: str) -> None:
        await self._ws.send(text)

    async def recv(self) -> str:
        message = await self._ws.recv()
        return message if isinstance(message, str) else message.decode("utf-8")


async def serve_forever(handler: Any, port: int | None = None) -> None:
    """Serve tasks forever on 0.0.0.0:$PORT (120 s bind budget is the kit's)."""
    import websockets  # lazy: the smoke test runs without this package

    chosen = port or int(os.environ.get("PORT", "0"))
    if not chosen:
        raise ValueError("PORT is not set; the evaluator always sets it")

    async def _one(ws: Any) -> None:
        await run_session(_WebSocketTransport(ws), handler)

    async with websockets.serve(
        _one, "0.0.0.0", chosen, max_size=MAX_FRAME_BYTES, ping_interval=None
    ):
        await asyncio.Future()


def run(handler: Any, port: int | None = None) -> None:
    """Entry point for serve.py: block serving tasks until killed."""
    asyncio.run(serve_forever(handler, port))
