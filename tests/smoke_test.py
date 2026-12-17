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

"""Local smoke tests for the PLE harness. Stdlib only.

No Docker, no uv, no Harbor, no model, no network, no Hugging Face data.
The fake evaluator below speaks the serve protocol (v1) from the evaluator
side against an in-memory filesystem, so the whole loop -- task, exec,
write_file, usage, done -- can be exercised on this machine.

Run:  python3 tests/smoke_test.py -v
"""

import asyncio
import base64
import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import harness  # noqa: E402
import ple_bridge  # noqa: E402


class QueueTransport:
    """In-memory transport: send() puts a frame on the peer's inbound queue."""

    def __init__(self, inbound: asyncio.Queue, outbound: asyncio.Queue) -> None:
        self._in = inbound
        self._out = outbound

    async def send(self, text: str) -> None:
        await self._out.put(text)

    async def recv(self) -> str:
        return await self._in.get()


def make_pair() -> tuple[QueueTransport, QueueTransport]:
    a_to_b: asyncio.Queue = asyncio.Queue()
    b_to_a: asyncio.Queue = asyncio.Queue()
    return (
        QueueTransport(inbound=b_to_a, outbound=a_to_b),  # harness side
        QueueTransport(inbound=a_to_b, outbound=b_to_a),  # evaluator side
    )


class FakeEvaluator:
    """Minimal evaluator: in-memory filesystem, answers protocol requests."""

    TASK = {
        "type": "task",
        "protocol": 1,
        "session": "smoke",
        "instruction": (
            "Smoke task: list the workdir and write /app/hello.txt, "
            "then summarise what you did."
        ),
        "workdir": "/app",
        "limits": {
            "agent_timeout_sec": 3600,
            "exec_timeout_sec": 600,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }

    def __init__(self, transport: QueueTransport, cancel_after: int | None = None) -> None:
        self.transport = transport
        self.cancel_after = cancel_after
        self.files: dict[str, bytes] = {}
        self.logs: list[str] = []
        self.usages: list[dict] = []
        self.done: str | None = None
        self.error: str | None = None
        self.requests: list[str] = []

    def _answer(self, msg: dict) -> dict:
        mtype = msg["type"]
        if mtype == "exec":
            cmd = msg.get("command", "")
            if cmd.strip().startswith("ls"):
                listing = "\n".join(sorted(self.files)) or "(empty)"
                return {
                    "ok": True, "exit_code": 0,
                    "output": f"total 0\n{listing}\n",
                    "truncated": False, "timed_out": False,
                }
            return {
                "ok": True, "exit_code": 0, "output": "ok\n",
                "truncated": False, "timed_out": False,
            }
        if mtype == "read_file":
            data = self.files.get(msg["path"])
            if data is None:
                return {"ok": False, "error": f"no such file: {msg['path']}"}
            return {
                "ok": True,
                "content_b64": base64.b64encode(data).decode("ascii"),
                "size": len(data), "truncated": False,
            }
        if mtype == "write_file":
            data = base64.b64decode(msg["content_b64"])
            self.files[msg["path"]] = data
            return {"ok": True, "size": len(data)}
        if mtype == "http":
            return {"ok": False, "error": "no MCP servers in this task"}
        return {"ok": False, "error": f"unknown request type {mtype}"}

    async def run(self) -> None:
        await self.transport.send(json.dumps(self.TASK))
        seen = 0
        while True:
            try:
                raw = await asyncio.wait_for(self.transport.recv(), timeout=30)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "done":
                self.done = msg.get("final_message")
                break
            if mtype == "error":
                self.error = msg.get("message")
                break
            if mtype == "log":
                self.logs.append(str(msg.get("text", "")))
                continue
            if mtype == "usage":
                self.usages.append(msg)
                continue
            if mtype in ("exec", "read_file", "write_file", "http"):
                self.requests.append(mtype)
                seen += 1
                if self.cancel_after is not None and seen > self.cancel_after:
                    await self.transport.send(
                        json.dumps({"type": "cancel", "reason": "timeout"})
                    )
                    continue
                await self.transport.send(
                    json.dumps(
                        {"type": "result", "id": msg["id"], **self._answer(msg)}
                    )
                )


class SmokeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._old_env = dict(os.environ)
        os.environ["PLE_STUB"] = "1"

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._old_env)

    async def test_smoke_stub_end_to_end(self) -> None:
        """Stub model lists the workdir, writes hello.txt, sends done."""
        harness_side, evaluator_side = make_pair()
        evaluator = FakeEvaluator(evaluator_side)
        results = await asyncio.wait_for(
            asyncio.gather(
                ple_bridge.run_session(harness_side, harness.solve),
                evaluator.run(),
            ),
            timeout=30,
        )
        final = results[0]
        self.assertEqual(
            evaluator.files.get("/app/hello.txt"), b"HELLO\n"
        )
        self.assertIn("exec", evaluator.requests)
        self.assertIn("write_file", evaluator.requests)
        self.assertIsNotNone(evaluator.done)
        self.assertIn("hello.txt", evaluator.done or "")
        self.assertIn("hello.txt", final)
        self.assertGreaterEqual(len(evaluator.usages), 1)

    async def test_cancel_finishes_with_best_summary(self) -> None:
        """A mid-task cancel ends the run promptly with a done message."""
        harness_side, evaluator_side = make_pair()
        evaluator = FakeEvaluator(evaluator_side, cancel_after=0)
        results = await asyncio.wait_for(
            asyncio.gather(
                ple_bridge.run_session(harness_side, harness.solve),
                evaluator.run(),
            ),
            timeout=30,
        )
        final = results[0]
        self.assertIsNotNone(evaluator.done)
        self.assertIsInstance(final, str)
        self.assertTrue(final)

    async def test_http_refused_without_mcp_servers(self) -> None:
        """http to anything but a declared MCP server is refused locally."""
        harness_side, _ = make_pair()
        session = ple_bridge.Session(harness_side, dict(FakeEvaluator.TASK))
        self.assertFalse(session.mcp_allowed("http://127.0.0.1:8000/mcp/"))
        self.assertFalse(session.mcp_allowed("http://example.com/../etc/passwd"))
        self.assertFalse(session.mcp_allowed("http://example.com/%2e%2e/x"))
        with self.assertRaises(ple_bridge.TaskError):
            await session.http("POST", "http://127.0.0.1:8000/mcp/")


class ConfigTests(unittest.TestCase):
    def test_submission_yaml(self) -> None:
        import yaml

        with open(ROOT / "submission.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        self.assertRegex(cfg["name"], r"^[a-z0-9-]{2,39}$")
        # Sponsored model: google-cloud/<id> is the only submittable form.
        self.assertTrue(str(cfg["model_api"]).startswith("google-cloud/"))
        self.assertNotIn("model_base_url", cfg)
        self.assertIn("serve.py", str(cfg["serve"]))
        self.assertIn("requirements.txt", str(cfg["install"]))
        # Groq free tier: prompt budget + output cap must stay well
        # under the 8,000 single-request ceiling or every late turn
        # 413s (run #10) / monopolises the per-minute window (run #12)
        # / hits the 200k/day cap at ~34 turns (run #13). Run #14
        # truncated 6/30 replies at 1280, so output is 1536 with the
        # prompt budget kept (5736 total, ~34 attempts/day).
        self.assertEqual(cfg["env"]["MAX_OUTPUT_TOKENS"], "1536")
        self.assertEqual(cfg["env"]["PROMPT_TOKEN_BUDGET"], "4200")
        # Runs #15-#18: flat "high" truncated, "low" rushed,
        # flat "medium" placeholder, medium-write bad-JSON
        # burn. Explicit "auto" (staged high-extract /
        # low-write / medium-improve) -- omitting it
        # lets the evaluation gateway default gpt-oss back to
        # flat "high" (upstream docs/models.md).
        self.assertEqual(cfg["env"]["REASONING_EFFORT"], "auto")
        self.assertLessEqual(
            int(cfg["env"]["MAX_OUTPUT_TOKENS"])
            + int(cfg["env"]["PROMPT_TOKEN_BUDGET"]),
            5800,
        )

    def test_required_files_and_license_headers(self) -> None:
        for name in ("serve.py", "harness.py", "ple_bridge.py", "groq_proxy.py",
                     "LICENSE", "requirements.txt", "submission.yaml"):
            self.assertTrue((ROOT / name).is_file(), f"missing {name}")
        header = "Licensed under the Apache License"
        for name in ("serve.py", "harness.py", "ple_bridge.py", "groq_proxy.py"):
            self.assertIn(header, (ROOT / name).read_text(encoding="utf-8"))
        self.assertIn("Apache License", (ROOT / "LICENSE").read_text(encoding="utf-8"))
        reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("openai==", reqs)
        self.assertIn("websockets==", reqs)

    def test_no_hardcoded_secrets(self) -> None:
        for path in ROOT.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("sk-", text)
            self.assertNotRegex(text, r'(?i)api[_-]?key\s*=\s*["\'][^"\']+["\']')


if __name__ == "__main__":
    unittest.main(verbosity=2)
