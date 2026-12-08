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

"""Tests for the run-#6 guards in harness.py. Stdlib only, no network.

Covers the two failures that cost dev-run #6 its score:
* a text-only reply with code pasted in prose must NOT end the run before
  any tool has been called (the model wrote a plan, never executed it,
  and the loop accepted it as the final answer after 1 tool call total);
* the streaming model backend must reassemble text, split tool-call
  arguments and usage from chunks (streaming is what keeps a slow 7B
  reply alive past the egress proxy's 1800 s idle kill);
* the prompt-budget trim must cut old tool results before the prompt
  alone would hit the same 1800 s wall in prompt processing.
"""

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import harness  # noqa: E402


class FakeSession:
    """Minimal stand-in for ple_bridge.Session (what solve() touches)."""

    def __init__(self) -> None:
        self.workdir = "/app"
        self.instruction = "Write the deliverable, then summarise."
        self.final_message = "Nothing delivered yet."
        self.exec_calls: list[str] = []
        self.logs: list[str] = []
        self.usages: list[dict] = []

    def time_left(self) -> float | None:
        return None

    async def log(self, text: str) -> None:
        self.logs.append(text)

    async def usage(self, model: str, in_tok: int, out_tok: int, cache: int = 0) -> None:
        self.usages.append(
            {"model": model, "input": in_tok, "output": out_tok, "cache": cache}
        )

    async def exec(self, command: str, timeout_sec: int | None = None) -> dict:
        self.exec_calls.append(command)
        return {"exit_code": 0, "output": "ok\n"}

    async def read_file(self, path: str) -> bytes:
        raise AssertionError("read_file not used in this test")

    async def write_file(self, path: str, content: str | bytes) -> int:
        raise AssertionError("write_file not used in this test")


class ScriptedModel:
    """Returns a fixed script of ModelReply values, one per complete()."""

    def __init__(self, replies: list[harness.ModelReply]) -> None:
        self._replies = list(replies)
        self.seen_messages: list[list[dict]] = []

    async def complete(self, messages, tools, tool_choice, timeout):
        self.seen_messages.append([dict(m) for m in messages])
        return self._replies.pop(0)


def _reply(text: str, calls: list[dict] | None = None, finish: str = "stop"):
    raw: dict = {"role": "assistant", "content": text or None}
    if calls:
        raw["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in calls
        ]
    return harness.ModelReply(
        text=text,
        tool_calls=calls or [],
        usage={"input": 10, "output": 10, "cache": 0},
        finish_reason=finish,
        raw_message=raw,
    )


class NudgeGuardTests(unittest.IsolatedAsyncioTestCase):
    def test_text_only_first_reply_does_not_end_run(self) -> None:
        """Run-#6 shape: plan in prose, no tool call, must be nudged."""
        plan = (
            "Let's create the deliverable. First run this code:\n"
            "```python\nprint('hello')\n```\n"
        )
        model = ScriptedModel(
            [
                _reply(plan),  # no tool call: must NOT be accepted
                _reply(
                    "",
                    calls=[
                        {
                            "id": "c1",
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo hi"}),
                        }
                    ],
                    finish="tool_calls",
                ),
                _reply("Done. Wrote the deliverable and verified it."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = FakeSession()
            final = asyncio.get_event_loop().run_until_complete(
                harness.solve(session)  # type: ignore[arg-type]
            )
        finally:
            harness.choose_model = old
        self.assertEqual(session.exec_calls, ["echo hi"])
        self.assertIn("Done. Wrote the deliverable", final)
        # The second model call must have carried the no-tool-yet nudge.
        nudge = model.seen_messages[1][-1]["content"]
        self.assertIn("not used any tool yet", nudge)
        self.assertIn("not executed", nudge)

    def test_text_only_reply_after_tools_still_ends_run(self) -> None:
        """Once a tool has run, a plain summary is accepted as before."""
        model = ScriptedModel(
            [
                _reply(
                    "",
                    calls=[
                        {
                            "id": "c1",
                            "name": "bash",
                            "arguments": json.dumps({"command": "ls"}),
                        }
                    ],
                    finish="tool_calls",
                ),
                _reply("Done."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = FakeSession()
            final = asyncio.get_event_loop().run_until_complete(
                harness.solve(session)  # type: ignore[arg-type]
            )
        finally:
            harness.choose_model = old
        self.assertEqual(session.exec_calls, ["ls"])
        self.assertEqual(final, "Done.")


class FakeChunk:
    def __init__(self, choices=None, usage=None):
        self.choices = choices or []
        self.usage = usage


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class FakeCompletions:
    def __init__(self, chunks, seen):
        self._chunks = chunks
        self._seen = seen

    async def create(self, **kwargs):
        self._seen.append(kwargs)
        return FakeStream(self._chunks)


class FakeOpenAIClient:
    def __init__(self, chunks, seen):
        self.chat = SimpleNamespace(completions=FakeCompletions(chunks, seen))


class FakeOpenAIModule:
    """Stand-in for the `openai` package, serving canned SSE chunks."""

    def __init__(self, chunks, seen):
        self._chunks = chunks
        self._seen = seen

    def AsyncOpenAI(self, **kwargs):  # noqa: N802 - matches the real name
        return FakeOpenAIClient(self._chunks, self._seen)


def _delta(content=None, calls=None):
    return SimpleNamespace(content=content, tool_calls=calls or [])


def _choice(delta, finish=None):
    return SimpleNamespace(delta=delta, finish_reason=finish)


def _tool_call(index, call_id=None, name=None, arguments=None):
    fn = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=fn)


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_reassembles_text_tool_calls_and_usage(self) -> None:
        chunks = [
            FakeChunk([_choice(_delta("Hello "))]),
            FakeChunk(
                [
                    _choice(
                        _delta(
                            calls=[
                                _tool_call(
                                    0, "call-1", "bash", '{"command": "ls'
                                )
                            ]
                        )
                    )
                ]
            ),
            FakeChunk(
                [
                    _choice(
                        _delta(
                            " world",
                            calls=[_tool_call(0, None, None, ' -la"}')],
                        )
                    )
                ]
            ),
            FakeChunk([_choice(_delta(), finish="tool_calls")]),
            FakeChunk(
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=50,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=10),
                )
            ),
        ]
        seen: list[dict] = []
        fake_module = FakeOpenAIModule(chunks, seen)
        sys.modules["openai"] = fake_module  # type: ignore[assignment]
        old_model = harness.MODEL
        harness.MODEL = "test-model"
        try:
            model = harness.OpenAIModel()
            reply = await model.complete(
                [{"role": "user", "content": "hi"}],
                harness.TOOLS,
                tool_choice="auto",
                timeout=None,
            )
        finally:
            del sys.modules["openai"]
            harness.MODEL = old_model
        self.assertEqual(reply.text, "Hello  world")
        self.assertEqual(reply.finish_reason, "tool_calls")
        self.assertEqual(reply.usage, {"input": 100, "output": 50, "cache": 10})
        self.assertEqual(len(reply.tool_calls), 1)
        self.assertEqual(reply.tool_calls[0]["id"], "call-1")
        self.assertEqual(reply.tool_calls[0]["name"], "bash")
        self.assertEqual(
            json.loads(reply.tool_calls[0]["arguments"]),
            {"command": "ls -la"},
        )
        # Streaming was actually requested.
        self.assertTrue(seen[0]["stream"])
        self.assertEqual(seen[0]["stream_options"], {"include_usage": True})
        self.assertEqual(seen[0]["max_completion_tokens"], harness.MAX_OUTPUT_TOKENS)


class PromptBudgetTests(unittest.IsolatedAsyncioTestCase):
    def test_estimate_tokens_counts_chars_over_four(self) -> None:
        messages = [
            {"role": "system", "content": "x" * 400},
            {"role": "tool", "content": "y" * 800},
        ]
        self.assertEqual(harness._estimate_tokens(messages), 300)

    async def test_trim_context_cuts_old_long_tool_results(self) -> None:
        session = FakeSession()
        messages: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": "a" * 3000},
            {"role": "tool", "content": "b" * 3000},
            {"role": "tool", "content": "short"},
        ]
        trimmed = await harness._trim_context(session, messages, "prompt over budget")  # type: ignore[arg-type]
        self.assertTrue(trimmed)
        self.assertLess(len(str(messages[1]["content"])), 1500)
        self.assertEqual(messages[3]["content"], "short")
        self.assertTrue(any("prompt over budget" in log for log in session.logs))

    def test_max_output_tokens_default_is_capped(self) -> None:
        # 32000 at ~4 tok/s needs 2+ hours per reply; the 1800 s wall kills
        # it on every attempt (run #6). The cap must stay small.
        self.assertLessEqual(harness.MAX_OUTPUT_TOKENS, 8192)


if __name__ == "__main__":
    unittest.main(verbosity=2)
