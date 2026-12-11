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
* the deliverable guard (run #7): a text-only summary must not end the
  run while the named deliverable is missing, empty or an unreadable
  zip -- the model gets nudges to rebuild it, and the run ends after
  MAX_DELIVERABLE_NUDGES instead of looping forever.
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
        self.exec_outputs: list[str] = []  # popped in order; default "ok\n"
        self.exec_raises: bool = False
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
        if self.exec_raises:
            raise RuntimeError("exec unavailable")
        output = self.exec_outputs.pop(0) if self.exec_outputs else "ok\n"
        return {"exit_code": 0, "output": output}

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
        # Only the model's own tool call, plus one guard check before the
        # summary is accepted (the guard runs exec too).
        self.assertEqual(
            [c for c in session.exec_calls if "zipfile.ZipFile" not in c],
            ["echo hi"],
        )
        self.assertEqual(
            len([c for c in session.exec_calls if "zipfile.ZipFile" in c]), 1
        )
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
        # Only the model's own tool call, plus one guard check before the
        # summary is accepted (the guard runs exec too).
        self.assertEqual(
            [c for c in session.exec_calls if "zipfile.ZipFile" not in c],
            ["ls"],
        )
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


DELIVERABLE = (
    "/filesystem/final_batch4__structural_task5_wind_diaphragm_shear_blind"
    "/output/submission.zip"
)


def _tool_reply(command: str) -> harness.ModelReply:
    return _reply(
        "",
        calls=[
            {
                "id": "c1",
                "name": "bash",
                "arguments": json.dumps({"command": command}),
            }
        ],
        finish="tool_calls",
    )


class DeliverableGuardTests(unittest.IsolatedAsyncioTestCase):
    def _session(self) -> FakeSession:
        session = FakeSession()
        session.instruction = (
            "You are working in /filesystem/task. "
            f"Write your deliverable to `{DELIVERABLE}`."
        )
        return session

    def _guard_checks(self, session: FakeSession) -> list[str]:
        return [c for c in session.exec_calls if "zipfile.ZipFile" in c]

    async def test_empty_deliverable_gets_rebuild_nudge_then_ok(self) -> None:
        """Run-#7 shape: model says done with a 0-byte zip; must rebuild."""
        model = ScriptedModel(
            [
                _tool_reply("mkdir -p output"),
                _reply("Done, wrote the deliverable."),
                _tool_reply("python3 build.py && cd output && zip submission.zip *.xlsx"),
                _reply("Done, rebuilt and verified."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = self._session()
            # exec order: tool, guard, tool, guard.
            session.exec_outputs = ["ok\n", "EMPTY\n", "ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(len(self._guard_checks(session)), 2)
        self.assertIn(DELIVERABLE, self._guard_checks(session)[0])
        # The guard nudge (2nd model call after the 1st summary) names
        # the problem and forbids faking files with touch.
        nudge = model.seen_messages[2][-1]["content"]
        self.assertIn("0 bytes", nudge)
        self.assertIn("touch", nudge)
        self.assertIn("zip -r output/submission.zip output", nudge)
        self.assertIn("Done, rebuilt and verified.", final)

    async def test_valid_deliverable_ends_run_immediately(self) -> None:
        model = ScriptedModel(
            [_tool_reply("ls"), _reply("Done.")]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = self._session()
            session.exec_outputs = ["ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(len(self._guard_checks(session)), 1)
        self.assertEqual(final, "Done.")

    async def test_invalid_deliverable_exhausts_nudges_then_ends(self) -> None:
        """The guard must not loop forever if the model cannot rebuild."""
        model = ScriptedModel(
            [
                _tool_reply("ls"),
                _reply("Summary one."),
                _tool_reply("touch output/submission.zip"),
                _reply("Summary two."),
                _tool_reply("touch output/submission.zip"),
                _reply("Summary three."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = self._session()
            session.exec_outputs = [
                "ok\n", "INVALID\n", "ok\n", "INVALID\n", "ok\n", "INVALID\n",
            ]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(len(self._guard_checks(session)), 3)
        self.assertEqual(len(model.seen_messages), 6)
        self.assertIn("Summary three.", final)
        self.assertTrue(
            any("deliverable guard" in log for log in session.logs)
        )

    def test_deliverable_path_parsed_from_instruction(self) -> None:
        session = FakeSession()
        session.instruction = (
            "You are working in `/filesystem/task`. Read task.md first; "
            f"write your deliverable to `{DELIVERABLE}`."
        )
        self.assertEqual(harness._deliverable_path(session), DELIVERABLE)  # type: ignore[arg-type]

    def test_deliverable_path_falls_back_to_workdir(self) -> None:
        session = FakeSession()
        session.instruction = "Do the work, then summarise."
        self.assertEqual(
            harness._deliverable_path(session),  # type: ignore[arg-type]
            "/app/output/submission.zip",
        )

    async def test_check_deliverable_maps_statuses(self) -> None:
        session = FakeSession()
        for output, want in [
            ("MISSING\n", "missing"),
            ("EMPTY\n", "empty"),
            ("OK\n", "ok"),
            ("OK_BASIC\n", "ok_basic"),
            ("INVALID\n", "invalid"),
            ("garbage\n", "uncheckable"),
        ]:
            session.exec_outputs = [output]
            got = await harness._check_deliverable(session, DELIVERABLE)  # type: ignore[arg-type]
            self.assertEqual(got, want)

    async def test_check_deliverable_fails_open_on_exec_error(self) -> None:
        session = FakeSession()
        session.exec_raises = True
        got = await harness._check_deliverable(session, DELIVERABLE)  # type: ignore[arg-type]
        self.assertEqual(got, "uncheckable")


class _FakeRateLimitError(Exception):
    """Stands in for openai.RateLimitError: status_code + response headers."""

    def __init__(self, retry_after: str | None) -> None:
        super().__init__("429 rate limit")
        self.status_code = 429
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(headers=headers)


class RetryAfterTests(unittest.TestCase):
    def test_parses_retry_after_header(self) -> None:
        self.assertEqual(
            harness._retry_after_seconds(_FakeRateLimitError("45")), 45.0
        )
        self.assertEqual(
            harness._retry_after_seconds(_FakeRateLimitError("0")), 0.0
        )

    def test_missing_or_garbage_retry_after_is_none(self) -> None:
        self.assertIsNone(harness._retry_after_seconds(_FakeRateLimitError(None)))
        self.assertIsNone(
            harness._retry_after_seconds(_FakeRateLimitError("Wed, 21 Oct 2026 07:28:00 GMT"))
        )
        self.assertIsNone(harness._retry_after_seconds(RuntimeError("boom")))


class UsageLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_usage_logged_with_running_total(self) -> None:
        """Every model call logs its tokens and the run total (Groq cap watch)."""
        model = ScriptedModel(
            [
                _tool_reply("ls"),
                _reply("Done."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        try:
            session = FakeSession()
            session.exec_outputs = ["ok\n", "OK\n"]
            await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        usage_logs = [log for log in session.logs if log.startswith("usage:")]
        self.assertEqual(len(usage_logs), 2)
        self.assertIn("+10 in / +10 out", usage_logs[0])
        self.assertIn("run total 20 in / 20 out", usage_logs[1])

    async def test_429_with_retry_after_is_retried(self) -> None:
        """A 429 is retried instead of failing the run (fixed wait is the floor)."""
        calls = {"n": 0}

        class FlakyModel:
            async def complete(self, messages, tools, tool_choice, timeout):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise _FakeRateLimitError("0")
                if calls["n"] == 2:
                    return _tool_reply("ls")
                return _reply("Done.")

        old = harness.choose_model
        harness.choose_model = lambda: FlakyModel()  # type: ignore[assignment]
        try:
            session = FakeSession()
            session.exec_outputs = ["ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(calls["n"], 3)
        self.assertIn("Done.", final)
        self.assertTrue(any("again in 5 s" in log for log in session.logs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
