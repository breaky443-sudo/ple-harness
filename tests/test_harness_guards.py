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
  MAX_DELIVERABLE_NUDGES instead of looping forever;
* the Groq request-sizing guards (run #10): prompt budget + output cap
  stay under the 8,000 single-request ceiling, binary files are refused
  by read_file, tool results are clipped on entry, trimming progresses
  until the prompt fits, and a 413 shrinks the request and retries
  instead of ending the run;
* the bad-tool-JSON recovery (run #11): a tool call whose arguments are
  not valid JSON must NOT be resent verbatim (5 identical retries burned
  ~25k tokens); the loop feeds the failure back as an observation,
  bumps the temperature and re-asks, bounded, and the partial bad
  arguments are captured for the log instead of dying with the stream
  exception;
* the turn/time/token budgets (run #12): ~47 throttled turns over the
  full 6 h job limit, killed with no deliverable on disk. The loop
  must force an early checkpoint deliverable, then wrap-up, then a
  hard stop with tools off -- whichever clock runs out first;
* the behaviour layer (run #14): first clean completion, still 0 --
  trimming erased the model's memory of its own actions, it looped
  on re-exploration (ls/mkdir/read task.md repeated all run) and
  ignored one-shot checkpoint/wrap-up orders. The harness keeps an
  externalised progress state outside the trimmed history, calls
  out / blocks exact repeat inspections, and repeats the
  deliverable order every turn from the checkpoint until the zip
  exists;
* the single-retry-owner deadline discipline (run #13): layered
  retry waits blocked single turns for tens of minutes, the hard
  stop never got checked, and the step timeout killed the run with
  nothing exported. Every wait and call is bounded by the hard
  deadline, a long Retry-After (dead daily quota) stops gracefully
  instead of being waited out, attempts are budgeted against the
  100 requests/day cap, and requests are paced against the
  per-minute window instead of eating a 429 every turn;
* the truncation layer (run #15): reasoning_effort "high" with a
  1536 output cap truncated 10 replies before any tool call was
  emitted, and the "continue where it stopped" nudge invited the
  same giant reply again. gpt-oss gets an explicit effort level
  (omitting it lets the evaluation gateway default back to
  "high"), truncated tool-less replies are discarded and answered
  with an escalating small-step correction, and write_file grows
  files by append=true chunks;
* the content gate (run #16): first workflow success, still 0 --
  at reasoning "low" the model rushed a placeholder to a wrong
  relative path, zipped an empty folder (output/ + output/.keep)
  and declared done after 7 requests; the existence check waved
  it through. The deliverable check now inspects zip contents
  (hollow = no real file, incomplete = required files named in
  the instruction missing), hollow/incomplete keeps the reminder
  riding and bounces done-claims back to work (done gate, capped),
  and effort is rebalanced to "medium";
* the quality gate (run #17): form complete, content placeholder
  -- empty-section DXF, renamed-CSV xlsx with invented values,
  one placeholder PDF page, generic md; still 0. Required files
  are format-checked (real xlsx structure + cells, DXF entities,
  extractable PDF text, md/csv/json floors) and reported
  "placeholder" with file + reason; the workflow flips to
  extraction-first (notes with values + sources before writing,
  progress state tracks it) and reasoning effort is staged
  (high exploring/extracting, medium writing);
* the pacing layer (run #18): extraction-first regressed to
  1 of 5 files -- turns 1-10 pure ls loops, 7 bad-JSON
  attempts on long heredocs at reasoning "medium", one file
  regenerated 4x loose in output/ while the zip was never
  rebuilt and two files were never attempted. Extraction is
  timeboxed to turn 6, required files get per-file deadlines
  in the progress state, the deliverable check repackages
  loose required files into the zip, regenerating a produced
  file while others are missing is blocked, and reasoning
  stages high-extract / low-write / medium-improve.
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

# Pacing sleeps are real seconds against the per-minute window; the
# guard tests exercise logic, not wall time, so default it off here.
# The pacing tests opt back in explicitly.
os.environ.setdefault("PLE_PACE_TPM", "0")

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
        self.files: dict[str, bytes] = {}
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
        return self.files[path]

    async def write_file(self, path: str, content: str | bytes) -> int:
        data = content.encode() if isinstance(content, str) else content
        self.files[path] = data
        return len(data)


class ScriptedModel:
    """Returns a fixed script of ModelReply values, one per complete()."""

    def __init__(self, replies: list[harness.ModelReply]) -> None:
        self._replies = list(replies)
        self.seen_messages: list[list[dict]] = []
        self.seen_max_tokens: list[int | None] = []
        self.seen_temperatures: list[float | None] = []
        self.seen_tool_choices: list[str] = []

    async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
        self.seen_messages.append([dict(m) for m in messages])
        self.seen_max_tokens.append(max_tokens)
        self.seen_temperatures.append(temperature)
        self.seen_tool_choices.append(tool_choice)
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
        item = self._chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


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
        # Temperature is explicit (run #11 sent none: provider default).
        self.assertEqual(seen[0]["temperature"], harness.MODEL_TEMPERATURE)

    async def test_stream_error_keeps_partial_tool_call(self) -> None:
        """Run #11: the bad arguments died with the stream exception.

        A mid-stream error must carry the partial reply (tool name +
        argument fragment) so the loop can log what the model tried.
        """
        bad_args = '{"command": "python3 -c \\"import openpyxl; print('
        chunks = [
            FakeChunk(
                [
                    _choice(
                        _delta(
                            calls=[_tool_call(0, "call-9", "bash", bad_args)]
                        )
                    )
                ]
            ),
            RuntimeError("Failed to parse tool call arguments as JSON"),
        ]
        seen: list[dict] = []
        sys.modules["openai"] = FakeOpenAIModule(chunks, seen)  # type: ignore[assignment]
        old_model = harness.MODEL
        harness.MODEL = "test-model"
        try:
            model = harness.OpenAIModel()
            with self.assertRaises(RuntimeError) as ctx:
                await model.complete(
                    [{"role": "user", "content": "hi"}],
                    harness.TOOLS,
                    tool_choice="auto",
                    timeout=None,
                    temperature=0.3,
                )
        finally:
            del sys.modules["openai"]
            harness.MODEL = old_model
        summary = harness._partial_reply_summary(ctx.exception)
        self.assertIn("tool=bash", summary)
        self.assertIn(f"args_chars={len(bad_args)}", summary)
        self.assertIn("openpyxl", summary)
        self.assertEqual(seen[0]["temperature"], 0.3)


class PromptBudgetTests(unittest.IsolatedAsyncioTestCase):
    def test_estimate_tokens_is_conservative(self) -> None:
        # chars/3.5 + per-message overhead + tool schemas. chars/4
        # underestimated run #10's fifth prompt by ~18% and the request
        # died on Groq's 8,000 single-request ceiling; over-estimating
        # trims a little early instead.
        messages = [
            {"role": "system", "content": "x" * 400},
            {"role": "tool", "content": "y" * 800},
        ]
        expected = (
            int(1200 / harness.CHARS_PER_TOKEN)
            + 2 * harness.MESSAGE_TOKEN_OVERHEAD
            + harness.TOOLS_TOKEN_OVERHEAD
        )
        self.assertEqual(harness._estimate_tokens(messages), expected)
        self.assertGreater(harness._estimate_tokens(messages), 1200 // 4)

    def test_request_sizing_stays_under_groq_ceiling(self) -> None:
        # Groq counts prompt + max_completion_tokens against 8,000/min;
        # one request over that is a 413 and waiting never helps
        # (run #10: ~8700 + 4096 = 12806 requested, limit 8000). Run
        # #12 added the second lesson: a near-ceiling request (7548)
        # monopolises the per-minute window and every turn waits on
        # 429s. Run #13 added the third: 6036 still hit the 200k/day
        # cap at ~34 turns, so the token budget counts requested
        # size. Run #14 ran 4200+1280 cleanly but truncated 6/30
        # replies, so output rose to 1536 with prompt room kept:
        # 5736 total, still ~34 attempts/day.
        self.assertLessEqual(
            harness.PROMPT_TOKEN_BUDGET + harness.MAX_OUTPUT_TOKENS, 5800
        )
        # The output cap leaves room for reasoning + a code turn.
        self.assertGreaterEqual(harness.MAX_OUTPUT_TOKENS, 1536)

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

    async def test_trim_progresses_to_stub_and_drop(self) -> None:
        """Repeated trims must eventually fit any budget or give up.

        Run-#10 shape: many medium tool results, none individually huge.
        The old trim only cut results over 2k chars, so a prompt built
        from medium results stayed over budget forever.
        """
        session = FakeSession()
        messages: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(6):
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{}"},
                        }
                    ],
                }
            )
            messages.append(
                {"role": "tool", "tool_call_id": f"c{i}", "content": "z" * 1500}
            )
        before = harness._estimate_tokens(messages)
        passes = 0
        while harness._estimate_tokens(messages) > 1200 and passes < 50:
            if not await harness._trim_context(session, messages, "test trim"):  # type: ignore[arg-type]
                break
            passes += 1
        self.assertLess(harness._estimate_tokens(messages), before)
        self.assertLessEqual(harness._estimate_tokens(messages), 1200)
        # System and instruction are never touched.
        self.assertEqual(messages[0]["content"], "sys")
        self.assertEqual(messages[1]["content"], "task")
        # The most recent tool result survives intact.
        self.assertEqual(messages[-1]["content"], "z" * 1500)

    async def test_trim_gives_up_when_nothing_left(self) -> None:
        session = FakeSession()
        messages: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        self.assertFalse(
            await harness._trim_context(session, messages, "test trim")  # type: ignore[arg-type]
        )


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
        # Small-step rebuild (run #15): append chunks, explicit zip.
        self.assertIn("append=true", nudge)
        self.assertIn("listed explicitly", nudge)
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
        """The done gate must not loop forever if the model cannot rebuild."""
        cap = harness.MAX_DELIVERABLE_NUDGES
        replies: list[harness.ModelReply] = [_tool_reply("ls")]
        outputs = ["ok\n"]
        for n in range(cap + 1):
            replies.append(_reply(f"Summary {n + 1}."))
            outputs.append("INVALID\n")
            if n < cap:
                replies.append(_tool_reply("touch output/submission.zip"))
                outputs.append("ok\n")
        model = ScriptedModel(replies)
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        # Isolate the done gate: with cap=6 the script runs past
        # CHECKPOINT_TURN, whose per-turn checks would also exec.
        old_checkpoint = harness.CHECKPOINT_TURN
        harness.CHECKPOINT_TURN = 1000
        self.addCleanup(setattr, harness, "CHECKPOINT_TURN", old_checkpoint)
        try:
            session = self._session()
            session.exec_outputs = outputs
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        # One guard check per done-claim: cap bounces, then it ends.
        self.assertEqual(len(self._guard_checks(session)), cap + 1)
        self.assertIn(f"Summary {cap + 1}.", final)
        self.assertTrue(
            any("deliverable guard" in log for log in session.logs)
        )
        self.assertTrue(
            any("done gate bounce" in log for log in session.logs)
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
        for output, want, want_detail in [
            ("MISSING\n", "missing", ""),
            ("EMPTY\n", "empty", ""),
            ("OK 5 files\n", "ok", "5 files"),
            ("OK_BASIC\n", "ok_basic", ""),
            ("HOLLOW entries: output/, output/.keep\n", "hollow",
             "entries: output/, output/.keep"),
            ("INCOMPLETE missing: a.xlsx, b.pdf\n", "incomplete",
             "missing: a.xlsx, b.pdf"),
            ("PLACEHOLDER a.xlsx: not a real xlsx (no zip structure)\n",
             "placeholder",
             "a.xlsx: not a real xlsx (no zip structure)"),
            ("INVALID\n", "invalid", ""),
            ("garbage\n", "uncheckable", ""),
        ]:
            session.exec_outputs = [output]
            got, detail = await harness._check_deliverable(session, DELIVERABLE)  # type: ignore[arg-type]
            self.assertEqual(got, want)
            self.assertEqual(detail, want_detail)
        # Required files ride into the container check command.
        session.exec_outputs = ["OK 5 files\n"]
        await harness._check_deliverable(  # type: ignore[arg-type]
            session, DELIVERABLE, ["a.xlsx", "b.pdf"]
        )
        self.assertIn("'a.xlsx,b.pdf'", session.exec_calls[-1])

    async def test_check_deliverable_fails_open_on_exec_error(self) -> None:
        session = FakeSession()
        session.exec_raises = True
        got, _detail = await harness._check_deliverable(session, DELIVERABLE)  # type: ignore[arg-type]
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
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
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


class BinaryGuardTests(unittest.IsolatedAsyncioTestCase):
    """Run #10: read_file on an .xlsx dumped ~3300 tokens of garbage."""

    async def test_read_file_refuses_binary_extension(self) -> None:
        session = FakeSession()
        session.files["/app/templates/lateral_schedule_template.xlsx"] = (
            b"PK\x03\x04" + bytes(range(256)) * 40
        )
        out = await harness.run_tool(
            session,  # type: ignore[arg-type]
            {
                "name": "read_file",
                "arguments": json.dumps(
                    {"path": "/app/templates/lateral_schedule_template.xlsx"}
                ),
            },
        )
        self.assertIn("binary file", out)
        self.assertIn("openpyxl", out)
        self.assertLess(len(out), 600)

    async def test_read_file_refuses_binary_content_any_extension(self) -> None:
        session = FakeSession()
        session.files["/app/data.txt"] = b"\x00\x01\x02\x03" * 500
        out = await harness.run_tool(
            session,  # type: ignore[arg-type]
            {"name": "read_file", "arguments": json.dumps({"path": "/app/data.txt"})},
        )
        self.assertIn("binary file", out)

    async def test_read_file_text_still_works_and_clips(self) -> None:
        session = FakeSession()
        session.files["/app/task.md"] = ("spec line\n" * 1000).encode()
        out = await harness.run_tool(
            session,  # type: ignore[arg-type]
            {"name": "read_file", "arguments": json.dumps({"path": "/app/task.md"})},
        )
        self.assertIn("spec line", out)
        self.assertIn("characters cut", out)
        self.assertLessEqual(len(out), harness.RESULT_CHARS + 200)

    async def test_bash_binary_output_suppressed(self) -> None:
        session = FakeSession()
        session.exec_outputs = ["PK\x03\x04" + "\ufffd" * 2000]
        out = await harness.run_tool(
            session,  # type: ignore[arg-type]
            {"name": "bash", "arguments": json.dumps({"command": "cat t.xlsx"})},
        )
        self.assertIn("binary output suppressed", out)
        self.assertLess(len(out), 400)

    def test_looks_binary_chinese_text_passes(self) -> None:
        self.assertFalse(harness._looks_binary("任务说明：计算剪力。\n".encode()))
        self.assertFalse(harness._looks_binary_text("任务说明：计算剪力。\n"))
        self.assertTrue(harness._looks_binary(b"PK\x03\x04\x14\x00\x00\x00"))


class _FakeTooLargeError(Exception):
    """Stands in for openai.APIStatusError with status 413 (Groq TPM)."""

    def __init__(self) -> None:
        super().__init__(
            "Request too large for model openai/gpt-oss-120b on tokens "
            "per minute (TPM): Limit 8000, Requested 12806"
        )
        self.status_code = 413


class ShrinkRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_413_shrinks_and_retries(self) -> None:
        """Run-#10 shape: first request 413s; trim + smaller cap, retry."""
        calls = {"n": 0}
        seen_caps: list[int | None] = []

        class TooLargeOnceModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                seen_caps.append(max_tokens)
                if calls["n"] == 1:
                    raise _FakeTooLargeError()
                if calls["n"] == 2:
                    return _tool_reply("ls")
                return _reply("Done.")

        old = harness.choose_model
        harness.choose_model = lambda: TooLargeOnceModel()  # type: ignore[assignment]
        try:
            session = FakeSession()
            session.exec_outputs = ["ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(calls["n"], 3)
        self.assertIn("Done.", final)
        # Output cap shrank after the 413 and stayed shrunk.
        self.assertEqual(seen_caps[0], harness.MAX_OUTPUT_TOKENS)
        self.assertLess(seen_caps[1], seen_caps[0])
        self.assertEqual(seen_caps[2], seen_caps[1])
        self.assertTrue(any("413 request too large" in log for log in session.logs))
        # Prompt estimate is logged before every request.
        self.assertTrue(any(log.startswith("request: turn") for log in session.logs))

    async def test_413_exhaustion_stops_gracefully(self) -> None:
        """A request that stays too large must not loop forever -- and
        must end normally so the kit still exports the checkpoint,
        not raise into a harness error (run #13 exported nothing)."""
        calls = {"n": 0}

        class AlwaysTooLargeModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                raise _FakeTooLargeError()

        old = harness.choose_model
        harness.choose_model = lambda: AlwaysTooLargeModel()  # type: ignore[assignment]
        try:
            session = FakeSession()
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(calls["n"], harness.MAX_SHRINK_RETRIES + 1)
        self.assertIn("Run stopped early", final)
        self.assertIn("413 shrink retries exhausted", final)


class _FakeBadToolJsonError(Exception):
    """Stands in for Groq's mid-stream APIError (no status_code)."""

    def __init__(self, partial_args: str = '{"command": "python3 <<\'EOF\'') -> None:
        super().__init__("Failed to parse tool call arguments as JSON")
        self.partial_reply = {
            "text": "",
            "tool_calls": [
                {"id": "call-x", "name": "bash", "arguments": partial_args}
            ],
            "finish_reason": None,
        }


class BadToolJsonRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def test_classifier_matches_groq_wording_only(self) -> None:
        self.assertTrue(harness._is_bad_tool_json_error(_FakeBadToolJsonError()))
        self.assertFalse(
            harness._is_bad_tool_json_error(RuntimeError("connection dropped"))
        )
        self.assertFalse(harness._is_bad_tool_json_error(_FakeTooLargeError()))

    async def test_bad_json_recovers_with_observation_not_replay(self) -> None:
        """Run-#11 shape: bad JSON once, then a good short call.

        The re-ask must carry the parse-failure observation and a
        bumped temperature -- not the identical request -- and the
        partial bad arguments must land in the log.
        """
        calls = {"n": 0}
        seen_messages: list[list[dict]] = []
        seen_temperatures: list[float | None] = []

        class BadOnceModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                seen_messages.append([dict(m) for m in messages])
                seen_temperatures.append(temperature)
                if calls["n"] == 1:
                    raise _FakeBadToolJsonError()
                if calls["n"] == 2:
                    return _tool_reply("ls templates")
                return _reply("Done.")

        old = harness.choose_model
        harness.choose_model = lambda: BadOnceModel()  # type: ignore[assignment]
        try:
            session = FakeSession()
            session.exec_outputs = ["ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        self.assertEqual(calls["n"], 3)
        self.assertIn("Done.", final)
        # Only the good call ran; the bad one was rejected pre-execution.
        self.assertEqual(
            [c for c in session.exec_calls if "zipfile.ZipFile" not in c],
            ["ls templates"],
        )
        # Re-ask carried the observation; first request did not.
        self.assertNotIn(
            "not valid JSON", str(seen_messages[0][-1].get("content", ""))
        )
        observation = seen_messages[1][-1]["content"]
        self.assertIn("not valid JSON", observation)
        self.assertIn("SHORT arguments", observation)
        self.assertIn("nothing ran", observation)
        # Temperature: base -> bumped for the re-ask -> base again.
        self.assertEqual(
            seen_temperatures,
            [harness.MODEL_TEMPERATURE, 0.3, harness.MODEL_TEMPERATURE],
        )
        # Partial bad arguments were logged, not lost with the error.
        self.assertTrue(
            any(
                "bad tool-call JSON" in log and "tool=bash" in log
                for log in session.logs
            )
        )

    async def test_bad_json_exhaustion_stops_gracefully_bounded(self) -> None:
        """A model stuck on bad JSON must not burn retries forever --
        and exhaustion ends normally (checkpoint exportable), not as
        a raised harness error."""
        calls = {"n": 0}
        seen_messages: list[list[dict]] = []
        seen_temperatures: list[float | None] = []

        class AlwaysBadModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                seen_messages.append([dict(m) for m in messages])
                seen_temperatures.append(temperature)
                raise _FakeBadToolJsonError()

        old = harness.choose_model
        harness.choose_model = lambda: AlwaysBadModel()  # type: ignore[assignment]
        try:
            session = FakeSession()
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old
        # Initial attempt + bounded recovery re-asks, then stop.
        self.assertEqual(calls["n"], harness.MAX_BAD_TOOL_JSON_RETRIES + 1)
        self.assertIn("Run stopped early", final)
        self.assertIn("bad tool-call JSON", final)
        self.assertEqual(seen_temperatures, [0.2, 0.3, 0.4, 0.4])
        # One observation, escalated in place to the simplest-call form.
        observations = [
            m
            for m in seen_messages[-1]
            if "not valid JSON" in str(m.get("content", ""))
        ]
        self.assertEqual(len(observations), 1)
        self.assertIn("simplest possible", observations[0]["content"])
        self.assertIn("under 300 characters", observations[0]["content"])
        self.assertTrue(
            any("recovery retries exhausted" in log for log in session.logs)
        )
        # No verbatim-replay backoff was used for this error class.
        self.assertFalse(any("again in" in log for log in session.logs))


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    """Run #12: ~47 turns, 6 h, killed with nothing on disk."""

    def test_budget_stage_thresholds(self) -> None:
        stage = harness._budget_stage
        self.assertIsNone(stage(0, 0, 0))
        self.assertIsNone(stage(harness.CHECKPOINT_TURN - 1, 0, 0))
        self.assertEqual(stage(harness.CHECKPOINT_TURN, 0, 0), "checkpoint")
        self.assertEqual(stage(harness.WRAPUP_TURN, 0, 0), "wrapup")
        self.assertEqual(stage(harness.HARD_TURN, 0, 0), "hard")
        # Time and token clocks trigger independently of turns.
        self.assertEqual(stage(1, harness.WRAPUP_ELAPSED_SEC, 0), "wrapup")
        self.assertEqual(stage(1, harness.HARD_ELAPSED_SEC, 0), "hard")
        self.assertEqual(stage(1, 0, harness.WRAPUP_TOKENS), "wrapup")
        self.assertEqual(stage(1, 0, harness.HARD_TOKENS), "hard")
        # Attempt clock (100 requests/day from 2026-12-14): retries
        # count, so a retry-heavy run wraps up on attempts alone.
        self.assertEqual(
            stage(1, 0, 0, harness.WRAPUP_ATTEMPTS), "wrapup"
        )
        self.assertEqual(stage(1, 0, 0, harness.HARD_ATTEMPTS), "hard")
        # Hard outranks wrapup when a run jumps straight past both.
        self.assertEqual(
            stage(harness.WRAPUP_TURN, harness.HARD_ELAPSED_SEC, 0), "hard"
        )
        # Request accounting for a full run fits the day: workflow
        # probe (<= 3) + harness attempts + 1 summary call stays
        # inside the proxy's 85 backstop and the 100/day cap.
        self.assertLessEqual(3 + harness.HARD_ATTEMPTS + 1, 85)
        # Token accounting at requested size: hard stop fires before
        # the 200k/day wall even if every turn requests the full pair.
        pair = harness.PROMPT_TOKEN_BUDGET + harness.MAX_OUTPUT_TOKENS
        self.assertLess(harness.HARD_TOKENS, 200_000)
        self.assertLess(harness.HARD_TOKENS + pair, 200_000)

    async def test_checkpoint_wrapup_hard_injected_in_order(self) -> None:
        """Multi-turn run: checkpoint, then wrap-up, then tools off."""
        model = ScriptedModel(
            [
                _tool_reply("ls"),
                _tool_reply("ls project"),
                _tool_reply("ls templates"),
                _tool_reply("ls output"),
                _reply("Summary: deliverable written and verified."),
            ]
        )
        old_model = harness.choose_model
        old = (
            harness.CHECKPOINT_TURN,
            harness.WRAPUP_TURN,
            harness.HARD_TURN,
        )
        harness.choose_model = lambda: model  # type: ignore[assignment]
        harness.CHECKPOINT_TURN = 2
        harness.WRAPUP_TURN = 3
        harness.HARD_TURN = 4
        try:
            session = FakeSession()
            session.instruction = (
                f"Write your deliverable to `{DELIVERABLE}`."
            )
            # exec order: tool, tool, checkpoint check, tool, wrapup
            # check, tool, hard check. Deliverable missing at checkpoint
            # and wrap-up, present by the hard stop.
            session.exec_outputs = [
                "ok\n", "ok\n", "MISSING\n", "ok\n", "MISSING\n",
                "ok\n", "OK\n",
            ]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old_model
            (
                harness.CHECKPOINT_TURN,
                harness.WRAPUP_TURN,
                harness.HARD_TURN,
            ) = old
        self.assertIn("Summary: deliverable written", final)
        # Checkpoint order rides the 3rd request, wrap-up the 4th,
        # budget-exhausted the 5th; none of them earlier.
        req3 = str(model.seen_messages[2][-1].get("content", ""))
        self.assertIn("Budget checkpoint", req3)
        self.assertIn("FIRST COMPLETE", req3)
        self.assertIn(DELIVERABLE, req3)
        req4 = str(model.seen_messages[3][-1].get("content", ""))
        self.assertIn("WRAP-UP", req4)
        self.assertIn("Stop exploring", req4)
        req5 = str(model.seen_messages[4][-1].get("content", ""))
        self.assertIn("Budget exhausted", req5)
        # Tools stay on through wrap-up, off at the hard stop.
        self.assertEqual(
            model.seen_tool_choices, ["auto", "auto", "auto", "auto", "none"]
        )
        # Each stage logged once with the deliverable state.
        stage_logs = [log for log in session.logs if "budget stage" in log]
        self.assertEqual(len(stage_logs), 3)
        self.assertIn("deliverable=missing", stage_logs[0])
        self.assertIn("deliverable=ok", stage_logs[2])

    async def test_token_budget_forces_wrapup(self) -> None:
        """Charged tokens alone (few turns) must trigger wrap-up."""
        model = ScriptedModel(
            [_tool_reply("ls"), _tool_reply("ls output"), _reply("Done.")]
        )
        old_model = harness.choose_model
        old_tokens = harness.WRAPUP_TOKENS
        harness.choose_model = lambda: model  # type: ignore[assignment]
        harness.WRAPUP_TOKENS = 15  # one reply charges 10 in + 10 out
        try:
            session = FakeSession()
            session.exec_outputs = ["ok\n", "MISSING\n", "ok\n", "OK\n"]
            final = await harness.solve(session)  # type: ignore[arg-type]
        finally:
            harness.choose_model = old_model
            harness.WRAPUP_TOKENS = old_tokens
        self.assertEqual(final, "Done.")
        req2 = str(model.seen_messages[1][-1].get("content", ""))
        self.assertIn("WRAP-UP", req2)

    def test_system_prompt_planning_discipline(self) -> None:
        # Run #12 explored for ~47 turns without writing anything.
        self.assertIn("do not re-read task.md", harness.SYSTEM)
        self.assertIn("batch independent inspections", harness.SYSTEM)
        self.assertIn("progress-state block", harness.SYSTEM)
        self.assertIn("never repeat a", harness.SYSTEM)
        self.assertIn("first complete version", harness.SYSTEM)
        # Run #15: tool call first, files in append chunks.
        self.assertIn("tool call first", harness.SYSTEM)
        self.assertIn("append=true", harness.SYSTEM)
        # Run #16: absolute paths, inspect templates, unzip -l
        # self-check before the summary.
        self.assertIn("absolute paths", harness.SYSTEM)
        self.assertIn("templates/", harness.SYSTEM)
        self.assertIn("unzip -l", harness.SYSTEM)
        # Run #17: extraction first, invented values / fake
        # formats score 0 and are format-checked.
        self.assertIn("Extraction first", harness.SYSTEM)
        self.assertIn("notes file", harness.SYSTEM)
        self.assertIn("invented values", harness.SYSTEM)
        self.assertIn("renamed .xlsx", harness.SYSTEM)
        self.assertIn("format-checks", harness.SYSTEM)
        # Run #18: extraction timeboxed, per-file schedule,
        # no regenerating produced files, short scripts.
        self.assertIn("turns 1-6", harness.SYSTEM)
        self.assertIn("turn deadline", harness.SYSTEM)
        self.assertIn("Never regenerate", harness.SYSTEM)
        self.assertIn("all files valid first", harness.SYSTEM)



class _FakeBudgetExhaustedError(Exception):
    """Stands in for the proxy's local 400 request-budget refusal."""

    def __init__(self) -> None:
        super().__init__(
            "Error code: 400 - {'error': {'message': 'groq request budget "
            "exhausted: 85/85 upstream attempts used this run', "
            "'type': 'request_budget_exhausted'}}"
        )
        self.status_code = 400


class DeadlineRetryTests(unittest.IsolatedAsyncioTestCase):
    """Run #13: layered retry waits blocked turns for tens of minutes,
    the hard stop never got checked, step timeout killed the run with
    nothing exported. One retry owner, deadline-bounded waits/calls,
    quota-wall graceful stop, attempt budget, proactive pacing."""

    def _patch_sleep(self) -> list[float]:
        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        old = harness._sleep
        harness._sleep = fake_sleep  # type: ignore[assignment]
        self.addCleanup(setattr, harness, "_sleep", old)
        return sleeps

    def _patch_model(self, model: object) -> None:
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(setattr, harness, "choose_model", old)

    async def test_quota_wall_stops_gracefully_without_retry(self) -> None:
        """Retry-After in hours = dead daily quota: stop, do not wait."""
        calls = {"n": 0}

        class QuotaWallModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                raise _FakeRateLimitError("3600")

        sleeps = self._patch_sleep()
        self._patch_model(QuotaWallModel())
        session = FakeSession()
        session.exec_outputs = ["OK\n"]  # deliverable present on disk
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(calls["n"], 1)  # no retry burned
        self.assertEqual(sleeps, [])  # and no wait served
        self.assertIn("quota wall", final)
        self.assertIn("is ok", final)

    async def test_retry_wait_exceeding_deadline_stops_gracefully(self) -> None:
        """A wait that does not fit the remaining budget is not served."""
        calls = {"n": 0}

        class WindowModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                raise _FakeRateLimitError("120")  # window, not quota wall

        sleeps = self._patch_sleep()
        self._patch_model(WindowModel())
        old_hard = harness.HARD_ELAPSED_SEC
        harness.HARD_ELAPSED_SEC = 300.0  # 60 s before the reserve
        self.addCleanup(setattr, harness, "HARD_ELAPSED_SEC", old_hard)
        session = FakeSession()
        session.exec_outputs = ["OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(calls["n"], 1)
        self.assertEqual(sleeps, [])
        self.assertIn("exceeds the remaining session budget", final)

    async def test_transient_retries_bounded_then_graceful(self) -> None:
        """Short 429s retry at most MAX_TRANSIENT_RETRIES, then stop."""
        calls = {"n": 0}

        class AlwaysLimitedModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                raise _FakeRateLimitError("0")

        sleeps = self._patch_sleep()
        self._patch_model(AlwaysLimitedModel())
        session = FakeSession()
        session.exec_outputs = ["MISSING\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(calls["n"], harness.MAX_TRANSIENT_RETRIES + 1)
        self.assertEqual(sleeps, [5.0, 15.0, 30.0])
        self.assertIn("transient model failures exhausted", final)

    async def test_proxy_budget_refusal_stops_gracefully(self) -> None:
        """The proxy's 85-attempt backstop ends the run, not crashes it."""
        calls = {"n": 0}

        class BudgetModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                calls["n"] += 1
                raise _FakeBudgetExhaustedError()

        self._patch_sleep()
        self._patch_model(BudgetModel())
        session = FakeSession()
        session.exec_outputs = ["OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(calls["n"], 1)
        self.assertIn("request budget exhausted", final)
        self.assertIn("is ok", final)

    async def test_attempt_budget_forces_wrapup_then_hard(self) -> None:
        """Attempts (retries included) are a budget clock of their own."""
        model = ScriptedModel(
            [
                _tool_reply("ls"),
                _tool_reply("ls project"),
                _tool_reply("ls output"),
                _reply("Summary."),
            ]
        )
        self._patch_model(model)
        old = (harness.WRAPUP_ATTEMPTS, harness.HARD_ATTEMPTS)
        harness.WRAPUP_ATTEMPTS = 2
        harness.HARD_ATTEMPTS = 3
        self.addCleanup(
            lambda: setattr(harness, "WRAPUP_ATTEMPTS", old[0])
        )
        self.addCleanup(lambda: setattr(harness, "HARD_ATTEMPTS", old[1]))
        session = FakeSession()
        # exec order: tool, tool, wrapup check, tool, hard check.
        session.exec_outputs = ["ok\n", "ok\n", "MISSING\n", "ok\n", "OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Summary.")
        req3 = str(model.seen_messages[2][-1].get("content", ""))
        self.assertIn("WRAP-UP", req3)
        req4 = str(model.seen_messages[3][-1].get("content", ""))
        self.assertIn("Budget exhausted", req4)
        self.assertEqual(
            model.seen_tool_choices, ["auto", "auto", "auto", "none"]
        )

    def test_pace_interval_scales_with_request_size(self) -> None:
        pair = harness.PROMPT_TOKEN_BUDGET + harness.MAX_OUTPUT_TOKENS
        interval = harness._pace_interval_sec(pair, 8_000.0)
        self.assertAlmostEqual(interval, 45.0, places=1)  # 5736 pair
        self.assertEqual(harness._pace_interval_sec(pair, 0.0), 0.0)
        self.assertEqual(harness._pace_interval_sec(100_000, 8_000.0), 75.0)
        self.assertEqual(harness._pace_interval_sec(10, 8_000.0), 10.0)

    async def test_pacing_spaces_calls_against_window(self) -> None:
        """Second call waits for the per-minute window, deadline-capped."""
        model = ScriptedModel([_tool_reply("ls"), _reply("Done.")])
        sleeps = self._patch_sleep()
        self._patch_model(model)
        old_env = os.environ.get("PLE_PACE_TPM")
        os.environ["PLE_PACE_TPM"] = "8000"
        self.addCleanup(
            lambda: os.environ.__setitem__("PLE_PACE_TPM", old_env or "0")
        )
        session = FakeSession()
        session.exec_outputs = ["ok\n", "OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Done.")
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 10.0)
        self.assertLess(sleeps[0], 75.0)
        self.assertTrue(any("pacing:" in log for log in session.logs))

    async def test_deadline_gate_forces_summary_only(self) -> None:
        """Inside the summary reserve, no new tool turn may start."""
        model = ScriptedModel([_reply("Summary only.")])
        self._patch_model(model)
        old_hard = harness.HARD_ELAPSED_SEC
        harness.HARD_ELAPSED_SEC = 100.0  # already inside the 240 s reserve
        self.addCleanup(setattr, harness, "HARD_ELAPSED_SEC", old_hard)
        session = FakeSession()
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Summary only.")
        self.assertEqual(model.seen_tool_choices, ["none"])
        req1 = str(model.seen_messages[0][-1].get("content", ""))
        self.assertIn("Time budget exhausted", req1)

    async def test_call_timeout_stops_gracefully(self) -> None:
        """A hung generation cannot block the session clock (run #13)."""

        class HangingModel:
            async def complete(self, messages, tools, tool_choice, timeout, max_tokens=None, temperature=None):
                await asyncio.sleep(5)
                return _reply("too late")

        self._patch_model(HangingModel())
        old = (harness.HARD_ELAPSED_SEC, harness.SUMMARY_RESERVE_SEC)
        harness.HARD_ELAPSED_SEC = 0.3
        harness.SUMMARY_RESERVE_SEC = 0.1
        self.addCleanup(
            lambda: setattr(harness, "HARD_ELAPSED_SEC", old[0])
        )
        self.addCleanup(
            lambda: setattr(harness, "SUMMARY_RESERVE_SEC", old[1])
        )
        session = FakeSession()
        session.exec_outputs = ["OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertIn("exceeded the session deadline", final)


class BehaviorGuardTests(unittest.IsolatedAsyncioTestCase):
    """Run #14: clean completion, score 0, model looped on repeats."""

    def _patch_model(self, model) -> None:
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))

    async def test_progress_state_injected_updated_and_untrimmable(self) -> None:
        model = ScriptedModel(
            [
                _tool_reply("ls templates"),
                _reply(
                    "",
                    calls=[
                        {
                            "id": "c2",
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "/app/output/gen.py", "content": "x=1"}
                            ),
                        }
                    ],
                    finish="tool_calls",
                ),
                _reply("Done."),
            ]
        )
        self._patch_model(model)
        session = FakeSession()
        session.instruction = f"Write your deliverable to `{DELIVERABLE}`."
        session.exec_outputs = ["ok\n", "OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Done.")
        # State rides right after the instruction from the first request.
        state0 = model.seen_messages[0][2]["content"]
        self.assertIn("harness progress state", state0)
        self.assertIn(DELIVERABLE, state0)
        self.assertIn("nothing yet", state0)
        # By the third request it remembers the ls and the written file.
        state2 = model.seen_messages[2][2]["content"]
        self.assertIn("ls templates", state2)
        self.assertIn("gen.py", state2)
        self.assertIn("do NOT repeat", state2)
        # The trimmer never touches the user-role state block.
        messages: list[dict] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "instruction"},
            {"role": "user", "content": state2},
        ] + [
            {"role": "tool", "content": "y" * 3000} for _ in range(6)
        ]
        for _ in range(10):
            if not await harness._trim_context(session, messages, "test"):  # type: ignore[arg-type]
                break
        self.assertEqual(messages[2]["content"], state2)

    async def test_repeat_inspections_warned_then_blocked(self) -> None:
        def read_reply() -> harness.ModelReply:
            return _reply(
                "",
                calls=[
                    {
                        "id": "r1",
                        "name": "read_file",
                        "arguments": json.dumps({"path": "/app/task.md"}),
                    }
                ],
                finish="tool_calls",
            )

        model = ScriptedModel(
            [
                read_reply(),
                read_reply(),  # 2nd read: blocked, not executed
                _tool_reply("ls templates"),
                _tool_reply("ls templates | head -n 200"),  # same step: warn
                _tool_reply("ls templates"),  # 3rd: blocked
                _reply("Done."),
            ]
        )
        self._patch_model(model)
        session = FakeSession()
        session.files["/app/task.md"] = b"spec"
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Done.")
        # ls actually executed twice; the 3rd was refused in-harness.
        ls_calls = [c for c in session.exec_calls if c.startswith("ls templates")]
        self.assertEqual(len(ls_calls), 2)
        tool_texts = [
            str(m.get("content", ""))
            for req in model.seen_messages
            for m in req
            if m.get("role") == "tool"
        ]
        self.assertTrue(any("BLOCKED repeat" in t for t in tool_texts))
        self.assertTrue(any("REPEAT x2" in t for t in tool_texts))
        self.assertTrue(
            any("repeat blocked" in log for log in session.logs)
        )

    def test_repeat_verdict_thresholds_and_keys(self) -> None:
        ls = {"name": "bash", "arguments": json.dumps({"command": "ls templates"})}
        entry = ["bash ls templates", 1, 3, "exit code 0"]
        # 2nd inspection warns in explore, blocks in wrap-up; 3rd blocks.
        self.assertEqual(harness._repeat_verdict(ls, entry, "explore"), "warn")
        self.assertEqual(harness._repeat_verdict(ls, entry, "wrapup"), "block")
        entry[1] = 2
        self.assertEqual(harness._repeat_verdict(ls, entry, "explore"), "block")
        # Zip verification is never blocked.
        verify = {
            "name": "bash",
            "arguments": json.dumps({"command": "unzip -l output/submission.zip"}),
        }
        self.assertEqual(
            harness._repeat_verdict(verify, entry, "wrapup"), "warn"
        )
        # Cosmetic pipe variants share a key; generator re-runs get a
        # fresh key after a write (generation bump), inspections don't.
        piped = {
            "name": "bash",
            "arguments": json.dumps({"command": "ls  templates | head -5"}),
        }
        self.assertEqual(
            harness._call_key(ls, 0), harness._call_key(piped, 7)
        )
        gen = {
            "name": "bash",
            "arguments": json.dumps({"command": "python3 gen.py"}),
        }
        self.assertNotEqual(
            harness._call_key(gen, 0), harness._call_key(gen, 1)
        )

    async def test_checkpoint_reminder_repeats_until_deliverable(self) -> None:
        model = ScriptedModel(
            [
                _tool_reply("ls a"),
                _tool_reply("ls b"),
                _tool_reply("ls c"),
                _reply("Done, zip verified."),
            ]
        )
        self._patch_model(model)
        old = harness.CHECKPOINT_TURN
        harness.CHECKPOINT_TURN = 1
        self.addCleanup(lambda: setattr(harness, "CHECKPOINT_TURN", old))
        session = FakeSession()
        session.instruction = f"Write your deliverable to `{DELIVERABLE}`."
        # tool, checkpoint check, tool, reminder check, tool,
        # present check, guard check
        session.exec_outputs = [
            "ok\n", "MISSING\n", "ok\n", "MISSING\n", "ok\n", "OK\n", "OK\n",
        ]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertIn("Done, zip verified", final)
        req2 = str(model.seen_messages[1][-1].get("content", ""))
        self.assertIn("Budget checkpoint", req2)
        req3 = str(model.seen_messages[2][-1].get("content", ""))
        self.assertIn("CHECKPOINT REMINDER #1", req3)
        self.assertIn(DELIVERABLE, req3)
        self.assertIn("only", req3)
        # Small-step wording (run #15) and the one-shot checkpoint
        # order leaves the prompt once the reminder rides.
        self.assertIn("append=true", req3)
        self.assertIn("one file per turn", req3)
        self.assertNotIn(
            "Budget checkpoint", str(model.seen_messages[2])
        )
        # Once the zip exists the reminder is gone from the request.
        req4 = str(model.seen_messages[3])
        self.assertNotIn("REMINDER", req4)
        self.assertTrue(
            any("deliverable reminder #1" in log for log in session.logs)
        )
        self.assertTrue(
            any("reminders stop" in log for log in session.logs)
        )
        # State block tracked the deliverable status along the way.
        self.assertIn(
            "missing", model.seen_messages[2][2]["content"]
        )
        self.assertIn(": ok", model.seen_messages[3][2]["content"])

class ContentGateTests(unittest.IsolatedAsyncioTestCase):
    """Run #16: empty-folder zip waved through, done after 7 requests."""

    REQUIRED = [
        "lateral_schedule.xlsx",
        "diaphragm_plan.dxf",
        "constraint_register.xlsx",
        "calculations.pdf",
        "design_basis.md",
    ]

    def _session(self) -> FakeSession:
        session = FakeSession()
        listed = "\n".join(
            f"**{n}. `{name}`** -- description"
            for n, name in enumerate(self.REQUIRED, 1)
        )
        session.instruction = (
            "You are working in /filesystem/task. Write your "
            f"deliverable to `{DELIVERABLE}` containing exactly "
            f"these five files:\n{listed}\nRead `task.md` first; "
            "templates are in `templates/`."
        )
        return session

    def _patch_model(self, model) -> None:
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))

    def test_required_files_parsed_from_instruction(self) -> None:
        session = self._session()
        self.assertEqual(
            harness._required_files(session.instruction), self.REQUIRED
        )
        # Conservative fallback: backtick deliverable names only --
        # not task.md, not templates, not the zip itself.
        self.assertEqual(
            harness._required_files(
                "Deliver `report.pdf` and `data.csv`; read `task.md` "
                "and `schedule_template.xlsx`; zip into "
                "`output/submission.zip`."
            ),
            ["report.pdf", "data.csv"],
        )
        self.assertEqual(
            harness._required_files("Write the deliverable, then summarise."),
            [],
        )

    def test_zip_check_script_on_real_zips(self) -> None:
        """The container check itself, run locally on real archives."""
        import subprocess
        import tempfile
        import zipfile

        def check(path: str, required: list[str]) -> tuple[int, str]:
            run = subprocess.run(
                [
                    sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
                    path, ",".join(required),
                ],
                capture_output=True, text=True,
            )
            return run.returncode, run.stdout.strip()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "submission.zip")
            # Run #16 exactly: empty dir + .keep.
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("output/", "")
                z.writestr("output/.keep", "")
            code, out = check(path, self.REQUIRED)
            self.assertEqual(code, 0)
            self.assertTrue(out.startswith("HOLLOW missing: "), out)
            self.assertIn("entries: output/, output/.keep", out)
            # One real file, one 0-byte required file: both defects
            # named (0-byte counts as missing).
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("output/lateral_schedule.xlsx", b"x" * 100)
                z.writestr("output/design_basis.md", b"")
            code, out = check(path, self.REQUIRED)
            self.assertTrue(out.startswith("INCOMPLETE missing: "), out)
            self.assertIn("diaphragm_plan.dxf", out)
            self.assertIn("design_basis.md", out)
            self.assertNotIn("lateral_schedule.xlsx", out)
            # All five real-shaped, nested under output/: ok.
            with zipfile.ZipFile(path, "w") as z:
                for name, data in _good_shapes().items():
                    z.writestr(f"output/{name}", data)
            self.assertEqual(check(path, self.REQUIRED), (0, "OK 5 files"))
            # No required list: any real file passes, hollow does not.
            self.assertEqual(check(path, []), (0, "OK 5 files"))
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(".gitkeep", "")
            self.assertTrue(check(path, [])[1].startswith("HOLLOW"))
            # Not a zip at all: nonzero exit, shell reports INVALID.
            with open(path, "wb") as fh:
                fh.write(b"not a zip at all........")
            self.assertNotEqual(check(path, self.REQUIRED)[0], 0)

    async def test_hollow_then_incomplete_bounced_then_ok(self) -> None:
        """Done-claims bounce until the zip holds the real files."""
        model = ScriptedModel(
            [
                _tool_reply("cd /filesystem/task && zip -r output/submission.zip output"),
                _reply("Done, placeholder zipped."),
                _tool_reply("python3 build.py"),
                _reply("Done, schedule written."),
                _tool_reply("python3 finish.py && unzip -l output/submission.zip"),
                _reply("Done, all five files verified."),
            ]
        )
        self._patch_model(model)
        session = self._session()
        session.exec_outputs = [
            "ok\n",
            "HOLLOW entries: output/, output/.keep\n",
            "ok\n",
            "INCOMPLETE missing: diaphragm_plan.dxf, calculations.pdf\n",
            "ok\n",
            "OK 5 files\n",
        ]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertIn("Done, all five files verified.", final)
        bounce1 = model.seen_messages[2][-1]["content"]
        self.assertIn("no real files", bounce1)
        self.assertIn("output/.keep", bounce1)
        self.assertIn("absolute paths", bounce1)
        self.assertIn("unzip -l", bounce1)
        bounce2 = model.seen_messages[4][-1]["content"]
        self.assertIn("missing: diaphragm_plan.dxf, calculations.pdf", bounce2)
        self.assertTrue(
            any("done gate bounce #1" in log for log in session.logs)
        )
        self.assertTrue(
            any("done gate bounce #2" in log for log in session.logs)
        )

    async def test_done_gate_not_bypassed_by_prose_nudge_cap(self) -> None:
        """Exhausted prose nudges must not wave a hollow zip through."""
        model = ScriptedModel(
            [
                _reply("Plan one."),
                _reply("Plan two."),
                _reply("Plan three."),
                _tool_reply("zip -r output/submission.zip output"),
                _reply("Done."),
                _tool_reply("python3 build.py"),
                _reply("Done for real."),
            ]
        )
        self._patch_model(model)
        session = self._session()
        session.exec_outputs = [
            "ok\n",
            "HOLLOW entries: output/, output/.keep\n",
            "ok\n",
            "OK 5 files\n",
        ]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertIn("Done for real.", final)
        self.assertTrue(
            any("done gate bounce #1" in log for log in session.logs)
        )


def _xlsx_bytes(cells: int = 12) -> bytes:
    """Minimal real xlsx: workbook + one worksheet with cells."""
    import io
    import zipfile

    buf = io.BytesIO()
    sheet = "".join(
        f'<c r="A{i}"><v>{i}</v></c>' for i in range(1, cells + 1)
    )
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet><sheetData><row>{sheet}</row></sheetData>"
            "</worksheet>",
        )
    return buf.getvalue()


def _pdf_bytes(lines: int = 20) -> bytes:
    """Minimal real PDF: FlateDecode stream with Tj text."""
    import zlib

    content = "BT " + " ".join(
        f"(Calculation line {i} value {i * 3}.5 kip) Tj T*"
        for i in range(lines)
    ) + " ET"
    stream = zlib.compress(content.encode())
    return (
        b"%PDF-1.4\n1 0 obj<</Length " + str(len(stream)).encode()
        + b"/Filter/FlateDecode>>stream\n" + stream
        + b"\nendstream endobj\n%%EOF"
    )


def _good_shapes() -> dict[str, bytes]:
    dxf = "0\nSECTION\n2\nENTITIES\n" + "".join(
        f"0\nLINE\n8\nL{i}\n10\n{i}.0\n20\n0.0\n11\n{i + 1}.0\n21\n1.0\n"
        for i in range(5)
    ) + "0\nENDSEC\n0\nEOF\n"
    return {
        "lateral_schedule.xlsx": _xlsx_bytes(),
        "diaphragm_plan.dxf": dxf.encode(),
        "constraint_register.xlsx": _xlsx_bytes(),
        "calculations.pdf": _pdf_bytes(),
        "design_basis.md": ("# Basis\n" + "Value 12.5 kip/in per clause 3.4.\n" * 40).encode(),
    }


class QualityGateTests(unittest.IsolatedAsyncioTestCase):
    """Run #17: form complete, placeholder content, still 0."""

    REQUIRED = ContentGateTests.REQUIRED

    def _check(self, files: dict[str, bytes]) -> str:
        import subprocess
        import tempfile
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "submission.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)
            run = subprocess.run(
                [sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
                 path, ",".join(self.REQUIRED)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout.strip()

    def test_run17_shapes_are_placeholder_named(self) -> None:
        files = _good_shapes()
        # Run #17 exactly: empty-section DXF (149 B, zero
        # entities), constraint_register.xlsx = renamed CSV with
        # invented values, one placeholder PDF page (~83 chars
        # of text). Real xlsx + long md pass.
        files["diaphragm_plan.dxf"] = (
            b"0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nSECTION\n2\n"
            b"TABLES\n0\nENDSEC\n0\nSECTION\n2\nBLOCKS\n0\n"
            b"ENDSEC\n0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n"
        )
        files["constraint_register.xlsx"] = (
            b"Document,Clause,Requirement,Value,Units,Items\n"
            b"SpecDoc1,1.2,Stiffness,500,kip/in,DeckZones\n"
            b"SpecDoc2,3.4,Load,200,plf,ShearWalls\n"
        )
        files["calculations.pdf"] = _pdf_bytes(lines=1)
        out = self._check(files)
        self.assertTrue(out.startswith("PLACEHOLDER "), out)
        self.assertIn("diaphragm_plan.dxf: dxf only 0 entities", out)
        self.assertIn(
            "constraint_register.xlsx: not a real xlsx", out)
        self.assertIn("calculations.pdf: pdf only", out)
        self.assertNotIn("lateral_schedule.xlsx", out)
        self.assertNotIn("design_basis.md", out)

    def test_good_shapes_pass_and_floors_are_conservative(self) -> None:
        self.assertEqual(self._check(_good_shapes()), "OK 5 files")
        # Short md / thin xlsx are placeholders; binary DXF and
        # a large figure-heavy PDF are not false-killed.
        files = _good_shapes()
        files["design_basis.md"] = b"# Basis\nGeneric prose.\n"
        self.assertIn("design_basis.md", self._check(files))
        files = _good_shapes()
        files["lateral_schedule.xlsx"] = _xlsx_bytes(cells=3)
        self.assertIn("only 3 cells", self._check(files))
        files = _good_shapes()
        files["diaphragm_plan.dxf"] = b"AutoCAD Binary DXF\x00\x01"
        files["calculations.pdf"] = b"%PDF-1.4\n" + b"x" * 21000
        self.assertEqual(self._check(files), "OK 5 files")

    async def test_placeholder_done_claim_bounced_then_ok(self) -> None:
        model = ScriptedModel(
            [
                _tool_reply("zip -r output/submission.zip output"),
                _reply("Done, all five files."),
                _tool_reply("python3 rebuild.py"),
                _reply("Done, rebuilt for real."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))
        session = FakeSession()
        session.instruction = f"Write your deliverable to `{DELIVERABLE}`."
        session.exec_outputs = [
            "ok\n",
            "PLACEHOLDER constraint_register.xlsx: not a real "
            "xlsx (no zip structure)\n",
            "ok\n",
            "OK 5 files\n",
        ]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertIn("Done, rebuilt for real.", final)
        bounce = model.seen_messages[2][-1]["content"]
        self.assertIn("format/substance checks", bounce)
        self.assertIn("constraint_register.xlsx", bounce)
        self.assertIn("extracted from the governing documents", bounce)

    def test_progress_state_tracks_extraction(self) -> None:
        state = harness.ProgressState(DELIVERABLE)
        self.assertIn("Extracted values: NOT yet", state.render(0))
        self.assertIn("EXTRACT now, hard deadline turn 6", state.render(0))
        state.record(
            ("write_file", "/app/notes.md", 1, 10),
            "write_file .../notes.md", 1, "ok",
            {"name": "write_file",
             "arguments": json.dumps(
                 {"path": "/app/notes.md", "content": "x"})},
        )
        self.assertTrue(state.extracted)
        self.assertIn("Extracted values: notes written", state.render(1))


class PacingTests(unittest.IsolatedAsyncioTestCase):
    """Run #18: 1 of 5 files -- ls loops, regen loop, stale zip."""

    REQUIRED = ContentGateTests.REQUIRED

    def test_schedule_deadlines_and_overdue_write_order(self) -> None:
        state = harness.ProgressState(DELIVERABLE, self.REQUIRED)
        # Extraction timebox, then per-file deadlines 8/10/12/14/16.
        self.assertIn("hard deadline turn 6", state.render(0))
        self.assertEqual(
            [state.deadline_for(n) for n in self.REQUIRED],
            [8, 10, 12, 14, 16],
        )
        # Past the timebox with no notes: writing is ordered
        # anyway, next file named, no more exploring.
        text = state.render(7)
        self.assertIn("WRITE lateral_schedule.xlsx by turn 8", text)
        self.assertIn("all valid first", text)
        self.assertIn("Notes unfinished", text)
        # Overdue is called out; missing list drives next file.
        state.update_deliverable(
            "incomplete",
            "missing: calculations.pdf, design_basis.md; "
            "harness zipped loose: diaphragm_plan.dxf "
            "(do not regenerate)",
        )
        self.assertEqual(state.next_file(), "calculations.pdf")
        text = state.render(15)
        self.assertIn("WRITE calculations.pdf by turn 14 (OVERDUE)", text)
        self.assertIn("2 file(s) left", text)

    def test_check_repackages_loose_required_files(self) -> None:
        """#18 shape: zip has 1 file, 2 more loose beside it."""
        import subprocess
        import tempfile
        import zipfile

        shapes = _good_shapes()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "submission.zip")
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(
                    "lateral_schedule.xlsx",
                    shapes["lateral_schedule.xlsx"],
                )
            for name in ("diaphragm_plan.dxf", "constraint_register.xlsx"):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(shapes[name])
            run = subprocess.run(
                [sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
                 path, ",".join(self.REQUIRED)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            out = run.stdout.strip()
            self.assertTrue(
                out.startswith(
                    "INCOMPLETE missing: calculations.pdf, "
                    "design_basis.md"
                ), out,
            )
            self.assertIn("harness zipped loose:", out)
            self.assertEqual(
                sorted(zipfile.ZipFile(path).namelist()),
                ["constraint_register.xlsx", "diaphragm_plan.dxf",
                 "lateral_schedule.xlsx"],
            )
            # Missing zip + all five loose: packaged and OK.
            os.remove(path)
            for name, data in shapes.items():
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(data)
            run = subprocess.run(
                [sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
                 path, ",".join(self.REQUIRED)],
                capture_output=True, text=True,
            )
            self.assertTrue(
                run.stdout.strip().startswith("OK 5 files"),
                run.stdout,
            )

    async def test_regen_of_produced_file_blocked_next_named(self) -> None:
        out_dir = os.path.dirname(DELIVERABLE)
        gen = (
            f"python3 gen.py {out_dir}/constraint_register.xlsx"
        )
        model = ScriptedModel(
            [
                _tool_reply(gen),
                _tool_reply(gen),  # regen while others missing
                _tool_reply(
                    f"python3 gen.py {out_dir}/calculations.pdf"
                ),
                _reply("Done."),
            ]
        )
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))
        session = ContentGateTests()._session()
        # tool, tool(blocked, no exec), tool, done-gate check
        session.exec_outputs = ["ok\n", "ok\n", "OK 5 files\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Done.")
        gen_calls = [c for c in session.exec_calls if "gen.py" in c]
        self.assertEqual(len(gen_calls), 2)  # regen never executed
        tool_texts = [
            str(m.get("content", ""))
            for req in model.seen_messages
            for m in req
            if m.get("role") == "tool"
        ]
        blocked = [t for t in tool_texts if "BLOCKED regeneration" in t]
        self.assertGreaterEqual(len(blocked), 1)
        self.assertIn("constraint_register.xlsx is already produced",
                      blocked[0])
        self.assertIn("lateral_schedule.xlsx", blocked[0])
        self.assertTrue(
            any("regen blocked" in log for log in session.logs)
        )

    def test_reasoning_stages_write_low_improve_medium(self) -> None:
        old_model = harness.MODEL
        old_env = os.environ.pop("REASONING_EFFORT", None)
        harness.MODEL = "gpt-oss-120b"
        try:
            self.assertEqual(harness._reasoning_effort("explore"), "high")
            self.assertEqual(harness._reasoning_effort("write"), "low")
            self.assertEqual(
                harness._reasoning_effort("checkpoint"), "low")
            self.assertEqual(harness._reasoning_effort("improve"), "medium")
        finally:
            harness.MODEL = old_model
            if old_env is not None:
                os.environ["REASONING_EFFORT"] = old_env


class TruncationGuardTests(unittest.IsolatedAsyncioTestCase):
    """Run #15: replies truncated before the tool call, score 0."""

    def _patch_model(self, model) -> None:
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))

    def _truncated(self) -> harness.ModelReply:
        return _reply("GIANT PLAN " * 100, finish="length")

    async def test_truncated_reply_corrected_not_continued(self) -> None:
        model = ScriptedModel(
            [
                self._truncated(),
                _reply(
                    "",
                    calls=[
                        {
                            "id": "c1",
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "/app/output/a.md",
                                    "content": "chunk one\n",
                                }
                            ),
                        }
                    ],
                    finish="tool_calls",
                ),
                _reply("Done."),
            ]
        )
        self._patch_model(model)
        session = FakeSession()
        session.instruction = f"Write your deliverable to `{DELIVERABLE}`."
        session.exec_outputs = ["OK\n"]  # deliverable guard check
        final = await harness.solve(session)  # type: ignore[arg-type]
        self.assertEqual(final, "Done.")
        req2 = str(model.seen_messages[1])
        # Correction, not continuation; partial text discarded.
        self.assertIn("truncated before any tool call", req2)
        self.assertIn("append=true", req2)
        self.assertIn("ONE tool call", req2)
        self.assertNotIn("GIANT PLAN", req2)
        self.assertNotIn("continue where it stopped", req2)
        self.assertTrue(
            any("truncated tool-less reply #1" in log for log in session.logs)
        )
        # Once a tool call lands, the correction leaves the prompt.
        self.assertNotIn(
            "truncated before any tool call", str(model.seen_messages[2])
        )

    async def test_consecutive_truncations_escalate_not_end_run(self) -> None:
        model = ScriptedModel(
            [self._truncated() for _ in range(4)]
            + [_tool_reply("ls output"), _reply("Done.")]
        )
        self._patch_model(model)
        session = FakeSession()
        session.instruction = f"Write your deliverable to `{DELIVERABLE}`."
        session.exec_outputs = ["ok\n", "OK\n"]
        final = await harness.solve(session)  # type: ignore[arg-type]
        # Four truncations exceed MAX_NUDGES but must not end the
        # run; the budget clocks bound recovery, not the nudge cap.
        self.assertEqual(final, "Done.")
        req5 = model.seen_messages[4]
        escalations = [
            m for m in req5 if "in a row" in str(m.get("content", ""))
        ]
        self.assertEqual(len(escalations), 1)  # updated in place
        self.assertIn("Truncated again (4 in a row)", escalations[0]["content"])
        self.assertIn("ONLY one tool call", escalations[0]["content"])

    async def test_reasoning_effort_staged_env_override_and_off(self) -> None:
        chunks = [
            FakeChunk([_choice(_delta("hi"), finish="stop")]),
            FakeChunk(
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                )
            ),
        ]
        old_model = harness.MODEL
        old_env = os.environ.pop("REASONING_EFFORT", None)
        harness.MODEL = "gpt-oss-120b"
        try:
            for env_value, expected in (
                # gpt-oss default/auto: staged -- "high" while
                # exploring/extracting (model starts there),
                # "medium" once writing (#17 placeholder content
                # at flat medium; flat high burns attempts).
                (None, "high"),
                ("auto", "high"),
                ("low", "low"),  # flat override wins all run
                ("off", None),  # field omitted entirely
            ):
                if env_value is None:
                    os.environ.pop("REASONING_EFFORT", None)
                else:
                    os.environ["REASONING_EFFORT"] = env_value
                seen: list[dict] = []
                sys.modules["openai"] = FakeOpenAIModule(chunks, seen)  # type: ignore[assignment]
                try:
                    model = harness.OpenAIModel()
                    await model.complete(
                        [{"role": "user", "content": "hi"}],
                        harness.TOOLS,
                        tool_choice="auto",
                        timeout=None,
                    )
                finally:
                    del sys.modules["openai"]
                if expected is None:
                    self.assertNotIn("reasoning_effort", seen[0])
                else:
                    self.assertEqual(seen[0]["reasoning_effort"], expected)
                # Staging (run #18): checkpoint/write stage
                # drops auto/default to low (medium writing
                # burned 6 bad-JSON attempts + 1 truncation);
                # improve returns to medium; flat stays flat.
                if env_value in (None, "auto", "low"):
                    model.set_stage("checkpoint")
                    sys.modules["openai"] = FakeOpenAIModule(chunks, seen)  # type: ignore[assignment]
                    try:
                        model2 = harness.OpenAIModel()
                        model2.set_stage("checkpoint")
                        await model2.complete(
                            [{"role": "user", "content": "hi"}],
                            harness.TOOLS,
                            tool_choice="auto",
                            timeout=None,
                        )
                    finally:
                        del sys.modules["openai"]
                    want = "low"
                    self.assertEqual(seen[-1]["reasoning_effort"], want)
        finally:
            harness.MODEL = old_model
            if old_env is None:
                os.environ.pop("REASONING_EFFORT", None)
            else:
                os.environ["REASONING_EFFORT"] = old_env

    async def test_write_file_append_chunks(self) -> None:
        session = FakeSession()
        path = "/app/output/design_basis.md"

        def call(content: str, append: bool | None = None) -> dict:
            args: dict = {"path": path, "content": content}
            if append is not None:
                args["append"] = append
            return {
                "id": "w1",
                "name": "write_file",
                "arguments": json.dumps(args),
            }

        # Append to a missing file creates it.
        session.exec_outputs = ["MISSING\n"]
        result = await harness.run_tool(session, call("one\n", append=True))  # type: ignore[arg-type]
        self.assertIn("appended", result)
        self.assertEqual(session.files[path], b"one\n")
        # Append to an existing text file concatenates.
        session.exec_outputs = ["EXISTS\n"]
        result = await harness.run_tool(session, call("two\n", append=True))  # type: ignore[arg-type]
        self.assertIn("now 8 bytes", result)
        self.assertEqual(session.files[path], b"one\ntwo\n")
        # No append flag still overwrites.
        result = await harness.run_tool(session, call("fresh\n"))  # type: ignore[arg-type]
        self.assertIn("wrote 6 bytes", result)
        self.assertEqual(session.files[path], b"fresh\n")
        # Binary targets are refused, file untouched.
        session.files[path] = b"\x00\x01\x02"
        session.exec_outputs = ["EXISTS\n"]
        result = await harness.run_tool(session, call("x", append=True))  # type: ignore[arg-type]
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(session.files[path], b"\x00\x01\x02")


if __name__ == "__main__":
    unittest.main(verbosity=2)
