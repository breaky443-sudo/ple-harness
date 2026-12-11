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

"""Agent loop for the PLE harness (original implementation).

One model, three tools (bash / read_file / write_file), one loop -- the same
shape as the official ``minimal`` sample, written from scratch for this entry.
The model is reached only through the evaluator's egress proxy
(``OPENAI_BASE_URL`` / ``OPENAI_API_KEY`` from the environment); there is no
web search, no external API and no vendor-hosted tool anywhere in this file.

Two model backends
-------------------
* ``OpenAIModel`` -- the real path, used in evaluation. It talks OpenAI Chat
  Completions through the proxy and preserves the raw reply (including
  provider fields such as Gemini thought signatures) when appending the
  assistant turn to history.
* ``StubModel`` -- deterministic, no network, enabled only with
  ``PLE_STUB=1``. It performs the smoke sequence (list the workdir, write
  ``/app/hello.txt``, summarise) so the protocol and the loop can be exercised
  locally with no model, no key and no Docker. It must never be used for a
  real submission: :func:`choose_model` refuses to run the real loop without
  either ``PLE_STUB=1`` or a configured model endpoint.

Guardrails (from DESIGN.md stage B)
-----------------------------------
* Compute with code, never by hand; verify each deliverable by reopening it.
* Tool results are clipped in the middle (20k chars) so one big file cannot
  blow up the context; when the endpoint reports a full context, the older
  half of long tool results is cut to 1k chars and the call is retried.
* Transient model failures (429 / 5xx / dropped connection) are retried with
  backoff 5s -> 2m, stopping before the wrap-up deadline. A 400 that is not
  about context is fatal.
* 240 s before the deadline the loop stops calling tools and asks for the
  final summary (``tool_choice="none"``).
* Model calls stream (``stream=True``) so tokens flow continuously: the
  evaluator's egress proxy kills a connection idle for 1800 s, and a
  non-streaming 7B reply at ~4 tok/s can take longer than that to produce
  its first byte. Streaming also makes the client's 1800 s timeout apply
  per chunk instead of per request.
* ``MAX_OUTPUT_TOKENS`` caps one reply (default 4096): at ~4 tok/s a
  32000-token reply needs 2+ hours and is killed by the 1800 s wall on
  every attempt, then retried from scratch. A reply cut off by the cap is
  continued with a nudge, so capping costs turns, not work. On Groq the
  cap has a second job: it bounds the output tokens of every turn
  against the free tier's 200,000 tokens/day.
* The prompt is kept under ``PROMPT_TOKEN_BUDGET`` (default 10000 tokens,
  estimated as chars/4) by trimming old tool results, because prompt
  processing on 4 CPU threads runs at ~8 tok/s and a 13k-token prompt
  alone would hit the same 1800 s wall before the first token.
* The model is now Groq's hosted ``openai/gpt-oss-120b`` (dev-run #9),
  reached through the groq_proxy.py shim on localhost:8080, which
  rewrites the model name the kit sends. Groq runs at ~500 tok/s, so the
  6-hour job limit stops being the binding constraint; the binding
  constraint is the free tier: 8,000 tokens/min and 200,000 tokens/day
  per model (30 RPM / 1,000 RPD until 2026-12-14, reportedly 10 RPM /
  100 RPD after). A 13k-token prompt exceeds the 8k TPM, so 429s are
  expected on late turns: the OpenAI client retries them, this loop
  retries them again honouring Retry-After, and the proxy shim retries
  them a third time. Groq's automatic prompt caching means the repeated
  prefix of each turn does not count toward TPM/TPD. Every model call
  reports token usage through ``session.usage`` and the running total is
  logged, with a warning at 150k tokens (75% of the daily cap).
* A text-only reply is only accepted as the final answer once the model
  has actually called a tool. A model that answers in prose with code
  pasted in its reply (never executed, never graded) gets a nudge
  instead, up to MAX_NUDGES times.
* Before that final answer is accepted, the deliverable named in the
  instruction is checked on disk: it must exist, be non-empty and open
  as a zip with at least one entry. Run #7 died here -- the model said
  "done" with a 0-byte submission.zip (created with write_file, then
  `touch`, then `zip -r` of the folder containing the zip itself) and
  the verifier could not read it. A bad deliverable earns up to
  MAX_DELIVERABLE_NUDGES extra nudges to rebuild it; after that the run
  ends with whatever is on disk rather than looping forever.
* Every model call reports token usage through ``session.usage``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

import ple_bridge

MODEL = os.environ.get("MODEL_NAME", "")
WRAP_UP_SEC = 240
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120)
MAX_NUDGES = 3
# A model that says "done" with a missing/empty/invalid deliverable gets
# this many extra nudges to rebuild it (run #7: 0-byte submission.zip).
MAX_DELIVERABLE_NUDGES = 2
# The deliverable path is named in the instruction, e.g. "write your
# deliverable to `/filesystem/.../output/submission.zip`".
DELIVERABLE_RE = re.compile(r"(/[^\s\"'`]+?\.zip)")
CUT_KEEP = 1_000
# One reply is capped at 4096 tokens: at ~4 tok/s on 4 CPU threads a
# 32000-token reply needs 2+ hours, but the egress proxy and the client
# both kill a request after 1800 s, so the long reply never arrives and the
# identical request is retried from scratch (run #6 burned 7 x 30 min this
# way). A reply cut off by the cap is continued with a nudge.
# On Groq (dev-run #9) the cap has a second job: it bounds the output
# tokens of every turn against the free tier's 200,000 tokens/day, and a
# 4096-token reply at ~500 tok/s takes seconds, not half an hour.
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "4096"))
# Prompt processing runs at ~8 tok/s on the same hardware, so a prompt over
# ~13k tokens alone would hit the 1800 s wall before the first token is
# generated. Keep prompts under this budget (chars/4 estimate) by trimming
# old tool results; the trim only touches tool messages, never system/user.
# On Groq (dev-run #9) the budget has a second job: the free tier allows
# 8,000 tokens/min, so a prompt over ~13k tokens is a 429 even before the
# model starts -- and the smaller the uncached tail, the more of each turn
# Groq's automatic prompt cache absorbs (cached tokens do not count).
PROMPT_TOKEN_BUDGET = int(os.environ.get("PROMPT_TOKEN_BUDGET", "10000"))
# Warn when the run's token total reaches this many tokens: the Groq free
# tier caps at 200,000 tokens/day per model, and a run that crosses it
# mid-task gets 429s until the cap resets at midnight UTC.
GROQ_DAILY_TOKEN_WARN = 150_000
# Extra 429 retries driven by the server's Retry-After header, beyond the
# fixed RETRY_WAITS above. Bounded: without a cap a 429 loop could spin
# until the evaluator kills the task.
MAX_RETRY_AFTER_RETRIES = 8
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Seconds from a 429's Retry-After header, if the error carries one.

    The OpenAI client surfaces the response on the raised error
    (``exc.response.headers``); httpx headers are case-insensitive. An
    HTTP-date value is not parsed -- the caller falls back to its fixed
    waits instead. Groq's TPM 429s carry a Retry-After in seconds, and
    honouring it beats guessing: a 13k-token prompt needs ~2 minutes of
    the 8k/min window before it can be sent again.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    get = getattr(headers, "get", None)
    if get is None:
        return None
    try:
        value = get("retry-after") or get("Retry-After")
    except Exception:  # noqa: BLE001 - a hostile headers object must not crash the loop
        return None
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None

SYSTEM = (
    "You are an expert engineer working on a task in a Linux container with "
    "no internet access. Your tools act inside that container and bash starts "
    "in {workdir}. Read the task and every file it points to before you start. "
    "Do all arithmetic by running code, never in your head. Write each "
    "deliverable exactly where and in the format the task asks for, then open "
    "it again and check it against the task. "
    "Your reply text is never executed and never graded — only files on disk "
    "are graded. Never paste code into your reply: run it with the bash tool "
    "instead. Your first reply must call a tool. A reply with no tool call "
    "ends the run, so only reply without a tool call when every deliverable "
    "exists on disk and you have just verified it with bash (ls the output "
    "folder). Work in small steps: create a first complete version of each "
    "deliverable early, then improve it in place. When you are done, reply "
    "without calling a tool: a short summary of each deliverable, where it "
    "is, and the key results."
)


def _tool(name: str, description: str, **params: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    _tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    _tool("read_file", "Read a text file.", path="string"),
    _tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]


def clip(text: str) -> str:
    """Cut the middle out of a long tool result so the context survives it."""
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return (
        f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut ...]\n"
        f"{text[-half:]}"
    )


class ModelReply:
    """A normalised model turn: text, tool calls, usage, finish reason."""

    def __init__(
        self,
        text: str,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int] | None,
        finish_reason: str | None,
        raw_message: dict[str, Any],
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls
        self.usage = usage or {}
        self.finish_reason = finish_reason
        self.raw_message = raw_message


class OpenAIModel:
    """Real backend: OpenAI Chat Completions via the evaluator's proxy."""

    def __init__(self) -> None:
        from openai import AsyncOpenAI  # lazy: not needed for stub runs

        self._client = AsyncOpenAI(max_retries=5, timeout=1800)
        self._model = MODEL
        self._effort = os.environ.get("REASONING_EFFORT") or (
            "max"
            if any(m in MODEL.lower() for m in ("claude", "glm", "gpt-6", "deepseek-v4"))
            else "high"
        )

    def _mark_cache(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Claude only caches a prefix at explicit breakpoints; mark two."""
        if "claude" not in MODEL.lower():
            return messages
        out = list(messages)
        for i in {0, len(out) - 1}:
            content = out[i].get("content")
            if isinstance(content, str) and content:
                out[i] = {
                    **out[i],
                    "content": [
                        {
                            "type": "text",
                            "text": content,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            else:
                out[i] = {**out[i], "cache_control": {"type": "ephemeral"}}
        return out

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str,
        timeout: float | None,
    ) -> ModelReply:
        # Streamed: tokens arrive continuously, so neither the egress proxy's
        # 1800 s idle kill nor the client's 1800 s read timeout can fire
        # while the model is still generating (a non-streaming call produces
        # no bytes at all until the whole reply exists). Usage arrives in
        # the final chunk when include_usage is set.
        stream = await asyncio.wait_for(
            self._client.chat.completions.create(
                model=self._model,
                messages=self._mark_cache(messages),
                tools=tools,
                tool_choice=tool_choice,
                reasoning_effort=self._effort,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            ),
            timeout=timeout,
        )
        text_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] | None = None
        finish_reason: str | None = None
        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                details = getattr(chunk_usage, "prompt_tokens_details", None)
                usage = {
                    "input": chunk_usage.prompt_tokens,
                    "output": chunk_usage.completion_tokens,
                    "cache": (getattr(details, "cached_tokens", 0) or 0),
                }
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta.content:
                text_parts.append(delta.content)
            for call in delta.tool_calls or []:
                slot = calls.setdefault(
                    call.index, {"id": "", "name": "", "arguments": ""}
                )
                if call.id:
                    slot["id"] = call.id
                fn = call.function
                if fn is not None:
                    if fn.name:
                        slot["name"] = fn.name
                    if fn.arguments:
                        slot["arguments"] += fn.arguments
        tool_calls = [
            {
                "id": slot["id"] or f"call-{i}",
                "name": slot["name"],
                "arguments": slot["arguments"] or "{}",
            }
            for i, slot in sorted(calls.items())
            if slot["name"]
        ]
        text = "".join(text_parts)
        raw_message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if tool_calls:
            raw_message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
                for call in tool_calls
            ]
        return ModelReply(text, tool_calls, usage, finish_reason, raw_message)


class StubModel:
    """Deterministic smoke backend: no network, no key, no model.

    Only for local protocol checks (``PLE_STUB=1``). It lists the workdir,
    writes ``/app/hello.txt`` -- the exact smoke step ``kit check`` runs --
    then answers with a summary. Anything else would be pretending to solve
    a real engineering task, so the stub deliberately does nothing more.
    """

    def __init__(self) -> None:
        self._step = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str,
        timeout: float | None,
    ) -> ModelReply:
        self._step += 1
        if tool_choice == "none" or self._step >= 3:
            return ModelReply(
                text=(
                    "Smoke run complete. Wrote /app/hello.txt in the task "
                    "container and listed the workdir. This is a stub model "
                    "run (PLE_STUB=1), not a real engineering solution."
                ),
                tool_calls=[],
                usage={"input": 10, "output": 10, "cache": 0},
                finish_reason="stop",
                raw_message={"role": "assistant", "content": "smoke summary"},
            )
        if self._step == 1:
            call = {
                "id": "stub-1",
                "name": "bash",
                "arguments": json.dumps({"command": "ls -la"}),
            }
        else:
            call = {
                "id": "stub-2",
                "name": "write_file",
                "arguments": json.dumps(
                    {"path": "/app/hello.txt", "content": "HELLO\n"}
                ),
            }
        return ModelReply(
            text="",
            tool_calls=[call],
            usage={"input": 10, "output": 10, "cache": 0},
            finish_reason="tool_calls",
            raw_message={"role": "assistant", "content": None, "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
            ]},
        )


def choose_model() -> Any:
    """Pick the model backend. Refuses to guess when nothing is configured."""
    if os.environ.get("PLE_STUB") == "1":
        return StubModel()
    if os.environ.get("OPENAI_BASE_URL") and MODEL:
        return OpenAIModel()
    raise RuntimeError(
        "no model endpoint configured: set PLE_STUB=1 for a local smoke run, "
        "or run under the evaluator / kit, which sets OPENAI_BASE_URL, "
        "OPENAI_API_KEY and MODEL_NAME. No key is ever read from this repo."
    )


async def run_tool(session: ple_bridge.Session, call: dict[str, Any]) -> str:
    """Run one tool call in the task container; failures come back as text."""
    name = call.get("name", "")
    try:
        args = json.loads(call.get("arguments") or "{}")
        if not isinstance(args, dict):
            raise TypeError("arguments are not a JSON object")
    except (TypeError, ValueError) as exc:
        return f"error: the arguments are not a JSON object ({exc}); send again"
    try:
        if name == "bash":
            result = await session.exec(str(args["command"]))
            return clip(f"exit code {result['exit_code']}\n{result['output']}")
        if name == "read_file":
            data = await session.read_file(str(args["path"]))
            return clip(data.decode("utf-8", "replace"))
        if name == "write_file":
            size = await session.write_file(str(args["path"]), str(args["content"]))
            return f"wrote {size} bytes to {args['path']}"
        return f"error: there is no tool named {name}"
    except (ple_bridge.TaskError, KeyError, ValueError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough prompt size in tokens (chars/4) for the wall-clock guard."""
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content) // 4
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += len(str(part.get("text", ""))) // 4
    return total


async def _trim_context(
    session: ple_bridge.Session, messages: list[dict[str, Any]], reason: str = "context full"
) -> bool:
    """Cut the older half of long tool results to 1k chars. Returns False if
    there is nothing long left to cut, in which case the caller must give up
    on the model call instead of looping forever."""
    long = [
        n
        for n, m in enumerate(messages)
        if m.get("role") == "tool" and len(str(m.get("content", ""))) > 2 * CUT_KEEP
    ]
    if not long:
        return False
    for n in long[: max(1, len(long) // 2)]:
        messages[n]["content"] = (
            str(messages[n]["content"])[:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    await session.log(f"{reason}: cut {len(long)} old tool results")
    return True


def _deliverable_path(session: ple_bridge.Session) -> str:
    """Absolute path of the file the instruction says to deliver.

    Parsed from the instruction (first absolute path ending in .zip);
    falls back to <workdir>/output/submission.zip, the layout this task
    uses, when the instruction names no zip.
    """
    match = DELIVERABLE_RE.search(session.instruction or "")
    if match:
        return match.group(1)
    return os.path.join(session.workdir, "output", "submission.zip")


async def _check_deliverable(session: ple_bridge.Session, path: str) -> str:
    """Check the deliverable on disk. One of ok / ok_basic / missing /
    empty / invalid / uncheckable.

    Prefers a real zipfile check (python3 is expected in the task
    container -- the agent is told to do its arithmetic in code); falls
    back to the PK magic bytes when python3 is not on PATH. A zip must
    contain at least one entry: an empty archive grades the same as no
    file. Any failure to run the check at all is "uncheckable", and the
    caller treats that as a pass -- the guard must never brick a good
    run because the check itself broke.
    """
    safe = path.replace("'", "'\\''")
    command = (
        f"p='{safe}'\n"
        "if [ ! -e \"$p\" ]; then echo MISSING\n"
        "elif [ ! -s \"$p\" ]; then echo EMPTY\n"
        "elif command -v python3 >/dev/null 2>&1; then\n"
        "  if python3 -c \"import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]);"
        " sys.exit(0 if z.testzip() is None and z.namelist() else 1)\" \"$p\""
        " 2>/dev/null; then echo OK; else echo INVALID; fi\n"
        "elif [ \"$(head -c 2 \"$p\")\" = \"PK\" ]; then echo OK_BASIC\n"
        "else echo INVALID\n"
        "fi"
    )
    try:
        result = await session.exec(command)
    except Exception as exc:  # noqa: BLE001 - guard must fail open
        await session.log(f"deliverable check failed to run ({exc}); skipping guard")
        return "uncheckable"
    out = str(result.get("output", "")).strip().splitlines()
    status = out[-1].strip().upper() if out else ""
    if status in ("OK", "OK_BASIC", "MISSING", "EMPTY", "INVALID"):
        return status.lower()
    return "uncheckable"


def _deliverable_nudge(path: str, status: str) -> str:
    """Tell the model its deliverable is unusable and how to rebuild it."""
    why = {
        "missing": "the file does not exist yet",
        "empty": (
            "the file exists but is 0 bytes -- `touch` and `write_file` "
            "with empty content do not create a deliverable"
        ),
        "invalid": "the file is not a readable zip",
    }.get(status, "the file could not be verified")
    return (
        f"Your deliverable at {path} is unusable: {why}. Do not summarise "
        "yet -- rebuild it for real. First write the actual files with "
        "real content (run Python code with the bash tool; never `touch` "
        "empty files and never paste code in your reply). Then create the "
        "zip from the individual files, NOT by zipping the folder that "
        "contains the zip itself (`zip -r output/submission.zip output` "
        "fails because the zip is inside what it zips -- list the files "
        "explicitly, e.g. `cd output && zip submission.zip *.xlsx *.dxf "
        "*.pdf *.md`). Verify before your next summary with "
        f"`python3 -c \"import zipfile; print(zipfile.ZipFile('{path}')"
        ".namelist())\"` or `unzip -l`. Only reply without a tool call "
        "once that check lists the files."
    )


async def solve(session: ple_bridge.Session) -> str:
    """Run the tool-calling loop until the model answers without a tool call."""
    model = choose_model()
    deliverable_path = _deliverable_path(session)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
        {"role": "user", "content": session.instruction},
    ]
    nudges, head = 0, ""
    guard_nudges = 0
    tool_calls_made = 0
    waits = iter(RETRY_WAITS)
    retry_after_retries = 0
    total_in = total_out = total_cache = 0
    warned_cap = False
    while True:
        left = session.time_left()
        wrap_up = left is not None and left < WRAP_UP_SEC
        if wrap_up and messages[-1:] != [
            {"role": "user", "content": "Time is almost up. Stop and reply with your summary."}
        ]:
            messages.append(
                {
                    "role": "user",
                    "content": "Time is almost up. Stop and reply with your summary.",
                }
            )
        # Keep the prompt under budget: at ~8 tok/s prompt processing, an
        # over-budget prompt alone would hit the 1800 s wall before the
        # first token is generated, and the identical request would then be
        # retried forever. Only tool messages are trimmed, never system/user.
        while _estimate_tokens(messages) > PROMPT_TOKEN_BUDGET:
            if not await _trim_context(
                session, messages, "prompt over budget"
            ):
                break
        try:
            reply = await model.complete(
                messages,
                TOOLS,
                tool_choice="none" if wrap_up else "auto",
                timeout=None if left is None or wrap_up else max(1.0, left - WRAP_UP_SEC),
            )
        except asyncio.TimeoutError:
            continue  # a call still running at wrap-up is stopped; ask again
        except Exception as exc:  # model endpoint errors only (openai.APIError)
            status = getattr(exc, "status_code", None)
            if status == 400 and CONTEXT_FULL.search(str(exc)):
                if await _trim_context(session, messages):
                    continue
                raise
            wait = next(waits, None)
            if status == 429:
                # Honour the server's Retry-After when it has one: Groq's
                # TPM 429s say how long the window needs (a 13k-token
                # prompt needs ~2 min of the 8k/min window). The OpenAI
                # client already retried 5 times inside complete(); this
                # layer retries again, and the fixed waits are the floor,
                # not the ceiling, when a longer wait is asked for.
                retry_after = _retry_after_seconds(exc)
                if retry_after is not None:
                    if wait is None:
                        if retry_after_retries < MAX_RETRY_AFTER_RETRIES:
                            wait = min(retry_after, 300.0)
                            retry_after_retries += 1
                    else:
                        wait = min(max(wait, retry_after), 300.0)
            if wait is None or not (
                status is None or status in (408, 409, 429) or status >= 500
            ):
                raise
            if left is not None and left > WRAP_UP_SEC:
                wait = min(wait, left - WRAP_UP_SEC)
            await session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
            await asyncio.sleep(wait)
            continue
        waits = iter(RETRY_WAITS)
        if reply.usage:
            in_tok = reply.usage.get("input", 0)
            out_tok = reply.usage.get("output", 0)
            cache_tok = reply.usage.get("cache", 0)
            total_in += in_tok
            total_out += out_tok
            total_cache += cache_tok
            await session.usage(
                MODEL or "stub",
                in_tok,
                out_tok,
                cache_tok,
            )
            await session.log(
                f"usage: +{in_tok} in / +{out_tok} out (cached {cache_tok}); "
                f"run total {total_in} in / {total_out} out"
            )
            if (
                not warned_cap
                and total_in + total_out >= GROQ_DAILY_TOKEN_WARN
            ):
                warned_cap = True
                await session.log(
                    "WARNING: run total is approaching the Groq free daily "
                    "cap (200,000 tokens/day per model); a run that crosses "
                    "it gets 429s until the cap resets at midnight UTC. "
                    "Cached prompt tokens do not count toward the cap."
                )
        text = head + reply.text
        if text:
            session.final_message = text  # what goes out if time runs out first
        cut = reply.finish_reason == "length"
        if wrap_up or not reply.tool_calls:
            # A text-only reply ends the run ONLY if the model has already
            # done real work with tools. Run #6 died here: the model wrote
            # a plan in prose (code pasted in markdown, never executed) and
            # the loop accepted it as the final answer after 1 tool call
            # total — no deliverable on disk, score 0.
            if wrap_up or nudges == MAX_NUDGES:
                return session.final_message
            if reply.text and not cut and tool_calls_made > 0:
                # Deliverable guard (run #7): the model said "done" with
                # a 0-byte submission.zip on disk and the verifier could
                # not read it. Do not let a missing/empty/invalid
                # deliverable into grading; give the model a chance to
                # rebuild it first. An uncheckable result fails open --
                # the guard must never brick a good run.
                status = await _check_deliverable(session, deliverable_path)
                if status in ("ok", "ok_basic", "uncheckable"):
                    return session.final_message
                if guard_nudges >= MAX_DELIVERABLE_NUDGES:
                    await session.log(
                        f"deliverable guard: {deliverable_path} is {status} "
                        f"after {MAX_DELIVERABLE_NUDGES} nudges; ending run"
                    )
                    return session.final_message
                guard_nudges += 1
                head = text
                if reply.raw_message.get("content"):
                    messages.append(reply.raw_message)
                messages.append(
                    {"role": "user", "content": _deliverable_nudge(deliverable_path, status)}
                )
                continue
            nudges, head = nudges + 1, text
            if reply.raw_message.get("content"):
                messages.append(reply.raw_message)
            if cut:
                nudge = "Your reply was cut off; continue where it stopped."
            elif tool_calls_made == 0:
                nudge = (
                    "You have not used any tool yet, so nothing on disk has "
                    "changed and there is nothing to grade. Your reply text "
                    "is not executed. Use the bash tool now to do the first "
                    "step of the work — run code, do not paste it in your reply."
                )
            else:
                nudge = "Continue the task, and finish with your summary."
            messages.append({"role": "user", "content": nudge})
            continue
        nudges, head = 0, ""
        tool_calls_made += len(reply.tool_calls)
        messages.append(reply.raw_message)
        for call in reply.tool_calls:
            await session.log(
                f"{call['name']} {str(call.get('arguments', ''))[:200]}"
            )
            content = await run_tool(session, call)
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": content}
            )
        if session.time_left() is not None:
            messages[-1]["content"] += (
                f"\n[{int(session.time_left() // 60)} minutes left]"
            )
