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
* Tool results are clipped in the middle (3k chars) so one big file cannot
  blow up the context; binary files are refused by read_file outright
  (run #10: the model read an .xlsx template and ~3300 tokens of binary
  garbage landed in the prompt). When the prompt estimate exceeds
  ``PROMPT_TOKEN_BUDGET``, old tool results are cut progressively --
  1k chars, then 400, then a stub, then whole old turns are dropped --
  until it fits or nothing is left to cut.
* Transient model failures (429 / 5xx / dropped connection) are retried with
  backoff 5s -> 2m, stopping before the wrap-up deadline. A 400 that is not
  about context is fatal.
* A tool call whose arguments are not valid JSON is NOT retried verbatim:
  run #11 resent the identical request 5 times, got the identical bad
  output 5 times, burned ~25k tokens and gave up with nothing graded.
  Instead the loop feeds the parse failure back as an observation (short
  arguments, one call, split large content) and re-asks at a slightly
  higher temperature, at most MAX_BAD_TOOL_JSON_RETRIES times. Whatever
  partial tool-call text reached the harness before the stream error is
  logged (truncated) -- in run #11 it was lost with the exception, so
  the bad arguments themselves were never seen.
* 240 s before the deadline the loop stops calling tools and asks for the
  final summary (``tool_choice="none"``).
* Model calls stream (``stream=True``) so tokens flow continuously: the
  evaluator's egress proxy kills a connection idle for 1800 s, and a
  non-streaming 7B reply at ~4 tok/s can take longer than that to produce
  its first byte. Streaming also makes the client's 1800 s timeout apply
  per chunk instead of per request.
* ``MAX_OUTPUT_TOKENS`` caps one reply (default 1536): at ~4 tok/s a
  32000-token reply needs 2+ hours and is killed by the 1800 s wall on
  every attempt, then retried from scratch. A reply cut off by the cap is
  continued with a nudge, so capping costs turns, not work. On Groq the
  cap has a second, harder job (see below): it is half of the
  single-request size ceiling.
* The prompt is kept under ``PROMPT_TOKEN_BUDGET`` (default 4500 tokens)
  by trimming old tool results. The pair is sized for Groq's free tier:
  Groq counts a request as prompt tokens + ``max_completion_tokens``
  against the 8,000 tokens/min limit, so ONE request over 8,000 is
  rejected with 413 no matter how long you wait (run #10 died exactly
  here: prompt ~8700 + cap 4096 = 12806 requested, limit 8000, harness
  gave up with nothing on disk). 4500 + 1536 = 6036 stays well under
  the ceiling: run #12 showed the ceiling is not the only cost -- a
  near-ceiling request also monopolises the whole per-minute window,
  so every turn waited on 429s (223 waits in one run). A 413 is not
  fatal any more: the loop trims harder, shrinks the output cap and
  retries.
* Turn / time / token budgets with an early checkpoint (run #12: the
  model worked ~47 turns over 6 hours, throttled the whole way, and
  was killed by the job limit with NO deliverable on disk -- all of
  it lost). At turn 14 the loop demands a first complete, zipped
  deliverable (checkpoint); at turn 30 (or 2 h elapsed, or 150k
  charged tokens) it orders wrap-up -- stop exploring, write, zip,
  verify; at turn 40 (or 2.5 h, or 185k tokens) tools are switched
  off and only the summary is taken. A mediocre deliverable on disk
  grades; a brilliant exploration that never wrote one scores 0.
* The model is now Groq's hosted ``openai/gpt-oss-120b`` (dev-run #9),
  reached through the groq_proxy.py shim on localhost:8080, which
  rewrites the model name the kit sends. Groq runs at ~500 tok/s, so the
  6-hour job limit stops being the binding constraint; the binding
  constraint is the free tier: 8,000 tokens/min and 200,000 tokens/day
  per model (30 RPM / 1,000 RPD until 2026-12-14, reportedly 10 RPM /
  100 RPD after). Requests under the 8,000 single-request ceiling still
  share the per-minute window, so 429s are expected when turns come
  faster than the window drains (run #10 ate two, 26 s and 42 s, and
  both recovered): the OpenAI client retries them, this loop retries
  them again honouring Retry-After, and the proxy shim retries them a
  third time. Prompt caching was expected to absorb the repeated
  prefix, but run #10 reported cached=0 on every turn, so nothing here
  relies on it. Every model call reports token usage through
  ``session.usage`` and the running total is logged, with a warning at
  150k tokens (75% of the daily cap).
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
import time
from typing import Any

import ple_bridge

MODEL = os.environ.get("MODEL_NAME", "")
WRAP_UP_SEC = 240
# One tool result enters the context at most this many chars (~860 tokens
# at the estimator's chars/3.5). Run #10: a single read_file of task.md
# added ~2000 tokens and the .xlsx template ~3300 more, and the next
# request died on Groq's single-request ceiling. The task spec is already
# in the instruction, so clipping a re-read loses little; the model can
# pull specific ranges with bash (sed/head/grep) when it needs detail.
RESULT_CHARS = 3_000
RETRY_WAITS = (5, 15, 30, 60, 120)
MAX_NUDGES = 3
# A model that says "done" with a missing/empty/invalid deliverable gets
# this many extra nudges to rebuild it (run #7: 0-byte submission.zip).
MAX_DELIVERABLE_NUDGES = 2
# The deliverable path is named in the instruction, e.g. "write your
# deliverable to `/filesystem/.../output/submission.zip`".
DELIVERABLE_RE = re.compile(r"(/[^\s\"'`]+?\.zip)")
CUT_KEEP = 1_000
# Groq free-tier request sizing (runs #10 and #12). Groq counts a
# request as prompt tokens + max_completion_tokens against the 8,000
# tokens/min limit, so a single request over 8,000 is rejected with 413
# and waiting never helps -- unlike a 429, which is the per-minute
# window and drains. Run #10: prompt ~8700 + cap 4096 = 12806
# requested, limit 8000, dead. The first fix (5500 + 2048 = 7548)
# stayed under the ceiling but still monopolised the window: run #12
# ate 223 rate-limit waits and ~47 turns took the full 6 h job limit.
# So the pair is cut again to 4500 + 1536 = 6036: ~25% under the
# ceiling, leaving window headroom so turns pace faster, and each turn
# charges less against the 200k/day cap (~4.3k vs ~5.2k), which is
# what lets the 40-turn hard budget below fit inside one day's quota.
# The cost is history room: fixed costs (system ~520 + instruction
# ~2300 + tools ~280 estimated tokens) leave only ~1400 tokens of
# tool history before trimming starts, so old results are stubbed
# sooner and the model must re-pull specifics with bash instead of
# relying on context. That trade is deliberate -- run #12 proved
# context the model cannot act on in time is worth nothing. Output
# 1536 still covers reasoning (reasoning tokens count as output;
# exploration turns averaged ~310 in run #10) plus a short-argument
# code turn; a reply cut by the cap is continued with a nudge.
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "1536"))
PROMPT_TOKEN_BUDGET = int(os.environ.get("PROMPT_TOKEN_BUDGET", "4500"))
# A 413 means the estimate was wrong or fixed costs alone are too big:
# trim harder, shrink the output cap and retry this many times before
# giving up. Bounded so a hopeless request cannot loop forever.
MAX_SHRINK_RETRIES = 4
MIN_OUTPUT_TOKENS = 512
# Sampling temperature, set explicitly (run #11 sent none, so the
# provider default applied -- not 0, yet the same malformed tool call
# came back 6 times in a row: the model was in a peaked attractor, and
# verbatim resends cannot escape one). A low base keeps tool-call syntax
# stable; each bad-JSON recovery re-ask bumps it a step (capped at 0.4)
# AND changes the prompt with a parse-failure observation, so the retry
# is a different generation, not a replay. Bounded retries: each re-ask
# re-sends a ~5k-token prompt against the 200k/day cap, and run #11's
# 5 verbatim retries burned ~25k tokens for nothing.
MODEL_TEMPERATURE = 0.2
MAX_BAD_TOOL_JSON_RETRIES = 3
BAD_TOOL_JSON = re.compile(
    r"parse tool call arguments as JSON"
    r"|tool call arguments[^.]{0,60}(invalid|not valid|malformed)[^.]{0,20}JSON"
    r"|invalid JSON[^.]{0,60}tool call",
    re.I,
)
# Warn when the run's token total reaches this many tokens: the Groq free
# tier caps at 200,000 tokens/day per model, and a run that crosses it
# mid-task gets 429s until the cap resets at midnight UTC.
GROQ_DAILY_TOKEN_WARN = 150_000
# Turn / time / token budgets (run #12). The model worked ~47 turns
# across the full 6 h job limit, throttled by 429s the whole way, and
# was killed with no deliverable on disk and nothing exported -- every
# turn lost. Exploration without a checkpoint is worth 0, so the loop
# now forces one: at CHECKPOINT_TURN a first complete deliverable must
# be written and zipped; at WRAPUP_* exploration stops and only
# writing/zipping/verifying remains; at HARD_* tools are switched off
# and the summary is taken with whatever is on disk. Three triggers
# because three different clocks can run out first: turns (the model
# wandering), wall time (rate-limit pacing -- a dev run must end well
# inside the workflow's step timeout so artifacts still export), and
# charged tokens (the 200k/day Groq cap; cached input does not count).
# 40 hard turns at ~4.3k charged tokens/turn is ~172k, inside one
# day's quota; the token triggers catch the runs where turns cost
# more than that. Env-overridable for the final evaluation, where the
# sponsored model is not rate-limited like Groq's free tier.
CHECKPOINT_TURN = int(os.environ.get("PLE_CHECKPOINT_TURN", "14"))
WRAPUP_TURN = int(os.environ.get("PLE_WRAPUP_TURN", "30"))
HARD_TURN = int(os.environ.get("PLE_HARD_TURN", "40"))
WRAPUP_ELAPSED_SEC = float(os.environ.get("PLE_WRAPUP_ELAPSED_SEC", "7200"))
HARD_ELAPSED_SEC = float(os.environ.get("PLE_HARD_ELAPSED_SEC", "9000"))
WRAPUP_TOKENS = int(os.environ.get("PLE_WRAPUP_TOKENS", "150000"))
HARD_TOKENS = int(os.environ.get("PLE_HARD_TOKENS", "185000"))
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
    honouring it beats guessing: a near-ceiling request needs most of a
    minute of the 8k/min window before it can be sent again.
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


def _is_bad_tool_json_error(exc: BaseException) -> bool:
    """True if the endpoint rejected the model's tool-call arguments.

    Groq surfaces this mid-stream as an APIError with no status_code
    (``Failed to parse tool call arguments as JSON`` -- run #11); other
    OpenAI-compatible endpoints may use a 400. Either way the request
    itself was fine and the model's output was not, so the fix is a
    changed prompt, not a backoff-and-replay.
    """
    return bool(BAD_TOOL_JSON.search(str(exc)))


def _partial_reply_summary(exc: BaseException) -> str:
    """One-line summary of the partial reply attached to a stream error.

    OpenAIModel.complete() attaches whatever text / tool-call fragments
    arrived before the error as ``exc.partial_reply``. Run #11 lost them
    with the exception, so nobody ever saw the malformed arguments.
    Arguments are truncated: enough to diagnose (too long? unescaped
    quotes? truncated mid-string?), not enough to flood the log.
    """
    partial = getattr(exc, "partial_reply", None)
    if not partial:
        return "no partial reply reached the harness"
    parts = []
    for call in partial.get("tool_calls") or []:
        args = str(call.get("arguments", ""))
        parts.append(
            f"tool={call.get('name') or '?'} args_chars={len(args)} "
            f"args={args[:1000]!r}"
        )
    text = str(partial.get("text", ""))
    if text:
        parts.append(f"text_chars={len(text)} text={text[:500]!r}")
    if partial.get("finish_reason"):
        parts.append(f"finish_reason={partial['finish_reason']}")
    return "; ".join(parts) or "partial reply was empty"


def _bad_tool_json_observation(attempt: int, wrap_up: bool) -> str:
    """Observation fed back after a malformed tool call (run #11).

    Escalates with each attempt: first just short-and-split, last
    resort the simplest possible call. The failed call was rejected
    before execution, so nothing on disk changed -- say so, or the
    model may assume its script ran.
    """
    if wrap_up:
        return (
            "Your previous reply was rejected because its tool-call "
            "arguments were not valid JSON, and it was not executed. "
            "Time is almost up: do not call any tool, reply with your "
            "short summary now."
        )
    if attempt >= MAX_BAD_TOOL_JSON_RETRIES:
        return (
            f"Your tool-call arguments were not valid JSON again "
            f"(attempt {attempt}); the call was rejected before "
            "execution and nothing ran. Make the simplest possible "
            "call now: exactly ONE tool call whose arguments are under "
            "300 characters -- for example bash with a short `ls` of "
            "the folder you need, or read_file with only a path. No "
            "scripts, no heredocs, no embedded file content in this "
            "call; do the bigger step in small pieces afterwards."
        )
    return (
        "Your previous tool call was rejected before execution because "
        "its arguments were not valid JSON; nothing ran and no file "
        "changed. Do not repeat that call. Re-issue exactly ONE tool "
        "call with SHORT arguments (aim under 800 characters): inspect "
        "binary files with a compact bash/Python one-liner that prints "
        "a small summary, and create large files in small chunks "
        "(several short write_file calls to part files, then `cat` "
        "them together) instead of one long content argument. Avoid "
        "nested quotes and long heredocs -- they are what usually "
        "breaks the JSON."
    )


def _budget_stage(turns: int, elapsed_sec: float, charged_tokens: int) -> str | None:
    """Which budget stage the run has reached: checkpoint/wrapup/hard.

    Pure function of the three clocks so it can be tested without a
    model. Hard outranks wrapup outranks checkpoint: a run that jumps
    straight past wrapup (one very long rate-limited turn) must not be
    told to merely checkpoint.
    """
    if (
        turns >= HARD_TURN
        or elapsed_sec >= HARD_ELAPSED_SEC
        or charged_tokens >= HARD_TOKENS
    ):
        return "hard"
    if (
        turns >= WRAPUP_TURN
        or elapsed_sec >= WRAPUP_ELAPSED_SEC
        or charged_tokens >= WRAPUP_TOKENS
    ):
        return "wrapup"
    if turns >= CHECKPOINT_TURN:
        return "checkpoint"
    return None


def _checkpoint_message(path: str, status: str, turns: int) -> str:
    """Early-checkpoint order (run #12: 47 turns, nothing on disk)."""
    if status in ("ok", "ok_basic"):
        return (
            f"Budget checkpoint ({turns} turns used): a valid deliverable "
            f"already exists at {path} -- good. Keep it that way: after "
            "every improvement, rebuild the zip from the updated files "
            "and re-verify it, so the on-disk version is always complete "
            "and gradable if the run is cut off."
        )
    return (
        f"Budget checkpoint ({turns} turns used, deliverable at {path} "
        f"is {status}): stop exploring and write a FIRST COMPLETE "
        "version of every deliverable now, using the best values you "
        "have so far -- approximate is fine, missing is not. Create the "
        "zip from the individual files (list them explicitly; never zip "
        "the folder containing the zip itself) and verify it with "
        "`unzip -l` or zipfile. Only then continue improving: update "
        "the files in place and rebuild the zip after each change, so "
        "a complete gradable deliverable is always on disk."
    )


def _wrapup_message(path: str, status: str, turns: int) -> str:
    """Wrap-up order: exploration is over, only delivery remains."""
    return (
        f"WRAP-UP ({turns} turns used, deliverable at {path} is "
        f"{status}): the turn/time/token budget is nearly spent. Stop "
        "exploring -- no new files to read, no new calculations beyond "
        "what the deliverable still needs. In your remaining turns: "
        "(1) write every deliverable file with its final content, "
        "(2) create the zip from the individual files listed "
        "explicitly, (3) verify it (`unzip -l` / zipfile namelist) "
        "and check the contents against the task, (4) reply with your "
        "summary and no tool call. A complete deliverable with "
        "approximate values grades; unfinished exploration scores 0."
    )


SYSTEM = (
    "You are an expert engineer working on a task in a Linux container with "
    "no internet access. Your tools act inside that container and bash starts "
    "in {workdir}. The instruction above already contains the full task "
    "specification -- do not re-read task.md, it only wastes a turn and "
    "context; pull a specific section with grep/sed if you must. Plan "
    "before you explore: decide what the deliverables are and what inputs "
    "each needs, then batch independent inspections into ONE bash command "
    "that prints compact summaries instead of one call per file. Never "
    "read the same file twice; if context was trimmed, re-pull only the "
    "specific lines you need. Turns are scarce and rate-limited: write a "
    "first complete version of each deliverable early (by turn 14 at the "
    "latest), zip and verify it, then improve in place and re-zip after "
    "every change. "
    "read_file only returns text: for spreadsheets, drawings, PDFs and other "
    "binary files use bash with Python instead (openpyxl for .xlsx, ezdxf "
    "for .dxf) and print a compact summary -- never dump a whole file into "
    "the conversation, tool output is clipped and context is scarce. "
    "Keep every tool call's arguments short (aim under ~1000 characters): "
    "one compact command or one small chunk of content per call, never a "
    "whole large script or file in a single argument -- long arguments "
    "with nested quotes and heredocs risk being rejected as invalid JSON "
    "before they run, and a reply is capped, so an over-long call is cut "
    "off mid-argument. Build large files in pieces (short write_file "
    "calls to part files, then cat them together; or a short script that "
    "generates the content) and inspect binary files with small Python "
    "one-liners that print summaries. "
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
        "Run a bash command (120 s limit) and return its exit code and "
        "output. Keep the command short; no long heredocs.",
        command="string",
    ),
    _tool(
        "read_file",
        "Read a text file (clipped to 3000 chars). Binary files such as "
        ".xlsx/.dxf/.pdf are refused: inspect those with bash + Python.",
        path="string",
    ),
    _tool(
        "write_file",
        "Create or overwrite a file; parent folders are created. Keep "
        "content short -- write large files as part files and cat them.",
        path="string",
        content="string",
    ),
]


def clip(text: str) -> str:
    """Cut the middle out of a long tool result so the context survives it.

    Head-heavy (2/3 head, 1/3 tail): the start of a spec or listing
    carries the structure, the tail carries the last lines of a log.
    """
    if len(text) <= RESULT_CHARS:
        return text
    head = RESULT_CHARS * 2 // 3
    tail = RESULT_CHARS - head
    return (
        f"{text[:head]}\n[... {len(text) - RESULT_CHARS} characters cut; "
        f"pull specific ranges with bash (sed/head/grep) if needed ...]\n"
        f"{text[-tail:]}"
    )


# Binary formats read_file must never dump into the context (run #10: an
# .xlsx template read as text cost ~3300 tokens of garbage and the next
# request died on Groq's 8,000 single-request ceiling). Extension first,
# content sniff second -- a renamed binary is still binary.
BINARY_EXTS = frozenset(
    ".xlsx .xls .xlsm .docx .pptx .pdf .dxf .dwg .png .jpg .jpeg .gif "
    ".bmp .tif .tiff .webp .zip .gz .tar .7z .rar .bin .exe .dll .so "
    ".dylib .pyc .npy .npz .parquet .feather .h5 .hdf5 .mat .stl .step "
    ".stp .iges .igs .ifc .rvt .skp".split()
)
_BINARY_HINTS = {
    ".xlsx": "openpyxl (load_workbook, print sheet names, dimensions and a few rows)",
    ".xls": "openpyxl or xlrd (print sheet names, dimensions and a few rows)",
    ".xlsm": "openpyxl (load_workbook, print sheet names, dimensions and a few rows)",
    ".dxf": "ezdxf (print layers, entity counts and the entities you need)",
    ".pdf": "PyPDF2 or pdfplumber if installed (extract text, print the pages you need)",
    ".png": "PIL (print size/mode only; you cannot view the image)",
    ".jpg": "PIL (print size/mode only; you cannot view the image)",
    ".jpeg": "PIL (print size/mode only; you cannot view the image)",
}


def _looks_binary(data: bytes) -> bool:
    """True if a byte sample is binary rather than text.

    NUL is decisive. Otherwise count control bytes (tab/newline/CR are
    text; bytes >= 128 are UTF-8 multibyte and not counted, so Chinese
    text passes). Real text stays far under the 2% line; the .xlsx dump
    in run #10 was mostly control bytes.
    """
    sample = data[:8192]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    bad = sum(1 for b in sample if b < 9 or 13 < b < 32 or b == 127)
    return bad / len(sample) > 0.02


def _looks_binary_text(text: str) -> bool:
    """Same check for already-decoded text (bash output).

    The bridge decodes with replacement, so binary arrives as U+FFFD
    runs and surviving control characters rather than raw bytes.
    """
    sample = text[:8192]
    if not sample:
        return False
    if "\x00" in sample:
        return True
    bad = sum(
        1
        for ch in sample
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t\r")
    )
    return bad / len(sample) > 0.02


def _binary_refusal(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    hint = _BINARY_HINTS.get(
        ext, "Python (parse the format, print a compact summary)"
    )
    return (
        f"error: {path} is a binary file ({ext or 'no extension'}); "
        "read_file only returns text, and dumping binary bytes would "
        "waste the context. Inspect it with bash + Python instead, "
        f"using {hint}. Keep printed output under ~100 lines."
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
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ModelReply:
        # Streamed: tokens arrive continuously, so neither the egress proxy's
        # 1800 s idle kill nor the client's 1800 s read timeout can fire
        # while the model is still generating (a non-streaming call produces
        # no bytes at all until the whole reply exists). Usage arrives in
        # the final chunk when include_usage is set. max_tokens defaults to
        # MAX_OUTPUT_TOKENS; the loop shrinks it after a 413 (Groq counts
        # prompt + max_completion_tokens against its 8,000 ceiling).
        # temperature defaults to MODEL_TEMPERATURE; the loop bumps it on
        # bad-tool-JSON recovery re-asks (run #11).
        stream = await asyncio.wait_for(
            self._client.chat.completions.create(
                model=self._model,
                messages=self._mark_cache(messages),
                tools=tools,
                tool_choice=tool_choice,
                reasoning_effort=self._effort,
                temperature=MODEL_TEMPERATURE if temperature is None else temperature,
                max_completion_tokens=max_tokens or MAX_OUTPUT_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            ),
            timeout=timeout,
        )
        text_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] | None = None
        finish_reason: str | None = None
        try:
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
        except Exception as exc:
            # A mid-stream error (run #11: Groq rejecting malformed
            # tool-call arguments) must not take the partial reply
            # down with it: attach what arrived so the loop can log
            # the bad arguments (truncated) before recovering.
            exc.partial_reply = {  # type: ignore[attr-defined]
                "text": "".join(text_parts),
                "tool_calls": [
                    dict(slot) for _, slot in sorted(calls.items())
                ],
                "finish_reason": finish_reason,
            }
            raise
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
        max_tokens: int | None = None,
        temperature: float | None = None,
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
            output = str(result["output"])
            if _looks_binary_text(output):
                # `cat template.xlsx` and friends: binary bytes in the
                # prompt are pure waste and can push the request over
                # Groq's single-request ceiling (run #10).
                return (
                    f"exit code {result['exit_code']}\n[binary output "
                    f"suppressed ({len(output)} chars); redirect it to a "
                    "file and inspect with Python, printing a compact "
                    "summary instead]"
                )
            return clip(f"exit code {result['exit_code']}\n{output}")
        if name == "read_file":
            path = str(args["path"])
            if os.path.splitext(path)[1].lower() in BINARY_EXTS:
                return _binary_refusal(path)
            data = await session.read_file(path)
            if _looks_binary(data):
                return _binary_refusal(path)
            return clip(data.decode("utf-8", "replace"))
        if name == "write_file":
            size = await session.write_file(str(args["path"]), str(args["content"]))
            return f"wrote {size} bytes to {args['path']}"
        return f"error: there is no tool named {name}"
    except (ple_bridge.TaskError, KeyError, ValueError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


# Prompt-size estimate. chars/4 underestimated run #10's fifth prompt by
# ~18% (7346 estimated vs ~8710 actual) -- code, tables and paths
# tokenize denser than prose. chars/3.5 plus per-message overhead plus
# the tool schemas (sent with every request, counted by Groq) over-
# estimated run #10's four successful prompts by ~13% in aggregate.
# Over-estimating is the safe direction: it trims a little early instead
# of eating a 413.
CHARS_PER_TOKEN = 3.5
MESSAGE_TOKEN_OVERHEAD = 8
TOOLS_TOKEN_OVERHEAD = int(len(json.dumps(TOOLS)) / CHARS_PER_TOKEN) + 16


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough prompt size in tokens, tool schemas included."""
    chars = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    chars += len(str(part.get("text", "")))
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            chars += len(str(fn.get("name", ""))) + len(
                str(fn.get("arguments", ""))
            )
    return (
        int(chars / CHARS_PER_TOKEN)
        + MESSAGE_TOKEN_OVERHEAD * len(messages)
        + TOOLS_TOKEN_OVERHEAD
    )


TRIM_NOTE = (
    "\n[... trimmed to save context; the file is still on disk -- "
    "re-read only the specific part you need with bash (sed/head/grep), "
    "do not re-read the whole file]"
)
TRIM_STUB = (
    "[old tool result trimmed to save context; re-run the tool or read "
    "the specific part you need if it matters]"
)


async def _trim_context(
    session: ple_bridge.Session, messages: list[dict[str, Any]], reason: str = "context full"
) -> bool:
    """One progressive trim pass over old history. Returns False when
    nothing is left to cut, so the caller can give up instead of looping.

    Passes, mildest first; each call runs the first pass that applies
    and the budget loop in solve() calls again while still over budget:
    A. tool results over 2k chars: older half cut to 1k chars;
    B. tool results over 1k chars: older half cut to 400;
    C. tool results over 400 chars: older half replaced by a stub, and
       old assistant text over 1k chars cut to 400;
    D. drop the oldest assistant+tool turn entirely (never the last
       one, never system/instruction -- those are not tool/assistant
       turns and are never touched by any pass).
    Recent results survive longest because every pass cuts the older
    half of its candidates first, and the most recent tool result is
    never a candidate: the model has not seen it yet, and sacrificing
    output cap (the 413 path) beats blinding the model. System and
    instruction are never touched.
    """
    tool_idx = [
        n for n, m in enumerate(messages) if m.get("role") == "tool"
    ]
    last_tool = tool_idx[-1] if tool_idx else -1

    def _cut(candidates: list[int], keep: int) -> bool:
        if not candidates:
            return False
        for n in candidates[: max(1, len(candidates) // 2)]:
            messages[n]["content"] = (
                str(messages[n]["content"])[:keep] + TRIM_NOTE
            )
        return True

    long = [
        n
        for n in tool_idx
        if n != last_tool
        and len(str(messages[n].get("content", ""))) > 2 * CUT_KEEP
    ]
    if _cut(long, CUT_KEEP):
        await session.log(f"{reason}: cut {len(long)} old tool results to {CUT_KEEP} chars")
        return True
    medium = [
        n
        for n in tool_idx
        if n != last_tool
        and len(str(messages[n].get("content", ""))) > CUT_KEEP
    ]
    if _cut(medium, 400):
        await session.log(f"{reason}: cut {len(medium)} old tool results to 400 chars")
        return True
    stubbed = False
    small = [
        n
        for n in tool_idx
        if n != last_tool
        and len(str(messages[n].get("content", ""))) > 400
        and messages[n].get("content") != TRIM_STUB
    ]
    if small:
        for n in small[: max(1, len(small) // 2)]:
            messages[n]["content"] = TRIM_STUB
        stubbed = True
    asst = [
        n
        for n, m in enumerate(messages[:-1])
        if m.get("role") == "assistant"
        and isinstance(m.get("content"), str)
        and len(m["content"]) > CUT_KEEP
    ]
    if _cut(asst, 400):
        stubbed = True
    if stubbed:
        await session.log(f"{reason}: stubbed old tool results / assistant text")
        return True
    # Drop the oldest assistant+tool turn, keeping the most recent one:
    # the model must always see the result of its latest action.
    groups: list[tuple[int, int]] = []
    n = 0
    while n < len(messages):
        if messages[n].get("role") == "assistant" and messages[n].get("tool_calls"):
            end = n + 1
            while end < len(messages) and messages[end].get("role") == "tool":
                end += 1
            groups.append((n, end))
            n = end
        else:
            n += 1
    if len(groups) > 1:
        start, end = groups[0]
        del messages[start:end]
        await session.log(f"{reason}: dropped oldest turn ({end - start} messages)")
        return True
    return False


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
    shrink_retries = 0
    bad_json_retries = 0
    temperature = MODEL_TEMPERATURE
    recovery_message: dict[str, Any] | None = None
    output_cap = MAX_OUTPUT_TOKENS
    total_in = total_out = total_cache = 0
    warned_cap = False
    # Budget clocks (run #12): turns completed, wall time since start,
    # charged tokens (cached input is free on Groq). Stages fire once.
    turns = 0
    started = time.monotonic()
    stage_fired: set[str] = set()
    hard_stop = False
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
        # Budget stages: checkpoint -> wrap-up -> hard stop. Checked
        # before each request so the order lands in the very next
        # prompt; deliverable status is verified on disk (one exec, no
        # model turn) so the message can name the real state.
        elapsed = time.monotonic() - started
        charged = total_in - total_cache + total_out
        stage = _budget_stage(turns, elapsed, charged)
        if stage is not None and stage not in stage_fired and not wrap_up:
            stage_fired.add(stage)
            status = await _check_deliverable(session, deliverable_path)
            await session.log(
                f"budget stage {stage}: turns={turns} "
                f"elapsed={elapsed:.0f}s charged_tokens={charged} "
                f"deliverable={status}"
            )
            if stage == "checkpoint":
                messages.append(
                    {
                        "role": "user",
                        "content": _checkpoint_message(
                            deliverable_path, status, turns
                        ),
                    }
                )
            elif stage == "wrapup":
                messages.append(
                    {
                        "role": "user",
                        "content": _wrapup_message(
                            deliverable_path, status, turns
                        ),
                    }
                )
            else:  # hard: tools off, summary only, whatever is on disk
                hard_stop = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Budget exhausted (turn/time/token limit). "
                            "Do not call any tool. Reply now with your "
                            "short summary: each deliverable, where it "
                            "is, and the key results."
                        ),
                    }
                )
        final_wrap = wrap_up or hard_stop
        # Keep the prompt under budget: Groq rejects a single request
        # whose prompt + max_completion_tokens exceeds 8,000 with 413
        # (run #10), and waiting never fixes that. Only old tool results
        # and turns are trimmed, never system/instruction or the latest
        # tool result.
        while _estimate_tokens(messages) > PROMPT_TOKEN_BUDGET:
            if not await _trim_context(
                session, messages, "prompt over budget"
            ):
                break
        est = _estimate_tokens(messages)
        await session.log(
            f"request: turn {turns + 1}, prompt est ~{est} tokens + max output "
            f"{output_cap} = ~{est + output_cap} (Groq ceiling 8000), "
            f"temperature {temperature}"
        )
        try:
            reply = await model.complete(
                messages,
                TOOLS,
                tool_choice="none" if final_wrap else "auto",
                timeout=None if left is None or final_wrap else max(1.0, left - WRAP_UP_SEC),
                max_tokens=output_cap,
                temperature=temperature,
            )
        except asyncio.TimeoutError:
            continue  # a call still running at wrap-up is stopped; ask again
        except Exception as exc:  # model endpoint errors only (openai.APIError)
            status = getattr(exc, "status_code", None)
            if _is_bad_tool_json_error(exc):
                # The model's tool-call arguments were not valid JSON
                # (run #11). NEVER resend verbatim: the identical
                # request produced the identical bad output 6 times
                # and burned ~25k tokens. Log the partial bad
                # arguments, feed the failure back as an observation,
                # bump the temperature a step and re-ask -- a changed
                # prompt at a changed temperature is a new generation.
                # No sleep here: the proxy's 429 pacing already spaces
                # requests against the TPM window.
                await session.log(
                    f"bad tool-call JSON ({str(exc)[:160]}); partial: "
                    f"{_partial_reply_summary(exc)}"
                )
                if bad_json_retries >= MAX_BAD_TOOL_JSON_RETRIES:
                    await session.log(
                        "bad tool-call JSON: recovery retries exhausted "
                        f"({MAX_BAD_TOOL_JSON_RETRIES}); giving up"
                    )
                    raise
                bad_json_retries += 1
                temperature = round(
                    min(0.4, MODEL_TEMPERATURE + 0.1 * bad_json_retries), 2
                )
                observation = _bad_tool_json_observation(
                    bad_json_retries, final_wrap
                )
                if recovery_message is not None and any(
                    m is recovery_message for m in messages
                ):
                    # Escalate the same observation in place instead of
                    # stacking near-duplicates into a scarce prompt.
                    recovery_message["content"] = observation
                else:
                    recovery_message = {
                        "role": "user",
                        "content": observation,
                    }
                    messages.append(recovery_message)
                await session.log(
                    f"bad tool-call JSON: recovery retry "
                    f"{bad_json_retries}/{MAX_BAD_TOOL_JSON_RETRIES} "
                    f"with observation, temperature -> {temperature}"
                )
                continue
            if status == 413:
                # Single request over Groq's ceiling: the estimate was
                # low or fixed costs alone are too big. Waiting is
                # useless (that is what 429 is for); shrink and retry:
                # trim toward 80% of the current estimate and cut the
                # output cap by a quarter. The cap stays shrunk for the
                # rest of the run -- it is calibration, not a transient.
                if shrink_retries >= MAX_SHRINK_RETRIES:
                    raise
                shrink_retries += 1
                before = _estimate_tokens(messages)
                target = int(before * 0.8)
                while _estimate_tokens(messages) > target:
                    if not await _trim_context(session, messages, "413 shrink"):
                        break
                output_cap = max(
                    MIN_OUTPUT_TOKENS, int(output_cap * 0.75)
                )
                await session.log(
                    f"413 request too large ({str(exc)[:160]}); prompt "
                    f"est {before} -> {_estimate_tokens(messages)}, max "
                    f"output -> {output_cap}; shrink retry "
                    f"{shrink_retries}/{MAX_SHRINK_RETRIES}"
                )
                continue
            if status == 400 and CONTEXT_FULL.search(str(exc)):
                if await _trim_context(session, messages):
                    continue
                raise
            wait = next(waits, None)
            if status == 429:
                # Honour the server's Retry-After when it has one: Groq's
                # TPM 429s say how long the per-minute window needs to
                # drain (a ~7500-token request needs most of a minute).
                # The OpenAI client already retried 5 times inside
                # complete(); this layer retries again, and the fixed
                # waits are the floor, not the ceiling, when a longer
                # wait is asked for.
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
        turns += 1  # one completed model reply = one budget turn
        shrink_retries = 0
        bad_json_retries = 0
        temperature = MODEL_TEMPERATURE
        recovery_message = None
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
        if final_wrap or not reply.tool_calls:
            # A text-only reply ends the run ONLY if the model has already
            # done real work with tools. Run #6 died here: the model wrote
            # a plan in prose (code pasted in markdown, never executed) and
            # the loop accepted it as the final answer after 1 tool call
            # total — no deliverable on disk, score 0.
            if final_wrap or nudges == MAX_NUDGES:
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
