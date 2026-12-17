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
* Tool results are clipped in the middle (2.4k chars) so one big file
  cannot blow up the context; binary files are refused by read_file
  outright (run #10: the model read an .xlsx template and ~3300 tokens
  of binary garbage landed in the prompt). When the prompt estimate
  exceeds ``PROMPT_TOKEN_BUDGET``, old tool results are cut
  progressively -- 1k chars, then 400, then a stub, then whole old
  turns are dropped -- until it fits or nothing is left to cut.
* This loop is the SINGLE retry owner (run #13: proxy + OpenAI client
  + harness each retried 429s; the proxy alone waited 10,246 s, the
  tail a dead daily quota whose hours-long Retry-After was capped at
  120 s and retried anyway, and the step timeout killed the run with
  nothing exported -- the hard-stop clock checks only ran between
  turns, and one turn blocked in retry waits for tens of minutes).
  The proxy and the client now retry nothing. Here, every wait and
  every model call is bounded by the session hard deadline minus a
  summary reserve, so the hard stop fires even mid-wait. A 429 whose
  Retry-After exceeds MAX_QUOTA_WAIT_SEC is a dead daily quota, not
  a window: the loop stops gracefully with whatever is on disk
  instead of burning the day's 100 requests waiting. Short 429s and
  transient 5xx/connection failures retry at most 3 times per turn.
  Requests are also paced proactively -- spaced by request size
  against the 8,000/min window -- so most turns never eat a 429.
  A 400 that is not about context is fatal, except the proxy's
  request-budget refusal, which is the same graceful stop.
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
* The prompt is kept under ``PROMPT_TOKEN_BUDGET`` (default 4200 tokens)
  by trimming old tool results. The pair is sized for Groq's free tier:
  Groq counts a request as prompt tokens + ``max_completion_tokens``
  against the 8,000 tokens/min limit, so ONE request over 8,000 is
  rejected with 413 no matter how long you wait (run #10 died exactly
  here: prompt ~8700 + cap 4096 = 12806 requested, limit 8000, harness
  gave up with nothing on disk). The pair has been cut twice since --
  5500+2048 monopolised the minute window (run #12: 223 waits), then
  4500+1536=6036 still hit the 200k/day cap at ~34 turns (run #13:
  34 x ~6036 ~= 205k requested), which says the daily cap is charged
  close to the requested size, not the smaller actual usage. Run #14
  ran 4200+1280=5480 cleanly (36 attempts, zero 429s) but the 1280
  cap truncated 6 of 30 replies and 5 tool calls arrived as bad JSON,
  so the pair is rebalanced to 4200+1536=5736: prompt room is kept
  (cutting it worsens the amnesia below), attempts stay ~34/day, and
  the token budget counts requested size so wrap-up fires before the
  daily wall, not at it. A 413 is
  not fatal: the loop trims harder, shrinks the output cap and
  retries.
* Turn / time / token / attempt budgets with an early checkpoint
  (run #12: the model worked ~47 turns over 6 hours, throttled the
  whole way, and was killed by the job limit with NO deliverable on
  disk -- all of it lost; run #13: the budgets existed but a turn
  blocked in retry waits never reached the checks). At turn 10 the
  loop demands a first complete, zipped deliverable (checkpoint); at
  turn 30 (or 2 h elapsed, or 150k requested tokens, or 62 attempts)
  it orders wrap-up -- stop exploring, write, zip, verify; at turn
  40 (or 2.5 h, or 185k tokens, or 78 attempts) tools are switched
  off and only the summary is taken. Every wait and call is bounded
  by the hard deadline, so these clocks fire even mid-retry. A
  mediocre deliverable on disk grades; a brilliant exploration that
  never wrote one scores 0.
* The model is now Groq's hosted ``openai/gpt-oss-120b`` (dev-run #9),
  reached through the groq_proxy.py shim on localhost:8080, which
  rewrites the model name the kit sends. Groq runs at ~500 tok/s, so
  generation time is not the constraint; the free tier is: 8,000
  tokens/min, 200,000 tokens/day and, from 2026-12-14, 100
  requests/day per model. Every model call reports token usage
  through ``session.usage`` and the running total is logged, with a
  warning at 150k tokens (75% of the daily cap).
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
* Content gate (run #16: first workflow success, still 0 -- at
  reasoning "low" the model rushed: read task.md once, never looked
  at templates/library, wrote a placeholder generator to a relative
  path that landed outside the deliverable folder, zipped the empty
  output dir -- entries `output/` and `output/.keep` -- and declared
  done after 7 requests; the check above saw a non-empty namelist
  and waved it through). The check now inspects contents: a zip
  with no real file (only directories, .keep placeholders, 0-byte
  entries) is "hollow", and when the instruction names the required
  files they are parsed and matched by basename -- missing ones make
  it "incomplete", named in every reminder and bounce. Hollow /
  incomplete keeps the checkpoint reminder riding and bounces a
  done-claim back to work (done gate, capped, budget clocks behind
  it). Reasoning effort goes back up to "medium": the truncation
  correction now catches cap overruns, charged tokens count
  requested size either way, and low's failure mode -- shallow
  placeholder work inside real files -- is the one no content check
  can see.
* Quality gate (run #17: form complete, content placeholder --
  29 turns, 37 attempts, charged 190k, all five required files
  present, artifacts 1/29 usable, still 0: the DXF was empty
  SECTIONs with zero entities, constraint_register.xlsx was a
  renamed CSV with invented values, the PDF was one placeholder
  page, design_basis.md generic template prose; only the
  schedule was a real xlsx). The content check now also
  format-checks each required file with container stdlib only
  (real xlsx zip structure + worksheet cells, DXF ENTITIES
  entity count, extractable PDF text, md/csv/json floors --
  conservative, placeholder-only) and reports "placeholder"
  with each bad file and reason named; placeholder rides the
  reminder and bounces done-claims like hollow/incomplete.
  The workflow order flips to extraction-first (governing
  documents/templates into a notes file with values + sources
  before any deliverable is written; invented values score 0),
  the progress state tracks whether extraction notes exist,
  and reasoning effort is staged for gpt-oss: "high" while
  exploring/extracting (short inspection calls, quality is
  decided there), "medium" from the checkpoint on (writing
  chunks, where truncation burns attempts -- run #17 already
  spent 37 attempts/190k at medium, so flat "high" risks
  never finishing; REASONING_EFFORT=auto selects the staging,
  a flat level still overrides).
* Pacing layer (run #18: extraction-first regressed to 1 of 5
  files in the zip, still 0 -- turns 1-10 were pure `ls -R`
  loops, no notes, no governing document ever read; 7 of 33
  attempts died as bad tool-call JSON and 1 truncated, mostly
  long generator heredocs at reasoning "medium"; the schedule
  was rewritten 3x and constraint_register regenerated 4x,
  every script exit 0 and landing loose in output/, but the
  zip was built once (turn 17, schedule only) and never
  rebuilt -- reminders named the files "missing" from the
  zip and the model read that as "regenerate them", so
  calculations.pdf and design_basis.md were never attempted;
  hard stop at 25 turns / charged 189k, incomplete). Fixes:
  extraction is timeboxed (turns 1-6, then writing regardless
  of notes), required files get per-file turn deadlines in
  the progress state (all valid first, quality after), the
  deliverable check itself repackages loose required files
  sitting beside the zip into it (only adding missing ones,
  never overwriting entries -- packaging is mechanical, and
  a turn spent re-zipping or regenerating a present file is
  a turn not spent on the next file), regenerating an
  already-produced required file while others are missing
  is blocked with the next file named, and staged reasoning
  becomes high-extract / low-write / medium-improve: "medium"
  writing is where the bad-JSON/truncation burn was, while
  the gates + schedule now force form at "low" (run #16's
  rush is bounded by them) and "medium" returns once a
  complete valid zip exists to improve.
* Packaging invariant (failure-replay suite, after run #18):
  packaging is mechanical and never the model's job again.
  Every deliverable check -- and every exit from solve(),
  including the kit-clock wrap-up and the nudge cap, which
  previously returned a summary with loose files unzipped --
  leaves the zip holding the best available copy of each
  required file: loose files beside the zip (recursive,
  case-insensitive) compete with zip entries, format-valid
  beats placeholder at any age (a fix that landed loose
  replaces the fake entry), newer content beats a stale zip,
  duplicates collapse, extras survive, corrupt/empty/missing
  zips rebuild from loose files. tests/test_failure_replay.py
  replays runs #11/#14-#18 against a real filesystem and
  asserts the invariant end to end.
* Behaviour layer (run #14: first clean completion -- 30 turns, zero
  429s -- still scored 0 because the deliverable never existed; the
  model re-ran ls/mkdir/read_task.md all run, ignored the checkpoint
  and wrap-up orders, and hallucinated a finished package in its
  summary). Trimming to a 4200-token prompt erases the model's memory
  of its own actions, so the harness keeps that memory for it: a
  compact progress state (actions done with repeat counts, files
  written, deliverable status, stage) is injected right after the
  instruction and updated in place every turn -- user-role, so the
  trimmer never touches it. Exact repeats are called out in the tool
  result from the 2nd occurrence, and repeat inspections (read_file /
  mkdir from the 2nd, other ls/cat/grep-style calls from the 3rd, or
  the 2nd once wrap-up starts) are not executed at all: the result
  says the step is done and orders the next one. From the checkpoint
  on, the deliverable is checked on disk every turn and, while it is
  missing, a concrete write-it-now reminder rides every request
  (updated in place, escalating) instead of firing once and being
  trimmed away. Exploration is not hard-banned in wrap-up -- the
  model may still need one spec value -- but repeat exploration is.
* Truncation layer (run #15: behaviour layer worked -- repeats
  blocked, 13 reminders fired -- still 0, because from the
  checkpoint on almost every reply hit the 1536 output cap with
  NO tool call: reasoning_effort was "high", reasoning tokens
  count against the cap for gpt-oss, and the model trying to
  produce the whole deliverable in one reply was cut off before
  the call was emitted; the old "continue where it stopped" nudge
  invited the same giant reply again). Fixes: reasoning_effort
  is explicit for gpt-oss (omitting it would let the evaluation
  gateway default it back to "high" -- upstream docs/models.md;
  REASONING_EFFORT overrides; "low" for #16, rebalanced to
  "medium" after #16 rushed -- see content gate above); a reply
  truncated before its tool call is discarded whole and answered
  with an escalating small-step correction, never a continuation
  nudge;
  write_file grows files by append=true chunks; checkpoint /
  reminder orders say one file per turn, never all files in one
  reply; the system prompt makes tool-call-first a hard rule.
  Fixed prompt costs are capped (state block, reminder, one-shot
  stage order removed once the reminder rides, correction
  observations removed once a tool call lands) after run #15's
  prompt estimate reached ~4632 against the 4200 budget.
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
# One tool result enters the context at most this many chars (~690 tokens
# at the estimator's chars/3.5). Run #10: a single read_file of task.md
# added ~2000 tokens and the .xlsx template ~3300 more, and the next
# request died on Groq's single-request ceiling. The task spec is already
# in the instruction, so clipping a re-read loses little; the model can
# pull specific ranges with bash (sed/head/grep) when it needs detail.
# Cut 3000 -> 2400 with the prompt budget (run #13 sizing): fixed costs
# are ~3.1k estimated tokens, so at a 4200 budget one clipped result is
# most of the history room there is.
RESULT_CHARS = 2_400
# Transient-failure backoff floors, one per retry, at most 3 retries
# per turn. This loop is the single retry owner (proxy and OpenAI
# client retry nothing), and since 2026-12-14 every retry spends one
# of the day's 100 requests -- a turn that needs a 4th retry is
# facing a quota wall, not a hiccup, and the graceful stop below
# beats burning requests on it (run #13 burned 124 waits).
RETRY_WAITS = (5, 15, 30)
MAX_TRANSIENT_RETRIES = len(RETRY_WAITS)
# A 429 whose Retry-After exceeds this is a dead daily quota (token
# or request cap; Groq asks for hours), not the per-minute window
# (which drains in under ~90 s at our request size). Waiting it out
# is how run #13 spent 2.85 h in proxy waits and got killed with
# nothing exported: stop gracefully instead, deliverable on disk.
MAX_QUOTA_WAIT_SEC = 180.0
# Reserve at the end of the hard deadline for the final summary call
# (pacing wait + generation). Every retry wait and model call is
# bounded by hard_deadline - reserve, so the hard stop can always
# still take its summary and the kit can score/export afterwards.
SUMMARY_RESERVE_SEC = 240.0
# Proactive pacing against the per-minute window: space model calls
# by requested size / PACE_TPM so turns arrive as the window drains
# instead of eating a 429 each (runs #12/#13). 0 disables (tests,
# stub runs, and the final evaluation's unthrottled sponsored model
# can set PLE_PACE_TPM=0). Read at solve() time, not import time.
PACE_TPM_ENV = "PLE_PACE_TPM"
DEFAULT_PACE_TPM = 8_000.0
MAX_NUDGES = 3
# Done gate (runs #7, #16): a model that says "done" while the
# deliverable is missing/empty/invalid -- or, since #16, hollow (zip
# of an empty folder: only directory/.keep entries) or incomplete
# (required files named in the instruction absent from the zip) --
# is bounced back to work with the exact defect named, this many
# times. Each bounce can be followed by many tool turns, so 6
# done-claims is generous; the cap plus the budget clocks (hard turn
# / attempts / tokens) bound the loop if the model cannot or will
# not produce the files, and the run then ends with whatever is on
# disk instead of looping forever.
MAX_DELIVERABLE_NUDGES = 6
# The deliverable path is named in the instruction, e.g. "write your
# deliverable to `/filesystem/.../output/submission.zip`".
DELIVERABLE_RE = re.compile(r"(/[^\s\"'`]+?\.zip)")
CUT_KEEP = 1_000
# Groq free-tier request sizing (runs #10, #12, #13). Groq counts a
# request as prompt tokens + max_completion_tokens against the 8,000
# tokens/min limit, so a single request over 8,000 is rejected with 413
# and waiting never helps -- unlike a 429, which is the per-minute
# window and drains. Run #10: prompt ~8700 + cap 4096 = 12806
# requested, limit 8000, dead. The first fix (5500 + 2048 = 7548)
# stayed under the ceiling but still monopolised the window: run #12
# ate 223 rate-limit waits and ~47 turns took the full 6 h job limit.
# The second fix (4500 + 1536 = 6036) paced better but run #13 hit
# the 200k/day cap at ~34 turns -- 34 x 6036 ~= 205k requested --
# which says the daily cap is charged close to the requested size
# (prompt + cap), not the smaller actual usage. Run #14 then ran
# 4200 + 1280 = 5480 exactly as designed -- 30 turns, 36 attempts,
# zero 429s, charged ~196k -- and still scored 0: the 1280 cap
# truncated 6 of 30 replies (finish_reason=length) and 5 tool calls
# arrived as bad JSON, while the tight prompt made trimming erase
# the model's memory of its own actions and it looped on
# re-exploration. Rebalanced to 4200 + 1536 = 5736 for run #15:
# +20% output room for reasoning + a code turn, prompt room kept
# (3900 + 1792 was rejected -- history room falls under ~750 tokens
# before the progress-state block, worsening the amnesia that caused
# the looping; the state block below is the memory fix, not a bigger
# prompt). Attempts stay ~34/day (196k / 5736), pacing ~45 s/turn,
# token budget counts requested size: wrap-up at 150k lands around
# attempt 26, hard stop at 185k around attempt 32, both before the
# daily wall. Fixed costs (system ~600 + instruction ~2300 + tools
# ~280 + progress state ~250 estimated tokens) leave ~770 tokens of
# tool history before trimming starts -- old results stub sooner,
# but the state block remembers what was done, so re-pulling is a
# choice, not a reflex.
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "1536"))
PROMPT_TOKEN_BUDGET = int(os.environ.get("PROMPT_TOKEN_BUDGET", "4200"))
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
def _reasoning_effort(stage: str | None = None) -> str | None:
    """Reasoning level to send explicitly, or None to omit the field.

    Run #15 is why this exists: the harness sent reasoning_effort=
    "high" with a 1536-token output cap, and from the checkpoint
    on almost every reply burned the whole cap on reasoning and
    was truncated before any tool call was emitted -- 10
    tool-less truncated turns, no file ever written, score 0.
    Reasoning tokens count against max_completion_tokens for
    gpt-oss, so at this cap the effort level IS the truncation
    budget. Run #16 showed the other end: "low" fixed the
    truncation and the model rushed a placeholder empty-folder
    zip. Run #17 at flat "medium" produced all five files with
    placeholder content and invented values (29 turns, 37
    attempts, charged 190k): form was forced by the gates,
    substance was not. Effort was staged high-explore /
    medium-write for run #18, which regressed to 1 of 5
    files: explore turns were pure ls loops (high bought
    nothing observable, 1 bad JSON, no truncation), while
    medium writing burned 6 bad-JSON attempts + 1 truncation
    on long generator heredocs. So staging is now
    high-extract (turns 1-6 only) / low-write (tool call
    lands fast; schedule, format gate, done gate and
    repackage force completeness, bounding run #16's
    low-rush failure) / medium-improve (once a complete
    valid zip exists, quality work gets the reasoning).
    Flat "high" stays rejected; charged tokens count
    requested size either way, so staging costs no extra
    quota per attempt. REASONING_EFFORT overrides:
    a flat level (low/medium/high) applies all run, "auto"
    selects the staging (submission.yaml sets "auto" so the
    choice is visible where the evaluator reads it), and
    "off"/"none" omits the field -- only for endpoints that
    reject it, never for gpt-oss: upstream docs/models.md says
    the evaluation gateway defaults an omitted reasoning level
    to the model's highest ("high" for gpt-oss), so omitting
    it would silently restore flat-high in the final
    evaluation. low/medium/high are gpt-oss-native levels,
    legal on google-cloud/gpt-oss-120b.
    """
    env = os.environ.get("REASONING_EFFORT", "").strip().lower()
    if env and env != "auto":
        return None if env in ("off", "none") else env
    model = MODEL.lower()
    if "gpt-oss" in model:
        if stage in (None, "explore"):
            return "high"
        return "medium" if stage == "improve" else "low"
    if any(m in model for m in ("claude", "glm", "gpt-6", "deepseek-v4")):
        return "max"
    return "high"


# Warn when the run's token total reaches this many tokens: the Groq free
# tier caps at 200,000 tokens/day per model, and a run that crosses it
# mid-task gets 429s until the cap resets at midnight UTC.
GROQ_DAILY_TOKEN_WARN = 150_000
# Turn / time / token / attempt budgets (runs #12 and #13). #12: the
# model worked ~47 turns across the full 6 h job limit, throttled by
# 429s the whole way, and was killed with no deliverable on disk and
# nothing exported -- every turn lost. #13: these budgets existed but
# the checks only ran between turns, and one turn blocked in layered
# retry waits (proxy 4 attempts x up to 120 s, client 5 retries,
# harness backoff to 300 s x 8) for tens of minutes at a time, so the
# hard stop never fired and the 175 min step timeout killed the run.
# Run #14 fired checkpoint/wrap-up/hard exactly on schedule and the
# model ignored all three, exploring until turn 28 -- a one-shot
# order gets trimmed and forgotten, so from the checkpoint on the
# deliverable is re-checked every turn and the order repeats (in
# place, escalating) until the zip exists; checkpoint also moved
# 14 -> 10 so ~24 attempts remain to recover. Exploration without a
# checkpoint is worth 0, and a budget that
# cannot interrupt a wait is not a budget, so: at CHECKPOINT_TURN a
# first complete deliverable must be written and zipped; at WRAPUP_*
# exploration stops and only writing/zipping/verifying remains; at
# HARD_* tools are switched off and the summary is taken with
# whatever is on disk. Four clocks because four things can run out
# first: turns (the model wandering), wall time (rate-limit pacing --
# a dev run must end well inside the workflow's 175 min step timeout
# so the kit can still score and export; 2.5 h hard + setup/verifier
# leaves ~25 min of step margin), requested tokens (the 200k/day
# Groq cap, charged close to prompt+cap -- see sizing above), and
# attempts (the 100 requests/day cap from 2026-12-14: every attempt,
# retries included, is one request). Attempt accounting for a full
# run: workflow probe <= 3 + harness <= HARD_ATTEMPTS + 1 summary
# call = <= 82, inside the proxy's 85 backstop and the 100/day cap.
# Env-overridable for the final evaluation, where the sponsored
# model is not rate-limited like Groq's free tier.
# Extraction timebox + per-file deadlines (run #18: turns 1-10
# pure ls loops, extraction never happened, writing started at
# the turn-10 checkpoint with ~15 attempts of real budget left
# and bad-JSON burn on top). Extraction gets turns 1..6; from
# turn 6 the state orders writing whether or not notes exist
# (gaps filled later, during improvement). Required file i is
# due by EXTRACT + STEP*(i+1) -- five files: 8/10/12/14/16,
# complete zip by ~17, leaving the back half of the budget
# for bad-JSON recovery and quality improvement. Checkpoint
# (first on-disk check + repackage + reminder) moves 10 -> 8
# to match the first file deadline. Env-overridable like the
# other clocks for the final evaluation's larger budget.
EXTRACT_DEADLINE_TURN = int(os.environ.get("PLE_EXTRACT_TURN", "6"))
FILE_DEADLINE_STEP = int(os.environ.get("PLE_FILE_STEP", "2"))
CHECKPOINT_TURN = int(os.environ.get("PLE_CHECKPOINT_TURN", "8"))
WRAPUP_TURN = int(os.environ.get("PLE_WRAPUP_TURN", "30"))
HARD_TURN = int(os.environ.get("PLE_HARD_TURN", "40"))
WRAPUP_ELAPSED_SEC = float(os.environ.get("PLE_WRAPUP_ELAPSED_SEC", "7200"))
HARD_ELAPSED_SEC = float(os.environ.get("PLE_HARD_ELAPSED_SEC", "9000"))
WRAPUP_TOKENS = int(os.environ.get("PLE_WRAPUP_TOKENS", "150000"))
HARD_TOKENS = int(os.environ.get("PLE_HARD_TOKENS", "185000"))
WRAPUP_ATTEMPTS = int(os.environ.get("PLE_WRAPUP_ATTEMPTS", "62"))
HARD_ATTEMPTS = int(os.environ.get("PLE_HARD_ATTEMPTS", "78"))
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


async def _sleep(seconds: float) -> None:
    """Indirection so tests can record waits instead of serving them."""
    await asyncio.sleep(seconds)


def _is_budget_exhausted_error(exc: BaseException) -> bool:
    """True if the proxy refused locally: request budget spent.

    groq_proxy.py answers 400 with type request_budget_exhausted once
    its 85-attempt backstop is hit. That is not a model error to
    retry or crash on -- it is the graceful-stop signal: end with
    whatever deliverable is on disk so the workflow still exports it.
    """
    return "request_budget_exhausted" in str(exc) or (
        "request budget exhausted" in str(exc)
    )


def _pace_interval_sec(request_tokens: int, pace_tpm: float) -> float:
    """Minimum spacing between model calls for the per-minute window.

    Groq charges a request at close to prompt + max_completion_tokens
    against 8,000/min, so a 5,480-token request needs ~41 s of window
    before the next one fits. Spacing calls by size (plus 2 s margin)
    means most turns never eat a 429 -- cheaper than retrying, since
    every retry also spends one of the day's 100 requests. Clamped:
    tiny early prompts still get a floor, and no single spacing may
    eat more than 75 s of the session.
    """
    if pace_tpm <= 0:
        return 0.0
    return min(75.0, max(10.0, 60.0 * request_tokens / pace_tpm + 2.0))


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


def _truncation_observation(count: int, output_cap: int) -> str:
    """Observation after a reply truncated before its tool call (#15).

    The old handling nudged "continue where it stopped", which
    invited the model to keep producing the same giant reply: run
    #15 truncated 10 turns that way and wrote nothing. The
    truncated text is discarded (the kit docs say the same: never
    let the model see an incomplete turn), and the correction is
    the opposite of continuing -- tool call only, short reasoning,
    files in small append chunks, one file per turn. Escalates
    with consecutive truncations, like the bad-JSON recovery.
    """
    if count >= 3:
        return (
            f"Truncated again ({count} in a row): your reply hit the "
            f"{output_cap}-token cap before any tool call, so nothing "
            "ran. This is the failure that scores 0. Next reply must "
            "be ONLY one tool call, no prose at all: write_file with "
            "at most ~400 characters of content (append=true to "
            "continue a file). Decide in one breath and call."
        )
    if count == 2:
        return (
            f"Your reply was truncated at the {output_cap}-token cap "
            "again, before any tool call was emitted; nothing ran "
            "and the text was discarded. Do not compose a whole file "
            "or the whole deliverable in one reply -- it will be cut "
            "off every time. Next reply: exactly ONE tool call, "
            "almost no prose, reasoning kept to a few lines. Write "
            "one chunk of at most ~500 characters with write_file "
            "(append=true for later chunks), one file per turn."
        )
    return (
        f"Your last reply hit the {output_cap}-token output cap and "
        "was truncated before any tool call was emitted -- nothing "
        "ran, nothing was written, and the truncated text was "
        "discarded. Do not try to produce a whole file or the whole "
        "deliverable in one reply. Next reply: emit exactly ONE "
        "tool call and almost no prose, with reasoning kept short. "
        "Write files in small chunks -- one write_file call with at "
        "most ~800 characters of content, then write_file with "
        "append=true for the next chunk, one file per turn."
    )


def _budget_stage(
    turns: int, elapsed_sec: float, charged_tokens: int, attempts: int = 0
) -> str | None:
    """Which budget stage the run has reached: checkpoint/wrapup/hard.

    Pure function of the four clocks so it can be tested without a
    model. Hard outranks wrapup outranks checkpoint: a run that jumps
    straight past wrapup (one very long rate-limited turn) must not be
    told to merely checkpoint. Attempts count every model call,
    retries included -- since 2026-12-14 each is one of the day's
    100 requests.
    """
    if (
        turns >= HARD_TURN
        or elapsed_sec >= HARD_ELAPSED_SEC
        or charged_tokens >= HARD_TOKENS
        or attempts >= HARD_ATTEMPTS
    ):
        return "hard"
    if (
        turns >= WRAPUP_TURN
        or elapsed_sec >= WRAPUP_ELAPSED_SEC
        or charged_tokens >= WRAPUP_TOKENS
        or attempts >= WRAPUP_ATTEMPTS
    ):
        return "wrapup"
    if turns >= CHECKPOINT_TURN:
        return "checkpoint"
    return None


def _checkpoint_message(
    path: str, status: str, turns: int, detail: str = ""
) -> str:
    """Early-checkpoint order (run #12: 47 turns, nothing on disk).

    Small steps, explicitly: run #15 heard "write every file now"
    and tried to produce the whole deliverable in single replies,
    each truncated by the output cap before its tool call landed.
    One file per turn, small append chunks, is the only shape that
    survives the cap.
    """
    if status in ("ok", "ok_basic"):
        return (
            f"Budget checkpoint ({turns} turns used): a valid "
            f"deliverable already exists at {path} -- good. Keep it "
            "that way: after every improvement, rebuild the zip and "
            "re-verify it, so the on-disk version is always complete "
            "and gradable if the run is cut off."
        )
    out_dir = os.path.dirname(path) or "."
    state = f"{status} ({detail})" if detail else status
    return (
        f"Budget checkpoint ({turns} turns used, deliverable "
        f"{path} is {state}): stop exploring and write a FIRST "
        "COMPLETE version now, in small steps -- one file per turn, "
        "each write_file chunk at most ~800 characters, continued "
        "with append=true; never one giant reply (it is truncated "
        f"before the tool call lands). Files go in {out_dir}/ "
        "(absolute paths only -- a relative path writes to the "
        "wrong folder and the zip stays empty, run #16), then "
        f"zip exactly those files into {path} (list them; never zip "
        "the folder containing the zip; /tmp scripts do not count "
        f"-- only {path} is graded) and verify with `unzip -l`: "
        "every required file must be listed with non-zero size, "
        "or you are not done. "
        "Use only values extracted from the governing documents "
        "(your notes file) -- invented values, renamed-CSV "
        "spreadsheets, empty drawings and placeholder PDFs are "
        "format-checked and bounce. Approximate beats missing. "
        "Follow the progress-state schedule (per-file turn "
        "deadlines, next file named): all files valid first, "
        "improve after; do not regenerate files already "
        "produced -- loose required files are zipped by the "
        "harness itself. "
        "Then improve in place, re-zipping after each change. "
        "This order repeats every turn until the zip contains "
        "the real files."
    )


def _wrapup_message(
    path: str, status: str, turns: int, detail: str = ""
) -> str:
    """Wrap-up order: exploration is over, only delivery remains."""
    state = f"{status} ({detail})" if detail else status
    return (
        f"WRAP-UP ({turns} turns used, deliverable {path} is "
        f"{state}): budget nearly spent. Stop exploring; repeat "
        "inspections are blocked. Remaining turns, small steps "
        "only: (1) finish each deliverable file in write_file "
        "chunks of at most ~800 characters (append=true), one file "
        "per turn, absolute paths only -- never all files in one "
        "reply, it truncates; "
        "(2) loose required files are zipped by the harness "
        "itself -- do not regenerate files already produced, "
        "spend turns only on files still missing; "
        "(3) verify with `unzip -l` that every required file is "
        "listed with non-zero size; (4) summary, "
        "no tool call. Approximate and complete grades; unfinished "
        "exploration scores 0."
    )



# --- Behaviour layer: externalised progress state + anti-repeat ---
# Run #14 looped because trimming a 4200-token prompt erases the
# model's memory of its own actions: ls -R x4, ls templates x5,
# mkdir output x5, task.md read twice despite orders, checkpoint and
# wrap-up ignored, generation script only at turn 28 and its output
# never zipped. The harness therefore keeps the memory itself. The
# state block rides right after the instruction as a user-role
# message updated in place every turn: the trimmer only cuts tool /
# assistant history, so the block is never trimmed, and at ~250
# estimated tokens it replaces far more history than it costs.
_INSPECTION_BASH = re.compile(
    r"^\s*(ls|cat|head|tail|grep|find|stat|file|pdfinfo|wc|du|tree)\b"
)
_MKDIR_BASH = re.compile(r"^\s*mkdir\b")
_PIPE_TAIL = re.compile(r"\s*\|\s*(head|tail)\b[^|]*$")


def _call_args(call: dict[str, Any]) -> dict[str, Any]:
    try:
        args = json.loads(call.get("arguments") or "{}")
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}


def _normalize_bash(command: str) -> str:
    """Canonical form for repeat detection.

    Run #14 repeated `ls -R <dir>` with and without `| head -n 200`;
    those are the same step. Collapse whitespace and drop a trailing
    head/tail pipe so cosmetic variants still count as repeats.
    """
    text = " ".join(str(command).split()).rstrip(";")
    return _PIPE_TAIL.sub("", text).rstrip(";").strip()


def _shorten(text: str, limit: int = 90) -> str:
    """Compact label: long absolute paths collapse to .../basename."""
    text = re.sub(r"/[^\s'\"]*/", ".../", str(text))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _call_label(call: dict[str, Any]) -> str:
    name = call.get("name", "?")
    args = _call_args(call)
    if name == "bash":
        return _shorten(f"bash {_normalize_bash(str(args.get('command', '')))}")
    if name in ("read_file", "write_file"):
        return _shorten(f"{name} {args.get('path', '')}")
    return _shorten(name)


def _is_inspection(call: dict[str, Any]) -> bool:
    """Read-only exploration: safe to block when repeated."""
    if call.get("name") == "read_file":
        return True
    if call.get("name") == "bash":
        command = str(_call_args(call).get("command", ""))
        return bool(_INSPECTION_BASH.match(command) or _MKDIR_BASH.match(command))
    return False


def _call_key(call: dict[str, Any], generation: int) -> tuple:
    """Identity of a tool call for repeat detection.

    Inspection keys ignore the write generation -- `ls templates`
    is the same step no matter what was written since. Action keys
    (scripts, generators) include it, so re-running a generator
    after editing it with write_file counts as progress, while
    re-running it unchanged counts as a repeat. write_file keys on
    path + content hash: rewriting identical content is a repeat,
    new content is progress.
    """
    name = call.get("name", "")
    args = _call_args(call)
    if name == "bash":
        command = _normalize_bash(str(args.get("command", "")))
        if _is_inspection(call):
            return ("bash", command)
        return ("bash", generation, command)
    if name == "read_file":
        return ("read_file", str(args.get("path", "")))
    if name == "write_file":
        content = str(args.get("content", ""))
        return ("write_file", str(args.get("path", "")), hash(content), len(content))
    return (name, json.dumps(args, sort_keys=True)[:200])


class ProgressState:
    """What the model has done, kept outside the trimmed history."""

    def __init__(
        self,
        deliverable_path: str,
        required_files: list[str] | tuple[str, ...] = (),
    ) -> None:
        self.deliverable_path = deliverable_path
        self.deliverable_status = "not checked yet"
        # Content-gate detail (run #16): which required files are
        # missing, or what hollow entries the zip actually holds.
        self.deliverable_detail = ""
        self.stage = "explore"
        self.generation = 0  # bumped by every write_file
        # Extraction-first (run #17: files written from invented
        # values, governing documents never mined). True once a
        # notes/extract file is written; rendered every turn so
        # trimming cannot erase whether extraction happened.
        self.extracted = False
        # Pacing (run #18): required files with per-file turn
        # deadlines. `missing` starts as everything and is
        # updated from each deliverable check; `bad` holds
        # placeholder-named files (allowed to regenerate);
        # `produced` holds required files a successful script /
        # write landed loose in the output folder (the check
        # repackages them into the zip -- regenerating one
        # while others are missing is blocked, run #18 looped
        # constraint_register 4x that way).
        self.required_files = list(required_files)
        self.missing_files = list(required_files)
        self.bad_files: list[str] = []
        self.produced_files: list[str] = []
        # key -> [label, count, last turn, result snippet]
        self.actions: dict[tuple, list[Any]] = {}
        self.files_written: list[str] = []

    def deadline_for(self, name: str) -> int | None:
        if name not in self.required_files:
            return None
        idx = self.required_files.index(name)
        return EXTRACT_DEADLINE_TURN + FILE_DEADLINE_STEP * (idx + 1)

    def next_file(self) -> str:
        """The one file to produce next: first missing, else
        first placeholder-bad, else nothing."""
        if self.missing_files:
            return self.missing_files[0]
        return self.bad_files[0] if self.bad_files else ""

    def update_deliverable(self, status: str, detail: str) -> None:
        self.deliverable_status = status
        self.deliverable_detail = detail
        if status in ("ok", "ok_basic", "uncheckable"):
            self.missing_files = []
            self.bad_files = []
        elif status == "placeholder":
            self.missing_files = []
            # Only the defect list before the harness suffix:
            # "harness zipped loose: x" names a file that is
            # now valid, not a bad one.
            defects = detail.split("; harness", 1)[0]
            self.bad_files = [
                name for name in self.required_files if name in defects
            ]
        elif "missing:" in detail:
            named = detail.split("missing:", 1)[1].split(";")[0]
            self.missing_files = [
                name.strip()
                for name in named.split(",")
                if name.strip() in self.required_files
            ]
            self.bad_files = []
        elif self.required_files:
            # missing/empty/hollow/invalid with no names parsed:
            # assume nothing required is safely in the zip yet.
            self.missing_files = [
                name
                for name in self.required_files
                if name not in self.produced_files
            ] or list(self.required_files)
            self.bad_files = []

    def seen(self, key: tuple) -> list[Any] | None:
        return self.actions.get(key)

    def record(
        self, key: tuple, label: str, turn: int, content: str, call: dict
    ) -> None:
        snippet = " ".join(str(content).split())[:240]
        entry = self.actions.get(key)
        if entry is None:
            self.actions[key] = [label, 1, turn, snippet]
        else:
            entry[1] += 1
            entry[2] = turn
            entry[3] = snippet
        if call.get("name") == "write_file":
            self.generation += 1
            path = str(_call_args(call).get("path", ""))
            if path and path not in self.files_written:
                self.files_written.append(path)
            base = os.path.basename(path)
            if base in self.required_files and (
                base not in self.produced_files
            ):
                self.produced_files.append(base)
            if any(w in base.lower() for w in ("note", "extract", "values")):
                self.extracted = True
        elif call.get("name") == "bash":
            command = str(_call_args(call).get("command", ""))
            low = command.lower()
            if ("note" in low or "extract" in low) and (
                ">" in command or "tee" in low
            ):
                self.extracted = True
            # A generator that exited 0 naming a required file
            # under the output folder produced it loose (run
            # #18: constraint_register landed 4x this way and
            # was never zipped). Relative-path mentions do not
            # count -- run #16's script wrote to the wrong
            # folder and "succeeded".
            out_dir = os.path.dirname(self.deliverable_path)
            if "exit code 0" in str(content) and out_dir in command:
                for name in self.required_files:
                    if name in command and (
                        name not in self.produced_files
                    ):
                        self.produced_files.append(name)

    def render(self, turns: int) -> str:
        # Capped hard (run #15: state + reminder + checkpoint order
        # pushed the prompt estimate to ~4632 against a 4200
        # budget, and the trimmer cannot cut fixed costs, so
        # history room vanished and charged size grew ~10%; run
        # #17 charged 190k, so caps tightened again: last 8
        # actions, shorter labels, path named once -- the saved
        # tokens fund the extraction line below).
        out_dir = os.path.dirname(self.deliverable_path) or "."
        done = "; ".join(
            _shorten(label, 60) + (f" x{count}" if count > 1 else "")
            for label, count, _turn, _snip in list(self.actions.values())[-8:]
        ) or "nothing yet"
        files = ", ".join(
            _shorten(p, 50) for p in self.files_written[-6:]
        ) or "none"
        nxt_file = self.next_file()
        deadline = self.deadline_for(nxt_file) if nxt_file else None
        due = (
            f" by turn {deadline}"
            + (" (OVERDUE)" if deadline is not None and turns >= deadline else "")
            if deadline is not None
            else ""
        )
        left = len(self.missing_files) + len(self.bad_files)
        if self.deliverable_status in ("ok", "ok_basic"):
            nxt = (
                "Next: improve the files in place, re-zip + verify "
                "after every change."
            )
        elif (
            not self.extracted
            and self.stage == "explore"
            and turns < EXTRACT_DEADLINE_TURN
        ):
            nxt = (
                f"Next: EXTRACT now, hard deadline turn "
                f"{EXTRACT_DEADLINE_TURN} ({EXTRACT_DEADLINE_TURN - turns} "
                "turns left) -- mine governing documents and "
                "templates into a notes file (key values + source "
                "document/clause) in ONE batched inspection, no "
                "ls loops; then write "
                + (
                    f"{nxt_file}{due} into {out_dir}/."
                    if nxt_file
                    else f"deliverables into {out_dir}/."
                )
            )
        elif nxt_file:
            notes = (
                ""
                if self.extracted
                else " Notes unfinished -- write from best values "
                "you have, fill gaps later; no more exploring."
            )
            nxt = (
                f"Next: WRITE {nxt_file}{due} into {out_dir}/ "
                f"({left} file(s) left; all valid first, improve "
                "after). Small chunks / short script, real "
                "extracted values only. Do NOT regenerate or "
                "re-zip files already produced -- the harness "
                f"zips loose required files itself.{notes}"
            )
        else:
            nxt = (
                f"Next: write deliverable files into {out_dir}/ in "
                "small write_file chunks (append=true), one file "
                "per turn, absolute paths only, real extracted "
                "values only, then zip + `unzip -l` verify."
            )
        detail = (
            f" ({_shorten(self.deliverable_detail, 100)})"
            if self.deliverable_detail
            and self.deliverable_status not in ("ok", "ok_basic")
            else ""
        )
        return (
            "[harness progress state -- authoritative; older context "
            "is trimmed, this block is not]\n"
            f"Turns done: {turns}. Stage: {self.stage}. Deliverable "
            f"{self.deliverable_path}: {self.deliverable_status}{detail} "
            "(only this zip is graded).\n"
            f"Already done -- do NOT repeat: {done}.\n"
            f"Files written: {files}. Extracted values: "
            f"{'notes written' if self.extracted else 'NOT yet'}.\n"
            f"{nxt}"
        )


def _repeat_verdict(
    call: dict[str, Any], entry: list[Any] | None, stage: str
) -> str | None:
    """None = run silently, "warn" = run + call it out, "block" = refuse.

    Thresholds (run #14 repeats): read_file and mkdir are blocked
    from the 2nd occurrence -- the spec is already in the prompt and
    the folder already exists, so a repeat can only waste an attempt.
    Other inspections warn at the 2nd and block from the 3rd (the 2nd
    once wrap-up starts: exploration time is over). Actions always
    run -- re-running a generator may be progress -- but are called
    out from the 2nd. Verifying the zip itself is never blocked.
    """
    if entry is None:
        return None
    occurrence = entry[1] + 1
    name = call.get("name", "")
    command = (
        str(_call_args(call).get("command", "")) if name == "bash" else ""
    )
    if "submission.zip" in command or "unzip" in command or "zipfile" in command:
        return "warn" if occurrence >= 2 else None
    if name == "read_file" or _MKDIR_BASH.match(command):
        return "block"
    if _is_inspection(call):
        if occurrence >= 3 or (stage in ("wrapup", "hard") and occurrence >= 2):
            return "block"
        return "warn"
    return "warn" if occurrence >= 2 else None


def _repeat_warning(entry: list[Any], deliverable_path: str) -> str:
    return (
        f"\n[harness: REPEAT x{entry[1] + 1} -- you already ran this "
        f"exact call at turn {entry[2]}; result then: {entry[3]}. "
        "Do not repeat done steps (see the progress state); move on "
        f"to writing the deliverable at {deliverable_path}.]"
    )


def _repeat_blocked(
    entry: list[Any], deliverable_path: str, stage: str
) -> str:
    out_dir = os.path.dirname(deliverable_path) or "."
    return (
        f"[harness: BLOCKED repeat x{entry[1] + 1} -- not executed. "
        f"You already ran this at turn {entry[2]} and got: {entry[3]}. "
        "Repeating exploration burns your scarce daily attempts and "
        f"stage is {stage}. Your next call must produce deliverable "
        f"content: write files into {out_dir}/ and zip them into "
        f"{deliverable_path}, or inspect something genuinely new.]"
    )


def _regen_blocked_target(
    call: dict[str, Any], progress: ProgressState
) -> str:
    """Required file this bash call would regenerate needlessly.

    Run #18: constraint_register was regenerated 4x (each exit
    0, landing loose) while calculations.pdf/design_basis.md
    were never attempted, because "missing from the zip" was
    read as "regenerate". A bash generator naming a required
    file that is already produced loose or already in the zip
    (not missing, not placeholder-bad) while other required
    files are still missing is blocked; the observation names
    the next file instead. write_file is exempt (append chunks
    legitimately revisit one file), as are zip/inspection
    commands. Placeholder-bad files may regenerate -- fixing
    them is the work.
    """
    if call.get("name") != "bash" or not progress.missing_files:
        return ""
    command = str(_call_args(call).get("command", ""))
    if _is_inspection(call) or "zip" in command.split()[:2]:
        return ""
    if "unzip" in command or "submission.zip" in command:
        return ""
    for name in progress.required_files:
        if name not in command:
            continue
        if name in progress.bad_files:
            continue
        produced = name in progress.produced_files
        in_zip = (
            name not in progress.missing_files
            and progress.deliverable_status
            in ("incomplete", "placeholder", "ok", "ok_basic")
        )
        others_missing = [
            m for m in progress.missing_files if m != name
        ]
        if (produced or in_zip) and others_missing:
            return name
    return ""


def _deliverable_reminder(
    path: str,
    status: str,
    turns: int,
    stage: str,
    repeats: int,
    detail: str = "",
    next_file: str = "",
    deadline: int | None = None,
) -> str:
    """Repeated checkpoint/wrap-up order while the zip is not real.

    Run #14 got this order once at checkpoint and once at wrap-up;
    both were trimmed/forgotten and exploration continued. Now it
    rides every request from the checkpoint on (one message updated
    in place, escalating count) until the deliverable exists. Run
    #15 then showed the wording matters as much as the repetition:
    "write every file now" made the model attempt the whole
    deliverable per reply, truncated by the output cap before the
    tool call landed, 13 reminders in a row. So the order is now
    one small step: this turn, one chunk of one file. Run #16
    added the content gate: hollow/incomplete also rides here,
    with the missing files named -- an empty-folder zip is not
    "exists", it is this reminder until real files are inside.
    """
    out_dir = os.path.dirname(path) or "."
    state = f"{status} ({detail})" if detail else status
    target = next_file or "the first deliverable file"
    due = f" (due by turn {deadline})" if deadline is not None else ""
    return (
        f"{stage.upper()} REMINDER #{repeats} ({turns} turns used): "
        f"{path} is still {state} -- only this zip is graded. "
        "Real extracted values only; fake formats bounce. "
        "Small steps, no exploration: "
        f"THIS turn produce {target}{due} into {out_dir}/ -- "
        "one write_file call with its first ~800 characters, or "
        "a short generator script (under ~800 characters; long "
        "heredocs die as bad JSON, run #18). Best values you "
        "have; approximate beats missing; absolute paths only. "
        "Continue with write_file append=true chunks, one file per "
        "turn -- never all files in one reply, it gets truncated "
        "before the tool call lands. Do NOT regenerate or "
        "re-zip files already produced: the harness zips loose "
        "required files into the deliverable itself. All files "
        "valid first, improve after."
    )


# Kept short on purpose: this text rides in every request, and Groq
# charges close to the requested size against the daily cap (run
# #13), so every 350 chars here cost ~100 tokens x ~34 turns. The
# discipline that matters, once each: plan + batch inspections, do
# not re-read task.md, short tool arguments, checkpoint early, only
# files on disk are graded.
SYSTEM = (
    "You are an expert engineer working on a task in a Linux container with "
    "no internet access. Your tools act inside that container and bash starts "
    "in {workdir}. The instruction above already contains the full task "
    "specification -- do not re-read task.md; grep/sed a section if "
    "you must. Plan first, then batch independent inspections into "
    "ONE bash command printing compact summaries. A "
    "harness progress-state block after the instruction lists what you "
    "have already done -- trust it over your memory, never repeat a "
    "done step (repeat inspections are blocked, not executed), and if "
    "context was trimmed re-pull only the specific lines you need. "
    "read_file only returns text: for spreadsheets, drawings, PDFs and other "
    "binary files use bash with Python instead (openpyxl for .xlsx, ezdxf "
    "for .dxf) and print a compact summary -- tool output is clipped and "
    "context is scarce. "
    "Keep tool arguments short (~800 characters): long arguments "
    "and long heredoc scripts risk invalid-JSON rejection and "
    "mid-argument truncation (run #18 lost 7 attempts that way) "
    "-- write generator scripts with write_file in chunks, then "
    "run them with a short bash command. "
    "Build large files in pieces: "
    "write_file with at most ~800 characters, then write_file "
    "append=true for each next chunk (or a short script that "
    "generates the content). Always use absolute paths in tool calls "
    "and scripts: bash starts in the workdir above, so a relative "
    "path like output/... writes to the wrong folder and the "
    "deliverable zip stays empty (run #16 scored 0 exactly this way). "
    "Extraction first, writing second, both timeboxed: turns "
    "1-6 only to mine the governing documents and templates/ "
    "and write a notes file (absolute path, e.g. "
    "{workdir}/notes.md) listing every key value, clause and "
    "template structure with its source document/clause -- "
    "one batched inspection, no ls loops. From turn 6 you "
    "write deliverables whether or not notes are finished, "
    "following the progress-state schedule: each required "
    "file has a turn deadline and the next file is named; "
    "all files valid first, improve after. Never regenerate "
    "or re-zip a file already produced -- the harness zips "
    "loose required files into the deliverable itself (run "
    "#18 regenerated one file 4x while two were never "
    "attempted). Every number must trace to your notes -- "
    "invented values, a CSV renamed .xlsx, an empty DXF and "
    "a placeholder PDF all score 0, and the harness "
    "format-checks every required file (real xlsx structure, "
    "DXF entities, extractable PDF text) and bounces fakes. "
    "Do all arithmetic by running code, never in your head. Turns are "
    "scarce and rate-limited: write a first complete version of each "
    "deliverable on schedule exactly where and in "
    "the format the task asks for, verify it, then improve in "
    "place, so a complete gradable deliverable is always on disk. "
    "Your reply text is never executed and never graded -- only files on "
    "disk are graded. Never paste code into your reply: run it with the "
    "bash tool instead. Your first reply must call a tool. Every reply: "
    "tool call first, prose last and at most a sentence or two -- long "
    "reasoning or explanation before the call hits the reply cap and "
    "the call never lands, wasting the turn (run #15 scored 0 exactly "
    "this way). One small step per turn beats one giant reply. "
    "A reply with no tool call ends the run, and the harness checks "
    "the zip's contents first: only reply without a tool call after "
    "`unzip -l` on the deliverable lists every required file with "
    "non-zero size -- paste that listing in your summary, with each "
    "deliverable, where it is, and the key results. An empty or "
    "incomplete zip sends you back to work."
)


def _tool(
    name: str,
    description: str,
    optional: dict[str, str] | None = None,
    **params: str,
) -> dict[str, Any]:
    properties = {k: {"type": v} for k, v in params.items()}
    if optional:
        properties.update({k: {"type": v} for k, v in optional.items()})
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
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
        "Read a text file (clipped to 2400 chars). Binary files such as "
        ".xlsx/.dxf/.pdf are refused: inspect those with bash + Python.",
        path="string",
    ),
    _tool(
        "write_file",
        "Create or overwrite a file; parent folders are created. Keep "
        "content short (at most ~800 chars); continue a file with "
        "append=true chunks instead of one long content.",
        optional={"append": "boolean"},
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

        # max_retries=0: solve() is the single retry owner (run #13:
        # client retries stacked on proxy retries stacked on harness
        # backoff, and one turn blocked for tens of minutes while the
        # budget clocks never got checked). Every retry decision --
        # and every request it spends against the 100/day cap -- must
        # be made in one place, with the session deadline in view.
        self._client = AsyncOpenAI(max_retries=0, timeout=1800)
        self._model = MODEL
        # Explicit reasoning level, staged for gpt-oss (run #15:
        # flat "high" ate the 1536 cap; #16 "low" rushed; #17
        # flat "medium" placeholder content). See
        # _reasoning_effort; solve() calls set_stage() as budget
        # stages advance. Never omitted for gpt-oss: the
        # evaluation gateway defaults an omitted level to "high".
        self._effort = _reasoning_effort("explore")

    def set_stage(self, stage: str) -> None:
        self._effort = _reasoning_effort(stage)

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
        kwargs: dict[str, Any] = {}
        if self._effort:
            kwargs["reasoning_effort"] = self._effort
        stream = await asyncio.wait_for(
            self._client.chat.completions.create(
                model=self._model,
                messages=self._mark_cache(messages),
                tools=tools,
                tool_choice=tool_choice,
                temperature=MODEL_TEMPERATURE if temperature is None else temperature,
                max_completion_tokens=max_tokens or MAX_OUTPUT_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
                **kwargs,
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
            path = str(args["path"])
            content = str(args["content"])
            if args.get("append"):
                # Chunked writing (run #15): one giant content
                # argument is truncated by the output cap before the
                # call lands, so files grow by append chunks. The
                # bridge has no append primitive; read + concat +
                # write here costs no model turn. Existence is
                # checked first so a failed read can never silently
                # overwrite the file with just the new chunk, and
                # binary targets are refused (decode/re-encode
                # would corrupt them).
                safe = path.replace("'", "'\\''")
                probe = await session.exec(
                    f"test -f '{safe}' && echo EXISTS || echo MISSING"
                )
                if str(probe.get("output", "")).strip().endswith("EXISTS"):
                    existing = await session.read_file(path)
                    if _looks_binary(existing):
                        return (
                            f"error: {path} is binary; append only "
                            "works on text files -- generate binary "
                            "files with a script instead"
                        )
                    content = existing.decode("utf-8", "replace") + content
                size = await session.write_file(path, content)
                return f"appended; {path} is now {size} bytes"
            size = await session.write_file(path, content)
            return f"wrote {size} bytes to {path}"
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
    "\n[... trimmed to save context; the file is still on disk and "
    "the progress state lists what is done -- do not repeat done "
    "steps, re-pull only specific lines with bash (sed/head/grep)]"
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


# Required deliverable files, parsed from the instruction (run #16:
# the zip existed and opened, so the old check passed it -- inside
# were only `output/` and `output/.keep`). The instruction family
# lists them as bold numbered items ("**1. `lateral_schedule.xlsx`**"
# ... "**5. `design_basis.md`**"); that pattern is precise. The
# fallback -- backtick filenames with deliverable extensions -- is
# deliberately conservative (no paths, no template/example/input
# names, not task.md or the zip itself) because a false required
# file costs reminder/bounce turns, though the caps bound that.
# No parse at all is fine: the check then only demands real
# non-empty content.
_NUMBERED_FILE_RE = re.compile(r"\*\*\d+\.\s*`([^`]+)`\*\*")
_BACKTICK_FILE_RE = re.compile(r"`([\w.\-]+\.[\w]{1,5})`")
_DELIVERABLE_EXTS = frozenset(
    ".xlsx .xls .docx .pptx .pdf .dxf .dwg .csv .tsv .md .txt "
    ".json .png .jpg .jpeg .svg .html .xml .yaml .yml".split()
)
_NOT_REQUIRED = ("template", "example", "sample", "input", "task.md")


def _required_files(instruction: str) -> list[str]:
    """Filenames the instruction says the zip must contain."""
    text = instruction or ""
    found: list[str] = []
    for name in _NUMBERED_FILE_RE.findall(text):
        base = os.path.basename(name.strip())
        if base and "." in base and base not in found:
            found.append(base)
    if not found:
        for name in _BACKTICK_FILE_RE.findall(text):
            base = os.path.basename(name)
            low = base.lower()
            if (
                os.path.splitext(low)[1] in _DELIVERABLE_EXTS
                and low != "submission.zip"
                and not any(word in low for word in _NOT_REQUIRED)
                and base not in found
            ):
                found.append(base)
    return found[:12]


# Runs inside the task container (python3 -c). Prints one line:
# STATUS or "STATUS detail". A real entry is a non-directory file
# with size > 0 that is not a .keep placeholder -- run #16's zip
# held exactly `output/` + `output/.keep` and passed the old
# namelist-non-empty check. Required files match by basename,
# case-insensitive, and must themselves be real (a 0-byte
# lateral_schedule.xlsx counts as missing). Format/substance
# gate (run #17: all five files present, still 0 -- empty-section
# DXF with zero entities, constraint_register.xlsx a renamed CSV
# with invented values, one placeholder PDF page, generic md):
# each required file (or every real file when no required list
# parsed) is checked by extension with stdlib only, thresholds
# deliberately conservative -- they catch obvious placeholders,
# not judge quality: .xlsx/.xlsm must be a real zip holding
# xl/workbook.xml plus worksheets with >= 8 cells total (a
# renamed CSV has no PK structure); .docx word/document.xml
# with >= 300 chars of text; .pptx >= 1 slide; .dxf >= 3
# ENTITIES-section entities (binary DXF passes on its header --
# unscannable here, do not false-kill); .pdf %PDF header plus
# >= 300 chars of extractable text (Flate/ASCII85 streams,
# parenthesised Tj/TJ strings; a >= 20 KB pdf passes on size --
# figure-heavy reports extract little text); .md/.txt >= 800
# chars; .csv/.tsv >= 4 non-empty lines; .json must parse
# non-empty; .svg/.html/.xml >= 500 chars; images magic bytes.
# Failures report PLACEHOLDER with each file + reason named.
# Packaging invariant (runs #18 + failure-replay suite): after
# this check, the zip holds the best available copy of every
# required file, whatever the model did -- loose files beside
# the zip (searched recursively, case-insensitive) are packaged
# by the harness; format-valid beats placeholder at any age (a
# fix that landed loose replaces the fake entry instead of
# bouncing forever on a stale zip); between equals the newer
# copy wins (stale zip, improved loose file), a placeholder
# loose file never clobbers a valid entry, duplicate entries
# collapse to the best one, extras are preserved, .keep/0-byte
# entries drop on rewrite, and a corrupt/empty/missing zip is
# rebuilt from loose files. With no required list parsed, loose
# deliverable-shaped files are packaged rather than grading an
# absent zip 0. Detail says "harness zipped loose: ..." /
# "harness updated from loose: ...". Missing/empty zip with no
# loose files reports MISSING/EMPTY with the missing list.
# Any other crash exits nonzero and the shell reports INVALID.
_ZIP_CHECK_SCRIPT = (
    'import base64,io,json,os,re,sys,time,zipfile,zlib\n'
    'path=sys.argv[1]\n'
    "req=[r for r in sys.argv[2].split(',') if r]\n"
    'outdir=os.path.dirname(os.path.abspath(path))\n'
    'def base(n):\n'
    '    return n.replace(chr(92),chr(47)).rsplit(chr(47),1)[-1]\n'
    "EXTS={'.xlsx','.xls','.docx','.pptx','.pdf','.dxf','.dwg','.csv','.tsv','.md','.txt','.json','.png','.jpg','.jpeg','.svg','.html','.xml','.yaml','.yml'}\n"
    "ENT={'LINE','LWPOLYLINE','POLYLINE','TEXT','MTEXT','CIRCLE','ARC','INSERT','HATCH','DIMENSION','POINT','SPLINE','ELLIPSE','SOLID','3DFACE','LEADER','MLINE'}\n"
    'def pdftext(d):\n'
    '    total=0\n'
    "    for m in re.finditer(rb'stream\\r?\\n(.*?)endstream',d,re.S):\n"
    '        raw=m.group(1).strip()\n'
    '        dec=None\n'
    '        try:\n'
    '            dec=zlib.decompress(raw)\n'
    '        except Exception:\n'
    '            pass\n'
    '        if dec is None:\n'
    '            try:\n'
    '                dec=zlib.decompress(base64.a85decode(raw,adobe=True))\n'
    '            except Exception:\n'
    '                dec=raw\n'
    "        for t in re.findall(rb'\\(([^)]*)\\)',dec):\n"
    '            total+=len(t)\n'
    '    return total\n'
    'def check(name,d):\n'
    '    ext=os.path.splitext(name.lower())[1]\n'
    "    if ext in ('.xlsx','.xlsm'):\n"
    "        if d[:2]!=b'PK': return 'not a real xlsx (no zip structure)'\n"
    '        try: zz=zipfile.ZipFile(io.BytesIO(d))\n'
    "        except Exception: return 'xlsx zip unreadable'\n"
    '        names=zz.namelist()\n'
    "        sheets=[n for n in names if n.startswith('xl/worksheets/') and n.endswith('.xml')]\n"
    "        if 'xl/workbook.xml' not in names or not sheets:\n"
    "            return 'xlsx missing workbook/worksheets'\n"
    "        cells=sum(zz.read(n).count(b'<c ')+zz.read(n).count(b'<c>') for n in sheets)\n"
    "        if cells<8: return 'xlsx only '+str(cells)+' cells (<8)'\n"
    "    elif ext=='.docx':\n"
    "        if d[:2]!=b'PK': return 'not a real docx (no zip structure)'\n"
    '        try: zz=zipfile.ZipFile(io.BytesIO(d))\n'
    "        except Exception: return 'docx zip unreadable'\n"
    "        if 'word/document.xml' not in zz.namelist():\n"
    "            return 'docx missing document.xml'\n"
    "        txt=re.sub(rb'<[^>]+>',b'',zz.read('word/document.xml'))\n"
    "        if len(txt)<300: return 'docx text '+str(len(txt))+' chars (<300)'\n"
    "    elif ext=='.pptx':\n"
    "        if d[:2]!=b'PK': return 'not a real pptx (no zip structure)'\n"
    '        try: zz=zipfile.ZipFile(io.BytesIO(d))\n'
    "        except Exception: return 'pptx zip unreadable'\n"
    "        if not [n for n in zz.namelist() if n.startswith('ppt/slides/slide')]:\n"
    "            return 'pptx has no slides'\n"
    "    elif ext=='.dxf':\n"
    "        if d[:18]==b'AutoCAD Binary DXF': return None\n"
    "        lines=[ln.strip() for ln in d.decode('utf-8','ignore').splitlines()]\n"
    '        n=0;inside=False\n'
    '        for ln in lines:\n'
    "            if ln=='ENTITIES': inside=True\n"
    "            elif inside and ln=='ENDSEC': break\n"
    '            elif inside and ln in ENT: n+=1\n'
    "        if n<3: return 'dxf only '+str(n)+' entities (<3)'\n"
    "    elif ext=='.pdf':\n"
    "        if d[:4]!=b'%PDF': return 'not a real pdf (no %PDF header)'\n"
    '        t=pdftext(d)\n'
    '        if t<300 and len(d)<20000:\n'
    "            return 'pdf only ~'+str(t)+' chars text (<300)'\n"
    "    elif ext in ('.md','.txt'):\n"
    "        if len(d)<800: return 'only '+str(len(d))+' bytes (<800)'\n"
    "    elif ext in ('.csv','.tsv'):\n"
    "        rows=[ln for ln in d.decode('utf-8','ignore').splitlines() if ln.strip()]\n"
    "        if len(rows)<4: return 'only '+str(len(rows))+' rows (<4)'\n"
    "    elif ext=='.json':\n"
    "        try: v=json.loads(d.decode('utf-8','ignore'))\n"
    "        except Exception: return 'json does not parse'\n"
    "        if not v: return 'json is empty'\n"
    "    elif ext in ('.svg','.html','.xml'):\n"
    "        if len(d)<500: return 'only '+str(len(d))+' bytes (<500)'\n"
    "    elif ext=='.png':\n"
    "        if d[:8]!=bytes([137,80,78,71,13,10,26,10]): return 'not a real png'\n"
    "    elif ext in ('.jpg','.jpeg'):\n"
    "        if d[:3]!=bytes([255,216,255]): return 'not a real jpeg'\n"
    '    return None\n'
    '# Loose candidates beside the zip (run #18): required files the\n'
    '# model produced but never (re)zipped. Searched recursively to\n'
    '# depth 3, case-insensitive basename -- output/output/x from a\n'
    '# folder zip and X.XLSX from a careless generator are the same\n'
    '# deliverable. Best candidate per basename: format-valid first,\n'
    '# then shallowest, then newest.\n'
    'loose={}\n'
    'for root,dirs,files in os.walk(outdir):\n'
    '    rel=os.path.relpath(root,outdir)\n'
    "    depth=0 if rel=='.' else rel.count(os.sep)+1\n"
    '    if depth>=3: dirs[:]=[]\n'
    '    for f in files:\n'
    "        if f in ('.keep','.gitkeep'): continue\n"
    '        p=os.path.join(root,f)\n'
    '        if os.path.abspath(p)==os.path.abspath(path): continue\n'
    "        if p==path+'.tmp': continue\n"
    '        try:\n'
    '            size=os.path.getsize(p)\n'
    '            if size==0 or size>67108864: continue\n'
    '            mtime=os.path.getmtime(p)\n'
    "            with open(p,'rb') as fh: data=fh.read()\n"
    '        except Exception:\n'
    '            continue\n'
    '        key=f.lower()\n'
    '        cand=(check(f,data) is None,-depth,mtime,f,data)\n'
    '        if key not in loose or cand[:3]>loose[key][:3]:\n'
    '            loose[key]=cand\n'
    'reqkeys={r.lower() for r in req}\n'
    'usable=[k for k in loose if k in reqkeys] if req else list(loose)\n'
    '# Existing zip entries. A corrupt/empty/missing zip is rebuilt\n'
    '# from loose files when any exist; with nothing loose it keeps\n'
    '# the old verdicts (MISSING/EMPTY, crash -> shell INVALID).\n'
    'infos=[];entries=[];bad=None;zip_ok=True\n'
    'try:\n'
    '    z=zipfile.ZipFile(path);bad=z.testzip();infos=z.infolist()\n'
    '    for i in infos:\n'
    '        if i.file_size==0: continue\n'
    "        if base(i.filename) in ('.keep','.gitkeep'): continue\n"
    '        # z.read(info), not z.read(name): duplicate names\n'
    '        # read back the LAST entry, hiding the valid one.\n'
    '        try: data=z.read(i)\n'
    '        except Exception: continue\n'
    '        try: mtime=time.mktime(i.date_time+(0,0,-1))\n'
    '        except Exception: mtime=0\n'
    '        entries.append((i.filename,data,mtime))\n'
    '    z.close()\n'
    'except Exception:\n'
    '    zip_ok=False\n'
    '    if not usable:\n'
    '        if not os.path.exists(path):\n'
    "            print('MISSING missing: '+', '.join(req));sys.exit(0)\n"
    '        if os.path.getsize(path)==0:\n'
    "            print('EMPTY missing: '+', '.join(req));sys.exit(0)\n"
    '        raise\n'
    'if not req:\n'
    '    # Instruction parse found no required list: package the\n'
    '    # loose deliverable-shaped files rather than grade an\n'
    '    # absent zip 0 (extras already in the zip are preserved).\n'
    '    req=sorted({loose[k][3] for k in loose\n'
    '                if os.path.splitext(k)[1] in EXTS})\n'
    '    reqkeys={r.lower() for r in req}\n'
    '# Choose, per required file, between the best zip entry and the\n'
    '# best loose candidate. Format-valid beats placeholder at any\n'
    '# age (run #17 fix landed loose, zip kept the fake); between\n'
    '# equals the newer copy wins (stale zip, improved loose\n'
    '# file): loose content that differs from the entry and is\n'
    '# not older than it is the working copy, the zip is the\n'
    '# derived artifact -- mtime alone cannot tell a 1 s-later\n'
    '# improvement from the repack that zipped the old copy.\n'
    '# Identical content never rewrites. A placeholder loose\n'
    '# file never clobbers a valid zip entry.\n'
    'added=[];updated=[];final=[];chosen={};disk={}\n'
    'dup=False\n'
    'for r in req:\n'
    '    key=r.lower()\n'
    '    zcands=[e for e in entries\n'
    '            if base(e[0]).lower()==key]\n'
    '    if len(zcands)>1: dup=True\n'
    '    zbest=None\n'
    '    for name,data,mtime in zcands:\n'
    '        cand=(check(name,data) is None,mtime,len(data),name,data)\n'
    '        if zbest is None or cand[:3]>zbest[:3]: zbest=cand\n'
    '    lbest=loose.get(key)\n'
    '    if lbest is not None and (zbest is None\n'
    '            or (lbest[0] and not zbest[0])\n'
    '            or (lbest[0]==zbest[0] and lbest[4]!=zbest[4]\n'
    '                and lbest[2]>=zbest[1]-2)):\n'
    '        chosen[key]=(r,lbest[4],lbest[2])\n'
    '        (added if zbest is None else updated).append(r)\n'
    '    elif zbest is not None:\n'
    '        chosen[key]=(zbest[3],zbest[4],zbest[1])\n'
    '    if zbest is not None:\n'
    '        disk[key]=(zbest[3],zbest[4],zbest[1])\n'
    'extras={};extra_dup=False\n'
    'for name,data,mtime in entries:\n'
    '    if base(name).lower() in reqkeys: continue\n'
    '    cand=(check(name,data) is None,mtime,len(data),name,data)\n'
    '    if name in extras:\n'
    '        extra_dup=True\n'
    '        if cand[:3]<=extras[name][:3]: continue\n'
    '    extras[name]=cand\n'
    'for name in sorted(extras):\n'
    '    c=extras[name];final.append((c[3],c[4],c[1]))\n'
    'for r in req:\n'
    '    if r.lower() in chosen: final.append(chosen[r.lower()])\n'
    'notes=[]\n'
    "if added: notes.append('harness zipped loose: '+', '.join(added))\n"
    "if updated: notes.append('harness updated from loose: '+', '.join(updated))\n"
    "suffix=('; '+'; '.join(notes)+' (do not regenerate)') if notes else ''\n"
    '# Rewrite when the chosen set differs from what is on disk:\n'
    '# loose added/updated, duplicate entries to collapse, or a\n'
    '# corrupt/empty/missing zip rebuilt from loose. Otherwise the\n'
    '# zip is left byte-identical (nested entries stay nested).\n'
    'if added or updated or dup or extra_dup or not zip_ok:\n'
    '    try:\n'
    "        tmp=path+'.tmp'\n"
    "        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as nz:\n"
    '            for name,data,mtime in final:\n'
    '                dt=time.localtime(max(mtime,315532800))[:6]\n'
    '                info=zipfile.ZipInfo(name,dt)\n'
    '                info.compress_type=zipfile.ZIP_DEFLATED\n'
    '                nz.writestr(info,data)\n'
    '        if os.path.isdir(path):\n'
    '            # Model made a directory where the zip belongs.\n'
    '            try: os.rmdir(path)\n'
    '            except Exception:\n'
    '                os.rename(path,path+\'.model-dir\')\n'
    '        os.replace(tmp,path)\n'
    '        bad=None\n'
    '    except Exception:\n'
    "        suffix+='; harness repack failed'\n"
    '        # Status must describe the disk, not the chosen\n'
    '        # set that failed to land.\n'
    '        chosen=disk\n'
    '        final=[(c[3],c[4],c[1]) for c in extras.values()]\n'
    '        final+=[disk[r.lower()] for r in req\n'
    '                if r.lower() in disk]\n'
    '        try: os.remove(path+\'.tmp\')\n'
    '        except Exception: pass\n'
    'missing=[r for r in req if r.lower() not in chosen]\n'
    'targets=[chosen[r.lower()] for r in req if r.lower() in chosen]\n'
    'if not reqkeys: targets=final\n'
    'badfiles=[]\n'
    'for name,data,mtime in targets:\n'
    '    why=check(base(name),data)\n'
    "    if why: badfiles.append(base(name)+': '+why)\n"
    'if bad is not None:\n'
    "    print('INVALID corrupt entry '+bad)\n"
    'elif not final:\n'
    "    print('HOLLOW missing: '+', '.join(missing)\n"
    "          +' entries: '+(', '.join(i.filename for i in infos[:6]) or 'none'))\n"
    'elif missing:\n'
    "    print('INCOMPLETE missing: '+', '.join(missing)+suffix)\n"
    'elif badfiles:\n'
    "    print('PLACEHOLDER '+'; '.join(badfiles)+suffix)\n"
    'else:\n'
    "    print('OK '+str(len(final))+' files'+suffix)\n"
)


async def _check_deliverable(
    session: ple_bridge.Session,
    path: str,
    required: list[str] | tuple[str, ...] = (),
) -> tuple[str, str]:
    """Check the deliverable on disk: (status, detail).

    Status is one of ok / ok_basic / missing / empty / hollow /
    incomplete / placeholder / invalid / uncheckable. Content, not just
    existence (run #16): hollow = zip opens but holds no real file
    (only directories, .keep placeholders, 0-byte entries);
    incomplete = real files exist but required ones named in the
    instruction are absent or 0-byte -- detail names them, and the
    reminder/bounce wording repeats them to the model. Prefers a
    real zipfile check (python3 is expected in the task container
    -- the agent is told to do its arithmetic in code); falls back
    to the PK magic bytes when python3 is not on PATH (ok_basic:
    contents unverifiable, treated as a pass). Any failure to run
    the check at all is "uncheckable", also a pass -- the guard
    must never brick a good run because the check itself broke.
    """
    safe = path.replace("'", "'\\''")
    req = ",".join(required).replace("'", "'\\''")
    command = (
        f"p='{safe}'\n"
        "if command -v python3 >/dev/null 2>&1; then\n"
        f"  python3 -c \"{_ZIP_CHECK_SCRIPT}\" \"$p\" '{req}' "
        "2>/dev/null || echo INVALID\n"
        "elif [ ! -e \"$p\" ]; then echo MISSING\n"
        "elif [ ! -s \"$p\" ]; then echo EMPTY\n"
        "elif [ \"$(head -c 2 \"$p\")\" = \"PK\" ]; then echo OK_BASIC\n"
        "else echo INVALID\n"
        "fi"
    )
    try:
        result = await session.exec(command)
    except Exception as exc:  # noqa: BLE001 - guard must fail open
        await session.log(f"deliverable check failed to run ({exc}); skipping guard")
        return "uncheckable", ""
    out = str(result.get("output", "")).strip().splitlines()
    line = out[-1].strip() if out else ""
    status, _, detail = line.partition(" ")
    status = status.upper()
    if status in (
        "OK", "OK_BASIC", "MISSING", "EMPTY",
        "HOLLOW", "INCOMPLETE", "PLACEHOLDER", "INVALID",
    ):
        return status.lower(), detail.strip()[:320]
    return "uncheckable", ""


def _deliverable_nudge(path: str, status: str, detail: str = "") -> str:
    """Done-gate bounce: name the exact defect and the rebuild steps."""
    why = {
        "missing": "the file does not exist yet",
        "empty": (
            "the file exists but is 0 bytes -- `touch` and `write_file` "
            "with empty content do not create a deliverable"
        ),
        "invalid": "the file is not a readable zip",
        "hollow": (
            "the zip contains no real files"
            + (f" ({detail})" if detail else "")
            + " -- zipping an empty folder, or files written to a "
            "relative path outside the deliverable folder, grades 0"
        ),
        "incomplete": (
            "required files are missing from the zip"
            + (f" ({detail})" if detail else "")
        ),
        "placeholder": (
            "files in the zip fail format/substance checks"
            + (f" ({detail})" if detail else "")
            + " -- renamed files, empty drawings and placeholder "
            "pages grade 0; rebuild each named file for real "
            "(openpyxl for .xlsx, ezdxf entities for .dxf, a "
            "real text-bearing PDF) from values extracted from "
            "the governing documents"
        ),
    }.get(status, "the file could not be verified")
    return (
        f"Not done: your deliverable at {path} is unusable: {why}. "
        "The harness checks the zip's contents, not your summary. "
        "Do not summarise yet -- build it for real, in small steps: "
        "inspect templates/ and the governing documents first, then "
        "one file per turn, write_file chunks of at most ~800 "
        "characters continued with append=true (a giant reply "
        "truncates before the tool call lands), absolute paths "
        "only; run Python code with the bash tool for binary files, "
        "never `touch` empty files, never paste code in your reply, "
        "no placeholder content -- extract the real values from the "        "governing documents into notes first, every number "        "traced to its source. Then zip the individual files "
        "listed explicitly, NOT the folder containing the zip "
        "itself. Verify with `unzip -l` before your next summary: "
        "every required file must be listed with non-zero size, "
        "and paste that listing in the summary."
    )


async def solve(session: ple_bridge.Session) -> str:
    """Run the tool-calling loop until the model answers without a tool call.

    This loop is the single retry owner: the proxy and the OpenAI
    client retry nothing, so one attempt here is one upstream request
    against Groq's 100/day cap, and every wait and call is bounded by
    the hard deadline (minus a summary reserve) so the budget clocks
    fire even mid-retry -- run #13's layered retries blocked single
    turns for tens of minutes and the hard stop never got checked.
    """
    model = choose_model()
    deliverable_path = _deliverable_path(session)
    # Required files named in the instruction (run #16 content
    # gate): parsed once, matched against the zip's real entries
    # at every checkpoint check and done-claim.
    required_files = _required_files(session.instruction or "")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
        {"role": "user", "content": session.instruction},
    ]
    # Externalised progress state (run #14): right after the
    # instruction, updated in place every turn. User-role, so the
    # trimmer (tool/assistant history only) never touches it.
    progress = ProgressState(deliverable_path, required_files)
    state_message: dict[str, Any] = {
        "role": "user",
        "content": progress.render(0),
    }
    messages.append(state_message)
    reminder_message: dict[str, Any] | None = None
    reminder_repeats = 0
    # The one-shot checkpoint/wrap-up order currently in history.
    # Once the repeating reminder takes over it is removed: both
    # orders in the prompt at once is fixed cost the trimmer cannot
    # cut (run #15 prompt estimate hit ~4632 vs the 4200 budget).
    stage_message: dict[str, Any] | None = None
    # Consecutive replies truncated before any tool call (run #15:
    # 10 of them, each answered with "continue where it stopped").
    consecutive_truncations = 0
    nudges, head = 0, ""
    guard_nudges = 0
    tool_calls_made = 0
    transient_retries = 0
    shrink_retries = 0
    bad_json_retries = 0
    temperature = MODEL_TEMPERATURE
    recovery_message: dict[str, Any] | None = None
    output_cap = MAX_OUTPUT_TOKENS
    total_in = total_out = total_cache = 0
    warned_cap = False
    # Budget clocks (runs #12/#13): turns completed, wall time,
    # requested tokens (prompt estimate + output cap -- Groq charges
    # the daily cap close to the requested size, run #13), and
    # attempts (every model call, retries included: one request each
    # against the 100/day cap). Stages fire once.
    turns = 0
    attempts = 0
    charged_tokens = 0
    started = time.monotonic()
    hard_deadline = started + HARD_ELAPSED_SEC
    stage_fired: set[str] = set()
    hard_stop = False
    last_call_start: float | None = None
    try:
        pace_tpm = float(os.environ.get(PACE_TPM_ENV, DEFAULT_PACE_TPM))
    except ValueError:
        pace_tpm = DEFAULT_PACE_TPM
    if os.environ.get("PLE_STUB") == "1":
        pace_tpm = 0.0  # stub: no network, no per-minute window

    def remaining() -> float:
        """Seconds until the hard deadline, summary reserve held back."""
        return hard_deadline - SUMMARY_RESERVE_SEC - time.monotonic()

    async def graceful_finish(reason: str) -> str:
        """End now with whatever is on disk, summary included.

        Quota walls, budget exhaustion and deadline overruns land
        here instead of raising: a raised harness error risks the
        kit exporting nothing (runs #12/#13 scored 0 with work
        undone or unexported), while a normal return lets the kit
        score and export the checkpoint deliverable.
        """
        status, detail = await _check_deliverable(
            session, deliverable_path, required_files
        )
        await session.log(
            f"graceful stop: {reason}; turns={turns} attempts={attempts} "
            f"charged_tokens={charged_tokens} deliverable={status}"
            + (f" ({detail})" if detail else "")
        )
        summary = (
            f"Run stopped early: {reason}. Deliverable at "
            f"{deliverable_path} is {status}"
            + (f" ({detail})" if detail else "")
            + f" after {turns} turns."
        )
        prior = session.final_message
        if prior and prior != "Nothing delivered yet.":
            summary += f" {prior}"
        session.final_message = summary
        return summary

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
        stage = _budget_stage(turns, elapsed, charged_tokens, attempts)
        progress.stage = stage or "explore"
        if stage is not None and not wrap_up:
            if stage == "hard" and stage not in stage_fired:
                stage_fired.add(stage)
                status, detail = await _check_deliverable(
                    session, deliverable_path, required_files
                )
                progress.update_deliverable(status, detail)
                await session.log(
                    f"budget stage {stage}: turns={turns} attempts={attempts} "
                    f"elapsed={elapsed:.0f}s charged_tokens={charged_tokens} "
                    f"deliverable={status}"
                    + (f" ({detail})" if detail else "")
                )
                hard_stop = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Budget exhausted (turn/time/token/attempt "
                            "limit). Do not call any tool. Reply now "
                            "with your short summary: each deliverable, "
                            "where it is, and the key results."
                        ),
                    }
                )
            elif stage in ("checkpoint", "wrapup"):
                # Checked on disk EVERY turn from the checkpoint on
                # (one exec, no model turn): run #14 heard the order
                # once, it was trimmed, and exploration continued to
                # turn 28. While the zip is missing -- or hollow /
                # incomplete, run #16 -- the order repeats every
                # request, updated in place at the tail, with the
                # missing files named.
                status, detail = await _check_deliverable(
                    session, deliverable_path, required_files
                )
                progress.update_deliverable(status, detail)
                if stage not in stage_fired:
                    stage_fired.add(stage)
                    await session.log(
                        f"budget stage {stage}: turns={turns} "
                        f"attempts={attempts} elapsed={elapsed:.0f}s "
                        f"charged_tokens={charged_tokens} "
                        f"deliverable={status}"
                        + (f" ({detail})" if detail else "")
                    )
                    if stage_message is not None and any(
                        m is stage_message for m in messages
                    ):
                        messages.remove(stage_message)
                    stage_message = {
                        "role": "user",
                        "content": (
                            _checkpoint_message(
                                deliverable_path, status, turns, detail
                            )
                            if stage == "checkpoint"
                            else _wrapup_message(
                                deliverable_path, status, turns, detail
                            )
                        ),
                    }
                    messages.append(stage_message)
                elif status not in ("ok", "ok_basic", "uncheckable"):
                    # The repeating reminder carries the order now;
                    # the one-shot stage message leaves the prompt.
                    if stage_message is not None and any(
                        m is stage_message for m in messages
                    ):
                        messages.remove(stage_message)
                        stage_message = None
                    reminder_repeats += 1
                    nxt = progress.next_file()
                    text = _deliverable_reminder(
                        deliverable_path, status, turns, stage,
                        reminder_repeats, detail,
                        next_file=nxt,
                        deadline=progress.deadline_for(nxt) if nxt else None,
                    )
                    if reminder_message is not None and any(
                        m is reminder_message for m in messages
                    ):
                        messages.remove(reminder_message)
                        reminder_message["content"] = text
                    else:
                        reminder_message = {"role": "user", "content": text}
                    messages.append(reminder_message)
                    await session.log(
                        f"deliverable reminder #{reminder_repeats}: "
                        f"stage={stage} deliverable={status}"
                    )
                elif reminder_message is not None and any(
                    m is reminder_message for m in messages
                ):
                    messages.remove(reminder_message)
                    reminder_message = None
                    await session.log(
                        f"deliverable present ({status}); reminders stop"
                    )
        # Deadline gate: inside the summary reserve, no new tool turn
        # may start -- convert to the hard-stop summary call. This is
        # what run #13 lacked: its clock checks sat between turns
        # while retry waits blocked the turn itself.
        if not hard_stop and not wrap_up and remaining() <= 0:
            hard_stop = True
            await session.log(
                "deadline gate: inside summary reserve "
                f"({SUMMARY_RESERVE_SEC:.0f}s); tools off, summary only"
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Time budget exhausted. Do not call any tool. "
                        "Reply now with your short summary: each "
                        "deliverable, where it is, and the key results."
                    ),
                }
            )
        final_wrap = wrap_up or hard_stop
        # Staged reasoning effort (runs #17/#18): high only
        # while extracting (turns 1-6, notes not yet written),
        # low while writing files to schedule (medium writing
        # burned 6 bad-JSON attempts + 1 truncation in #18;
        # gates/schedule/repackage force form at low), medium
        # once a complete valid zip exists to improve.
        # Stub/scripted models have no set_stage and are skipped.
        if progress.deliverable_status in ("ok", "ok_basic"):
            phase = "improve"
        elif turns < EXTRACT_DEADLINE_TURN and not progress.extracted:
            phase = "explore"
        else:
            phase = "write"
        set_stage = getattr(model, "set_stage", None)
        if set_stage is not None:
            set_stage(phase)
        state_message["content"] = progress.render(turns)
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
        requested = est + output_cap
        await session.log(
            f"request: turn {turns + 1}, attempt {attempts + 1}, prompt est "
            f"~{est} tokens + max output {output_cap} = ~{requested} "
            f"(Groq ceiling 8000), temperature {temperature}"
        )
        # Proactive pacing: space calls by requested size against the
        # per-minute window so the turn arrives as the window drains
        # instead of eating a 429 (and a retry request) every turn.
        # The sleep is deadline-capped like every other wait.
        if last_call_start is not None and pace_tpm > 0:
            interval = _pace_interval_sec(requested, pace_tpm)
            pace_wait = last_call_start + interval - time.monotonic()
            cap = (
                remaining()
                if not final_wrap
                else hard_deadline - time.monotonic() - 60.0
            )
            pace_wait = min(pace_wait, max(0.0, cap))
            if pace_wait > 0.5:
                await session.log(
                    f"pacing: waiting {pace_wait:.0f}s for the "
                    "per-minute window"
                )
                await _sleep(pace_wait)
        # Bound the call itself by the deadline: wait_for covers the
        # whole stream, not just its creation, so a hung generation
        # cannot block the session clock (run #13).
        if final_wrap:
            call_timeout = max(30.0, hard_deadline - time.monotonic())
            if left is not None:
                call_timeout = min(call_timeout, max(30.0, left))
        else:
            call_timeout = max(1.0, remaining())
            if left is not None:
                call_timeout = min(
                    call_timeout, max(1.0, left - WRAP_UP_SEC)
                )
        attempts += 1
        last_call_start = time.monotonic()
        try:
            reply = await asyncio.wait_for(
                model.complete(
                    messages,
                    TOOLS,
                    tool_choice="none" if final_wrap else "auto",
                    timeout=call_timeout,
                    max_tokens=output_cap,
                    temperature=temperature,
                ),
                timeout=call_timeout,
            )
        except asyncio.TimeoutError:
            await session.log(
                f"model call exceeded its {call_timeout:.0f}s deadline bound"
            )
            return await graceful_finish(
                "model call exceeded the session deadline"
            )
        except Exception as exc:  # model endpoint errors only (openai.APIError)
            status = getattr(exc, "status_code", None)
            if _is_budget_exhausted_error(exc):
                # The proxy's 85-attempt backstop fired. Not retryable
                # and not a crash: stop with the checkpoint on disk.
                return await graceful_finish(
                    "request budget exhausted (proxy backstop)"
                )
            if _is_bad_tool_json_error(exc):
                # The model's tool-call arguments were not valid JSON
                # (run #11). NEVER resend verbatim: the identical
                # request produced the identical bad output 6 times
                # and burned ~25k tokens. Log the partial bad
                # arguments, feed the failure back as an observation,
                # bump the temperature a step and re-ask -- a changed
                # prompt at a changed temperature is a new generation.
                # The re-ask is paced at the loop top like any call:
                # the failed generation already charged the window.
                charged_tokens += requested
                await session.log(
                    f"bad tool-call JSON ({str(exc)[:160]}); partial: "
                    f"{_partial_reply_summary(exc)}"
                )
                if bad_json_retries >= MAX_BAD_TOOL_JSON_RETRIES:
                    return await graceful_finish(
                        "bad tool-call JSON recovery retries exhausted "
                        f"({MAX_BAD_TOOL_JSON_RETRIES})"
                    )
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
                    return await graceful_finish(
                        "413 shrink retries exhausted "
                        f"({MAX_SHRINK_RETRIES}); request cannot fit"
                    )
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
                return await graceful_finish(
                    "context full and nothing left to trim"
                )
            if not (
                status is None or status in (408, 409, 429) or status >= 500
            ):
                raise
            # Transient failure (429 / 5xx / dropped connection). This
            # loop is the only retry owner, so the decision is made
            # here, once, with the deadline and attempt budget in
            # view. A long Retry-After is a dead daily quota: run
            # #13's tail waited it out 120 s at a time for hours.
            retry_after = (
                _retry_after_seconds(exc) if status == 429 else None
            )
            if retry_after is not None and retry_after > MAX_QUOTA_WAIT_SEC:
                return await graceful_finish(
                    f"Groq quota wall: Retry-After {retry_after:.0f}s "
                    "means the daily cap is spent, not the minute window"
                )
            if transient_retries >= MAX_TRANSIENT_RETRIES:
                return await graceful_finish(
                    "transient model failures exhausted retries "
                    f"({MAX_TRANSIENT_RETRIES})"
                )
            wait = max(
                float(RETRY_WAITS[transient_retries]), retry_after or 0.0
            )
            wait = min(wait, MAX_QUOTA_WAIT_SEC)
            wait_budget = (
                remaining()
                if not final_wrap
                else hard_deadline - time.monotonic() - 60.0
            )
            if wait > wait_budget:
                return await graceful_finish(
                    f"retry wait {wait:.0f}s exceeds the remaining "
                    "session budget"
                )
            transient_retries += 1
            await session.log(
                f"model call failed ({str(exc)[:200]}); again in "
                f"{wait:.0f} s (retry {transient_retries}/"
                f"{MAX_TRANSIENT_RETRIES})"
            )
            await _sleep(wait)
            continue
        transient_retries = 0
        turns += 1  # one completed model reply = one budget turn
        shrink_retries = 0
        bad_json_retries = 0
        temperature = MODEL_TEMPERATURE
        # recovery_message is NOT reset here: it stays until a
        # tool-call reply proves the correction landed, then it is
        # removed from history (fixed prompt cost, run #15).
        in_tok = reply.usage.get("input", 0)
        out_tok = reply.usage.get("output", 0)
        cache_tok = reply.usage.get("cache", 0)
        # Budget accounting at requested size: run #13 hit the
        # 200k/day cap at ~34 turns x ~6036 requested, so the cap is
        # charged close to prompt+cap, not actual usage. Count the
        # larger of the two so wrap-up fires before the wall.
        charged_tokens += max(
            requested, in_tok - cache_tok + out_tok
        )
        if reply.usage:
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
                f"run total {total_in} in / {total_out} out; "
                f"charged_tokens={charged_tokens} attempts={attempts}"
            )
            if not warned_cap and charged_tokens >= GROQ_DAILY_TOKEN_WARN:
                warned_cap = True
                await session.log(
                    "WARNING: charged tokens approaching the Groq free "
                    "daily cap (200,000 tokens/day per model); wrap-up "
                    "and hard-stop budgets fire before the wall."
                )
        cut = reply.finish_reason == "length"
        if cut and not reply.tool_calls and not final_wrap:
            # Truncated before the tool call (run #15: 10 turns,
            # reasoning at effort "high" ate the 1536 cap, the old
            # "continue where it stopped" nudge invited the same
            # giant reply again, no file was ever written). Discard
            # the partial text -- it never enters history or the
            # final message -- and correct instead of continuing:
            # tool call only, short reasoning, small append chunks.
            # Bounded by the budget clocks, not MAX_NUDGES: each
            # correction is a real chance to recover, and the hard
            # stop still ends the run with the summary.
            consecutive_truncations += 1
            await session.log(
                f"truncated tool-less reply "
                f"#{consecutive_truncations} (finish_reason=length, "
                f"out={out_tok}); discarding partial text, "
                "correcting to small-step tool calls"
            )
            observation = _truncation_observation(
                consecutive_truncations, output_cap
            )
            if recovery_message is not None and any(
                m is recovery_message for m in messages
            ):
                recovery_message["content"] = observation
            else:
                recovery_message = {
                    "role": "user",
                    "content": observation,
                }
                messages.append(recovery_message)
            continue
        consecutive_truncations = 0
        text = head + reply.text
        if text:
            session.final_message = text  # what goes out if time runs out first
        if final_wrap or not reply.tool_calls:
            # A text-only reply ends the run ONLY if the model has already
            # done real work with tools. Run #6 died here: the model wrote
            # a plan in prose (code pasted in markdown, never executed) and
            # the loop accepted it as the final answer after 1 tool call
            # total — no deliverable on disk, score 0.
            if final_wrap:
                # Packaging invariant on every exit: the kit
                # clock (wrap_up) reaches here without any
                # deliverable check having run -- loose complete
                # files beside a missing/stale zip would grade
                # 0 (failure-replay suite). The check repackages
                # loose files as a side effect; its verdict is
                # logged, the summary stands either way.
                status, detail = await _check_deliverable(
                    session, deliverable_path, required_files
                )
                progress.update_deliverable(status, detail)
                await session.log(
                    f"final wrap: deliverable={status}"
                    + (f" ({detail})" if detail else "")
                )
                return session.final_message
            if reply.text and not cut and tool_calls_made > 0:
                # Done gate (runs #7, #16): the model said "done" --
                # #7 with a 0-byte submission.zip, #16 with a zip of
                # an empty folder (output/ + output/.keep) after 7
                # requests. The zip's CONTENTS are checked before
                # the summary is accepted: hollow/incomplete bounces
                # back to work with the defect named, up to
                # MAX_DELIVERABLE_NUDGES times (budget clocks behind
                # that). Checked BEFORE the prose-nudge cap below:
                # exhausted nudges must not wave a hollow zip into
                # grading. An uncheckable result fails open -- the
                # guard must never brick a good run.
                status, detail = await _check_deliverable(
                    session, deliverable_path, required_files
                )
                progress.update_deliverable(status, detail)
                if status in ("ok", "ok_basic", "uncheckable"):
                    return session.final_message
                if guard_nudges >= MAX_DELIVERABLE_NUDGES:
                    await session.log(
                        f"deliverable guard: {deliverable_path} is {status} "
                        + (f"({detail}) " if detail else "")
                        + f"after {MAX_DELIVERABLE_NUDGES} nudges; ending run"
                    )
                    return session.final_message
                guard_nudges += 1
                await session.log(
                    f"done gate bounce #{guard_nudges}: "
                    f"deliverable={status}"
                    + (f" ({detail})" if detail else "")
                )
                head = text
                if reply.raw_message.get("content"):
                    messages.append(reply.raw_message)
                messages.append(
                    {
                        "role": "user",
                        "content": _deliverable_nudge(
                            deliverable_path, status, detail
                        ),
                    }
                )
                continue
            if nudges == MAX_NUDGES:
                # Same packaging invariant as final_wrap: never
                # leave loose deliverables unzipped on an exit.
                status, detail = await _check_deliverable(
                    session, deliverable_path, required_files
                )
                progress.update_deliverable(status, detail)
                await session.log(
                    f"nudge cap: deliverable={status}"
                    + (f" ({detail})" if detail else "")
                )
                return session.final_message
            nudges, head = nudges + 1, text
            if reply.raw_message.get("content"):
                messages.append(reply.raw_message)
            if tool_calls_made == 0:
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
        # A tool call landed: any bad-JSON / truncation correction
        # has served its purpose and leaves the prompt (fixed cost
        # the trimmer cannot cut, run #15).
        if recovery_message is not None and any(
            m is recovery_message for m in messages
        ):
            messages.remove(recovery_message)
        recovery_message = None
        tool_calls_made += len(reply.tool_calls)
        messages.append(reply.raw_message)
        for call in reply.tool_calls:
            await session.log(
                f"{call['name']} {str(call.get('arguments', ''))[:200]}"
            )
            # Anti-repeat (run #14): exact repeats are called out
            # from the 2nd occurrence; repeat inspections are not
            # executed at all -- the observation says the step is
            # done and orders deliverable work instead.
            key = _call_key(call, progress.generation)
            entry = progress.seen(key)
            verdict = _repeat_verdict(call, entry, progress.stage)
            regen = _regen_blocked_target(call, progress)
            if regen:
                # Run #18 loop: regenerating a produced file
                # while others were never attempted. Block and
                # name the next scheduled file.
                nxt = progress.next_file()
                if nxt == regen:
                    nxt = next(
                        (m for m in progress.missing_files if m != regen),
                        nxt,
                    )
                due = progress.deadline_for(nxt)
                content = (
                    f"[harness: BLOCKED regeneration -- not "
                    f"executed. {regen} is already produced; the "
                    "harness zips loose required files itself, "
                    "so re-running its generator wastes an "
                    f"attempt. Produce {nxt} next"
                    + (f" (due by turn {due})" if due else "")
                    + " into "
                    f"{os.path.dirname(deliverable_path)}/ -- "
                    "all files valid first, improve after.]"
                )
                await session.log(
                    f"regen blocked: {regen} already produced; "
                    f"next is {nxt}"
                )
            elif verdict == "block" and entry is not None:
                content = _repeat_blocked(
                    entry, deliverable_path, progress.stage
                )
                entry[1] += 1
                entry[2] = turns
                await session.log(
                    f"repeat blocked: {_call_label(call)} x{entry[1]}"
                )
            else:
                prior = list(entry) if entry is not None else None
                content = await run_tool(session, call)
                progress.record(
                    key, _call_label(call), turns, content, call
                )
                # Script-landing check (runs #16/#18): a
                # generator naming a required file either
                # failed (target NOT produced -- fix it, do
                # not move on assuming it exists) or exited 0
                # without the absolute output path (landed in
                # the wrong folder, run #16). Name it now;
                # a clean landing needs no warning -- the
                # harness repackages loose files itself.
                if call.get("name") == "bash":
                    command = str(
                        _call_args(call).get("command", "")
                    )
                    out_dir = os.path.dirname(deliverable_path)
                    for name in progress.required_files:
                        if name not in command or (
                            "unzip" in command
                            or "submission.zip" in command
                        ):
                            continue
                        if "exit code 0" not in content:
                            content += (
                                f"\n[harness: script failed -- "
                                f"{name} was NOT produced. Fix "
                                "the error in a small chunk and "
                                f"re-run; verify with ls -l "
                                f"{out_dir}/{name}.]"
                            )
                        elif f"{out_dir}/{name}" not in command:
                            content += (
                                f"\n[harness: {name} may not "
                                f"have landed in {out_dir}/ "
                                "(no absolute output path in "
                                "the script). Verify with "
                                f"ls -l {out_dir}/{name}; if "
                                "absent, re-run writing to "
                                "that absolute path.]"
                            )
                        break
                if verdict == "warn" and prior is not None:
                    content += _repeat_warning(prior, deliverable_path)
                    await session.log(
                        f"repeat warned: {_call_label(call)} "
                        f"x{prior[1] + 1}"
                    )
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": content}
            )
        if session.time_left() is not None:
            messages[-1]["content"] += (
                f"\n[{int(session.time_left() // 60)} minutes left]"
            )
