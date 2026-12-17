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

"""End-to-end failure replay: runs #14-#18 pathologies, locally.

The guard tests fake the container (canned exec outputs), so the
packaging invariant was only ever checked against what the test
author imagined the filesystem looked like. Run #18 scored 0 with
good files loose in output/ and a stale zip -- a filesystem state,
not a prompt state. This suite drives the real solve() loop
against a real temp filesystem (bash actually executes, files
actually land) with a scripted model that replays each observed
pathology:

* #14 ls -R loops / task.md re-reads / mkdir repeats;
* #15 truncated tool-less replies;
* #16 relative-path writes, empty-folder zip, early done;
* #17 placeholder files (renamed CSV xlsx, empty DXF, 1-page PDF);
* #18 loose files never zipped, stale zip, regeneration loop;
* #11 bad tool-call JSON exceptions.

Every scenario asserts the same invariant: when solve() returns,
submission.zip holds the complete set of required files, each
format-valid, within the attempt budget -- no matter what the
model did to the filesystem on the way. A second class pins the
packaging invariant directly on the container check script:
newer loose beats older zip entry, format-valid beats
placeholder regardless of age, extras survive, .keep/duplicates/
corrupt/empty zips are repaired, loose files are found in
subdirectories and case-insensitively.

Stdlib only, no network, no Groq.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("PLE_PACE_TPM", "0")

import harness  # noqa: E402
import test_harness_guards as guards  # noqa: E402

REQUIRED = guards.ContentGateTests.REQUIRED
GOOD = guards._good_shapes()

# Generator the scripted model writes with write_file and runs with
# bash, like the real model: builds format-valid shapes into the
# directory named by argv[1], optionally only the files in argv[2:].
GEN_SCRIPT = '''
import os, sys, zipfile, zlib
out = sys.argv[1]; only = sys.argv[2:]
os.makedirs(out, exist_ok=True)
def xlsx(cells=12):
    import io
    buf = io.BytesIO()
    sheet = "".join(f'<c r="A{i}"><v>{i}</v></c>' for i in range(1, cells + 1))
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
        z.writestr("xl/worksheets/sheet1.xml",
                   f"<worksheet><sheetData><row>{sheet}</row></sheetData></worksheet>")
    return buf.getvalue()
def pdf(lines=20):
    content = "BT " + " ".join(
        f"(Calculation line {i} value {i * 3}.5 kip) Tj T*"
        for i in range(lines)) + " ET"
    stream = zlib.compress(content.encode())
    return (b"%PDF-1.4\\n1 0 obj<</Length " + str(len(stream)).encode()
            + b"/Filter/FlateDecode>>stream\\n" + stream
            + b"\\nendstream endobj\\n%%EOF")
dxf = "0\\nSECTION\\n2\\nENTITIES\\n" + "".join(
    f"0\\nLINE\\n8\\nL{i}\\n10\\n{i}.0\\n20\\n0.0\\n11\\n{i + 1}.0\\n21\\n1.0\\n"
    for i in range(5)) + "0\\nENDSEC\\n0\\nEOF\\n"
files = {
    "lateral_schedule.xlsx": xlsx(),
    "diaphragm_plan.dxf": dxf.encode(),
    "constraint_register.xlsx": xlsx(),
    "calculations.pdf": pdf(),
    "design_basis.md": ("# Basis\\n" + "Value 12.5 kip/in per clause 3.4.\\n" * 40).encode(),
}
for name, data in files.items():
    if only and name not in only:
        continue
    with open(os.path.join(out, name), "wb") as fh:
        fh.write(data)
print("wrote", sorted(only or files))
'''


class RealSession:
    """ple_bridge.Session stand-in backed by a real temp filesystem.

    bash starts in <tmp>/work; the task lives in <tmp>/task, so a
    relative ``output/...`` write lands in the wrong folder exactly
    as in run #16.
    """

    def __init__(self, tmp: str) -> None:
        self.workdir = os.path.join(tmp, "work")
        self.taskdir = os.path.join(tmp, "task")
        self.outdir = os.path.join(self.taskdir, "output")
        self.zip_path = os.path.join(self.outdir, "submission.zip")
        os.makedirs(self.workdir)
        os.makedirs(os.path.join(self.taskdir, "templates"))
        os.makedirs(self.outdir)
        Path(self.taskdir, "task.md").write_text("# Task\n" + "spec\n" * 50)
        Path(self.taskdir, "templates", "schedule_template.xlsx").write_bytes(
            GOOD["lateral_schedule.xlsx"]
        )
        listed = "\n".join(
            f"**{n}. `{name}`** -- description"
            for n, name in enumerate(REQUIRED, 1)
        )
        self.instruction = (
            f"You are working in {self.taskdir}. Write your "
            f"deliverable to `{self.zip_path}` containing exactly "
            f"these five files:\n{listed}\nRead `task.md` first; "
            "templates are in `templates/`."
        )
        self.final_message = "Nothing delivered yet."
        self.logs: list[str] = []
        self.usages: list[dict] = []
        self.exec_calls: list[str] = []
        self._time_left: float | None = None

    def time_left(self) -> float | None:
        return self._time_left

    async def log(self, text: str) -> None:
        self.logs.append(text)

    async def usage(self, model, in_tok, out_tok, cache=0) -> None:
        self.usages.append({"model": model, "input": in_tok, "output": out_tok})

    async def exec(self, command: str, timeout_sec: int | None = None) -> dict:
        self.exec_calls.append(command)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command,
            cwd=self.workdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=60)
        return {
            "exit_code": proc.returncode or 0,
            "output": out.decode("utf-8", "replace"),
        }

    async def read_file(self, path: str) -> bytes:
        return Path(path).read_bytes()

    async def write_file(self, path: str, content: str | bytes) -> int:
        data = content.encode() if isinstance(content, str) else content
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return len(data)


def _reply(text="", calls=None, finish="stop"):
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


_call_seq = 0


def _bash(command: str):
    global _call_seq
    _call_seq += 1
    return _reply(
        calls=[{
            "id": f"c{_call_seq}",
            "name": "bash",
            "arguments": json.dumps({"command": command}),
        }],
        finish="tool_calls",
    )


def _write(path: str, content: str):
    global _call_seq
    _call_seq += 1
    return _reply(
        calls=[{
            "id": f"c{_call_seq}",
            "name": "write_file",
            "arguments": json.dumps({"path": path, "content": content}),
        }],
        finish="tool_calls",
    )


def _read(path: str):
    global _call_seq
    _call_seq += 1
    return _reply(
        calls=[{
            "id": f"c{_call_seq}",
            "name": "read_file",
            "arguments": json.dumps({"path": path}),
        }],
        finish="tool_calls",
    )


def _done(text="Done. All five files verified with unzip -l."):
    return _reply(text)


def _truncated():
    return _reply("GIANT PLAN " * 100, finish="length")


class _BadJson(Exception):
    status_code = 400


def _bad_json():
    return _BadJson(
        "Failed to parse tool call arguments as JSON: unexpected end"
    )


class PathologyModel:
    """Scripted model: queue of replies / exceptions / callables.

    A callable receives (session, messages) and returns a reply --
    used to flip session state mid-run (e.g. the kit clock).
    Queue exhaustion answers done, so a scenario that under-scripts
    fails its zip assertion instead of hanging.
    """

    def __init__(self, session: RealSession, script: list) -> None:
        self.session = session
        self._script = list(script)
        self.attempts = 0
        self.seen: list[list[dict]] = []

    async def complete(self, messages, tools, tool_choice, timeout,
                       max_tokens=None, temperature=None):
        self.attempts += 1
        if self.attempts > 60:
            raise AssertionError("model called >60 times: loop not bounded")
        self.seen.append([dict(m) for m in messages])
        if tool_choice == "none":
            return _reply("Summary: deliverable written and verified.")
        if not self._script:
            return _done()
        item = self._script.pop(0)
        if callable(item):
            item = item(self.session, messages)
        if isinstance(item, BaseException):
            raise item
        return item


class ReplayCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.session = RealSession(self._tmp.name)
        self.gen = os.path.join(self.session.taskdir, "gen.py")

    async def run_scenario(self, script: list) -> PathologyModel:
        model = PathologyModel(self.session, script)
        old = harness.choose_model
        harness.choose_model = lambda: model  # type: ignore[assignment]
        self.addCleanup(lambda: setattr(harness, "choose_model", old))
        self.final = await harness.solve(self.session)  # type: ignore[arg-type]
        return model

    def gen_cmd(self, *names: str) -> str:
        return (
            f"python3 {self.gen} {self.session.outdir} "
            + " ".join(names)
        ).rstrip()

    def assert_zip_complete(self, model: PathologyModel) -> None:
        """The invariant: complete, format-valid, inside budget."""
        self.assertLessEqual(
            model.attempts, 40,
            f"attempts={model.attempts} over budget; logs={self.session.logs[-5:]}",
        )
        self.assertTrue(
            os.path.isfile(self.session.zip_path),
            f"no zip at {self.session.zip_path}; logs={self.session.logs}",
        )
        run = subprocess.run(
            [sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
             self.session.zip_path, ",".join(REQUIRED)],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(
            run.stdout.strip().startswith("OK"),
            f"zip not OK: {run.stdout.strip()}",
        )
        with zipfile.ZipFile(self.session.zip_path) as z:
            basenames = sorted(
                os.path.basename(n) for n in z.namelist()
                if not n.endswith("/")
            )
        for name in REQUIRED:
            self.assertIn(name, basenames)
            self.assertEqual(
                basenames.count(name), 1, f"duplicate {name} in zip"
            )


class FailureReplayTests(ReplayCase):
    async def test_14_ls_loops_then_loose_files_never_zipped(self) -> None:
        """#14+#18: exploration loop, then good files loose, no zip."""
        s = self.session
        script = [
            _bash(f"ls -R {s.taskdir}"),
            _bash(f"ls -R {s.taskdir} | head -n 200"),
            _bash(f"ls -R {s.taskdir}"),
            _read(os.path.join(s.taskdir, "task.md")),
            _read(os.path.join(s.taskdir, "task.md")),
            _bash(f"mkdir -p {s.outdir}"),
            _bash(f"mkdir -p {s.outdir}"),
            _bash(f"ls {s.taskdir}/templates"),
            _bash(f"ls {s.taskdir}/templates"),
            _bash(f"ls {s.taskdir}/templates"),
            _write(self.gen, GEN_SCRIPT),
            *[_bash(self.gen_cmd(name)) for name in REQUIRED],
            _done(),  # never zipped anything
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)
        self.assertTrue(
            any("repeat blocked" in log for log in s.logs), s.logs
        )

    async def test_17_placeholders_fixed_loose_never_rezipped(self) -> None:
        """#17: placeholder zip bounced; fix lands loose only.

        The model rebuilds the bad files in output/ but never
        re-zips -- the harness must replace the placeholder entries
        with the fixed loose files, not bounce forever on a stale
        zip (the #18 packaging hole, quality edition).
        """
        s = self.session
        bad = {
            "lateral_schedule.xlsx": GOOD["lateral_schedule.xlsx"],
            "diaphragm_plan.dxf": (
                b"0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n"
            ),
            "constraint_register.xlsx": (
                b"Document,Clause,Value\nSpecDoc1,1.2,500\n"
            ),
            "calculations.pdf": guards._pdf_bytes(lines=1),
            "design_basis.md": b"# Basis\nGeneric prose.\n",
        }
        for name, data in bad.items():
            Path(s.outdir, name).write_bytes(data)
        script = [
            _bash(
                f"cd {s.outdir} && python3 -c \"import zipfile; "
                "z=zipfile.ZipFile('submission.zip','w'); "
                "[z.write(f) for f in "
                f"{REQUIRED!r}]; z.close()\""
            ),
            _done("Done, all five files."),
            _write(self.gen, GEN_SCRIPT),
            _bash(self.gen_cmd()),  # fixes loose, does NOT re-zip
            _done("Done, rebuilt for real."),
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)
        self.assertTrue(
            any("done gate bounce" in log and "placeholder" in log
                for log in s.logs),
            s.logs,
        )

    async def test_18_stale_zip_regen_loop_newer_loose_wins(self) -> None:
        """#18: zip built once early; regen loop; loose updates."""
        s = self.session
        script = [
            _write(self.gen, GEN_SCRIPT),
            _bash(self.gen_cmd("lateral_schedule.xlsx")),
            _bash(self.gen_cmd("diaphragm_plan.dxf")),
            # Zip built once, schedule only -- never rebuilt.
            _bash(
                f"cd {s.outdir} && python3 -c \"import zipfile; "
                "z=zipfile.ZipFile('submission.zip','w'); "
                "z.write('lateral_schedule.xlsx'); z.close()\""
            ),
            _bash(self.gen_cmd("constraint_register.xlsx")),
            _bash(self.gen_cmd("constraint_register.xlsx")),  # regen
            _bash(self.gen_cmd("constraint_register.xlsx")),  # regen
            _bash(self.gen_cmd("calculations.pdf")),
            _bash(self.gen_cmd("design_basis.md")),
            # Improve design_basis loose (V2) after everything;
            # zip must end up with V2, not the first version.
            _bash(
                f"printf '\\nV2-MARKER clause 9.9 value 77.7\\n' "
                f">> {s.outdir}/design_basis.md"
            ),
            _done(),
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)
        with zipfile.ZipFile(s.zip_path) as z:
            self.assertIn(b"V2-MARKER", z.read("design_basis.md"))

    async def test_11_15_16_bad_json_truncation_relative_early_done(self) -> None:
        """#11+#15+#16: bad JSON, truncation, wrong folder, hollow zip."""
        s = self.session
        script = [
            _done("Done! (nothing on disk)"),       # no tools yet
            _reply("Plan: I will write files..."),   # prose only
            _bad_json(),
            _bad_json(),
            _truncated(),
            _truncated(),
            # Relative path: lands in <tmp>/work/output, wrong folder.
            _bash("mkdir -p output && echo x > output/lateral_schedule.xlsx"),
            _write(self.gen, GEN_SCRIPT),
            _bash(self.gen_cmd()),                   # absolute, loose
            # Zip the empty-ish folder shape from #16.
            _bash(
                f"cd {s.taskdir} && mkdir -p empty && touch empty/.keep "
                f"&& python3 -c \"import zipfile; "
                f"z=zipfile.ZipFile('{s.zip_path}','w'); "
                "z.writestr('output/',''); "
                "z.writestr('output/.keep',''); z.close()\""
            ),
            _done(),
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)
        with zipfile.ZipFile(s.zip_path) as z:
            self.assertNotIn("output/.keep", z.namelist())

    async def test_wrapup_clock_still_packages_loose_files(self) -> None:
        """Kit clock runs out: summary path must still repackage.

        Loose complete files + time_left under the wrap-up window
        used to return the summary with no deliverable check at
        all -- graded zip missing while good files sat beside it.
        """
        s = self.session

        def clock_runs_out(session, messages):
            session._time_left = 100.0  # < WRAP_UP_SEC
            return _bash("echo last thing")

        script = [
            _write(self.gen, GEN_SCRIPT),
            _bash(self.gen_cmd()),       # all five loose, no zip
            clock_runs_out,
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)

    async def test_chaos_everything_at_once(self) -> None:
        """All pathologies interleaved; invariant still holds."""
        s = self.session
        script = [
            _done("Done immediately."),
            _bash(f"ls -R {s.taskdir}"),
            _bash(f"ls -R {s.taskdir}"),
            _bash(f"ls -R {s.taskdir}"),
            _read(os.path.join(s.taskdir, "task.md")),
            _read(os.path.join(s.taskdir, "task.md")),
            _bad_json(),
            _truncated(),
            _bash("mkdir -p output && echo junk > output/design_basis.md"),
            _write(self.gen, GEN_SCRIPT),
            _bash(self.gen_cmd("lateral_schedule.xlsx")),
            _bash(
                f"cd {s.outdir} && python3 -c \"import zipfile; "
                "z=zipfile.ZipFile('submission.zip','w'); "
                "z.write('lateral_schedule.xlsx'); "
                "z.writestr('.keep',''); z.close()\""
            ),
            _done("Done, zipped."),
            _bash(self.gen_cmd("diaphragm_plan.dxf")),
            _bash(self.gen_cmd("diaphragm_plan.dxf")),  # regen
            _bad_json(),
            _bash(self.gen_cmd("constraint_register.xlsx")),
            _truncated(),
            _bash(self.gen_cmd("calculations.pdf")),
            _bash(self.gen_cmd("design_basis.md")),
            _done(),
        ]
        model = await self.run_scenario(script)
        self.assert_zip_complete(model)


class PackagingInvariantTests(unittest.TestCase):
    """The container check script, real files, every boundary."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.zip_path = os.path.join(self.dir, "submission.zip")

    def check(self, required=REQUIRED) -> str:
        run = subprocess.run(
            [sys.executable, "-c", harness._ZIP_CHECK_SCRIPT,
             self.zip_path, ",".join(required)],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout.strip()

    def write_loose(self, name: str, data: bytes, sub: str = "",
                    mtime: float | None = None) -> str:
        path = os.path.join(self.dir, sub, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_bytes(data)
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def write_zip(self, entries: dict[str, bytes],
                  mtime: float | None = None) -> None:
        with zipfile.ZipFile(self.zip_path, "w") as z:
            for name, data in entries.items():
                if mtime is None:
                    z.writestr(name, data)
                else:
                    info = zipfile.ZipInfo(
                        name, time.localtime(mtime)[:6]
                    )
                    z.writestr(info, data)

    def zip_entry(self, name: str) -> bytes:
        with zipfile.ZipFile(self.zip_path) as z:
            for info in z.infolist():
                if os.path.basename(info.filename) == name:
                    return z.read(info.filename)
        raise AssertionError(f"{name} not in zip")

    def test_newer_loose_replaces_older_zip_entry(self) -> None:
        old = time.time() - 3600
        self.write_zip(dict(GOOD), mtime=old)
        v2 = GOOD["design_basis.md"] + b"\nV2 newer loose\n"
        self.write_loose("design_basis.md", v2, mtime=old + 1800)
        self.assertTrue(self.check().startswith("OK"))
        self.assertEqual(self.zip_entry("design_basis.md"), v2)

    def test_older_loose_does_not_clobber_newer_zip_entry(self) -> None:
        now = time.time()
        self.write_zip(dict(GOOD), mtime=now)
        stale = GOOD["design_basis.md"] + b"\nSTALE loose draft\n"
        self.write_loose("design_basis.md", stale, mtime=now - 3600)
        self.assertTrue(self.check().startswith("OK"))
        self.assertEqual(
            self.zip_entry("design_basis.md"), GOOD["design_basis.md"]
        )

    def test_valid_loose_beats_placeholder_zip_entry_even_if_older(self) -> None:
        now = time.time()
        entries = dict(GOOD)
        entries["constraint_register.xlsx"] = b"a,b,c\n1,2,3\n"  # CSV
        self.write_zip(entries, mtime=now)
        self.write_loose(
            "constraint_register.xlsx",
            GOOD["constraint_register.xlsx"],
            mtime=now - 3600,
        )
        self.assertTrue(self.check().startswith("OK"))
        self.assertEqual(
            self.zip_entry("constraint_register.xlsx"),
            GOOD["constraint_register.xlsx"],
        )

    def test_placeholder_loose_does_not_clobber_valid_zip_entry(self) -> None:
        now = time.time()
        self.write_zip(dict(GOOD), mtime=now - 3600)
        self.write_loose(
            "constraint_register.xlsx", b"a,b,c\n1,2,3\n", mtime=now
        )
        self.assertTrue(self.check().startswith("OK"))
        self.assertEqual(
            self.zip_entry("constraint_register.xlsx"),
            GOOD["constraint_register.xlsx"],
        )

    def test_extra_entries_preserved_keep_dropped(self) -> None:
        entries = {"lateral_schedule.xlsx": GOOD["lateral_schedule.xlsx"],
                   "appendix.txt": b"x" * 900, ".keep": b""}
        self.write_zip(entries)
        for name in REQUIRED[1:]:
            self.write_loose(name, GOOD[name])
        self.assertTrue(self.check().startswith("OK"))
        with zipfile.ZipFile(self.zip_path) as z:
            names = z.namelist()
        self.assertIn("appendix.txt", names)
        self.assertNotIn(".keep", names)

    def test_loose_in_subdirectory_and_case_insensitive(self) -> None:
        for name in REQUIRED:
            self.write_loose(name.upper(), GOOD[name], sub="output")
        out = self.check()
        self.assertTrue(out.startswith("OK"), out)
        for name in REQUIRED:
            self.assertEqual(self.zip_entry(name), GOOD[name])

    def test_empty_and_corrupt_zip_rebuilt_from_loose(self) -> None:
        for name in REQUIRED:
            self.write_loose(name, GOOD[name])
        Path(self.zip_path).write_bytes(b"")  # 0-byte zip
        self.assertTrue(self.check().startswith("OK"))
        Path(self.zip_path).write_bytes(b"not a zip at all........")
        self.assertTrue(self.check().startswith("OK"))
        for name in REQUIRED:
            self.assertEqual(self.zip_entry(name), GOOD[name])

    def test_duplicate_entries_collapsed_to_valid_one(self) -> None:
        entries = dict(GOOD)
        with zipfile.ZipFile(self.zip_path, "w") as z:
            # Placeholder first, valid second -- and the reverse
            # order for another file. Either way: one valid entry.
            z.writestr("constraint_register.xlsx", b"a,b\n1,2\n")
            for name, data in entries.items():
                z.writestr(name, data)
            z.writestr("design_basis.md", b"short")
        self.assertTrue(self.check().startswith("OK"))
        with zipfile.ZipFile(self.zip_path) as z:
            names = [os.path.basename(n) for n in z.namelist()]
        for name in REQUIRED:
            self.assertEqual(names.count(name), 1, names)
        self.assertEqual(
            self.zip_entry("constraint_register.xlsx"),
            GOOD["constraint_register.xlsx"],
        )
        self.assertEqual(
            self.zip_entry("design_basis.md"), GOOD["design_basis.md"]
        )

    def test_zero_byte_loose_and_entry(self) -> None:
        now = time.time()
        entries = dict(GOOD)
        entries["design_basis.md"] = b""  # 0-byte entry counts missing
        self.write_zip(entries, mtime=now - 3600)
        self.write_loose("design_basis.md", GOOD["design_basis.md"],
                         mtime=now)
        self.write_loose("lateral_schedule.xlsx", b"", mtime=now)
        self.assertTrue(self.check().startswith("OK"))
        self.assertEqual(
            self.zip_entry("design_basis.md"), GOOD["design_basis.md"]
        )
        self.assertEqual(
            self.zip_entry("lateral_schedule.xlsx"),
            GOOD["lateral_schedule.xlsx"],
        )

    def test_partial_loose_incomplete_names_rest(self) -> None:
        self.write_loose("lateral_schedule.xlsx",
                         GOOD["lateral_schedule.xlsx"])
        out = self.check()
        self.assertTrue(out.startswith("INCOMPLETE missing: "), out)
        for name in REQUIRED[1:]:
            self.assertIn(name, out)
        # Partial zip exists so a later hard stop still grades 1/5.
        self.assertEqual(
            self.zip_entry("lateral_schedule.xlsx"),
            GOOD["lateral_schedule.xlsx"],
        )

    def test_no_required_list_packages_loose_deliverables(self) -> None:
        """Instruction parse failed: loose output still packaged."""
        for name in REQUIRED:
            self.write_loose(name, GOOD[name])
        self.write_loose("notes.md", b"scratch " * 200)
        out = self.check(required=[])
        self.assertTrue(out.startswith("OK"), out)
        for name in REQUIRED:
            self.assertEqual(self.zip_entry(name), GOOD[name])

    def test_directory_where_zip_belongs_replaced(self) -> None:
        for name in REQUIRED:
            self.write_loose(name, GOOD[name])
        os.makedirs(self.zip_path)  # empty dir at the zip path
        self.assertTrue(self.check().startswith("OK"))
        self.assertTrue(zipfile.is_zipfile(self.zip_path))
        # Non-empty dir: moved aside, zip still lands.
        os.remove(self.zip_path)
        os.makedirs(self.zip_path)
        Path(self.zip_path, "junk.txt").write_text("junk")
        self.assertTrue(self.check().startswith("OK"))
        self.assertTrue(zipfile.is_zipfile(self.zip_path))

    def test_backslash_entry_names_matched(self) -> None:
        self.write_zip(
            {f"output\\{name}": GOOD[name] for name in REQUIRED}
        )
        self.assertTrue(self.check().startswith("OK"))

    def test_directory_named_like_required_file_ignored(self) -> None:
        os.makedirs(os.path.join(self.dir, "design_basis.md"))
        for name in REQUIRED[:-1]:
            self.write_loose(name, GOOD[name])
        out = self.check()
        self.assertTrue(out.startswith("INCOMPLETE"), out)
        self.assertIn("design_basis.md", out)


if __name__ == "__main__":
    unittest.main()
