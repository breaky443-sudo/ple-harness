"""Minimal fake evaluator: runs serve.py against the local llama-server model.

Starts serve.py with OPENAI_BASE_URL pointing at the local model server,
sends one task (list files, write /app/hello.txt, summarise), answers
exec/read_file/write_file against a temp workdir, and checks the result.
Usage: python3 fake_eval.py [--model-url http://127.0.0.1:8080/v1]
"""
import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time

import websockets

PORT = 18765
WORKDIR = tempfile.mkdtemp(prefix="ple-fake-task-")
MODEL_URL = sys.argv[sys.argv.index("--model-url") + 1] if "--model-url" in sys.argv else "http://127.0.0.1:8080/v1"


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


async def main() -> int:
    env = {
        **os.environ,
        "PORT": str(PORT),
        "OPENAI_BASE_URL": MODEL_URL,
        "OPENAI_API_KEY": "dummy-local-key",
        "MODEL_NAME": "gpt-oss-120b",
        "MAX_OUTPUT_TOKENS": "32000",
    }
    env.pop("PLE_STUB", None)
    serve = subprocess.Popen(
        [sys.executable, "serve.py"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env={**env, "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    frames: list[str] = []
    final = ""
    try:
        deadline = time.time() + 30
        ws = None
        while time.time() < deadline:
            try:
                ws = await websockets.connect(f"ws://127.0.0.1:{PORT}")
                break
            except OSError:
                await asyncio.sleep(0.5)
        if ws is None:
            print("FAIL: serve.py did not listen in 30s")
            print(serve.stdout.read() if serve.stdout else "")
            return 1
        print("connected in %.1fs" % (30 - (deadline - time.time())))
        async with ws:
            await ws.send(json.dumps({
                "type": "task",
                "session": "local-test-1",
                "instruction": (
                    "List the files in the workdir with bash, then write the file "
                    "/app/hello.txt containing exactly the line HELLO, then reply "
                    "with a short summary of what you did."
                ),
                "workdir": "/app",
                "limits": {"agent_timeout_sec": 1800},
                "mcp_servers": [],
            }))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=1500)
                msg = json.loads(raw)
                frames.append(msg.get("type", "?"))
                t = msg.get("type")
                if t == "done":
                    final = msg.get("final_message", "")
                    break
                if t == "error":
                    print("ERROR from harness:", msg.get("message"))
                    break
                if t in ("log", "usage"):
                    continue
                rid = msg.get("id")
                if t == "exec":
                    cmd = msg.get("command", "")
                    print("exec:", cmd[:120])
                    # The harness works in /app (container path); map it to
                    # the temp workdir on this host.
                    cmd = cmd.replace("/app/", WORKDIR + "/").replace("/app", WORKDIR)
                    r = subprocess.run(["bash", "-c", cmd], cwd=WORKDIR,
                                       capture_output=True, text=True, timeout=120)
                    await ws.send(json.dumps({
                        "type": "result", "id": rid, "ok": r.returncode == 0,
                        "exit_code": r.returncode,
                        "output": r.stdout + r.stderr,
                    }))
                elif t == "read_file":
                    p = msg.get("path", "")
                    fp = os.path.join(WORKDIR, p.lstrip("/").replace("/app/", "", 1)) if p.startswith("/app/") else os.path.join(WORKDIR, p.lstrip("/"))
                    try:
                        data = open(fp, "rb").read()
                        await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "content_b64": b64(data)}))
                    except OSError as exc:
                        await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": str(exc)}))
                elif t == "write_file":
                    p = msg.get("path", "")
                    rel = p[5:] if p.startswith("/app/") else p.lstrip("/")
                    fp = os.path.join(WORKDIR, rel)
                    os.makedirs(os.path.dirname(fp) or WORKDIR, exist_ok=True)
                    data = base64.b64decode(msg.get("content_b64", ""))
                    open(fp, "wb").write(data)
                    print("write_file:", p, len(data), "bytes")
                    await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "size": len(data)}))
                else:
                    await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": f"unknown type {t}"}))
    finally:
        serve.terminate()
        try:
            serve.wait(timeout=10)
        except subprocess.TimeoutExpired:
            serve.kill()
    print("frames seen:", frames)
    print("final_message:", final[:500])
    hello = os.path.join(WORKDIR, "hello.txt")
    ok = os.path.exists(hello) and open(hello, "rb").read() == b"HELLO\n"
    print("hello.txt:", open(hello, "rb").read() if os.path.exists(hello) else "MISSING")
    print("PASS" if ok and "hello" in final.lower() else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
