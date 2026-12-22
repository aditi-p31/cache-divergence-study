"""Developer test for the native Inspect importer, with a synthetic loopback API.

Use a clean, disposable venv with inspect-ai==0.3.298 and openai==3.73.0.
Run python -IB check_inspect.py NEW_DIR --check PATH/TO/inspect_export.py.
Omit --check to capture only. Add --reuse to recheck an existing capture
without starting a server. Keep the generated logs private, especially
tracebacks from deliberately failed requests.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


# Status of each actual HTTP request, including unsuccessful attempts.
CASES = {
    "full": [200] * 3, "matching": [200] * 2, "tools": [200] * 2,
    "noid": [200] * 3, "noraw": [200] * 3, "partial": [200] * 8,
    "failure": [200, 400], "retry": [200, 429, 200, 200],
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def audit(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        require(args[1][0] in ("127.0.0.1", "::1"), "Non-loopback connection")


def answer(case, index, status, model):
    if status != 200:
        kind = "rate_limit_error" if status == 429 else "invalid_request_error"
        return dict(error=dict(message="Synthetic error", type=kind, code=str(status)))
    message = dict(role="assistant", content=f"word {index}")
    finish = "stop"
    if case in ("matching", "tools") and index == 1:
        # Inspect serializes parsed arguments with a space after the colon.
        args = '{"item": "orange"}' if case == "matching" else '{"item":"orange"}'
        call = dict(name="lookup", arguments=args)
        message.update(content=None, tool_calls=[dict(type="function", id="call_1", function=call)])
        finish = "tool_calls"
    return dict(
        id=f"chatcmpl-{index}", model=model, created=1700000000, object="chat.completion",
        choices=[dict(index=0, finish_reason=finish, message=message)],
        usage=dict(prompt_tokens=50 * index, completion_tokens=3, total_tokens=50 * index + 3,
                   prompt_tokens_details=dict(cached_tokens=0 if index == 1 else 16)),
    )


def capture(case, fmt, folder):
    from inspect_ai import Task, eval as run_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ChatMessageUser
    from inspect_ai.solver import generate, solver, use_tools
    from inspect_ai.tool import Tool, tool

    @tool
    def lookup() -> Tool:
        async def execute(item: str) -> str:
            """Read a synthetic item.

            Args:
                item: Sample item key.
            """
            require(item == "orange", "Unexpected tool input")
            return "available"
        return execute

    @solver
    def turns(n):
        async def solve(state, generate):
            for i in range(n):
                if i:
                    state.messages.append(ChatMessageUser(content=f"Reply with word {i + 1}"))
                state = await generate(state)
            return state
        return solve

    folder.mkdir()
    statuses = []

    class Chat(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            require(self.path == "/v1/chat/completions", "Unexpected route")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            require(not body.get("stream"), "Unexpected streaming")
            i = len(statuses) + 1
            code = CASES[case][i - 1]
            statuses.append(code)
            reply = answer(case, i, code, body["model"])
            # Capture the decoded HTTP body with original key order, never headers.
            row = dict(position=i, status_code=code, request=body, response_id=reply.get("id"))
            with (folder / "wire.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(row), file=f)
            raw = json.dumps(reply).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if case != "noid":
                self.send_header("x-request-id", f"req-{i}")
            if code == 429:
                self.send_header("Retry-After", "0.2")
            self.end_headers()
            self.wfile.write(raw)

    solve = ([use_tools(lookup()), generate()] if case in ("tools", "matching")
             else turns(8 if case == "partial" else 3))
    task = Task(name="cachecheck_ledger", dataset=[Sample(input="Reply with word 1", id="example")],
                solver=solve)
    with HTTPServer(("127.0.0.1", 0), Chat) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            log, = run_eval(
                task, model="openai/cc-qwen", model_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                model_args=dict(api_key="unused", streaming=False, responses_api=False),
                display="none", log_dir=str(folder), log_format=fmt, log_realtime=False,
                log_model_api=None if case == "partial" else case != "noraw",
                max_retries=2, max_tokens=64, temperature=0, score=False,
            )
        finally:
            server.shutdown()
            thread.join()
    require(statuses == CASES[case], "Attempt ledger changed")
    require(log.status == ("error" if case == "failure" else "success"), "Unexpected log status")


def check(script, case, fmt, folder):
    native, = folder.glob(f"*.{fmt}")
    ledger = folder / "wire.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    require([r["status_code"] for r in rows] == CASES[case], "Invalid ledger")
    requests = [r["request"] for r in rows]

    def run(out, expected, code, *extra):
        cmd = [sys.executable, "-B", str(script), "import", str(native), "--sample-id", "example",
               "--epoch", "1", "--expected", str(expected), "--target", "2", "--out", str(out), *extra]
        p = subprocess.run(cmd, capture_output=True, timeout=60)
        require(p.returncode == code, f"{case}/{fmt} {extra} expected {code}, got {p.returncode}")
        if code:
            require(not out.exists(), "Rejected trace left a file")
            return
        plan = json.loads(out.read_text(encoding="utf-8"))
        actual = plan["requests"]
        require(actual == requests, "Changed HTTP request values")
        if "--ledger" not in extra:
            # Inspect's SDK stores outer fields in a different order.
            actual = [{k: a[k] for k in b} for a, b in zip(actual, requests)]
        require(json.dumps(actual) == json.dumps(requests), "Changed field order or type")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        n = len(rows)
        good = case in ("full", "matching", "tools", "noid")
        run(path / "plain.json", n, 0 if case in ("full", "matching") else 2)
        history = ["--history", "transformed"] if case == "tools" else []
        run(path / "verified.json", n, 0 if good else 2, *history, "--ledger", str(ledger))
        if case == "tools":
            run(path / "transformed.json", n, 0, *history)
        if case == "retry":
            # Even counting logical calls instead of HTTP attempts must fail.
            run(path / "retry.json", 3, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    script = args.check.resolve(strict=True) if args.check else None
    if args.reuse and not script:
        parser.error("--reuse requires --check")
    if not args.reuse:
        root.mkdir(mode=0o700)
    os.umask(0o077)
    sys.addaudithook(audit)
    with tempfile.TemporaryDirectory(dir=root) as home:
        os.environ.clear()
        os.environ.update(HOME=home, TMPDIR=home, PYTHONNOUSERSITE="1", NO_PROXY="127.0.0.1")
        previous = Path.cwd()
        os.chdir(home)
        try:
            for case in CASES:
                for fmt in ("eval", "json"):
                    folder = root / f"{case}-{fmt}"
                    if not args.reuse:
                        capture(case, fmt, folder)
                    if script:
                        check(script, case, fmt, folder)
                    print(folder.name, "checked" if script else "captured", flush=True)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
