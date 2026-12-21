"""Run the replay CLI against fresh synthetic HTTP servers bound only to loopback."""

from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest


HERE = Path(__file__).resolve().parent
PRIVATE = "synthetic-private"
KEY = "synthetic-api-key"


@contextmanager
def serve(replies=(), *, redirect=None, short=False):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        timeout = 4

        def log_message(self, *args):
            pass

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            calls.append((self.command, self.path, self.headers, self.rfile.read(size)))
            if redirect:
                self.send_response(307)
                self.send_header("Location", redirect)
                data = b""
            elif len(calls) <= len(replies):
                self.send_response(200)
                data = json.dumps(replies[len(calls) - 1]).encode()
            else:
                self.send_response(503)
                data = b""
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data) + int(short)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:%d" % server.server_port, calls
        finally:
            server.shutdown()
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("loopback fixture failed to stop")


def replies(plan, run, arm):
    start = 1 if arm == "warm" else plan["target"]
    for step in range(start, len(plan["requests"]) + 1):
        choice = deepcopy(plan["baseline"][step - 1])
        if step == 1:
            # The server assigns its own call ID. Later requests must keep the archived ID.
            choice["message"]["tool_calls"][0]["id"] = PRIVATE + "-call-" + str(run)
        elif step == plan["target"] and arm == "cold":
            choice["message"]["content"] = PRIVATE + "-delayed"
        cached = 0 if step == start else 20 * (step - 1)
        usage = dict(prompt_tokens=20 * step, completion_tokens=6,
                     prompt_tokens_details=dict(cached_tokens=cached))
        yield dict(choices=[choice], model=plan["requests"][step - 1]["model"],
                   id=PRIVATE + "-%d-%d" % (run, step), system_fingerprint=PRIVATE, usage=usage)


class LoopbackReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix=PRIVATE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture = HERE / "examples" / "session_replay" / "tool-plan.json"
        self.plan = json.loads(fixture.read_bytes())
        last = self.plan["requests"][-1]
        suffix = [self.plan["baseline"][-1]["message"],
                  dict(role="user", content=PRIVATE + " résumé")]
        self.plan["requests"].append(dict(last, messages=last["messages"] + suffix))
        self.plan["baseline"].append(dict(finish_reason="stop",
                                          message=dict(role="assistant", content=PRIVATE)))
        self.path = self.root / "plan.json"
        self.path.write_text(json.dumps(self.plan), encoding="utf-8")

    def cli(self, code, *args, proxy="http://127.0.0.1:1"):
        env = dict(os.environ, CACHECHECK_API_KEY=KEY, OPENAI_API_KEY=KEY, HTTP_PROXY=proxy,
                   http_proxy=proxy, NO_PROXY="", no_proxy="")
        proc = subprocess.run([sys.executable, "-EBS", str(HERE / "replay.py"), *map(str, args)],
                              env=env, cwd=self.root, timeout=12, capture_output=True)
        self.assertEqual(proc.stderr, b"")
        self.assertEqual(proc.returncode, code, proc.stdout)
        self.check_private(proc.stdout)
        result = json.loads(proc.stdout)
        self.assertEqual(result["exit_code"], code)
        return result

    def check_private(self, data):
        for token in (PRIVATE, KEY, "lookup", "Shipped", "call-1", "A12", "local-model"):
            self.assertNotIn(token.encode(), data)

    def test_fresh_arms_preserve_exact_requests_and_ignore_proxy_and_keys(self):
        files = []
        with serve() as (proxy, intercepted):
            for run, arm in enumerate(("warm", "cold", "cold", "warm")):
                path = self.root / ("run-%d.json" % run)
                with serve(list(replies(self.plan, run, arm))) as (base, calls):
                    report = self.cli(0, "run", self.path, "--arm", arm, "--base-url",
                                      base + "/v1", "--out", path, proxy=proxy)
                files.append(path)
                self.assertEqual(report["target_cached_tokens"], 20 if arm == "warm" else 0)
                self.check_private(path.read_bytes())
                if os.name == "posix":
                    self.assertEqual(path.stat().st_mode & 0o077, 0)
                expected = self.plan["requests"][0 if arm == "warm" else 1:]
                self.assertEqual(len(calls), len(expected))
                for (method, url, headers, body), request in zip(calls, expected):
                    self.assertEqual((method, url), ("POST", "/v1/chat/completions"))
                    self.assertEqual(headers.get_content_type(), "application/json")
                    self.assertIsNone(headers.get("Authorization"))
                    self.assertNotIn(KEY, str(headers))
                    # Even after a different reply, reuse the saved history, including tools.
                    encoded = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
                    self.assertEqual(body, encoded)
            result = self.cli(1, "compare", self.path, *files, proxy=proxy)
        self.assertEqual(intercepted, [])
        self.assertEqual(result["status"], "difference")
        self.assertEqual(result["baseline_status"], "matched")
        self.assertEqual(result["first_difference"], 2)
        self.assertEqual(result["compared_requests"], 2)
        self.assertEqual(result["repeats_per_arm"], 2)
        self.assertEqual(result["warm_target_cached_tokens"], 20)
        self.assertEqual(result["cold_target_cached_tokens"], 0)

    def test_reject_redirect_before_forwarding_and_refuse_existing_receipt(self):
        path = self.root / "receipt.json"
        with serve() as (sink, intercepted), serve(redirect=sink + "/redirect") as (base, calls):
            args = ("run", self.path, "--arm", "cold", "--base-url", base, "--out", path)
            result = self.cli(2, *args, proxy=sink)
            self.assertEqual(result["reason"], "http_error")
            self.assertEqual(len(calls), 1)
            self.assertEqual(intercepted, [])
            if path.exists():
                self.assertEqual(path.read_bytes(), b"")
            path.write_bytes(b"keep")
            self.cli(2, *args, proxy=sink)
            self.assertEqual(path.read_bytes(), b"keep")
            self.assertEqual(len(calls), 1)

    def test_reject_short_transfer_even_when_body_is_valid_json(self):
        path = self.root / "short.json"
        with serve(list(replies(self.plan, 0, "cold")), short=True) as (base, calls):
            result = self.cli(2, "run", self.path, "--arm", "cold", "--base-url", base, "--out", path)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(len(calls), 1)
        if path.exists():
            self.assertEqual(path.read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
