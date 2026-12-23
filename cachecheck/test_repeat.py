"""Repeated prompts, the server that is started for them, and the replay that uses it."""
import io
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout

try:
    from . import fresh_server, repeat, replay
except ImportError:
    import fresh_server
    import repeat
    import replay

HERE = os.path.dirname(os.path.abspath(__file__))
# One token per letter, and a cache that knows every earlier prompt.
SERVER = '''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, flags = int(sys.argv[1]), sys.argv[2:]
if "--crash" in flags:
    print("no memory"); sys.exit(3)
seen, calls, hits, begin = {}, [], [0], time.time()
prompts, last = [0], [0, 0, 0]          # the counters, and what they said before the last request

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, data):
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == "/health":
            return self.send(503 if time.time() < begin + 0.6 else 200, b"{}")
        if self.path == "/metrics" and "--metrics" in flags:
            shown = last[1:] if "--late" in flags and time.time() < last[0] else (hits[0], prompts[0])
            return self.send(200, ('# TYPE vllm:prefix_cache_hits_total counter\\n'
                'vllm:prefix_cache_hits_total{engine="0",model_name="m"} %d.0\\n'
                'vllm:prompt_tokens_total{engine="0",model_name="m"} %d.0\\n' % tuple(shown)).encode())
        self.send(404, b"{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = "".join(m["content"] or "" for m in body["messages"])
        calls.append(body)
        cached = 0 if "--no-cache" in flags or text not in seen else len(text) - 1
        if cached and "--little" in flags: cached = 2
        last[:] = [time.time() + 0.2, hits[0], prompts[0]]
        hits[0] += cached
        prompts[0] += len(text) + (5 if "--busy" in flags else 0)
        seen[text] = seen.get(text, 0) + 1
        reply = "Rank: B, A. " + ("I like %s." % text[:5])
        if "flip" in text and cached: reply = "Rank: A, B. " + reply[12:]
        if "word" in text and cached: reply += " Changed."
        if "shaky" in text: reply += " %d" % len(calls)
        if "empty" in text: reply = ""
        usage = {"prompt_tokens": len(text), "completion_tokens": len(reply) or 1}
        if "--no-counts" not in flags and not ("--no-zero" in flags and not cached):
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        out = {"id": "%d-%d" % (os.getpid(), len(calls)), "object": "chat.completion", "model": body.get("model"),
               "usage": usage, "choices": [{"index": 0, "finish_reason": "stop",
               "message": {"role": "assistant", "content": reply}}]}
        self.send(400 if "refuse" in text else 200, json.dumps(out).encode())
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="with space ")
        self.addCleanup(folder.cleanup)
        self.folder, self.port = folder.name, free_port()
        self.file("server.py", SERVER)
        self.start = "'%s' '%s' %d" % (sys.executable, self.path("server.py"), self.port)
        self.url = "http://127.0.0.1:%d" % self.port

    def path(self, name):
        return os.path.join(self.folder, name)

    def file(self, name, text):
        with open(self.path(name), "w") as fh:
            fh.write(text)
        return self.path(name)

    def prompts(self, *texts):
        return self.file("prompts.jsonl", "".join(json.dumps(
            t if isinstance(t, dict) else {"id": t, "prompt": t}) + "\n" for t in texts))

    def run_repeat(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = repeat.main(["--base-url", self.url, "--model", "m", "--out", self.path("r.json")] + list(argv))
        report = None
        if os.path.exists(self.path("r.json")):
            with open(self.path("r.json")) as fh:
                report = json.load(fh)
        self.assertFalse(fresh_server.port_in_use("127.0.0.1", self.port), "the server still runs")
        return code, report, out.getvalue(), err.getvalue()


class RepeatTest(Case):
    def test_with_and_without_the_cache(self):
        file = self.prompts("flip one", "steady two", "word three", "steady four")
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--cache-off=--no-cache")
        self.assertEqual(code, 1, out)
        on, off = report["summary"]["cache_on"], report["summary"]["cache_off"]
        self.assertEqual((on["changed"], on["changed_only_on_pass_1"], on["cache_use"]), (2, 2, "used"))
        self.assertEqual((off["changed"], off["cache_use"]), (0, "not used"))
        self.assertEqual(report["summary"]["across"], {"prompts": 4, "steady_without_cache": 4,
                                                       "different_with_cache": 2, "ids": ["flip one", "word three"]})
        self.assertIn("2 of 4 prompts changed their answer between passes with the cache on, 2 of them only on pass 1.", out)
        self.assertIn("0 of 4 prompts changed their answer between passes with the cache off.", out)
        self.assertIn("cached tokens 0, then 7", out)
        shared = out.split("---- llm-cachecheck-repeat result ----")[1]
        for private in ("flip", "steady two", "Rank", "server.py"):
            self.assertNotIn(private, shared)

    def test_only_a_part_of_the_answer_counts(self):
        file = self.prompts("flip one", "word two")
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--cache-off=--no-cache",
                                               "--answer", r"Rank: ([AB], [AB])")
        self.assertEqual((code, report["summary"]["across"]["ids"]), (1, ["flip one"]), out)
        self.assertEqual(report["answers"]["on"][0][0]["value"], "B, A")
        os.remove(self.path("r.json"))
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--answer", "Score")
        self.assertEqual(code, 2)
        self.assertIn("--answer found nothing in the text", out)

    def test_groups_and_full_requests(self):
        request = {"messages": [{"role": "user", "content": "flip it"}], "temperature": 0.5, "max_tokens": 7}
        file = self.prompts({"id": "x", "group": "secret name", "request": request},
                            {"id": "y", "group": "other", "messages": [{"role": "user", "content": "calm"}]})
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--passes", "3")
        self.assertEqual(code, 1, out)
        self.assertIn("group 1: 0 of 1 changed\n  group 2: 1 of 1 changed", out)
        self.assertNotIn("secret name", out)
        args = repeat.checked(repeat.build_parser(), ["--base-url", self.url, "--model", "m", "--no-thinking"])
        body = repeat.body_of({"request": request}, args)
        self.assertEqual((body["temperature"], body["max_tokens"], body["seed"]), (0.5, 7, 42))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_in_a_row_and_at_once(self):
        file = self.prompts("flip one", "steady two", "steady three")
        for extra in (["--in-a-row"], ["--at-once", "3"]):
            code, report, out, err = self.run_repeat(file, "--start", self.start, *extra)
            self.assertEqual((code, report["summary"]["cache_on"]["changed"]), (1, 1), out + err)

    def test_a_vllm_that_leaves_out_zero(self):
        file = self.prompts("steady one", "steady two")
        code, report, out, _ = self.run_repeat(file, "--start", self.start + " --no-zero --metrics",
                                               "--cache-off=--no-cache")
        self.assertEqual((code, report["summary"]["cache_off"]["cache_use"]), (0, "not used"), out)
        self.assertEqual([r[0]["cached_tokens"] for r in report["answers"]["on"]], [0, 9, 9, 9, 9])
        self.assertEqual(report["answers"]["on"][0][0]["cached_tokens_from"], "server counters")

    def test_counters_that_lag_or_count_other_requests(self):
        file = self.prompts("steady one", "steady two")
        for flags, seen in ((" --no-counts --metrics --late", [0, 9]), (" --no-counts --metrics --busy", [None, None])):
            code, report, out, _ = self.run_repeat(file, "--start", self.start + flags, "--passes", "2")
            self.assertEqual((code, [r[0]["cached_tokens"] for r in report["answers"]["on"]]), (0, seen), out)

    def test_no_verdict(self):
        steady = self.prompts("steady one")
        for flags, words in (("--no-cache", "never used its cache"), ("", "also used its cache"),
                             ("--little", "only for a small part of each prompt")):
            code, _, out, _ = self.run_repeat(steady, "--start", "%s %s" % (self.start, flags),
                                              "--cache-off=" + ("--no-cache" if flags == "--little" else "--x"))
            self.assertEqual(code, 2, out)
            self.assertIn(words, out)
        code, _, out, _ = self.run_repeat(self.prompts("steady one", "empty two", "refuse three"),
                                          "--start", self.start)
        self.assertEqual(code, 2, out)
        self.assertIn("no result: empty answer", out)
        self.assertIn("no result: request failed", out)

    def test_answers_that_never_settle(self):
        code, report, out, _ = self.run_repeat(self.prompts("shaky one"), "--start", self.start + " --no-counts",
                                               "--cache-off=--no-cache")
        self.assertEqual((code, report["summary"]["across"]["steady_without_cache"]), (1, 0), out)
        self.assertIn("changes between passes", out)
        self.assertIn("did not report cached tokens", out)

    def test_a_server_that_does_not_start(self):
        file = self.prompts("steady one")
        code, report, _, err = self.run_repeat(file, "--start", self.start + " --crash")
        self.assertEqual((code, report), (2, None))
        self.assertIn("stopped with exit code 3 before it was ready", err)
        code, _, _, err = self.run_repeat(file, "--start", "no-such-program-here --x")
        self.assertEqual(code, 2)
        self.assertIn("cannot start no-such-program-here", err)
        code, _, _, err = self.run_repeat(file)
        self.assertEqual(code, 2)
        self.assertIn("No result", err)

    def test_a_busy_port_is_left_alone(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", self.port))
            other.listen(5)
            err = io.StringIO()
            with redirect_stderr(err):
                code = repeat.main([self.prompts("a b"), "--base-url", self.url, "--start", self.start,
                                    "--out", self.path("r.json")])
        self.assertEqual(code, 2)
        self.assertIn("another server already answers", err.getvalue())

    def test_settings_and_files_that_do_not_fit(self):
        file = self.prompts("a b")
        base = [file, "--base-url", self.url]
        for bad in (["--passes", "1"], ["--cache-off=--x"], ["--answer", "("], ["--out", file],
                    ["--at-once", "2", "--in-a-row"], ["--temperature", "3"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                repeat.main(base + bad)
            self.assertEqual(stop.exception.code, 2)
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            repeat.main(["--base-url", "http://gpu:8000", "--start", "x"])
        self.assertIn("only with a server on this computer", err.getvalue())
        for text in ("", "{", '{"prompt": ""}', '{"id": 1}', '{"prompt": "a", "messages": []}', '{"text": "a"}',
                     '{"request": {"messages": [{"content": "a"}], "n": 2}}', '{"id": 1, "prompt": "a"}\n{"id": 1, "prompt": "b"}'):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                repeat.main([self.file("bad.jsonl", text), "--base-url", self.url])
            self.assertEqual(stop.exception.code, 2, text)


class RunAllTest(Case):
    def plan(self, name, second, baseline=None):
        ask = {"role": "user", "content": "steady start"}
        said = {"role": "assistant", "content": "Rank: B, A. I like stead."}
        first = {"model": "m", "temperature": 0, "max_tokens": 64, "messages": [ask]}
        requests = [first, dict(first, messages=[ask, said, {"role": "user", "content": second}]),
                    dict(first, messages=[ask, said, {"role": "user", "content": second}, said,
                                          {"role": "user", "content": "end"}])]
        return self.file(name, json.dumps({"schema_version": 1, "target": 2, "requests": requests}))

    def run_all(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = replay.main(["run-all"] + list(argv) + ["--base-url", self.url, "--out-dir", self.path("out")])
        self.assertFalse(fresh_server.port_in_use("127.0.0.1", self.port), "the server still runs")
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_the_server_is_started_four_times_for_each_plan(self):
        # This server reuses only equal texts. The replay needs a start that is reused.
        self.file("server.py", SERVER.replace("text not in seen", "not any(text.startswith(s) for s in seen)"))
        code, report, err = self.run_all(self.plan("a.json", "steady"), self.plan("b.json", "word"),
                                         "--start", self.start)
        self.assertEqual((code, report["matched"], report["changed"]), (1, 1, 1), (report, err))
        self.assertEqual(report["results"][1]["first_difference"], 2)
        self.assertEqual(err.count("server ready after"), 8)
        self.assertIn("conversation 1 of 2: all 2 answers after the restart matched", err)
        self.assertIn("conversation 2 of 2: the answer to request 2 changed after the restart", err)
        self.assertEqual(len(os.listdir(self.path("out"))), 16)
        self.assertEqual(os.stat(self.path("out")).st_mode & 0o77, 0)

    def test_no_verdict_and_a_plain_reason(self):
        code, report, err = self.run_all(self.plan("a.json", "steady"), "--start", self.start + " --no-counts")
        self.assertEqual((code, report["no_verdict"]), (2, 1))
        self.assertIn("does not report cached tokens", err)

    def test_a_vllm_that_leaves_out_zero(self):
        self.file("server.py", SERVER.replace("text not in seen", "not any(text.startswith(s) for s in seen)"))
        code, report, err = self.run_all(self.plan("a.json", "steady"), "--start", self.start + " --no-zero --metrics")
        self.assertEqual((code, report["matched"]), (0, 1), (report, err))
        self.assertEqual(report["results"][0]["cold_target_cached_tokens"], 0)

    def test_a_server_that_does_not_start_ends_the_run(self):
        plans = [self.plan("a.json", "steady"), self.plan("b.json", "steady")]
        code, report, err = self.run_all(*(plans + ["--start", self.start + " --crash"]))
        self.assertEqual((code, report["no_verdict"], len(report["results"])), (2, 2, 1))
        self.assertIn("before it was ready", err)


@unittest.skipIf(os.name == "nt", "process groups")
class FreshServerTest(Case):
    def test_helpers_of_the_server_are_stopped_too(self):
        child = self.path("child.txt")
        self.file("server.py", "import subprocess, sys\nc = subprocess.Popen([sys.executable, '-c', "
                  "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                  "open(%r, 'w').write(str(c.pid))\n" % child + SERVER)
        words = fresh_server.split_command(self.start)
        with fresh_server.FreshServer(words, "127.0.0.1", self.port, self.path("log"), 30):
            with open(child) as fh:
                pid = int(fh.read())
            os.kill(pid, 0)
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        self.fail("a helper of the server still runs")


if __name__ == "__main__":
    unittest.main()
