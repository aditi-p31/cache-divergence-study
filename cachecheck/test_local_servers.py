"""Tests for llm-cachecheck-local with servers other than Ollama's own API, and its first check.

Every server here is a stand-in, written from the pages that LOCAL.md cites. No real server
or model is used, and nothing is said about how a real one behaves.
Run this file directly to serve one: test_local_servers.py SHAPE KIND PORT.
"""

import ast
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import cachecheck
import local_runtime
import local_servers
import test_local_runtime

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "made-up/model"
KEY_NAME, KEY = "STAND_IN_KEY", "PLANTED-local-key-0123456789"
SHAPES = ("plain", "lemonade", "lmstudio", "tabbyapi", "localai", "ollama")
KINDS = ("reuses", "differs", "differs-once", "no-signal", "no-reuse", "leaks", "too-many",
         "varies", "renames")
# The last cell of the table of servers in LOCAL.md
RUN = r"\| (?:not run|\[run\]\(#what-was-run\)) \|"
# The cold command of a user, here a program that asks the stand-in to start again.
RESTART = "import sys, urllib.request as u; u.urlopen(sys.argv[1] + '/stand-in/restart', b'').read()"


class Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):      # a client that went away
            super().handle_error(request, client_address)


class StandIn(Quiet):
    """One model. The words of a prompt are its tokens."""

    def __init__(self, shape, kind="reuses", port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.shape, self.kind = shape, kind
        self.held = [] if shape == "tabbyapi" else None     # words in the cache, None: not loaded
        self.key = None
        self.requests, self.paths, self.keys = [], [], []
        self.warm = {}
        self.restarts = self.starting = 0
        self.not_ready = 0          # how many requests get 503 after a restart
        self.patch = lambda reply: reply
        self.url = "http://127.0.0.1:%d" % self.server_address[1]

    def drop(self):
        if self.kind != "leaks":
            self.held = None

    def answer(self, method, path, body, key):
        """Returns (status, JSON value or bytes)."""
        self.paths.append(path)
        self.keys.append(key)
        if path == "/stand-in/restart":
            self.restarts += 1
            self.starting = self.not_ready
            self.drop()
            if self.shape == "tabbyapi":
                self.held = []
            return 200, {}
        if self.key and key != "Bearer " + self.key:
            return 401, {"error": "no access with '%s'" % key}
        if self.starting:
            self.starting -= 1
            return 503, {"error": "Loading model"}
        if (method, path) == ("GET", "/v1/models"):
            return 200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
        if path == "/v1/chat/completions":
            return self.chat(body)
        return getattr(self, "at_" + self.shape, lambda *_: (404, {"error": "Not Found"}))(
            path, body)

    def at_lemonade(self, path, body):
        """https://github.com/lemonade-sdk/lemonade docs/api/lemonade.md, POST /v1/unload."""
        if path != "/v1/unload":
            return 404, {}
        if self.held is None or body.get("model_name") != MODEL:
            return 404, {"error": "not loaded"}
        self.drop()
        return 200, {"status": "success", "message": "Model unloaded successfully",
                     "model_name": MODEL}

    def at_lmstudio(self, path, body):
        """https://lmstudio.ai/docs/developer/rest/unload. It does not name an error status."""
        if path != "/api/v1/models/unload" or set(body) != {"instance_id"}:
            return 404, {}
        if self.held is None:
            return 400, {"error": "no such instance"}
        self.drop()
        return 200, {"instance_id": body["instance_id"]}

    def at_tabbyapi(self, path, body):
        """https://github.com/theroyallab/tabbyAPI docs/03.-Usage.md, and its source."""
        if path == "/v1/model/unload":
            if self.held is None:
                return 503, {"detail": "No models are currently loaded."}
            self.drop()
            return 200, None
        if path == "/v1/model/load":
            if body.get("model_name") != MODEL:
                return 400, {"detail": "Could not find the model path"}
            self.held = self.held or []
            parts = [{"model_type": "model", "module": n, "modules": 2, "status": s}
                     for n, s in ((1, "processing"), (2, "processing"), (2, "finished"))]
            return 200, "".join("data: %s\r\n\r\n" % json.dumps(p) for p in parts).encode()
        return 404, {}

    def chat(self, body):
        if self.held is None:
            if self.shape == "tabbyapi":        # no inline loading
                return 503, {"detail": "No models are currently loaded."}
            self.held = []
        self.requests.append(body)
        prompt = [w for m in body["messages"] for w in m["content"].split()]
        cached = 0
        if self.kind != "no-reuse":
            for old, new in zip(self.held, prompt[:-1]):
                if old != new:
                    break
                cached += 1
        words = ["answer", "to", str(len(prompt)), "words", "ok"]
        if cached:
            key = json.dumps([body["max_tokens"], body["messages"]])
            self.warm[key] = self.warm.get(key, 0) + 1
            if self.kind == "differs" or self.kind == "differs-once" and self.warm[key] <= 2:
                words[-1] = "changed"
        if self.kind == "varies":
            words[-1] = "n%d" % len(self.requests)
        self.held = prompt + words[:-1]
        reply = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": MODEL,
                 "system_fingerprint": "made-up",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": {
                     "role": "assistant", "content": " ".join(words)}}],
                 "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(words),
                           "total_tokens": len(prompt) + len(words)}}
        if self.kind == "too-many":
            cached = 10 * len(prompt) if cached else 0
        if self.kind == "renames" and len(self.requests) > 6:
            reply["model"] = "another/model"
        self.report(reply, cached, len(prompt), len(words))
        return 200, self.patch(reply)

    def report(self, reply, cached, prompt, answer):
        """The fields in which the pages of this server put the number of reused tokens."""
        if self.kind == "no-signal" or self.shape == "lmstudio":    # its page does not name one
            return
        if self.shape == "localai" and not cached:      # core/schema/openai.go: left out for 0
            return
        reply["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
        if self.shape == "lemonade":                    # docs/api/openai.md
            reply["timings"] = {"cache_n": cached, "prompt_n": prompt - cached,
                                "predicted_n": answer}
            reply["x_lemonade_context"] = {"last_prompt_tokens": prompt,
                                           "cached_prompt_tokens": cached}


class Handler(BaseHTTPRequestHandler):
    def serve(self, method):
        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(size)
        status, data = self.server.answer(method, self.path, json.loads(raw.decode() or "{}"),
                                          self.headers.get("Authorization"))
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        if 300 <= status < 400:
            self.send_header("Location", self.server.target)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.serve("GET")

    def do_POST(self):
        self.serve("POST")

    def log_message(self, *args):
        pass


class OllamaHandler(test_local_runtime.Handler):
    """Adds POST /v1/chat/completions to the fake Ollama, from openai/openai.go of v0.40.25."""

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return super().do_POST()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        status, data = self.server.chat(dict(body, options={"num_predict": body["max_tokens"]}))
        if status != 200:
            return self.reply(status, {"error": {"message": data["error"]}})
        prompt, answer = data["prompt_eval_count"], data["eval_count"]
        usage = {"prompt_tokens": prompt, "completion_tokens": answer,
                 "total_tokens": prompt + answer}
        if data.get("prompt_eval_cached_count") is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": data["prompt_eval_cached_count"]}
        self.reply(200, {"id": "chatcmpl-7", "object": "chat.completion", "created": 1,
                         "model": data["model"], "system_fingerprint": "fp_ollama",
                         "choices": [{"index": 0, "message": data["message"],
                                      "finish_reason": data["done_reason"]}], "usage": usage})


def ollama(kind, port=0):
    server = test_local_runtime.FakeOllama(kind, port)
    server.RequestHandlerClass = OllamaHandler
    return server


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir, self.out = tmp.name, os.path.join(tmp.name, "report.json")

    def serve(self, shape="plain", kind="reuses"):
        server = ollama(kind) if shape == "ollama" else StandIn(shape, kind)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def cold(self, server):
        return ["--cold-command", "'%s' -c \"%s\" %s" % (sys.executable, RESTART, server.url)]

    def tool(self, server, *argv, runtime="openai-compatible", n=2):
        """Returns the exit code. The text, the notes and the report are in self."""
        out, err = io.StringIO(), io.StringIO()
        if os.path.exists(self.out):
            os.remove(self.out)
        model = test_local_runtime.TAG if hasattr(server, "ps") else MODEL
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = local_runtime.main(["--runtime", runtime, "--base-url", server.url,
                                           "--model", model, "--n", str(n), "--out", self.out]
                                          + [str(a) for a in argv])
            except SystemExit as exc:
                code = exc.code
        self.text, self.notes, self.report = out.getvalue(), err.getvalue(), None
        if os.path.exists(self.out):
            with open(self.out, encoding="utf-8") as fh:
                self.report = json.load(fh)
        return code


class FirstCheckTest(Case):
    def test_a_server_that_reports_reuse(self):
        for shape, runtime in (("ollama", "ollama"), ("ollama", "ollama-openai"),
                               ("lemonade", "lemonade"), ("tabbyapi", "tabbyapi")):
            with self.subTest(runtime):
                server = self.serve(shape)
                self.assertEqual(self.tool(server, "--preflight", runtime=runtime), 0, self.text)
                self.assertIn("1. Does the server answer in the expected shape? Yes.", self.text)
                self.assertRegex(self.text, r"reused prompt tokens\? Yes\. The warm request reused "
                                            r"(\d+) tokens, and about \1 were expected")
                self.assertIn("reuse nothing? Yes. The cold requests reported 0", self.text)
                self.assertIn("2 probes: 12 requests and about 8 model loads.", self.text)
                self.assertIn("at most 12 requests and 8 model loads", self.text)
                self.assertIsNone(self.report)
                sent = server.bodies if shape == "ollama" else server.requests
                self.assertEqual(len(sent), 3)

    def test_servers_that_cannot_give_a_verdict(self):
        for shape, kind, words, problem in (
                ("plain", "no-signal", "No. No reply has a usable count", "reuse_not_reported"),
                ("plain", "too-many", "Only in some replies", "reuse_not_always_reported"),
                ("localai", "reuses", "Only in some replies", "reuse_not_always_reported"),
                ("plain", "no-reuse", "The warm request reused 0 tokens", "no_reuse"),
                ("lemonade", "leaks", "No. A cold request reused", "cold_path_reuses")):
            with self.subTest((shape, kind)):
                server = self.serve(shape, kind)
                cold = [] if shape == "lemonade" else self.cold(server)
                runtime = "lemonade" if shape == "lemonade" else "openai-compatible"
                self.assertEqual(self.tool(server, "--preflight", *cold, runtime=runtime), 2)
                self.assertIn(words, self.text)
                self.assertIn("A verdict is NOT possible", self.text)
                self.assertIn("What to do next: ", self.text)
                self.assertIsNone(self.report)
                # The full run stops with the same words, a report and exit 2.
                self.assertEqual(self.tool(server, *cold, runtime=runtime), 2)
                self.assertIn(words, self.text)
                self.assertEqual((self.report["verdict"], self.report["preflight"]["problem"]),
                                 ("no_verdict_first_check_failed", problem))
                self.assertEqual(self.report["probes"], [])
                self.assertIn("the full run was not started", self.report["reason"])
                # The old path gives the same exit code, and never a finding.
                self.assertEqual(self.tool(server, "--no-preflight", *cold, runtime=runtime), 2)
                self.assertIsNone(self.report["preflight"])
                self.assertEqual(len(self.report["probes"]), 2)

    def test_another_shape(self):
        def without(*names):
            def change(reply):
                for name in names:
                    del reply["usage"][name]
                return reply
            return change

        for change, words in ((lambda reply: {"text": "hello"}, "expected exactly one completion"),
                              (lambda reply: ["x"], "expected exactly one completion"),
                              (without("completion_tokens", "total_tokens"), "What to do next"),
                              (lambda reply: dict(reply, choices=[dict(
                                  reply["choices"][0], finish_reason=None)]), "What to do next")):
            server = self.serve("lemonade")
            server.patch = change
            with self.subTest(words):
                self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
                self.assertIn("expected shape? No.", self.text)
                self.assertIn(words, self.text)

    def test_an_answer_that_falls_short_gets_two_more_tries(self):
        server = self.serve("lemonade")

        def short(reply, last=[0]):
            """The first conversation falls short, as one of 20 did in a real run."""
            last[0] += 1
            if last[0] <= 3 and reply["usage"]["prompt_tokens_details"]["cached_tokens"]:
                for part, name in ((reply["usage"]["prompt_tokens_details"], "cached_tokens"),
                                   (reply["x_lemonade_context"], "cached_prompt_tokens")):
                    part[name] -= 5
                del reply["timings"]
            return reply

        server.patch = short
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 0, self.text)
        self.assertEqual([r["max_tokens"] for r in server.requests], [64] * 3 + [256] * 3)
        self.assertIn("But 1 of 2 conversations were not valid. The full run needs 80%", self.text)

        def always(reply):
            return short(reply, [0])

        server.patch = always
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
        self.assertRegex(self.text, r"The reuse (fell short by 5 tokens|ends inside)")

    def blocks(self, size):
        """A server that reuses only whole blocks, with first answers of different lengths."""
        server = self.serve("lemonade")

        def chat(body):
            if server.held is None:
                server.held = []
            server.requests.append(body)
            prompt = [w for m in body["messages"] for w in m["content"].split()]
            cached = 0
            for old, new in zip(server.held, prompt[:-1]):
                if old != new:
                    break
                cached += 1
            words = ["w"] * (40 + 7 * len(prompt) % 50)
            server.held = prompt + words[:-1]
            return 200, {"model": MODEL, "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": " ".join(words)}}], "usage": {
                    "prompt_tokens": len(prompt), "completion_tokens": len(words),
                    "prompt_tokens_details": {"cached_tokens": cached // size * size}}}

        server.chat = chat
        return server

    def test_a_cache_in_blocks(self):
        server = self.blocks(8)
        argv = ["--max-tokens", 100]
        # The block size minus 1 fits every probe, and then the check looks at three of them.
        self.assertEqual(self.tool(server, "--hit-tolerance", 7, *argv, runtime="lemonade", n=20),
                         0, self.text)
        self.assertEqual(self.report["summary"]["probes_valid"], 20)
        self.assertEqual((self.report["preflight"]["tries"], len(server.requests)), (3, 9 + 120))
        self.assertIn("at most 9 requests and 6 model loads", self.notes)
        # Every smaller number: exit 0 of the check without a warning only if a run gives a verdict.
        for tolerance in range(7):
            with self.subTest(tolerance):
                check = self.tool(server, "--hit-tolerance", tolerance, "--preflight", *argv,
                                  runtime="lemonade", n=20)
                first, warned = self.text, "end without a verdict" in self.text
                full = self.tool(server, "--hit-tolerance", tolerance, "--no-preflight", *argv,
                                 runtime="lemonade", n=20)
                self.assertTrue(check == 2 or warned or full == 0, first)
                if check == 2:
                    self.assertIn("is not to be expected", first)
                    self.assertIn("--no-preflight", first)
                    self.assertIn("to the block size minus 1", first)
                    self.assertIn("only the lowest value for this one", first)
                elif tolerance > 1:
                    self.assertIn("in blocks of more than %d tokens" % (tolerance + 1), first)

    def test_a_stop_that_was_too_early_names_the_way_out(self):
        """The first three conversations fall short and the other 17 do not."""
        server = self.serve("lemonade")
        early = [p["messages"][0]["content"] for p in cachecheck.builtin_probes()[:3]]

        def short(reply):
            cached = reply.pop("timings")["cache_n"]
            if server.requests[-1]["messages"][0]["content"] in early:
                for part, name in ((reply["usage"]["prompt_tokens_details"], "cached_tokens"),
                                   (reply["x_lemonade_context"], "cached_prompt_tokens")):
                    part[name] = max(0, cached - 3)
            return reply

        server.patch = short
        self.assertEqual(self.tool(server, runtime="lemonade", n=20), 2)
        self.assertEqual(self.report["preflight"]["tries_not_valid"], 3)
        self.assertIn("will probably not give enough valid probes", self.text)
        self.assertIn("add --no-preflight", self.text)
        self.assertEqual(self.tool(server, "--no-preflight", runtime="lemonade", n=20), 0)
        self.assertEqual(self.report["summary"]["probes_valid"], 17)

    def test_one_failed_request_after_valid_conversations(self):
        server, count = self.serve("lemonade"), [0]

        def one_failure(body, chat=server.chat):
            count[0] += 1
            return (500, {"error": "x"}) if count[0] == 9 else chat(body)

        # With a tolerance: two valid conversations and one failed request are enough.
        server.chat = one_failure
        self.assertEqual(self.tool(server, "--hit-tolerance", 2, "--preflight", runtime="lemonade"),
                         0, self.text)
        self.assertNotIn("were not valid", self.text)

    def test_the_same_text_with_two_finish_reasons(self):
        server = self.serve("lemonade")

        def cut(reply):
            if reply["timings"]["cache_n"]:
                reply["choices"][0]["finish_reason"] = "length"
            return reply

        server.patch = cut
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
        self.assertIn("The exchange was not valid: same text with different finish reasons",
                      self.text)
        self.assertNotIn("--hit-tolerance", self.text)
        self.assertEqual(self.tool(server, runtime="lemonade"), 2)
        self.assertEqual(self.report["preflight"]["problem"], "answers_not_comparable")

    def test_no_advice_that_cannot_help(self):
        """A server that leaves the count out for 0 gets no advice to add a cold path."""
        server = self.serve("localai")
        self.assertEqual(self.tool(server, "--preflight"), 2)
        self.assertIn("Only in some replies", self.text)
        self.assertIn("This command cannot give a verdict here", self.text)
        self.assertNotIn("--cold-command", self.text)

    def test_a_server_that_refuses_the_seed(self):
        """GPT4All, gpt4all-chat/src/server.cpp, lines 174 to 176."""
        server = self.serve("plain")
        server.chat = lambda body: (400, {"error": {"message": "'seed' is not supported"}})
        for flags in ([], ["--no-text"]):
            self.assertEqual(self.tool(server, "--preflight", *flags), 2)
            self.assertIn("refuses a field that this command always sends (temperature, seed,",
                          self.text)
        self.assertEqual(self.tool(server, "--no-preflight"), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_every_probe_failed")

    def test_thinking_text_only(self):
        server = self.serve("lemonade")

        def think(reply):
            reply["choices"][0]["message"] = {"role": "assistant", "content": "",
                                              "reasoning_content": "hm"}
            return reply

        server.patch = think
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
        self.assertIn("The model sent no visible answer", self.text)
        self.assertIn("--extra-body", self.text)

    def test_one_failed_request_is_tried_again(self):
        server = self.serve("lemonade")
        chat, count = server.chat, [0]

        def fail(body):
            count[0] += 1
            return (500, {"error": "x"}) if count[0] == 2 else chat(body)

        server.chat = fail
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 0, self.text)
        server.chat = lambda body: (404, {"error": "no model of this name"})
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
        self.assertIn("HTTP 404 from /v1/chat/completions", self.text)
        self.assertEqual(len([p for p in server.paths if p.endswith("completions")]), 7)

    def test_the_settings_of_the_run_come_back_after_the_check(self):
        server = self.serve("lemonade")
        self.assertEqual(self.tool(server, "--max-tokens", 99, runtime="lemonade", n=1), 0)
        self.assertEqual([r["max_tokens"] for r in server.requests], [64] * 3 + [99] * 6)
        self.assertEqual(self.report["preflight"]["cold_reused_tokens"], 0)
        self.assertIn("First check: a verdict is possible", self.notes)
        self.assertNotIn("irst check", self.text)


class RuntimeTest(Case):
    def test_verdicts(self):
        for shape, runtime in (("lemonade", "lemonade"), ("tabbyapi", "tabbyapi"),
                               ("ollama", "ollama-openai"), ("plain", "openai-compatible")):
            for kind, code, verdict in (
                    ("reuses", 0, "no_difference_detected"), ("differs", 1, "divergence"),
                    ("differs-once", 2, "no_verdict_difference_not_confirmed")):
                with self.subTest((runtime, kind)):
                    server = self.serve(shape, kind)
                    more = self.cold(server) if shape == "plain" else []
                    self.assertEqual(self.tool(server, *more, runtime=runtime), code, self.text)
                    self.assertEqual(self.report["verdict"], verdict)
                    self.assertIn("mode: local (%s)" % runtime, self.text)
                    for r in self.report["probes"]:
                        self.assertEqual(r["recompute_cached_tokens"], [0, 0])
                        self.assertTrue(all(x["cached_tokens"] for x in r["cache_path"]))
                    if shape == "plain":
                        # The first check, the first test and, after a difference, the second.
                        self.assertEqual(server.restarts, 2 + 8 + (8 if code else 0))

    def test_no_finding_and_no_pass_without_a_proof(self):
        """Every way in which a server can be wrong, with a true difference on each hit."""
        for kind in ("leaks", "too-many", "varies", "no-signal", "no-reuse", "renames"):
            for flags in ([], ["--no-preflight"]):
                with self.subTest((kind, flags)):
                    server = self.serve("plain", kind)
                    self.assertEqual(self.tool(server, *(self.cold(server) + flags)), 2, self.text)
                    self.assertEqual(self.report["outcome"], "inconclusive")
        # With a second test on, a change of the model between the tests is no finding.
        server = self.serve("lemonade", "differs")

        def rename(reply):
            return dict(reply, model="another") if len(server.requests) > 9 else reply

        server.patch = rename
        self.assertEqual(self.tool(server, runtime="lemonade", n=1), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_setup_changed")
        self.assertEqual(self.report["setup_change"]["changed"]["model"], "another")
        self.assertIn("The reported model or server fingerprint changed", self.text)

    def test_no_cold_path_gives_observations(self):
        # Even if the server reports 0 by itself, nobody made it drop its state.
        for kind in ("reuses", "no-reuse", "differs"):
            with self.subTest(kind):
                server = self.serve("plain", kind)
                self.assertEqual(self.tool(server, "--no-preflight"), 2)
                self.assertEqual(self.report["verdict"], "no_verdict_no_cold_path")
                self.assertEqual(self.report["summary"]["probes_valid"], 0)
                self.assertEqual(self.report["settings"]["cold_path"], "none")
                self.assertIn("Every request could reuse the cache", self.text)
                self.assertEqual(self.tool(server, "--preflight"), 2)
                self.assertIn("There is none. No way was given", self.text)
                self.assertIn("--cold-command", self.text)

    def test_lm_studio_unload_call(self):
        """Its page has the unload call and names no field for reuse. So there is no preset."""
        self.assertNotIn("lmstudio", local_runtime.RUNTIMES)
        server = self.serve("lmstudio", "differs")
        argv = ["--unload-call", "lmstudio"]
        self.assertEqual(self.tool(server, "--preflight", *argv), 2)
        self.assertIn("No. No reply has a usable count", self.text)
        self.assertEqual(server.paths.count("/api/v1/models/unload"), 2)
        self.assertEqual(self.tool(server, "--no-preflight", *argv), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_reuse_not_reported")
        self.assertEqual(self.report["observations"]["probes_repeatable_and_different"], 2)
        # If a version does report it, the same command gives a verdict.
        server.shape = "plain"
        server.at_plain = server.at_lmstudio
        self.assertEqual(self.tool(server, *argv), 1, self.text)

    def test_failed_unload_calls(self):
        server = self.serve("lemonade")
        server.at_lemonade = lambda path, body: (500, {"error": "x"})
        self.assertEqual(self.tool(server, "--preflight", runtime="lemonade"), 2)
        self.assertIn("The call to /v1/unload was answered with HTTP 500.", self.text)
        server = self.serve("tabbyapi")
        self.assertEqual(self.tool(server, runtime="tabbyapi"), 0, self.text)
        self.assertIn("config.yml options do not apply", self.notes)
        self.tool(server, "--preflight", *self.cold(server), runtime="tabbyapi")
        self.assertNotIn("config.yml", self.notes)
        self.tool(server, "--preflight", "--unload-call", "tabbyapi")
        self.assertIn("config.yml options do not apply", self.notes)
        load = server.at_tabbyapi
        for reply in ((200, b'data: {"error": {"message": "out of memory"}}\r\n\r\n'),
                      (200, b""), (400, {"detail": "no model"})):
            with self.subTest(reply):
                server.at_tabbyapi = lambda path, body: (
                    reply if path.endswith("/load") else load(path, body))
                self.assertEqual(self.tool(server, "--preflight", runtime="tabbyapi"), 2)
                self.assertIn("/v1/model/load", self.text)
                self.assertIn("reuse nothing? Not known", self.text)

    def test_reuse_fields(self):
        def reply(details=None, timings=None, lemonade=None):
            return {"usage": {"prompt_tokens_details": details}, "timings": timings,
                    "x_lemonade_context": lemonade}

        for data, count in (
                (reply({"cached_tokens": 5}), 5), (reply(timings={"cache_n": 0}), 0),
                (reply(lemonade={"cached_prompt_tokens": 3}), 3), (reply(), None), ({}, None),
                (reply({"cached_tokens": 5}, {"cache_n": 5}), 5),
                (reply({"cached_tokens": 0}, {"cache_n": 5}), None),
                (reply({"cached_tokens": True}), None), (reply({"cached_tokens": -1}), None),
                (reply({"cached_tokens": "5"}, {"cache_n": 5}), None), ({"usage": 3}, None)):
            with self.subTest(data):
                self.assertEqual(local_servers.reported_reuse(data), count)

    def test_what_is_sent(self):
        server = self.serve("lemonade")
        self.tool(server, "--seed", 7, "--extra-body", '{"reasoning_effort": "none"}',
                  "--no-preflight", runtime="lemonade", n=1)
        for body in server.requests:
            self.assertEqual({k: v for k, v in body.items() if k != "messages"}, {
                "model": MODEL, "stream": False, "temperature": 0, "seed": 7, "max_tokens": 256,
                "reasoning_effort": "none"})
        self.assertEqual(self.report["settings"]["extra_body"], {"reasoning_effort": "none"})
        self.tool(server, "--extra-body", '{"x": "PLANTED"}', "--no-text", runtime="lemonade")
        self.assertEqual(self.report["settings"]["extra_body"], ["x"])
        self.assertNotIn("PLANTED", json.dumps(self.report) + self.text + self.notes)


class ChanceTest(Case):
    def test_all_orders_of_two_answers(self):
        """The shares in LOCAL.md. The answers are given here, and the cache plays no part."""
        class Coin(local_servers.OpenAICompatible):
            cold_path = "command"

            def describe(self):
                return {"build_info": None, "model_digest": None}

            def send(self, messages, cold):
                # run_probe sends: first turn, warm, first turn, warm, cold, cold.
                place = self.count = getattr(self, "count", -1) + 1
                second = place % 6 not in (0, 2)
                return {"content": next(bits) if second else "first", "reasoning": "",
                        "finish_reason": "stop", "prompt_tokens": 20 if second else 10,
                        "completion_tokens": 5, "cached_tokens": 0 if cold else 14,
                        "system_fingerprint": None, "prompt_eval_duration_ns": None,
                        "load_duration_ns": None}

        server = self.serve()
        exits = {"--confirm": 0, "--no-confirm": 0}
        with mock.patch.dict(local_runtime.RUNTIMES, {"openai-compatible": Coin}):
            for number in range(256):
                for flag in exits:
                    bits = iter(format(number, "08b"))
                    exits[flag] += self.tool(server, "--no-preflight", flag, n=1) == 1
        self.assertEqual(exits, {"--confirm": 2, "--no-confirm": 32})
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            guide = fh.read()
        with open(os.path.join(HERE, "CI.md"), encoding="utf-8") as fh:
            gate = fh.read()
        for n in (1, 5, 20, 50, 100):
            share = "%.1f%%" % (100 * (1 - (1 - exits["--confirm"] / 256.0) ** n))
            self.assertIn("\n| %d | %s |" % (n, share), guide)
            if n in (5, 20):
                self.assertIn(share, gate)


class ColdCommandTest(Case):
    def program(self, code, *words):
        return ["--cold-command", " ".join(["'%s'" % sys.executable, "-c", '"%s"' % code]
                                           + list(words))]

    def test_no_shell_and_no_expansion(self):
        path = os.path.join(self.dir, "words.json")
        server = self.serve()
        code = "import json, sys; json.dump(sys.argv[2:], open(sys.argv[1], 'w'))"
        self.tool(server, "--preflight", *self.program(
            code, "'%s'" % path, "$HOME", "'a  b'", "*", ";", "touch", "x", "`id`", "&&", "~"))
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), ["$HOME", "a  b", "*", ";", "touch", "x", "`id`", "&&",
                                             "~"])

    def test_a_program_that_fails(self):
        server = self.serve()
        secret = "import sys; print('PLANTED out'); sys.stderr.write('PLANTED err'); sys.exit(3)"
        for argv, words in ((self.program(secret), "failed with exit status 3. Its output is not"),
                            (["--cold-command", "/no/such/PLANTED"], "could not be started"),
                            (self.program("import time; time.sleep(60)") + ["--cold-timeout", 0.5],
                             "did not end in time and was stopped")):
            for flags in (["--preflight"], ["--no-preflight"], []):
                with self.subTest((words, flags)):
                    start = time.monotonic()
                    self.assertEqual(self.tool(server, *(argv + flags), n=1), 2)
                    self.assertLess(time.monotonic() - start, 30)
                    self.assertIn(words, self.text)
                    self.assertNotIn("PLANTED", self.text + self.notes + json.dumps(self.report))
        self.assertEqual(self.report["preflight"]["problem"], "cold_path_failed")

    def test_a_server_that_starts_slowly_or_never(self):
        server = self.serve()
        server.not_ready = 4
        self.assertEqual(self.tool(server, *self.cold(server), n=1), 0, self.text)
        server.not_ready = 10 ** 6
        self.assertEqual(self.tool(server, "--preflight", *(self.cold(server)
                                                            + ["--cold-timeout", 1.5])), 2)
        self.assertIn("did not answer again after the cold command", self.text)

    def test_a_server_that_answers_before_the_model_is_loaded(self):
        server = self.serve()
        chat, wait = server.chat, []

        def loading(body):
            if server.held is None and len(wait) % 3 < 2:
                wait.append(1)
                return 503, {"error": "loading"}
            wait.clear()
            return chat(body)

        server.chat = loading
        self.assertEqual(self.tool(server, *self.cold(server), n=1), 0, self.text)

    def test_a_program_that_does_not_restart_the_server(self):
        for kind in ("reuses", "differs"):
            for flags in ([], ["--no-preflight"]):
                server = self.serve("plain", kind)
                self.assertEqual(self.tool(server, *(self.program("pass") + flags)), 2)
                self.assertIn("reused", self.text)

    def test_the_report_has_only_a_hash_of_the_command(self):
        server = self.serve()
        self.tool(server, *(self.cold(server) + ["--no-preflight"]), n=1)
        self.assertEqual(self.report["settings"]["cold_path"], "command")
        self.assertRegex(self.report["settings"]["cold_command_sha256"], "^[0-9a-f]{64}$")
        self.assertNotIn("stand-in/restart", json.dumps(self.report) + self.text + self.notes)

    @unittest.skipUnless(os.name == "posix", "a script for a POSIX shell")
    def test_the_restart_script_of_the_guide(self):
        """It really ends and starts a process, here this file as a server."""
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            script = re.search(r"```sh\n(# Stops the server.*?)```", fh.read(), re.S).group(1)
        with open(os.path.join(self.dir, "restart.sh"), "w", encoding="utf-8") as fh:
            fh.write(script)
        free = StandIn("plain")
        port = free.server_address[1]
        free.server_close()
        for kind, code in (("reuses", 0), ("differs", 1)):
            with self.subTest(kind):
                line = "sh restart.sh '%s' -B '%s' plain %s %d" % (
                    sys.executable, os.path.join(HERE, "test_local_servers.py"), kind, port)
                home = os.getcwd()
                os.chdir(self.dir)
                try:
                    local_servers.run_program(local_servers.split_command(line), 60)
                    with open("server.pid", encoding="ascii") as fh:
                        first = int(fh.read())
                    for _ in range(200):        # until the first start answers
                        with contextlib.suppress(OSError):
                            local_servers.urllib.request.urlopen(free.url + "/v1/models").close()
                            break
                        time.sleep(0.05)
                    self.assertEqual(self.tool(free, "--cold-command", line, n=1), code, self.text)
                    with open("server.pid", encoding="ascii") as fh:
                        last = int(fh.read())
                    self.assertNotEqual(first, last)
                    with self.assertRaises(OSError):
                        os.kill(first, 0)
                finally:
                    with contextlib.suppress(OSError):
                        with open("server.pid", encoding="ascii") as fh:
                            os.kill(int(fh.read()), 15)
                        os.remove("server.pid")
                    os.chdir(home)

    def test_split_on_windows(self):
        with mock.patch.object(local_servers.os, "name", "nt"):
            self.assertEqual(local_servers.split_command(r'"C:\My Tools\restart.exe" --now "a b"'),
                             [r"C:\My Tools\restart.exe", "--now", "a b"])


class OptionTest(Case):
    def refused(self, *argv, runtime="openai-compatible", words=""):
        server = self.serve()
        self.assertEqual(self.tool(server, *argv, runtime=runtime), 2)
        self.assertIn(words, self.notes)
        self.assertEqual(server.paths, [])

    def test_wrong_options(self):
        for argv, runtime, words in (
                (["--unload-call", "lmstudio"], "ollama", "not for the runtime ollama"),
                (["--cold-command", "x"], "ollama", "not for the runtime ollama"),
                (["--unload-call", "lmstudio"], "ollama-openai", "already unloads"),
                (["--unload-call", "lmstudio", "--cold-command", "x"], "openai-compatible",
                 "not both"),
                (["--cold-command", "'open"], "openai-compatible", "not closed"),
                (["--cold-command", " "], "openai-compatible", "is empty"),
                (["--no-think"], "openai-compatible", "only for the runtime ollama"),
                (["--num-ctx", 99], "lemonade", "only for the runtime ollama"),
                (["--extra-body", "[1]"], "openai-compatible", "one JSON object"),
                (["--extra-body", '{"seed": 1, "stream": true}'], "openai-compatible",
                 "cannot set seed, stream"),
                (["--cold-timeout", "nan"], "openai-compatible", "invalid settings"),
                (["--key-env", "sk-not-a-name"], "openai-compatible", "not the key"),
                (["--key-env", "NOT_SET_ANYWHERE_1"], "openai-compatible", "is not set"),
                (["--preflight", "--no-preflight"], "openai-compatible", "not both")):
            with self.subTest(argv):
                self.refused(*argv, runtime=runtime, words=words)

    def test_the_cold_command_can_be_switched_off(self):
        with mock.patch.dict(os.environ, {"CACHECHECK_NO_COLD_COMMAND": "1"}):
            for option in ("--cold-command", "--cold-c"):
                self.refused(option, "x", words="is switched off here")

    def test_addresses(self):
        def check(url, allow=False, key=None):
            return local_servers.base_url(url, allow, key)

        for url in ("http://127.0.0.1:1", "http://localhost:1/", "http://[::1]:1",
                    "http://127.0.0.1:1/v1", "http://127.0.0.1:1/engines/v1/"):
            self.assertEqual(check(url), re.sub("(/v1)?/?$", "", url))
        for url in ("http://10.0.0.5:1", "http://example.com", "https://example.com/v1",
                    "http://0.0.0.0:1", "http://localhost.example.com", "http://127.0.0.1.nip.io"):
            with self.subTest(url):
                with self.assertRaisesRegex(ValueError, "is not on this computer"):
                    check(url)
                self.assertEqual(check(url, True), re.sub("/v1$", "", url))
        for url in ("nonsense", "ftp://127.0.0.1", "http://", "http://u:p@127.0.0.1", "http://[::1",
                    "http://127.0.0.1/?a=b"):
            with self.subTest(url), self.assertRaises(ValueError):
                check(url, True)
        with self.assertRaisesRegex(ValueError, "Use https"):
            check("http://10.0.0.5:1", True, KEY)
        self.assertEqual(check("https://10.0.0.5:1", True, KEY), "https://10.0.0.5:1")

    def test_a_remote_address_is_refused_by_the_command(self):
        for runtime in ("openai-compatible", "ollama-openai", "lemonade", "tabbyapi"):
            with self.subTest(runtime), mock.patch.object(
                    local_servers.OpenAICompatible, "_call") as call:
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as end:
                    local_runtime.main(["--runtime", runtime, "--model", "m", "--base-url",
                                        "http://192.0.2.1:9"])
                self.assertEqual(end.exception.code, 2)
                self.assertIn("--allow-remote", err.getvalue())
                call.assert_not_called()

    def test_no_server_at_the_address(self):
        server = StandIn("plain")
        server.server_close()
        for flags in ([], ["--preflight"], ["--no-text"]):
            self.assertEqual(self.tool(server, *flags), 2)
            self.assertIn("NO VERDICT. Cannot start: no complete reply from /v1/models "
                          "(ConnectionRefusedError). Is the server running", self.text)

    def test_a_redirect_is_not_followed(self):
        other, server = self.serve(), self.serve("lemonade")
        server.target = other.url + "/v1/chat/completions"
        server.chat = lambda body: (307, {})
        self.assertEqual(self.tool(server, runtime="lemonade"), 2)
        self.assertEqual(other.paths, [])

    def test_the_key_is_sent_and_never_shown(self):
        path = os.path.join(self.dir, "report.md")
        argv = ["--key-env", KEY_NAME, "--markdown", path, "--junit", path + ".xml"]
        with mock.patch.dict(os.environ, {KEY_NAME: KEY}):
            for kind in ("reuses", "differs", "differs-once", "broken", "wrong-key", "named"):
                for flags in ([], ["--preflight"], ["--no-preflight"], ["--no-text"]):
                    with self.subTest((kind, flags)):
                        server = self.serve("tabbyapi", kind if kind in KINDS else "reuses")
                        server.key = "another-key-000" if kind == "wrong-key" else KEY
                        if kind == "broken":
                            server.chat = lambda body: (500, {"error": "bad key " + KEY})
                        elif kind == "named":
                            server.patch = lambda reply: dict(
                                reply, model=KEY, choices=[dict(reply["choices"][0], message={
                                    "role": "assistant", "content": "it is " + KEY})])
                        self.tool(server, *(argv + flags), runtime="tabbyapi")
                        self.assertEqual(set(server.keys), {"Bearer " + KEY})
                        shown = self.text + self.notes
                        for name in os.listdir(self.dir):
                            with open(os.path.join(self.dir, name), encoding="utf-8") as fh:
                                shown += fh.read()
                            os.remove(os.path.join(self.dir, name))
                        self.assertNotIn("PLANTED", shown)
                        self.assertNotIn(KEY[-12:], shown)
            # A short key is one that this command could not keep out of the report.
            with mock.patch.dict(os.environ, {KEY_NAME: "short"}):
                self.refused("--key-env", KEY_NAME, words="is shorter than 8")

    def test_no_text(self):
        server = self.serve("lemonade", "differs")
        self.assertEqual(self.tool(server, "--no-text", runtime="lemonade"), 1)
        shown = self.text + self.notes + json.dumps(self.report)
        for word in ("words ok", "changed", "train leaves"):
            self.assertNotIn(word, shown)
        self.assertEqual(self.report["probes"][0]["second_test"]["cache_path"][0]["answer_sha256"],
                         self.report["probes"][0]["cache_path"][0]["answer_sha256"])
        server.chat = lambda body: (500, {"error": "cannot read " + body["messages"][0]["content"]})
        for flags in ([], ["--preflight"], ["--no-preflight"]):
            self.assertEqual(self.tool(server, "--no-text", *flags, runtime="lemonade"), 2)
            self.assertIn("HTTP 500", self.text)
            self.assertNotIn("train", self.text + self.notes + json.dumps(self.report))


class FilesTest(unittest.TestCase):
    def test_plain_files(self):
        for name in ("local_servers.py", "test_local_servers.py", "local_runtime.py", "LOCAL.md"):
            with self.subTest(name), open(os.path.join(HERE, name), "rb") as fh:
                text = fh.read().decode("ascii")
                self.assertNotIn("\r", text)
                if name.endswith(".py"):
                    ast.parse(text, feature_version=(3, 8))

    def test_the_guide_names_every_option_and_preset(self):
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            guide = fh.read()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            local_runtime.main(["--help"])
        for option in set(re.findall(r"--[a-z][a-z-]+", out.getvalue())) - {"--help"}:
            self.assertIn("`%s" % option, guide)
        for name in list(local_runtime.RUNTIMES) + list(local_servers.UNLOAD_CALLS):
            self.assertIn("`%s`" % name, guide)
        with open(os.path.join(HERE, "local_runtime.py"), encoding="utf-8") as fh:
            verdicts = set(re.findall(r'"(no_verdict_\w+)"', fh.read()))
        for verdict in verdicts:
            self.assertIn("`%s`" % verdict, guide)

    def test_the_example_of_the_first_check(self):
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            block = re.search(r"```\n(1\. Does.*?)```", fh.read(), re.S).group(1)
        server = ollama("no-signal")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(local_runtime.main(["--base-url", server.url, "--model",
                                                 test_local_runtime.TAG, "--preflight"]), 2)
        self.assertIn(block, out.getvalue())

    def test_the_table_of_servers(self):
        """Each row has a page and says that the server was not run, or links to the real run."""
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            guide = fh.read()
        rows = [line for line in guide.splitlines() if re.search(RUN + "$", line)]
        self.assertEqual(len(rows), 12)
        for name in ("LM Studio", "MLX LM", "LocalAI", "Jan", "KoboldCpp", "TabbyAPI", "llamafile",
                     "Docker Model Runner", "text-generation-webui", "Lemonade", "GPT4All",
                     "Ollama, its OpenAI-compatible API"):
            row = [r for r in rows if r.startswith("| %s" % name)]
            self.assertEqual(len(row), 1, name)
            self.assertRegex(row[0], r"\[\d+\]")

    def test_the_commands_of_the_table_are_accepted(self):
        with open(os.path.join(HERE, "LOCAL.md"), encoding="utf-8") as fh:
            guide = fh.read()
        lines = re.findall(r"`llm-cachecheck-local ([^`]*)` " + RUN + "$", guide, re.M)
        self.assertEqual(len(lines), 12)
        blocks = " ".join(re.findall(r"```sh\n(.*?)```", guide, re.S)).replace("\\\n", " ")
        lines += re.findall(r"^llm-cachecheck-local ([^#\n]*)", blocks, re.M)
        self.assertEqual(len(lines), 16)
        with mock.patch.dict(os.environ, {"NAME": KEY}):
            for line in lines:
                with self.subTest(line):
                    args, _ = local_runtime.parse(local_servers.shlex.split(line))
                    self.assertEqual(args.preflight, "--preflight" in line)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in SHAPES and sys.argv[2] in KINDS:
        shape, kind, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
        (ollama(kind, port) if shape == "ollama" else StandIn(shape, kind, port)).serve_forever()
    else:
        unittest.main()
