"""Tests for the local runtime command, against a fake Ollama server.

The fake follows the /api/chat, /api/ps, /api/tags and /api/version replies in
the Ollama documentation and source. No real server or model is used.
Run this file directly to serve one behaviour: test_local_runtime.py KIND PORT.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import cachecheck
import local_runtime

TAG = "fake-model:1b"
DIGEST = "ab" * 32
KINDS = ("reuses", "no-reuse", "no-signal", "differs")


class FakeOllama(ThreadingHTTPServer):
    """One loaded model at most. The words of a prompt are its tokens."""

    daemon_threads = True

    def __init__(self, kind, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.kind = kind
        self.loaded = None       # words held by the loaded process
        self.loads = 0
        self.bodies = []
        self.patch = {}          # fields to override in a generated reply
        self.tag_patch = {}      # fields to add to the /api/tags entry
        self.cut_reply = None    # number of the generated reply to cut short
        self.ignore_unload = False
        self.vram_by_load = None
        self.url = "http://127.0.0.1:%d" % self.server_address[1]

    def ps(self):
        if self.loaded is None:
            return []
        vram = self.vram_by_load(self.loads) if self.vram_by_load else 100
        return [{"name": TAG, "digest": DIGEST, "size": 100, "size_vram": vram,
                 "context_length": 4096}]

    def chat(self, body):
        if body["model"] != TAG:
            return 404, {"error": "model '%s' not found" % body["model"]}
        base = {"model": TAG, "done": True}
        if not body["messages"]:
            if not self.ignore_unload:
                self.loaded = None
            return 200, dict(base, message={"role": "assistant", "content": ""},
                             done_reason="unload")
        self.bodies.append(body)
        if self.loaded is None:
            self.loaded, self.loads = [], self.loads + 1
        prompt = [w for m in body["messages"] for w in m["content"].split()]
        cached = 0
        if self.kind != "no-reuse":
            for old, new in zip(self.loaded, prompt[:-1]):
                if old != new:
                    break
                cached += 1
        answer = ["answer", "to", str(len(prompt)), "words", "ok"]
        if self.kind == "differs" and cached:
            answer[-1] = "changed"
        # The last sampled token is never evaluated.
        self.loaded = prompt + answer[:-1]
        reply = dict(base, message={"role": "assistant", "content": " ".join(answer)},
                     done_reason="stop", prompt_eval_count=len(prompt),
                     prompt_eval_cached_count=cached, eval_count=len(answer),
                     prompt_eval_duration=1000000 * (len(prompt) - cached),
                     load_duration=5)
        if self.kind == "no-signal":
            del reply["prompt_eval_cached_count"]
        reply.update(self.patch)
        return 200, reply


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, cut=False):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw[:40] if cut else raw)

    def do_GET(self):
        self.reply(200, {"/api/version": {"version": "0.0.0-fake"},
                         "/api/tags": {"models": [
                             dict({"name": TAG, "digest": DIGEST}, **self.server.tag_patch)]},
                         "/api/ps": {"models": self.server.ps()}}[self.path])

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(size).decode())
        status, data = self.server.chat(body)
        cut = bool(body["messages"]) and len(self.server.bodies) == self.server.cut_reply
        self.reply(status, data, cut)

    def log_message(self, *args):
        pass


class LocalRuntimeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = os.path.join(tmp.name, "report.json")

    def serve(self, kind):
        server = FakeOllama(kind)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def run_tool(self, server, *extra):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = local_runtime.main(["--base-url", server.url, "--model", TAG,
                                       "--n", "3", "--out", self.out] + list(extra))
        report = None
        if os.path.exists(self.out):
            with open(self.out, encoding="utf-8") as fh:
                report = json.load(fh)
        return code, text.getvalue(), report

    def test_reusing_server_with_equal_answers(self):
        server = self.serve("reuses")
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["verdict"]), (0, "no_difference_detected"))
        self.assertEqual(report["summary"]["probes_valid"], 3)
        for r in report["probes"]:
            self.assertTrue(all(x["cached_tokens"] > 0 for x in r["cache_path"]))
            self.assertEqual(r["recompute_cached_tokens"], [0, 0])
        # Two fresh first turns and two cold second turns for each probe.
        self.assertEqual(server.loads, 12)
        self.assertIsNone(server.loaded)
        self.assertIn("mode: local (ollama)", text)
        self.assertNotIn("NO VERDICT", text)

    def test_server_without_reuse_gives_no_verdict(self):
        code, text, report = self.run_tool(self.serve("no-reuse"))
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_too_few_valid_probes"))
        self.assertEqual(report["summary"]["inconclusive_reasons"], {"cache hit too short": 3})
        self.assertIn("NO VERDICT", text)

    def test_server_without_signal_only_describes(self):
        code, text, report = self.run_tool(self.serve("no-signal"))
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_reuse_not_reported"))
        self.assertEqual(report["summary"]["probes_valid"], 0)
        self.assertEqual(report["observations"]["probes_repeatable"], 3)
        self.assertEqual(report["observations"]["probes_repeatable_and_different"], 0)
        self.assertIn("NO VERDICT", text)
        self.assertIn("not a pass", text)
        self.assertIn("Ollama reports this from version 0.33.3", text)
        self.assertNotIn("valid probes gave", text)
        # One line in place of three reasons. The report keeps all of them.
        end = text[text.index("NO VERDICT"):]
        self.assertEqual(end.count("lacks the count of reused prompt tokens"), 1)
        for key in ("cache hit not confirmed", "missing or invalid token counts",
                    "recompute path not confirmed"):
            self.assertNotIn(key, end)
            self.assertEqual(report["summary"]["inconclusive_reasons"][key], 3)

    def test_other_missing_counts_are_still_named(self):
        server = self.serve("no-signal")
        server.patch = {"eval_count": None}
        _, text, report = self.run_tool(server)
        self.assertEqual(report["verdict"], "no_verdict_reuse_not_reported")
        end = text[text.index("NO VERDICT"):]
        self.assertIn("lacks the count of reused prompt tokens", end)
        self.assertIn("missing or invalid token counts: 3", end)

    def test_help_states_the_real_runs(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), self.assertRaises(SystemExit):
            local_runtime.main(["--help"])
        words = " ".join(text.getvalue().split())
        self.assertIn("A verdict needs Ollama 0.33.3 or newer", words)
        self.assertIn("Ollama 0.32.6 gave no verdict", words)
        self.assertIn("Ollama 0.40.25 gave the verdict divergence", words)
        self.assertNotIn("supported", words)

    def test_signal_missing_and_answers_differ_is_still_no_verdict(self):
        server = self.serve("differs")
        server.patch = {"prompt_eval_cached_count": None}
        code, _, report = self.run_tool(server)
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_reuse_not_reported"))
        self.assertEqual(report["observations"]["probes_repeatable_and_different"], 3)

    def test_different_answers(self):
        code, text, report = self.run_tool(self.serve("differs"))
        self.assertEqual((code, report["verdict"]), (1, "divergence"))
        self.assertEqual(report["summary"]["probes_diverged"], 3)
        self.assertIn("DIFFERENT", text)

    def test_request_settings(self):
        server = self.serve("reuses")
        self.run_tool(server, "--n", "1", "--seed", "7", "--max-tokens", "9", "--no-think")
        self.assertEqual(len(server.bodies), 6)
        for body in server.bodies:
            self.assertEqual(body["options"], {
                "temperature": 0, "seed": 7, "num_predict": 9, "num_ctx": 4096,
                "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0})
            self.assertEqual([body[k] for k in ("stream", "truncate", "shift", "think")],
                             [False] * 4)

    def test_unload_that_does_not_happen_fails_the_probe(self):
        server = self.serve("reuses")
        server.loaded, server.ignore_unload = [], True
        with mock.patch.object(local_runtime.Ollama, "unload_wait", 0.1):
            code, text, report = self.run_tool(server, "--n", "1")
        self.assertEqual((code, report["summary"]["probes_failed"]), (2, 1))
        self.assertEqual(report["verdict"], "no_verdict_every_probe_failed")
        self.assertIn("still loaded", text)
        self.assertEqual(server.bodies, [])

    def test_changed_placement_gives_no_verdict(self):
        server = self.serve("differs")
        server.vram_by_load = lambda n: 100 if n < 6 else 50
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_setup_changed"))
        self.assertIn("GPU share", text)
        self.assertNotIn("server fingerprint", text + json.dumps(report))
        first = {"size": 100, "size_vram": 100, "context_length": 4096}
        self.assertEqual(report["setup_change"],
                         {"first": first, "changed": dict(first, size_vram=50)})
        self.assertIn("first setup: size 100, size_vram 100, context_length 4096", text)
        self.assertIn("changed setup: size 100, size_vram 50, context_length 4096", text)

    def test_warm_request_needs_a_loaded_model(self):
        args, _ = local_runtime.parse(["--model", TAG, "--base-url", self.serve("reuses").url])
        runtime = local_runtime.Ollama(args)
        runtime.describe()
        with self.assertRaisesRegex(cachecheck.RequestError, "not loaded before"):
            runtime.send([{"role": "user", "content": "hi"}], cold=False)

    def test_bad_replies_fail_the_probe(self):
        for patch in ({"done": False}, {"message": None},
                      {"message": {"role": "assistant", "content": 1}},
                      {"message": {"role": "assistant", "content": "", "tool_calls": [1]}}):
            with self.subTest(patch=patch):
                server = self.serve("reuses")
                server.patch = patch
                code, _, report = self.run_tool(server, "--n", "1")
                self.assertEqual((code, report["summary"]["probes_failed"]), (2, 1))

    def test_impossible_or_malformed_count_is_unknown(self):
        for value in (10 ** 6, -1, True, "4"):
            with self.subTest(value=value):
                server = self.serve("reuses")
                server.patch = {"prompt_eval_cached_count": value}
                code, _, report = self.run_tool(server, "--n", "1")
                self.assertEqual((code, report["verdict"]),
                                 (2, "no_verdict_reuse_not_reported"))

    def test_missing_model_and_missing_server(self):
        server = self.serve("reuses")
        code, text, report = self.run_tool(server, "--model", "other:1b")
        self.assertEqual((code, report), (2, None))
        self.assertIn("does not download", text)
        self.assertEqual(server.bodies, [])
        code, text, _ = self.run_tool(server, "--base-url", "http://127.0.0.1:1")
        self.assertEqual(code, 2)
        self.assertIn("NO VERDICT", text)

    def test_reply_cut_short_fails_one_probe(self):
        server = self.serve("reuses")
        server.cut_reply = 3
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_too_few_valid_probes"))
        self.assertEqual((report["summary"]["probes_failed"],
                          report["summary"]["probes_valid"]), (1, 2))
        self.assertIn("no complete reply from /api/chat", text)

    def test_bad_url_gives_no_verdict(self):
        for url in ("nonsense", "http://127.0.0.1:port"):
            with self.subTest(url=url):
                code, text, _ = self.run_tool(self.serve("reuses"), "--base-url", url)
                self.assertEqual(code, 2)
                self.assertIn("Cannot start", text)

    def test_report_path_is_checked_before_any_load(self):
        server = self.serve("differs")
        blocker = self.out + ".file"
        with open(blocker, "w", encoding="utf-8"):
            pass
        for out in (os.path.join(blocker, "report.json"), os.path.dirname(self.out)):
            with self.subTest(out=out):
                code, text, _ = self.run_tool(server, "--out", out)
                self.assertEqual(code, 2)
                self.assertIn("Cannot write the report", text)
        self.assertEqual((server.loads, server.bodies), (0, []))

    def test_path_check_keeps_an_old_report_and_leaves_no_new_file(self):
        local_runtime.check_out(self.out)
        self.assertFalse(os.path.exists(self.out))
        with open(self.out, "w", encoding="utf-8") as fh:
            fh.write("old")
        local_runtime.check_out(self.out)
        with open(self.out, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "old")

    def test_report_that_fails_to_write_at_the_end_gives_no_verdict(self):
        server, text = self.serve("differs"), io.StringIO()
        with mock.patch.object(local_runtime.json, "dump", side_effect=OSError("disk full")), \
                contextlib.redirect_stdout(text):
            code = local_runtime.main(["--base-url", server.url, "--model", TAG,
                                       "--n", "1", "--out", self.out])
        self.assertEqual(code, 2)
        self.assertIn("NO VERDICT. The report could not be written: disk full", text.getvalue())

    def test_unexpected_error_does_not_exit_1(self):
        err = io.StringIO()
        with mock.patch.object(local_runtime, "judge", side_effect=KeyError("bug")), \
                contextlib.redirect_stderr(err):
            code, _, _ = self.run_tool(self.serve("reuses"), "--n", "1")
        self.assertEqual(code, 2)
        self.assertIn("KeyError", err.getvalue())
        self.assertIn("NO VERDICT", err.getvalue())

    def test_remote_tag_is_rejected_before_any_conversation(self):
        for key in ("remote_model", "remote_host"):
            with self.subTest(key=key):
                server = self.serve("reuses")
                server.tag_patch = {key: "x"}
                code, text, report = self.run_tool(server)
                self.assertEqual((code, report), (2, None))
                self.assertIn("remote model", text)
                self.assertEqual(server.bodies, [])

    def test_remote_reply_stops_the_run(self):
        server = self.serve("reuses")
        server.patch = {"remote_host": "x"}
        code, text, _ = self.run_tool(server)
        self.assertEqual(code, 2)
        self.assertIn("NO VERDICT. Stopped at probe 1", text)
        self.assertEqual(len(server.bodies), 1)

    def test_thinking_text_prints_the_option(self):
        server = self.serve("reuses")
        self.assertNotIn("--no-think", self.run_tool(server, "--n", "1")[1])
        server.patch = {"message": {"role": "assistant", "content": "a", "thinking": "b"}}
        self.assertIn("--no-think", self.run_tool(server, "--n", "1")[1])

    def test_imported_module_is_not_changed(self):
        before = dict(vars(cachecheck))
        self.run_tool(self.serve("reuses"), "--n", "1")
        self.assertEqual(before, dict(vars(cachecheck)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in KINDS:
        FakeOllama(sys.argv[1], int(sys.argv[2])).serve_forever()
    else:
        unittest.main()
