"""Tests for the local runtime command, against a fake Ollama server.

The fake follows the /api/chat, /api/ps, /api/tags and /api/version replies in
the Ollama documentation and source. No real server or model is used.
Run this file directly to serve one behaviour: test_local_runtime.py KIND PORT.
"""

import contextlib
import io
import json
import os
import subprocess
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
        self.stalled = None      # number of the POST request that gets half of an error reply
        self.posts = 0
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
        self.server.posts += 1
        if self.server.posts == self.server.stalled:
            self.send_response(500)
            self.send_header("Content-Length", "200")
            self.end_headers()
            self.wfile.write(b"half of an")
            self.rfile.read(1)      # until the client gives up
            return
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
        self.assertNotIn("answers differed with the cache", text)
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

    def test_another_server_version_at_the_end_gives_no_verdict(self):
        for versions, expected in ((["1", "1"], (0, "no_difference_detected")),
                                   (["1", "2"], (2, "no_verdict_setup_changed"))):
            server, real = self.serve("reuses"), local_runtime.http_json

            def http_json(url, *args):
                data = real(url, *args)
                return {"version": versions.pop(0)} if url.endswith("/api/version") else data
            with mock.patch.object(local_runtime, "http_json", http_json):
                code, text, report = self.run_tool(server)
            self.assertEqual((code, report["verdict"], versions), expected + ([],))
            if code:
                self.assertEqual(report["setup_change"], {"first": {"version": "1"}, "changed": {"version": "2"}})
                self.assertIn("NO VERDICT. The server version, loaded size", text)
                self.assertIn("changed setup: version 2", text)

    def test_loaded_context_length_that_was_not_asked_for_is_named(self):
        server = self.serve("reuses")
        self.assertNotIn("context length", self.run_tool(server)[1])
        _, text, report = self.run_tool(server, "--num-ctx", "8192")
        self.assertIn("\nThe server loaded the model with context length 4096, not 8192 as asked with "
                      "--num-ctx.\n", text)
        self.assertEqual(report["loaded"], {"size": 100, "size_vram": 100, "context_length": 4096})

    def test_impossible_counts_are_not_called_missing(self):
        server = self.serve("reuses")
        server.patch = {"prompt_eval_cached_count": 10 ** 6}
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_reuse_not_reported"))
        self.assertIn("gave numbers of reused prompt tokens that cannot be right (field "
                      "prompt_eval_cached_count), for example 1000000.", text)
        self.assertNotIn("version 0.33.3", text)
        self.assertNotIn("No reply said", text)
        first = report["probes"][0]["turn1"][0]
        self.assertEqual((first["cached_tokens"], first["rejected_cached_tokens"]), (None, 10 ** 6))

    def test_a_reason_counts_once_per_probe(self):
        server = self.serve("reuses")
        for number, count in ((2, 2), (4, 1)):      # both warm requests of the first probe
            self.patch_reply(server, number, prompt_eval_cached_count=count)
        _, text, report = self.run_tool(server)
        self.assertEqual(report["summary"]["probes_valid"], 2, text)
        self.assertEqual(report["summary"]["inconclusive_reasons"], {"cache hit too short": 1})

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

    def test_error_reply_that_stalls_costs_one_probe_at_most(self):
        whole = self.serve("reuses")
        self.assertEqual(self.run_tool(whole)[0], 0)
        for number, failed in ((3, 1), (whole.posts, 0)):   # the last request is the unload at the end
            with self.subTest(number=number):
                server = self.serve("reuses")
                server.stalled = number
                code, text, report = self.run_tool(server, "--timeout", "2")
                self.assertEqual(report["summary"]["probes_failed"], failed)
                self.assertEqual((code, report["summary"]["probes_valid"]), (2 if failed else 0, 3 - failed))
                self.assertIn("no complete reply from /api/chat" if failed else
                              "Could not unload the model at the end of the run.", text)

    def test_no_proxy_gets_the_conversations(self):
        server = self.serve("reuses")
        # Nothing listens on port 9 of this computer, so a request to this proxy would fail.
        proxy = dict.fromkeys(("http_proxy", "HTTP_PROXY", "all_proxy"), "http://127.0.0.1:9")
        with mock.patch.dict(os.environ, proxy):
            for name in ("no_proxy", "NO_PROXY"):
                os.environ.pop(name, None)
            self.assertEqual(self.run_tool(server, "--n", "1")[0], 0)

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

    def write(self, path, text):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return text

    def read(self, path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def refused(self, *argv):
        """Exit 2 with one line, before the first request."""
        text = io.StringIO()
        with mock.patch.object(local_runtime, "http_json") as sent, contextlib.redirect_stdout(text):
            code = local_runtime.main(["--model", TAG] + list(argv))
        self.assertEqual((code, sent.call_count), (2, 0))
        line, end = text.getvalue().split("\n")
        self.assertTrue(line.startswith("NO VERDICT. Cannot write the report: "), line)
        return line

    def test_report_never_replaces_the_probes(self):
        folder = os.path.dirname(self.out)
        probes = os.path.join(folder, "probes.jsonl")
        text = self.write(probes, '{"turn1": "One word please", "turn2": "Again."}\n')
        link, back, hard = (os.path.join(folder, name) for name in ("link", "back", "hard"))
        os.symlink(probes, link)
        os.symlink("probes.jsonl", back)
        os.link(probes, hard)
        pairs = [(probes, probes), (os.path.join(folder, ".", "probes.jsonl"), probes),
                 (os.path.join(folder, "new", "..", "probes.jsonl"), probes),
                 (os.path.relpath(probes), probes), (link, probes), (probes, back), (link, back),
                 (hard, probes), (probes, hard)]
        if os.path.exists(probes.upper()):      # this file system ignores case
            pairs.append((os.path.join(folder, "PROBES.jsonl"), probes))
        for out, given in pairs:
            with self.subTest(out=out, probes=given):
                line = self.refused("--out", out, "--probes", given)
                self.assertIn("--out is the same file as --probes: " + out, line)
                self.assertEqual(self.read(probes), text)
        self.assertFalse(os.path.exists(os.path.join(folder, "new")))

    def test_no_new_folder_if_the_server_does_not_answer(self):
        folder = os.path.join(os.path.dirname(self.out), "new")
        text = io.StringIO()
        failure = cachecheck.RequestError("connection refused")
        with mock.patch.object(local_runtime, "http_json", side_effect=failure), \
                contextlib.redirect_stdout(text):
            code = local_runtime.main(["--model", TAG, "--out", os.path.join(folder, "r.json")])
        self.assertEqual((code, text.getvalue()),
                         (2, "NO VERDICT. Cannot start: connection refused\n"))
        self.assertFalse(os.path.exists(folder))
        self.out = os.path.join(folder, "r.json")
        self.assertEqual(self.run_tool(self.serve("reuses"), "--n", "1")[0], 0)

    def test_report_replaces_only_an_earlier_report(self):
        server = self.serve("reuses")
        for text in ("notes\n", "{}", '{"command": "llm-cachecheck-local"}', "[" * 100000):
            self.write(self.out, text)
            line = self.refused("--out", self.out)
            self.assertIn(self.out + " exists and is not an earlier report", line)
            self.assertEqual(self.read(self.out), text)
        self.write(self.out, "")
        self.assertEqual(self.run_tool(server)[0], 0)
        first = self.read(self.out)
        code, _, report = self.run_tool(server, "--n", "1")
        self.assertEqual((code, report["summary"]["probes_planned"]), (0, 1))
        # Two reports in one file are the user's own collection.
        self.write(self.out, first + "\n" + first)
        self.refused("--out", self.out)
        os.remove(self.out)
        self.assertEqual(self.run_tool(server, "--n", "1", "--out", os.devnull)[0], 0)

    @unittest.skipUnless(os.path.exists("/dev/stdout"), "needs /dev/stdout")
    def test_report_on_the_screen(self):
        server = self.serve("reuses")
        self.write(self.out, "mine\n")
        with open(self.out, "a", encoding="utf-8") as screen:
            code = subprocess.call([sys.executable, "-B", local_runtime.__file__, "--base-url", server.url,
                                    "--model", TAG, "--n", "1", "--out", "/dev/stdout"], stdout=screen)
        text = self.read(self.out)
        self.assertEqual(code, 0)
        self.assertTrue(text.startswith("mine\nollama 0.0.0-fake"), text[:80])
        self.assertIn('"verdict": "no_difference_detected"', text)

    @unittest.skipUnless(os.path.exists("/bin/sh"), "needs /bin/sh")
    def test_closed_screen(self):
        """An open file can then have the number of the screen, also the report itself."""
        server = self.serve("reuses")
        for closed in (">&-", "<&- >&-", "<&- >&- 2>&-"):
            with self.subTest(closed=closed):
                command = ["/bin/sh", "-c", 'exec "$@" ' + closed, "sh", sys.executable, "-B",
                           local_runtime.__file__, "--base-url", server.url, "--model", TAG,
                           "--n", "1", "--out", self.out]
                text, sent = self.write(self.out, '{"mine": 1}\n'), len(server.bodies)
                self.assertEqual(subprocess.call(command), 2)
                self.assertEqual((self.read(self.out), len(server.bodies)), (text, sent))
                os.remove(self.out)
                self.run_tool(server)       # an earlier report, with three probes
                self.assertEqual(subprocess.call(command), 0)
                self.assertEqual(len(json.loads(self.read(self.out))["probes"]), 1)

    def test_file_that_appears_during_the_run_is_kept(self):
        server = self.serve("reuses")
        real, text = server.chat, io.StringIO()

        def chat(body):
            self.write(self.out, "mine")
            return real(body)
        server.chat = chat
        with contextlib.redirect_stdout(text):
            code = local_runtime.main(["--base-url", server.url, "--model", TAG,
                                       "--n", "1", "--out", self.out])
        self.assertEqual((code, self.read(self.out)), (2, "mine"))
        self.assertIn("The report could not get its name: " + self.out, text.getvalue())
        # The answers of the run are not lost.
        new = text.getvalue().split("The new report is complete, in ")[1].split("\n")[0]
        self.assertEqual(len(json.loads(self.read(new))["probes"]), 1)

    def test_file_that_appears_at_the_last_moment_is_kept(self):
        server, real = self.serve("reuses"), os.link

        def link(new, target):
            self.write(target, "mine")
            return real(new, target)
        with mock.patch.object(local_runtime.os, "link", link):
            code, text, _ = self.run_tool(server, "--n", "1", "--out", self.out + "2")
        self.assertEqual((code, self.read(self.out + "2")), (2, "mine"))
        self.assertIn("appeared during the run", text)

    def test_an_earlier_report_stays_until_the_new_one_is_complete(self):
        server, real = self.serve("reuses"), json.dump
        self.run_tool(server)
        first, others = self.read(self.out), os.listdir(os.path.dirname(self.out))

        def cut(report, fh, **options):
            fh.write(json.dumps(report)[:5000])
            fh.flush()
            raise problem
        for problem in (OSError(28, "No space left on device"), KeyboardInterrupt()):
            with self.subTest(problem=problem), mock.patch.object(local_runtime.json, "dump", cut):
                if isinstance(problem, OSError):
                    code, text, _ = self.run_tool(server, "--n", "1")
                    self.assertEqual(code, 2)
                    self.assertIn("An earlier one was not changed", text)
                else:
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_tool(server, "--n", "1")
            self.assertEqual(self.read(self.out), first)
            self.assertEqual(os.listdir(os.path.dirname(self.out)), others)
        os.chmod(self.out, 0o600)
        self.assertEqual(self.run_tool(server, "--n", "1")[0], 0)       # and it does not block the next run
        self.assertEqual(os.stat(self.out).st_mode & 0o777, 0o600)
        self.assertEqual(os.listdir(os.path.dirname(self.out)), others)

    @unittest.skipUnless(os.path.exists("/bin/sh"), "needs /bin/sh")
    def test_report_in_the_file_of_the_screen(self):
        server = self.serve("reuses")
        for out, end in ((self.out, '> "$0"'), ("/dev/stdout", '> "$0"'), (self.out, '>> "$0"')):
            with self.subTest(out=out, end=end):
                if os.path.exists(self.out):
                    os.remove(self.out)
                command = ["/bin/sh", "-c", 'exec "$@" ' + end, self.out, sys.executable, "-B",
                           local_runtime.__file__, "--base-url", server.url, "--model", TAG, "--n", "1", "--out", out]
                self.assertEqual(subprocess.call(command), 0)
                text = self.read(self.out)
                self.assertTrue(text.startswith("ollama 0.0.0-fake"), text[:80])
                report, end = json.JSONDecoder().raw_decode(text, text.index("{\n"))
                self.assertEqual((report["verdict"], len(report["probes"])), ("no_difference_detected", 1))
                self.assertIn("Report written to", text[end:])

    def test_path_check_keeps_a_link_to_a_file_that_is_not_there(self):
        target = self.out + ".target"
        os.symlink(target, self.out)
        local_runtime.check_out(self.out)
        self.assertTrue(os.path.islink(self.out))
        self.assertFalse(os.path.exists(target))
        self.assertEqual(self.run_tool(self.serve("reuses"), "--n", "1")[0], 0)
        self.assertTrue(os.path.islink(self.out))

    def patch_reply(self, server, number, **fields):
        """Change one generated reply. A probe has six: 1 to 4 are two warm pairs, 5 and 6 cold."""
        real = server.chat

        def chat(body):
            status, reply = real(body)
            if body["messages"] and len(server.bodies) == number:
                reply.update(fields)
            return status, reply
        server.chat = chat

    def test_another_model_on_one_turn_gives_no_verdict(self):
        for kind, number in (("reuses", 2), ("reuses", 5), ("reuses", 1), ("differs", 5)):
            with self.subTest(kind=kind, reply=number):
                server = self.serve(kind)
                self.patch_reply(server, number, model="other-model:2b")
                code, text, report = self.run_tool(server, "--n", "10")
                self.assertEqual((code, report["verdict"]), (2, "no_verdict_other_model"))
                self.assertEqual(report["summary"]["probes_valid"], 9)
                self.assertEqual(report["summary"]["inconclusive_reasons"],
                                 {"a reply named another model": 1})
                self.assertFalse(report["probes"][0]["valid"])
                self.assertIn("a reply named another model: 'other-model:2b'", text)
                self.assertIn("NO VERDICT. A reply of the server named another model", text)

    def test_block_for_sharing_names_a_verdict_that_its_counts_hide(self):
        end = "\n-------------------------------\n"
        other, changed = self.serve("reuses"), self.serve("reuses")
        self.patch_reply(other, 1, model="other-model:2b")
        changed.vram_by_load = lambda loads: 100 if loads < 3 else 60
        for server, verdict in ((other, "no_verdict_other_model"),
                                (changed, "no_verdict_setup_changed")):
            code, text, report = self.run_tool(server, "--n", "10")
            self.assertEqual((code, report["verdict"]), (2, verdict))
            self.assertIn(", hit check: on\nverdict: " + verdict + end, text)
        short = self.serve("reuses")        # 4 of 10 probes are not valid
        for probe in range(4):
            for number in (2, 4):
                self.patch_reply(short, 6 * probe + number, prompt_eval_cached_count=1)
        code, text, report = self.run_tool(short, "--n", "10")
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 6), text)
        self.assertIn("6 valid, 0 differed", text)
        self.assertIn(", hit check: on\nverdict: no_verdict_too_few_valid_probes" + end, text)
        for kind in KINDS:
            code, text, _ = self.run_tool(self.serve(kind))
            self.assertEqual(text.count("\nverdict: "), 2 if code == 2 else 1)

    def test_another_model_in_the_reply_to_an_unload(self):
        server = self.serve("reuses")
        real = server.chat

        def chat(body):
            status, reply = real(body)
            return status, reply if body["messages"] else dict(reply, model="other-model:2b")
        server.chat = chat
        code, _, report = self.run_tool(server, "--n", "1")
        self.assertEqual((code, report["verdict"]), (2, "no_verdict_other_model"))

    def test_other_spellings_of_the_same_model(self):
        for tag, name in (("fake-model", "fake-model"), ("fake-model", "fake-model:latest"),
                          ("fake-model:latest", "fake-model"), ("hf.co/a/fake:Q4", "hf.co/a/fake:Q4"),
                          ("fake-model:1b", "registry.ollama.ai/library/fake-model:1b"),
                          ("fake-model:1b", None), ("fake-model:1b", "")):
            with self.subTest(tag=tag, name=name), mock.patch.dict(globals(), TAG=tag):
                server = self.serve("reuses")
                server.tag_patch = {"name": tag if ":" in tag else tag + ":latest"}
                server.patch = {"model": name}
                code, _, report = self.run_tool(server, "--n", "1")
                self.assertEqual((code, report["verdict"]), (0, "no_difference_detected"))
        for name in ("fake-model", "fake-model:1b-q4", "a/fake-model:1b", 1):
            with self.subTest(name=name):
                server = self.serve("reuses")
                server.patch = {"model": name}
                self.assertEqual(self.run_tool(server, "--n", "1")[0], 2)

    def test_answers_cut_at_the_limit_are_named(self):
        server = self.serve("reuses")
        self.assertNotIn("Note:", self.run_tool(server)[1])
        for number in (2, 4, 5, 6):     # every second turn of the first probe
            self.patch_reply(server, len(server.bodies) + number, done_reason="length")
        code, text, _ = self.run_tool(server)
        self.assertEqual(code, 0)
        self.assertIn("\nNote: 1 of 3 probes had answers that were cut, at --max-tokens or at the "
                      "context length. Only the text up to the cut was compared.\n", text)

    def test_imported_module_is_not_changed(self):
        before = dict(vars(cachecheck))
        self.run_tool(self.serve("reuses"), "--n", "1")
        self.assertEqual(before, dict(vars(cachecheck)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in KINDS:
        FakeOllama(sys.argv[1], int(sys.argv[2])).serve_forever()
    else:
        unittest.main()
