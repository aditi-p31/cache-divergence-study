"""Tests for what a first-time user of the local and the hosted command runs into.

Every server here is a stand-in. No real server, model or provider is used. The two texts about
the context length are the ones that two real servers sent on 2026-12-22. LOCAL.md names them.
"""

import ast
import contextlib
import glob
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import unittest
import xml.etree.ElementTree as ElementTree
from unittest import mock

import ci_report
import hosted
import local_runtime
import test_ci
import test_hosted
import test_local_runtime
import test_local_servers

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_GUIDE = "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/LOCAL.md"
MODEL, TAG = test_local_servers.MODEL, test_local_runtime.TAG
OLLAMA_TEXT = ("the prompt is longer than the context length currently available to the model; "
               "shorten the prompt, adjust the context length in settings, or use a model with a "
               "longer context length")


def llama_text(prompt, context):
    return {"error": {"code": 400, "message": "request (%d tokens) exceeds the available context "
                      "size (%d tokens), try increasing it" % (prompt, context),
                      "type": "exceed_context_size_error", "n_prompt_tokens": prompt,
                      "n_ctx": context}}


class Case(test_local_servers.Case):
    def setUp(self):
        super().setUp()
        self.schema = json.loads(test_ci.read(os.path.join(
            HERE, "examples", "ci", "local-report.schema.json")))

    def native(self, server, *argv, n=3):
        return self.tool(server, *argv, runtime="ollama", n=n)

    def files(self):
        return ["--markdown", os.path.join(self.dir, "r.md"), "--junit",
                os.path.join(self.dir, "r.xml")]

    def markdown(self):
        return test_ci.read(os.path.join(self.dir, "r.md"))

    def cases(self):
        """The tags in the JUnit file, passed for a case without one."""
        root = ElementTree.parse(os.path.join(self.dir, "r.xml")).getroot()
        return [case[0].tag if len(case) else "passed" for case in root.iter("testcase")]

    def good_report(self):
        self.assertEqual(test_ci.problems(self.report, self.schema), [])

    def block(self):
        return self.text.split("---- llm-cachecheck result ----")[1].split("\n------")[0]

    def quiet(self, server, after, act=None):
        """Do act() in place of the answer to every request from chat number after + 1 on.

        Without act the server ends at that request, and nothing answers any more."""
        server.seen, handle, chat = 0, server.finish_request, server.chat
        server.handle_error = lambda *_: None

        def stop():
            server.shutdown()
            server.server_close()

        def counted(body):
            if not body["messages"]:
                return chat(body)
            server.seen += 1
            if server.seen > after:
                act()
                raise ConnectionError
            return chat(body)

        def finish(request, address):
            if server.seen > after:
                act()
            else:
                handle(request, address)

        act = act or stop
        server.chat, server.finish_request = counted, finish
        return server


class AddressTest(Case):
    """P2 (W4)."""

    def test_nothing_answers(self):
        port = test_local_servers.StandIn("plain")
        port.server_close()
        for runtime, model in (("ollama", TAG), ("ollama-openai", TAG)):
            for argv in ([], ["--preflight"]):
                with self.subTest((runtime, argv)):
                    port.url = "http://user:secret-word@" + port.url.split("//")[1].split("@")[-1]
                    if runtime != "ollama":
                        port.url = port.url.replace("user:secret-word@", "")
                    self.assertEqual(self.tool(port, *argv, runtime=runtime), 2)
                    self.assertIn("NO VERDICT. Cannot start: ", self.text)
                    self.assertIn("Nothing answers at http://127.0.0.1:%d. Is Ollama running there? "
                                  "Start it, or give the address of your server with --base-url."
                                  % port.server_address[1], self.text)
                    self.assertNotIn("secret-word", self.text)

    def test_an_address_without_http(self):
        server = self.serve("ollama")
        for url in ("127.0.0.1:11434", "localhost:11434", "nonsense", "http://", "http://[x"):
            with self.subTest(url):
                server.url = url
                self.assertEqual(self.native(server), 2)
                self.assertIn("NO VERDICT. Cannot start: ", self.text)
                self.assertIn("\n--base-url must start with http:// or https:// and name a host.\n",
                              self.text)
                self.assertNotIn("Nothing answers", self.text)

    def test_the_action_shows_it(self):
        script = test_ci.load("run_action_locally")
        code, log, outputs, _ = script.run(
            {"mode": "local", "model": "x", "base-url": "http://127.0.0.1:9"},
            dict(os.environ, RUNNER_TEMP=self.dir))
        self.assertEqual((code, outputs["outcome"]), (0, "inconclusive"))
        self.assertIn("Is Ollama running there?", log)

    def test_an_answer_with_an_error_is_an_answer(self):
        server = self.serve("ollama")
        server.tag_patch = {"name": "other"}
        self.assertEqual(self.native(server), 2)
        self.assertIn("no model with this exact tag", self.text)
        self.assertNotIn("Nothing answers", self.text)


class BlockTest(Case):
    """P3 (W5, V1)."""

    def test_cut_answers(self):
        server = self.serve("ollama")
        server.patch = {"done_reason": "length"}
        self.assertEqual(self.native(server, *self.files()), 0)
        words = ("3 of 3 probes had answers that were cut, at --max-tokens or at the context "
                 "length. Only the text up to the cut was compared.")
        self.assertIn("\nNote: %s\n" % words, self.text)
        self.assertTrue(self.block().endswith("\ncut answers: " + words))
        self.assertIn("\nNote: %s\n" % words, self.markdown())
        self.assertEqual(self.native(self.serve("ollama"), *self.files()), 0)
        self.assertNotIn("answers that were cut", self.text + self.markdown())

    def test_the_block_has_the_verdict_if_there_is_none(self):
        for kind, code, name in (("reuses", 0, "no_difference_detected"),
                                 ("differs", 1, "divergence"),
                                 ("differs-once", 2, "no_verdict_difference_not_confirmed"),
                                 ("no-reuse", 2, "no_verdict_too_few_valid_probes"),
                                 ("no-signal", 2, "no_verdict_reuse_not_reported")):
            with self.subTest(kind):
                self.assertEqual(self.native(self.serve("ollama", kind), "--no-preflight"), code)
                self.assertIn("\nverdict: %s (exit %d)\n" % (name, code), self.text)
                self.assertEqual(self.block().endswith("\nverdict: " + name), code == 2)
                self.assertEqual("verdict" in self.block(), code == 2)
                self.assertEqual("differed once, not confirmed: 3" in self.block(),
                                 kind == "differs-once")


class ModelNameTest(Case):
    """P4 (W6)."""

    def ask(self, server, listed, model=None):
        answer = server.answer

        def other(method, path, body, key):
            if path == "/v1/models":
                return listed if isinstance(listed, tuple) else (200, {
                    "data": [{"id": name} for name in listed]})
            return answer(method, path, body, key)
        server.answer = other
        return self.tool(server, *(self.cold(server) + self.files()
                                   + (["--model", model] if model else [])))

    def test_the_replies_name_another_model(self):
        """This gives no verdict, also if every answer is the same."""
        self.assertEqual(self.ask(self.serve(), [MODEL], "nope"), 2)
        self.assertEqual((self.report["verdict"], self.report["preflight"]["problem"]),
                         ("no_verdict_first_check_failed", "other_model"))
        self.assertIn("--model made-up/model. Or give the model another name where the server is "
                      "started. llama-server takes one with --alias.", self.report["next_step"])
        server = self.serve()
        self.assertEqual(self.tool(server, "--model", "nope", "--no-preflight", *self.cold(server),
                                   *self.files()), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_other_model")
        self.assertIn("NO VERDICT. A reply of the server named another model than the one asked "
                      "for.\nWhat to do next: ", self.text)
        self.assertIn("probe  1/2: inconclusive (a reply named another model: 'made-up/model')",
                      self.text)
        self.assertEqual(self.report["summary"]["probes_valid"], 0)
        self.assertTrue(self.block().endswith("\nverdict: no_verdict_other_model"))
        self.assertEqual((self.report["model"], self.report["server"]["model_reported_not_checked"]),
                         ("nope", MODEL))
        self.assertEqual(self.notes.count("Warning: --model is nope, but the replies name the "
                                          "model made-up/model (reported by the server, not "
                                          "checked)."), 1)
        self.assertEqual(self.notes.count("Warning: the server does not list the model nope. It "
                                          "lists: made-up/model. "), 1)
        self.assertIn("\nmodel: nope\n", self.block())
        self.assertIn("\nmodel in the replies: made-up/model (reported by the server, not checked)",
                      self.block())
        self.assertIn("| Model in the replies | made-up/model (reported", self.markdown())
        self.good_report()

    def test_at_most_five_names(self):
        self.assertEqual(self.ask(self.serve(), list("abcdefg")), 0)
        self.assertIn("It lists: a, b, c, d, e and 2 more. The run goes on", self.notes)

    def test_no_false_alarm(self):
        for listed in ([MODEL, "x"], [], (404, {}), (200, b"no json"), (200, []),
                       (200, {"data": None}), (200, {"data": [1]}), (200, {"data": [{"id": 5}]})):
            with self.subTest(listed):
                self.assertEqual(self.ask(self.serve(), listed), 0)
                self.assertNotIn("Warning", self.notes)
                self.assertNotIn("model in the replies", self.text)
        server = self.serve("ollama")
        self.assertEqual(self.tool(server, runtime="ollama-openai"), 0)
        self.assertNotIn("Warning", self.notes)
        self.assertEqual(self.report["server"]["model_reported_not_checked"], TAG)


class PathTest(Case):
    """A path never reaches the screen or a file, from the server or from --model.

    llama-server b10434 without --alias did this on 2026-12-22: the list and every reply had the
    full path of the model file."""

    PATHS = ("/Users/someone/models/x.gguf", "C:\\models\\x.gguf", "~/models/x.gguf",
             "\\\\host\\share\\x.gguf", "/Users/someone/my models/x.gguf/",
             "file:///Users/someone/models/x.gguf", "C:/Users\\someone/models/x.gguf",
             "../models/x.gguf")
    WORDS = "x.gguf (from a path, only the file name is kept)"

    def named(self, listed, replied, shape="plain", kind="reuses"):
        """A stand-in with these names in its list and in its replies. None: as usual."""
        server = self.serve(shape, kind)
        answer, server.asked = server.answer, set()

        def other(method, path, body, key):
            if path == "/v1/models" and listed is not None:
                return 200, {"data": [{"id": name} for name in listed]}
            if path == "/v1/chat/completions":
                server.asked.add(body["model"])
            return answer(method, path, body, key)
        server.answer = other
        if replied is not None:
            server.patch = lambda reply: dict(reply, model=replied)
        return server

    def private(self, *more):
        everything = self.text + self.notes
        for name in ("report.json", "r.md", "r.xml"):
            path = os.path.join(self.dir, name)
            if os.path.exists(path):
                everything += test_ci.read(path)
        everything = everything.replace(self.dir, "")
        for word in ("someone", "models/", "models\\", "my models", "host\\", "share") + more:
            for line in everything.replace("/v1/models", "").splitlines():
                self.assertNotIn(word, line)

    def test_the_server_names_a_path(self):
        """Another name in --model gives no verdict. The name to use is shown without the path."""
        for path in self.PATHS:
            for more in ([], ["--no-text"]):
                with self.subTest((path, more)):
                    server = self.named([path], path)
                    argv = self.cold(server) + self.files() + more
                    self.assertEqual(self.tool(server, "--model", "mine", *argv, n=1), 2, self.text)
                    self.private()
                    self.assertIn("use its name: --model x.gguf. Or", self.report["next_step"])
                    argv.append("--no-preflight")
                    self.assertEqual(self.tool(server, "--model", "mine", *argv, n=1), 2, self.text)
                    self.assertEqual(self.report["verdict"], "no_verdict_other_model")
                    self.private()
                    self.assertEqual(server.asked, {"mine"})
                    self.assertIn("does not list the model mine. It lists: %s. The" % self.WORDS,
                                  self.notes)
                    self.assertIn("--model is mine, but the replies name the model %s (reported by "
                                  "the server, not checked)." % self.WORDS, self.notes)
                    self.assertIn("\nmodel in the replies: %s (reported" % self.WORDS, self.block())
                    self.assertIn("| Model in the replies | %s (reported" % self.WORDS,
                                  self.markdown())
                    self.assertEqual((self.report["server"]["model_reported_not_checked"],
                                      self.report["server"]["model_reported_was_path"],
                                      self.report["model_was_path"]), ("x.gguf", True, False))
                    self.good_report()

    def test_model_is_a_path(self):
        for path in self.PATHS:
            for listed, replied, code in (([path], path, 0), (["x.gguf"], "x.gguf", 0),
                                          ([], None, 2)):       # None: made-up/model
                with self.subTest((path, replied)):
                    server = self.named(listed, replied)
                    argv = self.cold(server) + self.files() + ["--no-preflight"] * (code == 2)
                    self.assertEqual(self.tool(server, "--model", path, *argv, n=1), code, self.text)
                    self.private()
                    self.assertEqual(server.asked, {path})
                    self.assertEqual("Warning" in self.notes, replied is None)
                    self.assertIn("openai-compatible, model %s\n" % self.WORDS, self.text)
                    self.assertIn("\nmodel: %s\n" % self.WORDS, self.block())
                    self.assertIn("| Model | %s |" % self.WORDS, self.markdown())
                    self.assertEqual((self.report["model"], self.report["model_was_path"]),
                                     ("x.gguf", True))
                    self.good_report()

    def test_the_file_name_as_model_is_no_other_model(self):
        server = self.named(self.PATHS[:1], self.PATHS[0])
        self.assertEqual(self.tool(server, "--model", "x.gguf", *self.cold(server)), 0)
        self.assertNotIn("Warning", self.notes)
        self.assertNotIn("model in the replies", self.text)
        self.assertTrue(self.report["server"]["model_reported_was_path"])

    def test_another_path_with_the_same_file_name(self):
        server = self.named(["/Users/other/x.gguf"], "/Users/other/x.gguf")
        self.assertEqual(self.tool(server, "--model", self.PATHS[0], *self.cold(server),
                                   *self.files()), 2)
        self.assertEqual(self.report["preflight"]["problem"], "other_model")
        self.private("other/")
        self.assertEqual(self.tool(server, "--model", self.PATHS[0], *self.cold(server),
                                   *self.files(), "--no-preflight"), 2)
        self.private("other/")
        self.assertIn("The path in the list is not the one in --model.", self.notes)
        self.assertIn("not checked. It is another path than --model)", self.block())
        self.good_report()

    def test_names_that_are_no_paths_stay(self):
        for name in ("org/name", "name:tag", "hf.co/org/name:Q4_K_M"):
            server = self.named([name], name)
            self.assertEqual(self.tool(server, "--model", name, *self.cold(server)), 0)
            self.assertNotIn("Warning", self.notes)
            self.assertIn("\nmodel: %s\n" % name, self.block())
            self.assertEqual(self.report["model"], name)
            self.assertEqual(self.tool(server, "--model", "mine", "--no-preflight",
                                       *self.cold(server)), 2)
            self.assertIn("\nmodel in the replies: %s (reported" % name, self.block())
            self.assertNotIn("from a path", self.text + self.notes)

    def test_every_runtime_and_the_first_check(self):
        path = self.PATHS[0]
        for runtime, shape in (("openai-compatible", "plain"), ("lemonade", "lemonade"),
                               ("tabbyapi", "tabbyapi")):
            for more in ([], ["--preflight"]):
                with self.subTest((runtime, more)):
                    self.tool(self.named([path] * 7, path, shape), *self.files(), *more,
                              runtime=runtime)
                    self.private()
                    self.assertIn(self.WORDS, self.notes)
                    self.tool(self.named([path], path, shape), "--model", path, *self.files(),
                              *more, runtime=runtime)
                    self.private()

    def test_a_change_of_the_path(self):
        server = self.named([], None)
        server.patch = lambda reply: dict(reply, model="/Users/%s/x.gguf" % (
            "someone" if len(server.requests) > 9 else "other"))
        self.assertEqual(self.tool(server, "--model", "x.gguf", *self.cold(server), *self.files()),
                         2)
        self.assertEqual(self.report["verdict"], "no_verdict_setup_changed")
        self.assertIn("changed setup: model %s, another path" % self.WORDS, self.text)
        self.private("other/")

    def test_a_message_of_the_server(self):
        """The path in an error, as JSON writes it, also where the message is cut."""
        for path in self.PATHS[:5]:
            for text in ("no model '%s'", "x" * 270 + " %s"):
                with self.subTest((path, text)):
                    server = self.named([path], None)
                    server.chat = lambda body: (404, {"error": text % path})
                    for more in (["--no-preflight"], [], ["--preflight"]):
                        self.assertEqual(self.tool(server, "--model", path, *self.cold(server),
                                                   *self.files(), *more, n=1), 2)
                        self.private()
        for text, shown in (
                ('{"e":"cannot read /Users/some one/models/y.gguf"}', '{"e":"cannot read [path removed]"}'),
                ("open C:\\\\a\\\\b failed", "open [path removed] failed"),
                ("no '/opt/a b/y' here", "no '[path removed]' here"),
                ("HTTP 404 from /v1/chat/completions: and/or, https://a.b/c/d /props", None)):
            self.assertEqual(ci_report.hide_paths(text), shown or text)

    def test_a_key_with_slashes_in_a_message_of_the_server(self):
        """The key is removed first. A key can hold slashes, and no part of it may stay as a path."""
        name = test_local_servers.KEY_NAME
        for key in ("QUJDREVG+/wxyz/stuvIJKLmnop0123", "zz12yy34=/qrst/gh78ijkl+/mnop90"):
            for more in (["--no-preflight"], [], ["--preflight"]):
                with self.subTest((key, more)), mock.patch.dict(os.environ, {name: key}):
                    server = self.serve("tabbyapi")
                    server.key = key
                    server.chat = lambda body, key=key: (401, {"error": "bad key " + key})
                    self.assertEqual(self.tool(server, "--key-env", name, *self.files(), *more,
                                               runtime="tabbyapi", n=1), 2)
                    shown = self.text + self.notes
                    for file in os.listdir(self.dir):
                        shown += test_ci.read(os.path.join(self.dir, file))
                        os.remove(os.path.join(self.dir, file))
                    self.assertIn("[key removed]", shown)
                    for part in (key, key[:8], key[-8:], key.split("/")[1]):
                        self.assertNotIn(part, shown)

    def test_a_path_without_a_file_name(self):
        for path in ("/", "~", "~someone", "C:\\", "\\\\host\\share", "/Users/someone/.."):
            self.assertEqual(ci_report.file_name(path), "(no file name)")


@unittest.skipUnless(os.name == "posix", "sends SIGINT")
class StoppedTest(Case):
    """P5 (W7). A real Ctrl-C to the command as a process of its own."""

    def setUp(self):
        super().setUp()
        # A suite started with nohup or with & ignores SIGINT, and its child would inherit that.
        # With a handler here, the child starts with the default.
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, signal.SIG_DFL if before is None else before)

    def stop_at(self, server, number, *argv, runtime="ollama", path=None, n=3):
        """SIGINT when chat request number arrives, or a request for path."""
        started, count = [], [0]
        server.handle_error = lambda *_: None
        inner = server.answer if path else server.chat

        def seen(*args):
            # Handle the request before interrupting the client. Delaying the state
            # change too would let a late handler reload a model after cleanup.
            reply = inner(*args)
            if path is None and args[0]["messages"] or path is not None and args[1] == path:
                count[0] += 1
                if count[0] == number:
                    started[0].send_signal(signal.SIGINT)
                    time.sleep(0.3)
            return reply

        setattr(server, "answer" if path else "chat", seen)
        if os.path.exists(self.out):
            os.remove(self.out)
        with subprocess.Popen(
                [sys.executable, "-B", os.path.join(HERE, "local_runtime.py"), "--runtime", runtime,
                 "--base-url", server.url, "--model", TAG if hasattr(server, "ps") else MODEL,
                 "--n", str(n), "--out", self.out] + self.files() + list(argv),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            started.append(child)
            out, err = child.communicate(timeout=60)
        self.text, self.notes = out.decode(), err.decode()
        self.assertNotIn("Traceback", self.text + self.notes)
        self.report = test_hosted.Case.read(self.out) if os.path.exists(self.out) else None
        return child.returncode

    def check(self, valid, not_run):
        self.assertEqual(self.report["verdict"], "no_verdict_stopped_by_user")
        self.assertEqual(self.report["outcome"], "inconclusive")
        self.assertIn("NO VERDICT. The run was stopped by the user. ", self.text)
        self.assertIn("This is no finding and no pass.", self.text)
        self.assertEqual(self.report["summary"]["probes_valid"], valid)
        self.assertEqual([e["probe"] for e in self.report["not_run_probes"]], not_run)
        self.assertEqual(self.cases(), ["skipped"] * self.report["summary"]["probes_planned"])
        self.assertIn("The run was stopped by the user.", self.markdown())
        self.good_report()

    def test_during_the_first_check(self):
        server = self.serve("ollama")
        self.assertEqual(self.stop_at(server, 2, runtime="ollama-openai"), 2)
        self.check(0, [1, 2, 3])
        self.assertIsNone(server.loaded)
        self.assertEqual(self.stop_at(server, 1, "--preflight"), 2)
        self.assertTrue(self.text.startswith("First check: stopped.\n"), self.text)
        self.assertIn("NO VERDICT. The first check was stopped by the user.", self.text)
        self.assertIsNone(self.report)
        self.assertIsNone(server.loaded)

    def test_during_a_probe(self):
        server = self.serve("ollama")
        self.assertEqual(self.stop_at(server, 9, "--no-preflight"), 2)
        self.check(1, [2, 3])
        self.assertNotIn("econd tests not run", self.text)
        self.assertIsNone(server.loaded)

    def test_during_the_second_test(self):
        """One difference confirmed is a divergence, as in the hosted command. None is not."""
        for number, code, status, words in (
                (20, 2, ["not_run"] * 3, "3 of 3"),
                (27, 1, ["confirmed", "not_run", "not_run"], "2 of 3")):
            with self.subTest(number):
                server = self.serve("ollama", "differs")
                self.assertEqual(self.stop_at(server, number, "--no-preflight"), code)
                self.assertEqual([p["second_test"]["status"] for p in self.report["probes"]],
                                 status)
                self.assertIsNone(server.loaded)
                self.good_report()
                self.assertIn("\nSecond tests not run: %s.\n" % words, self.text)
                self.assertIn("\nsecond tests not run: %s\n" % words, self.block() + "\n")
                if code == 2:
                    self.check(3, [])
                    self.assertTrue(self.report["reason"].endswith(
                        " This is no finding and no pass. 3 of 3 second tests were not run."))
                    self.assertIn("3 of 3 second tests were not run.", self.markdown())
                else:
                    self.assertIn("Note: The run was stopped by the user.", self.text)

    def test_the_same_exit_code_as_the_hosted_command(self):
        """Stopped after a difference with too few valid probes, and with enough of them."""
        for number, code in ((9, 2), (25, 1)):
            server = self.serve("ollama", "differs")
            self.assertEqual(self.stop_at(server, number, "--no-preflight", "--no-confirm", n=5),
                             code)
        for number, code in ((1, 2), (4, 1)):       # the number of finished probes
            entry = {"valid": True, "paths_differ": True, "result": "different", "problems": []}
            lost = {"valid": False, "paths_differ": False, "result": "failed", "problems": ["x"]}
            self.assertEqual(hosted.judge(5, [entry] * number + [lost], True, "stopped by the user",
                                          False)[1], code)

    def test_during_the_cold_program(self):
        server = self.serve("plain")
        program = "'%s' -c \"%s; import time; time.sleep(60)\" %s" % (
            sys.executable, test_local_servers.RESTART, server.url)
        begin = time.monotonic()
        self.assertEqual(self.stop_at(server, 1, "--cold-command", program, "--no-preflight",
                                      runtime="openai-compatible", path="/stand-in/restart"), 2)
        self.assertLess(time.monotonic() - begin, 30)
        self.check(0, [1, 2, 3])


class ChanceTest(Case):
    """P6 (W8)."""

    def test_exit_1_says_that_it_can_be_chance(self):
        for argv in ([], ["--no-confirm"]):
            with self.subTest(argv):
                self.assertEqual(self.native(self.serve("ollama", "differs"),
                                             *(argv + self.files())), 1)
                step = self.report["next_step"]
                for words in ("can still be chance", "vary by themselves", "Run it again before",
                              LOCAL_GUIDE + "#chance"):
                    self.assertIn(words, step)
                self.assertIn("\nWhat to do next: %s\n" % step, self.text)
                self.assertIn("can still be chance", self.markdown())
                self.assertIsNone(self.report["reason"])
        self.assertEqual(self.native(self.serve("ollama")), 0)
        self.assertIsNone(self.report["next_step"])
        self.assertNotIn("chance", self.text)


class SavedCallsTest(test_hosted.Case):
    """P7 (W9, W10)."""

    def setUp(self):
        super().setUp()
        self.folder, self.junit = (os.path.join(self.dir, n) for n in ("calls", "j.xml"))
        self.path = os.path.join(self.dir, "p.jsonl")
        with open(self.path, "w", encoding="utf-8") as fh:
            for name in ("invoice", 7, None):
                probe = {"turn1": "Say one", "turn2": "Say two"}
                fh.write(json.dumps(dict(probe, id=name) if name else probe) + "\n")

    def names(self):
        return [c.get("name") for c in ElementTree.parse(self.junit).getroot().iter("testcase")]

    def save(self, kind="differs", *argv):
        with test_hosted.StandIn("anthropic", kind) as server:
            self.command("--provider", "anthropic", "--base-url", server.url, "--key-env",
                         test_hosted.ENV, "--model", "m", "--probes", self.path, "--pause", 0,
                         "--out", self.out, "--junit", self.junit, "--yes", "--save", self.folder,
                         *argv)
        return self.read(self.out)

    def test_ids_date_and_settings(self):
        live, names = self.save(), self.names()
        run = self.read(os.path.join(self.folder, hosted.RUN_FILE))
        self.assertRegex(run["date_utc"], "^%s$" % hosted.DATE)
        self.assertEqual(run["planned_ids"], ["invoice", 7, None])
        run["date_utc"] = "2026-01-02T03:04:05Z"
        hosted.write_text(os.path.join(self.folder, hosted.RUN_FILE), json.dumps(run))
        self.assertEqual(self.offline("anthropic", self.folder, "--junit", self.junit), 1)
        self.assertEqual([p["probe_id"] for p in self.report["probes"]], ["invoice", 7, "probe-003"])
        self.assertEqual([p["folder"] for p in self.report["probes"]],
                         ["probe-001", "probe-002", "probe-003"])
        self.assertEqual(self.names()[:2], names[:2])
        self.assertEqual(self.names(), ["probe 1: invoice", "probe 2: 7", "probe 3: probe-003"])
        self.assertIn("Folder of the saved calls: probe-001.", test_ci.read(self.junit))
        self.assertEqual(self.report["settings"], live["settings"])
        self.assertEqual(self.report["calls_date_utc"], "2026-01-02T03:04:05Z")
        self.assertGreater(self.report["date_utc"], "2026-12")
        self.assertIn("probe  1/3 (probe-001, id invoice): DIFFERENT", self.text)
        self.assertIn("probe  3/3 (probe-003): DIFFERENT", self.text)
        self.assertIn("Calls made: 2026-01-02T03:04:05Z. Checked: 20", self.text)
        for line in ("| Calls made (UTC) | 2026-01-02T03:04:05Z |\n| Checked (UTC) | 20",
                     "| invoice (probe-001) | different |", "| probe-003 | different |"):
            self.assertIn(line, self.markdown())
        schema = json.loads(test_ci.read(os.path.join(HERE, "examples", "ci",
                                                      "hosted-report.schema.json")))
        self.assertEqual(test_ci.problems(self.report, schema), [])

    def test_a_folder_from_before(self):
        self.save("same")
        path = os.path.join(self.folder, hosted.RUN_FILE)
        run = self.read(path)
        for key in ("date_utc", "settings", "planned_ids"):
            del run[key]
        hosted.write_text(path, json.dumps(run))
        self.assertEqual(self.offline("anthropic", self.folder), 0, self.text)
        self.assertEqual((self.report["calls_date_utc"], self.report["settings"]), (None, None))
        self.assertIn("Calls made: date of the calls unknown. Checked: 20", self.text)
        self.assertIn("| Calls made (UTC) | date of the calls unknown |", self.markdown())
        for change in ({"date_utc": "x"}, {"date_utc": 1}, {"date_utc": None}, {"settings": "x"},
                       {"planned_ids": 3}):
            with self.subTest(change):
                hosted.write_text(path, json.dumps(dict(run, **change)))
                self.assertEqual(self.offline("anthropic", self.folder), 2)
                self.assertIn("is damaged", self.text)
        os.remove(path)
        self.assertEqual(self.offline("anthropic", self.folder), 0, self.text)
        self.assertIn("date of the calls unknown", self.text)
        self.assertEqual(self.report["probes"][0]["probe_id"], "probe-001")

    def test_a_stopped_run_names_the_probes_that_were_not_run(self):
        with test_hosted.StandIn("anthropic") as server:
            server.scripted[7] = test_hosted.error("anthropic", 401, "authentication_error", "No")
            self.command("--provider", "anthropic", "--base-url", server.url, "--key-env",
                         test_hosted.ENV, "--model", "m", "--probes", self.path, "--pause", 0,
                         "--out", self.out, "--yes", "--save", self.folder)
        self.assertEqual(self.offline("anthropic", self.folder, "--junit", self.junit), 2)
        self.assertEqual(self.names(), ["probe 1: invoice", "probe 2: 7", "probe 3: probe-003"])


class KeptReportTest(unittest.TestCase):
    """P8 (W11)."""

    def setUp(self):
        test_hosted.Case.setUp(self)
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.dir)

    command, read = test_hosted.Case.command, staticmethod(test_hosted.Case.read)

    def local(self, *argv):
        server = test_local_runtime.FakeOllama("reuses")
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = local_runtime.main(["--base-url", server.url, "--model", TAG, "--n", "1",
                                       "--no-preflight"] + list(argv))
        server.shutdown()
        server.server_close()
        self.text = out.getvalue()
        return code

    def test_three_local_runs_leave_three_reports(self):
        name = "cachecheck_local_report.json"
        found = {}
        for number in (1, 2, 3):
            self.assertEqual(self.local("--seed", str(number)), 0, self.text)
            self.assertIn("Report written to %s. It holds every answer.\n" % name, self.text)
            # The same date for all, so that the kept names are the same.
            report = dict(self.read(name), date_utc="2026-12-22T16:09:27Z")
            hosted.write_text(name, json.dumps(report))
        found = {p: self.read(p)["settings"]["seed"] for p in os.listdir(".")}
        self.assertEqual(found, {"cachecheck_local_report.2026-12-22T160927Z.json": 1,
                                 "cachecheck_local_report.2026-12-22T160927Z.2.json": 2, name: 3})
        self.assertIn("\nThe earlier file %s was kept as cachecheck_local_report."
                      "2026-12-22T160927Z.2.json.\n" % name, self.text)

    def test_a_kept_name_that_exists_is_not_touched(self):
        earlier = {"command": "llm-cachecheck-local", "tool": "x", "verdict": "x", "probes": [],
                   "date_utc": "2026-12-22T16:09:27Z"}
        hosted.write_text("cachecheck_local_report.json", json.dumps(earlier))
        hosted.write_text("cachecheck_local_report.2026-12-22T160927Z.json", "mine")
        self.assertEqual(self.local(), 0)
        self.assertEqual(test_ci.read("cachecheck_local_report.2026-12-22T160927Z.json"), "mine")
        self.assertEqual(self.read("cachecheck_local_report.2026-12-22T160927Z.2.json"), earlier)

    def test_a_file_without_a_readable_date(self):
        for date in ("", ', "date_utc": 5', ', "date_utc": "../../x"'):
            with self.subTest(date):
                text = '{"command": "llm-cachecheck-local", "tool": "x", "verdict": "x", "probes": []%s}' % date
                hosted.write_text("cachecheck_local_report.json", text)
                os.utime("cachecheck_local_report.json", (1e9, 1e9))
                self.assertEqual(self.local(), 0)
                kept = "cachecheck_local_report.2001-09-09T014640Z.json"
                self.assertEqual(test_ci.read(kept), text)
                os.remove(kept)
        hosted.write_text("cachecheck_local_report.json", "")       # an empty file is no report
        self.assertEqual(self.local(), 0)
        self.assertNotIn("was kept as", self.text)
        self.assertEqual(os.listdir("."), ["cachecheck_local_report.json"])

    def test_a_file_that_the_user_names_is_replaced_and_said(self):
        self.assertEqual(self.local("--out", "a.json", "--junit", "a.xml"), 0)
        self.assertNotIn("replaced", self.text)
        self.assertEqual(self.local("--out", "a.json", "--junit", "a.xml"), 0)
        self.assertIn("\nReport written to a.json. It holds every answer. An earlier file was "
                      "replaced: a.json, a.xml.\n", self.text)
        self.assertEqual(sorted(os.listdir(".")), ["a.json", "a.xml"])

    @unittest.skipIf(os.name != "posix" or os.getuid() == 0, "needs a folder that is read-only")
    def test_a_folder_that_takes_no_new_file(self):
        hosted.write_text("cachecheck_local_report.json", "old")
        os.chmod(".", 0o555)
        try:
            self.assertEqual(self.local(), 2)
        finally:
            os.chmod(".", 0o755)
        self.assertIn("NO VERDICT. Cannot write the report: ", self.text)
        self.assertNotIn("probe", self.text)
        self.assertEqual(test_ci.read("cachecheck_local_report.json"), "old")

    def test_the_sequence_of_the_hosted_guide(self):
        """A live run with --save, and then --from-responses in the same folder."""
        with test_hosted.StandIn("anthropic") as server:
            self.assertEqual(self.command(
                "--provider", "anthropic", "--base-url", server.url, "--key-env", test_hosted.ENV,
                "--model", "m", "--n", 1, "--prompt-tokens", 60, "--pause", 0, "--yes", "--save",
                "calls"), 0, self.text)
        name = "cachecheck_hosted_report"
        for number in (1, 2):
            self.assertEqual(self.command("--provider", "anthropic", "--from-responses", "calls"), 0)
            reports = [p for p in os.listdir(".") if p.endswith(".json")]
            self.assertEqual(sorted(self.read(p)["source"] for p in reports),
                             ["live calls"] + ["saved responses"] * number)
            self.assertEqual(len(glob.glob(name + "*.md")), number + 1)
            self.assertIn("The earlier file %s.json was kept as %s." % (name, name), self.text)
            self.assertIn("The earlier file %s.md was kept as %s." % (name, name), self.text)
        self.assertEqual(self.command("--provider", "anthropic", "--from-responses", "calls",
                                      "--out", name + ".json"), 0)
        self.assertIn(" An earlier file was replaced: %s.json, %s.md.\n" % (name, name), self.text)


class GuideTest(Case):
    """P1 (W3), P9 (W12), P11 (W15)."""

    def test_the_help_ends_with_the_address(self):
        for main, name in ((local_runtime.main, "LOCAL.md"), (hosted.main, "HOSTED.md")):
            address = LOCAL_GUIDE.replace("reference/LOCAL.md", name)       # the short guide
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                main(["--help"])
            self.assertTrue(out.getvalue().rstrip().endswith(address), out.getvalue()[-200:])

    def test_a_message_with_the_name_of_the_guide_gives_its_address(self):
        self.assertEqual(self.native(self.serve("ollama", "differs-once")), 2)
        self.assertIn("See LOCAL.md.\nLOCAL.md is at %s\n" % LOCAL_GUIDE, self.text)
        self.assertEqual(self.text.count(LOCAL_GUIDE), 1)
        self.assertIn("See %s." % LOCAL_GUIDE, self.report["next_step"])
        self.assertEqual(self.tool(self.serve("plain", "no-signal"), "--preflight"), 2)
        self.assertEqual(self.text.count(LOCAL_GUIDE), 1)

    def test_the_computer_of_the_command(self):
        import getpass
        import platform
        for argv in ([], ["--no-text"]):
            self.assertEqual(self.native(self.serve("ollama"), *argv), 0)
            client = self.report["client"]
            self.assertEqual(client, {
                "os": platform.system(), "os_release": platform.release(),
                "machine": platform.machine(), "python": platform.python_version()})
            self.good_report()
        self.assertNotIn(platform.node(), client.values())
        self.assertNotIn(getpass.getuser(), client.values())

    def test_the_schema_explains_the_fields(self):
        fields, probe = self.schema["properties"], self.schema["$defs"]["probe"]["properties"]
        for field in (fields["date_utc"], fields["settings"]["properties"]["hit_tolerance"],
                      fields["observations"], probe["telemetry_unknown"], probe["cache_hit"],
                      probe["inconsistent_comparison"]):
            self.assertGreater(len(field["description"]), 30)
        self.assertIn("Not the start", fields["date_utc"]["description"])

    def test_the_guides_say_how_to_get_it(self):
        local, page = (test_ci.read(os.path.join(HERE, "reference", n))
                       for n in ("LOCAL.md", "HOSTED.md"))
        for text in (local, page):
            part = text[text.index("## Install it"):]
            part = part[:part.index("\n## ")]
            for words in ("git clone https://github.com/aditi-p31/cache-divergence-study",
                          "python3 -m venv", "pip install -U llm-cachecheck", "pip wheel",
                          "--no-index"):
                self.assertIn(words, part)
        for word in ("`telemetry_unknown`", "`inconsistent_comparison`", "`client`"):
            self.assertIn(word, local)

    def test_this_file(self):
        text = test_ci.read(__file__.replace(".pyc", ".py"))
        text.encode("ascii")
        ast.parse(text, feature_version=(3, 8))


class EarlyStopTest(Case):
    """P10 (W14)."""

    def slow(self, server, first, last):
        """Chat requests number first to last get no answer in time. The rest do."""
        chat, count = server.chat, [0]
        server.handle_error = lambda *_: None

        def counted(body):
            count[0] += bool(body["messages"])
            if body["messages"] and first <= count[0] <= last:
                time.sleep(1.5)
                raise ConnectionError       # and the late request changes nothing
            return chat(body)
        server.chat = counted
        return server

    def test_a_server_that_dies_or_hangs_changes_no_exit_code(self):
        """60 stand-ins that go silent at a random request, each run with and without the stop."""
        numbers = random.Random(20261222)
        seen, codes, hangs = 0, set(), 0
        for number in range(60):
            hang = number % 15 == 0         # each request then takes the whole --timeout
            n = numbers.randint(3, 5) if hang else numbers.randint(3, 20)
            after = numbers.randint(0, 6 * n + 9)
            kind = numbers.choice(["reuses", "differs", "differs", "differs-once", "no-reuse"])
            argv = numbers.choice([[], ["--no-confirm"]]) + numbers.choice(
                [[], ["--no-preflight"]]) + (["--timeout", "1"] if hang else [])
            found = []
            for more in ([], ["--no-early-stop"]):
                server, release = self.serve("ollama", kind), threading.Event()
                self.quiet(server, after, (lambda: release.wait(20)) if hang else None)
                code = self.native(server, *(argv + more), n=n)
                release.set()
                found.append((code, self.report["verdict"], self.report["outcome"]))
                text = "The run stopped early." in self.text
                self.assertEqual(text, bool(self.report["stopped"]))
                self.assertFalse(text and more)
                self.good_report()
                seen += text
            with self.subTest((number, hang, n, after, kind, argv)):
                self.assertEqual(found[0], found[1])
            hangs += hang
            codes.add(found[0][0])
        self.assertEqual((codes, hangs), ({0, 1, 2}, 4))
        self.assertGreater(seen, 15)

    def test_what_the_report_of_a_stopped_run_says(self):
        server = self.quiet(self.serve("ollama", "differs"), 12)
        self.assertEqual(self.native(server, "--no-preflight", "--no-confirm", *self.files(), n=20),
                         1)
        s = self.report["summary"]
        # With 2 valid probes and 13 left, 16 of 20 can no longer be reached.
        self.assertEqual((s["probes_valid"], s["probes_failed"], s["probes_not_run"]), (2, 5, 13))
        self.assertEqual([e["probe"] for e in self.report["not_run_probes"]], list(range(8, 21)))
        for words in ("13 of 20 probes were not run. A difference in them cannot be excluded",
                      "--timeout (now 300 seconds)", "--no-early-stop"):
            self.assertIn(words, self.text)
        self.assertIn("\n  not run: 13\n", self.text)
        self.assertTrue(self.block().endswith("\nnot run: 13"))
        self.assertIn("| Not run | 13 probes |", self.markdown())
        self.assertIn("| 20 | not run |", self.markdown())
        self.assertEqual(self.cases(), ["failure"] * 2 + ["skipped"] * 18)
        self.good_report()

    def test_no_stop_while_80_percent_can_be_reached(self):
        server = self.slow(self.serve("ollama"), 7, 8)
        self.assertEqual(self.native(server, "--no-preflight", "--timeout", "1", n=12), 0,
                         self.text)
        self.assertEqual(self.report["summary"]["probes_failed"], 2)
        self.assertIsNone(self.report["stopped"])

    def test_answers_with_an_error_do_not_stop_a_run(self):
        server = self.serve("ollama")
        server.chat = lambda body: (500, {"error": "x"}) if body["messages"] else (
            200, {"done_reason": "unload"})
        self.assertEqual(self.native(server, "--no-preflight", n=6), 2)
        self.assertEqual(self.report["summary"]["probes_failed"], 6)
        self.assertIsNone(self.report["stopped"])

    def test_a_server_that_comes_back_can_give_another_result(self):
        """The one case of the guide."""
        found = []
        for more in ([], ["--no-early-stop"]):
            server = self.slow(self.serve("ollama", "differs"), 1, 2)
            found.append(self.native(server, "--no-preflight", "--timeout", "1", *more, n=4))
        self.assertEqual(found, [2, 1])

    def test_a_timeout_names_the_option(self):
        for runtime, shape in (("ollama", "ollama"), ("openai-compatible", "plain")):
            with self.subTest(runtime):
                server = self.serve(shape)
                server.chat = lambda body: time.sleep(0.6) or (200, {})
                server.handle_error = lambda *_: None
                argv = ["--timeout", "0.2"] + (self.cold(server) if shape == "plain" else [])
                self.assertEqual(self.tool(server, *(argv + ["--no-preflight"]), runtime=runtime), 2)
                self.assertEqual(self.text.count(
                    "\n  No reply came within --timeout, 0.2 seconds. "), 2, self.text)
        server = self.quiet(self.serve("ollama"), 0, lambda: time.sleep(0.6))
        self.assertEqual(self.native(server, "--timeout", "0.2", "--preflight"), 2)
        self.assertIn("No reply came within --timeout, 0.2 seconds.", self.text)


class ContextTest(Case):
    """P12 (V2)."""

    def short(self, server, text, limit):
        """The server refuses each prompt of more than limit words."""
        chat = server.chat

        def refuse(body):
            words = sum(len(m["content"].split()) for m in body["messages"])
            return (400, text(words, limit)) if words > limit else chat(body)
        server.chat = refuse
        return server

    def test_ollama(self):
        for argv in ([], ["--no-text"]):
            server = self.short(self.serve("ollama"), lambda *_: {"error": OLLAMA_TEXT}, 0)
            self.assertEqual(self.native(server, "--num-ctx", "128", "--preflight", *argv), 2)
            step = self.text[self.text.index("What to do next: "):]
            self.assertIn("longer than the context length. This command asks Ollama for 128 tokens "
                          "(--num-ctx) and not to cut the prompt. Give a higher --num-ctx. Long "
                          "conversations of your own need a larger value.", step)
            self.assertNotIn("cannot be used", self.text)
            self.assertEqual(self.native(server, "--num-ctx", "128", "--no-preflight", *argv), 2)
            self.assertIn("\n  longer than the context length: 3. The conversation is", self.text)
            self.assertIn("Give a higher --num-ctx", self.report["next_step"])
            self.good_report()
            self.assertEqual(self.tool(server, *argv, runtime="ollama-openai"), 2)
            self.assertEqual(self.report["preflight"]["message_kind"], "context_length")
            self.good_report()

    def test_llama_server(self):
        server = self.serve("plain")
        self.short(server, llama_text, 31)      # some of the built-in conversations fit
        for argv in ([], ["--no-text"]):
            self.assertEqual(self.tool(server, *(self.cold(server) + ["--preflight"] + argv)), 0)
            self.assertTrue(self.text.startswith("First check: not clear.\n"), self.text)
            self.assertRegex(self.text, r"longer than the context length of the server \([0-9]+ "
                                        r"tokens, and the server has 31\)\. That length is set where "
                                        r"the server is started\.")
            self.assertEqual(self.tool(server, *(self.cold(server) + argv), n=5), 2)
            self.assertIn("  longer than the context length: ", self.text)
            self.assertIn("where the server is started", self.report["next_step"])
            self.assertEqual(self.report["preflight"]["server_context_tokens"], 31)
            self.good_report()

    def test_no_other_text_is_taken_for_it(self):
        server = self.serve("ollama")
        for status, text in ((400, "invalid option"), (400, "context length"), (500, OLLAMA_TEXT)):
            server.chat = lambda body: (status, {"error": text}) if body["messages"] else (
                200, {"done_reason": "unload"})
            self.assertEqual(self.native(server, "--preflight"), 2)
            self.assertIn("What to do next: Check the address, the model name", self.text)
            self.assertNotIn("--num-ctx", self.text)


class SilentStartTest(Case):
    """P13 (V3)."""

    def test_one_line_before_the_first_request(self):
        for argv, words in (([], "3 requests and 2 model loads, and at most three times that"),
                            (["--hit-tolerance", "5"], "at most 9 requests and 6 model loads")):
            for runtime, more in (("ollama-openai", []), ("ollama", ["--preflight"])):
                with self.subTest((argv, more)):
                    server = self.serve("ollama")
                    chat, before = server.chat, []

                    def first(body, chat=chat, before=before):
                        before.append(sys.stderr.getvalue())
                        return chat(body)
                    server.chat = first
                    self.assertEqual(self.tool(server, "--timeout", "77", *(argv + more),
                                               runtime=runtime, n=3), 0)
                    line = ("The first check starts now: one conversation of two turns, the second "
                            "turn warm and cold. That is %s. One request may take up to 77 seconds "
                            "(--timeout).\n" % words)
                    self.assertEqual(before[0].count(line), 1, before[0])
                    self.assertNotIn(line, self.text)
        self.assertEqual(self.tool(self.serve(), "--preflight"), 2)
        self.assertIn("That is 3 requests, and at most three times that. One", self.notes)
        for argv in ([], ["--no-preflight"]):       # a full run of the runtime ollama starts at once
            self.assertEqual(self.native(self.serve("ollama"), *argv), 0)
            self.assertNotIn("irst check", self.notes)


class SmallPartsTest(unittest.TestCase):
    def test_the_date_of_a_markdown_report(self):
        with mock.patch.object(ci_report.os.path, "getmtime", return_value=0):
            for row, date in (("| Date (UTC) | 2026-12-22T16:09:27Z |", "2026-12-22T160927Z"),
                              ("| Checked (UTC) | 2026-12-22T16:09:27Z |", "2026-12-22T160927Z"),
                              ("| Date (UTC) | ../../x |", "1970-01-01T000000Z")):
                with mock.patch("builtins.open", mock.mock_open(read_data="a\n%s\nb\n" % row)):
                    self.assertEqual(ci_report.report_date("x.md"), date)


if __name__ == "__main__":
    unittest.main()
