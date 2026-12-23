"""Rules that llm-cachecheck-local and llm-cachecheck-hosted keep, as the other commands do.

A report never replaces another file. A reply that names another model gives no verdict. The calls
of a stopped run are written or reported as lost. Calls to two models are not mixed. A reply that
belongs to an earlier request is refused. Only stand-in servers are used.
"""

import http.client
import json
import os
import shutil
import socket
import unittest
from unittest import mock

import ci_report
import hosted
import test_ci
import test_hosted
import test_local_servers

read = test_ci.read


class LocalCase(test_local_servers.Case):
    """The local command, with the stand-in for Ollama."""

    command_word = "llm-cachecheck-local"

    def start(self, *argv):
        """Returns the exit code and the number of requests with a conversation."""
        server = self.serve("ollama")
        code = self.tool(server, *argv, runtime="ollama", n=1)
        self.text += self.notes
        return code, len(server.bodies)


class HostedCase(test_hosted.Case):
    """The hosted command, with the stand-in for one provider."""

    command_word = "llm-cachecheck-hosted"

    def start(self, *argv):
        short = [] if "--probes" in argv else ["--prompt-tokens", 60]
        with test_hosted.StandIn("anthropic") as server:
            code = self.command("--provider", "anthropic", "--base-url", server.url, "--key-env",
                                test_hosted.ENV, "--model", "m", "--n", 1, "--pause", 0, "--yes",
                                "--out", self.out, *short, *argv)
            return code, len(server.requests)


class FileRules:
    """For both commands. The classes below run these tests."""

    OPTIONS = ("--out", "--markdown", "--junit")

    def put(self, name, text):
        path = os.path.join(self.dir, name)
        hosted.write_text(path, text)
        return path

    def outputs(self):
        """(option, path) of three files, which this returns after a run has written them."""
        found = [(o, os.path.join(self.dir, "r" + e)) for o, e in zip(
            self.OPTIONS, (".json", ".md", ".xml"))]
        code, _ = self.start(*[word for pair in found for word in pair])
        self.assertEqual(code, 0, self.text)
        return found

    def test_another_file_is_never_replaced(self):
        for option in self.OPTIONS:
            for text in ("my notes\n", '{"tool": "x", "probes": []}', "[]", "<?xml version='1.0'?>",
                         "# CacheCheck\n"):
                with self.subTest((option, text)):
                    mine = self.put("mine.txt", text)
                    code, sent = self.start(option, mine)
                    self.assertEqual((code, sent), (2, 0), self.text)
                    self.assertIn("mine.txt exists and is not an earlier report of this command. "
                                  "It was not changed", self.text)
                    self.assertEqual(read(mine), text)

    def test_the_file_with_the_conversations_is_never_replaced(self):
        text = '{"turn1": "Say one", "turn2": "Say two"}\n'
        probes = self.put("probes.jsonl", text)
        for option in self.OPTIONS:
            for path in (probes, os.path.join(self.dir, "x", "..", "probes.jsonl")):
                with self.subTest((option, path)):
                    code, sent = self.start("--probes", probes, option, path)
                    self.assertEqual((code, sent), (2, 0), self.text)
                    self.assertIn("is the same file as --probes", self.text)
                    self.assertEqual(read(probes), text)

    def test_a_report_of_the_other_command_stays(self):
        for option, path in self.outputs():
            text = read(path)
            with self.subTest(option):
                for word in ("local", "hosted"):
                    self.assertEqual(ci_report.is_report(path, "llm-cachecheck-" + word),
                                     "llm-cachecheck-" + word == self.command_word)
                self.put("long", text + text)       # two reports are no report
                self.assertFalse(ci_report.is_report(os.path.join(self.dir, "long"),
                                                     self.command_word))

    def test_an_earlier_report_stays_until_the_new_ones_are_complete(self):
        found = self.outputs()
        before, names = [read(path) for _, path in found], sorted(os.listdir(self.dir))
        argv = [word for pair in found for word in pair]
        with mock.patch.object(ci_report, "junit", side_effect=OSError(28, "No space left")):
            self.assertEqual(self.start(*argv)[0], 2)
        self.assertIn("NO VERDICT. The report could not be written", self.text)
        self.assertIn("There is no new report. An earlier one was not changed.", self.text)
        with mock.patch.object(ci_report, "junit", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.start(*argv)
        self.assertEqual([read(path) for _, path in found], before)
        self.assertEqual(sorted(os.listdir(self.dir)), names)
        self.assertEqual(self.start(*argv)[0], 0)
        self.assertIn("An earlier file was replaced: ", self.text)

    def test_a_file_that_appears_during_the_run_stays(self):
        path = os.path.join(self.dir, "new.md")
        real = ci_report.junit

        def junit(*args):
            self.put("new.md", "mine")
            return real(*args)

        with mock.patch.object(ci_report, "junit", junit):
            code, _ = self.start("--markdown", path, "--junit", os.path.join(self.dir, "r.xml"))
        self.assertEqual((code, read(path)), (2, "mine"))
        self.assertIn("NO VERDICT. The report could not get its name: ", self.text)
        self.assertIn("The new report is complete, in ", self.text)

    @unittest.skipUnless(hasattr(os, "symlink") and os.name == "posix", "needs links")
    def test_two_names_for_one_file(self):
        one, two = self.put("one", ""), os.path.join(self.dir, "two")
        os.symlink(one, two)
        self.assertEqual(self.start("--markdown", one, "--junit", two), (2, 0))


class LocalFilesTest(FileRules, LocalCase):
    pass


class HostedFilesTest(FileRules, HostedCase):
    def test_the_saved_calls_are_never_replaced(self):
        calls = os.path.join(self.dir, "calls")
        self.assertEqual(self.start("--save", calls)[0], 0, self.text)
        before = {}
        for folder, _, names in os.walk(calls):
            before.update({os.path.join(folder, n): read(os.path.join(folder, n)) for n in names})
        self.assertGreater(len(before), 10)
        for option in self.OPTIONS:
            for name in ("cachecheck-run.json", os.path.join("probe-001", "hit-1.response.json"),
                         os.path.join("probe-001", "new.json"), os.path.join("new", "r.json")):
                with self.subTest((option, name)):
                    path = os.path.join(calls, name)
                    code = self.command("--provider", "anthropic", "--from-responses", calls,
                                        "--out", self.out, option, path)
                    self.assertEqual(code, 2)
                    self.assertIn("NO VERDICT. ", self.text)
                    self.assertEqual(os.path.exists(path), path in before)
        for path, text in before.items():
            self.assertEqual(read(path), text)
        for name in ("cachecheck-run.json", os.path.join("probe-001", "r.json")):
            again = os.path.join(self.dir, "again")
            self.assertEqual(self.start("--save", again, "--out", os.path.join(again, name)),
                             (2, 0))
            self.assertIn("is among the saved calls in", self.text)


class HostedModelTest(test_hosted.Case):
    """A reply that names another model than the one asked for, live and from saved calls."""

    def test_no_verdict(self):
        for shape in ("anthropic", "openai-chat", "openai-responses", "deepseek", "compatible"):
            for kind in ("same", "differs"):
                with self.subTest((shape, kind)), test_hosted.StandIn(shape, kind) as server:
                    server.patch = {"model": "another-model"}
                    calls = os.path.join(self.dir, "%s-%s" % (shape, kind))
                    self.assertEqual(self.live(server, "--save", calls), 2, self.text)
                    self.check()
                    self.assertEqual(self.offline(shape, calls), 2, self.text)
                    self.check()

    def check(self):
        self.assertEqual(self.report["outcome"], "inconclusive")
        self.assertIn("other_model", self.report["issues"])
        self.assertEqual(self.report["summary"]["probes_valid"], 0)
        self.assertIn("NO VERDICT. A reply named another model: another-model. That is not the one "
                      "asked for.\nWhat to do next: If the model in the replies is the one you "
                      "want to check, use its name in --model.\n", self.text)

    def test_one_reply_is_enough(self):
        for others in ({}, {"model": None}):        # None: the other replies name no model
            with test_hosted.StandIn("anthropic", "differs") as server:
                real = server.reply
                server.reply = lambda body, number: dict(
                    real(body, number), **({"model": "another-model"} if number == 3 else others))
                self.assertEqual(self.live(server, "--n", 10), 2)
            self.assertEqual(self.report["summary"]["probes_valid"], 9)
            self.assertIn("other_model", self.report["issues"])

    def test_a_dated_version_is_the_same_model(self):
        for asked, named, same in (
                ("m", "m", True), ("gpt-4o", "gpt-4o-2024-08-06", True),
                ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929", True),
                ("claude-3-5-haiku-latest", "claude-3-5-haiku-20241022", True),
                ("gpt-4", "gpt-4-0613", True), ("openai/gpt-4o", "gpt-4o-2024-08-06", True),
                ("models/gemini-x", "gemini-x-001", True),
                ("gpt-4o", "gpt-4o-mini", False), ("gpt-4o", "gpt-4o-mini-2024-07-18", False),
                ("claude-opus-4", "claude-opus-4-1-20250805", False),
                ("gpt-4o-2024-08-06", "gpt-4o-2024-11-20", False),
                ("a/llama", "b/llama", False), ("gpt-4", "gpt-4.1", False), ("m", "xm", False)):
            with self.subTest((asked, named)):
                self.assertEqual(hosted.same_model(asked, named), same)
        with test_hosted.StandIn("anthropic") as server:
            server.patch = {"model": "stand-in:0-20260101"}
            self.assertEqual(self.live(server), 0, self.text)

    def test_what_cannot_be_compared_is_said(self):
        with test_hosted.StandIn("azure") as server:
            server.patch = {"model": "another-model"}
            self.assertEqual(self.live(server), 0, self.text)
            self.assertIn("Note: --model is the name of a deployment. The replies name the model "
                          "another-model. Nothing here checks that it is the one you want.",
                          self.text)
        with test_hosted.StandIn("bedrock") as server:
            self.assertEqual(self.live(server), 0, self.text)
            self.assertIn("Note: The replies name no model, so nothing here checks which model "
                          "answered.", self.text)

    def test_calls_to_two_models_are_not_mixed(self):
        """Also if every probe is sound by itself."""
        for shape in test_hosted.SHAPES:
            with self.subTest(shape), test_hosted.StandIn(shape) as server:
                calls = os.path.join(self.dir, shape)
                self.live(server, "--save", calls)
                os.remove(os.path.join(calls, hosted.RUN_FILE))
                place = os.path.join(calls, "probe-002")
                for name in os.listdir(place):
                    data = self.read(os.path.join(place, name))
                    for key in {"model", "modelId"} & set(data):
                        data[key] = "anthropic.claude-another" if shape == "bedrock" else "another"
                    hosted.write_text(os.path.join(place, name), json.dumps(data))
                os.remove(self.out)
                self.assertEqual(self.offline(shape, calls), 2)
                self.assertIn("NO VERDICT. the saved calls do not all name the same model",
                              self.text)
                self.assertIsNone(self.report)


class HostedExchangeTest(test_hosted.Case):
    """A saved reply that was put to another request. The saved files hold no ids to compare."""

    def saved(self, *argv, kind="same"):
        calls = os.path.join(self.dir, "calls")
        with test_hosted.StandIn("openai-chat", kind) as server:
            self.live(server, "--save", calls, *argv)
        return calls

    def test_the_replies_of_another_probe(self):
        """All of them, so that the answers and the numbers of each probe fit together."""
        calls = self.saved()
        one, two = (os.path.join(calls, "probe-00%d" % k) for k in (1, 2))
        for name in os.listdir(one):
            if name.endswith(".response.json"):
                shutil.copy(os.path.join(two, name), os.path.join(one, name))
        os.remove(self.out)
        self.assertEqual(self.offline("openai-chat", calls), 2)
        self.assertRegex(self.text, r"NO VERDICT\. the files of probe-001/[a-z]+(-1)? are not the ones "
                                    r"that the run saved\. A reply may belong to another request")
        self.assertIsNone(self.report)

    def test_a_folder_that_only_looks_different_is_accepted(self):
        calls = self.saved()
        for folder, _, names in os.walk(calls):
            for name in names:
                path = os.path.join(folder, name)
                data = self.read(path)
                with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
                    json.dump(dict(reversed(list(data.items()))), fh, indent=4)
        self.assertEqual(self.offline("openai-chat", calls), 0, self.text)

    def test_a_second_test_can_be_added_later(self):
        calls = self.saved("--n", 1, "--no-confirm", kind="differs")
        os.rename(calls, calls + "-1")
        again = self.saved("--n", 1, "--no-confirm", kind="differs")
        path = os.path.join(calls + "-1", hosted.RUN_FILE)
        hosted.write_text(path, json.dumps(dict(self.read(path), confirm=True)))
        os.remove(os.path.join(again, "probe-001", "opening.request.json"))
        os.remove(os.path.join(again, "probe-001", "opening.response.json"))
        os.rename(os.path.join(again, "probe-001"),
                  os.path.join(calls + "-1", "probe-001", "confirm"))
        self.assertEqual(self.offline("openai-chat", calls + "-1"), 1, self.text)

    def test_a_folder_without_a_run_file_says_what_it_cannot_show(self):
        calls = self.saved()
        os.remove(os.path.join(calls, hosted.RUN_FILE))
        self.assertEqual(self.offline("openai-chat", calls), 0)
        self.assertIn("Nothing shows that a reply belongs to the request beside it.", self.text)


class HostedStopTest(test_hosted.Case):
    """Ctrl-C at any moment. A paid call is saved in full, or the report says that it is lost."""

    def check(self, server, calls, code=2):
        self.assertEqual(self.report["stopped"], "stopped by the user")
        self.assertEqual(self.report["spend"]["calls"], len(server.requests))
        self.assertEqual(self.offline("anthropic", calls), code, self.text)
        self.assertEqual(self.report["stopped"], "stopped by the user")

    def stop_when(self, name, number, *argv, kind="same", owner=hosted):
        """Raise KeyboardInterrupt in place of call `number` of a function."""
        real, count = getattr(owner, name), [0]

        def changed(*args, **more):
            count[0] += 1
            if count[0] == number:
                raise KeyboardInterrupt
            return real(*args, **more)

        calls = os.path.join(self.dir, "%s-%d" % (name, number))
        with test_hosted.StandIn("anthropic", kind) as server, \
                mock.patch.object(owner, name, changed):
            code = self.live(server, "--save", calls, *argv)
        return code, server, calls

    def test_while_a_call_is_saved(self):
        """write_text: 1 is the run file, 2 and 3 the first call, 4 and 5 the second."""
        for number in (2, 3, 4, 5, 13):
            with self.subTest(number):
                code, server, calls = self.stop_when("write_text", number)
                self.assertEqual(code, 2)
                files = [n for _, _, names in os.walk(calls) for n in names]
                self.assertEqual(len(files), 1 + 2 * len(server.requests))      # nothing is lost
                self.check(server, calls)

    def test_while_a_call_is_on_its_way(self):
        code, server, calls = self.stop_when("read_reply", 3)
        self.assertEqual(code, 2)
        self.assertEqual(self.report["probes"][0]["problems"], ["the run stopped here"])
        self.assertEqual(self.report["summary"]["probes_not_run"], 1)
        self.check(server, calls)

    def test_between_two_probes(self):
        for number in (1, 2):
            code, server, calls = self.stop_when("describe_probe", number)
            self.assertEqual(code, 2)
            self.assertEqual(self.report["summary"]["probes_not_run"], 3 - number)
            self.assertIn("Stopped: stopped by the user", self.text)

    def test_between_two_second_tests(self):
        """Two probes differ. The run stops after the second test of the first one."""
        code, server, calls = self.stop_when("second_line", 1, kind="differs")
        self.assertEqual(code, 1, self.text)
        self.assertEqual([p["second_test"]["status"] for p in self.report["probes"]],
                         ["confirmed", "not_run"])
        self.assertEqual(self.report["stopped"], "stopped by the user")


class NoTextTest(test_hosted.Case):
    def test_no_words_of_the_provider(self):
        with test_hosted.StandIn("openai-chat") as server:
            real = server.reply

            def reply(body, number):
                data = real(body, number)
                data["choices"][0]["finish_reason"] = "private words"
                return data

            server.reply = reply
            self.assertEqual(self.live(server, "--no-text"), 2)
            self.assertNotIn("private words", self.everything())
            self.assertEqual(self.report["probes"][0]["calls"][1]["finish_reason"], "other")
        with test_hosted.StandIn("openai-chat") as server, mock.patch.object(
                hosted.Client, "once", side_effect=http.client.BadStatusLine("private words")):
            self.assertEqual(self.live(server, "--no-text", "--retries", 0), 2)
            self.assertNotIn("private words", self.everything())
            self.assertIn("no complete reply (BadStatusLine)", self.text)

    PATHS = ("/srv/planted/files/m.gguf", "~/planted/m.gguf", "C:\\planted\\files\\m.gguf",
             "file:///srv/planted/m.gguf")

    def shown(self):
        """What can be read by others: the screen and the three report files. Not the saved calls."""
        return self.text + read(self.out) + self.markdown() + read(os.path.join(self.dir, "r.xml"))

    def test_no_folders_of_a_model_name(self):
        """As llm-cachecheck-local. The provider still gets the name as it was typed."""
        junit = ("--junit", os.path.join(self.dir, "r.xml"))
        for k, path in enumerate(self.PATHS):
            for more in ([], ["--no-text"]):
                for asked, named in (("m.gguf", path), (path, path), (path, "m.gguf")):
                    with self.subTest((path, more, asked, named)), \
                            test_hosted.StandIn("compatible", "differs") as server:
                        server.patch = {"model": named, "system_fingerprint": path}
                        calls = os.path.join(self.dir, "calls")
                        shutil.rmtree(calls, ignore_errors=True)
                        code = self.live(server, "--model", asked, "--save", calls, *more, *junit)
                        if k == 0 or asked == named:
                            self.assertEqual(code, 1, self.text)
                        self.assertEqual(server.requests[0][2]["model"], asked)
                        self.assertIn("model m.gguf\n", self.text)
                        self.check_names()
                        self.assertEqual(self.offline("compatible", calls, *more, *junit), code)
                        self.check_names()

    def check_names(self):
        self.assertEqual(self.report["model_requested"], "m.gguf")
        self.assertEqual(self.report["models_reported"], ["m.gguf"])
        self.assertEqual({(c["model"], c["system_fingerprint"]) for p in self.report["probes"]
                          for c in p["calls"]}, {("m.gguf", "m.gguf")})
        self.assertNotIn("planted", self.shown())

    def test_a_name_with_a_slash_is_no_path(self):
        with test_hosted.StandIn("compatible") as server:
            self.assertEqual(self.live(server, "--model", "org/name:tag"), 0, self.text)
        self.assertEqual(self.report["model_requested"], "org/name:tag")
        self.assertEqual(self.report["models_reported"], ["org/name:tag"])

    def test_no_folders_if_a_call_cannot_be_saved(self):
        calls = os.path.join(self.dir, "planted-calls")
        junit = ("--junit", os.path.join(self.dir, "r.xml"))
        for lost in (calls, os.path.join(calls, "probe-001")):
            for more in ([], ["--no-text"]):
                with self.subTest((lost, more)), test_hosted.StandIn("anthropic") as server:
                    for name in os.listdir(self.dir):
                        if name.startswith("planted"):
                            place = os.path.join(self.dir, name)
                            (shutil.rmtree if os.path.isdir(place) else os.remove)(place)
                    test_hosted.lose_folder(server, lost)
                    self.assertEqual(self.live(server, "--save", calls, *more, *junit), 2)
                    self.assertRegex(self.report["stopped"], "^cannot save a call: [A-Z][a-z ]+$")
                    self.assertEqual("cachecheck-run.json could not be written: " in self.text,
                                     lost == calls)
                    # The last lines say where the calls are, as the user typed it.
                    self.assertEqual(self.shown().count("planted"), 1)
                    self.assertIn("Requests and responses are in %s." % calls, self.text)
                    if lost != calls:
                        run = self.read(os.path.join(calls, hosted.RUN_FILE))
                        self.assertEqual(run["stopped"], self.report["stopped"])


class LocalServerTest(test_local_servers.Case):
    """The servers behind --runtime openai-compatible and its presets."""

    def test_a_reply_that_is_sent_again_is_refused(self):
        """A cache of whole replies would make every answer repeat."""
        server, stored = self.serve(), {}
        chat = server.chat

        def replay(body):
            key = json.dumps(body, sort_keys=True)
            if key not in stored:
                status, reply = chat(body)
                stored[key] = status, dict(reply, id="chatcmpl-%d" % len(stored))
            return stored[key]

        server.chat = replay
        for more in ([], ["--no-preflight"]):
            self.assertEqual(self.tool(server, *self.cold(server), *more), 2, self.text)
        self.assertIn("the server sent the reply to an earlier request again", self.text)
        self.assertEqual(self.report["verdict"], "no_verdict_every_probe_failed")

    def test_ids_that_are_always_the_same_are_no_ground(self):
        self.assertEqual(self.tool(self.serve(), "--no-preflight"), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_no_cold_path")
        self.assertEqual(self.report["summary"]["probes_failed"], 0)

    def test_ollama_names_another_model_behind_the_other_api(self):
        server = self.serve("ollama", "differs")
        chat = server.chat
        server.chat = lambda body: (200, dict(chat(body)[1], model="another:1b"))
        self.assertEqual(self.tool(server, "--no-preflight", runtime="ollama-openai"), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_other_model")
        self.assertIn("a reply named another model: 'another:1b'", self.text)
        name = "registry.ollama.ai/library/" + test_local_servers.test_local_runtime.TAG
        server.chat = lambda body: (200, dict(chat(body)[1], model=name))
        self.assertEqual(self.tool(server, "--no-preflight", runtime="ollama-openai"), 1, self.text)

    def test_no_request_goes_to_a_proxy(self):
        proxy = socket.socket()
        proxy.bind(("127.0.0.1", 0))
        self.addCleanup(proxy.close)
        address = "http://127.0.0.1:%d" % proxy.getsockname()[1]
        asked = []

        def connect(place, *args, **more):
            asked.append(place[0])
            raise ConnectionRefusedError("no network in a test")

        with mock.patch.dict(os.environ, {"http_proxy": address, "HTTP_PROXY": address}):
            server = self.serve("lemonade")
            self.assertEqual(self.tool(server, runtime="lemonade"), 0, self.text)
            server.url = "http://server.invalid:8080"
            with mock.patch("socket.create_connection", connect):
                self.tool(server, "--allow-remote", "--no-preflight")
        self.assertEqual(set(asked), {"server.invalid"})

    def test_a_count_that_cannot_be_right_is_shown(self):
        server = self.serve()

        def change(reply):
            reply["usage"]["prompt_tokens_details"] = {"cached_tokens": 10 ** 6}
            return reply

        server.patch = change
        self.assertEqual(self.tool(server, *self.cold(server), "--no-preflight"), 2)
        self.assertEqual(self.report["verdict"], "no_verdict_reuse_not_reported")
        self.assertIn("The replies gave numbers of reused prompt tokens that cannot be right (field ",
                      self.text)
        self.assertIn("for example 1000000.", self.text)
        self.assertIn("every completed probe lacks a possible count of reused prompt tokens",
                      self.text)


if __name__ == "__main__":
    unittest.main()
