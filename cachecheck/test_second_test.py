"""Tests for the second test and the screen of the local runtime command.

They use the fake Ollama server of test_local_runtime.py. One more behaviour is added here:
differs-once gives another answer from the cache in the first test only.
"""

import contextlib
import io
import json
import unittest
from unittest import mock

import cachecheck
import local_runtime
import test_local_runtime
from test_local_runtime import DIGEST

KINDS = test_local_runtime.KINDS + ("differs-once",)


class FakeOllama(test_local_runtime.FakeOllama):
    def __init__(self, kind, port=0):
        super().__init__(kind, port)
        self.warm = {}      # how often each request was answered from the cache

    def chat(self, body):
        status, reply = super().chat(body)
        if status == 200 and body["messages"]:
            key = json.dumps([body["options"]["num_predict"], body["messages"]])
            cached = reply.get("prompt_eval_cached_count")
            if not cached and self.warm.get(key) == 1:
                del self.warm[key]      # the first check: one warm request and then a cold one
            if cached:
                self.warm[key] = self.warm.get(key, 0) + 1
                # Only in the first test, which sends each warm request twice.
                if self.kind == "differs-once" and self.warm[key] <= 2:
                    words = reply["message"]["content"].split()
                    reply["message"]["content"] = " ".join(words[:-1] + ["changed"])
        return status, reply


class SecondTestTest(unittest.TestCase):
    setUp = test_local_runtime.LocalRuntimeTest.setUp

    def serve(self, kind):
        with mock.patch.object(test_local_runtime, "FakeOllama", FakeOllama):
            return test_local_runtime.LocalRuntimeTest.serve(self, kind)

    def run_tool(self, server, *extra):
        self.notes = io.StringIO()
        with contextlib.redirect_stderr(self.notes):
            return test_local_runtime.LocalRuntimeTest.run_tool(self, server, *extra)

    def test_a_difference_is_tested_twice(self):
        server = self.serve("differs")
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["outcome"]), (1, "divergence"))
        self.assertEqual(server.loads, 24)
        self.assertEqual([report["summary"][k] for k in (
            "probes_differed_first", "probes_confirmed", "probes_diverged")], [3, 3, 3])
        self.assertEqual(text.count("second test: CONFIRMED, the same two answers again"), 3)
        self.assertIn("Second test: 3 of 3 probes that differed gave the same two answers again",
                      text)
        for r in report["probes"]:
            self.assertEqual(r["second_test"]["status"], "confirmed")
            for path in ("turn1", "cache_path", "recompute_path"):
                self.assertEqual([x["content"] for x in r[path]],
                                 [x["content"] for x in r["second_test"][path]])

    def test_a_difference_that_does_not_come_back_is_no_finding(self):
        server = self.serve("differs-once")
        code, text, report = self.run_tool(server)
        self.assertEqual((code, report["outcome"], report["verdict"]),
                         (2, "inconclusive", "no_verdict_difference_not_confirmed"))
        self.assertEqual([report["summary"][k] for k in (
            "probes_differed_first", "probes_confirmed", "probes_diverged")], [3, 0, 0])
        words = ("A difference was seen once and did not come back. 3 of 3 valid probes differed "
                 "in the first test. In the second test: 3 without a difference. This is no "
                 "finding and no pass.")
        self.assertIn("NO VERDICT. " + words, text)
        self.assertEqual(report["reason"], words)
        self.assertEqual({r["second_test"]["status"] for r in report["probes"]},
                         {"no_difference"})
        self.assertIn("probes: 3 planned, 3 valid, 0 differed", text)

    def test_no_confirm(self):
        server = self.serve("differs-once")
        code, text, report = self.run_tool(server, "--no-confirm")
        self.assertEqual((code, report["verdict"], report["confirm"]), (1, "divergence", False))
        self.assertEqual(server.loads, 12)
        self.assertNotIn("econd test", text)
        self.assertIn("Second test: off", self.notes.getvalue())
        self.assertIsNone(report["summary"]["probes_confirmed"])

    def test_a_second_test_that_proves_nothing(self):
        """Other answers, a failed request and a cold request that reused something."""
        def other(server, reply):
            if reply["message"]["content"].endswith("changed"):
                reply["message"]["content"] += " again"

        def leak(server, reply):
            reply["prompt_eval_cached_count"] = reply["prompt_eval_cached_count"] or 3

        def model(server, reply):
            server.vram_by_load = lambda n: 50

        for change, status, verdict in (
                (other, "other_answers", "no_verdict_difference_not_confirmed"),
                (leak, "not_valid", "no_verdict_difference_not_confirmed"),
                (None, "failed", "no_verdict_difference_not_confirmed"),
                (model, "not_valid", "no_verdict_setup_changed")):
            with self.subTest(status):
                server = self.serve("differs")
                chat = server.chat

                def changed(body):
                    if len(server.bodies) >= 6 and body["messages"]:    # the second test
                        if change is None:
                            return 500, {"error": "x"}
                        code, reply = chat(body)
                        change(server, reply)
                        return code, reply
                    return chat(body)

                server.chat = changed
                code, text, report = self.run_tool(server, "--n", "1")
                self.assertEqual((code, report["verdict"]), (2, verdict), text)
                self.assertEqual(report["probes"][0]["second_test"]["status"], status)
                self.assertEqual(report["summary"]["probes_diverged"], 0)

    def test_one_confirmed_probe_is_enough_and_the_rest_do_not_count(self):
        server = self.serve("differs-once")
        first = cachecheck.builtin_probes()[0]["messages"][0]["content"]
        chat = server.chat

        def mixed(body):
            server.kind = "differs" if body["messages"] and (
                body["messages"][0]["content"] == first) else "differs-once"
            return chat(body)

        server.chat = mixed
        code, _, report = self.run_tool(server)
        self.assertEqual((code, report["summary"]["probes_diverged"]), (1, 1))
        self.assertEqual([r["second_test"]["status"] for r in report["probes"]],
                         ["confirmed", "no_difference", "no_difference"])

    def test_the_loads_are_stated_first(self):
        server = self.serve("differs")
        self.run_tool(server, "--n", "3")
        notes = self.notes.getvalue().splitlines()
        self.assertEqual(notes[0], "3 probes: 18 requests and about 12 model loads.")
        self.assertEqual(notes[1], "Second test: a probe that differs is tested once more. That "
                         "adds at most 18 requests and 12 model loads, and none if no probe "
                         "differs.")
        self.assertEqual(server.loads, 12 + 12)

    def test_the_first_lines_are_the_result(self):
        """Without a difference, and with one: what was asked, how many changed, one example."""
        with mock.patch.object(local_runtime.time, "strftime", return_value="DATE"):
            code, text, _ = self.run_tool(self.serve("reuses"))
        self.assertEqual(code, 0)
        head, _, block = text.replace(self.out, "OUT").partition("---- llm-cachecheck result ")
        self.assertEqual(head, """\
ollama 0.0.0-fake, model fake-model:1b
model digest: %s
probe  1/3: same
probe  2/3: same
probe  3/3: same

Asked: 3 conversations of two turns, each with the cache in use and again after the model was unloaded.
0 of 3 answers differed with the cache in use.
What to do next: Check your own conversations. Add --probes FILE.
  median prompt time: warm 12.0 ms, cold 32.0 ms (timing does not prove reuse)
verdict: no_difference_detected (exit 0)
Report written to OUT. It holds every answer.

""" % DIGEST)
        self.assertIn("mode: local (ollama)\n", block)
        self.assertIn("probes: 3 planned, 3 valid, 0 differed\n", block)
        self.assertNotIn("econd test", block)

        code, text, _ = self.run_tool(self.serve("differs"))
        self.assertEqual(code, 1)
        order = [text.index(part) for part in (
            "Same conversation, same settings, two answers (probe 1):", "If the train had left", "words ok",
            "words changed", "Asked: 3 conversations", "3 of 3 answers differed with the cache",
            "Second test: 3 of 3", "What to do next: Run it again before", "verdict: divergence (exit 1)")]
        self.assertEqual(order, sorted(order))
        # No example without a finding, with --no-text, or from the user's own conversations.
        for kind, extra in (("differs-once", ()), ("differs", ("--no-text",))):
            text = self.run_tool(self.serve(kind), *extra)[1]
            self.assertNotIn("two answers (probe", text)
            self.assertNotIn("words changed", text)


if __name__ == "__main__":
    unittest.main()
