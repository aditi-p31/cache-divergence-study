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
from unittest import mock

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
        plain = self.path == "/v1/completions"
        if plain != ("--plain" in flags) or plain and "messages" in body:
            return self.send(400, b"{}")
        text = body["prompt"] if plain else "".join(m["content"] or "" for m in body["messages"])
        calls.append(body)
        cached = 0 if "--no-cache" in flags or text not in seen else len(text) - 1
        if cached and "--little" in flags: cached = 2
        if cached and "--full" in flags: cached = len(text)
        last[:] = [time.time() + 0.2, hits[0], prompts[0]]
        hits[0] += cached
        prompts[0] += len(text) + (5 if "--busy" in flags else 0)
        seen[text] = seen.get(text, 0) + 1
        reply = "Rank: B, A. " + ("I like %s." % text[:5])
        if "flip" in text and cached: reply = "Rank: A, B. " + reply[12:]
        if "word" in text and cached: reply += " Changed."
        if "shaky" in text: reply += " %d" % len(calls)
        if "empty" in text: reply = ""
        if "product" in text: reply = "17 x 23 = 391"
        if "product off" in text and cached: reply = "391 was wrong, the answer is 392"
        if "show fields" in text: reply = ", ".join(body)
        usage = {"prompt_tokens": len(text), "completion_tokens": len(reply) or 1}
        if "--no-counts" not in flags and not ("--no-zero" in flags and not cached):
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        out = {"id": "%d-%d" % (os.getpid(), len(calls)), "object": "chat.completion", "model": body.get("model"),
               "usage": usage, "choices": [{"index": 0, "finish_reason": "length" if "cut" in text else "stop",
               "message": {"role": "assistant", "content": reply}}]}
        if body.get("tools") and not ("skips" in text and cached or "never" in text):
            # The id is new each time, and so are the spaces and the order of the arguments.
            given = '{"city":"Paris","unit":"C"}' if len(calls) % 2 else '{"unit": "C", "city": "Paris"}'
            if "wrong city" in text and cached: given = '{"city":"Rome","unit":"C"}'
            if "not json" in text: given = '{"city":'
            out["choices"][0].update(finish_reason="tool_calls", message={"role": "assistant", "content": None,
                "tool_calls": [{"id": "call-%d" % len(calls), "type": "function",
                                "function": {"name": "" if "no name" in text else "get_weather", "arguments": given}}]})
        if plain and "--wrong-object" not in flags:
            out["object"] = "text_completion"
            choice = out["choices"][0]
            choice["text"] = choice.pop("message")["content"]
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
            model = [] if "--as-is" in argv else ["--model", "m"]
            code = repeat.main(["--base-url", self.url, "--out", self.path("r.json")] + model + list(argv))
        report = None
        if os.path.exists(self.path("r.json")):
            with open(self.path("r.json")) as fh:
                report = json.load(fh)
        self.assertFalse(fresh_server.port_in_use("127.0.0.1", self.port), "the server still runs")
        return code, report, out.getvalue(), err.getvalue()

    def refused(self, *argv):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            repeat.main(["--base-url", self.url, "--out", self.path("r.json")] + list(argv))
        self.assertEqual(stop.exception.code, 2)
        return err.getvalue()


class ControlNoteTest(unittest.TestCase):
    def setUp(self):
        cold = dict(answer="猫abc", cached_tokens=0, prompt_tokens=12, finish_reason="stop")
        warm = dict(cold, answer="猫abd", cached_tokens=11)
        self.on = [cold.copy(), warm.copy(), warm.copy()]
        self.off = [cold.copy() for _ in range(3)]

    def test_code_points_prefixes_and_different_stops(self):
        result = repeat.control_note(self.on, self.off)
        self.assertIn("Matching replies on 2 hits (11/12 tokens reused each)", result)
        self.assertIn("All finished with stop.", result)
        self.assertNotIn("estimates", result)
        self.assertIn("character index 3.", result)
        self.assertNotIn("猫", result)
        for row in self.on[1:]:
            row.update(answer="猫abcde", finish_reason="length")
        self.assertIn("character index 4.", repeat.control_note(self.on, self.off))
        for row in self.on[1:]:
            row.update(answer="猫abc")
        self.assertIn("Same text. Finish reason changed from stop to length.", repeat.control_note(self.on, self.off))

    def test_estimates_qualify_even_an_inconclusive_result(self):
        self.off[-1]["cached_tokens_from"] = "server counters"
        self.on[1]["cached_tokens"] = None
        note = repeat.control_note(self.on, self.off)
        self.assertIn("estimates from server counters", note)
        self.assertIn("Missing or invalid cache count.", note)

    def test_controls_that_do_not_match(self):
        for side, index, field, value, reason in [
                ("on", 0, "problem", "private error", "Incomplete"),
                ("off", 1, "finish_reason", None, "unusual finish"),
                ("on", 2, "prompt_tokens", None, "invalid prompt"),
                ("off", 1, "prompt_tokens", 13, "counts differ"),
                ("off", 0, "cached_tokens", False, "invalid cache"),
                ("off", 2, "cached_tokens", None, "invalid cache"),
                ("on", 1, "cached_tokens", 13, "invalid cache"),
                ("off", 2, "cached_tokens", 1, "control reused"),
                ("on", 0, "cached_tokens", 3, "first request already"),
                ("on", 1, "cached_tokens", 0, "no hit"),
                ("on", 2, "cached_tokens", 7, "different numbers"),
                ("off", 1, "finish_reason", "length", "control replies vary"),
                ("on", 0, "answer", "private text", "first replies already differ"),
                ("on", 2, "answer", "private text", "repeated hits vary")]:
            with self.subTest(side=side, index=index, field=field, value=value):
                on, off = list(self.on), list(self.off)
                rows = on if side == "on" else off
                rows[index] = dict(rows[index], **{field: value})
                note = repeat.control_note(on, off)
                self.assertIn(reason, note)
                self.assertNotIn("private", note)
        self.assertIn("Only one hit", repeat.control_note(self.on[:2], self.off[:2]))

    def test_partial_counts_are_not_a_zero_or_a_false_range(self):
        def part(*counts):
            rows = [[dict(value="same", cached_tokens=n, prompt_tokens=10)] for n in counts]
            return repeat.summarize([dict(id="p", group=None)], rows, len(counts))
        first = part(None, 7, 9)
        out = io.StringIO()
        with redirect_stdout(out):
            repeat.show("server", first)
        self.assertIn("cached tokens ?, 7, 9", out.getvalue())
        self.assertEqual(first["cache_use"], "used (1 of 3 counts missing)")
        self.assertEqual(repeat.decide(dict(on=first), None), (0, None))
        second = part(None, 0, 0)
        self.assertEqual(second["cache_use"], "no reported hits (1 of 3 counts missing)")
        code, reason = repeat.decide(dict(on=second, off=part(0, 0, 0)), None)
        self.assertEqual(code, 2)
        self.assertIn("unknown", reason)


class CacheExpectations(Case):
    def test_explicit_empty_command_does_not_drop_a_control(self):
        for option in ("--start", "--cache-off"):
            for blank in ("", "   ", "\t"):
                args = ["--base-url", self.url]
                if option == "--cache-off":
                    args.extend(["--start", self.start])
                with self.subTest(option=option, blank=blank), redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as stopped:
                        repeat.checked(repeat.build_parser(), args + [option + "=" + blank])
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertIn(option + " cannot be empty", err.getvalue())

    def test_miss_then_hit_and_clean_control(self):
        path = self.prompts({"id": "my-private-id", "prompt": "steady", "expect_cache": ["miss", "hit"]})
        code, report, text, _ = self.run_repeat(path, "--passes", "2", "--start", self.start, "--cache-off=--no-cache")
        self.assertEqual(code, 0, text)
        self.assertEqual(report["summary"]["cache_expectations"],
                         dict(total=4, matched=4, mismatched=0, unverified=0))
        self.assertEqual(report["probes"]["on"][0]["expect_cache"], ["miss", "hit"])
        self.assertEqual(report["probes"]["off"][0]["expect_cache"], ["miss", "miss"])
        self.assertIn("4 matched", text)
        self.assertNotIn("my-private-id", text.split("---- llm-cachecheck-repeat result ----")[-1])

    def test_constant_answers_can_hide_a_failed_bypass(self):
        path = self.prompts({"prompt": "steady", "expect_cache": "miss"})
        code, report, text, _ = self.run_repeat(path, "--passes", "3", "--start", self.start)
        self.assertEqual(code, 2, text)
        self.assertEqual(report["summary"]["cache_on"]["changed"], 0)
        self.assertEqual(report["summary"]["cache_expectations"],
                         dict(total=3, matched=1, mismatched=2, unverified=0))
        self.assertEqual(report["probes"]["on"][0]["cache_checks"], ["matched", "mismatched", "mismatched"])

    def test_an_answer_change_still_fails_with_correct_cache_counts(self):
        path = self.prompts({"prompt": "flip now", "expect_cache": ["miss", "hit"]})
        code, report, text, _ = self.run_repeat(path, "--passes", "2", "--start", self.start + " --plain",
                                                "--completions")
        self.assertEqual(code, 1, text)
        self.assertEqual(report["summary"]["cache_expectations"]["matched"], 2)

    def test_estimated_counts_cannot_certify_the_request(self):
        path = self.prompts({"prompt": "steady", "expect_cache": "reported"})
        code, report, text, _ = self.run_repeat(path, "--passes", "2", "--start",
                                                self.start + " --metrics --no-counts")
        self.assertEqual(code, 2, text)
        self.assertEqual(report["answers"]["on"][0][0]["cached_tokens_from"], "server counters")
        self.assertEqual(report["summary"]["cache_expectations"]["unverified"], 2)

    def test_missing_or_invalid_is_never_a_miss(self):
        reply = dict(prompt_tokens=12, cached_tokens=0)
        for changed in (dict(prompt_tokens=0), dict(prompt_tokens=None), dict(prompt_tokens=True),
                        dict(cached_tokens=-1), dict(cached_tokens=13), dict(cached_tokens=None),
                        dict(cached_tokens=False), dict(cached_tokens=0.0), dict(problem="empty answer")):
            for wanted in ("miss", "hit", "reported"):
                self.assertEqual(repeat.cache_check(dict(reply, **changed), wanted), "unverified")
        self.assertEqual(repeat.cache_check(reply, "miss"), "matched")
        self.assertEqual(repeat.cache_check(reply, "hit"), "mismatched")
        self.assertEqual(repeat.cache_check(dict(reply, cached_tokens=12), "hit"), "matched")

    def test_a_full_hit_is_every_token_of_the_prompt(self):
        row = dict(prompt_tokens=80, cached_tokens=64)
        self.assertEqual([repeat.cache_check(row, want) for want in ("full", "hit", "reported", "miss")],
                         ["mismatched", "matched", "matched", "mismatched"])
        row["cached_tokens"] = 80
        self.assertEqual([repeat.cache_check(row, want) for want in ("full", "hit", "reported", "miss")],
                         ["matched", "matched", "matched", "mismatched"])
        for changed in (dict(cached_tokens=None), dict(prompt_tokens=None), dict(cached_tokens=81),
                        dict(cached_tokens_from="server counters"), dict(problem="request failed")):
            self.assertEqual(repeat.cache_check(dict(row, **changed), "full"), "unverified")
        path = self.prompts({"prompt": "steady", "expect_cache": ["miss", "full", "full"]})
        code, report, text, _ = self.run_repeat(path, "--passes", "3", "--in-a-row", "--start", self.start + " --full")
        self.assertEqual(code, 0, text)
        self.assertEqual(report["summary"]["cache_expectations"]["matched"], 3)
        os.remove(self.path("r.json"))
        # The same answers and a hit on both repeats, but one token of the prompt was not reused.
        code, report, text, _ = self.run_repeat(path, "--passes", "3", "--in-a-row", "--start", self.start)
        self.assertEqual((code, report["summary"]["cache_on"]["changed"]), (2, 0), text)
        self.assertEqual(report["probes"]["on"][0]["cache_checks"], ["matched", "mismatched", "mismatched"])
        self.assertIn("   not the full prompt in pass 2, 3\n", text)
        os.remove(self.path("r.json"))
        code, report, text, _ = self.run_repeat(path, "--passes", "3", "--in-a-row", "--start", self.start + " --no-counts")
        self.assertEqual((code, report["summary"]["cache_expectations"]["unverified"]), (2, 3), text)
        self.assertNotIn("not the full prompt", text)

    def test_expectations_are_not_in_the_model_request(self):
        path = self.prompts({"request": {"messages": [{"role": "user", "content": "steady"}],
                                         "cache_prompt": False}, "expect_cache": "miss"})
        rows, _ = repeat.read_prompts(path, passes=3)
        args = mock.Mock(model="m", temperature=0, seed=42, max_tokens=32, no_thinking=False)
        request = repeat.body_of(rows[0], args)
        self.assertIs(request["cache_prompt"], False)
        self.assertNotIn("expect_cache", request)

    def test_bad_expectations_rejected_before_network_access(self):
        for invalid in ("", "HIT", False, 0, None, {}, [], ["hit"], ["miss", 1], ["hit", "hit", "hit"]):
            path = self.prompts({"prompt": "steady", "expect_cache": invalid})
            with self.assertRaisesRegex(repeat.ProbeFileError, "expect_cache"):
                repeat.read_prompts(path, passes=2)
        for path in [self.prompts({"prompt": "steady", "expect_cache": "hit"}, "second"),
                     self.prompts("first", {"prompt": "steady", "expect_cache": "hit"}),
                     self.prompts({"request": {"messages": [{"role": "user", "content": "test"}],
                                               "expect_cache": "miss"}})]:
            with self.assertRaisesRegex(repeat.ProbeFileError, "expect_cache"):
                repeat.read_prompts(path, passes=2)

    def test_legacy_missing_counts_remain_an_answer_only_comparison(self):
        path = self.prompts("steady")
        code, report, text, _ = self.run_repeat(path, "--passes", "2", "--start", self.start + " --no-counts")
        self.assertEqual(code, 0, text)
        self.assertNotIn("cache_expectations", report["summary"])
        self.assertNotIn("expect_cache", report["probes"]["on"][0])


class RepeatTest(Case):
    def test_one_fresh_process_per_prompt_and_condition(self):
        file = self.prompts({"id": "first", "prompt": "flip here"},
                            {"id": "private-name", "prompt": "flip here"}, "steady")
        code, report, out, err = self.run_repeat(file, "--start", self.start, "--passes", "3",
                                                 "--restart-per-prompt", "--cache-off=--no-cache",
                                                 "--show-controls")
        self.assertEqual(code, 1, err)
        self.assertTrue(report["restart_per_prompt"] and report["in_a_row"])
        self.assertEqual(report["summary"]["across"]["ids"], ["first", "private-name"])
        self.assertEqual([p["cached_tokens"] for p in report["probes"]["on"]],
                         [[0, 8, 8], [0, 8, 8], [0, 5, 5]])
        self.assertEqual([p["cached_tokens"] for p in report["probes"]["off"]], [[0, 0, 0]] * 3)
        self.assertEqual(sum(n.endswith(".server.log") for n in os.listdir(self.folder)), 6)
        self.assertEqual(out.count("First reply matches all controls."), 3)
        self.assertIn("fresh process per prompt", out)
        self.assertNotIn("private-name", err + " ".join(os.listdir(self.folder)))

    def test_restart_without_control_and_plain_prompts(self):
        file = self.prompts({"id": "a", "prompt": "one"}, {"id": "b", "prompt": "one"})
        code, report, out, _ = self.run_repeat(file, "--start", self.start + " --plain", "--passes", "2",
                                               "--completions", "--restart-per-prompt")
        self.assertEqual(code, 0, out)
        self.assertEqual([p["cached_tokens"] for p in report["probes"]["on"]], [[0, 2], [0, 2]])
        self.assertEqual(set(report["answers"]), {"on"})

    def test_restart_needs_a_local_serial_process(self):
        for args in ([], ["--start", self.start, "--at-once", "2"]):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                repeat.main(["--base-url", self.url, "--restart-per-prompt"] + args)
            self.assertIn("--restart-per-prompt needs", err.getvalue())

    def test_raw_completion_passes_do_not_append_an_answer(self):
        file = self.prompts({"prompt": "  flip here  "},
                            {"request": {"prompt": "日本語 text", "cache_salt": "private-salt", "max_tokens": 24}})
        code, report, out, err = self.run_repeat(file, "--completions", "--start", self.start + " --plain",
                                                 "--passes", "3", "--in-a-row", "--cache-off=--no-cache",
                                                 "--show-controls")
        self.assertEqual(code, 1, out + err)
        self.assertEqual(report["endpoint"], "completions")
        self.assertIn("endpoint: /v1/completions", out)
        self.assertEqual(report["summary"]["across"]["ids"], ["1"])
        self.assertEqual(report["probes"]["on"][0]["cached_tokens"], [0, 12, 12])
        self.assertEqual(report["probes"]["on"][1]["cached_tokens"], [0, 7, 7])
        self.assertIn("Matching replies on 2 hits", out)
        self.assertNotIn("private-salt", out + json.dumps(report))
        prompts, _ = repeat.read_prompts(file, True)
        args = repeat.checked(repeat.build_parser(), ["--base-url", self.url, "--completions"])
        self.assertEqual(repeat.body_of(prompts[1], args),
                         dict(prompt="日本語 text", max_tokens=24, cache_salt="private-salt", seed=42, temperature=0))
        builtin, _ = repeat.read_prompts(None, True)
        self.assertTrue(all(set(p["request"]) == {"prompt"} for p in builtin))

    def test_plain_completion_needs_a_plain_reply(self):
        code, report, _, err = self.run_repeat(self.prompts("raw text"), "--completions", "--passes", "2",
                                                "--start", self.start + " --plain --wrong-object")
        self.assertEqual((code, report), (2, None))
        self.assertIn("expected exactly one text completion", err)

    def test_completion_files_that_cannot_be_compared(self):
        for row in ({"messages": [{"content": "chat"}]}, {"prompt": ["two", "items"]},
                    {"request": {"prompt": "x", "messages": []}}, {"request": {"prompt": "a", "echo": True}},
                    {"request": {"prompt": "x", "suffix": "y"}}, {"request": {"prompt": "x", "n": 2}},
                    {"request": {"prompt": "x", "stream": True}}, {"request": None}, {"prompt": ""}):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                repeat.main([self.prompts(row), "--base-url", self.url, "--completions"])
            self.assertEqual(stop.exception.code, 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            repeat.main(["--base-url", self.url, "--completions", "--no-thinking"])

    def test_optional_controls_leave_the_report_and_verdict_alone(self):
        args = (self.prompts("word secret", "steady secret"), "--start", self.start, "--passes", "3",
                "--cache-off=--no-cache", "--answer", r"Rank: ([AB], [AB])")
        expected, plain, normal, _ = self.run_repeat(*args)
        os.remove(self.path("r.json"))
        code, with_checks, out, _ = self.run_repeat(*args, "--show-controls")
        self.assertEqual((expected, code), (0, 0))
        for data in (plain, with_checks):
            del data["started_utc"]
        self.assertEqual(plain, with_checks)
        title = "Controls in prompt order"
        self.assertNotIn(title, normal)
        note = out.split(title)[1].split("\n\n")[0]
        self.assertIn("1. First reply matches all controls.", note)
        self.assertIn("character index", note)
        self.assertIn("2. First reply matches all controls.", note)
        self.assertIn("Same text.", note)
        self.assertNotIn("secret", note)
        self.assertNotIn("Rank", note)
        self.assertNotIn(title, out.split("---- llm-cachecheck-repeat result ----")[1])

    def test_show_controls_requires_a_control_run(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as err:
            repeat.main(["--base-url", self.url, "--show-controls"])
        self.assertIn("--show-controls needs --cache-off", err.getvalue())

    def test_controls_identify_counts_from_metrics(self):
        code, report, out, _ = self.run_repeat(self.prompts("steady one"), "--start",
                                               self.start + " --no-zero --metrics",
                                               "--cache-off=--no-cache", "--show-controls")
        self.assertEqual(code, 0, out)
        self.assertEqual(report["answers"]["on"][0][0]["cached_tokens_from"], "server counters")
        self.assertIn("Counts include estimates from server counters. Use an isolated server.", out)
        self.assertIn("Matching replies on 4 hits (9/10 tokens reused each)", out)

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

    def test_tool_calls_are_part_of_the_answer(self):
        def row(name):
            return {"id": name, "request": {"messages": [{"role": "user", "content": name}], "max_tokens": 9,
                                            "tools": [{"type": "function", "function": {"name": "get_weather"}}]}}
        file = self.prompts(row("steady"), row("skips it"), row("wrong city"), row("not json"), "plain text")
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--cache-off=--no-cache", "--passes", "3",
                                               "--show-controls")
        self.assertEqual(code, 1, out)
        self.assertEqual(report["summary"]["across"], {"prompts": 5, "steady_without_cache": 5,
                                                       "different_with_cache": 2, "ids": ["skips it", "wrong city"]})
        self.assertRegex(out, r"steady +all 3 the same .*   tools called: get_weather\n")
        self.assertRegex(out, r"skips it +pass 1 differs.*   tools called: get_weather, then none   changed: tool skipped\n")
        self.assertRegex(out, r"wrong city +pass 1 differs.*   tools called: get_weather   changed: arguments\n")
        self.assertRegex(out, r"plain text +all 3 the same   cached tokens 0, then 9\n")
        self.assertIn("The tool calls differ. Finish reason changed from tool_calls to stop.", out)
        self.assertEqual(report["probes"]["on"][1]["tools"], [["get_weather"], [], []])
        self.assertEqual(report["answers"]["on"][0][0]["tool_calls"], [["get_weather", '{"city": "Paris", "unit": "C"}']])
        self.assertNotIn("tool_calls", report["answers"]["on"][0][4])
        shared = out.split("---- llm-cachecheck-repeat result ----")[1]
        self.assertIn("  tool calls: 3 called a tool in every pass, 1 only in some, 0 never\n"
                      "  what changed: tool skipped 1, arguments 1\n", shared)
        self.assertIn("  tool calls: 4 called a tool in every pass, 0 only in some, 0 never\n", shared)
        self.assertNotIn("get_weather", shared)

    def test_tools_only_ignores_the_wording(self):
        def row(text):
            return {"id": text, "request": {"messages": [{"role": "user", "content": text}], "tools": [{}]}}
        file = self.prompts(row("never shaky"), row("never calm"))
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--passes", "3")
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"never shaky +changes between.*   tools called: none   changed: wording\n")
        self.assertRegex(out, r"never calm +all 3 the same .*   tools called: none\n")
        self.assertIn("  tool calls: 0 called a tool in every pass, 0 only in some, 2 never\n  what changed: wording 1\n", out)
        os.remove(self.path("r.json"))
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--passes", "3", "--tools-only")
        self.assertEqual((code, report["tools_only"]), (0, True), out)
        self.assertIn("compared: tool calls only, not the text\n", out)
        self.assertNotIn("changed: ", out.split("---- llm")[0])
        os.remove(self.path("r.json"))
        for text in ("skips", "wrong city"):
            code, _, out, _ = self.run_repeat(self.prompts(row(text)), "--start", self.start, "--tools-only")
            self.assertEqual(code, 1, out)
            os.remove(self.path("r.json"))
        self.assertIn('needs "tools" in every request', self.refused(self.prompts("calm"), "--tools-only"))
        self.assertIn("need a prompt file", self.refused("--tools-only"))
        self.assertIn("does not go with --answer", self.refused(file, "--tools-only", "--answer", "x"))

    def test_an_expected_answer(self):
        last = ("--answer", r"(-?\d+)\D*$", "--passes", "3", "--start", self.start + " --full")
        def row(text, want="391", **more):
            return dict({"id": text, "prompt": text, "expect_answer": want}, **more)
        code, report, out, _ = self.run_repeat(self.prompts(row("product"), {"prompt": "product free"}), *last)
        self.assertEqual(code, 0, out)
        self.assertEqual(report["summary"]["answer_expectations"], {"on": dict(total=3, right=3, wrong=0, unverified=0)})
        self.assertIn("  expected answer: 3 of 3 right, 0 wrong, 0 unverified\n", out)
        self.assertNotIn("expect_answer", report["probes"]["on"][1])
        os.remove(self.path("r.json"))
        # The same wrong answer in every pass fails, and so does one that only mentions the right number.
        for text, want, wrong in (("product", "39", 3), ("product", "1391", 3), ("product", "-391", 3), ("product off", "391", 2)):
            code, report, out, _ = self.run_repeat(self.prompts(row(text, want)), *last)
            self.assertEqual((code, report["summary"]["answer_expectations"]["on"]["wrong"]), (1, wrong), out)
            self.assertIn("%d of 3 answers are not the expected one." % wrong, out)
            self.assertIn("   not the expected answer in pass %s\n" % ("2, 3" if wrong == 2 else "1, 2, 3"), out)
            shared = out.split("---- llm-cachecheck-repeat result ----")[1]
            self.assertNotIn("391", shared.replace(last[1], ""))
            os.remove(self.path("r.json"))
        # Without --answer the whole reply counts.
        code, _, out, _ = self.run_repeat(self.prompts(row("product", " 17 x 23 = 391 ")), *last[2:])
        self.assertEqual(code, 0, out)
        os.remove(self.path("r.json"))
        # A reply that was cut off is no proof, also when it holds the right number.
        code, report, out, _ = self.run_repeat(self.prompts(row("product cut")), *last)
        self.assertEqual((code, report["summary"]["answer_expectations"]["on"]["unverified"]), (2, 3), out)
        self.assertIn("could not be checked. A reply was cut off", out)
        os.remove(self.path("r.json"))
        # A wrong answer is named even if the cache pattern is open.
        code, report, out, _ = self.run_repeat(self.prompts(row("product", "5", expect_cache="full")), *last)
        self.assertEqual(code, 2, out)
        self.assertRegex(report["summary"]["reason"], r"not the expected one\. Cache expectations failed")
        for bad in ("", " ", 391, None, ["391"]):
            with self.assertRaisesRegex(repeat.ProbeFileError, "expect_answer"):
                repeat.read_prompts(self.prompts(row("x", bad)), passes=2)
        with self.assertRaisesRegex(repeat.ProbeFileError, "beside request"):
            repeat.read_prompts(self.prompts({"request": {"messages": [{"role": "user", "content": "x"}], "expect_answer": "1"}}), passes=2)
        rows, _ = repeat.read_prompts(self.prompts(row("x")), passes=2)
        self.assertNotIn("expect_answer", repeat.body_of(rows[0], mock.Mock(model="m", temperature=0, seed=42, max_tokens=32, no_thinking=False)))

    def test_an_expected_tool_that_is_not_called(self):
        def row(text, tool="get_weather", name="get_weather", **more):
            return dict({"id": text, "expect_tool": tool, "request": {
                "messages": [{"role": "user", "content": text}],
                "tools": [{"type": "function", "function": {"name": name}}]}}, **more)
        plain = {"id": "free", "request": {"messages": [{"role": "user", "content": "never free"}], "tools": [{}]}}
        # Both passes skip the tool. The answers repeat, and it still fails.
        code, report, out, _ = self.run_repeat(self.prompts(row("steady"), row("never"), plain), "--start", self.start,
                                               "--passes", "2", "--tools-only")
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"never +all 2 the same .*   tools called: none   expected: get_weather\n")
        self.assertRegex(out, r"steady .*   tools called: get_weather\n")
        self.assertIn("The expected tool was not called in 2 of 4 answers.\n", out)
        shared = out.split("---- llm-cachecheck-repeat result ----")[1]
        self.assertIn("  expected tool: called as expected in 2 of 4 answers, 2 missed, 0 with wrong arguments, 0 unverified\n", shared)
        self.assertNotIn("get_weather", shared)
        self.assertEqual(report["summary"]["tool_expectations"], {
            "on": dict(total=4, called=2, missed=2, wrong_arguments=0, unverified=0)})
        self.assertEqual([r.get("tool_checks") for r in report["probes"]["on"]], [["called"] * 2, ["missed"] * 2, None])
        os.remove(self.path("r.json"))
        # The run without the cache has its own counts, and the server never sees the expectation.
        code, report, out, _ = self.run_repeat(self.prompts(row("skips"), row("show fields never")), "--start", self.start,
                                               "--cache-off=--no-cache", "--passes", "2")
        self.assertEqual(code, 1, out)
        self.assertEqual(report["summary"]["tool_expectations"], {
            "on": dict(total=4, called=1, missed=3, wrong_arguments=0, unverified=0),
            "off": dict(total=4, called=2, missed=2, wrong_arguments=0, unverified=0)})
        self.assertNotIn("expect_tool", report["answers"]["on"][0][1]["answer"])
        os.remove(self.path("r.json"))
        code, report, out, _ = self.run_repeat(self.prompts(row("steady"), row("calm")), "--start", self.start)
        self.assertEqual((code, report["summary"]["reason"]), (0, None), out)
        self.assertIn("  expected tool: called as expected in 10 of 10 answers, 0 missed, 0 with wrong arguments, "
                      "0 unverified\n", out)
        os.remove(self.path("r.json"))
        # A failed request is not a missed call, and it does not hide one.
        code, report, out, _ = self.run_repeat(self.prompts(row("refuse"), row("calm")), "--start", self.start, "--passes", "2")
        self.assertEqual(code, 2, out)
        self.assertEqual(report["summary"]["tool_expectations"]["on"], dict(
            total=4, called=2, missed=0, wrong_arguments=0, unverified=2))
        os.remove(self.path("r.json"))
        code, report, out, _ = self.run_repeat(self.prompts(row("refuse"), row("never")), "--start", self.start, "--passes", "2")
        self.assertEqual(code, 1, out)
        self.assertIn("not called in 2 of 4 answers. Some prompts have no result", out)
        os.remove(self.path("r.json"))
        # An open question about the cache keeps its exit code, and the missed tool is still named.
        code, report, out, _ = self.run_repeat(self.prompts(row("never", expect_cache="hit")), "--start", self.start, "--passes", "2")
        self.assertEqual(code, 2, out)
        self.assertRegex(report["summary"]["reason"], r"not called in 2 of 2 answers\. Cache expectations failed")

    def test_an_expected_tool_with_wrong_arguments(self):
        def row(text, want, **more):
            return dict({"id": text, "expect_tool": "get_weather", "request": {
                "messages": [{"role": "user", "content": text}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}]}},
                **(dict(more, expect_arguments=want) if want else more))
        # The same wrong call in every pass repeats, and it still fails.
        code, report, out, _ = self.run_repeat(
            self.prompts(row("steady", {"city": "Rome", "unit": "C"}), row("calm", {"city": "Paris"})),
            "--start", self.start, "--passes", "2", "--tools-only")
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"steady +all 2 the same .*   tools called: get_weather   wrong arguments: city\n")
        self.assertRegex(out, r"calm .*   tools called: get_weather\n")
        self.assertIn("The expected tool had wrong arguments in 2 of 4 answers.\n", out)
        shared = out.split("---- llm-cachecheck-repeat result ----")[1]
        self.assertIn("called as expected in 2 of 4 answers, 0 missed, 2 with wrong arguments, 0 unverified\n", shared)
        self.assertNotIn("Rome", shared)
        self.assertNotIn("city", shared)
        self.assertEqual(report["probes"]["on"][0]["wrong_arguments"], ["city"])
        os.remove(self.path("r.json"))
        # The value changes on the cached pass.
        code, report, out, _ = self.run_repeat(self.prompts(row("wrong city", {"city": "Paris"})), "--start", self.start,
                                               "--passes", "2")
        self.assertEqual((code, report["probes"]["on"][0]["tool_checks"]), (1, ["called", "wrong_arguments"]), out)
        os.remove(self.path("r.json"))
        # Arguments that were cut off fail without expect_arguments too.
        code, report, out, _ = self.run_repeat(self.prompts(row("not json", None)), "--start", self.start, "--passes", "2")
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"wrong arguments: not readable\n")
        os.remove(self.path("r.json"))
        # The server never sees the expectation.
        code, report, out, _ = self.run_repeat(self.prompts(row("show fields never", {"city": "Paris"})), "--start", self.start,
                                               "--passes", "2")
        self.assertNotIn("expect", report["answers"]["on"][0][0]["answer"])

    def test_which_arguments_count_as_wrong(self):
        def wrong(want, *calls, tool="look"):
            prompt = {"expect_tool": "look"}
            return repeat.wrong_arguments([[tool, c] for c in calls], dict(prompt, expect_arguments=want) if want else prompt)
        self.assertEqual(wrong({"a": 1}, '{"a": 1.0, "more": true}'), [])
        self.assertEqual(wrong({"a": 1}, '{"a": true}'), ["a"])
        self.assertEqual(wrong({"a": 1}, '{"a": "1"}'), ["a"])
        self.assertEqual(wrong({"a": None}, "{}"), ["a"])
        self.assertEqual(wrong({"a": {"x": 1, "y": [2]}}, '{"a": {"y": [2], "x": 1}}'), [])
        self.assertEqual(wrong({"city": "\u5317\u4eac"}, '{"city": "\u5317\u4eac"}'), [])
        self.assertEqual(wrong({"a": 1, "b": 2}, '{"a": 1}'), ["b"])
        # Two calls of the tool: one right call is enough.
        self.assertEqual(wrong({"a": 1}, '{"a": 2}', '{"a": 1}'), [])
        self.assertEqual(wrong({"a": 1}, '{"a": 1', '{"a": 1}'), [])
        # A tool without parameters can come with no text at all.
        for text in ("", "{}", "null", None):
            self.assertEqual(wrong(None, text), [])
            self.assertEqual(wrong({"a": 1}, text), ["a"])
        self.assertEqual(wrong(None, '{"a":'), ["not readable"])

    def test_a_wrong_expected_tool_is_refused(self):
        messages, tools = [{"role": "user", "content": "calm"}], [{"function": {"name": "look"}}]
        for tool, request, words in (("buy", {"tools": tools}, "offers no tool"), ("look", {}, 'needs "tools"'),
                                     ("look", {"tools": []}, 'needs "tools"'), ("", {"tools": tools}, "name of one tool"),
                                     (["look"], {"tools": tools}, "name of one tool"),
                                     ("look", {"tools": tools, "expect_tool": "look"}, "beside request")):
            file = self.prompts({"expect_tool": tool, "request": dict(request, messages=messages)})
            with self.assertRaisesRegex(repeat.ProbeFileError, words):
                repeat.read_prompts(file, passes=2)
        with self.assertRaisesRegex(repeat.ProbeFileError, 'needs "tools"'):
            repeat.read_prompts(self.prompts({"prompt": "calm", "expect_tool": "look"}), passes=2)
        for row in ({"expect_arguments": {"a": 1}}, {"expect_tool": "look", "expect_arguments": "a"},
                    {"expect_tool": "look", "expect_arguments": {}}):
            with self.assertRaisesRegex(repeat.ProbeFileError, "expect_arguments needs expect_tool and an object"):
                repeat.read_prompts(self.prompts(dict(row, request={"messages": messages, "tools": tools})), passes=2)
        with self.assertRaisesRegex(repeat.ProbeFileError, "beside request"):
            repeat.read_prompts(self.prompts({"expect_tool": "look", "request": {
                "messages": messages, "tools": tools, "expect_arguments": {"a": 1}}}), passes=2)
        # A tool that the server runs by itself has no function name, so the name cannot be checked here.
        file = self.prompts({"expect_tool": "look", "request": {"messages": messages, "tools": [{"type": "web_search"}]}})
        self.assertEqual(repeat.read_prompts(file, passes=2)[0][0]["expect_tool"], "look")

    def test_what_changed_between_passes(self):
        def row(text, *calls):
            return {"answer": text, "tool_calls": [list(c) for c in calls]}
        a, b = ("look", "{}"), ("buy", "{}")
        for rows, want in (([row("", a), row("x"), row("x")], ["tool skipped"]),
                           ([row("", a), row("x"), row("y")], ["tool skipped", "wording"]),
                           ([row("", a), row("", b)], ["other tool"]),
                           ([row("", a), row("", a, a)], ["other tool"]),
                           ([row("", a), row("", ("look", "[]"))], ["arguments"]),
                           ([row("x", a), row("y", ("look", "[]"))], ["arguments", "wording"]),
                           ([row("x"), row("y")], ["wording"])):
            self.assertEqual(repeat.differences(rows), want)

    def test_as_is_adds_nothing(self):
        request = {"model": "m", "messages": [{"role": "user", "content": "show fields"}], "reasoning_effort": "none"}
        file = self.prompts({"id": "x", "request": request})
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--as-is")
        self.assertEqual((code, report["as_is"], report["seed"]), (0, True, None), out)
        self.assertEqual(report["answers"]["on"][0][0]["answer"], "model, messages, reasoning_effort")
        self.assertIn("temperature: not sent, seed: not sent, max tokens: not sent\n", out)
        self.assertIn("requests: sent as they are in the file\n", out)
        self.assertEqual(report["request_setting_notes"], {"model": "set in file", "temperature": "not sent",
                                                           "seed": "not sent", "max_tokens": "not sent"})
        os.remove(self.path("r.json"))
        code, _, out, _ = self.run_repeat(self.prompts({"request": dict(request, seed=1, max_completion_tokens=5)},
                                                       {"request": request}), "--start", self.start, "--as-is")
        self.assertIn("temperature: not sent, seed: varies by request, max tokens: varies by request\n", out)
        os.remove(self.path("r.json"))
        for more in (("--seed", "7"), ("--model", "m"), ("--no-thinking",), ("--max-tokens", "9")):
            self.assertIn("--as-is adds nothing", self.refused(file, "--as-is", *more))
        self.assertIn('needs a full "request"', self.refused(self.prompts("calm"), "--as-is"))

    def test_a_tool_call_without_a_name_is_no_answer(self):
        row = {"id": "x", "request": {"messages": [{"role": "user", "content": "no name"}], "tools": [{}]}}
        code, report, _, err = self.run_repeat(self.prompts(row), "--start", self.start)
        self.assertEqual((code, report), (2, None))
        self.assertIn("a tool call without a function name", err)

    def test_a_tool_call_beside_an_answer_filter(self):
        row = {"id": "x", "request": {"messages": [{"role": "user", "content": "skips"}], "tools": [{}]}}
        code, report, out, _ = self.run_repeat(self.prompts(row), "--start", self.start, "--answer", "Rank: (.*)")
        self.assertEqual(code, 1, out)
        self.assertEqual(report["probes"]["on"][0]["problems"], [])

    def test_groups_and_full_requests(self):
        request = {"messages": [{"role": "user", "content": "flip it"}], "temperature": 0.5, "max_tokens": 7}
        file = self.prompts({"id": "x", "group": "secret name", "request": request},
                            {"id": "y", "group": "other", "messages": [{"role": "user", "content": "calm"}]})
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--passes", "3")
        self.assertEqual(code, 1, out)
        self.assertIn("group 1: 0 of 1 changed\n  group 2: 1 of 1 changed", out)
        self.assertNotIn("secret name", out)
        self.assertIn("temperature: varies by request, seed: 42, max tokens: varies by request", out)
        self.assertIsNone(report["temperature"])
        self.assertIsNone(report["max_tokens"])
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["request_setting_notes"], {"temperature": "varies by request",
                                                            "max_tokens": "varies by request"})
        args = repeat.checked(repeat.build_parser(), ["--base-url", self.url, "--model", "m", "--no-thinking"])
        body = repeat.body_of({"request": request}, args)
        self.assertEqual((body["temperature"], body["max_tokens"], body["seed"]), (0.5, 7, 42))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_same_limits_in_both_request_formats(self):
        req = {"messages": [{"role": "user", "content": "hello"}], "temperature": 0.25,
               "model": "private-model", "seed": 0}
        file = self.prompts({"request": dict(req, max_completion_tokens=96)},
                            {"request": dict(req, max_tokens=96)})
        code, report, out, _ = self.run_repeat(file, "--start", self.start, "--passes", "2")
        self.assertEqual(code, 0, out)
        self.assertIn("temperature: 0.25, seed: 0, max tokens: 96", out)
        self.assertIn("model: set in file", out)
        self.assertNotIn("private-model", out + json.dumps(report))
        self.assertEqual((report["temperature"], report["seed"], report["max_tokens"]), (0.25, 0, 96))
        self.assertIsNone(report["model"])
        self.assertEqual(report["request_setting_notes"], {"model": "set in file"})

    def test_no_guess_for_ambiguous_or_unprintable_settings(self):
        args = repeat.checked(repeat.build_parser(), ["--base-url", self.url])
        req = dict(max_completion_tokens=9, max_tokens=8, seed="private-seed", temperature=None)
        info = repeat.request_settings(args, [{"request": req}])
        self.assertIsNone(info["max_tokens"])
        self.assertIsNone(info["temperature"])
        self.assertIsNone(info["seed"])
        self.assertNotIn("private-seed", json.dumps(info))
        self.assertEqual(info["request_setting_notes"]["max_tokens"], "two limits in file")
        info = repeat.request_settings(args, [{"request": dict(seed=True, max_tokens=False)}])
        self.assertIsNone(info["seed"])
        self.assertIsNone(info["max_tokens"])
        self.assertEqual(repeat.request_settings(args, [{"request": {}}]),
                         dict(seed=42, temperature=0, max_tokens=256, model=None))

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


class CounterTest(unittest.TestCase):
    @staticmethod
    def snapshot(prompts, hits, label='engine="0"'):
        return ('vllm:prompt_tokens_total{%s} %s\n' % (label, prompts)
                + 'vllm:prefix_cache_hits_total{%s} %s\n' % (label, hits))

    def test_series_order_and_escaped_labels(self):
        a = 'engine="1",model_name="a,b}c\\"d"'
        b = 'model_name="a,b}c\\"d", engine="1"'
        before = repeat._metrics(self.snapshot(100, 2, a) + self.snapshot(440, 40))
        after = repeat._metrics(self.snapshot(440, 40) + self.snapshot("1.12e+2", "2.0", b))
        self.assertIsNotNone(before)
        with mock.patch.object(repeat, "server_counts", return_value=after):
            self.assertEqual(repeat.counted("unused", before, 12, 1), 0)

    def test_legacy_metrics_and_optional_timestamps(self):
        result = repeat._metrics("vllm:prompt_tokens 12 1700000000000\nvllm:prefix_cache_hits 0\n")
        self.assertEqual(result, {(): (12, 0)})

    def test_bad_or_unmatched_samples_are_unknown(self):
        for value in ("1e+", "NaN", "Inf", "-4", "0.5", "9007199254740992", "1e99999999999999999999999"):
            self.assertIsNone(repeat._metrics(self.snapshot(20, value)), value)
        pair = self.snapshot(20, 3)
        for bad in (pair + pair, pair.replace('engine="0"', 'engine="1"', 1),
                    pair + self.snapshot(0, 0, 'engine="x",engine="x"'),
                    pair + 'vllm:prompt_tokens_total{engine="1"} 99\n',
                    pair + 'vllm:prefix_cache_hits_total{engine="1"} BAD\n'):
            self.assertIsNone(repeat._metrics(bad))

    def test_no_cross_series_attribution(self):
        before = {"a": (50, 20), "b": (60, 40)}
        for after in ({"a": (58, 20), "b": (60, 48)}, {"a": (55, 22), "b": (63, 44)},
                      {"a": (60, 28), "b": (58, 40)}, {"a": (58, 30), "b": (60, 38)},
                      {"a": (58, 28), "c": (60, 40)}, {"a": (58, 28), "b": (60, 40), "d": (0, 0)}):
            with mock.patch.object(repeat, "server_counts", return_value=after):
                self.assertIsNone(repeat.counted("unused", before, 8, 1))

    def test_lag_and_direct_reply(self):
        before = {"a": (50, 20), "b": (60, 40)}
        after = {"a": (58, 27), "b": (60, 40)}
        with mock.patch.object(repeat, "server_counts", side_effect=[before, after]):
            self.assertEqual(repeat.counted("unused", before, 8, 1), 7)
        for size in (None, "8", True, -8, 0):
            self.assertIsNone(repeat.counted("unused", before, size, 1))

    def test_numbers_are_scoped_to_one_session_without_label_text(self):
        private = "not-for-report"
        first = {private: (10, 0), "second": (20, 0)}
        second = {private: (18, 0), "second": (20, 0)}
        third = {private: (18, 0), "second": (28, 7)}
        last = {private: (26, 7), "second": (28, 7)}
        usage = {"prompt_tokens": 8}
        response = {"choices": [{"message": {"content": "same"}, "finish_reason": "stop"}], "usage": usage}
        args = repeat.checked(repeat.build_parser(), ["--base-url", "http://127.0.0.1:1", "--model", "MODEL", "--passes", "3"])
        args.count_hits = True
        prompts = [{"id": "p", "request": {"messages": [{"role": "user", "content": "hi"}]}, "group": None}]
        with mock.patch.object(repeat, "server_counts", side_effect=[first, second, second, third, third, last]), \
                mock.patch.object(repeat, "http_json", return_value=response), redirect_stderr(io.StringIO()):
            rows = repeat.session(prompts, args, "stub")
        part = repeat.summarize(prompts, rows, 3)
        self.assertEqual(part["rows"][0]["counter_series"], [1, 2, 1])
        self.assertEqual(part["rows"][0]["cached_tokens"], [0, 7, 7])
        self.assertNotIn(private, json.dumps([rows, part]))
        off = [dict(r[0], cached_tokens=0, counter_series=1) for r in rows]
        self.assertIn("Same-engine reuse is unconfirmed", repeat.control_note([r[0] for r in rows], off))
        usage["prompt_tokens_details"] = {"cached_tokens": 4}
        with mock.patch.object(repeat, "server_counts", return_value=first), \
                mock.patch.object(repeat, "http_json", return_value=response):
            answer = repeat.ask(prompts[0], args, {})
        self.assertEqual(answer["cached_tokens"], 4)
        self.assertNotIn("counter_series", answer)

    def test_counts_stay_aligned_when_only_some_passes_need_estimates(self):
        first = dict(answer="yes", value="yes", prompt_tokens=10, cached_tokens=0, counter_series=1,
                     cached_tokens_from="server counters", finish_reason="stop")
        direct = dict(answer="yes", value="yes", prompt_tokens=10, cached_tokens=9, finish_reason="stop")
        on = [first, direct, dict(first, counter_series=2), direct]
        off = [first] * 4
        self.assertIn("Same-engine reuse is unconfirmed", repeat.control_note(on, off))
        self.assertIn("The control reused tokens", repeat.control_note(on, [direct] * 4))
        part = repeat.summarize([{"id": "one", "group": None}], [[r] for r in on], 4)
        with redirect_stdout(io.StringIO()) as out:
            repeat.show("server", part)
        self.assertIn("cached tokens 0, 9, 0, 9   counter series 1, ?, 2, ?", out.getvalue())
        self.assertIn("same-engine reuse unconfirmed", out.getvalue())

    def test_close_http_error_when_metrics_are_unavailable(self):
        body = io.BytesIO(b"no metrics")
        error = repeat.urllib.error.HTTPError("http://localhost/metrics", 404, "missing", {}, body)
        with mock.patch.object(repeat.urllib.request, "build_opener") as opener:
            opener.return_value.open.side_effect = error
            self.assertIsNone(repeat.server_counts("http://localhost", 1))
        self.assertTrue(body.closed)

    def test_interrupted_scrape_is_unknown(self):
        with mock.patch.object(repeat.urllib.request, "build_opener") as opener:
            opener.return_value.open.side_effect = repeat.http.client.IncompleteRead(b"partial")
            self.assertIsNone(repeat.server_counts("http://127.0.0.1:1", 1))

    def test_declared_length_short_read_is_unknown(self):
        reply = io.BytesIO(self.snapshot(100, 4).encode())
        reply.length = 10
        with mock.patch.object(repeat.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = reply
            self.assertIsNone(repeat.server_counts("http://127.0.0.1:1", 1))

    def test_invalid_direct_counts_cannot_turn_into_estimates(self):
        args = repeat.checked(repeat.build_parser(), ["--base-url", "http://127.0.0.1:1", "--model", "model"])
        args.count_hits = True
        prompt = {"request": {"messages": [{"role": "user", "content": "hi"}]}}
        for direct, timed in ((False, None), (9, None), (3, 4), (None, -1)):
            reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": direct}},
                     "timings": {"cache_n": timed}}
            with mock.patch.object(repeat, "server_counts", return_value={"a": (8, 0)}), \
                    mock.patch.object(repeat, "http_json", return_value=reply), \
                    mock.patch.object(repeat, "_movement") as infer:
                row = repeat.ask(prompt, args)
            self.assertIsNone(row["cached_tokens"])
            infer.assert_not_called()
        self.assertTrue(repeat._unreported({}, {"prompt_tokens_details": {"cached_tokens": None}}))

    def test_truncated_scrape_is_unknown(self):
        reply = io.BytesIO(self.snapshot(100, 4).encode() + b" " * (8 << 20))
        with mock.patch.object(repeat.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = reply
            self.assertIsNone(repeat.server_counts("http://127.0.0.1:1", 1))


if __name__ == "__main__":
    unittest.main()
