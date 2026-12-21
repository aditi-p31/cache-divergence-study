"""Offline protocol tests for replay.py. test_replay_http.py covers the transport."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import count
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay


EXAMPLES = Path(__file__).resolve().parent / "examples" / "session_replay"
LOCAL = "http://127.0.0.1:8080/v1"
ARMS = ("warm", "cold", "cold", "warm")
SECRET = "private-marker"


def example():
    return json.loads((EXAMPLES / "tool-plan.json").read_text(encoding="utf-8"))


def text_choice(content):
    return {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}


def transcript():
    plan = example()
    for i in (3, 4):
        history = plan["requests"][-1]["messages"]
        messages = history + [plan["baseline"][-1]["message"],
                              {"role": "user", "content": SECRET + str(i)}]
        plan["requests"].append(dict(plan["requests"][-1], messages=messages))
        plan["baseline"].append(text_choice(SECRET + "answer" + str(i)))
    plan["target"] = 3
    return replay._plan(plan)


def response(plan, pos, arm, run):
    prompt = 20 * pos
    cached = 0 if pos == replay._start(plan, arm) else prompt - 10
    usage = {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5,
             "prompt_tokens_details": {"cached_tokens": cached}}
    return {"model": plan["requests"][pos-1]["model"], "id": SECRET + "-%d-%d" % (run, pos),
            "choices": [deepcopy(plan["baseline"][pos-1])], "system_fingerprint": SECRET,
            "usage": usage, "timings": {"cache_n": cached, "prompt_n": prompt - cached,
                                         "predicted_n": 5}}


def runs(plan, adjust=None):
    receipts = []
    for i, arm in enumerate(ARMS):
        def post(endpoint, body):
            pos = plan["requests"].index(body) + 1
            reply = response(plan, pos, arm, i)
            if adjust:
                adjust(i, pos, reply)
            return reply

        receipts.append(replay._collect(plan, arm, None, post=post))
    return receipts


def alter(obj, path, value):
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


class ReplayCLI(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / (SECRET + ".json")
        self.plan = transcript()
        self.path.write_text(json.dumps(self.plan), encoding="utf-8")

    def cli(self, code, *args):
        output, error = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("unexpected network")), \
                redirect_stdout(output), redirect_stderr(error):
            self.assertEqual(replay.main(list(map(str, args))), code, output.getvalue())
        self.assertNotIn(SECRET, output.getvalue())
        self.assertEqual(error.getvalue(), "")
        data = json.loads(output.getvalue())
        self.assertEqual((data["exit_code"], data["schema_version"], data["tool_version"]),
                         (code, 1, replay.__version__))
        return data

    def test_examples_validate_and_demo_exposes_synthetic_difference(self):
        for filename, baseline in (("plan.json", False), ("tool-plan.json", True)):
            data = self.cli(0, "validate", EXAMPLES / filename)
            self.assertIs(data["has_baseline"], baseline)
        demo = self.cli(0, "demo")
        self.assertEqual(demo["source"], "synthetic")
        self.assertEqual(demo["report"]["first_difference"], 2)
        self.assertEqual(demo["report"]["exit_code"], 1)

    def test_fixed_tool_history_and_suffix_private_receipts(self):
        files = []
        for i, arm in enumerate(ARMS):
            seen = []
            start = 1 if arm == "warm" else 3

            def post(endpoint, body):
                self.assertEqual(endpoint, ("127.0.0.1", 8080))
                pos = start + len(seen)
                seen.append(deepcopy(body))
                reply = response(self.plan, pos, arm, i)
                if pos == 1:
                    # Changing generated IDs cannot affect the next saved request.
                    reply["choices"][0]["message"]["tool_calls"][0]["id"] = "new-%d" % i
                if pos == 3 and arm == "cold":
                    reply["choices"][0] = text_choice(SECRET + " different")
                return reply

            path = self.root / ("run %d" % i)
            with patch.object(replay, "_post", side_effect=post):
                self.cli(0, "run", self.path, "--arm", arm, "--base-url", LOCAL, "--out", path)
            self.assertEqual(seen, self.plan["requests"][start - 1:])
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            for value in (SECRET, "lookup", "A12", "Shipped", "local-model", LOCAL):
                self.assertNotIn(value, path.read_text())
            files.append(path)
        summary = self.cli(1, "compare", self.path, *files)
        self.assertEqual(summary["baseline_status"], "matched")
        self.assertEqual(summary["first_difference"], 3)
        self.assertEqual(summary["compared_requests"], 2)
        self.cli(2, "compare", self.path, *files[:-1])
        self.cli(2, "compare", self.path, *files[:-1], files[0])

    def test_offline_errors_and_refuse_overwrite_before_contact(self):
        args = ["run", self.path, "--arm", "cold", "--base-url", LOCAL, "--out"]
        out = self.root / "new.json"
        saved = self.path.read_bytes()
        with patch.object(replay, "_post", side_effect=AssertionError("must not contact server")):
            for extra in (["--arm=warm"], ["--out", SECRET], ["--base-url", LOCAL], ["--bad", SECRET]):
                self.cli(2, *args, out, *extra)
            self.cli(2, *args, self.path)
            self.assertEqual(self.path.read_bytes(), saved)
            self.assertFalse(out.exists())
            for url in ("http://localhost:8080", "http://127.0.0.2:80", LOCAL + "?key=" + SECRET,
                        "https://127.0.0.1:4443", "http://127.0.0.1:65536", "http://[::1]:0",
                        "http://127.0.0.1:8080@" + SECRET):
                self.cli(2, "run", self.path, "--arm", "warm", "--base-url", url, "--out", out)
        self.assertEqual(replay._endpoint("http://[::1]:80/v1/"), ("::1", 80))

    def test_failure_after_partial_collection_leaves_no_valid_receipt(self):
        path = self.root / SECRET
        with patch.object(replay, "_post", side_effect=[
                response(self.plan, 1, "warm", 0), OSError(SECRET)]):
            self.cli(2, "run", self.path, "--arm", "warm", "--base-url", LOCAL, "--out", path)
        self.assertFalse(path.exists() and path.stat().st_size)

    def test_reject_ambiguous_or_invalid_wire_json(self):
        raw = self.path.read_bytes()
        for replacement in (b"false", b"NaN", b"Infinity", b"1e10000", b"1e-999", b"8" * 5000,
                            b'0,"temperature":0', b'"\\ud800"'):
            self.path.write_bytes(raw.replace(b'"temperature": 0', b'"temperature": ' + replacement))
            self.cli(2, "validate", self.path)
        for bad in (raw + b"{}", b"\xff", b"[" * 2000 + b"]" * 2000):
            self.path.write_bytes(bad)
            self.cli(2, "validate", self.path)
        with patch.object(replay, "PLAN_BYTES", 32):
            self.path.write_bytes(raw)
            self.assertEqual(self.cli(2, "validate", self.path)["reason"], "input_too_large")


class Validation(unittest.TestCase):
    def test_request_errors(self):
        for path, value in (
            (["schema_version"], True), (["target"], 1), (["target"], 3), (["baseline"], []),
            (["requests", 1, "model"], "other"), (["requests", 1, "temperature"], False),
            (["requests", 1, "stream"], 0), (["requests", 1, "n"], 2),
            (["requests", 1, "seed"], False), (["requests", 1, "cache_prompt"], False),
            (["requests", 1, "max_tokens"], 0), (["requests", 1, "max_completion_tokens"], 3),
            (["requests", 1, "extra_headers"], {}), (["requests", 1, "top_p"], True),
            (["requests", 1, "presence_penalty"], 1.5), (["requests", 1, "stop"], []),
            (["requests", 1, "response_format"], {"type": "unknown"}),
            (["requests", 0, "tools", 0, "function", "parameters"], {"items": {"$ref": "file"}}),
            (["requests", 0, "tool_choice"], "none"), (["baseline", 0, "finish_reason"], "stop"),
            (["requests", 1, "messages", 0, "role"], "system"),
            (["requests", 1, "messages", 2, "name"], "other"),
            (["requests", 1, "messages", 2, "tool_call_id"], "missing"),
            (["requests", 1, "messages", 2, "role"], "user"),
            (["requests", 1, "messages", 0, "content"], [{"type": "image_url"}]),
            (["requests", 1, "messages"], [{"role": "system", "content": "only"}]),
        ):
            with self.subTest(path=path, value=value):
                plan = example()
                alter(plan, path, value)
                with self.assertRaises(replay.InvalidReplay):
                    replay._plan(plan)

    def test_embedded_function_arguments_are_strict_objects(self):
        for args in ('{"x":1,"x":1}', '{"x":1e999}', '{"x":1e-999}', '[]', '{"x":"\\ud800"}'):
            plan = example()
            plan["requests"][1]["messages"][1]["tool_calls"][0]["function"]["arguments"] = args
            with self.subTest(args=args), self.assertRaises(ValueError):
                replay._plan(plan)

    def test_greedy_options_and_json_object_output(self):
        plan = example()
        req = plan["requests"][1]
        req.update(top_p=1, presence_penalty=0, frequency_penalty=0.0, stop=["\n"],
                   max_completion_tokens=req.pop("max_tokens"), response_format={"type": "json_object"})
        with self.assertRaises(ValueError):
            replay._plan(plan)
        plan["baseline"][1] = text_choice('{"ok":true}')
        replay._plan(plan)

    def test_parallel_tool_calls_check_ids_and_names(self):
        plan = example()
        messages = plan["requests"][1]["messages"]
        calls = messages[1]["tool_calls"]
        second = dict(calls[0], id="call-2")
        calls.append(second)
        with self.assertRaisesRegex(replay.InvalidReplay, "missing_tool_result"):
            replay._plan(plan)
        messages.append({"role": "tool", "tool_call_id": "call-2", "content": "ok"})
        plan["baseline"][0]["message"]["tool_calls"] = calls
        replay._plan(plan)
        plan["requests"][0]["parallel_tool_calls"] = False
        with self.assertRaisesRegex(replay.InvalidReplay, "unexpected_tool_call"):
            replay._plan(plan)
        second["id"] = "call-1"
        with self.assertRaisesRegex(replay.InvalidReplay, "invalid_tool_call"):
            replay._plan(plan)

    def test_malformed_replies_do_not_become_agreements(self):
        plan = example()
        for path, value in (
            (["id"], ""), (["model"], "other"), (["error"], {}), (["status"], "failed"),
            (["system_fingerprint"], 0), (["choices"], []), (["choices", 0, "index"], True),
            (["choices", 0, "finish_reason"], "length"), (["choices", 0, "input_truncated"], True),
            (["choices", 0, "message", "role"], "user"), (["choices", 0, "message", "content"], ""),
            (["choices", 0, "message", "refusal"], "blocked"),
            (["choices", 0, "message", "audio"], {}), (["choices", 0, "message", "images"], []),
            (["usage", "completion_tokens"], True), (["usage", "prompt_tokens"], 0),
            (["usage", "total_tokens"], 1), (["usage", "prompt_tokens_details", "cached_tokens"], 35),
            (["usage", "completion_tokens_details"], {"audio_tokens": 1}),
            (["usage", "completion_tokens_details"], {"reasoning_tokens": 8}),
            (["timings", "prompt_n"], 12), (["timings", "predicted_n"], 4),
            (["timings", "cache_n"], True), (["usage"], None),
        ):
            with self.subTest(path=path, value=value):
                reply = response(plan, 2, "warm", 0)
                alter(reply, path, value)
                with self.assertRaises((replay.InvalidReplay, replay.RequestError)):
                    replay._observe(reply, plan["requests"][1])

    def test_cache_counter_fallback_and_missing(self):
        plan = example()
        reply = response(plan, 2, "cold", 0)
        del reply["usage"]["prompt_tokens_details"]
        self.assertEqual(replay._observe(reply, plan["requests"][1])["cached_tokens"], 0)
        del reply["timings"]
        with self.assertRaisesRegex(replay.InvalidReplay, "invalid_or_missing_cache_count"):
            replay._observe(reply, plan["requests"][1])


class Comparison(unittest.TestCase):
    def test_agreement_and_no_baseline(self):
        plan = transcript()
        self.assertEqual(replay._compare(plan, runs(plan))["status"], "agreement")
        choices = plan.pop("baseline")
        seq = count()

        def post(endpoint, body):
            pos = plan["requests"].index(body) + 1
            reply = response(dict(plan, baseline=choices), pos, endpoint, next(seq))
            del reply["system_fingerprint"]
            return reply

        receipts = [replay._collect(plan, arm, arm, post=post) for arm in ARMS]
        report = replay._compare(plan, receipts)
        self.assertEqual((report["baseline_status"], report["fingerprint_status"]),
                         ("unverified", "unavailable"))

    def test_baseline_drift_outranks_difference(self):
        plan = transcript()

        def change(i, pos, reply):
            if pos == 2 or (pos == 3 and ARMS[i] == "cold"):
                reply["choices"][0] = text_choice("new")

        report = replay._compare(plan, runs(plan, change))
        self.assertEqual((report["exit_code"], report["reason"], report["first_control_difference"]),
                         (2, "control_changed", 2))

    def test_changed_tool_arguments_or_reasoning_count_as_an_output_change(self):
        plan = example()
        for field in ("arguments", "reasoning"):
            def change(i, pos, reply):
                msg = reply["choices"][0]["message"]
                if field == "arguments" and pos == 1:
                    msg["tool_calls"][0]["function"]["arguments"] = '{"order":"A13"}'
                if field == "reasoning" and pos == 2 and ARMS[i] == "cold":
                    msg["reasoning"] = "why"

            report = replay._compare(plan, runs(plan, change))
            self.assertEqual(report["exit_code"], 2 if field == "arguments" else 1)

    def test_changed_output_after_target(self):
        plan = transcript()

        def change(i, pos, reply):
            if pos == 4 and ARMS[i] == "cold":
                reply["choices"][0] = text_choice("other")

        report = replay._compare(plan, runs(plan, change))
        self.assertEqual((report["first_difference"], report["exit_code"]), (4, 1))

    def test_receipt_integrity_and_plan_binding(self):
        plan = transcript()
        good = runs(plan)
        with self.assertRaisesRegex(replay.InvalidReplay, "plan_changed"):
            replay._compare(dict(plan, target=2), good)
        for path, value, expected in (
            (["tool_version"], "other", "invalid_receipt"),
            (["observations"], [], "incomplete_run"),
            (["observations", 0, "request_sha256"], "0" * 64, "invalid_observation"),
            (["observations", 0, "answer_sha256"], "0" * 64, "unstable_repeats"),
            (["observations", 0, "cached_tokens"], 1, "expected_cold_start"),
            (["observations", 1, "cached_tokens"], True, "invalid_or_missing_cache_count"),
            (["observations", 2, "cached_tokens"], 0, "no_hit_at_warm_target"),
            (["observations", 2, "fingerprint_sha256"], "0" * 64, "fingerprint_changed"),
            (["run_id"], good[-1]["run_id"], "duplicate_run"),
            (["observations", 1, "response_id_sha256"],
             good[-1]["observations"][2]["response_id_sha256"], "duplicate_response_id"),
        ):
            with self.subTest(path=path, expected=expected):
                receipts = deepcopy(good)
                first = receipts[0]
                alter(first, path, value)
                with self.assertRaisesRegex(replay.InvalidReplay, "receipt_digest_mismatch"):
                    replay._compare(plan, receipts)
                del first["receipt_sha256"]
                first["receipt_sha256"] = replay._sha(first)
                with self.assertRaisesRegex(replay.InvalidReplay, expected):
                    replay._compare(plan, receipts)

    def test_repeatability_exposure_and_distinct_server_responses(self):
        plan = transcript()
        for field, value, reason in (
            ("id", SECRET + "-0-3", "duplicate_response_id"),
            ("system_fingerprint", "other", "fingerprint_changed"),
            ("choices", [text_choice("alternate")], "unstable_repeats"),
        ):
            def change(i, pos, reply):
                if i == 1 and pos == 3:
                    reply[field] = value
            with self.assertRaisesRegex(replay.InvalidReplay, reason):
                replay._compare(plan, runs(plan, change))

        receipts = runs(plan)
        with self.assertRaisesRegex(replay.InvalidReplay, "need_balanced_repeats"):
            replay._compare(plan, receipts[:-1])
        for r in receipts[1:3]:
            row = r["observations"][0]
            row["prompt_tokens"] += 1
            del r["receipt_sha256"]
            r["receipt_sha256"] = replay._sha(r)
        with self.assertRaisesRegex(replay.InvalidReplay, "prompt_length_changed"):
            replay._compare(plan, receipts)


if __name__ == "__main__":
    unittest.main()
