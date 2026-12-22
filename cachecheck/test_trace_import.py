"""Offline import of a support bot session. No service, credentials or traces needed."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay


PRIVATE = "private-sample"


def support_trace():
    example = Path(__file__).parent / "examples" / "session_replay" / "tool-plan.json"
    plan = json.loads(example.read_text(encoding="utf-8"))
    second = plan["requests"][1]
    # The API recorded extra response fields that were not supplied in later prompts.
    plan["baseline"][0]["message"].update(refusal=None, annotations=[], reasoning_content=None)
    third = dict(second, messages=second["messages"] + [
        deepcopy(plan["baseline"][1]["message"]), {"role": "user", "content": "Which courier?"}])
    plan["requests"].append(third)
    plan["baseline"].append({
        "index": 0, "finish_reason": "stop", "logprobs": None, "stop_reason": None,
        "message": {"role": "assistant", "content": PRIVATE + " courier"}})
    rows = []
    for i, (request, choice) in enumerate(zip(plan["requests"], plan["baseline"]), 1):
        request["chat_template_kwargs"] = {"enable_thinking": False}
        response = dict(id=PRIVATE + str(i), model=request["model"], system_fingerprint=PRIVATE,
                        object="chat.completion", choices=[choice])
        if i > 1:
            # A historical trace can lack usage or a cache counter.
            response["usage"] = dict(prompt_tokens=i * 40, completion_tokens=6,
                                     prompt_tokens_details=None)
        rows.append(dict(session_id=PRIVATE, position=i, request=request, response=response))
    return rows


class TraceImport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / (PRIVATE + ".jsonl")
        self.plan = self.root / "plan.json"
        self.rows = support_trace()
        self.save(self.rows)
        self.args = ["import", self.trace, "--target", 2, "--expected", 3]

    def save(self, rows):
        self.trace.write_bytes(b"".join(replay._encode(row) + b"\n" for row in rows))

    def cli(self, code, *args):
        stdout, stderr = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("unexpected connection")), \
             patch("socket.getaddrinfo", side_effect=AssertionError("unexpected lookup")), \
             redirect_stdout(stdout), redirect_stderr(stderr):
            actual = replay.main(list(map(str, args)))
        self.assertEqual(stderr.getvalue(), "")
        for value in (PRIVATE, "A12", "lookup", "Shipped", "call-1", str(self.root)):
            self.assertNotIn(value, stdout.getvalue())
        report = json.loads(stdout.getvalue())
        self.assertEqual(actual, code, report)
        self.assertEqual(report["exit_code"], code)
        return report

    def failure(self, reason, position):
        report = self.cli(2, *self.args, "--out", self.plan)
        self.assertEqual((report["reason"], report.get("position")), (reason, position))
        self.assertFalse(self.plan.exists())

    def test_dry_run_and_lossless_private_import(self):
        source = self.trace.read_bytes()
        result = self.cli(0, *self.args)
        self.assertEqual(result["status"], "valid_trace")
        self.assertEqual(result["history_status"], "append_only")
        self.assertEqual(list(self.root.iterdir()), [self.trace])
        saved = self.cli(0, *self.args, "--out", self.plan)
        self.assertEqual(saved["status"], "plan_written")
        self.assertEqual(self.trace.read_bytes(), source)
        expected = dict(schema_version=1, target=2, requests=[r["request"] for r in self.rows],
                        baseline=[r["response"]["choices"][0] for r in self.rows])
        self.assertEqual(self.plan.read_bytes(), replay._encode(expected) + b"\n")
        if os.name == "posix":
            self.assertEqual(self.plan.stat().st_mode & 0o077, 0)
        self.assertNotIn("history_status", self.cli(0, "validate", self.plan))
        strict = self.cli(0, "validate", self.plan, "--history", "append-only")
        self.assertEqual(strict["history_status"], "append_only")
        for dest in (self.plan, self.trace, "-"):
            self.cli(2, *self.args, "--out", dest)
        self.assertEqual(self.trace.read_bytes(), source)
        self.assertEqual(self.plan.read_bytes(), replay._encode(expected) + b"\n")

    def test_request_decimals_cannot_silently_change_on_import(self):
        for position, value in ((1, b"9007199254740993.0"), (2, b"0.99999999999999999")):
            with self.subTest(position=position):
                rows = support_trace()
                if position == 1:
                    schema = rows[0]["request"]["tools"][0]["function"]["parameters"]
                    schema["examples"] = [{"amount": "mark"}]
                else:
                    # This value would round to the supported top_p of 1.
                    rows[1]["request"]["top_p"] = "mark"
                self.save(rows)
                self.trace.write_bytes(self.trace.read_bytes().replace(b'"mark"', value))
                self.failure("request_number_precision_loss", position)
                result = self.cli(2, *self.args, "--history", "transformed")
                self.assertEqual(result["reason"], "request_number_precision_loss")

    def test_precision_check_is_specific_to_imported_request_numbers(self):
        self.rows[0]["request"]["tools"][0]["function"]["parameters"]["multipleOf"] = 0.01
        self.rows[1]["response"]["timings"] = {"prompt_ms": "mark"}
        self.rows[1]["request"]["top_p"] = 1.0
        self.rows[2]["request"]["messages"][-1]["content"] = "9007199254740993.0"
        self.save(self.rows)
        raw = self.trace.read_bytes().replace(b'"mark"', b"9007199254740993.0")
        self.trace.write_bytes(raw.replace(b'"top_p":1.0', b'"top_p":1.0000000000'))
        self.cli(0, *self.args, "--out", self.plan)
        plan = self.plan.read_bytes()
        self.assertIn(b'"content":"9007199254740993.0"', plan)
        # Older hand-written plans continue to use their existing numeric rules.
        self.plan.write_bytes(plan.replace(b'"multipleOf":0.01', b'"multipleOf":9007199254740993.0'))
        self.cli(0, "validate", self.plan, "--history", "append-only")

    def test_imported_baseline_and_live_counter_requirement(self):
        self.cli(0, *self.args, "--out", self.plan)
        receipts = []
        for i, arm in enumerate(("warm", "cold", "cold", "warm")):
            path = self.root / str(i)
            receipts.append(path)
            sequence = iter(self.rows[0 if arm == "warm" else 1:])

            def post(endpoint, body):
                row = next(sequence)
                self.assertEqual(replay._encode(body), replay._encode(row["request"]))
                reply = deepcopy(row["response"])
                reply["id"] += "-%d" % i
                if row["position"] == 1:
                    reply["choices"][0]["message"]["tool_calls"][0]["id"] = "generated"
                if row["position"] == 3 and arm == "cold":
                    reply["choices"][0]["message"]["content"] = "another courier"
                cached = 25 if arm == "warm" and row["position"] > 1 else 0
                reply["usage"] = dict(prompt_tokens=row["position"] * 40, completion_tokens=6,
                                      prompt_tokens_details=dict(cached_tokens=cached))
                return reply

            with patch.object(replay, "_post", side_effect=post):
                self.cli(0, "run", self.plan, "--arm", arm,
                         "--base-url", "http://127.0.0.1:8080", "--out", path)
            self.assertIsNone(next(sequence, None))
        result = self.cli(1, "compare", self.plan, *receipts)
        self.assertEqual((result["baseline_status"], result["first_difference"]), ("matched", 3))
        with patch.object(replay, "_post", return_value=self.rows[1]["response"]):
            result = self.cli(2, "run", self.plan, "--arm", "cold",
                              "--base-url", "http://127.0.0.1:8080", "--out", self.root / "miss")
        self.assertEqual(result["reason"], "invalid_or_missing_cache_count")

    def test_edited_or_transformed_history(self):
        rows = deepcopy(self.rows)
        for row in rows[1:]:
            row["request"]["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"order":"B21"}'
        self.save(rows)
        self.failure("history_answer_changed", 2)
        imported = self.cli(0, *self.args, "--history", "transformed", "--out", self.plan)
        self.assertEqual(imported["history_status"], "unverified")
        self.cli(0, "validate", self.plan)
        strict = self.cli(2, "validate", self.plan, "--history", "append-only")
        self.assertEqual((strict["reason"], strict["position"]), ("history_answer_changed", 2))
        plan = json.loads(self.plan.read_bytes())
        del plan["baseline"]
        self.plan.write_bytes(replay._encode(plan))
        self.assertFalse(self.cli(0, "validate", self.plan)["has_baseline"])
        strict = self.cli(2, "validate", self.plan, "--history", "append-only")
        self.assertEqual(strict["reason"], "missing_baseline")

    def test_parallel_calls_with_reordered_identifiers(self):
        original = self.rows[0]["response"]["choices"][0]["message"]["tool_calls"]
        original.append(dict(original[0], id="call-2"))
        for row in self.rows[1:]:
            turns = row["request"]["messages"]
            turns[1]["tool_calls"] = deepcopy(original)
            turns.insert(3, dict(turns[2], tool_call_id="call-2"))
        self.save(self.rows)
        self.cli(0, *self.args)
        self.rows[1]["request"]["messages"][1]["tool_calls"].reverse()
        self.save(self.rows)
        self.failure("history_answer_changed", 2)

    def test_dropped_history_and_unrecorded_assistant_turn(self):
        turns = self.rows[2]["request"]["messages"]
        self.rows[2]["request"]["messages"] = turns[-1:]
        self.save(self.rows)
        self.failure("history_prefix_changed", 3)
        self.rows[2]["request"]["messages"] = turns + [
            dict(role="assistant", content=PRIVATE), dict(role="user", content="When?")]
        self.save(self.rows)
        self.failure("unmatched_assistant_turn", 3)

    def test_historical_counters_are_optional_but_conflicts_block_import(self):
        response = self.rows[1]["response"]
        response["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
        response["timings"] = {"cache_n": 0, "prompt_n": 80, "predicted_n": 6}
        self.save(self.rows)
        self.cli(0, *self.args)
        response["timings"]["predicted_n"] = 7
        self.save(self.rows)
        self.failure("inconsistent_timings", 2)
        response["timings"]["cache_n"] = 1
        self.save(self.rows)
        self.failure("invalid_or_missing_cache_count", 2)

    def test_rejections_are_indexed_and_no_output_is_created(self):
        for path, value, reason in (
            (["position"], 1, "unexpected_position"),
            (["position"], True, "unexpected_position"),
            (["session_id"], "different", "mixed_sessions"),
            (["retry"], True, "invalid_trace_record"),
            (["request", "stream"], True, "unsupported_decoding"),
            (["request", "model"], "other", "mixed_models"),
            (["request", "extra_headers"], {PRIVATE: PRIVATE}, "unsupported_request"),
            (["request", "messages", 0, "content"], PRIVATE, "history_prefix_changed"),
            (["request", "messages", 2, "tool_call_id"], PRIVATE, "invalid_tool_result"),
            (["response", "id"], PRIVATE + "1", "duplicate_response_id"),
            (["response", "error"], {"message": PRIVATE}, "invalid_completion"),
            (["response", "choices"], [], "expected_single_completion"),
            (["response", "choices", 0, "finish_reason"], "length", "incomplete_or_inconsistent_finish"),
            (["response", "system_fingerprint"], None, "fingerprint_changed"),
            (["response", "model"], "other", "invalid_serving_identity"),
            (["response", "usage", "prompt_tokens_details"], {"cached_tokens": False},
             "invalid_or_missing_cache_count"),
            (["response", "usage", "total_tokens"], 1, "inconsistent_usage"),
        ):
            with self.subTest(path=path):
                rows = deepcopy(self.rows)
                target = rows[1]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.save(rows)
                self.failure(reason, 2)
        for options in (None, {}, {"enable_thinking": 1}, {"enable_thinking": False, PRIVATE: 5}):
            self.rows[1]["request"]["chat_template_kwargs"] = options
            self.save(self.rows)
            self.failure("unsupported_template_options", 2)

    def test_missing_retried_and_extra_rows(self):
        first, second, third = self.rows
        for rows, reason, pos in (
                ([], "incomplete_trace", 1),
                ([first, third], "unexpected_position", 2),
                ([first, second, second], "unexpected_position", 3),
                ([first, second], "incomplete_trace", 3),
                (self.rows + [third], "extra_trace_record", 4)):
            self.save(rows)
            self.failure(reason, pos)
            self.assertEqual(self.cli(2, *self.args, "--history", "transformed")["reason"], reason)

    def test_import_requires_a_successful_first_attempt(self):
        response = self.rows[1]["response"]
        success = dict(status="completed", http_status=200, status_code=200,
                       retry=False, is_retry=False, retried=False,
                       retries=0, retry_count=0, num_retries=0,
                       attempt=1, attempts=1, attempt_count=1, attempt_number=1, num_attempts=1)
        response.update(success)
        self.save(self.rows)
        self.cli(0, *self.args)
        for key, values, reason in (
            ("status", ("failed", "success", "in_progress", 200, None), "invalid_completion"),
            ("status_code", (503, 201, "200", 200.0, None), "invalid_http_status"),
            ("http_status", (429, 0, True, 200.0), "invalid_http_status"),
            ("retry", (True, None, 0, "false"), "retry_or_invalid_attempt"),
            ("is_retry", (True,), "retry_or_invalid_attempt"),
            ("retried", (True,), "retry_or_invalid_attempt"),
            ("retries", (1, -1, False, 0.0, []), "retry_or_invalid_attempt"),
            ("retry_count", (1, None), "retry_or_invalid_attempt"),
            ("num_retries", (1,), "retry_or_invalid_attempt"),
            ("attempt", (0, 2, True, "1", 1.0), "retry_or_invalid_attempt"),
            ("attempts", (2, []), "retry_or_invalid_attempt"),
            ("attempt_count", (2,), "retry_or_invalid_attempt"),
            ("attempt_number", (2,), "retry_or_invalid_attempt"),
            ("num_attempts", (2,), "retry_or_invalid_attempt"),
        ):
            for value in values:
                with self.subTest(field=key, value=value):
                    response[key] = value
                    self.save(self.rows)
                    self.failure(reason, 2)
                    result = self.cli(2, *self.args, "--history", "transformed")
                    self.assertEqual((result["reason"], result["position"]), (reason, 2))
            response[key] = success[key]

    def test_live_and_archived_replies_require_successful_first_attempt(self):
        row = self.rows[1]
        reply = row["response"]
        reply["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
        observation = replay._observe(reply, row["request"])
        reply.update(status_code=200, retry=False, attempts=1)
        self.assertEqual(replay._observe(reply, row["request"]), observation)
        reply.update(status_code=503, retry=True, attempts=2)
        with self.assertRaisesRegex(replay.InvalidReplay, "invalid_http_status"):
            replay._observe(reply, row["request"])
        self.save(self.rows)
        self.failure("invalid_http_status", 2)

    def test_limits_and_invalid_inputs(self):
        for option, value in (("--expected", "3"), ("--target", "2"),
                              ("--history", "transformed"), ("--out", self.plan)):
            result = self.cli(2, *self.args, option, value, option, value)
            self.assertEqual(result["reason"], "duplicate_option")
        for target, expected in ((1, 2), (4, 3), (2, 129), (2, 1)):
            self.cli(2, "import", self.trace, "--expected", expected, "--target", target)
        with patch.object(replay, "TRACE_BYTES", 30):
            self.failure("trace_too_large", 1)
        with patch.object(replay, "REPLY_BYTES", 30):
            self.failure("response_too_large", 1)
        with patch.object(replay, "PLAN_BYTES", 30):
            self.failure("plan_too_large", None)
        for raw, reason in ((b"\n", "blank_trace_record"), (b"\xff", "invalid_data"),
                            (b'{"k":1,"k":2}', "duplicate_field"),
                            (b'{"private-sample":', "invalid_data")):
            self.trace.write_bytes(replay._encode(self.rows[0]) + b"\n" + raw)
            self.failure(reason, 2)
