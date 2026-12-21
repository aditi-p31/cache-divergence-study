"""Offline tests of the llama.cpp collector, scorer and private evidence path."""
import contextlib
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from examples import llamacpp_eval as producer


PRIVATE = "SECRET_unpublished"
QUESTION = PRIVATE + " café: 6 × 7?"
ITEM = {"question": QUESTION, "answer": PRIVATE + " gold\n#### 42"}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ProducerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.questions = Path(tmp.name) / (PRIVATE + ".jsonl")
        self.questions.write_text(json.dumps(ITEM) + "\n", encoding="utf-8")
        self.csv = Path(tmp.name) / (PRIVATE + ".csv")
        self.calls = []
        self.warm, self.cold = "42", "42"
        self.amend = lambda i, response: None
        self.slots = 1

    def http(self, url, body, api_key, timeout):
        self.assertEqual(api_key, PRIVATE)
        self.assertEqual(timeout, 120)
        self.assertTrue(url.startswith("http://127.0.0.1:65535/"))
        if url.endswith("/props"):
            self.assertIsNone(body)
            return {"total_slots": self.slots}
        self.assertTrue(url.endswith("/v1/chat/completions"))
        self.calls.append(body)
        warm = body["cache_prompt"]
        prime = body["max_tokens"] == 1
        text = "p" if prime else (self.warm if warm else self.cold)
        record = {
            "model": PRIVATE, "system_fingerprint": PRIVATE + "-build",
            "choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "length" if prime else "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1 if prime else 5,
                      "prompt_tokens_details": {"cached_tokens": 11 if warm else 0}},
        }
        self.amend(len(self.calls), record)
        return record

    def invoke(self, *opts, expected=1, port=65535):
        self.calls = []
        argv = [str(self.questions), "--evidence", str(self.csv), "--expected", str(expected),
                "--port", str(port), *opts]
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"CACHECHECK_API_KEY": PRIVATE}), \
                patch.object(producer.cachecheck, "http_json", self.http), \
                patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = producer.main(argv)
            except SystemExit as exc:
                code = exc.code
        self.assertNotIn(PRIVATE, out.getvalue() + err.getvalue())
        self.assertNotRegex(out.getvalue() + err.getvalue(), r"[a-f0-9]{64}|https?://")
        if self.csv.exists():
            raw = self.csv.read_text(encoding="utf-8")
            self.assertNotIn(PRIVATE, raw)
            self.assertNotIn("####", raw)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(self.csv.stat().st_mode), 0o600)
        return code, json.loads(out.getvalue()) if out.getvalue() else {}

    def check_protocol(self, limit):
        self.assertEqual([r["max_tokens"] for r in self.calls], [1, limit, limit, limit, 1, limit])
        self.assertEqual([r["cache_prompt"] for r in self.calls], [False, True, False, False, False, True])
        for r in self.calls:
            self.assertEqual((r["seed"], r["temperature"], r["stream"]), (42, 0, False))
            self.assertEqual(r["messages"], self.calls[0]["messages"])
        messages = self.calls[0]["messages"]
        self.assertTrue(messages[0]["content"].startswith(QUESTION + "\n"))
        rows = list(producer.evaluation.read_csv(self.csv))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["question_sha256"], sha(QUESTION))
        rendered = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for run in ("A1", "B1", "B2", "A2"):
            self.assertEqual(row[run+"_prompt_sha256"], sha(rendered))
            self.assertEqual(row[run+"_answer_sha256"], sha(self.warm if run[0] == "A" else self.cold))
        return row

    def test_strict_number_parser(self):
        for text, want in [(" $1,200.00 ", "1200"), ("-1,099", "-1099"), (".5", None),
                           ("0.125", "0.125"), ("$-0.10", "-0.1"), ("00042", "42")]:
            self.assertEqual(producer.number(text), Decimal(want) if want else None)
        for invalid in [None, 42, "", "  ", "NaN", "1e2", "Infinity", "1 / 2", "1,00",
                        "42.", "1+1", "#### 42", "42\n43", "４２", "42 USD", "3_000"]:
            self.assertIsNone(producer.number(invalid))

    def test_direct_32_tokens_requires_numeric_answer_only(self):
        self.warm, self.cold = "  $42.00\n", PRIVATE + "\n#### 42"
        code, summary = self.invoke()
        self.assertEqual(code, 1)
        row = self.check_protocol(32)
        self.assertNotIn("####", self.calls[0]["messages"][0]["content"])
        self.assertEqual((row["A1_correct"], row["B1_correct"]), ("1", "0"))
        self.assertEqual(summary["counts"]["replicated_A_only_correct"], 1)
        self.assertEqual(summary["counts"]["truncated"], 0)  # ignore one-token primes
        self.assertEqual(summary["min_hit_percent"], 100)

    def test_worked_256_tokens_scores_final_number(self):
        self.warm, self.cold = PRIVATE + "\n#### 41", PRIVATE + "\n#### 42.0"
        code, summary = self.invoke("--worked")
        self.assertEqual(code, 1)
        row = self.check_protocol(256)
        self.assertIn("####", self.calls[0]["messages"][0]["content"])
        self.assertEqual((row["A1_correct"], row["B1_correct"]), ("0", "1"))
        self.assertEqual(summary["counts"]["replicated_B_only_correct"], 1)

    def test_worked_preserves_last_marker_and_bare_number_fallback(self):
        self.warm, self.cold = "#### 1 then #### 42", "42"
        code, summary = self.invoke("--worked")
        self.assertEqual(code, 0)
        self.assertEqual(summary["counts"]["text_changed_A1_B1"], 1)
        self.assertIn("all_scores_one", summary["warnings"])

    def test_full_hit_and_truncation_counted(self):
        def full(i, response):
            if i in (2, 6):
                response["usage"]["prompt_tokens_details"]["cached_tokens"] = 12
                response["usage"]["completion_tokens"] = 32
                response["choices"][0]["finish_reason"] = "length"
        self.amend = full
        code, summary = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(summary["counts"]["truncated"], 1)
        self.assertEqual(summary["per_run"]["A2"]["truncated"], 1)
        self.assertIn("all_scores_one", summary["warnings"])

    def test_non_text_evidence_stops_both_primes_and_scored_calls(self):
        for which in range(1, 7):
            for field, key, value in (("message", "audio", {}),
                                      ("prompt_tokens_details", "audio_tokens", 1),
                                      ("prompt_tokens_details", "audio_tokens", False),
                                      ("completion_tokens_details", "audio_tokens", 1),
                                      ("completion_tokens_details", "reasoning_tokens", 1)):
                def amend(i, response):
                    if i == which:
                        target = (response["choices"][0]["message"] if field == "message"
                                  else response["usage"].setdefault(field, {}))
                        target[key] = value
                self.amend = amend
                with self.subTest(which=which, field=field, key=key, value=value):
                    self.assertEqual(self.invoke(), (2, {}))
                    self.assertEqual(len(self.calls), which)
                    self.assertFalse(self.csv.exists())

    def test_invalid_timings_block_primes_and_scored_calls(self):
        for which in range(1, 7):
            for key in ("prompt_n", "predicted_n"):
                def amend(i, response):
                    if i == which:
                        n = response["usage"]["prompt_tokens_details"]["cached_tokens"]
                        response["timings"] = {"cache_n": n, key: 999}
                self.amend = amend
                with self.subTest(which=which, key=key):
                    self.assertEqual(self.invoke(), (2, {}))
                    self.assertEqual(len(self.calls), which)
                    self.assertFalse(self.csv.exists())

    def test_plain_text_accepts_optional_zero_and_null_counts(self):
        for value in (0, None):
            def amend(i, response):
                response["choices"][0]["message"]["audio"] = None
                usage = response["usage"]
                usage["prompt_tokens_details"]["audio_tokens"] = value
                usage["completion_tokens_details"] = {"audio_tokens": value, "reasoning_tokens": value}
            self.amend = amend
            self.csv = self.csv.with_name(str(value) + ".csv")
            self.assertEqual(self.invoke("--worked")[0], 0)
            self.check_protocol(256)

    def test_check_response_ids_for_primes_controls_and_later_questions(self):
        with self.questions.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(ITEM, question=QUESTION + " extra")) + "\n")
        for first, repeated in ((1, 5), (2, 6), (3, 4), (2, 12)):
            def amend(i, response):
                response["id"] = PRIVATE + str(first if i == repeated else i)

            with self.subTest(first=first, repeated=repeated):
                self.amend = amend
                self.assertEqual(self.invoke(expected=2), (2, {}))
                self.assertEqual(len(self.calls), repeated)
                self.assertFalse(self.csv.exists())

    def test_repeat_text_is_valid_with_new_response_ids(self):
        self.amend = lambda i, response: response.update(id=PRIVATE + str(i))
        self.assertEqual(self.invoke()[0], 0)
        self.check_protocol(32)

    def test_reject_bad_warmup_or_hit_before_writing(self):
        for which, count in [(1, 1), (5, None), (2, 10), (6, 13), (2, 0), (2, True), (6, None)]:
            def amend(i, response):
                if i == which:
                    response["usage"]["prompt_tokens_details"]["cached_tokens"] = count
            self.amend = amend
            with self.subTest(which=which, count=count):
                self.assertEqual(self.invoke()[0], 2)
                self.assertFalse(self.csv.exists())

    def test_cold_leak_or_missing_counter_cannot_support_a_flip(self):
        self.cold = "43"
        for i, (count, reason) in enumerate([(1, "cold_reuse"), (None, "missing_telemetry")]):
            self.csv = self.csv.with_name(str(i) + ".csv")
            def amend(n, response):
                if n == 4:
                    response["usage"]["prompt_tokens_details"]["cached_tokens"] = count
            self.amend = amend
            code, report = self.invoke()
            self.assertEqual(code, 3)
            self.assertIn(reason, report["reasons"])
            self.assertEqual(report["counts"]["replicated_A_only_correct"], 0)

    def test_interruption_after_a_complete_item_leaves_no_partial_file(self):
        second = dict(ITEM, question=QUESTION + " extra")
        with self.questions.open("a", encoding="utf-8") as f:
            f.write(json.dumps(second) + "\n")
        for failure in (producer.cachecheck.RequestError, KeyboardInterrupt):
            def interrupt(i, response):
                if i == 10:
                    raise failure(PRIVATE)
            self.amend = interrupt
            self.assertEqual(self.invoke(expected=2)[0], 2)
            self.assertEqual(len(self.calls), 10)
            self.assertFalse(self.csv.exists())

    def test_bad_or_ambiguous_responses_are_missing_data_not_wrong_answers(self):
        for change in (lambda r: r["choices"].append(r["choices"][0]),
                       lambda r: r.update(error={"message": PRIVATE}),
                       lambda r: r["choices"][0].update(error=PRIVATE),
                       lambda r: r["choices"][0].update(index=True),
                       lambda r: r["choices"][0].update(delta={"content": PRIVATE}),
                       lambda r: r["choices"][0]["message"].update(role="user"),
                       lambda r: r["choices"][0]["message"].update(error=PRIVATE),
                       lambda r: r["usage"].pop("completion_tokens"),
                       lambda r: r["usage"].update(total_tokens=1),
                       lambda r: r.update(system_fingerprint=" "),
                       lambda r: r["choices"][0].update(finish_reason="content_filter"),
                       lambda r: r["usage"].update(completion_tokens=33),
                       lambda r: r["choices"][0]["message"].update(tool_calls=[PRIVATE]),
                       lambda r: r["choices"][0]["message"].update(function_call=PRIVATE),
                       lambda r: r["choices"][0]["message"].update(refusal=PRIVATE),
                       lambda r: r["choices"][0]["message"].update(reasoning=PRIVATE),
                       lambda r: r["choices"][0]["message"].update(content="  ")):
            def amend(i, response):
                if i == 2:
                    change(response)
            self.amend = amend
            self.assertEqual(self.invoke()[0], 2)
            self.assertFalse(self.csv.exists())

    def test_equal_text_can_have_different_tokenizations(self):
        def retokenize(i, response):
            if i == 2:
                # Two token sequences can decode to the same graded text.
                response["usage"].update(completion_tokens=6, total_tokens=18)
        self.amend = retokenize
        self.assertEqual(self.invoke()[0], 0)
        self.check_protocol(32)

    def test_duplicate_question_field_rejected_before_request(self):
        self.questions.write_text('{"answer":"0",' + json.dumps(ITEM)[1:] + "\n")
        self.assertEqual(self.invoke()[0], 2)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.csv.exists())

    def test_cli_usage_errors_keep_input_private_and_help_is_available(self):
        for options in (("--" + PRIVATE,), ("--expected", PRIVATE), ("--port", PRIVATE)):
            self.assertEqual(self.invoke(*options)[0], 2)
        self.assertEqual(self.calls, [])
        help_text = io.StringIO()
        with contextlib.redirect_stdout(help_text), self.assertRaises(SystemExit) as exc:
            producer.main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("--worked", help_text.getvalue())

    def test_bad_input_and_overwrite_stop_before_generation(self):
        for args in ({"port": 0}, {"port": 65536}, {"expected": 0}, {"expected": 2}):
            self.assertEqual(self.invoke(**args)[0], 2)
            self.assertEqual(self.calls, [])
        self.csv.write_text("keep", encoding="utf-8")
        if os.name == "posix":
            self.csv.chmod(0o600)
        self.assertEqual(self.invoke()[0], 2)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.csv.read_text(encoding="utf-8"), "keep")

    def test_slot_count_and_identity_must_be_stable(self):
        for self.slots in (None, 0, 2, True, 1.0, "1"):
            self.assertEqual(self.invoke()[0], 2)
            self.assertEqual(self.calls, [])
        self.slots = 1
        for field in ("model", "system_fingerprint"):
            def mutate(i, response):
                if i == 6:
                    response[field] = PRIVATE + "-changed"
            self.amend = mutate
            self.assertEqual(self.invoke()[0], 2)
            self.assertFalse(self.csv.exists())


if __name__ == "__main__":
    unittest.main()
