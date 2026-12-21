"""Black-box acceptance cases for recorded_chat.py. No real exports are used.

Run with the matching llm-cachecheck package installed:
    python -IB test_recorded_chat_cli.py /path/to/recorded_chat.py
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ADAPTER = HERE / "recorded_chat.py"
if not ADAPTER.exists():
    ADAPTER = HERE.parent / "chat" / "recorded_chat.py"

RUNS = ("A1", "B1", "B2", "A2")
CANARY = "privatecase"
MODEL = CANARY + "-local-model"
PROMPT = "Return the exact routing code for " + CANARY + " ticket "
BOTH = ((True, True), (True, True))
SPLIT = ((True, True), (False, True))
SWAPPED = ((False, True), (True, True))
REVERSE = ((True, True), (True, False))


def cases():
    return [
        {"id": CANARY + str(i), "question": PROMPT + subject,
         "request": {"model": MODEL,
                     "messages": [{"role": "user", "content": PROMPT + subject}],
                     "temperature": 0, "seed": 42, "max_tokens": 32, "stream": False}}
        for i, subject in enumerate(("invoice", "delivery"), 1)
    ]


def rows(inputs, build, grades):
    """Two tasks, each with a warm grade and a cold grade repeated in ABBA order."""
    result = []
    for item, (warm_score, cold_score) in zip(inputs, grades):
        for run in RUNS:
            warm = run.startswith("A")
            ok = warm_score if warm else cold_score
            answer = item["id"] + ("-correct" if ok else "-incorrect")
            result.append({
                "id": item["id"], "run": run, "correct": ok,
                "request": dict(copy.deepcopy(item["request"]), cache_prompt=warm),
                "response": {
                    "id": "chatcmpl-" + build + "-" + item["id"] + "-" + run,
                    "model": MODEL,
                    "system_fingerprint": CANARY + "-fp-" + build,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": answer},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 5,
                              "prompt_tokens_details": {"cached_tokens": 39 if warm else 0}},
                },
            })
    return result


def json_lines(items):
    return b"".join((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
                    for item in items)


class RecordedChatCLI(unittest.TestCase):
    calls = 0

    def setUp(self):
        self.plan = cases()

    def check(self, expected, before=BOTH, after=BOTH, *, first=None, second=None,
              floor=1, digest=None, extra=(), stale=False, alias=False, count=2):
        source = json_lines(self.plan)
        locked = hashlib.sha256(source).hexdigest()
        old = first if first is not None else rows(self.plan, "base", before)
        new = second if second is not None else rows(self.plan, "next", after)
        with tempfile.TemporaryDirectory(prefix="privatecase cli ") as directory:
            root = Path(directory)
            plan = root / "privatecase plan.jsonl"
            baseline = root / "privatecase old.jsonl"
            candidate = root / "privatecase new.jsonl"
            xml = root / "privatecase result.xml"
            inputs = {plan: source, baseline: json_lines(old),
                      candidate: new if isinstance(new, bytes) else json_lines(new)}
            for dest, body in inputs.items():
                dest.write_bytes(body)
            if stale:
                xml.write_bytes(b"earlier result")
            command = [sys.executable, "-IB", str(ADAPTER), "compare", str(plan),
                       str(baseline), str(baseline if alias else candidate),
                       "--expected", str(count), "--cases-sha256", digest or locked,
                       "--min-correct", str(floor), "--junit", str(xml), *extra]
            result = subprocess.run(command, cwd=root, capture_output=True, timeout=15)
            RecordedChatCLI.calls += 1
            public = result.stdout + result.stderr + (xml.read_bytes() if xml.exists() else b"")
            for body in inputs.values():
                self.assertNotIn(hashlib.sha256(body).hexdigest().encode(), public)
            for token in (CANARY.encode(), str(root).encode(), locked.encode(),
                          hashlib.sha256((PROMPT + "invoice").encode()).hexdigest().encode()):
                self.assertFalse(token in public, "private input or digest appeared in output")
            self.assertFalse(result.stderr, "unexpected stderr")
            try:
                data = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                self.fail("process did not return a JSON report")
            self.assertIs(type(data), dict)
            self.assertIs(type(data["exit_code"]), int)
            self.assertEqual(data["exit_code"], result.returncode)
            self.assertIs(type(data["status"]), str)
            self.assertTrue(data["status"])
            allowed = (expected,) if isinstance(expected, int) else expected
            self.assertIn(result.returncode, allowed, data["status"])
            for dest, body in inputs.items():
                self.assertTrue(dest.read_bytes() == body, "input was modified")
            self.assertFalse(set(root.iterdir()) - {plan, baseline, candidate, xml},
                             "unexpected leftover file")
            if stale:
                self.assertEqual(xml.read_bytes(), b"earlier result")
            elif xml.exists() or result.returncode in (0, 1):
                suite = ElementTree.parse(xml).getroot()
                self.assertEqual(suite.tag, "testsuite")
                self.assertEqual(int(suite.attrib["failures"]), int(result.returncode == 1))
                self.assertEqual(int(suite.attrib["errors"]), int(result.returncode > 1))
            return data

    def test_clean_and_recovered_build(self):
        self.check(0)
        gained = self.check(0, SPLIT, BOTH)
        self.assertEqual(gained["counts"]["warm_gains"], 1)
        self.assertEqual(gained["counts"]["warm_losses"], 0)
        self.assertEqual(gained["counts"]["resolved_splits"], 1)

    def telemetry(self, items, status, expected=None):
        RecordedChatCLI.calls += 1
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / CANARY
            path.write_bytes(json_lines(items))
            expected = len(items) if expected is None else expected
            p = subprocess.run([sys.executable, "-IB", str(ADAPTER), "telemetry", path,
                                "--expected", str(expected)], capture_output=True, timeout=30)
            self.assertEqual((p.returncode, p.stderr), (status, b""))
            self.assertNotIn(CANARY.encode(), p.stdout)
            self.assertNotIn(td.encode(), p.stdout)
            data = json.loads(p.stdout)
            self.assertEqual(data["exit_code"], status)
            self.assertNotIn("recommendation", data)
            return data

    def test_counter_scope_and_measured_zero(self):
        items = rows(self.plan, "service", BOTH)
        result = self.telemetry(items, 0)
        self.assertEqual(result["scope"], "reported_counters_only")
        self.assertEqual(result["counts"], {"positive": 4, "zero": 4, "unknown": 0})
        for item in items:
            r = item["response"]
            r["object"] = "text_completion"
            r["choices"] = [{"text": CANARY, "finish_reason": "length"}]
            r["timings"] = {"cache_n": r["usage"].pop("prompt_tokens_details")["cached_tokens"]}
        self.assertEqual(self.telemetry(items, 0), result)
        items[0]["response"]["timings"]["prompt_n"] = 999
        self.telemetry(items, 2)
        del items[0]["response"]["timings"]
        del items[1]["response"]["usage"]["prompt_tokens"]
        self.assertEqual(self.telemetry(items, 3)["counts"], {"positive": 3, "zero": 3, "unknown": 2})

    def test_telemetry_rejects_incomplete_files_bad_counts_and_failed_replies(self):
        items = rows(self.plan, "service", BOTH)
        self.telemetry(items, 2, len(items) - 1)
        self.telemetry(items, 2, len(items) + 1)
        self.telemetry(items + items[:1], 2)
        for edits in ({"timings": {"cache_n": 0}}, {"status": "failed"},
                      {"object": "chat.completion.chunk"}, {"error": CANARY},
                      {"choices": [{"finish_reason": "error"}]}):
            changed = copy.deepcopy(items)
            changed[0]["response"].update(edits)
            self.telemetry(changed, 2)
        for bad in (True, -1, 41, "0"):
            items[0]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] = bad
            self.telemetry(items, 2)

    def test_prompt_audio_must_match_the_request(self):
        items = rows(self.plan, "next", BOTH)
        details = items[0]["response"]["usage"]["prompt_tokens_details"]
        for count in (None, 0):
            details["audio_tokens"] = count
            self.check(0, second=items)
            self.telemetry(items, 0)
        # A plausible count is useful for telemetry without a request, but
        # cannot be reconciled with the reviewed text-only chat request.
        details["audio_tokens"] = 1
        self.telemetry(items, 0)
        self.assertEqual(self.check(2, second=items)["reasons"], ["non_text_prompt"])
        for count in (41, -1, False, "0", 0.5):
            with self.subTest(count=count):
                details["audio_tokens"] = count
                self.check(2, second=items)
                self.telemetry(items, 2)

    def test_optional_completion_count_without_total(self):
        items = rows(self.plan, "next", BOTH)
        response = items[0]["response"]
        usage = response["usage"]
        del usage["completion_tokens"]
        self.telemetry(items, 0)
        for value in (None, 0, 5):
            usage["completion_tokens"] = value
            self.telemetry(items, 0)
        for value in (-1, False, 0.5, "1"):
            usage["completion_tokens"] = value
            self.telemetry(items, 2)
        usage["completion_tokens"] = 5
        message = response["choices"][0]["message"]
        del message["content"]
        self.telemetry(items, 2)
        message["content"] = None
        message["reasoning_content"] = CANARY
        self.telemetry(items, 0)
        self.check(2, second=items)

    def test_incomplete_metadata_blocks_both_paths(self):
        for level, edits in (
                ("response", {"incomplete_details": {}}), ("response", {"delta": {}}),
                ("response", {"input_truncated": True}), ("choice", {"status": "failed"}),
                ("response", {"truncated": True}), ("choice", {"truncated": True}),
                ("message", {"truncated": True}), ("choice", {"text": CANARY}),
                ("response", {"timings": {"cache_n": 39, "prompt_n": 999}}),
                ("choice", {"incomplete_details": {"reason": CANARY}}),
                ("message", {"status": "incomplete"}), ("message", {"delta": {}}),
                ("message", {"incomplete_details": {"reason": CANARY}})):
            with self.subTest(level=level, edits=edits):
                items = rows(self.plan, "next", BOTH)
                response = items[0]["response"]
                choice = response["choices"][0]
                parts = dict(response=response, choice=choice, message=choice["message"])
                parts[level].update(edits)
                self.check(2, second=items)
                self.telemetry(items, 2)
        items = rows(self.plan, "service", BOTH)
        items[0]["response"].update(object="text_completion", choices=[
            {"text": CANARY, "finish_reason": "stop", "status": "failed"}])
        self.telemetry(items, 2)

    def test_count_bounds_and_completed_metadata(self):
        items = rows(self.plan, "next", BOTH)
        response = items[0]["response"]
        response.update(incomplete_details=None, input_truncated=False, delta=None)
        response["choices"][0].update(status="completed", incomplete_details=None)
        usage = response["usage"]
        usage["completion_tokens_details"] = dict(accepted_prediction_tokens=5,
                                                   rejected_prediction_tokens=None)
        self.check(0, second=items)
        self.telemetry(items, 0)
        for field, bad in (("accepted_prediction_tokens", 6), ("rejected_prediction_tokens", -1),
                           ("accepted_prediction_tokens", True), ("rejected_prediction_tokens", 1.5)):
            with self.subTest(field=field, bad=bad):
                usage["completion_tokens_details"] = {field: bad}
                self.check(2, second=items)
                self.telemetry(items, 2)
        usage["completion_tokens_details"] = {"reasoning_tokens": 2, "audio_tokens": 1}
        self.telemetry(items, 0)
        self.check(2, second=items)

    def test_export_digests_stop_substitutions_that_erase_a_loss(self):
        old = rows(self.plan, "base", SPLIT)
        new = rows(self.plan, "next", SWAPPED)
        pins = ("--baseline-sha256", hashlib.sha256(json_lines(old)).hexdigest(),
                "--candidate-sha256", hashlib.sha256(json_lines(new)).hexdigest())
        expected = self.check(1, first=old, second=new)
        self.assertEqual(self.check(1, first=old, second=new, extra=pins), expected)
        # Each wrong export has valid, distinct response IDs and agrees with
        # its counterpart's grades, so unpinned comparisons would both pass.
        for side, a, b in (("baseline", rows(self.plan, "base", SWAPPED), new),
                           ("candidate", old, rows(self.plan, "next", SPLIT))):
            with self.subTest(changed=side):
                self.check(0, first=a, second=b)
                report = self.check(2, first=a, second=b, extra=pins)
                self.assertEqual(report["reasons"], [side + "_file_changed"])

    def test_export_digests_require_both_original_files(self):
        old = json_lines(rows(self.plan, "base", BOTH))
        new = json_lines(rows(self.plan, "next", BOTH))
        pins = ("--baseline-sha256", hashlib.sha256(old).hexdigest(),
                "--candidate-sha256", hashlib.sha256(new).hexdigest())
        self.check(0, extra=pins)
        for partial in (pins[:2], pins[2:]):
            self.assertEqual(self.check(2, extra=partial)["reasons"], ["missing_export_digest"])
        self.check(2, extra=pins + ("--candidate-sha256=" + pins[3],))
        self.check(2, extra=pins[:3] + ("",))
        self.check(2, extra=(pins[0], pins[3], pins[2], pins[1]))
        result = self.check(2, second=new.replace(b"\n", b"\r\n"), extra=pins)
        self.assertEqual(result["reasons"], ["candidate_file_changed"])
        incomplete = rows(self.plan, "next", BOTH)
        del incomplete[0]["response"]["usage"]["prompt_tokens_details"]
        self.check(3, second=incomplete,
                   extra=pins[:3] + (hashlib.sha256(json_lines(incomplete)).hexdigest(),))

    def test_supported_variants_preserve_the_decision(self):
        for variant in ("pass order", "interleaved", "completed", "automatic cache", "no fingerprint",
                        "timings", "second counter", "usage total", "length",
                        "integer grades", "exact UTF-8 messages"):
            with self.subTest(variant=variant):
                self.plan = cases()
                if variant == "exact UTF-8 messages":
                    for item in self.plan:
                        item["request"]["messages"].insert(
                            0, {"role": "system", "content": "  María — 中文 \n"})
                builds = []
                for build in ("base", "next"):
                    log = rows(self.plan, build, BOTH)
                    if variant == "pass order":
                        log = [log[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
                    elif variant == "interleaved":
                        log = [log[i] for i in (0, 4, 1, 2, 3, 5, 6, 7)]
                    for row in log:
                        response = row["response"]
                        usage = response["usage"]
                        if variant == "completed":
                            response.update(status="completed", object="chat.completion")
                            usage["completion_tokens_details"] = {"reasoning_tokens": 0}
                        elif variant == "automatic cache":
                            del row["request"]["cache_prompt"]
                        elif variant == "no fingerprint":
                            del response["system_fingerprint"]
                        elif variant in ("timings", "second counter"):
                            cached = usage["prompt_tokens_details"]["cached_tokens"]
                            response["timings"] = {"cache_n": cached}
                            if variant == "timings":
                                del usage["prompt_tokens_details"]
                        elif variant == "usage total":
                            usage["total_tokens"] = 45
                        elif variant == "length":
                            usage["completion_tokens"] = 32
                            response["choices"][0]["finish_reason"] = "length"
                        elif variant == "integer grades":
                            row["correct"] = int(row["correct"])
                    builds.append(log)
                self.check(0, first=builds[0], second=builds[1])

    def test_incompatible_chronology(self):
        """Equal arm order inside each question cannot rule out changed traffic order."""
        for order in ((0, 4, 1, 5, 2, 6, 3, 7), (0, 4, 1, 2, 3, 5, 6, 7),
                      (0, 2, 1, 3, 4, 5, 6, 7), (4, 5, 6, 7, 0, 1, 2, 3)):
            with self.subTest(order=order):
                log = rows(self.plan, "next", BOTH)
                self.check(2, second=[log[i] for i in order])

    def test_explicit_non_completion_or_impossible_token_accounting(self):
        for issue in ("partial stream", "failed response", "impossible reasoning tokens"):
            with self.subTest(issue=issue):
                log = rows(self.plan, "next", BOTH)
                response = log[0]["response"]
                if issue == "partial stream":
                    response["object"] = "chat.completion.chunk"
                elif issue == "failed response":
                    response["status"] = "failed"
                else:
                    response["usage"]["completion_tokens_details"] = {"reasoning_tokens": 6}
                self.check(2, second=log)

    def test_cross_build_reporting_and_controls(self):
        for field in ("system_fingerprint", "cache_prompt"):
            with self.subTest(field=field):
                log = rows(self.plan, "next", BOTH)
                for row in log:
                    del row["request" if field == "cache_prompt" else "response"][field]
                self.check((2, 3), second=log)

    def test_no_prompt_or_question_reuse_under_different_ids(self):
        for key in ("question", "request", "id"):
            with self.subTest(field=key):
                self.plan = cases()
                self.plan[1][key] = self.plan[0][key]
                self.check(2)

    def test_offsetting_warm_loss_is_detected(self):
        report = self.check(1, SPLIT, SWAPPED)
        counts = report["counts"]
        for key in ("warm_losses", "warm_gains", "baseline_warm_correct",
                    "candidate_warm_correct", "new_splits", "resolved_splits"):
            self.assertEqual(counts[key], 1, key)

    def test_split_reversal_is_detected(self):
        report = self.check(1, SPLIT, REVERSE)
        self.assertEqual(report["counts"]["reversed_splits"], 1)

    def test_both_per_path_minima(self):
        for deck, path in ((SPLIT, "warm"), (REVERSE, "cold")):
            with self.subTest(path=path):
                report = self.check(1, deck, deck, floor=2)
                self.assertIn("candidate_" + path + "_below_min_correct", report["reasons"])
                self.assertEqual(report["counts"]["questions_to_review"], 0)

    def test_single_path_gain_can_introduce_a_split(self):
        self.check(1, ((True, True), (False, False)), SPLIT)

    def test_no_baseline_successes(self):
        self.check(3, ((False, False), (False, False)), BOTH)

    def test_unknown_or_unreliable_exposure(self):
        for label, run, cached in (("cold missing", 1, None), ("warm missing", 0, None),
                                   ("cold leak", 2, 1), ("warm miss", 3, 0),
                                   ("different hit size", 0, 37)):
            with self.subTest(label=label):
                new = rows(self.plan, "next", BOTH)
                details = new[run]["response"]["usage"]["prompt_tokens_details"]
                if cached is None:
                    details.clear()
                else:
                    details["cached_tokens"] = cached
                self.check(3, second=new)

    def test_missing_baseline_counter_does_not_clear_regression(self):
        old = rows(self.plan, "base", BOTH)
        del old[2]["response"]["usage"]["prompt_tokens_details"]
        self.check(3, first=old, after=SWAPPED)

    def test_different_warm_coverage_across_builds(self):
        new = rows(self.plan, "next", BOTH)
        for i in (0, 3):
            new[i]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] = 38
        self.check(3, second=new)

    def test_repeat_disagreement(self):
        new = rows(self.plan, "next", BOTH)
        new[0]["response"]["choices"][0]["message"]["content"] += "!"
        self.check(3, second=new)

    def test_inconsistent_grades(self):
        for scope, changes in (("same build", (0,)), ("other build", (0, 1, 2, 3))):
            with self.subTest(scope=scope):
                new = rows(self.plan, "next", BOTH)
                for i in changes:
                    new[i]["correct"] = False
                self.check(2, second=new)

    def test_identity_changes(self):
        for key in ("model", "system_fingerprint"):
            for drop in (True, False):
                with self.subTest(field=key, removed=drop):
                    new = rows(self.plan, "next", BOTH)
                    response = new[3]["response"]
                    if drop:
                        del response[key]
                    else:
                        response[key] = CANARY + "-other"
                    self.check((2, 3), second=new)
        new = rows(self.plan, "next", BOTH)
        for row in new:
            row["response"]["model"] = CANARY + "-other"
        self.check((2, 3), second=new)

    def test_wrong_request_cannot_pass(self):
        for key, value in (("seed", 0), ("model", "other"),
                           ("temperature", 1), ("temperature", False),
                           ("cache_prompt", False), ("cache_prompt", 1),
                           ("max_tokens", 64), ("stream", 0),
                           ("messages", [{"role": "user", "content": CANARY}])):
            with self.subTest(field=key, value=str(value)):
                new = rows(self.plan, "next", BOTH)
                new[0]["request"][key] = value
                self.check((2, 3), second=new)

    def test_missing_or_duplicate_records(self):
        for label in ("within build", "between builds", "missing row", "extra row",
                      "wrong case", "replaced repeat", "duplicate entire file"):
            with self.subTest(issue=label):
                old = rows(self.plan, "base", BOTH)
                new = rows(self.plan, "next", BOTH)
                if label == "within build":
                    new[3]["response"]["id"] = new[0]["response"]["id"]
                elif label == "between builds":
                    new[0]["response"]["id"] = old[0]["response"]["id"]
                elif label == "missing row":
                    new.pop()
                elif label == "extra row":
                    new.append(new[0])
                elif label == "wrong case":
                    new[2]["id"] = "unplanned"
                elif label == "replaced repeat":
                    new[2]["run"] = "B1"
                else:
                    new = old
                self.check((2, 3), first=old, second=new)

    def test_malformed_or_contradictory_completion(self):
        for label in ("choices", "role", "error", "refusal", "tool_calls",
                      "finish", "total", "over limit", "zero completion",
                      "negative cache", "cache exceeds prompt", "boolean cache",
                      "conflicting counts", "partly missing reasoning"):
            with self.subTest(issue=label):
                new = rows(self.plan, "next", BOTH)
                r = new[0]["response"]
                choice = r["choices"][0]
                usage = r["usage"]
                details = usage["prompt_tokens_details"]
                if label == "choices":
                    r["choices"].append(copy.deepcopy(choice))
                elif label == "role":
                    choice["message"]["role"] = "user"
                elif label == "error":
                    r["error"] = {"message": CANARY}
                elif label == "refusal":
                    choice["message"]["refusal"] = CANARY
                elif label == "tool_calls":
                    choice["message"]["tool_calls"] = [{"id": CANARY}]
                elif label == "finish":
                    choice["finish_reason"] = "content_filter"
                elif label == "total":
                    usage["total_tokens"] = 46
                elif label == "over limit":
                    usage["completion_tokens"] = 33
                elif label == "zero completion":
                    usage["completion_tokens"] = 0
                elif label == "negative cache":
                    details["cached_tokens"] = -1
                elif label == "cache exceeds prompt":
                    details["cached_tokens"] = 41
                elif label == "boolean cache":
                    details["cached_tokens"] = True
                elif label == "conflicting counts":
                    r["timings"] = {"cache_n": 0}
                else:
                    choice["message"]["reasoning_content"] = CANARY
                self.check((2, 3), second=new)

    def test_duplicate_json_keys_and_wrong_types(self):
        original = json_lines(rows(self.plan, "next", BOTH))
        for label, replacement in (("duplicate", b'"correct": false, "correct": true'),
                                   ("nonstandard", b'"correct": NaN'),
                                   ("string", b'"correct": "false"'),
                                   ("number", b'"correct": 2')):
            with self.subTest(issue=label):
                self.check(2, second=original.replace(b'"correct": true', replacement, 1))
        self.check(2, second=original + b"\xff\n")

    def test_cli_and_output_guardrails(self):
        self.check((2, 3), digest="0" * 64)
        self.check((2, 3), count=1)
        self.check(2, floor=0)
        self.check(2, floor=3)
        self.check(2, before=SPLIT, after=SPLIT, floor=2, extra=("--min-correct=1",))
        self.check(2, extra=("--unexpected=" + CANARY,))
        self.check(2, stale=True)
        self.check(2, alias=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        ADAPTER = Path(sys.argv.pop(1)).resolve()
    if not ADAPTER.is_file():
        raise SystemExit("Supply the local path to recorded_chat.py.")
    outcome = unittest.main(exit=False).result
    print("Synthetic CLI invocations", RecordedChatCLI.calls)
    sys.exit(0 if outcome.wasSuccessful() else 1)
