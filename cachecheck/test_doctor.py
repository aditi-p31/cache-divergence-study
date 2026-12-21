"""Offline evidence checks for the saved-response doctor. No network or model."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import doctor
import serial_trial as serial


SECRET = "private-data-never-in-a-report"


def fixture():
    request = dict(model=SECRET, temperature=0, max_tokens=12, stream=False,
                   messages=[dict(role="user", content=SECRET)],
                   chat_template_kwargs=dict(enable_thinking=False))
    captures, events = [], []
    for i, cached in enumerate((0, 336, 0), 1):
        arm = "on" if i < 3 else "off"
        scope = dict(ordinal=i, run_id=SECRET, engine_id=SECRET + arm, condition=arm)
        response = dict(model=SECRET, id=SECRET + str(i),
                        choices=[dict(finish_reason="stop",
                                      message=dict(role="assistant", content=SECRET))],
                        usage=dict(prompt_tokens=347, completion_tokens=2, total_tokens=349,
                                   prompt_tokens_details=dict(cached_tokens=cached)))
        captures.append(dict(scope, request=deepcopy(request), response=response))
        events.append(dict(scope, model=SECRET, response_id=response["id"],
                           request_sha256=serial.digest(request), prompt_tokens=347, cached_tokens=cached))
    return captures, events


def write_lines(path, items):
    path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")


class DoctorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix=SECRET)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.captures, self.events = fixture()
        self.left, self.right, self.out = (self.root / name for name in ("captures", "events", "joined"))

    def cli(self, *args, reason=None):
        out, err = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("network forbidden")), \
                redirect_stdout(out), redirect_stderr(err):
            code = doctor.main(list(map(str, args)))
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn(SECRET, out.getvalue())
        self.assertNotIn(self.events[0]["request_sha256"], out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["exit_code"], code)
        self.assertEqual(result["tool_version"], doctor.__version__)
        self.assertEqual(code, 0 if not reason else 2, result)
        if reason:
            self.assertEqual(result["reasons"], [reason])
            self.assertTrue(result["next_step"])
        return result

    def join(self, *args, reason=None):
        write_lines(self.left, self.captures)
        write_lines(self.right, self.events)
        before = self.left.read_bytes(), self.right.read_bytes()
        report = self.cli("join", self.left, self.right, *args, reason=reason)
        self.assertEqual(before, (self.left.read_bytes(), self.right.read_bytes()))
        return report

    def preflight(self, reason=None):
        paths = []
        for i, value in enumerate([self.captures[0]["request"]] +
                                  [r["response"] for r in self.captures]):
            paths.append(self.root / str(i))
            paths[-1].write_text(json.dumps(value), encoding="utf-8")
        return self.cli("preflight", *paths, reason=reason)

    def test_retried_or_failed_attempt_never_establishes_a_cache_hit(self):
        for field, value in (("retries", 1), ("retried", True), ("attempt", 2),
                             ("retry", 0), ("http_status", 503), ("status_code", "200")):
            with self.subTest(field=field):
                self.captures, self.events = fixture()
                self.captures[1]["response"][field] = value
                result = self.preflight("unverified_attempt")
                self.assertEqual(result["position"], "repeat")
                self.join("--preflight", "--out", self.out, reason="unverified_attempt")
                self.assertFalse(self.out.exists())
        self.captures, self.events = fixture()
        self.captures[1]["response"].update(status_code=200, retry=False, attempts=1)
        self.preflight()
        self.join("--expected", 3)

    def test_guidance_and_demo_never_claim_to_test_a_server(self):
        self.assertEqual(self.cli()["status"], "guidance")
        demo = self.cli("demo")
        self.assertEqual(demo["source"], "synthetic")
        self.assertEqual(demo["report"]["status"], "preflight_passed")
        self.assertEqual(demo["report"]["engine_only"], 2)
        self.assertFalse(list(self.root.iterdir()))

    def test_missing_first_zero_and_verified_engine_fallback(self):
        self.assertEqual(self.preflight()["cached_tokens"], [0, 336, 0])
        self.captures[0]["response"]["usage"]["prompt_tokens_details"] = None
        report = self.preflight("missing_cache_count")
        self.assertEqual(report["position"], "first")
        self.assertIn("engine", report["next_step"])
        self.events.reverse()  # ID join, verified execution ordinals, no positional zip.
        actual = self.join("--preflight")
        self.assertEqual(actual["status"], "preflight_passed")
        self.assertEqual(actual["cached_tokens"], [0, 336, 0])
        self.assertEqual((actual["engine_only"], actual["corroborated"]), (1, 2))
        self.assertFalse(actual["private_output"])
        self.assertEqual(set(self.root.iterdir()) - {self.root / str(i) for i in range(4)},
                         {self.left, self.right})

    def test_report_specific_fix_for_control_failure(self):
        for i, count, reason in ((0, 7, "first_not_cold"), (1, 0, "repeat_missed"), (2, 3, "off_hit")):
            with self.subTest(reason=reason):
                self.captures, self.events = fixture()
                self.captures[i]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] = count
                self.events[i]["cached_tokens"] = count
                self.preflight(reason)
                self.join("--preflight", reason=reason)

    def test_ambiguous_attempts_are_never_filtered(self):
        for side in ("captures", "events"):
            for change, reason in (("duplicate", "duplicate_response_id"),
                                   ("missing", "incomplete_coverage"),
                                   ("extra", "incomplete_coverage")):
                with self.subTest(side=side, change=change):
                    self.captures, self.events = fixture()
                    rows = getattr(self, side)
                    if change == "duplicate":
                        rows[1] = deepcopy(rows[0])
                    elif change == "missing":
                        rows.pop()
                    else:
                        rows.append(deepcopy(rows[1]))
                        if side == "events":
                            rows[-1]["response_id"] += "-retry"
                    self.join("--preflight", "--out", self.out, reason=reason)
                    self.assertFalse(self.out.exists())
        self.captures, self.events = fixture()
        self.events.pop()
        self.captures.pop()
        self.join("--expected", "3", reason="incomplete_coverage")

    def test_reject_mixed_launches_order_and_identities(self):
        for name, value, reason in (
            ("engine_id", "other", "scope_changed"),
            ("run_id", "other", "scope_changed"),
            ("condition", "off", "scope_changed"),
            ("ordinal", 1, "order_changed"),
            ("response_id", "other", "incomplete_coverage"),
            ("request_sha256", "0" * 64, "request_changed"),
            ("model", "alias", "request_changed"),
            ("prompt_tokens", 348, "request_changed"),
            ("cached_tokens", 333, "count_conflict"),
        ):
            with self.subTest(name=name):
                self.captures, self.events = fixture()
                self.events[1][name] = value
                self.join("--preflight", reason=reason)
        for pos, name, value in ((1, "run_id", "run2"), (1, "engine_id", "engine2"),
                                 (2, "engine_id", SECRET + "on")):
            with self.subTest(pos=pos, field=name):
                self.captures, self.events = fixture()
                for rows in (self.captures, self.events):
                    rows[pos][name] = value
                self.join("--expected", "3", reason="scope_changed")
        self.captures, self.events = fixture()
        self.captures[2]["response"]["system_fingerprint"] = SECRET
        self.join("--preflight", reason="fingerprint_changed")

    def test_general_join_is_distinct_from_repeated_request_preflight(self):
        self.captures[2]["response"]["usage"].update(prompt_tokens=342, total_tokens=344)
        self.events[2]["prompt_tokens"] = 342
        self.join("--expected", "3", reason="request_changed")
        self.captures, self.events = fixture()
        self.captures[1]["request"]["max_tokens"] += 1
        self.events[1]["request_sha256"] = serial.digest(self.captures[1]["request"])
        self.join("--preflight", reason="request_changed")
        report = self.join("--expected", "3")
        self.assertEqual(report["status"], "joined")
        self.assertEqual((report["records"], report["positive"], report["zero"]), (3, 1, 2))
        self.assertNotIn("cached_tokens", report)

    def test_missing_or_invalid_engine_readings_do_not_become_zeros(self):
        self.captures[0]["response"]["usage"].pop("prompt_tokens_details")
        for bad in (None, -1, 348, True, 0.0, "0"):
            with self.subTest(bad=bad):
                self.events[0]["cached_tokens"] = bad
                self.join("--preflight", reason="invalid_engine_event")
        self.events[0].pop("cached_tokens")
        self.events[0]["global_hit_rate"] = 0
        self.join("--preflight", reason="invalid_engine_event")

    def test_counter_merge_never_repairs_bad_evidence(self):
        raw = self.captures[0]["response"]
        for value in (-1, "0", 0.0, False, 777):
            raw["usage"]["prompt_tokens_details"]["cached_tokens"] = value
            self.join("--preflight", reason="invalid_cache_count")
        raw["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        raw["timings"] = {"cache_n": 12}
        self.join("--preflight", reason="invalid_cache_count")
        raw["usage"]["prompt_tokens_details"] = None
        self.join("--preflight", reason="count_conflict")
        raw["timings"]["cache_n"] = 0
        self.assertEqual(self.join("--preflight")["engine_only"], 0)
        raw["truncated"] = True
        self.join("--preflight", reason="invalid_reply")

    @unittest.skipUnless(os.name == "posix", "private files require POSIX permissions")
    def test_new_private_output_only_after_success(self):
        self.captures[0]["response"]["usage"]["prompt_tokens_details"] = dict(audio_tokens=0)
        report = self.join("--preflight", "--out", self.out)
        self.assertTrue(report["private_output"])
        self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o600)
        before = self.out.read_bytes()
        rows = [json.loads(line) for line in before.splitlines()]
        self.assertEqual([r["count_source"] for r in rows],
                         ["engine_only", "corroborated", "corroborated"])
        self.assertEqual(rows[0]["response"]["usage"]["prompt_tokens_details"],
                         dict(audio_tokens=0, cached_tokens=0))
        self.assertEqual(serial.preflight(rows[0]["request"], *(r["response"] for r in rows))
                         ["status"], "preflight_passed")
        for target in (self.left, self.right, self.out, "-"):
            self.join("--preflight", "--out", target, reason="private_output_failed")
        self.assertEqual(before, self.out.read_bytes())

    def test_malformed_input_and_cli_diagnostics_are_private(self):
        self.cli("--" + SECRET, reason="invalid_arguments")
        self.cli("join", self.left, self.right, reason="invalid_arguments")
        self.cli("join", self.left, self.right, "--preflight", "--expected", "3",
                 reason="invalid_arguments")
        self.cli("join", self.left, self.right, "--preflight", "--preflight",
                 reason="invalid_arguments")
        self.join("--expected", "0", reason="invalid_arguments")
        self.left.write_text(SECRET, encoding="utf-8")
        self.right.write_text('{"id":"a","id":"b"}', encoding="utf-8")
        self.cli("join", self.left, self.right, "--preflight", reason="invalid_input")
        self.cli("preflight", self.left, self.left, self.left, self.left, reason="invalid_input")


if __name__ == "__main__":
    unittest.main()
