"""A shorter replay must reproduce the same recorded difference on fresh runs."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay


SECRET = "private-agent"
ARMS = ("warm", "cold", "cold", "warm")


def sample():
    path = Path(__file__).parent / "examples" / "session_replay" / "tool-plan.json"
    original = json.loads(path.read_bytes())
    original["target"] = 3
    for pos in range(3, 6):
        previous = original["requests"][-1]
        messages = previous["messages"] + [original["baseline"][-1]["message"],
                                            dict(role="user", content=SECRET + str(pos))]
        request = dict(previous, messages=messages, seed=pos, max_tokens=pos + 5)
        original["requests"].append(request)
        original["baseline"].append(dict(finish_reason="stop",
                                         message=dict(role="assistant", content="OK-" + str(pos))))
    return original


class HumanReadableResults(unittest.TestCase):
    def test_terminal_outcomes(self):
        fields = dict(source_requests=5, requests=3, first_difference=3, first_changed_answer=2)
        for status, text in (("candidate_written", "3 of 5"), ("reproduced", "at request 3"),
                             ("not_reproduced", "at request 2")):
            self.assertIn(text, replay._words(dict(fields, status=status)))


class TrimReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / (SECRET + ".json")
        self.full = sample()
        self.folder = self.root / (SECRET + "-short")
        self.short = self.folder / "plan.json"
        self.path.write_bytes(replay._encode(self.full))
        self.run_number = 0

    def cli(self, code, *args):
        out, err = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("unexpected network")), \
             redirect_stdout(out), redirect_stderr(err):
            rc = replay.main(list(map(str, args)))
        self.assertEqual(err.getvalue(), "")
        report = json.loads(out.getvalue())
        self.assertEqual((rc, report["exit_code"]), (code, code), report)
        for value in (SECRET, "call-1", "lookup", "A12", str(self.root), "sha256"):
            self.assertNotIn(value, out.getvalue())
        return report

    def runs(self, path, *, difference=4, alternate="changed", drift=False, repeats=2,
             fingerprint=SECRET, cached_delta=0, prompt_delta=0, completion_delta=0):
        runs = []
        plan = replay._plan(json.loads(path.read_bytes()))
        for arm in (ARMS if repeats == 2 else ("warm", "cold") * repeats):
            self.run_number += 1
            start = replay._start(plan, arm)
            positions = iter(range(start, len(plan["requests"]) + 1))

            def respond(_, request):
                pos = next(positions)
                self.assertEqual(replay._encode(request), replay._encode(self.full["requests"][pos - 1]))
                choice = deepcopy(self.full["baseline"][pos - 1])
                if pos == 1:
                    choice["message"]["tool_calls"][0]["id"] = "generated-" + str(self.run_number)
                if (drift and arm == "warm" and pos == 2) or (arm == "cold" and pos == difference):
                    choice["message"]["content"] = alternate
                cached = 0 if pos == start else 16 + (cached_delta if pos == 2 else 0)
                usage = dict(prompt_tokens=100 + pos + prompt_delta, completion_tokens=3 + completion_delta,
                             prompt_tokens_details={"cached_tokens": cached})
                return dict(id="%s-%d-%d" % (SECRET, self.run_number, pos), model=request["model"],
                            choices=[choice], usage=usage, system_fingerprint=fingerprint)

            receipt = replay._collect(plan, arm, None, post=respond)
            destination = self.root / ("receipt-" + str(self.run_number))
            destination.write_bytes(replay._encode(receipt))
            runs.append(destination)
        return runs

    def trim(self, code, receipts, *extra):
        return self.cli(code, "trim", self.path, *receipts, "--out", self.folder, *extra)

    def verify(self, code, receipts, fresh, *extra):
        return self.cli(code, "verify-trim", self.path, *receipts, "--candidate", self.folder,
                        "--reruns", *fresh, *extra)

    def compact(self):
        trace = self.root / "trace.jsonl"
        with trace.open("wb") as out:
            for i, body in enumerate(self.full["requests"], 1):
                response = dict(id=str(i), model=body["model"], choices=[self.full["baseline"][i - 1]])
                row = dict(session_id=SECRET, position=i, request=body, response=response)
                out.write(replay._encode(row) + b"\n")
        self.path = self.root / "compact.json"
        self.cli(0, "import", trace, "--target", 3, "--expected", 5, "--compact", "--out", self.path)

    def test_preserve_original_prefix_in_both_formats(self):
        for version, end in ((1, 4), (2, 3)):
            if version == 2:
                self.compact()
                self.folder = self.root / "short-v2"
                self.short = self.folder / "plan.json"
            full = self.path.read_bytes()
            source = self.runs(self.path, difference=end)
            result = self.trim(0, source, "--require-fingerprint")
            self.assertEqual(result["status"], "candidate_written")
            self.assertEqual((result["requests"], result["source_requests"], result["target"]),
                             (end, 5, 3))
            self.assertEqual(self.path.read_bytes(), full)
            small = replay._plan(json.loads(self.short.read_bytes()))
            self.assertEqual(small["schema_version"], version)
            self.assertEqual(small["target"], 3)
            self.assertEqual(replay._encode(list(replay._bodies(small))),
                             replay._encode(self.full["requests"][:end]))
            self.assertEqual(small["baseline"], self.full["baseline"][:end])
            if version == 2:
                self.assertEqual(len(small["templates"]), end)
            marker = self.folder / "source.json"
            self.assertNotIn(SECRET, marker.read_text())
            if os.name == "posix":
                for item in (self.folder, self.short, marker):
                    self.assertEqual(item.stat().st_mode & 0o077, 0)
            self.trim(2, source)  # Existing directory and files must survive.
            reruns = self.runs(self.short, difference=end)
            report = self.verify(0, source[::-1], reruns, "--require-fingerprint")
            self.assertEqual((report["status"], report["first_difference"]), ("reproduced", end))

    def test_only_a_stable_earlier_difference_can_be_trimmed(self):
        for options, reason in ((dict(difference=5), "no_shorter_prefix"),
                                (dict(difference=None), "no_difference"),
                                (dict(drift=True), "control_changed")):
            self.assertEqual(self.trim(2, self.runs(self.path, **options))["reason"], reason)
            self.assertFalse(self.folder.exists())
        source = self.runs(self.path)
        self.assertEqual(self.trim(2, source[:-1])["reason"], "need_balanced_repeats")
        self.assertEqual(self.trim(2, source[:-1] + source[:1])["reason"], "duplicate_run")
        self.assertFalse(self.folder.exists())

    def test_baseline_and_complete_append_only_history_required(self):
        source = self.runs(self.path)
        altered = deepcopy(self.full)
        altered["requests"][-1]["messages"] = altered["requests"][-1]["messages"][-1:]
        self.path.write_bytes(replay._encode(altered))
        result = self.trim(2, source)
        self.assertEqual((result["reason"], result["position"]), ("history_prefix_changed", 5))
        del altered["baseline"]
        self.path.write_bytes(replay._encode(altered))
        self.assertEqual(self.trim(2, source)["reason"], "missing_baseline")
        self.assertFalse(self.folder.exists())

    def test_same_difference_position_cannot_hide_a_different_answer(self):
        source = self.runs(self.path)
        self.trim(0, source)
        for difference in (4, 3, None):
            reruns = self.runs(self.short, difference=difference, alternate="another answer")
            result = self.verify(1, source, reruns)
            self.assertEqual(result["status"], "not_reproduced")
            self.assertEqual(result["first_changed_answer"], difference or 4)
            self.assertEqual(result["candidate_first_difference"], difference)

    def test_same_inputs_and_conditions_are_required(self):
        source = self.runs(self.path)
        self.trim(0, source)
        for options, reason in (
            (dict(cached_delta=1), "cache_exposure_changed"),
            (dict(prompt_delta=1), "prompt_length_changed"),
            (dict(completion_delta=1), "completion_count_changed"),
            (dict(fingerprint="another-server"), "fingerprint_changed"),
            (dict(fingerprint=None), "fingerprint_changed"),
            (dict(repeats=3), "repeat_count_changed"),
            (dict(drift=True), "control_changed"),
        ):
            with self.subTest(options=options):
                self.assertEqual(self.verify(2, source, self.runs(self.short, **options))["reason"], reason)

    def test_optional_strict_fingerprints(self):
        source = self.runs(self.path, fingerprint=None)
        self.assertEqual(self.trim(2, source, "--require-fingerprint")["reason"], "missing_fingerprint")
        self.assertFalse(self.folder.exists())
        self.trim(0, source)
        reruns = self.runs(self.short, fingerprint=None)
        self.assertEqual(self.verify(0, source, reruns)["fingerprint_status"], "unavailable")
        self.assertEqual(self.verify(2, source, reruns, "--require-fingerprint")["reason"],
                         "missing_fingerprint")

    def test_discarded_suffix_response_ids_and_original_runs_cannot_be_reused(self):
        source = self.runs(self.path)
        self.trim(0, source)
        old = json.loads(source[0].read_bytes())
        for reason in ("duplicate_run", "duplicate_response_id"):
            reruns = self.runs(self.short)
            first = json.loads(reruns[0].read_bytes())
            if reason == "duplicate_run":
                first["run_id"] = old["run_id"]
            else:
                first["observations"][0]["response_id_sha256"] = old["observations"][-1]["response_id_sha256"]
            del first["receipt_sha256"]
            first["receipt_sha256"] = replay._sha(first)
            reruns[0].write_bytes(replay._encode(first))
            self.assertEqual(self.verify(2, source, reruns)["reason"], reason)

    def test_source_binding_and_exact_reconstruction_before_verification(self):
        self.compact()
        source = self.runs(self.path)
        self.trim(0, source)
        reruns = self.runs(self.short)
        self.assertEqual(self.verify(2, self.runs(self.path), reruns)["reason"], "trim_file_changed")
        self.assertEqual(self.verify(2, source, source)["reason"], "plan_changed")
        for path in (self.short, self.folder / "source.json"):
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            self.assertEqual(self.verify(2, source, reruns)["reason"], "trim_file_changed")
            path.write_bytes(data)
        self.assertEqual(self.verify(0, source, reruns)["status"], "reproduced")


if __name__ == "__main__":
    unittest.main()
