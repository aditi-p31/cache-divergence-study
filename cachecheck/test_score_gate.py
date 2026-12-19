"""Offline release checks on synthetic scored evaluations."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import evaluation as ev
from examples import score_gate as gate


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def rows(*pairs):
    result = []
    for i, (warm, cold) in enumerate(pairs, 1):
        runs = {}
        for run in ev.RUNS:
            hit = run.startswith("A")
            ok = int(warm if hit else cold)
            runs[run] = ev.observation(h("prompt-%d" % i), 70, 69 if hit else 0,
                                       h("answer-%d-%s" % (i, ok)), "stop", ok)
        result.append(ev.paired_row(i, h("item-%d" % i), runs))
    return result


class ScoreGateTests(unittest.TestCase):
    def setUp(self):
        self.old = rows("11", "01")
        self.new = rows("01", "11")
        self.plan = h("\n".join(r["question_sha256"] for r in self.old))

    def check(self, code=3, min_correct=None):
        r = gate.compare(self.old, self.new, 2, self.plan, min_correct=min_correct)
        self.assertEqual(r["exit_code"], code)
        return r

    def test_balanced_regression(self):
        report = self.check(1)
        c = report["counts"]
        self.assertEqual(c["baseline_warm_correct"], c["candidate_warm_correct"])
        for k in ("warm_losses", "warm_gains", "new_splits", "resolved_splits",
                  "questions_with_loss", "questions_to_review"):
            self.assertEqual(c[k], 1)

    def test_both_arms_lose_one_item(self):
        self.new = rows("00", "11")
        c = self.check(1)["counts"]
        self.assertEqual((c["cold_losses"], c["warm_losses"], c["questions_to_review"]), (1, 1, 1))

    def test_reversing_direction_is_a_loss(self):
        self.new = rows("11", "10")
        c = self.check(1)["counts"]
        self.assertEqual((c["reversed_splits"], c["new_splits"], c["cold_losses"]), (1, 0, 1))

    def test_improvement_can_reveal_new_cache_sensitivity(self):
        self.old = rows("00", "11")
        c = self.check(1)["counts"]
        self.assertEqual((c["questions_with_loss"], c["new_splits"]), (0, 1))

    def test_existing_or_resolved_difference(self):
        self.new = rows("11", "01")
        self.assertEqual(self.check(0)["counts"]["unchanged_splits"], 1)
        self.new = rows("11", "11")
        self.assertEqual(self.check(0)["warnings"], ["candidate_all_scores_one"])

    def test_all_wrong_is_not_a_pass(self):
        self.old = self.new = rows("00", "00")
        self.assertEqual(self.check()["reasons"], ["no_correct_responses"])

    def test_empty_baseline_cannot_prove_no_loss(self):
        self.old = rows("00", "00")
        self.new = rows("11", "11")
        for floor in (None, 2):
            r = self.check(3, floor)
            self.assertEqual(r["status"], "inconclusive")
            self.assertEqual(r["reasons"], ["baseline_no_correct_responses"])
        # A complete loss relative to a useful baseline still requires review.
        self.old, self.new = self.new, self.old
        self.assertEqual(self.check(1)["counts"]["questions_with_loss"], 2)

    def test_floor_on_each_candidate_path(self):
        for pair, arms in [("01", ["warm"]), ("10", ["cold"]),
                           ("00", ["warm", "cold"]), ("11", [])]:
            with self.subTest(pair=pair):
                self.old = self.new = rows("11", pair)
                self.assertNotIn("min_correct", self.check(0))
                self.assertEqual(self.check(0, 1)["reasons"], [])
                r = self.check(1 if arms else 0, 2)
                self.assertEqual(r["min_correct"], 2)
                self.assertEqual(r["reasons"],
                                 ["candidate_" + a + "_below_min_correct" for a in arms])
                self.assertEqual(r["counts"]["questions_to_review"], 0)

    def test_floor_does_not_hide_offsetting_losses(self):
        r = self.check(1, 1)
        self.assertEqual(r["reasons"], [])
        self.assertEqual(r["counts"]["warm_losses"], 1)
        r = self.check(1, 2)
        self.assertEqual(r["reasons"], ["candidate_warm_below_min_correct"])
        self.assertEqual(r["counts"]["questions_to_review"], 1)

    def test_invalid_floor_rejected_before_comparison(self):
        for bad in (-1, 0, 3, "1", True, 1.0):
            with self.subTest(bad=bad), self.assertRaisesRegex(ev.InvalidInput, "invalid_min_correct"):
                gate.compare(self.old, self.new, 2, self.plan, min_correct=bad)

    def test_floor_requires_complete_evidence(self):
        self.new.pop()
        self.assertIn("candidate_coverage_mismatch", self.check(3, 2)["reasons"])

    def test_composed_cli_cannot_override_a_release_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, xml = [Path(folder) / x for x in ("old.csv", "new.csv", "gate.xml")]
            ev.write_csv(a, self.old)
            ev.write_csv(b, self.old)

            def invoke(*options):
                with redirect_stdout(io.StringIO()) as out:
                    code = gate.main([str(a), str(b), *options])
                self.assertNotIn(folder, out.getvalue())
                self.assertNotIn(self.plan, out.getvalue())
                self.assertNotIn(h("other-plan"), out.getvalue())
                return code, json.loads(out.getvalue())

            # One of two warm answers passes. An appended option must not
            # silently relax the shared CI minimum or replace the frozen plan.
            shared = ["--expected", "2", "--plan-sha256", self.plan, "--min-correct", "2"]
            self.assertEqual(invoke(*shared)[0], 1)
            for override, reason in [
                (["--min-correct=1"], "conflicting_min_correct"),
                (["--expected", "1"], "conflicting_expected"),
                (["--plan-sha256=" + h("other-plan")], "conflicting_plan_sha256"),
            ]:
                for order, options in enumerate((shared + override, override + shared)):
                    with self.subTest(reason=reason, order=order):
                        code, result = invoke("--junit", str(xml), *options)
                        self.assertEqual(code, 2)
                        self.assertEqual(result["status"], "invalid_input")
                        self.assertEqual(result["reasons"], [reason])
                        self.assertFalse(xml.exists())

            matching = ["--min-correct=2", "--expected=2", "--plan-sha256=" + self.plan]
            self.assertEqual(invoke(*shared, *matching), invoke(*shared))

    def test_export_pins_reject_clean_substitutions_and_keep_regressions(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder) / name for name in ("baseline.csv", "candidate.csv")]
            ev.write_csv(a, self.old)
            ev.write_csv(b, self.new)
            first, second = a.read_bytes(), b.read_bytes()
            x, y = (hashlib.sha256(raw).hexdigest() for raw in (first, second))
            pins = ["--baseline-sha256", x, "--candidate-sha256", y]

            def check(code, *extra):
                xml = Path(folder) / "check.xml"
                with redirect_stdout(io.StringIO()) as out:
                    actual = gate.main([str(a), str(b), "--expected", "2", "--plan-sha256",
                                        self.plan, "--junit", str(xml), *extra])
                self.assertEqual(actual, code)
                report = json.loads(out.getvalue())
                self.assertEqual(report["exit_code"], actual)
                for private in (folder, self.plan, x, y):
                    self.assertNotIn(private, out.getvalue())
                if xml.exists():
                    self.assertEqual(json.loads(ET.parse(xml).findtext("testcase/system-out")), report)
                    if os.name == "posix":
                        self.assertFalse(xml.stat().st_mode & 0o077)
                    xml.unlink()
                return report

            self.assertEqual(check(1), check(1, *pins))
            self.assertEqual(check(1, *pins, *pins), check(1, *pins))
            for missing in (pins[:2], pins[2:]):
                self.assertEqual(check(2, *missing)["reasons"], ["missing_export_digest"])
            for key in ("baseline", "candidate"):
                reason = "conflicting_" + key + "_sha256"
                self.assertEqual(check(2, *pins, "--" + key + "-sha256=" + h("other"))["reasons"], [reason])
            for path, replacement, reason in [(a, second, "baseline_file_changed"),
                                              (b, first, "candidate_file_changed")]:
                path.write_bytes(replacement)
                check(0)
                self.assertEqual(check(2, *pins)["reasons"], [reason])
                a.write_bytes(first)
                b.write_bytes(second)
            b.write_bytes(first)
            check(0, *pins[:3], x)

    def test_pinned_csv_reads_verified_bytes_once_including_bom_and_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.csv"
            ev.write_csv(path, self.new)
            original = path.read_bytes()
            raw = b"\xef\xbb\xbf" + original.replace(b"\r\n", b"\n")
            pin = hashlib.sha256(raw).hexdigest()
            # The file on disk has changed by the time parsing begins.
            path.write_bytes(b"changed after reading")
            with patch.object(Path, "read_bytes", return_value=raw) as read:
                self.assertEqual(list(gate._input_rows(path, pin, "candidate")), self.new)
                read.assert_called_once_with()
            with self.assertRaisesRegex(ev.InvalidInput, "candidate_file_changed"):
                list(gate._input_rows(path, pin, "candidate"))

    def test_cli_floor_and_junit(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, xml = [Path(folder) / x for x in ("a.csv", "b.csv", "out.xml")]
            ev.write_csv(a, self.old)
            ev.write_csv(b, self.old)
            args = [str(a), str(b), "--expected", "2", "--plan-sha256", self.plan,
                    "--min-correct"]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(gate.main(args + ["2", "--junit", str(xml)]), 1)
            r = json.loads(out.getvalue())
            self.assertEqual(r["status"], "review_required")
            self.assertEqual(r["reasons"], ["candidate_warm_below_min_correct"])
            root = ET.parse(xml).getroot()
            self.assertEqual(root.get("failures"), "1")
            self.assertEqual(json.loads(root.findtext("testcase/system-out")), r)
            for bad in ("0", "-1", "3", "1.5", "private-input"):
                with self.subTest(bad=bad), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(gate.main(args + [bad]), 2)
                    self.assertEqual(json.loads(out.getvalue())["status"], "invalid_input")
                    self.assertNotIn("private-input", out.getvalue())

    def test_incomplete_or_unstable_data(self):
        for k, v in [("A1_cached_tokens", "0"), ("A1_cached_tokens", ""),
                     ("A1_answer_sha256", h("unstable")), ("B2_cached_tokens", "1")]:
            with self.subTest(k=k, v=v):
                self.new = rows("11", "11")
                self.new[0][k] = v
                self.check()
        self.new.pop()
        self.check()

    def test_other_plan(self):
        self.plan = "c" * 64
        self.assertIn("candidate_plan_mismatch", self.check()["reasons"])

    def test_unequal_inputs_across_builds(self):
        for k, v in [("prompt_sha256", h("different")), ("prompt_tokens", "71")]:
            self.new = rows("01", "11")
            for run in ev.RUNS:
                self.new[0][run + "_" + k] = v
            self.assertEqual(self.check()["reasons"], ["input_changed"])

    def test_changed_warm_coverage(self):
        self.new[1]["A1_cached_tokens"] = "68"
        self.assertEqual(self.check()["reasons"], ["warm_coverage_changed"])

    def test_inconsistent_grader_across_files(self):
        self.new = rows("00", "11")
        for run in ev.RUNS:
            self.new[0][run + "_answer_sha256"] = self.old[0]["B1_answer_sha256"]
        self.assertEqual(self.check(2)["reasons"], ["conflicting_score"])

    def test_length_is_normalized_and_retained(self):
        self.new = rows("11", "11")
        self.new[1]["B1_finish"] = "length"
        self.new[1]["B2_finish"] = "max_tokens"
        self.assertEqual(self.check(0)["candidate_length_stops"], 1)

    def test_cli_private_inputs_and_aggregate_junit(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, xml = [Path(folder) / x for x in ("secret-a", "secret-b", "secret.xml")]
            ev.write_csv(a, self.old)
            ev.write_csv(b, self.new)
            args = [str(a), str(b), "--expected", "2", "--plan-sha256", self.plan,
                    "--junit", str(xml)]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(gate.main(args), 1)
                original = xml.read_bytes()
                self.assertEqual(gate.main(args), 2)
                self.assertEqual(xml.read_bytes(), original)
                self.assertEqual(gate.main([str(a), str(a), *args[2:-2]]), 2)
                self.assertEqual(gate.main(["--private-token"]), 2)
            root = ET.fromstring(original)
            self.assertEqual(root.get("failures"), "1")
            self.assertIsNotNone(root.find("testcase/failure"))
            self.assertEqual(json.loads(root.findtext("testcase/system-out")),
                             json.loads(out.getvalue().splitlines()[0]))
            for private in ("secret", folder, "private-token", self.plan, h("item-2"),
                            h("answer-1-0"), h("prompt-2")):
                self.assertNotIn(private, out.getvalue() + xml.read_text())

    def test_junit_marks_incomplete_run_as_error(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            xml = d / "error.xml"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main([str(d / "missing"), str(d / "other"),
                                            "--expected", "2", "--plan-sha256", self.plan,
                                            "--junit", str(xml)]), 2)
            self.assertIsNotNone(ET.parse(xml).find("testcase/error"))


if __name__ == "__main__":
    unittest.main()
