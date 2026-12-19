"""Offline synthetic ABBA fixtures. No service, task, or model is called."""

import contextlib
import csv
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import evaluation as ev


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row(i=1, a=1, b=1):
    runs = {}
    for name in ev.RUNS:
        warm = name.startswith("A")
        score = a if warm else b
        runs[name] = ev.observation(
            digest(f"prompt{i}"), 50, 12 if warm else 0,
            digest(f"answer{score}"), "stop", bool(score),
        )
    return ev.paired_row(i, digest(f"question{i}"), runs)


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ev.main([str(arg) for arg in args])
    result = json.loads(out.getvalue())
    if err.getvalue() or result["exit_code"] != code or result["schema_version"] != 1:
        raise AssertionError("Unexpected diagnostic or exit status")
    return result


class Decisions(unittest.TestCase):
    def test_floor_and_ceiling_warnings_require_uniform_complete_outcomes(self):
        for score, warning in [(0, "all_scores_zero"), (1, "all_scores_one")]:
            rows = [row(i, score, score) for i in range(1, 11)]
            result = ev.analyze(rows, 10)
            self.assertEqual(result["warnings"], [warning])
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(ev.analyze(rows[:-1], 10)["warnings"], [])
            rows[-1]["B2_correct"] = 1 - score
            rows[-1]["B2_answer_sha256"] = digest("exception")
            self.assertEqual(ev.analyze(rows, 10)["warnings"], [])
        self.assertEqual(ev.analyze([], 1)["warnings"], [])

    def test_direction_and_denominator(self):
        rows = [row(1, 1, 0), row(2, 1, 0), row(3, 0, 1)]
        result = ev.analyze(rows, 3)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["counts"]["replicated_A_only_correct"], 2)
        self.assertEqual(result["counts"]["replicated_B_only_correct"], 1)
        self.assertEqual(result["counts"]["score_changed_A2_B2"], 3)
        self.assertEqual(result["per_run"]["A2"]["accuracy_percent"], 66.666667)
        self.assertEqual(result["delta_A_minus_B_percentage_points"], [33.333333] * 2)

    def test_opposite_flips_do_not_cancel(self):
        result = ev.analyze([row(1, 0, 1), row(2, 1, 0)], 2)
        self.assertEqual(result["delta_A_minus_B_percentage_points"], [0, 0])
        self.assertEqual(result["exit_code"], 1)

    def test_changed_text_with_same_score(self):
        r = row()
        r["B1_answer_sha256"] = r["B2_answer_sha256"] = digest("different")
        result = ev.analyze([r], 1)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["counts"]["text_changed_A2_B2"], 1)
        self.assertEqual(result["counts"]["score_changed_A2_B2"], 0)

    def test_repeat_instability_even_if_duplicate_score_changes(self):
        for field, value in [("A2_answer_sha256", digest("other")), ("B1_finish", "length")]:
            r = row(1, 1, 0)
            r[field] = value
            result = ev.analyze([r], 1)
            self.assertEqual(result["exit_code"], 3)
            self.assertEqual(result["counts"]["repeated_exposure"], 1)
            self.assertEqual(result["counts"]["stable_exposed"], 0)
            self.assertEqual(result["counts"]["repeat_disagreement"], 1)
            self.assertEqual(result["counts"]["replicated_A_only_correct"], 0)

    def test_inconclusive_takes_precedence(self):
        for field, value, reason in [
            ("B1_prompt_sha256", digest("other"), "prompt_mismatch"),
            ("A2_prompt_tokens", "51", "token_mismatch"),
            ("A1_cached_tokens", "", "missing_telemetry"),
            ("B2_prompt_tokens", None, "missing_telemetry"),
            ("B2_cached_tokens", None, "missing_telemetry"),
            ("B1_cached_tokens", "1", "cold_reuse"),
        ]:
            with self.subTest(field=field, value=value):
                r = row(1, 0, 1)
                r[field] = value
                result = ev.analyze([r, row(2, 0, 1)], 2, 50)
                self.assertEqual(result["exit_code"], 3)
                self.assertEqual(result["reasons"], [reason])
                self.assertEqual(result["counts"]["stable_exposed"], 1)
                self.assertEqual(result["counts"]["replicated_B_only_correct"], 1)

    def test_exposure_cutoff_uses_planned_denominator(self):
        rows = [row(i) for i in range(1, 11)]
        rows[0]["A2_cached_tokens"] = "0"
        self.assertEqual(ev.analyze(rows, 10)["exit_code"], 0)
        self.assertEqual(ev.analyze(rows, 10, 91)["exit_code"], 3)
        result = ev.analyze(rows[:-1], 9)
        self.assertEqual(result["required_stable_exposed"], 9)
        self.assertEqual(result["exit_code"], 3)
        self.assertEqual(ev.analyze(rows, 10, 100)["counts"]["no_repeated_A_hit"], 1)

    def test_unverified_variation_cannot_clear_ci(self):
        for field, value in [("A1_cached_tokens", "0"), ("B2_answer_sha256", digest("new"))]:
            r = row(1, 1, 0)
            r[field] = value
            result = ev.analyze([r, row(2)], 2, 50)
            self.assertEqual(result["exit_code"], 3)
            self.assertEqual(result["reasons"], ["unresolved_score_change"])
            self.assertEqual(result["counts"]["replicated_A_only_correct"], 0)

    def test_truncation_kept_and_counted(self):
        r = row(1, 0, 1)
        r["A1_finish"] = "length"
        r["A2_finish"] = "max_tokens"
        result = ev.analyze([r], 1)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["per_run"]["A1"]["truncated"], 1)
        self.assertEqual(result["counts"]["truncated"], 1)
        self.assertEqual(result["counts"]["replicated_with_truncation"], 1)

    def test_plan_order_and_coverage(self):
        rows = [row(), row(2)]
        plan = digest("\n".join(r["question_sha256"] for r in rows))
        self.assertEqual(ev.analyze(rows, 2, plan_sha256=plan)["exit_code"], 0)
        for expected in (1, 3):
            self.assertIn("coverage_mismatch", ev.analyze(rows, expected)["reasons"])
        self.assertEqual(ev.analyze([], 1)["exit_code"], 3)
        rows[0]["position"], rows[1]["position"] = "2", "1"
        self.assertEqual(ev.analyze(rows[::-1], 2, plan_sha256=plan)["reasons"],
                         ["plan_mismatch"])


class Validation(unittest.TestCase):
    def test_conflicting_evaluation_settings_precede_csv_access(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "PRIVATE.csv"
            plan = digest(row()["question_sha256"])
            common = [path, "--expected", 1, "--plan-sha256", plan, "--min-hit-percent", 90]
            for extra, reason in [
                (["--expected=2"], "conflicting_expected"),
                (["--plan-sha256", digest("other")], "conflicting_plan_sha256"),
                (["--min-hit-percent", 100], "conflicting_min_hit_percent"),
            ]:
                with self.subTest(reason=reason):
                    result = cli(*common, *extra)
                    self.assertEqual(result["exit_code"], 2)
                    self.assertEqual(result["reasons"], [reason])
                    self.assertNotRegex(json.dumps(result), "PRIVATE|[0-9a-f]{64}")
            ev.write_csv(path, [row()])
            self.assertEqual(cli(*common, *common[1:]), cli(*common[:-2]))
            self.assertEqual(cli(path, "--expected", 1, "--min-hit-percent", 0)["exit_code"], 2)

    def test_input_domains(self):
        for field, value in [
            ("A1_prompt_tokens", 0), ("B1_prompt_tokens", True),
            ("B2_cached_tokens", False), ("A1_cached_tokens", "51"),
            ("A1_cached_tokens", "-1"), ("B1_cached_tokens", "0.0"),
            ("B2_correct", 2), ("B1_correct", 1.0), ("A1_finish", "error"),
            ("A1_answer_sha256", "zz" * 32), ("question_sha256", digest("q")[:-1]),
            ("position", 2), ("A2_prompt_sha256", None), ("extra", "hidden"),
        ]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ev.InvalidInput):
                    ev.analyze([{**row(), field: value}], 1)
        for n, cutoff in [(0, 90), (1, 0), (1, 101), (True, 1), (1, 1.5)]:
            with self.assertRaises(ev.InvalidInput):
                ev.analyze([row()], n, cutoff)
        with self.assertRaises(ev.InvalidInput):
            ev.paired_row(1, digest("q"), {})

    def test_conflicting_grades_and_duplicates(self):
        with self.assertRaisesRegex(ev.InvalidInput, "conflicting_score"):
            ev.analyze([{**row(), "B1_correct": 0}], 1)
        with self.assertRaisesRegex(ev.InvalidInput, "duplicate_question"):
            ev.analyze([row(), {**row(2), "question_sha256": digest("question1")}], 2)
        with self.assertRaisesRegex(ev.InvalidInput, "duplicate_prompt"):
            ev.analyze([row(), {**row(), "position": "2",
                                "question_sha256": digest("different")}], 2)

    def test_exclusive_csv_roundtrip_and_no_private_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "PRIVATE.csv"
            r = row(1, 1, 0)
            ev.write_csv(path, [r])
            with self.assertRaises(FileExistsError):
                ev.write_csv(path, [row()])
            self.assertEqual(list(ev.read_csv(path)), [r])
            result = cli(path, "--expected", 1, "--plan-sha256", digest(r["question_sha256"]))
            self.assertEqual(result["exit_code"], 1)
            self.assertNotIn("PRIVATE", json.dumps(result))
            self.assertNotRegex(json.dumps(result), "[0-9a-f]{64}|position|question_sha256")
            self.assertEqual(cli(path, "--expected", 2)["exit_code"], 3)

    @unittest.skipUnless(os.name == "posix", "POSIX file mode")
    def test_owner_only_even_under_permissive_umask(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "evidence.csv"
            original = os.umask(0)
            try:
                ev.write_csv(path, [row()])
            finally:
                os.umask(original)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_private_errors(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "PRIVATE.csv"
            for args in [(path,), (path, "--expected", 1), (path, "--expected", "PRIVATE"),
                         (path, "--expected", 1, "--PRIVATE")]:
                result = cli(*args)
                self.assertEqual(result["exit_code"], 2)
                self.assertNotIn("PRIVATE", json.dumps(result))
            path.write_bytes(b"\xff")
            self.assertEqual(cli(path, "--expected", 1)["exit_code"], 2)
            r = row()
            r["A2_finish"] = "PRIVATE"
            values = [r[k] for k in ev.FIELDS]
            for header, data in [
                (ev.FIELDS, values), (ev.FIELDS, values[:-1]),
                (ev.FIELDS, values + ["PRIVATE"]), (ev.FIELDS + ["position"], values),
                (ev.FIELDS[:-1] + ["position"], values),
            ]:
                with path.open("w", encoding="utf-8-sig", newline="") as stream:
                    csv.writer(stream).writerows([header, data])
                result = cli(path, "--expected", 1)
                self.assertEqual(result["exit_code"], 2)
                self.assertNotIn("PRIVATE", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
