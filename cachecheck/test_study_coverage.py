"""A matched replication can require the same measured reuse for each request."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import serial_trial as trial
import stability as st
import study
from test_study import key, run


def sites(**options):
    left, right = run(**options), run("private-right", **options)
    for row in right[1] + right[2]:
        row["fingerprint_sha256"] = left[1][0]["fingerprint_sha256"]
    return left, right


class MatchedCacheCounts(unittest.TestCase):
    def test_matching_first_hits_and_later_counts_keep_outcome_checks(self):
        left, right = sites(pairs=2, passes=2, labels=(1,))
        left[1][1]["cached_tokens"] = right[1][1]["cached_tokens"] = 33
        right[1][-1]["label"] = "no"
        a, b = [(plan, iter(on), iter(off)) for plan, on, off in (left, right)]
        report = study.analyze(*a, other=b, answers=key(left[0]), top_k=2, require_matched_cache_counts=True)
        self.assertEqual((report["exit_code"], report["status"], report["quality"]), (1, "changed", "errors"))
        coverage = report["comparison"]["input_coverage"]
        self.assertTrue(coverage["required"])
        self.assertEqual(coverage["cache_counts"], dict(enabled_requests=8, mismatched_requests=0,
                         mismatched_probes=0, mismatches_by_pass=[0, 0], first_pass_hits=dict(left=1, right=1)))
        self.assertEqual(report["sites"]["right"]["metrics"]["label"]["quality"]["on_losses"], 1)

    def test_swapped_counts_are_hidden_by_equal_pass_aggregates(self):
        left, right = sites()
        for data, counts in ((left, (60, 80, 80, 60)), (right, (80, 60, 60, 80))):
            for row, cached in zip(data[1][2:], counts):
                row["cached_tokens"] = cached
        for matched in (False, True):
            report = study.analyze(*left, other=right, require_matched_inputs=matched)
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["sites"]["left"]["reuse_by_pass"], report["sites"]["right"]["reuse_by_pass"])
            self.assertNotIn("cache_counts", report["comparison"]["input_coverage"])
        report = study.analyze(*left, other=right, min_reuse_percent=60, require_matched_cache_counts=True)
        self.assertEqual((report["exit_code"], report["reasons"]), (2, ["cross_site_cache_count_changed"]))
        self.assertNotIn("sites", report)
        self.assertNotIn("comparison", report)
        self.assertNotIn("metrics", str(report))
        self.assertEqual(report["detail"]["input_coverage"]["cache_counts"], dict(
            enabled_requests=6, mismatched_requests=4, mismatched_probes=2,
            mismatches_by_pass=[0, 2, 2], first_pass_hits=dict(left=0, right=0)))

    def test_matched_inputs_are_implicit_and_counts_are_exact(self):
        left, right = sites(legacy=True)
        for data in (left, right):
            for row in data[1] + data[2]:
                row["prompt_tokens"] = 2**31 - 1
        left[1][1]["cached_tokens"], right[1][1]["cached_tokens"] = 1, 2
        # Both first-pass reuse percentages round to zero.
        report = study.analyze(*left, other=right, require_matched_cache_counts=True)
        self.assertEqual(report["reasons"], ["cross_site_cache_count_changed"])
        self.assertEqual(report["detail"]["input_coverage"]["cache_counts"]["mismatches_by_pass"], [1, 0, 0])
        left[1][1]["cached_tokens"] = 0
        for row in right[1] + right[2]:
            row["prompt_tokens"] -= 1
            row["fingerprint_sha256"] = trial.digest(None)
        report = study.analyze(*left, other=right, require_matched_cache_counts=True)
        self.assertEqual(set(report["reasons"]), {"cross_site_prompt_length_changed",
                         "cross_site_first_pass_exposure_changed", "cross_site_fingerprint_unknown",
                         "cross_site_cache_count_changed"})
        counts = report["detail"]["input_coverage"]["cache_counts"]
        self.assertEqual(counts["first_pass_hits"], dict(left=0, right=1))

    def test_incomplete_or_invalid_coverage_takes_priority(self):
        for arm, index, cached, reason in ((1, 1, None, "missing_cache_count"),
                                           (1, 0, 1, "on_session_not_cold"),
                                           (1, 2, 0, "no_reuse_on_later_pass"),
                                           (1, 2, 59, "insufficient_reuse"),
                                           (2, 0, 1, "off_contaminated")):
            with self.subTest(reason=reason):
                left, right = sites()
                right[arm][index]["cached_tokens"] = cached
                report = study.analyze(*left, other=right, min_reuse_percent=60, require_matched_cache_counts=True)
                self.assertEqual((report["exit_code"], report["reasons"], report["site"]), (2, [reason], "right"))
                self.assertNotIn("input_coverage", report["detail"])

    def test_requires_comparison_and_boolean(self):
        left, right = sites()
        with self.assertRaises(st.InvalidInput):
            study.analyze(*left, require_matched_cache_counts=True)
        for value in (1, None, "true"):
            with self.assertRaises(st.InvalidInput):
                study.analyze(*left, other=right, require_matched_cache_counts=value)

    def test_private_cli_output_and_options(self):
        def cli(code, *args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(study.main(list(map(str, args))), code)
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn("private", out.getvalue())
            self.assertNotIn(left[1][0]["fingerprint_sha256"], out.getvalue())
            return json.loads(out.getvalue())

        left, right = sites()
        flag = "--require-matched-cache-counts"
        with TemporaryDirectory() as tmp:
            files = [Path(tmp) / ("private-%d" % i) for i in range(6)]
            for f, obj in zip(files, left + right):
                rows = obj if type(obj) is list else [obj]
                f.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(cli(0, "compare", *files, flag)["status"], "stable")
            cli(2, "check", *files[:3], flag)
            self.assertEqual(cli(2, "compare", *files, flag, flag)["reasons"], ["repeated_option"])
            right[1][-1]["cached_tokens"] -= 1
            files[4].write_text("".join(json.dumps(row) + "\n" for row in right[1]))
            held = cli(2, "compare", *files, flag, "--require-matched-inputs")
            self.assertEqual(held["reasons"], ["cross_site_cache_count_changed"])
            self.assertEqual(held["detail"]["input_coverage"]["cache_counts"]["mismatches_by_pass"], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
