"""Guard the published example and ensure the offline trial stays offline."""
import json
import unittest
from unittest.mock import patch

from examples.replay import HERE, replay


class OfflineScoreExample(unittest.TestCase):
    @patch("urllib.request.urlopen", side_effect=AssertionError("no network"))
    def test_flat_total_still_flags_the_new_failure(self, request):
        from contextlib import redirect_stdout
        import io
        from examples.replay import main
        with redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(main(["--score-gate"]))
        request.assert_not_called()
        demo = json.loads(out.getvalue())
        self.assertEqual(demo["source"], "synthetic_score_gate")
        report = demo["report"]
        self.assertEqual((report["exit_code"], report["status"]), (1, "review_required"))
        self.assertEqual(report["reasons"], [])
        counts = report["counts"]
        for k in ("warm_losses", "warm_gains", "new_splits", "resolved_splits",
                  "candidate_warm_correct", "baseline_warm_correct", "questions_to_review"):
            self.assertEqual(counts[k], 1)
        self.assertEqual(counts["candidate_cold_correct"], 2)
        self.assertEqual(counts["baseline_cold_correct"], 2)

    @patch("examples.replay.score_example", return_value={"exit_code": 0})
    def test_demo_detects_unexpected_policy_pass(self, example):
        from examples.replay import main
        with self.assertRaisesRegex(SystemExit, "expected regression"):
            main(["--score-gate"])


class OfflineReplay(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / "qwen2.5-3b-q4km_metal_b12138.json").read_text(encoding="utf-8"))

    @patch("urllib.request.urlopen", side_effect=AssertionError("no network"))
    def test_recompute_archived_totals(self, request):
        self.data["summary"] = {}  # Do not trust recorded outcomes.
        for row in self.data["probes"]:
            row["valid"] = row["paths_differ"] = False
        code, report = replay(self.data)
        request.assert_not_called()
        self.assertEqual((code, report["summary"]["probes_verified"], report["summary"]["probes_diverged"]),
                         (1, 20, 3))

    def test_unknown_counter_blocks_result(self):
        self.data["probes"][0]["recompute_path"][0]["cached_tokens"] = None
        code, report = replay(self.data)
        self.assertEqual(code, 2)
        self.assertIn("telemetry_unknown", report["issues"])
        self.assertEqual(report["summary"]["probes_verified"], 19)


class ScoredPairs(unittest.TestCase):
    def test_archived_evaluation(self):
        from examples.scored_pairs import load
        r = load(HERE / "gsm8k-500.csv", 500)
        self.assertEqual((r["text_changes"], r["score_changes"], r["cache_hit_only_correct"],
                          r["recompute_only_correct"]), (227, 12, 9, 3))
        self.assertEqual((r["recompute_correct"], r["cache_hit_correct"],
                          r["hit_minus_recompute_percentage_points"]), (453, 459, 1.2))
        self.assertFalse(r["exposure_verified_by_importer"])

    def test_neutral_total_keeps_both_directions(self):
        from examples.scored_pairs import FIELDS, summarize
        rows = [dict(zip(FIELDS, ("private", "0", "1", "0", "0", "0", "1"))),
                dict(zip(FIELDS, ("private", "1", "0", "1", "0", "0", "0")))]
        r = summarize(rows, 2)
        self.assertEqual((r["score_changes"], r["hit_minus_recompute_percentage_points"],
                          r["cache_hit_truncated"]), (2, 0, 1))
        self.assertNotIn("private", json.dumps(r))

    def test_ambiguous_pairs_and_incomplete_runs_rejected(self):
        from examples.scored_pairs import FIELDS, summarize
        row = dict(zip(FIELDS, ("example", "0", "1", "0", "0", "0", "1")))
        for change in ({"run": "other"}, {"item_idx": "00"}, {"texts_identical": "1"},
                       {"cache_hit_correct": ""}, {"recompute_truncated": "unknown"}, {"extra": "1"}):
            other = dict(row, item_idx="1")
            other.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([row, other], 2)
        with self.assertRaises(ValueError):
            summarize([row], 2)
