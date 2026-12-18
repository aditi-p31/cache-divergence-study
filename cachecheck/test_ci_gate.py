"""Exercise the synthetic comparison without a model or package installation."""
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import cachecheck
import compare
from examples import ci_gate


@unittest.skipUnless(hasattr(os, "fchmod"), "private manifests require POSIX")
class TestCIGate(unittest.TestCase):
    def run_example(self, enforce=False):
        output, errors = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, CACHECHECK_API_KEY="private-key"), \
                patch("urllib.request.urlopen", side_effect=AssertionError("unexpected HTTP")), \
                redirect_stdout(output), redirect_stderr(errors):
            code = ci_gate.run(cachecheck, compare, enforce)
        self.assertEqual(errors.getvalue(), "")
        for private in ("private-key", "synthetic reply", "synthetic-runner", "example.invalid",
                        ".private", "probe_results", "0" * 64, "b100", "b101"):
            self.assertNotIn(private, output.getvalue())
        return code, json.loads(output.getvalue())

    def test_gate_detects_new_probe_and_cleans_up(self):
        with patch.object(compare, "main", wraps=compare.main) as cli:
            code, report = self.run_example()
        self.assertEqual(code, 0)
        self.assertIs(report["synthetic"], True)
        self.assertIs(report["task_scores_evaluated"], False)
        self.assertEqual(report["gate_exit"], 1)
        self.assertEqual(report["status"], "new_divergence")
        for key in ("baseline_diverged", "candidate_diverged",
                    "newly_divergent", "no_longer_divergent"):
            self.assertEqual(report[key], 1)
        files = cli.call_args.args[0]
        self.assertEqual(files[-1], "--allow-engine-change")
        self.assertTrue(all(not Path(name).exists() for name in files[:-1]))

    def test_enforce_propagates_regression(self):
        code, report = self.run_example(enforce=True)
        self.assertEqual(code, 1)
        self.assertEqual(code, report["gate_exit"])

    def test_failed_diagnostic_stops_comparison(self):
        with patch.object(cachecheck, "main", return_value=2), patch.object(compare, "main") as cli:
            self.assertEqual(self.run_example(True), (2, {"synthetic": True, "status": "example_failed"}))
        cli.assert_not_called()

    def test_no_false_success_for_wrong_comparison(self):
        with patch.object(compare, "main", side_effect=lambda _: print('{"status":"inconclusive"}')):
            self.assertEqual(self.run_example(), (2, {"synthetic": True, "status": "example_failed"}))


if __name__ == "__main__":
    unittest.main()
