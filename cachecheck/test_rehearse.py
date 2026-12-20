"""Check the source-only collector rehearsal with no installed package."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.answer_key import rehearse


class CollectorRehearsal(unittest.TestCase):
    def test_fresh_checkout_and_no_user_inputs(self):
        with TemporaryDirectory(prefix="private job ") as directory:
            cmd = [sys.executable, "-ISB", rehearse.__file__]
            job = subprocess.run(cmd, cwd=directory, capture_output=True, timeout=45)
            self.assertEqual((job.returncode, job.stderr), (0, b""))
            self.assertIn(b"fixed | exit 0 | no_new_split_or_loss | "
                          b"both_traces_checked true | JUnit pass", job.stdout)
            self.assertIn(b"original | exit 1 | review_required | "
                          b"both_traces_checked true | JUnit failure", job.stdout)
            self.assertIn(b"conflict | exit 2 | invalid_input | "
                          b"both_traces_checked absent | JUnit absent", job.stdout)
            self.assertNotIn(b"bin-", job.stdout)
            refused = subprocess.run(cmd + ["private.jsonl"], cwd=directory, capture_output=True, timeout=10)
            self.assertEqual((refused.returncode, refused.stdout), (2, b""))
            self.assertNotIn(b"private.jsonl", refused.stderr)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_rejects_score_pass_without_boolean_trace_confirmation(self):
        run = subprocess.run

        def change_marker(*args, **kwargs):
            job = run(*args, **kwargs)
            result = json.loads(job.stdout)
            self.assertIs(result.pop("both_traces_checked"), True)
            if marker is not None:
                result["both_traces_checked"] = marker
            job.stdout = json.dumps(result).encode()
            return job

        for marker in (None, 1, "true"):
            with self.subTest(marker=marker), patch.object(subprocess, "run", change_marker):
                self.assertFalse(rehearse.rehearse())


if __name__ == "__main__":
    unittest.main()
