"""Run llm-cachecheck-hosted from a test and read its JSON report.

example_pytest.py and example_unittest.py use this. The options come from the
variable CACHECHECK_ARGS. Without it the calls in tests/cachecheck-calls are checked,
which needs no key and sends nothing. For a live check:

  CACHECHECK_ARGS="--provider anthropic --model MODEL --n 5 --repeats 3 --max-calls 80 --yes"
"""

import json
import os
import shlex
import subprocess
import tempfile

SAVED = "--provider anthropic --from-responses tests/cachecheck-calls"


def check():
    """Returns (exit code, report).

    An exit code without a report that says the same proves nothing: --dry-run exits 0, and a
    command that breaks can exit 1. Then this gives (2, None)."""
    options = shlex.split(os.environ.get("CACHECHECK_ARGS", SAVED))
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, "report.json")
        done = subprocess.run(["llm-cachecheck-hosted"] + options + ["--no-text", "--out", out],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            with open(out, encoding="utf-8") as fh:
                report = json.load(fh)
        except (OSError, ValueError):
            return 2, None
        return (done.returncode, report) if report["exit_code"] == done.returncode else (2, None)


def differing(report):
    """Names of the probes that count as different."""
    return [str(entry["probe_id"]) for entry in (report or {"probes": []})["probes"]
            if entry["valid"] and entry["paths_differ"]
            and (not report["confirm"] or entry["second_test"]["status"] == "confirmed")]
