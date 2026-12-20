"""Exercise the two-build collector offline. Uses only the invented warehouse trial."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "example"
FIXED_SHA256 = "26a57b38280b0f279c6eced6a886ba7ef4ce159fa5cbca0b741c1cd74f8b223e"


def records(build, conflict=False):
    """Invented runner and serving records. Never synthesize evidence in a real job."""
    for case in range(1, 11):
        key = f"bin-{case:02d}"
        for i, (arm, hit) in enumerate((("A1", True), ("B1", False), ("B2", False), ("A2", True))):
            number = 4 * (case - 1) + i
            if conflict and case == 10 and arm == "B2":
                hit = True  # The service reports a hit on a scheduled cold attempt.
            yield SimpleNamespace(
                trial="warehouse", dispatch_number=number, case_id=key, scheduled_arm=arm,
                response_id=f"{build}-{key}-{arm}", backend=build, rendered_revision="catalog-v1",
                observed_hit=hit, completed=True, new_execution=True, clock_id=build,
                started_ns=10 * number, finished_ns=10 * number + 9)


def collect(scenario):
    """Run one synthetic collector in its own process and fresh private directory."""
    from demo import demo_package
    sys.path.insert(0, str(demo_package(Path.cwd())))
    from check import compare_traced

    settings = EXAMPLE / "settings.json"
    candidate = EXAMPLE / "candidate.jsonl"
    if scenario in ("fixed", "conflict"):
        # Both trials use the same two corrected answers and a precomputed fixture digest.
        rows = [json.loads(line) for line in candidate.read_bytes().splitlines()]
        for row in rows:
            if row["id"] == "bin-03" and row["run"] in ("A1", "A2"):
                row["response"]["choices"][0]["message"]["content"] = "C1"
        candidate = Path("fixed.jsonl")
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        candidate.write_bytes(payload.encode("utf8"))
        cfg = json.loads(settings.read_bytes())
        cfg["candidate_sha256"] = FIXED_SHA256
        settings = Path("fixed.json")
        settings.write_text(json.dumps(cfg), encoding="utf8")

    return compare_traced(
        settings, EXAMPLE / "plan.jsonl", EXAMPLE / "baseline.jsonl", candidate, "trial.xml",
        trial="warehouse", template="catalog-v1", queued=True, graded=False,
        baseline_build="release-14", candidate_build="release-15",
        baseline_records=records("release-14"),
        candidate_records=records("release-15", conflict=scenario == "conflict"))


def rehearse():
    # Isolated mode excludes the current directory and installed packages.
    script = """import sys
sys.path.insert(0, sys.argv[1])
from rehearse import collect
sys.exit(collect(sys.argv[2]))
"""
    for scenario, code, status in (("fixed", 0, "no_new_split_or_loss"),
                                    ("original", 1, "review_required"),
                                    ("conflict", 2, "invalid_input")):
        with TemporaryDirectory() as folder:
            job = subprocess.run([sys.executable, "-ISB", "-c", script, HERE, scenario],
                                 cwd=folder, capture_output=True, timeout=30)
            result = json.loads(job.stdout)
            if (job.stderr or job.returncode != code or type(result["exit_code"]) is not int
                    or result["exit_code"] != code or result["status"] != status):
                return False
            report = Path(folder) / "trial.xml"
            if code == 2:
                if ("both_traces_checked" in result or report.exists()
                        or result["reasons"] != ["comparison_or_trace_check_incomplete"]):
                    return False
            else:
                if result.get("both_traces_checked") is not True:
                    return False
                suite = ElementTree.parse(report).getroot()
                if suite.get("failures") != str(code) or suite.get("errors") != "0":
                    return False
            print(f"{scenario} | exit {code} | {status} | both_traces_checked "
                  f"{'absent' if code == 2 else 'true'} | JUnit {('pass', 'failure', 'absent')[code]}")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 1:
        print("This rehearsal accepts no inputs. See COLLECT.md for a real job.", file=sys.stderr)
        sys.exit(2)
    os.umask(0o077)
    print("Synthetic collector rehearsal. No deployment is being checked.")
    try:
        ok = rehearse()
    except (OSError, ValueError, TypeError, KeyError, ElementTree.ParseError, subprocess.TimeoutExpired):
        ok = False
    if not ok:
        print("Rehearsal failed. Check the original example files and Python version.", file=sys.stderr)
        sys.exit(2)
    print("Rehearsal passed. Never use this self-test to approve a release.")
