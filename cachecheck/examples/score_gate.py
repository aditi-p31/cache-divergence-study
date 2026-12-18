"""Compare two complete, paired evaluation CSVs. All output is aggregate-only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

# As in llamacpp_eval.py, use the checkout's evaluator for this example.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluation as ev


def result(code, status, reasons=(), **extra):
    return dict(schema_version=1, exit_code=code, status=status,
                reasons=list(reasons), **extra)


def compare(baseline, candidate, expected, plan):
    """Require stable, fully exposed repeats on both builds, including controls."""
    if plan is None:
        raise ev.InvalidInput("missing_plan")
    a, b = list(baseline), list(candidate)
    checks = [ev.analyze(rows, expected, min_hit_percent=100, plan_sha256=plan)
              for rows in (a, b)]
    problems = [name + "_" + reason
                for name, report in zip(("baseline", "candidate"), checks)
                for reason in report["reasons"]]
    if problems:
        return result(3, "inconclusive", problems)

    counts = Counter()
    for old, new in zip(a, b):
        # Reuse the library's canonical forms (especially 'length' vs 'max_tokens').
        before, after = [ev.paired_row(row["position"], row["question_sha256"], {
            run: {k: row[run + "_" + k] for k in ev.KEYS} for run in ev.RUNS
        }) for row in (old, new)]
        same_input = ("question_sha256", "A1_prompt_sha256", "A1_prompt_tokens")
        if any(before[k] != after[k] for k in same_input):
            return result(3, "inconclusive", ["input_changed"])
        if len({row[run + "_cached_tokens"]
                for row in (before, after) for run in ("A1", "A2")}) != 1:
            return result(3, "inconclusive", ["warm_coverage_changed"])

        # Under a deterministic scorer the same output for this task cannot
        # acquire a different grade after the upgrade, even in another arm.
        seen = {}
        grades = []
        for row in (before, after):
            grade = []
            for run in ("A1", "B1"):
                key = row[run + "_answer_sha256"], row[run + "_finish"]
                passed = row[run + "_correct"] == "1"
                if seen.setdefault(key, passed) != passed:
                    return result(2, "invalid_input", ["conflicting_score"])
                grade.append(passed)
            grades.append(grade)
        prev, curr = grades
        for i, arm in enumerate(("warm", "cold")):
            counts["baseline_" + arm + "_correct"] += prev[i]
            counts["candidate_" + arm + "_correct"] += curr[i]
            counts[arm + "_losses"] += prev[i] and not curr[i]
            counts[arm + "_gains"] += curr[i] and not prev[i]
        loss = any(x and not y for x, y in zip(prev, curr))
        was_split, split = prev[0] != prev[1], curr[0] != curr[1]
        counts["questions_with_loss"] += loss
        counts["new_splits"] += split and not was_split
        counts["resolved_splits"] += was_split and not split
        counts["reversed_splits"] += was_split and split and prev != curr
        counts["unchanged_splits"] += split and prev == curr
        counts["questions_to_review"] += loss or (split and not was_split)

    details = dict(questions=expected, counts=dict(counts),
                   baseline_length_stops=checks[0]["counts"]["truncated"],
                   candidate_length_stops=checks[1]["counts"]["truncated"],
                   warnings=[label + "_" + msg
                             for label, report in zip(("baseline", "candidate"), checks)
                             for msg in report["warnings"]])
    if all("all_scores_zero" in c["warnings"] for c in checks):
        return result(3, "inconclusive", ["no_correct_responses"], **details)
    if counts["questions_to_review"]:
        return result(1, "review_required", **details)
    return result(0, "no_new_split_or_loss", **details)


def write_junit(path, report):
    # A single CI policy check, not N independent statistical observations.
    code = report["exit_code"]
    suite = ET.Element("testsuite", name="CacheCheck", tests="1",
                       failures=str(int(code == 1)), errors=str(int(code > 1)))
    check = ET.SubElement(suite, "testcase", classname="CacheCheck", name="paired_scores")
    if code:
        ET.SubElement(check, "failure" if code == 1 else "error",
                      message=report["status"])
    ET.SubElement(check, "system-out").text = json.dumps(report, sort_keys=True)
    with open(path, "xb") as stream:
        ET.ElementTree(suite).write(stream, encoding="utf-8", xml_declaration=True)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ev.InvalidInput("invalid_arguments")


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--junit", help="new XML file for one aggregate CI check")
    args = None
    try:
        args = p.parse_args(argv)
        if args.baseline.samefile(args.candidate):
            raise ev.InvalidInput("same_file")
        report = compare(ev.read_csv(args.baseline), ev.read_csv(args.candidate),
                         args.expected, args.plan_sha256)
    except ev.InvalidInput as exc:
        report = result(2, "invalid_input", [str(exc)])
    except (OSError, csv.Error, ValueError, OverflowError):
        report = result(2, "invalid_input", ["cannot_read_csv"])
    if args and args.junit is not None:
        try:
            write_junit(args.junit, report)
        except (OSError, ValueError):
            report = result(2, "output_error", ["cannot_create_junit"])
    print(json.dumps(report, sort_keys=True))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
