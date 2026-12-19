"""Compare two complete, paired evaluation CSVs. All output is aggregate-only."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

if __package__ == "llm_cachecheck":
    from . import evaluation as ev
else:
    # A direct invocation from examples/ uses the adjacent checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        import evaluation as ev
    finally:
        sys.path.pop(0)


def result(code, status, reasons=(), **extra):
    return dict(schema_version=1, exit_code=code, status=status,
                reasons=list(reasons), **extra)


def compare(baseline, candidate, expected, plan, min_correct=None):
    """Require stable, fully exposed repeats on both builds, including controls."""
    if plan is None:
        raise ev.InvalidInput("missing_plan")
    if min_correct is not None and (type(min_correct) is not int or type(expected) is not int
                                    or not 1 <= min_correct <= expected):
        raise ev.InvalidInput("invalid_min_correct")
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
    if min_correct is not None:
        details["min_correct"] = min_correct
    # A baseline with no successes cannot reveal lost correct answers.
    if "all_scores_zero" in checks[0]["warnings"]:
        reason = ("no_correct_responses" if "all_scores_zero" in checks[1]["warnings"]
                  else "baseline_no_correct_responses")
        return result(3, "inconclusive", [reason], **details)

    # An absolute floor is a build policy. Keep it separate from the number
    # of individual questions with a loss or newly split grade.
    reasons = []
    if min_correct is not None:
        for arm in ("warm", "cold"):
            if counts["candidate_" + arm + "_correct"] < min_correct:
                reasons.append("candidate_" + arm + "_below_min_correct")
    if counts["questions_to_review"] or reasons:
        return result(1, "review_required", reasons, **details)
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
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        ET.ElementTree(suite).write(stream, encoding="utf-8", xml_declaration=True)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ev.InvalidInput("invalid_arguments")


class PolicyValue(argparse.Action):
    """Composed CI arguments must agree on the release policy."""

    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None)
        if previous is not None and previous != values:
            raise ev.InvalidInput("conflicting_" + self.dest)
        setattr(namespace, self.dest, values)


def _input_rows(path, expected_digest, label):
    if expected_digest is None:
        yield from ev.read_csv(path)
        return
    # Parse the same bytes that we hashed, even if a later CI step changes
    # the file. Do not re-open the path or save an extra copy on disk.
    if not path.is_file():
        raise ev.InvalidInput("expected_regular_file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ev.InvalidInput(label + "_file_changed")
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        yield from ev.read_csv_stream(stream)


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--expected", type=int, required=True, action=PolicyValue)
    p.add_argument("--plan-sha256", required=True, action=PolicyValue)
    for name in ("baseline", "candidate"):
        p.add_argument("--" + name + "-sha256", action=PolicyValue, metavar="HASH",
                       help="trusted exact " + name + " CSV digest (supply both file digests together)")
    p.add_argument("--min-correct", type=int, metavar="N", action=PolicyValue,
                   help="require at least N correct candidate answers on each path "
                        "(warm and cold separately, 1 to --expected)")
    p.add_argument("--junit", help="new XML file for one aggregate CI check")
    args = None
    try:
        args = p.parse_args(argv)
        if (args.baseline_sha256 is None) != (args.candidate_sha256 is None):
            raise ev.InvalidInput("missing_export_digest")
        if args.baseline.samefile(args.candidate):
            raise ev.InvalidInput("same_file")
        report = compare(_input_rows(args.baseline, args.baseline_sha256, "baseline"),
                         _input_rows(args.candidate, args.candidate_sha256, "candidate"),
                         args.expected, args.plan_sha256, min_correct=args.min_correct)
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
