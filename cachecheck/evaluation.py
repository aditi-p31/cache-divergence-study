"""Check repeated scored evaluations offline. Only aggregate JSON is printed."""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

RUNS = ("A1", "B1", "B2", "A2")
KEYS = ("prompt_sha256", "prompt_tokens", "cached_tokens",
        "answer_sha256", "finish", "correct")
FIELDS = ["position", "question_sha256"] + [
    f"{run}_{key}" for run in RUNS for key in KEYS
]


class InvalidInput(ValueError):
    """Fixed error codes only. Input values must stay private."""


def _require(condition, code):
    if not condition:
        raise InvalidInput(code)


def _hash(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
             "invalid_sha256")
    return value


def _number(value, minimum=0):
    if type(value) is int:
        value = str(value)
    _require(isinstance(value, str) and re.fullmatch("0|[1-9][0-9]{0,18}", value)
             and int(value) >= minimum, "invalid_integer")
    return value


def observation(prompt_sha256, prompt_tokens, cached_tokens, answer_sha256, finish, correct):
    """Normalize one request. None or an empty token field means unmeasured."""
    n = "" if prompt_tokens in (None, "") else _number(prompt_tokens, 1)
    c = "" if cached_tokens in (None, "") else _number(cached_tokens)
    _require(not (n and c) or int(c) <= int(n), "cached_exceeds_prompt")
    _require(finish in ("stop", "length", "max_tokens"), "invalid_finish")
    if type(correct) is bool:
        correct = int(correct)
    score = _number(correct)
    _require(score in ("0", "1"), "invalid_score")
    return dict(prompt_sha256=_hash(prompt_sha256), prompt_tokens=n, cached_tokens=c,
                answer_sha256=_hash(answer_sha256),
                finish="max_tokens" if finish == "length" else finish, correct=score)


def paired_row(position, question_sha256, runs):
    """Flatten four run-name -> observation mappings into one wide CSV row."""
    _require(set(runs) == set(RUNS), "invalid_runs")
    result = dict(position=_number(position, 1), question_sha256=_hash(question_sha256))
    for run in RUNS:
        _require(set(runs[run]) == set(KEYS), "invalid_observation")
        for key, value in observation(**runs[run]).items():
            result[f"{run}_{key}"] = value
    return result


def _normalize(row):
    _require(set(row) == set(FIELDS), "invalid_fields")
    runs = {run: {key: row[f"{run}_{key}"] for key in KEYS} for run in RUNS}
    return paired_row(row["position"], row["question_sha256"], runs)


def write_csv(path, rows):
    """Validate the row format, then create a new private evidence file."""
    normalized = [_normalize(row) for row in rows]
    _require(normalized, "empty_input")
    with open(path, "x", encoding="utf-8", newline="",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(normalized)


def read_csv(path):
    """Yield rows from the original paired.csv format, rejecting ragged records."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from read_csv_stream(stream)


def read_csv_stream(stream):
    """Read a paired CSV from an already opened or verified text stream."""
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    _require(sorted(header) == sorted(FIELDS), "invalid_header")
    for values in reader:
        _require(len(values) == len(FIELDS), "invalid_width")
        yield dict(zip(header, values))


def analyze(rows, expected, min_hit_percent=90, plan_sha256=None):
    """Aggregate an ABBA evaluation. See reference/EVALUATION.md for the decision rule."""
    _require(type(expected) is int and expected > 0, "invalid_expected")
    _require(type(min_hit_percent) is int and 1 <= min_hit_percent <= 100,
             "invalid_cutoff")
    if plan_sha256 is not None:
        _hash(plan_sha256)
    plan = hashlib.sha256()
    questions, prompts = set(), set()
    totals = {run: dict(correct=0, hits=0, missing_telemetry=0, truncated=0)
              for run in RUNS}
    counts = dict(
        text_changed_A1_B1=0, text_changed_A2_B2=0,
        score_changed_A1_B1=0, score_changed_A2_B2=0,
        prompt_mismatch=0, token_mismatch=0, missing_telemetry=0, cold_reuse=0,
        no_repeated_A_hit=0, repeat_disagreement=0, repeated_exposure=0,
        stable_exposed=0, unresolved_score_change=0, truncated=0,
        replicated_A_only_correct=0, replicated_B_only_correct=0,
        replicated_with_truncation=0,
    )
    for position, raw in enumerate(rows, 1):
        row = _normalize(raw)
        _require(row["position"] == str(position), "invalid_position")
        question = row["question_sha256"]
        _require(question not in questions, "duplicate_question")
        questions.add(question)
        if position > 1:
            plan.update(b"\n")
        plan.update(question.encode("ascii"))

        inputs, sizes, scores, cached, results = set(), set(), {}, {}, {}
        missing = truncated = False
        for run in RUNS:
            p, n, c, h, f, s = (row[f"{run}_{key}"] for key in KEYS)
            inputs.add(p)
            if n:
                sizes.add(n)
            cached[run] = int(c) if c else None
            _require(scores.setdefault((h, f), s) == s, "conflicting_score")
            results[run] = (h, f, s)
            totals[run]["correct"] += int(s)
            totals[run]["hits"] += bool(c and int(c))
            totals[run]["missing_telemetry"] += not (n and c)
            totals[run]["truncated"] += f == "max_tokens"
            missing |= not (n and c)
            truncated |= f == "max_tokens"
        _require(prompts.isdisjoint(inputs), "duplicate_prompt")
        prompts.update(inputs)

        for pair in "12":
            a, b = results["A" + pair], results["B" + pair]
            counts[f"text_changed_A{pair}_B{pair}"] += a[0] != b[0]
            counts[f"score_changed_A{pair}_B{pair}"] += a[2] != b[2]
        warm = all(cached[run] for run in ("A1", "A2"))
        leakage = any(cached[run] for run in ("B1", "B2"))
        exposed = not missing and len(inputs) == len(sizes) == 1 and warm and not leakage
        stable = results["A1"] == results["A2"] and results["B1"] == results["B2"]
        counts["prompt_mismatch"] += len(inputs) != 1
        counts["token_mismatch"] += len(sizes) > 1
        counts["missing_telemetry"] += missing
        counts["cold_reuse"] += leakage
        counts["no_repeated_A_hit"] += not warm
        counts["repeat_disagreement"] += not stable
        counts["repeated_exposure"] += exposed
        counts["stable_exposed"] += exposed and stable
        counts["truncated"] += truncated
        if len(set(scores.values())) > 1:
            if stable and exposed:
                winner = "A" if results["A1"][2] == "1" else "B"
                counts[f"replicated_{winner}_only_correct"] += 1
                counts["replicated_with_truncation"] += truncated
            else:
                counts["unresolved_score_change"] += 1

    observed = len(questions)
    required = (expected * min_hit_percent + 99) // 100
    reasons = []
    if observed != expected:
        reasons.append("coverage_mismatch")
    if plan_sha256 is not None and plan.hexdigest() != plan_sha256:
        reasons.append("plan_mismatch")
    for key in ("prompt_mismatch", "token_mismatch", "missing_telemetry", "cold_reuse"):
        if counts[key]:
            reasons.append(key)
    if counts["stable_exposed"] < required:
        reasons.append("insufficient_stable_exposure")
    changed = counts["replicated_A_only_correct"] + counts["replicated_B_only_correct"]
    if not changed and counts["unresolved_score_change"]:
        reasons.append("unresolved_score_change")
    if reasons:
        status, code = "inconclusive", 3
    elif changed:
        status, code = "repeatable_score_change", 1
    else:
        status, code = "no_repeatable_score_change", 0

    def percent(n):
        return round(100 * n / observed, 6) if observed else None

    for summary in totals.values():
        summary["accuracy_percent"] = percent(summary["correct"])
    warnings = []
    if observed == expected:
        if all(summary["correct"] == 0 for summary in totals.values()):
            warnings.append("all_scores_zero")
        elif all(summary["correct"] == observed for summary in totals.values()):
            warnings.append("all_scores_one")
    return dict(schema_version=1, status=status, exit_code=code, reasons=reasons,
                warnings=warnings, expected=expected,
                observed=observed, plan_supplied=plan_sha256 is not None,
                min_hit_percent=min_hit_percent, required_stable_exposed=required,
                per_run=totals, counts=counts,
                delta_A_minus_B_percentage_points=[
                    percent(totals["A" + pair]["correct"] - totals["B" + pair]["correct"])
                    for pair in "12"
                ])


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InvalidInput("invalid_arguments")


class _PolicyValue(argparse.Action):
    """Reject conflicting CI inputs without including their values in diagnostics."""
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None)
        if previous is not None and previous != values:
            raise InvalidInput("conflicting_" + self.dest)
        setattr(namespace, self.dest, values)


def main(argv=None):
    parser = _Parser(prog="llm-cachecheck eval", description=__doc__, allow_abbrev=False)
    parser.add_argument("file", help="paired CSV, its fields are in reference/EVALUATION.md")
    parser.add_argument("--expected", type=int, required=True, action=_PolicyValue,
                        help="planned question count")
    parser.add_argument("--min-hit-percent", type=int, action=_PolicyValue,
                        help="minimum stable exposed percentage, 1–100 (default 90)")
    parser.add_argument("--plan-sha256", action=_PolicyValue,
                        help="digest of ordered question digests joined by LF")
    try:
        args = parser.parse_args(argv)
        # Apply the default after checking all explicit values, including 90.
        cutoff = 90 if args.min_hit_percent is None else args.min_hit_percent
        result = analyze(read_csv(args.file), args.expected, cutoff, args.plan_sha256)
    except InvalidInput as exc:
        result = dict(schema_version=1, status="invalid_input", exit_code=2,
                      reasons=[str(exc)], warnings=[])
    except (OSError, csv.Error, UnicodeError, ValueError):
        result = dict(schema_version=1, status="invalid_input", exit_code=2,
                      reasons=["cannot_read_csv"], warnings=[])
    print(json.dumps(result, sort_keys=True))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
