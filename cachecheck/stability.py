"""Compare archived text replies, rankings or categorical decisions across repeated passes, offline."""

import argparse
from collections import Counter
from collections.abc import Mapping
from itertools import combinations
import json
from pathlib import Path

if __package__:
    from . import __version__
else:
    from cachecheck import __version__


_PLAN_LIMIT = 8 * 1024**2
_LINE_LIMIT = 256 * 1024
_OBSERVATION_LIMIT = 128 * 1024**2


class InvalidInput(ValueError):
    """A fixed reason code, safe to include in aggregate diagnostics."""


def _require(condition, code):
    if not condition:
        raise InvalidInput(code)


def _token(value):
    return (type(value) is str and 1 <= len(value) <= 128
            and value.isprintable() and value == value.strip())


def _plan(plan, *, allow_text=False):
    _require(type(plan) is dict and plan.keys() == {"passes", "probes"}, "invalid_plan")
    n, probes = plan["passes"], plan["probes"]
    _require(type(n) is int and 2 <= n <= 128, "invalid_pass_count")
    _require(type(probes) is list and 1 <= len(probes) <= 50000, "invalid_probes")
    _require(len(probes) * n <= 1000000 and len(probes) * n * (n - 1) // 2 <= 10000000,
             "plan_too_large")
    domains = {}
    slots = 0
    for probe in probes:
        _require(type(probe) is dict, "invalid_probe")
        text = allow_text and probe.keys() == {"id", "text"} and probe["text"] is True
        _require(text or probe.keys() in ({"id", "candidates"}, {"id", "labels"}), "invalid_probe")
        key = probe["id"]
        _require(_token(key), "invalid_id")
        _require(key not in domains, "duplicate_probe")
        if text:
            domains[key] = ("text", None)
            slots += n
            _require(slots <= 5000000, "plan_too_large")
            continue
        ranking = "candidates" in probe
        choices = probe["candidates" if ranking else "labels"]
        _require(type(choices) is list and 2 <= len(choices) <= 1024 and all(map(_token, choices)),
                 "invalid_choices")
        domain = {item: i for i, item in enumerate(choices)}
        _require(len(domain) == len(choices), "duplicate_choice")
        # Bound the stored vocabulary too. An API caller can reuse the same
        # long label list for many probes without the JSON file size limit.
        slots += n * len(domain) if ranking else max(n, len(domain))
        _require(slots <= 5000000, "plan_too_large")
        domains[key] = ("ranking" if ranking else "label", domain)
    return n, domains


_INVALID = object()


def _outcome(row, kind, domain):
    if row.keys() == {"id", "pass", "invalid"} and row["invalid"] is True:
        return _INVALID
    _require(row.keys() == {"id", "pass", kind}, "invalid_observation")
    value = row[kind]
    if kind == "text":
        _require(type(value) is str, "invalid_text")
        _require(len(value) <= _LINE_LIMIT, "observations_too_large")
        try:
            raw = value.encode("utf-8")
        except UnicodeError:
            raise InvalidInput("invalid_text") from None
        _require(len(raw) <= _LINE_LIMIT, "observations_too_large")
        return raw if value.strip() else _INVALID
    if kind == "label":
        _require(_token(value) and value in domain, "unknown_label")
        return domain[value]
    _require(type(value) is list and len(value) == len(domain) and all(map(_token, value))
             and set(value) == domain.keys(), "invalid_permutation")
    return tuple(domain[item] for item in value)


def _pattern(groups):
    counts = Counter(groups)
    if len(counts) == 1:
        return "stable"
    if len(groups) == 2:
        return "two_pass_change"
    if len(counts) == 2 and 1 in counts.values():
        return "first_only" if counts[groups[0]] == 1 else "later_outlier"
    return "other"


def _rate(changes, total):
    return dict(disagreements=changes, total=total,
                percent=round(100 * changes / total, 6) if total else None)


def analyze(plan, observations, *, locations=False, change_range=False):
    """Compare complete probes. Any missing or explicitly invalid cell blocks a verdict."""
    _require(type(locations) is bool, "invalid_locations")
    _require(type(change_range) is bool, "invalid_change_range")
    _require(not isinstance(observations, (str, bytes, bytearray, Mapping)), "invalid_observations")
    # Text comparison is opt-in here only. Other protocols use closed candidate sets.
    n, domains = _plan(plan, allow_text=True)
    text_bytes = 0
    series = {key: [None] * n for key in domains}
    by_pass = [{"pass": i + 1, "valid": 0, "invalid": 0, "missing": len(domains)}
               for i in range(n)]
    try:
        rows = iter(observations)
    except TypeError:
        raise InvalidInput("invalid_observations") from None
    for row in rows:
        _require(type(row) is dict and _token(row.get("id")), "invalid_observation")
        key, index = row["id"], row.get("pass")
        _require(key in domains, "unknown_probe")
        _require(type(index) is int and 1 <= index <= n, "invalid_pass")
        _require(series[key][index - 1] is None, "duplicate_observation")
        value = _outcome(row, *domains[key])
        if type(value) is bytes:
            # Bound retained text even for a generator passed to the Python API.
            text_bytes += len(value)
            _require(text_bytes <= _OBSERVATION_LIMIT, "observations_too_large")
        series[key][index - 1] = value
        by_pass[index - 1]["invalid" if value is _INVALID else "valid"] += 1
        by_pass[index - 1]["missing"] -= 1

    patterns = dict(stable=0, two_pass_change=0, first_only=0, later_outlier=0, other=0)
    pairs = list(combinations(range(n), 2))
    differences = [0] * len(pairs)
    details = []
    witnessed = 0
    for position, values in enumerate(series.values(), 1):
        if None in values or _INVALID in values:
            if change_range:
                known = (v for v in values if v is not None and v is not _INVALID)
                first = next(known, None)
                witnessed += any(v != first for v in known)
            if locations:
                details.append(dict(position=position, pattern="incomplete",
                                    missing=[i for i, v in enumerate(values, 1) if v is None],
                                    invalid=[i for i, v in enumerate(values, 1) if v is _INVALID]))
            continue
        # Equality groups keep pair comparisons constant-time, even for long rankings.
        codes = {}
        groups = [codes.setdefault(v, len(codes) + 1) for v in values]
        pattern = _pattern(groups)
        patterns[pattern] += 1
        if pattern != "stable":
            for i, (a, b) in enumerate(pairs):
                differences[i] += groups[a] != groups[b]
            if locations:
                details.append(dict(position=position, pattern=pattern, groups=groups))

    complete = sum(patterns.values())
    changed = complete - patterns["stable"]
    expected = len(domains) * n
    missing = sum(p["missing"] for p in by_pass)
    invalid = sum(p["invalid"] for p in by_pass)
    coverage = dict(planned_probes=len(domains), complete_probes=complete, expected=expected,
                    observed=expected - missing, valid=expected - missing - invalid,
                    missing=missing, invalid=invalid, by_pass=by_pass)
    # combinations() emits all pairs starting at pass one first.
    comparisons = dict(
        all=_rate(sum(differences), complete * len(pairs)),
        first_vs_later=_rate(sum(differences[:n - 1]), complete * (n - 1)),
        later_only=_rate(sum(differences[n - 1:]), complete * (len(pairs) - (n - 1))),
        by_pair=[dict(left=a + 1, right=b + 1, **_rate(d, complete))
                 for (a, b), d in zip(pairs, differences)],
    )
    reasons = []
    if missing:
        reasons.append("missing_observations")
    if invalid:
        reasons.append("invalid_observations")
    if reasons:
        status, code = "inconclusive", 2
    elif changed:
        status, code = "changed", 1
    else:
        status, code = "stable", 0
    result = dict(schema_version=1, tool_version=__version__, status=status, exit_code=code,
                  reasons=reasons, passes=n, coverage=coverage, patterns=patterns, changed_probes=changed,
                  comparisons=comparisons, warnings=["cache_cause_unverified", "pairs_share_probes"])
    if change_range:
        # For the hypothetical completions only. Each domain contains at least
        # two choices, so any unresolved probe can either stay fixed or vary.
        planned = len(domains)
        minimum = changed + witnessed
        maximum = changed + (planned - complete)
        result["change_range"] = dict(
            planned_probes=planned, incomplete_with_observed_change=witnessed,
            unresolved_probes=maximum - minimum,
            minimum_changed=minimum, maximum_changed=maximum,
            minimum_percent=round(100 * minimum / planned, 6),
            maximum_percent=round(100 * maximum / planned, 6))
    if locations:
        result["locations"] = details
    return result


def _unique(pairs):
    data = dict(pairs)
    _require(len(data) == len(pairs), "duplicate_field")
    return data


def _integer(text):
    # Related reports also use this reader for token counts. Each schema
    # checks its own range after parsing. Avoid unbounded integer conversion.
    _require(len(text) <= 19 and text.isdigit(), "invalid_number")
    return int(text)


def _decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                          parse_constant=_integer, parse_float=_integer, parse_int=_integer)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise InvalidInput("invalid_json") from None


def _read_plan(path):
    path = Path(path)
    _require(path.is_file(), "cannot_read_file")
    with path.open("rb") as stream:
        raw = stream.read(_PLAN_LIMIT + 1)
    _require(len(raw) <= _PLAN_LIMIT, "plan_too_large")
    return _decode(raw)


def _rows(path):
    path = Path(path)
    _require(path.is_file(), "cannot_read_file")
    total = 0
    with path.open("rb") as stream:
        for raw in iter(lambda: stream.readline(_LINE_LIMIT + 1), b""):
            total += len(raw)
            _require(len(raw) <= _LINE_LIMIT and total <= _OBSERVATION_LIMIT, "observations_too_large")
            yield _decode(raw)


def check(plan_path, observations_path, *, locations=False, change_range=False):
    """Analyze UTF-8 JSON and JSON Lines files. See reference/STABILITY.md for the formats."""
    return analyze(_read_plan(plan_path), _rows(observations_path), locations=locations,
                   change_range=change_range)


def _demo():
    plan = dict(passes=4, probes=[dict(id="search", candidates=["A", "B", "C"]),
                                  dict(id="route", labels=["north", "south"])])
    rows = []
    for i in range(1, 5):
        rows.append({"id": "search", "pass": i, "ranking": list("ACB" if i == 1 else "ABC")})
        rows.append({"id": "route", "pass": i, "label": "south" if i == 3 else "north"})
    report = analyze(plan, rows)
    _require(report["exit_code"] == 1 and report["changed_probes"] == 2
             and report["comparisons"]["all"]["disagreements"] == 6, "demo_failed")
    return dict(schema_version=1, tool_version=__version__, source="synthetic",
                status="demo", exit_code=0, report=report)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InvalidInput("invalid_arguments")


def main(argv=None):
    parser = _Parser(prog="llm-cachecheck stability", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Try a synthetic example offline", allow_abbrev=False)
    run = commands.add_parser("check", help="Analyze captured passes", allow_abbrev=False)
    run.add_argument("plan", help="JSON plan declaring passes, probe IDs and allowed outcomes")
    run.add_argument("observations", help="JSON Lines observations, one per probe and pass")
    run.add_argument("--change-range", action="store_true",
                     help="Bound how many planned probes could change if every gap had a valid outcome")
    run.add_argument("--locations", action="store_true",
                     help="Include one-based plan positions and pass patterns for local debugging")
    try:
        args = parser.parse_args(argv)
        if args.command == "demo":
            print(json.dumps(_demo(), sort_keys=True, allow_nan=False))
            return 0
        result = check(args.plan, args.observations, locations=args.locations,
                       change_range=args.change_range)
    except InvalidInput as exc:
        result = dict(schema_version=1, tool_version=__version__, status="invalid_input",
                      exit_code=2, reasons=[str(exc)])
    except (OSError, ValueError):
        result = dict(schema_version=1, tool_version=__version__, status="invalid_input", exit_code=2,
                      reasons=["cannot_read_file"])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
