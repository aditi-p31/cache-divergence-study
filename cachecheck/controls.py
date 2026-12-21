"""Plan and check matched, counterbalanced cache-on/off trials offline."""

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import re

if __package__:
    from . import __version__, stability as st
else:
    from cachecheck import __version__
    import stability as st


GROUPS = ("affected", "control")
ARMS = ("on", "off")
CONDITIONS = ("prime", *ARMS)
ROW_KEYS = {"id", "block", "condition", "settings_sha256", "request_sha256",
            "response_id_sha256", "prompt_tokens", "cached_tokens"}


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def _prepare(plan):
    st._require(type(plan) is dict
                and plan.keys() == {"schema_version", "settings_sha256", "blocks", "pairs"}
                and type(plan["schema_version"]) is int and plan["schema_version"] == 1
                and _digest(plan["settings_sha256"]), "invalid_plan")
    blocks, pairs = plan["blocks"], plan["pairs"]
    st._require(type(blocks) is int and 2 <= blocks <= 128 and blocks % 2 == 0,
                "invalid_block_count")
    return _pairs(pairs, blocks)


def _pairs(pairs, passes):
    """Validate the shared matched-probe format for primed and serial collection."""
    st._require(type(passes) is int and 2 <= passes <= 128, "invalid_pass_count")
    st._require(type(pairs) is list and pairs and len(pairs) * passes * 6 <= 120000,
                "invalid_pair_count")
    probes, requests = [], set()
    for pair in pairs:
        st._require(type(pair) is dict and pair.keys() == set(GROUPS), "invalid_pair")
        for group in GROUPS:
            probe = pair[group]
            st._require(type(probe) is dict and _digest(probe.get("request_sha256")),
                        "invalid_request_digest")
            reduced = probe.copy()
            digest = reduced.pop("request_sha256")
            st._require(digest not in requests, "duplicate_request")
            requests.add(digest)
            probes.append(reduced)
    _, domains = st._plan(dict(passes=passes, probes=probes))
    for pair in pairs:
        (kind_a, a), (kind_c, c) = (domains[pair[g]["id"]] for g in GROUPS)
        st._require(kind_a == kind_c and len(a) == len(c), "unmatched_choices")
    return probes, domains


def _on_first(block, pair_index, group_index):
    # Reverse within each two-block cycle. Reverse the cycle every other time
    # so neither condition is always tested on the first probe in its pair.
    b = block - 1
    return (b + b // 2 + pair_index + group_index) % 2 == 0


def _schedule(plan):
    for block in range(1, plan["blocks"] + 1):
        for p, pair in enumerate(plan["pairs"]):
            for g in ((0, 1) if block % 2 else (1, 0)):
                key = pair[GROUPS[g]]["id"]
                order = ("prime", "on", "off") if _on_first(block, p, g) else ("off", "prime", "on")
                for condition in order:
                    yield block, key, condition


def schedule(plan):
    """Validate a plan and return (one-based block, private probe ID, condition) triples."""
    _prepare(plan)
    return _schedule(plan)


def _read_trial(plan, domains, observations):
    requests = {pair[g]["id"]: pair[g]["request_sha256"] for pair in plan["pairs"] for g in GROUPS}
    expected = iter(_schedule(plan))
    ids, sizes, values, reasons = set(), {}, {}, set()
    verified = Counter()
    partial_hits = 0
    st._require(not isinstance(observations, (str, bytes, bytearray, Mapping)), "invalid_observations")
    try:
        stream = iter(observations)
    except TypeError:
        raise st.InvalidInput("invalid_observations") from None
    for row in stream:
        st._require(type(row) is dict and row.keys() >= ROW_KEYS, "invalid_observation")
        key, block, condition = row["id"], row["block"], row["condition"]
        st._require(type(key) is str and key in domains and type(block) is int
                    and 1 <= block <= plan["blocks"] and condition in CONDITIONS,
                    "invalid_trial_position")
        # A missing row can never yield a verdict. A repeated or reordered row
        # cannot match any remaining position, even if other data is missing.
        for position in expected:
            if position == (block, key, condition):
                break
            reasons.add("missing_observations")
        else:
            raise st.InvalidInput("duplicate_or_out_of_order")
        st._require(row["settings_sha256"] == plan["settings_sha256"], "settings_changed")
        st._require(row["request_sha256"] == requests[key], "request_changed")
        response = row["response_id_sha256"]
        st._require(_digest(response), "invalid_response_id")
        st._require(response not in ids, "duplicate_response_id")
        ids.add(response)
        prompt, cached = row["prompt_tokens"], row["cached_tokens"]
        st._require(type(prompt) is int and 1 <= prompt <= 2**31 - 1, "invalid_prompt_tokens")
        st._require(cached is None or type(cached) is int and 0 <= cached <= prompt,
                    "invalid_cached_tokens")
        if sizes.setdefault(key, prompt) != prompt:
            reasons.add("prompt_length_changed")
        if cached is None:
            reasons.add("missing_cache_count")
        elif (cached > 0) != (condition == "on"):
            reasons.add({"on": "no_on_hit", "prime": "prime_contaminated",
                         "off": "off_contaminated"}[condition])
        else:
            verified[condition] += 1
            partial_hits += int(condition == "on" and cached < prompt)
        if condition == "prime":
            st._require(row.keys() == ROW_KEYS, "unexpected_prime_outcome")
        else:
            st._require(len(row) == len(ROW_KEYS) + 1, "invalid_observation")
            outcome = {k: row[k] for k in row.keys() - ROW_KEYS}
            value = st._outcome({"id": key, "pass": block, **outcome}, *domains[key])
            if value is st._INVALID:
                reasons.add("invalid_outcome")
            if "ranking" in outcome:
                outcome["ranking"] = outcome["ranking"].copy()
            values[position] = outcome
    if next(expected, None) is not None:
        reasons.add("missing_observations")
    coverage = dict(expected=len(domains) * plan["blocks"] * 3, observed=len(ids),
                    verified_cache_counts={c: verified[c] for c in CONDITIONS},
                    partial_on_hits=partial_hits)
    return coverage, values, reasons


def _within(probes, blocks, values):
    within = {}
    for arm in ARMS:
        rows = ({"id": p["id"], "pass": b, **values[b, p["id"], arm]}
                for p in probes for b in range(1, blocks + 1))
        report = st.analyze(dict(passes=blocks, probes=probes), rows)
        within[arm] = dict(changed_probes=report["changed_probes"], patterns=report["patterns"],
                           **{k: report["comparisons"][k] for k in ("all", "first_vs_later", "later_only")})
    return within


def _summarize(probes, blocks, group_index, values):
    within = _within(probes, blocks, values)
    changed, split = 0, set()
    first = Counter()
    for i, probe in enumerate(probes):
        key = probe["id"]
        same = True
        for b in range(1, blocks + 1):
            if values[b, key, "on"] != values[b, key, "off"]:
                same = False
                first["on" if _on_first(b, i, group_index) else "off"] += 1
        if not same:
            changed += 1
            if all(values[b, key, arm] == values[1, key, arm]
                   for arm in ARMS for b in range(2, blocks + 1)):
                split.add(i)
    total = len(probes) * blocks
    across = dict(changed_probes=changed, repeatable_splits=len(split),
                  all=st._rate(sum(first.values()), total),
                  on_first=st._rate(first["on"], total // 2),
                  off_first=st._rate(first["off"], total // 2))
    return dict(probes=len(probes), within=within, across=across), split


def _report(status, code, **fields):
    return dict(schema_version=1, tool_version=__version__, status=status, exit_code=code, **fields)


def analyze(plan, observations):
    """Return aggregate summaries only if the entire scheduled trial is verified."""
    probes, domains = _prepare(plan)
    coverage, values, reasons = _read_trial(plan, domains, observations)
    base = dict(blocks=plan["blocks"], matched_pairs=len(plan["pairs"]), coverage=coverage,
                reasons=sorted(reasons), warnings=["cache_cause_unverified", "pairs_share_probes",
                                                  "reported_telemetry_only"])
    if reasons:
        return _report("inconclusive", 2, **base)
    groups, splits = {}, {}
    changed = False
    for g, group in enumerate(GROUPS):
        summary, splits[group] = _summarize(probes[g::2], plan["blocks"], g, values)
        groups[group] = summary
        if summary["across"]["changed_probes"] or any(
                arm["changed_probes"] for arm in summary["within"].values()):
            changed = True
    a, c = splits["affected"], splits["control"]
    paired = dict(affected_only=len(a - c), control_only=len(c - a),
                  both=len(a & c), neither=len(plan["pairs"]) - len(a | c))
    return _report("changed" if changed else "stable", int(changed), groups=groups,
                   matched_repeatable_splits=paired, **base)


def check(plan_path, observations_path):
    """Check UTF-8 JSON and ordered JSON Lines. No model or network access."""
    return analyze(st._read_plan(plan_path), st._rows(observations_path))


def _example():
    def digest(text):
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    pair = {g: dict(id=key, request_sha256=digest(key), candidates=["A", "B", "C"])
            for g, key in zip(GROUPS, ("alpha", "beta"))}
    plan = dict(schema_version=1, blocks=2, settings_sha256=digest("synthetic"), pairs=[pair])
    rows = []
    for i, (block, key, condition) in enumerate(schedule(plan)):
        row = dict(id=key, block=block, condition=condition, settings_sha256=plan["settings_sha256"],
                   request_sha256=digest(key), response_id_sha256=digest("reply-" + str(i)),
                   prompt_tokens=40, cached_tokens=36 if condition == "on" else 0)
        if condition != "prime":
            row["ranking"] = list("BAC" if key == "alpha" and condition == "on" else "ABC")
        rows.append(row)
    return plan, rows


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise st.InvalidInput("invalid_arguments")


def main(argv=None):
    parser = _Parser(prog="llm-cachecheck-controls", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run an offline synthetic self-test", allow_abbrev=False)
    order = commands.add_parser("schedule", help="Print the planned numeric order", allow_abbrev=False)
    order.add_argument("plan")
    run = commands.add_parser("check", help="Verify a completed trial", allow_abbrev=False)
    run.add_argument("plan")
    run.add_argument("observations")
    try:
        args = parser.parse_args(argv)
        if args.command == "demo":
            trial = analyze(*_example())
            st._require(trial.get("matched_repeatable_splits", {}).get("affected_only") == 1,
                        "demo_failed")
            result = _report("demo", 0, source="synthetic", report=trial)
        elif args.command == "schedule":
            plan = st._read_plan(args.plan)
            triples = schedule(plan)
            positions = {pair[g]["id"]: 2 * i + j + 1
                         for i, pair in enumerate(plan["pairs"]) for j, g in enumerate(GROUPS)}
            result = _report("scheduled", 0, schedule=[
                dict(block=b, position=positions[key], condition=c) for b, key, c in triples])
        else:
            result = check(args.plan, args.observations)
    except st.InvalidInput as exc:
        result = _report("invalid_input", 2, reasons=[str(exc)])
    except (OSError, ValueError):
        result = _report("invalid_input", 2, reasons=["cannot_read_file"])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
