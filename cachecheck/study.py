"""Compare ranking quality, cache exposure and replication in saved serial trials."""

from collections.abc import Mapping
import json
from pathlib import Path
import sys

if __package__:
    from . import serial_trial as trial, controls, stability as st
else:
    import serial_trial as trial
    import controls
    import stability as st


def _outcome(row):
    return tuple(row["ranking"]) if "ranking" in row else row["label"]


def _preferences(domains, answers, top_k, minimum, expected_digest=None):
    if top_k is not None:
        sizes = [len(choices) for kind, choices in domains.values() if kind == "ranking"]
        st._require(type(top_k) is int and sizes and 1 <= top_k <= min(sizes), "invalid_top_k")
    st._require(minimum is None or type(minimum) is int and 1 <= minimum <= 100,
                "invalid_reuse_threshold")
    if answers is None:
        st._require(expected_digest is None, "frozen_answers_required")
        return None
    actual = trial._answer_map_digest(answers, domains)
    st._require(expected_digest is None or actual == expected_digest, "frozen_answers_changed")
    return {k: _outcome({kind: answers[k]}) for k, (kind, _) in domains.items()}


def _metric(values, probes, project, answers):
    """Pair conditions by probe and pass. Keep within-arm changes separate."""
    total = different = changed = on_changes = off_changes = 0
    both = gains = losses = 0
    for k in probes:
        on, off = (values[k][arm] for arm in controls.ARMS)
        expected = project(answers[k]) if answers is not None else None
        first_on, first_off = project(on[0]), project(off[0])
        split = vary_on = vary_off = False
        for a, b in zip(on, off):
            x, y = project(a), project(b)
            total += 1
            different += x != y
            split |= x != y
            vary_on |= x != first_on
            vary_off |= y != first_off
            if answers is not None:
                both += x == y == expected
                gains += x == expected and y != expected
                losses += y == expected and x != expected
        changed += split
        on_changes += vary_on
        off_changes += vary_off
    result = dict(st._rate(different, total), probes=len(probes), changed_probes=changed,
                  within_on_changed_probes=on_changes, within_off_changed_probes=off_changes)
    if answers is not None:
        result["quality"] = dict(on_correct=both + gains, off_correct=both + losses,
                                 both_correct=both, neither_correct=total - both - gains - losses,
                                 on_gains=gains, on_losses=losses)
    return result


def _metrics(values, domains, answers, top_k):
    metrics = {}
    for kind in ("ranking", "label"):
        probes = [k for k, (name, _) in domains.items() if name == kind]
        if not probes:
            continue
        metrics[kind] = _metric(values, probes, lambda x: x, answers)
        if kind == "ranking":
            metrics["winner"] = _metric(values, probes, lambda x: x[0], answers)
            if top_k is not None:
                metrics["top_k"] = _metric(values, probes, lambda x: frozenset(x[:top_k]), answers)
    return metrics


def _session(inputs, response_ids, session_ids, minimum, *, track_counts=False):
    """Consume each JSONL once, retaining outcomes only after serial validation."""
    plan, on, off = inputs
    values = {k: {"on": [], "off": []} for k in plan["order"]}
    depth = {arm: [dict(pass_number=i, requests=0, hits=0, prompt_tokens=0, cached_tokens=0,
                       min_percent=100.0, below_minimum=0) for i in range(1, plan["passes"] + 1)]
             for arm in controls.ARMS}
    sessions = set()
    evidence = dict(first_zero=set(), prompt_lengths={}, fingerprint=None)
    if track_counts:
        # Disabled requests must already report zero to pass serial validation.
        evidence["on_counts"] = {k: [] for k in plan["order"]}

    def retain(rows):
        st._require(not isinstance(rows, (str, bytes, bytearray, Mapping)), "invalid_observations")
        try:
            iterator = iter(rows)
        except TypeError:
            raise st.InvalidInput("invalid_observations") from None
        for row in iterator:
            yield row  # serial_trial.analyze checks shape, order, settings and domain first.
            rid = row["response_id_sha256"]
            st._require(rid not in response_ids, "response_id_reused_across_sites")
            response_ids.add(rid)
            if "session_id" in row:
                sessions.add(row["session_id"])
            n, arm, k = row["pass"], row["condition"], row["id"]
            cached, prompt = row["cached_tokens"], row["prompt_tokens"]
            if cached is None or "invalid" in row:
                continue  # The serial verdict withholds the whole session.
            values[k][arm].append(_outcome(row))
            if track_counts and arm == "on":
                evidence["on_counts"][k].append(cached)
            if arm == "on" and n == 1:
                # The serial validator requires a constant length per probe
                # and a single fingerprint across both complete sessions.
                evidence["prompt_lengths"][k] = prompt
                evidence["fingerprint"] = row["fingerprint_sha256"]
                if cached == 0:
                    evidence["first_zero"].add(k)
            info = depth[arm][n - 1]
            info["requests"] += 1
            info["hits"] += cached > 0
            info["prompt_tokens"] += prompt
            info["cached_tokens"] += cached
            info["min_percent"] = min(info["min_percent"], 100 * cached / prompt)
            if minimum is not None and arm == "on" and n > 1:
                info["below_minimum"] += 100 * cached < minimum * prompt

    report = trial.analyze(plan, retain(on), retain(off))
    if report["exit_code"] == 2:
        return report, None, None
    st._require(sessions.isdisjoint(session_ids), "session_reused_across_sites")
    session_ids.update(sessions)
    for arm in depth.values():
        for info in arm:
            info["min_percent"] = round(info["min_percent"], 6)
            info["token_percent"] = round(100 * info["cached_tokens"] / info["prompt_tokens"], 6)
    if any(info["below_minimum"] for info in depth["on"]):
        return controls._report("inconclusive", 2, reasons=["insufficient_reuse"],
                                reuse_by_pass=depth, min_reuse_percent=minimum), None, None
    return dict(serial_status=report["status"], coverage=report["coverage"],
                plan_bound=plan["schema_version"] == 2,
                warnings=report["warnings"], reuse_by_pass=depth,
                matched_on_first_only_off_stable=report["matched_on_first_only_off_stable"]), values, evidence


def _input_coverage(left, right, required):
    """Compare validated evidence by probe. Only aggregate mismatches leave this function."""
    a, b = left["prompt_lengths"], right["prompt_lengths"]
    lengths = sum(a[k] != b[k] for k in a)
    exposures = len(left["first_zero"] ^ right["first_zero"])
    fingerprints = (left["fingerprint"], right["fingerprint"])
    fingerprint = "match" if fingerprints[0] == fingerprints[1] else "different"
    if trial.digest(None) in fingerprints:
        fingerprint = "unknown"
    issues = []
    if lengths:
        issues.append("cross_site_prompt_length_changed")
    if exposures:
        issues.append("cross_site_first_pass_exposure_changed")
    if fingerprint != "match":
        issues.append("cross_site_fingerprint_" + fingerprint)
    return dict(required=required, probes=len(a), prompt_length_mismatches=lengths,
                first_pass_exposure_mismatches=exposures, fingerprint=fingerprint), issues


def _cache_counts(left, right, passes):
    """Both sites have a complete validated sequence for each probe."""
    a, b = left["on_counts"], right["on_counts"]
    by_pass = [sum(a[k][n] != b[k][n] for k in a) for n in range(passes)]
    return dict(enabled_requests=len(a) * passes, mismatched_requests=sum(by_pass),
                mismatched_probes=sum(a[k] != b[k] for k in a), mismatches_by_pass=by_pass,
                first_pass_hits=dict(left=len(a) - len(left["first_zero"]),
                                     right=len(b) - len(right["first_zero"])))


def _overlap(left, right, total):
    return dict(left_only=len(left - right), right_only=len(right - left),
                both=len(left & right), neither=total - len(left | right))


def _patterns(probes, site):
    """Exact outcomes. A first-only pattern needs a stable disabled sequence."""
    varied, split, transitions = set(), set(), {}
    for k in probes:
        a, b = site[k]["on"], site[k]["off"]
        if len(set(a + b)) > 1:
            varied.add(k)
        if a != b:
            split.add(k)
        if len(a) >= 3 and a[0] != a[1] and len(set(a[1:])) == len(set(b)) == 1:
            transitions[k] = (a[0], a[1], b[0])
    return varied, split, transitions


def _compare(plan, left, right, cold):
    """Compare exact directions and affected/control membership on the same probes."""
    groups, common = {}, {}
    different = False
    for group in controls.GROUPS:
        probes = [pair[group]["id"] for pair in plan["pairs"]]
        n = len(probes)
        varied_a, split_a, a = _patterns(probes, left)
        varied_b, split_b, b = _patterns(probes, right)
        arm_changes = {arm: sum(left[k][arm] != right[k][arm] for k in probes)
                       for arm in controls.ARMS}
        different |= any(arm_changes.values())
        shared = split_a & split_b
        split = _overlap(split_a, split_b, n)
        split["same_sequences"] = sum(left[k] == right[k] for k in shared)
        split["reversed_sequences"] = sum(left[k]["on"] == right[k]["off"] and
                                          left[k]["off"] == right[k]["on"] for k in shared)
        summary = groups[group] = dict(probes=n, any_change=_overlap(varied_a, varied_b, n),
                                        on_off_split=split, cross_site_changed_probes=arm_changes,
                                        first_only=None)
        if plan["passes"] < 3:
            continue
        both = a.keys() & b.keys()
        same = {k for k in both if a[k][:2] == b[k][:2]}
        reverse = {k for k in both if a[k][:2] == b[k][:2][::-1]}
        exact = {k for k in same if a[k][2] == b[k][2]}
        common[group] = {i for i, k in enumerate(probes) if k in exact}
        summary["first_only"] = dict(
            _overlap(set(a), set(b), n), same_transition=len(same), reversed_transition=len(reverse),
            other_transition=len(both - same - reverse), same_transition_and_off=len(exact),
            same_transition_and_off_cold_first=len(exact & cold))
    matched = None
    if common:
        a, b = common["affected"], common["control"]
        matched = dict(affected_only=len(a - b), control_only=len(b - a),
                       both=len(a & b), neither=len(plan["pairs"]) - len(a | b))
    return dict(groups=groups, matched_same_transition_and_off=matched), different


def analyze(plan, on, off, *, other=None, answers=None, top_k=None, min_reuse_percent=None,
            require_matched_inputs=False, require_matched_cache_counts=False):
    """Analyze one trial or compare it with another (plan, enabled rows, disabled rows)."""
    _, domains = trial._prepare(plan)
    st._require(type(require_matched_inputs) is bool and (other is not None or not require_matched_inputs),
                "invalid_matched_inputs_option")
    st._require(type(require_matched_cache_counts) is bool and
                (other is not None or not require_matched_cache_counts), "invalid_matched_cache_counts_option")
    require_matched_inputs = require_matched_inputs or require_matched_cache_counts
    answers = _preferences(domains, answers, top_k, min_reuse_percent, plan.get("answer_map_sha256"))
    inputs = {"left": (plan, on, off)}
    warnings = [] if answers is not None else ["accuracy_not_scored"]
    if plan["schema_version"] == 1:
        warnings.append("legacy_rows_not_bound_to_plan")
    if other is not None:
        st._require(type(other) in (tuple, list) and len(other) == 3, "invalid_second_trial")
        trial._prepare(other[0])

        def design(p):
            return {k: v for k, v in p.items() if k not in ("settings_sha256", "trial_id")}

        st._require(design(plan) == design(other[0]), "incompatible_plans")
        if "trial_id" in plan and plan["trial_id"] == other[0].get("trial_id"):
            warnings.append("same_trial_id")
        warnings.append("independence_unverified")
        inputs["right"] = other
    sites, values, evidence = {}, {}, {}
    seen, sessions = set(), set()
    for site, data in inputs.items():
        info, outcomes, signals = _session(data, seen, sessions, min_reuse_percent,
                                           track_counts=require_matched_cache_counts)
        if outcomes is None:
            return controls._report("inconclusive", 2, site=site, reasons=info["reasons"], detail=info)
        sites[site], values[site], evidence[site] = info, outcomes, signals
    if other is not None:
        coverage, issues = _input_coverage(evidence["left"], evidence["right"], require_matched_inputs)
        if require_matched_cache_counts:
            counts = _cache_counts(evidence["left"], evidence["right"], plan["passes"])
            coverage["cache_counts"] = counts
            if counts["mismatched_requests"]:
                issues.append("cross_site_cache_count_changed")
        if issues and require_matched_inputs:
            return controls._report("inconclusive", 2, reasons=issues, detail=dict(input_coverage=coverage))
        warnings.extend(issues)
    incorrect = False
    for site, info in sites.items():
        info["metrics"] = metrics = _metrics(values[site], domains, answers, top_k)
        if answers is not None:
            incorrect |= any(m["quality"]["both_correct"] < m["total"] for m in metrics.values())
    changed = any(site["serial_status"] == "changed" for site in sites.values())
    comparison = None
    if other is not None:
        cold = evidence["left"]["first_zero"] & evidence["right"]["first_zero"]
        comparison, cross_site_change = _compare(plan, values["left"], values["right"], cold)
        comparison["input_coverage"] = coverage
        comparison["settings_differ"] = plan["settings_sha256"] != other[0]["settings_sha256"]
        changed |= cross_site_change
    status = "changed" if changed else "incorrect" if incorrect else "stable"
    return controls._report(status, int(changed or incorrect), sites=sites, comparison=comparison,
                            passes=plan["passes"], top_k=top_k, min_reuse_percent=min_reuse_percent,
                            quality="unscored" if answers is None else "errors" if incorrect else "correct",
                            warnings=warnings)


def _demo():
    trial._demo()  # Check the packaged recording and its expected outcomes.
    base = Path(__file__).resolve().parent
    path = base / ("serial_observed.jsonl" if __package__ else "examples/serial_trial/observed.jsonl")
    rows = list(st._rows(path))
    report = analyze(rows[0], rows[1:9], rows[9:17], other=(rows[17], rows[18:26], rows[26:34]),
                     top_k=2, answers={"a1": list("BCA"), "c1": list("BAC")})
    metrics = report["sites"]["left"]["metrics"]
    st._require(report["exit_code"] == 1 and metrics["ranking"]["disagreements"] == 3
                and metrics["winner"]["disagreements"] == 0 and report["quality"] == "errors",
                "demo_failed")
    return controls._report("demo", 0, source="recorded_local_model_on_synthetic_prompts",
                            report=report)


def main(argv=None):
    parser = st._Parser(prog="llm-cachecheck-study", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=controls.__version__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("demo", help="Recheck two recorded trials on invented prompts")
    for command in ("check", "compare"):
        sub = commands.add_parser(command, allow_abbrev=False,
                                  help="Analyze one serial trial" if command == "check" else
                                  "Compare two trials with the same design")
        for field in ("plan", "on", "off"):
            sub.add_argument(field)
        if command == "compare":
            for field in ("other_plan", "other_on", "other_off"):
                sub.add_argument(field)
            sub.add_argument("--other-plan-sha256", help="trusted second plan file digest")
            sub.add_argument("--require-matched-inputs", action="store_true",
                             help="require matching prompt lengths, first-pass exposure and reported fingerprints")
            sub.add_argument("--require-matched-cache-counts", action="store_true",
                             help="require matched inputs and equal cached token counts per probe and pass")
        sub.add_argument("--plan-sha256", help="trusted first plan file digest")
        sub.add_argument("--top-k", type=int, help="compare unordered sets of the first K candidates")
        sub.add_argument("--min-reuse-percent", type=int, help="minimum per enabled request after pass one")
        sub.add_argument("--answers", help="private JSON map of IDs to reference rankings or labels")
        sub.add_argument("--answers-sha256", help="trusted answer file digest, required with --answers")
    try:
        argv = sys.argv[1:] if argv is None else list(argv)
        flags = [arg.partition("=")[0] for arg in argv if arg.startswith("--")]
        st._require(len(flags) == len(set(flags)), "repeated_option")
        args = parser.parse_args(argv)
        if args.command == "demo":
            result = _demo()
        else:
            st._require((args.answers is None) == (args.answers_sha256 is None), "missing_answer_key_or_digest")
            answers = None
            if args.answers is not None:
                answers, _ = trial._read_answers(args.answers, args.answers_sha256)
            plan = trial._read_plan(args.plan, args.plan_sha256)
            other = None
            if args.command == "compare":
                st._require((args.plan_sha256 is None) == (args.other_plan_sha256 is None),
                            "missing_plan_digest")
                other = (trial._read_plan(args.other_plan, args.other_plan_sha256),
                         st._rows(args.other_on), st._rows(args.other_off))
            result = analyze(plan, st._rows(args.on), st._rows(args.off), other=other,
                             answers=answers, top_k=args.top_k, min_reuse_percent=args.min_reuse_percent,
                             require_matched_inputs=getattr(args, "require_matched_inputs", False),
                             require_matched_cache_counts=getattr(args, "require_matched_cache_counts", False))
            result["plans_pinned"] = args.plan_sha256 is not None
    except st.InvalidInput as exc:
        result = controls._report("inconclusive", 2, reasons=[str(exc)])
    except (ValueError, OSError, TypeError, OverflowError, RecursionError):
        result = controls._report("inconclusive", 2, reasons=["invalid_data_or_file"])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
