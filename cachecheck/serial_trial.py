"""Run and compare paired serial passes. Only collect sends requests."""

from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
import http.client
import json
from pathlib import Path
import secrets

if __package__:
    from . import RequestError, controls, replay, stability as st
else:
    from cachecheck import RequestError
    import controls
    import replay
    import stability as st


def digest(obj):
    """Hash compact UTF-8 JSON in insertion order, preserving order in model inputs."""
    return replay._sha(obj)


def _prepare(plan):
    keys = {"schema_version", "settings_sha256", "passes", "pairs", "order"}
    st._require(type(plan) is dict and type(plan.get("schema_version")) is int
                and plan["schema_version"] in (1, 2), "invalid_plan")
    if plan["schema_version"] == 2:
        keys.add("trial_id")
        st._require(controls._digest(plan.get("trial_id")), "invalid_trial_id")
        if "answer_map_sha256" in plan:
            keys.add("answer_map_sha256")
            st._require(controls._digest(plan["answer_map_sha256"]), "invalid_answer_digest")
    st._require(set(plan) == keys and controls._digest(plan["settings_sha256"]), "invalid_plan")
    probes, domains = controls._pairs(plan["pairs"], plan["passes"])
    order = plan["order"]
    st._require(type(order) is list and len(order) == len(probes)
                and all(type(k) is str for k in order) and set(order) == domains.keys(),
                "invalid_order")
    return probes, domains


def _plan_digest(plan):
    # Same bytes as prepare. Whitespace in manually re-serialized JSON is
    # irrelevant to the row check. A separately pinned file must match exactly.
    return sha256(replay._encode(plan) + b"\n").hexdigest()


def _read_plan(path, expected_sha256=None):
    """Verify the exact bytes consumed by the decoder, including the final LF."""
    path = Path(path)
    st._require(path.is_file(), "cannot_read_file")
    with path.open("rb") as stream:
        raw = stream.read(st._PLAN_LIMIT + 1)
    st._require(len(raw) <= st._PLAN_LIMIT, "plan_too_large")
    if expected_sha256 is not None:
        st._require(sha256(raw).hexdigest() == expected_sha256, "plan_digest_mismatch")
    plan = st._decode(raw)
    _prepare(plan)
    return plan


def _read_answers(path, expected_sha256=None):
    path = Path(path)
    st._require(path.is_file(), "cannot_read_file")
    with path.open("rb") as stream:
        raw = stream.read(st._PLAN_LIMIT + 1)
    st._require(len(raw) <= st._PLAN_LIMIT, "answer_key_too_large")
    actual = sha256(raw).hexdigest()
    st._require(expected_sha256 is None or actual == expected_sha256, "answer_key_digest_mismatch")
    result = st._decode(raw)
    st._require(type(result) is dict, "invalid_answer_key")
    return result, actual


def _answer_map_digest(answers, domains):
    st._require(type(answers) is dict and answers.keys() == domains.keys(), "answer_key_mismatch")
    for key, (kind, choices) in domains.items():
        st._outcome({"id": key, "pass": 1, kind: answers[key]}, kind, choices)
    # A plan binds the reference values, independent of file layout or map order.
    return digest(dict(sorted(answers.items())))


def validate_request(request):
    """Allow a fixed thinking switch. Cache policy belongs to the server launch."""
    st._require(type(request) is dict and not {"tools", "cache_prompt"}.intersection(request),
                "unsupported_request")
    replay._request(request)


def _observe(request, response):
    validate_request(request)
    st._require(type(response) is dict, "invalid_response")
    return replay._observe(response, request)


def start_session(plan_path, *, plan_sha256):
    """Call once per fresh server. Pass **fields into from_chat for every request."""
    st._require(controls._digest(plan_sha256), "invalid_plan_digest")
    plan = _read_plan(plan_path, plan_sha256)
    st._require(plan["schema_version"] == 2, "expected_bound_plan")
    return {"plan_sha256": _plan_digest(plan), "session_id": secrets.token_hex(32)}


def from_chat(*, probe_id, pass_number, condition, settings, request, response, outcome,
              plan_sha256=None, session_id=None):
    """Build one private observation using a parsed outcome and the original reply."""
    st._require(st._token(probe_id) and replay._integer(pass_number, 1, 128)
                and condition in controls.ARMS and type(settings) is dict and settings,
                "invalid_observation_metadata")
    st._require(type(outcome) is dict and set(outcome) in ({"ranking"}, {"label"}, {"invalid"}),
                "invalid_outcome")
    if "ranking" in outcome:
        st._require(type(outcome["ranking"]) is list, "invalid_ranking")
        outcome = {"ranking": outcome["ranking"][:]}
    binding = {}
    if plan_sha256 is not None or session_id is not None:
        st._require(controls._digest(plan_sha256) and controls._digest(session_id), "invalid_binding")
        binding = dict(plan_sha256=plan_sha256, session_id=session_id)
    row = _observe(request, response)
    return {"id": probe_id, "pass": pass_number, "condition": condition,
            "settings_sha256": digest(settings), "request_sha256": row["request_sha256"],
            "response_id_sha256": row["response_id_sha256"],
            "fingerprint_sha256": row["fingerprint_sha256"],
            "prompt_tokens": row["prompt_tokens"], "cached_tokens": row["cached_tokens"],
            **binding, **outcome}


def preflight(request, first, repeat, off):
    """Require measured zero, positive reuse and measured zero on a sacrificial request."""
    rows = [_observe(request, resp) for resp in (first, repeat, off)]
    st._require(len({row["response_id_sha256"] for row in rows}) == 3, "duplicate_response_id")
    st._require(len({row["prompt_tokens"] for row in rows}) == 1, "prompt_length_changed")
    st._require(len({row["fingerprint_sha256"] for row in rows}) == 1, "fingerprint_changed")
    counts = [row["cached_tokens"] for row in rows]
    st._require(counts[0] == counts[2] == 0 and counts[1] > 0, "unexpected_counter_pattern")
    return controls._report("preflight_passed", 0, cached_tokens=counts)


_KEYS = (controls.ROW_KEYS - {"block"}) | {"pass", "fingerprint_sha256"}


def _group(probes, passes, values, hits):
    within = controls._within(probes, passes, values)
    changes = off_equals_first = 0
    changed, first_only, cold_first = set(), set(), set()
    for i, probe in enumerate(probes):
        key = probe["id"]
        on, off = ([values[j, key, arm] for j in range(1, passes + 1)] for arm in controls.ARMS)
        count = sum(a != b for a, b in zip(on, off))
        if count:
            changed.add(i)
            changes += count
        if (passes >= 3 and on[0] != on[1] and all(y == on[1] for y in on[2:])
                and all(y == off[0] for y in off[1:])):
            first_only.add(i)
            if key not in hits:
                cold_first.add(i)
                off_equals_first += int(off[0] == on[0])
    across = dict(all=st._rate(changes, len(probes) * passes), changed_probes=len(changed),
                  on_first_only_off_stable=len(first_only) if passes >= 3 else None,
                  of_those_first_on_measured_zero=len(cold_first) if passes >= 3 else None,
                  of_those_off_matches_first_on=off_equals_first if passes >= 3 else None)
    return dict(probes=len(probes), within=within, across=across), first_only


def analyze(plan, on_rows, off_rows):
    """Compare equal-order unprimed sessions. A shared prefix may hit even on pass one."""
    probes, domains = _prepare(plan)
    requests = {pair[g]["id"]: pair[g]["request_sha256"]
                for pair in plan["pairs"] for g in controls.GROUPS}
    passes = plan["passes"]
    ids, fingerprints, first_hits, reasons = set(), set(), set(), set()
    lengths, values = {}, {}
    bound = plan["schema_version"] == 2
    row_keys = _KEYS | {"plan_sha256", "session_id"} if bound else _KEYS
    if bound:
        plan_sha256 = _plan_digest(plan)
    sessions = {}
    coverage = {}
    for condition, rows in (("on", on_rows), ("off", off_rows)):
        st._require(not isinstance(rows, (str, bytes, bytearray, Mapping)), "invalid_observations")
        try:
            rows = iter(rows)
        except TypeError:
            raise st.InvalidInput("invalid_observations") from None
        expected = ((i, k) for i in range(1, passes + 1) for k in plan["order"])
        counts = Counter()
        for row in rows:
            st._require(type(row) is dict and row.keys() >= row_keys and len(row) == len(row_keys) + 1
                        and row["condition"] == condition,
                        "invalid_row_or_condition")
            if bound:
                st._require(row["plan_sha256"] == plan_sha256, "plan_digest_mismatch")
                session = row["session_id"]
                st._require(controls._digest(session), "invalid_session_id")
                st._require(sessions.setdefault(condition, session) == session, "mixed_sessions")
                st._require(condition == "on" or session != sessions.get("on"), "reused_session")
            number, key = row["pass"], row["id"]
            st._require(type(number) is int and type(key) is str
                        and next(expected, None) == (number, key), "incomplete_or_out_of_order")
            st._require(row["request_sha256"] == requests[key], "request_changed")
            st._require(row["settings_sha256"] == plan["settings_sha256"], "settings_changed")
            rid, fp = row["response_id_sha256"], row["fingerprint_sha256"]
            st._require(controls._digest(rid) and controls._digest(fp), "invalid_identity")
            st._require(rid not in ids, "duplicate_response_id")
            ids.add(rid)
            fingerprints.add(fp)
            prompt, cached = row["prompt_tokens"], row["cached_tokens"]
            st._require(replay._integer(prompt, 1, 2**31 - 1) and
                        (cached is None or replay._integer(cached, 0, prompt)), "invalid_counts")
            if lengths.setdefault(key, prompt) != prompt:
                reasons.add("prompt_length_changed")
            if cached is None:
                reasons.add("missing_cache_count")
                counts["unknown"] += 1
            elif cached:
                counts["hits"] += 1
                if condition == "off":
                    reasons.add("off_contaminated")
                elif number == 1:
                    first_hits.add(key)
                    if key == plan["order"][0]:
                        reasons.add("on_session_not_cold")
            else:
                counts["zeros"] += 1
                if condition == "on" and number > 1:
                    reasons.add("no_reuse_on_later_pass")
            outcome = {k: row[k] for k in row.keys() - row_keys}
            result = st._outcome({"id": key, "pass": number, **outcome}, *domains[key])
            if result is st._INVALID:
                reasons.add("invalid_outcome")
            if "ranking" in outcome:
                outcome["ranking"] = outcome["ranking"][:]
            values[number, key, condition] = outcome
        if next(expected, None) is not None:
            reasons.add("missing_observations")
        coverage[condition] = dict(expected=len(probes) * passes, observed=sum(counts.values()),
                                   hits=counts["hits"], zeros=counts["zeros"], unknown=counts["unknown"])
    if len(fingerprints) > 1:
        reasons.add("fingerprint_changed")
    warnings = ["cache_cause_unverified", "pairs_share_probes", "reported_telemetry_only"]
    if digest(None) in fingerprints:
        warnings.append("no_serving_fingerprint")
    base = dict(passes=passes, matched_pairs=len(plan["pairs"]), coverage=coverage,
                first_on_hits=len(first_hits), reasons=sorted(reasons), warnings=warnings)
    if reasons:
        return controls._report("inconclusive", 2, **base)
    groups, sets = {}, {}
    for i, name in enumerate(controls.GROUPS):
        groups[name], sets[name] = _group(probes[i::2], passes, values, first_hits)
    changed = any(g["across"]["changed_probes"] or any(s["changed_probes"]
                  for s in g["within"].values()) for g in groups.values())
    a, c = sets["affected"], sets["control"]
    matched = dict(affected_only=len(a - c), control_only=len(c - a),
                   both=len(a & c), neither=len(plan["pairs"]) - len(a | c))
    return controls._report("changed" if changed else "stable", int(changed), groups=groups,
                            matched_on_first_only_off_stable=matched if passes >= 3 else None, **base)


def _demo():
    """Recompute four independent session pairs from the bundled local measurements."""
    directory = Path(__file__).resolve().parent
    path = (directory / "serial_observed.jsonl" if __package__ else
            directory / "examples" / "serial_trial" / "observed.jsonl")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    st._require(sha256(raw).hexdigest() ==
                "8436a82d089a2c6839fcbf762f8d08a1a3591a0daba3632d01a792933f2559d1",
                "unexpected_demo_file")
    rows = [st._decode(line) for line in raw.splitlines()]
    summaries = {}
    for index, order in enumerate(("affected_first", "control_first")):
        reports = []
        for start in (index * 34, index * 34 + 17):
            plan = rows[start]
            on, off = rows[start + 1:start + 9], rows[start + 9:start + 17]
            report = analyze(plan, on, off)
            st._require(report["status"] == "changed", "demo_failed")
            reports.append(report)
        st._require(reports[0] == reports[1], "demo_repeats_disagree")
        affected = report["groups"]["affected"]
        control = report["groups"]["control"]
        summary = dict(affected_first_on_cached_tokens=on[index]["cached_tokens"],
                       affected_prompt_tokens=on[index]["prompt_tokens"],
                       affected_on_first_only=affected["within"]["on"]["patterns"]["first_only"],
                       affected_off_changes=affected["within"]["off"]["changed_probes"],
                       affected_on_off=affected["across"]["all"],
                       control_on_off=control["across"]["all"])
        st._require(summary["affected_on_first_only"] == 1 - index
                    and summary["affected_on_off"]["disagreements"] == 3 + index
                    and summary["control_on_off"]["disagreements"] == 0, "demo_failed")
        summaries[order] = summary
    return controls._report("demo", 0, source="recorded_local_model_on_synthetic_prompts",
                            requests=64, session_pairs_per_order=2, per_session_pair=summaries,
                            warnings=["cache_cause_unverified", "accuracy_not_scored"])


def _pin(parser):
    parser.add_argument("--plan-sha256", action=replay._Once,
                        help="require the original plan file recorded before collection")


def main(argv=None, *, _legacy=False):
    if __package__:
        from . import serial_collect
    else:
        import serial_collect
    parser = st._Parser(prog="llm-cachecheck serial", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=controls.__version__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("demo", help="Recheck local model measurements offline")
    pre = commands.add_parser("preflight", help="Check a test request and three raw chat responses")
    pre.add_argument("files", nargs=4, metavar="FILE")
    validate = commands.add_parser("validate", help="Check the frozen plan", allow_abbrev=False)
    validate.add_argument("plan")
    validate.add_argument("--job", action=replay._Once,
                          help="also verify a private job against this version 2 plan offline")
    _pin(validate)
    check = commands.add_parser("check", help="Compare two private session logs", allow_abbrev=False)
    _pin(check)
    for field in ("plan", "on", "off"):
        check.add_argument(field)
    serial_collect.add_commands(commands, _pin)
    try:
        args = parser.parse_args(argv)
        st._require(not _legacy or args.command in ("prepare", "collect"), "invalid_arguments")
        if args.command in ("init", "prepare", "collect"):
            result = serial_collect.run(args, legacy=_legacy)
        elif args.command == "demo":
            result = _demo()
        elif args.command == "preflight":
            result = preflight(*(replay._read(path, replay.REPLY_BYTES) for path in args.files))
        else:
            plan = _read_plan(args.plan, args.plan_sha256)
            if args.command == "validate":
                probes, _ = _prepare(plan)
                result = controls._report("valid_plan", 0, passes=plan["passes"], probes=len(probes))
                if args.job is not None:
                    st._require(plan["schema_version"] == 2, "expected_bound_plan")
                    serial_collect.verify_job(replay._read(args.job, replay.PLAN_BYTES), plan)
                    result["job_verified"] = True
            else:
                result = analyze(plan, st._rows(args.on), st._rows(args.off))
    except (st.InvalidInput, replay.InvalidReplay) as exc:
        result = controls._report("inconclusive", 2, reasons=[str(exc)])
    except FileExistsError:
        result = controls._report("inconclusive", 2, reasons=["output_exists"])
    except (OSError, RequestError, http.client.HTTPException, ValueError, TypeError,
            OverflowError, RecursionError):
        code = "invalid_input_or_transport" if _legacy else "invalid_data_or_file"
        result = controls._report("inconclusive", 2, reasons=[code])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
