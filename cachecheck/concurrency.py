"""Compare serial and shared logical batches using private scheduler records offline."""

from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

if __package__:
    from . import __version__, replay
else:
    from cachecheck import __version__
    import replay

_PLAN_BYTES = 128 * 1024
_LAUNCH_BYTES = 16 * 1024 * 1024
_MAX_REQUESTS = 64
_MAX_EVENTS = 65536
_MODES = ("serial", "concurrent", "concurrent", "serial")
_EVENT_FIELDS = {
    "start": {"attempt_id", "request_sha256", "prompt_tokens", "cached_tokens"},
    "batch": {"members"},
    "finish": {"attempt_id", "output_sha256"},
}
_LIMITS = ("no_hardware_timing_inference", "verify_source_coverage_and_launch_isolation_separately",
           "no_cache_causality_or_speedup_claim")


class _Run(NamedTuple):
    summary: dict
    schedule: bytes
    outputs: tuple


class _Policy(NamedTuple):
    microbatches: bool
    decode: bool


class _Sharing:
    """Count participation separately for logical calls and internal partitions."""
    def __init__(self):
        self.total = self.shared = self.shared_decode = self.width = 0
        self.participants = set()
        self.decoders = set()

    def record(self, positions, decoding):
        self.total += 1
        self.width = max(self.width, len(positions))
        if len(positions) >= 2:
            self.shared += 1
            self.participants.update(positions)
            simultaneous = decoding.intersection(positions)
            if len(simultaneous) >= 2:
                self.shared_decode += 1
                self.decoders.update(simultaneous)


def _require(ok, reason):
    if not ok:
        raise replay.InvalidReplay(reason)


def _fields(item, keys, reason):
    _require(type(item) is dict and item.keys() == keys, reason)


def _id(value):
    return replay._label(value) and len(value) <= 128


def _plan(plan):
    _fields(plan, {"schema_version", "settings_sha256", "requests"}, "invalid_plan")
    requests = plan["requests"]
    _require(replay._integer(plan["schema_version"], 1, 1)
             and replay._is_hash(plan["settings_sha256"]) and type(requests) is list
             and 2 <= len(requests) <= _MAX_REQUESTS, "invalid_plan")
    seen = set()
    for request in requests:
        _fields(request, {"request_sha256", "prompt_tokens", "cached_tokens"}, "invalid_request")
        digest = request["request_sha256"]
        _require(replay._is_hash(digest) and digest not in seen, "invalid_request")
        seen.add(digest)
        _counts(request)
    return requests


def _counts(request):
    # At least one fresh prompt token must produce the first sample.
    _require(replay._integer(request["prompt_tokens"], 1, 2**31 - 1)
             and replay._integer(request["cached_tokens"], 0, request["prompt_tokens"] - 1),
             "invalid_token_counts")


def _attempts(launch, requests, seen, lengths):
    attempts = launch["attempts"]
    _require(type(attempts) is list and len(attempts) == len(requests), "attempt_coverage")
    index = {}
    for i, (attempt, request) in enumerate(zip(attempts, requests)):
        _fields(attempt, {"attempt_id", "request_sha256", "output_sha256", "output_tokens",
                          "status"}, "invalid_attempt")
        aid = attempt["attempt_id"]
        _require(_id(aid) and aid not in seen, "invalid_or_repeated_attempt")
        _require(attempt["request_sha256"] == request["request_sha256"], "request_order_changed")
        _require(attempt["status"] == "ok" and replay._is_hash(attempt["output_sha256"])
                 and replay._integer(attempt["output_tokens"], 1, _MAX_EVENTS),
                 "invalid_or_failed_attempt")
        count = attempt["output_tokens"]
        _require(lengths.setdefault(attempt["output_sha256"], count) == count,
                 "conflicting_output_length")
        seen.add(aid)
        index[aid] = i
    return index


def _member_id(record, index):
    aid = record["attempt_id"]
    _require(_id(aid) and aid in index, "unknown_attempt")
    return index[aid]


def _batch(members, index, active, remaining, decode_left):
    """Return ordered positions and work sizes, retaining the prefill/decode boundary."""
    _require(type(members) is list and 1 <= len(members) <= len(active), "invalid_batch")
    work, decoding = {}, set()
    for member in members:
        _fields(member, {"attempt_id", "tokens"}, "invalid_batch_member")
        i = _member_id(member, index)
        _require(i in active and i not in work, "invalid_batch_membership")
        tokens = member["tokens"]
        _require(replay._integer(tokens, 1, 2**31 - 1), "invalid_batch_tokens")
        if remaining[i]:
            _require(tokens <= remaining[i], "invalid_prefill")
            remaining[i] -= tokens
        else:
            # No speculative decoding. The last sampled token isn't fed back.
            _require(tokens == 1 and decode_left[i] > 0, "invalid_decode")
            decode_left[i] -= 1
            decoding.add(i)
        work[i] = tokens
    return work, decoding


def _partitions(groups, work, index):
    """Check each internal partition against the parent call's per-sequence counts."""
    _require(type(groups) is list and groups, "invalid_microbatches")
    remaining = work.copy()
    parts = []
    for group in groups:
        _require(type(group) is list and 1 <= len(group) <= len(work), "invalid_microbatch")
        part = {}
        for member in group:
            _fields(member, {"attempt_id", "tokens"}, "invalid_microbatch")
            i = _member_id(member, index)
            tokens = member["tokens"]
            _require(i in work and i not in part and replay._integer(tokens, 1, remaining[i]),
                     "microbatch_mismatch")
            remaining[i] -= tokens
            part[i] = tokens
        parts.append(list(part.items()))
    _require(not any(remaining.values()), "microbatch_mismatch")
    return parts


def _events(launch, requests, index, policy):
    events = launch["events"]
    _require(type(events) is list and 1 <= len(events) <= _MAX_EVENTS, "invalid_events")
    attempts = launch["attempts"]
    remaining = [r["prompt_tokens"] - r["cached_tokens"] for r in requests]
    decode_left = [a["output_tokens"] - 1 for a in attempts]
    active = {}
    started = overlap = previous = 0
    logical, micro = _Sharing(), _Sharing()
    partitioned = None
    schedule = sha256()
    for seq, event in enumerate(events, 1):
        _require(type(event) is dict and type(event.get("kind")) is str
                 and event["kind"] in _EVENT_FIELDS, "invalid_event")
        kind = event["kind"]
        keys = {"seq", "t_ns", "kind"} | _EVENT_FIELDS[kind]
        if kind == "batch":
            present = "microbatches" in event
            _require(partitioned is None or partitioned == present, "partial_microbatches")
            partitioned = present
            if present:
                keys.add("microbatches")
        _fields(event, keys, "invalid_event")
        now = event["t_ns"]
        _require(replay._integer(event["seq"], seq, seq), "event_order_changed")
        _require(replay._integer(now, previous, 2**63 - 1), "invalid_clock")
        if len(active) >= 2:
            overlap += now - previous
        previous = now
        if kind == "batch":
            work, decoding = _batch(event["members"], index, active, remaining, decode_left)
            _require(all(active[i] < now for i in work), "invalid_batch_time")
            logical.record(work, decoding)
            detail = [list(work.items())]
            if partitioned:
                parts = _partitions(event["microbatches"], work, index)
                detail.append(parts)
                for part in parts:
                    micro.record([i for i, _ in part], decoding)
        else:
            i = _member_id(event, index)
            detail = i
            if kind == "start":
                _require(i == started, "start_order_changed")
                _require(launch["mode"] != "serial" or not active, "serial_overlap")
                _counts(event)
                _require(event["request_sha256"] == requests[i]["request_sha256"], "request_changed")
                _require(all(event[k] == requests[i][k] for k in ("prompt_tokens", "cached_tokens")),
                         "cache_exposure_changed")
                started += 1
                active[i] = now
            else:
                _require(i in active and active[i] < now, "invalid_finish")
                _require(remaining[i] == decode_left[i] == 0, "incomplete_token_coverage")
                _require(event["output_sha256"] == attempts[i]["output_sha256"], "output_mismatch")
                del active[i]
        # Compare replays by plan position, independent of private IDs and time.
        schedule.update(replay._encode([kind, detail]) + b"\n")
    _require(started == len(requests) and not active, "incomplete_events")
    _require(not policy.microbatches or partitioned, "missing_microbatches")
    if launch["mode"] == "concurrent":
        _require(len(logical.participants) == len(requests), "incomplete_shared_batches")
        _require(overlap > 0, "no_measured_overlap")
        if policy.microbatches:
            _require(len(micro.participants) == len(requests), "incomplete_shared_microbatches")
        if policy.decode:
            level = micro if policy.microbatches else logical
            _require(len(level.decoders) == len(requests), "incomplete_shared_decode")
    summary = dict(mode=launch["mode"], batches=logical.total, shared_batches=logical.shared,
                   shared_decode_batches=logical.shared_decode, max_batch_width=logical.width,
                   requests_with_shared_decode=len(logical.decoders), overlap_ns=overlap,
                   microbatches=micro.total if partitioned else None,
                   shared_microbatches=micro.shared if partitioned else None,
                   shared_decode_microbatches=micro.shared_decode if partitioned else None,
                   requests_with_shared_microbatch=len(micro.participants) if partitioned else None,
                   requests_with_shared_microbatch_decode=len(micro.decoders) if partitioned else None)
    return _Run(summary, schedule.digest(), tuple(a["output_sha256"] for a in attempts))


def _launch(plan, launch, launches, attempts, lengths, policy):
    _fields(launch, {"schema_version", "settings_sha256", "mode", "launch_id", "attempts",
                     "events"}, "invalid_launch")
    _require(replay._integer(launch["schema_version"], 1, 1)
             and launch["mode"] in ("serial", "concurrent"), "invalid_launch")
    _require(launch["settings_sha256"] == plan["settings_sha256"], "settings_changed")
    key = launch["launch_id"]
    _require(_id(key) and key not in launches, "invalid_or_repeated_launch")
    launches.add(key)
    index = _attempts(launch, plan["requests"], attempts, lengths)
    return _events(launch, plan["requests"], index, policy)


def _compare(plan, launches, policy):
    runs = []
    launch_ids, attempt_ids, lengths = set(), set(), {}
    for launch in launches:
        runs.append(_launch(plan, launch, launch_ids, attempt_ids, lengths, policy))
    modes = tuple(r.summary["mode"] for r in runs)
    _require(modes in (_MODES, ("concurrent", "serial", "serial", "concurrent")), "invalid_design")
    _require(len({r.summary["microbatches"] is None for r in runs}) == 1, "partial_microbatches")
    for left, right in ((runs[0], runs[3]), (runs[1], runs[2])):
        _require(left.outputs == right.outputs, "inconsistent_repeats")
        _require(left.schedule == right.schedule, "schedule_changed")
    changes = sum(a != b for a, b in zip(runs[0].outputs, runs[1].outputs))
    coverage = runs[modes.index("concurrent")].summary
    warnings = []
    if coverage["shared_microbatches"] is None:
        warnings.append("microbatches_unreported")
    elif coverage["requests_with_shared_microbatch"] < len(plan["requests"]):
        warnings.append("incomplete_shared_microbatches")
    elif coverage["requests_with_shared_microbatch_decode"] < len(plan["requests"]):
        warnings.append("incomplete_shared_microbatch_decode")
    if coverage["requests_with_shared_decode"] < len(plan["requests"]):
        warnings.append("incomplete_shared_decode")
    return dict(status="changed" if changes else "agreement", exit_code=int(bool(changes)),
                requests=len(plan["requests"]), changed_requests=changes,
                require_shared_microbatches=policy.microbatches, require_shared_decode=policy.decode,
                comparison="shared_microbatches" if policy.microbatches else "shared_logical_batches",
                launches=[r.summary for r in runs], warnings=warnings, limitations=list(_LIMITS))


def _example():
    """Two synthetic prompts, with one repeatable output change under grouping."""
    requests = [dict(request_sha256=replay._sha([10, 11, 12, i]), prompt_tokens=4, cached_tokens=0)
                for i in (1, 2)]
    plan = dict(schema_version=1, settings_sha256=replay._sha("example"), requests=requests)
    launches = []
    for number, mode in enumerate(_MODES):
        attempts, events = [], []

        def emit(kind, **fields):
            seq = len(events) + 1
            events.append(dict(seq=seq, t_ns=seq * 100, kind=kind, **fields))

        for i, request in enumerate(requests):
            answer = 22 if mode == "concurrent" and i == 0 else 21
            attempts.append(dict(attempt_id=f"a{number}-{i}", status="ok", output_tokens=2,
                                 request_sha256=request["request_sha256"],
                                 output_sha256=replay._sha([answer, 0])))
        for group in (((0,), (1,)) if mode == "serial" else ((0, 1),)):
            for i in group:
                emit("start", attempt_id=attempts[i]["attempt_id"], **requests[i])
            for tokens in (4, 1):
                members = [dict(attempt_id=attempts[i]["attempt_id"], tokens=tokens) for i in group]
                emit("batch", members=members, microbatches=[members])
            for i in group:
                emit("finish", attempt_id=attempts[i]["attempt_id"],
                     output_sha256=attempts[i]["output_sha256"])
        launches.append(dict(schema_version=1, settings_sha256=plan["settings_sha256"],
                             mode=mode, launch_id=f"launch-{number}", attempts=attempts, events=events))
    return plan, launches


def _pinned(path, pin):
    _require(replay._is_hash(pin) and Path(path).is_file(), "invalid_plan_or_pin")
    with open(path, "rb") as stream:
        raw = stream.read(_PLAN_BYTES + 1)
    _require(len(raw) <= _PLAN_BYTES, "plan_too_large")
    _require(sha256(raw).hexdigest() == pin, "plan_digest_mismatch")
    plan = replay._decode(raw, _PLAN_BYTES)
    _plan(plan)
    return plan


def _cli(argv):
    parser = replay._Parser(prog="llm-cachecheck-concurrency", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="exercise the checker with synthetic data", allow_abbrev=False)
    demo.add_argument("--example", action="store_true", help="print the synthetic inputs instead")
    for command, help_text in (("validate", "check the plan and optionally one launch"),
                               ("check", "compare four launches in S C C S or C S S C order")):
        p = sub.add_parser(command, help=help_text, allow_abbrev=False)
        p.add_argument("plan", help="private plan file")
        p.add_argument("launch", nargs="?" if command == "validate" else 4,
                       help="private JSON file per scheduler launch in actual execution order")
        p.add_argument("--plan-sha256", required=True, action=replay._Once, help="original plan file digest")
        p.add_argument("--require-shared-microbatches", nargs=0, action=replay._Once,
                       help="require internal partitions and shared microbatches for every concurrent request")
        p.add_argument("--require-shared-decode", nargs=0, action=replay._Once,
                       help="also require every concurrent request to decode with another decoding request")
    args = parser.parse_args(argv)
    if args.command == "demo":
        plan, launches = _example()
        _plan(plan)
        if args.example:
            return dict(status="example", exit_code=0, synthetic=True, plan=plan, launches=launches)
        result = _compare(plan, launches, _Policy(True, True))
        _require(result["changed_requests"] == 1, "unexpected_demo_result")
        return dict(status="demo", exit_code=0, synthetic=True, report=result)
    policy = _Policy(bool(args.require_shared_microbatches), bool(args.require_shared_decode))
    plan = _pinned(args.plan, args.plan_sha256)
    if args.command == "validate":
        if args.launch is None:
            _require(not any(policy), "launch_required")
            return dict(status="valid_plan", exit_code=0, requests=len(plan["requests"]))
        launch = _launch(plan, replay._read(args.launch, _LAUNCH_BYTES), set(), set(), {}, policy)
        return dict(status="valid_launch", exit_code=0, requests=len(plan["requests"]),
                    launch=launch.summary, require_shared_microbatches=policy.microbatches,
                    require_shared_decode=policy.decode, limitations=list(_LIMITS))
    return _compare(plan, (replay._read(p, _LAUNCH_BYTES) for p in args.launch), policy)


def main(argv=None):
    try:
        result = _cli(argv)
    except replay.InvalidReplay as exc:
        result = dict(status="inconclusive", exit_code=2, reason=str(exc))
    except (OSError, ValueError, RecursionError, OverflowError):
        result = dict(status="inconclusive", exit_code=2, reason="invalid_data_or_file")
    result.update(schema_version=1, tool_version=__version__)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
