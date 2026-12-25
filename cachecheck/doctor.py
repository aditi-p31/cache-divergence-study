"""Check saved nonstreaming chat replies and per-request cache counts offline."""

from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__:
    from . import RequestError, __version__, cached_tokens, replay, serial_trial as trial, stability as st
else:
    from cachecheck import RequestError, __version__, cached_tokens
    import replay
    import serial_trial as trial
    import stability as st


_SCOPE = {"run_id", "engine_id", "condition", "ordinal"}
_EVENT = _SCOPE | {"response_id", "request_sha256", "model", "prompt_tokens", "cached_tokens"}
_CAPTURE = _SCOPE | {"request", "response"}
_MAX_ROWS = 8192
_FILE_BYTES = 32 * 1024 * 1024
_ROLES = ("first", "repeat", "off")
_LIMITS = ["reported_counts_only", "confirm_launch_settings_and_isolation_separately"]

_GUIDANCE = {
    "invalid_arguments": "Run llm-cachecheck doctor --help. Choose --preflight or --expected N for join.",
    "invalid_input": "Check local UTF-8 JSON, file sizes and field types. Keep private inputs unchanged.",
    "invalid_reply": "Use complete, untruncated raw chat replies with a single successful assistant choice.",
    "unverified_attempt": "Check original HTTP outcomes and retries. Repeat from a fresh server, preserving every attempt.",
    "invalid_request": "Use the original greedy, nonstreaming serial chat request with an explicit token limit.",
    "invalid_engine_event": "Export one completed per-request event per attempt. Include measured counts and the original request digest.",
    "invalid_capture": "Check the capture fields and one-based schedule in reference/DOCTOR.md.",
    "missing_cache_count": "Capture raw counts before SDK defaults. For omitted zeros, use join with independent per-request engine records or rerun with verified reporting. Never substitute zero or server-wide totals.",
    "invalid_cache_count": "Check both API counters for nonnegative integers, prompt bounds and agreement. Keep conflicting evidence separate.",
    "missing_usage": "Record prompt and completion token counts in every raw reply.",
    "duplicate_response_id": "Check for a retry, response cache or duplicated export. Keep every attempt and repeat on a fresh isolated server.",
    "incomplete_coverage": "Compare both exports to the planned count. Retain all attempts, including retries. Repeat the session if any are ambiguous.",
    "order_changed": "Check the one-based service execution order against the capture. Repeat with one request in flight.",
    "scope_changed": "Verify run ID, condition and fresh process identity. Isolate each launch and exclude unrelated traffic before collecting.",
    "request_changed": "Compare the exact request, model and reported prompt length. Preserve field order and decoding settings.",
    "fingerprint_changed": "Verify the actual deployment, tokenizer and template on every request.",
    "count_conflict": "API and engine disagree. Check routing, request identity and the meaning of both counters. Do not overwrite either source.",
    "first_not_cold": "Start with a fresh enabled process and no priming or other traffic.",
    "repeat_missed": "Repeat the identical, sufficiently long prompt on the same isolated enabled process. Check eviction and routing.",
    "off_hit": "Verify that the disabled process really has prefix caching off. Check for a shared cache or misrouted request.",
    "private_output_failed": "Choose a new private path on a POSIX filesystem supporting hard links. Existing files are never replaced.",
}


class Hold(ValueError):
    """Only fixed local codes and role names are safe to print."""

    def __init__(self, code, role=None):
        self.code, self.role = code, role


def _require(ok, code):
    if not ok:
        raise Hold(code)


def _report(status, code=0, **fields):
    return dict(schema_version=1, tool_version=__version__, status=status, exit_code=code, **fields)


def _counter(response, role=None):
    """Distinguish a genuinely absent observation from an invalid or conflicting value."""
    try:
        replay._check_trace_attempt(response)
    except replay.InvalidReplay:
        raise Hold("unverified_attempt", role) from None
    usage = response.get("usage")
    if type(usage) is not dict:
        raise Hold("missing_usage", role)
    details = usage.get("prompt_tokens_details")
    times = response.get("timings")
    if ((details is not None and type(details) is not dict)
            or (times is not None and type(times) is not dict)):
        raise Hold("invalid_cache_count", role)
    count = cached_tokens(response)
    if count is None and ((details or {}).get("cached_tokens") is not None
                          or (times or {}).get("cache_n") is not None):
        raise Hold("invalid_cache_count", role)
    return count


def _request(request):
    try:
        trial.validate_request(request)
    except (replay.InvalidReplay, st.InvalidInput):
        raise Hold("invalid_request") from None


def _preflight(request, replies):
    _request(request)
    counts = []
    for role, response in zip(_ROLES, replies):
        count = _counter(response, role)
        if count is None:
            raise Hold("missing_cache_count", role)
        counts.append(count)
    try:
        trial.preflight(request, *replies)
    except replay.InvalidReplay:
        raise Hold("invalid_reply") from None
    except st.InvalidInput as exc:
        reason = str(exc)
        if reason == "unexpected_counter_pattern":
            raise Hold("first_not_cold" if counts[0] else "repeat_missed" if not counts[1] else "off_hit")
        if reason in ("duplicate_response_id", "fingerprint_changed"):
            raise Hold(reason)
        raise Hold("request_changed" if reason == "prompt_length_changed" else "invalid_reply")
    return _report("preflight_passed", cached_tokens=counts,
                   fingerprint_reported=replies[0].get("system_fingerprint") is not None,
                   limitations=_LIMITS,
                   next_step="Restart both sessions before collection. Keep the model, request order and settings fixed.")


def _lines(path, limit):
    _require(Path(path).is_file(), "invalid_input")
    size = 0
    with open(path, "rb") as stream:
        for raw in iter(lambda: stream.readline(limit + 1), b""):
            size += len(raw)
            _require(size <= _FILE_BYTES, "invalid_input")
            yield replay._decode(raw, limit)


def _label(value):
    return replay._label(value) and len(value) <= 256


def _scope(row):
    _require(_label(row["run_id"]) and _label(row["engine_id"])
             and row["condition"] in ("on", "off")
             and replay._integer(row["ordinal"], 1, _MAX_ROWS), "scope_changed")


def _events(rows, expected):
    index = {}
    for row in rows:
        _require(set(row) == _EVENT and _label(row["response_id"]) and _label(row["model"])
                 and replay._is_hash(row["request_sha256"])
                 and replay._integer(row["prompt_tokens"], 1, 2**31 - 1)
                 and replay._integer(row["cached_tokens"], 0, row["prompt_tokens"]),
                 "invalid_engine_event")
        _scope(row)
        rid = row["response_id"]
        _require(rid not in index, "duplicate_response_id")
        _require(len(index) < expected, "incomplete_coverage")
        index[rid] = row
    _require(len(index) == expected, "incomplete_coverage")
    return index


def _reconcile(response, event):
    count = _counter(response)
    actual = event["cached_tokens"]
    _require(response["usage"].get("prompt_tokens") == event["prompt_tokens"], "request_changed")
    if count is not None:
        _require(count == actual, "count_conflict")
        return response, "corroborated"
    # Preserve the captured object and every other usage field. This copy is
    # explicitly labelled as derived and is never presented as a raw API reply.
    usage = response["usage"]
    details = dict(usage.get("prompt_tokens_details") or {}, cached_tokens=actual)
    return dict(response, usage=dict(usage, prompt_tokens_details=details)), "engine_only"


def _write_new(path, lines):
    _require(os.name == "posix" and path != "-", "private_output_failed")
    try:
        with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
            temp = Path(folder) / "joined"
            with open(temp, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
                out.writelines(lines)
            os.link(temp, path)  # Publish the complete file only if the destination is new.
    except (OSError, ValueError):
        raise Hold("private_output_failed") from None


def _join(captures, events, expected, preflight, output=None):
    _require(replay._integer(expected, 1, _MAX_ROWS) and (not preflight or expected == 3),
             "invalid_arguments")
    index = _events(events, expected)
    seen, engines, fingerprints, counts = set(), {}, set(), Counter()
    replies, lines, lengths = [], [], {}
    run, model, previous = None, None, None
    for i, row in enumerate(captures, 1):
        _require(i <= expected, "incomplete_coverage")
        _require(set(row) == _CAPTURE and type(row["response"]) is dict, "invalid_capture")
        _scope(row)
        request, response = row["request"], row["response"]
        _request(request)
        rid = response.get("id")
        _require(_label(rid), "invalid_capture")
        _require(rid not in seen, "duplicate_response_id")
        seen.add(rid)
        _require(rid in index, "incomplete_coverage")
        event = index[rid]
        _require(row["ordinal"] == event["ordinal"] == i, "order_changed")
        arm, engine = row["condition"], row["engine_id"]
        if i == 1:
            run, model, first = row["run_id"], request["model"], request
        _require(row["run_id"] == run and all(row[k] == event[k] for k in _SCOPE), "scope_changed")
        if arm != previous:
            _require(arm not in engines and engine not in engines.values(), "scope_changed")
            engines[arm] = engine
            previous = arm
        _require(engine == engines[arm], "scope_changed")
        _require(request["model"] == model == event["model"]
                 and trial.digest(request) == event["request_sha256"], "request_changed")
        _require(lengths.setdefault(event["request_sha256"], event["prompt_tokens"]) ==
                 event["prompt_tokens"], "request_changed")
        if preflight:
            _require(arm == ("on" if i < 3 else "off"), "scope_changed")
            _require(trial.digest(first) == event["request_sha256"], "request_changed")
        joined, source = _reconcile(response, event)
        try:
            observed = replay._observe(joined, request)
        except replay.InvalidReplay:
            raise Hold("invalid_reply") from None
        fingerprints.add(observed["fingerprint_sha256"])
        _require(len(fingerprints) == 1, "fingerprint_changed")
        _require(arm != "off" or event["cached_tokens"] == 0, "off_hit")
        counts[source] += 1
        counts["positive" if event["cached_tokens"] else "zero"] += 1
        if preflight:
            replies.append(joined)
        if output is not None:
            record = dict(row, response=joined, count_source=source)
            lines.append(replay._encode(record) + b"\n")
    _require(len(seen) == expected, "incomplete_coverage")
    report = _preflight(first, replies) if preflight else _report(
        "joined", limitations=_LIMITS, next_step="Check the trial plan, outcomes and cache exposure separately.")
    report.update(records=expected, corroborated=counts["corroborated"], engine_only=counts["engine_only"],
                  positive=counts["positive"], zero=counts["zero"], private_output=output is not None)
    if output is not None:
        _write_new(output, lines)
    return report


def _demo():
    request = dict(model="example", messages=[dict(role="user", content="Return A")],
                   temperature=0, max_tokens=8)
    captures, events = [], []
    for i, tokens in enumerate((0, 16, 0), 1):
        arm = "on" if i < 3 else "off"
        scope = dict(run_id="demo", engine_id="demo-" + arm, condition=arm, ordinal=i)
        usage = dict(prompt_tokens=24, completion_tokens=1)
        if tokens:
            usage["prompt_tokens_details"] = dict(cached_tokens=tokens)
        response = dict(id="example-%d" % i, model="example", usage=usage, choices=[
            dict(message=dict(role="assistant", content="A"), finish_reason="stop")])
        captures.append(dict(scope, request=request, response=response))
        events.append(dict(scope, response_id=response["id"], request_sha256=trial.digest(request),
                           model="example", prompt_tokens=24, cached_tokens=tokens))
    return _report("demo", source="synthetic", report=_join(captures, events, 3, True))


def _cli(argv):
    parser = replay._Parser(prog="llm-cachecheck doctor", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=replay._Parser)
    commands.add_parser("demo", help="Try a synthetic three-request join offline", allow_abbrev=False)
    pre = commands.add_parser("preflight", help="Check three saved chat replies", allow_abbrev=False)
    for name in ("request", "first", "repeat", "off"):
        pre.add_argument(name)
    join = commands.add_parser("join", help="Check independent per-request engine counts", allow_abbrev=False)
    join.add_argument("captures", help="Raw request and reply envelopes in execution order (JSONL)")
    join.add_argument("events", help="Independent per-request engine observations (JSONL)")
    mode = join.add_mutually_exclusive_group(required=True)
    mode.add_argument("--expected", type=int, action=replay._Once, help="Predeclared number of requests")
    mode.add_argument("--preflight", action="store_true", help="Require a cold, repeated and disabled request")
    join.add_argument("--out", action=replay._Once, help="New private joined JSONL file on POSIX")
    if not argv:
        return _report("guidance", python_version=".".join(map(str, sys.version_info[:3])),
                       private_output_supported=os.name == "posix",
                       next_step="Run llm-cachecheck doctor demo offline. For your server, save three raw replies to one fixed request on isolated fresh processes, twice with caching enabled then once disabled.",
                       check="llm-cachecheck doctor preflight request.json first.json repeat.json off.json")
    _require(argv.count("--preflight") <= 1, "invalid_arguments")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo()
    if args.command == "preflight":
        return _preflight(replay._read(args.request, replay.REPLY_BYTES),
                          [replay._read(path, replay.REPLY_BYTES)
                           for path in (args.first, args.repeat, args.off)])
    return _join(_lines(args.captures, 2 * replay.REPLY_BYTES),
                 _lines(args.events, 8192), 3 if args.preflight else args.expected,
                 args.preflight, args.out)


def main(argv=None):
    try:
        report = _cli(sys.argv[1:] if argv is None else list(argv))
    except Hold as exc:
        report = _report("inconclusive", 2, reasons=[exc.code], next_step=_GUIDANCE[exc.code])
        if exc.role:
            report["position"] = exc.role
    except (replay.InvalidReplay, st.InvalidInput) as exc:
        code = str(exc)
        if code not in _GUIDANCE:
            code = "invalid_arguments" if code == "duplicate_option" else "invalid_input"
        report = _report("inconclusive", 2, reasons=[code], next_step=_GUIDANCE[code])
    except RequestError:
        report = _report("inconclusive", 2, reasons=["invalid_reply"], next_step=_GUIDANCE["invalid_reply"])
    except (OSError, ValueError, TypeError, OverflowError, KeyError, RecursionError):
        report = _report("inconclusive", 2, reasons=["invalid_input"], next_step=_GUIDANCE["invalid_input"])
    print(json.dumps(report, sort_keys=True))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
