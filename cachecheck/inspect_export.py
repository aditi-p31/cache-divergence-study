"""Check an Inspect AI sample offline and optionally write a private replay plan."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import __version__, doctor, replay
else:
    from cachecheck import __version__
    import doctor
    import replay

_require = replay._require
_GUIDANCE = {
    "inspect_not_installed": "Run this command in a virtual environment with inspect-ai installed. See INSPECT.md.",
    "invalid_inspect_log": "Use a complete local Inspect .eval or .json log with a compatible Inspect reader.",
    "invalid_log_file": "Use a local .eval or .json file up to 64 MiB.",
    "invalid_archive": "Check that the .eval archive is complete, unique and within the size limits in INSPECT.md.",
    "chunked_log": "Use Inspect to save a complete native JSON copy of the log, then verify against a server ledger.",
    "invalid_call_refs": "Check the original raw message pool and indices. Recapture missing or conflicting calls.",
    "missing_attachment": "Use the complete original log with attachments intact.",
    "redacted_call": "Keep private originals locally. Redacted requests cannot establish replay equivalence.",
    "output_mismatch": "Compare Inspect's event summary and the raw reply before replaying this sample.",
    "model_mismatch": "Check the recorded model and provider route. This importer requires the original model name.",
    "ambiguous_or_missing_sample": "Check the original sample ID and epoch. Select exactly one sample.",
    "missing_raw_call": "Recapture with --log-model-api. Preserve all raw request and response bodies privately.",
    "unfinished_log": "Check the run status. Record a new successful evaluation without invalidation.",
    "unfinished_sample": "Choose a completed sample without errors or limits.",
    "cached_response": "Repeat with Inspect response caching disabled so every call reaches the server.",
    "non_agent_call": "Capture a single agent session without helper, scoring or utility model calls.",
    "overlapping_calls": "Capture one ordered session with a single request in flight.",
    "call_count_mismatch": "Compare the complete model event sequence with an independent count of server attempts.",
    "missing_request_id": "Supply an ordered server ledger with --ledger or recapture with request IDs enabled.",
    "ledger_mismatch": "Check the full ledger, original request order, response IDs and HTTP statuses. Keep every attempt.",
    "unsupported_headers": "Inspect routing and request overrides. Only the Inspect correlation header can be discarded.",
    "history_answer_changed": "Check the saved answer and the next request, including tool argument formatting. See INSPECT.md.",
    "compact_requires_append_only": "Use the ordinary plan for verified transformed histories.",
    "private_output_failed": "Choose a new file in a private, writable local directory on POSIX.",
    "invalid_arguments": "Use llm-cachecheck inspect import --help. Supply the independent count and restart position.",
}
for _reason in ("model_retried", "sample_retried", "retry_or_invalid_attempt", "unsuccessful_request"):
    _GUIDANCE[_reason] = "Retain failed attempts separately. Repeat from a fresh server without retries."


def _native(args, folder, report):
    # Use the official reader in its own process. Never use a URL, the user's
    # config directory, credentials or third-party stdout as a data channel.
    path = Path(args.log).resolve()
    _require(path.is_file() and path.suffix in (".eval", ".json"), "invalid_log_file")
    config = dict(path=str(path), sample_id=args.sample_id, epoch=args.epoch, expected=args.expected)
    (folder / "input.json").write_bytes(replay._encode(config))
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(HOME=str(folder), TMPDIR=str(folder), USERPROFILE=str(folder), TEMP=str(folder),
               TMP=str(folder), DO_NOT_TRACK="1", HF_HUB_OFFLINE="1")
    child = subprocess.run([sys.executable, "-IB", str(Path(__file__).with_name("inspect_reader.py").resolve())],
                           env=env, cwd=folder, timeout=90, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _require(child.returncode == 0, "invalid_inspect_log")
    meta = replay._read(folder / "summary.json", 1024)
    for key in ("model_calls", "raw_calls", "position"):
        if key in meta and type(meta[key]) is int:
            report[key] = meta[key]
    if "reason" in meta:
        raise replay.InvalidReplay(meta["reason"])
    return folder / "calls.jsonl"


def _wire(ledger, position, request, response):
    line = ledger.readline(replay.COMPACT_ROW_BYTES + 1)
    _require(line, "ledger_mismatch")
    row = replay._decode(line, replay.COMPACT_ROW_BYTES)
    _require(set(row) == {"position", "request", "status_code", "response_id"}
             and replay._integer(row["position"], position, position)
             and replay._integer(row["status_code"], 200, 200)
             and row["response_id"] == response.get("id"), "ledger_mismatch")
    replay._check_request_precision(line)
    wire = row["request"]
    # The SDK may reorder outer options. Do not reorder nested fields such as
    # tool arguments and schemas, where order can affect the prompt.
    _require(isinstance(wire, dict) and wire.keys() == request.keys()
             and all(replay._encode(wire[k]) == replay._encode(v) for k, v in request.items()),
             "ledger_mismatch")
    return wire


def _request(record):
    request = dict(record["request"])
    if "extra_headers" in request:
        headers = request.pop("extra_headers")
        _require(isinstance(headers, dict) and set(headers) <= {"x-irid"}
                 and all(replay._label(v) for v in headers.values()), "unsupported_headers")
    # The OpenAI SDK logs these two omitted arguments as null.
    for field in ("tools", "tool_choice"):
        if request.get(field) is None:
            request.pop(field, None)
    return request


def _trace(source, dest, expected, ledger_path):
    attempts = set()
    if ledger_path is not None:
        _require(Path(ledger_path).is_file(), "ledger_mismatch")
    ledger_context = open(ledger_path, "rb") if ledger_path is not None else nullcontext()
    with open(source, "rb") as calls, open(dest, "xb") as output, ledger_context as ledger:
        for i in range(1, expected + 1):
            with replay._at_position(i):
                line = calls.readline(replay.COMPACT_ROW_BYTES + 1)
                _require(line, "call_count_mismatch")
                record = replay._decode(line, replay.COMPACT_ROW_BYTES)
                request = _request(record)
                response, attempt = record["response"], record["request_id"]
                _require(isinstance(response, dict), "invalid_response")
                if attempt is None:
                    _require(ledger is not None, "missing_request_id")
                else:
                    _require(replay._label(attempt) and attempt not in attempts, "invalid_request_id")
                    attempts.add(attempt)
                if ledger is not None:
                    request = _wire(ledger, i, request, response)
                row = dict(position=i, session_id="sample", request=request, response=response)
                output.write(replay._encode(row) + b"\n")
        _require(not calls.read(1), "call_count_mismatch")
        _require(ledger is None or not ledger.read(1), "ledger_mismatch")
    return len(attempts)


def _convert(args, report):
    _require(2 <= args.target <= args.expected <= replay.MAX_REQUESTS
             and args.epoch > 0 and replay._label(args.sample_id), "invalid_arguments")
    _require(not args.compact or args.history == "append-only", "compact_requires_append_only")
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        calls = _native(args, folder, report)
        trace = folder / "trace.jsonl"
        ids = _trace(calls, trace, args.expected, args.ledger)
        plan = replay._trace_plan(trace, args.expected, args.target, args.history, compact=args.compact)
        data = replay._encode(plan) + b"\n"
        _require(len(data) <= replay.PLAN_BYTES, "plan_too_large")
        if args.out is not None:
            doctor._write_new(args.out, [data])
    return dict(status="plan_written" if args.out is not None else "valid_sample", exit_code=0,
                requests=args.expected, target=args.target, plan_schema_version=plan["schema_version"],
                history_status="append_only" if args.history == "append-only" else "unverified",
                request_ids=ids, wire_ledger_checked=args.ledger is not None,
                limitations=["recorded_calls_only", "independent_server_coverage_required"])


def _cli(argv, report):
    parser = replay._Parser(prog="llm-cachecheck-inspect", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("import", help="Check a local .eval or .json log", allow_abbrev=False)
    cmd.add_argument("log", help="Private local Inspect log")
    for flag, typ, help_text in (
            ("--sample-id", str, "Original sample ID"),
            ("--epoch", int, "Original one-based epoch"),
            ("--expected", int, "Independent count of HTTP attempts for the sample"),
            ("--target", int, "First request after restart, numbered from one")):
        cmd.add_argument(flag, type=typ, action=replay._Once, required=True, help=help_text)
    cmd.add_argument("--history", choices=["append-only", "transformed"], action=replay._Once)
    cmd.add_argument("--compact", action="store_true", help="Store only appended messages in a v2 plan")
    cmd.add_argument("--ledger", action=replay._Once, help="Independent server request ledger in JSONL")
    cmd.add_argument("--out", action=replay._Once, help="New private plan on POSIX. Omit to check only.")
    args = parser.parse_args(argv)
    _require(argv.count("--compact") <= 1, "invalid_arguments")
    args.history = args.history or "append-only"
    return _convert(args, report)


def main(argv=None):
    report = dict(schema_version=1, tool_version=__version__)
    try:
        report.update(_cli(list(sys.argv[1:] if argv is None else argv), report))
    except (replay.InvalidReplay, doctor.Hold) as exc:
        reason = exc.code if isinstance(exc, doctor.Hold) else str(exc)
        if getattr(exc, "position", None) is not None:
            report["position"] = exc.position
    except subprocess.TimeoutExpired:
        reason = "reader_timeout"
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError, replay.RequestError):
        reason = "invalid_input"
    if "status" not in report:
        report.update(status="inconclusive", exit_code=2, reason=reason,
                      next_step=_GUIDANCE.get(reason, "Check the original sample, raw replies and replay limits in INSPECT.md."))
    print(json.dumps(report, sort_keys=True))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
