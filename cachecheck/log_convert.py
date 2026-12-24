#!/usr/bin/env python3
"""Turn a private LiteLLM request log into a trace for llm-cachecheck-replay import.

Works offline and sends nothing. Every request in the trace is the body that
LiteLLM handed to its HTTP client, and every answer is the one it got back. If
the log does not hold them, the command stops. It never fills in a missing part.
See CONVERT.md in the CacheCheck repository.
"""

from contextlib import contextmanager
import hashlib
from itertools import count
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

if __package__:
    from . import __version__, replay
else:
    from cachecheck import __version__
    import replay


LOG_BYTES = 16 * replay.TRACE_BYTES
# Providers whose logged body was compared with the body a server received. In the stored
# logs both also keep the id of the server's reply, so the two ids of a row can be compared.
PROVIDERS = ("openai", "hosted_vllm")
REDACTED = "redacted-by-litellm"

_require = replay._require


def _payload(record):
    """Return LiteLLM's payload, or name the reason why this row has no sent body."""
    attributes = record.get("attributes")
    _require("resourceSpans" not in record and not (
        isinstance(attributes, dict) and any(k.startswith("gen_ai.") for k in attributes)),
        "opentelemetry_spans_lose_request_parts")
    # The standard payload on its own, as many LiteLLM integrations store it.
    _require(not {"call_type", "model_parameters"} <= set(record), "sent_body_not_recorded")
    payload = record.get("standard_logging_object")
    _require(isinstance(payload, dict) and "call_type" in payload, "unrecognized_log_format")
    return payload


def _check_call(record, payload):
    """One completed chat call that LiteLLM sent once, as far as the log shows."""
    _require(payload["call_type"] in ("completion", "acompletion"), "not_a_chat_completion")
    _require(payload.get("status") == "success", "failed_call")
    _require(payload.get("cache_hit") in (None, False), "answer_from_litellm_cache")
    for key in ("attempted_retries", "attempted_fallbacks"):
        _require(record.get(key) in (None, 0), "retried_call")
    _require(record.get("attempts") in (None, 1), "retried_call")
    _require(not payload.get("stream"), "streamed_call")
    _require(payload.get("custom_llm_provider") in PROVIDERS, "provider_not_tested")
    body, answer = record.get("sent_body"), record.get("answer")
    _require(REDACTED not in json.dumps([body, answer]), "content_redacted")
    _require(isinstance(body, dict), "sent_body_not_recorded")
    _require(isinstance(answer, str), "answer_not_recorded")
    _require(not body.get("stream"), "streamed_call")


def _body(record, payload):
    body = dict(record["sent_body"])
    if payload["custom_llm_provider"] == "openai" and "extra_body" in body:
        # The OpenAI client adds these fields to the body, over equal names.
        extra = body.pop("extra_body")
        _require(extra is None or isinstance(extra, dict), "invalid_data")
        body.update(extra or {})
    return body


@contextmanager
def _at_line(number):
    """Like replay._at_position, for a line of the log instead of a request."""
    try:
        with replay._at_position(number):
            yield
    except replay.InvalidReplay as error:
        error.line, error.position = number, None
        raise


def reply_identity(reply):
    """The id, the time and the answer of a reply, however its JSON text was written.

    Not the id alone. It can be a short number, as in the replies of Ollama 0.32.6, and then two
    replies of the same second can have the same one by chance.
    """
    # An empty field, null and a missing field are the same. A value of another type stays as it is.
    def called(call):
        if not isinstance(call, dict):
            return call
        function = call.get("function")
        if isinstance(function, dict):
            function = [function.get(name) or None for name in ("name", "arguments")]
        return [call.get("id"), function]

    def answer(choice):
        if not isinstance(choice, dict):
            return choice
        message = choice.get("message")
        if isinstance(message, dict):
            calls = message.get("tool_calls") or None
            message = [message.get(name) or None for name in ("content", "reasoning", "reasoning_content")]
            message.append(list(map(called, calls)) if isinstance(calls, list) else calls)
        return [choice.get("finish_reason") or None, message]

    answers = reply.get("choices")
    if isinstance(answers, list):
        answers = list(map(answer, answers))
    return json.dumps([reply.get("id"), reply.get("created"), answers], sort_keys=True)


def _digest(answer):
    if not isinstance(answer, str):     # a row of another session may have none
        return False
    try:
        answer = reply_identity(replay._object(answer))
    except (ValueError, RecursionError, OverflowError):
        pass                            # then compare the text
    return hashlib.sha256(answer.encode("utf-8")).digest()


def _rows(stream, session, others):
    """Yield (line number, session id, record, payload) for one session, in log order.

    The answers of the other sessions go into the set `others`, as digests.
    """
    size, chosen, kinds = 0, session, set()
    for number in count(1):
        with _at_line(number):
            line = stream.readline(replay.TRACE_BYTES + 1)
            size += len(line)
            _require(size <= LOG_BYTES, "log_too_large")
            if not line:
                return
            record = replay._decode(line, replay.TRACE_BYTES)
            payload = _payload(record)
            # LiteLLM fills session_id only when request correlation is on.
            # Otherwise the caller's session id is in trace_id.
            own, trace = payload.get("session_id"), payload.get("trace_id")
            name = own or trace
            _require(replay._label(name), "missing_session_id")
            chosen = name if chosen is None else chosen
            if name != chosen:
                _require(session is not None, "mixed_sessions")
                _require(trace != chosen, "ambiguous_session")
                others.add(_digest(record.get("answer")))
                continue
            kinds.add(bool(own))
            _require(len(kinds) == 1, "ambiguous_session")
            _check_call(record, payload)
            # The next step writes numbers again, so check the digits here.
            replay._check_request_precision('{"request":%s}' % line.decode("utf-8"))
        yield number, name, record, payload


def _convert(path, session, expected):
    _require(Path(path).is_file(), "expected_regular_file")
    trace, end, no_retry_seen, mine, others = [], None, True, {}, set()
    providers, servers = set(), set()
    with open(path, "rb") as stream:
        for number, name, record, payload in _rows(stream, session, others):
            position = len(trace) + 1
            with replay._at_position(position):
                _require(position <= expected, "more_calls_than_expected")
                start, stop = payload.get("startTime"), payload.get("endTime")
                _require(all(type(t) in (int, float) for t in (start, stop)) and start <= stop,
                         "invalid_times")
                _require(end is None or end <= start, "calls_overlap_or_out_of_order")
                end = stop
                # The client below LiteLLM can repeat a call unseen, unless max_retries is 0.
                no_retry_seen = (no_retry_seen and replay._integer(record.get("attempts"), 1, 1)
                                 and replay._integer(record.get("max_retries"), 0, 0))
                trace.append(dict(session_id=name, position=position,
                                  request=_body(record, payload),
                                  response=replay._object(record["answer"])))
            with _at_line(number):
                server = record.get("server")
                _require(server is None or isinstance(server, str) and server, "invalid_data")
                providers.add(payload["custom_llm_provider"])
                servers.add(server)
                _require(len(providers) == 1 and len(servers - {None}) <= 1, "mixed_servers")
                ids = payload.get("id"), trace[-1]["response"].get("id")
                _require(ids[0] == ids[1] or not all(isinstance(i, str) and i for i in ids),
                         "answer_of_another_call")
            mine[_digest(record["answer"])] = number
    _require(trace, "session_not_found")
    _require(len(trace) == expected, "fewer_calls_than_expected")
    for digest, number in mine.items():
        with _at_line(number):
            _require(digest not in others, "reply_in_two_sessions")
    return trace, no_retry_seen, None not in servers


def _replay_import(trace, expected, target, history):
    """Run the replay import check through the argument parser of replay.py.

    An options object built here would lack any option that replay.py adds later.
    """
    trace = str(trace)
    words = ["import", "./" + trace if trace.startswith("-") else trace,
             "--expected", str(expected), "--target", str(target)]
    if history is not None:
        words += ["--history", history]
    return replay._cli(words)


def _write(trace, args):
    """Keep the new file only if the replay import accepts it."""
    try:
        out = open(args.out, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    except FileExistsError:
        raise replay.InvalidReplay("output_file_exists") from None
    known = os.fstat(out.fileno())
    try:
        with out:
            out.writelines(replay._encode(row) + b"\n" for row in trace)
        return _replay_import(args.out, args.expected, args.target, args.history)
    except BaseException:
        # Another program can have put its own file there while the check ran.
        if os.path.lexists(args.out) and os.path.samestat(os.lstat(args.out), known):
            os.unlink(args.out)
        raise


def _command(args):
    if not __package__:
        words = ["python3", str(Path(__file__).resolve().with_name("replay.py"))]
    elif shutil.which("llm-cachecheck-replay"):
        words = ["llm-cachecheck-replay"]
    else:       # started by its path, from an environment that is not active
        words = [sys.executable, "-m", "llm_cachecheck.replay"]
    path = os.path.abspath(args.out)
    words += ["import", path, "--expected", str(args.expected), "--target", str(args.target),
              "--out", os.path.splitext(path)[0] + "-plan.json"]
    if args.history:
        words += ["--history", args.history]
    return " ".join(map(shlex.quote, words))


def _cli(argv):
    parser = replay._Parser(prog="llm-cachecheck convert", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("log", help="private JSONL log written by the RequestLog callback")
    parser.add_argument("--session", action=replay._Once,
                        help="session id to convert, needed if the log holds more than one")
    parser.add_argument("--expected", type=int, action=replay._Once, required=True,
                        help="number of model calls in the session, from your own run record")
    parser.add_argument("--target", type=int, action=replay._Once, required=True,
                        help="first request after the restart, numbered from 1")
    parser.add_argument("--history", choices=("append-only", "transformed"), action=replay._Once,
                        help="passed to the import check (default append-only)")
    parser.add_argument("--out", action=replay._Once, required=True, help="new private trace file")
    args = parser.parse_args(argv)
    _require(2 <= args.target <= args.expected <= replay.MAX_REQUESTS,
             "invalid_target_or_request_count")
    _require(args.out != "-", "private_output_required")
    trace, no_retry_seen, one_server = _convert(args.log, args.session, args.expected)
    checked = _write(trace, args)
    return dict(status="trace_written", exit_code=0, requests=len(trace),
                import_status=checked["status"], history_status=checked["history_status"],
                hidden_retries="none_seen" if no_retry_seen else "possible",
                servers="one" if one_server else "not_recorded"), _command(args)


def main(argv=None):
    command = None
    try:
        result, command = _cli(argv)
    except replay.InvalidReplay as error:
        result = dict(status="refused", exit_code=2, reason=str(error))
        for where in ("line", "position"):
            if getattr(error, where, None) is not None:
                result[where] = getattr(error, where)
    except (ValueError, TypeError, RecursionError, OverflowError):
        result = dict(status="refused", exit_code=2, reason="invalid_data")
    except OSError:
        result = dict(status="refused", exit_code=2, reason="file_error")
    result.update(schema_version=1, tool_version=__version__)
    print(json.dumps(result, sort_keys=True))
    if command:
        print("Next: " + command)
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
