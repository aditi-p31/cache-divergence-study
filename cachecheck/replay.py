"""Replay fixed chat requests on fresh local servers, then compare receipts offline."""

import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import http.client
from itertools import count
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile

if __package__:
    from . import inspect_compare
    from . import (__version__, RequestError, cached_tokens, check_completion,
                   check_completion_counts, consistent_timings)
else:
    import inspect_compare
    from cachecheck import (__version__, RequestError, cached_tokens, check_completion,
                            check_completion_counts, consistent_timings)


PLAN_BYTES = 8 * 1024 * 1024
TRACE_BYTES = 2 * PLAN_BYTES
COMPACT_TRACE_BYTES = 256 * 1024 * 1024
COMPACT_ROW_BYTES = 8 * 1024 * 1024
REPLY_BYTES = 2 * 1024 * 1024
RECEIPT_BYTES = 256 * 1024
MAX_REQUESTS = 128
MAX_TOKENS = 16384
ARMS = ("warm", "cold")


class InvalidReplay(ValueError):
    """Only fixed reason codes can reach the report."""

    position = None


def _require(ok, reason):
    if not ok:
        raise InvalidReplay(reason)


def _encode(obj):
    # Preserve field order, including function parameter order inside the prompt.
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _sha(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _label(value):
    return isinstance(value, str) and value.isprintable() and bool(value) and value.strip() == value


def _object(text):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), "duplicate_field")
        return result

    def number(token):
        # Rounding a nonzero temperature to 0 would admit a non-greedy trace.
        value = float(token)
        _require(value or not re.search("[1-9]", token.lower().split("e")[0]), "number_underflow")
        return value

    def integer(token):
        # Bound conversion work on interpreters without an integer digit limit.
        _require(len(token) <= 128, "integer_too_long")
        return int(token)

    obj = json.loads(text, object_pairs_hook=unique, parse_float=number, parse_int=integer)
    _encode(obj)  # Also reject invalid Unicode and numbers that overflowed to infinity.
    _require(isinstance(obj, dict), "expected_json_object")
    return obj


def _decode(raw, limit):
    _require(len(raw) <= limit, "input_too_large")
    return _object(raw.decode("utf-8"))


def _read(path, limit, *, replay_plan=False):
    _require(Path(path).is_file(), "expected_regular_file")
    with open(path, "rb") as stream:
        raw = stream.read(limit + 1)
    obj = _decode(raw, limit)
    if replay_plan and obj.get("schema_version") == 2:
        # Check original digits before normalizing or verifying reconstructed hashes.
        _check_request_precision(raw, field="templates")
    return obj


def _function_name(fn):
    _require(isinstance(fn, dict) and _label(fn.get("name"))
             and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", fn["name"]), "invalid_function")
    return fn["name"]


def _tools(body):
    """Only function descriptions. No server tools, transport options or remote schemas."""
    if "tools" not in body:
        _require("tool_choice" not in body and "parallel_tool_calls" not in body,
                 "unexpected_tool_options")
        return set()
    tools = body["tools"]
    _require(isinstance(tools, list) and 1 <= len(tools) <= 128, "invalid_tools")
    names = set()
    for tool in tools:
        _require(isinstance(tool, dict) and set(tool) == {"type", "function"}
                 and tool["type"] == "function", "invalid_tool")
        fn = tool["function"]
        name = _function_name(fn)
        params = fn.get("parameters", {})
        _require(name not in names and set(fn) <= {"name", "description", "parameters", "strict"}
                 and isinstance(fn.get("description", ""), str)
                 and type(fn.get("strict", False)) is bool and isinstance(params, dict),
                 "invalid_tool")
        _check_schema_refs(params)
        names.add(name)
    choice = body.get("tool_choice", "auto")
    _require(type(body.get("parallel_tool_calls", True)) is bool
             and (choice in ("auto", "none", "required")
                  or any(choice == {"type": "function", "function": {"name": n}} for n in names)),
             "invalid_tool_options")
    return names


def _check_schema_refs(obj):
    if isinstance(obj, dict):
        _require(not any(k in obj for k in ("$ref", "$dynamicRef", "$recursiveRef")),
                 "schema_references_unsupported")
        for value in obj.values():
            _check_schema_refs(value)
    elif isinstance(obj, list):
        for value in obj:
            _check_schema_refs(value)


def _assistant(msg):
    """Return call IDs for local linkage, and content for ID-independent comparison."""
    _require(isinstance(msg, dict) and msg.get("role") == "assistant"
             and all(msg.get(k) is None for k in ("audio", "function_call", "refusal")),
             "invalid_assistant")
    # Opaque extensions can carry generated text or actions that we cannot compare.
    _require(set(msg) <= {"role", "content", "name", "tool_calls", "reasoning", "reasoning_content",
                          "audio", "function_call", "refusal", "annotations", "status", "error",
                          "incomplete_details", "input_truncated", "delta"}
             and msg.get("annotations") in (None, [])
             and (msg.get("name") is None or _label(msg["name"])), "unsupported_assistant_field")
    content = msg.get("content")
    reasoning, alternate = msg.get("reasoning"), msg.get("reasoning_content")
    _require(all(v is None or isinstance(v, str) for v in (content, reasoning, alternate))
             and not (reasoning and alternate and reasoning != alternate), "invalid_assistant")
    calls = msg.get("tool_calls")
    calls = [] if calls is None else calls
    _require(isinstance(calls, list) and (calls or (content and content.strip())),
             "empty_or_invalid_answer")
    ids, functions = {}, []
    for call in calls:
        _require(isinstance(call, dict) and set(call) == {"id", "type", "function"}
                 and call["type"] == "function" and _label(call["id"])
                 and call["id"] not in ids, "invalid_tool_call")
        fn = call["function"]
        name = _function_name(fn)
        _require(set(fn) == {"name", "arguments"} and isinstance(fn["arguments"], str),
                 "invalid_tool_arguments")
        _object(fn["arguments"])
        ids[call["id"]] = name
        functions.append((name, fn["arguments"]))
    return ids, (msg.get("name"), content or "", reasoning or alternate or "", functions)


def _history(messages):
    _require(isinstance(messages, list) and messages, "invalid_messages")
    pending, previous = {}, None
    for msg in messages:
        _require(isinstance(msg, dict), "invalid_message")
        role = msg.get("role")
        fields = {"role", "content", "name"}
        _require(_label(msg.get("name", "anonymous")), "invalid_message_name")
        if role == "tool":
            fields.add("tool_call_id")
            call_id = msg.get("tool_call_id")
            _require(_label(call_id) and call_id in pending
                     and msg.get("name", pending[call_id]) == pending[call_id]
                     and isinstance(msg.get("content"), str), "invalid_tool_result")
            del pending[call_id]
        else:
            _require(not pending, "missing_tool_result")
            if role == "assistant":
                _require(previous in ("user", "tool"), "invalid_assistant_position")
                fields.update(("tool_calls", "reasoning", "reasoning_content",
                               "refusal", "function_call", "audio", "annotations"))
                pending, _ = _assistant(msg)
            else:
                _require(role in ("system", "developer", "user")
                         and isinstance(msg.get("content"), str) and msg["content"].strip(),
                         "invalid_message")
        _require(set(msg) <= fields, "unsupported_message_field")
        previous = role
    _require(not pending, "missing_tool_result")
    _require(role in ("user", "tool"), "expected_user_or_tool_prompt")


def _limit(body):
    return body.get("max_tokens", body.get("max_completion_tokens"))


def _request(body):
    allowed = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens",
               "stream", "n", "seed", "tools", "tool_choice", "parallel_tool_calls",
               "cache_prompt", "top_p", "presence_penalty", "frequency_penalty", "stop",
               "response_format", "chat_template_kwargs"}
    _require(isinstance(body, dict) and set(body) <= allowed and _label(body.get("model")),
             "unsupported_request")
    if "chat_template_kwargs" in body:
        options = body["chat_template_kwargs"]
        _require(type(options) is dict and set(options) == {"enable_thinking"}
                 and type(options["enable_thinking"]) is bool, "unsupported_template_options")
    _require(body.get("stream", False) is False and body.get("cache_prompt", True) is True
             and _integer(body.get("n", 1), 1, 1) and type(body.get("temperature")) in (int, float)
             and body["temperature"] == 0 and _integer(body.get("seed", 0), -2**63, 2**63 - 1),
             "unsupported_decoding")
    _require(("max_tokens" in body) != ("max_completion_tokens" in body)
             and _integer(_limit(body), 1, MAX_TOKENS), "invalid_token_limit")
    for field, default in (("top_p", 1), ("presence_penalty", 0), ("frequency_penalty", 0)):
        value = body.get(field, default)
        _require(type(value) in (int, float) and value == default, "unsupported_decoding")
    stop = body.get("stop")
    if stop is not None:
        stops = [stop] if isinstance(stop, str) else stop
        _require(isinstance(stops, list) and 1 <= len(stops) <= 4
                 and all(isinstance(s, str) and s for s in stops), "invalid_stop")
    _require(body.get("response_format", {"type": "text"}) in
             ({"type": "text"}, {"type": "json_object"}), "unsupported_response_format")
    _history(body.get("messages"))
    _tools(body)


def _answer(choice, body):
    _require(isinstance(choice, dict) and _integer(choice.get("index", 0), 0, 0),
             "invalid_choice")
    _require(choice.get("truncated", False) is False and choice.get("text") is None,
             "invalid_choice")
    msg = choice.get("message")
    calls, answer = _assistant(msg)
    check_completion(choice, msg)
    finish = "tool_calls" if calls else "stop"
    _require(choice.get("finish_reason") == finish, "incomplete_or_inconsistent_finish")
    selected = body.get("tool_choice", "auto")
    if calls:
        allowed = _tools(body)
        _require(selected != "none" and set(calls.values()) <= allowed
                 and (body.get("parallel_tool_calls", True) or len(calls) == 1)
                 and (not isinstance(selected, dict)
                      or set(calls.values()) == {selected["function"]["name"]}),
                 "unexpected_tool_call")
    else:
        _require(selected in ("none", "auto"), "missing_tool_call")
        if body.get("response_format") == {"type": "json_object"}:
            _object(msg["content"])
    return _sha([finish, answer])


def _plan(obj):
    if _integer(obj.get("schema_version"), 2, 2):
        _require(set(obj) == {"schema_version", "target", "templates", "requests",
                              "baseline", "expanded_sha256"}, "invalid_plan_schema")
        _require(_compact_digest(obj) == obj["expanded_sha256"], "expanded_digest_mismatch")
        return obj
    _require(set(obj) in ({"schema_version", "target", "requests"},
                          {"schema_version", "target", "requests", "baseline"})
             and _integer(obj["schema_version"], 1, 1), "invalid_plan_schema")
    requests = obj["requests"]
    _require(isinstance(requests, list) and 2 <= len(requests) <= MAX_REQUESTS
             and _integer(obj["target"], 2, len(requests)), "invalid_target_or_request_count")
    for body in requests:
        _request(body)
        _require(body["model"] == requests[0]["model"], "mixed_models")
    if "baseline" in obj:
        choices = obj["baseline"]
        _require(isinstance(choices, list) and len(choices) == len(requests),
                 "incomplete_baseline")
        for choice, body in zip(choices, requests):
            _answer(choice, body)
    return obj


def _endpoint(value):
    match = re.fullmatch(r"http://(127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})(?:/v1)?/?", value)
    _require(match and int(match[2]) <= 65535, "expected_loopback_base_url")
    return match[1].strip("[]"), int(match[2])


def _post(endpoint, request, timeout=120):
    # A direct numeric loopback connection. No redirects, proxy environment or retries.
    conn = http.client.HTTPConnection(*endpoint, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=_encode(request),
                     headers={"Content-Type": "application/json", "Accept": "application/json"})
        response = conn.getresponse()
        _require(response.status == 200, "http_error")
        _require(response.getheader("Content-Encoding", "identity").lower() == "identity",
                 "encoded_response")
        raw = response.read(REPLY_BYTES + 1)
        length = response.getheader("Content-Length")
        _require(length is None or (length == str(len(raw)) and not response.chunked),
                 "invalid_response_length")
        return _decode(raw, REPLY_BYTES)
    finally:
        conn.close()


def _checked_answer(response, body):
    _require(isinstance(response, dict), "invalid_response")
    _require(response.get("truncated", False) is False, "truncated_response")
    _check_trace_attempt(response)
    check_completion(response)
    choices = response.get("choices")
    _require(response.get("object", "chat.completion") == "chat.completion"
             and isinstance(choices, list) and len(choices) == 1, "expected_single_completion")
    answer = _answer(choices[0], body)
    fp = response.get("system_fingerprint")
    _require(response.get("model") == body["model"] and (fp is None or _label(fp)),
             "invalid_serving_identity")
    _require(_label(response.get("id")), "missing_response_id")
    return answer


def _usage(response, body, *, archived=False):
    """Historical cache counts may be missing. Fresh replay always requires them."""
    usage = response.get("usage")
    _require(isinstance(usage, dict), "missing_usage")
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cached = cached_tokens(response)
    if archived and cached is None:
        for data, key in ((usage.get("prompt_tokens_details"), "cached_tokens"),
                          (response.get("timings"), "cache_n")):
            _require(data is None or (isinstance(data, dict) and data.get(key) is None),
                     "invalid_or_missing_cache_count")
    _counts(prompt, completion, cached, body, allow_unknown=archived)
    check_completion_counts(usage)
    _require(consistent_timings(response), "inconsistent_timings")
    total = prompt + completion
    _require(_integer(usage.get("total_tokens", total), total, total), "inconsistent_usage")
    for key in ("prompt_tokens_details", "completion_tokens_details"):
        audio = (usage.get(key) or {}).get("audio_tokens")
        _require(audio is None or _integer(audio, 0, 0), "unexpected_audio")
    return prompt, completion, cached


def _observe(response, body):
    answer = _checked_answer(response, body)
    prompt, completion, cached = _usage(response, body)
    return dict(request_sha256=_sha(body), response_id_sha256=_sha(response["id"]),
                fingerprint_sha256=_sha(response.get("system_fingerprint")), answer_sha256=answer,
                prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached)


def _counts(prompt, completion, cached, body, *, allow_unknown=False):
    _require(_integer(prompt, 1, 2**31 - 1) and _integer(completion, 1, _limit(body)),
             "invalid_token_counts")
    _require((allow_unknown and cached is None) or _integer(cached, 0, prompt),
             "invalid_or_missing_cache_count")


@contextmanager
def _at_position(position):
    """Never put user-controlled values, paths or exception text in trace diagnostics."""
    try:
        yield
        return
    except InvalidReplay as error:
        error.position = position
        raise
    except RequestError:
        reason = "invalid_completion"
    except (ValueError, TypeError, RecursionError, OverflowError):
        reason = "invalid_data"
    error = InvalidReplay(reason)
    error.position = position
    raise error


def _check_extension(previous, recorded, current):
    """Check archived inputs against each other, never against a generated replay."""
    prior = previous["messages"]
    messages = current["messages"]
    n = len(prior)
    _require(len(messages) >= n + 2 and _encode(messages[:n]) == _encode(prior),
             "history_prefix_changed")
    _check_append(recorded, messages[n:])


def _check_append(recorded, appended):
    _require(len(appended) >= 2 and appended[0]["role"] == "assistant"
             and all(m["role"] != "assistant" for m in appended[1:]),
             "unmatched_assistant_turn")
    # Ignore inert response metadata, but require the *ordered* original call IDs.
    # This is stricter than comparing newly generated replies across fresh runs.
    ids, answer = _assistant(recorded["message"])
    copied_ids, copied_answer = _assistant(appended[0])
    _require(list(ids) == list(copied_ids) and answer == copied_answer,
             "history_answer_changed")


class _FloatToken(str):
    """Distinguish original JSON numbers from strings in an already checked trace."""


def _check_request_precision(line, *, field="request"):
    # The normal decoder has validated all numbers and ruled out underflow.
    # Inspect original digits only for values that will be sent to the server.
    pending = [json.loads(line, parse_float=_FloatToken).get(field)]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, _FloatToken):
            value = float(item)
            _require(not value or Decimal(item) == Decimal(str(value)),
                     "request_number_precision_loss")


def _check_trace_attempt(response):
    # _checked_answer already requires status "completed" when supplied.
    # A successful final choice can still mask a retry that warmed the cache.
    for key in ("status_code", "http_status"):
        _require(_integer(response.get(key, 200), 200, 200), "invalid_http_status")
    for key in ("retry", "retried", "is_retry"):
        _require(response.get(key, False) is False, "retry_or_invalid_attempt")
    for key in ("retries", "retry_count", "num_retries"):
        _require(_integer(response.get(key, 0), 0, 0), "retry_or_invalid_attempt")
    for key in ("attempt", "attempts", "attempt_count", "attempt_number", "num_attempts"):
        _require(_integer(response.get(key, 1), 1, 1), "retry_or_invalid_attempt")


def _bodies(plan):
    """Yield complete requests without retaining the expanded conversation."""
    if plan["schema_version"] == 1:
        yield from plan["requests"]
        return
    messages = []
    for turn in plan["requests"]:
        # Replacing an existing key preserves its position. A new list also keeps
        # previously emitted bodies unchanged even when the caller retains them.
        messages = messages + turn["append"]
        yield dict(plan["templates"][turn["template"]], messages=messages)


def _compact_digest(plan):
    """Validate and hash the equivalent v1 import without materializing it."""
    turns, templates, choices = plan["requests"], plan["templates"], plan["baseline"]
    _require(type(turns) is list and 2 <= len(turns) <= MAX_REQUESTS
             and _integer(plan["target"], 2, len(turns)), "invalid_target_or_request_count")
    _require(type(choices) is list and len(choices) == len(turns), "incomplete_baseline")
    _require(type(templates) is list and 1 <= len(templates) <= len(turns)
             and all(type(t) is dict and "messages" in t and t["messages"] is None
                     for t in templates), "invalid_templates")
    used = set()
    for i, turn in enumerate(turns, 1):
        with _at_position(i):
            _require(type(turn) is dict and set(turn) == {"template", "append", "request_sha256"}
                     and _integer(turn["template"], 0, len(templates) - 1)
                     and type(turn["append"]) is list and turn["append"]
                     and _is_hash(turn["request_sha256"]), "invalid_compact_turn")
            used.add(turn["template"])
    _require(len(used) == len(templates), "unused_template")

    # Match _encode on an imported v1 plan, including its field order.
    digest = hashlib.sha256(b'{"schema_version":1,"target":' + _encode(plan["target"])
                            + b',"requests":[')
    remaining = COMPACT_TRACE_BYTES
    for i, body in enumerate(_bodies(plan), 1):
        with _at_position(i):
            encoded = _encode(body)
            _require(len(encoded) <= COMPACT_ROW_BYTES, "request_too_large")
            remaining -= len(encoded)
            _require(remaining >= 0, "expanded_requests_too_large")
            turn = turns[i - 1]
            _require(hashlib.sha256(encoded).hexdigest() == turn["request_sha256"],
                     "request_digest_mismatch")
            _request(body)
            if i == 1:
                model = body["model"]
            else:
                _require(body["model"] == model, "mixed_models")
                _check_append(choices[i - 2], turn["append"])
                digest.update(b",")
            _require(len(_encode(choices[i - 1])) <= REPLY_BYTES, "response_too_large")
            _answer(choices[i - 1], body)
            digest.update(encoded)
    digest.update(b'],"baseline":')
    digest.update(_encode(choices))
    digest.update(b"}")
    return digest.hexdigest()


def _trace_plan(path, expected, target, history, *, compact=False):
    _require(2 <= target <= expected <= MAX_REQUESTS, "invalid_target_or_request_count")
    _require(not compact or history == "append-only", "compact_requires_append_only")
    _require(Path(path).is_file(), "expected_regular_file")
    requests, choices, seen = [], [], set()
    templates, indexes = [], {}
    retained, previous = 0, None
    remaining = COMPACT_TRACE_BYTES if compact else TRACE_BYTES
    row_limit = COMPACT_ROW_BYTES if compact else TRACE_BYTES
    with open(path, "rb") as stream:
        for position in range(1, expected + 1):
            with _at_position(position):
                line = stream.readline(min(remaining, row_limit) + 1)
                _require(line, "incomplete_trace")
                remaining -= len(line)
                _require(remaining >= 0, "trace_too_large")
                _require(len(line) <= row_limit, "trace_record_too_large")
                _require(line.strip(), "blank_trace_record")
                record = _decode(line, row_limit)
                _require(set(record) == {"session_id", "position", "request", "response"}
                         and _label(record["session_id"]), "invalid_trace_record")
                _require(_integer(record["position"], position, position),
                         "unexpected_position")
                body, response = record["request"], record["response"]
                _request(body)
                _check_request_precision(line)
                if position == 1:
                    session = record["session_id"]
                else:
                    _require(record["session_id"] == session, "mixed_sessions")
                    _require(body["model"] == previous["model"], "mixed_models")
                    if history == "append-only":
                        _check_extension(previous, choices[-1], body)
                _require(len(_encode(response)) <= REPLY_BYTES, "response_too_large")
                _checked_answer(response, body)
                if response.get("usage") is not None or response.get("timings") is not None:
                    _usage(response, body, archived=True)
                if position == 1:
                    fingerprint = response.get("system_fingerprint")
                _require(response.get("system_fingerprint") == fingerprint, "fingerprint_changed")
                identifier = _sha(response["id"]) if compact else response["id"]
                _require(identifier not in seen, "duplicate_response_id")
                seen.add(identifier)
                choice = response["choices"][0]
                if compact:
                    # Intern only byte-identical settings, preserving tool parameter
                    # order, nested field types and the location of messages itself.
                    template = dict(body, messages=None)
                    key = _encode(template)
                    if key not in indexes:
                        indexes[key] = len(templates)
                        templates.append(template)
                        retained += len(key)
                    offset = len(previous["messages"]) if previous else 0
                    turn = dict(template=indexes[key], append=body["messages"][offset:],
                                request_sha256=_sha(body))
                    retained += len(_encode(turn)) + len(_encode(choice))
                    _require(retained <= PLAN_BYTES, "plan_too_large")
                    requests.append(turn)
                else:
                    requests.append(body)
                choices.append(choice)
                previous = body
        with _at_position(expected + 1):
            _require(not stream.read(1), "extra_trace_record")
    if compact:
        plan = dict(schema_version=2, target=target, templates=templates,
                    requests=requests, baseline=choices)
        plan["expanded_sha256"] = _compact_digest(plan)
        _require(len(_encode(plan)) + 1 <= PLAN_BYTES, "plan_too_large")
        return plan
    return dict(schema_version=1, target=target, requests=requests, baseline=choices)


def _inspect_plan(args):
    """The same plan from an Inspect AI log. Inspect keeps the count, so nobody has to know it."""
    if __package__:
        from . import inspect_session
    else:
        import inspect_session
    with tempfile.TemporaryDirectory() as folder:
        trace = os.path.join(folder, "trace.jsonl")
        with open(trace, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            found = inspect_session.write_trace(args.trace, out, args.sample_id, args.epoch)
        _require(args.expected in (None, found), "unexpected_number_of_requests")
        if found < 2:
            raise inspect_compare.Problem("This sample has one request. A replay needs two or more.")
        if not args.compact:
            _trace_plan(trace, found, 2, "transformed")     # check the ordinary trace before asking for a target
        if args.target is None or not 2 <= args.target <= found:
            raise inspect_compare.Problem("This sample has %d requests. Add --target with the first request after the "
                                         "restart, from 2 to %d." % (found, found))
        try:
            history = args.history or "append-only"
            return _trace_plan(trace, found, args.target, history, compact=args.compact), history
        except InvalidReplay as error:
            # Inspect writes tool arguments again in its own style. The requests are still the ones that were sent.
            if args.history or args.compact or str(error) not in (
                    "history_answer_changed", "history_prefix_changed", "unmatched_assistant_turn"):
                raise
            return _trace_plan(trace, found, args.target, "transformed"), "transformed"


def _inspect_next_step(reason):
    if __package__:
        from .inspect_session import NEXT
    else:
        from inspect_session import NEXT
    return NEXT.get(reason)


def _import_trace(args):
    if inspect_compare.is_log(args.trace) or args.trace.endswith(".eval"):
        plan, history = _inspect_plan(args)
    else:
        _require(args.expected is not None and args.target is not None
                 and args.sample_id is None and args.epoch is None, "invalid_arguments")
        history = args.history or "append-only"
        plan = _trace_plan(args.trace, args.expected, args.target, history, compact=args.compact)
    encoded = _encode(plan) + b"\n"
    _require(len(encoded) <= PLAN_BYTES, "plan_too_large")
    if args.out is not None:
        _require(args.out != "-", "private_output_required")
        with open(args.out, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            out.write(encoded)
    result = dict(status="valid_trace" if args.out is None else "plan_written", exit_code=0,
                  requests=len(plan["requests"]), target=plan["target"], has_baseline=True,
                  history_status="append_only" if history == "append-only" else "unverified")
    if args.expected is None:
        result["next_step"] = ("Stop your server. Then: llm-cachecheck replay run-all PLAN --out-dir RESULT --base-url "
                               "http://127.0.0.1:PORT/v1 --start \"COMMAND\"" if args.out is not None else
                               "Add --out plan.json to save the plan.")
    if args.compact:
        result["plan_schema_version"] = 2
    return result


def _start(plan, arm):
    return 1 if arm == "warm" else plan["target"]


def _exposure(arm, position, target, cached):
    if position == 1 or (arm == "cold" and position == target):
        _require(cached == 0, "expected_cold_start")
    elif position == target:
        _require(cached > 0, "no_hit_at_warm_target")


def _collect(plan, arm, endpoint, post=None):
    if post is None:
        post = _post
    rows, ids = [], set()
    start = _start(plan, arm)
    for pos, body in enumerate(_bodies(plan), 1):
        if pos < start:
            continue
        row = _observe(post(endpoint, body), body)
        _exposure(arm, pos, plan["target"], row["cached_tokens"])
        _require(row["response_id_sha256"] not in ids, "duplicate_response_id")
        ids.add(row["response_id_sha256"])
        _require(not rows or rows[0]["fingerprint_sha256"] == row["fingerprint_sha256"],
                 "fingerprint_changed")
        rows.append(row)
    receipt = dict(schema_version=1, tool_version=__version__, plan_sha256=_sha(plan),
                   arm=arm, run_id=secrets.token_hex(16), observations=rows)
    receipt["receipt_sha256"] = _sha(receipt)
    return receipt


def _checked_rows(receipt, plan, plan_sha):
    header = dict(receipt)
    checksum = header.pop("receipt_sha256", None)
    _require(checksum == _sha(header), "receipt_digest_mismatch")
    _require(set(header) == {"schema_version", "tool_version", "plan_sha256", "arm", "run_id",
                             "observations"}
             and _integer(header["schema_version"], 1, 1)
             and header["tool_version"] == __version__ and header["arm"] in ARMS
             and isinstance(header["run_id"], str) and re.fullmatch("[0-9a-f]{32}", header["run_id"]),
             "invalid_receipt")
    _require(header["plan_sha256"] == plan_sha, "plan_changed")
    arm, rows = header["arm"], header["observations"]
    start = _start(plan, arm)
    _require(isinstance(rows, list) and len(rows) == len(plan["requests"]) - start + 1,
             "incomplete_run")
    hashes = ("request_sha256", "response_id_sha256", "fingerprint_sha256", "answer_sha256")
    ids = set()
    for pos, row in enumerate(rows, start):
        body = plan["requests"][pos - 1]
        if plan["schema_version"] == 2:
            # _compact_digest already verified the complete request. Only its
            # token limit and digest are needed here, even across 32 receipts.
            expected = body["request_sha256"]
            body = plan["templates"][body["template"]]
        else:
            expected = _sha(body)
        _require(isinstance(row, dict)
                 and set(row) == {*hashes, "prompt_tokens", "completion_tokens", "cached_tokens"}
                 and all(_is_hash(row[k]) for k in hashes) and row["request_sha256"] == expected,
                 "invalid_observation")
        _counts(row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"], body)
        _exposure(arm, pos, plan["target"], row["cached_tokens"])
        _require(row["response_id_sha256"] not in ids, "duplicate_response_id")
        ids.add(row["response_id_sha256"])
    return rows


def _comparison(plan, receipts):
    """Return a public verdict and the private evidence needed for prefix checks."""
    plan_sha = _sha(plan)
    n, target = len(plan["requests"]), plan["target"]
    seen, response_ids, fingerprints = set(), set(), set()
    counts = dict.fromkeys(ARMS, 0)
    reference, signatures = {}, []
    for receipt in receipts:
        rows = _checked_rows(receipt, plan, plan_sha)
        signatures.append(receipt["receipt_sha256"])
        _require(receipt["run_id"] not in seen, "duplicate_run")
        seen.add(receipt["run_id"])
        arm = receipt["arm"]
        counts[arm] += 1
        for pos, row in enumerate(rows, _start(plan, arm)):
            _require(row["response_id_sha256"] not in response_ids, "duplicate_response_id")
            response_ids.add(row["response_id_sha256"])
            fingerprints.add(row["fingerprint_sha256"])
            _require(len(fingerprints) == 1, "fingerprint_changed")
            repeat = reference.setdefault((arm, pos), row)
            _require(all(repeat[k] == row[k] for k in
                         ("answer_sha256", "prompt_tokens", "completion_tokens", "cached_tokens")),
                     "unstable_repeats")
    _require(2 <= counts["warm"] == counts["cold"] <= 16, "need_balanced_repeats")
    first, drift = None, None
    for pos, body in enumerate(_bodies(plan), 1):
        warm = reference["warm", pos]
        if "baseline" in plan:
            expected = _answer(plan["baseline"][pos - 1], body)
            if warm["answer_sha256"] != expected and drift is None:
                drift = pos
        if pos >= target:
            cold = reference["cold", pos]
            _require(warm["prompt_tokens"] == cold["prompt_tokens"], "prompt_length_changed")
            if cold["answer_sha256"] != warm["answer_sha256"] and first is None:
                first = pos
    summary = dict(schema_version=1, tool_version=__version__,
                   target=target, requests=n, compared_requests=n - target + 1,
                   repeats_per_arm=counts["warm"],
                   fingerprint_status="unavailable" if _sha(None) in fingerprints else "consistent",
                   warm_target_cached_tokens=reference["warm", target]["cached_tokens"],
                   cold_target_cached_tokens=reference["cold", target]["cached_tokens"],
                   target_prompt_tokens=reference["warm", target]["prompt_tokens"])
    if drift is not None:
        report = dict(summary, status="inconclusive", exit_code=2, reason="control_changed",
                      baseline_status="mismatch", first_control_difference=drift)
    else:
        report = dict(summary, status="difference" if first else "agreement", exit_code=int(bool(first)),
                      baseline_status="matched" if "baseline" in plan else "unverified",
                      first_difference=first)
    return report, dict(runs=seen, responses=response_ids, fingerprints=fingerprints,
                        reference=reference, signatures=sorted(signatures))


def _compare(plan, receipts):
    return _comparison(plan, receipts)[0]


def _receipts(paths):
    _require(4 <= len(paths) <= 32, "need_balanced_repeats")
    return (_read(path, RECEIPT_BYTES) for path in paths)


def _verify_history(plan):
    _require("baseline" in plan, "missing_baseline")
    if plan["schema_version"] == 1:  # Version 2 always checks this during validation.
        requests = plan["requests"]
        for i in range(1, len(requests)):
            with _at_position(i + 1):
                _check_extension(requests[i - 1], plan["baseline"][i - 1], requests[i])


def _prefix(plan, end):
    """Remove only later requests. Retain every warm-up and the original restart."""
    prefix = dict(plan, requests=plan["requests"][:end], baseline=plan["baseline"][:end])
    if plan["schema_version"] == 2:
        # A discarded turn might be the only user of a template.
        used = sorted({turn["template"] for turn in prefix["requests"]})
        indices = {old: new for new, old in enumerate(used)}
        prefix["templates"] = [plan["templates"][i] for i in used]
        prefix["requests"] = [dict(turn, template=indices[turn["template"]])
                              for turn in prefix["requests"]]
        prefix["expanded_sha256"] = _compact_digest(prefix)
    return prefix


def _verify_prefix(candidate, reruns, result, original):
    """Check fresh observations against both arms of the complete experiment."""
    repeated, new = _comparison(candidate, _receipts(reruns))
    _require(original["runs"].isdisjoint(new["runs"]), "duplicate_run")
    _require(original["responses"].isdisjoint(new["responses"]), "duplicate_response_id")
    _require(original["fingerprints"] == new["fingerprints"], "fingerprint_changed")
    _require(repeated["repeats_per_arm"] == result["repeats_per_arm"], "repeat_count_changed")
    _require(repeated["baseline_status"] == "matched", "control_changed")
    first_changed = None
    for (arm, pos), row in new["reference"].items():
        prior = original["reference"][arm, pos]
        with _at_position(pos):
            _require(row["request_sha256"] == prior["request_sha256"], "request_digest_mismatch")
            _require(row["prompt_tokens"] == prior["prompt_tokens"], "prompt_length_changed")
            _require(row["cached_tokens"] == prior["cached_tokens"], "cache_exposure_changed")
            if row["answer_sha256"] != prior["answer_sha256"]:
                if first_changed is None or pos < first_changed:
                    first_changed = pos
            else:
                _require(row["completion_tokens"] == prior["completion_tokens"],
                         "completion_count_changed")
    if first_changed is not None:
        return dict(result, status="not_reproduced", exit_code=1,
                    first_changed_answer=first_changed,
                    candidate_first_difference=repeated["first_difference"])
    _require(repeated["first_difference"] == result["first_difference"], "difference_changed")
    return dict(result, status="reproduced", exit_code=0)


def _trim(plan, args):
    _verify_history(plan)
    source, original = _comparison(plan, _receipts(args.receipts))
    _require(source["baseline_status"] == "matched", "control_changed")
    _require(source["status"] == "difference", "no_difference")
    _require(not args.require_fingerprint or source["fingerprint_status"] == "consistent",
             "missing_fingerprint")
    end = source["first_difference"]
    _require(end < source["requests"], "no_shorter_prefix")
    candidate = _prefix(plan, end)
    result = dict(source_requests=source["requests"], requests=end, target=plan["target"],
                  first_difference=end, repeats_per_arm=source["repeats_per_arm"],
                  fingerprint_status=source["fingerprint_status"], baseline_status="matched")
    manifest = dict(result, schema_version=1, tool_version=__version__,
                    source_plan_sha256=_sha(plan), receipt_sha256=original["signatures"],
                    candidate_plan_sha256=_sha(candidate))
    files = {"source.json": _encode(manifest) + b"\n", "plan.json": _encode(candidate) + b"\n"}
    _require(len(files["plan.json"]) <= PLAN_BYTES, "plan_too_large")
    if args.command == "trim":
        _require(args.out != "-", "private_output_required")
        folder = Path(args.out)
        folder.mkdir(mode=0o700)
        for name, data in files.items():
            with open(folder / name, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
                out.write(data)
        return dict(result, status="candidate_written", exit_code=0)
    # Re-derive the candidate. Never trust a user-supplied manifest or plan to
    # describe how the original comparison was shortened.
    for name, expected in files.items():
        path = Path(args.candidate) / name
        _require(path.is_file(), "missing_trim_file")
        with path.open("rb") as stream:
            _require(stream.read(len(expected) + 1) == expected, "trim_file_changed")
    return _verify_prefix(candidate, args.reruns, result, original)


REASONS = {
    "control_changed": "this server does not give the recorded answers. The first other one is to request %s",
    "unstable_repeats": "two equal runs gave different answers or token counts",
    "no_hit_at_warm_target": "the server did not use its cache at the restart point. Is prompt caching on?",
    "expected_cold_start": "the cache was not empty at the start",
    "invalid_or_missing_cache_count": "the server does not report cached tokens. vLLM needs "
                                      "--enable-prompt-tokens-details, SGLang --enable-cache-report",
    "file_or_transport_error": "a request failed. See the server log",
}


def _run_all(args):
    """Four fresh servers for each plan: warm, cold, cold, warm. Then the comparison."""
    if __package__:
        from .fresh_server import FreshServer, ServerProblem, say, split_command
        from .repeat import counted, server_counts
    else:
        from fresh_server import FreshServer, ServerProblem, say, split_command
        from repeat import counted, server_counts
    endpoint = _endpoint(args.base_url)
    for name in ("timeout", "start_timeout"):
        _require(getattr(args, name) is None or 0 < getattr(args, name) < 1e6, "invalid_arguments")
    plans = [_plan(_read(path, PLAN_BYTES, replay_plan=True)) for path in args.plans]
    folder = Path(args.out_dir)
    folder.mkdir(mode=0o700, parents=True)

    def post(endpoint, body):
        before = server_counts(args.base_url, 10)
        reply = _post(endpoint, body, args.timeout or 600)
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if before and isinstance(usage, dict) and usage.get("prompt_tokens_details") is None:
            # Old vLLM versions leave a count of zero out. Their own counters still show it.
            cached = counted(args.base_url, before, usage.get("prompt_tokens"), 10)
            if cached is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": cached}
        return reply

    results = []
    for number, plan in enumerate(plans, 1):
        receipts, title = [], "conversation %d of %d" % (number, len(plans))
        try:
            for turn, arm in enumerate(("warm", "cold", "cold", "warm"), 1):
                name = "%d-%d-%s" % (number, turn, arm)
                with FreshServer(split_command(args.start), *endpoint, str(folder / (name + ".server.log")),
                                 args.start_timeout or 900) as server:
                    say("%s, run %d of 4 (%s): server ready after %.0f s" % (title, turn, arm, server.seconds))
                    receipts.append(_collect(plan, arm, endpoint, post))
                with open(folder / (name + ".json"), "xb",
                          opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
                    out.write(_encode(receipts[-1]) + b"\n")
            result = _compare(plan, receipts)
        except InvalidReplay as error:
            result = dict(status="inconclusive", exit_code=2, reason=str(error))
        except RequestError:
            result = dict(status="inconclusive", exit_code=2, reason="invalid_data")
        except ServerProblem as error:
            say(str(error))
            result = dict(status="inconclusive", exit_code=2, reason="server_problem")
        except (OSError, http.client.HTTPException):
            result = dict(status="inconclusive", exit_code=2, reason="file_or_transport_error")
        result["conversation"] = number
        results.append(result)
        if result["exit_code"] == 2:
            words = REASONS.get(result["reason"], result["reason"])
            say("%s: no verdict, %s" % (title, words % result["first_control_difference"] if "%s" in words else words))
        elif result["exit_code"]:
            say("%s: the answer to request %d changed after the restart" % (title, result["first_difference"]))
        else:
            count = result["compared_requests"]
            say("%s: %s after the restart matched" % (title, "all %d answers" % count if count > 1 else "the answer"))
        if result.get("reason") == "server_problem":
            break
    codes = [r["exit_code"] for r in results]
    code = 1 if 1 in codes else max(codes)
    return dict(status=("agreement", "difference", "inconclusive")[code], exit_code=code,
                conversations=len(plans), changed=codes.count(1), matched=codes.count(0),
                no_verdict=len(plans) - codes.count(0) - codes.count(1), results=results)


def _demo():
    def choice(text):
        return dict(index=0, finish_reason="stop", message=dict(role="assistant", content=text))

    messages = [dict(role="user", content="Which season follows winter?")]
    answers = [choice("Spring."), choice("Summer.")]
    requests = [dict(model="synthetic", temperature=0, max_tokens=16, messages=messages),
                dict(model="synthetic", temperature=0, max_tokens=16,
                     messages=messages + [answers[0]["message"], dict(role="user", content="And next?")])]
    plan = _plan(dict(schema_version=1, requests=requests, target=2, baseline=answers))

    sequence = count()

    def respond(arm, body):
        first = body is requests[0]
        answer = answers[0] if first else answers[1] if arm == "warm" else choice("Autumn.")
        usage = dict(prompt_tokens=12 if first else 24, completion_tokens=3,
                     prompt_tokens_details=dict(cached_tokens=12 if not first and arm == "warm" else 0))
        return dict(id="demo-%d" % next(sequence), model="synthetic", choices=[answer], usage=usage)

    receipts = [_collect(plan, arm, arm, post=respond) for arm in ("warm", "cold", "cold", "warm")]
    report = _compare(plan, receipts)
    _require(report["exit_code"] == 1 and report["first_difference"] == 2, "demo_failed")
    return dict(source="synthetic", status="demo", exit_code=0, report=report)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InvalidReplay("invalid_arguments")


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        _require(getattr(namespace, self.dest) is None, "duplicate_option")
        setattr(namespace, self.dest, True if self.nargs == 0 else values)


def _cli(argv):
    parser = _Parser(prog="llm-cachecheck replay", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="exercise a synthetic comparison offline")
    trace = commands.add_parser("import", help="make a plan from an Inspect AI log or a file of saved requests",
                                allow_abbrev=False)
    trace.add_argument("trace", help="Inspect log, or a private JSONL file with one session in request order")
    trace.add_argument("--target", type=int, action=_Once,
                       help="first request after the restart, numbered from 1")
    trace.add_argument("--sample-id", action=_Once, help="Inspect log only: the sample, if there is more than one")
    trace.add_argument("--epoch", type=int, action=_Once, help="Inspect log only: the epoch (default 1)")
    trace.add_argument("--expected", type=int, action=_Once,
                       help="number of requests in the session. Needed for a JSONL file")
    trace.add_argument("--history", choices=("append-only", "transformed"), action=_Once,
                       help="require append-only history (default) or leave continuity unverified")
    trace.add_argument("--compact", action=_Once, nargs=0,
                       help="store an append-only session as a compact version 2 plan")
    trace.add_argument("--out", action=_Once, help="new private plan file, omit to check only")
    validate = commands.add_parser("validate", help="check a plan offline", allow_abbrev=False)
    validate.add_argument("plan")
    validate.add_argument("--history", choices=("append-only",), action=_Once,
                          help="also check prior messages against the archived baseline")
    run = commands.add_parser("run", help="send one arm to a fresh isolated local server",
                              allow_abbrev=False)
    run.add_argument("plan")
    run.add_argument("--arm", choices=ARMS, action=_Once, required=True)
    run.add_argument("--base-url", action=_Once, required=True,
                     help="http://127.0.0.1:PORT/v1 or http://[::1]:PORT/v1")
    run.add_argument("--out", action=_Once, required=True, help="new private receipt file")
    every = commands.add_parser("run-all", help="start and stop your server for each run, then compare",
                                allow_abbrev=False)
    every.add_argument("plans", nargs="+", metavar="plan", help="one or more plan files")
    every.add_argument("--start", action=_Once, required=True, metavar="COMMAND",
                       help="command that starts your server with prompt caching on")
    every.add_argument("--base-url", action=_Once, required=True,
                       help="http://127.0.0.1:PORT/v1 or http://[::1]:PORT/v1")
    every.add_argument("--out-dir", action=_Once, required=True, help="new private folder for results and server logs")
    every.add_argument("--timeout", type=float, action=_Once, help="seconds for one answer (default 600)")
    every.add_argument("--start-timeout", type=float, action=_Once,
                       help="seconds for the start of the server (default 900)")
    compare = commands.add_parser("compare", help="check two or more receipts per arm offline")
    compare.add_argument("plan")
    compare.add_argument("receipts", nargs="+")
    trim = commands.add_parser("trim", help="keep the prefix through the first difference",
                               allow_abbrev=False)
    verify = commands.add_parser("verify-trim", help="check fresh prefix runs against the full replay",
                                 allow_abbrev=False)
    for command in (trim, verify):
        command.add_argument("plan", help="original full plan with an append-only history and baseline")
        command.add_argument("receipts", nargs="+", help="all original warm and cold receipts")
        command.add_argument("--require-fingerprint", action=_Once, nargs=0,
                             help="hold if the server omitted its fingerprint")
    trim.add_argument("--out", action=_Once, required=True,
                      help="new private directory for plan.json and source.json")
    verify.add_argument("--candidate", action=_Once, required=True,
                        help="directory created by trim")
    verify.add_argument("--reruns", action=_Once, nargs="+", required=True,
                        help="all new warm and cold receipts for the shorter plan")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo()
    if args.command == "import":
        return _import_trace(args)
    if args.command == "run-all":
        return _run_all(args)
    plan = _plan(_read(args.plan, PLAN_BYTES, replay_plan=True))
    if args.command == "compare":
        return _compare(plan, _receipts(args.receipts))
    if args.command in ("trim", "verify-trim"):
        return _trim(plan, args)
    if args.command == "validate":
        result = dict(status="valid_plan", exit_code=0, requests=len(plan["requests"]),
                      target=plan["target"], has_baseline="baseline" in plan)
        if plan["schema_version"] == 2:
            result.update(plan_schema_version=2, history_status="append_only")
        elif args.history == "append-only":
            _verify_history(plan)
            result["history_status"] = "append_only"
        return result
    endpoint = _endpoint(args.base_url)
    # Reserve the output before making even one request. Failed runs leave no usable receipt.
    with open(args.out, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        receipt = _collect(plan, args.arm, endpoint)
        out.write(_encode(receipt) + b"\n")
    rows = receipt["observations"]
    return dict(status="recorded", exit_code=0, arm=args.arm, requests=len(rows),
                target=plan["target"],
                target_cached_tokens=rows[plan["target"] - _start(plan, args.arm)]["cached_tokens"])


START = """Would your agent answer differently after a server restart? Three steps:

  1. Make a plan from a saved session. --target is the first request after the restart:
       llm-cachecheck replay import run.eval --target 3 --out plan.json     an Inspect AI log
       llm-cachecheck record --help                                         or record your own app
  2. Check the plan. Nothing is sent:
       llm-cachecheck replay validate plan.json
  3. Stop your server. This starts it four times and compares the answers:
       llm-cachecheck replay run-all plan.json --out-dir result \\
           --base-url http://127.0.0.1:8080/v1 --start "llama-server -m model.gguf --port 8080"

No session at hand?  llm-cachecheck replay demo
All options of a step:  llm-cachecheck replay import --help
Exit code: 0 the answers matched, 1 an answer changed, 2 no result. Add --json for a script.
Guide: https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPLAY.md"""

PLAIN = {
    "expected_regular_file": "A file is missing. Check its name and folder.",
    "file_or_transport_error": "A file could not be read or written, or a request failed. A new file must not exist yet.",
    "invalid_arguments": "Something is missing or does not fit in this command.",
    "invalid_data": "This file does not have the expected form.",
}


def _words(result):
    """The same result as the JSON, as sentences."""
    status, lines = result["status"], []
    if status == "demo":
        found = result["report"]
        lines = ["An invented session with %d requests, sent once to a server that kept running and once to one that"
                 % found["requests"], "restarted before request %d. No server was used." % found["target"], "",
                 "The answer to request %d changed after the restart." % found["first_difference"], "",
                 "Try it with your own session:  llm-cachecheck replay"]
    elif status in ("valid_trace", "plan_written", "valid_plan"):
        lines = ["%s %d requests, restart before request %d." % (
            "Plan saved." if status == "plan_written" else "This works as a plan.", result["requests"], result["target"])]
        if result.get("history_status") == "unverified":
            lines.append("The saved answers and the later requests do not match exactly. The requests are still the ones "
                         "that were sent.")
        if status == "valid_plan":
            lines.append("Next: stop your server, then start step 3 of  llm-cachecheck replay")
    elif status == "candidate_written":
        lines = ["Saved a shorter plan with %d of %d requests. Run it on fresh servers before verifying it."
                 % (result["requests"], result["source_requests"])]
    elif status == "reproduced":
        lines = ["The shorter plan reproduced the first difference at request %d." % result["first_difference"]]
    elif status == "not_reproduced":
        lines = ["The shorter run did not reproduce the original answers. The first change was at request %d."
                 % result["first_changed_answer"]]
    elif status == "recorded":
        lines = ["Saved the %s run: %d requests." % (result["arm"], result["requests"])]
    elif status in ("agreement", "difference") and "conversations" in result:
        lines = ["%d of %d sessions changed after the restart." % (result["changed"], result["conversations"])]
    elif status in ("agreement", "difference"):
        lines = ["The answer to request %d changed after the restart." % result["first_difference"]
                 if result["exit_code"] else "Every answer after the restart matched."]
    else:
        reason = result.get("reason")
        if reason and reason != "choose_from_log":
            words = PLAIN.get(reason) or REASONS.get(reason) or reason.replace("_", " ")
            if "%s" in words:
                words = words % result.get("first_control_difference")
            where = " (request %d)" % result["position"] if "position" in result else ""
            lines = ["NO RESULT. %s%s" % (words[:1].upper() + words[1:], where)]
        else:
            lines = [] if "next_step" in result else ["NO RESULT."]
    if "next_step" in result:
        lines.append(result["next_step"])
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv or not sys.stdout.isatty()
    argv = [a for a in argv if a != "--json"]
    if argv in (["--help"], ["-h"]):
        print(START)
        return 0
    try:
        result = _cli(argv)
    except InvalidReplay as error:
        result = dict(status="inconclusive", exit_code=2, reason=str(error))
        if error.position is not None:
            result["position"] = error.position
        next_step = _inspect_next_step(str(error))
        if next_step:
            result["next_step"] = next_step
    except inspect_compare.Problem as error:
        result = dict(status="inconclusive", exit_code=2, reason="choose_from_log", next_step=str(error))
    except (ValueError, TypeError, RecursionError, OverflowError, RequestError):
        result = dict(status="inconclusive", exit_code=2, reason="invalid_data")
    except (OSError, http.client.HTTPException):
        result = dict(status="inconclusive", exit_code=2, reason="file_or_transport_error")
    if result.get("reason") == "invalid_arguments" and argv and argv[0].endswith((".json", ".eval")):
        result["next_step"] = "Say what to do with this file: import a log, or validate a plan."
    result.update(schema_version=1, tool_version=__version__)
    print(json.dumps(result, sort_keys=True) if as_json else _words(result))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
