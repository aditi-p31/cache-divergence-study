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


def _read(path, limit):
    _require(Path(path).is_file(), "expected_regular_file")
    with open(path, "rb") as stream:
        return _decode(stream.read(limit + 1), limit)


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
    _require(messages[n]["role"] == "assistant"
             and all(m["role"] != "assistant" for m in messages[n + 1:]),
             "unmatched_assistant_turn")
    # Ignore inert response metadata, but require the *ordered* original call IDs.
    # This is stricter than comparing newly generated replies across fresh runs.
    ids, answer = _assistant(recorded["message"])
    copied_ids, copied_answer = _assistant(messages[n])
    _require(list(ids) == list(copied_ids) and answer == copied_answer,
             "history_answer_changed")


class _FloatToken(str):
    """Distinguish original JSON numbers from strings in an already checked trace."""


def _check_request_precision(line):
    # The normal decoder has validated all numbers and ruled out underflow.
    # Inspect original digits only for values that will be sent to the server.
    pending = [json.loads(line, parse_float=_FloatToken)["request"]]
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


def _trace_plan(path, expected, target, history):
    _require(2 <= target <= expected <= MAX_REQUESTS, "invalid_target_or_request_count")
    _require(Path(path).is_file(), "expected_regular_file")
    requests, choices, seen = [], [], set()
    remaining = TRACE_BYTES
    with open(path, "rb") as stream:
        for position in range(1, expected + 1):
            with _at_position(position):
                line = stream.readline(remaining + 1)
                _require(line, "incomplete_trace")
                remaining -= len(line)
                _require(remaining >= 0, "trace_too_large")
                _require(line.strip(), "blank_trace_record")
                record = _decode(line, TRACE_BYTES)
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
                    _require(body["model"] == requests[0]["model"], "mixed_models")
                    if history == "append-only":
                        _check_extension(requests[-1], choices[-1], body)
                _require(len(_encode(response)) <= REPLY_BYTES, "response_too_large")
                _checked_answer(response, body)
                _check_trace_attempt(response)
                if response.get("usage") is not None or response.get("timings") is not None:
                    _usage(response, body, archived=True)
                if position == 1:
                    fingerprint = response.get("system_fingerprint")
                _require(response.get("system_fingerprint") == fingerprint, "fingerprint_changed")
                _require(response["id"] not in seen, "duplicate_response_id")
                seen.add(response["id"])
                requests.append(body)
                choices.append(response["choices"][0])
        with _at_position(expected + 1):
            _require(not stream.read(1), "extra_trace_record")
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
        _trace_plan(trace, found, 2, "transformed")     # say first if this sample cannot be used at all
        if args.target is None or not 2 <= args.target <= found:
            raise inspect_compare.Problem("This sample has %d requests. Add --target with the first request after the "
                                         "restart, from 2 to %d." % (found, found))
        try:
            return _trace_plan(trace, found, args.target, args.history or "append-only"), args.history or "append-only"
        except InvalidReplay as error:
            # Inspect writes tool arguments again in its own style. The requests are still the ones that were sent.
            if args.history or str(error) not in ("history_answer_changed", "history_prefix_changed",
                                                  "unmatched_assistant_turn"):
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
        plan = _trace_plan(args.trace, args.expected, args.target, history)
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
    for pos in range(_start(plan, arm), len(plan["requests"]) + 1):
        body = plan["requests"][pos - 1]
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
        _require(isinstance(row, dict)
                 and set(row) == {*hashes, "prompt_tokens", "completion_tokens", "cached_tokens"}
                 and all(_is_hash(row[k]) for k in hashes) and row["request_sha256"] == _sha(body),
                 "invalid_observation")
        _counts(row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"], body)
        _exposure(arm, pos, plan["target"], row["cached_tokens"])
        _require(row["response_id_sha256"] not in ids, "duplicate_response_id")
        ids.add(row["response_id_sha256"])
    return rows


def _compare(plan, receipts):
    plan_sha = _sha(plan)
    n, target = len(plan["requests"]), plan["target"]
    seen, response_ids, fingerprints = set(), set(), set()
    counts = dict.fromkeys(ARMS, 0)
    reference = {}
    for receipt in receipts:
        rows = _checked_rows(receipt, plan, plan_sha)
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
    for pos, body in enumerate(plan["requests"], 1):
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
        return dict(summary, status="inconclusive", exit_code=2, reason="control_changed",
                    baseline_status="mismatch", first_control_difference=drift)
    return dict(summary, status="difference" if first else "agreement", exit_code=int(bool(first)),
                baseline_status="matched" if "baseline" in plan else "unverified",
                first_difference=first)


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
    plans = [_plan(_read(path, PLAN_BYTES)) for path in args.plans]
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
        setattr(namespace, self.dest, values)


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
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo()
    if args.command == "import":
        return _import_trace(args)
    if args.command == "run-all":
        return _run_all(args)
    plan = _plan(_read(args.plan, PLAN_BYTES))
    if args.command == "compare":
        _require(4 <= len(args.receipts) <= 32, "need_balanced_repeats")
        return _compare(plan, (_read(path, RECEIPT_BYTES) for path in args.receipts))
    if args.command == "validate":
        result = dict(status="valid_plan", exit_code=0, requests=len(plan["requests"]),
                      target=plan["target"], has_baseline="baseline" in plan)
        if args.history == "append-only":
            _require("baseline" in plan, "missing_baseline")
            requests = plan["requests"]
            for i in range(1, len(requests)):
                with _at_position(i + 1):
                    _check_extension(requests[i - 1], plan["baseline"][i - 1], requests[i])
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
