"""Replay fixed chat requests on fresh local servers, then compare receipts offline."""

import argparse
import hashlib
import http.client
from itertools import count
import json
import os
from pathlib import Path
import re
import secrets

if __package__:
    from . import (__version__, RequestError, cached_tokens, check_completion,
                   check_completion_counts)
else:
    from cachecheck import (__version__, RequestError, cached_tokens, check_completion,
                            check_completion_counts)


PLAN_BYTES = 8 * 1024 * 1024
REPLY_BYTES = 2 * 1024 * 1024
RECEIPT_BYTES = 256 * 1024
MAX_REQUESTS = 128
MAX_TOKENS = 16384
ARMS = ("warm", "cold")


class InvalidReplay(ValueError):
    """Only fixed reason codes can reach the report."""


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
               "response_format"}
    _require(isinstance(body, dict) and set(body) <= allowed and _label(body.get("model")),
             "unsupported_request")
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


def _post(endpoint, request):
    # A direct numeric loopback connection. No redirects, proxy environment or retries.
    conn = http.client.HTTPConnection(*endpoint, timeout=120)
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


def _observe(response, body):
    check_completion(response)
    _require(response.get("truncated", False) is False, "truncated_response")
    choices = response.get("choices")
    _require(response.get("object", "chat.completion") == "chat.completion"
             and isinstance(choices, list) and len(choices) == 1, "expected_single_completion")
    answer = _answer(choices[0], body)
    fp = response.get("system_fingerprint")
    _require(response.get("model") == body["model"] and (fp is None or _label(fp)),
             "invalid_serving_identity")
    _require(_label(response.get("id")), "missing_response_id")
    usage = response.get("usage")
    _require(isinstance(usage, dict), "missing_usage")
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cached = cached_tokens(response)
    _counts(prompt, completion, cached, body)
    check_completion_counts(usage)
    # llama.cpp timings count uncached prompt work separately from reuse.
    timings = response.get("timings") or {}
    if "cache_n" in timings:
        for field, expected in (("prompt_n", prompt - cached), ("predicted_n", completion)):
            if field in timings:
                _require(_integer(timings[field], expected, expected), "inconsistent_timings")
    total = prompt + completion
    _require(_integer(usage.get("total_tokens", total), total, total), "inconsistent_usage")
    for key in ("prompt_tokens_details", "completion_tokens_details"):
        audio = (usage.get(key) or {}).get("audio_tokens")
        _require(audio is None or _integer(audio, 0, 0), "unexpected_audio")
    return dict(request_sha256=_sha(body), response_id_sha256=_sha(response["id"]),
                fingerprint_sha256=_sha(fp), answer_sha256=answer,
                prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached)


def _counts(prompt, completion, cached, body):
    _require(_integer(prompt, 1, 2**31 - 1) and _integer(completion, 1, _limit(body)),
             "invalid_token_counts")
    _require(_integer(cached, 0, prompt), "invalid_or_missing_cache_count")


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
    parser = _Parser(prog="llm-cachecheck-replay", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="exercise a synthetic comparison offline")
    commands.add_parser("validate", help="check a plan offline").add_argument("plan")
    run = commands.add_parser("run", help="send one arm to a fresh isolated local server",
                              allow_abbrev=False)
    run.add_argument("plan")
    run.add_argument("--arm", choices=ARMS, action=_Once, required=True)
    run.add_argument("--base-url", action=_Once, required=True,
                     help="http://127.0.0.1:PORT/v1 or http://[::1]:PORT/v1")
    run.add_argument("--out", action=_Once, required=True, help="new private receipt file")
    compare = commands.add_parser("compare", help="check two or more receipts per arm offline")
    compare.add_argument("plan")
    compare.add_argument("receipts", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo()
    plan = _plan(_read(args.plan, PLAN_BYTES))
    if args.command == "compare":
        _require(4 <= len(args.receipts) <= 32, "need_balanced_repeats")
        return _compare(plan, (_read(path, RECEIPT_BYTES) for path in args.receipts))
    if args.command == "validate":
        return dict(status="valid_plan", exit_code=0, requests=len(plan["requests"]),
                    target=plan["target"], has_baseline="baseline" in plan)
    endpoint = _endpoint(args.base_url)
    # Reserve the output before making even one request. Failed runs leave no usable receipt.
    with open(args.out, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        receipt = _collect(plan, args.arm, endpoint)
        out.write(_encode(receipt) + b"\n")
    rows = receipt["observations"]
    return dict(status="recorded", exit_code=0, arm=args.arm, requests=len(rows),
                target=plan["target"],
                target_cached_tokens=rows[plan["target"] - _start(plan, args.arm)]["cached_tokens"])


def main(argv=None):
    try:
        result = _cli(argv)
    except InvalidReplay as error:
        result = dict(status="inconclusive", exit_code=2, reason=str(error))
    except (ValueError, TypeError, RecursionError, OverflowError, RequestError):
        result = dict(status="inconclusive", exit_code=2, reason="invalid_data")
    except (OSError, http.client.HTTPException):
        result = dict(status="inconclusive", exit_code=2, reason="file_or_transport_error")
    result.update(schema_version=1, tool_version=__version__)
    print(json.dumps(result, sort_keys=True))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
