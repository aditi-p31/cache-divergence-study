"""Import or compare already-graded chat responses offline with CacheCheck."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

try:
    import llm_cachecheck as cc
    from llm_cachecheck import evaluation as ev, score_gate as gate
except ImportError:
    print('{"exit_code":2,"status":"invalid_input","reasons":["requires_cachecheck_score_gate"]}')
    raise SystemExit(2)


def require(test, code):
    if not test:
        raise ev.InvalidInput(code)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def label(value):
    return type(value) is str and value.isprintable() and bool(value) and value.strip() == value


def lines(path, digest=None):
    require(path.is_file(), "expected_regular_file")
    limit = 8 * 1024 * 1024
    with path.open("rb") as stream:
        for raw in iter(lambda: stream.readline(limit + 1), b""):
            require(len(raw) <= limit, "record_too_large")
            if digest is not None:
                digest.update(raw)
            row = cc.strict_json(raw.decode("utf-8"))
            require(isinstance(row, dict), "expected_json_object")
            yield row


def request_limit(body):
    allowed = {"messages", "model", "temperature", "seed", "max_tokens",
               "max_completion_tokens", "stream", "n"}
    require(type(body) is dict and set(body) <= allowed and label(body.get("model")),
            "unsupported_request")
    require(body.get("stream", False) is False and type(body.get("n", 1)) is int
            and body.get("n", 1) == 1 and type(body.get("temperature")) in (int, float)
            and body["temperature"] == 0 and type(body.get("seed", 0)) is int,
            "unsupported_decoding")
    require(("max_tokens" in body) != ("max_completion_tokens" in body), "expected_one_token_limit")
    limit = body.get("max_tokens", body.get("max_completion_tokens"))
    require(type(limit) is int and limit > 0, "invalid_token_limit")
    messages = body.get("messages")
    require(type(messages) is list and messages and all(
        type(m) is dict and set(m) == {"role", "content"} and m["role"] in cc.ROLES
        and type(m["content"]) is str and m["content"].strip() for m in messages),
        "expected_plain_messages")
    return limit


def load_cases(args):
    entries = []
    ids, questions, prompts, models = set(), set(), set(), set()
    h = hashlib.sha256()
    require(args.expected > 0, "invalid_expected")
    for row in lines(args.cases, h):
        require(len(entries) < args.expected, "wrong_case_count")
        require(set(row) == {"id", "question", "request"} and label(row["id"])
                and type(row["question"]) is str and row["question"].strip(), "invalid_case")
        body = row["request"]
        limit = request_limit(body)
        q = sha(row["question"])
        prompt = sha(canonical(body["messages"]))
        require(row["id"] not in ids and q not in questions and prompt not in prompts,
                "duplicate_case")
        ids.add(row["id"])
        questions.add(q)
        prompts.add(prompt)
        models.add(body["model"])
        entries.append((row["id"], q, prompt, sha(canonical(body)), body["model"], limit))
    require(len(entries) == args.expected, "wrong_case_count")
    require(len(models) == 1, "mixed_requested_models")
    require(h.hexdigest() == args.cases_sha256, "case_file_changed")
    return entries


def observation(item, response, correct, identities, seen):
    _, _, prompt, _, model, limit = item
    require(type(correct) in (bool, int) and correct in (0, 1), "invalid_grade")
    require(type(response) is dict and label(response.get("id")), "missing_response_id")
    require(response["id"] not in seen, "duplicate_response_id")
    seen.add(response["id"])
    require(response.get("object", "chat.completion") == "chat.completion", "incomplete_chat_response")
    require(response.get("model") == model, "unexpected_reported_model")
    fp = response.get("system_fingerprint")
    require(fp is None or label(fp), "invalid_fingerprint")
    identities.add(fp)
    require(len(identities) == 1, "inconsistent_fingerprint")
    choice = cc.text_choice(response)
    msg = choice["message"]
    require(msg.get("role") == "assistant" and isinstance(msg.get("content"), str)
            and msg["content"].strip() and not any(msg.get(k) for k in
                ("audio", "reasoning", "reasoning_content", "tool_calls", "function_call", "refusal")),
            "expected_plain_assistant_text")
    usage = response.get("usage")
    require(isinstance(usage, dict), "expected_usage")
    n, k = usage.get("prompt_tokens"), usage.get("completion_tokens")
    require(type(k) is int and 1 <= k <= limit, "invalid_completion_tokens")
    require(n is None or type(n) is int and n > 0, "invalid_prompt_tokens")
    extra = usage.get("completion_tokens_details") or {}
    require(not extra.get("audio_tokens") and not extra.get("reasoning_tokens"), "non_text_completion")
    cached = cache_count(response, usage, n, text_only=True)
    return ev.observation(prompt, n, cached, sha(msg["content"]), choice.get("finish_reason"), correct)


def cache_count(response, usage, n, *, text_only=False):
    details, times = usage.get("prompt_tokens_details"), response.get("timings")
    require((details is None or type(details) is dict) and
            (times is None or type(times) is dict), "invalid_telemetry")
    audio = (details or {}).get("audio_tokens")
    if audio is not None:
        require(type(audio) is int and audio >= 0 and (n is None or audio <= n),
                "invalid_prompt_audio_tokens")
        # A paired build must match its approved plain-text requests. Telemetry
        # alone has no request contract and can inspect multimodal recordings.
        require(not text_only or audio == 0, "non_text_prompt")
    counters = [(details or {}).get("cached_tokens"), (times or {}).get("cache_n")]
    measured = [v for v in counters if v is not None]
    require(all(type(v) is int and v >= 0 and (n is None or v <= n) for v in measured)
            and len(set(measured)) <= 1, "invalid_cache_count")
    return cc.cached_tokens(response)


def telemetry(path, expected):
    """Count reported cache telemetry only. No grades or paired-input assumptions."""
    require(expected > 0, "invalid_expected")
    counts = dict(positive=0, zero=0, unknown=0)
    seen = set()
    for row in lines(path):
        require(len(seen) < expected, "wrong_record_count")
        r = row.get("response")
        require(isinstance(r, dict) and label(r.get("id")), "missing_response_id")
        require(r["id"] not in seen, "duplicate_response_id")
        seen.add(r["id"])
        choices = r.get("choices")
        require(r.get("object", "chat.completion") in ("chat.completion", "text_completion")
                and isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
                and choices[0].get("finish_reason") in ("stop", "length", "max_tokens"),
                "incomplete_response")
        if r.get("object") == "text_completion":
            cc.check_completion(r, choices[0])
            require(cc.consistent_timings(r), "inconsistent_timings")
            require(isinstance(choices[0].get("text"), str), "expected_completion_text")
        else:
            msg = cc.text_choice(r)["message"]
            require(isinstance(msg.get("content"), str) or msg.get("reasoning")
                    or msg.get("reasoning_content") or msg.get("audio"), "missing_chat_output")
        usage = r.get("usage")
        require(usage is None or isinstance(usage, dict), "expected_usage")
        usage = usage or {}
        n = usage.get("prompt_tokens")
        require(n is None or type(n) is int and n > 0, "invalid_prompt_tokens")
        k = cc.token_count(usage.get("completion_tokens"))
        require(usage.get("completion_tokens") is None or k is not None, "invalid_completion_tokens")
        if r.get("object") == "text_completion":
            cc.check_completion_counts(usage)
        if "total_tokens" in usage:
            total = cc.token_count(usage["total_tokens"])
            require(n is not None and k is not None and total == n + k, "invalid_token_total")
        cached = cache_count(r, usage, n)
        if cached is None or n is None:
            counts["unknown"] += 1
        else:
            counts["positive" if cached else "zero"] += 1
    require(len(seen) == expected, "wrong_record_count")
    code = 3 if counts["unknown"] else 0
    return gate.result(code, "telemetry_incomplete" if code else "telemetry_complete",
                       records=expected, counts=counts, scope="reported_counters_only")


def read_build(path, cases, seen, expected_digest=None, mismatch="export_file_changed"):
    # Preserve chronology. Allow question-major or pass-major logs, never reorder
    # observations to paper over skipped requests, retries or changed question order.
    collected = [{} for _ in cases]
    next_case = {key: 0 for key in ev.RUNS}
    identities, overrides = set(), set()
    order = bytearray()
    digest = hashlib.sha256() if expected_digest is not None else None
    for row in lines(path, digest):
        require(set(row) == {"id", "run", "request", "response", "correct"}, "invalid_record")
        arm = row["run"]
        require(arm in ev.RUNS, "unknown_arm")
        pos = next_case[arm]
        require(pos < len(cases) and cases[pos][0] == row["id"], "wrong_case_order")
        pair = collected[pos]
        require(len(pair) < 4 and ev.RUNS[len(pair)] == arm, "wrong_arm_order")
        body = row["request"]
        require(type(body) is dict, "invalid_request")
        overrides.add("cache_prompt" in body)
        require(len(overrides) == 1, "mixed_cache_controls")
        if "cache_prompt" in body:
            require(body.pop("cache_prompt") is arm.startswith("A"), "wrong_cache_control")
        require(sha(canonical(body)) == cases[pos][3], "request_changed")
        pair[arm] = observation(cases[pos], row["response"], row["correct"], identities, seen)
        # Per-arm sequence is already bound to the ordered cases above.
        order.append(ev.RUNS.index(arm))
        next_case[arm] += 1
    if digest is not None:
        require(digest.hexdigest() == expected_digest, mismatch)
    require(set(next_case.values()) == {len(cases)}, "missing_records")
    return ([ev.paired_row(i, case[1], obs)
             for i, (case, obs) in enumerate(zip(cases, collected), 1)],
            overrides.pop(), identities.pop() is not None, order)


def evaluate(args):
    if args.mode == "telemetry":
        return telemetry(args.records, args.expected)
    cases = load_cases(args)
    plan = sha("\n".join(row[1] for row in cases))
    seen = set()
    if args.mode == "convert":
        rows, *_ = read_build(args.records, cases, seen)
        report = ev.analyze(rows, len(cases), min_hit_percent=100, plan_sha256=plan)
        ev.write_csv(args.out, rows)
        return report
    require(not args.baseline.samefile(args.candidate), "same_file")
    require((args.baseline_sha256 is None) == (args.candidate_sha256 is None), "missing_export_digest")
    baseline, *a = read_build(args.baseline, cases, seen, args.baseline_sha256, "baseline_file_changed")
    candidate, *b = read_build(args.candidate, cases, seen, args.candidate_sha256, "candidate_file_changed")
    require(a[2] == b[2], "changed_request_order")
    require(a[:2] == b[:2], "changed_control_or_identity_reporting")
    return gate.compare(baseline, candidate, len(cases), plan, min_correct=args.min_correct)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = gate.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=cc.__version__)
    modes = parser.add_subparsers(dest="mode", required=True)
    if __package__ == "llm_cachecheck":
        demo = modes.add_parser("demo", help="run four synthetic comparisons offline", allow_abbrev=False)
        demo.add_argument("--keep", type=Path, help="new directory for synthetic files and reports")
    counters = modes.add_parser("telemetry", help="count reported cache measurements without scoring",
                                allow_abbrev=False)
    counters.add_argument("records", type=Path, help="JSONL records with a response object")
    counters.add_argument("--expected", type=int, required=True, help="expected number of responses")
    for mode in ("convert", "compare"):
        p = modes.add_parser(mode, allow_abbrev=False, help=(
            "compare two graded JSONL exports" if mode == "compare" else "write one private paired CSV"))
        p.add_argument("cases", type=Path, help="reviewed cases JSONL")
        p.add_argument("--expected", type=int, required=True, help="planned question count")
        p.add_argument("--cases-sha256", required=True, help="preselected exact cases file digest")
        if mode == "compare":
            p.add_argument("baseline", type=Path)
            p.add_argument("candidate", type=Path)
            p.add_argument("--baseline-sha256", help="trusted original baseline bytes, SHA-256 (supply both digests)")
            p.add_argument("--candidate-sha256", help="trusted candidate bytes, SHA-256 (supply both digests)")
            p.add_argument("--min-correct", type=int, required=True, help="minimum on each path")
            p.add_argument("--junit", type=Path, help="new private XML report")
        else:
            p.add_argument("records", type=Path)
            p.add_argument("--out", type=Path, required=True, help="new private paired CSV")
    args = None
    try:
        flags = [value.partition("=")[0] for value in argv if value.startswith("--")]
        require(len(flags) == len(set(flags)), "repeated_option")
        args = parser.parse_args(argv)
        if args.mode == "demo":
            from . import chat_demo
            return chat_demo.run(args.keep)
        report = evaluate(args)
    except ev.InvalidInput as exc:
        report = gate.result(2, "invalid_input", [str(exc)])
    except FileExistsError:
        report = gate.result(2, "output_error", ["output_already_exists"])
    except (OSError, ValueError, TypeError, OverflowError, KeyError, RecursionError, cc.RequestError):
        report = gate.result(2, "invalid_input", ["cannot_read_evidence"])
    if getattr(args, "junit", None) is not None:
        try:
            gate.write_junit(args.junit, report)
        except (OSError, ValueError):
            report = gate.result(2, "output_error", ["cannot_create_junit"])
    print(json.dumps(report, sort_keys=True))
    return report["exit_code"]


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
