"""Join four private Inspect GSM8K logs to ordered raw HTTP usage records."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

from llm_cachecheck import __version__, evaluation as ev

PLAN = "a70cd04f1cda589d8109d9141101d3ea22e7d48cc0bcadb6a33be20b741b9461"
TARGETS = "6b2b2bba9976de2970849ceec407107b08257956d4f62f06132353aac2b6cffe"
MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
COUNT = 100


class Invalid(ValueError):
    """Messages only contain fixed validation codes."""


def require(condition, code):
    if not condition:
        raise Invalid(code)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def unique_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate_json_key")
    return result


def load_plan(path):
    rows = list(ev.read_csv(path))
    ids = [x["question_sha256"] for x in rows]
    require(len(ids) == COUNT and sha("\n".join(ids)) == PLAN, "wrong_question_plan")
    for pos, row in enumerate(rows, 1):
        require(row["position"] == str(pos) and
                not any(row[k] for k in ev.FIELDS[2:]), "expected_empty_template")
    return ids


def check_header(log, arm):
    require(log["status"] == "success" and not any(log.get(k) for k in
            ("invalidated", "error", "config_updates")), "incomplete_or_modified_log")
    spec, results = log["eval"], log["results"]
    require(len(log["samples"]) == results["completed_samples"] == results["total_samples"]
            == COUNT and not results.get("early_stopping"), "incomplete_pass")
    require(spec["task"].split("/")[-1] == "gsm8k" and spec["model"] == "vllm/" + MODEL
            and spec["packages"]["inspect_ai"] == "0.3.298", "unexpected_task_or_model")
    require(spec["task_args"] == {"fewshot": 10, "fewshot_seed": 42, "shuffle_fewshot": True}
            and not spec["dataset"]["shuffled"], "wrong_task_options")
    config = spec["config"]
    require(config["epochs"] == config["max_samples"] == 1 and config["limit"] == COUNT
            and not config.get("sample_shuffle") and not config.get("retry_on_error"),
            "wrong_execution_options")
    scorer, = spec["scorers"]
    require(scorer["name"].split("/")[-1] == "match" and
            scorer["options"] == {"numeric": True}, "unexpected_scorer")
    args = dict(spec["model_args"])
    flag = "enable_prefix_caching" if arm.startswith("A") else "no_enable_prefix_caching"
    require(args.pop(flag, None) is arm.startswith("B") and
            not {"enable_prefix_caching", "no_enable_prefix_caching"}.intersection(args),
            "wrong_arm")
    require(args.get("host") == "127.0.0.1" and args.get("dtype") == "bfloat16"
            and args.get("enable_prompt_tokens_details") is True
            and args.get("generation_config") == "vllm"
            and args.get("revision") == args.get("tokenizer_revision") == REVISION,
            "wrong_model_options")
    return canonical([args, spec["packages"], spec["task_version"], spec["dataset"]["sample_ids"]])


def content(value, sample):
    require(isinstance(value, str), "nontext_content")
    if value.startswith(("attachment://", "tc://")):
        value = sample["attachments"][value.split("://", 1)[1]]
    require(isinstance(value, str) and value.strip(), "empty_content")
    return value


def prompt(sample, event):
    # JSON logs can pool model inputs in events_data and long strings in attachments.
    messages = event["input"]
    if event.get("input_refs"):
        require(not messages, "ambiguous_prompt")
        pool = sample["events_data"]["messages"]
        messages = []
        for start, end in event["input_refs"]:
            require(0 <= start < end <= len(pool), "invalid_prompt_reference")
            messages.extend(pool[start:end])
    clean = [{"role": m["role"], "content": content(m["content"], sample)} for m in messages]
    require([m["role"] for m in clean] == ["system", "user"] and
            sample["input"] in clean[1]["content"], "wrong_prompt")
    return sha(canonical(clean)), sha(clean[0]["content"])


def observation(sample, side):
    require(sample["epoch"] == 1 and not any(sample.get(k) for k in
            ("error", "error_retries", "limit", "model_fallbacks")), "sample_failure_or_retry")
    events = sample["events"]
    require(not any(e["event"] in ("error", "sample_limit", "score_edit", "interrupt")
                    for e in events), "unexpected_event")
    models = [e for e in events if e["event"] == "model"]
    require(len(models) == 1, "expected_one_call")
    event = models[0]
    require(not any(event.get(k) for k in ("retries", "error", "cache", "pending", "tools"))
            and len(event.get("request_ids") or []) <= 1, "retry_or_unsupported_call")
    config = event["config"]
    require(config["temperature"] == config["max_retries"] == 0 and
            config["max_connections"] == 1 and config["seed"] == 42 and
            config["max_tokens"] == 512, "wrong_generation_options")
    p, system = prompt(sample, event)
    output = sample["output"]
    answer = output["completion"]
    require(isinstance(answer, str) and answer.strip(), "empty_completion")
    for out in (output, event["output"]):
        choice, = out["choices"]
        message = choice["message"]
        require(out["response_id"] == side["id"] and out["model"] == MODEL
                and not out.get("error") and not out.get("fallback")
                and out["usage"] == output["usage"]
                and choice["stop_reason"] == output["choices"][0]["stop_reason"]
                and message["role"] == "assistant" and not message.get("tool_calls")
                and content(message["content"], sample) == out["completion"] == answer,
                "conflicting_model_output")
    require(set(side) == {"id", "prompt_tokens", "cached_tokens"}, "wrong_usage_schema")
    n, cached = side["prompt_tokens"], side["cached_tokens"]
    require(type(n) is int and n > 0 and (cached is None or
            type(cached) is int and 0 <= cached <= n), "invalid_server_usage")
    usage = output["usage"]
    read = usage.get("input_tokens_cache_read")
    # A missing HTTP field stays missing even if an SDK supplied a default.
    require(read is None or type(read) is int and read == (cached or 0), "conflicting_cache_count")
    require(type(usage["input_tokens"]) is int and not usage.get("input_tokens_cache_write")
            and usage["input_tokens"] + (cached or 0) == n
            and output.get("input_context_tokens", n) == n, "conflicting_prompt_count")

    scores = [e for e in events if e["event"] == "score"]
    require(len(scores) == 1 and set(sample["scores"]) == {"match"}, "expected_one_score")
    grade = sample["scores"]["match"]
    score = scores[0]
    require(grade["value"] in ("C", "I") and not grade.get("history")
            and score["scorer"] == "match" and not score.get("intermediate")
            and score["target"] == sample["target"] and score["score"]["value"] == grade["value"]
            and score["scorer_args"] == {"numeric": True}, "conflicting_score")
    result = ev.observation(p, n, cached, sha(answer), output["choices"][0]["stop_reason"],
                            grade["value"] == "C")
    return result, system


def ordered_pass(log, usage, questions, seen):
    # Inspect writes samples sorted by id. The sidecar preserves request order.
    by_id = {s["output"]["response_id"]: s for s in log["samples"]}
    require(len(by_id) == len(usage) == len(questions) == COUNT, "unmatched_usage_count")
    result, targets, systems = [], [], set()
    for i, side in enumerate(usage):
        uid = side["id"]
        require(isinstance(uid, str) and re.fullmatch("chatcmpl-[A-Za-z0-9_-]{1,128}", uid)
                and uid in by_id and uid not in seen, "unmatched_or_repeated_response_id")
        seen.add(uid)
        sample = by_id.pop(uid)
        require(sha(sample["input"]) == questions[i] and
                sample["id"] == log["eval"]["dataset"]["sample_ids"][i], "wrong_question_order")
        targets.append(sample["target"])
        obs, system = observation(sample, side)
        result.append(obs)
        systems.add(system)
    require(sha(canonical(targets)) == TARGETS and len(systems) == 1, "wrong_targets_or_prefix")
    metric, = log["results"]["scores"]
    require(metric["scorer"] == "match" and metric["scored_samples"] == COUNT and
            abs(metric["metrics"]["accuracy"]["value"] -
                sum(int(x["correct"]) for x in result) / COUNT) < 1e-10, "accuracy_mismatch")
    return result


def convert(root, plan, out):
    require(__version__ == "0.4.0", "wrong_cachecheck_version")
    questions = load_plan(plan)
    seen, runs, settings, prior_end = set(), set(), set(), None
    data = {}
    for arm in ev.RUNS:
        folder = root / arm
        log = json.loads((folder / "inspect.json").read_text(encoding="utf-8"),
                         object_pairs_hook=unique_keys)
        with (folder / "usage.jsonl").open(encoding="utf-8") as stream:
            side = [json.loads(line, object_pairs_hook=unique_keys) for line in stream]
        settings.add(check_header(log, arm))
        require(len(settings) == 1, "configuration_drift")
        run = log["eval"]["run_id"]
        require(run and run not in runs, "repeated_run")
        runs.add(run)
        start, end = (datetime.fromisoformat(log["stats"][key].replace("Z", "+00:00"))
                      for key in ("started_at", "completed_at"))
        require(start.tzinfo and end.tzinfo and start <= end and
                (prior_end is None or prior_end <= start), "invalid_run_order")
        prior_end = end
        data[arm] = ordered_pass(log, side, questions, seen)
    rows = [ev.paired_row(i + 1, q, {arm: data[arm][i] for arm in ev.RUNS})
            for i, q in enumerate(questions)]
    # Preserve incomplete exposure or unequal prompts for a diagnostic exit 3.
    # Structural contradictions such as a changed grade for an identical answer fail.
    ev.analyze(rows, COUNT, 90, PLAN)
    ev.write_csv(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        convert(args.run_dir, args.plan, args.out)
    except (Invalid, ev.InvalidInput) as exc:
        reason = str(exc)
    except FileExistsError:
        reason = "refusing_to_overwrite"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError, csv.Error):
        reason = "malformed_or_unreadable_log"
    else:
        print("Wrote 100 private paired rows. Run llm-cachecheck-eval for the decision.")
        return 0
    print("Import stopped. " + reason, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
