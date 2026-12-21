"""Read one local sample in a separate Python process with Inspect's own log API.

The parent discards third-party output and only reads the private files below.
This worker only accepts a trusted local Inspect installation and local logs.
"""
from decimal import Decimal
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

MAX_LOG = 64 * 1024 * 1024
MAX_EXPANDED = 128 * 1024 * 1024
MAX_ROW = 8 * 1024 * 1024
MAX_TRACE = 256 * 1024 * 1024


class Hold(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Hold(reason)


def _no_connection(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise Hold("network_not_allowed")


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate_field")
    return obj


def _number(token):
    value = float(token)
    require(abs(value) < float("inf") and Decimal(str(value)) == Decimal(token),
            "lossy_number")
    return value


def _check_json(raw):
    # An SDK round trip must not silently collapse duplicate fields or round
    # a nonzero temperature to zero. Validate before the native decoder runs.
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_float=_number,
                      parse_constant=_number)


def _strings(values, attachments):
    # Check raw references exactly once. An attachment's *value* may itself
    # be literal text beginning with attachment:// and must not be dereferenced.
    pending = [values]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            if item.startswith(("attachment://", "tc://")):
                item = attachments.get(item.split("://", 1)[1])
                require(isinstance(item, str), "missing_attachment")
            require(item not in ("<redacted>", "<base64-data-removed>", "<max nesting depth exceeded>"),
                    "redacted_call")


def _raw_sample(sample, sample_id=None, epoch=None):
    # Inspect may convert scalar types and use Python slice semantics on pool
    # references. Validate the stored form before either can hide bad evidence.
    require(type(sample["id"]) in (int, str) and type(sample["epoch"]) is int
            and sample["epoch"] >= 1, "invalid_sample")
    if sample_id is not None and (str(sample["id"]) != sample_id or sample["epoch"] != epoch):
        return
    attachments = sample.get("attachments") or {}
    pool = (sample.get("events_data") or {}).get("calls") or []
    _strings(pool, attachments)
    seen, correlations = set(), set()
    for event in sample["events"]:
        if event.get("event") != "model":
            continue
        uid = event.get("uuid")
        require(isinstance(uid, str) and uid.strip() and uid not in seen, "invalid_event_id")
        seen.add(uid)
        retries = event.get("retries")
        require(retries is None or type(retries) is int, "invalid_attempt_metadata")
        require(all(event.get(k) is None or type(event[k]) is bool for k in ("pending", "utility"))
                and event.get("timestamp"), "invalid_attempt_metadata")
        for attempt in event.get("request_ids") or []:
            require(type(attempt["status"]) is int and all(
                isinstance(attempt[k], str) and attempt[k].strip() for k in ("header", "id")),
                "invalid_attempt_metadata")
        call = event.get("call")
        if call is None:
            continue
        require(call.get("error") is None or type(call["error"]) is bool, "invalid_attempt_metadata")
        require(call.get("time") is None or (type(call["time"]) in (int, float) and call["time"] >= 0),
                "invalid_attempt_metadata")
        correlation = (call["request"].get("extra_headers") or {}).get("x-irid")
        if correlation is not None:
            require(isinstance(correlation, str) and correlation not in correlations,
                    "invalid_request_id")
            correlations.add(correlation)
        _strings(call, attachments)
        # Inspect may infer a missing or empty completion from the message.
        # Check two explicit plain-text summaries before that normalization.
        output = event.get("output") or {}
        options = output.get("choices") or []
        if len(options) == 1 and "completion" in output:
            message = options[0].get("message") or {}
            text = message.get("content")
            if isinstance(text, str) and not message.get("tool_calls"):
                def resolved(value):
                    if isinstance(value, str) and value.startswith(("attachment://", "tc://")):
                        return attachments.get(value.split("://", 1)[1])
                    return value
                require(resolved(text) == resolved(output["completion"]), "output_mismatch")
        if call.get("call_refs") is not None:
            refs = call["call_refs"]
            require(call.get("call_key") == "messages" and "messages" not in call["request"]
                    and isinstance(refs, list) and refs, "invalid_call_refs")
            for start, end in refs:
                require(type(start) is type(end) is int and 0 <= start < end <= len(pool),
                        "invalid_call_refs")


def _source(path, sample_id=None, epoch=None):
    require(path.is_file() and path.stat().st_size <= MAX_LOG, "invalid_log_file")
    with path.open("rb") as stream:
        data = stream.read(MAX_LOG + 1)
    require(len(data) <= MAX_LOG, "invalid_log_file")
    if path.suffix == ".json":
        header = _check_json(data)
        for sample in header.get("samples") or []:
            _raw_sample(sample, sample_id, epoch)
    else:
        require(path.suffix == ".eval", "invalid_log_file")
        # Inspect registers support for its compression codec on import.
        # Never extract the archive or follow filenames from it.
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            names = {member.filename for member in entries}
            require(len(entries) <= 8192 and len(names) == len(entries)
                    and "header.json" in names
                    and sum(m.file_size for m in entries) <= MAX_EXPANDED,
                    "invalid_archive")
            for member in entries:
                if member.filename.endswith(".json"):
                    item = _check_json(archive.read(member))
                    if member.filename == "header.json":
                        header = item
                    if member.filename.startswith("samples/"):
                        require(member.filename.count("/") == 1, "chunked_log")
                        _raw_sample(item, sample_id, epoch)
    require(type(header.get("version")) is int and header["version"] == 2,
            "unsupported_log_version")
    require(header.get("invalidated", False) is False, "unfinished_log")
    return BytesIO(data)


def _select(log, sample_id, epoch):
    require(log.status == "success" and not log.error and not log.invalidated, "unfinished_log")
    samples = [s for s in log.samples or [] if str(s.id) == sample_id and s.epoch == epoch]
    require(len(samples) == 1, "ambiguous_or_missing_sample")
    sample = samples[0]
    require(sample.completed_at and not sample.error and not sample.limit, "unfinished_sample")
    require(not sample.error_retries, "sample_retried")
    return sample


def _row(event, previous):
    require(event.cache != "read", "cached_response")
    require(not event.pending and event.error is None and not event.traceback
            and not event.traceback_ansi and event.completed is not None,
            "incomplete_model_event")
    require(event.origin == "agent" and not event.utility, "non_agent_call")
    require(event.timestamp <= event.completed and (previous is None or previous <= event.timestamp),
            "overlapping_calls")
    require(event.retries in (None, 0), "model_retried")
    attempts = event.request_ids or []
    require(len(attempts) <= 1, "model_retried")
    request_id = None
    if attempts:
        require(attempts[0].status == 200, "unsuccessful_request")
        request_id = attempts[0].id
        require(isinstance(request_id, str) and request_id.strip(), "invalid_request_id")
    call = event.call
    require(call is not None and call.response is not None, "missing_raw_call")
    require(not call.error and not call.call_refs, "incomplete_model_event")
    _crosscheck(event, call)
    return dict(request=call.request, response=call.response, request_id=request_id)


def _crosscheck(event, call):
    """Reject disagreements between a raw chat reply and Inspect's summary."""
    raw, output = call.response, event.output
    name = call.request.get("model")
    require(isinstance(name, str) and (event.model == name or event.model.endswith("/" + name))
            and output.model == name, "model_mismatch")
    require(output.response_id is None or output.response_id == raw.get("id"), "output_mismatch")
    choices = raw.get("choices")
    require(isinstance(choices, list) and len(choices) == len(output.choices) == 1, "unsupported_chat")
    choice, preview = choices[0], output.choices[0]
    require(preview.stop_reason == choice.get("finish_reason"), "output_mismatch")
    message = choice.get("message") or {}
    text = message.get("content")
    require(preview.message.role == "assistant", "output_mismatch")
    if not message.get("reasoning") and not message.get("reasoning_content"):
        require((text or "") == preview.message.content == output.completion, "output_mismatch")
    tools, parsed = message.get("tool_calls") or [], preview.message.tool_calls or []
    require(len(tools) == len(parsed), "output_mismatch")
    for raw_tool, shown in zip(tools, parsed):
        fn = raw_tool["function"]
        original = _check_json(fn["arguments"].encode("utf-8"))
        require(shown.id == raw_tool["id"] and shown.function == fn["name"]
                and json.dumps(shown.arguments, sort_keys=True) == json.dumps(original, sort_keys=True),
                "output_mismatch")
    if raw.get("usage") and output.usage:
        usage = raw["usage"]
        details = usage.get("prompt_tokens_details") or {}
        for stored, measured in ((usage.get("total_tokens"), output.usage.total_tokens),
                                 (usage.get("completion_tokens"), output.usage.output_tokens),
                                 (details.get("cached_tokens"), output.usage.input_tokens_cache_read)):
            require(stored is None or measured is None or stored == measured, "usage_mismatch")


def _read(path, sample_id, epoch, expected, progress):
    try:
        from inspect_ai.log import read_eval_log
    except ImportError:
        raise Hold("inspect_not_installed") from None
    log = read_eval_log(_source(path, sample_id, epoch), format=path.suffix[1:], resolve_attachments=True)
    sample = _select(log, sample_id, epoch)
    calls = []
    for event in sample.events:
        require(event.event != "error", "incomplete_model_event")
        if event.event == "model":
            calls.append(event)
    progress.update(model_calls=len(calls),
                    raw_calls=sum(e.call is not None and e.call.response is not None for e in calls))
    previous, size = None, 0
    with open("calls.jsonl", "xb") as output:
        for pos, event in enumerate(calls, 1):
            progress["position"] = pos
            record = _row(event, previous)
            line = json.dumps(record, allow_nan=False, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8") + b"\n"
            size += len(line)
            require(len(line) <= MAX_ROW and size <= MAX_TRACE, "expanded_log_too_large")
            output.write(line)
            previous = event.completed
    progress.pop("position", None)
    require(len(calls) == expected, "call_count_mismatch")


def main():
    os.umask(0o077)
    sys.addaudithook(_no_connection)
    progress = {}
    try:
        config = json.loads(Path("input.json").read_bytes())
        _read(Path(config["path"]), config["sample_id"], config["epoch"], config["expected"], progress)
    except Hold as exc:
        progress["reason"] = str(exc)
    except Exception:
        # Never include provider errors, paths, sample text or credentials.
        progress["reason"] = "invalid_inspect_log"
    Path("summary.json").write_text(json.dumps(progress), encoding="utf-8")


if __name__ == "__main__":
    main()
