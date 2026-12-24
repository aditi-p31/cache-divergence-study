"""Read the model calls of one Inspect AI sample, so that replay can test it after a restart."""

import json
import os
import re
import tempfile

if __package__:
    from . import inspect_compare, replay
else:
    import inspect_compare
    import replay

_require = replay._require
LOOK = 40       # samples to look at before the person chooses one
NEXT = {
    "one_request_only": "A replay needs a sample with two or more requests.",
    "inspect_not_installed": "Install CacheCheck in the environment where you run inspect eval: pip install llm-cachecheck",
    "invalid_inspect_log": "Inspect could not read this log. Check that it is complete and that Inspect is up to date.",
    "unfinished_sample": "Choose a sample that ended without an error or a limit.",
    "missing_raw_call": "Record the run again with inspect eval --log-model-api. It saves each request and reply.",
    "inspect_response_cache": "Some answers came from Inspect's own response cache. Run it again without --cache.",
    "several_models_or_a_scorer_call": "Choose a sample where only the agent itself called the model.",
    "overlapping_calls": "Choose a sample that sent one request at a time.",
    "retried_call": "A request was sent more than once. Record the run again.",
    "removed_content": "Parts of the requests are not in this log, for example images. It cannot be replayed.",
    "unsupported_headers": "The run added its own HTTP headers. It cannot be replayed.",
    "unsupported_decoding": "A replay needs repeatable answers. Record the run with --temperature 0 and the prompt "
                            "cache on.",
    "invalid_token_limit": "A replay needs a length limit. Record the run with --max-tokens, for example 1024.",
    "incomplete_or_inconsistent_finish": "An answer was cut off by the length limit. Record the run with a higher "
                                         "--max-tokens.",
    "unsupported_request": "The run used a request option that replay does not know. The guide lists the known ones: "
                           "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPLAY.md",
    "reply_differs_from_log": "The saved reply and Inspect's own record do not agree. Record the run again.",
}
GONE = re.compile(r"<redacted>|<base64-data-removed>|<max nesting depth exceeded>|(attachment|tc)://[0-9a-f]{32}")


def pick(path, sample_id, epoch):
    """The only sample of the log, or the one that was asked for."""
    try:
        from inspect_ai.log import read_eval_log_sample, read_eval_log_samples
    except ImportError:
        raise replay.InvalidReplay("inspect_not_installed") from None
    path = inspect_compare.find(path)
    try:
        light = inspect_compare.HEAVY | {"messages"}
        try:
            found = [(s.id, s.epoch) for s in read_eval_log_samples(
                str(path), all_samples_required=False, exclude_fields=light)]
        except TypeError:
            found = [(s.id, s.epoch) for s in read_eval_log_samples(str(path), all_samples_required=False)]
        wanted = [k for k in found if (sample_id is None or str(k[0]) == sample_id) and epoch in (None, k[1])]
        if len(wanted) > 1 and len({k[0] for k in wanted}) == 1:
            wanted = [k for k in wanted if k[1] == 1]       # several epochs of one sample: take the first
        if len(wanted) == 1:
            return read_eval_log_sample(str(path), wanted[0][0], wanted[0][1], resolve_attachments=True)
    except Exception:
        raise replay.InvalidReplay("invalid_inspect_log") from None
    raise inspect_compare.Problem(offer(str(path), sorted(found, key=lambda k: (inspect_compare.natural(str(k[0])), k[1]))))


def offer(path, found):
    """Name the samples that can really be replayed, so that nobody has to try each of them."""
    from inspect_ai.log import read_eval_log_sample
    if not found:
        return "This log has no samples."
    good, reasons = [], {}
    for name, epoch in found[:LOOK]:
        if str(name) in good:
            continue
        try:
            usable(read_eval_log_sample(path, name, epoch, resolve_attachments=True))
            good.append(str(name))
        except replay.InvalidReplay as error:
            reasons[str(error)] = reasons.get(str(error), 0) + 1
    note = " The other samples were not looked at." if len(found) > LOOK else ""
    if good:
        return "Add --sample-id. These can be replayed: %s.%s" % (inspect_compare.some(good), note)
    reason = max(reasons, key=reasons.get)
    return "No sample can be replayed.%s %s" % (note, NEXT.get(reason, reason.replace("_", " ") + "."))


def usable(sample):
    """Raise if this sample cannot become a plan."""
    with tempfile.TemporaryDirectory() as folder:
        trace = os.path.join(folder, "trace.jsonl")
        with open(trace, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            count = write_calls(sample, out)
        _require(count >= 2, "one_request_only")
        replay._trace_plan(trace, count, 2, "transformed")


def nothing_removed(value):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            _require(not GONE.fullmatch(item), "removed_content")


def record(event, previous):
    """One request and its raw reply. Refuse everything that would make the replay another session."""
    _require(event.cache != "read", "inspect_response_cache")
    _require(not event.pending and event.error is None and event.completed is not None, "unfinished_sample")
    _require(getattr(event, "origin", "agent") == "agent" and not getattr(event, "utility", None),
             "several_models_or_a_scorer_call")
    _require(previous is None or previous <= event.timestamp, "overlapping_calls")
    attempts = getattr(event, "request_ids", None) or []
    _require(not event.retries and len(attempts) <= 1 and all(a.status == 200 for a in attempts), "retried_call")
    call = event.call
    _require(call is not None and isinstance(call.response, dict), "missing_raw_call")
    _require(not getattr(call, "error", None) and not getattr(call, "call_refs", None), "missing_raw_call")
    request, response = dict(call.request), call.response
    nothing_removed([request, response])
    headers = request.pop("extra_headers", None) or {}
    # Inspect adds one header of its own to follow a request.
    _require(set(headers) <= {"x-irid"}, "unsupported_headers")
    extra = request.pop("extra_body", None) or {}
    _require(isinstance(extra, dict), "unsupported_request")
    request.update(extra)       # the client sends these next to the other fields
    for field in ("tools", "tool_choice"):
        if request.get(field) is None:      # the client leaves these out, the log holds null
            request.pop(field, None)
    choices = response.get("choices")
    _require(isinstance(choices, list) and len(choices) == len(event.output.choices) == 1, "reply_differs_from_log")
    message = choices[0].get("message") or {}
    if not message.get("reasoning") and not message.get("reasoning_content"):
        _require((message.get("content") or "") == event.output.completion, "reply_differs_from_log")
    _require(len(message.get("tool_calls") or []) == len(event.output.choices[0].message.tool_calls or []),
             "reply_differs_from_log")
    return dict(request=request, response=response)


def write_trace(log, out, sample_id=None, epoch=None):
    """Write the calls of one sample in the form that replay import reads. Returns their number."""
    return write_calls(pick(log, sample_id, epoch), out)


def write_calls(sample, out):
    _require(sample.completed_at and not sample.error and not sample.limit
             and not getattr(sample, "error_retries", None), "unfinished_sample")
    calls = [event for event in sample.events if event.event == "model"]
    _require(calls, "missing_raw_call")
    previous = None
    for number, event in enumerate(calls, 1):
        with replay._at_position(number):
            row = dict(session_id="sample", position=number, **record(event, previous))
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        previous = event.completed
    return len(calls)
