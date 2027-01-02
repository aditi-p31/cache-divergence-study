"""Offline check of reported counters in two original chat-completion replies."""

import io
import json
from pathlib import Path
import sys
from typing import NamedTuple, Optional


class Observation(NamedTuple):
    identifier: str
    model: str
    fingerprint: Optional[str]
    prompt_tokens: Optional[int]
    counter: str


class OneReply:
    """Give the recorded chat reader a single envelope without writing a new log."""

    def __init__(self, reply):
        self.line = json.dumps({"response": reply}, ensure_ascii=False,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")

    def is_file(self):
        return True

    def open(self, mode):
        if mode != "rb":
            raise ValueError()
        return io.BytesIO(self.line)


def read_reply(path, cc, reader):
    limit = 8 * 1024 * 1024
    if not path.is_file():
        raise ValueError()
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError()
    r = cc.strict_json(data.decode("utf-8"))
    if not isinstance(r, dict) or r.get("object") != "chat.completion":
        raise ValueError()
    counts = reader.telemetry(OneReply(r), 1)["counts"]
    fingerprint = r.get("system_fingerprint")
    if not reader.label(r.get("model")) or (fingerprint is not None and not reader.label(fingerprint)):
        raise ValueError()
    msg = r["choices"][0]["message"]
    if (msg.get("role") != "assistant" or not isinstance(msg.get("content"), str)
            or not msg["content"].strip() or any(msg.get(k) for k in
                                                ("audio", "reasoning", "reasoning_content"))):
        raise ValueError()
    usage = r.get("usage") or {}
    if any((usage.get(key) or {}).get("audio_tokens") for key in
           ("prompt_tokens_details", "completion_tokens_details")):
        raise ValueError()
    if (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"):
        raise ValueError()
    return Observation(r["id"], r["model"], fingerprint, usage.get("prompt_tokens"),
                       next(key for key, total in counts.items() if total == 1))


def check(args):
    if len(args) != 2:
        return 2, "usage_check_pair_py_warm_json_cold_json"
    try:
        import llm_cachecheck as cc
        from llm_cachecheck import recorded_chat as reader
        if cc.__version__ not in ("0.5.1", "0.6.0", "0.7.0", "0.8.0", "0.9.0", "0.10.0", "0.11.0", "0.12.0", "0.13.0", "0.14.0", "0.17.0", "0.17.1", "0.18.0", "0.18.1"):
            return 2, "install_llm_cachecheck_0_18_1"
    except (ImportError, AttributeError):
        return 2, "install_llm_cachecheck_0_18_1"

    rows = []
    for name, path in zip(("warm", "cold"), args):
        try:
            rows.append(read_reply(Path(path), cc, reader))
        except (OSError, ValueError, KeyError, TypeError, RecursionError,
                OverflowError, cc.RequestError):
            return 2, name + "_invalid_reply"
    warm, cold = rows
    if warm.identifier == cold.identifier:
        return 2, "reused_response_id"
    if warm.model != cold.model:
        return 3, "different_model_labels"
    if warm.fingerprint != cold.fingerprint:
        return 3, "different_reported_fingerprints"
    if "unknown" in (warm.counter, cold.counter):
        return 3, "missing_telemetry"
    if warm.prompt_tokens != cold.prompt_tokens:
        return 3, "different_prompt_token_counts"
    if warm.counter != "positive" or cold.counter != "zero":
        return 3, "unexpected_counter_pattern"
    return 0, "warm_positive_cold_zero"


if __name__ == "__main__":
    code, reason = check(sys.argv[1:])
    print(json.dumps(dict(exit_code=code, result=reason, scope="reported_counters_only")))
    sys.exit(code)
