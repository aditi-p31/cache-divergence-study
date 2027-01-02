#!/usr/bin/env python3
"""cachecheck: how often does the prompt cache change your server's answers?

Sends short two-turn conversations to an OpenAI-compatible server with
greedy decoding and compares the second answer on two paths:

  cache path      turn 2 reuses the KV state the server wrote while it
                  generated turn 1 (a cache hit)
  recompute path  turn 2 is processed from scratch (no cache reuse)

Each path runs twice. A probe counts only when both paths repeat, the
server's own telemetry confirms that the cache hit covered the turn-1
answer (to within --hit-tolerance tokens, and at least past the turn-1
prompt), and the recompute path reused nothing. The method adapts the
paired design of Patodiya, "Same Request, Different Answer: Quantization
Amplifies Cache-Induced Divergence in LLM Serving" (IEEE Access, 2026,
doi:10.1109/ACCESS.2026.3749922; arXiv:2609.04748).

Three modes:

  --mode llamacpp     one llama.cpp server; the cache is switched per
                      request with "cache_prompt" (start it with -np 1)
  --mode one-server   one vLLM or SGLang server with prefix caching on;
                      the recompute path sends each request with a fresh
                      "cache_salt", so it cannot reuse any cached state
                      (checked against the two-server mode on real
                      vLLM 0.33.0 and SGLang 0.5.23 servers, SGLang
                      with CUDA graphs disabled; results in the README)
  --mode two-servers  vLLM, SGLang or another OpenAI-compatible stack:
                      --base-url serves with prefix caching on, and
                      --nocache-url serves the same model with it off
                      (tested on real vLLM 0.33.0 and SGLang 0.5.23
                      servers; results in the README)

The probes are 20 built-in two-turn conversations, or your own with
--probes FILE (JSON Lines; the format is in the README).

Standard library only. Python 3.8 or newer.

Usage (from PyPI: pip install llm-cachecheck, then run llm-cachecheck
in place of python cachecheck.py):
  python cachecheck.py --base-url http://127.0.0.1:8080
  python cachecheck.py --mode one-server --base-url http://127.0.0.1:8000 \
      --model Qwen/Qwen2.5-3B-Instruct
  python cachecheck.py --mode two-servers --base-url http://127.0.0.1:8000 \
      --nocache-url http://127.0.0.1:8100 --model Qwen/Qwen2.5-3B-Instruct
  python cachecheck.py --base-url http://127.0.0.1:8080 \
      --probes my_conversations.jsonl

Exit status: 0 no difference and at least 80% of probes valid, 1 at
least one valid probe differs, 2 inconclusive.
With --share-only, only aggregate JSON is printed and saved. Inconclusive
runs take precedence over differences. Use --out - to print without saving.
"""

import argparse
import binascii
import hashlib
import json
import math
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import nullcontext

__version__ = "0.18.1"
MANIFEST_VERSION = 2

CITATION = (
    "Patodiya, A. Same Request, Different Answer: Quantization Amplifies "
    "Cache-Induced Divergence in LLM Serving. IEEE Access, 2026. "
    "doi:10.1109/ACCESS.2026.3749922"
)

MIN_VALID_SHARE = 0.8

SHARE_URL = ("https://github.com/aditi-p31/cache-divergence-study/issues/new"
             "?template=cachecheck-result.yml")

# Two-turn probes. Turn 1 asks for a worked answer of a few sentences, so
# the server writes a useful amount of KV state while generating it.
# Turn 2 builds on that answer, so it is processed on top of that state.
PROBES = [
    ("A train leaves at 9:40 and arrives at 13:15. How long is the trip? "
     "Show your steps.",
     "If the train had left 25 minutes later and travelled at the same "
     "speed, when would it arrive? Explain briefly."),
    ("List four prime numbers between 50 and 80 and say how you checked "
     "each one.",
     "Add the four numbers and say whether the sum is prime."),
    ("Explain in a short paragraph what a hash table is and why lookups "
     "are usually fast.",
     "Now describe one situation where a hash table lookup becomes slow."),
    ("Write a Python function that returns the second largest number in "
     "a list. Add a short comment on each step.",
     "Rewrite the function so it also handles lists with repeated values "
     "and lists shorter than two."),
    ("A shop sells pens at 3 for 2 dollars. How much do 15 pens cost? "
     "Show the steps.",
     "The shop now offers 10 percent off orders above 8 dollars. What do "
     "15 pens cost now?"),
    ("Summarize the water cycle in four or five sentences.",
     "Which step of the cycle you described is most affected by higher "
     "temperatures, and why?"),
    ("Give three tips for writing clear error messages in software, with "
     "one example each.",
     "Pick the most important tip and rewrite this message with it: "
     "'Error 17: operation failed.'"),
    ("Convert 72 degrees Fahrenheit to Celsius and show the formula.",
     "Now convert your answer to Kelvin and explain the step."),
    ("Describe how binary search works on a sorted list of 100 numbers. "
     "How many steps does it need at most?",
     "What changes if the list has 1000 numbers? Give the new maximum."),
    ("Write a SQL query that returns the five customers with the highest "
     "total order value from tables customers(id, name) and "
     "orders(id, customer_id, amount).",
     "Change the query so it only counts orders from the year 2025, given "
     "a column orders.created_at."),
    ("A rectangle has a perimeter of 36 cm and its length is twice its "
     "width. Find its area. Show the steps.",
     "If both sides grow by 2 cm, by how much does the area grow?"),
    ("Explain the difference between a process and a thread in a few "
     "sentences.",
     "Give one bug that can happen with threads but not with separate "
     "processes, and how to avoid it."),
    ("Plan a three-step morning routine for someone who wants to read "
     "more. Keep each step to one sentence.",
     "Adapt the routine for someone who has only 15 minutes."),
    ("What is 17 times 24? Work it out in two different ways.",
     "Use your result to compute 17 times 25 without multiplying again."),
    ("Write a regular expression that matches dates like 2026-11-01 and "
     "explain each part.",
     "Extend it so it rejects months above 12. Explain the change."),
    ("Explain what a p-value is to someone who has never studied "
     "statistics, in four sentences.",
     "Give one common misreading of a p-value and correct it."),
    ("A recipe for 4 people needs 300 g of rice and 2 onions. Scale it "
     "for 10 people and show the steps.",
     "Round the amounts to what you would actually buy, and say why."),
    ("Describe what a git rebase does, in a short paragraph.",
     "When would you choose merge instead of rebase? Give one reason."),
    ("A loan of 1000 dollars grows by 5 percent each year. What is it "
     "after 3 years? Show each year.",
     "How many whole years until it first exceeds 1500 dollars?"),
    ("List the steps to make a cup of tea, numbered.",
     "Rewrite the steps for someone using a microwave instead of a "
     "kettle."),
]


class RequestError(Exception):
    pass


class InvalidJSON(RequestError):
    pass


class ResponseIDError(RequestError):
    pass


class ResponseIDs:
    """Track optional completion IDs for one endpoint during one collection."""

    def __init__(self):
        self.reported = None
        self.seen = set()

    def check(self, response):
        present = "id" in response
        if self.reported is None:
            self.reported = present
        elif self.reported != present:
            raise ResponseIDError("response ID reporting changed")
        if not present:
            return
        value = response["id"]
        if not (isinstance(value, str) and value and value.isprintable() and value.strip() == value):
            raise ResponseIDError("invalid response ID")
        # Keep only fixed-size in-memory keys. Equal answer text is expected.
        key = hashlib.sha256(value.encode("utf-8")).digest()
        if key in self.seen:
            raise ResponseIDError("repeated response ID")
        self.seen.add(key)


def _endpoint(url):
    # Two separate servers can have independent ID counters. Group equivalent
    # URL spellings without DNS lookups or inferences about backend routing.
    parts = urllib.parse.urlsplit(url.rstrip("/"))
    port = parts.port
    if port is None:
        port = {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, port, parts.path


def same_server(a, b):
    """True if two addresses lead to one place, for example localhost and 127.0.0.1."""
    here = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
    a, b = ([("this machine" if x in here else x) for x in _endpoint(u)] for u in (a, b))
    return a == b


class ProbeFileError(Exception):
    pass


def strict_json(raw):
    """Reject ambiguous duplicate fields and JSON extensions such as NaN."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    def invalid(_):
        raise ValueError("nonstandard JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


ROLES = ("system", "developer", "user", "assistant")
PROBE_KEYS = {"turn1", "turn2", "messages", "followup", "id"}


def builtin_probes():
    return [{"messages": [{"role": "user", "content": q1}], "followup": q2,
             "id": None} for q1, q2 in PROBES]


def parse_probe(obj, where):
    """One conversation from a probe file, in the form run_probe takes.

    Short form: {"turn1": "...", "turn2": "..."}.
    Full form:  {"messages": [...], "followup": "..."}, where messages is
    the conversation up to and including the turn-1 user message (system
    prompt and earlier turns allowed) and followup is the turn-2 user
    message. Either form may carry an "id" that is copied to the report.
    """
    if not isinstance(obj, dict):
        raise ProbeFileError("%s: expected a JSON object" % where)
    unknown = sorted(set(obj) - PROBE_KEYS)
    if unknown:
        raise ProbeFileError(
            '%s: unknown key "%s" (use "turn1" and "turn2", or "messages" '
            'and "followup", plus an optional "id")' % (where, unknown[0]))
    short, full = "turn1" in obj or "turn2" in obj, \
        "messages" in obj or "followup" in obj
    if short == full:
        raise ProbeFileError(
            '%s: give either "turn1" and "turn2", or "messages" and '
            '"followup"' % where)
    if short:
        first, follow = obj.get("turn1"), obj.get("turn2")
        if not isinstance(first, str) or not first.strip():
            raise ProbeFileError('%s: "turn1" must be a non-empty string'
                                 % where)
        messages = [{"role": "user", "content": first}]
        follow_key = "turn2"
    else:
        raw, follow = obj.get("messages"), obj.get("followup")
        if not isinstance(raw, list) or not raw:
            raise ProbeFileError('%s: "messages" must be a non-empty list'
                                 % where)
        messages = []
        for m in raw:
            if not (isinstance(m, dict) and m.get("role") in ROLES
                    and isinstance(m.get("content"), str)):
                raise ProbeFileError(
                    '%s: each message needs a "role" (%s) and a text '
                    '"content"' % (where, ", ".join(ROLES)))
            if set(m) != {"role", "content"}:
                raise ProbeFileError('%s: messages support only "role" and "content"' % where)
            messages.append({"role": m["role"], "content": m["content"]})
        if messages[-1]["role"] != "user":
            raise ProbeFileError('%s: the last message must have role "user"'
                                 % where)
        if not messages[-1]["content"].strip():
            raise ProbeFileError('%s: the last message must have non-empty '
                                 '"content"' % where)
        follow_key = "followup"
    if not isinstance(follow, str) or not follow.strip():
        raise ProbeFileError('%s: "%s" must be a non-empty string'
                             % (where, follow_key))
    pid = obj.get("id")
    if pid is not None and (isinstance(pid, bool)
                            or not isinstance(pid, (str, int))):
        raise ProbeFileError('%s: "id" must be a string or a whole number'
                             % where)
    return {"messages": messages, "followup": follow, "id": pid}


def load_probes(path):
    """Read a probe file: JSON Lines, or one JSON array of objects.

    Returns (probes, sha256 of the file).
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ProbeFileError("%s is not UTF-8 text" % path)
    items = []
    if text.lstrip().startswith("["):
        try:
            data = strict_json(text)
        except (ValueError, RecursionError) as exc:
            raise ProbeFileError("%s: not valid JSON (%s)" % (path, exc))
        items = [(obj, "item %d" % n) for n, obj in enumerate(data, 1)]
    else:
        # Split on CR, LF and CRLF only: JSON strings may hold other Unicode
        # line separators (U+2028, U+0085) unescaped, but never a raw CR.
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                obj = strict_json(line)
            except (ValueError, RecursionError) as exc:
                raise ProbeFileError("line %d: not valid JSON (%s)"
                                     % (n, exc))
            items.append((obj, "line %d" % n))
    if not items:
        raise ProbeFileError("%s holds no conversations" % path)
    return [parse_probe(obj, where) for obj, where in items], digest


def http_json(url, body=None, api_key=None, timeout=300):
    """POST body (or GET when body is None) and return the decoded JSON."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return strict_json(raw.decode())
            except (ValueError, RecursionError) as exc:
                raise InvalidJSON("server returned invalid JSON") from exc
    except urllib.error.HTTPError as exc:
        # A read failure still belongs to the caller's transport error handling.
        with exc:
            detail = exc.read(300).decode(errors="replace")
        raise RequestError("HTTP %d: %s" % (exc.code, detail))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RequestError(str(exc))


def check_completion(*parts):
    """Reject partial replies before selecting the text for a probe or saved record."""
    for part in parts:
        if (part.get("status", "completed") != "completed"
                or part.get("incomplete_details") is not None or part.get("delta") is not None
                or part.get("error") is not None or part.get("object") == "chat.completion.chunk"
                or part.get("truncated", False) is not False
                or (part.get("input_truncated") is not None and part["input_truncated"] is not False)):
            raise RequestError("incomplete response")


def check_completion_counts(usage):
    """Bound each known count separately because token categories can overlap."""
    details = usage.get("completion_tokens_details")
    if details is None:
        return
    if not isinstance(details, dict):
        raise RequestError("invalid completion token details")
    limit = token_count(usage.get("completion_tokens"))
    for key in ("reasoning_tokens", "audio_tokens", "accepted_prediction_tokens",
                "rejected_prediction_tokens"):
        count = details.get(key)
        if count is None:
            continue
        if token_count(count) is None or (limit is not None and count > limit):
            raise RequestError("inconsistent completion token details")


def consistent_timings(data):
    """Cross-check llama.cpp counters only when the cache_n convention is present."""
    times = data.get("timings")
    if not isinstance(times, dict) or "cache_n" not in times:
        return True
    cached = cached_tokens(data)
    if cached is None:
        # The caller's normal telemetry handling owns unknown or conflicting counts.
        return True
    usage = data.get("usage") or {}
    for field, total, offset in (("prompt_n", "prompt_tokens", cached),
                                 ("predicted_n", "completion_tokens", 0)):
        if field in times:
            value = token_count(times[field])
            expected = token_count(usage.get(total))
            if value is None or (expected is not None and value + offset != expected):
                return False
    return True


def text_choice(data):
    """Validate an OpenAI-style completion before comparing or scoring text."""
    if not (isinstance(data, dict) and isinstance(data.get("choices"), list)
            and len(data["choices"]) == 1):
        raise RequestError("expected exactly one completion")
    choice = data["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise RequestError("expected a complete message")
    msg = choice["message"]
    check_completion(data, choice, msg)
    if (data.get("object", "chat.completion") != "chat.completion"
            or choice.get("text") is not None or msg.get("role", "assistant") != "assistant"
            or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0
            or any(msg.get(k) for k in ("tool_calls", "function_call", "refusal"))):
        raise RequestError("expected a single successful assistant response")
    if any(msg.get(k) is not None and not isinstance(msg[k], str)
           for k in ("content", "reasoning", "reasoning_content")):
        raise RequestError("expected a text response")
    if (msg.get("reasoning") and msg.get("reasoning_content")
            and msg["reasoning"] != msg["reasoning_content"]):
        raise RequestError("conflicting reasoning fields")
    usage = data.get("usage")
    if isinstance(usage, dict):
        check_completion_counts(usage)
    if isinstance(usage, dict) and "total_tokens" in usage:
        counts = [token_count(usage.get(k)) for k in
                  ("prompt_tokens", "completion_tokens", "total_tokens")]
        if None in counts or counts[0] + counts[1] != counts[2]:
            raise RequestError("inconsistent token total")
    if not consistent_timings(data):
        raise RequestError("inconsistent timings")
    return choice


def plain_prompt(messages, builtin):
    """One text for a server without a chat template.

    Your own conversations go out as written: an answer follows its question
    with nothing in between, and so does the next question. Only two messages
    in a row without an answer get an empty line between them. The built-in
    questions get short labels, so that a base model answers them.
    """
    if builtin:
        return "\n\n".join("Question: %s\nAnswer:%s" % (
            q["content"], "".join(a["content"] for a in messages[i + 1:i + 2]))
            for i, q in enumerate(messages) if q["role"] == "user")
    text = messages[0]["content"]
    for before, m in zip(messages, messages[1:]):
        text += ("" if "assistant" in (before["role"], m["role"]) else "\n\n") + m["content"]
    return text


def as_chat(data):
    """Read a plain completion with the same checks as a chat completion."""
    if not (isinstance(data, dict) and isinstance(data.get("choices"), list)
            and len(data["choices"]) == 1 and isinstance(data["choices"][0], dict)
            and isinstance(data["choices"][0].get("text"), str)
            and data["choices"][0].get("message") is None
            and data.get("object", "text_completion") == "text_completion"):
        raise RequestError("expected exactly one text completion")
    choice = dict(data["choices"][0])
    choice["message"] = {"role": "assistant", "content": choice.pop("text")}
    return dict(data, object="chat.completion", choices=[choice])


def token_scores(choice, tokens):
    """The (token, log probability) pairs of an answer, or None if they are not complete.

    Reads the chat form and the older form of plain completions. The last
    token can be an end mark that a server counts but does not list."""
    found = choice.get("logprobs")
    if not isinstance(found, dict):
        return None
    if isinstance(found.get("content"), list):
        rows = [(x.get("token"), x.get("logprob")) if isinstance(x, dict) else (None, None)
                for x in found["content"]]
    elif (isinstance(found.get("tokens"), list) and isinstance(found.get("token_logprobs"), list)
          and len(found["tokens"]) == len(found["token_logprobs"])):
        rows = list(zip(found["tokens"], found["token_logprobs"]))
    else:
        return None
    good = all(isinstance(t, str) and type(v) in (int, float) and math.isfinite(v) for t, v in rows)
    whole = tokens is None or abs(len(rows) - tokens) <= 1
    return rows if rows and good and whole else None


def score_shift(a, b):
    """The largest score change while two answers still have the same tokens."""
    if not a or not b:
        return None
    shifts = []
    for (x, p), (y, q) in zip(a, b):
        if x != y:
            break
        shifts.append(abs(p - q))
    return {"tokens_compared": len(shifts), "max": max(shifts) if shifts else None}


def post_chat(url, messages, args, cache_prompt=None, cache_salt=None):
    """One completion, greedy unless --temperature is set, as a small dict."""
    body = {"temperature": args.temperature, "max_tokens": args.max_tokens, "seed": args.seed}
    if args.completions:
        body["prompt"] = plain_prompt(messages, not args.probes)
    else:
        body["messages"] = messages
    if args.logprobs:
        body.update({"logprobs": 1} if args.completions else
                    {"logprobs": True, "top_logprobs": 1})
    if args.model:
        body["model"] = args.model
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    if cache_salt is not None and not args.no_salt:
        body["cache_salt"] = cache_salt
    path = "/v1/completions" if args.completions else "/v1/chat/completions"
    data = http_json(url.rstrip("/") + path, body, args.api_key, args.timeout)
    if args.completions:
        data = as_chat(data)
    choice = text_choice(data)
    args.response_ids.setdefault(_endpoint(url), ResponseIDs()).check(data)
    msg = choice["message"]
    # Compare reported identities across all requests, including both servers.
    # The requested model may be an alias. Optional fields must stay absent
    # or be reported consistently for all six requests and all probes.
    for key in ("model", "system_fingerprint"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise RequestError("malformed serving identity")
        if args.serving_identity.setdefault(key, value) != value:
            args.serving_identity_changed = True
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    # Probes allow reasoning text but never request audio input or output.
    for field in ("prompt_tokens_details", "completion_tokens_details"):
        details = usage.get(field)
        if isinstance(details, dict) and details.get("audio_tokens") is not None:
            if token_count(details["audio_tokens"]) != 0:
                raise RequestError("unexpected audio count for a text probe")
    if msg.get("audio") is not None:
        raise RequestError("unexpected audio output for a text probe")
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": token_count(usage.get("prompt_tokens")),
        "completion_tokens": token_count(usage.get("completion_tokens")),
        "cached_tokens": cached_tokens(data),
        "system_fingerprint": data.get("system_fingerprint"),
        **({"scores": token_scores(choice, token_count(usage.get("completion_tokens")))}
           if args.logprobs else {}),
    }


def token_count(value):
    """An absent or invalid counter is unknown. In particular, False is not 0."""
    return value if type(value) is int and value >= 0 else None


def cached_tokens(data):
    """Accept the usage or timings format without manufacturing a cache miss."""
    usage = data.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        return None
    # Some servers provide both counters. A disagreement cannot certify
    # either a cache hit or a clean recompute, even if one value is zero.
    timings = data.get("timings")
    if timings is not None and not isinstance(timings, dict):
        return None
    values = ((details or {}).get("cached_tokens"), (timings or {}).get("cache_n"))
    counts = [token_count(v) for v in values if v is not None]
    if not counts or None in counts or len(set(counts)) != 1:
        return None
    cached = counts[0]
    prompt = usage.get("prompt_tokens")
    if prompt is not None and (token_count(prompt) is None or cached > prompt):
        return None
    return cached


def first_difference(a, b):
    """Character index where two strings first differ, or None."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def same_answer(x, y):
    return x["content"] == y["content"] and x["reasoning"] == y["reasoning"]


def hit_check(turn1, turn2, tolerance):
    """Did the cache-path turn 2 reuse the KV of turn 1 and its answer?

    Returns (ok, note). ok is None when the server gave no telemetry.
    """
    cached = turn2["cached_tokens"]
    p1, c1 = turn1["prompt_tokens"], turn1["completion_tokens"]
    if cached is None or not p1 or not c1:
        return None, "server did not report cached tokens"
    # The last sampled token never had its KV computed, hence the - 1.
    full = p1 + c1 - 1
    # The hit may fall short by up to the tolerance (block-sized caches),
    # but it must reach past the turn-1 prompt into the answer: a hit that
    # stops at the prompt says nothing about the KV written while the
    # answer was generated.
    needed = max(p1 + 1, full - tolerance)
    if cached >= needed:
        return True, "cached %d of %d" % (cached, full)
    # No hit at all means that caching is off, not that the answer is short.
    if cached and c1 - 1 <= tolerance and cached <= p1:
        return False, ("turn-1 answer too short to confirm the cache hit: "
                       "%d tokens, and the hit stopped at the turn-1 prompt"
                       % c1)
    return False, ("cache hit covered %d tokens, turn 1 and its answer "
                   "need about %d" % (cached, full))


def run_probe(probe, index, args, nonce):
    """Run one probe on both paths, each twice. Returns a result dict."""
    turn1, q2 = list(probe["messages"]), probe["followup"]
    llama = args.mode == "llamacpp"

    # Cache path, twice. Turn 1 is computed fresh each time, so the KV of
    # its answer is written during generation; turn 2 then reuses it. On
    # llama.cpp cache_prompt=false forces the fresh turn 1. On other
    # stacks each iteration gets its own cache_salt, shared by its two
    # turns, so iteration 2 cannot reuse what iteration 1 left behind.
    # With --no-salt it would, so turn 1 is asked only once, and the second
    # turn 2 may also reuse the first one.
    first1, cache_runs = None, []
    for it in range(2):
        salt = None if llama else "cachecheck-%s-%d-%d" % (nonce, index, it)
        t1 = first1 if first1 and args.no_salt else post_chat(
            args.base_url, turn1, args, False if llama else None, salt)
        if first1 is None:
            first1 = t1
        turn2 = turn1 + [{"role": "assistant", "content": first1["content"]},
                         {"role": "user", "content": q2}]
        t2 = post_chat(args.base_url, turn2, args,
                       True if llama else None, salt)
        cache_runs.append((t1, t2))

    # Recompute path, twice, on the same turn-2 request.
    if args.mode == "one-server":
        # Each request gets a salt that no earlier request used, so it can
        # reuse nothing, not even the state the first recompute left.
        nocache_runs = [post_chat(args.base_url, turn2, args, None,
                                  "cachecheck-%s-%d-r%d" % (nonce, index, k))
                        for k in range(2)]
    else:
        nocache_url = args.base_url if llama else args.nocache_url
        nocache_runs = [post_chat(nocache_url, turn2, args,
                                  False if llama else None)
                        for _ in range(2)]

    (t1a, w1), (t1b, w2) = cache_runs
    c1, c2 = nocache_runs
    problems = []
    if args.serving_identity_changed:
        problems.append("reported model or server fingerprint changed during run")
    if not same_answer(t1a, t1b):
        problems.append("turn 1 did not repeat")
    if not same_answer(w1, w2):
        problems.append("cache path did not repeat")
    if not same_answer(c1, c2):
        problems.append("recompute path did not repeat")
    if not all(x["content"].strip() for x in (t1a, w1, c1)):
        problems.append("empty answer (a thinking model? turn thinking off)")

    pairs = ((t1a, t1b), (w1, w2), (c1, c2))
    replies = (t1a, t1b, w1, w2, c1, c2)
    truncated = any(x["finish_reason"] == "length" for x in replies)
    inconsistent = []
    if any(x["finish_reason"] not in ("length", "stop") for x in replies):
        inconsistent.append("missing or unsupported finish reason")
    if any(a["finish_reason"] != b["finish_reason"] for a, b in pairs):
        inconsistent.append("finish reason did not repeat")
    # A stop on one path and a length cap on the other can be a genuine
    # divergence. Identical strings with different endings are ambiguous.
    if same_answer(w1, c1) and w1["finish_reason"] != c1["finish_reason"]:
        inconsistent.append("same text with different finish reasons")
    if len({x["prompt_tokens"] for x in (w1, w2, c1, c2)
            if x["prompt_tokens"] is not None}) > 1:
        inconsistent.append("turn 2 prompt length changed")
    if any(x["completion_tokens"] and x["completion_tokens"] > args.max_tokens
           for x in replies):
        inconsistent.append("completion exceeds requested token limit")
    if any(a["completion_tokens"] != b["completion_tokens"]
           for a, b in pairs if same_answer(a, b)):
        inconsistent.append("completion token count did not repeat")
    if t1a["prompt_tokens"] != t1b["prompt_tokens"]:
        inconsistent.append("turn 1 prompt length changed")
    unknown = any(not x["prompt_tokens"] or not x["completion_tokens"]
                  or x["cached_tokens"] is None for x in replies)
    hits = [hit_check(t1, t2, args.hit_tolerance) for t1, t2 in cache_runs]
    leaks = [c["cached_tokens"] for c in nocache_runs]
    if not args.skip_hit_check:
        if unknown:
            problems.append("missing or invalid token counts")
        if any(x["cached_tokens"] for x in (t1a, t1b)):
            inconsistent.append("turn 1 reused cached tokens")
        if any(x["cached_tokens"] is not None and a["prompt_tokens"] and
               a["completion_tokens"] and
               x["cached_tokens"] > a["prompt_tokens"] + a["completion_tokens"]
               for a, x in cache_runs[:1 if args.no_salt else 2]):
            inconsistent.append("cache hit extends beyond turn 1")
        for ok, note in hits:
            if ok is False:
                problems.append(note)
        if any(ok is None for ok, _ in hits):
            problems.append("cache hit not confirmed: server did not "
                            "report cached tokens")
    if any(leaks):      # also with --skip-hit-check, because then no answer is without the cache
        problems.append("recompute path reused %d cached tokens"
                        % max(n for n in leaks if n is not None))
    elif None in leaks and not args.skip_hit_check:
        problems.append("recompute path not confirmed: server did not "
                        "report cached tokens")
    problems = list(dict.fromkeys(problems + inconsistent))

    differs = not same_answer(w1, c1)
    shifts = {}
    if args.logprobs:
        scores = [x.pop("scores") for x in replies[2:]]
        for x in (t1a, t1b):
            x.pop("scores", None)
        shifts = {"score_shift": score_shift(scores[0], scores[2]),
                  "score_shift_repeats": [score_shift(*scores[:2]), score_shift(*scores[2:])]}
    return {
        "probe": index,
        "probe_id": probe.get("id"),
        "valid": not problems,
        "truncated": truncated,
        "telemetry_unknown": unknown,
        "inconsistent_comparison": bool(inconsistent),
        "problems": problems,
        "paths_differ": differs,
        "reasoning_differs": w1["reasoning"] != c1["reasoning"],
        "first_difference_char": first_difference(w1["content"],
                                                   c1["content"]),
        "cache_hit": [note for _, note in hits],
        "recompute_cached_tokens": leaks,
        "turn1": [t1a, t1b],
        "cache_path": [w1, w2],
        "recompute_path": [c1, c2],
        **shifts,
    }


def server_props(args):
    """Distinguish a missing optional /props endpoint from malformed data."""
    try:
        props = http_json(args.base_url.rstrip("/") + "/props", None,
                          args.api_key, 30)
    except InvalidJSON:
        return {"invalid_props": True}
    except RequestError:
        return {}
    if not isinstance(props, dict) or props.get("error") is not None:
        return {"invalid_props": True}
    slots, path = props.get("total_slots"), props.get("model_path")
    if ((slots is not None and not token_count(slots)) or
            (path is not None and not isinstance(path, str))):
        return {"invalid_props": True}
    return {"total_slots": slots, "build_info": props.get("build_info"),
            "model_file": os.path.basename(path or "")}


def score_summary(valid):
    """Count the conversations whose token scores moved with the cache."""
    rows = [r for r in valid if all(s and s["tokens_compared"]
                                    for s in [r["score_shift"]] + r["score_shift_repeats"])]
    moved = [r for r in rows if r["score_shift"]["max"]]
    return {"probes_compared": len(rows), "probes_not_compared": len(valid) - len(rows),
            "tokens_compared": sum(r["score_shift"]["tokens_compared"] for r in rows),
            "probes_moved": len(moved),
            "probes_moved_same_text": sum(not r["paths_differ"] for r in moved),
            "max_shift": max([r["score_shift"]["max"] for r in rows], default=None),
            "max_shift_between_repeats": max([s["max"] for r in rows
                                              for s in r["score_shift_repeats"]], default=None)}


def score_words(s):
    if not s["probes_compared"]:
        return ("Token scores: not available. The server returned no complete list, or the answers "
                "differ from the first token on.")
    text = ("Token scores moved in %d of %d, in %d of them without a change in the text (%d tokens compared).\n"
            "Largest move: %.2g with the cache, %.2g when the same request was repeated."
            % (s["probes_moved"], s["probes_compared"], s["probes_moved_same_text"], s["tokens_compared"],
               s["max_shift"], s["max_shift_between_repeats"]))
    if s["probes_not_compared"]:
        text += "\nScores not available for %d more." % s["probes_not_compared"]
    return text


def request_settings(args):
    """Name the request form in a report when it is not the usual chat."""
    return dict({"endpoint": "completions"} if args.completions else {},
                **({"cache_salt": "not sent"} if args.no_salt else {}),
                **({"temperature": args.temperature} if args.temperature else {}))


def result_block(args, props, summary, when):
    """Include model and build information. Review before sharing."""
    build = props.get("build_info") or "(fill in engine and version)"
    model = args.model or props.get("model_file") or "(fill in model)"
    lines = [
        "---- llm-cachecheck result ----",
        "tool: llm-cachecheck %s" % __version__,
        "date (UTC): %s" % when,
        "mode: %s%s" % (args.mode, " (plain completions)" if args.completions else ""),
        "engine build: %s" % build,
        "model: %s" % model,
        "GPU or CPU: (fill in)",
        "probe set: %s" % ("own file" if args.probes else "built-in"),
        "probes: %d planned, %d valid, %d differed" % (
            summary["probes_planned"], summary["probes_valid"],
            summary["probes_diverged"]),
        "max tokens: %d, seed: %d, %shit check: %s" % (
            args.max_tokens, args.seed,
            "temperature: %g, " % args.temperature if args.temperature else "",
            summary["hit_check"]),
        "-------------------------------",
    ]
    return "\n".join(lines)


def status_line(r):
    if not r["valid"]:
        return "inconclusive (%s)" % "; ".join(r["problems"])
    if not r["paths_differ"]:
        return "same"
    if r["first_difference_char"] is None:
        return "DIFFERENT (in the reasoning text)"
    return "DIFFERENT (from character %d)" % r["first_difference_char"]


def passage(text, at, before=60, after=110):
    """The words around the first difference, on one line."""
    start, end = max(0, at - before), min(len(text), at + after)
    while start and not text[start - 1].isspace() and at - start < 2 * before:
        start -= 1
    while end < len(text) and not text[end].isspace() and end - at < 2 * after:
        end += 1
    return ("... " if start else "") + " ".join(text[start:end].split()) + (" ..." if end < len(text) else "")


def show_change(request, row):
    """Print one changed answer next to the one without the cache."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    at = row["first_difference_char"]
    for name, text in (("Request", request),
                       ("Cache off", passage(row["recompute_path"][0]["content"], at)),
                       ("Cache on", passage(row["cache_path"][0]["content"], at))):
        # An answer can hold control characters, or letters this terminal cannot print.
        text = "".join(c if c.isprintable() else "?" for c in text)
        text = text.encode(encoding, "replace").decode(encoding)
        print(textwrap.fill(text, 88, initial_indent="  %-11s" % name, subsequent_indent=" " * 13))


def engine_build(value):
    """Only short releases, llama.cpp builds and commit IDs, never free text."""
    if isinstance(value, str) and re.fullmatch(
            r"(?:(?:llama\.cpp|vllm|sglang)[ :@-])?"
            r"(?:b[0-9]{1,10}(?:-[0-9a-f]{7,40})?|"
            r"v?[0-9]{1,5}(?:\.[0-9]{1,5}){1,3}(?:rc[0-9]{1,4})?|"
            r"[0-9a-f]{7,40})", value, re.I | re.ASCII):
        return value
    return None


def manifest_data(args, probes, props):
    reported = engine_build(props.get("build_info"))
    if args.api_key and reported and args.api_key in reported:
        reported = None
    if not (reported or args.engine_build):
        return None
    # Hash only the actual ordered workload, excluding IDs and unselected rows.
    selected = [{"messages": p["messages"], "followup": p["followup"]}
                for p in probes]
    workload = json.dumps(selected, sort_keys=True, separators=(",", ":"))
    with open(__file__, "rb") as source:
        source_sha = hashlib.sha256(source.read()).hexdigest()
    return {
        "manifest_version": MANIFEST_VERSION, "tool_version": __version__,
        "run_id": binascii.hexlify(os.urandom(16)).decode("ascii"),
        "environment_id_supplied": args.environment_id,
        "probe_results": [],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool_source_sha256": source_sha,
        "model_sha256_supplied": args.model_sha256.lower(),
        "engine_build_reported": reported,
        "engine_build_supplied": args.engine_build,
        "workload_sha256": hashlib.sha256(workload.encode("ascii")).hexdigest(),
        "settings": {
            "mode": args.mode, "probes_planned": len(probes),
            "probe_set": "custom" if args.probes else "built-in",
            "seed": args.seed, "max_tokens": args.max_tokens, "temperature": 0,
            "timeout_seconds": args.timeout, "hit_tolerance": args.hit_tolerance,
            "hit_check": "skipped" if args.skip_hit_check else "on",
        },
    }


def manifest_digest(manifest):
    """Detect accidental edits to private run metadata, including probe order."""
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def identity_digests(args, props):
    """Private fingerprints for exact comparisons. These cannot prove the weights loaded."""
    fields = {
        "requested_model": args.model,
        "reported_model": args.serving_identity.get("model"),
        "reported_model_file": props.get("model_file") or None,
        "system_fingerprint": args.serving_identity.get("system_fingerprint"),
    }
    return {key: hashlib.sha256(value.encode("utf-8")).hexdigest() if value is not None else None
            for key, value in fields.items()}


def write_manifest(path, manifest, text):
    manifest["summary_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest["manifest_sha256"] = manifest_digest(manifest)
    # Exclusive create and private permissions from the first byte.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        os.fchmod(fd, 0o600)
        json.dump(manifest, fh, indent=2, allow_nan=False)
        fh.write("\n")


TOOL = "llm-cachecheck "


def is_report(path, tool=TOOL):
    """True for a full report of this command. Only such a file may be replaced."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return False
    return (isinstance(data, dict) and str(data.get("tool")).startswith(tool)
            and {"mode", "summary", "probes"} <= set(data))


def is_device(path):
    """/dev/null, /dev/stdout or a named pipe. There is no earlier text to lose."""
    return (os.path.abspath(path).startswith(("/dev/std", "/dev/fd/")) or
            os.path.exists(path) and not os.path.isfile(path) and not os.path.isdir(path))


def report_problem(path, probes, tool=TOOL):
    """Why the report must not go to this path, or None."""
    if not path:
        return "it needs a file name"
    if is_device(path):
        return None
    if os.path.isdir(path):
        return "%s is a folder" % path
    if os.path.exists(path):
        if probes and os.path.exists(probes) and os.path.samefile(path, probes):
            return "%s is the file of --probes" % path
        if os.path.getsize(path) and not is_report(path, tool):
            return "%s exists and is not an earlier report of this command" % path
    folder = os.path.dirname(os.path.realpath(path))
    while not os.path.exists(folder):
        folder = os.path.dirname(folder)
    return None if os.path.isdir(folder) and os.access(folder, os.W_OK) else "cannot write to %s" % folder


def keep_earlier(path):
    """Move an earlier report to a free name with its own date. Returns that name."""
    root, end = os.path.splitext(path)
    stamp = time.strftime("-%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(path)))
    for extra in [""] + ["-%d" % i for i in range(2, 1000)]:
        new = root + stamp + extra + end
        try:
            os.close(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL))    # takes the name
        except FileExistsError:
            continue
        os.replace(path, new)
        return new
    raise OSError("no free name for the earlier report %s" % path)


def write_report(args, report, tool=TOOL):
    """Write the whole report beside its place first. Returns (path, name of a kept earlier report)."""
    text = json.dumps(report, indent=1)
    if is_device(args.out):
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
        return args.out, None
    target = os.path.realpath(args.out)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    root, draft = target, None
    for i in range(1000):
        draft = "%s.%d-%d.tmp" % (root, os.getpid(), i)
        try:
            fh = open(draft, "x", encoding="utf-8")
            break
        except FileExistsError:
            continue
    try:
        with fh:
            fh.write(text)
    except BaseException:
        os.remove(draft)
        raise
    # Look again, because a run takes its time.
    problem = report_problem(args.out, args.probes, tool)
    if problem:
        sys.stderr.write("%s. It was not changed.\n" % problem)
        return draft, None
    kept = None
    if args.out_is_default and os.path.exists(target) and os.path.getsize(target):
        kept = keep_earlier(target)
    if os.path.exists(target):
        os.chmod(draft, os.stat(target).st_mode & 0o777)
    os.replace(draft, target)
    return args.out, kept


def run_shared(args, probes):
    """Use the regular probe design, retaining only counts across probes."""
    save = args.out != "-"
    if save and os.path.lexists(args.out):
        sys.stderr.write("Choose a new output file or use --out -.\n")
        return 2
    private = args.private_manifest
    if private:
        if (os.path.lexists(private) or
                (save and os.path.realpath(private) == os.path.realpath(args.out))):
            sys.stderr.write("Use a distinct, new private manifest file.\n")
            return 2
        os.makedirs(os.path.dirname(os.path.abspath(private)), mode=0o700, exist_ok=True)
    if save:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    props = server_props(args) if args.mode == "llamacpp" else {}
    if private:
        manifest = manifest_data(args, probes, props)
        if manifest is None:
            sys.stderr.write("No recognized build reported. Supply --engine-build.\n")
            return 2
    slots = token_count(props.get("total_slots"))
    multiple_slots = slots > 1 if slots else None
    nonce = binascii.hexlify(os.urandom(4)).decode()
    failed = valid = diverged = unknown = reuse = truncated = 0
    inconsistent = False
    invalid_response_id = False
    for i, probe in enumerate(probes, 1):
        try:
            r = run_probe(probe, i, args, nonce)
        except RequestError as exc:
            # Error bodies can echo conversation text, identifiers and URLs.
            failed += 1
            invalid_response_id |= isinstance(exc, ResponseIDError)
            if private:
                manifest["probe_results"].append("failed")
            continue
        if private:
            manifest["probe_results"].append(
                "invalid" if not r["valid"] else
                "different" if r["paths_differ"] else "same")
        valid += r["valid"]
        diverged += r["valid"] and r["paths_differ"]
        unknown += r["telemetry_unknown"]
        truncated += r["truncated"]
        inconsistent |= r["inconsistent_comparison"]
        reuse += any(r["recompute_cached_tokens"])
        del r

    n = len(probes)
    verified = 0 if args.skip_hit_check else valid
    issues = []
    if failed:
        issues.append("request_failed")
    if invalid_response_id:
        issues.append("invalid_response_id")
    if args.serving_identity_changed:
        issues.append("serving_identity_changed")
    if inconsistent:
        issues.append("inconsistent_comparison")
    if args.skip_hit_check:
        issues.append("hit_check_skipped")
    if unknown:
        issues.append("telemetry_unknown")
    if reuse:
        issues.append("recompute_cache_reuse")
    if props.get("invalid_props"):
        issues.append("invalid_server_properties")
    if multiple_slots:
        issues.append("multiple_slots")
    if valid < MIN_VALID_SHARE * n:
        issues.append("low_coverage")
    code = 2 if issues else int(bool(diverged))
    # Build from fixed labels and counters. Never embed server strings,
    # exception text, paths, model details or the raw per-probe results.
    report = {
        "schema_version": 1, "tool": "llm-cachecheck", "tool_version": __version__,
        "mode": args.mode, "hit_tolerance": args.hit_tolerance,
        "probe_set": "custom" if args.probes else "built-in",
        "outcome": ("no_difference_detected", "divergence", "inconclusive")[code],
        "issues": issues,
        "summary": {
            "probes_planned": n, "probes_failed": failed,
            "probes_inconclusive": n - failed - valid,
            "probes_valid": valid, "probes_diverged": diverged,
            "probes_verified": verified, "probes_telemetry_unknown": unknown,
            "probes_truncated": truncated,
            "probes_recompute_reuse": reuse,
            "hit_check": "skipped" if args.skip_hit_check else "on",
            "valid_coverage_percent": round(100 * valid / n, 2),
            "verified_coverage_percent": round(100 * verified / n, 2),
            "multiple_slots": multiple_slots,
        },
    }
    report.update(request_settings(args))
    text = json.dumps(report, indent=2) + "\n"
    # Reserve the public destination before writing any private data.
    output = (open(args.out, "x", encoding="utf-8", newline="\n")
              if save else nullcontext())
    with output as fh:
        if private:
            manifest["identity_sha256"] = identity_digests(args, props)
            write_manifest(private, manifest, text)
        if save:
            fh.write(text)
    sys.stdout.write(text)
    return code


class ShareParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's normal errors include user input and probe-file paths.
        self.exit(2, "Invalid arguments or probe file. Check --help.\n")


class _ProbeValue(argparse.Action):
    """A later argument must not silently replace the planned workload."""
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None)
        if previous is not None and previous != values:
            raise argparse.ArgumentError(self, "conflicting values")
        setattr(namespace, self.dest, values)


# Keep the menu and dispatch in sync. No plugin lookup or imports from user input.
_COMMAND_GROUPS = (
    ("Start here", (
        ("demo", "demo", "see it work, no server needed"),
        ("check", "check", "test your model server"),
        ("compare", "compare", "see what changed between two runs"),
        ("replay", "replay", "test your own agent session after a restart"),
    )),
    ("Look closer at a server", (
        ("repeat", "repeat", "ask many times, or many at once"),
        ("hosted", "hosted", "test a paid API, with the number of calls shown first"),
        ("local", "local_runtime", "choose the local server settings yourself"),
        ("doctor", "doctor", "see if the cache numbers can be trusted"),
        ("serial", "serial_trial", "run a fixed order of requests"),
        ("concurrency", "concurrency", "compare recorded serial and shared batches"),
    )),
    ("Use your own conversations", (
        ("record", "record", "record what your app sends"),
        ("inspect", "inspect_export", "verify an Inspect AI sample against a request log"),
        ("convert", "log_convert", "turn LiteLLM logs into conversations"),
        ("chat", "recorded_chat", "check recorded chats again"),
    )),
    ("Check scores and decisions", (
        ("collect", "collect", "answer your questions with and without the cache"),
        ("eval", "evaluation", "see if a grade changed"),
        ("score-gate", "score_gate", "stop a release that lost a right answer"),
        ("scores", "scores", "sum up a file of scores"),
        ("stability", "stability", "see if a reply, ranking or label holds"),
        ("controls", "controls", "compare with matched examples"),
        ("study", "study", "join results from several places"),
    )),
)
_COMMANDS = {name: module for _, group in _COMMAND_GROUPS for name, module, _ in group}
_GUIDES = "https://github.com/aditi-p31/cache-divergence-study/tree/main/cachecheck"


def _menu(groups=_COMMAND_GROUPS):
    lines = []
    for title, group in groups:
        lines.extend(("", title))
        lines.extend("  llm-cachecheck %-12s %s" % (name, purpose) for name, _, purpose in group)
    return "\n".join(lines)


def _start():
    """The first screen: four commands and where to find the rest."""
    return "\n".join((
        "CacheCheck shows if prompt caching changes your model's answers.",
        _menu(_COMMAND_GROUPS[:1]), "",
        "Add --help to a command to see how it works.",
        "Everything else: llm-cachecheck help",
        "Guides: " + _GUIDES))


def _help():
    return "\n".join(("CacheCheck shows if prompt caching changes your model's answers.",
                      _menu(), "", "Add --help to a command to see how it works.",
                      "Guides: " + _GUIDES))


def _is_address(word):
    """A server address or port in the place of a command."""
    return bool(re.match(r"https?://", word) or re.fullmatch(r"localhost|\d{2,5}|[\w.-]+:\d{2,5}(/.*)?", word))


def _run_command(name, argv):
    from importlib import import_module
    module = import_module("." + _COMMANDS[name], __package__)
    if argv or name in ("demo", "check", "doctor"):
        code = module.main(argv)
        if code == 2 and name != "check" and "--help" not in argv:
            sys.stderr.write("How it works: llm-cachecheck %s --help\n" % name)
        return code
    # Without a file or an option there is nothing to do yet. Show how it works.
    if isinstance(getattr(module, "START", None), str):
        print(module.START)
        return 2
    try:
        module.main(["--help"])
    except SystemExit:
        pass
    return 2


def main(argv=None, parser=argparse.ArgumentParser):
    argv = list(sys.argv[1:] if argv is None else argv)
    if __package__ and argv in ([], ["--help"], ["-h"], ["help"]):
        print(_help() if argv == ["help"] else _start())
        # An empty command in a script must not look like a passed check.
        return 0 if argv else 2
    if __package__ and len(argv) == 2 and argv[0] == "help":
        argv = [argv[1], "--help"]
    if argv and argv[0] in _COMMANDS:
        # Keep the standalone, single-file probe free of import-time dependencies.
        if not __package__:
            sys.stderr.write("Install llm-cachecheck to use these commands. The standalone probe accepts --help.\n")
            return 2
        return _run_command(argv[0], argv[1:])
    if __package__ and argv and not argv[0].startswith("-"):
        if _is_address(argv[0]):
            return _run_command("check", argv)
        import difflib
        near = difflib.get_close_matches(argv[0], _COMMANDS, 1)
        sys.stderr.write("There is no command %s.%s All commands: llm-cachecheck help\n" % (
            ascii(argv[0])[:60], " Did you mean %s?" % near[0] if near else ""))
        return 2
    # Select safe diagnostics before parsing, including argparse abbreviations.
    if any(a.startswith("--sh") for a in argv):
        try:
            return run_cli(argv, ShareParser)
        except (Exception, KeyboardInterrupt):
            # A traceback can expose the URL, probe data or output path.
            sys.stderr.write("Cannot complete aggregate report. Check server "
                             "settings, input and output destination.\n")
            return 2
    try:
        return run_cli(argv, parser)
    except KeyboardInterrupt:
        sys.stderr.write("\nStopped. No report was saved.\n")
        return 2


def run_cli(argv, parser):
    ap = parser(
        description="Measure how often prompt caching changes the answers of a model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="The command llm-cachecheck check finds the server, its mode and the model by itself."
        if __package__ else None)
    ap.add_argument("--base-url", required=True,
                    help="server root, e.g. http://127.0.0.1:8080")
    ap.add_argument("--mode", choices=["llamacpp", "one-server",
                                       "two-servers"],
                    default="llamacpp",
                    help="llamacpp (default): one llama.cpp server. "
                         "one-server: one vLLM or SGLang server with prefix "
                         "caching on; the recompute path uses a fresh "
                         "cache_salt per request. two-servers: vLLM, SGLang "
                         "or another OpenAI-compatible stack, with a second "
                         "server that has prefix caching off")
    ap.add_argument("--nocache-url",
                    help="two-servers mode: same model, prefix caching off")
    ap.add_argument("--model", default=None,
                    help="model name to send (needed by vLLM and SGLang)")
    ap.add_argument("--probes", metavar="FILE", action=_ProbeValue,
                    help="your own two-turn conversations, as JSON Lines, "
                         "in place of the %d built-in ones" % len(PROBES))
    ap.add_argument("--n", type=int, action=_ProbeValue,
                    help="number of probes to run (default: all)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0,
                    help="sampling temperature, 0 to 2 (default 0). Above 0 the "
                         "server must repeat an answer when the seed is the same")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--hit-tolerance", type=int, default=None,
                    help="tokens the cache hit may fall short by (default "
                         "1 for llamacpp, 64 for the other modes, the block "
                         "size of vLLM since 0.34.0)")
    ap.add_argument("--skip-hit-check", action="store_true",
                    help="for servers that report no cached tokens; the "
                         "cache hit is then assumed, not confirmed. Not "
                         "available with --mode one-server")
    ap.add_argument("--completions", action="store_true",
                    help="ask /v1/completions with plain text, for base models "
                         "and servers without a chat template. Your own "
                         "conversations are sent as written")
    ap.add_argument("--logprobs", action="store_true",
                    help="also compare the score (log probability) of each "
                         "token, to see a change that did not reach the text")
    ap.add_argument("--no-salt", action="store_true",
                    help="two-servers mode, for servers that refuse the "
                         "cache_salt field. Restart the caching server before "
                         "each run")
    ap.add_argument("--api-key", default=os.environ.get("CACHECHECK_API_KEY"))
    ap.add_argument("--share-only", action="store_true",
                    help="print and save aggregate JSON only. Inconclusive "
                         "results take precedence over differences")
    ap.add_argument("--private-manifest", metavar="PATH",
                    help="create separate private provenance file (POSIX, "
                         "requires --share-only and --model-sha256)")
    ap.add_argument("--model-sha256", help="model or model-manifest SHA-256, 64 hex digits")
    ap.add_argument("--engine-build", help="engine version or commit for the "
                    "private manifest, e.g. vLLM-0.33.0 or b12138-f7b41cca4")
    ap.add_argument("--environment-id", help="optional private label for hardware "
                    "and server settings, e.g. gpu1-bf16-single")
    ap.add_argument("--out", help="report file (cachecheck_report.json, or a "
                    "new cachecheck_summary.json with --share-only). Use "
                    "--share-only --out - for stdout only")
    ap.add_argument("--baseline", metavar="REPORT",
                    help="an earlier report of the same check. Exit code 1 then means a new "
                         "difference. The ones in that report are known")
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args(argv)
    args.response_ids = {}
    args.serving_identity = {}
    args.serving_identity_changed = False
    if args.model is not None and not args.model.strip():
        ap.error("--model needs a nonempty value")
    if args.max_tokens <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("invalid generation settings")
    if not 0 <= args.temperature <= 2:
        ap.error("--temperature must be between 0 and 2")
    args.temperature = args.temperature or 0
    if args.private_manifest is not None:
        if (not args.share_only or args.private_manifest in ("", "-") or
                not any(a.split("=")[0] == "--private-manifest" for a in argv)):
            ap.error("--private-manifest needs --share-only and a file path")
        if not hasattr(os, "fchmod"):
            ap.error("private manifests require POSIX file permissions")
        if not re.fullmatch("[0-9a-fA-F]{64}", args.model_sha256 or ""):
            ap.error("supply --model-sha256 with 64 hexadecimal digits")
        if args.engine_build is not None and not engine_build(args.engine_build):
            ap.error("invalid --engine-build")
        if args.environment_id is not None and not re.fullmatch(
                r"[A-Za-z0-9._-]{1,64}", args.environment_id):
            ap.error("invalid --environment-id")
        if args.api_key and args.api_key in (args.engine_build, args.model_sha256,
                                             args.environment_id):
            ap.error("invalid private manifest identity")
    elif any(v is not None for v in (args.engine_build, args.model_sha256, args.environment_id)):
        ap.error("provenance options require --private-manifest")
    if args.out == "-" and not args.share_only:
        ap.error("stdout-only reports require --share-only")
    args.out_is_default = args.out is None
    if args.out is None:
        args.out = ("cachecheck_summary.json" if args.share_only
                    else "cachecheck_report.json")
    if args.mode == "two-servers" and not args.nocache_url:
        ap.error("--mode two-servers needs --nocache-url")
    if args.nocache_url and same_server(args.base_url, args.nocache_url):
        ap.error("--base-url and --nocache-url are the same server. Give a "
                 "second one that has prefix caching off")
    if args.nocache_url and args.mode != "two-servers":
        ap.error("--nocache-url needs --mode two-servers; add it, or drop "
                 "--nocache-url")
    if args.logprobs and args.share_only:
        ap.error("--logprobs cannot be used with --share-only")
    if args.baseline and args.share_only:
        ap.error("--baseline needs the full report. For --share-only use llm-cachecheck compare")
    if args.no_salt and args.mode != "two-servers":
        ap.error("--no-salt needs --mode two-servers")
    if args.private_manifest is not None and (args.completions or args.no_salt or args.temperature):
        ap.error("--private-manifest does not record --completions, --no-salt or --temperature yet")
    if args.mode == "one-server" and args.skip_hit_check:
        ap.error("--skip-hit-check cannot be used with --mode one-server: "
                 "without cached-token counts the tool cannot tell whether "
                 "the server honoured cache_salt. Use --mode two-servers.")
    probe_sha = None
    if args.probes:
        try:
            all_probes, probe_sha = load_probes(args.probes)
        except OSError as exc:
            ap.error("cannot read --probes file: %s" % exc)
        except ProbeFileError as exc:
            ap.error("--probes file: %s" % exc)
    else:
        all_probes = builtin_probes()
    if args.n is None:
        args.n = len(all_probes)
    if not 1 <= args.n <= len(all_probes):
        ap.error("--n must be between 1 and %d" % len(all_probes))
    if args.hit_tolerance is None:
        args.hit_tolerance = 1 if args.mode == "llamacpp" else 64
    if args.hit_tolerance < 0:
        ap.error("--hit-tolerance must be nonnegative")
    if args.share_only:
        return run_shared(args, all_probes[:args.n])
    problem = report_problem(args.out, args.probes)
    if problem:
        ap.error("--out: %s. Nothing was changed. Choose a new name" % problem)
    if args.baseline:
        from importlib import import_module
        compare = import_module(".compare", __package__) if __package__ else import_module("compare")
        try:
            baseline = compare.load_report(args.baseline)
        except compare.NotComparable as exc:
            ap.error("--baseline: %s" % exc)
        if os.path.exists(args.out) and not args.out_is_default and os.path.samefile(args.out, args.baseline):
            ap.error("--out and --baseline are the same file")

    props = server_props(args) if args.mode == "llamacpp" else {}
    if props.get("invalid_props"):
        print("Warning: invalid server properties. Check the llama.cpp "
              "slot count manually.")
    slots = props.get("total_slots")
    if slots not in (None, 1):
        print("Warning: the server has %d slots. Restart it with -np 1 so "
              "other requests cannot share or evict its cache." % slots)

    nonce = binascii.hexlify(os.urandom(4)).decode()
    probes = all_probes[:args.n]
    results, failures, began = [], 0, time.monotonic()
    for i, probe in enumerate(probes, 1):
        if i == 2 and len(probes) > 3:
            minutes = (time.monotonic() - began) * (len(probes) - 1) / 60
            if minutes >= 1:
                print("About %.0f more minutes for all %d. For a quick look, stop it and add --n 3."
                      % (minutes, len(probes)), flush=True)
        try:
            r = run_probe(probe, i, args, nonce)
        except RequestError as exc:
            failures += 1
            if i == 1 and isinstance(getattr(exc.__context__, "reason", None), ConnectionRefusedError):
                print("No server answers at this address. Start it, or check %s." % (
                    "--base-url and --nocache-url" if args.nocache_url else "--base-url"))
                return 2
            print("probe %2d/%d: request failed: %s" % (i, len(probes), exc))
            continue
        results.append(r)
        print("probe %2d/%d: %s" % (i, len(probes), status_line(r)))

    valid = [r for r in results if r["valid"]]
    diverged = [r for r in valid if r["paths_differ"]]
    # A text comparison without a cache hit says nothing about the cache.
    no_hit = [r for r in valid if 0 in [x["cached_tokens"] for x in r["cache_path"]]]
    reasons = {}
    for r in results:
        for p in r["problems"]:
            key = p.split(":")[0] if "cache hit covered" not in p \
                else "cache hit too short"
            reasons[key] = reasons.get(key, 0) + 1
    summary = {"probes_planned": len(probes), "probes_failed": failures,
               "probes_valid": len(valid), "probes_diverged": len(diverged),
               "probes_truncated": sum(r["truncated"] for r in results),
               "serving_identity_changed": args.serving_identity_changed,
               "inconclusive_reasons": reasons,
               "hit_check": "skipped" if args.skip_hit_check else "on",
               "cache_use": ("confirmed" if valid and not args.skip_hit_check else
                             "none reported" if no_hit else "not confirmed")}
    if args.logprobs:
        summary["scores"] = score_summary(valid)
    report = {"tool": "llm-cachecheck " + __version__, "mode": args.mode,
              "base_url": args.base_url, "nocache_url": args.nocache_url,
              "model": args.model, "max_tokens": args.max_tokens,
              "seed": args.seed, "server_props": props,
              "probe_set": "own file" if args.probes else "built-in",
              "probe_file_sha256": probe_sha,
              "summary": summary, "probes": results, "method": CITATION}
    report.update(request_settings(args))
    written, kept = write_report(args, report)

    print()
    example = next((r for r in diverged if r["first_difference_char"] is not None), None)
    if example and not args.probes:
        print("Same conversation, same settings, two answers (probe %d):\n" % example["probe"])
        show_change(probes[example["probe"] - 1]["followup"], example)
        print()
    if not valid:
        print("Inconclusive: no valid comparisons.")
    elif no_hit:
        print("%d of %d answers were different on the two paths." % (len(diverged), len(valid)))
        print("For %d of them the server reported no cache hit, so they say nothing "
              "about the cache." % len(no_hit))
    else:
        print("%d of %d answers changed with the cache on." % (len(diverged), len(valid)))
    if args.logprobs:
        print(score_words(summary["scores"]))
    if len(valid) < len(probes):
        print("%d of %d probes were not valid:" % (len(probes) - len(valid),
                                                    len(probes)))
        if failures:
            print("  request failed: %d" % failures)
        for key, n in sorted(reasons.items()):
            print("  %s: %d" % (key, n))
        if "turn-1 answer too short to confirm the cache hit" in reasons:
            print("Ask for longer turn-1 answers (and keep --max-tokens high "
                  "enough) so the cache hit can be confirmed.")
        if args.temperature and any(k.endswith("path did not repeat") or k == "turn 1 did not repeat"
                                    for k in reasons):
            print("The same request with the same seed gave two answers, so this server "
                  "may not use the seed. Check it with --temperature 0.")
        if args.mode == "llamacpp":
            print("For a clean check, run llama-server with -np 1 and "
                  "--cache-ram 0, and send it no other traffic.")
        elif args.mode == "one-server":
            if any(k.startswith("recompute path reused") for k in reasons):
                print("The recompute path reused cached tokens although "
                      "each request had a fresh cache_salt, so this server "
                      "seems to ignore cache_salt. Use --mode two-servers.")
            print("Make sure the server has prefix caching on and gets no other traffic. "
                  "It must report cached tokens: start vLLM with --enable-prompt-tokens-details, "
                  "SGLang with --enable-cache-report.")
        else:
            print("Make sure both servers serve the same model with the same "
                  "settings, report cached tokens, and get no other traffic.")
    if args.skip_hit_check and not no_hit:
        print("This is a comparison of the texts only. Cache hits were assumed, not "
              "confirmed (--skip-hit-check).")
    if kept:
        print("The earlier report was kept as %s" % kept)
    print("Report written to %s" % written)
    if args.probes:
        print("The report holds every answer to your conversations, so keep "
              "it private if they are. The result block below holds no "
              "conversation text.")
        if failures:
            print("Lines above that say 'request failed' quote the server's "
                  "error message, which can repeat text from your "
                  "conversations, so share only the result block.")
    print()
    print(result_block(args, props, summary,
                       time.strftime("%Y-%m-%d %H:%M", time.gmtime())))
    print("To share this result (optional), open: " + SHARE_URL)
    print("Method: " + CITATION)

    if args.serving_identity_changed:
        print("Inconclusive: model or server fingerprint changed during the run.")
        return 2
    if args.baseline:
        print()
        try:
            found = compare.changes(baseline, compare.load_report(written))
        except compare.NotComparable as exc:
            print("No comparison with --baseline: %s." % exc)
            return 2
        compare.show_changes(found)
        return found["exit_code"]
    if any(r not in no_hit for r in diverged):
        return 1
    if failures or len(valid) - len(no_hit) < MIN_VALID_SHARE * len(probes):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
