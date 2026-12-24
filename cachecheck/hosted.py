#!/usr/bin/env python3
"""Compare the answers of a hosted model on prompt-cache hits and misses.

Sends the same request to a provider's API several times, with your own key.
Some calls should read the provider's prompt cache and some should not. A probe
counts only when the provider's own usage numbers show which call read the
cache, when the misses agree with each other and when the hits agree with each
other. A saved run, or calls that your own code saved, can be checked offline.

  python hosted.py --provider anthropic --model MODEL --dry-run
  python hosted.py --provider anthropic --model MODEL --yes
  python hosted.py --provider anthropic --from-responses FOLDER
  llm-cachecheck-hosted ...                 (installed command)

The calls cost money. The command prints the plan first and sends nothing
without --yes. The key is read from an environment variable and is never
written anywhere. See reference/HOSTED.md in the CacheCheck repository.

A probe that differs is tested once more. It counts only if the second test gives
the same two answers again. --no-confirm switches that off.

Exit status, for runs with at least 80% of the planned probes valid: 0 no valid
probe differs, 1 at least one does and was confirmed. Every other run is
inconclusive and exits 2. A failure of the command also exits 2.

Standard library only. Python 3.8 or newer.
"""

import argparse
import base64
import binascii
from collections import Counter
import email.utils
import hashlib
import http.client
import ipaddress
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    import llm_cachecheck as cc
    from llm_cachecheck import ci_report
else:
    import cachecheck as cc
    import ci_report


SCHEMA, SCHEMA_VERSION = "llm-cachecheck-hosted-report", 1
RUN_SCHEMA, RUN_FILE = "llm-cachecheck-hosted-run", "cachecheck-run.json"
DOCS_READ = "2026-12-21"
GUIDE = "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/HOSTED.md"
COMMAND = "llm-cachecheck-hosted"
REPORT_NAME, UNKNOWN_DATE = "cachecheck_hosted_report.json", "date of the calls unknown"
DATE = r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z"
EXTRA_CALLS = 10            # room for retries in the default --max-calls
BUILTIN_PROBES = 10
REPLY_BYTES = 16 * 1024 ** 2
MIN_REPEATS, MAX_REPEATS = 2, 5     # misses, and hits, of one probe
KEY_CHARS = 12              # a shorter value is no key: refused live, not masked offline
AGAIN = "confirm"           # folder of the second test, in the folder of its probe
SPAN = 40                   # characters of an answer around the first difference
ROLES = ("opening", "miss", "write", "hit")
FILE_NAME = re.compile(r"(opening|miss|write|hit)(?:-([1-9][0-9]?))?\.(request|response)\.json")
# A 429 with one of these codes is a spend or quota limit. Waiting does not help.
SPENT = {"credit_balance_exhausted", "organization_spend_limit_exceeded",
         "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
         "organization_usage_limit_exceeded", "enforced_spend_limit_reached",
         "quota_exceeded", "insufficient_quota"}


# Problems of a probe that only say that the model did not repeat its own answer.
MISSES_VARY, HITS_VARY = "recompute path did not repeat", "cache path did not repeat"
VARIES = {MISSES_VARY, HITS_VARY, "finish reason did not repeat"}
OTHER_MODEL = "a reply named another model"


class Unusable(cc.RequestError):
    """The call was answered, but the reply cannot be compared. Fails one probe."""


class Stop(Exception):
    """Send nothing more. What was measured so far stays in the report."""


def each_text(value, change, names=True):
    """The same JSON value with every text changed, and the names of fields if asked."""
    if isinstance(value, dict):
        return {change(k) if names else k: each_text(v, change, names) for k, v in value.items()}
    if isinstance(value, list):
        return [each_text(v, change, names) for v in value]
    return change(value) if isinstance(value, str) else value


class Secrets:
    """Removes the key, and account or request ids, from text."""

    IDS = re.compile(
        r"\b(?:org|req|proj|acct|user|wrkspc|resp|msg|chatcmpl)[-_][A-Za-z0-9_-]{6,}"
        r"|\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b|\b[0-9]{12}\b")
    MASKED = re.compile(r"[^\s\"',:]*\*{3,}[^\s\"',]*")

    def __init__(self, key=None, keep_ids=False, host=None):
        self.keep_ids, self.host, self.forms = keep_ids, host, []
        if key and len(key) >= KEY_CHARS:
            raw = key.encode("utf-8")
            forms = {key, urllib.parse.quote(key, safe=""), json.dumps(key)[1:-1],
                     base64.b64encode(raw).decode("ascii")}
            # A message that was cut can hold the start or the end of the key.
            forms.update(key[:n] for n in range(KEY_CHARS, len(key)))
            forms.update(key[-n:] for n in range(KEY_CHARS, len(key)))
            self.forms = sorted(forms, key=len, reverse=True)

    def key(self, text):
        for form in self.forms:
            text = text.replace(form, "[key removed]")
        return text

    def ids(self, text):
        return text if self.keep_ids or not text else self.IDS.sub("[id removed]", text)

    def name(self, text):
        """A model name for the output. Of a path only the file name, see ci_report.is_path()."""
        return text and ci_report.file_name(self.ids(self.key(text)))

    def clean(self, value):
        """Remove the key from every text of a report. The names of its fields stay."""
        return each_text(value, self.key, names=False)

    def message(self, text):
        """For text that a server or the system wrote about a call, not for answers."""
        text = self.ids(self.MASKED.sub("[masked key removed]", self.key(text)))
        if self.host and not self.keep_ids:
            text = re.sub(re.escape(self.host), "[address removed]", text, flags=re.I)
        text = "".join(c if c.isprintable() else " " for c in text)
        return text[:300]


# ---- Providers. Every name and limit below is from the pages in reference/HOSTED.md. ----

def count(mapping, *names):
    """One count that can have several names. Unknown if absent or in conflict."""
    found = [cc.token_count(mapping[n]) for n in names if mapping.get(n) is not None]
    return found[0] if found and None not in found and len(set(found)) == 1 else None


def total(*parts):
    return None if None in parts else sum(parts)


def sub(value, key):
    value = value.get(key) if isinstance(value, dict) else None
    return value if isinstance(value, dict) else {}


def texts(blocks, kind="text"):
    """Join the text of content blocks. Any other visible block is refused."""
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise Unusable("expected a list of content blocks")
    if any(b.get("type", kind) != kind or not isinstance(b.get("text"), str) for b in blocks):
        raise Unusable("expected a text answer")
    return "".join(b["text"] for b in blocks)


def split_system(messages):
    """For APIs that take the system text apart from the turns."""
    first = 0
    while first < len(messages) and messages[first]["role"] in ("system", "developer"):
        first += 1
    if any(m["role"] in ("system", "developer") for m in messages[first:]):
        raise ValueError("a system message after the first turn is not possible with this provider")
    return "\n\n".join(m["content"] for m in messages[:first]), messages[first:]


class Provider:
    """One API. off: a request can switch caching off. key: a field separates caches."""

    default_url = None
    key_env = None
    miss_by = "off"             # "off", "key" or None
    can_choose = False          # --miss-by is allowed
    isolation = None            # request field that separates caches
    min_tokens = 1024           # length that the built-in probes aim above
    temperature = None          # sent only if not None
    max_tokens = 1024           # room for models that think before they answer
    pause = 1.0
    page = None
    prompt_fields = ("messages",)
    # More fields that --extra-body cannot set, because the output could pass the plan's bound.
    refused = ()
    miss_text = ""
    no_miss_text = ""
    note = ""
    steadier = ""               # how to make the model repeat itself more often
    names_model = True          # --model is the name of a model, which a reply can repeat

    def proves_miss(self, model):
        """False if 0 tokens read is no proof of a miss on this model."""
        return True

    def path(self, model):
        raise NotImplementedError

    def headers(self, key):
        return {"Authorization": "Bearer " + key}

    def body(self, messages, args, cache, key):
        raise NotImplementedError

    def parse(self, data):
        raise NotImplementedError


class Anthropic(Provider):
    label = "Anthropic Messages API"
    default_url, key_env = "https://api.anthropic.com", "ANTHROPIC_API_KEY"
    min_tokens = 4096           # the longest minimum in the table of the page
    page = "https://platform.claude.com/docs/en/build-with-claude/prompt-caching"
    miss_text = "the request has no cache_control field"
    refused = ("tools",)        # server tools: the output can exceed max_tokens
    steadier = ("Turn thinking off with --extra-body '{\"thinking\": {\"type\": \"disabled\"}}'. "
                "For a model that takes a temperature, add --anthropic-version 2023-06-01 "
                "--temperature 0. Not every model takes these.")

    def path(self, model):
        return "/v1/messages"

    def headers(self, key):
        return {"x-api-key": key}

    def body(self, messages, args, cache, key):
        system, turns = split_system(messages)
        body = {"model": args.model, "max_tokens": args.max_tokens}
        if system:
            body["system"] = system
        body["messages"] = [{"role": m["role"], "content": m["content"]} for m in turns]
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if cache:
            body["cache_control"] = {"type": "ephemeral"}
        return body

    def parse(self, data):
        if data.get("type") != "message" or data.get("role") != "assistant":
            raise Unusable("expected a message")
        blocks = data.get("content")
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise Unusable("expected a list of content blocks")
        thought = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
        usage = sub(data, "usage")
        read = count(usage, "cache_read_input_tokens")
        written = count(usage, "cache_creation_input_tokens")
        return {"content": texts([b for b in blocks if b not in thought]),
                "reasoning": "".join(b["thinking"] for b in thought
                                     if isinstance(b.get("thinking"), str)),
                "finish_reason": {"end_turn": "stop", "stop_sequence": "stop",
                                  "max_tokens": "length"}.get(data.get("stop_reason")),
                "prompt_tokens": total(count(usage, "input_tokens"), read, written),
                "completion_tokens": count(usage, "output_tokens"),
                "cached_tokens": read, "written_tokens": written}


class Chat(Provider):
    """Chat Completions, as OpenAI documents it."""

    label = "OpenAI Chat Completions"
    default_url, key_env = "https://api.openai.com/v1", "OPENAI_API_KEY"
    can_choose, isolation = True, "prompt_cache_key"
    page = "https://developers.openai.com/api/docs/guides/prompt-caching"
    miss_text = ("the request sets prompt_cache_options.mode to explicit and marks no "
                 "breakpoint (GPT-5.6 and later)")
    note = ("OpenAI describes cached_tokens as the count of billed cache reads and says that a "
            "read at the cached price does not prove that stored state was reused.")
    limit_field = "max_completion_tokens"
    fixed = {"store": False}
    refused = ("best_of",)      # server-side completions, on the Completions page
    steadier = ("Turn thinking off with --extra-body '{\"reasoning_effort\": \"none\"}'. Not every "
                "model takes it.")

    def path(self, model):
        return "/chat/completions"

    def body(self, messages, args, cache, key):
        body = {"model": args.model,
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                self.limit_field: args.max_tokens}
        body.update(self.fixed)
        if args.temperature is not None:
            body["temperature"] = args.temperature
        self.control(body, args, cache, key)
        return body

    def control(self, body, args, cache, key):
        if args.miss_by == "off":
            body["prompt_cache_options"] = {"mode": "implicit" if cache else "explicit"}
        elif args.miss_by == "key":
            body[args.isolation] = key

    def parse(self, data):
        try:
            choice = cc.text_choice(data)
        except cc.RequestError as exc:
            raise Unusable(str(exc)) from None
        message, usage = choice["message"], sub(data, "usage")
        details = sub(usage, "prompt_tokens_details")
        counts = dict(usage, details=details.get("cached_tokens"))
        prompt = count(usage, "prompt_tokens")
        cached = count(counts, "details", "cached_tokens", "prompt_cache_hit_tokens")
        return {"content": message.get("content") or "",
                "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": prompt,
                "completion_tokens": count(usage, "completion_tokens"),
                "cached_tokens": cached,
                "written_tokens": count(details, "cache_write_tokens")}


class Responses(Chat):
    label = "OpenAI Responses"
    prompt_fields = ("input",)
    limit_field = "max_output_tokens"
    steadier = ("Turn thinking off with --extra-body '{\"reasoning\": {\"effort\": \"none\"}}'. "
                "Not every model takes it.")

    def path(self, model):
        return "/responses"

    def body(self, messages, args, cache, key):
        body = super().body(messages, args, cache, key)
        body["input"] = body.pop("messages")
        return body

    def parse(self, data):
        why = sub(data, "incomplete_details").get("reason")
        cut = data.get("status") == "incomplete" and why == "max_output_tokens"
        items = data.get("output")
        if (data.get("object") != "response" or data.get("error") is not None
                or not isinstance(items, list)
                or not (cut or data.get("status") == "completed")):
            raise Unusable("expected a completed response")
        blocks = []
        for item in items:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind == "message" and isinstance(item.get("content"), list):
                blocks += item["content"]
            elif kind != "reasoning":
                raise Unusable("expected a text answer")
        usage = sub(data, "usage")
        details = sub(usage, "input_tokens_details")
        return {"content": texts(blocks, "output_text"), "reasoning": "",
                "finish_reason": "length" if cut else "stop",
                "prompt_tokens": count(usage, "input_tokens"),
                "completion_tokens": count(usage, "output_tokens"),
                "cached_tokens": count(details, "cached_tokens"),
                "written_tokens": count(details, "cache_write_tokens")}


class Azure(Chat):
    label = "Azure OpenAI Chat Completions"
    default_url, key_env, fixed = None, "AZURE_OPENAI_API_KEY", {}
    page = "https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/prompt-caching"
    miss_text = Chat.miss_text + ", on Standard pay-as-you-go deployments"
    names_model = False         # but the name of a deployment
    note = ("The Azure page does not say whether a count of cached tokens proves that stored state "
            "was reused.")

    def headers(self, key):
        return {"api-key": key}


class DeepSeek(Chat):
    label = "DeepSeek Chat Completions"
    default_url, key_env = "https://api.deepseek.com", "DEEPSEEK_API_KEY"
    miss_by, can_choose, isolation = "key", False, "user_id"
    temperature, max_tokens = 0, 256
    pause = 5.0                 # the page says that building the cache takes seconds
    page = "https://api-docs.deepseek.com/guides/kv_cache"
    miss_text = "each miss has a user_id that no earlier call used"
    note = ""
    limit_field, fixed = "max_tokens", {"thinking": {"type": "disabled"}}
    steadier = ("By default this command already turns thinking off and sends a temperature of 0 "
                "to this provider.")


class Compatible(Chat):
    label = "OpenAI-compatible Chat Completions"
    default_url, key_env = None, "CACHECHECK_HOSTED_API_KEY"
    miss_by, can_choose, isolation = None, False, None
    temperature, max_tokens, page, note = 0, 256, None, ""
    no_miss_text = "Without --isolation-field there is no way to get a second miss."
    limit_field, fixed = "max_tokens", {}
    steadier = ("If the model thinks before it answers, turn that off with --extra-body and the "
                "field that your service documents.")


class Bedrock(Provider):
    label = "Amazon Bedrock Converse"
    key_env = "AWS_BEARER_TOKEN_BEDROCK"
    min_tokens = 4096
    page = "https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html"
    miss_text = "the request has no cachePoint"
    note = ("The API reference lists cacheReadInputTokens as not required. A miss without this "
            "field is not proven, and the probe is then inconclusive.")
    no_miss_text = ("Only for Anthropic Claude models does the Bedrock page say that a request "
                    "without cache controls is not cached. This model name does not show one. "
                    "Amazon Nova can reuse a cache and not report it.")
    # A model ID, one with a region prefix, or the ARN of either. The ARN of an application
    # inference profile does not show the model.
    CLAUDE = re.compile(r"(?:arn:[^/]*:(?:foundation-model|inference-profile)/)?"
                        r"(?:[a-z-]+\.)?anthropic\.claude-[A-Za-z0-9:._-]+")

    PROFILE = re.compile(r"arn:[^/]*:application-inference-profile/.+")
    # Limits and counts of the model parameter pages. They can hide in any depth of
    # additionalModelRequestFields, next to the maxTokens that this command sets.
    HIDDEN = {"max_tokens", "max_completion_tokens", "maxTokens", "max_gen_len", "maxTokenCount",
              "num_generations", "n"}
    steadier = ("Turn thinking off with --extra-body '{\"additionalModelRequestFields\": "
                "{\"thinking\": {\"type\": \"disabled\"}}}'. Not every model takes it.")

    def proves_miss(self, model):
        return bool(model and self.CLAUDE.fullmatch(model))

    def path(self, model):
        return "/model/%s/converse" % urllib.parse.quote(model, safe="")

    def body(self, messages, args, cache, key):
        system, turns = split_system(messages)
        body = {"messages": [{"role": m["role"], "content": [{"text": m["content"]}]}
                             for m in turns],
                "inferenceConfig": {"maxTokens": args.max_tokens}}
        if system:
            body["system"] = [{"text": system}]
        if args.temperature is not None:
            body["inferenceConfig"]["temperature"] = args.temperature
        # Converse has no explicit caching for OpenAI models, and Ergo takes no mark in messages.
        model = args.profile_model or args.model
        if cache and not re.search(r"\b(?:openai\.|amazon\.ergo)", model):
            body["messages"][-1]["content"].append({"cachePoint": {"type": "default"}})
        return body

    def parse(self, data):
        message = sub(sub(data, "output"), "message")
        blocks = message.get("content")
        if message.get("role") != "assistant" or not isinstance(blocks, list):
            raise Unusable("expected an assistant message")
        usage = sub(data, "usage")
        read = count(usage, "cacheReadInputTokens")
        written = count(usage, "cacheWriteInputTokens")
        return {"content": texts([b for b in blocks if not (isinstance(b, dict)
                                                           and "reasoningContent" in b)]),
                "reasoning": "",
                "finish_reason": {"end_turn": "stop", "stop_sequence": "stop",
                                  "max_tokens": "length"}.get(data.get("stopReason")),
                "prompt_tokens": total(count(usage, "inputTokens"), read, written),
                "completion_tokens": count(usage, "outputTokens"),
                "cached_tokens": read, "written_tokens": written}


class Gemini(Provider):
    label = "Google Gemini API (Interactions)"
    prompt_fields = ("input", "contents")
    refused = ("agent", "agent_config")     # an agent has a token limit of its own
    default_url = "https://generativelanguage.googleapis.com"
    key_env, miss_by, min_tokens = "GEMINI_API_KEY", None, 4096
    temperature, pause = 0, 5.0
    page = "https://ai.google.dev/gemini-api/docs/caching"
    no_miss_text = "Today this provider has no way to get a second miss for the same request."

    def path(self, model):
        return "/v1beta/interactions"

    def headers(self, key):
        return {"x-goog-api-key": key}

    def body(self, messages, args, cache, key):
        system, turns = split_system(messages)
        steps = []
        for m in turns:
            # The page asks for every step of the model's turn, as it was received.
            steps += m.get("native") or [
                {"type": "model_output" if m["role"] == "assistant" else "user_input",
                 "content": [{"type": "text", "text": m["content"]}]}]
        body = {"model": args.model, "input": steps, "store": False,
                "generation_config": {"max_output_tokens": args.max_tokens}}
        if system:
            body["system_instruction"] = system
        if args.temperature is not None:
            body["generation_config"]["temperature"] = args.temperature
        return body

    def parse(self, data):
        if "candidates" in data:
            return self.parse_generate_content(data)
        steps = data.get("steps")
        if (data.get("status") not in ("completed", "incomplete") or not isinstance(steps, list)
                or not all(isinstance(s, dict) for s in steps)
                or any(s.get("type") not in ("model_output", "thought") for s in steps)):
            raise Unusable("expected a completed interaction with a text answer")
        usage = sub(data, "usage")
        return {"content": "".join(texts(s.get("content")) for s in steps
                                   if s["type"] == "model_output"),
                "reasoning": "", "native": steps,
                "finish_reason": "stop" if data["status"] == "completed" else "length",
                "prompt_tokens": count(usage, "total_input_tokens"),
                # Thinking is reported apart from the answer. It is output too.
                "completion_tokens": total(
                    count(usage, "total_output_tokens"),
                    count(usage, "total_thought_tokens")
                    if usage.get("total_thought_tokens") is not None else 0),
                "cached_tokens": count(usage, "total_cached_tokens"), "written_tokens": None}

    @staticmethod
    def parse_generate_content(data):
        """The older generateContent reply. For saved responses only."""
        found = data["candidates"]
        if not isinstance(found, list) or len(found) != 1 or not isinstance(found[0], dict):
            raise Unusable("expected exactly one candidate")
        parts = sub(found[0], "content").get("parts")
        if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
            raise Unusable("expected a text answer")
        usage = sub(data, "usageMetadata")
        return {"content": texts([p for p in parts if not p.get("thought")]), "reasoning": "",
                "finish_reason": {"STOP": "stop", "MAX_TOKENS": "length"}.get(
                    found[0].get("finishReason")),
                "prompt_tokens": count(usage, "promptTokenCount"),
                "completion_tokens": count(usage, "candidatesTokenCount"),
                "cached_tokens": count(usage, "cachedContentTokenCount"), "written_tokens": None}


PROVIDERS = {"anthropic": Anthropic(), "openai-chat": Chat(), "openai-responses": Responses(),
             "azure": Azure(), "bedrock": Bedrock(), "deepseek": DeepSeek(),
             "gemini": Gemini(), "compatible": Compatible()}
# Request fields that this command sets itself. --extra-body cannot change them.
RESERVED = {"model", "messages", "input", "system", "system_instruction", "stream", "n",
            "store", "cache_control", "prompt_cache_options", "prompt_cache_key",
            "max_tokens", "max_completion_tokens", "max_output_tokens", "temperature", "modelId",
            "inferenceConfig", "generation_config"}
CACHE_FIELDS = {"cache_control", "prompt_cache_options", "prompt_cache_key",
                "prompt_cache_breakpoint", "prompt_cache_retention"}


def refused_fields(info, isolation, extra):
    """Names in --extra-body that this command sets itself or that could break its limits."""
    found = set(extra) & (RESERVED | set(info.refused) | {isolation})

    def search(value):
        if isinstance(value, dict):
            for name, inner in value.items():
                if name in info.HIDDEN:
                    found.add("additionalModelRequestFields: " + name)
                search(inner)
        elif isinstance(value, list):
            for inner in value:
                search(inner)

    if isinstance(info, Bedrock):
        search(extra.get("additionalModelRequestFields"))
    return sorted(found)


def calls_for(miss_by, repeats):
    """The calls of one probe after the opening call: (role, caching on, cache number)."""
    if miss_by == "off":
        # The second call writes the entry that all hits read.
        return [("miss", False, 0), ("write", True, 0), ("hit", True, 0)] + [
            ("miss", False, 0), ("hit", True, 0)] * (repeats - 1)
    if miss_by == "key":
        # Each miss starts a cache of its own. The hit after it reads that cache.
        return [(role, True, i) for i in range(1, repeats + 1) for role in ("miss", "hit")]
    return [("miss", True, 0), ("hit", True, 0), ("hit", True, 0)]


# ---- Probes ----

def digits(*parts):
    """A number that is always the same for the same parts."""
    return int(hashlib.sha256("/".join(map(str, parts)).encode("ascii")).hexdigest()[:8], 16)


# The second questions of --short-answers, in the order of the questions in builtin_probes. Many
# models word a long answer differently in each call. A word or a number leaves no room for that.
SHORT_FOLLOWUPS = (
    "Add up their counts. Reply with the total only, as a number.",
    "How many entries does aisle 1 have there? Reply with the number only.",
    "Which of these five crates is in the highest line of the register? Reply with its code only.",
    "What does the crate in line 7 hold? Reply with one word only.",
    "On which shelf is that crate? Reply with the number only.")


def builtin_probes(min_tokens, short=False):
    """Made-up warehouse registers. The same settings always give the same text."""
    things = ("valves", "hinges", "lamps", "ropes", "filters", "brackets", "cables", "seals")
    questions = (
        ("List the crates in aisle 3 in register order. Give code and count only.",
         "Explain in three sentences how you would add up their counts, then give the total."),
        ("Which aisle has the most entries in lines 1 to 40? Show the count for each aisle.",
         "Write a short note to the floor manager about that aisle."),
        ("Name the first five crates that hold valves, with their aisle.",
         "Suggest a walking order for them and give one reason for it."),
        ("Summarize lines 1 to 12 in four sentences.",
         "Rewrite the summary as a list with one line for each aisle."),
        ("Find the crate with the highest count in lines 1 to 60 and quote its line.",
         "Describe in two or three sentences how you would check that no line was missed."))
    probes = []
    for p in range(BUILTIN_PROBES):
        lines, words = [], 0
        # A word is at least one token in common tokenizers, so this passes the minimum.
        while words < min_tokens * 1.1:
            i = len(lines) + 1
            n = digits("register", p, i)
            line = ("Line %d: crate %s-%03d in aisle %d on shelf %d holds %d %s." % (
                i, "ABCDEFGH"[n % 8], n // 8 % 1000, n // 97 % 9 + 1, n // 1009 % 6 + 1,
                n // 7919 % 90 + 10, things[n // 31 % 8]))
            lines.append(line)
            words += len(line.split())
        first, follow = questions[p % len(questions)]
        follow = SHORT_FOLLOWUPS[p % len(questions)] if short else follow
        probes.append({"id": "register-%d" % (p + 1), "followup": follow, "messages": [
            {"role": "user", "content": "This is the made-up register of warehouse %d.\n\n%s\n\n%s"
                                        % (p + 1, "\n".join(lines), first)}]})
    return probes


def size(messages):
    """Bytes of the text and of the structure around it."""
    return len(json.dumps(messages, ensure_ascii=False).encode("utf-8", "surrogatepass"))


def make_plan(args, probes):
    """Calls and tokens. A token covers at least one byte, so bytes are an upper bound."""
    steps = calls_for(args.miss_by, args.repeats)
    extra = size(args.extra_body) if args.extra_body else 0
    high = rough = largest = 0
    short = 0
    for probe in probes:
        opening = size(probe["messages"]) + extra + 64
        target = opening + size([{"role": "user", "content": probe["followup"]}]) + 64
        high += opening + len(steps) * (target + args.max_tokens)
        rough += opening // 3 + len(steps) * (target // 3 + args.max_tokens)
        largest = max(largest, target + args.max_tokens)
        short += target // 4 < args.provider_info.min_tokens
    calls = len(probes) * (1 + len(steps))
    # Only a probe that differs is tested again. Its first answer is kept, so no opening call.
    again = len(probes) * len(steps) if args.confirm else 0
    most = calls + again + EXTRA_CALLS if args.max_calls is None else args.max_calls
    output = most * args.max_tokens if args.max_output_tokens is None else args.max_output_tokens
    return {"probes": len(probes), "calls_per_probe": 1 + len(steps), "calls": calls,
            "second_test_calls_per_probe": len(steps) if args.confirm else 0,
            "second_test_calls_at_most": again,
            "max_calls": most, "input_tokens_estimate": rough,
            "input_tokens_upper_bound": high + max(0, most - calls) * largest,
            "output_tokens_upper_bound": min(output, most * args.max_tokens),
            "max_output_tokens": output, "probes_that_look_too_short": short}


# ---- Live calls ----

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url):
    """The key goes to this address, so plain http is only for this computer."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        parts.port
    except ValueError:
        raise ValueError("the base URL is not valid") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("the base URL must start with https:// and name a host")
    if parts.username is not None or parts.query or parts.fragment:
        raise ValueError("the base URL must not hold a user name, a query or a fragment")
    if parts.scheme == "http" and not loopback(host):
        raise ValueError("plain http is refused, because the key would travel unprotected. "
                         "Use https")
    return host


def error_fields(raw):
    """(code words, message) of an error body, for all the documented shapes."""
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return set(), " ".join(raw.decode("utf-8", "replace").split())
    if not isinstance(data, dict):
        return set(), ""
    error = data.get("error")
    inner = error if isinstance(error, dict) else data
    codes = {str(inner[k]) for k in ("type", "code", "status", "__type")
             if isinstance(inner.get(k), str)}
    code = sub(inner, "details").get("error_code")
    if isinstance(code, str):
        codes.add(code)
    message = inner.get("message") or inner.get("Message") or (
        error if isinstance(error, str) else "")
    return codes, message if isinstance(message, str) else ""


def retry_hint(headers):
    """Seconds that the provider asks to wait, or None."""
    try:
        wait = float(headers.get("retry-after-ms") or "") / 1000
    except ValueError:
        value = headers.get("retry-after") or ""
        try:
            wait = float(value)
        except ValueError:
            try:
                wait = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, IndexError, OverflowError):
                return None
    return max(0.0, wait) if math.isfinite(wait) else None


class Client:
    """Sends the calls. Holds the caps, the pace and the bounded retry."""

    def __init__(self, args, plan, key, secrets, say):
        self.args, self.plan, self.key = args, plan, key
        self.secrets, self.say = secrets, say
        self.calls = self.retries = self.output = 0
        self.last = None
        handlers = [NoRedirect]
        if loopback(urllib.parse.urlsplit(args.base_url).hostname):
            handlers.append(urllib.request.ProxyHandler({}))
        self.opener = urllib.request.build_opener(*handlers)

    def once(self, url, raw):
        """One HTTP request. Returns (status, headers, body)."""
        request = urllib.request.Request(url, data=raw, method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("User-Agent", "llm-cachecheck/" + cc.__version__)
        if self.args.provider == "anthropic":
            request.add_header("anthropic-version", self.args.anthropic_version)
        for name, value in self.args.provider_info.headers(self.key).items():
            request.add_unredirected_header(name, value)
        try:
            with self.opener.open(request, timeout=self.args.timeout) as reply:
                body = reply.read(REPLY_BYTES + 1)
                if len(body) > REPLY_BYTES:
                    raise Unusable("the reply is too large")
                return reply.status, reply.headers, body
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.headers, exc.read(64 * 1024)

    def describe(self, status, codes, message):
        words = sorted(c for c in codes if re.fullmatch(r"[A-Za-z_.#:/-]{1,80}", c))
        text = "HTTP %d%s" % (status, " (%s)" % ", ".join(words) if words else "")
        if message and not self.args.no_text:
            text += ": " + message
        return self.secrets.message(text)

    def send(self, body):
        """Returns (decoded reply, seconds). Raises Unusable or Stop."""
        args = self.args
        url = args.base_url + args.provider_info.path(args.model)
        raw = json.dumps(body).encode("ascii")
        for attempt in range(args.retries + 1):
            if self.calls >= self.plan["max_calls"]:
                raise Stop("the limit of %d calls was reached" % self.plan["max_calls"])
            if self.output + args.max_tokens > self.plan["max_output_tokens"]:
                raise Stop("the next call could pass the limit of %d output tokens"
                           % self.plan["max_output_tokens"])
            if self.last is not None:
                time.sleep(max(0.0, self.last + args.pause - time.monotonic()))
            self.calls += 1
            self.retries += attempt > 0
            started, hint, wait_ok = time.monotonic(), None, True
            # Until the reply is read, assume that the whole answer was generated.
            self.output += args.max_tokens
            try:
                status, headers, reply = self.once(url, raw)
            except (OSError, http.client.HTTPException) as exc:
                reason = getattr(exc, "reason", None) or exc
                # The text of an HTTPException can be a line of the reply.
                quoted = args.no_text and isinstance(exc, http.client.HTTPException)
                problem = self.secrets.message("no complete reply (%s)" % (
                    not quoted and str(reason) or type(exc).__name__))
            else:
                if status == 200:
                    try:
                        data = cc.strict_json(reply.decode("utf-8"))
                    except (ValueError, RecursionError):
                        raise Unusable("the reply is not valid JSON") from None
                    if not isinstance(data, dict):
                        raise Unusable("the reply is not a JSON object")
                    return data, time.monotonic() - started
                codes, message = error_fields(reply)
                kind = headers.get("x-amzn-errortype")
                if kind:
                    codes.add(kind.split(":")[0])
                problem = self.describe(status, codes, message)
                limited = status == 429 or any("ThrottlingException" in c for c in codes)
                if limited or 400 <= status < 500:
                    self.output -= args.max_tokens      # refused, nothing was generated
                if not limited and status < 500:
                    hint_text = ""
                    if status == 400 and args.provider_info.can_choose and args.miss_by == "off":
                        hint_text = (". If the model is older than GPT-5.6, it does not take "
                                     "prompt_cache_options. Try --miss-by key")
                    raise Stop("the provider refused the call. %s%s" % (problem, hint_text))
                if codes & SPENT:
                    raise Stop("a spend or usage limit was reached. " + problem)
                wait_ok = headers.get("x-should-retry") != "false"
                hint = retry_hint(headers)
            finally:
                self.last = time.monotonic()
            if not wait_ok or attempt == args.retries:
                raise Stop("%s. %s" % (problem, "The provider asks not to retry" if not wait_ok
                                       else "Gave up after %d tries" % (attempt + 1)))
            wait = hint if hint is not None else min(30.0, 2.0 ** attempt) * (
                1 + random.random() / 4)
            if wait > args.max_wait:
                raise Stop("%s. The provider asks to wait %.0f seconds, more than --max-wait"
                           % (problem, wait))
            self.say("  %s. Next try in %.1f seconds" % (problem, wait))
            time.sleep(wait)
        raise AssertionError("not reached")

    def finish(self, reply):
        """Replace the assumed output by the reported one."""
        if reply["completion_tokens"] is not None:
            self.output += reply["completion_tokens"] - self.args.max_tokens


# ---- Judging. The same rules for live calls and for saved ones. ----

def same_request(body, isolation):
    """The request without the fields that only control caching."""
    def clean(value, top=False):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()
                    if k not in CACHE_FIELDS and not (top and k == isolation)}
        if isinstance(value, list):
            items = [clean(v) for v in value
                     if not (isinstance(v, dict) and set(v) == {"cachePoint"})]
            # One plain text block and a string are the same prompt.
            if (len(items) == 1 and isinstance(items[0], dict)
                    and set(items[0]) == {"type", "text"} and items[0]["type"] == "text"):
                return items[0]["text"]
            return items
        return value
    text = json.dumps(clean(body, True), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_reply(provider, data):
    try:
        reply = provider.parse(data)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise Unusable("the reply does not have the documented shape") from None
    if not isinstance(reply["finish_reason"], str):
        reply["finish_reason"] = None
    if (reply["cached_tokens"] is not None and reply["prompt_tokens"] is not None
            and reply["cached_tokens"] > reply["prompt_tokens"]):
        reply["cached_tokens"] = None
    for key, names in (("model", ("model", "modelVersion")),
                       ("system_fingerprint", ("system_fingerprint",))):
        value = next((data[n] for n in names if isinstance(data.get(n), str)), None)
        reply[key] = value
    return reply


def same_model(asked, named):
    """True if a reply names the model that was asked for, or a dated version of it."""
    asked, named = (re.sub("^models/", "", name) for name in (asked, named))
    if "/" not in asked or "/" not in named:        # some services leave the owner out
        asked, named = (name.rpartition("/")[2] for name in (asked, named))
    asked = re.sub("-latest$", "", asked)
    return bool(re.fullmatch(
        re.escape(asked) + r"(?:-latest|-\d{4}-\d{2}-\d{2}|-\d{8}|-\d{3,4})?", named))


def other_models(args, calls, secrets):
    """What to say about replies that name another model than the one asked for."""
    if not args.model or not args.provider_info.names_model:
        return []
    names = sorted({r["model"] for _, r, _ in calls if r["model"]})
    return ["%s: %s" % (OTHER_MODEL, ci_report.short_name(secrets.ids(name))) for name in names
            if not same_model(args.model, name) and name != secrets.ids(args.model)]


def identity_changed(groups):
    return any(len({r[key] for group in groups for r in group}) > 1
               for key in ("model", "system_fingerprint"))


def agree(replies, repeats):
    """True, False, or None if there are too few calls to say that they agree."""
    if not all(cc.same_answer(replies[0], r) for r in replies[1:]):
        return False
    return True if len(replies) >= repeats else None


def evaluate(calls, repeats, control, flaws=()):
    """calls: (role, reply, request hash). Returns what one probe shows.

    control: a miss can be proven with this provider. flaws: problems of the saved files."""
    paths = {role: [r for kind, r, _ in calls if kind == role] for role in ROLES}
    misses, hits = paths["miss"], paths["hit"]
    compared = misses + paths["write"] + hits
    problems = list(flaws) + ([] if control else [
        "this provider has no miss that the usage numbers can prove"])
    for name, found in (("miss", misses), ("hit", hits)):
        if len(found) < repeats and (control or name == "hit"):
            problems.append("only %d %s call%s, %d are needed"
                            % (len(found), name, "" if len(found) == 1 else "s", repeats))
    if len({h for role, _, h in calls if role != "opening"}) > 1:
        problems.append("the request changed between the calls")
    if identity_changed([compared]):
        problems.append("reported model or server fingerprint changed during run")
    if agree(misses, repeats) is False:
        problems.append(MISSES_VARY)
    if agree(hits, repeats) is False:
        problems.append(HITS_VARY)
    if not all(r["content"].strip() for r in misses + hits):
        problems.append("empty answer")
    if any(r["finish_reason"] not in ("stop", "length") for r in misses + hits):
        problems.append("missing or unsupported finish reason")
    elif any(len({r["finish_reason"] for r in path}) > 1 for path in (misses, hits)):
        problems.append("finish reason did not repeat")
    if len({r["prompt_tokens"] for r in compared if r["prompt_tokens"] is not None}) > 1:
        problems.append("prompt length changed")
    if any(not r["prompt_tokens"] or not r["completion_tokens"] for r in misses + hits):
        problems.append("missing or invalid token counts")
    if any(r["cached_tokens"] is None for r in hits):
        problems.append("cache hit not confirmed: the usage block has no count of cached tokens")
    elif any(r["cached_tokens"] == 0 for r in hits):
        problems.append("cache hit not confirmed: the provider reported 0 cached tokens")
    if any(r["cached_tokens"] is None for r in misses):
        problems.append("recompute path not confirmed: the usage block has no count of "
                        "cached tokens")
    elif any(r["cached_tokens"] for r in misses):
        problems.append("recompute path reused %d cached tokens"
                        % max(r["cached_tokens"] for r in misses))
    differs = bool(misses and hits) and not cc.same_answer(misses[0], hits[0])
    if misses and hits and not differs and len({r["finish_reason"] for r in misses + hits}) > 1:
        problems.append("same text with different finish reasons")
    problems = list(dict.fromkeys(problems))
    return {"truncated": any(r["finish_reason"] == "length" for r in compared),
            "valid": not problems, "problems": problems, "paths_differ": differs,
            "result": "inconclusive" if problems else "different" if differs else "same"}


def pair_counts(probes):
    """How often two calls gave different answers, for calls whose usage is known."""
    out = {}
    for name, left, right in (("miss_and_miss", "miss", "miss"), ("hit_and_hit", "hit", "hit"),
                              ("miss_and_hit", "miss", "hit")):
        pairs = differ = 0
        for calls in probes:
            shown = [("hit" if r["cached_tokens"] else "miss", r) for role, r, _ in calls
                     if role in ("miss", "hit") and r["cached_tokens"] is not None]
            for i, (a, x) in enumerate(shown):
                for b, y in shown[i + 1:]:
                    if (a, b) in ((left, right), (right, left)):
                        pairs += 1
                        differ += not cc.same_answer(x, y)
        out[name] = {"pairs": pairs, "different": differ}
    return out


def probes_needed(planned):
    """The smallest number of valid probes that reaches the share of llm-cachecheck."""
    return next(n for n in range(planned + 1) if n >= cc.MIN_VALID_SHARE * planned)


def judge(planned, results, control, stopped, changed, confirm=False):
    """Returns (outcome, exit code, issues), in the words and exit codes of llm-cachecheck.

    Too few valid probes come before a difference, as in llm-cachecheck --share-only. A model
    that varies by chance gives a valid probe that differs now and then. With confirm, a
    difference needs a second test that shows it again."""
    valid = [r for r in results if r["valid"]]
    failed = sum(r["result"] == "failed" or (r.get("second_test") or {}).get("status") == "failed"
                 for r in results)
    text = " ".join(p for r in results for p in r["problems"])
    issues = [code for code, found in (
        ("run_stopped", stopped), ("no_miss_control", not control), ("request_failed", failed),
        ("serving_identity_changed", changed), ("other_model", OTHER_MODEL in text),
        ("telemetry_unknown", "usage block has no count" in text),
        ("recompute_cache_reuse", "recompute path reused" in text),
        ("low_coverage", len(valid) < probes_needed(planned))) if found]
    # A reply of another model changes the identity, or makes every probe not valid.
    if changed or not control or "low_coverage" in issues:
        return "inconclusive", 2, issues
    if any(r["paths_differ"] for r in valid):
        if not confirm or any(counts(r, confirm) for r in valid):
            return "divergence", 1, issues
        return "inconclusive", 2, issues + ["difference_not_confirmed"]
    if stopped or failed:
        return "inconclusive", 2, issues
    return "no_difference_detected", 0, issues


def counts(entry, confirm):
    """True if the difference of this probe counts."""
    again = entry.get("second_test") or {}
    return entry["valid"] and entry["paths_differ"] and (not confirm or
                                                         again.get("status") == "confirmed")


def to_test_again(args, planned, results, kept, stopped):
    """The probes that need a second test: those that would make this run a divergence."""
    if not args.confirm:
        return []
    changed = identity_changed([[r for _, r, _ in one] for one in kept])
    if judge(planned, results, True, stopped, changed)[0] != "divergence":
        return []
    return [r for r in results if r["valid"] and r["paths_differ"]]


def second_test(args, first, calls, failure, secrets, flaws=()):
    """What the second test of one probe shows. calls is None if it was not run."""
    if calls is None:
        return {"status": "not_run", "valid": False, "problems": ["the second test was not run"],
                "calls": []}
    again = describe_probe(args, first["probe"], first["probe_id"], calls, failure, secrets, flaws)
    if len({c["request_sha256"] for e in (first, again) for c in e["calls"]
            if c["role"] != "opening"}) > 1:
        again["problems"].append("the request is not the one of the first test")
        again["valid"] = False

    def answers(entry):
        return [{c["answer_sha256"] for c in entry["calls"] if c["role"] == role}
                for role in ("miss", "hit")]

    status = ("failed" if failure is not None else "not_valid" if not again["valid"] else
              "confirmed" if answers(again) == answers(first) else
              "other_answers" if again["paths_differ"] else "no_difference")
    keep = ("valid", "problems", "paths_differ", "misses_agree", "hits_agree",
            "first_difference_char", "difference", "calls")
    return dict({"status": status}, **{k: again[k] for k in keep})


def second_line(again):
    status = again["status"]
    if status == "confirmed":
        return "CONFIRMED, the same two answers again (hits read %s tokens, misses read 0)" % (
            tokens_read(again, "hit"))
    return "not confirmed, " + {
        "no_difference": "the hits gave the same answer as the misses",
        "other_answers": "a difference, but not the same two answers as in the first test",
        "not_run": "the second test was not run"}.get(
            status, "the second test was not valid (%s)" % "; ".join(again["problems"]))


def agreement(results):
    """In how many probes the misses agreed with each other, and the hits."""
    out = {}
    for name in ("misses", "hits"):
        known = [r[name + "_agree"] for r in results if r[name + "_agree"] is not None]
        out[name + "_compared"], out[name + "_agreed"] = len(known), sum(known)
    return out


def second_step(untested, stopped, live, planned_known):
    """What to do next after a difference that was not confirmed, by what kept it open."""
    if stopped:
        for start, option in (("the limit of ", "--max-calls"),
                              ("the next call could pass the limit of ", "--max-output-tokens")):
            if stopped.startswith(start):
                return ("The limit left no room for every second test. Raise %s and run it again. "
                        "--dry-run prints how many calls the second tests can add. See %s" % (
                            option, GUIDE))
        return ("The run stopped before every second test was done. Remove the cause and run it "
                "again. See " + GUIDE)
    if untested and not live:
        return ("The saved calls hold no second test for %d of these probes. Put its calls into a "
                "folder %s inside the folder of the probe%s. See Check saved calls in "
                "reference/HOSTED.md" % (
                    untested, AGAIN, "" if planned_known else
                    ", or use --no-confirm to let one test decide"))
    return ("The difference can be chance, or it can be real and rare. Run it again with more "
            "probes (--n) or a higher --repeats, and keep the calls with --save. See " + GUIDE)


def explain(planned, results, issues, seen, steadier, stopped, live, planned_known):
    """Why there is no verdict, in plain words, and what to do next (or None)."""
    text, step = "The run stopped early. " if "run_stopped" in issues else "", None
    if "difference_not_confirmed" in issues:
        found = Counter(r["second_test"]["status"] for r in results if r["valid"]
                        and r["paths_differ"])
        return text + ci_report.not_confirmed(results), second_step(
            found["not_run"], stopped, live, planned_known)
    if text and "low_coverage" not in issues:
        return text.strip(), None
    if "no_miss_control" in issues and not text:
        return ("This run had no way to prove a second miss. The lines below are observations, "
                "not a pass and not a finding about the cache."), None
    if "other_model" in issues and not text:
        name = next(p for r in results for p in r["problems"] if p.startswith(OTHER_MODEL))
        return "%s. That is not the one asked for." % (name[0].upper() + name[1:]), (
            "If the model in the replies is the one you want to check, use its name in --model.")
    if "serving_identity_changed" in issues and not text:
        return "The reported model or server fingerprint changed during the run.", None
    if "low_coverage" not in issues:
        return "A call failed in %d of %d probes." % (
            sum(r["result"] == "failed" for r in results), planned), None
    valid = [r for r in results if r["valid"]]
    varied = [r for r in results if VARIES & set(r["problems"])]
    only = sum(set(r["problems"]) <= VARIES for r in varied)
    if not text and len(valid) + only >= probes_needed(planned):
        kinds = {p for r in varied if set(r["problems"]) <= VARIES for p in r["problems"]}
        one = other = None
        if HITS_VARY in kinds and seen["misses_agreed"] == seen["misses_compared"]:
            one, other = "hits", "misses"
        elif MISSES_VARY in kinds and seen["hits_agreed"] == seen["hits_compared"]:
            one, other = "misses", "hits"
        if one:
            # Variation on one side only can follow the cache. Do not blame the model for it.
            text = ("Only the %s varied. The %s agreed with each other in every probe. This may be "
                    "linked to the cache, or it may be chance. This command gives no verdict on "
                    "it. " % (one, other))
            step = ("Run it again with more probes (--n) and --repeats %d, and keep the calls "
                    "with --save. If again only the %s vary, compare the saved answers. "
                    "See %s"
                    % (MAX_REPEATS, one, GUIDE))
        else:
            text = ("The model did not repeat itself often enough on this run for a difference to "
                    "be told from chance. ")
            step = ("%s If the answers still vary, this command cannot give a verdict for this "
                    "model on these prompts. See %s" % (steadier, GUIDE))
    text += "Only %d of %d probes were valid, and at least %d are needed." % (
        len(valid), planned, probes_needed(planned))
    if varied:
        text += (" The misses agreed with each other in %d of %d probes, and the hits in %d of %d."
                 % (seen["misses_agreed"], seen["misses_compared"], seen["hits_agreed"],
                    seen["hits_compared"]))
    differ = sum(r["paths_differ"] for r in valid)
    if differ:
        text += (" In %d valid probe%s the answer on a hit differed. With so few valid probes "
                 "this is not a finding." % (differ, "" if differ == 1 else "s"))
    return text, step


def around(text, place):
    start = max(0, place - 10)
    return "".join(c if c.isprintable() else " " for c in text[start:start + SPAN])


def describe_probe(args, number, probe_id, calls, failure, secrets, flaws=()):
    """The part of the report for one probe. It holds no full answer."""
    if failure is None:
        entry = evaluate(calls, args.repeats, args.miss_by is not None,
                         list(flaws) + other_models(args, calls, secrets))
    else:
        entry = {"valid": False, "problems": [failure], "paths_differ": False, "result": "failed",
                 "truncated": False}
    entry = dict({"probe": number, "probe_id": probe_id}, **entry)
    for role, name in (("miss", "misses_agree"), ("hit", "hits_agree")):
        entry[name] = agree([r for kind, r, _ in calls if kind == role], args.repeats)
    entry["first_difference_char"] = entry["difference"] = None
    first = {role: next((r for kind, r, _ in calls if kind == role), None) for role in ROLES}
    if entry["paths_differ"]:
        miss, hit = first["miss"], first["hit"]
        place = cc.first_difference(miss["content"], hit["content"])
        entry["first_difference_char"] = place
        # Remove the key before cutting, so that no piece of it is left at an edge.
        texts_shown = [secrets.key(r["content"]) for r in (miss, hit)]
        shown = cc.first_difference(*texts_shown)
        if shown is not None and not args.no_text:
            entry["difference"] = {"miss": around(texts_shown[0], shown),
                                   "hit": around(texts_shown[1], shown)}
    if first["write"] and first["miss"]:
        entry["write_same_as_miss"] = cc.same_answer(first["write"], first["miss"])
    entry["second_test"] = None
    entry["calls"] = [dict(
        {"role": role, "request_sha256": digest,
         "answer_sha256": hashlib.sha256(json.dumps(
             [r["content"], r["reasoning"]]).encode("ascii")).hexdigest(),
         "answer_chars": len(r["content"]), "seconds": r.get("seconds")},
        **{k: r[k] for k in ("prompt_tokens", "cached_tokens", "written_tokens",
                             "completion_tokens", "finish_reason")},
        system_fingerprint=r["system_fingerprint"] and ci_report.file_name(
            secrets.key(r["system_fingerprint"])),
        model=secrets.name(r["model"])) for role, r, digest in calls]
    if args.no_text:        # a word that this command does not know can be any text
        for call in entry["calls"]:
            if call["finish_reason"] not in (None, "stop", "length"):
                call["finish_reason"] = "other"
    return entry


def shown_id(entry):
    """The id of a probe for a table, with the folder of its saved calls beside it."""
    name = entry["probe_id"] if entry["probe_id"] is not None else entry["probe"]
    folder = entry.get("folder")
    return "%s (%s)" % (name, folder) if folder and folder != name else name


def tokens_read(entry, role):
    return " and ".join("unknown" if c["cached_tokens"] is None else str(c["cached_tokens"])
                        for c in entry["calls"] if c["role"] == role) or "none sent"


def line_for(entry):
    if entry["result"] == "failed":
        return "request failed: " + entry["problems"][0]
    if not entry["valid"]:
        return "inconclusive (%s). Tokens read by misses: %s, by hits: %s" % (
            "; ".join(entry["problems"]), tokens_read(entry, "miss"), tokens_read(entry, "hit"))
    hits = [c for c in entry["calls"] if c["role"] == "hit"]
    proof = "hits read %s of %d tokens, misses read 0" % (
        tokens_read(entry, "hit"), hits[0]["prompt_tokens"])
    if not entry["paths_differ"]:
        return "same (%s)" % proof
    if entry["first_difference_char"] is None:
        return "DIFFERENT (in the reasoning text; %s)" % proof
    return "DIFFERENT (from character %d; %s)" % (entry["first_difference_char"], proof)


# ---- Files ----

def read_run(folder):
    """The run file that --save writes, or None in a folder that someone else made."""
    path = os.path.join(folder, RUN_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        raw = fh.read(REPLY_BYTES)
    try:
        run = cc.strict_json(raw.decode("utf-8-sig"))
        probes, planned, repeats = run["probes"], run["probes_planned"], run["repeats"]
        good = (run["schema"] == RUN_SCHEMA and run["schema_version"] == 1
                and type(planned) is int and planned >= max(1, len(probes))
                and type(repeats) is int and MIN_REPEATS <= repeats <= MAX_REPEATS
                and isinstance(run["finished"], bool)
                and isinstance(run.get("confirm", False), bool)
                and all(isinstance(p["folder"], str) for p in probes)
                and all(v is None or isinstance(v, str) for v in
                        [p["failure"] for p in probes] + [p.get("second_test_failure") for p in probes]
                        + [run[k] for k in (
                            "stopped", "provider", "miss_by", "isolation_field", "profile_model")]))
        # Fields that a folder saved by an earlier version does not have.
        good = (good and isinstance(run.get("settings", {}), dict)
                and ("date_utc" not in run or re.fullmatch(DATE, run["date_utc"]))
                and isinstance(run.get("planned_ids", []), list)
                and isinstance(run.get("calls_sha256", {}), dict))
    except (ValueError, KeyError, TypeError, RecursionError):
        good = False
    if not good:
        raise ValueError(RUN_FILE + " in the folder is damaged or has another format")
    return run


def save_run(args, results, stopped, finished, secrets):
    """Keep what the saved calls cannot show: the plan, and the probes that failed."""
    run = {"schema": RUN_SCHEMA, "schema_version": 1, "tool": "llm-cachecheck " + cc.__version__,
           "provider": args.provider, "model": secrets.ids(args.model), "miss_by": args.miss_by,
           "isolation_field": args.isolation if args.miss_by == "key" else None,
           "profile_model": secrets.ids(args.profile_model), "repeats": args.repeats,
           "confirm": args.confirm,
           # When the calls started, what they were sent with, and the id of each planned probe.
           "date_utc": args.calls_date, "settings": live_settings(args, secrets),
           "planned_ids": args.planned_ids,
           # With this an offline check sees a reply that was put to another request.
           "calls_sha256": args.saved_calls,
           "probes_planned": args.n, "finished": finished, "stopped": stopped,
           "probes": [{"folder": "probe-%03d" % r["probe"], "probe_id": r["probe_id"],
                       "failure": r["problems"][0] if r["result"] == "failed" else None,
                       "second_test_failure": second_failure(r)} for r in results]}
    path = os.path.join(args.save, RUN_FILE)
    new = ci_report.new_name(path)
    try:
        write_text(new, json.dumps(secrets.clean(run), indent=1) + "\n")
        os.replace(new, path)       # an earlier one stays until this one is complete
    except BaseException:
        if os.path.exists(new):
            os.remove(new)
        raise


def live_settings(args, secrets):
    """What the calls of a live run were sent with, for the report and the run file."""
    return {"address": args.base_url if args.keep_ids or not args.custom_url else "custom",
            "max_tokens": args.max_tokens, "temperature": args.temperature,
            "extra_body": each_text(args.extra_body, secrets.key), "pause_seconds": args.pause,
            "anthropic_version": args.anthropic_version if args.provider == "anthropic" else None,
            "miss_by": args.miss_by, "isolation_field": (
                args.isolation if args.miss_by == "key" else None),
            "probe_set": "own file" if args.probes else "built-in",
            "short_answers": args.short_answers,
            "probe_file_sha256": args.probe_sha,
            "prompt_tokens_aimed": None if args.probes else (args.prompt_tokens
                                                             or args.provider_info.min_tokens)}


def saved_id(value, folder):
    """The id that a run file has for a probe, or the name of the folder."""
    return value if type(value) is int or isinstance(value, str) and value else folder


def second_failure(entry):
    again = entry.get("second_test") or {}
    return again["problems"][0] if again.get("status") == "failed" else None


def has_text(value):
    """True if a prompt in any of the documented shapes holds text."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(has_text(v) for v in value)
    return isinstance(value, dict) and any(has_text(value.get(k))
                                           for k in ("content", "text", "parts"))


def read_folder(folder, args, secrets, run):
    """One subfolder for each probe.

    Returns ([(name, first test, second test or None)], models of the requests, highest call
    number). A test is (calls, failure, flaws)."""
    names = {n for n in os.listdir(folder)
             if not n.startswith(".") and os.path.isdir(os.path.join(folder, n))}
    known = {p["folder"]: p for p in run["probes"]} if run else {}
    if run and run["finished"] and names - set(known):
        raise ValueError("the folder holds a probe that is not in " + RUN_FILE)
    if not names and not run:
        raise ValueError("the folder holds no probe folders. See reference/HOSTED.md for the layout")
    ids, probes, models, highest = cc.ResponseIDs(), [], set(), MIN_REPEATS
    digests = run.get("calls_sha256", {}) if run else {}

    def failure_of(name, key):
        failure = known.get(name, {}).get(key)
        return "the call failed in the saved run" if failure is not None and args.no_text \
            else failure

    for name in sorted(names | set(known)):
        first, second = ([], None, []), None
        place = os.path.join(folder, name)
        if name in names:
            first, more = read_calls(place, name, args, secrets, ids, models, digests)
            highest = max(highest, more)
        failure = failure_of(name, "failure") or first[1]
        if failure is None and name not in names:
            failure = "the folder of this probe is missing"
        again = os.path.join(place, AGAIN)
        broken = failure_of(name, "second_test_failure")
        if os.path.isdir(again):
            second, _ = read_calls(again, "%s/%s" % (name, AGAIN), args, secrets, ids, models,
                                   digests)
            second = (second[0], broken or second[1], second[2])
        elif broken:
            second = ([], broken, [])
        probes.append((name, (first[0], failure, first[2]), second))
    return probes, models, highest


def read_calls(place, name, args, secrets, ids, models, digests):
    """The calls of one test. Returns ((calls, failure, flaws), highest call number)."""
    provider, isolation = args.provider_info, args.isolation
    found, calls, failure, flaws, highest = {}, [], None, [], MIN_REPEATS
    for file_name in sorted(os.listdir(place)):
        if file_name.startswith(".") or (file_name == AGAIN and not name.endswith("/" + AGAIN)
                                         and os.path.isdir(os.path.join(place, AGAIN))):
            continue
        match = FILE_NAME.fullmatch(file_name)
        if not match:
            raise ValueError("unexpected file name %s in %s" % (file_name, name))
        role, number, kind = match.groups()
        if role in ("miss", "hit") and int(number or 1) > MAX_REPEATS:
            raise ValueError("%s holds %s-%s. At most %d misses and %d hits are possible"
                             % (name, role, number, MAX_REPEATS, MAX_REPEATS))
        with open(os.path.join(place, file_name), "rb") as fh:
            raw = fh.read(REPLY_BYTES + 1)
        spot = (ROLES.index(role), int(number or 1))
        if (spot, kind) in found:
            raise ValueError("two files for the same call in " + name)
        try:
            found[spot, kind] = cc.strict_json(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            raise ValueError("%s in %s is not valid JSON" % (file_name, name)) from None
        if not isinstance(found[spot, kind], dict):
            raise ValueError("%s in %s is not a JSON object" % (file_name, name))
    for spot in sorted({p for p, _ in found}):
        label = "%s-%d" % (ROLES[spot[0]], spot[1])
        if (spot, "request") not in found or (spot, "response") not in found:
            raise ValueError("%s in %s needs a request file and a response file" % (label, name))
        data, sent = found[spot, "response"], found[spot, "request"]
        file_name = "%s/%s" % (name, ROLES[spot[0]] if ROLES[spot[0]] == "opening" else label)
        if digests.get(file_name, call_digest(sent, data)) != call_digest(sent, data):
            raise ValueError("the files of %s are not the ones that the run saved. A reply may "
                             "belong to another request" % file_name)
        if spot[0]:
            if not any(has_text(sent.get(k)) for k in provider.prompt_fields):
                flaws.append("a saved request holds no prompt, so nothing shows that the calls "
                             "had the same one")
            if args.provider == "compatible" and isolation and not sent.get(isolation):
                flaws.append("a saved request has no value in the field that separates caches")
        if ROLES[spot[0]] in ("miss", "hit"):
            highest = max(highest, spot[1])
        model = sent.get("modelId", sent.get("model"))
        models.add(model if isinstance(model, str) else None)
        try:
            if data.get("error") is not None or data.get("type") == "error":
                message = error_fields(json.dumps(data).encode("ascii"))[1]
                raise Unusable("the saved response is an error" + (
                    ": " + secrets.message(message) if message and not args.no_text else ""))
            reply = read_reply(provider, data)
            check_id(ids, data)
        except cc.RequestError as exc:
            failure = failure or "%s: %s" % (label, exc)
            continue
        calls.append((ROLES[spot[0]], reply, same_request(sent, isolation)))
    return (calls, failure, flaws), highest


def check_id(ids, data):
    """A repeated id means that a stored answer was sent again."""
    value = data.get("id", data.get("responseId"))
    ids.check({} if value is None else {"id": value})


def without_ids(data, secrets):
    """A reply without the ids of the response and of its output items."""
    data = {k: v for k, v in data.items() if k not in ("id", "responseId", "request_id")}
    if isinstance(data.get("output"), list):
        data["output"] = [{k: v for k, v in item.items() if k != "id"}
                          if isinstance(item, dict) else item for item in data["output"]]
    for key in ("model", "error"):
        if key in data:
            data[key] = each_text(data[key], secrets.ids)
    return data


def record(args, body, secrets):
    """The request as it is saved and hashed. The address names the model on Bedrock."""
    if args.provider == "bedrock":
        return dict({"modelId": secrets.ids(args.model)}, **body)
    return dict(body, model=secrets.ids(body["model"]))


def call_digest(sent, reply):
    """SHA-256 of a saved call. It does not depend on spaces, line ends or the order of fields."""
    return hashlib.sha256(json.dumps([sent, reply], sort_keys=True).encode("ascii")).hexdigest()


def save_call(folder, number, label, body, data, secrets, keep_ids):
    """Both files of a call, or none. A request without its reply would spoil the folder.

    Returns the digest of the call, for the run file."""
    place = os.path.join(folder, "probe-%03d" % number, *label.split("/")[:-1])
    label = label.split("/")[-1]
    os.makedirs(place, exist_ok=True)
    files = [(os.path.join(place, "%s.%s.json" % (label, kind)),
              secrets.key(json.dumps(value, indent=1, ensure_ascii=False)) + "\n")
             for kind, value in (("request", body),
                                 ("response", data if keep_ids else without_ids(data, secrets)))]
    try:
        for path, text in files:
            write_text(path, text)
    except KeyboardInterrupt:       # the call is paid, so keep it before the run stops
        for path, text in files:
            write_text(path, text)
        raise
    except OSError:
        for path, _ in files:
            if os.path.exists(path):
                os.remove(path)
        raise
    return call_digest(*(json.loads(text) for _, text in files))


def what_failed(exc):
    """What went wrong with a file, without its path. Reports and logs can be public."""
    return exc.strerror or type(exc).__name__


def write_text(path, text):
    # A server can send half of a character pair. That must not cost a paid run its report.
    with open(path, "w", encoding="utf-8", errors="backslashreplace", newline="\n") as fh:
        fh.write(text)


def keep_calls(folder, path):
    """Raise OSError if a report would go between the saved calls, where it could not stay."""
    root, target = (os.path.realpath(p) for p in (folder, path))
    inside = target[len(root) + 1:].split(os.sep) if target.startswith(root + os.sep) else []
    if len(inside) > 1 or inside == [RUN_FILE]:
        raise ci_report.NotAReport("%s is among the saved calls in %s. Give another name"
                                   % (path, folder))


def check_outputs(args, outputs):
    """Raise OSError before anything is sent or replaced if a report cannot be written."""
    for option, path, _ in outputs:
        ci_report.keep_files(option, path, COMMAND, args.probes)
        if args.save or args.from_responses:
            keep_calls(args.save or args.from_responses, path)
    for _, path, _ in outputs:
        ci_report.check_out(path)


def markdown(report):
    cell, s = ci_report.cell, report["summary"]
    lines = ["# CacheCheck on a hosted model", "",
             "**%s** (exit %d)" % (report["outcome"].replace("_", " "), report["exit_code"]), ""]
    for text in (report["reason"], report["next_step"]):
        lines += [cell(text), ""] if text else []
    lines += ["| | |", "|---|---|",
             "| Provider | %s |" % cell(report["provider_label"]),
             "| Model | %s |" % cell(", ".join(report["models_reported"]) or
                                     report["model_requested"] or "not named"),
             *(["| Date (UTC) | %s |" % report["date_utc"]] if report["source"] == "live calls" else
               ["| Calls made (UTC) | %s |" % (report["calls_date_utc"] or UNKNOWN_DATE),
                "| Checked (UTC) | %s |" % report["date_utc"]]),
             "| Source | %s |" % report["source"],
             "| Probes | %d planned, %d valid, %d different |" % (
                 s["probes_planned"], s["probes_valid"], s["probes_diverged"]),
             "| Repeats | %d misses and %d hits for a valid probe |" % (
                 report["repeats"], report["repeats"]),
             "| Second test | %s |" % ("off" if not report["confirm"] else
                                       "%d of %d probes that differed were confirmed" % (
                                           s["probes_confirmed"], s["probes_differed_first"])
                                       if s["probes_differed_first"] else
                                       "not needed, no valid probe differed"),
             "| Baseline | Misses agreed with each other in %d of %d probes, hits in %d of %d |" % (
                 s["misses_agreed"], s["misses_compared"], s["hits_agreed"], s["hits_compared"]),
             "| Issues | %s |" % (", ".join(report["issues"]).replace("_", " ") or "none")]
    if report["stopped"]:
        lines.append("| Stopped | %s |" % cell(report["stopped"]))
    lines += ["", "| Probe | Result | Read by misses | Read by hits | Prompt tokens | Note |",
              "|---|---|---|---|---|---|"]

    def shown(entry, role, key="cached_tokens"):
        return ", ".join("unknown" if c[key] is None else str(c[key])
                         for c in entry["calls"] if c["role"] == role) or "none"

    for entry in report["probes"]:
        note = "; ".join(entry["problems"])
        if entry["paths_differ"] and entry["first_difference_char"] is not None:
            note = "; ".join(filter(None, [note, "first difference at character %d"
                                           % entry["first_difference_char"]]))
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            cell(shown_id(entry)),
            entry["result"], shown(entry, "miss"), shown(entry, "hit"),
            shown(entry, "hit", "prompt_tokens").split(",")[0], cell(note)))
    twice = [e for e in report["probes"] if e["second_test"]]
    if twice:
        lines += ["", "| Probe, second test | Result | Read by misses | Read by hits | Note |",
                  "|---|---|---|---|---|"]
    for entry in twice:
        again = entry["second_test"]
        lines.append("| %s | %s | %s | %s | %s |" % (
            cell(shown_id(entry)),
            again["status"].replace("_", " "), shown(again, "miss"), shown(again, "hit"),
            cell("; ".join(again["problems"]))))
    for note in report["notes"]:
        lines += ["", "Note: " + cell(note)]
    lines += ["", "The counts are the provider's own usage numbers. A difference in text says "
                  "nothing about which answer is better.", "", "Method: " + report["method"], ""]
    return "\n".join(lines)


# ---- Command ----

START = """Test a paid API with your own key. Two steps:

  1. See the number of calls and tokens. Nothing is sent:
       llm-cachecheck hosted --provider openai --model MODEL --n 1 --dry-run
  2. Send them:
       llm-cachecheck hosted --provider openai --model MODEL --n 1 --yes

Providers: openai, """ + ", ".join(sorted(p for p in PROVIDERS if p != "openai-chat")) + """
All options: llm-cachecheck hosted --help
Guide: https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/HOSTED.md"""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # Someone may type the key as an argument. Show only the names of options.
        if "unrecognized arguments" in message:
            names = [w.split("=")[0] for w in message.split(":", 1)[1].split()
                     if w.startswith("--")]
            message = "unknown argument" + (": " + " ".join(names) if names else "")
        for name in {info.key_env for info in PROVIDERS.values()}:
            message = Secrets(os.environ.get(name)).key(message)
        super().error(message)


def parse(argv):
    ap = Parser(
        prog="llm-cachecheck hosted", formatter_class=ci_report.Help,
        description="Compare the answers of a hosted model on prompt-cache hits and misses, with "
                    "your own key. Prints the plan and sends nothing without --yes.",
        epilog="Exit status: 0 no difference, 1 a valid probe differs and a second test gave the "
               "same two answers again, 2 inconclusive, which is "
               "no finding and no pass. Below 80%% valid probes it is always 2. Built from "
               "the providers' documentation as read on %s and tested against stand-in servers. "
               "Run for real so far with OpenAI Chat Completions only. The guide: %s" % (
                   DOCS_READ, GUIDE.replace("reference/", "")))
    ap.add_argument("--provider", required=True, choices=sorted(PROVIDERS),
                    type=lambda name: "openai-chat" if name == "openai" else name,
                    help="the API to ask. openai means openai-chat")
    ap.add_argument("--model", help="model name, the deployment name on Azure, or the model ID on "
                                    "Bedrock, where only Anthropic Claude models get a verdict")
    ap.add_argument("--profile-model", metavar="ID",
                    help="bedrock: the model ID behind the application inference profile in "
                         "--model, as you know it. The report says that you stated it")
    ap.add_argument("--from-responses", metavar="FOLDER",
                    help="check saved requests and responses. Sends nothing, needs no key. Removes "
                         "a key from the output only if its variable is set")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, send nothing, exit 0")
    ap.add_argument("--yes", action="store_true", help="send the calls of the plan")
    ap.add_argument("--key-env", metavar="NAME",
                    help="environment variable that holds the key (default: one per provider)")
    ap.add_argument("--base-url", help="API root. Needed for azure and compatible")
    ap.add_argument("--region", help="AWS region, for bedrock")
    ap.add_argument("--anthropic-version", default="2026-10-21", metavar="DATE",
                    help="anthropic-version header (default 2026-10-21)")
    ap.add_argument("--miss-by", choices=("off", "key"),
                    help="openai-chat, openai-responses and azure: how to get a miss. off "
                         "(default): switch caching off, GPT-5.6 and later. key: a new "
                         "prompt_cache_key for each miss, for older models")
    ap.add_argument("--isolation-field", metavar="FIELD",
                    help="compatible: request field that separates caches, for example "
                         "prompt_cache_isolation_key on Fireworks. Without it there is no verdict")
    ap.add_argument("--probes", metavar="FILE",
                    help="your own two-turn conversations, as JSON Lines, in the format of "
                         "llm-cachecheck --probes")
    ap.add_argument("--short-answers", action="store_true",
                    help="built-in probes that ask for one word or number. For models that word "
                         "a long answer differently in each call")
    ap.add_argument("--n", type=int,
                    help="number of probes (default: 5 of the %d built-in ones, or all of your "
                         "own)" % BUILTIN_PROBES)
    ap.add_argument("--repeats", type=int, metavar="K",
                    help="misses, and hits, for each probe, from %d to %d (default %d). A probe is "
                         "valid only if all K misses agree and all K hits agree. A higher K makes "
                         "a chance finding rarer: see reference/HOSTED.md" % (
                             MIN_REPEATS, MAX_REPEATS, MIN_REPEATS))
    ap.add_argument("--confirm", action="store_true", default=None,
                    help="test a probe that differs once more, with new misses and hits, and count "
                         "it only if the same two answers come back (default). Costs nothing if no "
                         "probe differs")
    ap.add_argument("--no-confirm", dest="confirm", action="store_false",
                    help="let one test decide. Exit 1 is then more often chance: see "
                         "reference/HOSTED.md")
    ap.add_argument("--prompt-tokens", type=int, metavar="N",
                    help="length that the built-in probes aim above (default: enough for the "
                         "provider's documented minimum)")
    ap.add_argument("--max-tokens", type=int, metavar="N",
                    help="limit for one answer, thinking included (default 1024, or 256 for "
                         "deepseek and compatible)")
    ap.add_argument("--temperature", metavar="VALUE",
                    help="a number, or none to send none (default: 0 for deepseek, gemini and "
                         "compatible, else none)")
    ap.add_argument("--extra-body", metavar="JSON",
                    help="more request fields as a JSON object, for example "
                         "'{\"reasoning_effort\": \"none\"}'. The report holds it as given. "
                         "The output fields listed in reference/HOSTED.md are refused")
    ap.add_argument("--max-calls", type=int,
                    help="most calls to send, second tests and retries included (default: enough for "
                         "both, with %d retries)"
                         % EXTRA_CALLS)
    ap.add_argument("--max-output-tokens", type=int,
                    help="most output tokens for the whole run (default: calls times --max-tokens)")
    ap.add_argument("--pause", type=float, metavar="SECONDS",
                    help="least time between two calls (default 1, or 5 for deepseek and gemini)")
    ap.add_argument("--retries", type=int, default=3,
                    help="tries after a rate limit, an overload or a lost connection (default 3)")
    ap.add_argument("--max-wait", type=float, default=120, metavar="SECONDS",
                    help="stop when the provider asks for a longer wait (default 120)")
    ap.add_argument("--timeout", type=float, default=180, help="seconds without data (default 180)")
    ap.add_argument("--save", metavar="FOLDER",
                    help="keep every request and response, for --from-responses. Holds full text")
    ap.add_argument("--no-text", action="store_true",
                    help="put no answer text and no provider message in the output")
    ap.add_argument("--keep-ids", action="store_true",
                    help="keep response ids in --save files, and ids and the address in the output")
    ap.add_argument("--out", help="JSON report (default: %s). Without this option an earlier "
                                  "report is kept under a name with its date. With it, an earlier "
                                  "report is replaced. Any other file is never replaced"
                                  % REPORT_NAME)
    ap.add_argument("--markdown", metavar="FILE",
                    help="Markdown summary (default: the name of --out with .md)")
    ap.add_argument("--junit", metavar="FILE",
                    help="also write a JUnit XML file, with one test case for each probe and no "
                         "text of prompts or answers. See reference/CI.md")
    ap.add_argument("--version", action="version", version=cc.__version__)
    args = ap.parse_args(argv)

    info = args.provider_info = PROVIDERS[args.provider]
    args.out_given = args.out is not None
    # The default name of the summary comes from --out, so with --out both are named by the user.
    args.markdown_given = args.out_given or args.markdown is not None
    args.out = args.out if args.out_given else REPORT_NAME
    if args.markdown is None:
        args.markdown = os.path.splitext(args.out)[0] + ".md"
    files = [os.path.realpath(p) for p in (args.out, args.markdown, args.junit) if p]
    if len(set(files)) < len(files):
        ap.error("--out, --markdown and --junit need different files")
    args.key_env = args.key_env or info.key_env
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", args.key_env):
        ap.error("--key-env takes the name of an environment variable, not the key")
    if args.isolation_field:
        if args.provider != "compatible":
            ap.error("--isolation-field is only for --provider compatible")
        if not can_isolate(args.isolation_field):
            ap.error("--isolation-field cannot be this field")
    if args.miss_by and not info.can_choose:
        ap.error("--miss-by is only for openai-chat, openai-responses and azure")
    args.isolation = args.isolation_field or info.isolation
    args.miss_by = args.miss_by or ("key" if args.isolation_field else info.miss_by)
    if args.repeats is not None and not MIN_REPEATS <= args.repeats <= MAX_REPEATS:
        ap.error("--repeats must be between %d and %d" % (MIN_REPEATS, MAX_REPEATS))
    if args.profile_model and args.provider != "bedrock":
        ap.error("--profile-model is only for --provider bedrock")
    if args.from_responses:
        if args.dry_run or args.yes or args.probes or args.save or args.short_answers:
            ap.error("--from-responses sends nothing. Leave out --dry-run, --yes, --probes, "
                     "--short-answers and --save")
        return args, None

    if not args.model or not args.model.strip():
        ap.error("--model needs a nonempty value")
    problem = profile_problem(args)
    if problem:
        ap.error(problem)
    if not info.proves_miss(args.profile_model or args.model):
        args.miss_by = None
    problem = repeats_problem(args)
    if problem:
        ap.error(problem)
    args.repeats = args.repeats or MIN_REPEATS
    # Without a miss that can be proven there is no difference to confirm.
    args.confirm = args.confirm is not False and args.miss_by is not None
    args.custom_url = bool(args.base_url)
    if args.provider == "bedrock" and not args.base_url:
        if not re.fullmatch(r"[a-z]{2}(-[a-z]+)+-[0-9]", args.region or ""):
            ap.error("bedrock needs --region, for example us-east-1")
        args.base_url = "https://bedrock-runtime.%s.amazonaws.com" % args.region
    args.base_url = (args.base_url or info.default_url or "").rstrip("/")
    if not args.base_url:
        ap.error("--provider %s needs --base-url" % args.provider)
    try:
        check_url(args.base_url)
    except ValueError as exc:
        ap.error(str(exc))
    try:
        if args.temperature is None:
            args.temperature = info.temperature
        else:
            args.temperature = (None if args.temperature == "none" else float(args.temperature))
        if args.temperature is not None and not 0 <= args.temperature <= 2:
            raise ValueError
    except ValueError:
        ap.error("--temperature takes a number from 0 to 2, or none")
    if args.extra_body is not None:
        try:
            args.extra_body = cc.strict_json(args.extra_body)
        except (ValueError, RecursionError):
            ap.error("--extra-body is not valid JSON")
        if not isinstance(args.extra_body, dict):
            ap.error("--extra-body needs a JSON object")
        fixed = refused_fields(info, args.isolation, args.extra_body)
        if fixed:
            ap.error("--extra-body cannot set %s" % ", ".join(fixed))
    args.max_tokens = info.max_tokens if args.max_tokens is None else args.max_tokens
    args.pause = info.pause if args.pause is None else args.pause
    if (args.max_tokens <= 0 or not 0 <= args.retries <= 10
            or any(not math.isfinite(v) or v < 0 for v in (args.pause, args.max_wait))
            or not math.isfinite(args.timeout) or args.timeout <= 0
            or any(v is not None and v <= 0 for v in (args.max_calls, args.max_output_tokens))):
        ap.error("invalid settings")
    if args.prompt_tokens is not None and not 1 <= args.prompt_tokens <= 50000:
        ap.error("--prompt-tokens must be between 1 and 50000")
    args.probe_sha = None
    if args.probes:
        if args.prompt_tokens is not None:
            ap.error("--prompt-tokens is only for the built-in probes")
        if args.short_answers:
            ap.error("--short-answers is only for the built-in probes")
        try:
            probes, args.probe_sha = cc.load_probes(args.probes)
        except (OSError, cc.ProbeFileError) as exc:
            ap.error("--probes file: %s" % exc)
    else:
        probes = builtin_probes(args.prompt_tokens or info.min_tokens, args.short_answers)
    if args.n is None:
        args.n = len(probes) if args.probes else 5
    if not 1 <= args.n <= len(probes):
        ap.error("--n must be between 1 and %d" % len(probes))
    probes = probes[:args.n]
    for i, probe in enumerate(probes, 1):
        try:
            info.body(probe["messages"], args, False, None)
        except ValueError as exc:
            ap.error("probe %d: %s" % (i, exc))
    return args, probes


def can_isolate(field):
    """True if this request field may separate caches. It is left out of the comparison."""
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", field)
                and field not in RESERVED - {"prompt_cache_key"})


def saved_isolation(args, run):
    """The isolation field of a saved run, by the rules of the command line."""
    field = run["isolation_field"] if run["miss_by"] == "key" else None
    if field is None:
        return args.isolation
    if (field != args.isolation if args.provider != "compatible" else
            not can_isolate(field) or args.isolation not in (None, field)):
        raise ValueError("the isolation_field in %s cannot be used, or it is not the one of "
                         "--isolation-field" % RUN_FILE)
    return field


def profile_problem(args):
    """--profile-model only fills a gap. It never contradicts an address that shows its model."""
    if args.profile_model and not Bedrock.PROFILE.fullmatch(args.model or ""):
        return ("--profile-model is only for a --model that is the ARN of an application "
                "inference profile")
    return None


def repeats_problem(args):
    if args.miss_by is None and (args.repeats or 0) > MIN_REPEATS:
        return "--repeats above %d is not possible here. %s" % (
            MIN_REPEATS, args.provider_info.no_miss_text)
    return None


def build(args, messages, cache, key):
    body = args.provider_info.body(messages, args, cache, key)
    extra = args.extra_body or {}
    if "reasoning_effort" in extra:
        body.pop("thinking", None)
    body.update(extra)
    return body


def key_variable(args):
    """How to name the variable of the key. An unknown name may be the key, typed by mistake."""
    if args.key_env in os.environ or args.key_env in {p.key_env for p in PROVIDERS.values()}:
        return "environment variable " + args.key_env
    return "environment variable named in --key-env"


def print_plan(args, plan, say):
    info = args.provider_info
    say("Plan for %s, model %s" % (info.label, args.shown_model))
    if args.profile_model:
        say("  model behind the profile, as you stated it: %s" % args.shown_profile_model)
    if not args.custom_url or args.keep_ids:
        say("  address: %s" % args.base_url)
    else:
        say("  address: your --base-url")
    say("  key: from the %s (%s)" % (
        key_variable(args), "set" if os.environ.get(args.key_env) else "NOT SET"))
    say("  probes: %d, %s" % (plan["probes"], "from your file" if args.probes else
                              "built-in made-up text" + (", short answers" if args.short_answers
                                                         else "")))
    say("  repeats: %s and %d hits for each probe" % (
        "1 miss" if args.miss_by is None else "%d misses" % args.repeats, args.repeats))
    say("  calls: %d (%d for each probe), at most %d with %sretries"
        % (plan["calls"], plan["calls_per_probe"], plan["max_calls"],
           "second tests and " if args.confirm else ""))
    if args.confirm:
        say("  second test: a probe that differs is tested once more, with %d calls. That is at "
            "most %d calls, and none if no probe differs"
            % (plan["second_test_calls_per_probe"], plan["second_test_calls_at_most"]))
        # The output limit counts every answer at full length. Short answers leave more room.
        full = plan["max_output_tokens"] // args.max_tokens
        room = min(plan["max_calls"], full) - plan["calls"]
        if 0 <= room < plan["second_test_calls_at_most"]:
            say("  without retries, your limits leave room for %s%d of them. A difference that "
                "cannot be tested again gives no verdict" % (
                    "at least " if full < plan["max_calls"] else "", room))
    elif args.miss_by is not None:
        say("  second test: off. One test decides, so exit 1 is more often chance")
    say("  input tokens: about %d, at most %d (one token for each byte)"
        % (plan["input_tokens_estimate"], plan["input_tokens_upper_bound"]))
    say("  output tokens: at most %d" % plan["output_tokens_upper_bound"])
    if args.extra_body:
        say("  extra fields: %s. They are sent as they are, and what they do is outside these "
            "bounds" % ", ".join(sorted(args.extra_body)))
    if args.miss_by is None:
        say("  " + info.no_miss_text)
        say("  The run gives observations and no verdict. It exits 2.")
    else:
        say("  misses: %s" % miss_text(args))
    if plan["probes_that_look_too_short"]:
        say("  %d of the probes look shorter than %d tokens. Check the minimum of your model. A "
            "shorter prompt is not cached."
            % (plan["probes_that_look_too_short"], info.min_tokens))


def miss_text(args):
    if args.miss_by is None:
        return None
    if args.miss_by == "key" and args.provider != "deepseek":
        return "each miss has a %s that no earlier call used" % args.isolation
    return args.provider_info.miss_text


def run_live(args, probes, plan, key, secrets, say):
    """Returns (results, calls of the first tests, of the second tests, why it stopped, client)."""
    client = Client(args, plan, key, secrets, say)
    info, ids = args.provider_info, cc.ResponseIDs()
    results, kept, again, targets, stopped = [], [], [], [], None
    steps = calls_for(args.miss_by, args.repeats)

    def new_caches():
        return ["cachecheck-" + binascii.hexlify(os.urandom(12)).decode("ascii")
                for _ in range(args.repeats + 1)]

    def call(number, calls, role, messages, cache, cache_key, folder=""):
        body = build(args, messages, cache, cache_key)
        data, seconds = client.send(body)
        body = record(args, body, secrets)
        if args.save:
            label = folder + role
            if role != "opening":
                label += "-%d" % (1 + sum(kind == role for kind, _, _ in calls))
            try:
                args.saved_calls["probe-%03d/%s" % (number, label)] = save_call(
                    args.save, number, label, body, data, secrets, args.keep_ids)
            except OSError as exc:
                raise Stop("cannot save a call: %s" % what_failed(exc)) from None
        if data.get("error") is not None:
            raise Unusable("the reply is an error" + ("" if args.no_text else ": " +
                           secrets.message(error_fields(json.dumps(data).encode())[1])))
        reply = read_reply(info, data)
        client.finish(reply)
        check_id(ids, data)
        reply["seconds"] = round(seconds, 3)
        calls.append((role, reply, same_request(body, args.isolation)))
        return reply

    def attempt(send):
        """Returns (failure of the probe, why the run stops)."""
        try:
            send()
        except cc.RequestError as exc:
            return secrets.message(str(exc)), None
        except Stop as exc:
            return "the run stopped here", str(exc)
        except KeyboardInterrupt:
            return "the run stopped here", "stopped by the user"
        return None, None

    def run_probes():
        nonlocal stopped
        for i, probe in enumerate(probes, 1):
            calls, caches = [], new_caches()

            def first_test():
                opening = call(i, calls, "opening", probe["messages"], False, caches[0])
                if not opening["content"].strip():
                    raise Unusable("the first answer is empty. Raise --max-tokens, or turn "
                                   "thinking off with --extra-body")
                targets.append((i, probe["messages"] + [
                    {"role": "assistant", "content": opening["content"],
                     "native": opening.get("native")},
                    {"role": "user", "content": probe["followup"]}]))
                for role, cache, number in steps:
                    call(i, calls, role, targets[-1][1], cache, caches[number])

            failure, stopped = attempt(first_test)
            entry = describe_probe(args, i, probe.get("id"), calls, failure, secrets)
            results.append(entry)
            kept.append(calls)
            say("probe %2d/%d: %s" % (i, len(probes), line_for(entry)))
            if stopped:
                break

        for entry in to_test_again(args, len(probes), results, kept, stopped):
            if stopped:
                entry["second_test"] = second_test(args, entry, None, None, secrets)
                continue
            calls, caches, target = [], new_caches(), dict(targets)[entry["probe"]]

            def once_more():
                for role, cache, number in steps:
                    call(entry["probe"], calls, role, target, cache, caches[number], AGAIN + "/")

            failure, stopped = attempt(once_more)
            again.append(calls)
            entry["second_test"] = second_test(args, entry, calls, failure, secrets)
            say("probe %2d/%d, second test: %s" % (entry["probe"], len(probes),
                                                   second_line(entry["second_test"])))

    try:
        run_probes()
    except KeyboardInterrupt:       # between two calls
        stopped = "stopped by the user"
        for entry in to_test_again(args, len(probes), results, kept, stopped):
            entry["second_test"] = entry["second_test"] or second_test(
                args, entry, None, None, secrets)
    if stopped:
        say("Stopped: " + stopped)
    return results, kept, again, stopped, client


def make_notes(args, results, live, planned_known, outcome, seen, names):
    """Limits that a reader of the result must see. names: of the models in the replies."""
    info, notes = args.provider_info, []
    differ = sum(r["valid"] and r["paths_differ"] for r in results)
    if outcome == "divergence" and args.confirm:
        found = sum(counts(r, True) for r in results)
        notes.append("%d of %d valid probes differed, and %d of these gave the same two answers "
                     "again in a second test. This can still be chance. More probes make that more "
                     "likely, and a higher --repeats less. It does not "
                     "prove that the cache is the cause." % (
                         differ, sum(r["valid"] for r in results), found))
        if found < differ:
            notes.append("%d of the probes that differed %s not confirmed and %s not counted." % (
                differ - found, *(("was", "is") if differ - found == 1 else ("were", "are"))))
    elif outcome == "divergence":
        notes.append("%d of %d valid probes differed. Even %d misses that agree and %d hits that "
                     "agree can be chance. Run it %s and see if the same probes differ. For your "
                     "own prompts, a --probes file with only those probes is enough." % (
                         differ, sum(r["valid"] for r in results), args.repeats, args.repeats,
                         "again with --repeats %d" % MAX_REPEATS if args.repeats < MAX_REPEATS
                         else "several times"))
    if outcome == "divergence" and (seen["misses_agreed"] < seen["misses_compared"]
                                    or seen["hits_agreed"] < seen["hits_compared"]):
        notes.append("The model did not always repeat itself on this run: the misses agreed with "
                     "each other in %d of %d probes, and the hits in %d of %d. A difference in a "
                     "single probe can be chance. A higher --repeats makes that rarer. A higher "
                     "--n shows whether a difference comes back in other probes."
                     % (seen["misses_agreed"], seen["misses_compared"], seen["hits_agreed"],
                        seen["hits_compared"]))
    if args.profile_model:
        notes.append("The model behind the application inference profile, %s, was stated by the "
                     "user. The address does not show it, and nothing here checks it."
                     % args.shown_profile_model)
    cut = sum(r["truncated"] for r in results)
    if cut:
        notes.append("%d of %d probes had answers that were cut at the token limit. Only the text "
                     "up to the cut was compared." % (cut, len(results)))
    if not planned_known:
        notes.append("The folder has no %s, so the number of planned probes is unknown. Probes "
                     "that are missing or failed cannot be seen. Nothing shows that a reply "
                     "belongs to the request beside it." % RUN_FILE)
    if not live and args.provider == "bedrock" and not args.model:
        notes.append("The saved calls do not name the model. Add it as modelId to each saved "
                     "request, or give --model. Without it there is no verdict.")
    elif args.miss_by is None and info.no_miss_text:
        notes.append(info.no_miss_text)
    if info.note:
        notes.append(info.note)
    if not names:
        notes.append("The replies name no model, so nothing here checks which model answered.")
    elif not info.names_model:
        notes.append("--model is the name of a deployment. The replies name the model %s. Nothing "
                     "here checks that it is the one you want." % ", ".join(names))
    return notes


def make_report(args, planned, results, kept, again, stopped, plan, client, secrets,
                planned_known):
    live, info = client is not None, args.provider_info
    control = args.miss_by is not None
    changed = identity_changed([[r for _, r, _ in one] for one in kept + again])
    outcome, code, issues = judge(planned, results, control, stopped, changed, args.confirm)
    valid = [r for r in results if r["valid"]]
    calls = [r for one in kept + again for _, r, _ in one]
    names = sorted({secrets.name(r["model"]) for r in calls if r["model"]})
    differ = sum(r["paths_differ"] for r in valid)
    confirmed = sum(counts(r, True) for r in valid) if args.confirm else None
    seen = agreement(results)
    steadier = info.steadier
    if live and not args.probes and not args.short_answers:
        steadier = "Add --short-answers, which asks for one word or number. " + steadier
    reason, step = (explain(planned, results, issues, seen, steadier, stopped, live,
                            planned_known)
                    if outcome == "inconclusive" else (None, None))
    summary = {"probes_planned": planned, "probes_needed": probes_needed(planned),
               "probes_failed": sum(r["result"] == "failed" for r in results),
               "probes_not_run": planned - len(results), "probes_valid": len(valid),
               "probes_diverged": differ if confirmed is None else confirmed,
               "probes_differed_first": differ, "probes_confirmed": confirmed,
               "misses_compared": seen["misses_compared"], "misses_agreed": seen["misses_agreed"],
               "hits_compared": seen["hits_compared"], "hits_agreed": seen["hits_agreed"],
               "probes_truncated": sum(r["truncated"] for r in results),
               "planned_number_known": planned_known,
               "valid_coverage_percent": round(100 * len(valid) / planned, 2),
               "inconclusive_reasons": dict(Counter(
                   p.split(":")[0] if not p.startswith("recompute path reused")
                   else "recompute path reused cached tokens"
                   for r in results if r["result"] == "inconclusive" for p in r["problems"]))}

    def add(key):
        return sum(r[key] or 0 for r in calls)

    report = {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "tool": "llm-cachecheck " + cc.__version__, "command": COMMAND,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calls_date_utc": args.calls_date,
        "source": "live calls" if live else "saved responses",
        "outcome": outcome, "exit_code": code, "issues": issues, "stopped": stopped,
        "reason": reason, "next_step": step, "repeats": args.repeats, "confirm": args.confirm,
        "provider": args.provider, "provider_label": info.label,
        "model_requested": args.shown_model,
        "profile_model_stated_by_user": args.shown_profile_model,
        "models_reported": names,
        "summary": summary, "observations": {"answers_that_differ": pair_counts(kept)},
        "spend": {"calls": client.calls, "retries": client.retries} if live else None,
        "tokens_reported": {"input": add("prompt_tokens"), "cache_read": add("cached_tokens"),
                            "cache_write": add("written_tokens"),
                            "output": add("completion_tokens")},
        "plan": plan,
        "settings": live_settings(args, secrets) if live else args.saved_settings,
        "documentation": {"page": info.page, "read": DOCS_READ if info.page else None,
                          "miss": miss_text(args) if live else None, "note": info.note or None},
        "notes": make_notes(args, results, live, planned_known, outcome, seen, names),
        "probes": results, "method": cc.CITATION}
    return secrets.clean(report)


def print_example(report, say):
    """One changed answer that counts. Never from the user's own conversations."""
    entry = next((e for e in report["probes"] if ci_report.counted(e, report)
                  and e["difference"]), None)
    if entry and (report["settings"] or {}).get("probe_set") == "built-in":
        say("Same request, two answers (probe %d, near character %d):" % (
            entry["probe"], entry["first_difference_char"]))
        say("")
        say("  Cache miss  ...%s..." % entry["difference"]["miss"])
        say("  Cache hit   ...%s..." % entry["difference"]["hit"])
        say("")


def print_summary(report, say):
    """The result first, then how it came about."""
    s, seen = report["summary"], report["observations"]["answers_that_differ"]
    say("")
    print_example(report, say)
    asked = s["probes_planned"] - s["probes_not_run"]
    say("Asked: %d conversation%s of two turns. The second turn was sent %s." % (
        asked, "" if asked == 1 else "s",
        "again to read the provider's cache" if "no_miss_control" in report["issues"] else
        "%d times past the provider's cache and %d times to read it" % (
            report["repeats"], report["repeats"])))
    say("%d of %d valid probes gave a different answer on a cache hit."
        % (s["probes_differed_first"], s["probes_valid"]))
    if any(e["second_test"] for e in report["probes"]):
        say("Second test: %d of %d probes that differed gave the same two answers again."
            % (s["probes_confirmed"], s["probes_differed_first"]))
    step = report["next_step"]
    if report["outcome"] == "inconclusive":
        say("NO VERDICT. " + report["reason"])
    elif report["outcome"] == "divergence":
        step = ("Run it again before you act on it, because this can still be chance. See Chance "
                "in %s#chance" % GUIDE)
    elif (report["settings"] or {}).get("probe_set") == "built-in":
        step = "Check your own conversations. Add --probes FILE."
    if step:
        say("What to do next: " + step)
    say("")
    say("Details:")
    if report["source"] != "live calls":
        say("Calls made: %s. Checked: %s." % (report["calls_date_utc"] or UNKNOWN_DATE,
                                              report["date_utc"]))
    say("Misses agreed with each other in %d of %d probes, hits in %d of %d." % (
        s["misses_agreed"], s["misses_compared"], s["hits_agreed"], s["hits_compared"]))
    if s["probes_valid"] < s["probes_planned"]:
        say("%d of %d probes were not valid:" % (s["probes_planned"] - s["probes_valid"],
                                                 s["probes_planned"]))
        for key, name in (("probes_failed", "call failed"), ("probes_not_run", "not run")):
            if s[key]:
                say("  %s: %d" % (name, s[key]))
        for key, n in sorted(s["inconclusive_reasons"].items()):
            say("  %s: %d" % (key, n))
    say("Pairs of calls with different answers, by the provider's usage numbers:")
    for key in ("miss_and_miss", "hit_and_hit", "miss_and_hit"):
        say("  %s: %d of %d" % (key.replace("_", " "), seen[key]["different"], seen[key]["pairs"]))
    if report["spend"]:
        t = report["tokens_reported"]
        say("Sent %d calls (%d retries). Reported tokens: %d input, of these %d read from the "
            "cache, and %d output." % (report["spend"]["calls"], report["spend"]["retries"],
                                       t["input"], t["cache_read"], t["output"]))
    for note in report["notes"]:
        say("Note: " + note)


def run(argv):
    args, probes = parse(argv)
    key = os.environ.get(args.key_env) or None
    # The host of an address that the user gave is as private as the address.
    own = not args.from_responses and args.custom_url
    secrets = Secrets(key, args.keep_ids,
                      urllib.parse.urlsplit(args.base_url).hostname if own else None)
    args.shown_model = secrets.name(args.model)
    args.shown_profile_model = secrets.ids(args.profile_model)

    def say(text=""):
        # A console may not have every character of an answer.
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        text = secrets.key(text).encode(encoding, "backslashreplace").decode(encoding)
        print(text, flush=True)

    plan = client = stopped = None
    planned_known = True
    outputs = [output for output in (("--out", args.out, args.out_given),
                                     ("--markdown", args.markdown, args.markdown_given),
                                     ("--junit", args.junit, True)) if output[1]]
    args.calls_date = args.saved_settings = None
    if args.from_responses:
        args.base_url, args.probe_sha = None, None
        try:
            old = read_run(args.from_responses)
            if old:
                if old["provider"] != args.provider:
                    raise ValueError("%s says that the provider is %s"
                                     % (RUN_FILE, old["provider"]))
                if args.repeats not in (None, old["repeats"]):
                    raise ValueError("%s says --repeats %d" % (RUN_FILE, old["repeats"]))
                if args.profile_model and secrets.ids(args.profile_model) != old["profile_model"]:
                    raise ValueError("--profile-model is not the one of the saved run")
                args.repeats, args.profile_model = old["repeats"], old["profile_model"]
                args.isolation = saved_isolation(args, old)
                # A run file without this field is from a version that made one test.
                if args.confirm not in (None, old.get("confirm", False)):
                    raise ValueError("%s says that the run was made with %s" % (
                        RUN_FILE, "--confirm" if old.get("confirm") else "--no-confirm"))
                args.confirm = old.get("confirm", False)
            saved, models, highest = read_folder(args.from_responses, args, secrets, old)
            if args.provider != "bedrock":      # its replies name no model, so there each must
                models = models - {None} or models
            if len(models) > 1:
                raise ValueError("the saved calls do not all name the same model%s. Put the calls "
                                 "to each model in a folder of their own"
                                 % (" in modelId" if args.provider == "bedrock" else ""))
            named = next(iter(models)) if len(models) == 1 else None
            if named and args.model and named not in (args.model, Secrets().ids(args.model)):
                raise ValueError("--model is not the model that the saved calls name")
            args.model = named or args.model or (old and old["model"])
            args.shown_model = secrets.name(args.model)
            args.shown_profile_model = secrets.ids(args.profile_model)
            # The rule of live runs: some providers have no miss that the numbers can prove.
            if args.provider == "compatible" and args.isolation:
                args.miss_by = "key"
            if (not args.provider_info.proves_miss(args.profile_model or args.model)
                    or (old and old["miss_by"] is None)):
                args.miss_by = None
            problem = profile_problem(args) or (None if old else repeats_problem(args))
            if problem:
                raise ValueError(problem)
            # Without a run file the names of the files show how many calls were planned.
            args.repeats = args.repeats or (highest if args.miss_by else MIN_REPEATS)
            args.confirm = args.confirm is not False and args.miss_by is not None
            check_outputs(args, outputs)
        except (OSError, ValueError) as exc:
            say("NO VERDICT. " + str(exc))
            return 2
        results, kept, again = [], [], []
        old = old or {}
        args.calls_date, args.saved_settings = old.get("date_utc"), old.get("settings")
        ids = {p["folder"]: saved_id(p.get("probe_id"), p["folder"]) for p in old.get("probes", [])}
        for i, (name, (calls, failure, flaws), _) in enumerate(saved, 1):
            probe_id = ids.get(name, name)
            entry = dict(describe_probe(args, i, probe_id, calls, failure, secrets, flaws),
                         folder=name)
            results.append(entry)
            kept.append(calls)
            say("probe %2d/%d (%s%s): %s" % (
                i, len(saved), name, "" if probe_id == name else
                ", id " + ci_report.one_line(probe_id), line_for(entry)))
        planned, planned_known = old["probes_planned"] if old else len(saved), bool(old)
        if old and not (old["finished"] and old["stopped"] is None):
            stopped = ("the saved run did not finish" if old["stopped"] is None or args.no_text
                       else old["stopped"])
        for entry in to_test_again(args, planned, results, kept, stopped):
            calls, failure, flaws = saved[entry["probe"] - 1][2] or (None, None, ())
            entry["second_test"] = second_test(args, entry, calls, failure, secrets, flaws)
            again.append(calls or [])
            say("probe %2d/%d, second test: %s" % (entry["probe"], len(saved),
                                                   second_line(entry["second_test"])))
    else:
        plan, planned = make_plan(args, probes), len(probes)
        print_plan(args, plan, say)
        if (plan["calls"] > plan["max_calls"]
                or plan["calls"] * args.max_tokens > plan["max_output_tokens"]):
            say("The plan does not fit the limits. Lower --n or --max-tokens, or raise "
                "--max-calls or --max-output-tokens. Nothing was sent.")
            return 2
        if args.dry_run:
            say("Dry run. Nothing was sent. This is not a verdict.")
            say("To send these calls, set %s and run it again with --yes in place of --dry-run." % key_variable(args))
            return 0
        if not args.yes:
            say("Nothing was sent. Add --yes to send these calls.")
            return 2
        if key is None:
            say("NO VERDICT. The %s is not set. Nothing was sent." % key_variable(args))
            return 2
        if len(key) < KEY_CHARS or not all("!" <= c <= "~" for c in key):
            say("NO VERDICT. The value of %s does not look like a key: it is shorter than %d "
                "characters or holds a space or a line break. Nothing was sent."
                % (args.key_env, KEY_CHARS))
            return 2
        try:
            check_outputs(args, outputs)
            args.calls_date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            args.planned_ids, args.saved_calls = [p.get("id") for p in probes], {}
            if args.save:
                os.makedirs(args.save, exist_ok=True)
                if os.listdir(args.save):
                    raise OSError("the --save folder is not empty")
                save_run(args, [], None, False, secrets)
        except OSError as exc:
            say("NO VERDICT. Cannot write the output: %s. Nothing was sent." % exc)
            return 2
        results, kept, again, stopped, client = run_live(args, probes, plan, key, secrets, say)
        if args.save:
            try:
                save_run(args, results, stopped, True, secrets)
            except OSError as exc:
                say("%s could not be written: %s. An offline check of these calls will give no "
                    "verdict." % (RUN_FILE, what_failed(exc)))

    report = make_report(args, planned, results, kept, again, stopped, plan, client, secrets,
                         planned_known)
    print_summary(report, say)
    ids = [p.get("id") for p in probes or []]
    if args.from_responses:
        ids = (old.get("planned_ids", []) + [None] * planned)[:planned]
        ids = [saved_id(value, "probe-%03d" % k) for k, value in enumerate(ids, 1)]
    writers = {"--out": lambda fh: fh.write(json.dumps(report, indent=1) + "\n"),
               "--markdown": lambda fh: fh.write(markdown(report)),
               "--junit": lambda fh: fh.write(ci_report.junit(report, secrets.clean(ids)))}
    try:
        moved, replaced = ci_report.write_files(
            [output + (writers[output[0]],) for output in outputs], COMMAND, args.probes)
    except ci_report.NotAReport as exc:
        say("NO VERDICT. The report could not get its name: %s" % exc)
        return 2
    except OSError as exc:
        say("NO VERDICT. The report could not be written: %s" % exc)
        say("There is no new report. An earlier one was not changed.")
        return 2
    say("outcome: %s (exit %d)" % (report["outcome"], report["exit_code"]))
    for line in moved:
        say(line)
    names = [path for _, path, _ in outputs]
    say("Report written to %s and %s.%s" % (
        ", ".join(names[:-1]), names[-1],
        " An earlier file was replaced: %s." % ", ".join(replaced) if replaced else ""))
    if args.save:
        say("Requests and responses are in %s. They hold the full text." % args.save)
    say("Method: " + cc.CITATION)
    return report["exit_code"]


def main(argv=None):
    """Python exits 1 on an uncaught error. Here 1 means only a difference."""
    try:
        return run(argv)
    except Exception as exc:
        # A traceback or the text of the error could hold a header. Name the place only.
        place = exc.__traceback__
        while place.tb_next:
            place = place.tb_next
        print("NO VERDICT. The command failed: %s at %s line %d" % (
            type(exc).__name__, os.path.basename(place.tb_frame.f_code.co_filename),
            place.tb_lineno), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
