#!/usr/bin/env python3
"""Compare warm and cold answers from a model runtime on your own computer.

Uses the CacheCheck probes and the CacheCheck comparison. Each probe sends a
two-turn conversation. The second turn is sent warm, on top of the state that
the first turn left behind, and cold, after the runtime has unloaded the model.

A result counts only when the server itself reports how many prompt tokens it
reused. If the server does not report that, the command prints observations,
says that there is no verdict and exits 2.

  python local_runtime.py --model TAG
  llm-cachecheck-local --model TAG          (installed command)
  llm-cachecheck-local --model TAG --preflight      (is a verdict possible here?)

The first check (--preflight) comes before every full run, but not with the runtime ollama. There
the command reads the version and the list of models at the start instead.

A probe that differs is tested once more. The run ends as a divergence only if the
second test gives the same two answers again. --no-confirm switches that off.

The command unloads and reloads the model many times. Do not point it at a
server that other people or programs are using. It never downloads a model.

Exit status: 0 no difference and at least 80% of probes valid, 1 at least one
valid probe differs and was confirmed, 2 no verdict. A failure of the command itself
also exits 2. With --preflight: 0 a verdict is possible or it is not clear, 2 it is not
possible. The first line then says "First check: yes", "not clear" or "no".

Standard library only. Python 3.8 or newer.
"""

import argparse
from collections import Counter
import hashlib
import http.client
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import traceback
import types
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    import llm_cachecheck as cc
    from llm_cachecheck import ci_report, local_servers
else:
    import cachecheck as cc
    import ci_report
    import local_servers


SCHEMA, SCHEMA_VERSION = "llm-cachecheck-local-report", 1

GUIDE = "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/LOCAL.md"
COMMAND, REPORT_NAME = "llm-cachecheck-local", "cachecheck_local_report.json"
CHANCE = ("Run it again before you act on it. This can still be chance if the answers of this server "
          "vary by themselves. See Chance in %s#chance" % GUIDE)

# run_probe's words for args.serving_identity_changed, and what this mode saw.
FINGERPRINT_PROBLEM = "reported model or server fingerprint changed during run"
SETUP_PROBLEM = "loaded size, GPU share or context length changed during run"
MODEL_PROBLEM = "a reply named another model"
NO_COLD_PROBLEM = "recompute path not proven: no way was given to make the server drop its state"
PATHS = ("turn1", "cache_path", "recompute_path")
FIRST_CHECK_TRIES = 3
# The first check sorts the problems of cachecheck.run_probe by the start of their texts.
# "count" means that a number is missing. test_local_servers.py fails if a text is not here.
PROBLEM_KINDS = (
    ("reported model or server fingerprint changed", "setup_changed"),
    ("missing or unsupported finish reason", "incomplete_reply"),
    ("missing or invalid token counts", "count"),
    ("cache hit not confirmed", "count"),
    ("recompute path not confirmed", "count"),
    ("recompute path reused", "cold_path_reuses"),
    ("turn 1 reused cached tokens", "cold_path_reuses"),
    ("empty answer", "empty_answer"),
    ("cache hit covered", "reuse"),
    ("turn-1 answer too short", "reuse"),
    ("cache hit extends beyond turn 1", "reuse"),
    ("turn 1 did not repeat", "answers_not_comparable"),
    ("cache path did not repeat", "answers_not_comparable"),
    ("recompute path did not repeat", "answers_not_comparable"),
    ("finish reason did not repeat", "answers_not_comparable"),
    ("same text with different finish reasons", "answers_not_comparable"),
    ("turn 1 prompt length changed", "answers_not_comparable"),
    ("turn 2 prompt length changed", "answers_not_comparable"),
    ("completion exceeds requested token limit", "answers_not_comparable"),
    ("completion token count did not repeat", "answers_not_comparable"))
# The first check may stop a run only for these. AT_ONCE: one conversation shows it.
AT_ONCE = {"reuse_not_reported", "no_cold_path", "setup_changed", "other_model"}
FAILED = {"request_failed", "cold_path_failed"}         # every conversation failed
EACH_TIME = {"cold_path_reuses", "reuse_not_always_reported"}   # the same one every time


class RemoteModel(cc.RequestError):
    """The model does not run on this server. Nothing more may be sent."""


# The rules for every file that this command and llm-cachecheck-hosted write.
NotAReport, check_out = ci_report.NotAReport, ci_report.check_out


def full_name(tag):
    """One spelling for the names that Ollama takes as the same.

    The log of Ollama 0.40.25 writes registry.ollama.ai/library/NAME:TAG for NAME:TAG.
    """
    default = "registry.ollama.ai/library/"
    if tag.startswith(default):
        tag = tag[len(default):]
    return tag if ":" in tag.rpartition("/")[2] else tag + ":latest"


def without_proxy(function):
    """The same function, but it ignores http_proxy and the proxy of the system.

    A proxy would get every conversation. The function finds urllib among its module's
    globals. This gives it a private copy of them, so the imported module is not changed.
    """
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    names = types.SimpleNamespace(error=urllib.error, request=types.SimpleNamespace(
        Request=urllib.request.Request, urlopen=direct.open))
    return types.FunctionType(function.__code__, dict(vars(cc), urllib=names),
                              function.__name__, function.__defaults__)


http_json = without_proxy(cc.http_json)


class Ollama:
    """Ollama's own HTTP API.

    To add a runtime, write a class with the same members and add it to RUNTIMES:
    default_url, signal, signal_note, setup_words, setup_problem, setup_change, placement,
    other_models, cold_path, cold_name, unload_note, start_note, checks_first, describe(),
    check_version(), reported(), settings(), finish() and send(messages, cold).
    send() must return the dict that cachecheck.post_chat returns. Its
    cached_tokens must be None unless the server reported a count, and a cold
    request must raise cc.RequestError when the cold state is not confirmed.
    """

    default_url = "http://127.0.0.1:11434"
    signal = "prompt_eval_cached_count"
    signal_note = "By its source, Ollama reports this from version 0.33.3."
    setup_words = "The server version, loaded size, GPU share or context length"
    setup_problem = SETUP_PROBLEM
    cold_path, cold_name, unload_note = "call: ollama", "model loads", None
    start_note = None
    checks_first = False        # describe() asks for the version and the list of models instead
    # Keep the model loaded for much longer than the gap between two requests
    # of one probe.
    keep_alive = "10m"
    unload_wait = 60.0

    def __init__(self, args):
        self.args = args
        self.url = args.base_url.rstrip("/")
        self.digest = None
        self.version = None
        self.placement = None
        self.setup_change = None
        self.other_models = []      # names in replies that are not the model asked for

    def _call(self, path, body=None):
        try:
            data = http_json(self.url + path, body, None, self.args.timeout)
        except (http.client.HTTPException, OSError, ValueError) as exc:
            # http_json lets a reply that was cut short and a bad URL through, and an error
            # reply whose text does not arrive.
            raise cc.RequestError("no complete reply from %s: %s" % (path, exc)) from exc
        if not isinstance(data, dict):
            raise cc.RequestError("expected a JSON object from " + path)
        return data

    def _chat(self, body):
        data = self._call("/api/chat", body)
        name = data.get("model")
        if name and (not isinstance(name, str) or full_name(name) != full_name(self.args.model)):
            self.other_models.append(name)
        return data

    def _models(self, path):
        models = self._call(path).get("models")
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise cc.RequestError("expected a model list from " + path)
        return models

    def describe(self):
        """Read the version and the model digest. Raise if the tag is absent."""
        self.version = version = self._call("/api/version").get("version")
        wanted = (self.args.model, self.args.model + ":latest")
        found = [m for m in self._models("/api/tags") if m.get("name") in wanted]
        if len(found) != 1 or not isinstance(found[0].get("digest"), str):
            raise cc.RequestError("the server has no model with this exact tag. "
                                  "Use a tag that 'ollama list' shows. "
                                  "This command does not download models")
        if found[0].get("remote_model") or found[0].get("remote_host"):
            raise RemoteModel("this tag is a remote model. No conversation was sent")
        self.digest = found[0]["digest"]
        return {"build_info": "ollama %s" % version if isinstance(version, str) else None,
                "model_digest": self.digest}

    def check_version(self):
        """Another server can have started during the run."""
        version = self._call("/api/version").get("version")
        if version != self.version:
            self.setup_change = self.setup_change or {"first": {"version": self.version},
                                                      "changed": {"version": version}}
            self.args.serving_identity_changed = True

    def _loaded(self):
        for m in self._models("/api/ps"):
            if m.get("digest") == self.digest:
                return m
        return None

    def unload(self):
        """End the model process and wait until the server stops listing it."""
        reply = self._chat({"model": self.args.model, "messages": [],
                            "keep_alive": 0, "stream": False})
        if reply.get("done_reason") != "unload":
            raise local_servers.ColdError("the server did not confirm the unload request")
        deadline = time.monotonic() + self.unload_wait
        while self._loaded() is not None:
            if time.monotonic() > deadline:
                raise local_servers.ColdError(
                    "the model was still loaded after an unload request")
            time.sleep(0.05)

    finish = unload

    def reported(self):
        """What the replies say about the server. Nothing here."""
        return {}

    def settings(self):
        return {"num_ctx": self.args.num_ctx, "repeat_penalty": 1.0}

    def check_warm(self):
        if self._loaded() is None:
            raise cc.RequestError("the model was not loaded before the warm request")

    def send(self, messages, cold):
        args = self.args
        if cold:
            self.unload()
        else:
            self.check_warm()
        body = {"model": args.model, "messages": messages, "stream": False,
                "keep_alive": self.keep_alive,
                # Return an error instead of dropping part of the conversation.
                "truncate": False, "shift": False,
                # Plain greedy decoding, whatever the model file sets.
                "options": {"temperature": 0, "seed": args.seed,
                            "num_predict": args.max_tokens, "num_ctx": args.num_ctx,
                            "repeat_penalty": 1.0, "presence_penalty": 0.0,
                            "frequency_penalty": 0.0}}
        if args.no_think:
            body["think"] = False
        data = self._chat(body)
        message = data.get("message")
        if (data.get("done") is not True or data.get("error") is not None
                or not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("tool_calls")
                or any(message.get(k) is not None and not isinstance(message[k], str)
                       for k in ("content", "thinking"))):
            raise cc.RequestError("expected one complete assistant text reply")
        if data.get("remote_model") or data.get("remote_host"):
            raise RemoteModel("the reply came from a remote model")
        self.check_placement()
        prompt = cc.token_count(data.get("prompt_eval_count"))
        cached = cc.token_count(data.get(self.signal))
        if cached is not None and (prompt is None or cached > prompt):
            cached = None
        rejected = {}
        if cached is None and data.get(self.signal) is not None:
            rejected["rejected_cached_tokens"] = data[self.signal]
        return {"content": message.get("content") or "",
                "reasoning": message.get("thinking") or "",
                "finish_reason": data.get("done_reason"),
                "prompt_tokens": prompt,
                "completion_tokens": cc.token_count(data.get("eval_count")),
                "cached_tokens": cached,
                "system_fingerprint": None,
                "prompt_eval_duration_ns": cc.token_count(data.get("prompt_eval_duration")),
                "load_duration_ns": cc.token_count(data.get("load_duration")), **rejected}

    def check_placement(self):
        """A reload with another context size or GPU share is another setup."""
        loaded = self._loaded()
        if loaded is None:
            raise cc.RequestError("the model was not loaded after its reply")
        placement = {k: loaded.get(k) for k in ("size", "size_vram", "context_length")}
        if self.placement is None:
            self.placement = placement
        elif self.placement != placement:
            if self.setup_change is None:
                self.setup_change = {"first": self.placement, "changed": placement}
            self.args.serving_identity_changed = True


class OllamaOpenAI(local_servers.OpenAICompatible):
    """Ollama's OpenAI-compatible API. Ollama's own API does the unload and the checks."""

    default_url = Ollama.default_url
    signal = "usage.prompt_tokens_details.cached_tokens"
    signal_note = Ollama.signal_note
    setup_words = "The reported model, server version, loaded size, GPU share or context length"
    setup_problem = "reported model, loaded size, GPU share or context length changed during run"

    def __init__(self, args):
        super().__init__(args)
        self.native = Ollama(args)
        self.other_models = self.native.other_models    # both APIs name the model in a reply

    @property
    def placement(self):
        return self.native.placement

    @property
    def cold_path(self):
        return "command" if self.args.cold_words else "call: ollama"

    def describe(self):
        return self.native.describe()

    def make_cold(self):
        if self.args.cold_words:
            return super().make_cold()
        return self.native.unload()

    def check_warm(self):
        self.native.check_warm()

    def after_reply(self):
        self.native.check_placement()
        self.setup_change = self.setup_change or self.native.setup_change

    def check_version(self):
        self.native.check_version()
        self.setup_change = self.setup_change or self.native.setup_change

    def is_model(self, name):
        return full_name(name) == full_name(self.args.model)

    def finish(self):
        self.native.unload()


RUNTIMES = {"ollama": Ollama, "ollama-openai": OllamaOpenAI,
            "openai-compatible": local_servers.OpenAICompatible,
            "lemonade": local_servers.Lemonade, "tabbyapi": local_servers.TabbyAPI}


def bind_probe(runtime):
    """cachecheck.run_probe with this runtime as its transport.

    run_probe finds post_chat among its module's globals. This gives it a
    private copy of those globals, so the imported module is not changed. In
    its llamacpp mode it passes cache_prompt=False for every request that must
    be computed from scratch and True for the warm request.
    """
    def send(url, messages, args, cache_prompt=None, cache_salt=None):
        return runtime.send(messages, cold=cache_prompt is False)

    return types.FunctionType(cc.run_probe.__code__,
                              dict(vars(cc), post_chat=send), "run_probe")


class Once:
    """A runtime that sends each different request once and repeats the reply it got.

    run_probe asks for every request twice. With this it sends one first turn, one warm and one
    cold second turn, and its rule for a valid probe stays the rule of the first check."""

    def __init__(self, runtime):
        self.runtime, self.seen = runtime, {}

    def send(self, messages, cold):
        key = json.dumps([cold, messages])
        if key not in self.seen:
            self.seen[key] = self.runtime.send(messages, cold)
        return dict(self.seen[key])


def replies(result):
    return [reply for path in PATHS for reply in result[path]]


def answer(reply):
    """The hash that stands for an answer."""
    text = json.dumps([reply["content"], reply["reasoning"]])
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def repeatable(result):
    """Usable for description: each request repeated and no count conflicts."""
    pairs = [result[k] for k in ("turn1", "cache_path", "recompute_path")]
    return (not result["inconsistent_comparison"]
            and all(cc.same_answer(a, b) for a, b in pairs)
            and all(a["content"].strip() for a, _ in pairs))


def observe(results):
    """Describe what was seen. None of this confirms that a cache was used."""
    usable = [r for r in results if repeatable(r)]

    def median_ms(path):
        times = [x["prompt_eval_duration_ns"] for r in results for x in r[path]
                 if x["prompt_eval_duration_ns"] is not None]
        return round(statistics.median(times) / 1e6, 1) if times else None

    return {"probes_repeatable": len(usable),
            "probes_repeatable_and_different": sum(r["paths_differ"] for r in usable),
            "median_prompt_ms_warm": median_ms("cache_path"),
            "median_prompt_ms_cold": median_ms("recompute_path")}


def reason(problem):
    if problem.startswith("cache hit covered"):
        return "cache hit too short"
    if problem.startswith("recompute path reused"):
        return "recompute path reused cached tokens"
    return problem.split(":")[0]


def error_text(exc, args):
    """A server can repeat a prompt in its error message. With --no-text keep only the status."""
    found = re.match(r"HTTP [0-9]{3}", str(exc))
    return (found.group() if args.no_text and found else
            ci_report.hide_paths(str(exc), [args.model]))


def without_text(results):
    """The same results with a hash and a length in place of each answer."""
    def short(reply):
        out = {k: v for k, v in reply.items() if k not in ("content", "reasoning")}
        if type(out.get("rejected_cached_tokens", 0)) not in (int, float):
            out["rejected_cached_tokens"] = "not a number"
        return dict(out, answer_sha256=answer(reply), answer_chars=len(reply["content"]))

    def one(result):
        out = dict(result, **{p: [short(x) for x in result[p]] for p in PATHS if p in result})
        if result.get("second_test"):
            out["second_test"] = one(result["second_test"])
        return out
    return [one(r) for r in results]


def judge(planned, results, signal_reported, changed, other_model, confirm=False, cold=True):
    """Return (verdict, exit code). No reuse report means no verdict.

    With confirm, a difference counts only if a second test showed it again."""
    valid = [r for r in results if r["valid"]]
    if not results:
        return "no_verdict_every_probe_failed", 2
    if not signal_reported:
        return "no_verdict_reuse_not_reported", 2
    if not cold:
        return "no_verdict_no_cold_path", 2
    if changed:
        return "no_verdict_setup_changed", 2
    if other_model:
        return "no_verdict_other_model", 2
    if any(r["paths_differ"] for r in valid):
        if confirm and not any(confirmed(r) for r in valid):
            return "no_verdict_difference_not_confirmed", 2
        return "divergence", 1
    if len(valid) < cc.MIN_VALID_SHARE * planned:
        return "no_verdict_too_few_valid_probes", 2
    return "no_difference_detected", 0


def confirmed(result):
    return (result["valid"] and result["paths_differ"]
            and (result["second_test"] or {}).get("status") == "confirmed")


def compare_tests(first, again):
    """What the second test of one probe shows. again is None if a request failed."""
    if again is None:
        return {"status": "failed", "valid": False,
                "problems": ["a request of the second test failed"]}
    if answer(first["turn1"][0]) != answer(again["turn1"][0]):
        # The first answer is part of the second request.
        again["problems"].append("the request is not the one of the first test")
        again["valid"] = False
    same = all(answer(first[p][0]) == answer(again[p][0]) for p in PATHS[1:])
    status = ("not_valid" if not again["valid"] else "confirmed" if same else
              "other_answers" if again["paths_differ"] else "no_difference")
    keep = ("valid", "problems", "paths_differ", "reasoning_differs", "first_difference_char",
            "cache_hit", "recompute_cached_tokens") + PATHS
    return dict({"status": status}, **{k: again[k] for k in keep})


def not_run_test():
    """The second test of a probe that needed one, in a run that stopped before it."""
    return {"status": "not_run", "valid": False, "problems": ["the second test was not run"]}


def second_line(again):
    if again["status"] == "confirmed":
        return "CONFIRMED, the same two answers again"
    return "not confirmed, " + {
        "no_difference": "the warm requests gave the same answer as the cold ones",
        "other_answers": "a difference, but not the same two answers as in the first test",
        "failed": "a request of the second test failed"}.get(
            again["status"], "the second test was not valid (%s)" % "; ".join(again["problems"]))


# ---- The first check ----

def problem_kind(text):
    """The class of a problem that run_probe reports, or None for a text that is not known."""
    return next((kind for start, kind in PROBLEM_KINDS if text.startswith(start)), None)


def complete(result):
    """True if each reply has the token counts and a finish reason that run_probe knows."""
    return all(x["prompt_tokens"] and x["completion_tokens"]
               and x["finish_reason"] in ("stop", "length") for x in replies(result))


def look(result, runtime):
    """The problem of one completed conversation of the first check, or None if it is valid."""
    counts = [result[p][0]["cached_tokens"] for p in PATHS]
    kinds = {problem_kind(p) for p in result["problems"]}
    if set(counts) == {None}:
        return "reuse_not_reported"
    if runtime.cold_path == "none":
        # A cold path would not help a server that leaves the count out.
        return ("reuse_not_always_reported" if None in counts and complete(result)
                else "no_cold_path")
    if runtime.other_models:
        return "other_model"
    if result["valid"]:
        return None
    return ("setup_changed" if "setup_changed" in kinds else
            "incomplete_reply" if not complete(result) else
            "reuse_not_always_reported" if None in counts else
            "cold_path_reuses" if "cold_path_reuses" in kinds else
            "empty_answer" if "empty_answer" in kinds else
            "answers_not_comparable" if "reuse" not in kinds else
            "no_reuse" if counts[1] == 0 else "reuse_out_of_range")


def rules_out(found):
    """True if every conversation tried shows the same ground for "no".

    A reuse of 0 with a reported count is none, and neither is a reply that is not complete."""
    kinds = set(found)
    return kinds <= FAILED or len(kinds) == 1 and kinds <= EACH_TIME


def size(probe):
    return len(probe["followup"]) + sum(len(m["content"]) for m in probe["messages"])


def first_check(runtime, args, probes):
    """One short exchange: can this server give a verdict? Up to two more if it fell short.

    The outcome is "yes" if every conversation tried was valid, "no" if AT_ONCE or rules_out() has
    a ground, and else "not clear". Only "no" stops a full run. The requests are those that the
    full run sends, with the same settings, so that a ground is not one of the check alone.
    With a --hit-tolerance above 1 one conversation proves little, because the shortfall of a
    cache in blocks changes with the length. Then all three are tried.
    Returns a dict for the report, with the server's message in "message", and True if a warm
    request of any conversation reused tokens."""
    found, results, message, kind_of = [], [], None, message_kind(None)
    all_three, at_once = args.hit_tolerance > 1, False
    while len(found) < FIRST_CHECK_TRIES:
        probe = probes[len(found) % len(probes)]
        if len(found) == FIRST_CHECK_TRIES - 1 and set(found) <= FAILED:
            probe = min(probes, key=size)       # the others may be too long for the context
        try:
            result = bind_probe(Once(runtime))(probe, len(found) + 1, args, "local")
        except RemoteModel:
            raise
        except cc.RequestError as exc:
            result, message, kind_of = None, str(exc), message_kind(exc)
            kind = ("cold_path_failed" if isinstance(exc, local_servers.ColdError)
                    else "request_failed")
        else:
            kind = look(result, runtime)
        found.append(kind)
        results.append(result)
        at_once = kind in AT_ONCE or runtime.cold_path == "none" and result is not None
        if at_once or kind is None and not all_three:
            break
    outcome = ("no" if at_once or rules_out(found) else
               "yes" if set(found) == {None} else "not clear")
    problem = (None if outcome == "yes" else found[-1] if outcome == "no" else
               next(kind for kind in found if kind))
    done = [(kind, r) for kind, r in zip(found, results) if r]
    out = {"outcome": outcome, "possible": outcome != "no", "tries": len(found),
           "tries_not_valid": sum(kind is not None for kind, _ in done),
           "problems": [], "expected_shape": None if problem == "cold_path_failed" else False,
           "reuse_reported": None, "warm_reused_tokens": None, "warm_expected_tokens": None,
           "first_prompt_tokens": None, "cold_reused_tokens": None, "problem": problem,
           "message": message if outcome == "not clear" or not done else None}
    out.update(kind_of if out["message"] else message_kind(None))
    if not done:
        return out, False
    # The numbers are from the conversation that shows the problem, or from the last one.
    result = next((r for kind, r in done if kind == problem), done[-1][1])
    turn1, warm, cold = (result[p][0] for p in PATHS)
    counts = [x["cached_tokens"] for x in (turn1, warm, cold)]
    p1, c1 = turn1["prompt_tokens"], turn1["completion_tokens"]
    out.update(expected_shape=complete(result),
               reuse_reported="no" if set(counts) == {None} else
               "in some replies" if None in counts else "yes",
               warm_reused_tokens=counts[1], first_prompt_tokens=p1,
               warm_expected_tokens=p1 + c1 - 1 if p1 and c1 else None,
               # A first turn is cold too.
               cold_reused_tokens=None if None in (counts[0], counts[2]) else
               max(counts[0], counts[2]),
               problems=result["problems"] if outcome == "no" else
               list(dict.fromkeys(p for _, r in done for p in r["problems"])))
    return out, any(r["cache_path"][0]["cached_tokens"] for _, r in done)


def message_kind(exc):
    """What the message of a failed request is about, for the report, if that is known."""
    refused = local_servers.context_refusal(str(exc)) if exc else None
    return {"message_kind": "context_length" if refused else
            "timed_out" if exc and local_servers.timed_out(exc) else None,
            "refused_prompt_tokens": refused[0] if refused else None,
            "server_context_tokens": refused[1] if refused else None}


def timeout_line(args):
    return ("No reply came within --timeout, %g seconds. If the server is only slow, give a higher "
            "--timeout." % args.timeout)


def context_advice(args, prompt, context):
    """What to do about a conversation that is longer than the context length."""
    if args.runtime == "ollama":
        return ("The conversation is longer than the context length. This command asks Ollama for "
                "%d tokens (--num-ctx) and not to cut the prompt. Give a higher --num-ctx. Long "
                "conversations of your own need a larger value." % args.num_ctx)
    return ("The conversation is longer than the context length of the server%s. That length is set "
            "where the server is started. Set a larger one there, or use shorter conversations "
            "(--probes)." % (" (%d tokens, and the server has %d)" % (prompt, context)
                             if prompt and context else ""))


def check_context_advice(check, args):
    return context_advice(args, check["refused_prompt_tokens"], check["server_context_tokens"])


def no_think_words(args):
    return ("--no-think" if args.runtime == "ollama" else
            "the field of your server that turns thinking off, in --extra-body")


def full_run_words(runtime):
    """How to start a full run after a first check."""
    return "add --no-preflight" if runtime.checks_first else "leave out --preflight"


def other_name(runtime, number=0):
    """The name of another model in a reply, for one line of text."""
    name = runtime.other_models[number]
    return "%.100r" % (ci_report.short_name(name) if isinstance(name, str) else name)


def model_step(args, runtime):
    """What to do about a reply that named another model."""
    if args.runtime == "ollama":
        return ("Look at which server answers at this address. It has to answer with the model in "
                "--model.")
    return clean(args, "If the model in the replies is the one you want to check, use its name: "
                 "--model %s. Or give the model another name where the server is started. "
                 "llama-server takes one with --alias."
                 % ci_report.one_line(ci_report.file_name(runtime.other_models[0])))


def advice(check, args, runtime):
    """What to do about a problem that rules a verdict out."""
    refused = re.match("HTTP (400|422)", check["message"] or "")
    # Without a cold path, or after one of these problems, a full run has no verdict either.
    rest = "" if runtime.cold_path == "none" or check["problem"] in (
        "no_cold_path", "setup_changed", "other_model") else (
        " The check tried %d conversation%s. To start the full run anyway, %s."
        % (check["tries"], "s" * (check["tries"] > 1), full_run_words(runtime)))
    if check["message_kind"] == "context_length":
        return check_context_advice(check, args) + rest
    return {
        "request_failed": "Check the address, the model name and the server's own log." + (
            " If the server refuses a field that this command always sends (%s), the command "
            "cannot be used with it." % ("options" if args.runtime == "ollama" else
                                         "temperature, seed, max_tokens, stream")
            if refused else " If the server was only slow to start, run this again."),
        "cold_path_failed": "Without a cold path there is no verdict. Correct it and try again.",
        "reuse_not_reported": "This command cannot give a verdict for this server and version. %s"
                              % (runtime.signal_note or "LOCAL.md lists what the pages of some "
                                 "servers say about it."),
        "reuse_not_always_reported": "A reply without the count does not prove that nothing was "
                                     "reused. This command cannot give a verdict here.",
        "no_cold_path": "Give --unload-call NAME for a server that has one, or --cold-command "
                        "with a program that restarts or unloads your server.",
        "setup_changed": "%s changed between two requests. Keep them fixed."
                         % runtime.setup_words,
        "other_model": model_step(args, runtime) if check["problem"] == "other_model" else None,
        "cold_path_reuses": "The cold request must start from nothing. %sLook for a cache on disk "
                            "or a server that did not restart, or use a --cold-command that ends "
                            "the server." % (runtime.unload_note + " " if runtime.unload_note
                                             else "")}[check["problem"]] + rest


def seen_words(check):
    """What was not right in a first check that is not clear. One line."""
    parts = []
    if check["tries_not_valid"]:
        parts.append("%d of %d conversations tried were not valid: %s." % (
            check["tries_not_valid"], check["tries"], "; ".join(check["problems"])))
    if check["message"]:
        parts.append("A request or the cold path failed: %s." % " ".join(check["message"].split()).rstrip("."))
    return " ".join(parts)


def causes(check, args, reused):
    """Why a first check can be not clear, and how to tell the causes apart.

    reused: a warm request of the check reused tokens, so the cache is on."""
    kinds = {problem_kind(p) for p in check["problems"]}
    lines = []
    if any(p.startswith(("cache hit covered", "turn-1 answer")) for p in check["problems"]):
        if not reused:
            lines.append("The cache is off. Then the reuse is 0 in every conversation, also in a "
                         "long one. Look for the cache setting of your server.")
        lines += [
            "The server caches in blocks. Then a conversation shorter than a block shows 0, and "
            "longer ones show reuse in steps of the block size. Look for the block size in the "
            "settings of the server, and set --hit-tolerance to the block size minus 1.",
            "The answers of this model are short, or it sends thinking text. Then the reuse ends "
            "near the end of the first prompt (%s tokens here). For short answers use other "
            "conversations (--probes). For thinking text use %s."
            % (check["first_prompt_tokens"], no_think_words(args)),
            "The tolerance does not fit. --hit-tolerance is %d. The reuse may fall short by that "
            "many tokens, and it must reach into the first answer. Compare it with the block size "
            "minus 1." % args.hit_tolerance]
    if "cold_path_reuses" in kinds:
        lines.append("The cold path does not always work. Then some cold requests in the report "
                     "of the full run have reused tokens and others have 0. Look for a cache on disk, or use a "
                     "--cold-command that ends the server.")
    if "incomplete_reply" in kinds:
        lines.append("A reply had no finish reason, or one other than stop and length. Then the "
                     "report of the full run shows it under finish_reason. A probe with such a reply is not valid, so "
                     "there is no verdict if every conversation has one.")
    if "count" in kinds:
        lines.append("The server leaves a number out of some replies. Then the report of the full run has null "
                     "there. A probe with such a reply is not valid, so there is no verdict if "
                     "every conversation has one.")
    if "empty_answer" in kinds:
        lines.append("The model sent no visible answer. Then the report of the full run shows an empty answer. If "
                     "it sends thinking text, use %s." % no_think_words(args))
    if check["message"]:
        lines.append("A request or the cold path failed. Then the message above or the server's own "
                     "log says why. A conversation can be too long for the context length.")
    if check["message_kind"] == "context_length":
        lines.append(check_context_advice(check, args))
    elif check["message_kind"] == "timed_out":
        lines.append(timeout_line(args))
    return lines or ["The check knows no cause for this. The report of the full run has the "
                     "numbers of every request."]


def print_check(check, runtime, args):
    shape, reported = check["expected_shape"], check["reuse_reported"]
    print("1. Does the server answer in the expected shape? %s" % (
        "Yes." if shape else "Not known." if shape is None else "No."))
    if check["message"] and check["outcome"] == "no":
        print("   %s" % check["message"])
        if check["message_kind"] == "timed_out":
            print("   " + timeout_line(args))
    print("2. Does it report reused prompt tokens? %s" % (
        "Not known." if reported is None else
        "No. No reply has a usable count (field %s)." % runtime.signal if reported == "no" else
        "Only in some replies." if reported != "yes" else
        "Yes. The warm request reused %d tokens, and about %s were expected." % (
            check["warm_reused_tokens"], check["warm_expected_tokens"] or "an unknown number")))
    cold = check["cold_reused_tokens"]
    print("3. Does the cold path reuse nothing? %s" % (
        "There is none. No way was given to make the server drop its state."
        if runtime.cold_path == "none" else "Not known." if cold is None else
        "Yes. The cold requests reported 0 reused tokens." if cold == 0 else
        "No. A cold request reused %d tokens." % cold))


def check_line(args, runtime):
    """What the first check is about to do. It is silent until it ends."""
    no_cold = runtime.cold_path == "none"
    return ("The first check starts now: one conversation of two turns, the second turn warm and "
            "cold. That is %s%s. One request may take up to %g seconds (--timeout)." % (
                "at most 9 requests" if args.hit_tolerance > 1 else "3 requests",
                ("" if args.hit_tolerance > 1 else ", and at most three times that") if no_cold else
                (" and 6 %s" if args.hit_tolerance > 1 else
                 " and 2 %s, and at most three times that") % runtime.cold_name, args.timeout))


def cost_lines(n, args, runtime):
    lines = ["%d probes: %d requests and about %d %s." % (n, 6 * n, 4 * n, runtime.cold_name)]
    if runtime.cold_path == "none":
        return ["%d probes: %d requests." % (n, 6 * n)]
    lines.append("Second test: a probe that differs is tested once more. That adds at most %d "
                 "requests and %d %s, and none if no probe differs."
                 % (6 * n, 4 * n, runtime.cold_name) if args.confirm else
                 "Second test: off. One test decides.")
    return lines + ([] if args.no_preflight or args.preflight or not runtime.checks_first else [
        ("The first check comes before that: at most 9 requests and 6 %s."
         if args.hit_tolerance > 1 else
         "The first check comes before that: 3 requests and 2 %s, and at most three times that.")
        % runtime.cold_name])


def possible_line(check, args):
    """What a first check with the outcome yes means."""
    line = "a verdict is possible on this server. The check did not compare any answers."
    if args.hit_tolerance > 1:
        line += (" But only %d conversations were tried with --hit-tolerance %d. If the server "
                 "keeps its cache in blocks of more than %d tokens, others can fall short by "
                 "more, and the full run can end without a verdict."
                 % (check["tries"], args.hit_tolerance, args.hit_tolerance + 1))
    return line


# ---- The command ----

def explain(verdict, results, planned, check, args, runtime):
    """(reason, next step) of a run without a verdict. Holds no text of a server."""
    valid = sum(r["valid"] for r in results)
    if verdict == "no_verdict_first_check_failed":
        return ("The first check found that this server cannot give a verdict, so the full run was "
                "not started (%s)." % check["problem"].replace("_", " "),
                advice(check, args, runtime))
    if verdict == "no_verdict_difference_not_confirmed":
        return ci_report.not_confirmed(results), (
            "The difference can be chance, or it can be real and rare. Run it again with more "
            "conversations (--probes) and compare the answers in the reports. See LOCAL.md.")
    if verdict == "no_verdict_other_model":
        return ("A reply of the server named another model than the one asked for.",
                model_step(args, runtime))
    return {
        "no_verdict_stopped_by_user": "The run was stopped by the user. %d of %d probes were "
                                      "finished. This is no finding and no pass." % (
                                          len(results), planned),
        "no_verdict_every_probe_failed": "No probe completed.",
        "no_verdict_reuse_not_reported": "No reply said how many prompt tokens were reused.",
        "no_verdict_no_cold_path": "No way was given to make the server drop its state, so there "
                                   "is no proven cold request.",
        "no_verdict_setup_changed": runtime.setup_words + " changed during the run.",
        "no_verdict_too_few_valid_probes": "Only %d of %d probes were valid, and 80%% are needed."
                                           % (valid, planned)}.get(verdict), (
        "Run it again while nothing else uses this server."
        if verdict == "no_verdict_setup_changed" else
        "Run the same command with --preflight. It says what is missing and lists possible causes."
        if check is None and verdict in ("no_verdict_too_few_valid_probes",
                                         "no_verdict_every_probe_failed") else
        "The first check was not clear. The option --preflight lists possible causes."
        if verdict == "no_verdict_too_few_valid_probes" and check
        and check["outcome"] == "not clear" else None)


def print_next(step):
    print("What to do next: " + step)
    if "LOCAL.md" in step:
        print("LOCAL.md is at " + GUIDE)


def print_example(report, probes):
    """One changed answer that counts, as llm-cachecheck shows it. Never for the user's own probes."""
    row = next((r for r in report["probes"] if ci_report.counted(r, report)
                and r["first_difference_char"] is not None), None)
    if row and report["probe_set"] == "built-in" and "content" in row["cache_path"][0]:
        print("Same conversation, same settings, two answers (probe %d):\n" % row["probe"])
        cc.show_change(probes[row["probe"] - 1]["followup"], row)
        print()


def print_summary(report, runtime, thinking, why, step, too_long, probes):
    """why: the reason without the second tests that were not run, which have a line of their own.
    step: the next step, with the short name of the guide. too_long: a line, or None."""
    summary, seen = report["summary"], report["observations"]
    n = summary["probes_planned"]
    print()
    print_example(report, probes)
    asked = n - summary["probes_not_run"]
    print("Asked: %d conversation%s of two turns, %s." % (
        asked, "" if asked == 1 else "s",
        "with the cache in use" if runtime.cold_path == "none" else
        "each with the cache in use and again after %s" % (
            "your cold command" if runtime.cold_path == "command" else "the model was unloaded")))
    if report["verdict"] == "no_verdict_reuse_not_reported":
        rejected = [x["rejected_cached_tokens"] for r in report["probes"] for x in replies(r)
                    if "rejected_cached_tokens" in x]
        if rejected:
            print("NO VERDICT. The replies gave numbers of reused prompt tokens that cannot be "
                  "right (field %s), for example %.40r." % (runtime.signal, rejected[0]))
        else:
            print("NO VERDICT. No reply said how many prompt tokens were reused "
                  "(field %s)." % runtime.signal)
        print("The cache may or may not have been used. The lines below are "
              "observations, not a pass and not a finding about the cache.")
        if runtime.signal_note and not rejected:
            print(runtime.signal_note)
        print("  repeatable probes: %d of %d" % (seen["probes_repeatable"], n))
        print("  of these, warm and cold answers differed: %d"
              % seen["probes_repeatable_and_different"])
    else:
        print("%d of %d answers differed with the cache in use."
              % (summary["probes_differed_first"], summary["probes_valid"]))
        if any(r["second_test"] for r in report["probes"]):
            print("Second test: %d of %d probes that differed gave the same two answers again."
                  % (summary["probes_confirmed"], summary["probes_differed_first"]))
        if ci_report.second_left(report["probes"])[0]:
            print("Second tests not run: %d of %d." % ci_report.second_left(report["probes"]))
        if report["verdict"] == "no_verdict_difference_not_confirmed":
            print("NO VERDICT. " + report["reason"])
            print_next(step)
        elif report["verdict"] == "no_verdict_stopped_by_user":
            print("NO VERDICT. " + why)
        elif report["verdict"] == "no_verdict_no_cold_path":
            print("NO VERDICT. %s The lines above and below are observations, not a pass and not "
                  "a finding about the cache." % report["reason"])
            print("  Every request could reuse the cache. The report has the number for each.")
        elif report["verdict"] == "no_verdict_setup_changed":
            print("NO VERDICT. %s changed during the run." % runtime.setup_words)
            print_next(step)
        elif report["verdict"] == "no_verdict_other_model":
            print("NO VERDICT. " + report["reason"])
            print_next(step)
        elif report["verdict"] == "no_verdict_every_probe_failed":
            print("NO VERDICT. No probe completed.")
        elif report["verdict"] == "no_verdict_too_few_valid_probes":
            print("NO VERDICT. Fewer than 80% of the probes were valid.")
        if report["verdict"] == "divergence":
            print("What to do next: " + step)
        elif report["exit_code"] == 0 and report["probe_set"] == "built-in":
            print("What to do next: Check your own conversations. Add --probes FILE.")
        if (report["exit_code"] == 2 and "--preflight" in (step or "")
                and not (too_long or report["stopped"])):
            (note if report["preflight"] else print)("What to do next: " + step)
    if report["setup_change"]:
        for name in ("first", "changed"):
            print("  %s setup: %s" % (name, ", ".join(
                "%s %s" % item for item in report["setup_change"][name].items())))
    context, asked = (report["loaded"] or {}).get("context_length"), report["settings"].get("num_ctx")
    if None not in (context, asked) and context != asked:
        print("The server loaded the model with context length %s, not %s as asked with --num-ctx."
              % (context, asked))
    if ci_report.cut_note(summary):
        print("Note: " + ci_report.cut_note(summary))
    if None not in (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]):
        print("  median prompt time: warm %.1f ms, cold %.1f ms (timing does "
              "not prove reuse)" % (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]))
    if summary["probes_valid"] < n:
        print("%d of %d probes were not valid:" % (n - summary["probes_valid"], n))
        if summary["probes_failed"]:
            print("  request failed: %d" % summary["probes_failed"])
        if too_long:
            print("  " + too_long)
        if summary["probes_not_run"]:
            print("  not run: %d" % summary["probes_not_run"])
        reasons = dict(summary["inconclusive_reasons"])
        if report["verdict"] == "no_verdict_reuse_not_reported":
            print("  every completed probe lacks %s count of reused prompt tokens"
                  % ("a possible" if rejected else "the"))
            for key in ("cache hit not confirmed", "recompute path not confirmed"):
                reasons.pop(key, None)
            if all(x["prompt_tokens"] and x["completion_tokens"]
                   for r in report["probes"] for x in replies(r)):
                reasons.pop("missing or invalid token counts", None)
        for key, count in sorted(reasons.items()):
            print("  %s: %d" % (key, count))
    if thinking and not report["settings"]["no_think"]:
        print("The model sent thinking text. Add --no-think and run again."
              if report["runtime"] == "ollama" else
              "The model sent thinking text. Turn it off with a field of your server in "
              "--extra-body and run again.")


def parse(argv):
    ap = argparse.ArgumentParser(
        prog="llm-cachecheck local", formatter_class=ci_report.Help,
        description="Compare warm and cold answers from a local model runtime. "
                    "Unloads and reloads the model many times.",
        epilog="Exit status: 0 no difference, 1 a difference that a second test confirmed (with "
               "--no-confirm: one test), 2 no verdict. "
               "With --preflight: 0 a verdict is possible or it is not clear, 2 it is not "
               "possible. The first line says which. "
               "A verdict needs Ollama 0.33.3 or newer. By its source, that is the "
               "first release that reports reused prompt tokens. Another server must report "
               "them too. Real runs, "
               "on one Mac with qwen2.5-coder:0.5b-instruct-q4_K_M. On 2026-12-21: "
               "Ollama 0.32.6 gave no verdict, because it does not report them. "
               "Ollama 0.40.25 gave the verdict divergence, with 19 of 20 probes "
               "valid and 1 of these different. On 2026-12-22: Ollama 0.40.25, with the runtimes "
               "ollama and ollama-openai, and llama-server of llama.cpp, build b10434, with "
               "openai-compatible and --cold-command, gave no difference on 5 probes, 4 of them "
               "valid. With 9 probes Ollama 0.40.25 gave the verdict divergence, confirmed by the "
               "second test. No other version and no other server was run. "
               "The guide: " + GUIDE.replace("reference/", ""))
    ap.add_argument("--runtime", choices=sorted(RUNTIMES), default="ollama",
                    help="ollama (default), openai-compatible for any other server, or a preset of "
                         "it. The presets lemonade and tabbyapi were tested only against "
                         "stand-ins. See LOCAL.md")
    ap.add_argument("--base-url", help="server root (default for ollama: %s). "
                                       "openai-compatible needs it" % Ollama.default_url)
    ap.add_argument("--model", required=True, help="exact tag of a model that is already installed")
    ap.add_argument("--preflight", action="store_true",
                    help="only the first check: one to three short exchanges that show if a "
                         "verdict is possible on this server: yes, not clear or no. Writes no "
                         "report")
    ap.add_argument("--no-preflight", action="store_true",
                    help="start the full run without the first check. With the runtime ollama a run "
                         "always starts like this")
    ap.add_argument("--confirm", action="store_true", default=True,
                    help="test a probe that differs once more (this is the default)")
    ap.add_argument("--no-confirm", dest="confirm", action="store_false",
                    help="let one test decide")
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false",
                    help="try every probe also when the server stopped answering. Without this the "
                         "run ends if at least two probes in a row timed out or could not connect "
                         "and 80%% valid probes can no longer be reached. Use it for a server that "
                         "hangs for a while and comes back")
    other = ap.add_argument_group("servers other than Ollama's own API")
    other.add_argument("--unload-call", choices=sorted(local_servers.UNLOAD_CALLS),
                       help="make a cold request with the documented unload call of this server")
    other.add_argument("--cold-command", metavar='"PROGRAM ARG ..."',
                       help="make a cold request with your own program that restarts or unloads "
                            "the server. Started without a shell. Its output is not shown")
    other.add_argument("--cold-timeout", type=float, default=300, metavar="SECONDS",
                       help="longest wait for that program and for the server to answer again "
                            "(default 300)")
    other.add_argument("--extra-body", metavar="JSON",
                       help="more fields for each chat request, as a JSON object. The report "
                            "holds them, or only their names with --no-text")
    other.add_argument("--key-env", metavar="NAME",
                       help="environment variable that holds the key, if your server wants one")
    other.add_argument("--allow-remote", action="store_true",
                       help="allow a --base-url that is not on this computer")
    ap.add_argument("--probes", metavar="FILE",
                    help="your own two-turn conversations, as JSON Lines, in place of "
                         "the %d built-in ones" % len(cc.PROBES))
    ap.add_argument("--n", type=int, help="number of probes to run (default: all)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--num-ctx", type=int,
                    help="context length sent with every request (default 4096). Only for the "
                         "runtime ollama")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=300,
                    help="seconds to wait for one reply, including the model load "
                         "(default 300)")
    ap.add_argument("--hit-tolerance", type=int, default=1,
                    help="tokens the reported reuse may fall short by (default 1)")
    ap.add_argument("--no-think", action="store_true",
                    help="turn thinking off. Use it for a model that sends thinking text. Only "
                         "for the runtime ollama")
    ap.add_argument("--out",
                    help="report file. It holds every answer, unless --no-text is given. Without "
                         "this option it is %s, and an earlier report with that name is kept "
                         "under a name with its date. With it, an earlier report is replaced. Any "
                         "other file is never replaced" % REPORT_NAME)
    ap.add_argument("--no-text", action="store_true",
                    help="put no answer and no server message in the output. The report has a "
                         "hash of each answer instead")
    ap.add_argument("--markdown", metavar="FILE", help="also write a short Markdown summary")
    ap.add_argument("--junit", metavar="FILE",
                    help="also write a JUnit XML file, with one test case for each probe and no "
                         "text of prompts or answers. See reference/CI.md")
    ap.add_argument("--version", action="version", version=cc.__version__)
    args = ap.parse_args(argv)
    args.out_given = args.out is not None
    args.out = args.out if args.out_given else REPORT_NAME
    if not args.model.strip():
        ap.error("--model needs a nonempty value")
    native = args.runtime == "ollama"
    if not native and (args.num_ctx is not None or args.no_think):
        ap.error("--num-ctx and --no-think are only for the runtime ollama. Set the context "
                 "length in your server, and use --extra-body for a field of its chat API")
    if native and args.num_ctx is None:
        args.num_ctx = 4096
    if (args.max_tokens <= 0 or (native and args.num_ctx <= 0) or args.hit_tolerance < 0
            or not all(math.isfinite(t) and t > 0 for t in (args.timeout, args.cold_timeout))):
        ap.error("invalid settings")
    if args.preflight and args.no_preflight:
        ap.error("use --preflight or --no-preflight, not both")
    args.no_preflight = args.no_preflight or not RUNTIMES[args.runtime].checks_first
    args.secrets = args.key = args.cold_words = None
    server_options(ap, args, native)
    files = [os.path.realpath(p) for p in (args.out, args.markdown, args.junit) if p]
    if len(set(files)) < len(files):
        ap.error("--out, --markdown and --junit need different files")
    args.probe_sha = None
    probes = cc.builtin_probes()
    if args.probes:
        try:
            probes, args.probe_sha = cc.load_probes(args.probes)
        except (OSError, cc.ProbeFileError) as exc:
            ap.error("--probes file: %s" % exc)
    if args.n is None:
        args.n = len(probes)
    if not 1 <= args.n <= len(probes):
        ap.error("--n must be between 1 and %d" % len(probes))
    # Fields that cachecheck.run_probe reads.
    args.mode, args.skip_hit_check = "llamacpp", False
    args.completions = args.no_salt = args.logprobs = False
    args.temperature = 0
    args.serving_identity_changed = False
    return args, probes[:args.n]


def server_options(ap, args, native):
    """Check the options for servers other than Ollama's own API, and read the key."""
    given = [name for name, value in (
        ("--unload-call", args.unload_call), ("--cold-command", args.cold_command),
        ("--extra-body", args.extra_body), ("--key-env", args.key_env),
        ("--allow-remote", args.allow_remote)) if value]
    args.base_url = args.base_url or RUNTIMES[args.runtime].default_url
    if native:
        if given:
            ap.error("%s: not for the runtime ollama" % " and ".join(given))
        return
    if args.runtime == "ollama-openai" and args.unload_call:
        ap.error("--unload-call: this runtime already unloads the model through Ollama's own API")
    if args.unload_call and args.cold_command:
        ap.error("use --unload-call or --cold-command, not both")
    if not args.base_url:
        ap.error("this runtime needs --base-url, the address of your server")
    if args.cold_command is not None:
        if os.environ.get("CACHECHECK_NO_COLD_COMMAND"):
            ap.error("--cold-command is switched off here by CACHECHECK_NO_COLD_COMMAND")
        try:
            args.cold_words = local_servers.split_command(args.cold_command)
        except ValueError:
            ap.error("--cold-command is empty or has a quote that is not closed")
    if args.extra_body is not None:
        try:
            args.extra_body = cc.strict_json(args.extra_body)
        except (ValueError, RecursionError):
            args.extra_body = None
        if not isinstance(args.extra_body, dict):
            ap.error("--extra-body needs one JSON object")
        fixed = sorted(local_servers.FIXED_FIELDS & set(args.extra_body))
        if fixed:
            ap.error("--extra-body cannot set %s" % ", ".join(fixed))
    if args.key_env:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", args.key_env):
            ap.error("--key-env takes the name of an environment variable, not the key")
        args.key = os.environ.get(args.key_env) or None
        if args.key is None:
            ap.error("the environment variable named in --key-env is not set")
        if len(args.key) < local_servers.SHORTEST_KEY or not all("!" <= c <= "~"
                                                                 for c in args.key):
            ap.error("the value of the variable in --key-env is shorter than %d characters, or "
                     "holds a space or a line break. A shorter key could not be kept out of the "
                     "report" % local_servers.SHORTEST_KEY)
    args.secrets = local_servers.Key(args.key)
    try:
        args.base_url = local_servers.base_url(args.base_url, args.allow_remote, args.key)
    except ValueError as exc:
        ap.error(str(exc))


def signal_reported(results):
    return any(x["cached_tokens"] is not None for r in results for x in replies(r))


def verdict_of(probes, results, args, runtime, confirm=False):
    return judge(len(probes), results, signal_reported(results), args.serving_identity_changed,
                 runtime.other_models, confirm, runtime.cold_path != "none")


def checked(runtime, args, probes):
    """What first_check returns, with its message made safe to show."""
    check, reused = first_check(runtime, args, probes)
    if check["message"]:
        check["message"] = error_text(check["message"], args)
    return check, reused


def build_words(server):
    """The engine line of the block for sharing. A fingerprint is no product name."""
    shown = ci_report.fingerprint(server)
    if shown is None:
        return server["build_info"]
    return "%s, fingerprint %s" % (server["build_info"] or "(fill in engine and version)", shown)


def model_words(args):
    """--model for the screen and the block for sharing. The server gets it as it was typed."""
    return ci_report.with_words(ci_report.file_name(args.model), ci_report.is_path(args.model))


def print_header(args, props):
    print("%s, model %s" % (props["build_info"] or args.runtime, model_words(args)))
    if props["model_digest"]:
        print("model digest: %s" % props["model_digest"])


def clean(args, text):
    return args.secrets.key(text) if args.secrets else text


def list_warning(args, runtime):
    """A line if the server has a list of models and --model is not in it, else None."""
    names = [ci_report.one_line(name, None) for name in getattr(runtime, "listed", [])]
    wanted = ci_report.one_line(args.model, None)
    if not names or any(ci_report.fits(name, wanted) for name in names):
        return None
    listed, wanted = [ci_report.short_name(name) for name in names], ci_report.short_name(wanted)
    return clean(args, "Warning: the server does not list the model %s. It lists: %s%s. The run goes on, "
                 "because some servers take an alias.%s" % (
                     wanted, ", ".join(listed[:5]),
                     " and %d more" % (len(listed) - 5) if len(listed) > 5 else "",
                     " The path in the list is not the one in --model." if wanted in listed else ""))


def reply_warning(args, runtime):
    """A line if the replies name another model than --model, else None."""
    shown = ci_report.reported_model(runtime.reported(), ci_report.file_name(args.model))
    return shown and clean(args, "Warning: --model is %s, but the replies name the model %s." % (
        ci_report.short_name(args.model), shown))


def start_help(args, exc):
    """More words for a server that did not answer the first request."""
    lines = []
    if args.runtime in ("ollama", "ollama-openai"):
        try:
            parts = urllib.parse.urlsplit(args.base_url)
            good = parts.scheme in ("http", "https") and parts.hostname
        except ValueError:
            good = False
        if not good:
            return ["--base-url must start with http:// or https:// and name a host."]
        if local_servers.unanswered(exc):
            # Without a user name or a password that the address can hold.
            lines.append("Nothing answers at %s://%s. Is Ollama running there? Start it, or give "
                         "the address of your server with --base-url." % (
                             parts.scheme, parts.netloc.rpartition("@")[2]))
    return lines + ([timeout_line(args)] if local_servers.timed_out(exc) else [])


def preflight_only(args, probes, runtime, props):
    """--preflight: 2 if no verdict is possible on this server, else 0. The outcome comes first."""
    check, reused, remote, unloaded, stopped = None, False, None, True, False
    try:
        check, reused = checked(runtime, args, probes)
    except RemoteModel as exc:
        remote = exc
    except KeyboardInterrupt:
        note("Stopping.")
        stopped = True
    finally:
        try:
            runtime.finish()
        except (cc.RequestError, KeyboardInterrupt):
            unloaded = False
    if stopped:
        print("First check: stopped.")
        if not unloaded:
            print("Could not unload the model at the end of the check.")
        print("NO VERDICT. The first check was stopped by the user.")
        return 2
    print("First check: %s." % (check["outcome"] if check else "no"))
    print_header(args, props)
    if not unloaded:
        print("Could not unload the model at the end of the check.")
    if remote:
        print("NO VERDICT. Stopped at the first check: %s" % remote)
        return 2
    if reply_warning(args, runtime):
        note(reply_warning(args, runtime))
    print_check(check, runtime, args)
    if check["outcome"] == "no":
        print("A verdict is NOT possible on this server as it is set up now.")
        print_next(advice(check, args, runtime))
        return 2
    if check["outcome"] == "yes":
        line = possible_line(check, args)
        print(line[0].upper() + line[1:])
    else:
        print("It is not clear if this server can give a verdict. " + seen_words(check))
        if reused and check["warm_reused_tokens"] == 0:
            print("The cache is on: the warm request of another conversation reused tokens.")
        print("Possible causes, and how to tell them apart:")
        for line in causes(check, args, reused):
            print("  - " + line)
        print("What to do next: remove a cause that you find, or start the full run. It goes on "
              "after this result, and the number of valid probes decides. To skip this check, %s."
              % full_run_words(runtime))
    print("The full run would cost:")
    for line in cost_lines(len(probes), args, runtime):
        print("  " + line)
    return 0


def stop_advice(args):
    return ("Look at the server's own log. If the server is only slow, give a higher --timeout (now "
            "%g seconds). To try every probe in any case, add --no-early-stop." % args.timeout)


def block_lines(report):
    """More lines for the block for sharing, so that it is not misread on its own."""
    summary, model = report["summary"], ci_report.reported_model(report["server"], report["model"])
    once = summary["probes_differed_first"] - (summary["probes_diverged"])
    left, needed = ci_report.second_left(report["probes"])
    return [line for line in (
        model and "model in the replies: " + model,
        once and "differed once, not confirmed: %d" % once,
        left and "second tests not run: %d of %d" % (left, needed),
        summary["probes_not_run"] and "not run: %d" % summary["probes_not_run"],
        ci_report.cut_note(summary) and "cut answers: " + ci_report.cut_note(summary),
        # The counts can look like a clean result.
        report["exit_code"] == 2 and "verdict: " + report["verdict"]) if line]


def note(text):
    """Progress that is no result. It goes to standard error, so that the output stays the same."""
    print(text, file=sys.stderr, flush=True)


def run(argv):
    args, probes = parse(argv)
    outputs = [(option, path, given) for option, path, given in (
        ("--out", args.out, args.out_given), ("--markdown", args.markdown, True),
        ("--junit", args.junit, True)) if path and not args.preflight]
    try:
        for option, path, _ in outputs:
            ci_report.keep_files(option, path, COMMAND, args.probes)
    except OSError as exc:
        print("NO VERDICT. Cannot write the report: %s" % exc)
        return 2
    runtime = RUNTIMES[args.runtime](args)
    if args.preflight:
        note(check_line(args, runtime))
    try:
        props = runtime.describe()
    except cc.RequestError as exc:
        if args.preflight:
            print("First check: no.")
        print("NO VERDICT. Cannot start: %s" % error_text(exc, args))
        for line in start_help(args, exc):
            print(line)
        return 2
    except KeyboardInterrupt:
        print("NO VERDICT. The command was stopped by the user.")
        return 2
    if runtime.start_note:
        note(runtime.start_note)
        note("LOCAL.md is at " + GUIDE)
    if list_warning(args, runtime):
        note(list_warning(args, runtime))
    if args.preflight:
        return preflight_only(args, probes, runtime, props)
    try:
        for _, path, _ in outputs:
            check_out(path)         # not earlier, because it makes the folder of the report
    except OSError as exc:
        print("NO VERDICT. Cannot write the report: %s" % exc)
        return 2
    print_header(args, props)
    for line in cost_lines(len(probes), args, runtime):
        note(line)

    run_probe = bind_probe(runtime)
    results, failed, check = [], [], None
    errors, too_long, stopped, by_user = [], [], None, False

    def test(probe, i, name):
        """One test of one probe, or None after a message if a request failed."""
        named = len(runtime.other_models)
        try:
            r = run_probe(probe, i, args, "local")
        except RemoteModel:
            raise
        except cc.RequestError as exc:
            print("probe %2d/%d%s: request failed: %s" % (
                i, len(probes), name, error_text(exc, args)), flush=True)
            if local_servers.timed_out(exc):
                print("  " + timeout_line(args), flush=True)
            errors.append(exc)
            return None
        r["problems"] = [runtime.setup_problem if p == FINGERPRINT_PROBLEM else p
                         for p in r["problems"]]
        if runtime.cold_path == "none":
            r["valid"] = False
            r["problems"].append(NO_COLD_PROBLEM)
        if len(runtime.other_models) > named:
            r["problems"].append("%s: %s" % (MODEL_PROBLEM, other_name(runtime, named)))
            r["valid"], r["inconsistent_comparison"] = False, True
        return r

    i = lost = 0
    try:
        if not args.no_preflight:
            note(check_line(args, runtime))
            check, _ = checked(runtime, args, probes)
            if check["outcome"] == "yes":
                note("First check: " + possible_line(check, args))
            elif check["outcome"] == "not clear":
                note("Warning: the first check is not clear. %s The full run goes on, and the "
                     "number of valid probes decides. The option --preflight lists possible "
                     "causes. To skip this check, add --no-preflight." % seen_words(check))
                if check["message_kind"] == "timed_out":
                    note(timeout_line(args))
        for i, probe in enumerate(probes if check is None or check["possible"] else [], 1):
            r = test(probe, i, "")
            if r is None:
                failed.append({"probe": i, "probe_id": probe.get("id")})
                refused = local_servers.context_refusal(str(errors[-1]))
                too_long += [refused] if refused else []
                lost = lost + 1 if local_servers.unanswered(errors[-1]) else 0
                left = len(probes) - i
                if (args.early_stop and lost >= 2 and left and sum(r["valid"] for r in results)
                        + left < cc.MIN_VALID_SHARE * len(probes)):
                    stopped = ("The run stopped early. The last %d probes got no answer from the "
                               "server, and 80%% valid probes could no longer be reached. %d of %d "
                               "probes were not run. A difference in them cannot be excluded."
                               % (lost, left, len(probes)))
                    print("%s %s" % (stopped, stop_advice(args)), flush=True)
                    break
                continue
            lost = 0
            r["second_test"] = None
            results.append(r)
            print("probe %2d/%d: %s" % (i, len(probes), cc.status_line(r)), flush=True)
        if args.confirm and verdict_of(probes, results, args, runtime)[0] == "divergence":
            for r in [r for r in results if r["valid"] and r["paths_differ"]]:
                i = r["probe"]
                if stopped:
                    r["second_test"] = not_run_test()
                    continue
                again = test(probes[i - 1], i, ", second test")
                r["second_test"] = compare_tests(r, again)
                if again:
                    print("probe %2d/%d, second test: %s" % (
                        i, len(probes), second_line(r["second_test"])), flush=True)
        if results or failed:
            try:
                runtime.check_version()
            except cc.RequestError:
                print("Could not read the server version again at the end of the run.")
    except RemoteModel as exc:
        print("NO VERDICT. Stopped at %s: %s" % ("probe %d" % i if i else "the first check", exc))
        return 2
    except KeyboardInterrupt:
        note("Stopping.")
        stopped, by_user = "The run was stopped by the user.", True
        if args.confirm and verdict_of(probes, results, args, runtime)[0] == "divergence":
            for r in results:
                if r["valid"] and r["paths_differ"] and r.get("second_test") is None:
                    r["second_test"] = not_run_test()
    finally:
        try:
            runtime.finish()
        except (cc.RequestError, KeyboardInterrupt):
            print("Could not unload the model at the end of the run.")

    valid = [r for r in results if r["valid"]]
    if check is not None and not check["possible"]:
        verdict, code = "no_verdict_first_check_failed", 2
    else:
        verdict, code = verdict_of(probes, results, args, runtime, args.confirm)
        # The rule of llm-cachecheck-hosted: enough valid probes, and a difference that counts.
        if by_user and (code != 1 or len(valid) < cc.MIN_VALID_SHARE * len(probes)):
            verdict, code = "no_verdict_stopped_by_user", 2
    done = {r["probe"] for r in results + failed}
    not_run = [{"probe": k, "probe_id": p.get("id")} for k, p in enumerate(probes, 1)
               if k not in done]
    differ = sum(r["paths_differ"] for r in valid)
    again = sum(confirmed(r) for r in valid) if args.confirm else None
    summary = {"probes_planned": len(probes), "probes_failed": len(failed),
               "probes_not_run": len(not_run), "probes_valid": len(valid),
               "probes_diverged": differ if again is None else again,
               "probes_differed_first": differ, "probes_confirmed": again,
               "probes_truncated": sum(r["truncated"] for r in results),
               # Once per probe, also if both of its warm requests have the same problem.
               "inconclusive_reasons": dict(Counter(
                   key for r in results for key in {reason(p) for p in r["problems"]})),
               "hit_check": "on" if signal_reported(results) else "not possible"}
    why, step = explain(verdict, results, len(probes), check, args, runtime)
    left, needed = ci_report.second_left(results)
    full_why = why + " %d of %d second tests were not run." % (left, needed) if (
        left and verdict == "no_verdict_stopped_by_user") else why
    advised = None
    if too_long:
        advised = "longer than the context length: %d. %s" % (
            len(too_long), context_advice(args, *too_long[0]))
    if code == 1:
        step = CHANCE
    elif verdict in ("no_verdict_every_probe_failed", "no_verdict_too_few_valid_probes"):
        step = (stop_advice(args) if stopped else
                context_advice(args, *too_long[0]) if too_long else step)
    now = time.gmtime()
    report = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
              "tool": "llm-cachecheck " + cc.__version__, "command": COMMAND,
              "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", now),
              "runtime": args.runtime,
              # The word that llm-cachecheck-hosted uses. verdict says why there is none.
              "outcome": "inconclusive" if code == 2 else verdict,
              "verdict": verdict, "exit_code": code, "reason": full_why,
              "next_step": step and re.sub("(?<!/)LOCAL[.]md", GUIDE, step, count=1),
              "stopped": stopped,
              "confirm": args.confirm,
              "base_url": args.base_url, "model": ci_report.file_name(args.model),
              "model_was_path": ci_report.is_path(args.model),
              "server": dict(props, **runtime.reported()),
              # The computer of this command. Never its name, a user or a path.
              "client": {"os": platform.system(), "os_release": platform.release(),
                         "machine": platform.machine(), "python": platform.python_version()},
              "settings": dict({"max_tokens": args.max_tokens, "seed": args.seed,
                                "temperature": 0, "hit_tolerance": args.hit_tolerance,
                                "no_think": args.no_think, "timeout": args.timeout,
                                "cold_path": runtime.cold_path}, **runtime.settings()),
              "preflight": check,
              "probe_set": "own file" if args.probes else "built-in",
              "probe_file_sha256": args.probe_sha,
              "summary": summary, "observations": observe(results),
              "loaded": runtime.placement, "setup_change": runtime.setup_change,
              "failed_probes": failed,
              "not_run_probes": not_run,
              "probes": results, "method": cc.CITATION}
    if args.no_text:
        # Hash the answers first. A key that an answer repeats is removed after that.
        report["probes"] = without_text(results)
    if args.key:
        report = args.secrets.clean(report)
    writers = {"--out": lambda fh: json.dump(report, fh, indent=1),
               "--markdown": lambda fh: fh.write(ci_report.local_markdown(report)),
               "--junit": lambda fh: fh.write(ci_report.junit(report))}
    try:
        moved, replaced = ci_report.write_files(
            [output + (writers[output[0]],) for output in outputs], COMMAND, args.probes)
    except NotAReport as exc:
        print("NO VERDICT. The report could not get its name: %s" % exc)
        return 2
    except OSError as exc:
        print("NO VERDICT. The report could not be written: %s" % exc)
        print("There is no new report. An earlier one was not changed.")
        return 2

    if verdict == "no_verdict_first_check_failed":
        print()
        print_check(check, runtime, args)
        print("NO VERDICT. " + why)
        print_next(step)
    else:
        print_summary(report, runtime, any(x["reasoning"] for r in results for x in replies(r)),
                      why, step, advised, probes)
    if stopped and code == 1:
        print("Note: " + stopped)
    if reply_warning(args, runtime):
        note(reply_warning(args, runtime))
    print("verdict: %s (exit %d)" % (verdict, code))
    for line in moved:
        print(line)
    print("Report written to %s. It holds %s.%s" % (
        args.out, "no answer text" if args.no_text else "every answer",
        " An earlier file was replaced: %s." % ", ".join(replaced) if replaced else ""))
    if verdict == "no_verdict_first_check_failed":
        return code
    print()
    args.mode = "local (%s)" % args.runtime
    args.model = model_words(args)          # no request follows
    block = cc.result_block(args, dict(props, build_info=build_words(report["server"])), summary,
                            time.strftime("%Y-%m-%d %H:%M", now)).split("\n")
    block[-1:-1] = block_lines(report)
    print("\n".join(block))
    print("Method: " + cc.CITATION)
    return code


def main(argv=None):
    """Python exits 1 on an uncaught error. Here 1 means only a difference."""
    try:
        return run(argv)
    except Exception:
        traceback.print_exc()
        print("NO VERDICT. The command failed.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
