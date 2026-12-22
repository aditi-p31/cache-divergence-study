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

The command unloads and reloads the model many times. Do not point it at a
server that other people or programs are using. It never downloads a model.

Exit status: 0 no difference and at least 80% of probes valid, 1 at least one
valid probe differs, 2 no verdict. A failure of the command itself also exits 2.

Standard library only. Python 3.8 or newer.
"""

import argparse
from collections import Counter
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
import types

if __package__:
    import llm_cachecheck as cc
    from llm_cachecheck import ci_report
else:
    import cachecheck as cc
    import ci_report


SCHEMA, SCHEMA_VERSION = "llm-cachecheck-local-report", 1

# run_probe's words for args.serving_identity_changed, and what this mode saw.
FINGERPRINT_PROBLEM = "reported model or server fingerprint changed during run"
SETUP_PROBLEM = "loaded size, GPU share or context length changed during run"


class RemoteModel(cc.RequestError):
    """The model does not run on this server. Nothing more may be sent."""


class Ollama:
    """Ollama's own HTTP API.

    To add a runtime, write a class with the same members and add it to RUNTIMES:
    default_url, signal, setup_change, describe(), unload() and
    send(messages, cold).
    send() must return the dict that cachecheck.post_chat returns. Its
    cached_tokens must be None unless the server reported a count, and a cold
    request must raise cc.RequestError when the cold state is not confirmed.
    """

    default_url = "http://127.0.0.1:11434"
    signal = "prompt_eval_cached_count"
    # Keep the model loaded for much longer than the gap between two requests
    # of one probe.
    keep_alive = "10m"
    unload_wait = 60.0

    def __init__(self, args):
        self.args = args
        self.url = args.base_url.rstrip("/")
        self.digest = None
        self.placement = None
        self.setup_change = None

    def _call(self, path, body=None):
        try:
            data = cc.http_json(self.url + path, body, None, self.args.timeout)
        except (http.client.HTTPException, ValueError) as exc:
            # http_json lets a reply that was cut short and a bad URL through.
            raise cc.RequestError("no complete reply from %s: %s" % (path, exc)) from exc
        if not isinstance(data, dict):
            raise cc.RequestError("expected a JSON object from " + path)
        return data

    def _models(self, path):
        models = self._call(path).get("models")
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise cc.RequestError("expected a model list from " + path)
        return models

    def describe(self):
        """Read the version and the model digest. Raise if the tag is absent."""
        version = self._call("/api/version").get("version")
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

    def _loaded(self):
        for m in self._models("/api/ps"):
            if m.get("digest") == self.digest:
                return m
        return None

    def unload(self):
        """End the model process and wait until the server stops listing it."""
        reply = self._call("/api/chat", {"model": self.args.model, "messages": [],
                                         "keep_alive": 0, "stream": False})
        if reply.get("done_reason") != "unload":
            raise cc.RequestError("the server did not confirm the unload request")
        deadline = time.monotonic() + self.unload_wait
        while self._loaded() is not None:
            if time.monotonic() > deadline:
                raise cc.RequestError("the model was still loaded after an unload request")
            time.sleep(0.05)

    def send(self, messages, cold):
        args = self.args
        if cold:
            self.unload()
        elif self._loaded() is None:
            raise cc.RequestError("the model was not loaded before the warm request")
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
        data = self._call("/api/chat", body)
        message = data.get("message")
        if (data.get("done") is not True or data.get("error") is not None
                or not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("tool_calls")
                or any(message.get(k) is not None and not isinstance(message[k], str)
                       for k in ("content", "thinking"))):
            raise cc.RequestError("expected one complete assistant text reply")
        if data.get("remote_model") or data.get("remote_host"):
            raise RemoteModel("the reply came from a remote model")
        self._check_placement()
        prompt = cc.token_count(data.get("prompt_eval_count"))
        cached = cc.token_count(data.get(self.signal))
        if cached is not None and (prompt is None or cached > prompt):
            cached = None
        return {"content": message.get("content") or "",
                "reasoning": message.get("thinking") or "",
                "finish_reason": data.get("done_reason"),
                "prompt_tokens": prompt,
                "completion_tokens": cc.token_count(data.get("eval_count")),
                "cached_tokens": cached,
                "system_fingerprint": None,
                "prompt_eval_duration_ns": cc.token_count(data.get("prompt_eval_duration")),
                "load_duration_ns": cc.token_count(data.get("load_duration"))}

    def _check_placement(self):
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


RUNTIMES = {"ollama": Ollama}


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


def replies(result):
    return result["turn1"] + result["cache_path"] + result["recompute_path"]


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


def check_out(path):
    """Raise OSError if the report cannot be written. Leave no new file."""
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    existed = os.path.exists(path)
    with open(path, "a", encoding="utf-8"):
        pass
    if not existed:
        os.remove(path)


def error_text(exc, no_text):
    """A server can repeat a prompt in its error message. With no_text keep only the status."""
    found = re.match(r"HTTP [0-9]{3}", str(exc))
    return found.group() if no_text and found else str(exc)


def without_text(results):
    """The same results with a hash and a length in place of each answer."""
    def short(reply):
        out = {k: v for k, v in reply.items() if k not in ("content", "reasoning")}
        text = json.dumps([reply["content"], reply["reasoning"]])
        return dict(out, answer_sha256=hashlib.sha256(text.encode("ascii")).hexdigest(),
                    answer_chars=len(reply["content"]))
    return [dict(r, **{path: [short(x) for x in r[path]]
                       for path in ("turn1", "cache_path", "recompute_path")}) for r in results]


def write_text(path, text):
    with open(path, "w", encoding="utf-8", errors="backslashreplace", newline="\n") as fh:
        fh.write(text)


def judge(planned, results, signal_reported, changed):
    """Return (verdict, exit code). No reuse report means no verdict."""
    valid = [r for r in results if r["valid"]]
    if not results:
        return "no_verdict_every_probe_failed", 2
    if not signal_reported:
        return "no_verdict_reuse_not_reported", 2
    if changed:
        return "no_verdict_setup_changed", 2
    if any(r["paths_differ"] for r in valid):
        return "divergence", 1
    if len(valid) < cc.MIN_VALID_SHARE * planned:
        return "no_verdict_too_few_valid_probes", 2
    return "no_difference_detected", 0


def print_summary(report, runtime):
    summary, seen = report["summary"], report["observations"]
    n = summary["probes_planned"]
    print()
    if report["verdict"] == "no_verdict_reuse_not_reported":
        print("NO VERDICT. No reply said how many prompt tokens were reused "
              "(field %s)." % runtime.signal)
        print("The cache may or may not have been used. The lines below are "
              "observations, not a pass and not a finding about the cache.")
        print("By its source, Ollama reports this from version 0.33.3.")
        print("  repeatable probes: %d of %d" % (seen["probes_repeatable"], n))
        print("  of these, warm and cold answers differed: %d"
              % seen["probes_repeatable_and_different"])
    else:
        print("%d of %d valid probes gave a different turn-2 answer on the warm path."
              % (summary["probes_diverged"], summary["probes_valid"]))
        if report["verdict"] == "no_verdict_setup_changed":
            print("NO VERDICT. The loaded size, GPU share or context length "
                  "changed during the run.")
        elif report["verdict"] == "no_verdict_every_probe_failed":
            print("NO VERDICT. No probe completed.")
        elif report["verdict"] == "no_verdict_too_few_valid_probes":
            print("NO VERDICT. Fewer than 80% of the probes were valid.")
    if report["setup_change"]:
        for name in ("first", "changed"):
            print("  %s setup: %s" % (name, ", ".join(
                "%s %s" % item for item in report["setup_change"][name].items())))
    if None not in (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]):
        print("  median prompt time: warm %.1f ms, cold %.1f ms (timing does "
              "not prove reuse)" % (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]))
    if summary["probes_valid"] < n:
        print("%d of %d probes were not valid:" % (n - summary["probes_valid"], n))
        if summary["probes_failed"]:
            print("  request failed: %d" % summary["probes_failed"])
        reasons = dict(summary["inconclusive_reasons"])
        if report["verdict"] == "no_verdict_reuse_not_reported":
            print("  every completed probe lacks the count of reused prompt tokens")
            for key in ("cache hit not confirmed", "recompute path not confirmed"):
                reasons.pop(key, None)
            if all(x["prompt_tokens"] and x["completion_tokens"]
                   for r in report["probes"] for x in replies(r)):
                reasons.pop("missing or invalid token counts", None)
        for key, count in sorted(reasons.items()):
            print("  %s: %d" % (key, count))
    if not report["settings"]["no_think"] and any(
            x["reasoning"] for r in report["probes"] for x in replies(r)):
        print("The model sent thinking text. Add --no-think and run again.")


def parse(argv):
    ap = argparse.ArgumentParser(
        prog="llm-cachecheck-local",
        description="Compare warm and cold answers from a local model runtime. "
                    "Unloads and reloads the model many times.",
        epilog="Exit status: 0 no difference, 1 a valid probe differs, 2 no verdict. "
               "A verdict needs Ollama 0.33.3 or newer. By its source, that is the "
               "first release that reports reused prompt tokens. Real runs on "
               "2026-12-21, on one Mac with qwen2.5-coder:0.5b-instruct-q4_K_M: "
               "Ollama 0.32.6 gave no verdict, because it does not report them. "
               "Ollama 0.40.25 gave the verdict divergence, with 19 of 20 probes "
               "valid and 1 of these different. No other version was run. "
               "See LOCAL.md in the CacheCheck repository.")
    ap.add_argument("--runtime", choices=sorted(RUNTIMES), default="ollama")
    ap.add_argument("--base-url", help="server root (default for ollama: %s)" % Ollama.default_url)
    ap.add_argument("--model", required=True, help="exact tag of a model that is already installed")
    ap.add_argument("--probes", metavar="FILE",
                    help="your own two-turn conversations, as JSON Lines, in place of "
                         "the %d built-in ones" % len(cc.PROBES))
    ap.add_argument("--n", type=int, help="number of probes to run (default: all)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--num-ctx", type=int, default=4096,
                    help="context length sent with every request (default 4096)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=300,
                    help="seconds to wait for one reply, including the model load "
                         "(default 300)")
    ap.add_argument("--hit-tolerance", type=int, default=1,
                    help="tokens the reported reuse may fall short by (default 1)")
    ap.add_argument("--no-think", action="store_true",
                    help="turn thinking off. Use it for a model that sends thinking text")
    ap.add_argument("--out", default="cachecheck_local_report.json",
                    help="report file. It holds every answer, unless --no-text is given")
    ap.add_argument("--no-text", action="store_true",
                    help="put no answer and no server message in the output. The report has a "
                         "hash of each answer instead")
    ap.add_argument("--markdown", metavar="FILE", help="also write a short Markdown summary")
    ap.add_argument("--junit", metavar="FILE",
                    help="also write a JUnit XML file, with one test case for each probe and no "
                         "text of prompts or answers. See CI.md")
    ap.add_argument("--version", action="version", version=cc.__version__)
    args = ap.parse_args(argv)
    if not args.model.strip():
        ap.error("--model needs a nonempty value")
    if (args.max_tokens <= 0 or args.num_ctx <= 0 or args.hit_tolerance < 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        ap.error("invalid settings")
    files = [os.path.abspath(p) for p in (args.out, args.markdown, args.junit) if p]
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
    args.base_url = args.base_url or RUNTIMES[args.runtime].default_url
    # Fields that cachecheck.run_probe reads.
    args.mode, args.skip_hit_check = "llamacpp", False
    args.serving_identity_changed = False
    return args, probes[:args.n]


def run(argv):
    args, probes = parse(argv)
    runtime = RUNTIMES[args.runtime](args)
    try:
        props = runtime.describe()
    except cc.RequestError as exc:
        print("NO VERDICT. Cannot start: %s" % error_text(exc, args.no_text))
        return 2
    try:
        for path in (args.out, args.markdown, args.junit):
            if path:
                check_out(path)
    except OSError as exc:
        print("NO VERDICT. Cannot write the report: %s" % exc)
        return 2
    print("%s, model %s" % (props["build_info"] or args.runtime, args.model))
    print("model digest: %s" % props["model_digest"])

    run_probe = bind_probe(runtime)
    results, failed = [], []
    try:
        for i, probe in enumerate(probes, 1):
            try:
                r = run_probe(probe, i, args, "local")
            except RemoteModel as exc:
                print("NO VERDICT. Stopped at probe %d: %s" % (i, exc))
                return 2
            except cc.RequestError as exc:
                failed.append({"probe": i, "probe_id": probe.get("id")})
                print("probe %2d/%d: request failed: %s" % (
                    i, len(probes), error_text(exc, args.no_text)), flush=True)
                continue
            r["problems"] = [SETUP_PROBLEM if p == FINGERPRINT_PROBLEM else p
                             for p in r["problems"]]
            results.append(r)
            print("probe %2d/%d: %s" % (i, len(probes), cc.status_line(r)), flush=True)
    finally:
        try:
            runtime.unload()
        except cc.RequestError:
            print("Could not unload the model at the end of the run.")

    valid = [r for r in results if r["valid"]]
    signal_reported = any(x["cached_tokens"] is not None for r in results for x in replies(r))
    verdict, code = judge(len(probes), results, signal_reported, args.serving_identity_changed)
    summary = {"probes_planned": len(probes), "probes_failed": len(failed),
               "probes_valid": len(valid),
               "probes_diverged": sum(r["paths_differ"] for r in valid),
               "probes_truncated": sum(r["truncated"] for r in results),
               "inconclusive_reasons": dict(Counter(reason(p) for r in results
                                                    for p in r["problems"])),
               "hit_check": "on" if signal_reported else "not possible"}
    now = time.gmtime()
    report = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
              "tool": "llm-cachecheck " + cc.__version__, "command": "llm-cachecheck-local",
              "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", now),
              "runtime": args.runtime,
              # The word that llm-cachecheck-hosted uses. verdict says why there is none.
              "outcome": "inconclusive" if code == 2 else verdict,
              "verdict": verdict, "exit_code": code,
              "base_url": args.base_url, "model": args.model, "server": props,
              "settings": {"max_tokens": args.max_tokens, "num_ctx": args.num_ctx,
                           "seed": args.seed, "temperature": 0, "repeat_penalty": 1.0,
                           "hit_tolerance": args.hit_tolerance, "no_think": args.no_think},
              "probe_set": "own file" if args.probes else "built-in",
              "probe_file_sha256": args.probe_sha,
              "summary": summary, "observations": observe(results),
              "setup_change": runtime.setup_change, "failed_probes": failed,
              "probes": results, "method": cc.CITATION}
    try:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(dict(report, probes=without_text(results)) if args.no_text else report,
                      fh, indent=1)
        if args.markdown:
            write_text(args.markdown, ci_report.local_markdown(report))
        if args.junit:
            write_text(args.junit, ci_report.junit(report))
    except OSError as exc:
        print("NO VERDICT. The report could not be written: %s" % exc)
        print("The file %s is missing or incomplete." % args.out)
        return 2

    print_summary(report, runtime)
    print("verdict: %s (exit %d)" % (verdict, code))
    print("Report written to %s. It holds %s." % (
        args.out, "no answer text" if args.no_text else "every answer"))
    print()
    args.mode = "local (%s)" % args.runtime
    print(cc.result_block(args, props, summary, time.strftime("%Y-%m-%d %H:%M", now)))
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
