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
import http.client
import json
import math
import os
import stat
import statistics
import sys
import time
import traceback
import types
import urllib.error
import urllib.request

if __package__:
    import llm_cachecheck as cc
else:
    import cachecheck as cc


# run_probe's words for args.serving_identity_changed, and what this mode saw.
FINGERPRINT_PROBLEM = "reported model or server fingerprint changed during run"
SETUP_PROBLEM = "loaded size, GPU share or context length changed during run"
MODEL_PROBLEM = "a reply named another model"


class RemoteModel(cc.RequestError):
    """The model does not run on this server. Nothing more may be sent."""


class NotAReport(OSError):
    """The report would replace a file that is not an earlier report."""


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
    default_url, signal, placement, setup_change, other_models, describe(),
    check_version(), unload() and send(messages, cold).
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
        self._check_placement()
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


def new_name(path):
    """A free name beside the report. The new report is written there first."""
    return "%s.%s.new" % (os.path.realpath(path), os.urandom(4).hex())


def check_out(path):
    """Raise OSError if the report cannot be written. Leave no new file."""
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        open(path, "a").close()
    if is_screen(path) or is_open_file(path):
        return
    new = new_name(path)
    try:
        open(new, "x").close()
    except OSError as exc:      # name the place that the user gave
        raise OSError(exc.errno, exc.strerror, os.path.dirname(path) or ".") from None
    os.remove(new)


def is_report(path):
    """True if the file holds one report of this command and nothing else."""
    try:
        with open(path, encoding="utf-8") as fh:
            report = json.load(fh)
    except (ValueError, RecursionError):
        return False
    return (isinstance(report, dict) and report.get("command") == "llm-cachecheck-local"
            and {"tool", "verdict", "probes"} <= set(report))


def is_screen(path):
    """True for the file that this command prints to, for example with --out /dev/stdout > FILE."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, "a") as fh:     # os.stat gives /dev/stdout another device number
            # Python sets sys.stdout to None if number 1 is closed at the start. Then a file that
            # is opened later, also the report itself, can get this number.
            return (sys.stdout is not None
                    and os.path.samestat(os.fstat(fh.fileno()), os.fstat(1)))
    except OSError:
        return False


def keep_files(out, probes):
    """Raise OSError if a report in `out` would replace anything but an earlier report."""
    # NEW/../FILE is found only once the folder NEW is made. realpath gives FILE before that.
    path = out if os.path.exists(out) else os.path.realpath(out)
    if not os.path.exists(path):
        return
    if probes and os.path.exists(probes) and os.path.samefile(path, probes):
        raise NotAReport("--out is the same file as --probes: %s. It was not changed" % out)
    if (os.path.isfile(path) and os.path.getsize(path) and not is_screen(path)
            and not is_report(path)):
        raise NotAReport("%s exists and is not an earlier report of this command. "
                         "It was not changed" % out)


def is_open_file(path):
    """True for a place that cannot be replaced: /dev/null, a named pipe, or /dev/stderr 2> FILE."""
    return os.path.exists(path) and (not os.path.isfile(path) or os.path.abspath(path).startswith(
        ("/dev/std", "/dev/fd/")))


def write_report(report, path, probes):
    """Write the report in full beside its place first, so that an earlier one is not lost."""
    if is_screen(path):         # a second way into the same file would write over the first
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.flush()
        return
    if is_open_file(path):
        with open(path, "a", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
        return
    target, new = os.path.realpath(path), new_name(path)
    with open(new, "x", encoding="utf-8") as fh:
        try:
            json.dump(report, fh, indent=1)
            fh.flush()
        except BaseException:
            os.remove(new)
            raise
    try:
        keep_files(path, probes)        # look again, because a run takes its time
        if os.path.exists(target):
            os.chmod(new, stat.S_IMODE(os.stat(target).st_mode))
            os.replace(new, target)
        else:
            settle(new, target)
    except OSError as exc:
        raise NotAReport("%s. The new report is complete, in %s" % (exc, new)) from None


def settle(new, target):
    """Give the file its name, but not in place of a file that has got this name since."""
    try:
        os.link(new, target)
    except FileExistsError:
        raise NotAReport("%s appeared during the run. It was not changed" % target) from None
    except OSError:             # no hard links in this folder
        os.rename(new, target)
    else:
        os.remove(new)


def judge(planned, results, signal_reported, changed, other_model):
    """Return (verdict, exit code). No reuse report means no verdict."""
    valid = [r for r in results if r["valid"]]
    if not results:
        return "no_verdict_every_probe_failed", 2
    if not signal_reported:
        return "no_verdict_reuse_not_reported", 2
    if changed:
        return "no_verdict_setup_changed", 2
    if other_model:
        return "no_verdict_other_model", 2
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
        if not rejected:
            print("By its source, Ollama reports this from version 0.33.3.")
        print("  repeatable probes: %d of %d" % (seen["probes_repeatable"], n))
        print("  of these, warm and cold answers differed: %d"
              % seen["probes_repeatable_and_different"])
    else:
        print("%d of %d valid probes gave a different turn-2 answer on the warm path."
              % (summary["probes_diverged"], summary["probes_valid"]))
        if report["verdict"] == "no_verdict_setup_changed":
            print("NO VERDICT. The server version, loaded size, GPU share or context length "
                  "changed during the run.")
        elif report["verdict"] == "no_verdict_other_model":
            print("NO VERDICT. A reply of the server named another model than the one asked for.")
        elif report["verdict"] == "no_verdict_every_probe_failed":
            print("NO VERDICT. No probe completed.")
        elif report["verdict"] == "no_verdict_too_few_valid_probes":
            print("NO VERDICT. Fewer than 80% of the probes were valid.")
    if report["setup_change"]:
        for name in ("first", "changed"):
            print("  %s setup: %s" % (name, ", ".join(
                "%s %s" % item for item in report["setup_change"][name].items())))
    context, asked = (report["loaded"] or {}).get("context_length"), report["settings"]["num_ctx"]
    if context not in (None, asked):
        print("The server loaded the model with context length %s, not %s as asked with --num-ctx."
              % (context, asked))
    if summary["probes_truncated"]:
        print("Note: %d of %d probes had answers that were cut, at --max-tokens or at the context "
              "length. Only the text up to the cut was compared." % (summary["probes_truncated"], n))
    if None not in (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]):
        print("  median prompt time: warm %.1f ms, cold %.1f ms (timing does "
              "not prove reuse)" % (seen["median_prompt_ms_warm"], seen["median_prompt_ms_cold"]))
    if summary["probes_valid"] < n:
        print("%d of %d probes were not valid:" % (n - summary["probes_valid"], n))
        if summary["probes_failed"]:
            print("  request failed: %d" % summary["probes_failed"])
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
                    help="report file. It holds every answer")
    ap.add_argument("--version", action="version", version=cc.__version__)
    args = ap.parse_args(argv)
    if not args.model.strip():
        ap.error("--model needs a nonempty value")
    if (args.max_tokens <= 0 or args.num_ctx <= 0 or args.hit_tolerance < 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        ap.error("invalid settings")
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
    try:
        keep_files(args.out, args.probes)
    except OSError as exc:
        print("NO VERDICT. Cannot write the report: %s" % exc)
        return 2
    runtime = RUNTIMES[args.runtime](args)
    try:
        props = runtime.describe()
    except cc.RequestError as exc:
        print("NO VERDICT. Cannot start: %s" % exc)
        return 2
    try:
        check_out(args.out)         # not earlier, because it makes the folder of the report
    except OSError as exc:
        print("NO VERDICT. Cannot write the report: %s" % exc)
        return 2
    print("%s, model %s" % (props["build_info"] or args.runtime, args.model))
    print("model digest: %s" % props["model_digest"])

    run_probe = bind_probe(runtime)
    results, failures = [], 0
    try:
        for i, probe in enumerate(probes, 1):
            named = len(runtime.other_models)
            try:
                r = run_probe(probe, i, args, "local")
            except RemoteModel as exc:
                print("NO VERDICT. Stopped at probe %d: %s" % (i, exc))
                return 2
            except cc.RequestError as exc:
                failures += 1
                print("probe %2d/%d: request failed: %s" % (i, len(probes), exc), flush=True)
                continue
            r["problems"] = [SETUP_PROBLEM if p == FINGERPRINT_PROBLEM else p
                             for p in r["problems"]]
            if len(runtime.other_models) > named:
                r["problems"].append("%s: %r" % (MODEL_PROBLEM, runtime.other_models[named]))
                r["valid"], r["inconsistent_comparison"] = False, True
            results.append(r)
            print("probe %2d/%d: %s" % (i, len(probes), cc.status_line(r)), flush=True)
        try:
            runtime.check_version()
        except cc.RequestError:
            print("Could not read the server version again at the end of the run.")
    finally:
        try:
            runtime.unload()
        except cc.RequestError:
            print("Could not unload the model at the end of the run.")

    valid = [r for r in results if r["valid"]]
    signal_reported = any(x["cached_tokens"] is not None for r in results for x in replies(r))
    verdict, code = judge(len(probes), results, signal_reported, args.serving_identity_changed,
                          runtime.other_models)
    summary = {"probes_planned": len(probes), "probes_failed": failures,
               "probes_valid": len(valid),
               "probes_diverged": sum(r["paths_differ"] for r in valid),
               "probes_truncated": sum(r["truncated"] for r in results),
               # Once per probe, also if both of its warm requests have the same problem.
               "inconclusive_reasons": dict(Counter(
                   key for r in results for key in {reason(p) for p in r["problems"]})),
               "hit_check": "on" if signal_reported else "not possible"}
    report = {"tool": "llm-cachecheck " + cc.__version__, "command": "llm-cachecheck-local",
              "runtime": args.runtime, "verdict": verdict, "exit_code": code,
              "base_url": args.base_url, "model": args.model, "server": props,
              "settings": {"max_tokens": args.max_tokens, "num_ctx": args.num_ctx,
                           "seed": args.seed, "temperature": 0, "repeat_penalty": 1.0,
                           "hit_tolerance": args.hit_tolerance, "no_think": args.no_think},
              "probe_set": "own file" if args.probes else "built-in",
              "probe_file_sha256": args.probe_sha,
              "summary": summary, "observations": observe(results),
              "loaded": runtime.placement, "setup_change": runtime.setup_change,
              "probes": results, "method": cc.CITATION}
    try:
        write_report(report, args.out, args.probes)
    except NotAReport as exc:
        print("NO VERDICT. The report could not get its name: %s" % exc)
        return 2
    except OSError as exc:
        print("NO VERDICT. The report could not be written: %s" % exc)
        print("There is no new report. An earlier one was not changed.")
        return 2

    print_summary(report, runtime)
    print("verdict: %s (exit %d)" % (verdict, code))
    print("Report written to %s. It holds every answer." % args.out)
    print()
    args.mode = "local (%s)" % args.runtime
    block = cc.result_block(args, props, summary, time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
    if code == 2:
        # The counts in the block can look like a clean result. Name the verdict before its last line.
        counts, end = block.rsplit("\n", 1)
        block = "%s\nverdict: %s\n%s" % (counts, verdict, end)
    print(block)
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
