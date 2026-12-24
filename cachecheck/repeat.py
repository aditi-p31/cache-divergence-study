"""Ask the same prompts several times, with the cache on and off, and count the answers that change."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

if __package__:
    from . import (CITATION, PROBES, ProbeFileError, RequestError, __version__, cached_tokens, http_json,
                   report_problem, strict_json, text_choice, token_count, write_report)
    from .fresh_server import FreshServer, ServerProblem, say, split_command
else:
    from cachecheck import (CITATION, PROBES, ProbeFileError, RequestError, __version__, cached_tokens, http_json,
                            report_problem, strict_json, text_choice, token_count, write_report)
    from fresh_server import FreshServer, ServerProblem, say, split_command

TOOL = "llm-cachecheck-repeat "
KEYS = {"id", "group", "prompt", "messages", "request"}
# Token counters of the whole vLLM server. Old versions leave a count of zero out of the reply.
COUNTER = r"^vllm:%s(?:_total)?(?:\{[^}]*\})? ([0-9.eE+]+)$"
COUNTERS = [re.compile(COUNTER % name, re.M) for name in ("prompt_tokens", "prefix_cache_hits")]


def read_prompts(path):
    """JSON Lines with one prompt each. Returns (prompts, sha256 of the file)."""
    if path is None:
        return [{"id": "%d" % n, "group": None, "request": {"messages": [{"role": "user", "content": q}]}}
                for n, (q, _) in enumerate(PROBES, 1)], None
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        lines = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    except UnicodeDecodeError:
        raise ProbeFileError("the file is not UTF-8 text")
    prompts, seen = [], set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = "line %d: " % number
        try:
            row = strict_json(line)
        except (ValueError, RecursionError):
            raise ProbeFileError(where + "not valid JSON")
        if not isinstance(row, dict) or set(row) - KEYS or len(KEYS & set(row) - {"id", "group"}) != 1:
            raise ProbeFileError(where + 'give one of "prompt", "messages" or "request", and if you like '
                                         'an "id" and a "group"')
        if "prompt" in row:
            request = {"messages": [{"role": "user", "content": row["prompt"]}]}
        else:
            request = row["request"] if "request" in row else {"messages": row["messages"]}
        messages = request.get("messages") if isinstance(request, dict) else None
        if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and m.get("content") for m in messages[-1:]):
            raise ProbeFileError(where + "it needs a text to send")
        if request.get("stream") or request.get("n", 1) != 1:
            raise ProbeFileError(where + '"stream" and "n" are not possible here')
        name = str(row.get("id", len(prompts) + 1))
        if name in seen:
            raise ProbeFileError(where + 'the id "%s" is there twice' % name)
        seen.add(name)
        prompts.append({"id": name, "group": None if row.get("group") is None else str(row["group"]),
                        "request": request})
    if not prompts:
        raise ProbeFileError("the file holds no prompts")
    return prompts, hashlib.sha256(raw).hexdigest()


def body_of(prompt, args):
    """The request. A full "request" from the file keeps every field that it has."""
    usual = {"model": args.model, "temperature": args.temperature, "seed": args.seed}
    if not {"max_tokens", "max_completion_tokens"} & set(prompt["request"]):
        usual["max_tokens"] = args.max_tokens
    if args.no_thinking:
        usual["chat_template_kwargs"] = {"enable_thinking": False}
    return dict({k: v for k, v in usual.items() if v is not None}, **prompt["request"])


def server_counts(url, timeout):
    """(prompt tokens, cached tokens) that a vLLM server has counted so far, or None."""
    root = urllib.parse.urlsplit(url)
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open("%s://%s/metrics" % (root.scheme, root.netloc), timeout=timeout) as reply:
            text = reply.read(8 << 20).decode("utf-8", "replace")
    except (OSError, ValueError):
        return None
    found = [pattern.findall(text) for pattern in COUNTERS]
    return tuple(sum(map(float, values)) for values in found) if all(found) else None


def counted(url, before, prompt_tokens, timeout):
    """Cached tokens of the one request since `before`, or None.

    The prompt counter must have moved by exactly this request. Otherwise the
    counters are not there yet, or the server also had other work."""
    if not before or not prompt_tokens:
        return None
    until = time.monotonic() + 2
    while True:
        after = server_counts(url, timeout)
        if after is None:
            return None
        moved = after[0] - before[0]
        if moved >= prompt_tokens or time.monotonic() > until:
            cached = after[1] - before[1]
            return int(cached) if moved == prompt_tokens and 0 <= cached <= prompt_tokens else None
        time.sleep(0.05)


def ask(prompt, args):
    """One answer as a small dict. A failed request has a "problem"."""
    root = args.base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    before = server_counts(root, args.timeout) if args.count_hits else None
    try:
        data = http_json(root + "/v1/chat/completions", body_of(prompt, args), args.api_key, args.timeout)
        choice = text_choice(data)
    except RequestError as exc:
        return {"problem": "request failed", "detail": str(exc)[:300]}
    message, usage = choice["message"], data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    text = message.get("content") or ""
    value = text
    if args.answer:
        found = args.answer.search(text)
        value = found and (found.group(1) if args.answer.groups else found.group(0))
    size = token_count(usage.get("prompt_tokens"))
    row = {"answer": text, "value": value, "finish_reason": choice.get("finish_reason"),
           "cached_tokens": cached_tokens(data), "prompt_tokens": size}
    if row["cached_tokens"] is None and before:
        row["cached_tokens"] = counted(root, before, size, args.timeout)
        if row["cached_tokens"] is not None:
            row["cached_tokens_from"] = "server counters"
    if not text.strip():
        row["problem"] = "empty answer (a thinking model? add --no-thinking)"
    elif value is None:
        row["problem"] = "--answer found nothing in the text"
    return row


def session(prompts, args, name):
    """Every pass over all prompts, in the order of the file. Returns rows[pass][prompt]."""
    rows = []
    with ThreadPoolExecutor(args.at_once) as pool:
        if args.in_a_row:
            columns = []
            for prompt in prompts:
                columns.append([ask(prompt, args) for _ in range(args.passes)])
                if len(columns) % 5 == 0 and len(columns) < len(prompts):
                    say("%s: %d of %d prompts done" % (name, len(columns), len(prompts)))
                if len(columns) == 1 and all(r.get("problem") == "request failed" for r in columns[0]):
                    raise RequestError(columns[0][0]["detail"])
            say("%s: %d prompts done, each %d times in a row" % (name, len(prompts), args.passes))
            return [list(row) for row in zip(*columns)]
        for number in range(1, args.passes + 1):
            began = time.monotonic()
            rows.append(list(pool.map(lambda p: ask(p, args), prompts)))
            say("%s: pass %d of %d done in %.0f s" % (name, number, args.passes, time.monotonic() - began))
            failed = [r for r in rows[-1] if r.get("problem") == "request failed"]
            if len(failed) == len(prompts):
                raise RequestError(failed[0]["detail"])
    return rows


def pattern(values):
    """How the answers of one prompt changed from pass to pass."""
    if len(set(values)) == 1:
        return "same"
    return "first" if len(values) > 2 and len(set(values[1:])) == 1 else "changed"


WORDS = {"same": "all %d the same", "first": "pass 1 differs, the later ones agree", "changed": "changes between passes"}


def summarize(prompts, rows, passes):
    """Facts of one session. Only prompts with an answer in every pass count."""
    result = []
    for i, prompt in enumerate(prompts):
        mine = [r[i] for r in rows]
        problems = sorted({r["problem"] for r in mine if r.get("problem")})
        cached = [r.get("cached_tokens") for r in mine]
        result.append({"id": prompt["id"], "group": prompt["group"], "problems": problems, "cached_tokens": cached,
                       "pattern": None if problems else pattern([r["value"] for r in mine])})
    good = [r for r in result if not r["problems"]]
    known = [(r[i]["cached_tokens"], r[i].get("prompt_tokens")) for r in rows for i in range(len(prompts))
             if not result[i]["problems"] and r[i]["cached_tokens"] is not None]
    most = any(size and 2 * count >= size for count, size in known)
    return {"prompts": len(result), "complete": len(good), "passes": passes,
            "changed": sum(r["pattern"] != "same" for r in good),
            "changed_only_on_pass_1": sum(r["pattern"] == "first" for r in good),
            "cache_use": ("not reported" if not known else "not used" if not any(count for count, _ in known)
                          else "used" if most else "only for a small part of each prompt"),
            "rows": result}


def compare(on, off, rows_on, rows_off):
    """Prompts that are steady without the cache and get another answer with it."""
    both = [i for i, (a, b) in enumerate(zip(on["rows"], off["rows"])) if not a["problems"] and not b["problems"]]
    steady = [i for i in both if off["rows"][i]["pattern"] == "same"]
    moved = [i for i in steady if any(r[i]["value"] != rows_off[0][i]["value"] for r in rows_on)]
    return {"prompts": len(both), "steady_without_cache": len(steady), "different_with_cache": len(moved),
            "ids": [on["rows"][i]["id"] for i in moved]}


def show(title, part):
    print("\n%s: %d prompts, %d passes" % (title, part["prompts"], part["passes"]))
    wide = min(24, max(len(r["id"]) for r in part["rows"]))
    for r in part["rows"]:
        known = [c for c in r["cached_tokens"] if c is not None]
        later = r["cached_tokens"][1:]
        cached = ("" if not known else "   cached tokens %s, then %s" % (
            r["cached_tokens"][0], later[0] if len(set(later)) == 1 else "%s to %s" % (
                min(known[1:] or known), max(known[1:] or known))))
        words = "no result: " + "; ".join(r["problems"]) if r["problems"] else WORDS[r["pattern"]]
        print("  %-*s %s%s" % (wide, ascii(r["id"])[1:-1][:24], words % part["passes"] if "%d" in words else words,
                               cached))


def headline(part, words):
    text = "%d of %d prompts changed their answer between passes %s" % (part["changed"], part["complete"], words)
    if part["changed_only_on_pass_1"]:
        text += ", %d of them only on pass 1" % part["changed_only_on_pass_1"]
    return text + "."


def decide(parts, across):
    """(exit code, one sentence or None)"""
    on, off = parts["on"], parts.get("off")
    if off and off["cache_use"].startswith(("used", "only")):
        return 2, "The second server also used its cache, so there is no run without it. Check --cache-off."
    if off and on["cache_use"] == "not used":
        return 2, "The first server never used its cache, so this run does not test it."
    if on["changed"] or (across and across["different_with_cache"]) or (off and off["changed"]):
        return 1, None
    if on["cache_use"].startswith("only"):
        return 2, ("The server used its cache only for a small part of each prompt, so this run hardly tests it. "
                   "For llama.cpp add --in-a-row.")
    if any(p["complete"] < p["prompts"] for p in parts.values()):
        return 2, "Some prompts have no result, so there is no verdict."
    return 0, None


def block(args, parts, across, prompts):
    """Counts only. No prompt, no answer and no id."""
    lines = ["---- llm-cachecheck-repeat result ----", "tool: %s%s" % (TOOL, __version__),
             "date (UTC): %s" % time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
             "engine and version: (fill in)", "model: %s" % (args.model or "(fill in)"), "GPU or CPU: (fill in)",
             "prompts: %d (%s), passes: %d%s, at once: %d" % (
                 len(prompts), "own file" if args.prompts else "built-in", args.passes,
                 " in a row" if args.in_a_row else "", args.at_once),
             "temperature: %g, seed: %d, max tokens: %d" % (args.temperature, args.seed, args.max_tokens)]
    for name, part in parts.items():
        lines.append("cache %s: %d of %d changed, %d only on pass 1, cached tokens: %s" % (
            name if len(parts) > 1 else "as set on the server", part["changed"], part["complete"],
            part["changed_only_on_pass_1"], part["cache_use"]))
        groups = sorted({r["group"] for r in part["rows"] if r["group"] is not None})
        for number, group in enumerate(groups, 1):
            mine = [r for r in part["rows"] if r["group"] == group and not r["problems"]]
            lines.append("  group %d: %d of %d changed" % (number, sum(r["pattern"] != "same" for r in mine), len(mine)))
    if across:
        lines.append("steady without the cache, different with it: %d of %d" % (
            across["different_with_cache"], across["steady_without_cache"]))
    return "\n".join(lines + ["-" * 38])


def build_parser():
    ap = argparse.ArgumentParser(
        prog="llm-cachecheck repeat", allow_abbrev=False,
        description="Ask the same prompts several times and count the answers that change. With --start and "
                    "--cache-off, do it once with the prompt cache and once without it.",
        epilog="Exit codes: 0 every answer repeated, 1 an answer changed, 2 no verdict.")
    ap.add_argument("prompts", nargs="?", help='JSON Lines file, one {"id": "...", "prompt": "..."} per line '
                                               "(default: %d built-in questions)" % len(PROBES))
    ap.add_argument("--base-url", required=True, help="server address, for example http://127.0.0.1:8000")
    ap.add_argument("--model", help="model name to send (needed by vLLM and SGLang)")
    ap.add_argument("--passes", type=int, default=5, help="how often each prompt is asked (default 5)")
    ap.add_argument("--start", metavar="COMMAND",
                    help="start the server with this command, wait until it is ready, and stop it at the end")
    ap.add_argument("--cache-off", metavar="FLAGS",
                    help="then start it again with these flags added, for a run without the cache. vLLM: "
                         "--no-enable-prefix-caching, SGLang: --disable-radix-cache, llama.cpp: --no-cache-prompt. "
                         'Write it with an equals sign: --cache-off="--no-cache-prompt"')
    ap.add_argument("--answer", metavar="REGEX",
                    help="compare only this part of each answer, for example a label or a ranking. A group in "
                         "brackets picks the part")
    ap.add_argument("--at-once", type=int, default=1, metavar="N",
                    help="requests at the same time, as under normal traffic (default 1)")
    ap.add_argument("--in-a-row", action="store_true",
                    help="ask one prompt in all its passes before the next one. Use this for llama.cpp, "
                         "where one slot remembers only the last prompt")
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-thinking", action="store_true", help="send enable_thinking: false to the chat template")
    ap.add_argument("--timeout", type=float, default=300, help="seconds for one answer (default 300)")
    ap.add_argument("--start-timeout", type=float, default=900, help="seconds for the start of the server (default 900)")
    ap.add_argument("--api-key", default=os.environ.get("CACHECHECK_API_KEY"))
    ap.add_argument("--out", help="report file (default cachecheck_repeat.json). It holds your answers")
    ap.add_argument("--version", action="version", version=__version__)
    return ap


def checked(ap, argv):
    args = ap.parse_args(argv)
    for ok, words in ((2 <= args.passes <= 100, "--passes must be from 2 to 100"),
                      (1 <= args.at_once <= 256, "--at-once must be from 1 to 256"),
                      (0 <= args.temperature <= 2, "--temperature must be between 0 and 2"),
                      (args.max_tokens > 0, "--max-tokens must be above 0"),
                      (0 < args.timeout < 1e6 and 0 < args.start_timeout < 1e6, "a timeout must be above 0"),
                      (args.at_once == 1 or not args.in_a_row, "--in-a-row and --at-once do not go together"),
                      (args.start or not args.cache_off, "--cache-off needs --start")):
        if not ok:
            ap.error(words)
    try:
        args.answer = re.compile(args.answer) if args.answer else None
        parts = urllib.parse.urlsplit(args.base_url)
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
        if not parts.hostname or port is None:
            raise ValueError
    except re.error as exc:
        ap.error("--answer is not a valid regular expression: %s" % exc)
    except ValueError:
        ap.error("--base-url must look like http://127.0.0.1:8000")
    args.host = {"localhost": "127.0.0.1"}.get(parts.hostname, parts.hostname)
    args.port = port
    if args.start and args.host not in ("127.0.0.1", "::1"):
        ap.error("--start works only with a server on this computer, for example http://127.0.0.1:8000")
    args.out_is_default, args.out = args.out is None, args.out or "cachecheck_repeat.json"
    problem = report_problem(args.out, args.prompts, TOOL)
    if problem:
        ap.error("--out: %s. Nothing was changed. Choose a new name" % problem)
    return args


def run(args, prompts):
    """The sessions, as {"on": rows, "off": rows}. Without --start there is one."""
    if not args.start:
        # The counters of a busy server also move with other requests.
        args.count_hits = args.at_once == 1 and server_counts(args.base_url, 10) is not None
        return {"on": session(prompts, args, "your server")}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    words, extra, rows = split_command(args.start), split_command(args.cache_off) if args.cache_off else None, {}
    for name, more in [("on", [])] + ([("off", extra)] if extra else []):
        title = "cache " + name if extra else "your server"
        log = stem = "%s.%s" % (os.path.splitext(args.out)[0], time.strftime("%Y%m%d-%H%M%S-") + name)
        while os.path.lexists(log + ".server.log"):
            log = "%s-%d" % (stem, int(log[len(stem) + 1:] or 1) + 1)
        log += ".server.log"
        say("%s: starting the server" % title)
        with FreshServer(words + more, args.host, args.port, log, args.start_timeout) as server:
            say("%s: ready after %.0f s" % (title, server.seconds))
            args.count_hits = args.at_once == 1 and server_counts(args.base_url, 10) is not None
            rows[name] = session(prompts, args, title)
    return rows


def main(argv=None):
    ap = build_parser()
    args = checked(ap, argv)
    try:
        prompts, digest = read_prompts(args.prompts)
    except (OSError, ProbeFileError) as exc:
        ap.error("the prompt file: %s" % exc)
    began = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        rows = run(args, prompts)
    except (ServerProblem, RequestError, OSError) as exc:
        say("No result: %s" % exc)
        return 2
    except KeyboardInterrupt:
        say("Stopped. No report was written.")
        return 130
    parts = {name: summarize(prompts, r, args.passes) for name, r in rows.items()}
    across = compare(parts["on"], parts["off"], rows["on"], rows["off"]) if "off" in parts else None
    code, reason = decide(parts, across)
    report = {"tool": TOOL + __version__, "mode": "repeat", "started_utc": began, "base_url": args.base_url,
              "model": args.model, "passes": args.passes, "at_once": args.at_once,
              "in_a_row": args.in_a_row, "seed": args.seed,
              "temperature": args.temperature, "max_tokens": args.max_tokens,
              "answer": args.answer.pattern if args.answer else None, "prompt_file_sha256": digest,
              "summary": {"exit_code": code, "reason": reason, "across": across,
                          **{"cache_" + n: {k: v for k, v in p.items() if k != "rows"} for n, p in parts.items()}},
              "probes": {n: p["rows"] for n, p in parts.items()}, "answers": rows, "method": CITATION}
    args.probes = args.prompts
    written, kept = write_report(args, report, TOOL)
    for name, part in parts.items():
        show("Cache " + name if across else "Your server", part)
    print()
    print(headline(parts["on"], "with the cache on" if across else "on this server"))
    if across:
        print(headline(parts["off"], "with the cache off"))
        print("%d of %d prompts that are steady without the cache got another answer with it." % (
            across["different_with_cache"], across["steady_without_cache"]))
    if parts["on"]["cache_use"] == "not reported":
        print("The server did not report cached tokens, so it is not confirmed that the cache was used.")
    if reason:
        print(reason)
    if kept:
        print("The earlier report was kept as %s" % kept)
    print("Report written to %s. It holds the answers, so keep it private if they are.\n" % written)
    print(block(args, parts, across, prompts))
    return code


if __name__ == "__main__":
    sys.exit(main())
