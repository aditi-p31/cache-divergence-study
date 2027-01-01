"""Ask the same prompts several times, with the cache on and off, and count the answers that change."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import hashlib
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    from . import (CITATION, PROBES, ProbeFileError, RequestError, __version__, cached_tokens, first_difference, http_json,
                   as_chat, report_problem, strict_json, text_choice, token_count, write_report)
    from .fresh_server import FreshServer, ServerProblem, say, split_command
else:
    from cachecheck import (CITATION, PROBES, ProbeFileError, RequestError, __version__, cached_tokens, first_difference, http_json,
                            as_chat, report_problem, strict_json, text_choice, token_count, write_report)
    from fresh_server import FreshServer, ServerProblem, say, split_command

TOOL = "llm-cachecheck-repeat "
KEYS = {"id", "group", "prompt", "messages", "request"}
# Keep the two metrics paired by label set. A total across workers can look like one request.
_COUNTER = re.compile(r"vllm:(prompt_tokens|prefix_cache_hits)(?:_total)?(?=[ \t{]|$)")
_SAMPLE = re.compile(r"(?:\{(.*)\})?[ \t]+([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:[ \t]+-?\d+)?[ \t]*")
_LABEL = re.compile(r'[ \t]*([A-Za-z_][A-Za-z_0-9]*)[ \t]*=[ \t]*"((?:[^"\\]|\\["\\n])*)"[ \t]*(?:,|$)')


def _metrics(text):
    """Pair complete, nonnegative token counters. No metric labels enter the saved report."""
    counters = {"prompt_tokens": {}, "prefix_cache_hits": {}}
    for line in text.splitlines():
        line = line.lstrip(" \t")
        metric = _COUNTER.match(line)
        if not metric:
            continue
        sample = _SAMPLE.fullmatch(line, metric.end())
        if not sample or len(sample[2]) > 64:
            return None
        labels, raw, pos = {}, (sample[1] or "").rstrip(" \t"), 0
        while pos < len(raw):
            pair = _LABEL.match(raw, pos)
            if not pair or pair[1] in labels:
                return None
            labels[pair[1]] = pair[2]
            pos = pair.end()
        key = tuple(sorted(labels.items()))
        counter = counters[metric[1]]
        try:
            value = Decimal(sample[2])
        except InvalidOperation:
            return None
        if key in counter or value >= 2 ** 53 or value != value.to_integral_value():
            return None
        counter[key] = int(value)
    prompts, hits = counters["prompt_tokens"], counters["prefix_cache_hits"]
    if not prompts or prompts.keys() != hits.keys():
        return None
    return {key: (prompts[key], hits[key]) for key in prompts}


def read_prompts(path, completions=False, passes=None, as_is=False):
    """JSON Lines with one prompt each. Returns (prompts, sha256 of the file)."""
    if path is None:
        return [{"id": "%d" % n, "group": None,
                 "request": {"prompt": q} if completions else {"messages": [{"role": "user", "content": q}]}}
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
        # The expectation is test metadata. Never add it to the server request.
        check = isinstance(row, dict) and "expect_cache" in row
        if check:
            want = row.pop("expect_cache")
            if isinstance(want, str) and passes is not None:
                want = [want] * passes
            if (not isinstance(want, list) or len(want) != passes
                    or any(v not in ("hit", "full", "miss", "reported") for v in want)):
                raise ProbeFileError(where + 'expect_cache needs "hit", "full", "miss" or "reported", '
                                     'once or once per pass')
        tool, values = [row.pop(key, None) if isinstance(row, dict) else None
                        for key in ("expect_tool", "expect_arguments")]
        expected = isinstance(row, dict) and "expect_answer" in row
        answer = row.pop("expect_answer") if expected else None
        if expected and (not isinstance(answer, str) or not answer.strip()):
            raise ProbeFileError(where + 'expect_answer needs a text, for example "391"')
        if prompts and check != ("expect_cache" in prompts[0]):
            raise ProbeFileError(where + 'give expect_cache for every prompt or none')
        if not isinstance(row, dict) or set(row) - KEYS or len(KEYS & set(row) - {"id", "group"}) != 1:
            raise ProbeFileError(where + 'give one of "prompt", "messages" or "request", and if you like '
                                         'an "id" and a "group"')
        if as_is and "request" not in row:
            raise ProbeFileError(where + '--as-is needs a full "request" on every line')
        if completions:
            request = row.get("request", {"prompt": row.get("prompt")})
            if (not isinstance(request, dict) or "messages" in request
                    or not isinstance(request.get("prompt"), str) or not request["prompt"]):
                raise ProbeFileError(where + '--completions needs one text "prompt" per request')
            if request.get("echo") or request.get("suffix") is not None:
                raise ProbeFileError(where + '--completions compares newly generated text without echo or suffix')
        elif "prompt" in row:
            request = {"messages": [{"role": "user", "content": row["prompt"]}]}
        else:
            request = row["request"] if "request" in row else {"messages": row["messages"]}
        messages = request.get("messages") if isinstance(request, dict) else None
        if not completions and (not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and m.get("content") for m in messages[-1:])):
            raise ProbeFileError(where + "it needs a text to send")
        if "expect_cache" in request:
            raise ProbeFileError(where + 'put expect_cache beside request, not inside it')
        if "expect_tool" in request:
            raise ProbeFileError(where + 'put expect_tool beside request, not inside it')
        if "expect_arguments" in request:
            raise ProbeFileError(where + 'put expect_arguments beside request, not inside it')
        if "expect_answer" in request:
            raise ProbeFileError(where + 'put expect_answer beside request, not inside it')
        if values is not None and (tool is None or not isinstance(values, dict) or not values):
            raise ProbeFileError(where + 'expect_arguments needs expect_tool and an object, for example {"city": "Oslo"}')
        if tool is not None:
            offered = tool_names(request)
            if not isinstance(tool, str) or not tool:
                raise ProbeFileError(where + 'expect_tool needs the name of one tool')
            if not offered:
                raise ProbeFileError(where + 'expect_tool needs "tools" in the request')
            if None not in offered and tool not in offered:
                raise ProbeFileError(where + "the request offers no tool with the name in expect_tool")
        if request.get("stream") or request.get("n", 1) != 1:
            raise ProbeFileError(where + '"stream" and "n" are not possible here')
        name = str(row.get("id", len(prompts) + 1))
        if name in seen:
            raise ProbeFileError(where + 'the id "%s" is there twice' % name)
        seen.add(name)
        prompts.append({"id": name, "group": None if row.get("group") is None else str(row["group"]),
                        "request": request})
        if check:
            prompts[-1]["expect_cache"] = want
        if tool is not None:
            prompts[-1]["expect_tool"] = tool
        if values is not None:
            prompts[-1]["expect_arguments"] = values
        if answer is not None:
            prompts[-1]["expect_answer"] = answer
    if not prompts:
        raise ProbeFileError("the file holds no prompts")
    return prompts, hashlib.sha256(raw).hexdigest()


def tool_names(request):
    """The names of the tools in a request. None stands for one without a readable name."""
    tools = request.get("tools")
    functions = [t.get("function") if isinstance(t, dict) else None for t in tools] if isinstance(tools, list) else []
    return [f.get("name") if isinstance(f, dict) else None for f in functions]


def body_of(prompt, args):
    """The request. A full "request" from the file keeps every field that it has."""
    if getattr(args, "as_is", False):
        return prompt["request"]
    usual = {"model": args.model, "temperature": args.temperature, "seed": args.seed}
    if not {"max_tokens", "max_completion_tokens"} & set(prompt["request"]):
        usual["max_tokens"] = args.max_tokens
    if args.no_thinking:
        usual["chat_template_kwargs"] = {"enable_thinking": False}
    return dict({k: v for k, v in usual.items() if v is not None}, **prompt["request"])


def server_counts(url, timeout):
    """One counter pair per series, or None when a complete snapshot is unavailable."""
    root = urllib.parse.urlsplit(url)
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open("%s://%s/metrics" % (root.scheme, root.netloc), timeout=timeout) as reply:
            raw = reply.read((8 << 20) + 1)
            if getattr(reply, "length", None):
                return None
        return _metrics(raw.decode("utf-8")) if len(raw) <= 8 << 20 else None
    except urllib.error.HTTPError as exc:
        exc.close()
        return None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _movement(url, before, prompt_tokens, timeout):
    """Wait for one series to advance by exactly this request. Assumes an idle server."""
    if not before or not token_count(prompt_tokens):
        return None
    until = time.monotonic() + 2
    while True:
        after = server_counts(url, timeout)
        if not after or before.keys() != after.keys():
            return None
        changed = [key for key in before if after[key] != before[key]]
        if len(changed) > 1:
            return None
        if changed:
            key = changed[0]
            moved = after[key][0] - before[key][0]
            cached = after[key][1] - before[key][1]
            if not (0 <= moved <= prompt_tokens and 0 <= cached <= prompt_tokens):
                return None
            if moved == prompt_tokens:
                return cached, key
        if time.monotonic() > until:
            return None
        time.sleep(0.05)


def counted(url, before, prompt_tokens, timeout):
    """The estimate used by replay. Missing counts remain unknown."""
    result = _movement(url, before, prompt_tokens, timeout)
    return result[0] if result else None


def _unreported(data, usage):
    """Do not replace malformed or contradictory direct evidence with an estimate."""
    for container, key in ((usage.get("prompt_tokens_details"), "cached_tokens"), (data.get("timings"), "cache_n")):
        if container is not None and (not isinstance(container, dict) or container.get(key) is not None):
            return False
    return True


def split_tool_calls(data):
    """Returns the reply without its tool calls, and each call as [name, arguments] without the random id."""
    choices = data.get("choices") if isinstance(data, dict) else None
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
    message = choice.get("message") if isinstance(choice, dict) else None
    given = message.get("tool_calls") if isinstance(message, dict) else None
    if not given:
        return data, []
    calls = []
    for call in given if isinstance(given, list) else [None]:
        function = call.get("function") if isinstance(call, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or not name:
            raise RequestError("a tool call without a function name")
        arguments = function.get("arguments")
        try:
            arguments = strict_json(arguments) if isinstance(arguments, str) else arguments
            arguments = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        except (ValueError, RecursionError):
            pass  # Not JSON, so the text itself is compared.
        calls.append([name, arguments])
    message = {k: v for k, v in message.items() if k != "tool_calls"}
    return dict(data, choices=[dict(choice, message=message)]), calls


def ask(prompt, args, series=None):
    """One answer as a small dict. A failed request has a "problem"."""
    root = args.base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    before = server_counts(root, args.timeout) if args.count_hits else None
    try:
        path = "/v1/completions" if args.completions else "/v1/chat/completions"
        data = http_json(root + path, body_of(prompt, args), args.api_key, args.timeout)
        if args.completions:
            data = as_chat(data)
        data, calls = split_tool_calls(data)
        choice = text_choice(data)
    except RequestError as exc:
        return {"problem": "request failed", "detail": str(exc)[:300]}
    message, usage = choice["message"], data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    text = message.get("content") or ""
    value = text
    if args.tools_only:
        value = json.dumps(calls, ensure_ascii=False)
    elif calls:
        value = json.dumps({"text": text, "tool_calls": calls}, ensure_ascii=False)
    elif args.answer:
        found = args.answer.search(text)
        value = found and (found.group(1) if args.answer.groups else found.group(0))
    size = token_count(usage.get("prompt_tokens"))
    row = {"answer": text, "value": value, "finish_reason": choice.get("finish_reason"),
           "cached_tokens": cached_tokens(data), "prompt_tokens": size}
    if calls:
        row["tool_calls"] = calls
    if row["cached_tokens"] is None and before and _unreported(data, usage):
        estimate = _movement(root, before, size, args.timeout)
        if estimate:
            row["cached_tokens"], key = estimate
            row["cached_tokens_from"] = "server counters"
            if len(before) > 1 and series is not None:
                # Serial fallback only. Numbers have meaning within this server session only.
                row["counter_series"] = series.setdefault(key, len(series) + 1)
    if not text.strip() and not calls:
        row["problem"] = "empty answer" if args.completions else "empty answer (a thinking model? add --no-thinking)"
    elif value is None:
        row["problem"] = "--answer found nothing in the text"
    return row


def session(prompts, args, name):
    """Every pass over all prompts, in the order of the file. Returns rows[pass][prompt]."""
    series = {}
    rows = []
    with ThreadPoolExecutor(args.at_once) as pool:
        if args.in_a_row:
            columns = []
            for prompt in prompts:
                columns.append([ask(prompt, args, series) for _ in range(args.passes)])
                if len(columns) % 5 == 0 and len(columns) < len(prompts):
                    say("%s: %d of %d prompts done" % (name, len(columns), len(prompts)))
                if len(columns) == 1 and all(r.get("problem") == "request failed" for r in columns[0]):
                    raise RequestError(columns[0][0]["detail"])
            say("%s: %d prompts done, each %d times in a row" % (name, len(prompts), args.passes))
            return [list(row) for row in zip(*columns)]
        for number in range(1, args.passes + 1):
            began = time.monotonic()
            rows.append(list(pool.map(lambda p: ask(p, args, series), prompts)))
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


def differences(rows):
    """What changed between the passes of one request with tools."""
    alike = {}
    for row in rows:
        calls = row.get("tool_calls", [])
        alike.setdefault(tuple(name for name, _ in calls), []).append((calls, row["answer"]))
    found = []
    if len(alike) > 1:
        found.append("tool skipped" if () in alike else "other tool")
    # Compare the rest only between passes that called the same tools.
    if any(calls != group[0][0] for group in alike.values() for calls, _ in group):
        found.append("arguments")
    if any(text != group[0][1] for group in alike.values() for _, text in group):
        found.append("wording")
    return found


def summarize(prompts, rows, passes):
    """Facts of one session. Only prompts with an answer in every pass count."""
    result = []
    for i, prompt in enumerate(prompts):
        mine = [r[i] for r in rows]
        problems = sorted({r["problem"] for r in mine if r.get("problem")})
        cached = [r.get("cached_tokens") for r in mine]
        result.append({"id": prompt["id"], "group": prompt["group"], "problems": problems, "cached_tokens": cached,
                       "pattern": None if problems else pattern([r["value"] for r in mine])})
        series = [r.get("counter_series") for r in mine]
        if any(series):
            result[-1]["counter_series"] = series
        if prompt.get("request", {}).get("tools") or any(r.get("tool_calls") for r in mine):
            result[-1]["tools"] = [[name for name, _ in r.get("tool_calls", [])] for r in mine]
            if result[-1]["pattern"] not in (None, "same"):
                result[-1]["differences"] = differences(mine)
    good = [r for r in result if not r["problems"]]
    known = [(r[i]["cached_tokens"], r[i].get("prompt_tokens")) for r in rows for i in range(len(prompts))
             if not result[i]["problems"] and r[i]["cached_tokens"] is not None]
    most = any(size and 2 * count >= size for count, size in known)
    missing = passes * len(good) - len(known)
    if not known:
        use = "not reported"
    elif not any(count for count, _ in known):
        use = "no reported hits" if missing else "not used"
    else:
        use = "used" if most else "only for a small part of each prompt"
    if known and missing:
        use += " (%d of %d counts missing)" % (missing, passes * len(good))
    return {"prompts": len(result), "complete": len(good), "passes": passes,
            "changed": sum(r["pattern"] != "same" for r in good),
            "changed_only_on_pass_1": sum(r["pattern"] == "first" for r in good),
            "cache_use": use,
            "rows": result}


def cache_check(row, want):
    """An observed zero is a miss. Server-wide estimates cannot establish a per-request hit."""
    size, count = token_count(row.get("prompt_tokens")), token_count(row.get("cached_tokens"))
    if row.get("problem") or row.get("cached_tokens_from") or not size or count is None or count > size:
        return "unverified"
    actual = ("full", "hit", "reported") if count == size else ("hit", "reported") if count else ("miss", "reported")
    return "matched" if want in actual else "mismatched"


def check_expectations(prompts, rows, parts):
    """Annotate the private probes and return counts only for the shareable summary."""
    if "expect_cache" not in prompts[0]:
        return None
    counts = dict(total=0, matched=0, mismatched=0, unverified=0)
    for name, passes in rows.items():
        for i, prompt in enumerate(prompts):
            expected = prompt["expect_cache"]
            if name == "off":
                expected = ["miss"] * len(expected)
            checks = [cache_check(passes[j][i], want) for j, want in enumerate(expected)]
            parts[name]["rows"][i].update(expect_cache=expected, cache_checks=checks)
            for status in checks:
                counts["total"] += 1
                counts[status] += 1
    return counts


def wrong_arguments(calls, prompt):
    """What is wrong with the arguments of the expected tool: names from expect_arguments with another value, or
    "not readable". With several calls of the tool the best one counts. More arguments than expected are fine."""
    def same(one, two):
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (one, two))
        return one == two if numbers else json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    found = []
    for tool, text in calls:
        if tool == prompt["expect_tool"]:
            try:
                given = strict_json(text) if isinstance(text, str) and text.strip() else {}
            except (ValueError, RecursionError):
                found.append(["not readable"])
                continue
            given = given if isinstance(given, dict) else {}
            found.append([k for k, v in prompt.get("expect_arguments", {}).items() if k not in given or not same(given[k], v)])
    return min(found, key=len)


def check_tools(prompts, rows, parts):
    """Was the tool from expect_tool called in every pass, with the values from expect_arguments? Counts only.

    An answer that failed is not a missed call."""
    if not any("expect_tool" in prompt for prompt in prompts):
        return None
    counts = {}
    for name, passes in rows.items():
        counts[name] = dict(total=0, called=0, missed=0, wrong_arguments=0, unverified=0)
        for i, prompt in enumerate(prompts):
            if "expect_tool" not in prompt:
                continue
            checks, wrong = [], []
            for row in passes:
                calls = row[i].get("tool_calls", [])
                if row[i].get("problem"):
                    checks.append("unverified")
                elif prompt["expect_tool"] not in [tool for tool, _ in calls]:
                    checks.append("missed")
                else:
                    differ = wrong_arguments(calls, prompt)
                    checks.append("wrong_arguments" if differ else "called")
                    wrong += [k for k in differ if k not in wrong]
            parts[name]["rows"][i].update(expect_tool=prompt["expect_tool"], tool_checks=checks, wrong_arguments=wrong)
            if "expect_arguments" in prompt:
                parts[name]["rows"][i]["expect_arguments"] = prompt["expect_arguments"]
            for status in checks:
                counts[name]["total"] += 1
                counts[name][status] += 1
    return counts


def check_answers(prompts, rows, parts, tools_only=False):
    """Is every answer the one from expect_answer? With --answer only the part that it picks counts. Counts only.

    An answer that failed or did not finish with "stop" is not a wrong one."""
    if not any("expect_answer" in prompt for prompt in prompts):
        return None
    counts = {}
    for name, passes in rows.items():
        counts[name] = dict(total=0, right=0, wrong=0, unverified=0)
        for i, prompt in enumerate(prompts):
            if "expect_answer" not in prompt:
                continue
            checks = []
            for row in (one[i] for one in passes):
                given = row.get("answer" if tools_only or "tool_calls" in row else "value")
                checks.append("unverified" if row.get("problem") or row.get("finish_reason") != "stop"
                              else "right" if given.strip() == prompt["expect_answer"].strip() else "wrong")
            parts[name]["rows"][i].update(expect_answer=prompt["expect_answer"], answer_checks=checks)
            for status in checks:
                counts[name]["total"] += 1
                counts[name][status] += 1
    return counts


def compare(on, off, rows_on, rows_off):
    """Prompts that are steady without the cache and get another answer with it."""
    both = [i for i, (a, b) in enumerate(zip(on["rows"], off["rows"])) if not a["problems"] and not b["problems"]]
    steady = [i for i in both if off["rows"][i]["pattern"] == "same"]
    moved = [i for i in steady if any(r[i]["value"] != rows_off[0][i]["value"] for r in rows_on)]
    return {"prompts": len(both), "steady_without_cache": len(steady), "different_with_cache": len(moved),
            "ids": [on["rows"][i]["id"] for i in moved]}


def control_note(on, off):
    """Describe one prompt's observed controls without printing any response text or changing the verdict."""
    derived = any(r.get("cached_tokens_from") for r in on + off)
    caveat = "Counts include estimates from server counters. Use an isolated server. " if derived else ""
    return caveat + _control_result(on, off)


def _control_result(on, off):
    rows = on + off
    if any(r.get("problem") for r in rows):
        return "Incomplete result. Check the failed requests or answer filter."
    if any(r.get("finish_reason") not in ("stop", "length", "tool_calls" if r.get("tool_calls") else "stop")
           for r in rows):
        return "Missing or unusual finish reason."
    size = token_count(on[0].get("prompt_tokens"))
    if not size or any(not token_count(r.get("prompt_tokens")) for r in rows):
        return "Missing or invalid prompt size."
    if any(r["prompt_tokens"] != size for r in rows):
        return "Prompt token counts differ."
    if any(token_count(r.get("cached_tokens")) is None or r["cached_tokens"] > size for r in rows):
        return "Missing or invalid cache count. A missing count is not zero."
    if any(r["cached_tokens"] for r in off):
        return "The control reused tokens. Check --cache-off."
    # A direct count carries no information about the series used in another pass.
    for part in (on, off):
        series = {r.get("counter_series") for r in part}
        if len(series) > 1:
            issue = "Some passes have no counter series." if None in series else "Different counter series moved across passes."
            return issue + " Same-engine reuse is unconfirmed."
    if on[0]["cached_tokens"]:
        return "The first request already reused tokens."
    hits = [r["cached_tokens"] for r in on[1:]]
    if not all(hits):
        return "At least one later request had no hit."
    if len(set(hits)) != 1:
        return "Later requests reused different numbers of tokens."
    if len(hits) < 2:
        return "Only one hit. Use at least three passes to compare repeated hits."

    def same(a, b):
        return all(a.get(key) == b.get(key) for key in ("answer", "tool_calls", "finish_reason"))

    if any(not same(r, off[0]) for r in off[1:]):
        return "The control replies vary."
    if not same(on[0], off[0]):
        return "The first replies already differ with zero cached tokens."
    if any(not same(r, on[1]) for r in on[2:]):
        return "The replies on repeated hits vary."
    note = "First reply matches all controls. Matching replies on %d hits (%d/%d tokens reused each)." % (
        len(hits), hits[0], size)
    where = first_difference(on[0]["answer"], on[1]["answer"])
    note += " Same text." if where is None else " Text first differs at character index %d." % where
    if on[0].get("tool_calls") != on[1].get("tool_calls"):
        note += " The tool calls differ."
    first, later = on[0]["finish_reason"], on[1]["finish_reason"]
    if first != later:
        return note + " Finish reason changed from %s to %s." % (first, later)
    return note + " All finished with %s." % first


def tools_shown(row):
    """Which tools each pass called, for example "get_weather, then none"."""
    if "tools" not in row or row["problems"]:
        return ""
    names = [ascii(" + ".join(tools))[1:-1][:60] or "none" for tools in row["tools"]]
    if len(names) > 1 and len(set(names[1:])) == 1:
        names = names[:1] if names[0] == names[1] else [names[0], "then " + names[1]]
    text = "   tools called: " + ", ".join(names)
    if row.get("differences"):
        text += "   changed: " + ", ".join(row["differences"])
    if "missed" in row.get("tool_checks", []):
        text += "   expected: " + ascii(row["expect_tool"])[1:-1][:60]
    if row.get("wrong_arguments"):
        text += "   wrong arguments: " + ascii(", ".join(row["wrong_arguments"]))[1:-1][:60]
    return text


def show(title, part):
    print("\n%s: %d prompts, %d passes" % (title, part["prompts"], part["passes"]))
    wide = min(24, max(len(r["id"]) for r in part["rows"]))
    for r in part["rows"]:
        known = [c for c in r["cached_tokens"] if c is not None]
        counts = r["cached_tokens"]
        later = counts[1:]
        if "counter_series" in r or (known and len(known) < len(counts)):
            cached = "   cached tokens " + ", ".join("?" if c is None else str(c) for c in counts)
        else:
            cached = ("" if not known else "   cached tokens %s, then %s" % (
                counts[0], later[0] if len(set(later)) == 1 else "%s to %s" % (min(later), max(later))))
        if "counter_series" in r:
            cached += "   counter series " + ", ".join("?" if v is None else str(v) for v in r["counter_series"])
            if len(set(r["counter_series"])) > 1:
                cached += "   same-engine reuse unconfirmed"
        words = "no result: " + "; ".join(r["problems"]) if r["problems"] else WORDS[r["pattern"]]
        wrong = [str(n) for n, check in enumerate(r.get("answer_checks", ()), 1) if check == "wrong"]
        part_only = [str(n) for n, (want, check) in enumerate(zip(r.get("expect_cache", ()), r.get("cache_checks", ())), 1)
                     if (want, check) == ("full", "mismatched")]
        cached += "   not the full prompt in pass " + ", ".join(part_only) if part_only else ""
        print("  %-*s %s%s%s%s" % (wide, ascii(r["id"])[1:-1][:24], words % part["passes"] if "%d" in words else words,
                                   cached, tools_shown(r), "   not the expected answer in pass " + ", ".join(wrong) if wrong else ""))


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
    if off and on["cache_use"].startswith("no reported hits"):
        return 2, "The first server reported no hits and some counts are missing. Cache use is unknown."
    if on["changed"] or (across and across["different_with_cache"]) or (off and off["changed"]):
        return 1, None
    if on["cache_use"].startswith("only"):
        return 2, ("The server used its cache only for a small part of each prompt, so this run hardly tests it. "
                   "For llama.cpp add --in-a-row.")
    if any(p["complete"] < p["prompts"] for p in parts.values()):
        return 2, "Some prompts have no result, so there is no verdict."
    return 0, None


def request_settings(args, prompts):
    """Summarize the bodies we sent without copying private strings out of the file."""
    settings = {}
    notes = {}
    for prompt in prompts:
        body = body_of(prompt, args)
        for name in ("model", "temperature", "seed", "max_tokens"):
            if name in notes:
                continue
            value = body.get(name)
            if name == "max_tokens" and "max_completion_tokens" in body:
                if "max_tokens" in body:
                    notes[name] = "two limits in file"
                    continue
                value = body["max_completion_tokens"]
            if name == "model":
                if value != args.model:
                    notes[name] = "set in file"
                    continue
            elif name not in body and (name != "max_tokens" or "max_completion_tokens" not in body):
                value = "not sent"  # Only with --as-is.
            elif not (type(value) is int or (name == "temperature" and type(value) is float and math.isfinite(value))):
                notes[name] = "unspecified or invalid in file"
                continue
            if name in settings and value != settings[name]:
                notes[name] = "varies by request"
            else:
                settings[name] = value
    notes.update({name: value for name, value in settings.items() if value == "not sent" and name not in notes})
    for name in notes:
        settings[name] = None
    if notes:
        settings["request_setting_notes"] = notes
    return settings


def block(args, parts, across, prompts, settings, checks=None, tool_checks=None, answer_checks=None):
    """Counts only. No prompt, no answer and no id."""
    def shown(name):
        if settings[name] is None:
            return settings.get("request_setting_notes", {}).get(name, "(fill in)")
        return str(settings[name])

    lines = ["---- llm-cachecheck-repeat result ----", "tool: %s%s" % (TOOL, __version__),
             "date (UTC): %s" % time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
             "engine and version: (fill in)", "model: %s" % shown("model"), "GPU or CPU: (fill in)",
             "prompts: %d (%s), passes: %d%s, at once: %d" % (
                 len(prompts), "own file" if args.prompts else "built-in", args.passes,
                 " in a row" if args.in_a_row else "", args.at_once),
             "temperature: %s, seed: %s, max tokens: %s" % (shown("temperature"), shown("seed"), shown("max_tokens"))]
    if args.as_is:
        lines.append("requests: sent as they are in the file")
    if args.tools_only:
        lines.append("compared: tool calls only, not the text")
    if args.completions:
        lines.append("endpoint: /v1/completions")
    if args.restart_per_prompt:
        lines.append("server lifecycle: fresh process per prompt and condition")
    for name, part in parts.items():
        lines.append("cache %s: %d of %d changed, %d only on pass 1, cached tokens: %s" % (
            name if len(parts) > 1 else "as set on the server", part["changed"], part["complete"],
            part["changed_only_on_pass_1"], part["cache_use"]))
        if answer_checks:
            lines.append("  expected answer: {right} of {total} right, {wrong} wrong, {unverified} unverified".format(**answer_checks[name]))
        groups = sorted({r["group"] for r in part["rows"] if r["group"] is not None})
        for number, group in enumerate(groups, 1):
            mine = [r for r in part["rows"] if r["group"] == group and not r["problems"]]
            lines.append("  group %d: %d of %d changed" % (number, sum(r["pattern"] != "same" for r in mine), len(mine)))
        called = [r["tools"] for r in part["rows"] if "tools" in r and not r["problems"]]
        if called:
            lines.append("  tool calls: %d called a tool in every pass, %d only in some, %d never" % (
                sum(all(tools) for tools in called), sum(any(tools) and not all(tools) for tools in called),
                sum(not any(tools) for tools in called)))
            if tool_checks:
                lines.append("  expected tool: called as expected in {called} of {total} answers, {missed} missed, "
                             "{wrong_arguments} with wrong arguments, {unverified} unverified".format(**tool_checks[name]))
            found = [name for r in part["rows"] for name in r.get("differences", [])]
            if found:
                lines.append("  what changed: " + ", ".join(
                    "%s %d" % (name, found.count(name)) for name in sorted(set(found), key=found.index)))
    if across:
        lines.append("steady without the cache, different with it: %d of %d" % (
            across["different_with_cache"], across["steady_without_cache"]))
    if checks:
        lines.append("cache expectations: {matched} matched, {mismatched} mismatched, "
                     "{unverified} unverified out of {total}".format(**checks))
    return "\n".join(lines + ["-" * 38])


def build_parser():
    ap = argparse.ArgumentParser(
        prog="llm-cachecheck repeat", allow_abbrev=False,
        description="Ask the same prompts several times and count the answers that change. With --start and "
                    "--cache-off, do it once with the prompt cache and once without it.",
        epilog="Exit codes: 0 every answer repeated, 1 an answer changed or an expected answer or tool call was missing or wrong, "
               "2 no verdict.")
    ap.add_argument("prompts", nargs="?", help='JSON Lines file, one {"id": "...", "prompt": "..."} per line '
                                               "with optional expect_cache on every row, and expect_answer, "
                                               "expect_tool and expect_arguments on any row "
                                               "(default: %d built-in questions)" % len(PROBES))
    ap.add_argument("--base-url", required=True, help="server address, for example http://127.0.0.1:8000")
    ap.add_argument("--model", help="model name to send (needed by vLLM and SGLang)")
    ap.add_argument("--completions", action="store_true",
                    help="repeat each text prompt verbatim at /v1/completions, without a chat template")
    ap.add_argument("--passes", type=int, default=5, help="how often each prompt is asked (default 5)")
    ap.add_argument("--start", metavar="COMMAND",
                    help="start the server with this command, wait until it is ready, and stop it at the end")
    ap.add_argument("--restart-per-prompt", action="store_true",
                    help="with --start, use a new process per prompt, twice per prompt with --cache-off. "
                         "All passes for one prompt run together. Each start reloads the model")
    ap.add_argument("--cache-off", metavar="FLAGS",
                    help="then start it again with these flags added, for a run without the cache. vLLM: "
                         "--no-enable-prefix-caching, SGLang: --disable-radix-cache, llama.cpp: --no-cache-prompt. "
                         'Write it with an equals sign: --cache-off="--no-cache-prompt"')
    ap.add_argument("--answer", metavar="REGEX",
                    help="compare only this part of each answer, for example a label or a ranking. A group in "
                         "brackets picks the part")
    ap.add_argument("--tools-only", action="store_true",
                    help="compare only the tool calls and their arguments, not the text")
    ap.add_argument("--as-is", action="store_true",
                    help='send each "request" from the file with nothing added: no seed, no temperature, no limit')
    ap.add_argument("--show-controls", action="store_true",
                    help="with --cache-off, show which first replies match the controls and where repeated hits "
                         "differ in the full text. Does not change exit codes or the report")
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
    # An unset shell variable must not turn a two-server trial into one
    # server, or silently reuse a running server instead of starting one.
    for flag, value in (("--start", args.start), ("--cache-off", args.cache_off)):
        if value is not None and not value.strip():
            ap.error("%s cannot be empty" % flag)
    if args.restart_per_prompt:
        if not args.start:
            ap.error("--restart-per-prompt needs --start")
        if args.at_once != 1:
            ap.error("--restart-per-prompt needs --at-once 1")
        args.in_a_row = True
    for ok, words in ((2 <= args.passes <= 100, "--passes must be from 2 to 100"),
                      (1 <= args.at_once <= 256, "--at-once must be from 1 to 256"),
                      (0 <= args.temperature <= 2, "--temperature must be between 0 and 2"),
                      (args.max_tokens > 0, "--max-tokens must be above 0"),
                      (0 < args.timeout < 1e6 and 0 < args.start_timeout < 1e6, "a timeout must be above 0"),
                      (args.at_once == 1 or not args.in_a_row, "--in-a-row and --at-once do not go together"),
                      (not (args.completions and args.no_thinking), "--no-thinking needs a chat template"),
                      (not (args.tools_only and (args.answer or args.completions)),
                       "--tools-only does not go with --answer or --completions"),
                      (args.prompts or not (args.as_is or args.tools_only), "--as-is and --tools-only need a prompt file"),
                      (not args.as_is or (args.model is None and not args.no_thinking and all(
                          getattr(args, name) == ap.get_default(name) for name in ("temperature", "seed", "max_tokens"))),
                       "--as-is adds nothing to your request, so put the model and the other settings in the file"),
                      (args.start or not args.cache_off, "--cache-off needs --start"),
                      (args.cache_off or not args.show_controls, "--show-controls needs --cache-off")):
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


def _on_fresh_server(args, prompts, words, title, name):
    stem = "%s.%s" % (os.path.splitext(args.out)[0], time.strftime("%Y%m%d-%H%M%S-") + name)
    log = stem + ".server.log"
    suffix = 2
    while os.path.lexists(log):
        log = "%s-%d.server.log" % (stem, suffix)
        suffix += 1
    say("%s: starting the server" % title)
    with FreshServer(words, args.host, args.port, log, args.start_timeout) as server:
        say("%s: ready after %.0f s" % (title, server.seconds))
        args.count_hits = args.at_once == 1 and server_counts(args.base_url, 10) is not None
        return session(prompts, args, title)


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
        if not args.restart_per_prompt:
            rows[name] = _on_fresh_server(args, prompts, words + more, title, name)
            continue
        rows[name] = [[] for _ in range(args.passes)]
        for i, prompt in enumerate(prompts, 1):
            label = "%s, prompt %d of %d" % (title, i, len(prompts))
            one = _on_fresh_server(args, [prompt], words + more, label, "%s-%d" % (name, i))
            for batch, column in zip(rows[name], one):
                batch.extend(column)
    return rows


def main(argv=None):
    ap = build_parser()
    args = checked(ap, argv)
    try:
        prompts, digest = read_prompts(args.prompts, args.completions, args.passes, args.as_is)
        if args.tools_only and not all(p["request"].get("tools") for p in prompts):
            raise ProbeFileError('--tools-only needs "tools" in every request')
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
    tool_checks = check_tools(prompts, rows, parts)
    missed, wrong, asked = [sum(c[key] for c in (tool_checks or {}).values())
                            for key in ("missed", "wrong_arguments", "total")]
    if missed or wrong:
        code = 1
        reason = " ".join(filter(None, [
            missed and "The expected tool was not called in %d of %d answers." % (missed, asked),
            wrong and "The expected tool had wrong arguments in %d of %d answers." % (wrong, asked), reason]))
    answer_checks = check_answers(prompts, rows, parts, args.tools_only)
    other, unsure, given = [sum(c[key] for c in (answer_checks or {}).values()) for key in ("wrong", "unverified", "total")]
    if other:
        code = 1
        reason = " ".join(filter(None, ["%d of %d answers are not the expected one." % (other, given), reason]))
    elif unsure and code == 0:
        code, reason = 2, "%d of %d expected answers could not be checked. A reply was cut off, failed or held nothing for --answer." % (unsure, given)
    checks = check_expectations(prompts, rows, parts)
    if checks and checks["matched"] != checks["total"]:
        code = 2
        reason = (reason + " " if missed or wrong or other else "") + (
            "Cache expectations failed or could not be verified. Check cache_checks in the private report. "
            "Use direct per-request counts.")
    settings = request_settings(args, prompts)
    report = {"tool": TOOL + __version__, "mode": "repeat", "started_utc": began, "base_url": args.base_url,
              **settings, "passes": args.passes, "at_once": args.at_once, "in_a_row": args.in_a_row,
              "answer": args.answer.pattern if args.answer else None, "prompt_file_sha256": digest,
              "summary": {"exit_code": code, "reason": reason, "across": across,
                          **{"cache_" + n: {k: v for k, v in p.items() if k != "rows"} for n, p in parts.items()}},
              "probes": {n: p["rows"] for n, p in parts.items()}, "answers": rows, "method": CITATION}
    if checks:
        report["summary"]["cache_expectations"] = checks
    if tool_checks:
        report["summary"]["tool_expectations"] = tool_checks
    if answer_checks:
        report["summary"]["answer_expectations"] = answer_checks
    args.probes = args.prompts
    for name in ("as_is", "tools_only"):
        if getattr(args, name):
            report[name] = True
    if args.completions:
        report["endpoint"] = "completions"
    if args.restart_per_prompt:
        report["restart_per_prompt"] = True
    written, kept = write_report(args, report, TOOL)
    for name, part in parts.items():
        show("Cache " + name if across else "Your server", part)
    if args.show_controls:
        print("\nControls in prompt order (full text and finish, character indices start at 0).")
        for number, (on, off) in enumerate(zip(zip(*rows["on"]), zip(*rows["off"])), 1):
            print("  %d. %s" % (number, control_note(on, off)))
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
    print(block(args, parts, across, prompts, settings, checks, tool_checks, answer_checks))
    return code


if __name__ == "__main__":
    sys.exit(main())
